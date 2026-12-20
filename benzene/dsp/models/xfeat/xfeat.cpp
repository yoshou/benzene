#include "dsp/models/xfeat/xfeat.h"

#include <cmath>
#include <cstddef>
#include <cstring>

#include <hexagon_protos.h>
#include <hexagon_types.h>

#include "dsp/kernels/cnn_int8.h"
#include "dsp/models/modules/cell_heatmap.h"
#include "dsp/models/modules/feature_slots.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/score_sort.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::xfeat {
namespace {

namespace tensor = protocol::xfeat::tensor;
namespace cnn = kernels::cnn_int8;
namespace cnn_int8 = tile::cnn_int8;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kVectorBytes = 128;
constexpr int kMapSlackPixels = 8;
constexpr int kLogitColumns = 96;
constexpr int kMaximumSide = 4096;
constexpr int kBands = runtime::kHvxThreads;
constexpr int kSampleItemKeypoints = 8;
constexpr int kOnes = 0x01010101;

inline cnn::Weights cnn_weights(const LayerWeights & model, int stream, int output) {
    return {model.part<uint8_t>(stream), model.part<uint8_t>(output)};
}

inline float sample_coordinate(int k, int size, int map_size) {
    const float ratio = static_cast<float>(k) / static_cast<float>(size - 1);
    const float doubled = 2.0f * ratio;
    const float grid = doubled - 1.0f;
    const float shifted = grid + 1.0f;
    const float scaled = shifted * static_cast<float>(map_size);
    const float lowered = scaled - 1.0f;
    return lowered * 0.5f;
}

struct SampleTaps {
    int nearest;
    int first;
    float first_weight;
    float second_weight;
};

SampleTaps sample_taps(int k, int size) {
    SampleTaps taps;
    taps.nearest = Q6_R_convert_sf2w_R(sample_coordinate(k, size, size));
    const float position = sample_coordinate(k, size, size / 8);
    const int truncated = static_cast<int>(position);
    taps.first = static_cast<float>(truncated) > position ? truncated - 1 : truncated;
    const float first = static_cast<float>(taps.first);
    taps.first_weight = (first + 1.0f) - position;
    taps.second_weight = position - first;
    return taps;
}

struct ImageNormalization {
    float mean;
    float inverse_std;
};

struct ImageSums {
    uint64_t sums[kBands];
    uint64_t squares[kBands];
};

template <bool kGe128>
[[gnu::always_inline]] void sum_image_band_body(const uint8_t * image, int height, int width, int band,
                                                ImageSums * image_sums) {
    const int first = height * band / kBands;
    const int end = height * (band + 1) / kBands;
    const int chunks = (width + 127) / 128;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    Vector<uint32_t> sums = Vector<uint32_t>::zero();
    Vector<uint32_t> squares = Vector<uint32_t>::zero();

    for (int y = first; y < end; ++y) {
        const uint8_t * row = image + static_cast<size_t>(y) * width;
        for (int c = 0; c < chunks; ++c) {
            const Vector<uint8_t> v = kGe128 ? cnn_int8::load_row_chunk_ge128(row, 128 * c, width, zero)
                                             : cnn_int8::load_row_chunk_small(row, 128 * c, width, zero);
            sums = dot_product_accumulate_scalar(sums, v, kOnes);
            squares = dot_product_accumulate(squares, v, v);
        }
    }

    alignas(128) uint32_t sum_lanes[32];
    alignas(128) uint32_t square_lanes[32];
    store(sum_lanes, sums);
    store(square_lanes, squares);
    uint64_t sum = 0;
    uint64_t square = 0;
    for (int lane = 0; lane < 32; ++lane) {
        sum += sum_lanes[lane];
        square += square_lanes[lane];
    }
    image_sums->sums[band] = sum;
    image_sums->squares[band] = square;
}

[[gnu::noinline]] void sum_image_band_narrow(const uint8_t * image, int height, int width, int band,
                                             ImageSums * image_sums) {
    sum_image_band_body<false>(image, height, width, band, image_sums);
}

void sum_image_band(const uint8_t * image, int height, int width, int band, ImageSums * image_sums) {
    if (width >= 128)
        sum_image_band_body<true>(image, height, width, band, image_sums);
    else
        sum_image_band_narrow(image, height, width, band, image_sums);
}

ImageNormalization image_normalization(const ImageSums & sums, int height, int width) {
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    for (int band = 0; band < kBands; ++band) {
        s1 += sums.sums[band];
        s2 += sums.squares[band];
    }

    const auto n = static_cast<int64_t>(height) * width;
    const int64_t numerator = n * static_cast<int64_t>(s2) - static_cast<int64_t>(s1) * static_cast<int64_t>(s1);
    const double variance = static_cast<double>(numerator) / static_cast<double>(n * n);
    return {static_cast<float>(static_cast<double>(s1) / static_cast<double>(n)),
            static_cast<float>(1.0 / sqrt(variance + 1e-5))};
}

[[gnu::always_inline]] void hwc_vertical_pair_i16(const uint8_t * row0, const uint8_t * row1, Vector<int16_t> w0,
                                                  Vector<int16_t> w1, Vector<int16_t> & out0, Vector<int16_t> & out1) {
    const VectorPair<uint16_t> a = vector::widen(vector::load_unaligned<uint8_t>(row0));
    const VectorPair<uint16_t> b = vector::widen(vector::load_unaligned<uint8_t>(row1));
    out0 = vector::reinterpret<int16_t>(a.low()) * w0 + vector::reinterpret<int16_t>(b.low()) * w1;
    out1 = vector::reinterpret<int16_t>(a.high()) * w0 + vector::reinterpret<int16_t>(b.high()) * w1;
}

[[gnu::always_inline]] Vector<int16_t> hwc_vertical_i16(const uint8_t * row0, const uint8_t * row1, Vector<int16_t> w0,
                                                        Vector<int16_t> w1) {
    alignas(128) uint8_t b0[128];
    alignas(128) uint8_t b1[128];
    memcpy(b0, row0, 64);
    memcpy(b1, row1, 64);
    const Vector<uint16_t> a = vector::widen(vector::load<uint8_t>(b0)).low();
    const Vector<uint16_t> b = vector::widen(vector::load<uint8_t>(b1)).low();
    return vector::reinterpret<int16_t>(a) * w0 + vector::reinterpret<int16_t>(b) * w1;
}

[[gnu::always_inline]] void store_float_tail(float * dst, Vector<float> v, int count) {
    alignas(128) float buf[32];
    vector::store(buf, v);
    memcpy(dst, buf, static_cast<size_t>(count) * sizeof(float));
}

struct alignas(128) ImageScaling {
    alignas(128) uint8_t l0_sat[3 * cnn_int8::kBiasBlockBytes];
    alignas(128) uint8_t kp0_sat[2 * cnn_int8::kBiasBlockBytes];
    Vector<float> l3_skip_u;
    Vector<float> l3_skip_v;
};

struct GraphValues {
    LayerWeights model;
    int height;
    int width;
    int max_keypoints;
    float threshold;
    const uint8_t * image;
    Features * features;
    float * keypoints;
    float * scores;
    _Float16 * descriptors;
    uint32_t * count;
};

struct GraphLayout {
    static constexpr GraphValues planned() {
        return GraphValues{{}, 480, 640, 1024, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }
};

constexpr size_t cell_count(const GraphValues & a) {
    return static_cast<size_t>(a.height / 8) * (a.width / 8);
}

constexpr size_t band_capacity(const GraphValues & a) {
    return static_cast<size_t>(a.height) * a.width / 16;
}

struct BandSums : schedule::Tensor<ImageSums, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct Scaling : schedule::Tensor<ImageScaling, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct Block2Input : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphValues & a) {
        return cnn_int8::native_map_bytes(a.height / 4, a.width / 4, 32);
    }
};

struct X3 : schedule::Tensor<uint8_t> {
    static constexpr bool kAnchor = true;
    static constexpr size_t bytes(const GraphValues & a) {
        return cnn_int8::native_map_bytes(a.height / 8, a.width / 8, 64);
    }
};

struct X4 : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphValues & a) {
        return static_cast<size_t>(a.height / 16) * (a.width / 16) * 64 + 256;
    }
};

struct X5 : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphValues & a) {
        return static_cast<size_t>(a.height / 32) * (a.width / 32) * 64 + 256;
    }
};

struct DescriptorMap : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphValues & a) {
        return (cell_count(a) + kMapSlackPixels) * 64 * sizeof(float);
    }
};

struct Logits : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphValues & a) {
        return (cell_count(a) + kMapSlackPixels) * kLogitColumns * sizeof(float);
    }
};

struct Heatmap : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphValues & a) {
        return static_cast<size_t>(a.height) * cell_heatmap::stride(a.width) * sizeof(float);
    }
};

struct Reliability : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return (cell_count(a) + 32) * sizeof(float); }
};

struct ColumnTaps : schedule::Tensor<SampleTaps, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return static_cast<size_t>(a.width) * sizeof(SampleTaps); }
};

struct RowTaps : schedule::Tensor<SampleTaps, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return static_cast<size_t>(a.height) * sizeof(SampleTaps); }
};

struct RowValues : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) {
        return static_cast<size_t>(kBands) * cell_heatmap::stride(a.width) * sizeof(float);
    }
};

struct BandScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return kBands * band_capacity(a) * sizeof(float); }
};

struct BandPositions : schedule::Tensor<int32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return kBands * band_capacity(a) * sizeof(int32_t); }
};

struct CandidateScores : BandScores {};
struct CandidatePositions : BandPositions {};
struct ScratchScores : BandScores {};
struct ScratchPositions : BandPositions {};

struct CandidateCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct SortedBands : schedule::Tensor<score_sort::SortedBand, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct SelectedCount : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct Keypoints {
    using Element = float;
    static float * address(const GraphValues & a) { return a.features->keypoints.get(); }
};

struct Descriptors {
    using Element = _Float16;
    static _Float16 * address(const GraphValues & a) { return a.features->descriptors.get(); }
};

using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

template <class... Edges>
using With = schedule::Placed<GraphValues, Edges...>;

struct ImageArrival {
    static void run(const GraphValues & a) {
        runtime::invalidate_host_input(a.image, static_cast<size_t>(a.height) * a.width);
    }
};

using SumUses = With<Writes<BandSums>>;

struct SumBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const SumUses & a, schedule::Unit unit) {
        sum_image_band(a.image, a.height, a.width, unit.index, a.write<BandSums>());
    }
};

using SumSchedule = schedule::WorkerPipeline<SumUses, SumBands, schedule::FixedUnits<kBands>>;

struct ScalingSetup {
    static void run(const With<Reads<BandSums>, Writes<Scaling>> & a) {
        const ImageNormalization norm = image_normalization(*a.read<BandSums>(), a.height, a.width);
        ImageScaling & scaling = *a.write<Scaling>();
        const Vector<float> mean_v = Vector<float>::splat(norm.mean);
        const Vector<float> inv_std_v = Vector<float>::splat(norm.inverse_std);

        {
            const uint8_t * tail = a.model.part<uint8_t>(tensor::kBlock1Layer0) + 2 * cnn_int8::kTileBytes;
            const Vector<float> k = vector::load_unaligned<float>(tail);
            const Vector<float> beta = vector::load_unaligned<float>(tail + 128);
            const Vector<float> m_eff = k * inv_std_v;
            Vector<float> m_arr[3];
            Vector<float> b_arr[3];
            for (int rc = 0; rc < 3; ++rc) {
                const Vector<int32_t> ts = vector::load_unaligned<int32_t>(tail + 256 + 128 * rc);
                m_arr[rc] = m_eff;
                b_arr[rc] = beta - (mean_v * to_float(ts)) * m_eff;
            }
            cnn_int8::encode_saturated_output_blocks<3>(m_arr, b_arr, scaling.l0_sat);
        }

        {
            const auto * skip = a.model.part<float>(tensor::kBlock1Skip);
            const Vector<float> w16 = vector::load_unaligned<float>(skip);
            const Vector<float> w = vector::load_unaligned<float>(skip + 32);
            const Vector<float> b = vector::load_unaligned<float>(skip + 64);
            const Vector<float> inv_s = vector::load_unaligned<float>(skip + 96);
            scaling.l3_skip_u = (w16 * inv_std_v) * inv_s;
            scaling.l3_skip_v = (b - (w * mean_v) * inv_std_v) * inv_s + 1152.5f;
        }

        {
            const uint8_t * tail = a.model.part<uint8_t>(tensor::kKeypointLayer0) + 6 * cnn_int8::kTileBytes;
            Vector<float> m_arr[2];
            Vector<float> b_arr[2];
            for (int cb = 0; cb < 2; ++cb) {
                const Vector<float> k = vector::load_unaligned<float>(tail + 128 * cb);
                const Vector<float> beta = vector::load_unaligned<float>(tail + 256 + 128 * cb);
                const Vector<int32_t> ts = vector::load_unaligned<int32_t>(tail + 512 + 128 * cb);
                const Vector<float> m_eff = k * inv_std_v;
                m_arr[cb] = m_eff;
                b_arr[cb] = beta - (mean_v * to_float(ts)) * m_eff;
            }
            cnn_int8::encode_saturated_output_blocks<2>(m_arr, b_arr, scaling.kp0_sat);
        }
    }
};

struct Block2InputPort {
    using Element = uint8_t;
};
struct X3Port {
    using Element = uint8_t;
};
struct X4Port {
    using Element = uint8_t;
};
struct X5Port {
    using Element = uint8_t;
};
struct DescriptorPort {
    using Element = float;
};
struct ReliabilityPort {
    using Element = float;
};
struct LogitsPort {
    using Element = float;
};

struct Block1Values : cnn::StripValues<4> {
    const uint8_t * image;
    const ImageScaling * scaling;
};

using Block1Uses = schedule::Placed<Block1Values, Writes<Block2InputPort>>;

struct B1L0PackBuf : cnn::StripPacked<1, 1, 2, 3, 4> {};
struct B1L0OutBuf : cnn::StripPackedRows<1, 1, 2, 4, 4> {};
struct B1L1OutBuf : cnn::Strip<32, 2, 3, 2, 2> {};
struct B1L2InBuf : cnn::StripPackedRows<1, 2, 2, 4, 2> {};
struct B1L2OutBuf : cnn::Strip<32, 2, 3, 2, 2> {};
struct B1L3InBuf : cnn::StripPackedRows<1, 2, 4, 4, 2> {};
struct B1L3OutBuf : cnn::Strip<32, 4, 3, 4, 1> {};

struct B1L0Pack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const Block1Uses & a) { return B1L0PackBuf::units(a); }
    static void run(const Block1Uses & a, schedule::Unit u, schedule::Out<B1L0PackBuf> out) {
        const int y0 = u.index * B1L0PackBuf::unit_rows(a);
        const int rows = B1L0PackBuf::rows_at(a, u.index);
        const size_t row_vecs = B1L0PackBuf::row_bytes(a) / kVectorBytes;
        auto * dst = vector::vectors(out.data);
        if (a.height * a.width > 512 * 1024) {
            vector::prefetch_to_l2(a.image + static_cast<size_t>(y0) * a.width, a.width, a.width, rows);
        }
        for (int ry = 0; ry < rows; ry += 4) {
            cnn_int8::pack_single_channel_s2_4rows(a.image, a.height, a.width, a.width, y0 + ry,
                                                   dst + static_cast<size_t>(ry) * row_vecs, row_vecs);
        }
    }
};

struct B1L0Mul {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static int units(const Block1Uses & a) { return B1L0OutBuf::units(a); }
    static void run(const Block1Uses & a, schedule::Unit u, schedule::In<B1L0PackBuf> in,
                    schedule::Resident<cnn::Kernel<0, 1, 1>> filter, schedule::Shared<cnn::Bias<0, 3>> bias,
                    schedule::Out<B1L0OutBuf> out) {
        const int y0 = u.index * B1L0OutBuf::unit_rows(a);
        const int rows = B1L0OutBuf::rows_at(a, u.index);
        const int segs = B1L0OutBuf::segments(a);
        const int out_quads = cnn_int8::row_quads_of(a.width / 2);
        const size_t row_bytes = B1L0OutBuf::row_bytes(a);
        const size_t row_vecs = row_bytes / kVectorBytes;
        const bool has_top = y0 == 0;
        const bool has_bot = y0 + rows == a.height;
        const int mid_start = has_top ? 1 : 0;
        const int mid_end = has_bot ? rows - 1 : rows;
        if (has_top) {
            cnn_int8::multiply_single_tile_stream(in.data, filter.data, bias.data, out.data, segs);
        }
        if (mid_start < mid_end) {
            const size_t off = static_cast<size_t>(mid_start) * row_bytes;
            cnn_int8::multiply_single_tile_stream(in.data + off, filter.data, bias.data + cnn_int8::kBiasBlockBytes,
                                                  out.data + off, (mid_end - mid_start) * segs);
        }
        if (has_bot) {
            const size_t off = static_cast<size_t>(rows - 1) * row_bytes;
            cnn_int8::multiply_single_tile_stream(in.data + off, filter.data, bias.data + 2 * cnn_int8::kBiasBlockBytes,
                                                  out.data + off, segs);
        }
        cnn_int8::patch_4ch_s2_rows_borders(vector::vectors(out.data), row_vecs, rows, out_quads);
    }
};

struct B1L3SkipStore {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static bool valid(const Block1Uses & a) { return a.write<Block2InputPort>() != nullptr; }
    static int units(const Block1Uses & a) { return B1L3OutBuf::units(a); }

    template <bool kGe128>
    [[gnu::always_inline]] static void run_body(const Block1Uses & a, schedule::Unit u,
                                                const Vector<uint8_t> * __restrict src) {
        const int y0 = u.index * a.strip_rows;
        const int rows = B1L3OutBuf::rows_at(a, u.index);
        const int img_w = a.width;
        const int out_w = img_w / 4;
        const int row_quads = cnn_int8::row_quads_of(out_w);
        const size_t src_row_vecs = B1L3OutBuf::row_bytes(a) / kVectorBytes;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Vector<float> u_vec = a.scaling->l3_skip_u;
        const Vector<float> v_vec = a.scaling->l3_skip_v;
        const Vector<int16_t> offset_1024 = Vector<int16_t>::splat(1024);
        auto * dst = vector::vectors(cnn_int8::align_tile_pointer(a.write<Block2InputPort>()));
        const int chunks = (out_w + 31) / 32;

        for (int ry = 0; ry < rows; ++ry) {
            const int y = y0 + ry;
            const uint8_t * img_rows = a.image + static_cast<size_t>(4 * y) * img_w;
            const Vector<uint8_t> * in_row = src + static_cast<size_t>(ry) * src_row_vecs;
            Vector<uint8_t> * out_row = dst + static_cast<size_t>(y) * row_quads;
            for (int chunk = 0; chunk < chunks; ++chunk) {
                const int x = 128 * chunk;
                Vector<int32_t> block_sums = Vector<int32_t>::zero();
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const uint8_t * row_p = img_rows + static_cast<size_t>(r) * img_w;
                    const Vector<uint8_t> v = kGe128 ? cnn_int8::load_row_chunk_ge128(row_p, x, img_w, zero)
                                                     : cnn_int8::load_row_chunk_small(row_p, x, img_w, zero);
                    block_sums = dot_product_accumulate_scalar(block_sums, v, kOnes);
                }
                const Vector<float> sum_f = to_float(block_sums);
                const int q0 = 8 * chunk;
                const int rem_q = row_quads - q0 < 8 ? row_quads - q0 : 8;
                for (int lq = 0; lq < rem_q; ++lq) {
                    const int p0 = 4 * lq;
                    const Vector<uint8_t> x1_hwc = tile::int8::unpack_saturated_quad(in_row[q0 + lq]);
                    const VectorPair<uint16_t> x1_w = vector::widen(x1_hwc);
                    Vector<int32_t> sk[4];
#pragma clang loop unroll(full)
                    for (int p = 0; p < 4; ++p) {
                        const Vector<float> s{Q6_V_vsplat_R(Q6_R_vextract_VR(sum_f.bits, 4 * (p0 + p)))};
                        sk[p] = truncate_to_int32(s * u_vec + v_vec);
                    }
                    const Vector<int16_t> sk01 = subtract_saturate(pack_to_int16_saturating(sk[1], sk[0]), offset_1024);
                    const Vector<int16_t> sk23 = subtract_saturate(pack_to_int16_saturating(sk[3], sk[2]), offset_1024);
                    const Vector<int16_t> s01 = add_saturate(vector::reinterpret<int16_t>(x1_w.low()), sk01);
                    const Vector<int16_t> s23 = add_saturate(vector::reinterpret<int16_t>(x1_w.high()), sk23);
                    out_row[q0 + lq] = cnn_int8::pack_native_quad_from_hwc(pack_to_uint8_saturating(s23, s01));
                }
            }
        }
    }

    [[gnu::noinline]] static void run_narrow(const Block1Uses & a, schedule::Unit u,
                                             const Vector<uint8_t> * __restrict src) {
        run_body<false>(a, u, src);
    }

    static void run(const Block1Uses & a, schedule::Unit u, schedule::In<B1L3OutBuf> in) {
        const auto * src = vector::vectors(in.data);
        if (a.width >= 128)
            run_body<true>(a, u, src);
        else
            run_narrow(a, u, src);
    }
};

using B1L1Mul = cnn::Multiply3RowStrip<Block1Uses, 1, B1L0OutBuf, B1L1OutBuf, 2>;
using B1L2Pack = cnn::PackRowH3<Block1Uses, B1L1OutBuf, B1L2InBuf, 1, true>;
using B1L2Mul = cnn::Multiply3RowStrip<Block1Uses, 2, B1L2InBuf, B1L2OutBuf, 1>;
using B1L3Pack = cnn::PackRowH3<Block1Uses, B1L2OutBuf, B1L3InBuf, 2, true>;
using B1L3Mul = cnn::Multiply3RowStrip<Block1Uses, 3, B1L3InBuf, B1L3OutBuf, 2>;

using Block1Schedule = cnn::StripGraph<
    Block1Uses, 4, 3, schedule::Node<B1L0Pack, schedule::OnWorkers<0>, schedule::Boost<100, B1L0Mul, 2>>,
    schedule::Node<B1L0Mul, schedule::OnDriver<0>>, schedule::Node<B1L1Mul, schedule::OnDriver<1>>,
    schedule::Node<B1L2Pack, schedule::OnWorkers<2>, schedule::Boost<99, B1L2Mul, 2>>,
    schedule::Node<B1L2Mul, schedule::OnDriver<2>>,
    schedule::Node<B1L3Pack, schedule::OnWorkers<4>, schedule::Boost<98, B1L3Mul, 2>>,
    schedule::Node<B1L3Mul, schedule::OnDriver<3>>, schedule::Node<B1L3SkipStore, schedule::OnWorkers<6>>>;

struct Block1Of {
    static Block1Values plan(const GraphValues & a) {
        const int r1 = a.width <= 1920 ? 2 : 1;
        return {{a.height, a.width, r1, {}}, nullptr, nullptr};
    }
    static Block1Values of(const With<Reads<Scaling>> & a) {
        const int r1 = a.width <= 1920 ? 2 : 1;
        const ImageScaling * scaling = a.read<Scaling>();
        return {{a.height,
                 a.width,
                 r1,
                 {{{a.model.part<uint8_t>(tensor::kBlock1Layer0), scaling->l0_sat},
                   cnn_weights(a.model, tensor::kBlock1Layer1, tensor::kBlock1Layer1Output),
                   cnn_weights(a.model, tensor::kBlock1Layer2, tensor::kBlock1Layer2Output),
                   cnn_weights(a.model, tensor::kBlock1Layer3, tensor::kBlock1Layer3Output)}}},
                a.image,
                scaling};
    }
};

using Block23Values = cnn::StripValues<5>;
using Block23Uses = schedule::Placed<Block23Values, Reads<Block2InputPort>, Writes<X3Port>>;

struct B20InBuf : cnn::StripPackedRows<3, 1, 1, 4, 2> {};
struct B20OutBuf : cnn::Strip<32, 1, 3, 1, 2> {};
struct B21InBuf : cnn::StripPackedRows<3, 1, 1, 4, 2> {};
struct B21OutBuf : cnn::Strip<32, 1, 3, 1, 2> {};
struct B30InBuf : cnn::StripPackedRows<3, 1, 2, 4, 2> {};
struct B30OutBuf : cnn::Strip<64, 2, 3, 2, 1> {};
struct B31InBuf : cnn::StripPackedRows<6, 2, 2, 4, 1> {};
struct B31OutBuf : cnn::StripPacked<2, 2, 2, 1, 1> {};
struct X3StripBuf : cnn::Strip<64, 2, 3, 2, 1> {};

using B20Pack = cnn::PackMapRowH3<Block23Uses, Block2InputPort, 32, B20InBuf, 1, 128>;
using B20Mul = cnn::Multiply3RowStrip<Block23Uses, 0, B20InBuf, B20OutBuf, 1, 128>;
using B21Pack = cnn::PackRowH3<Block23Uses, B20OutBuf, B21InBuf, 1>;
using B21Mul = cnn::Multiply3RowStrip<Block23Uses, 1, B21InBuf, B21OutBuf, 1>;
using B30Pack = cnn::PackRowH3<Block23Uses, B21OutBuf, B30InBuf, 2>;
using B30Mul = cnn::Multiply3RowStrip<Block23Uses, 2, B30InBuf, B30OutBuf, 2>;
using B31Pack = cnn::PackRowH3<Block23Uses, B30OutBuf, B31InBuf, 1>;
using B31Mul = cnn::Multiply3RowStrip<Block23Uses, 3, B31InBuf, B31OutBuf, 1>;
using B32Mul = cnn::MultiplyStrip<Block23Uses, 4, B31OutBuf, X3StripBuf>;
using B312Driver = schedule::Fuse<B31Mul, B32Mul>;
using X3Store = cnn::StoreStripMap<Block23Uses, X3StripBuf, X3Port>;

using Block23Schedule =
    cnn::StripGraph<Block23Uses, 2, 3, schedule::Node<B20Pack, schedule::OnWorkers<0>, schedule::Boost<100, B20Mul, 2>>,
                    schedule::Node<B20Mul, schedule::OnDriver<0>>,
                    schedule::Node<B21Pack, schedule::OnWorkers<2>, schedule::Boost<99, B21Mul, 2>>,
                    schedule::Node<B21Mul, schedule::OnDriver<1>>,
                    schedule::Node<B30Pack, schedule::OnWorkers<4>, schedule::Boost<98, B30Mul, 2>>,
                    schedule::Node<B30Mul, schedule::OnDriver<2>>,
                    schedule::Node<B31Pack, schedule::OnWorkers<6>, schedule::Boost<97, B312Driver, 2>>,
                    schedule::Node<B312Driver, schedule::OnDriver<3>>, schedule::Node<X3Store, schedule::OnWorkers<8>>>;

struct Block23Of {
    static Block23Values of(const GraphValues & a) {
        const int r3 = a.width > 1600 ? 1 : a.height <= 256 ? 2 : a.width <= 640 ? 4 : 2;
        return {a.height / 4,
                a.width / 4,
                r3,
                {cnn_weights(a.model, tensor::kBlock2Layer0, tensor::kBlock2Layer0Output),
                 cnn_weights(a.model, tensor::kBlock2Layer1, tensor::kBlock2Layer1Output),
                 cnn_weights(a.model, tensor::kBlock3Layer0, tensor::kBlock3Layer0Output),
                 cnn_weights(a.model, tensor::kBlock3Layer1, tensor::kBlock3Layer1Output),
                 cnn_weights(a.model, tensor::kBlock3Layer2, tensor::kBlock3Layer2Output)}};
    }
};

using Block45Values = cnn::StripValues<7>;
using Block45Uses = schedule::Placed<Block45Values, Reads<X3Port>, Writes<X4Port>, Writes<X5Port>>;

struct B40InBuf : cnn::StripPackedRows<6, 1, 2, 4, 4> {};
struct B40OutBuf : cnn::Strip<64, 2, 3, 2, 2> {};
struct B41InBuf : cnn::StripPackedRows<6, 2, 2, 4, 2> {};
struct B41OutBuf : cnn::Strip<64, 2, 3, 2, 2> {};
struct B42InBuf : cnn::StripPackedRows<6, 2, 2, 4, 2> {};
struct X4StripBuf : cnn::Strip<64, 2, 3, 2, 2> {};
struct B50InBuf : cnn::StripPackedRows<6, 2, 4, 4, 2> {};
struct B50OutBuf : cnn::Strip<128, 4, 3, 4, 1> {};
struct B51InBuf : cnn::StripPackedRows<12, 4, 4, 4, 1> {};
struct B51OutBuf : cnn::Strip<128, 4, 3, 4, 1> {};
struct B52InBuf : cnn::StripPackedRows<12, 4, 4, 4, 1> {};
struct B52OutBuf : cnn::StripPacked<4, 4, 4, 1, 1> {};
struct X5StripBuf : cnn::Strip<64, 4, 3, 4, 1> {};

using B40Pack = cnn::PackMapRowH3<Block45Uses, X3Port, 64, B40InBuf, 2>;
using B40Mul = cnn::Multiply3RowStrip<Block45Uses, 0, B40InBuf, B40OutBuf, 2>;
using B41Pack = cnn::PackRowH3<Block45Uses, B40OutBuf, B41InBuf, 1>;
using B41Mul = cnn::Multiply3RowStrip<Block45Uses, 1, B41InBuf, B41OutBuf, 1>;
using B42Pack = cnn::PackRowH3<Block45Uses, B41OutBuf, B42InBuf, 1>;
using B42Mul = cnn::Multiply3RowStrip<Block45Uses, 2, B42InBuf, X4StripBuf, 1>;
using X4Write = cnn::WriteStripHwc<Block45Uses, X4StripBuf, X4Port>;
using B50Pack = cnn::PackRowH3<Block45Uses, X4StripBuf, B50InBuf, 2>;
using B50Mul = cnn::Multiply3RowStrip<Block45Uses, 3, B50InBuf, B50OutBuf, 2>;
using B51Pack = cnn::PackRowH3<Block45Uses, B50OutBuf, B51InBuf, 1>;
using B51Mul = cnn::Multiply3RowStrip<Block45Uses, 4, B51InBuf, B51OutBuf, 1>;
using B52Pack = cnn::PackRowH3<Block45Uses, B51OutBuf, B52InBuf, 1>;
using B52Mul = cnn::Multiply3RowStrip<Block45Uses, 5, B52InBuf, B52OutBuf, 1>;
using B53Mul = cnn::MultiplyStrip<Block45Uses, 6, B52OutBuf, X5StripBuf>;
using B523Driver = schedule::Fuse<B52Mul, B53Mul>;
using X5Write = cnn::WriteStripHwc<Block45Uses, X5StripBuf, X5Port>;

using Block45Schedule =
    cnn::StripGraph<Block45Uses, 4, 3, schedule::Node<B40Pack, schedule::OnWorkers<0>, schedule::Boost<100, B40Mul, 2>>,
                    schedule::Node<B40Mul, schedule::OnDriver<0>>,
                    schedule::Node<B41Pack, schedule::OnWorkers<2>, schedule::Boost<99, B41Mul, 2>>,
                    schedule::Node<B41Mul, schedule::OnDriver<1>>,
                    schedule::Node<B42Pack, schedule::OnWorkers<4>, schedule::Boost<98, B42Mul, 2>>,
                    schedule::Node<B42Mul, schedule::OnDriver<2>>, schedule::Node<X4Write, schedule::OnWorkers<6>>,
                    schedule::Node<B50Pack, schedule::OnWorkers<5>, schedule::Boost<97, B50Mul, 2>>,
                    schedule::Node<B50Mul, schedule::OnDriver<3>>,
                    schedule::Node<B51Pack, schedule::OnWorkers<8>, schedule::Boost<96, B51Mul, 2>>,
                    schedule::Node<B51Mul, schedule::OnDriver<4>>,
                    schedule::Node<B52Pack, schedule::OnWorkers<10>, schedule::Boost<95, B523Driver, 2>>,
                    schedule::Node<B523Driver, schedule::OnDriver<5>>,
                    schedule::Node<X5Write, schedule::OnWorkers<12>>>;

struct Block45Of {
    static Block45Values of(const GraphValues & a) {
        const int r5 = a.width > 1920 ? 1 : a.height <= 256 ? 1 : a.width <= 480 ? 4 : a.width <= 640 ? 3 : 2;
        return {a.height / 8,
                a.width / 8,
                r5,
                {cnn_weights(a.model, tensor::kBlock4Layer0, tensor::kBlock4Layer0Output),
                 cnn_weights(a.model, tensor::kBlock4Layer1, tensor::kBlock4Layer1Output),
                 cnn_weights(a.model, tensor::kBlock4Layer2, tensor::kBlock4Layer2Output),
                 cnn_weights(a.model, tensor::kBlock5Layer0, tensor::kBlock5Layer0Output),
                 cnn_weights(a.model, tensor::kBlock5Layer1, tensor::kBlock5Layer1Output),
                 cnn_weights(a.model, tensor::kBlock5Layer2, tensor::kBlock5Layer2Output),
                 cnn_weights(a.model, tensor::kBlock5Layer3, tensor::kBlock5Layer3Output)}};
    }
};

struct FusionDescHeatmapValues : cnn::StripValues<6> {
    const float * fusion_scales;
};

using FusionDescHeatmapUses = schedule::Placed<FusionDescHeatmapValues, Reads<X3Port>, Reads<X4Port>, Reads<X5Port>,
                                               Writes<DescriptorPort>, Writes<ReliabilityPort>>;

struct F0RawBuf : cnn::Strip<64, 1, 3> {};
struct F0InBuf : cnn::StripPackedRows<6, 1, 1, 4> {};
struct F0OutBuf : cnn::Strip<64, 1, 3> {};
struct F1InBuf : cnn::StripPackedRows<6, 1, 1, 4> {};
struct F1OutBuf : cnn::StripPacked<2, 1, 1, 1> {};
struct F2SumsBuf : cnn::StripScores<64, 1, 2, 3> {};
struct Hm0InBuf : cnn::StripPacked<2, 1, 1, 3> {};
struct Hm0OutBuf : cnn::StripPacked<2, 1, 1, 1> {};
struct Hm1OutBuf : cnn::StripPacked<2, 1, 1, 1> {};
struct Hm2SumsBuf : cnn::StripScores<32, 1, 5, 3> {};

struct FusionMake {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static bool valid(const FusionDescHeatmapUses & a) {
        return a.read<X3Port>() != nullptr && a.read<X4Port>() != nullptr && a.read<X5Port>() != nullptr;
    }
    static int units(const FusionDescHeatmapUses & a) { return F0RawBuf::units(a); }

    static void run(const FusionDescHeatmapUses & a, schedule::Unit u, schedule::Out<F0RawBuf> out) {
        const int h8 = a.height;
        const int w8 = a.width;
        const int h4 = h8 >> 1;
        const int w4 = w8 >> 1;
        const int h5 = h8 >> 2;
        const int w5 = w8 >> 2;
        const int y0 = u.index * a.strip_rows;
        const int rows = F0RawBuf::rows_at(a, u.index);
        const int row_quads = cnn_int8::row_quads_of(w8);
        const size_t x3_plane = static_cast<size_t>(cnn_int8::plane_quads_of(h8, w8));
        const size_t dst_row_vecs = F0RawBuf::row_bytes(a) / kVectorBytes;
        const size_t dst_block_vecs = F0RawBuf::block_stride(a) / kVectorBytes;
        const auto * x3_base = vector::vectors(cnn_int8::align_tile_pointer(a.read<X3Port>()));
        const uint8_t * x4_base = a.read<X4Port>();
        const uint8_t * x5_base = a.read<X5Port>();
        auto * dst = vector::vectors(out.data);
        const float * sc = a.fusion_scales;
        const Vector<float> half = Vector<float>::splat(0.5f);
        const Vector<float> scale_16 = Vector<float>::splat(1.0f / 16.0f);
        const Vector<float> scale_64 = Vector<float>::splat(1.0f / 64.0f);
        const Vector<int16_t> w3 = Vector<int16_t>::splat(3);
        const Vector<int16_t> w5_v = Vector<int16_t>::splat(5);
        const Vector<int16_t> w7 = Vector<int16_t>::splat(7);

        for (int ry = 0; ry < rows; ++ry) {
            const int y = y0 + ry;
            int r4_0 = 0;
            int r4_1 = 0;
            int wy4_0 = 4;
            int wy4_1 = 0;
            if (y == h8 - 1) {
                r4_0 = h4 - 1;
                r4_1 = h4 - 1;
            } else if (y > 0) {
                r4_0 = (y - 1) >> 1;
                r4_1 = r4_0 + 1;
                wy4_0 = (y & 1) ? 3 : 1;
                wy4_1 = 4 - wy4_0;
            }
            int r5_0 = 0;
            int r5_1 = 0;
            int wy5_0 = 8;
            int wy5_1 = 0;
            if (y >= h8 - 2) {
                r5_0 = h5 - 1;
                r5_1 = h5 - 1;
            } else if (y >= 2) {
                const int t = y - 2;
                r5_0 = t >> 2;
                r5_1 = r5_0 + 1;
                wy5_1 = 2 * (t & 3) + 1;
                wy5_0 = 8 - wy5_1;
            }
            const Vector<int16_t> wy4_0v = Vector<int16_t>::splat(wy4_0);
            const Vector<int16_t> wy4_1v = Vector<int16_t>::splat(wy4_1);
            const Vector<int16_t> wy5_0v = Vector<int16_t>::splat(wy5_0);
            const Vector<int16_t> wy5_1v = Vector<int16_t>::splat(wy5_1);
            const uint8_t * x4_r0 = x4_base + static_cast<size_t>(r4_0) * w4 * 64;
            const uint8_t * x4_r1 = x4_base + static_cast<size_t>(r4_1) * w4 * 64;
            const uint8_t * x5_r0 = x5_base + static_cast<size_t>(r5_0) * w5 * 64;
            const uint8_t * x5_r1 = x5_base + static_cast<size_t>(r5_1) * w5 * 64;

            Vector<int16_t> v4_0;
            Vector<int16_t> v4_1;
            hwc_vertical_pair_i16(x4_r0, x4_r1, wy4_0v, wy4_1v, v4_0, v4_1);
            Vector<int16_t> v4_prev = v4_0;
            Vector<int16_t> v5_cur = hwc_vertical_i16(x5_r0, x5_r1, wy5_0v, wy5_1v);
            Vector<int16_t> v5_prev = v5_cur;

            const Vector<uint8_t> * x3_r0 = x3_base + static_cast<size_t>(y) * row_quads;
            const Vector<uint8_t> * x3_r1 = x3_r0 + x3_plane;
            Vector<uint8_t> * out0 = dst + static_cast<size_t>(ry) * dst_row_vecs;
            Vector<uint8_t> * out1 = out0 + dst_block_vecs;

            for (int q = 0; q < row_quads; ++q) {
                Vector<int16_t> v4_next0;
                Vector<int16_t> v4_next1;
                if (q + 1 < row_quads) {
                    hwc_vertical_pair_i16(x4_r0 + static_cast<size_t>(q + 1) * 128,
                                          x4_r1 + static_cast<size_t>(q + 1) * 128, wy4_0v, wy4_1v, v4_next0, v4_next1);
                } else {
                    v4_next0 = v4_1;
                    v4_next1 = v4_1;
                }
                const Vector<int16_t> v5_nxt =
                    q + 1 < w5 ? hwc_vertical_i16(x5_r0 + static_cast<size_t>(q + 1) * 64,
                                                  x5_r1 + static_cast<size_t>(q + 1) * 64, wy5_0v, wy5_1v)
                               : v5_cur;

                const Vector<int16_t> u4_h[4] = {v4_prev + v4_0 * w3, v4_0 * w3 + v4_1, v4_0 + v4_1 * w3,
                                                 v4_1 * w3 + v4_next0};
                const Vector<int16_t> u5_h[4] = {v5_prev * w3 + v5_cur * w5_v, v5_prev + v5_cur * w7,
                                                 v5_cur * w7 + v5_nxt, v5_cur * w5_v + v5_nxt * w3};

                v4_prev = v4_1;
                v4_0 = v4_next0;
                v4_1 = v4_next1;
                v5_prev = v5_cur;
                v5_cur = v5_nxt;

                const auto emit_cb = [&] [[gnu::always_inline]] (int cb, Vector<uint8_t> x3_quad,
                                                                 Vector<uint8_t> & out_quad) {
                    const Vector<float> k3 = vector::load_unaligned<float>(sc + 32 * cb);
                    const Vector<float> k4 = vector::load_unaligned<float>(sc + 64 + 32 * cb) * scale_16;
                    const Vector<float> k5 = vector::load_unaligned<float>(sc + 128 + 32 * cb) * scale_64;
                    const VectorPair<uint16_t> x3_h = vector::widen(tile::int8::unpack_saturated_quad(x3_quad));
                    const VectorPair<uint32_t> x3_01 = vector::widen(x3_h.low());
                    const VectorPair<uint32_t> x3_23 = vector::widen(x3_h.high());
                    const Vector<uint32_t> x3_p[4] = {x3_01.low(), x3_01.high(), x3_23.low(), x3_23.high()};
                    Vector<int32_t> fq[4];
#pragma clang loop unroll(full)
                    for (int p = 0; p < 4; ++p) {
                        const VectorPair<uint32_t> u4_w = vector::widen(vector::reinterpret<uint16_t>(u4_h[p]));
                        const VectorPair<uint32_t> u5_w = vector::widen(vector::reinterpret<uint16_t>(u5_h[p]));
                        const Vector<int32_t> u4_i = vector::reinterpret<int32_t>(cb == 0 ? u4_w.low() : u4_w.high());
                        const Vector<int32_t> u5_i = vector::reinterpret<int32_t>(cb == 0 ? u5_w.low() : u5_w.high());
                        const Vector<float> s =
                            to_float(vector::reinterpret<int32_t>(x3_p[p])) * k3 + to_float(u4_i) * k4;
                        fq[p] = truncate_to_int32((s + to_float(u5_i) * k5) + half);
                    }
                    const Vector<uint8_t> hwc = pack_to_uint8_saturating(pack_to_int16_saturating(fq[3], fq[2]),
                                                                         pack_to_int16_saturating(fq[1], fq[0]));
                    out_quad = cnn_int8::pack_native_quad_from_hwc(hwc);
                };

                emit_cb(0, x3_r0[q], out0[q]);
                emit_cb(1, x3_r1[q], out1[q]);
            }
        }
    }
};

struct DescAndHmQuant {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static bool valid(const FusionDescHeatmapUses & a) { return a.write<DescriptorPort>() != nullptr; }
    static int units(const FusionDescHeatmapUses & a) { return F2SumsBuf::units(a); }

    static void run(const FusionDescHeatmapUses & a, schedule::Unit u, schedule::In<F2SumsBuf> in,
                    schedule::Shared<cnn::Bias<2, 2>> bias, schedule::Out<Hm0InBuf> hm_out) {
        const int w = a.width;
        const int y0 = u.index * F2SumsBuf::unit_rows(a);
        const int rows = F2SumsBuf::rows_at(a, u.index);
        const int segs = F2SumsBuf::segments(a);
        const int row_quads = cnn_int8::row_quads_of(w);
        const auto * constants = reinterpret_cast<const Vector<float> *>(bias.data);
        const float * inv_base = a.fusion_scales + 192;
        const Vector<float> offset = Vector<float>::splat(128.5f);
        const Vector<uint8_t> pad_128 = Vector<uint8_t>::splat(128);
        const auto * src = vector::vectors(in.data);
        auto * hm_dst = vector::vectors(hm_out.data);
        float * desc_base = a.write<DescriptorPort>() + static_cast<size_t>(y0) * w * 64;

        for (int ry = 0; ry < rows; ++ry) {
            float * row_desc = desc_base + static_cast<size_t>(ry) * w * 64;
            for (int seg = 0; seg < segs; ++seg) {
                const int q0 = 16 * seg;
                const int valid_q = row_quads - q0 < 16 ? row_quads - q0 : 16;
                const Vector<uint8_t> * slice0 =
                    src + static_cast<size_t>(ry * segs + seg) * (8 * cnn_int8::kTileVectors);
                const Vector<uint8_t> * slice1 = slice0 + 4 * cnn_int8::kTileVectors;
                Vector<uint8_t> * hm0 = hm_dst + static_cast<size_t>(ry * segs + seg) * (2 * cnn_int8::kTileVectors);
                Vector<uint8_t> * hm1 = hm0 + cnn_int8::kTileVectors;

                for (int lq = 0; lq < valid_q; ++lq) {
                    const Vector<float> sc0 = constants[0];
                    const Vector<float> bi0 = constants[1];
                    const Vector<float> inv0 = vector::load_unaligned<float>(inv_base);
                    Vector<float> f0[4];
                    tile::int8::quad_sums(slice0, lq, f0);
                    Vector<int32_t> q0v[4];
#pragma clang loop unroll(full)
                    for (int p = 0; p < 4; ++p) {
                        f0[p] = f0[p] * sc0 + bi0;
                        q0v[p] = truncate_to_int32(f0[p] * inv0 + offset);
                    }
                    hm0[lq] = cnn_int8::pack_native_quad_from_hwc(pack_to_uint8_saturating(
                        pack_to_int16_saturating(q0v[3], q0v[2]), pack_to_int16_saturating(q0v[1], q0v[0])));

                    const Vector<float> sc1 = constants[2];
                    const Vector<float> bi1 = constants[3];
                    const Vector<float> inv1 = vector::load_unaligned<float>(inv_base + 32);
                    Vector<float> v1[4];
                    tile::int8::quad_sums(slice1, lq, v1);
                    Vector<int32_t> q1v[4];
                    float * px = row_desc + static_cast<size_t>(64 * seg + 4 * lq) * 64;
#pragma clang loop unroll(full)
                    for (int p = 0; p < 4; ++p) {
                        const Vector<float> f1 = v1[p] * sc1 + bi1;
                        vector::store(px + 64 * p, f0[p]);
                        vector::store(px + 64 * p + 32, f1);
                        q1v[p] = truncate_to_int32(f1 * inv1 + offset);
                    }
                    hm1[lq] = cnn_int8::pack_native_quad_from_hwc(pack_to_uint8_saturating(
                        pack_to_int16_saturating(q1v[3], q1v[2]), pack_to_int16_saturating(q1v[1], q1v[0])));
                }
                for (int lq = valid_q; lq < 16; ++lq) {
                    hm0[lq] = pad_128;
                    hm1[lq] = pad_128;
                }
            }
        }
    }
};

struct ReliabilitySigmoid {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static bool valid(const FusionDescHeatmapUses & a) { return a.write<ReliabilityPort>() != nullptr; }
    static int units(const FusionDescHeatmapUses & a) { return Hm2SumsBuf::units(a); }

    static void run(const FusionDescHeatmapUses & a, schedule::Unit u, schedule::In<Hm2SumsBuf> in,
                    schedule::Shared<cnn::Bias<5, 1>> bias) {
        const int w = a.width;
        const int y0 = u.index * a.strip_rows;
        const int rows = Hm2SumsBuf::rows_at(a, u.index);
        const int segs = Hm2SumsBuf::segments(a);
        const int row_quads = cnn_int8::row_quads_of(w);
        const int total_quads = rows * row_quads;
        const auto * constants = reinterpret_cast<const float *>(bias.data);
        const Vector<float> scale = Vector<float>::splat(constants[0]);
        const Vector<float> offset = Vector<float>::splat(constants[32]);
        const auto * src = vector::vectors(in.data);
        float * dst = a.write<ReliabilityPort>() + static_cast<size_t>(y0) * w;

        const int full_vecs = total_quads >> 3;
        const int rem_q = total_quads & 7;
        int ry = 0;
        int q = 0;
        for (int v = 0; v < full_vecs; ++v) {
            Vector<int32_t> acc = Vector<int32_t>::zero();
            for (int i = 0; i < 8; ++i) {
                const Vector<uint8_t> * seg_sums =
                    src + static_cast<size_t>(ry * segs + (q >> 4)) * (4 * cnn_int8::kTileVectors);
                acc = vector::slide_down(tile::int8::quad_sum_channel0(seg_sums, q & 15), acc, 16);
                if (++q == row_quads) {
                    q = 0;
                    ++ry;
                }
            }
            vector::store_unaligned(dst + 32 * v, vector::sigmoid(to_float(acc) * scale + offset));
        }
        if (rem_q != 0) {
            Vector<int32_t> acc = Vector<int32_t>::zero();
            for (int i = 0; i < rem_q; ++i) {
                const Vector<uint8_t> * seg_sums =
                    src + static_cast<size_t>(ry * segs + (q >> 4)) * (4 * cnn_int8::kTileVectors);
                acc = vector::slide_down(tile::int8::quad_sum_channel0(seg_sums, q & 15), acc, 16);
                if (++q == row_quads) {
                    q = 0;
                    ++ry;
                }
            }
            acc = vector::slide_down(Vector<int32_t>::zero(), acc, 16 * (8 - rem_q));
            store_float_tail(dst + 32 * full_vecs, vector::sigmoid(to_float(acc) * scale + offset), 4 * rem_q);
        }
    }
};

using F0Pack = cnn::PackRowH3<FusionDescHeatmapUses, F0RawBuf, F0InBuf, 1>;
using F0Mul = cnn::Multiply3RowStrip<FusionDescHeatmapUses, 0, F0InBuf, F0OutBuf, 1>;
using F1Pack = cnn::PackRowH3<FusionDescHeatmapUses, F0OutBuf, F1InBuf, 1>;
using F1Mul = cnn::Multiply3RowStrip<FusionDescHeatmapUses, 1, F1InBuf, F1OutBuf, 1>;
using F2Acc = cnn::AccumulateStrip<FusionDescHeatmapUses, 2, F1OutBuf, F2SumsBuf>;
using F12Driver = schedule::Fuse<F1Mul, F2Acc>;
using Hm0Mul = cnn::MultiplyStrip<FusionDescHeatmapUses, 3, Hm0InBuf, Hm0OutBuf>;
using Hm1Mul = cnn::MultiplyStrip<FusionDescHeatmapUses, 4, Hm0OutBuf, Hm1OutBuf>;
using Hm2Acc = cnn::AccumulateStrip<FusionDescHeatmapUses, 5, Hm1OutBuf, Hm2SumsBuf>;
using HmDriver = schedule::Fuse<Hm0Mul, Hm1Mul, Hm2Acc>;

using FusionDescHeatmapSchedule = cnn::StripGraph<
    FusionDescHeatmapUses, 1, 3, schedule::Node<FusionMake, schedule::OnWorkers<0>, schedule::Boost<100, F0Mul, 2>>,
    schedule::Node<F0Pack, schedule::OnWorkers<1>, schedule::Boost<99, F0Mul, 2>>,
    schedule::Node<F0Mul, schedule::OnDriver<0>>,
    schedule::Node<F1Pack, schedule::OnWorkers<3>, schedule::Boost<98, F12Driver, 2>>,
    schedule::Node<F12Driver, schedule::OnDriver<1>>,
    schedule::Node<DescAndHmQuant, schedule::OnWorkers<5>, schedule::Boost<97, HmDriver, 2>>,
    schedule::Node<HmDriver, schedule::OnDriver<2>>, schedule::Node<ReliabilitySigmoid, schedule::OnWorkers<7>>>;

struct FusionDescHeatmapOf {
    static FusionDescHeatmapValues of(const GraphValues & a) {
        const int r3 = a.width > 1600 ? 1 : a.height <= 256 ? 2 : a.width <= 640 ? 4 : 2;
        return {{a.height / 8,
                 a.width / 8,
                 r3,
                 {{cnn_weights(a.model, tensor::kFusionLayer0, tensor::kFusionLayer0Output),
                   cnn_weights(a.model, tensor::kFusionLayer1, tensor::kFusionLayer1Output),
                   cnn_weights(a.model, tensor::kFusionLayer2, tensor::kFusionLayer2Output),
                   cnn_weights(a.model, tensor::kHeatmapLayer0, tensor::kHeatmapLayer0Output),
                   cnn_weights(a.model, tensor::kHeatmapLayer1, tensor::kHeatmapLayer1Output),
                   cnn_weights(a.model, tensor::kHeatmapLayer2, tensor::kHeatmapLayer2Output)}}},
                a.model.part<float>(tensor::kFusionScales)};
    }
};

struct KeypointHeadValues : cnn::StripValues<4> {
    const uint8_t * image;
    int img_width;
};

using KeypointHeadUses = schedule::Placed<KeypointHeadValues, Writes<LogitsPort>>;

struct Kp0InBuf : cnn::StripPacked<2, 1, 1, 3> {};
struct Kp0OutBuf : cnn::StripPacked<2, 1, 1, 1> {};
struct Kp1OutBuf : cnn::StripPacked<2, 1, 1, 1> {};
struct Kp2OutBuf : cnn::StripPacked<2, 1, 1, 1> {};
struct Kp3SumsBuf : cnn::StripScores<96, 1, 3, 3> {};

struct SpaceToDepthPack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const KeypointHeadUses & a) { return Kp0InBuf::units(a); }

    template <bool kGe128>
    [[gnu::always_inline]] static void run_body(const KeypointHeadUses & a, schedule::Unit u,
                                                Vector<uint8_t> * __restrict dst) {
        const int y0 = u.index * a.strip_rows;
        const int rows = Kp0InBuf::rows_at(a, u.index);
        const int img_w = a.img_width;
        const int segs = Kp0InBuf::segments(a);
        const int chunks = (img_w + 127) / 128;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        if (a.height * 8 * img_w > 512 * 1024) {
            vector::prefetch_to_l2(a.image + static_cast<size_t>(8 * y0) * img_w, img_w, img_w, 8 * rows);
        }
        for (int ry = 0; ry < rows; ++ry) {
            const uint8_t * img_rows = a.image + static_cast<size_t>(8 * (y0 + ry)) * img_w;
            for (int chunk = 0; chunk < chunks; ++chunk) {
                const int x = 128 * chunk;
                Vector<uint8_t> r[8];
#pragma clang loop unroll(full)
                for (int k = 0; k < 8; ++k) {
                    const uint8_t * rp = img_rows + static_cast<size_t>(k) * img_w;
                    r[k] = kGe128 ? cnn_int8::load_row_chunk_ge128(rp, x, img_w, zero)
                                  : cnn_int8::load_row_chunk_small(rp, x, img_w, zero);
                }
                VectorPair<uint8_t> pairs[4];
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; ++k) pairs[k] = vector::interleave_chunks<8>(r[2 * k + 1], r[2 * k]);

                const VectorPair<uint8_t> q0_c0 = vector::interleave_chunks<16>(pairs[1].low(), pairs[0].low());
                const VectorPair<uint8_t> q0_c1 = vector::interleave_chunks<16>(pairs[3].low(), pairs[2].low());
                const VectorPair<uint8_t> q2_c0 = vector::interleave_chunks<16>(pairs[1].high(), pairs[0].high());
                const VectorPair<uint8_t> q2_c1 = vector::interleave_chunks<16>(pairs[3].high(), pairs[2].high());

                const int seg = chunk >> 2;
                const int lq0 = 4 * (chunk & 3);
                Vector<uint8_t> * seg_dst = dst + static_cast<size_t>(ry * segs + seg) * (2 * cnn_int8::kTileVectors);
                seg_dst[lq0 + 0] = cnn_int8::pack_native_quad_from_hwc(q0_c0.low());
                seg_dst[lq0 + 1] = cnn_int8::pack_native_quad_from_hwc(q0_c0.high());
                seg_dst[lq0 + 2] = cnn_int8::pack_native_quad_from_hwc(q2_c0.low());
                seg_dst[lq0 + 3] = cnn_int8::pack_native_quad_from_hwc(q2_c0.high());
                seg_dst[16 + lq0 + 0] = cnn_int8::pack_native_quad_from_hwc(q0_c1.low());
                seg_dst[16 + lq0 + 1] = cnn_int8::pack_native_quad_from_hwc(q0_c1.high());
                seg_dst[16 + lq0 + 2] = cnn_int8::pack_native_quad_from_hwc(q2_c1.low());
                seg_dst[16 + lq0 + 3] = cnn_int8::pack_native_quad_from_hwc(q2_c1.high());
            }
        }
    }

    [[gnu::noinline]] static void run_narrow(const KeypointHeadUses & a, schedule::Unit u,
                                             Vector<uint8_t> * __restrict dst) {
        run_body<false>(a, u, dst);
    }

    static void run(const KeypointHeadUses & a, schedule::Unit u, schedule::Out<Kp0InBuf> out) {
        auto * dst = vector::vectors(out.data);
        if (a.img_width >= 128)
            run_body<true>(a, u, dst);
        else
            run_narrow(a, u, dst);
    }
};

using Kp0Mul = cnn::MultiplyStrip<KeypointHeadUses, 0, Kp0InBuf, Kp0OutBuf>;
using Kp1Mul = cnn::MultiplyStrip<KeypointHeadUses, 1, Kp0OutBuf, Kp1OutBuf>;
using Kp2Mul = cnn::MultiplyStrip<KeypointHeadUses, 2, Kp1OutBuf, Kp2OutBuf>;
using Kp3Acc = cnn::AccumulateStrip<KeypointHeadUses, 3, Kp2OutBuf, Kp3SumsBuf>;
using KpDriver = schedule::Fuse<Kp0Mul, Kp1Mul, Kp2Mul, Kp3Acc>;
using Kp3Write = cnn::WriteStripFp32<KeypointHeadUses, Kp3SumsBuf, LogitsPort>;

using KeypointHeadSchedule =
    cnn::StripGraph<KeypointHeadUses, 1, 3,
                    schedule::Node<SpaceToDepthPack, schedule::OnWorkers<0>, schedule::Boost<100, KpDriver, 2>>,
                    schedule::Node<KpDriver, schedule::OnDriver<0>>, schedule::Node<Kp3Write, schedule::OnWorkers<2>>>;

struct KeypointHeadOf {
    static KeypointHeadValues plan(const GraphValues & a) {
        const int r3 = a.width > 1920 ? 1 : a.height <= 256 ? 2 : a.width <= 640 ? 4 : 2;
        return {{a.height / 8, a.width / 8, r3, {}}, nullptr, a.width};
    }
    static KeypointHeadValues of(const With<Reads<Scaling>> & a) {
        const int r3 = a.width > 1920 ? 1 : a.height <= 256 ? 2 : a.width <= 640 ? 4 : 2;
        return {{a.height / 8,
                 a.width / 8,
                 r3,
                 {{{a.model.part<uint8_t>(tensor::kKeypointLayer0), a.read<Scaling>()->kp0_sat},
                   cnn_weights(a.model, tensor::kKeypointLayer1, tensor::kKeypointLayer1Output),
                   cnn_weights(a.model, tensor::kKeypointLayer2, tensor::kKeypointLayer2Output),
                   cnn_weights(a.model, tensor::kKeypointLayer3, tensor::kKeypointLayer3Output)}}},
                a.image,
                a.width};
    }
};

struct CandidateJob {
    const float * heatmap;
    int height;
    int width;
    int stride;
    float threshold;
    const float * reliability;
    const SampleTaps * column_taps;
    const SampleTaps * row_taps;
    float * row_buffers;
    float * candidate_scores;
    int32_t * candidate_positions;
    int * candidate_counts;
    int capacity;
};

void horizontal_maxima(const Vector<float> * row, Vector<float> * out, int vectors) {
    const Vector<float> zero = Vector<float>::zero();
    for (int v = 0; v < vectors; ++v) {
        const Vector<float> previous = v > 0 ? row[v - 1] : zero;
        const Vector<float> current = row[v];
        const Vector<float> next = v + 1 < vectors ? row[v + 1] : zero;
        Vector<float> m = max(current, slide_up(current, previous, 4));
        m = max(m, slide_up(current, previous, 8));
        m = max(m, slide_down(next, current, 4));
        out[v] = max(m, slide_down(next, current, 8));
    }
}

float keypoint_score(const CandidateJob * job, int x, int y, const float * row_values) {
    const SampleTaps & column = job->column_taps[x];
    const SampleTaps & row = job->row_taps[y];

    const bool inside =
        column.nearest >= 0 && column.nearest < job->width && row.nearest >= 0 && row.nearest < job->height;
    const float nearest = !inside ? 0.0f
                          : row.nearest == y
                              ? row_values[column.nearest]
                              : job->heatmap[static_cast<size_t>(row.nearest) * job->stride + column.nearest];

    const int cell_width = job->width / 8;
    const int cell_height = job->height / 8;
    const auto value = [&](int cx, int cy) {
        return cx >= 0 && cx < cell_width && cy >= 0 && cy < cell_height
                   ? job->reliability[static_cast<size_t>(cy) * cell_width + cx]
                   : 0.0f;
    };
    const float nw = column.first_weight * row.first_weight;
    const float ne = column.second_weight * row.first_weight;
    const float sw = column.first_weight * row.second_weight;
    const float se = column.second_weight * row.second_weight;
    float bilinear = value(column.first, row.first) * nw;
    const float t1 = value(column.first + 1, row.first) * ne;
    bilinear = bilinear + t1;
    const float t2 = value(column.first, row.first + 1) * sw;
    bilinear = bilinear + t2;
    const float t3 = value(column.first + 1, row.first + 1) * se;
    bilinear = bilinear + t3;
    return nearest * bilinear;
}

void collect_candidates(const CandidateJob * job, int band, float * ring) {
    const int height = job->height;
    const int vectors = job->stride / 32;
    const int first_y = height * band / kBands;
    const int end_y = height * (band + 1) / kBands;
    const Vector<float> threshold = Vector<float>::splat(job->threshold);
    const Vector<uint32_t> lane_bits = vector::load(vector::kWordLaneBits.bits);
    const auto ring_row = [&](int y) { return vector::vectors(ring + static_cast<size_t>((y + 5) % 5) * job->stride); };
    const auto heatmap_row = [&](int y) {
        return vector::vectors(job->heatmap + static_cast<size_t>(y) * job->stride);
    };
    float * candidate_scores = job->candidate_scores + static_cast<size_t>(band) * job->capacity;
    int32_t * candidate_positions = job->candidate_positions + static_cast<size_t>(band) * job->capacity;
    int count = 0;

    for (int y = first_y - 2; y < first_y + 2; ++y) {
        if (y >= 0 && y < height) horizontal_maxima(heatmap_row(y), ring_row(y), vectors);
    }

    alignas(128) uint32_t row_masks[kMaximumSide / 32];
    float * row_buffer = job->row_buffers + static_cast<size_t>(band) * job->stride;
    auto * row_values = vector::vectors(row_buffer);
    for (int y = first_y; y < end_y; ++y) {
        if (y + 2 < height) horizontal_maxima(heatmap_row(y + 2), ring_row(y + 2), vectors);

        const Vector<float> * row = heatmap_row(y);
        Vector<uint32_t> masks = Vector<uint32_t>::zero();
        for (int v = 0; v < vectors; ++v) {
            Vector<float> maximum = Vector<float>::zero();
            for (int dy = -2; dy <= 2; ++dy) {
                if (y + dy >= 0 && y + dy < height) maximum = max(maximum, ring_row(y + dy)[v]);
            }
            const Mask local_maximum =
                (reinterpret<int32_t>(row[v]) == reinterpret<int32_t>(maximum)) & (row[v] > threshold);
            Vector<uint32_t> bits = select(local_maximum, lane_bits, Vector<uint32_t>::zero());
            bits = vector::or_to_all_lanes(bits);
            masks = slide_down(bits, masks, 4);
            row_values[v] = row[v];
            if (v % 32 == 31 || v == vectors - 1) {
                store(row_masks + v / 32 * 32, slide_down(Vector<uint32_t>::zero(), masks, 4 * (31 - v % 32)));
            }
        }

        for (int v = 0; v < vectors; ++v) {
            for (uint32_t mask = row_masks[v]; mask != 0; mask &= mask - 1) {
                const int x = 32 * v + static_cast<int>(Q6_R_ct0_R(mask));
                const float score = (x == 0 && y == 0) ? -1.0f : keypoint_score(job, x, y, row_buffer);
                if (score > 0.0f && count < job->capacity) {
                    candidate_scores[count] = score;
                    candidate_positions[count++] = (y << 16) | x;
                }
            }
        }
    }

    job->candidate_counts[band] = count;
}

void normalize_cells(float * descriptor_map, int cells, int item) {
    const int count = cells - 32 * item < 32 ? cells - 32 * item : 32;
    tile::l2_normalize_batch<2>(vector::vectors(descriptor_map + static_cast<size_t>(32 * item) * 64), count);
}

inline void cubic_coefficients(float t, float coefficients[4]) {
    constexpr float A = -0.75f;
    const auto inner = [](float x) { return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f; };
    const auto outer = [](float x) { return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A; };
    coefficients[0] = outer(t + 1.0f);
    coefficients[1] = inner(t);
    coefficients[2] = inner(1.0f - t);
    coefficients[3] = outer(1.0f - t + 1.0f);
}

struct SampleJob {
    const float * descriptor_map;
    int cell_width;
    int cell_height;
    const float * keypoints;
    int keypoint_count;
    _Float16 * descriptors;
    const SampleTaps * column_taps;
    const SampleTaps * row_taps;
};

void sample_descriptors(const SampleJob * job, int item) {
    const int first = kSampleItemKeypoints * item;
    const int count =
        job->keypoint_count - first < kSampleItemKeypoints ? job->keypoint_count - first : kSampleItemKeypoints;
    Vector<float> samples[kSampleItemKeypoints * 2];

    for (int i = 0; i < count; ++i) {
        const int k = first + i;
        const SampleTaps & column = job->column_taps[static_cast<int>(job->keypoints[2 * k])];
        const SampleTaps & row = job->row_taps[static_cast<int>(job->keypoints[2 * k + 1])];
        float column_weights[4];
        float row_weights[4];
        cubic_coefficients(column.second_weight, column_weights);
        cubic_coefficients(row.second_weight, row_weights);
        const int x0 = column.first - 1;
        const int y0 = row.first - 1;

        Vector<float> sample[2] = {Vector<float>::zero(), Vector<float>::zero()};
        for (int r = 0; r < 4; ++r) {
            Vector<float> row_sum[2] = {Vector<float>::zero(), Vector<float>::zero()};
            for (int c = 0; c < 4; ++c) {
                const int cx = x0 + c;
                const int cy = y0 + r;
                if (cx < 0 || cx >= job->cell_width || cy < 0 || cy >= job->cell_height) continue;
                const auto * cell =
                    vector::vectors(job->descriptor_map + (static_cast<size_t>(cy) * job->cell_width + cx) * 64);
                const Vector<float> weight = Vector<float>::splat(column_weights[c]);
                row_sum[0] = row_sum[0] + cell[0] * weight;
                row_sum[1] = row_sum[1] + cell[1] * weight;
            }
            const Vector<float> weight = Vector<float>::splat(row_weights[r]);
            sample[0] = sample[0] + row_sum[0] * weight;
            sample[1] = sample[1] + row_sum[1] * weight;
        }
        samples[2 * i] = sample[0];
        samples[2 * i + 1] = sample[1];
    }

    tile::l2_normalize_batch<2>(samples, count);
    for (int i = 0; i < count; ++i) {
        store_unaligned(job->descriptors + static_cast<size_t>(first + i) * 64,
                        to_float16(samples[2 * i], samples[2 * i + 1]));
    }
}

struct HeatmapOf {
    static cell_heatmap::Values of(const GraphValues & a) { return {a.height, a.width}; }
};

void fill_taps(SampleTaps * taps, int first, int end, int size) {
    for (int k = first; k < end; ++k) taps[k] = sample_taps(k, size);
}

using TapUses = With<Writes<ColumnTaps>, Writes<RowTaps>>;

struct TapBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const TapUses & a, schedule::Unit unit) {
        const int band = unit.index;
        fill_taps(a.write<ColumnTaps>(), a.width * band / kBands, a.width * (band + 1) / kBands, a.width);
        fill_taps(a.write<RowTaps>(), a.height * band / kBands, a.height * (band + 1) / kBands, a.height);
    }
};

using TapSchedule = schedule::WorkerPipeline<TapUses, TapBands, schedule::FixedUnits<kBands>>;

struct CandidateRing : schedule::Staging<float> {
    static size_t count(const GraphValues & a) { return static_cast<size_t>(5) * cell_heatmap::stride(a.width); }
};

using CandidateUses = With<Reads<Heatmap>, Reads<Reliability>, Reads<ColumnTaps>, Reads<RowTaps>, Writes<RowValues>,
                           Writes<CandidateScores>, Writes<CandidatePositions>, Writes<CandidateCounts>>;

struct CandidateBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const CandidateUses & a, schedule::Unit unit, schedule::Local<CandidateRing> ring) {
        const CandidateJob job{a.read<Heatmap>(),
                               a.height,
                               a.width,
                               cell_heatmap::stride(a.width),
                               a.threshold,
                               a.read<Reliability>(),
                               a.read<ColumnTaps>(),
                               a.read<RowTaps>(),
                               a.write<RowValues>(),
                               a.write<CandidateScores>(),
                               a.write<CandidatePositions>(),
                               a.write<CandidateCounts>(),
                               static_cast<int>(band_capacity(a))};
        collect_candidates(&job, unit.index, ring.data);
    }
};

using CandidateSchedule = schedule::WorkerPipeline<CandidateUses, CandidateBands, schedule::FixedUnits<kBands>>;

struct SortOf {
    static score_sort::SortValues of(const GraphValues & a) { return {static_cast<int>(band_capacity(a))}; }
};

struct KeypointMerge {
    static void run(
        const With<Reads<CandidateCounts>, Reads<SortedBands>, Reads<CandidateScores>, Reads<CandidatePositions>,
                   Reads<ScratchScores>, Reads<ScratchPositions>, Writes<SelectedCount>, Writes<Keypoints>> & a) {
        float * keypoints = a.write<Keypoints>();
        const int count =
            score_sort::merge_bands<kBands>(a.read<SortedBands>(), a.read<CandidateCounts>(), a.max_keypoints,
                                            [&](int index, float score, int32_t position) {
                                                keypoints[2 * index] = static_cast<float>(position & 0xffff);
                                                keypoints[2 * index + 1] = static_cast<float>(position >> 16);
                                                a.scores[index] = score;
                                            });
        memcpy(a.keypoints, keypoints, static_cast<size_t>(count) * 8);
        *a.count = static_cast<uint32_t>(count);
        *a.write<SelectedCount>() = count;
    }
};

using NormalizeUses = With<Updates<DescriptorMap>>;

struct NormalizedCells {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const GraphValues & a) { return (static_cast<int>(cell_count(a)) + 31) / 32; }
    static void run(const NormalizeUses & a, schedule::Unit unit) {
        normalize_cells(a.write<DescriptorMap>(), static_cast<int>(cell_count(a)), unit.index);
    }
};

using NormalizeSchedule = schedule::WorkerPipeline<NormalizeUses, NormalizedCells>;

using SampleUses = With<Reads<SelectedCount>, Reads<DescriptorMap>, Reads<Keypoints>, Reads<ColumnTaps>, Reads<RowTaps>,
                        Writes<Descriptors>>;

struct SampledDescriptors {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const SampleUses & a) {
        return (*a.read<SelectedCount>() + kSampleItemKeypoints - 1) / kSampleItemKeypoints;
    }
    static void run(const SampleUses & a, schedule::Unit unit) {
        const SampleJob job{a.read<DescriptorMap>(),
                            a.width / 8,
                            a.height / 8,
                            a.read<Keypoints>(),
                            *a.read<SelectedCount>(),
                            a.write<Descriptors>(),
                            a.read<ColumnTaps>(),
                            a.read<RowTaps>()};
        sample_descriptors(&job, unit.index);
    }
};

using SampleSchedule = schedule::WorkerPipeline<SampleUses, SampledDescriptors>;

struct DescriptorCopy {
    static runtime::Status run(runtime::Session & session, const With<Reads<SelectedCount>, Reads<Descriptors>> & a) {
        return copy_descriptors(session, a.features, a.descriptors, a.read<Descriptors>(), *a.read<SelectedCount>(),
                                protocol::xfeat::kDescriptorDimensions);
    }
};

using XfeatGraph = schedule::Graph<
    GraphValues, GraphLayout,
    schedule::Sequence<
        schedule::Serial<ImageArrival>, schedule::Bound<SumSchedule, schedule::Value<GraphValues>, BandSums>,
        schedule::Serial<ScalingSetup>, schedule::Bound<Block1Schedule, Block1Of, Block2Input>,
        schedule::Bound<Block23Schedule, Block23Of, Block2Input, X3>,
        schedule::Bound<Block45Schedule, Block45Of, X3, X4, X5>,
        schedule::Bound<FusionDescHeatmapSchedule, FusionDescHeatmapOf, X3, X4, X5, DescriptorMap, Reliability>,
        schedule::Bound<KeypointHeadSchedule, KeypointHeadOf, Logits>,
        schedule::Bound<cell_heatmap::Schedule, HeatmapOf, Logits, Heatmap>,
        schedule::Bound<TapSchedule, schedule::Value<GraphValues>, ColumnTaps, RowTaps>,
        schedule::Bound<CandidateSchedule, schedule::Value<GraphValues>, Heatmap, Reliability, ColumnTaps, RowTaps,
                        RowValues, CandidateScores, CandidatePositions, CandidateCounts>,
        schedule::Bound<score_sort::SortSchedule<kBands>, SortOf, CandidateScores, CandidatePositions, CandidateCounts,
                        ScratchScores, ScratchPositions, SortedBands>,
        schedule::Serial<KeypointMerge>,
        schedule::Bound<NormalizeSchedule, schedule::Value<GraphValues>, DescriptorMap>,
        schedule::Bound<SampleSchedule, schedule::Value<GraphValues>, SelectedCount, DescriptorMap, Keypoints,
                        ColumnTaps, RowTaps, Descriptors>,
        schedule::Serial<DescriptorCopy>>>;

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const int height = arguments.height;
    const int width = arguments.width;
    const int max_keypoints = arguments.max_keypoints;
    Features * features = feature_slot(session, arguments.slot);
    if (height % 32 != 0 || width % 32 != 0 || height < 64 || width < 64 || height > kMaximumSide ||
        width > kMaximumSide || max_keypoints < 1 || features == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> model =
        parts_in_model(session, arguments.references, protocol::xfeat::kReferences);
    if (!model) return std::unexpected(model.error());

    const runtime::Status status =
        prepare_features(features, max_keypoints, protocol::xfeat::kDescriptorDimensions, height, width);
    if (!status) return status;
    const GraphValues graph_values{*model,
                                   height,
                                   width,
                                   max_keypoints,
                                   arguments.threshold,
                                   arguments.image,
                                   features,
                                   arguments.keypoints,
                                   arguments.scores,
                                   arguments.descriptors,
                                   arguments.count};
    return XfeatGraph::run(use, graph_values);
}

}
