#include "dsp/models/superpoint/superpoint.h"

#include <cmath>
#include <concepts>
#include <cstring>

#include "dsp/models/feature_slots.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/cell_heatmap.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/primitives/convolution_int8.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::superpoint {
namespace {

namespace convolution = protocol::superpoint::convolution;
namespace stat = protocol::superpoint::stat;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
namespace convolution_int8 = primitives::convolution_int8;
namespace int8 = tile::int8;

constexpr int kCompactWidth = 64;
constexpr int kBorder = 4;
constexpr int kBands = runtime::kHvxThreads;
constexpr int kLocateItemKeypoints = 32;
constexpr int kRingRows = 10;

struct GraphArguments {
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
    int32_t * statistics;
    runtime::StageTimer * timer;
};

struct GraphLayout {
    static constexpr GraphArguments planned() {
        return GraphArguments{{}, 480, 640, 1024, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }
};

constexpr size_t pixel_count(const GraphArguments & a) {
    return static_cast<size_t>(a.height) * a.width;
}

constexpr size_t cell_count(const GraphArguments & a) {
    return pixel_count(a) / 64;
}

constexpr int heatmap_stride(int width) {
    return (width + 31) / 32 * 32;
}

constexpr int ring_stride(int stride) {
    return stride + 32;
}

constexpr size_t band_capacity(const GraphArguments & a) {
    return pixel_count(a) / kBands;
}

struct Image : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return pixel_count(a) + 256; }
};

template <int kDivisor, int kChannels>
struct Map : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(a.height / kDivisor) * (a.width / kDivisor) * kChannels + 4 * 256;
    }
};

struct Map1a : Map<1, 64> {};
struct Map1b : Map<2, 64> {};
struct Map2a : Map<2, 64> {};
struct Map2b : Map<4, 64> {};
struct Map3a : Map<4, 128> {};
struct Map3b : Map<8, 128> {};
struct Map4a : Map<8, 128> {};
struct Map4b : Map<8, 128> {};
struct DescriptorMap : Map<8, 256> {};

struct Logits : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) { return (cell_count(a) * 96 + 128) * sizeof(float); }
};

struct PixelMap : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(a.height) * heatmap_stride(a.width) * sizeof(float);
    }
};

struct Heatmap : PixelMap {};
struct Maxima : PixelMap {};
struct Suppressed : PixelMap {};
struct Pooled : PixelMap {};

struct CandidateScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * band_capacity(a) * sizeof(float); }
};

struct CandidateIndices : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * band_capacity(a) * sizeof(int); }
};

struct CandidateCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct CandidateRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(kBands) * heatmap_stride(a.width) * sizeof(float);
    }
};

struct GatheredScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return pixel_count(a) * sizeof(float); }
};

struct Counts {
    int keypoints;
    int cells;
};

struct SelectedCounts : schedule::Tensor<Counts, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct Keypoints {
    using Element = float;
    static float * address(const GraphArguments & a) { return a.features->keypoints.get(); }
};

struct Descriptors {
    using Element = _Float16;
    static _Float16 * address(const GraphArguments & a) { return a.features->descriptors.get(); }
};

struct Corners {
    int cells[4];
    float weights[4];
};

struct KeypointCorners : schedule::Tensor<Corners, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(a.max_keypoints) * sizeof(Corners);
    }
};

struct CellRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return cell_count(a) * sizeof(int); }
};

struct RowCells : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return cell_count(a) * sizeof(int); }
};

struct CompactRows : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) { return (cell_count(a) + kCompactWidth) * 256; }
};

struct CellDescriptors : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) {
        const size_t corner_cells = 4 * static_cast<size_t>(a.max_keypoints);
        const size_t cells = cell_count(a) < corner_cells ? cell_count(a) : corner_cells;
        return (cells + kCompactWidth - 1) / kCompactWidth * kCompactWidth * 256 * sizeof(float);
    }
};

using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

template <class... Edges>
using With = schedule::Placed<GraphArguments, Edges...>;

struct ConvolutionValues {
    int height;
    int width;
    const uint8_t * weights;
};

template <int kConvolution, int kDivisor>
struct ConvolutionOf {
    static ConvolutionValues of(const GraphArguments & graph) {
        return {graph.height / kDivisor, graph.width / kDivisor, graph.model.part<uint8_t>(kConvolution)};
    }
};

struct CompactConvolution {
    static ConvolutionValues of(const With<Reads<SelectedCounts>> & graph) {
        return {(graph.read<SelectedCounts>()->cells + kCompactWidth - 1) / kCompactWidth, kCompactWidth,
                graph.model.part<uint8_t>(convolution::kDescriptorB)};
    }
};

struct Input {
    using Element = uint8_t;
};
struct Output {
    using Element = uint8_t;
};
struct RowsOutput {
    using Element = float;
};

using CodesUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<Output>>;
using RowsUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<RowsOutput>>;

template <class S>
struct Between : S {
    static const uint8_t * input(const CodesUses & a) { return a.read<Input>(); }
    static const uint8_t * input(const RowsUses & a) { return a.read<Input>(); }
    static int height(const ConvolutionValues & a) { return a.height; }
    static int width(const ConvolutionValues & a) { return a.width; }
    static Vector<uint8_t> padding(const ConvolutionValues &, int) { return Vector<uint8_t>::zero(); }
    static const uint8_t * stream(const ConvolutionValues & a) { return a.weights; }
    static uint8_t * maps(const CodesUses & a, int cb) { return a.write<Output>() + 32 * cb; }
    static int map_stride(const ConvolutionValues &) { return S::kColumns; }
    static float * out(const RowsUses & a) { return a.write<RowsOutput>(); }
    static int out_stride(const ConvolutionValues &) { return S::kColumns; }
    static int out_columns(const ConvolutionValues &) { return S::kColumns; }
};

template <int kChannels, int kTaps, int kColumns, bool kPool, int kRowBlocks, int kStripRows = 0>
using Shape = convolution_int8::Shape<kChannels, kTaps, 1, kColumns, kPool, kRowBlocks, kStripRows>;

template <class S, int kConvolution, int kDivisor, class Source, class Maps>
using Codes =
    schedule::Bound<int8_maps::CodesEntry<CodesUses, Between<S>>, ConvolutionOf<kConvolution, kDivisor>, Source, Maps>;

using DescriptorRows = schedule::Bound<int8_maps::RowsSchedule<RowsUses, Between<Shape<256, 1, 256, false, 1>>>,
                                       CompactConvolution, CompactRows, CellDescriptors>;

template <int kStatistic>
struct Lap {
    static runtime::Status run(const GraphArguments & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct ImageCopy {
    static runtime::Status run(runtime::Session & session, const With<Writes<Image>> & a) {
        runtime::invalidate_host_input(a.image, pixel_count(a));
        return runtime::copy_memory_parallel(session, a.write<Image>(), a.image, pixel_count(a));
    }
};

using HeadUses = With<Reads<Map4b>, Writes<DescriptorMap>, Writes<Logits>>;

struct HeadA : convolution_int8::Shape<128, 9, 1, 512, false, 1> {
    static const uint8_t * input(const HeadUses & a) { return a.read<Map4b>(); }
    static int height(const GraphArguments & a) { return a.height / 8; }
    static int width(const GraphArguments & a) { return a.width / 8; }
    static Vector<uint8_t> padding(const GraphArguments &, int) { return Vector<uint8_t>::zero(); }
    static const uint8_t * stream(const GraphArguments & a) {
        return a.model.part<uint8_t>(convolution::kDetectorAndDescriptorA);
    }
    static uint8_t * descriptors(const HeadUses & a) { return a.write<DescriptorMap>(); }
};

struct HeadB : convolution_int8::Shape<256, 1, 1, 96, false, 1> {
    static int height(const GraphArguments & a) { return a.height / 8; }
    static int width(const GraphArguments & a) { return a.width / 8; }
    static const uint8_t * stream(const GraphArguments & a) { return a.model.part<uint8_t>(convolution::kDetectorB); }
    static float * out(const HeadUses & a) { return a.write<Logits>(); }
    static int out_stride(const GraphArguments &) { return 96; }
    static int out_columns(const GraphArguments &) { return 96; }
};

using HeadTiles = convolution_int8::RasterTiles<HeadA>;
using DetectorTiles = convolution_int8::RasterTiles<HeadB>;

template <class L, class A>
concept DescriptorLayout = convolution_int8::Layout<L, A> && requires(const A & a) {
    { L::descriptors(a) } -> std::convertible_to<uint8_t *>;
};

template <class A, DescriptorLayout<A> L>
struct HeadWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using Codes = convolution_int8::LinearCodes<L>;

    static void run(const A & a, schedule::Unit unit, schedule::In<HeadTiles::Sums> sums,
                    schedule::Out<DetectorTiles::Activations> detector) {
        constexpr int kSlices = 4 * int8::kVectors;
        typename Codes::Constants constants[16];
        for (int cb = 0; cb < 16; cb++) Codes::prepare(a, cb, constants[cb]);
        uint8_t * const descriptors[8] = {L::descriptors(a),       L::descriptors(a) + 32,  L::descriptors(a) + 64,
                                          L::descriptors(a) + 96,  L::descriptors(a) + 128, L::descriptors(a) + 160,
                                          L::descriptors(a) + 192, L::descriptors(a) + 224};
        const int first = unit.index * 64;
        int quads = (L::height(a) * L::width(a) - first + 3) / 4;
        quads = quads > 16 ? 16 : quads;
        for (int quad = 0; quad < quads; quad++) {
#pragma clang loop unroll(full)
            for (int cb = 0; cb < 8; cb++) {
                Vector<float> rows[4];
                int8::quad_sums(sums.data + cb * kSlices, quad, rows);
                Codes::codes(constants[cb], rows);
                detector.data[cb * int8::kVectors + quad] = int8::line_of_rows(rows);
            }
#pragma clang loop unroll(full)
            for (int g = 0; g < 8; g += 4) {
                Vector<uint8_t> codes[4];
#pragma clang loop unroll(full)
                for (int i = 0; i < 4; i++) {
                    Vector<float> rows[4];
                    int8::quad_sums(sums.data + (8 + g + i) * kSlices, quad, rows);
                    Codes::codes(constants[8 + g + i], rows);
                    codes[i] = int8::codes_of_rows(rows);
                }
                convolution_int8::store_pixels<4, convolution_int8::StoreLayout::kWhole>(
                    codes, descriptors + g, 256, static_cast<size_t>(first + 4 * quad));
            }
        }
        for (int quad = quads; quad < 16; quad++) {
            for (int cb = 0; cb < 8; cb++) detector.data[cb * int8::kVectors + quad] = Vector<uint8_t>::zero();
        }
    }
};

using HeadsSchedule = schedule::Pipeline<
    HeadUses,
    schedule::Chain<
        schedule::Stage<convolution_int8::Im2col<HeadUses, HeadA, HeadTiles>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<convolution_int8::Multiply<HeadUses, HeadA, HeadTiles>, schedule::OnDriver<0>,
                        schedule::Ring<3>>,
        schedule::Stage<HeadWrite<HeadUses, HeadA>, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<convolution_int8::Multiply<HeadUses, HeadB, DetectorTiles>, schedule::OnDriver<1>,
                        schedule::Ring<3>>,
        schedule::Stage<convolution_int8::WriteRows<HeadUses, HeadB, DetectorTiles>, schedule::OnWorkers<2>>>,
    HeadTiles>;

struct CellRowUnits {
    static int units(const GraphArguments & a) { return a.height / 8; }
};

using HeatmapUses = With<Reads<Logits>, Writes<Heatmap>>;

struct HeatmapLayout {
    static int width(const HeatmapUses & a) { return a.width; }
    static const float * logits(const HeatmapUses & a) { return a.read<Logits>(); }
    static float * heatmap(const HeatmapUses & a) { return a.write<Heatmap>(); }
};

template <class L, class A>
concept CellSoftmaxLayout = requires(const A & a) {
    { L::width(a) } -> std::convertible_to<int>;
    { L::logits(a) } -> std::convertible_to<const float *>;
    { L::heatmap(a) } -> std::convertible_to<float *>;
};

template <class A, CellSoftmaxLayout<A> L>
struct HeatmapRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const int stride = heatmap_stride(L::width(a));
        float * heatmap = L::heatmap(a);
        if (stride > L::width(a)) {
            for (int y = 8 * unit.index; y < 8 * unit.index + 8; y++) {
                vector::vectors(heatmap + static_cast<size_t>(y) * stride)[stride / 32 - 1] = Vector<float>::zero();
            }
        }
        const CellHeatmapJob job{L::logits(a), heatmap, L::width(a) / 8, stride};
        softmax_cell_row(job, unit.index);
    }
};

using HeatmapSchedule = schedule::Pipeline<
    HeatmapUses, schedule::Chain<schedule::Stage<HeatmapRows<HeatmapUses, HeatmapLayout>, schedule::OnWorkers<0>>>,
    CellRowUnits>;

enum NmsPass : int { kInitialMaxima, kSuppression, kNewMaxima };

template <NmsPass kPass>
struct NmsMaps;

template <>
struct NmsMaps<kInitialMaxima> {
    const float * scores;
    float * maxima;
    const float * source() const { return scores; }
};

template <>
struct NmsMaps<kSuppression> {
    const float * scores;
    const float * maxima;
    float * suppressed;
    float * pooled;
    const float * source() const { return maxima; }
};

template <>
struct NmsMaps<kNewMaxima> {
    const float * suppressed;
    const float * pooled;
    float * maxima;
    const float * source() const { return suppressed; }
};

[[gnu::always_inline]] inline void horizontal_pool_step(Vector<float> * __restrict out0,
                                                        Vector<float> * __restrict out1, Vector<float> a4[2],
                                                        Vector<float> a0[2], Vector<float> a1[2], Vector<float> a2[2],
                                                        Vector<float> a3[2], Vector<float> b12[2], Vector<float> b21[2],
                                                        Vector<float> b30[2], Vector<float> b3p[2]) {
    Vector<float> b13[2];
    Vector<float> b22[2];
    Vector<float> b31[2];
    *out0 = max(slide_up(b30[0], b3p[0], 16), slide_down(a1[0], a0[0], 16));
    *out1 = max(slide_up(b30[1], b3p[1], 16), slide_down(a1[1], a0[1], 16));

    for (int r = 0; r < 2; r++) b13[r] = max(a3[r], slide_down(a4[r], a3[r], 4));
    for (int r = 0; r < 2; r++) b22[r] = max(b12[r], slide_down(b13[r], b12[r], 8));
    for (int r = 0; r < 2; r++) b31[r] = max(b21[r], slide_down(b22[r], b21[r], 16));

    for (int r = 0; r < 2; r++) {
        b3p[r] = b30[r];
        b30[r] = b31[r];
        b21[r] = b22[r];
        b12[r] = b13[r];
        a0[r] = a1[r];
        a1[r] = a2[r];
        a2[r] = a3[r];
        a3[r] = a4[r];
    }
}

[[gnu::noinline]] void pool_rows_horizontally(const Vector<float> * const * rows, Vector<float> * const * out,
                                              int vectors) {
    const Vector<float> zero = Vector<float>::zero();
    const Vector<float> * __restrict row0 = rows[0];
    const Vector<float> * __restrict row1 = rows[1];
    Vector<float> * __restrict out0 = out[0];
    Vector<float> * __restrict out1 = out[1];
    Vector<float> a0[2];
    Vector<float> a1[2];
    Vector<float> a2[2];
    Vector<float> a3[2];
    Vector<float> a4[2];
    Vector<float> b12[2];
    Vector<float> b21[2];
    Vector<float> b30[2];
    Vector<float> b3p[2];

    for (int r = 0; r < 2; r++) {
        const Vector<float> * __restrict row = r != 0 ? row1 : row0;
        a0[r] = row[0];
        a1[r] = vectors > 1 ? row[1] : Vector<float>::zero();
        a2[r] = vectors > 2 ? row[2] : Vector<float>::zero();
        a3[r] = vectors > 3 ? row[3] : Vector<float>::zero();

        const Vector<float> b1m = max(zero, slide_down(a0[r], zero, 4));
        const Vector<float> b10 = max(a0[r], slide_down(a1[r], a0[r], 4));
        const Vector<float> b11 = max(a1[r], slide_down(a2[r], a1[r], 4));
        b12[r] = max(a2[r], slide_down(a3[r], a2[r], 4));
        const Vector<float> b2m = max(b1m, slide_down(b10, b1m, 8));
        const Vector<float> b20 = max(b10, slide_down(b11, b10, 8));
        b21[r] = max(b11, slide_down(b12[r], b11, 8));
        b3p[r] = max(b2m, slide_down(b20, b2m, 16));
        b30[r] = max(b20, slide_down(b21[r], b20, 16));
    }

    int v = 0;
    for (; v + 4 < vectors; v++) {
        a4[0] = row0[v + 4];
        a4[1] = row1[v + 4];
        horizontal_pool_step(out0 + v, out1 + v, a4, a0, a1, a2, a3, b12, b21, b30, b3p);
    }
    for (; v < vectors; v++) {
        a4[0] = zero;
        a4[1] = zero;
        horizontal_pool_step(out0 + v, out1 + v, a4, a0, a1, a2, a3, b12, b21, b30, b3p);
    }
}

[[gnu::always_inline]] inline void window_maxima(const Vector<float> * const * window, const Vector<float> * last_row,
                                                 int v, int two_rows, Vector<float> * first_max,
                                                 Vector<float> * second_max) {
    const Vector<float> shared = max(max(max(window[1][v], window[2][v]), max(window[3][v], window[4][v])),
                                     max(max(window[5][v], window[6][v]), max(window[7][v], window[8][v])));
    *first_max = max(shared, window[0][v]);
    *second_max = two_rows ? max(shared, last_row[v]) : *first_max;
}

template <NmsPass kPass>
void nms_band(const NmsMaps<kPass> & maps, int height, int stride, int band, float * ring) {
    const int first_y = height * band / kBands;
    const int end_y = height * (band + 1) / kBands;
    const int vectors = stride / 32;
    const int ring_row_stride = ring_stride(stride);
    const Vector<float> zero = Vector<float>::zero();
    const Vector<float> one = Vector<float>::splat(1.0f);
    const float * source = maps.source();
    auto * zero_row = vector::vectors(ring + static_cast<size_t>(kRingRows) * ring_row_stride);
    auto * spare_row = vector::vectors(ring + static_cast<size_t>(kRingRows + 1) * ring_row_stride);
    for (int v = 0; v < ring_row_stride / 32; v++) zero_row[v] = zero;
    int next = first_y - 4 > 0 ? first_y - 4 : 0;

    for (int y = first_y; y < end_y; y += 2) {
        const int needed = y + 5 < height - 1 ? y + 5 : height - 1;
        while (next <= needed) {
            const int two = next + 1 <= needed;
            const Vector<float> * in[2] = {
                vector::vectors(source + static_cast<size_t>(next) * stride),
                two != 0 ? vector::vectors(source + static_cast<size_t>(next + 1) * stride) : zero_row};
            Vector<float> * const out[2] = {
                vector::vectors(ring + static_cast<size_t>(next % kRingRows) * ring_row_stride),
                two != 0 ? vector::vectors(ring + static_cast<size_t>((next + 1) % kRingRows) * ring_row_stride)
                         : spare_row};
            pool_rows_horizontally(in, out, vectors);
            next += two != 0 ? 2 : 1;
        }

        const Vector<float> * window[10];
        for (int r = 0; r < 10; r++) {
            window[r] = y - 4 + r >= 0 && y - 4 + r < height
                            ? vector::vectors(ring + static_cast<size_t>((y - 4 + r) % kRingRows) * ring_row_stride)
                            : zero_row;
        }

        const int two = y + 1 < end_y;
        const size_t offset0 = static_cast<size_t>(y) * stride;
        const size_t offset1 = two != 0 ? offset0 + stride : offset0;
        const Vector<float> * last_row = two != 0 ? window[9] : window[0];

        if constexpr (kPass == kInitialMaxima) {
            const auto * scores0 = vector::vectors(maps.scores + offset0);
            const auto * scores1 = vector::vectors(maps.scores + offset1);
            auto * maxima0 = vector::vectors(maps.maxima + offset0);
            auto * maxima1 = vector::vectors(maps.maxima + offset1);
            for (int v = 0; v < vectors; v++) {
                Vector<float> max0;
                Vector<float> max1;
                window_maxima(window, last_row, v, two, &max0, &max1);
                maxima0[v] = select(reinterpret<int32_t>(scores0[v]) == reinterpret<int32_t>(max0), one, zero);
                maxima1[v] = select(reinterpret<int32_t>(scores1[v]) == reinterpret<int32_t>(max1), one, zero);
            }
        } else if constexpr (kPass == kSuppression) {
            const auto * scores0 = vector::vectors(maps.scores + offset0);
            const auto * scores1 = vector::vectors(maps.scores + offset1);
            auto * suppressed0 = vector::vectors(maps.suppressed + offset0);
            auto * suppressed1 = vector::vectors(maps.suppressed + offset1);
            auto * pooled0 = vector::vectors(maps.pooled + offset0);
            auto * pooled1 = vector::vectors(maps.pooled + offset1);
            for (int v = 0; v < vectors; v++) {
                Vector<float> max0;
                Vector<float> max1;
                window_maxima(window, last_row, v, two, &max0, &max1);
                pooled0[v] = max0;
                suppressed0[v] = select(vector::positive(max0), zero, scores0[v]);
                pooled1[v] = max1;
                suppressed1[v] = select(vector::positive(max1), zero, scores1[v]);
            }
        } else {
            const auto * suppressed0 = vector::vectors(maps.suppressed + offset0);
            const auto * suppressed1 = vector::vectors(maps.suppressed + offset1);
            const auto * pooled0 = vector::vectors(maps.pooled + offset0);
            const auto * pooled1 = vector::vectors(maps.pooled + offset1);
            auto * maxima0 = vector::vectors(maps.maxima + offset0);
            auto * maxima1 = vector::vectors(maps.maxima + offset1);
            for (int v = 0; v < vectors; v++) {
                Vector<float> max0;
                Vector<float> max1;
                window_maxima(window, last_row, v, two, &max0, &max1);
                const Mask new0 = and_not(reinterpret<int32_t>(suppressed0[v]) == reinterpret<int32_t>(max0),
                                          vector::positive(pooled0[v]));
                const Mask new1 = and_not(reinterpret<int32_t>(suppressed1[v]) == reinterpret<int32_t>(max1),
                                          vector::positive(pooled1[v]));
                maxima0[v] = select(new0, one, maxima0[v]);
                maxima1[v] = select(new1, one, maxima1[v]);
            }
        }
    }
}

struct NmsRing : schedule::Staging<float> {
    static size_t count(const GraphArguments & a) {
        return static_cast<size_t>(kRingRows + 2) * ring_stride(heatmap_stride(a.width));
    }
};

struct BandUnits {
    static int units(const GraphArguments &) { return kBands; }
};

template <class L, class A>
concept NmsMapsLayout = requires(const A & a) {
    { L::kPass } -> std::convertible_to<NmsPass>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::maps(a) } -> std::same_as<NmsMaps<L::kPass>>;
};

template <class A, NmsMapsLayout<A> L>
struct NmsBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<NmsRing> ring) {
        nms_band(L::maps(a), L::height(a), heatmap_stride(L::width(a)), unit.index, ring.data);
    }
};

template <class A, class L>
using NmsSchedule =
    schedule::Pipeline<A, schedule::Chain<schedule::Stage<NmsBands<A, L>, schedule::OnWorkers<0>>>, BandUnits>;

using InitialMaximaUses = With<Reads<Heatmap>, Writes<Maxima>>;

struct InitialMaximaLayout {
    static constexpr NmsPass kPass = kInitialMaxima;
    static int height(const InitialMaximaUses & a) { return a.height; }
    static int width(const InitialMaximaUses & a) { return a.width; }
    static NmsMaps<kPass> maps(const InitialMaximaUses & a) { return {a.read<Heatmap>(), a.write<Maxima>()}; }
};

using SuppressionUses = With<Reads<Heatmap>, Reads<Maxima>, Writes<Suppressed>, Writes<Pooled>>;

struct SuppressionLayout {
    static constexpr NmsPass kPass = kSuppression;
    static int height(const SuppressionUses & a) { return a.height; }
    static int width(const SuppressionUses & a) { return a.width; }
    static NmsMaps<kPass> maps(const SuppressionUses & a) {
        return {a.read<Heatmap>(), a.read<Maxima>(), a.write<Suppressed>(), a.write<Pooled>()};
    }
};

using NewMaximaUses = With<Reads<Suppressed>, Reads<Pooled>, Updates<Maxima>>;

struct NewMaximaLayout {
    static constexpr NmsPass kPass = kNewMaxima;
    static int height(const NewMaximaUses & a) { return a.height; }
    static int width(const NewMaximaUses & a) { return a.width; }
    static NmsMaps<kPass> maps(const NewMaximaUses & a) {
        return {a.read<Suppressed>(), a.read<Pooled>(), a.write<Maxima>()};
    }
};

struct CandidateJob {
    const float * scores;
    const float * maxima;
    int height;
    int width;
    int capacity;
    float threshold;
    float * candidate_scores;
    int * candidate_indices;
    int * candidate_counts;
    float * rows;
};

void collect_candidates(const CandidateJob & job, int band) {
    const int first_y = job.height * band / kBands;
    const int end_y = job.height * (band + 1) / kBands;
    const int width = job.width;
    const int stride = heatmap_stride(width);
    const int vectors = stride / 32;
    const int capacity = job.capacity;
    const float threshold = job.threshold;
    const Vector<float> threshold_vector = Vector<float>::splat(threshold);
    float * row = job.rows + static_cast<size_t>(band) * stride;
    float * candidate_scores = job.candidate_scores + static_cast<size_t>(band) * capacity;
    alignas(128) int32_t marked_lanes[32];
    int * candidate_indices = job.candidate_indices + static_cast<size_t>(band) * capacity;
    int count = 0;

    for (int y = first_y > kBorder ? first_y : kBorder; y < end_y && y < job.height - kBorder; y++) {
        const auto * scores = vector::vectors(job.scores + static_cast<size_t>(y) * stride);
        const auto * maxima = vector::vectors(job.maxima + static_cast<size_t>(y) * stride);
        Vector<int32_t> marks = Vector<int32_t>::zero();
        for (int v = 0; v < vectors; v++) {
            const Vector<float> x = select(vector::positive(maxima[v]), scores[v], Vector<float>::zero());
            vector::vectors(row)[v] = x;
            marks = marks | pattern_where<int32_t>(x > threshold_vector, 0x01010101);
        }
        store(marked_lanes, marks);

        int lanes[32];
        int lane_count = 0;
        for (int lane = 0; lane < 32; lane++) {
            if (marked_lanes[lane]) lanes[lane_count++] = lane;
        }

        for (int v = 0; v < vectors && lane_count; v++) {
            for (int k = 0; k < lane_count; k++) {
                const int x = 32 * v + lanes[k];
                const float value = row[x];
                if (x >= kBorder && x < width - kBorder && value > threshold && count < capacity) {
                    candidate_scores[count] = value;
                    candidate_indices[count++] = y * width + x;
                }
            }
        }
    }

    job.candidate_counts[band] = count;
}

using CandidateUses = With<Reads<Heatmap>, Reads<Maxima>, Writes<CandidateScores>, Writes<CandidateIndices>,
                           Writes<CandidateCounts>, Writes<CandidateRows>>;

struct CandidateLayout {
    static const float * heatmap(const CandidateUses & a) { return a.read<Heatmap>(); }
    static const float * maxima(const CandidateUses & a) { return a.read<Maxima>(); }
    static int height(const CandidateUses & a) { return a.height; }
    static int width(const CandidateUses & a) { return a.width; }
    static int capacity(const CandidateUses & a) { return static_cast<int>(band_capacity(a)); }
    static float threshold(const CandidateUses & a) { return a.threshold; }
    static float * candidate_scores(const CandidateUses & a) { return a.write<CandidateScores>(); }
    static int * candidate_indices(const CandidateUses & a) { return a.write<CandidateIndices>(); }
    static int * candidate_counts(const CandidateUses & a) { return a.write<CandidateCounts>(); }
    static float * candidate_rows(const CandidateUses & a) { return a.write<CandidateRows>(); }
};

template <class L, class A>
concept CandidateListsLayout = requires(const A & a) {
    { L::heatmap(a) } -> std::convertible_to<const float *>;
    { L::maxima(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::capacity(a) } -> std::convertible_to<int>;
    { L::threshold(a) } -> std::convertible_to<float>;
    { L::candidate_scores(a) } -> std::convertible_to<float *>;
    { L::candidate_indices(a) } -> std::convertible_to<int *>;
    { L::candidate_counts(a) } -> std::convertible_to<int *>;
    { L::candidate_rows(a) } -> std::convertible_to<float *>;
};

template <class A, CandidateListsLayout<A> L>
struct CandidateBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const CandidateJob job{
            L::heatmap(a),          L::maxima(a),        L::height(a),           L::width(a),
            L::capacity(a),         L::threshold(a),     L::candidate_scores(a), L::candidate_indices(a),
            L::candidate_counts(a), L::candidate_rows(a)};
        collect_candidates(job, unit.index);
    }
};

using CandidateSchedule = schedule::Pipeline<
    CandidateUses,
    schedule::Chain<schedule::Stage<CandidateBands<CandidateUses, CandidateLayout>, schedule::OnWorkers<0>>>,
    BandUnits>;

[[gnu::noinline]] float kth_largest(float * values, int count, int k) {
    int low = 0;
    int high = count - 1;
    const int target = k - 1;

    while (low < high) {
        const float pivot = values[(low + high) / 2];
        int i = low;
        int j = high;
        while (i <= j) {
            while (values[i] > pivot) i++;
            while (values[j] < pivot) j--;
            if (i <= j) {
                const float swapped = values[i];
                values[i++] = values[j];
                values[j--] = swapped;
            }
        }

        if (target <= j) {
            high = j;
        } else if (target >= i) {
            low = i;
        } else {
            return values[target];
        }
    }
    return values[target];
}

struct KeypointSelection {
    static runtime::Status run(const With<Reads<CandidateScores>, Reads<CandidateIndices>, Reads<CandidateCounts>,
                                          Writes<GatheredScores>, Writes<SelectedCounts>, Writes<Keypoints>> & a) {
        const size_t capacity = band_capacity(a);
        const float * candidate_scores = a.read<CandidateScores>();
        const int * candidate_indices = a.read<CandidateIndices>();
        const int * candidate_counts = a.read<CandidateCounts>();
        const int max_keypoints = a.max_keypoints;
        int candidates = 0;
        for (int band = 0; band < kBands; band++) candidates += candidate_counts[band];
        a.statistics[stat::kCandidates] = candidates;

        float kth_score = 0.0f;
        int ties_to_take = 0;
        if (candidates > max_keypoints) {
            float * gathered = a.write<GatheredScores>();
            int offset = 0;
            for (int band = 0; band < kBands; band++) {
                memcpy(gathered + offset, candidate_scores + band * capacity, sizeof(float) * candidate_counts[band]);
                offset += candidate_counts[band];
            }
            kth_score = kth_largest(gathered, candidates, max_keypoints);

            int greater = 0;
            for (int band = 0; band < kBands; band++) {
                for (int k = 0; k < candidate_counts[band]; k++) {
                    greater += candidate_scores[band * capacity + k] > kth_score;
                }
            }
            ties_to_take = max_keypoints - greater;
        }

        float * keypoints = a.write<Keypoints>();
        int count = 0;
        for (int band = 0; band < kBands; band++) {
            for (int c = 0; c < candidate_counts[band]; c++) {
                const float score = candidate_scores[band * capacity + c];
                if (candidates > max_keypoints && !(score > kth_score || (score == kth_score && ties_to_take-- > 0))) {
                    continue;
                }

                const int index = candidate_indices[band * capacity + c];
                keypoints[2 * count] = static_cast<float>(index % a.width);
                keypoints[2 * count + 1] = static_cast<float>(index / a.width);
                a.scores[count++] = score;
            }
        }
        memcpy(a.keypoints, keypoints, static_cast<size_t>(count) * 8);
        a.statistics[stat::kKeypoints] = count;
        *a.write<SelectedCounts>() = Counts{count, 0};
        return {};
    }
};

using CornerUses = With<Reads<SelectedCounts>, Reads<Keypoints>, Writes<KeypointCorners>>;

struct KeypointItemUnits {
    static int units(const CornerUses & a) {
        return (a.read<SelectedCounts>()->keypoints + kLocateItemKeypoints - 1) / kLocateItemKeypoints;
    }
};

struct CornerLayout {
    static const Counts * selected_counts(const CornerUses & a) { return a.read<SelectedCounts>(); }
    static const float * keypoints(const CornerUses & a) { return a.read<Keypoints>(); }
    static Corners * keypoint_corners(const CornerUses & a) { return a.write<KeypointCorners>(); }
    static int height(const CornerUses & a) { return a.height; }
    static int width(const CornerUses & a) { return a.width; }
};

template <class L, class A>
concept KeypointCornersLayout = requires(const A & a) {
    { L::selected_counts(a) } -> std::convertible_to<const Counts *>;
    { L::keypoints(a) } -> std::convertible_to<const float *>;
    { L::keypoint_corners(a) } -> std::convertible_to<Corners *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, KeypointCornersLayout<A> L>
struct CornerItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const int count = L::selected_counts(a)->keypoints;
        const float * keypoints = L::keypoints(a);
        Corners * corners = L::keypoint_corners(a);
        const int cell_rows = L::height(a) / 8;
        const int cell_columns = L::width(a) / 8;
        const int first = kLocateItemKeypoints * unit.index;

        for (int i = first; i < first + kLocateItemKeypoints && i < count; i++) {
            const float x = keypoints[2 * i];
            const float y = keypoints[2 * i + 1];
            const float ix = (x - 3.5f) / (cell_columns * 8 - 4.5f) * (cell_columns - 1);
            const float iy = (y - 3.5f) / (cell_rows * 8 - 4.5f) * (cell_rows - 1);

            const int x0 = static_cast<int>(floorf(ix));
            const int y0 = static_cast<int>(floorf(iy));
            const float fx = ix - x0;
            const float fy = iy - y0;
            const float weights[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};

            Corners * entry = &corners[i];
            for (int corner = 0; corner < 4; corner++) {
                const int cell_x = x0 + corner % 2;
                const int cell_y = y0 + corner / 2;
                entry->cells[corner] = cell_x >= 0 && cell_x < cell_columns && cell_y >= 0 && cell_y < cell_rows
                                           ? cell_y * cell_columns + cell_x
                                           : -1;
                entry->weights[corner] = weights[corner];
            }
        }
    }
};

using CornerSchedule =
    schedule::Pipeline<CornerUses,
                       schedule::Chain<schedule::Stage<CornerItems<CornerUses, CornerLayout>, schedule::OnWorkers<0>>>,
                       KeypointItemUnits>;

struct CellCompaction {
    static runtime::Status run(
        const With<Reads<KeypointCorners>, Updates<SelectedCounts>, Writes<CellRows>, Writes<RowCells>> & a) {
        Counts & counts = *a.write<SelectedCounts>();
        const Corners * corners = a.read<KeypointCorners>();
        int * cell_rows = a.write<CellRows>();
        int * row_cells = a.write<RowCells>();
        memset(cell_rows, 0xff, cell_count(a) * sizeof(int));

        int compact_cells = 0;
        for (int i = 0; i < counts.keypoints; i++) {
            for (int corner = 0; corner < 4; corner++) {
                const int cell = corners[i].cells[corner];
                if (cell >= 0 && cell_rows[cell] < 0) {
                    cell_rows[cell] = compact_cells;
                    row_cells[compact_cells++] = cell;
                }
            }
        }
        counts.cells = compact_cells;
        return {};
    }
};

using CompactUses = With<Reads<SelectedCounts>, Reads<DescriptorMap>, Reads<RowCells>, Writes<CompactRows>>;

struct CompactRowUnits {
    static int units(const CompactUses & a) {
        return (a.read<SelectedCounts>()->cells + kCompactWidth - 1) / kCompactWidth;
    }
};

struct CompactLayout {
    static const Counts * selected_counts(const CompactUses & a) { return a.read<SelectedCounts>(); }
    static const uint8_t * descriptor_map(const CompactUses & a) { return a.read<DescriptorMap>(); }
    static const int * row_cells(const CompactUses & a) { return a.read<RowCells>(); }
    static uint8_t * compact_rows(const CompactUses & a) { return a.write<CompactRows>(); }
};

template <class L, class A>
concept CompactRowsLayout = requires(const A & a) {
    { L::selected_counts(a) } -> std::convertible_to<const Counts *>;
    { L::descriptor_map(a) } -> std::convertible_to<const uint8_t *>;
    { L::row_cells(a) } -> std::convertible_to<const int *>;
    { L::compact_rows(a) } -> std::convertible_to<uint8_t *>;
};

template <class A, CompactRowsLayout<A> L>
struct CompactRowBlocks {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const int compact_cells = L::selected_counts(a)->cells;
        const uint8_t * map = L::descriptor_map(a);
        const int * row_cells = L::row_cells(a);
        uint8_t * rows = L::compact_rows(a);
        for (int row = kCompactWidth * unit.index; row < kCompactWidth * (unit.index + 1); row++) {
            auto * destination = vector::vectors(rows + static_cast<size_t>(row) * 256);
            if (row < compact_cells) {
                const auto * source = vector::vectors(map + static_cast<size_t>(row_cells[row]) * 256);
                destination[0] = source[0];
                destination[1] = source[1];
            } else {
                destination[0] = Vector<uint8_t>::zero();
                destination[1] = Vector<uint8_t>::zero();
            }
        }
    }
};

using CompactSchedule = schedule::Pipeline<
    CompactUses, schedule::Chain<schedule::Stage<CompactRowBlocks<CompactUses, CompactLayout>, schedule::OnWorkers<0>>>,
    CompactRowUnits>;

using NormalizeUses = With<Reads<SelectedCounts>, Updates<CellDescriptors>>;

struct CellQuadUnits {
    static int units(const NormalizeUses & a) { return (a.read<SelectedCounts>()->cells + 3) / 4; }
};

struct NormalizeLayout {
    static const Counts * selected_counts(const NormalizeUses & a) { return a.read<SelectedCounts>(); }
    static float * cell_descriptors(const NormalizeUses & a) { return a.write<CellDescriptors>(); }
};

template <class L, class A>
concept CellDescriptorsLayout = requires(const A & a) {
    { L::selected_counts(a) } -> std::convertible_to<const Counts *>;
    { L::cell_descriptors(a) } -> std::convertible_to<float *>;
};

template <class A, CellDescriptorsLayout<A> L>
struct NormalizedCells {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const int compact_cells = L::selected_counts(a)->cells;
        float * descriptors = L::cell_descriptors(a);
        const int item = unit.index;
        const int count = compact_cells - 4 * item < 4 ? compact_cells - 4 * item : 4;
        Vector<float> * cells[4];
        Vector<float> sums[4];
        Vector<float> reciprocals[4];
        for (int c = 0; c < 4; c++) {
            cells[c] = vector::vectors(descriptors + static_cast<size_t>(4 * item + (c < count ? c : 0)) * 256);
            sums[c] = Vector<float>::zero();
        }

        for (int k = 0; k < 8; k++) {
            for (int c = 0; c < 4; c++) sums[c] = sums[c] + cells[c][k] * cells[c][k];
        }
        for (int c = 0; c < count; c++) {
            reciprocals[c] = vector::l2_normalization_scale(vector::sum_to_all_lanes(sums[c]));
        }

        for (int c = 0; c < count; c++) {
            for (int k = 0; k < 8; k++) cells[c][k] = cells[c][k] * reciprocals[c];
        }
    }
};

using NormalizeSchedule = schedule::Pipeline<
    NormalizeUses,
    schedule::Chain<schedule::Stage<NormalizedCells<NormalizeUses, NormalizeLayout>, schedule::OnWorkers<0>>>,
    CellQuadUnits>;

using SampleUses =
    With<Reads<SelectedCounts>, Reads<KeypointCorners>, Reads<CellRows>, Reads<CellDescriptors>, Writes<Descriptors>>;

struct KeypointPairUnits {
    static int units(const SampleUses & a) { return (a.read<SelectedCounts>()->keypoints + 1) / 2; }
};

struct SampleLayout {
    static const Counts * selected_counts(const SampleUses & a) { return a.read<SelectedCounts>(); }
    static const Corners * keypoint_corners(const SampleUses & a) { return a.read<KeypointCorners>(); }
    static const int * cell_rows(const SampleUses & a) { return a.read<CellRows>(); }
    static const float * cell_descriptors(const SampleUses & a) { return a.read<CellDescriptors>(); }
    static _Float16 * descriptors(const SampleUses & a) { return a.write<Descriptors>(); }
};

template <class L, class A>
concept KeypointDescriptorsLayout = requires(const A & a) {
    { L::selected_counts(a) } -> std::convertible_to<const Counts *>;
    { L::keypoint_corners(a) } -> std::convertible_to<const Corners *>;
    { L::cell_rows(a) } -> std::convertible_to<const int *>;
    { L::cell_descriptors(a) } -> std::convertible_to<const float *>;
    { L::descriptors(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, KeypointDescriptorsLayout<A> L>
struct DescriptorPairs {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const int keypoints = L::selected_counts(a)->keypoints;
        const Corners * corners = L::keypoint_corners(a);
        const int * cell_rows = L::cell_rows(a);
        const float * cell_descriptors = L::cell_descriptors(a);
        _Float16 * descriptors = L::descriptors(a);
        const int item = unit.index;
        const int count = keypoints - 2 * item < 2 ? keypoints - 2 * item : 2;
        Vector<float> sums_of_corners[2][8];
        Vector<float> sums[2];
        Vector<float> reciprocals[2];

        for (int p = 0; p < 2; p++) {
            for (int k = 0; k < 8; k++) sums_of_corners[p][k] = Vector<float>::zero();
        }
        for (int p = 0; p < count; p++) {
            const Corners * entry = &corners[2 * item + p];
            for (int corner = 0; corner < 4; corner++) {
                if (entry->cells[corner] < 0) continue;
                const auto * cell =
                    vector::vectors(cell_descriptors + static_cast<size_t>(cell_rows[entry->cells[corner]]) * 256);
                const Vector<float> weight = Vector<float>::splat(entry->weights[corner]);
                for (int k = 0; k < 8; k++) sums_of_corners[p][k] = sums_of_corners[p][k] + cell[k] * weight;
            }
        }

        sums[0] = Vector<float>::zero();
        sums[1] = Vector<float>::zero();
        for (int k = 0; k < 8; k++) {
            for (int p = 0; p < 2; p++) sums[p] = sums[p] + sums_of_corners[p][k] * sums_of_corners[p][k];
        }
        for (int p = 0; p < count; p++) {
            reciprocals[p] = vector::l2_normalization_scale(vector::sum_to_all_lanes(sums[p]));
        }

        for (int p = 0; p < count; p++) {
            auto * out = vector::vectors(descriptors + static_cast<size_t>(2 * item + p) * 256);
            for (int k = 0; k < 4; k++) {
                const VectorPair<float> dealt = deinterleave(sums_of_corners[p][2 * k + 1] * reciprocals[p],
                                                             sums_of_corners[p][2 * k] * reciprocals[p]);
                out[k] = to_float16_interleaved(dealt.low(), dealt.high());
            }
        }
    }
};

using SampleSchedule = schedule::Pipeline<
    SampleUses, schedule::Chain<schedule::Stage<DescriptorPairs<SampleUses, SampleLayout>, schedule::OnWorkers<0>>>,
    KeypointPairUnits>;

struct DescriptorCopy {
    static runtime::Status run(runtime::Session & session, const With<Reads<SelectedCounts>, Reads<Descriptors>> & a) {
        const int count = a.read<SelectedCounts>()->keypoints;
        const runtime::Status status = runtime::copy_memory_parallel(session, a.descriptors, a.read<Descriptors>(),
                                                                     static_cast<size_t>(count) * 512);
        if (!status) return status;
        a.features->count = count;
        return {};
    }
};

using SuperpointGraph = schedule::Graph<
    GraphArguments, GraphLayout,
    schedule::Sequence<
        schedule::Serial<ImageCopy>, Codes<Shape<1, 9, 64, false, 16>, convolution::kConv1a, 1, Image, Map1a>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 0>>,
        Codes<Shape<64, 9, 64, true, 8, 16>, convolution::kConv1b, 1, Map1a, Map1b>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 1>>,
        Codes<Shape<64, 9, 64, false, 8, 16>, convolution::kConv2a, 2, Map1b, Map2a>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 2>>,
        Codes<Shape<64, 9, 64, true, 8, 16>, convolution::kConv2b, 2, Map2a, Map2b>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 3>>,
        Codes<Shape<64, 9, 128, false, 4>, convolution::kConv3a, 4, Map2b, Map3a>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 4>>,
        Codes<Shape<128, 9, 128, true, 4>, convolution::kConv3b, 4, Map3a, Map3b>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 5>>,
        Codes<Shape<128, 9, 128, false, 1>, convolution::kConv4a, 8, Map3b, Map4a>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 6>>,
        Codes<Shape<128, 9, 128, false, 1>, convolution::kConv4b, 8, Map4a, Map4b>,
        schedule::Serial<Lap<stat::kFirstConvolutionMicroseconds + 7>>, HeadsSchedule,
        schedule::Serial<Lap<stat::kHeadsMicroseconds>>, HeatmapSchedule,
        schedule::Serial<Lap<stat::kSoftmaxMicroseconds>>, NmsSchedule<InitialMaximaUses, InitialMaximaLayout>,
        NmsSchedule<SuppressionUses, SuppressionLayout>, NmsSchedule<NewMaximaUses, NewMaximaLayout>,
        NmsSchedule<SuppressionUses, SuppressionLayout>, NmsSchedule<NewMaximaUses, NewMaximaLayout>,
        schedule::Serial<Lap<stat::kNmsMicroseconds>>, CandidateSchedule, schedule::Serial<KeypointSelection>,
        schedule::Serial<Lap<stat::kKeypointSelectionMicroseconds>>, CornerSchedule, schedule::Serial<CellCompaction>,
        CompactSchedule, DescriptorRows, NormalizeSchedule, SampleSchedule, schedule::Serial<DescriptorCopy>,
        schedule::Serial<Lap<stat::kDescriptorsMicroseconds>>>>;

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const int height = arguments.height;
    const int width = arguments.width;
    const int max_keypoints = arguments.max_keypoints;
    Features * features = feature_slot(session, arguments.slot);
    const int model_slot = arguments.references[0];
    if (!session.model_mapped(model_slot) || height % 8 != 0 || width % 8 != 0 || height < 16 || width < 16 ||
        max_keypoints < 1 || features == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const runtime::Status status =
        reserve_features(features, max_keypoints, protocol::superpoint::kDescriptorDimensions);
    if (!status) return status;
    features->count = 0;
    features->height = height;
    features->width = width;
    const LayerWeights model{session.model_base(model_slot), arguments.references + 1};
    runtime::StageTimer timer(arguments.statistics);
    const GraphArguments graph_arguments{model,
                                         height,
                                         width,
                                         max_keypoints,
                                         arguments.threshold,
                                         arguments.image,
                                         features,
                                         arguments.keypoints,
                                         arguments.scores,
                                         arguments.descriptors,
                                         arguments.statistics,
                                         &timer};
    return SuperpointGraph::run(use, graph_arguments);
}

}
