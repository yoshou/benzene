#include "dsp/models/anysplat/anysplat.h"

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/dpt_head.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/vggt/vggt.h"
#include "dsp/runtime/cache.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::anysplat {
namespace {

namespace conv = kernels::convolution_fp16;
namespace convolution = protocol::dpt_head::convolution;
namespace fp16 = tile::fp16;
namespace head_part = protocol::anysplat::gaussian_head_part;
using dpt_head::ColumnPositionHalves;
using dpt_head::ColumnSource;
using dpt_head::ColumnSources;
using dpt_head::HeadFeatures;
using dpt_head::ImageFeatures;
using dpt_head::ImageGrid;
using dpt_head::kHeadFeatures;
using protocol::anysplat::kGaussianOutputChannels;
using protocol::anysplat::kMergerInputs;
using protocol::anysplat::kMergerKernel;
using protocol::anysplat::kMergerStrip;
using protocol::vggt::kKeptOutputWidth;
using protocol::vggt::kPatchSize;
using protocol::vggt::kSpecialTokens;
using schedule::Reads;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

constexpr int kHalf = kMergerKernel / 2;
constexpr int kMergerRows = 8;
constexpr int kMergerInputRows = (kMergerRows - 1) + kMergerKernel;
constexpr int kMergerColumnBlocks = kHeadFeatures / 32;
constexpr int kMergerWeightChannelTiles = kMergerStrip / 32;
constexpr size_t kMergerColumnBlockBytes =
    static_cast<size_t>(kMergerKernel * kMergerWeightChannelTiles + 1) * fp16::kBytes;
static_assert(kMergerInputs == kMergerKernel * kMergerStrip && 3 * kMergerKernel <= 32 && kMergerStrip == 64);
static_assert(protocol::vggt::kKeptOutputs == dpt_head::kKeptOutputs);

struct GaussianValues : dpt_head::TrunkValues {
    const uint8_t * image;
    const uint8_t * merger_weights;
    const uint8_t * output_weights;
    _Float16 * out;
};

template <class... Edges>
using Gaussian = schedule::Placed<GaussianValues, Edges...>;

struct GaussianLayout {
    static constexpr GaussianValues planned() {
        GaussianValues a{};
        static_cast<dpt_head::Geometry &>(a) = dpt_head::image_geometry(32, 32, kPatchSize);
        return a;
    }
};

struct PixelValues : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const dpt_head::Geometry &) { return 256 * sizeof(_Float16); }
};

struct GaussianHidden : dpt_head::Map<ImageGrid, kHeadFeatures> {};

struct GaussianOutput {
    using Element = _Float16;
    static _Float16 * address(const GaussianValues & a) { return a.out; }
};

struct HostImage {
    static runtime::Status run(const GaussianValues & a) {
        runtime::invalidate_host_input(a.image, static_cast<size_t>(3) * a.height * a.width);
        return {};
    }
};

struct PixelValueTable {
    static runtime::Status run(const Gaussian<Writes<PixelValues>> & a) {
        _Float16 * values = a.write<PixelValues>();
        for (int u = 0; u < 256; u++) values[u] = static_cast<_Float16>(static_cast<float>(u) / 255.0f);
        return {};
    }
};

struct MergerResampleArguments {
    const uint8_t * image;
    const _Float16 * pixel_values;
    const uint8_t * merger_weights;
    const _Float16 * head_features;
    const ColumnSource * columns;
    const _Float16 * col_pos_halves;
    const float * row_positions;
    int input_rows;
    int input_columns;
    int height;
    int width;
    _Float16 * out;
};

struct MergerResampleUnits {
    static int segments(const MergerResampleArguments & a) { return (a.width + 31) / 32; }
    static int units(const MergerResampleArguments & a) { return (a.height + kMergerRows - 1) / kMergerRows * segments(a); }
};

struct MergerActivations : fp16::Buffer<kMergerInputRows> {};
struct MergerOutputs : fp16::Buffer<kMergerRows * kMergerColumnBlocks> {};

struct MergerIm2col {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const MergerResampleArguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<MergerActivations> activations) {
        const int segs = MergerResampleUnits::segments(a);
        const int origin_y = unit.index / segs * kMergerRows;
        const int origin_x = unit.index % segs * 32;
        const int height = a.height;
        const int width = a.width;
        const int valid = width - origin_x < 32 ? width - origin_x : 32;
        const uint8_t * image = a.image;
        const _Float16 * pixel_values = a.pixel_values;
        const _Float16 zero = static_cast<_Float16>(0.0f);
        const int first_set = kMergerInputRows * part.index / kParts;
        const int end_set = kMergerInputRows * (part.index + 1) / kParts;

        for (int set = first_set; set < end_set; set++) {
            Vector<_Float16> * out = activations.data + static_cast<size_t>(set) * fp16::kVectors;
            const int y = origin_y - kHalf + set;
            if (y < 0 || y >= height || valid <= 0) {
                for (int line = 0; line < fp16::kVectors; line++) out[line] = Vector<_Float16>::zero();
                continue;
            }
            alignas(128) _Float16 ch[3][96];
            if (origin_x >= kHalf && origin_x + 31 + kHalf < width) {
                for (int c = 0; c < 3; c++) {
                    const uint8_t * row = image + (static_cast<size_t>(c) * height + y) * width + (origin_x - kHalf);
                    for (int i = 0; i < 38; i++) ch[c][i] = pixel_values[row[i]];
                }
            } else {
                for (int c = 0; c < 3; c++) {
                    const uint8_t * row = image + (static_cast<size_t>(c) * height + y) * width;
                    for (int i = 0; i < 38; i++) {
                        const int sx = origin_x - kHalf + i;
                        ch[c][i] = sx >= 0 && sx < width ? pixel_values[row[sx]] : zero;
                    }
                }
            }

            if (valid == 32) {
                fp16::Words rows[32];
                for (int c = 0; c < 3; c++) {
#pragma clang loop unroll(full)
                    for (int kx = 0; kx < kMergerKernel; kx++) {
                        rows[c * kMergerKernel + kx] =
                            vector::reinterpret<uint32_t>(vector::load_unaligned(ch[c] + kx));
                    }
                }
#pragma clang loop unroll(full)
                for (int r = 21; r < 32; r++) rows[r] = fp16::Words::zero();
                fp16::transpose_rows(rows, out, nullptr);
            } else {
                alignas(128) _Float16 buf[16][64];
                for (int line = 0; line < 16; line++) {
                    _Float16 * dst_line = buf[line];
                    const int p0 = 2 * line;
                    const int p1 = p0 + 1;
                    for (int c = 0; c < 3; c++) {
                        const _Float16 * src = ch[c];
                        _Float16 * dst = dst_line + c * 14;
                        for (int kx = 0; kx < kMergerKernel; kx++) {
                            dst[2 * kx] = p0 < valid ? src[p0 + kx] : zero;
                            dst[2 * kx + 1] = p1 < valid ? src[p1 + kx] : zero;
                        }
                    }
                    for (int k = 42; k < 64; k++) dst_line[k] = zero;
                }
                for (int line = 0; line < 16; line++) out[line] = vector::load(buf[line]);
            }
        }
    }
};

struct MergerMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct ColumnWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(kMergerColumnBlocks) * kMergerColumnBlockBytes,
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const MergerResampleArguments &) { return kMergerColumnBlocks; }
        static schedule::Transfer transfer(const MergerResampleArguments & a, int block) {
            constexpr uint32_t kBytes = static_cast<uint32_t>(kMergerColumnBlockBytes);
            return {static_cast<size_t>(block) * kBytes,
                    a.merger_weights + static_cast<size_t>(block) * kBytes,
                    kBytes,
                    1,
                    kBytes,
                    kBytes};
        }
    };

    static void run(const MergerResampleArguments & a, schedule::Unit unit, schedule::In<MergerActivations> activations,
                    schedule::Resident<ColumnWeights> weights, schedule::Out<MergerOutputs> outputs) {
        tile::clear_fp16_accumulator();
        const int segs = MergerResampleUnits::segments(a);
        const int origin_y = unit.index / segs * kMergerRows;
        const int left = a.height - origin_y;
        const int rows = left < kMergerRows ? left : kMergerRows;
        const bool placing = unit.index == 0;
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < kMergerColumnBlocks; column++) {
                if (placing && row == 0) weights.wait(column);
                const uint8_t * block = weights.data + static_cast<size_t>(column) * kMergerColumnBlockBytes;
                for (int tap = 0; tap < kMergerKernel; tap++) {
                    tile::multiply_fp16(
                        activations.data + static_cast<size_t>(row + tap) * fp16::kVectors,
                        block + static_cast<size_t>(tap) * kMergerWeightChannelTiles * fp16::kBytes,
                        static_cast<uint32_t>(fp16::kBytes) - 1);
                }
                tile::load_output_block(
                    block + static_cast<size_t>(kMergerKernel) * kMergerWeightChannelTiles * fp16::kBytes);
                tile::store_fp16(outputs.data + (static_cast<size_t>(row) * kMergerColumnBlocks + column) * fp16::kVectors);
            }
        }
    }
};

[[gnu::noinline]] void write_merger_resample_fast(const Vector<_Float16> * __restrict tiles,
                                                  const Vector<_Float16> * __restrict vrow,
                                                  const ColumnSource * __restrict columns,
                                                  const Vector<_Float16> * __restrict col_pos,
                                                  Vector<_Float16> row_pos, int origin_x, int x0_min, int count,
                                                  Vector<_Float16> * __restrict dst) {
    const Vector<_Float16> * c0 = tiles;
    const Vector<_Float16> * c1 = tiles + fp16::kVectors;
    const Vector<_Float16> * c2 = tiles + 2 * fp16::kVectors;
    const Vector<_Float16> * c3 = tiles + 3 * fp16::kVectors;
    const Vector<_Float16> zero = Vector<_Float16>::zero();

    for (int line = 0; 2 * line < count; line++) {
        const VectorPair<_Float16> m0 = fp16::rows_of_lines(c0[line], c1[line]);
        const VectorPair<_Float16> m1 = fp16::rows_of_lines(c2[line], c3[line]);

        const int p0 = 2 * line;
        const int ox0 = origin_x + p0;
        const ColumnSource cs0 = columns[ox0];
        const Vector<_Float16> wx0a = Vector<_Float16>::splat(cs0.weight0);
        const Vector<_Float16> wx1a = Vector<_Float16>::splat(cs0.weight1);
        const int i0a = cs0.first - x0_min;
        const int i1a = cs0.second - x0_min;
        dst[2 * p0 + 0] = max(m0.low(), zero) + (vrow[2 * i0a + 0] * wx0a + vrow[2 * i1a + 0] * wx1a) + col_pos[ox0];
        dst[2 * p0 + 1] = max(m1.low(), zero) + (vrow[2 * i0a + 1] * wx0a + vrow[2 * i1a + 1] * wx1a) + row_pos;

        const int p1 = p0 + 1;
        if (p1 >= count) break;
        const int ox1 = origin_x + p1;
        const ColumnSource cs1 = columns[ox1];
        const Vector<_Float16> wx0b = Vector<_Float16>::splat(cs1.weight0);
        const Vector<_Float16> wx1b = Vector<_Float16>::splat(cs1.weight1);
        const int i0b = cs1.first - x0_min;
        const int i1b = cs1.second - x0_min;
        dst[2 * p1 + 0] = max(m0.high(), zero) + (vrow[2 * i0b + 0] * wx0b + vrow[2 * i1b + 0] * wx1b) + col_pos[ox1];
        dst[2 * p1 + 1] = max(m1.high(), zero) + (vrow[2 * i0b + 1] * wx0b + vrow[2 * i1b + 1] * wx1b) + row_pos;
    }
}

[[gnu::noinline]] void write_merger_resample_slow(const Vector<_Float16> * __restrict tiles,
                                                  const Vector<_Float16> * __restrict r0,
                                                  const Vector<_Float16> * __restrict r1, Vector<_Float16> wy0,
                                                  Vector<_Float16> wy1, const ColumnSource * __restrict columns,
                                                  const Vector<_Float16> * __restrict col_pos,
                                                  Vector<_Float16> row_pos, int origin_x, int x0_min, int count,
                                                  Vector<_Float16> * __restrict dst) {
    const Vector<_Float16> * c0 = tiles;
    const Vector<_Float16> * c1 = tiles + fp16::kVectors;
    const Vector<_Float16> * c2 = tiles + 2 * fp16::kVectors;
    const Vector<_Float16> * c3 = tiles + 3 * fp16::kVectors;
    const Vector<_Float16> zero = Vector<_Float16>::zero();

    for (int line = 0; 2 * line < count; line++) {
        const VectorPair<_Float16> m0 = fp16::rows_of_lines(c0[line], c1[line]);
        const VectorPair<_Float16> m1 = fp16::rows_of_lines(c2[line], c3[line]);
        for (int sub = 0; sub < 2; sub++) {
            const int p = 2 * line + sub;
            if (p >= count) break;
            const int ox = origin_x + p;
            const ColumnSource cs = columns[ox];
            const Vector<_Float16> wx0 = Vector<_Float16>::splat(cs.weight0);
            const Vector<_Float16> wx1 = Vector<_Float16>::splat(cs.weight1);
            const int i0 = cs.first - x0_min;
            const int i1 = cs.second - x0_min;
            const Vector<_Float16> v00 = r0[2 * i0 + 0] * wy0 + r1[2 * i0 + 0] * wy1;
            const Vector<_Float16> v10 = r0[2 * i1 + 0] * wy0 + r1[2 * i1 + 0] * wy1;
            const Vector<_Float16> v01 = r0[2 * i0 + 1] * wy0 + r1[2 * i0 + 1] * wy1;
            const Vector<_Float16> v11 = r0[2 * i1 + 1] * wy0 + r1[2 * i1 + 1] * wy1;
            dst[2 * p + 0] = max(sub == 0 ? m0.low() : m0.high(), zero) + (v00 * wx0 + v10 * wx1) + col_pos[ox];
            dst[2 * p + 1] = max(sub == 0 ? m1.low() : m1.high(), zero) + (v01 * wx0 + v11 * wx1) + row_pos;
        }
    }
}

struct MergerResampleWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    struct VerticalSlice : schedule::Staging<Vector<_Float16>, 64 * 2> {};

    static void run(const MergerResampleArguments & a, schedule::Unit unit, schedule::In<MergerOutputs> outputs,
                    schedule::Local<VerticalSlice> vertical) {
        const int segs = MergerResampleUnits::segments(a);
        const int origin_y = unit.index / segs * kMergerRows;
        const int origin_x = unit.index % segs * 32;
        const int height = a.height;
        const int width = a.width;
        const int count = width - origin_x < 32 ? width - origin_x : 32;
        if (count <= 0) return;

        const int input_rows = a.input_rows;
        const int input_columns = a.input_columns;
        const _Float16 * head = a.head_features;
        const ColumnSource * columns = a.columns;
        const Vector<_Float16> * col_pos = vector::vectors(a.col_pos_halves);

        const int x0_min = columns[origin_x].first;
        const int x1_max = columns[origin_x + count - 1].second;
        const int span = x1_max - x0_min + 1;
        Vector<_Float16> * vrow = vertical.data;

        for (int row = 0; row < kMergerRows; row++) {
            const int oy = origin_y + row;
            if (oy >= height) break;

            const float fy = height > 1 ? static_cast<float>(oy) * static_cast<float>(input_rows - 1) /
                                              static_cast<float>(height - 1)
                                        : 0.0f;
            const int y0 = static_cast<int>(fy);
            const int y1 = y0 + 1 < input_rows ? y0 + 1 : y0;
            const float ly = fy - static_cast<float>(y0);
            const Vector<_Float16> wy0 = Vector<_Float16>::splat(static_cast<_Float16>(1.0f - ly));
            const Vector<_Float16> wy1 = Vector<_Float16>::splat(static_cast<_Float16>(ly));

            const float * rpos_ptr = a.row_positions + static_cast<size_t>(oy) * 64;
            const Vector<_Float16> row_pos =
                to_float16(vector::load_unaligned(rpos_ptr), vector::load_unaligned(rpos_ptr + 32));

            const auto * r0 = vector::vectors(head + (static_cast<size_t>(y0) * input_columns + x0_min) * kHeadFeatures);
            const auto * r1 = vector::vectors(head + (static_cast<size_t>(y1) * input_columns + x0_min) * kHeadFeatures);
            const Vector<_Float16> * tiles =
                outputs.data + static_cast<size_t>(row) * kMergerColumnBlocks * fp16::kVectors;
            Vector<_Float16> * dst =
                vector::vectors(a.out + (static_cast<size_t>(oy) * width + origin_x) * kHeadFeatures);

            if (span <= 64) {
                if (y0 == y1) {
                    for (int i = 0; i < 2 * span; i++) vrow[i] = r0[i];
                } else {
                    for (int i = 0; i < 2 * span; i++) vrow[i] = r0[i] * wy0 + r1[i] * wy1;
                }
                write_merger_resample_fast(tiles, vrow, columns, col_pos, row_pos, origin_x, x0_min, count, dst);
            } else {
                write_merger_resample_slow(tiles, r0, r1, wy0, wy1, columns, col_pos, row_pos, origin_x, x0_min, count,
                                           dst);
            }
        }
    }
};

using MergerResampleSchedule = schedule::Pipeline<
    MergerResampleArguments,
    schedule::Chain<schedule::Stage<MergerIm2col, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<conv::kRing>>,
                    schedule::Stage<MergerMultiply, schedule::OnDriver<0>, schedule::Ring<conv::kRing>>,
                    schedule::Stage<MergerResampleWrite, schedule::OnWorkers<1>>>,
    MergerResampleUnits>;

struct MergerTableOf {
    static dpt_head::ResampleArguments of(
        const Gaussian<Writes<ColumnSources>, Writes<ColumnPositionHalves>> & a) {
        return dpt_head::image_resample(a, nullptr, nullptr, a.write<ColumnSources>(),
                                        a.write<ColumnPositionHalves>(), false);
    }
};

struct MergerResampleOf {
    static MergerResampleArguments of(const Gaussian<Reads<PixelValues>, Reads<HeadFeatures>, Reads<ColumnSources>,
                                                     Reads<ColumnPositionHalves>, Writes<ImageFeatures>> & a) {
        const float * col_pos =
            a.positions != nullptr ? a.positions + dpt_head::position_offset(a, dpt_head::kKeptOutputs) : nullptr;
        const float * row_pos = col_pos != nullptr ? col_pos + static_cast<size_t>(a.width) * 64 : nullptr;
        return {a.image,
                a.read<PixelValues>(),
                a.merger_weights,
                a.read<HeadFeatures>(),
                a.read<ColumnSources>(),
                a.read<ColumnPositionHalves>(),
                row_pos,
                dpt_head::PathGrid<1>::rows(a),
                dpt_head::PathGrid<1>::columns(a),
                a.height,
                a.width,
                a.write<ImageFeatures>()};
    }
};

using FeatureRows = conv::ToRows<kHeadFeatures, false, true>;
using GaussianRows = conv::ToRows<kGaussianOutputChannels>;

struct GaussianHiddenOf {
    static fp16_maps::Values<FeatureRows> of(const GaussianValues & a) {
        return dpt_head::convolution_values<FeatureRows, ImageGrid, ImageGrid>(a, convolution::kOutputConv2);
    }
};

struct GaussianOutputOf {
    static fp16_maps::Values<GaussianRows> of(const GaussianValues & a) {
        return {a.height, a.width, a.height, a.width, a.output_weights};
    }
};

using GaussianEntries = schedule::Sequence<
    dpt_head::TrunkEntries<kKeptOutputWidth>, schedule::Serial<HostImage>, schedule::Serial<PixelValueTable>,
    schedule::With<MergerTableOf, schedule::Serial<dpt_head::ColumnSourceTable>>,
    schedule::Bound<MergerResampleSchedule, MergerResampleOf>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHeadFeatures, 3, 3, 1, kHeadFeatures, 8>, FeatureRows, GaussianHiddenOf,
                                  ImageFeatures, GaussianHidden>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHeadFeatures, 1, 1, 1, kGaussianOutputChannels, 4, false, true>,
                                  GaussianRows, GaussianOutputOf, GaussianHidden, GaussianOutput>>;

using GaussianGraph = schedule::Graph<GaussianValues, GaussianLayout, GaussianEntries>;

}

runtime::Status run_gaussian_head(runtime::Session & session, const GaussianHeadArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const vggt::KeptOutputs kept = vggt::kept_outputs(session);
    const int pixels = kept.patch_rows * kPatchSize * kept.patch_columns * kPatchSize;
    if (kept.outputs[0] == nullptr || arguments.frame < 0 || arguments.frame >= kept.frames ||
        arguments.position_tables == nullptr ||
        arguments.position_values != dpt_head::position_table_values(kept.patch_rows, kept.patch_columns, kPatchSize) ||
        arguments.image == nullptr || arguments.image_values != 3 * pixels ||
        arguments.out_values != pixels * kGaussianOutputChannels ||
        reinterpret_cast<uintptr_t>(arguments.out) % 128 != 0) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    dpt_head::HeadWeights head{};
    if (const runtime::Status loaded = dpt_head::load_head(session, arguments.references, &head); !loaded) {
        return loaded;
    }
    const LayerWeights & own = head.parts[convolution::kCount];

    GaussianValues values{};
    static_cast<dpt_head::Geometry &>(values) =
        dpt_head::image_geometry(kept.patch_rows, kept.patch_columns, kPatchSize);
    values.head = &head;
    for (int k = 0; k < dpt_head::kKeptOutputs; k++) values.kept[k] = kept.outputs[k];
    values.first_token = arguments.frame * kept.tokens_per_frame + kSpecialTokens;
    values.norm_gamma = own.part<float>(head_part::kNormGamma);
    values.norm_beta = own.part<float>(head_part::kNormBeta);
    values.positions = arguments.position_tables;
    values.image = arguments.image;
    values.merger_weights = own.part<uint8_t>(head_part::kMergerWeights);
    values.output_weights = own.part<uint8_t>(head_part::kOutputWeights);
    values.out = arguments.out;
    return GaussianGraph::run(use, values);
}

}
