#pragma once

#include "dsp/kernels/convolution_w8a8.h"
#include "dsp/models/modules/dpt_head/path.h"
#include "dsp/models/modules/w8a8_maps.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::models::dpt_head {

namespace conv_w8a8 = kernels::convolution_w8a8;

struct W8a8RowScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const size_t img = static_cast<size_t>(g.height) * g.width;
        const size_t path1 = static_cast<size_t>(PathGrid<1>::rows(g)) * PathGrid<1>::columns(g);
        const size_t pixels = img > path1 ? img : path1;
        return ((pixels + 63) / 64 * 64) * sizeof(float);
    }
};

template <class Grid>
struct AmaxMap : schedule::Tensor<uint16_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(Grid::rows(g)) * Grid::columns(g) * sizeof(uint16_t);
    }
};

template <int kOutput>
struct ProjectedAmax : AmaxMap<PatchGrid> {};

template <int kLayer>
struct ResizedAmax : AmaxMap<LayerGrid<kLayer>> {};

template <int kLayer>
struct ScaledFeatures : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct ScaledAmax : AmaxMap<LayerGrid<kLayer>> {};

template <int kLayer>
struct HiddenAmax : AmaxMap<LayerGrid<kLayer>> {};

struct Path1Amax : AmaxMap<PathGrid<1>> {};

struct Path1Fp16Arguments {
    const _Float16 * input;
    int height;
    int width;
    const uint8_t * weights;
    const float * out_inv_s;
    _Float16 * out;
    uint16_t * out_amax;
};

using Path1Fp16Shape = conv::Shape<kFeatures, 1, 1, 1, kFeatures, 8, false, true>;

struct Path1Fp16Layout : conv::Runs<Path1Fp16Shape> {
    static const _Float16 * input(const Path1Fp16Arguments & a) { return a.input; }
    static int height(const Path1Fp16Arguments & a) { return a.height; }
    static int width(const Path1Fp16Arguments & a) { return a.width; }
    static int output_height(const Path1Fp16Arguments & a) { return a.height; }
    static int output_width(const Path1Fp16Arguments & a) { return a.width; }
    static const uint8_t * stream(const Path1Fp16Arguments & a) { return a.weights; }
    static int first_block(const Path1Fp16Arguments &) { return 0; }
    static int blocks(const Path1Fp16Arguments &) { return kFeatures / 32; }
    static void write(const Path1Fp16Arguments &, const conv::Position &, int, Vector<_Float16>, int) {}
};

struct Path1Fp16WriteScaledAmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kPairs = kFeatures / 64;

    template <int kParts>
    static void run(const Path1Fp16Arguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<primitives::convolution_fp16::Outputs<Path1Fp16Layout>> outputs) {
        const int first_row = Path1Fp16Shape::kRows * part.index / kParts;
        const int end_row = Path1Fp16Shape::kRows * (part.index + 1) / kParts;
        const int pixels = a.height * a.width;
        const int unit_pixel = unit.index * 32 * Path1Fp16Shape::kRows;
        Vector<_Float16> inv_s[kPairs];
#pragma clang loop unroll(full)
        for (int p = 0; p < kPairs; p++) {
            inv_s[p] = to_float16(vector::load(a.out_inv_s + 64 * p), vector::load(a.out_inv_s + 64 * p + 32));
        }
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);

        for (int row = first_row; row < end_row; row++) {
            const int row_pixel = unit_pixel + 32 * row;
            if (row_pixel >= pixels) break;
            const int count = pixels - row_pixel < 32 ? pixels - row_pixel : 32;
            const Vector<_Float16> * tiles =
                outputs.data + static_cast<size_t>(row) * Path1Fp16Layout::kRunBlocks * tile::fp16::kVectors;

            int line = 0;
            for (; 2 * line + 4 <= count; line += 2) {
                const int px = row_pixel + 2 * line;
                auto * dst0 = vector::vectors(a.out + static_cast<size_t>(px) * kFeatures);
                auto * dst1 = dst0 + kPairs;
                auto * dst2 = dst1 + kPairs;
                auto * dst3 = dst2 + kPairs;
                Vector<int16_t> m0 = Vector<int16_t>::zero();
                Vector<int16_t> m1 = Vector<int16_t>::zero();
                Vector<int16_t> m2 = Vector<int16_t>::zero();
                Vector<int16_t> m3 = Vector<int16_t>::zero();
#pragma clang loop unroll(full)
                for (int p = 0; p < kPairs; p++) {
                    const Vector<_Float16> * left = tiles + static_cast<size_t>(2 * p) * tile::fp16::kVectors;
                    const Vector<_Float16> * right = left + tile::fp16::kVectors;
                    const VectorPair<_Float16> pair0 = tile::fp16::rows_of_lines(left[line], right[line]);
                    const VectorPair<_Float16> pair1 = tile::fp16::rows_of_lines(left[line + 1], right[line + 1]);
                    const Vector<_Float16> v0 = pair0.low() * inv_s[p];
                    const Vector<_Float16> v1 = pair0.high() * inv_s[p];
                    const Vector<_Float16> v2 = pair1.low() * inv_s[p];
                    const Vector<_Float16> v3 = pair1.high() * inv_s[p];
                    dst0[p] = v0;
                    dst1[p] = v1;
                    dst2[p] = v2;
                    dst3[p] = v3;
                    m0 = max(m0, vector::reinterpret<int16_t>(v0) & magnitude);
                    m1 = max(m1, vector::reinterpret<int16_t>(v1) & magnitude);
                    m2 = max(m2, vector::reinterpret<int16_t>(v2) & magnitude);
                    m3 = max(m3, vector::reinterpret<int16_t>(v3) & magnitude);
                }
                uint16_t bits[4];
                vector::max_f16_magnitude_bits_of_four(m0, m1, m2, m3, bits);
                a.out_amax[px] = bits[0];
                a.out_amax[px + 1] = bits[1];
                a.out_amax[px + 2] = bits[2];
                a.out_amax[px + 3] = bits[3];
            }
            for (; 2 * line < count; line++) {
                const int px = row_pixel + 2 * line;
                const bool has_odd = 2 * line + 1 < count;
                auto * dst0 = vector::vectors(a.out + static_cast<size_t>(px) * kFeatures);
                auto * dst1 = dst0 + kPairs;
                Vector<int16_t> m0 = Vector<int16_t>::zero();
                Vector<int16_t> m1 = Vector<int16_t>::zero();
#pragma clang loop unroll(full)
                for (int p = 0; p < kPairs; p++) {
                    const Vector<_Float16> * left = tiles + static_cast<size_t>(2 * p) * tile::fp16::kVectors;
                    const Vector<_Float16> * right = left + tile::fp16::kVectors;
                    const VectorPair<_Float16> pair = tile::fp16::rows_of_lines(left[line], right[line]);
                    const Vector<_Float16> v0 = pair.low() * inv_s[p];
                    dst0[p] = v0;
                    m0 = max(m0, vector::reinterpret<int16_t>(v0) & magnitude);
                    if (has_odd) {
                        const Vector<_Float16> v1 = pair.high() * inv_s[p];
                        dst1[p] = v1;
                        m1 = max(m1, vector::reinterpret<int16_t>(v1) & magnitude);
                    }
                }
                a.out_amax[px] = vector::max_f16_magnitude_bits(m0);
                if (has_odd) a.out_amax[px + 1] = vector::max_f16_magnitude_bits(m1);
            }
        }
    }
};

using Path1Fp16Schedule = schedule::Pipeline<
    Path1Fp16Arguments,
    schedule::Chain<
        schedule::Stage<primitives::convolution_fp16::Im2col<Path1Fp16Arguments, Path1Fp16Layout>,
                        schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<conv::kRing>>,
        schedule::Stage<primitives::convolution_fp16::Multiply<Path1Fp16Arguments, Path1Fp16Layout>,
                        schedule::OnDriver<0>, schedule::Ring<conv::kRing>>,
        schedule::Stage<Path1Fp16WriteScaledAmax, schedule::OnWorkers<1>, schedule::Split<4>>>,
    conv::RunUnits<Path1Fp16Layout>>;

struct Path1Fp16Of {
    static Path1Fp16Arguments of(
        const Trunk<Reads<Upsampled<1>>, Writes<Path<1>>, Writes<Path1Amax>> & a) {
        const TrunkValues & v = a;
        return {a.read<Upsampled<1>>(),
                PathGrid<1>::rows(v),
                PathGrid<1>::columns(v),
                convolution_weights(*v.head, convolution::kRefine1Output),
                w8a8_convolution_inverse_smooth(*v.head, convolution::kOutputConv1),
                a.write<Path<1>>(),
                a.write<Path1Amax>()};
    }
};

template <int kChannels>
struct ToPositionedRowsW8a8 {
    using Output = _Float16;
    static constexpr bool kTransposed = false;
    static constexpr int kTransposedKernel = 1;
    static constexpr int kTransposedChannels = kChannels;
    struct Arguments {
        const float * columns;
        const float * rows;
    };
    static_assert(kChannels % 128 == 0);

    [[gnu::always_inline]] static bool has_dual_prefetch(const Arguments &) { return false; }
    [[gnu::always_inline]] static void prefetch(const Arguments &, int, int, int, int) {}
    [[gnu::always_inline]] static void prefetch_primary(const Arguments &, int, int, int, int) {}
    [[gnu::always_inline]] static void prefetch_secondary(const Arguments &, int, int, int, int) {}

    [[gnu::always_inline]] static Vector<_Float16> transform(const Arguments & a, const conv_w8a8::Position & position,
                                                             int column, Vector<_Float16> row) {
        if (a.columns != nullptr) {
            const float * table =
                column < kChannels / 2
                    ? a.columns + static_cast<size_t>(position.x) * (kChannels / 2) + column
                    : a.rows + static_cast<size_t>(position.y) * (kChannels / 2) + (column - kChannels / 2);
            row = row + to_float16(vector::load_unaligned(table), vector::load_unaligned(table + 32));
        }
        return row;
    }

    [[gnu::always_inline]] static void store(_Float16 * out, const Arguments &, const conv_w8a8::Position & position,
                                             int column, Vector<_Float16> row, int) {
        vector::store(out + static_cast<size_t>(position.pixel) * kChannels + column, row);
    }
};

template <class W, class InputGrid, class OutputGrid>
inline w8a8_maps::Values<W> w8a8_values(const TrunkValues & a, int which, const uint16_t * in_amax, float * row_scales,
                                        int next_conv, uint16_t * out_amax, const typename W::Arguments & out = {}) {
    return {InputGrid::rows(a),
            InputGrid::columns(a),
            OutputGrid::rows(a),
            OutputGrid::columns(a),
            w8a8_convolution_weights(*a.head, which),
            w8a8_convolution_scales(*a.head, which),
            w8a8_convolution_bias(*a.head, which),
            w8a8_convolution_inverse_smooth(*a.head, which),
            in_amax,
            row_scales,
            next_conv >= 0 ? w8a8_convolution_inverse_smooth(*a.head, next_conv) : nullptr,
            out_amax,
            out};
}

template <int kOutput, int kNextConv = -1, bool kHasNext = (kNextConv >= 0)>
struct W8a8ProjectionOf;

template <int kOutput, int kNextConv>
struct W8a8ProjectionOf<kOutput, kNextConv, false> {
    using W = ToPositionedRowsW8a8<kProjectChannels[kOutput]>;
    static w8a8_maps::Values<W> of(const Trunk<Writes<W8a8RowScales>> & a) {
        const TrunkValues & v = a;
        const float * columns = v.positions != nullptr ? v.positions + position_offset(v, kOutput) : nullptr;
        const float * rows =
            columns != nullptr ? columns + static_cast<size_t>(v.patch_columns) * kProjectChannels[kOutput] / 2
                               : nullptr;
        return w8a8_values<W, PatchGrid, PatchGrid>(v, convolution::kProject0 + kOutput, nullptr,
                                                    a.template write<W8a8RowScales>(), -1, nullptr, {columns, rows});
    }
};

template <int kOutput, int kNextConv>
struct W8a8ProjectionOf<kOutput, kNextConv, true> {
    using W = ToPositionedRowsW8a8<kProjectChannels[kOutput]>;
    static w8a8_maps::Values<W> of(const Trunk<Writes<ProjectedAmax<kOutput>>, Writes<W8a8RowScales>> & a) {
        const TrunkValues & v = a;
        const float * columns = v.positions != nullptr ? v.positions + position_offset(v, kOutput) : nullptr;
        const float * rows =
            columns != nullptr ? columns + static_cast<size_t>(v.patch_columns) * kProjectChannels[kOutput] / 2
                               : nullptr;
        return w8a8_values<W, PatchGrid, PatchGrid>(v, convolution::kProject0 + kOutput, nullptr,
                                                    a.template write<W8a8RowScales>(), kNextConv,
                                                    a.template write<ProjectedAmax<kOutput>>(), {columns, rows});
    }
};

template <int kWidth, int kOutput, int kNextConv = -1>
using W8a8ProjectionEntries = schedule::Sequence<
    schedule::Bound<TokenNormSchedule<kWidth>, TokenNormOf<kOutput, kWidth>>,
    w8a8_maps::ConvolutionEntries<conv_w8a8::Shape<kWidth, 1, 1, 1, kProjectChannels[kOutput], 2>,
                                  ToPositionedRowsW8a8<kProjectChannels[kOutput]>, W8a8ProjectionOf<kOutput, kNextConv>,
                                  NormalizedTokens<kWidth>, ProjectedMap<kOutput>>>;

template <int kConvolution, int kKernel, int kOutput, int kLayer, int kNextConv>
struct W8a8TransposedOf {
    using W = conv_w8a8::ToTransposed<kKernel, kProjectChannels[kOutput]>;
    static w8a8_maps::Values<W> of(const Trunk<Writes<ResizedAmax<kLayer>>, Writes<W8a8RowScales>> & a) {
        const TrunkValues & v = a;
        return w8a8_values<W, PatchGrid, PatchGrid>(v, kConvolution, nullptr, a.template write<W8a8RowScales>(),
                                                    kNextConv, a.template write<ResizedAmax<kLayer>>(),
                                                    {v.patch_columns});
    }
};

template <int kConvolution, class InputGrid, class OutputGrid, class W, class InAmax, int kNextConv = -1,
          class OutAmax = void, bool kHasNext = (kNextConv >= 0)>
struct W8a8SpatialOf;

template <int kConvolution, class InputGrid, class OutputGrid, class W, class InAmax, int kNextConv, class OutAmax>
struct W8a8SpatialOf<kConvolution, InputGrid, OutputGrid, W, InAmax, kNextConv, OutAmax, false> {
    static w8a8_maps::Values<W> of(const Trunk<Reads<InAmax>, Writes<W8a8RowScales>> & a) {
        return w8a8_values<W, InputGrid, OutputGrid>(a, kConvolution, a.template read<InAmax>(),
                                                     a.template write<W8a8RowScales>(), -1, nullptr);
    }
};

template <int kConvolution, class InputGrid, class OutputGrid, class W, class InAmax, int kNextConv, class OutAmax>
struct W8a8SpatialOf<kConvolution, InputGrid, OutputGrid, W, InAmax, kNextConv, OutAmax, true> {
    static w8a8_maps::Values<W> of(const Trunk<Reads<InAmax>, Writes<OutAmax>, Writes<W8a8RowScales>> & a) {
        return w8a8_values<W, InputGrid, OutputGrid>(a, kConvolution, a.template read<InAmax>(),
                                                     a.template write<W8a8RowScales>(), kNextConv,
                                                     a.template write<OutAmax>());
    }
};

template <int kConvolution, class InputGrid, class OutputGrid, class W, int kNextConv = -1, class OutAmax = void,
          bool kHasNext = (kNextConv >= 0)>
struct W8a8PointwiseOf;

template <int kConvolution, class InputGrid, class OutputGrid, class W, int kNextConv, class OutAmax>
struct W8a8PointwiseOf<kConvolution, InputGrid, OutputGrid, W, kNextConv, OutAmax, false> {
    static w8a8_maps::Values<W> of(const Trunk<Writes<W8a8RowScales>> & a) {
        return w8a8_values<W, InputGrid, OutputGrid>(a, kConvolution, nullptr, a.template write<W8a8RowScales>(), -1,
                                                     nullptr);
    }
};

template <int kConvolution, class InputGrid, class OutputGrid, class W, int kNextConv, class OutAmax>
struct W8a8PointwiseOf<kConvolution, InputGrid, OutputGrid, W, kNextConv, OutAmax, true> {
    static w8a8_maps::Values<W> of(const Trunk<Writes<OutAmax>, Writes<W8a8RowScales>> & a) {
        return w8a8_values<W, InputGrid, OutputGrid>(a, kConvolution, nullptr, a.template write<W8a8RowScales>(),
                                                     kNextConv, a.template write<OutAmax>());
    }
};

template <int kConvolution, int kLayer, class X>
struct W8a8ScaleOf {
    static conv_w8a8::ScaleAndAmaxArguments of(
        const Trunk<Reads<X>, Writes<ScaledFeatures<kLayer>>, Writes<ScaledAmax<kLayer>>> & a) {
        const TrunkValues & v = a;
        return {a.template read<X>(),
                w8a8_convolution_inverse_smooth(*v.head, kConvolution),
                a.template write<ScaledFeatures<kLayer>>(),
                a.template write<ScaledAmax<kLayer>>(),
                LayerGrid<kLayer>::rows(v) * LayerGrid<kLayer>::columns(v)};
    }
};

template <int kConvolution, int kLayer, class X>
struct W8a8ResidualOf {
    using W = conv_w8a8::ToRows<kFeatures, true>;
    static w8a8_maps::Values<W> of(
        const Trunk<Reads<HiddenAmax<kLayer>>, Reads<X>, Writes<W8a8RowScales>> & a) {
        return w8a8_values<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(
            a, kConvolution, a.template read<HiddenAmax<kLayer>>(), a.template write<W8a8RowScales>(), -1, nullptr,
            {a.template read<X>(), nullptr});
    }
};

template <int kConvolution, int kLayer, class X, class Skip>
struct W8a8FusedResidualOf {
    using W = conv_w8a8::ToRows<kFeatures, true>;
    static w8a8_maps::Values<W> of(
        const Trunk<Reads<HiddenAmax<kLayer>>, Reads<X>, Reads<Skip>, Writes<W8a8RowScales>> & a) {
        return w8a8_values<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(
            a, kConvolution, a.template read<HiddenAmax<kLayer>>(), a.template write<W8a8RowScales>(), -1, nullptr,
            {a.template read<X>(), a.template read<Skip>()});
    }
};

template <int kTaps, int kRows>
using W8a8Features = conv_w8a8::Shape<kFeatures, kTaps, kTaps, 1, kFeatures, kRows>;

template <int kConvolution, int kLayer, class X>
using W8a8ResidualHiddenEntries = schedule::Sequence<
    schedule::Bound<conv_w8a8::ScaleAndAmaxSchedule<kFeatures, true>, W8a8ScaleOf<kConvolution, kLayer, X>>,
    w8a8_maps::ConvolutionEntries<
        W8a8Features<3, 4>, conv_w8a8::ToRows<kFeatures, false, true>,
        W8a8SpatialOf<kConvolution, LayerGrid<kLayer>, LayerGrid<kLayer>, conv_w8a8::ToRows<kFeatures, false, true>,
                      ScaledAmax<kLayer>, kConvolution + 1, HiddenAmax<kLayer>>,
        ScaledFeatures<kLayer>, ResidualHidden<kLayer>>>;

template <int kConvolution, int kLayer, class X, class Out>
using W8a8ResidualUnitEntries = schedule::Sequence<
    W8a8ResidualHiddenEntries<kConvolution, kLayer, X>,
    w8a8_maps::ConvolutionEntries<W8a8Features<3, 4>, conv_w8a8::ToRows<kFeatures, true>,
                                  W8a8ResidualOf<kConvolution + 1, kLayer, X>, ResidualHidden<kLayer>, Out>>;

template <int kConvolution, int kLayer, class X, class Skip, class Out>
using W8a8FusedResidualUnitEntries = schedule::Sequence<
    W8a8ResidualHiddenEntries<kConvolution, kLayer, X>,
    w8a8_maps::ConvolutionEntries<W8a8Features<3, 4>, conv_w8a8::ToRows<kFeatures, true>,
                                  W8a8FusedResidualOf<kConvolution + 1, kLayer, X, Skip>, ResidualHidden<kLayer>, Out>>;

using W8a8Refine4Entries =
    schedule::Sequence<W8a8ResidualUnitEntries<convolution::kRefine4Unit2Conv1, 4, LayerFeatures<4>, Refined<4>>,
                       ResampleEntries<kFeatures, UpsampleOf<4>>, PathEntries<4, convolution::kRefine4Output>>;

template <int kLayer, int kFirst>
using W8a8RefineEntries = schedule::Sequence<
    W8a8FusedResidualUnitEntries<kFirst, kLayer, LayerFeatures<kLayer>, Path<kLayer + 1>, Fused<kLayer>>,
    W8a8ResidualUnitEntries<kFirst + 2, kLayer, Fused<kLayer>, Refined<kLayer>>,
    ResampleEntries<kFeatures, UpsampleOf<kLayer>>, PathEntries<kLayer, kFirst + 4>>;

using W8a8Refine1Entries = schedule::Sequence<
    W8a8FusedResidualUnitEntries<convolution::kRefine1Unit1Conv1, 1, LayerFeatures<1>, Path<2>, Fused<1>>,
    W8a8ResidualUnitEntries<convolution::kRefine1Unit2Conv1, 1, Fused<1>, Refined<1>>,
    ResampleEntries<kFeatures, UpsampleOf<1>>, schedule::Bound<Path1Fp16Schedule, Path1Fp16Of>>;

template <int kChannels, int kRows, int kConvolution, class In, class InAmax, int kLayer>
using W8a8LayerRnEntries = w8a8_maps::ConvolutionEntries<
    conv_w8a8::Shape<kChannels, 3, 3, 1, kFeatures, kRows>, conv_w8a8::ToRows<kFeatures>,
    W8a8SpatialOf<kConvolution, LayerGrid<kLayer>, LayerGrid<kLayer>, conv_w8a8::ToRows<kFeatures>, InAmax>, In,
    LayerFeatures<kLayer>>;

template <int kWidth>
using W8a8TrunkEntries = schedule::Sequence<
    W8a8ProjectionEntries<kWidth, 0>, W8a8ProjectionEntries<kWidth, 1>,
    W8a8ProjectionEntries<kWidth, 2, convolution::kLayer3Rn>,
    W8a8ProjectionEntries<kWidth, 3, convolution::kResize3>,
    w8a8_maps::ConvolutionEntries<conv_w8a8::Shape<256, 1, 1, 1, 16 * 256, 1>, conv_w8a8::ToTransposed<4, 256>,
                                  W8a8TransposedOf<convolution::kResize0, 4, 0, 1, convolution::kLayer1Rn>,
                                  ProjectedMap<0>, ResizedMap<1>>,
    w8a8_maps::ConvolutionEntries<conv_w8a8::Shape<512, 1, 1, 1, 4 * 512, 2>, conv_w8a8::ToTransposed<2, 512>,
                                  W8a8TransposedOf<convolution::kResize1, 2, 1, 2, convolution::kLayer2Rn>,
                                  ProjectedMap<1>, ResizedMap<2>>,
    w8a8_maps::ConvolutionEntries<
        conv_w8a8::Shape<1024, 3, 3, 2, 1024, 1>, conv_w8a8::ToRows<1024>,
        W8a8SpatialOf<convolution::kResize3, PatchGrid, LayerGrid<4>, conv_w8a8::ToRows<1024>, ProjectedAmax<3>,
                      convolution::kLayer4Rn, ResizedAmax<4>>,
        ProjectedMap<3>, ResizedMap<4>>,
    W8a8LayerRnEntries<256, 4, convolution::kLayer1Rn, ResizedMap<1>, ResizedAmax<1>, 1>,
    W8a8LayerRnEntries<512, 2, convolution::kLayer2Rn, ResizedMap<2>, ResizedAmax<2>, 2>,
    W8a8LayerRnEntries<1024, 1, convolution::kLayer3Rn, ProjectedMap<2>, ProjectedAmax<2>, 3>,
    W8a8LayerRnEntries<1024, 1, convolution::kLayer4Rn, ResizedMap<4>, ResizedAmax<4>, 4>, W8a8Refine4Entries,
    W8a8RefineEntries<3, convolution::kRefine3Unit1Conv1>, W8a8RefineEntries<2, convolution::kRefine2Unit1Conv1>,
    W8a8Refine1Entries,
    w8a8_maps::ConvolutionEntries<
        conv_w8a8::Shape<kFeatures, 3, 3, 1, kHeadFeatures, 4>, conv_w8a8::ToRows<kHeadFeatures>,
        W8a8SpatialOf<convolution::kOutputConv1, PathGrid<1>, PathGrid<1>, conv_w8a8::ToRows<kHeadFeatures>, Path1Amax>,
        Path<1>, HeadFeatures>>;

}
