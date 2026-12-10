#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::dpt_head {

constexpr int kKeptOutputs = 4;
constexpr int kFeatures = 256;
constexpr int kHeadFeatures = 128;
constexpr int kHiddenFeatures = 32;
constexpr int kPredictionTokenWidth = 2048;
inline constexpr int kProjectChannels[kKeptOutputs] = {256, 512, 1024, 1024};

struct HeadWeights {
    LayerWeights parts[protocol::dpt_head::convolution::kCount + 1];
};

runtime::Status load_head(const runtime::Session & session, const int32_t * references, HeadWeights * head);

int position_table_values(int patch_rows, int patch_columns, int patch_size);

const uint8_t * convolution_weights(const HeadWeights & head, int which);

namespace convolution = protocol::dpt_head::convolution;
namespace convolution_part = protocol::dpt_head::convolution_part;
namespace prediction_part = protocol::dpt_head::prediction_part;
namespace conv = kernels::convolution_fp16;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

template <int kTaps, int kRows, bool kReluInput = false>
using Features = conv::Shape<kFeatures, kTaps, kTaps, 1, kFeatures, kRows, kReluInput, true>;

struct Geometry {
    int patch_rows;
    int patch_columns;
    int height;
    int width;
};

constexpr Geometry image_geometry(int patch_rows, int patch_columns, int patch_size) {
    return {patch_rows, patch_columns, patch_rows * patch_size, patch_columns * patch_size};
}

constexpr int halved(int count) {
    return (count - 1) / 2 + 1;
}

struct PatchGrid {
    static constexpr int rows(const Geometry & g) { return g.patch_rows; }
    static constexpr int columns(const Geometry & g) { return g.patch_columns; }
};

template <int kLayer>
struct LayerGrid {
    static_assert(kLayer >= 1 && kLayer <= 4);
    static constexpr int rows(const Geometry & g) {
        if constexpr (kLayer == 4) {
            return halved(g.patch_rows);
        } else {
            return g.patch_rows << (3 - kLayer);
        }
    }
    static constexpr int columns(const Geometry & g) {
        if constexpr (kLayer == 4) {
            return halved(g.patch_columns);
        } else {
            return g.patch_columns << (3 - kLayer);
        }
    }
};

template <int kLayer>
struct PathGrid {
    static_assert(kLayer >= 1 && kLayer <= 4);
    static constexpr int rows(const Geometry & g) { return g.patch_rows << (4 - kLayer); }
    static constexpr int columns(const Geometry & g) { return g.patch_columns << (4 - kLayer); }
};

struct ImageGrid {
    static constexpr int rows(const Geometry & g) { return g.height; }
    static constexpr int columns(const Geometry & g) { return g.width; }
};

template <class Grid, int kChannels, class T = _Float16, schedule::Memory kMemory = schedule::Memory::kChosen>
struct Map : schedule::Tensor<T, kMemory> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(Grid::rows(g)) * Grid::columns(g) * kChannels * sizeof(T);
    }
};

template <int kWidth>
struct NormalizedTokens : Map<PatchGrid, kWidth> {};

template <int kOutput>
struct ProjectedMap : Map<PatchGrid, kProjectChannels[kOutput]> {};

template <int kLayer>
struct ResizedMap : Map<LayerGrid<kLayer>, kProjectChannels[kLayer - 1]> {};

template <int kLayer>
struct LayerFeatures : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct ResidualHidden : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Fused : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Refined : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Upsampled : Map<PathGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Path : Map<PathGrid<kLayer>, kFeatures> {};

struct HeadFeatures : Map<PathGrid<1>, kHeadFeatures> {};

struct ImageFeatures : Map<ImageGrid, kHeadFeatures> {};

struct HiddenRows : Map<ImageGrid, kHiddenFeatures, float> {};

struct ColumnSource {
    int16_t first;
    int16_t second;
    _Float16 weight0;
    _Float16 weight1;
};

struct ColumnSources : schedule::Tensor<ColumnSource, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const int columns = PathGrid<1>::columns(g) > g.width ? PathGrid<1>::columns(g) : g.width;
        return static_cast<size_t>(columns) * sizeof(ColumnSource);
    }
};

struct ColumnPositionHalves : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const int columns = PathGrid<1>::columns(g) > g.width ? PathGrid<1>::columns(g) : g.width;
        return static_cast<size_t>(columns) * 64 * sizeof(_Float16);
    }
};

struct TrunkValues : Geometry {
    const HeadWeights * head;
    const _Float16 * kept[kKeptOutputs];
    int first_token;
    const float * norm_gamma;
    const float * norm_beta;
    const float * positions;
};

template <class... Edges>
using Trunk = schedule::Placed<TrunkValues, Edges...>;

constexpr size_t position_offset(const Geometry & g, int output) {
    size_t offset = 0;
    for (int k = 0; k < output; k++) {
        offset += static_cast<size_t>(g.patch_columns + g.patch_rows) * kProjectChannels[k] / 2;
    }
    return offset;
}

template <class W, class InputGrid, class OutputGrid>
fp16_maps::Values<W> convolution_values(const TrunkValues & a, int which, const typename W::Arguments & out = {}) {
    return {InputGrid::rows(a),
            InputGrid::columns(a),
            OutputGrid::rows(a),
            OutputGrid::columns(a),
            convolution_weights(*a.head, which),
            out};
}

struct TokenNormArguments {
    const _Float16 * tokens;
    const float * gamma;
    const float * beta;
    _Float16 * normalized;
    int count;
};

template <int kWidthValue>
struct TokenNormLayout {
    static constexpr int kWidth = kWidthValue;
    static const _Float16 * tokens(const TokenNormArguments & a) { return a.tokens; }
    static const float * gamma(const TokenNormArguments & a) { return a.gamma; }
    static const float * beta(const TokenNormArguments & a) { return a.beta; }
    static _Float16 * normalized(const TokenNormArguments & a) { return a.normalized; }
};

template <class L, class A>
concept TokenRowsLayout = requires(const A & a) {
    { L::kWidth } -> std::convertible_to<int>;
    { L::tokens(a) } -> std::convertible_to<const _Float16 *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::normalized(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, TokenRowsLayout<A> L>
struct TokenNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const auto * x = vector::vectors(L::tokens(a) + static_cast<size_t>(unit.index) * L::kWidth);
        vector::prefetch_to_l2(x + L::kWidth / 64, L::kWidth * 2, L::kWidth * 2, 1);
        tile::layer_norm_f16_row<L::kWidth / 32>(
            x, vector::vectors(L::normalized(a) + static_cast<size_t>(unit.index) * L::kWidth),
            vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)), 1e-5f);
    }
};

struct TokenUnits {
    static int units(const TokenNormArguments & a) { return a.count; }
};

template <int kWidth>
using TokenNormSchedule =
    schedule::WorkerPipeline<TokenNormArguments, TokenNorm<TokenNormArguments, TokenNormLayout<kWidth>>, TokenUnits>;

template <int kOutput, int kWidth>
struct TokenNormOf {
    static TokenNormArguments of(const Trunk<Writes<NormalizedTokens<kWidth>>> & a) {
        const TrunkValues & values = a;
        return {values.kept[kOutput] + static_cast<size_t>(values.first_token) * kWidth, values.norm_gamma,
                values.norm_beta, a.template write<NormalizedTokens<kWidth>>(),
                values.patch_rows * values.patch_columns};
    }
};

template <int kChannels>
struct ToPositionedRows {
    using Output = _Float16;
    struct Arguments {
        const float * columns;
        const float * rows;
    };
    static_assert(kChannels % 128 == 0);

    [[gnu::always_inline]] static void write(_Float16 * out, const Arguments & a, const conv::Position & position,
                                             int column, Vector<_Float16> row, int) {
        if (a.columns != nullptr) {
            const float * table =
                column < kChannels / 2
                    ? a.columns + static_cast<size_t>(position.x) * (kChannels / 2) + column
                    : a.rows + static_cast<size_t>(position.y) * (kChannels / 2) + (column - kChannels / 2);
            row = row + to_float16(vector::load_unaligned(table), vector::load_unaligned(table + 32));
        }
        vector::store(out + static_cast<size_t>(position.pixel) * kChannels + column, row);
    }
};

template <int kOutput>
struct ProjectionOf {
    using W = ToPositionedRows<kProjectChannels[kOutput]>;
    static fp16_maps::Values<W> of(const TrunkValues & a) {
        const float * columns = a.positions != nullptr ? a.positions + position_offset(a, kOutput) : nullptr;
        const float * rows =
            columns != nullptr ? columns + static_cast<size_t>(a.patch_columns) * kProjectChannels[kOutput] / 2
                               : nullptr;
        return convolution_values<W, PatchGrid, PatchGrid>(a, convolution::kProject0 + kOutput, {columns, rows});
    }
};

template <int kWidth, int kOutput>
using ProjectionEntries = schedule::Sequence<
    schedule::Bound<TokenNormSchedule<kWidth>, TokenNormOf<kOutput, kWidth>>,
    fp16_maps::ConvolutionEntries<conv::Shape<kWidth, 1, 1, 1, kProjectChannels[kOutput], 1, false, true>,
                                  ToPositionedRows<kProjectChannels[kOutput]>, ProjectionOf<kOutput>,
                                  NormalizedTokens<kWidth>, ProjectedMap<kOutput>>>;

template <int kConvolution, int kKernel, int kOutput>
struct TransposedOf {
    using W = conv::ToTransposed<kKernel, kProjectChannels[kOutput]>;
    static fp16_maps::Values<W> of(const TrunkValues & a) {
        return convolution_values<W, PatchGrid, PatchGrid>(a, kConvolution, {a.patch_columns});
    }
};

template <int kConvolution, class InputGrid, class OutputGrid, class W>
struct RowsOf {
    static fp16_maps::Values<W> of(const TrunkValues & a) {
        return convolution_values<W, InputGrid, OutputGrid>(a, kConvolution);
    }
};

template <int kConvolution, int kLayer, class X>
struct ResidualOf {
    using W = conv::ToRows<kFeatures, true>;
    static fp16_maps::Values<W> of(const Trunk<Reads<X>> & a) {
        return convolution_values<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(a, kConvolution,
                                                                           {a.template read<X>(), nullptr});
    }
};

template <int kConvolution, int kLayer, class X, class Skip>
struct FusedResidualOf {
    using W = conv::ToRows<kFeatures, true>;
    static fp16_maps::Values<W> of(const Trunk<Reads<X>, Reads<Skip>> & a) {
        return convolution_values<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(
            a, kConvolution, {a.template read<X>(), a.template read<Skip>()});
    }
};

template <int kConvolution, int kLayer, class X>
using ResidualHiddenEntries = fp16_maps::ConvolutionEntries<
    Features<3, 4, true>, conv::ToRows<kFeatures, false, true>,
    RowsOf<kConvolution, LayerGrid<kLayer>, LayerGrid<kLayer>, conv::ToRows<kFeatures, false, true>>, X,
    ResidualHidden<kLayer>>;

template <int kConvolution, int kLayer, class X, class Out>
using ResidualUnitEntries = schedule::Sequence<
    ResidualHiddenEntries<kConvolution, kLayer, X>,
    fp16_maps::ConvolutionEntries<Features<3, 4>, conv::ToRows<kFeatures, true>,
                                  ResidualOf<kConvolution + 1, kLayer, X>, ResidualHidden<kLayer>, Out>>;

template <int kConvolution, int kLayer, class X, class Skip, class Out>
using FusedResidualUnitEntries = schedule::Sequence<
    ResidualHiddenEntries<kConvolution, kLayer, X>,
    fp16_maps::ConvolutionEntries<Features<3, 4>, conv::ToRows<kFeatures, true>,
                                  FusedResidualOf<kConvolution + 1, kLayer, X, Skip>, ResidualHidden<kLayer>, Out>>;

struct ResampleArguments {
    const _Float16 * source;
    _Float16 * destination;
    ColumnSource * columns;
    const float * column_positions;
    const float * row_positions;
    int input_rows;
    int input_columns;
    int output_rows;
    int output_columns;
    bool accumulate;
    _Float16 * column_position_halves = nullptr;
};

template <int kChannelsValue>
struct ResampleLayout {
    static constexpr int kChannels = kChannelsValue;
    static const _Float16 * source(const ResampleArguments & a) { return a.source; }
    static _Float16 * destination(const ResampleArguments & a) { return a.destination; }
    static const ColumnSource * columns(const ResampleArguments & a) { return a.columns; }
    static const float * column_positions(const ResampleArguments & a) { return a.column_positions; }
    static const _Float16 * column_position_halves(const ResampleArguments & a) { return a.column_position_halves; }
    static const float * row_positions(const ResampleArguments & a) { return a.row_positions; }
    static int input_rows(const ResampleArguments & a) { return a.input_rows; }
    static int input_columns(const ResampleArguments & a) { return a.input_columns; }
    static int output_rows(const ResampleArguments & a) { return a.output_rows; }
    static int output_columns(const ResampleArguments & a) { return a.output_columns; }
    static bool accumulate(const ResampleArguments & a) { return a.accumulate; }
};

template <class L, class A>
concept ResampledRowsLayout = requires(const A & a) {
    { L::kChannels } -> std::convertible_to<int>;
    { L::source(a) } -> std::convertible_to<const _Float16 *>;
    { L::destination(a) } -> std::convertible_to<_Float16 *>;
    { L::columns(a) } -> std::convertible_to<const ColumnSource *>;
    { L::column_positions(a) } -> std::convertible_to<const float *>;
    { L::column_position_halves(a) } -> std::convertible_to<const _Float16 *>;
    { L::row_positions(a) } -> std::convertible_to<const float *>;
    { L::input_rows(a) } -> std::convertible_to<int>;
    { L::input_columns(a) } -> std::convertible_to<int>;
    { L::output_rows(a) } -> std::convertible_to<int>;
    { L::output_columns(a) } -> std::convertible_to<int>;
    { L::accumulate(a) } -> std::convertible_to<bool>;
};

template <int kVectors, bool kHasPos, bool kAccumulate>
[[gnu::noinline]] inline void resample_horizontal(const Vector<_Float16> * __restrict vrow,
                                                  const ColumnSource * __restrict columns,
                                                  const Vector<_Float16> * __restrict col_pos,
                                                  Vector<_Float16> row_pos, int output_columns,
                                                  Vector<_Float16> * __restrict out) {
    for (int ox = 0; ox < output_columns; ox++) {
        const ColumnSource column = columns[ox];
        const Vector<_Float16> wx0 = Vector<_Float16>::splat(column.weight0);
        const Vector<_Float16> wx1 = Vector<_Float16>::splat(column.weight1);
        const Vector<_Float16> * p0 = vrow + static_cast<size_t>(column.first) * kVectors;
        const Vector<_Float16> * p1 = vrow + static_cast<size_t>(column.second) * kVectors;
#pragma clang loop unroll(full)
        for (int k = 0; k < kVectors; k++) {
            Vector<_Float16> v = p0[k] * wx0 + p1[k] * wx1;
            if constexpr (kAccumulate) v = v + out[ox * kVectors + k];
            if constexpr (kHasPos) {
                v = v + (k == 0 ? col_pos[ox] : row_pos);
            }
            out[ox * kVectors + k] = v;
        }
    }
}

template <class A, ResampledRowsLayout<A> L>
struct ResampleRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kVectors = L::kChannels / 64;
    struct VerticalRow : schedule::Staging<Vector<_Float16>> {
        static size_t count(const A & a) { return static_cast<size_t>(L::input_columns(a)) * kVectors; }
    };

    static void run(const A & a, schedule::Unit unit, schedule::Local<VerticalRow> vertical) {
        const int oy = unit.index;
        const int input_rows = L::input_rows(a);
        const int input_columns = L::input_columns(a);
        const int output_rows = L::output_rows(a);
        const int output_columns = L::output_columns(a);
        const _Float16 * source = L::source(a);
        _Float16 * destination = L::destination(a);
        const ColumnSource * columns = L::columns(a);
        const _Float16 * col_pos_halves = L::column_position_halves(a);
        const bool has_pos = col_pos_halves != nullptr;
        const bool accumulate = L::accumulate(a);

        const float fy = output_rows > 1 ? static_cast<float>(oy) * static_cast<float>(input_rows - 1) /
                                               static_cast<float>(output_rows - 1)
                                         : 0.0f;
        const int y0 = static_cast<int>(fy);
        const int y1 = y0 + 1 < input_rows ? y0 + 1 : y0;
        const float ly = fy - static_cast<float>(y0);

        const auto * r0 = vector::vectors(source + static_cast<size_t>(y0) * input_columns * L::kChannels);
        const auto * r1 = vector::vectors(source + static_cast<size_t>(y1) * input_columns * L::kChannels);
        vector::prefetch_to_l2(r0, static_cast<uint32_t>(input_columns) * L::kChannels * 2,
                               static_cast<uint32_t>(y1 - y0) * input_columns * L::kChannels * 2, 2);

        Vector<_Float16> * vrow = vertical.data;
        if (y0 == y1) {
            for (int ix = 0; ix < input_columns * kVectors; ix++) vrow[ix] = r0[ix];
        } else {
            const Vector<_Float16> wy0 = Vector<_Float16>::splat(static_cast<_Float16>(1.0f - ly));
            const Vector<_Float16> wy1 = Vector<_Float16>::splat(static_cast<_Float16>(ly));
            for (int ix = 0; ix < input_columns * kVectors; ix++) {
                vrow[ix] = r0[ix] * wy0 + r1[ix] * wy1;
            }
        }

        auto * out = vector::vectors(destination + static_cast<size_t>(oy) * output_columns * L::kChannels);
        if (accumulate) {
            vector::prefetch_to_l2(out, static_cast<uint32_t>(output_columns) * L::kChannels * 2,
                                   static_cast<uint32_t>(output_columns) * L::kChannels * 2, 1);
        }

        Vector<_Float16> row_pos{};
        if (has_pos) {
            const float * row = L::row_positions(a) + static_cast<size_t>(oy) * 64;
            row_pos = to_float16(vector::load_unaligned(row), vector::load_unaligned(row + 32));
        }
        const Vector<_Float16> * col_pos = has_pos ? vector::vectors(col_pos_halves) : nullptr;

        if (!has_pos && !accumulate) {
            resample_horizontal<kVectors, false, false>(vrow, columns, col_pos, row_pos, output_columns, out);
        } else if (has_pos && !accumulate) {
            resample_horizontal<kVectors, true, false>(vrow, columns, col_pos, row_pos, output_columns, out);
        } else if (has_pos && accumulate) {
            resample_horizontal<kVectors, true, true>(vrow, columns, col_pos, row_pos, output_columns, out);
        } else {
            resample_horizontal<kVectors, false, true>(vrow, columns, col_pos, row_pos, output_columns, out);
        }
    }
};

struct OutputRowUnits {
    static int units(const ResampleArguments & a) { return a.output_rows; }
};

template <int kChannels>
using ResampleSchedule =
    schedule::WorkerPipeline<ResampleArguments, ResampleRows<ResampleArguments, ResampleLayout<kChannels>>,
                             OutputRowUnits>;

struct ColumnSourceTable {
    static runtime::Status run(const ResampleArguments & a) {
        for (int ox = 0; ox < a.output_columns; ox++) {
            const float fx = a.output_columns > 1 ? static_cast<float>(ox) * static_cast<float>(a.input_columns - 1) /
                                                        static_cast<float>(a.output_columns - 1)
                                                  : 0.0f;
            const int x0 = static_cast<int>(fx);
            const int x1 = x0 + 1 < a.input_columns ? x0 + 1 : x0;
            const float lx = fx - static_cast<float>(x0);
            a.columns[ox] = {static_cast<int16_t>(x0), static_cast<int16_t>(x1), static_cast<_Float16>(1.0f - lx),
                             static_cast<_Float16>(lx)};
        }
        if (a.column_positions != nullptr && a.column_position_halves != nullptr) {
            auto * dst = vector::vectors(a.column_position_halves);
            for (int ox = 0; ox < a.output_columns; ox++) {
                const float * table = a.column_positions + static_cast<size_t>(ox) * 64;
                dst[ox] = to_float16(vector::load_unaligned(table), vector::load_unaligned(table + 32));
            }
        }
        return {};
    }
};

template <int kChannels, class Of>
using ResampleEntries = schedule::With<Of, schedule::Serial<ColumnSourceTable>, ResampleSchedule<kChannels>>;

template <int kLayer>
struct UpsampleOf {
    static ResampleArguments of(
        const Trunk<Reads<Refined<kLayer>>, Writes<Upsampled<kLayer>>, Writes<ColumnSources>> & a) {
        const TrunkValues & values = a;
        return {a.template read<Refined<kLayer>>(),
                a.template write<Upsampled<kLayer>>(),
                a.template write<ColumnSources>(),
                nullptr,
                nullptr,
                LayerGrid<kLayer>::rows(values),
                LayerGrid<kLayer>::columns(values),
                PathGrid<kLayer>::rows(values),
                PathGrid<kLayer>::columns(values),
                false};
    }
};

template <int kLayer, int kOutput>
using PathEntries = fp16_maps::ConvolutionEntries<
    Features<1, 4>, conv::ToRows<kFeatures>,
    RowsOf<kOutput, PathGrid<kLayer>, PathGrid<kLayer>, conv::ToRows<kFeatures>>, Upsampled<kLayer>, Path<kLayer>>;

using Refine4Entries =
    schedule::Sequence<ResidualUnitEntries<convolution::kRefine4Unit2Conv1, 4, LayerFeatures<4>, Refined<4>>,
                       ResampleEntries<kFeatures, UpsampleOf<4>>, PathEntries<4, convolution::kRefine4Output>>;

template <int kLayer, int kFirst>
using RefineEntries =
    schedule::Sequence<FusedResidualUnitEntries<kFirst, kLayer, LayerFeatures<kLayer>, Path<kLayer + 1>, Fused<kLayer>>,
                       ResidualUnitEntries<kFirst + 2, kLayer, Fused<kLayer>, Refined<kLayer>>,
                       ResampleEntries<kFeatures, UpsampleOf<kLayer>>, PathEntries<kLayer, kFirst + 4>>;

template <int kChannels, int kRows, int kConvolution, class In, int kLayer>
using LayerRnEntries = fp16_maps::ConvolutionEntries<
    conv::Shape<kChannels, 3, 3, 1, kFeatures, kRows, false, true>, conv::ToRows<kFeatures>,
    RowsOf<kConvolution, LayerGrid<kLayer>, LayerGrid<kLayer>, conv::ToRows<kFeatures>>, In, LayerFeatures<kLayer>>;

template <int kWidth>
using TrunkEntries = schedule::Sequence<
    ProjectionEntries<kWidth, 0>, ProjectionEntries<kWidth, 1>, ProjectionEntries<kWidth, 2>,
    ProjectionEntries<kWidth, 3>,
    fp16_maps::ConvolutionEntries<conv::Shape<256, 1, 1, 1, 16 * 256, 1, false, true>, conv::ToTransposed<4, 256>,
                                  TransposedOf<convolution::kResize0, 4, 0>, ProjectedMap<0>, ResizedMap<1>>,
    fp16_maps::ConvolutionEntries<conv::Shape<512, 1, 1, 1, 4 * 512, 1, false, true>, conv::ToTransposed<2, 512>,
                                  TransposedOf<convolution::kResize1, 2, 1>, ProjectedMap<1>, ResizedMap<2>>,
    fp16_maps::ConvolutionEntries<conv::Shape<1024, 3, 3, 2, 1024, 1, false, true>, conv::ToRows<1024>,
                                  RowsOf<convolution::kResize3, PatchGrid, LayerGrid<4>, conv::ToRows<1024>>,
                                  ProjectedMap<3>, ResizedMap<4>>,
    LayerRnEntries<256, 4, convolution::kLayer1Rn, ResizedMap<1>, 1>,
    LayerRnEntries<512, 2, convolution::kLayer2Rn, ResizedMap<2>, 2>,
    LayerRnEntries<1024, 1, convolution::kLayer3Rn, ProjectedMap<2>, 3>,
    LayerRnEntries<1024, 1, convolution::kLayer4Rn, ResizedMap<4>, 4>, Refine4Entries,
    RefineEntries<3, convolution::kRefine3Unit1Conv1>, RefineEntries<2, convolution::kRefine2Unit1Conv1>,
    RefineEntries<1, convolution::kRefine1Unit1Conv1>,
    fp16_maps::ConvolutionEntries<conv::Shape<kFeatures, 3, 3, 1, kHeadFeatures, 8>, conv::ToRows<kHeadFeatures>,
                                  RowsOf<convolution::kOutputConv1, PathGrid<1>, PathGrid<1>,
                                         conv::ToRows<kHeadFeatures>>,
                                  Path<1>, HeadFeatures>>;

inline ResampleArguments image_resample(const TrunkValues & a, const _Float16 * source, _Float16 * destination,
                                        ColumnSource * columns, _Float16 * column_position_halves, bool accumulate) {
    const float * column_positions = a.positions != nullptr ? a.positions + position_offset(a, kKeptOutputs) : nullptr;
    const float * row_positions =
        column_positions != nullptr ? column_positions + static_cast<size_t>(a.width) * 64 : nullptr;
    return {source,
            destination,
            columns,
            column_positions,
            row_positions,
            PathGrid<1>::rows(a),
            PathGrid<1>::columns(a),
            a.height,
            a.width,
            accumulate,
            column_position_halves};
}

struct ImageOf {
    static ResampleArguments of(
        const Trunk<Reads<HeadFeatures>, Writes<ImageFeatures>, Writes<ColumnSources>, Writes<ColumnPositionHalves>> & a) {
        return image_resample(a, a.read<HeadFeatures>(), a.write<ImageFeatures>(), a.write<ColumnSources>(),
                              a.write<ColumnPositionHalves>(), false);
    }
};

struct ImageSumOf {
    static ResampleArguments of(const Trunk<Reads<HeadFeatures>, Updates<ImageFeatures>, Writes<ColumnSources>,
                                            Writes<ColumnPositionHalves>> & a) {
        return image_resample(a, a.read<HeadFeatures>(), a.write<ImageFeatures>(), a.write<ColumnSources>(),
                              a.write<ColumnPositionHalves>(), true);
    }
};

struct PredictionValues : TrunkValues {
    int channels;
    float * out;
};

struct LastConvolutionArguments {
    const float * hidden_rows;
    const float * weights;
    const float * bias;
    float * out;
    int channels;
    int pixels;
};

struct LastConvolutionLayout {
    static const float * hidden_rows(const LastConvolutionArguments & a) { return a.hidden_rows; }
    static const float * weights(const LastConvolutionArguments & a) { return a.weights; }
    static const float * bias(const LastConvolutionArguments & a) { return a.bias; }
    static float * out(const LastConvolutionArguments & a) { return a.out; }
    static int channels(const LastConvolutionArguments & a) { return a.channels; }
    static int pixels(const LastConvolutionArguments & a) { return a.pixels; }
};

template <class L, class A>
concept PredictionOutputLayout = requires(const A & a) {
    { L::hidden_rows(a) } -> std::convertible_to<const float *>;
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<float *>;
    { L::channels(a) } -> std::convertible_to<int>;
    { L::pixels(a) } -> std::convertible_to<int>;
};

template <int kBytes = 4, int kCount = 32>
[[gnu::always_inline]] inline Vector<float> lane_sums(Vector<float> (&v)[32]) {
    if constexpr (kCount == 1) {
        return v[0];
    } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < kCount / 2; k++) {
            const VectorPair<float> pair = vector::interleave_chunks<kBytes>(v[2 * k + 1], v[2 * k]);
            v[k] = pair.low() + pair.high();
        }
        return lane_sums<2 * kBytes, kCount / 2>(v);
    }
}

template <bool kActivate = true>
[[gnu::noinline]] inline void write_last_convolution_pixels(const Vector<float> (&hidden)[32], int pixels,
                                                            const float * weights_table, const float * bias,
                                                            int channels, float * out) {
    Vector<float> results[4];
    for (int o = 0; o < channels; o++) {
        const Vector<float> weights = vector::load(weights_table + o * 32);
        Vector<float> products[32];
#pragma clang loop unroll(full)
        for (int p = 0; p < 32; p++) products[p] = hidden[p < pixels ? p : 0] * weights;
        Vector<float> y = lane_sums(products) + bias[o];
        if constexpr (kActivate) {
            const Vector<float> log2e = Vector<float>::splat(1.4426950408889634f);
            const Vector<float> one = Vector<float>::splat(1.0f);
            const Vector<float> sign_bit = Vector<float>::splat_bits(0x80000000u);
            const Vector<float> magnitude_mask = Vector<float>::splat_bits(0x7fffffffu);
            if (o == channels - 1 || channels == 2) {
                const Vector<float> e = vector::exp2(y * log2e);
                y = o == channels - 1 ? e + one : e;
            } else {
                const Vector<float> e = vector::exp2((y & magnitude_mask) * log2e) - one;
                y = e | (y & sign_bit);
            }
        }
        results[o] = y;
    }

    if (pixels == 32 && (channels == 2 || channels == 4)) {
        const VectorPair<float> low = vector::interleave(results[1], results[0]);
        if (channels == 2) {
            vector::store_unaligned(out, low.low());
            vector::store_unaligned(out + 32, low.high());
            return;
        }
        const VectorPair<float> high = vector::interleave(results[3], results[2]);
        const VectorPair<float> first = vector::interleave_chunks<8>(high.low(), low.low());
        const VectorPair<float> second = vector::interleave_chunks<8>(high.high(), low.high());
        vector::store_unaligned(out, first.low());
        vector::store_unaligned(out + 32, first.high());
        vector::store_unaligned(out + 64, second.low());
        vector::store_unaligned(out + 96, second.high());
        return;
    }
    alignas(128) float values[4][32];
    for (int o = 0; o < channels; o++) vector::store(values[o], results[o]);
    for (int p = 0; p < pixels; p++) {
        for (int o = 0; o < channels; o++) out[p * channels + o] = values[o][p];
    }
}

template <class L, class A, bool kActivate = true>
    requires PredictionOutputLayout<L, A>
[[gnu::noinline]] void last_convolution_block(const A & a, int block) {
    const int channels = L::channels(a);
    const int first_pixel = block * 32;
    const int pixels = L::pixels(a) - first_pixel < 32 ? L::pixels(a) - first_pixel : 32;
    const Vector<float> * hidden = vector::vectors(L::hidden_rows(a) + static_cast<size_t>(first_pixel) * 32);
    vector::prefetch_to_l2(hidden + 32, 4096, 4096, 1);
    Vector<float> rows[32];
    for (int p = 0; p < pixels; p++) rows[p] = hidden[p];
    write_last_convolution_pixels<kActivate>(rows, pixels, L::weights(a), L::bias(a), channels,
                                             L::out(a) + static_cast<size_t>(first_pixel) * channels);
}

template <class A, PredictionOutputLayout<A> L, bool kActivate = true>
struct LastConvolution {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { last_convolution_block<L, A, kActivate>(a, unit.index); }
};

struct PixelBlockUnits {
    static int units(const LastConvolutionArguments & a) { return (a.pixels + 31) / 32; }
};

template <bool kActivate = true>
using LastConvolutionSchedule = schedule::WorkerPipeline<
    LastConvolutionArguments, LastConvolution<LastConvolutionArguments, LastConvolutionLayout, kActivate>,
    PixelBlockUnits>;

struct FusedLastArguments {
    const _Float16 * input;
    int height;
    int width;
    const uint8_t * conv_weights;
    const float * last_weights;
    const float * last_bias;
    float * out;
    int channels;
};

using FusedLastShape = conv::Shape<kHeadFeatures, 3, 3, 1, kHiddenFeatures, 8>;

struct FusedLastLayout : conv::Runs<FusedLastShape> {
    static const _Float16 * input(const FusedLastArguments & a) { return a.input; }
    static int height(const FusedLastArguments & a) { return a.height; }
    static int width(const FusedLastArguments & a) { return a.width; }
    static int output_height(const FusedLastArguments & a) { return a.height; }
    static int output_width(const FusedLastArguments & a) { return a.width; }
    static const uint8_t * stream(const FusedLastArguments & a) { return a.conv_weights; }
    static int first_block(const FusedLastArguments &) { return 0; }
    static int blocks(const FusedLastArguments &) { return 1; }
    static void write(const FusedLastArguments &, const conv::Position &, int, Vector<_Float16>, int) {}
};

template <bool kActivate>
struct FusedLastWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const FusedLastArguments & a, schedule::Unit unit,
                    schedule::In<primitives::convolution_fp16::Outputs<FusedLastLayout>> outputs) {
        const conv::Position origin = primitives::convolution_fp16::unit_origin<FusedLastLayout>(a, unit.index);
        const int width = a.width;
        const int height = a.height;
        const int channels = a.channels;
        const int count = width - origin.x < 32 ? width - origin.x : 32;
        if (count <= 0) return;
        for (int row = 0; row < FusedLastShape::kRows; row++) {
            const int y = origin.y + row;
            if (y >= height) break;
            const Vector<_Float16> * left =
                outputs.data + static_cast<size_t>(row) * FusedLastLayout::kRunBlocks * tile::fp16::kVectors;
            Vector<float> hidden[32];
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) {
                const VectorPair<_Float16> pair = tile::fp16::rows_of_lines(left[line], Vector<_Float16>::zero());
                hidden[2 * line] = max(to_float32(pair.low()).low(), Vector<float>::zero());
                hidden[2 * line + 1] = max(to_float32(pair.high()).low(), Vector<float>::zero());
            }
            write_last_convolution_pixels<kActivate>(
                hidden, count, a.last_weights, a.last_bias, channels,
                a.out + (static_cast<size_t>(y) * width + origin.x) * channels);
        }
    }
};

template <bool kActivate>
using FusedLastSchedule = schedule::Pipeline<
    FusedLastArguments,
    schedule::Chain<
        schedule::Stage<primitives::convolution_fp16::Im2col<FusedLastArguments, FusedLastLayout>,
                        schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<conv::kRing>>,
        schedule::Stage<primitives::convolution_fp16::Multiply<FusedLastArguments, FusedLastLayout>,
                        schedule::OnDriver<0>, schedule::Ring<conv::kRing>>,
        schedule::Stage<FusedLastWrite<kActivate>, schedule::OnWorkers<1>>>,
    conv::RunUnits<FusedLastLayout>>;

struct FusedPredictionOf {
    static FusedLastArguments of(const schedule::Placed<PredictionValues, Reads<ImageFeatures>> & a) {
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        return {a.read<ImageFeatures>(),
                a.height,
                a.width,
                convolution_weights(*a.head, convolution::kOutputConv2),
                misc.part<float>(prediction_part::kLastConvWeights),
                misc.part<float>(prediction_part::kLastConvBias),
                a.out,
                a.channels};
    }
};

struct HiddenOf {
    static fp16_maps::Values<conv::ToF32Relu> of(const TrunkValues & a) {
        return convolution_values<conv::ToF32Relu, ImageGrid, ImageGrid>(a, convolution::kOutputConv2);
    }
};

using HiddenEntries =
    fp16_maps::ConvolutionEntries<conv::Shape<kHeadFeatures, 3, 3, 1, kHiddenFeatures, 8>, conv::ToF32Relu, HiddenOf,
                                  ImageFeatures, HiddenRows>;

struct LastConvolutionOf {
    static LastConvolutionArguments of(const schedule::Placed<PredictionValues, Reads<HiddenRows>> & a) {
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        return {a.read<HiddenRows>(),
                misc.part<float>(prediction_part::kLastConvWeights),
                misc.part<float>(prediction_part::kLastConvBias),
                a.out,
                a.channels,
                a.height * a.width};
    }
};

template <int kWidth>
using PredictionEntries =
    schedule::Sequence<TrunkEntries<kWidth>, ResampleEntries<kHeadFeatures, ImageOf>,
                       schedule::Bound<FusedLastSchedule<true>, FusedPredictionOf>>;

struct PredictionArguments {
    const int32_t * references = nullptr;
    const _Float16 * kept[kKeptOutputs] = {};
    int frames = 0;
    int frame_tokens = 0;
    int first_token = 0;
    int patch_rows = 0;
    int patch_columns = 0;
    int patch_size = 0;
    const float * position_tables = nullptr;
    int channels = 0;
    float * out = nullptr;
};

runtime::Status run_prediction(const schedule::GraphUse & use, const PredictionArguments & arguments);

}
