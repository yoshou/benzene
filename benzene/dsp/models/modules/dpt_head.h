#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

#pragma GCC visibility push(hidden)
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
namespace dpt_stat = protocol::dpt_head::stat;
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
    int first;
    int second;
    float fraction;
};

struct ColumnSources : schedule::Tensor<ColumnSource, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const int columns = PathGrid<1>::columns(g) > g.width ? PathGrid<1>::columns(g) : g.width;
        return static_cast<size_t>(columns) * sizeof(ColumnSource);
    }
};

struct TrunkValues : Geometry {
    const HeadWeights * head;
    const _Float16 * kept[kKeptOutputs];
    int first_token;
    const float * norm_gamma;
    const float * norm_beta;
    const float * positions;
    runtime::StageTimer * timer;
    int32_t * statistics;
};

template <class... Edges>
using Trunk = schedule::Placed<TrunkValues, Edges...>;

struct TimerStart {
    static runtime::Status run(const TrunkValues & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const TrunkValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

constexpr size_t position_offset(const Geometry & g, int output) {
    size_t offset = 0;
    for (int k = 0; k < output; k++) {
        offset += static_cast<size_t>(g.patch_columns + g.patch_rows) * kProjectChannels[k] / 2;
    }
    return offset;
}

template <class W, class InputGrid, class OutputGrid>
fp16_maps::ConvolutionArguments<W> convolution_arguments(const TrunkValues & a, int which, const _Float16 * input,
                                                         const typename W::Arguments & out) {
    return {input,
            InputGrid::rows(a),
            InputGrid::columns(a),
            OutputGrid::rows(a),
            OutputGrid::columns(a),
            convolution_weights(*a.head, which),
            out};
}

template <class S>
using WorkerChain = schedule::Chain<schedule::Stage<S, schedule::OnWorkers<0>>>;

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
    schedule::Pipeline<TokenNormArguments, WorkerChain<TokenNorm<TokenNormArguments, TokenNormLayout<kWidth>>>,
                       TokenUnits>;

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
    struct Arguments {
        _Float16 * out;
        const float * columns;
        const float * rows;
    };
    static_assert(kChannels % 128 == 0);

    [[gnu::always_inline]] static void write(const Arguments & a, const conv::Position & position, int column,
                                             Vector<_Float16> row, int) {
        if (a.columns != nullptr) {
            const float * table =
                column < kChannels / 2
                    ? a.columns + static_cast<size_t>(position.x) * (kChannels / 2) + column
                    : a.rows + static_cast<size_t>(position.y) * (kChannels / 2) + (column - kChannels / 2);
            row = row + to_float16(vector::load_unaligned(table), vector::load_unaligned(table + 32));
        }
        vector::store(a.out + static_cast<size_t>(position.pixel) * kChannels + column, row);
    }
};

template <int kOutput, int kWidth>
struct ProjectionOf {
    using W = ToPositionedRows<kProjectChannels[kOutput]>;
    static fp16_maps::ConvolutionArguments<W> of(
        const Trunk<Reads<NormalizedTokens<kWidth>>, Writes<ProjectedMap<kOutput>>> & a) {
        const TrunkValues & values = a;
        const float * columns =
            values.positions != nullptr ? values.positions + position_offset(values, kOutput) : nullptr;
        const float * rows = columns != nullptr
                                 ? columns + static_cast<size_t>(values.patch_columns) * kProjectChannels[kOutput] / 2
                                 : nullptr;
        return convolution_arguments<W, PatchGrid, PatchGrid>(
            values, convolution::kProject0 + kOutput, a.template read<NormalizedTokens<kWidth>>(),
            {a.template write<ProjectedMap<kOutput>>(), columns, rows});
    }
};

template <int kWidth, int kOutput>
using ProjectionEntries = schedule::Sequence<
    schedule::Bound<TokenNormSchedule<kWidth>, TokenNormOf<kOutput, kWidth>>,
    schedule::Serial<Lap<dpt_stat::kElementwiseMicroseconds>>,
    fp16_maps::ConvolutionEntries<conv::Shape<kWidth, 1, 1, 1, kProjectChannels[kOutput], 1, false, true>,
                                  ToPositionedRows<kProjectChannels[kOutput]>, ProjectionOf<kOutput, kWidth>>,
    schedule::Serial<Lap<dpt_stat::kProjectsMicroseconds>>>;

template <int kConvolution, int kKernel, int kOutput, int kLayer>
struct TransposedOf {
    using W = conv::ToTransposed<kKernel, kProjectChannels[kOutput]>;
    static fp16_maps::ConvolutionArguments<W> of(
        const Trunk<Reads<ProjectedMap<kOutput>>, Writes<ResizedMap<kLayer>>> & a) {
        const TrunkValues & values = a;
        return convolution_arguments<W, PatchGrid, PatchGrid>(
            values, kConvolution, a.template read<ProjectedMap<kOutput>>(),
            {a.template write<ResizedMap<kLayer>>(), values.patch_columns});
    }
};

template <int kConvolution, class In, class InputGrid, class Out, class OutputGrid, class W>
struct RowsOf {
    static fp16_maps::ConvolutionArguments<W> of(const Trunk<Reads<In>, Writes<Out>> & a) {
        const TrunkValues & values = a;
        return convolution_arguments<W, InputGrid, OutputGrid>(values, kConvolution, a.template read<In>(),
                                                               {a.template write<Out>(), nullptr, nullptr});
    }
};

template <int kConvolution, int kLayer, class X, class Out>
struct ResidualOf {
    using W = conv::ToRows<kFeatures, true>;
    static fp16_maps::ConvolutionArguments<W> of(
        const Trunk<Reads<ResidualHidden<kLayer>>, Reads<X>, Writes<Out>> & a) {
        const TrunkValues & values = a;
        return convolution_arguments<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(
            values, kConvolution, a.template read<ResidualHidden<kLayer>>(),
            {a.template write<Out>(), a.template read<X>(), nullptr});
    }
};

template <int kConvolution, int kLayer, class X, class Skip, class Out>
struct FusedResidualOf {
    using W = conv::ToRows<kFeatures, true>;
    static fp16_maps::ConvolutionArguments<W> of(
        const Trunk<Reads<ResidualHidden<kLayer>>, Reads<X>, Reads<Skip>, Writes<Out>> & a) {
        const TrunkValues & values = a;
        return convolution_arguments<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(
            values, kConvolution, a.template read<ResidualHidden<kLayer>>(),
            {a.template write<Out>(), a.template read<X>(), a.template read<Skip>()});
    }
};

template <int kConvolution, int kLayer, class X>
using ResidualHiddenEntries =
    fp16_maps::ConvolutionEntries<Features<3, 4, true>, conv::ToRows<kFeatures, false, true>,
                                  RowsOf<kConvolution, X, LayerGrid<kLayer>, ResidualHidden<kLayer>, LayerGrid<kLayer>,
                                         conv::ToRows<kFeatures, false, true>>>;

template <int kConvolution, int kLayer, class X, class Out>
using ResidualUnitEntries =
    schedule::Sequence<ResidualHiddenEntries<kConvolution, kLayer, X>,
                       fp16_maps::ConvolutionEntries<Features<3, 4>, conv::ToRows<kFeatures, true>,
                                                     ResidualOf<kConvolution + 1, kLayer, X, Out>>>;

template <int kConvolution, int kLayer, class X, class Skip, class Out>
using FusedResidualUnitEntries =
    schedule::Sequence<ResidualHiddenEntries<kConvolution, kLayer, X>,
                       fp16_maps::ConvolutionEntries<Features<3, 4>, conv::ToRows<kFeatures, true>,
                                                     FusedResidualOf<kConvolution + 1, kLayer, X, Skip, Out>>>;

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
};

template <int kChannelsValue>
struct ResampleLayout {
    static constexpr int kChannels = kChannelsValue;
    static const _Float16 * source(const ResampleArguments & a) { return a.source; }
    static _Float16 * destination(const ResampleArguments & a) { return a.destination; }
    static const ColumnSource * columns(const ResampleArguments & a) { return a.columns; }
    static const float * column_positions(const ResampleArguments & a) { return a.column_positions; }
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
    { L::row_positions(a) } -> std::convertible_to<const float *>;
    { L::input_rows(a) } -> std::convertible_to<int>;
    { L::input_columns(a) } -> std::convertible_to<int>;
    { L::output_rows(a) } -> std::convertible_to<int>;
    { L::output_columns(a) } -> std::convertible_to<int>;
    { L::accumulate(a) } -> std::convertible_to<bool>;
};

template <class A, ResampledRowsLayout<A> L>
struct ResampleRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kVectors = L::kChannels / 64;

    static void run(const A & a, schedule::Unit unit) {
        const int oy = unit.index;
        const int input_rows = L::input_rows(a);
        const int input_columns = L::input_columns(a);
        const int output_rows = L::output_rows(a);
        const int output_columns = L::output_columns(a);
        const _Float16 * source = L::source(a);
        _Float16 * destination = L::destination(a);
        const ColumnSource * columns = L::columns(a);
        const float * column_positions = L::column_positions(a);
        const bool accumulate = L::accumulate(a);
        Vector<float> row_low{};
        Vector<float> row_high{};
        if (column_positions != nullptr) {
            const float * row = L::row_positions(a) + static_cast<size_t>(oy) * 64;
            row_low = vector::load_unaligned(row);
            row_high = vector::load_unaligned(row + 32);
        }
        const float fy = output_rows > 1 ? static_cast<float>(oy) * static_cast<float>(input_rows - 1) /
                                               static_cast<float>(output_rows - 1)
                                         : 0.0f;
        const int y0 = static_cast<int>(fy);
        const int y1 = y0 + 1 < input_rows ? y0 + 1 : y0;
        const float ly = fy - static_cast<float>(y0);
        if (accumulate) {
            vector::prefetch_to_l2(destination + static_cast<size_t>(oy) * output_columns * L::kChannels,
                                   static_cast<uint32_t>(L::kChannels) * 2, static_cast<uint32_t>(L::kChannels) * 2,
                                   static_cast<uint32_t>(output_columns));
        } else {
            vector::prefetch_to_l2(source + static_cast<size_t>(y0) * input_columns * L::kChannels,
                                   static_cast<uint32_t>(input_columns) * L::kChannels * 2,
                                   static_cast<uint32_t>(y1 - y0) * input_columns * L::kChannels * 2, 2);
        }

        for (int ox = 0; ox < output_columns; ox++) {
            const ColumnSource & column = columns[ox];
            const int x0 = column.first;
            const int x1 = column.second;
            const float lx = column.fraction;
            const Vector<float> w00 = Vector<float>::splat((1 - ly) * (1 - lx));
            const Vector<float> w01 = Vector<float>::splat((1 - ly) * lx);
            const Vector<float> w10 = Vector<float>::splat(ly * (1 - lx));
            const Vector<float> w11 = Vector<float>::splat(ly * lx);

            const auto * p00 = vector::vectors(source + (static_cast<size_t>(y0) * input_columns + x0) * L::kChannels);
            const auto * p01 = vector::vectors(source + (static_cast<size_t>(y0) * input_columns + x1) * L::kChannels);
            const auto * p10 = vector::vectors(source + (static_cast<size_t>(y1) * input_columns + x0) * L::kChannels);
            const auto * p11 = vector::vectors(source + (static_cast<size_t>(y1) * input_columns + x1) * L::kChannels);
            auto * out = vector::vectors(destination + (static_cast<size_t>(oy) * output_columns + ox) * L::kChannels);

            for (int k = 0; k < kVectors; k++) {
                const VectorPair<float> ea = to_float32(p00[k]);
                const VectorPair<float> eb = to_float32(p01[k]);
                const VectorPair<float> ec = to_float32(p10[k]);
                const VectorPair<float> ed = to_float32(p11[k]);
                Vector<float> low = (ea.low() * w00 + eb.low() * w01) + (ec.low() * w10 + ed.low() * w11);
                Vector<float> high = (ea.high() * w00 + eb.high() * w01) + (ec.high() * w10 + ed.high() * w11);
                if (accumulate) {
                    const VectorPair<float> existing = to_float32(out[k]);
                    low = low + existing.low();
                    high = high + existing.high();
                }
                if (column_positions != nullptr && k == 0) {
                    const float * table = column_positions + static_cast<size_t>(ox) * 64;
                    low = low + vector::load_unaligned(table);
                    high = high + vector::load_unaligned(table + 32);
                } else if (column_positions != nullptr) {
                    low = low + row_low;
                    high = high + row_high;
                }
                out[k] = to_float16(low, high);
            }
        }
    }
};

struct OutputRowUnits {
    static int units(const ResampleArguments & a) { return a.output_rows; }
};

template <int kChannels>
using ResampleSchedule =
    schedule::Pipeline<ResampleArguments, WorkerChain<ResampleRows<ResampleArguments, ResampleLayout<kChannels>>>,
                       OutputRowUnits>;

struct ColumnSourceTable {
    static runtime::Status run(const ResampleArguments & a) {
        for (int ox = 0; ox < a.output_columns; ox++) {
            const float fx = a.output_columns > 1 ? static_cast<float>(ox) * static_cast<float>(a.input_columns - 1) /
                                                        static_cast<float>(a.output_columns - 1)
                                                  : 0.0f;
            const int x0 = static_cast<int>(fx);
            a.columns[ox] = {x0, x0 + 1 < a.input_columns ? x0 + 1 : x0, fx - static_cast<float>(x0)};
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
    RowsOf<kOutput, Upsampled<kLayer>, PathGrid<kLayer>, Path<kLayer>, PathGrid<kLayer>, conv::ToRows<kFeatures>>>;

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
    RowsOf<kConvolution, In, LayerGrid<kLayer>, LayerFeatures<kLayer>, LayerGrid<kLayer>, conv::ToRows<kFeatures>>>;

template <int kWidth>
using TrunkEntries = schedule::Sequence<
    schedule::Serial<TimerStart>, ProjectionEntries<kWidth, 0>, ProjectionEntries<kWidth, 1>,
    ProjectionEntries<kWidth, 2>, ProjectionEntries<kWidth, 3>,
    fp16_maps::ConvolutionEntries<conv::Shape<256, 1, 1, 1, 16 * 256, 1, false, true>, conv::ToTransposed<4, 256>,
                                  TransposedOf<convolution::kResize0, 4, 0, 1>>,
    fp16_maps::ConvolutionEntries<conv::Shape<512, 1, 1, 1, 4 * 512, 1, false, true>, conv::ToTransposed<2, 512>,
                                  TransposedOf<convolution::kResize1, 2, 1, 2>>,
    fp16_maps::ConvolutionEntries<
        conv::Shape<1024, 3, 3, 2, 1024, 1, false, true>, conv::ToRows<1024>,
        RowsOf<convolution::kResize3, ProjectedMap<3>, PatchGrid, ResizedMap<4>, LayerGrid<4>, conv::ToRows<1024>>>,
    schedule::Serial<Lap<dpt_stat::kProjectsMicroseconds>>,
    LayerRnEntries<256, 4, convolution::kLayer1Rn, ResizedMap<1>, 1>,
    LayerRnEntries<512, 2, convolution::kLayer2Rn, ResizedMap<2>, 2>,
    LayerRnEntries<1024, 1, convolution::kLayer3Rn, ProjectedMap<2>, 3>,
    LayerRnEntries<1024, 1, convolution::kLayer4Rn, ResizedMap<4>, 4>,
    schedule::Serial<Lap<dpt_stat::kLayerRnMicroseconds>>, Refine4Entries,
    RefineEntries<3, convolution::kRefine3Unit1Conv1>, RefineEntries<2, convolution::kRefine2Unit1Conv1>,
    RefineEntries<1, convolution::kRefine1Unit1Conv1>, schedule::Serial<Lap<dpt_stat::kRefineNetsMicroseconds>>,
    fp16_maps::ConvolutionEntries<conv::Shape<kFeatures, 3, 3, 1, kHeadFeatures, 8>, conv::ToRows<kHeadFeatures>,
                                  RowsOf<convolution::kOutputConv1, Path<1>, PathGrid<1>, HeadFeatures, PathGrid<1>,
                                         conv::ToRows<kHeadFeatures>>>,
    schedule::Serial<Lap<dpt_stat::kOutputConvolutionsMicroseconds>>>;

inline ResampleArguments image_resample(const TrunkValues & a, const _Float16 * source, _Float16 * destination,
                                        ColumnSource * columns, bool accumulate) {
    const float * column_positions = a.positions + position_offset(a, kKeptOutputs);
    return {source,
            destination,
            columns,
            column_positions,
            column_positions + static_cast<size_t>(a.width) * 64,
            PathGrid<1>::rows(a),
            PathGrid<1>::columns(a),
            a.height,
            a.width,
            accumulate};
}

struct ImageOf {
    static ResampleArguments of(const Trunk<Reads<HeadFeatures>, Writes<ImageFeatures>, Writes<ColumnSources>> & a) {
        return image_resample(a, a.read<HeadFeatures>(), a.write<ImageFeatures>(), a.write<ColumnSources>(), false);
    }
};

struct ImageSumOf {
    static ResampleArguments of(const Trunk<Reads<HeadFeatures>, Updates<ImageFeatures>, Writes<ColumnSources>> & a) {
        return image_resample(a, a.read<HeadFeatures>(), a.write<ImageFeatures>(), a.write<ColumnSources>(), true);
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

template <class L, class A>
    requires PredictionOutputLayout<L, A>
[[gnu::noinline]] void last_convolution_block(const A & a, int block) {
    const Vector<float> log2e = Vector<float>::splat(1.4426950408889634f);
    const Vector<float> one = Vector<float>::splat(1.0f);
    const Vector<float> sign_bit = Vector<float>::splat_bits(0x80000000u);
    const Vector<float> magnitude_mask = Vector<float>::splat_bits(0x7fffffffu);
    const int channels = L::channels(a);
    const int first_pixel = block * 32;
    const int pixels = L::pixels(a) - first_pixel < 32 ? L::pixels(a) - first_pixel : 32;
    const Vector<float> * hidden = vector::vectors(L::hidden_rows(a) + static_cast<size_t>(first_pixel) * 32);
    vector::prefetch_to_l2(hidden + 32, 4096, 4096, 1);

    Vector<float> results[4];
    for (int o = 0; o < channels; o++) {
        const Vector<float> weights = vector::load(L::weights(a) + o * 32);
        Vector<float> products[32];
#pragma clang loop unroll(full)
        for (int p = 0; p < 32; p++) products[p] = hidden[p < pixels ? p : 0] * weights;
        Vector<float> y = lane_sums(products) + L::bias(a)[o];
        if (o == channels - 1 || channels == 2) {
            const Vector<float> e = vector::exp2(y * log2e);
            y = o == channels - 1 ? e + one : e;
        } else {
            const Vector<float> e = vector::exp2((y & magnitude_mask) * log2e) - one;
            y = e | (y & sign_bit);
        }
        results[o] = y;
    }

    float * out = L::out(a) + static_cast<size_t>(first_pixel) * channels;
    if (pixels == 32) {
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

template <class A, PredictionOutputLayout<A> L>
struct LastConvolution {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { last_convolution_block<L>(a, unit.index); }
};

struct PixelBlockUnits {
    static int units(const LastConvolutionArguments & a) { return (a.pixels + 31) / 32; }
};

using LastConvolutionSchedule =
    schedule::Pipeline<LastConvolutionArguments,
                       WorkerChain<LastConvolution<LastConvolutionArguments, LastConvolutionLayout>>, PixelBlockUnits>;

struct HiddenOf {
    static fp16_maps::ConvolutionArguments<conv::ToF32Relu> of(
        const Trunk<Reads<ImageFeatures>, Writes<HiddenRows>> & a) {
        return convolution_arguments<conv::ToF32Relu, ImageGrid, ImageGrid>(
            a, convolution::kOutputConv2, a.read<ImageFeatures>(), {a.write<HiddenRows>()});
    }
};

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
using PredictionEntries = schedule::Sequence<
    TrunkEntries<kWidth>, ResampleEntries<kHeadFeatures, ImageOf>,
    schedule::Serial<Lap<dpt_stat::kElementwiseMicroseconds>>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHeadFeatures, 3, 3, 1, kHiddenFeatures, 8>, conv::ToF32Relu, HiddenOf>,
    schedule::Serial<Lap<dpt_stat::kOutputConvolutionsMicroseconds>>,
    schedule::Bound<LastConvolutionSchedule, LastConvolutionOf>,
    schedule::Serial<Lap<dpt_stat::kElementwiseMicroseconds>>>;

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
    int32_t * statistics = nullptr;
};

runtime::Status run_prediction(const schedule::GraphUse & use, const PredictionArguments & arguments);

}
#pragma GCC visibility pop
