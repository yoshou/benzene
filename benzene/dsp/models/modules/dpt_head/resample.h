#pragma once

#include <cstddef>
#include <type_traits>

#include "dsp/models/modules/dpt_head/tensors.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::models::dpt_head {

struct ResampleValues {
    const float * column_positions;
    const float * row_positions;
    int input_rows;
    int input_columns;
    int output_rows;
    int output_columns;
};

struct ResampleSource {
    using Element = _Float16;
};

struct ResampleDestination {
    using Element = _Float16;
};

template <bool kPositioned, bool kAccumulate>
using ResampleUses = std::conditional_t<
    kPositioned,
    schedule::Placed<ResampleValues, Reads<ResampleSource>, OutputEdge<ResampleDestination, kAccumulate>,
                     Reads<ColumnSources>, Reads<ColumnPositionHalves>>,
    schedule::Placed<ResampleValues, Reads<ResampleSource>, OutputEdge<ResampleDestination, kAccumulate>,
                     Reads<ColumnSources>>>;

template <int kChannelsValue, bool kPositioned, bool kAccumulate>
struct ResampleLayout {
    static constexpr int kChannels = kChannelsValue;
    using Uses = ResampleUses<kPositioned, kAccumulate>;
    static const _Float16 * source(const Uses & a) { return a.template read<ResampleSource>(); }
    static _Float16 * destination(const Uses & a) { return a.template write<ResampleDestination>(); }
    static const ColumnSource * columns(const Uses & a) { return a.template read<ColumnSources>(); }
    static const float * column_positions(const ResampleValues & a) { return a.column_positions; }
    static const _Float16 * column_position_halves(const Uses & a) {
        if constexpr (kPositioned) {
            return a.template read<ColumnPositionHalves>();
        } else {
            return nullptr;
        }
    }
    static const float * row_positions(const ResampleValues & a) { return a.row_positions; }
    static int input_rows(const ResampleValues & a) { return a.input_rows; }
    static int input_columns(const ResampleValues & a) { return a.input_columns; }
    static int output_rows(const ResampleValues & a) { return a.output_rows; }
    static int output_columns(const ResampleValues & a) { return a.output_columns; }
    static bool accumulate(const ResampleValues &) { return kAccumulate; }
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
        const size_t src_row_bytes = static_cast<size_t>(input_columns) * L::kChannels * sizeof(_Float16);
        vector::prefetch_bytes(r0, static_cast<size_t>(y1 - y0 + 1) * src_row_bytes);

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
            vector::prefetch_bytes(out, static_cast<size_t>(output_columns) * L::kChannels * sizeof(_Float16));
        } else if (oy + runtime::kHvxThreads < output_rows) {
            const int next_oy = oy + runtime::kHvxThreads;
            const float next_fy = output_rows > 1 ? static_cast<float>(next_oy) * static_cast<float>(input_rows - 1) /
                                                        static_cast<float>(output_rows - 1)
                                                  : 0.0f;
            const int ny0 = static_cast<int>(next_fy);
            const int ny1 = ny0 + 1 < input_rows ? ny0 + 1 : ny0;
            vector::prefetch_bytes(source + static_cast<size_t>(ny0) * input_columns * L::kChannels,
                                   static_cast<size_t>(ny1 - ny0 + 1) * src_row_bytes);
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
    static int units(const ResampleValues & a) { return a.output_rows; }
};

template <int kChannels, bool kPositioned, bool kAccumulate>
using ResampleSchedule = schedule::WorkerPipeline<
    ResampleUses<kPositioned, kAccumulate>,
    ResampleRows<ResampleUses<kPositioned, kAccumulate>, ResampleLayout<kChannels, kPositioned, kAccumulate>>,
    OutputRowUnits>;

template <bool kPositioned>
struct ColumnSourceTable {
    using Uses =
        std::conditional_t<kPositioned,
                           schedule::Placed<ResampleValues, Writes<ColumnSources>, Writes<ColumnPositionHalves>>,
                           schedule::Placed<ResampleValues, Writes<ColumnSources>>>;

    static void run(const Uses & a) {
        ColumnSource * columns = a.template write<ColumnSources>();
        for (int ox = 0; ox < a.output_columns; ox++) {
            const float fx = a.output_columns > 1 ? static_cast<float>(ox) * static_cast<float>(a.input_columns - 1) /
                                                        static_cast<float>(a.output_columns - 1)
                                                  : 0.0f;
            const int x0 = static_cast<int>(fx);
            const int x1 = x0 + 1 < a.input_columns ? x0 + 1 : x0;
            const float lx = fx - static_cast<float>(x0);
            columns[ox] = {static_cast<int16_t>(x0), static_cast<int16_t>(x1), static_cast<_Float16>(1.0f - lx),
                           static_cast<_Float16>(lx)};
        }
        if constexpr (kPositioned) {
            if (a.column_positions != nullptr) {
                auto * dst = vector::vectors(a.template write<ColumnPositionHalves>());
                for (int ox = 0; ox < a.output_columns; ox++) {
                    const float * table = a.column_positions + static_cast<size_t>(ox) * 64;
                    dst[ox] = to_float16(vector::load_unaligned(table), vector::load_unaligned(table + 32));
                }
            }
        }
    }
};

template <int kChannels, class Of, class Source, class Destination, bool kAccumulate = false>
using ResampleEntries =
    schedule::With<Of, schedule::Serial<ColumnSourceTable<false>>,
                   schedule::Bound<ResampleSchedule<kChannels, false, kAccumulate>, schedule::Value<ResampleValues>,
                                   Source, Destination, ColumnSources>>;

template <int kChannels, class Of, class Source, class Destination, bool kAccumulate = false>
using PositionedResampleEntries =
    schedule::With<Of, schedule::Serial<ColumnSourceTable<true>>,
                   schedule::Bound<ResampleSchedule<kChannels, true, kAccumulate>, schedule::Value<ResampleValues>,
                                   Source, Destination, ColumnSources, ColumnPositionHalves>>;

template <int kLayer>
struct UpsampleOf {
    static ResampleValues of(const TrunkValues & a) {
        return {nullptr,
                nullptr,
                LayerGrid<kLayer>::rows(a),
                LayerGrid<kLayer>::columns(a),
                PathGrid<kLayer>::rows(a),
                PathGrid<kLayer>::columns(a)};
    }
};

template <int kLayer>
using UpsampleEntries = ResampleEntries<kFeatures, UpsampleOf<kLayer>, Refined<kLayer>, Upsampled<kLayer>>;

struct ImageOf {
    static ResampleValues of(const TrunkValues & a) {
        const float * column_positions =
            a.positions != nullptr ? a.positions + position_offset(a, kKeptOutputs) : nullptr;
        const float * row_positions =
            column_positions != nullptr ? column_positions + static_cast<size_t>(a.width) * 64 : nullptr;
        return {column_positions, row_positions, PathGrid<1>::rows(a), PathGrid<1>::columns(a), a.height, a.width};
    }
};

}
