#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/kernels/gated_delta_rule.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

#pragma GCC visibility push(hidden)
namespace benzene::models::horizonstream::kda {

namespace conv = kernels::convolution_fp16;
namespace frames_stat = protocol::horizonstream::frames_stat;
namespace kda_part = protocol::horizonstream::kda_part;
namespace vt = vision_transformer;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;

constexpr int kLowRank = 64;
constexpr int kLowRankColumns = protocol::horizonstream::kKdaLowRankColumns;
constexpr int kBetaColumn = 2 * kLowRank;
constexpr int kCarried = kKdaConvolutionTaps - 1;
constexpr int kVectors = kHidden / 32;

struct LayerValues : vt::BlockValues {
    float * recurrent_state;
    float * carried_projections;
};

struct ChunkValues : LayerValues {
    int first;
    int rows;
};

struct Chunks {
    static constexpr int count(const vt::Geometry & g) {
        return (g.tokens + g.tokens_per_frame - 1) / g.tokens_per_frame;
    }
};

struct ChunkOf {
    static ChunkValues of(const LayerValues & a, int chunk) {
        const int first = chunk * a.tokens_per_frame;
        return {a, first, a.tokens - first < a.tokens_per_frame ? a.tokens - first : a.tokens_per_frame};
    }
};

constexpr size_t chunk_rows(const vt::Geometry & g) {
    return static_cast<size_t>(g.tokens_per_frame);
}

struct NormalizedRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(_Float16); }
};

struct ProjectionRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return (chunk_rows(g) + kCarried) * kKdaProjections * sizeof(float);
    }
};

struct LowRankRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kLowRankColumns * sizeof(float); }
};

struct DecayRankRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kLowRank * sizeof(_Float16); }
};

struct GateRankRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kLowRank * sizeof(_Float16); }
};

struct DecayRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(float); }
};

struct GateRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(float); }
};

struct QueryRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(float); }
};

struct KeyRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(float); }
};

struct ValueRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(float); }
};

struct BetaRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHeads * sizeof(float); }
};

struct RecurrentRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(float); }
};

struct GatedRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) { return chunk_rows(g) * kHidden * sizeof(_Float16); }
};

struct NormArguments {
    const float * x;
    int rows;
    const float * gamma;
    const float * beta;
    _Float16 * out;
};

struct NormLayout {
    static const float * x(const NormArguments & a) { return a.x; }
    static int rows(const NormArguments & a) { return a.rows; }
    static const float * gamma(const NormArguments & a) { return a.gamma; }
    static const float * beta(const NormArguments & a) { return a.beta; }
    static _Float16 * out(const NormArguments & a) { return a.out; }
};

template <class L, class A>
concept NormRowsLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, NormRowsLayout<A> L>
struct NormalizeQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int rows = L::rows(a);
        const int quads = (rows + 3) / 4;
        const int end = quads < 16 * (unit.index + 1) ? quads : 16 * (unit.index + 1);
        for (int quad = 16 * unit.index; quad < end; quad++) {
            const Vector<float> * inputs[4];
            Vector<_Float16> * outputs[4];
            for (int r = 0; r < 4; r++) {
                const int row = 4 * quad + r < rows ? 4 * quad + r : rows - 1;
                inputs[r] = vector::vectors(L::x(a) + static_cast<size_t>(row) * kHidden);
                outputs[r] = vector::vectors(L::out(a) + static_cast<size_t>(row) * kHidden);
            }
            tile::layer_norm_quad<kVectors>(inputs, vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)), 1e-5f,
                                            outputs);
        }
    }
};

struct QuadBlockUnits {
    static int units(const NormArguments & a) { return (a.rows + 63) / 64; }
};

using NormSchedule = schedule::Pipeline<
    NormArguments, schedule::Chain<schedule::Stage<NormalizeQuads<NormArguments, NormLayout>, schedule::OnWorkers<0>>>,
    QuadBlockUnits>;

template <class X>
struct NormOf {
    static NormArguments of(const schedule::Placed<ChunkValues, Reads<X>, Writes<NormalizedRows>> & a) {
        const ChunkValues & values = a;
        return {a.template read<X>() + static_cast<size_t>(values.first) * kHidden, values.rows,
                values.layer.part<float>(kda_part::kNorm1Gamma), values.layer.part<float>(kda_part::kNorm1Beta),
                a.template write<NormalizedRows>()};
    }
};

struct ProjectionOf {
    static vt::ProjectionArguments
    of(const schedule::Placed<ChunkValues, Reads<NormalizedRows>, Writes<vt::RowScales>, Updates<ProjectionRows>> & a) {
        const ChunkValues & values = a;
        return {a.template read<NormalizedRows>(),
                nullptr,
                values.rows,
                values.layer.part<float>(kda_part::kQkvInverseScale),
                a.template write<vt::RowScales>(),
                values.layer.part<uint8_t>(kda_part::kQkvWeights),
                values.layer.part<float>(kda_part::kQkvScales),
                nullptr,
                a.template write<ProjectionRows>() + static_cast<size_t>(kCarried) * kKdaProjections};
    }
};

template <int kColumns, int kPart, class In, class Out>
struct RowsGemmOf {
    static fp16_maps::ConvolutionArguments<conv::ToF32Rows<kColumns>> of(
        const schedule::Placed<ChunkValues, Reads<In>, Writes<Out>> & a) {
        const ChunkValues & values = a;
        return {a.template read<In>(),    1, values.rows, 1, values.rows, values.layer.part<uint8_t>(kPart),
                {a.template write<Out>()}};
    }
};

template <int kK, int kColumns, int kPart, class In, class Out>
using RowsGemmEntries = fp16_maps::ConvolutionEntries<conv::Shape<kK, 1, 1, 1, kColumns, 4, false, true>,
                                                      conv::ToF32Rows<kColumns>, RowsGemmOf<kColumns, kPart, In, Out>>;

struct SplitArguments {
    const float * low_rank;
    int rows;
    _Float16 * decay_rank;
    _Float16 * gate_rank;
};

struct SplitLayout {
    static const float * low_rank(const SplitArguments & a) { return a.low_rank; }
    static int rows(const SplitArguments & a) { return a.rows; }
    static _Float16 * decay_rank(const SplitArguments & a) { return a.decay_rank; }
    static _Float16 * gate_rank(const SplitArguments & a) { return a.gate_rank; }
};

template <class L, class A>
concept LowRankLayout = requires(const A & a) {
    { L::low_rank(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::decay_rank(a) } -> std::convertible_to<_Float16 *>;
    { L::gate_rank(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, LowRankLayout<A> L>
struct SplitLowRank {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int end = L::rows(a) < 32 * (unit.index + 1) ? L::rows(a) : 32 * (unit.index + 1);
        for (int t = 32 * unit.index; t < end; t++) {
            const auto * row = vector::vectors(L::low_rank(a) + static_cast<size_t>(t) * kLowRankColumns);
            vector::vectors(L::decay_rank(a) + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[0], row[1]);
            vector::vectors(L::gate_rank(a) + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[2], row[3]);
        }
    }
};

struct SplitUnits {
    static int units(const SplitArguments & a) { return (a.rows + 31) / 32; }
};

using SplitSchedule = schedule::Pipeline<
    SplitArguments, schedule::Chain<schedule::Stage<SplitLowRank<SplitArguments, SplitLayout>, schedule::OnWorkers<0>>>,
    SplitUnits>;

struct SplitOf {
    static SplitArguments of(
        const schedule::Placed<ChunkValues, Reads<LowRankRows>, Writes<DecayRankRows>, Writes<GateRankRows>> & a) {
        const ChunkValues & values = a;
        return {a.template read<LowRankRows>(), values.rows, a.template write<DecayRankRows>(),
                a.template write<GateRankRows>()};
    }
};

struct PrepareArguments {
    const float * projections;
    const float * convolutions;
    const float * decay_rates;
    const float * decay_bias;
    const float * low_rank;
    float * queries;
    float * keys;
    float * values;
    float * decay;
    float * beta;
    int rows;
};

struct PrepareLayout {
    static const float * projections(const PrepareArguments & a) { return a.projections; }
    static const float * convolutions(const PrepareArguments & a) { return a.convolutions; }
    static const float * decay_rates(const PrepareArguments & a) { return a.decay_rates; }
    static const float * decay_bias(const PrepareArguments & a) { return a.decay_bias; }
    static const float * low_rank(const PrepareArguments & a) { return a.low_rank; }
    static float * queries(const PrepareArguments & a) { return a.queries; }
    static float * keys(const PrepareArguments & a) { return a.keys; }
    static float * values(const PrepareArguments & a) { return a.values; }
    static float * decay(const PrepareArguments & a) { return a.decay; }
    static float * beta(const PrepareArguments & a) { return a.beta; }
};

template <class L, class A>
concept TokenInputsLayout = requires(const A & a) {
    { L::projections(a) } -> std::convertible_to<const float *>;
    { L::convolutions(a) } -> std::convertible_to<const float *>;
    { L::decay_rates(a) } -> std::convertible_to<const float *>;
    { L::decay_bias(a) } -> std::convertible_to<const float *>;
    { L::low_rank(a) } -> std::convertible_to<const float *>;
    { L::queries(a) } -> std::convertible_to<float *>;
    { L::keys(a) } -> std::convertible_to<float *>;
    { L::values(a) } -> std::convertible_to<float *>;
    { L::decay(a) } -> std::convertible_to<float *>;
    { L::beta(a) } -> std::convertible_to<float *>;
};

template <class A, TokenInputsLayout<A> L>
struct PrepareTokens {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int t = unit.index;
        float * outputs[3] = {L::queries(a), L::keys(a), L::values(a)};
        for (int p = 0; p < 3; p++) {
            const Vector<float> * rows[kKdaConvolutionTaps];
            for (int tap = 0; tap < kKdaConvolutionTaps; tap++) {
                rows[tap] =
                    vector::vectors(L::projections(a) + static_cast<size_t>(t + tap) * kKdaProjections + p * kHidden);
            }
            const auto * weights =
                vector::vectors(L::convolutions(a) + static_cast<size_t>(p) * kKdaConvolutionTaps * kHidden);
            auto * out = vector::vectors(outputs[p] + static_cast<size_t>(t) * kHidden);
            for (int c = 0; c < kVectors; c++) {
                Vector<float> y = weights[c] * rows[0][c];
                for (int tap = 1; tap < kKdaConvolutionTaps; tap++) y = y + weights[tap * kVectors + c] * rows[tap][c];
                out[c] = y * vector::sigmoid(y);
            }
        }

        for (int p = 0; p < 2; p++) {
            auto * x = vector::vectors(outputs[p] + static_cast<size_t>(t) * kHidden);
            const float scale = p == 0 ? 0.125f : 1.0f;
            for (int h = 0; h < kHeads; h++) {
                const Vector<float> low = x[2 * h];
                const Vector<float> high = x[2 * h + 1];
                const Vector<float> sum = vector::sum_to_all_lanes(low * low + high * high);
                const Vector<float> inverse = vector::precise_reciprocal_square_root(sum + 1e-6f) * scale;
                x[2 * h] = low * inverse;
                x[2 * h + 1] = high * inverse;
            }
        }

        auto * decay = vector::vectors(L::decay(a) + static_cast<size_t>(t) * kHidden);
        const auto * bias = vector::vectors(L::decay_bias(a));
        for (int c = 0; c < kVectors; c++) {
            const float rate = L::decay_rates(a)[c / 2];
            decay[c] = vector::exponential(softplus(decay[c] + bias[c]) * -rate);
        }

        const float * logits = L::low_rank(a) + static_cast<size_t>(t) * kLowRankColumns + kBetaColumn;
        float * beta = L::beta(a) + static_cast<size_t>(t) * kHeads;
        for (int h = 0; h < kHeads; h++) beta[h] = 1.0f / (1.0f + expf(-logits[h]));
    }

    BENZENE_VECTOR_FUNCTION static Vector<float> softplus(Vector<float> x) {
        return max(x, Vector<float>::zero()) + vector::log1p_unit(vector::exponential(vector::minus_absolute(x)));
    }
};

struct PrepareUnits {
    static int units(const PrepareArguments & a) { return a.rows; }
};

using PrepareSchedule = schedule::Pipeline<
    PrepareArguments,
    schedule::Chain<schedule::Stage<PrepareTokens<PrepareArguments, PrepareLayout>, schedule::OnWorkers<0>>>,
    PrepareUnits>;

struct PrepareOf {
    static PrepareArguments of(
        const schedule::Placed<ChunkValues, Reads<ProjectionRows>, Reads<LowRankRows>, Writes<QueryRows>,
                               Writes<KeyRows>, Writes<ValueRows>, Updates<DecayRows>, Writes<BetaRows>> & a) {
        const ChunkValues & values = a;
        return {a.template read<ProjectionRows>(),
                values.layer.part<float>(kda_part::kConvolutions),
                values.layer.part<float>(kda_part::kDecayRates),
                values.layer.part<float>(kda_part::kDecayBias),
                a.template read<LowRankRows>(),
                a.template write<QueryRows>(),
                a.template write<KeyRows>(),
                a.template write<ValueRows>(),
                a.template write<DecayRows>(),
                a.template write<BetaRows>(),
                values.rows};
    }
};

struct RecurrenceOf {
    static kernels::gated_delta_rule::Arguments of(
        const schedule::Placed<ChunkValues, Reads<QueryRows>, Reads<KeyRows>, Reads<ValueRows>, Reads<DecayRows>,
                               Reads<BetaRows>, Writes<RecurrentRows>> & a) {
        const ChunkValues & values = a;
        return {values.rows,
                kHidden,
                a.template read<QueryRows>(),
                a.template read<KeyRows>(),
                a.template read<ValueRows>(),
                a.template read<DecayRows>(),
                a.template read<BetaRows>(),
                kHeads,
                values.recurrent_state,
                a.template write<RecurrentRows>()};
    }
};

struct GatingArguments {
    const float * recurrent;
    const float * gate;
    const float * gamma;
    _Float16 * out;
    int rows;
};

struct GatingLayout {
    static const float * recurrent(const GatingArguments & a) { return a.recurrent; }
    static const float * gate(const GatingArguments & a) { return a.gate; }
    static const float * gamma(const GatingArguments & a) { return a.gamma; }
    static _Float16 * out(const GatingArguments & a) { return a.out; }
};

template <class L, class A>
concept GatedOutputLayout = requires(const A & a) {
    { L::recurrent(a) } -> std::convertible_to<const float *>;
    { L::gate(a) } -> std::convertible_to<const float *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, GatedOutputLayout<A> L>
struct GateOutputs {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int t = unit.index;
        const auto * o = vector::vectors(L::recurrent(a) + static_cast<size_t>(t) * kHidden);
        const auto * gate = vector::vectors(L::gate(a) + static_cast<size_t>(t) * kHidden);
        const auto * gamma = vector::vectors(L::gamma(a));
        auto * out = vector::vectors(L::out(a) + static_cast<size_t>(t) * kHidden);
        for (int h = 0; h < kHeads; h++) {
            Vector<float> y[2];
            tile::rms_norm_row<2>(o + 2 * h, y, gamma, 1e-5f);
            out[h] = to_float16(y[0] * vector::sigmoid(gate[2 * h]), y[1] * vector::sigmoid(gate[2 * h + 1]));
        }
    }
};

struct GatingUnits {
    static int units(const GatingArguments & a) { return a.rows; }
};

using GatingSchedule = schedule::Pipeline<
    GatingArguments,
    schedule::Chain<schedule::Stage<GateOutputs<GatingArguments, GatingLayout>, schedule::OnWorkers<0>>>, GatingUnits>;

struct GatingOf {
    static GatingArguments of(
        const schedule::Placed<ChunkValues, Reads<RecurrentRows>, Reads<GateRows>, Writes<GatedRows>> & a) {
        const ChunkValues & values = a;
        return {a.template read<RecurrentRows>(), a.template read<GateRows>(),
                values.layer.part<float>(kda_part::kOutputNormGamma), a.template write<GatedRows>(), values.rows};
    }
};

template <class X>
struct OutputProjectionOf {
    static vt::ProjectionArguments of(
        const schedule::Placed<ChunkValues, Reads<GatedRows>, Writes<vt::RowScales>, Updates<X>> & a) {
        const ChunkValues & values = a;
        return {a.template read<GatedRows>(),
                nullptr,
                values.rows,
                values.layer.part<float>(kda_part::kOutputInverseScale),
                a.template write<vt::RowScales>(),
                values.layer.part<uint8_t>(kda_part::kOutputWeights),
                values.layer.part<float>(kda_part::kOutputScales),
                nullptr,
                a.template write<X>() + static_cast<size_t>(values.first) * kHidden};
    }
};

struct Start {
    static runtime::Status run(const schedule::Placed<LayerValues, Writes<ProjectionRows>> & a) {
        const LayerValues & values = a;
        *values.timer = runtime::StageTimer(values.statistics);
        memcpy(a.template write<ProjectionRows>(), values.carried_projections,
               static_cast<size_t>(kCarried) * kKdaProjections * sizeof(float));
        return {};
    }
};

struct CarryProjections {
    static runtime::Status run(const schedule::Placed<ChunkValues, Updates<ProjectionRows>> & a) {
        const ChunkValues & values = a;
        float * projections = a.template write<ProjectionRows>();
        memmove(projections, projections + static_cast<size_t>(values.rows) * kKdaProjections,
                static_cast<size_t>(kCarried) * kKdaProjections * sizeof(float));
        return {};
    }
};

struct StoreCarried {
    static runtime::Status run(const schedule::Placed<LayerValues, Reads<ProjectionRows>> & a) {
        const LayerValues & values = a;
        memcpy(values.carried_projections, a.template read<ProjectionRows>(),
               static_cast<size_t>(kCarried) * kKdaProjections * sizeof(float));
        return {};
    }
};

struct LayerMlpParts {
    static constexpr int kNorm2Gamma = kda_part::kNorm2Gamma;
    static constexpr int kNorm2Beta = kda_part::kNorm2Beta;
    static constexpr int kFc1Weights = kda_part::kFc1Weights;
    static constexpr int kFc1Scales = kda_part::kFc1Scales;
    static constexpr int kFc1Bias = kda_part::kFc1Bias;
    static constexpr int kFc2Weights = kda_part::kFc2Weights;
    static constexpr int kFc2Scales = kda_part::kFc2Scales;
    static constexpr int kFc2Bias = kda_part::kFc2Bias;
    static constexpr int kFc2InverseScale = kda_part::kFc2InverseScale;
};

template <class X>
using Entries = schedule::Sequence<
    schedule::Serial<Start>,
    schedule::Repeat<
        Chunks, schedule::With<
                    ChunkOf, schedule::Bound<NormSchedule, NormOf<X>>,
                    schedule::Bound<vt::ProjectionSchedule<kHidden, kKdaProjections, false>, ProjectionOf>,
                    RowsGemmEntries<kHidden, kLowRankColumns, kda_part::kLowRankWeights, NormalizedRows, LowRankRows>,
                    schedule::Bound<SplitSchedule, SplitOf>,
                    RowsGemmEntries<kLowRank, kHidden, kda_part::kDecayWeights, DecayRankRows, DecayRows>,
                    RowsGemmEntries<kLowRank, kHidden, kda_part::kOutputGateWeights, GateRankRows, GateRows>,
                    schedule::Bound<PrepareSchedule, PrepareOf>,
                    schedule::Bound<kernels::gated_delta_rule::Schedule, RecurrenceOf>,
                    schedule::Bound<GatingSchedule, GatingOf>,
                    schedule::Bound<vt::ProjectionSchedule<kHidden, kHidden, true>, OutputProjectionOf<X>>,
                    schedule::Serial<CarryProjections>>>,
    schedule::Serial<StoreCarried>, schedule::Serial<vt::MlpTables<kHidden, LayerMlpParts>>,
    schedule::Repeat<
        vt::MlpChunks,
        schedule::Bound<vt::Fc1Schedule<kHidden, kMlpHidden>, vt::MlpFc1<kHidden, 1e-5f, X, LayerMlpParts>>,
        schedule::Bound<vt::Fc2Schedule<kHidden, kMlpHidden>, vt::MlpFc2<kHidden, X, LayerMlpParts>>>,
    schedule::Serial<vt::BlockLap<frames_stat::kKdaMicroseconds>>>;

}
#pragma GCC visibility pop
