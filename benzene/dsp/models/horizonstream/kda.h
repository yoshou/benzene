#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/primitives/gated_delta_rule.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream::kda {

namespace conv = kernels::convolution_fp16;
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

template <class X>
struct NormUsesOf {
    using Type = schedule::Placed<ChunkValues, Reads<X>, Writes<NormalizedRows>>;
};

template <class X>
struct NormalizeQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const ChunkValues & a) { return (a.rows + 63) / 64; }

    static void run(const typename NormUsesOf<X>::Type & a, schedule::Unit unit) {
        const float * x = a.template read<X>() + static_cast<size_t>(a.first) * kHidden;
        const float * gamma = a.layer.template part<float>(kda_part::kNorm1Gamma);
        const float * beta = a.layer.template part<float>(kda_part::kNorm1Beta);
        _Float16 * out = a.template write<NormalizedRows>();
        const int rows = a.rows;
        const int quads = (rows + 3) / 4;
        const int end = quads < 16 * (unit.index + 1) ? quads : 16 * (unit.index + 1);
        for (int quad = 16 * unit.index; quad < end; quad++) {
            const Vector<float> * inputs[4];
            Vector<_Float16> * outputs[4];
            for (int r = 0; r < 4; r++) {
                const int row = 4 * quad + r < rows ? 4 * quad + r : rows - 1;
                inputs[r] = vector::vectors(x + static_cast<size_t>(row) * kHidden);
                outputs[r] = vector::vectors(out + static_cast<size_t>(row) * kHidden);
            }
            tile::layer_norm_quad<kVectors>(inputs, vector::vectors(gamma), vector::vectors(beta), 1e-5f, outputs);
        }
    }
};

template <class X>
using NormSchedule = schedule::WorkerPipeline<typename NormUsesOf<X>::Type, NormalizeQuads<X>>;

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

using SplitUses = schedule::Placed<ChunkValues, Reads<LowRankRows>, Writes<DecayRankRows>, Writes<GateRankRows>>;

struct SplitLowRank {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const ChunkValues & a) { return (a.rows + 31) / 32; }

    static void run(const SplitUses & a, schedule::Unit unit) {
        const float * low_rank = a.read<LowRankRows>();
        _Float16 * decay_rank = a.write<DecayRankRows>();
        _Float16 * gate_rank = a.write<GateRankRows>();
        const int end = a.rows < 32 * (unit.index + 1) ? a.rows : 32 * (unit.index + 1);
        for (int t = 32 * unit.index; t < end; t++) {
            const auto * row = vector::vectors(low_rank + static_cast<size_t>(t) * kLowRankColumns);
            vector::vectors(decay_rank + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[0], row[1]);
            vector::vectors(gate_rank + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[2], row[3]);
        }
    }
};

using SplitSchedule = schedule::WorkerPipeline<SplitUses, SplitLowRank>;

using PrepareUses =
    schedule::Placed<ChunkValues, Reads<ProjectionRows>, Reads<LowRankRows>, Writes<QueryRows>, Writes<KeyRows>,
                     Writes<ValueRows>, Updates<DecayRows>, Writes<BetaRows>>;

struct PrepareTokens {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const ChunkValues & a) { return a.rows; }

    static void run(const PrepareUses & a, schedule::Unit unit) {
        const int t = unit.index;
        const float * projections = a.read<ProjectionRows>();
        const float * convolutions = a.layer.part<float>(kda_part::kConvolutions);
        const float * decay_rates = a.layer.part<float>(kda_part::kDecayRates);
        const float * decay_bias = a.layer.part<float>(kda_part::kDecayBias);
        const float * low_rank = a.read<LowRankRows>();
        float * outputs[3] = {a.write<QueryRows>(), a.write<KeyRows>(), a.write<ValueRows>()};
        for (int p = 0; p < 3; p++) {
            const Vector<float> * rows[kKdaConvolutionTaps];
            for (int tap = 0; tap < kKdaConvolutionTaps; tap++) {
                rows[tap] =
                    vector::vectors(projections + static_cast<size_t>(t + tap) * kKdaProjections + p * kHidden);
            }
            const auto * weights =
                vector::vectors(convolutions + static_cast<size_t>(p) * kKdaConvolutionTaps * kHidden);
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

        auto * decay = vector::vectors(a.write<DecayRows>() + static_cast<size_t>(t) * kHidden);
        const auto * bias = vector::vectors(decay_bias);
        for (int c = 0; c < kVectors; c++) {
            const float rate = decay_rates[c / 2];
            decay[c] = vector::exponential(softplus(decay[c] + bias[c]) * -rate);
        }

        const float * logits = low_rank + static_cast<size_t>(t) * kLowRankColumns + kBetaColumn;
        float * beta = a.write<BetaRows>() + static_cast<size_t>(t) * kHeads;
        for (int h = 0; h < kHeads; h++) beta[h] = 1.0f / (1.0f + expf(-logits[h]));
    }

    BENZENE_VECTOR_FUNCTION static Vector<float> softplus(Vector<float> x) {
        return max(x, Vector<float>::zero()) + vector::log1p_unit(vector::exponential(vector::minus_absolute(x)));
    }
};

using PrepareSchedule = schedule::WorkerPipeline<PrepareUses, PrepareTokens>;

struct RecurrenceOf {
    static primitives::gated_delta_rule::Arguments of(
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

using GatingUses = schedule::Placed<ChunkValues, Reads<RecurrentRows>, Reads<GateRows>, Writes<GatedRows>>;

struct GateOutputs {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const ChunkValues & a) { return a.rows; }

    static void run(const GatingUses & a, schedule::Unit unit) {
        const int t = unit.index;
        const auto * o = vector::vectors(a.read<RecurrentRows>() + static_cast<size_t>(t) * kHidden);
        const auto * gate = vector::vectors(a.read<GateRows>() + static_cast<size_t>(t) * kHidden);
        const auto * gamma = vector::vectors(a.layer.part<float>(kda_part::kOutputNormGamma));
        auto * out = vector::vectors(a.write<GatedRows>() + static_cast<size_t>(t) * kHidden);
        for (int h = 0; h < kHeads; h++) {
            Vector<float> y[2];
            tile::rms_norm_row<2>(o + 2 * h, y, gamma, 1e-5f);
            out[h] = to_float16(y[0] * vector::sigmoid(gate[2 * h]), y[1] * vector::sigmoid(gate[2 * h + 1]));
        }
    }
};

using GatingSchedule = schedule::WorkerPipeline<GatingUses, GateOutputs>;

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

struct LoadCarried {
    static runtime::Status run(const schedule::Placed<LayerValues, Writes<ProjectionRows>> & a) {
        const LayerValues & values = a;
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
    schedule::Serial<LoadCarried>,
    schedule::Repeat<
        Chunks, schedule::With<
                    ChunkOf, NormSchedule<X>,
                    schedule::Bound<vt::ProjectionSchedule<kHidden, kKdaProjections, false>, ProjectionOf>,
                    RowsGemmEntries<kHidden, kLowRankColumns, kda_part::kLowRankWeights, NormalizedRows, LowRankRows>,
                    SplitSchedule,
                    RowsGemmEntries<kLowRank, kHidden, kda_part::kDecayWeights, DecayRankRows, DecayRows>,
                    RowsGemmEntries<kLowRank, kHidden, kda_part::kOutputGateWeights, GateRankRows, GateRows>,
                    PrepareSchedule,
                    schedule::Bound<primitives::gated_delta_rule::Schedule, RecurrenceOf>,
                    GatingSchedule,
                    schedule::Bound<vt::ProjectionSchedule<kHidden, kHidden, true>, OutputProjectionOf<X>>,
                    schedule::Serial<CarryProjections>>>,
    schedule::Serial<StoreCarried>, schedule::Serial<vt::MlpTables<kHidden, LayerMlpParts>>,
    schedule::Repeat<
        vt::MlpChunks,
        schedule::Bound<vt::Fc1Schedule<kHidden, kMlpHidden>, vt::MlpFc1<kHidden, 1e-5f, X, LayerMlpParts>>,
        schedule::Bound<vt::Fc2Schedule<kHidden, kMlpHidden>, vt::MlpFc2<kHidden, X, LayerMlpParts>>>>;

}
