// The Kimi Delta Attention blocks (protocol::horizonstream::kda_part): x + ls1 KDA(norm1(x)), then the MLP. Per token
// (the checkout's GLAAttention: fla's KimiDeltaAttention, its PyTorch definition in benzene.models.horizonstream.kda):
//   q, k, v  silu(causal depthwise convolution of q_proj / k_proj / v_proj(x), 4 taps), the convolution continuing over
//            the stream (its inputs of the last three tokens kept in the state)
//   decay    exp(-exp(A_log[h]) * softplus(f_proj(x) + dt_bias)); beta = sigmoid(b_proj(x))
//   q, k     per head / sqrt(sum x^2 + 1e-6); q times 1 / 8
//   o        the gated delta rule (kernels/gated_delta_rule.h), its state the stream's
//   output   o_proj(RMSNorm(o; 1e-5) * o_norm.weight * sigmoid(g_proj(x))) per head
// The tokens go in chunks of a frame's tokens; the projections q / k / v are one W8A8 GEMM on norm1's fp16 output
// (times its inverse smoothing vector), f_proj / g_proj / b_proj fp16 GEMMs (kernels/convolution_fp16.h 1 x 1) on the
// same rows.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/kernels/gated_delta_rule.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {
namespace {

namespace kda_part = protocol::horizonstream::kda_part;
namespace frames_stat = protocol::horizonstream::frames_stat;
namespace conv = kernels::convolution_fp16;
using vector::exponential;
using vector::sigmoid;
using vector::Vector;

constexpr int kLowRank = 64;
constexpr int kLowRankColumns = protocol::horizonstream::kKdaLowRankColumns;
constexpr int kBetaColumn = 2 * kLowRank;  // b_proj's columns in the low-rank GEMM's output
constexpr int kCarried = kKdaConvolutionTaps - 1;
constexpr int kVectors = kHidden / 32;

// ln(1 + e^x) = max(x, 0) + ln(1 + e^-|x|)
BENZENE_VECTOR_FUNCTION Vector<float> softplus(Vector<float> x) {
    return max(x, Vector<float>::zero()) + vector::log1p_unit(exponential(vector::minus_absolute(x)));
}

// The chunk's buffers (C tokens): the stream's, allocated for C tokens once.
using Buffers = KdaBuffers;

bool allocate(Buffers * b, int tokens) {
    if (b->tokens == tokens) return true;
    const auto rows = static_cast<size_t>(tokens);
    b->tokens = 0;
    const bool allocated = runtime::allocate(b->normalized, rows * kHidden) &&
                           runtime::allocate(b->projections, (rows + kCarried) * kKdaProjections) &&
                           runtime::allocate(b->low_rank, rows * kLowRankColumns) &&
                           runtime::allocate(b->low_rank_f16[0], rows * kLowRank) &&
                           runtime::allocate(b->low_rank_f16[1], rows * kLowRank) &&
                           runtime::allocate(b->decay, rows * kHidden) && runtime::allocate(b->gate, rows * kHidden) &&
                           runtime::allocate(b->q, rows * kHidden) && runtime::allocate(b->k, rows * kHidden) &&
                           runtime::allocate(b->v, rows * kHidden) && runtime::allocate(b->beta, rows * kHeads) &&
                           runtime::allocate(b->o, rows * kHidden) && runtime::allocate(b->output, rows * kHidden);
    if (allocated) b->tokens = tokens;
    return allocated;
}

struct PrepareJob {
    const Buffers * buffers;
    const float * convolutions;  // [3][4][1024]
    const float * decay_rates;   // [16]
    const float * decay_bias;    // [1024]
};

// Token t's q, k, v, decay factors and beta.
void prepare_token(void * context, int t, int) {
    const auto * job = static_cast<const PrepareJob *>(context);
    const Buffers & b = *job->buffers;
    float * outputs[3] = {b.q.get(), b.k.get(), b.v.get()};
    for (int p = 0; p < 3; p++) {
        const Vector<float> * rows[kKdaConvolutionTaps];
        for (int tap = 0; tap < kKdaConvolutionTaps; tap++) {
            rows[tap] =
                vector::vectors(b.projections.get() + static_cast<size_t>(t + tap) * kKdaProjections + p * kHidden);
        }
        const auto * weights =
            vector::vectors(job->convolutions + static_cast<size_t>(p) * kKdaConvolutionTaps * kHidden);
        auto * out = vector::vectors(outputs[p] + static_cast<size_t>(t) * kHidden);
        for (int c = 0; c < kVectors; c++) {
            Vector<float> y = weights[c] * rows[0][c];
            for (int tap = 1; tap < kKdaConvolutionTaps; tap++) y = y + weights[tap * kVectors + c] * rows[tap][c];
            out[c] = y * sigmoid(y);
        }
    }

    for (int p = 0; p < 2; p++) {  // q and k per head / sqrt(sum x^2 + 1e-6), q times 1 / 8
        auto * x = vector::vectors(outputs[p] + static_cast<size_t>(t) * kHidden);
        const float scale = p == 0 ? 0.125f : 1.0f;
        for (int h = 0; h < kHeads; h++) {
            const Vector<float> a = x[2 * h];
            const Vector<float> c = x[2 * h + 1];
            const Vector<float> sum = vector::sum_to_all_lanes(a * a + c * c);
            const Vector<float> inverse = vector::precise_reciprocal_square_root(sum + 1e-6f) * scale;
            x[2 * h] = a * inverse;
            x[2 * h + 1] = c * inverse;
        }
    }

    auto * decay = vector::vectors(b.decay.get() + static_cast<size_t>(t) * kHidden);
    const auto * bias = vector::vectors(job->decay_bias);
    for (int c = 0; c < kVectors; c++) {
        const float rate = job->decay_rates[c / 2];  // two vectors per head
        decay[c] = exponential(softplus(decay[c] + bias[c]) * -rate);
    }

    const float * logits = b.low_rank.get() + static_cast<size_t>(t) * kLowRankColumns + kBetaColumn;
    float * beta = b.beta.get() + static_cast<size_t>(t) * kHeads;
    for (int h = 0; h < kHeads; h++) beta[h] = 1.0f / (1.0f + expf(-logits[h]));
}

struct OutputJob {
    const Buffers * buffers;
    const float * norm_gamma;  // [64]
};

// Token t's RMSNorm(o) * o_norm.weight * sigmoid(g) per head, as fp16.
void output_token(void * context, int t, int) {
    const auto * job = static_cast<const OutputJob *>(context);
    const Buffers & b = *job->buffers;
    const auto * o = vector::vectors(b.o.get() + static_cast<size_t>(t) * kHidden);
    const auto * gate = vector::vectors(b.gate.get() + static_cast<size_t>(t) * kHidden);
    const auto * gamma = vector::vectors(job->norm_gamma);
    auto * out = vector::vectors(b.output.get() + static_cast<size_t>(t) * kHidden);
    for (int h = 0; h < kHeads; h++) {
        Vector<float> y[2];
        tile::rms_norm_row<2>(o + 2 * h, y, gamma, 1e-5f);
        out[h] = to_float16(y[0] * sigmoid(gate[2 * h]), y[1] * sigmoid(gate[2 * h + 1]));
    }
}

struct LowRankJob {
    const Buffers * buffers;
};

// Row t's f_proj.0 and g_proj.0 outputs as fp16 (the second GEMMs' input rows).
void convert_low_rank(void * context, int t, int) {
    const Buffers & b = *static_cast<const LowRankJob *>(context)->buffers;
    const auto * row = vector::vectors(b.low_rank.get() + static_cast<size_t>(t) * kLowRankColumns);
    vector::vectors(b.low_rank_f16[0].get() + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[0], row[1]);
    vector::vectors(b.low_rank_f16[1].get() + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[2], row[3]);
}

struct NormJob {
    const float * x;  // the chunk's rows
    int rows;
    const float * gamma;
    const float * beta;
    _Float16 * out;
};

// LayerNorm (two passes, as tile/layer_norm.h) of a quad of the chunk's rows into fp16 (a short last quad
// repeats its last row).
void normalize_quad(void * context, int quad, int) {
    const auto * job = static_cast<const NormJob *>(context);
    const Vector<float> * inputs[4];
    Vector<_Float16> * outputs[4];
    for (int r = 0; r < 4; r++) {
        const int row = 4 * quad + r < job->rows ? 4 * quad + r : job->rows - 1;
        inputs[r] = vector::vectors(job->x + static_cast<size_t>(row) * kHidden);
        outputs[r] = vector::vectors(job->out + static_cast<size_t>(row) * kHidden);
    }
    tile::layer_norm_quad<kHidden / 32>(inputs, vector::vectors(job->gamma), vector::vectors(job->beta), 1e-5f,
                                        outputs);
}

// An fp16 GEMM (kernels/convolution_fp16.h, 1 x 1) of `rows` rows of kK into f32 rows of kN.
template <int kK, int kN>
runtime::Status gemm_f16(runtime::Session & session, const _Float16 * input, int rows, const uint8_t * weights,
                         float * out) {
    return conv::run<conv::Shape<kK, 1, 1, 1, kN, 4, false, true>, conv::ToF32Rows<kN>>(session, {input, 1, rows, kK},
                                                                                        1, rows, weights, {out});
}

// One chunk of tokens [first, first + count) of w->x.
runtime::Status run_chunk(runtime::Session & session, Buffers & b, vision_transformer::Workspace * w,
                          const LayerWeights & layer, float * state, int first, int count) {
    NormJob norm{w->x.get() + static_cast<size_t>(first) * kHidden, count, layer.part<float>(kda_part::kNorm1Gamma),
                 layer.part<float>(kda_part::kNorm1Beta), b.normalized.get()};
    runtime::Status status =
        runtime::parallel_for(session, runtime::kHvxThreads, (count + 3) / 4, normalize_quad, &norm);
    if (!status) return status;

    status = vision_transformer::linear<kHidden, kKdaProjections, false>(
        session, w->row_scales.get(), b.normalized.get(), count, layer.part<float>(kda_part::kQkvInverseScale),
        {layer.part<uint8_t>(kda_part::kQkvWeights), layer.part<float>(kda_part::kQkvScales)}, nullptr,
        b.projections.get() + static_cast<size_t>(kCarried) * kKdaProjections);
    if (!status) return status;
    status = gemm_f16<kHidden, kLowRankColumns>(session, b.normalized.get(), count,
                                                layer.part<uint8_t>(kda_part::kLowRankWeights), b.low_rank.get());
    if (!status) return status;
    LowRankJob low_rank{&b};
    status = runtime::parallel_for(session, runtime::kHvxThreads, count, convert_low_rank, &low_rank);
    if (!status) return status;
    status = gemm_f16<kLowRank, kHidden>(session, b.low_rank_f16[0].get(), count,
                                         layer.part<uint8_t>(kda_part::kDecayWeights), b.decay.get());
    if (!status) return status;
    status = gemm_f16<kLowRank, kHidden>(session, b.low_rank_f16[1].get(), count,
                                         layer.part<uint8_t>(kda_part::kOutputGateWeights), b.gate.get());
    if (!status) return status;

    PrepareJob prepare{&b, layer.part<float>(kda_part::kConvolutions), layer.part<float>(kda_part::kDecayRates),
                       layer.part<float>(kda_part::kDecayBias)};
    status = runtime::parallel_for(session, runtime::kHvxThreads, count, prepare_token, &prepare);
    if (!status) return status;

    status = kernels::gated_delta_rule::run(session, {count, kHidden, b.q.get(), b.k.get(), b.v.get(), b.decay.get(),
                                                      b.beta.get(), kHeads, state, b.o.get()});
    if (!status) return status;

    OutputJob output_job{&b, layer.part<float>(kda_part::kOutputNormGamma)};
    status = runtime::parallel_for(session, runtime::kHvxThreads, count, output_token, &output_job);
    if (!status) return status;

    status = vision_transformer::linear<kHidden, kHidden, true>(
        session, w->row_scales.get(), b.output.get(), count, layer.part<float>(kda_part::kOutputInverseScale),
        {layer.part<uint8_t>(kda_part::kOutputWeights), layer.part<float>(kda_part::kOutputScales)}, nullptr,
        w->x.get() + static_cast<size_t>(first) * kHidden);
    if (!status) return status;

    // the chunk's last inputs carry to the next one
    memmove(b.projections.get(), b.projections.get() + static_cast<size_t>(count) * kKdaProjections,
            static_cast<size_t>(kCarried) * kKdaProjections * sizeof(float));
    return {};
}

}  // namespace

runtime::Status run_kda_block(runtime::Session & session, State & state, vision_transformer::Workspace * w,
                              const LayerWeights & layer, int kept, int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    Buffers & b = state.kda_buffers;
    const int chunk = state.frame_tokens;
    if (!allocate(&b, chunk)) return std::unexpected(runtime::Error::kNoMemory);
    float * carried = state.kda_inputs.get() + static_cast<size_t>(kept) * kCarried * kKdaProjections;
    float * recurrent = state.kda_states.get() + static_cast<size_t>(kept) * kHeads * kHeadDimensions * kHeadDimensions;
    memcpy(b.projections.get(), carried, static_cast<size_t>(kCarried) * kKdaProjections * sizeof(float));
    for (int first = 0; first < w->tokens; first += chunk) {
        const int count = w->tokens - first < chunk ? w->tokens - first : chunk;
        const runtime::Status ran = run_chunk(session, b, w, layer, recurrent, first, count);
        if (!ran) return ran;
    }
    memcpy(carried, b.projections.get(), static_cast<size_t>(kCarried) * kKdaProjections * sizeof(float));

    const runtime::Status mlp = vision_transformer::run_mlp(
        session, w,
        {layer.part<float>(kda_part::kNorm2Gamma),
         layer.part<float>(kda_part::kNorm2Beta),
         {layer.part<uint8_t>(kda_part::kFc1Weights), layer.part<float>(kda_part::kFc1Scales)},
         layer.part<float>(kda_part::kFc1Bias),
         {layer.part<uint8_t>(kda_part::kFc2Weights), layer.part<float>(kda_part::kFc2Scales)},
         layer.part<float>(kda_part::kFc2Bias),
         layer.part<float>(kda_part::kFc2InverseScale)},
        1e-5f, nullptr);
    if (!mlp) return mlp;
    timer.lap(frames_stat::kKdaMicroseconds);
    return {};
}

}  // namespace benzene::models::horizonstream
