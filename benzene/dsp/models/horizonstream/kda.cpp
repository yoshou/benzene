// The Kimi Delta Attention blocks (protocol::horizonstream::kda_part): x + ls1 KDA(norm1(x)), then the MLP. Per token
// (the checkout's GLAAttention: fla's KimiDeltaAttention, its PyTorch definition in benzene.models.horizonstream.kda):
//   q, k, v  silu(causal depthwise convolution of q_proj / k_proj / v_proj(x), 4 taps), the convolution continuing over
//            the stream (its inputs of the last three tokens kept in the state)
//   decay    exp(-exp(A_log[h]) * softplus(f_proj(x) + dt_bias)); beta = sigmoid(b_proj(x))
//   q, k     per head / sqrt(sum x^2 + 1e-6); q times 1 / 8
//   o        the gated delta rule (kernels::gated_delta_rule), its state the stream's
//   output   o_proj(RMSNorm(o; 1e-5) * o_norm.weight * sigmoid(g_proj(x))) per head
// The tokens go in chunks of a frame's tokens; the projections q / k / v are one W8A8 GEMM on norm1's fp16 output
// (times its inverse smoothing vector), f_proj / g_proj / b_proj fp16 GEMMs on the same rows.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/vector.h"
#include "dsp/kernels/gated_delta_rule/gated_delta_rule.h"
#include "dsp/kernels/gemm_fp16/gemm_fp16.h"
#include "dsp/kernels/gemm_w8a8/gemm_w8a8.h"
#include "dsp/kernels/layer_norm/layer_norm.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {
namespace {

namespace kda_part = protocol::horizonstream::kda_part;
namespace frames_stat = protocol::horizonstream::frames_stat;
namespace gemm = kernels::gemm_w8a8;
namespace gemm_fp16 = kernels::gemm_fp16;
using hvx::Vector;

constexpr int kLowRank = 64;
constexpr int kLowRankColumns = protocol::horizonstream::kKdaLowRankColumns;
constexpr int kBetaColumn = 2 * kLowRank;  // b_proj's columns in the low-rank GEMM's output
constexpr int kCarried = kKdaConvolutionTaps - 1;
constexpr int kVectors = kHidden / 32;

// e^x (vector_math::exp2 of x log2 e: x clamped to about [-69, 69])
BENZENE_VECTOR_FUNCTION Vector<float> exponential(Vector<float> x) {
    return vector_math::exp2(x * 1.4426950408889634f);
}

// 1 / (1 + e^-x): with t = e^-|x|, r = 1 / (1 + t) for x >= 0, t r below
BENZENE_VECTOR_FUNCTION Vector<float> sigmoid(Vector<float> x) {
    const Vector<float> t = exponential(vector_math::minus_absolute(x));
    const Vector<float> r = vector_math::reciprocal(t + 1.0f);
    return select(vector_math::sign_bit_set(x), t * r, r);
}

// ln(1 + e^x) = max(x, 0) + ln(1 + e^-|x|)
BENZENE_VECTOR_FUNCTION Vector<float> softplus(Vector<float> x) {
    return max(x, Vector<float>::zero()) + vector_math::log1p_unit(exponential(vector_math::minus_absolute(x)));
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
                hvx::vectors(b.projections.get() + static_cast<size_t>(t + tap) * kKdaProjections + p * kHidden);
        }
        const auto * weights = hvx::vectors(job->convolutions + static_cast<size_t>(p) * kKdaConvolutionTaps * kHidden);
        auto * out = hvx::vectors(outputs[p] + static_cast<size_t>(t) * kHidden);
        for (int c = 0; c < kVectors; c++) {
            Vector<float> y = weights[c] * rows[0][c];
            for (int tap = 1; tap < kKdaConvolutionTaps; tap++) y = y + weights[tap * kVectors + c] * rows[tap][c];
            out[c] = y * sigmoid(y);
        }
    }

    for (int p = 0; p < 2; p++) {  // q and k per head / sqrt(sum x^2 + 1e-6), q times 1 / 8
        auto * x = hvx::vectors(outputs[p] + static_cast<size_t>(t) * kHidden);
        const float scale = p == 0 ? 0.125f : 1.0f;
        for (int h = 0; h < kHeads; h++) {
            const Vector<float> a = x[2 * h];
            const Vector<float> c = x[2 * h + 1];
            const Vector<float> sum = vector_math::sum_to_all_lanes(a * a + c * c);
            const Vector<float> inverse = vector_math::precise_reciprocal_square_root(sum + 1e-6f) * scale;
            x[2 * h] = a * inverse;
            x[2 * h + 1] = c * inverse;
        }
    }

    auto * decay = hvx::vectors(b.decay.get() + static_cast<size_t>(t) * kHidden);
    const auto * bias = hvx::vectors(job->decay_bias);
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
    const auto * o = hvx::vectors(b.o.get() + static_cast<size_t>(t) * kHidden);
    const auto * gate = hvx::vectors(b.gate.get() + static_cast<size_t>(t) * kHidden);
    const auto * gamma = hvx::vectors(job->norm_gamma);
    auto * out = hvx::vectors(b.output.get() + static_cast<size_t>(t) * kHidden);
    for (int h = 0; h < kHeads; h++) {
        const Vector<float> a = o[2 * h];
        const Vector<float> c = o[2 * h + 1];
        const Vector<float> mean_square = vector_math::sum_to_all_lanes(a * a + c * c) * (1.0f / kHeadDimensions);
        const Vector<float> inverse = vector_math::precise_reciprocal_square_root(mean_square + 1e-5f);
        out[h] = to_float16(a * inverse * gamma[0] * sigmoid(gate[2 * h]),
                            c * inverse * gamma[1] * sigmoid(gate[2 * h + 1]));
    }
}

struct LowRankJob {
    const Buffers * buffers;
};

// Row t's f_proj.0 and g_proj.0 outputs as fp16 (the second GEMMs' input rows).
void convert_low_rank(void * context, int t, int) {
    const Buffers & b = *static_cast<const LowRankJob *>(context)->buffers;
    const auto * row = hvx::vectors(b.low_rank.get() + static_cast<size_t>(t) * kLowRankColumns);
    hvx::vectors(b.low_rank_f16[0].get() + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[0], row[1]);
    hvx::vectors(b.low_rank_f16[1].get() + static_cast<size_t>(t) * kLowRank)[0] = to_float16(row[2], row[3]);
}

runtime::Status gemm_f16(runtime::Session & session, const _Float16 * input, int row_stride, int M, int K, int N,
                         const uint8_t * weights, float * out) {
    gemm_fp16::Arguments call;
    call.input_rows = input;
    call.row_stride = row_stride;
    call.weights = weights;
    call.M = M;
    call.K = K;
    call.N = N;
    call.output_form = gemm_fp16::OutputForm::kRowsF32Activation;
    call.rows_f32 = out;
    return gemm_fp16::run(session, call);
}

// One chunk of tokens [first, first + count) of w->x.
runtime::Status run_chunk(runtime::Session & session, Buffers & b, vision_transformer::Workspace * w,
                          const LayerWeights & layer, float * state, int first, int count) {
    kernels::layer_norm::Arguments norm;
    norm.rows = count;
    norm.channels = kHidden;
    norm.input.f32 = w->x.get() + static_cast<size_t>(first) * kHidden;
    norm.input.stride = kHidden;
    norm.gamma = layer.part<float>(kda_part::kNorm1Gamma);
    norm.beta = layer.part<float>(kda_part::kNorm1Beta);
    norm.epsilon = 1e-5f;
    norm.f16 = b.normalized.get();
    norm.f16_stride = kHidden;
    runtime::Status status = kernels::layer_norm::run(session, norm);
    if (!status) return status;

    {
        gemm::Input input;
        input.form = gemm::InputForm::kRowsF16Scaled;
        input.rows_f16 = b.normalized.get();
        input.column_scale = layer.part<float>(kda_part::kQkvInverseScale);
        input.row_stride = kHidden;
        gemm::Output output;
        output.form = gemm::OutputForm::kRowsF32Activation;
        output.rows_f32 = b.projections.get() + static_cast<size_t>(kCarried) * kKdaProjections;
        status = gemm::run(session, {.M = count,
                                     .K = kHidden,
                                     .N = kKdaProjections,
                                     .weights = layer.gemm(kda_part::kQkvWeights, kda_part::kQkvScales),
                                     .input = input,
                                     .output = output});
        if (!status) return status;
    }
    status = gemm_f16(session, b.normalized.get(), kHidden, count, kHidden, kLowRankColumns,
                      layer.part<uint8_t>(kda_part::kLowRankWeights), b.low_rank.get());
    if (!status) return status;
    LowRankJob low_rank{&b};
    status = runtime::parallel_for(session, runtime::kHvxThreads, count, convert_low_rank, &low_rank);
    if (!status) return status;
    status = gemm_f16(session, b.low_rank_f16[0].get(), kLowRank, count, kLowRank, kHidden,
                      layer.part<uint8_t>(kda_part::kDecayWeights), b.decay.get());
    if (!status) return status;
    status = gemm_f16(session, b.low_rank_f16[1].get(), kLowRank, count, kLowRank, kHidden,
                      layer.part<uint8_t>(kda_part::kOutputGateWeights), b.gate.get());
    if (!status) return status;

    PrepareJob prepare{&b, layer.part<float>(kda_part::kConvolutions), layer.part<float>(kda_part::kDecayRates),
                       layer.part<float>(kda_part::kDecayBias)};
    status = runtime::parallel_for(session, runtime::kHvxThreads, count, prepare_token, &prepare);
    if (!status) return status;

    kernels::gated_delta_rule::Arguments recurrence;
    recurrence.tokens = count;
    recurrence.heads = kHeads;
    recurrence.key_dimensions = kHeadDimensions;
    recurrence.value_dimensions = kHeadDimensions;
    recurrence.token_stride = kHidden;
    recurrence.key_head_stride = kHeadDimensions;
    recurrence.value_head_stride = kHeadDimensions;
    recurrence.q = b.q.get();
    recurrence.k = b.k.get();
    recurrence.v = b.v.get();
    recurrence.decay = b.decay.get();
    recurrence.beta = b.beta.get();
    recurrence.state = state;
    recurrence.o = b.o.get();
    status = kernels::gated_delta_rule::run(session, recurrence);
    if (!status) return status;

    OutputJob output_job{&b, layer.part<float>(kda_part::kOutputNormGamma)};
    status = runtime::parallel_for(session, runtime::kHvxThreads, count, output_token, &output_job);
    if (!status) return status;

    gemm::Input input;
    input.form = gemm::InputForm::kRowsF16Scaled;
    input.rows_f16 = b.output.get();
    input.column_scale = layer.part<float>(kda_part::kOutputInverseScale);
    input.row_stride = kHidden;
    gemm::Output output;
    output.form = gemm::OutputForm::kRowsF32Accumulate;
    output.rows_f32 = w->x.get() + static_cast<size_t>(first) * kHidden;
    status = gemm::run(session, {.M = count,
                                 .K = kHidden,
                                 .N = kHidden,
                                 .weights = layer.gemm(kda_part::kOutputWeights, kda_part::kOutputScales),
                                 .input = input,
                                 .output = output});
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

    const runtime::Status mlp =
        run_mlp(session, w,
                {layer.part<float>(kda_part::kNorm2Gamma), layer.part<float>(kda_part::kNorm2Beta),
                 layer.gemm(kda_part::kFc1Weights, kda_part::kFc1Scales), layer.part<float>(kda_part::kFc1Bias),
                 layer.gemm(kda_part::kFc2Weights, kda_part::kFc2Scales), layer.part<float>(kda_part::kFc2Bias),
                 layer.part<float>(kda_part::kFc2InverseScale)},
                nullptr);
    if (!mlp) return mlp;
    timer.lap(frames_stat::kKdaMicroseconds);
    return {};
}

}  // namespace benzene::models::horizonstream
