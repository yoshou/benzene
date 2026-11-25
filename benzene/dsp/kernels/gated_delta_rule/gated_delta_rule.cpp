#include "dsp/kernels/gated_delta_rule/gated_delta_rule.h"

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/runtime/thread_pool.h"

namespace benzene::kernels::gated_delta_rule {
namespace {

using hvx::Vector;

constexpr int kPrefetchTokens = 32;

struct Job {
    const Arguments * arguments;
    float * states;  // VTCM: per thread a state [K][V]
    size_t state_floats;
};

// One head over all tokens with V = 32 kVectors, its state S (K rows of kVectors vectors) in VTCM.
template <int kVectors>
void run_head(const Job & job, int head, Vector<float> * __restrict state) {
    const Arguments & a = *job.arguments;
    const int K = a.key_dimensions;
    const size_t state_vectors = static_cast<size_t>(K) * kVectors;
    const auto * initial = hvx::vectors(a.state + static_cast<size_t>(head) * K * a.value_dimensions);
    for (size_t i = 0; i < state_vectors; i++) state[i] = initial[i];

    const int decay_step = a.decay_per_head ? 0 : 1;
    for (int t = 0; t < a.tokens; t++) {
        const size_t key_offset =
            static_cast<size_t>(t) * a.token_stride + static_cast<size_t>(head) * a.key_head_stride;
        const size_t value_offset =
            static_cast<size_t>(t) * a.token_stride + static_cast<size_t>(head) * a.value_head_stride;
        if (t % kPrefetchTokens == 0 && t + kPrefetchTokens < a.tokens) {
            const auto bytes = static_cast<uint32_t>(a.token_stride * 4);
            const size_t ahead = static_cast<size_t>(kPrefetchTokens) * a.token_stride;
            hvx::prefetch_to_l2(a.q + key_offset + ahead, K * 4, bytes, kPrefetchTokens);
            hvx::prefetch_to_l2(a.k + key_offset + ahead, K * 4, bytes, kPrefetchTokens);
            hvx::prefetch_to_l2(a.v + value_offset + ahead, kVectors * 128, bytes, kPrefetchTokens);
        }
        const float * __restrict q = a.q + key_offset;
        const float * __restrict k = a.k + key_offset;
        const float * __restrict decay =
            a.decay_per_head ? a.decay + static_cast<size_t>(t) * a.heads + head : a.decay + key_offset;
        const auto * v = hvx::vectors(a.v + value_offset);
        const float beta = a.beta[static_cast<size_t>(t) * a.heads + head];

        // S^T (Diag(decay) k): the decayed state's response to the key
        Vector<float> response[kVectors];
#pragma clang loop unroll(full)
        for (int j = 0; j < kVectors; j++) response[j] = Vector<float>::zero();
        for (int d = 0; d < K; d++) {
            const Vector<float> weight = Vector<float>::splat(k[d] * decay[d * decay_step]);
            const Vector<float> * row = state + static_cast<size_t>(d) * kVectors;
#pragma clang loop unroll(full)
            for (int j = 0; j < kVectors; j++) response[j] = response[j] + weight * row[j];
        }
        Vector<float> update[kVectors];
#pragma clang loop unroll(full)
        for (int j = 0; j < kVectors; j++) update[j] = (v[j] - response[j]) * beta;

        // S <- Diag(decay) S + k update^T, then o = S^T q
        Vector<float> out[kVectors];
#pragma clang loop unroll(full)
        for (int j = 0; j < kVectors; j++) out[j] = Vector<float>::zero();
        for (int d = 0; d < K; d++) {
            const Vector<float> row_decay = Vector<float>::splat(decay[d * decay_step]);
            const Vector<float> key = Vector<float>::splat(k[d]);
            const Vector<float> query = Vector<float>::splat(q[d]);
            Vector<float> * row = state + static_cast<size_t>(d) * kVectors;
#pragma clang loop unroll(full)
            for (int j = 0; j < kVectors; j++) {
                const Vector<float> s = row[j] * row_decay + key * update[j];
                row[j] = s;
                out[j] = out[j] + query * s;
            }
        }
        auto * o = hvx::vectors(a.o + value_offset);
#pragma clang loop unroll(full)
        for (int j = 0; j < kVectors; j++) o[j] = out[j];
    }

    auto * final_state = hvx::vectors(a.state + static_cast<size_t>(head) * K * a.value_dimensions);
    for (size_t i = 0; i < state_vectors; i++) final_state[i] = state[i];
}

void run_item(void * context, int head, int thread) {
    const auto * job = static_cast<const Job *>(context);
    auto * state = hvx::vectors(job->states + static_cast<size_t>(thread) * job->state_floats);
    switch (job->arguments->value_dimensions / 32) {
        case 1:
            run_head<1>(*job, head, state);
            break;
        case 2:
            run_head<2>(*job, head, state);
            break;
        case 3:
            run_head<3>(*job, head, state);
            break;
        default:
            run_head<4>(*job, head, state);
            break;
    }
}

}  // namespace

runtime::Status run(runtime::Session & session, const Arguments & a) {
    if (a.tokens < 0 || a.heads < 1 || a.key_dimensions < 32 || a.key_dimensions > kMaximumKeyDimensions ||
        a.key_dimensions % 32 != 0 || a.value_dimensions < 32 || a.value_dimensions > kMaximumValueDimensions ||
        a.value_dimensions % 32 != 0 || a.value_head_stride % 32 != 0 || a.token_stride % 32 != 0 || a.q == nullptr ||
        a.k == nullptr || a.v == nullptr || a.decay == nullptr || a.beta == nullptr || a.state == nullptr ||
        a.o == nullptr || reinterpret_cast<uintptr_t>(a.v) % 128 != 0 || reinterpret_cast<uintptr_t>(a.o) % 128 != 0 ||
        reinterpret_cast<uintptr_t>(a.state) % 128 != 0) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const size_t state_floats = static_cast<size_t>(a.key_dimensions) * a.value_dimensions;
    if (runtime::kHvxThreads * state_floats * sizeof(float) > session.vtcm_bytes()) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    Job job{&a, reinterpret_cast<float *>(session.vtcm()), state_floats};
    return runtime::parallel_for(session, runtime::kHvxThreads, a.heads, run_item, &job);
}

}  // namespace benzene::kernels::gated_delta_rule
