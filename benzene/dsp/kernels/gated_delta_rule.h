#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/vector.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// The gated delta rule (Kimi Delta Attention's recurrence) on HVX in f32. Per head its state S [64 keys][64 values],
// per token t: S <- Diag(decay_t) S (a factor per key dimension), then S <- S + beta_t k_t (v_t - S^T k_t)^T, and
// o_t = S^T q_t. A unit per head, its tokens in order; the state of row d is S[d] as two vectors of values.
namespace benzene::kernels::gated_delta_rule {

using hvx::Vector;

constexpr int kDimensions = 64;

struct Arguments {
    int tokens;
    int stride;  // floats from one token's q / k / v / decay / o row (every head's) to the next
    const float * q;
    const float * k;
    const float * v;
    const float * decay;
    const float * beta;  // [tokens][heads]
    int heads;
    float * state;  // [heads][kDimensions][kDimensions]
    float * o;
};

struct State : schedule::Scratch<Vector<float>, 2 * kDimensions> {};

struct Recurrence {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Arguments & a, schedule::Unit unit, schedule::Local<State> scratch) {
        Vector<float> * s = scratch.data;
        Vector<float> * state = hvx::vectors(a.state + static_cast<size_t>(unit.index) * kDimensions * kDimensions);
        for (int i = 0; i < 2 * kDimensions; i++) s[i] = state[i];

        for (int t = 0; t < a.tokens; t++) {
            const size_t row = static_cast<size_t>(t) * a.stride + static_cast<size_t>(unit.index) * kDimensions;
            const float * q = a.q + row;
            const float * k = a.k + row;
            const float * decay = a.decay + row;
            // decayed state and S^T k
            Vector<float> projected[2] = {Vector<float>::zero(), Vector<float>::zero()};
            for (int d = 0; d < kDimensions; d++) {
                const Vector<float> factor = Vector<float>::splat(decay[d]);
                const Vector<float> key = Vector<float>::splat(k[d]);
#pragma clang loop unroll(full)
                for (int h = 0; h < 2; h++) {
                    s[2 * d + h] = s[2 * d + h] * factor;
                    projected[h] = projected[h] + s[2 * d + h] * key;
                }
            }
            const Vector<float> beta = Vector<float>::splat(a.beta[static_cast<size_t>(t) * a.heads + unit.index]);
            const Vector<float> delta[2] = {(hvx::load(a.v + row) - projected[0]) * beta,
                                            (hvx::load(a.v + row + 32) - projected[1]) * beta};
            // the update and S^T q
            Vector<float> out[2] = {Vector<float>::zero(), Vector<float>::zero()};
            for (int d = 0; d < kDimensions; d++) {
                const Vector<float> key = Vector<float>::splat(k[d]);
                const Vector<float> query = Vector<float>::splat(q[d]);
#pragma clang loop unroll(full)
                for (int h = 0; h < 2; h++) {
                    s[2 * d + h] = s[2 * d + h] + key * delta[h];
                    out[h] = out[h] + s[2 * d + h] * query;
                }
            }
            hvx::store(a.o + row, out[0]);
            hvx::store(a.o + row + 32, out[1]);
        }

        for (int i = 0; i < 2 * kDimensions; i++) state[i] = s[i];
    }
};

using Schedule = schedule::Pipeline<Arguments, schedule::Chain<schedule::Stage<Recurrence, schedule::OnWorkers<0>>>>;

// Every head's recurrence over the tokens, its state advanced in place.
inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    return Schedule::run(session, a, a.heads);
}

}  // namespace benzene::kernels::gated_delta_rule
