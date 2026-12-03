#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::gated_delta_rule {

using vector::Vector;

constexpr int kDimensions = 64;

struct Arguments {
    int tokens;
    int stride;
    const float * q;
    const float * k;
    const float * v;
    const float * decay;
    const float * beta;
    int heads;
    float * state;
    float * o;
};

struct Recurrence {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    struct State : schedule::Scratch<Vector<float>, 2 * kDimensions> {};

    static void run(const Arguments & a, schedule::Unit unit, schedule::Local<State> scratch) {
        Vector<float> * s = scratch.data;
        Vector<float> * state = vector::vectors(a.state + static_cast<size_t>(unit.index) * kDimensions * kDimensions);
        for (int i = 0; i < 2 * kDimensions; i++) s[i] = state[i];

        for (int t = 0; t < a.tokens; t++) {
            const size_t row = static_cast<size_t>(t) * a.stride + static_cast<size_t>(unit.index) * kDimensions;
            const float * q = a.q + row;
            const float * k = a.k + row;
            const float * decay = a.decay + row;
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
            const Vector<float> delta[2] = {(vector::load(a.v + row) - projected[0]) * beta,
                                            (vector::load(a.v + row + 32) - projected[1]) * beta};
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
            vector::store(a.o + row, out[0]);
            vector::store(a.o + row + 32, out[1]);
        }

        for (int i = 0; i < 2 * kDimensions; i++) state[i] = s[i];
    }
};

}
