#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::gated_delta_rule {

using vector::Vector;

constexpr int kDimensions = 64;

template <class L, class A>
concept Layout = requires(const A & a) {
    { L::tokens(a) } -> std::convertible_to<int>;
    { L::stride(a) } -> std::convertible_to<int>;
    { L::q(a) } -> std::convertible_to<const float *>;
    { L::k(a) } -> std::convertible_to<const float *>;
    { L::v(a) } -> std::convertible_to<const float *>;
    { L::decay(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::heads(a) } -> std::convertible_to<int>;
    { L::state(a) } -> std::convertible_to<float *>;
    { L::o(a) } -> std::convertible_to<float *>;
};

template <class A, Layout<A> L>
struct Recurrence {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    struct State : schedule::Scratch<Vector<float>, 2 * kDimensions> {};

    static void run(const A & a, schedule::Unit unit, schedule::Local<State> scratch) {
        Vector<float> * s = scratch.data;
        Vector<float> * state =
            vector::vectors(L::state(a) + static_cast<size_t>(unit.index) * kDimensions * kDimensions);
        for (int i = 0; i < 2 * kDimensions; i++) s[i] = state[i];

        for (int t = 0; t < L::tokens(a); t++) {
            const size_t row = static_cast<size_t>(t) * L::stride(a) + static_cast<size_t>(unit.index) * kDimensions;
            const float * q = L::q(a) + row;
            const float * k = L::k(a) + row;
            const float * decay = L::decay(a) + row;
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
            const Vector<float> beta =
                Vector<float>::splat(L::beta(a)[static_cast<size_t>(t) * L::heads(a) + unit.index]);
            const Vector<float> delta[2] = {(vector::load(L::v(a) + row) - projected[0]) * beta,
                                            (vector::load(L::v(a) + row + 32) - projected[1]) * beta};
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
            vector::store(L::o(a) + row, out[0]);
            vector::store(L::o(a) + row + 32, out[1]);
        }

        for (int i = 0; i < 2 * kDimensions; i++) state[i] = s[i];
    }
};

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

struct ArgumentsLayout {
    static int tokens(const Arguments & a) { return a.tokens; }
    static int stride(const Arguments & a) { return a.stride; }
    static const float * q(const Arguments & a) { return a.q; }
    static const float * k(const Arguments & a) { return a.k; }
    static const float * v(const Arguments & a) { return a.v; }
    static const float * decay(const Arguments & a) { return a.decay; }
    static const float * beta(const Arguments & a) { return a.beta; }
    static int heads(const Arguments & a) { return a.heads; }
    static float * state(const Arguments & a) { return a.state; }
    static float * o(const Arguments & a) { return a.o; }
};

struct HeadUnits {
    static int units(const Arguments & a) { return a.heads; }
};

using Schedule = schedule::Pipeline<
    Arguments, schedule::Chain<schedule::Stage<Recurrence<Arguments, ArgumentsLayout>, schedule::OnWorkers<0>>>,
    HeadUnits>;

}
