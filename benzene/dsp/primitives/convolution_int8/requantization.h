#pragma once

#include "dsp/primitives/convolution_int8/layout.h"
#include "dsp/vector/quantization.h"

namespace benzene::primitives::convolution_int8 {

template <Shaped L>
struct LinearCodes {
    struct Constants {
        Vector<float> m;
        Vector<float> b;
    };
    template <class A>
        requires Layout<L, A>
    static void prepare(const A & a, int cb, Constants & c) {
        const float * line = stream_constants<L>(L::stream(a), cb);
        c.m = column_order(line);
        c.b = column_order(line + 128);
    }
    [[gnu::always_inline]] static void codes(const Constants & c, Vector<float> (&rows)[4]) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) rows[r] = rows[r] * c.m + c.b;
    }
    static bool increasing(const Constants & c) {
        alignas(128) float m[32];
        vector::store(m, c.m);
        for (int i = 0; i < 32; i++) {
            if (!(m[i] > 0.0f)) return false;
        }
        return true;
    }
    [[gnu::always_inline]] static Vector<float> column_order(const float * line) {
        const Vector<float> * v = vector::vectors(line);
        return deinterleave(deinterleave(v[3], v[2]).low(), deinterleave(v[1], v[0]).low()).low();
    }
};

template <Shaped L>
struct OverriddenCodes : LinearCodes<L> {
    template <class A>
        requires OverriddenLayout<L, A>
    static void prepare(const A & a, int cb, typename LinearCodes<L>::Constants & c) {
        c.m = vector::load(L::multipliers(a) + 32 * cb);
        c.b = vector::load(L::biases(a) + 32 * cb);
    }
};

template <Shaped L>
struct SeluCodes {
    using Constants = vector::SeluConstants;
    template <class A>
        requires SeluLayout<L, A>
    static void prepare(const A & a, int cb, Constants & c) {
        const float * selu = L::selu(a) + 32 * cb;
        const auto row = [&](int k) { return vector::load(selu + static_cast<size_t>(k) * L::kColumns); };
        c.positive_scale = row(0);
        c.positive_offset = row(1);
        c.exponent_scale = row(2);
        c.exponent_offset = row(3);
        c.negative_offset = row(4);
        for (int k = 0; k < 5; k++) c.exponential[k] = row(5 + k);
    }
    [[gnu::always_inline]] static void codes(const Constants & c, Vector<float> (&rows)[4]) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) rows[r] = vector::selu_requantize(rows[r], c);
    }
    static bool increasing(const Constants &) { return false; }
};

}
