#pragma once

#include <cstdint>

#include "dsp/vector/vector.h"

namespace benzene::vector {

namespace math_constants {

inline constexpr float kLog2E = 1.4426950408889634f;
inline constexpr float kInvSqrt2 = 0.70710678118654752f;
inline constexpr float kExp2Softmax[4] = {0.039662234485149384f, 0.23124286532402039f, 0.6916316747665405f,
                                          1.000005841255188f};
inline constexpr float kGeluTanhCubic = 0.1029432396f;
inline constexpr float kGeluTanhLinear = 2.302208198f;
inline constexpr float kGeluTanh[6] = {-0.10448431223630905f, 0.4179374575614929f,  -0.7705726027488708f,
                                       0.9534206390380859f,   -0.9962756633758545f, 0.9999489784240723f};
inline constexpr float kGeluErfScale = 0.3275911f;
inline constexpr float kGeluErf[5] = {1.061405429f, -1.453152027f, 1.421413741f, -0.284496736f, 0.254829592f};

}

BENZENE_VECTOR_FUNCTION Vector<float> add_to_exponent(Vector<float> x, Vector<int32_t> n) {
    return reinterpret<float>(reinterpret<int32_t>(x) + (n << 23));
}

BENZENE_VECTOR_FUNCTION auto sign_bit_set(Vector<float> x) {
    return Vector<int32_t>::zero() > reinterpret<int32_t>(x);
}
BENZENE_VECTOR_FUNCTION auto positive(Vector<float> x) {
    return reinterpret<int32_t>(x) > Vector<int32_t>::zero();
}

BENZENE_VECTOR_FUNCTION Vector<float> minus_absolute(Vector<float> x) {
    return reinterpret<float>(reinterpret<uint32_t>(x) | 0x80000000u);
}

BENZENE_VECTOR_FUNCTION Vector<float> exp2_softmax(Vector<float> y) {
    y = max(y, -26.0f);
    const Vector<int32_t> integer_part = truncate_to_int32(y);
    const Vector<float> fraction = y - to_float(integer_part);
    Vector<float> power = fraction * math_constants::kExp2Softmax[0] + math_constants::kExp2Softmax[1];
    power = power * fraction + math_constants::kExp2Softmax[2];
    power = power * fraction + math_constants::kExp2Softmax[3];
    return add_to_exponent(power, integer_part);
}

template <int Count>
BENZENE_VECTOR_FUNCTION void exp2_softmax_batch(Vector<float> * values) {
    Vector<int32_t> integer_part[Count];
    Vector<float> fraction[Count];
    Vector<float> power[Count];

#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) values[k] = max(values[k], -26.0f);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) integer_part[k] = truncate_to_int32(values[k]);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) fraction[k] = values[k] - to_float(integer_part[k]);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) {
        power[k] = fraction[k] * math_constants::kExp2Softmax[0] + math_constants::kExp2Softmax[1];
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) power[k] = power[k] * fraction[k] + math_constants::kExp2Softmax[2];
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) power[k] = power[k] * fraction[k] + math_constants::kExp2Softmax[3];
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) values[k] = add_to_exponent(power[k], integer_part[k]);
}

BENZENE_VECTOR_FUNCTION Vector<float> exp2(Vector<float> y) {
    constexpr float kTaylorCoefficients[8] = {1.0f,      1.0f,       0.5f,       1.0f / 6,
                                              1.0f / 24, 1.0f / 120, 1.0f / 720, 1.0f / 5040};
    y = min(max(y, -100.0f), 100.0f);
    const Vector<int32_t> integer_part = truncate_to_int32(y);
    const Vector<float> fraction = (y - to_float(integer_part)) * 0.69314718055994531f;
    Vector<float> power = Vector<float>::splat(kTaylorCoefficients[7]);
    for (int k = 6; k >= 0; k--) power = power * fraction + kTaylorCoefficients[k];
    return add_to_exponent(power, integer_part);
}

template <int Count>
BENZENE_VECTOR_FUNCTION void exp2_batch(Vector<float> * values) {
    constexpr float kTaylorCoefficients[7] = {1.0f, 1.0f, 0.5f, 1.0f / 6, 1.0f / 24, 1.0f / 120, 1.0f / 720};
    Vector<int32_t> integer_part[Count];
    Vector<float> fraction[Count];
    Vector<float> power[Count];

#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) values[k] = min(max(values[k], -100.0f), 100.0f);

#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) integer_part[k] = truncate_to_int32(values[k]);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) fraction[k] = to_float(integer_part[k]);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) fraction[k] = values[k] - fraction[k];
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) fraction[k] = fraction[k] * 0.69314718055994531f;

#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) power[k] = Vector<float>::splat(1.0f / 5040);
#pragma clang loop unroll(full)
    for (int term = 6; term >= 0; term--) {
#pragma clang loop unroll(full)
        for (int k = 0; k < Count; k++) power[k] = power[k] * fraction[k];
#pragma clang loop unroll(full)
        for (int k = 0; k < Count; k++) power[k] = power[k] + kTaylorCoefficients[term];
    }

#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) values[k] = add_to_exponent(power[k], integer_part[k]);
}

BENZENE_VECTOR_FUNCTION Vector<float> reciprocal(Vector<float> x) {
    Vector<float> estimate = reinterpret<float>(0x7EF311C3 - reinterpret<int32_t>(x));
    for (int step = 0; step < 3; step++) {
        const Vector<float> correction = 2.0f - x * estimate;
        estimate = estimate * correction;
    }
    return estimate;
}

BENZENE_VECTOR_FUNCTION Vector<float> log1p_unit(Vector<float> t) {
    const Vector<float> s = t * reciprocal(t + 2.0f);
    const Vector<float> s2 = s * s;
    Vector<float> series = Vector<float>::splat(1.0f / 15);
    series = series * s2 + 1.0f / 13;
    series = series * s2 + 1.0f / 11;
    series = series * s2 + 1.0f / 9;
    series = series * s2 + 1.0f / 7;
    series = series * s2 + 1.0f / 5;
    series = series * s2 + 1.0f / 3;
    series = series * s2 + 1.0f;
    return (s + s) * series;
}

BENZENE_VECTOR_FUNCTION Vector<float> exponential(Vector<float> x) {
    return exp2(x * math_constants::kLog2E);
}

BENZENE_VECTOR_FUNCTION Vector<float> sigmoid(Vector<float> x) {
    const Vector<float> t = exponential(minus_absolute(x));
    const Vector<float> r = reciprocal(t + 1.0f);
    return select(sign_bit_set(x), t * r, r);
}

template <int Count, int kNrSteps = 3>
BENZENE_VECTOR_FUNCTION void reciprocal_batch(const Vector<float> * x, Vector<float> * result) {
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) result[k] = reinterpret<float>(0x7EF311C3 - reinterpret<int32_t>(x[k]));
#pragma clang loop unroll(full)
    for (int step = 0; step < kNrSteps; step++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < Count; k++) result[k] = result[k] * (2.0f - x[k] * result[k]);
    }
}

template <int Count, int kNrSteps = 3>
BENZENE_VECTOR_FUNCTION void silu_batch(Vector<float> * x) {
    Vector<float> t[Count];
    Vector<float> denom[Count];
    Vector<float> r[Count];
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) t[k] = minus_absolute(x[k]) * math_constants::kLog2E;
    exp2_softmax_batch<Count>(t);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) denom[k] = t[k] + 1.0f;
    reciprocal_batch<Count, kNrSteps>(denom, r);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) x[k] = x[k] * select(sign_bit_set(x[k]), t[k] * r[k], r[k]);
}

BENZENE_VECTOR_FUNCTION Vector<float> gelu_tanh(Vector<float> x) {
    const Vector<float> z_log2e = x * (x * x * math_constants::kGeluTanhCubic + math_constants::kGeluTanhLinear);
    const Vector<float> t = exp2_softmax(minus_absolute(z_log2e));
    Vector<float> r = t * math_constants::kGeluTanh[0] + math_constants::kGeluTanh[1];
    r = r * t + math_constants::kGeluTanh[2];
    r = r * t + math_constants::kGeluTanh[3];
    r = r * t + math_constants::kGeluTanh[4];
    r = r * t + math_constants::kGeluTanh[5];
    return x * select(sign_bit_set(z_log2e), r * t, r);
}

BENZENE_VECTOR_FUNCTION Vector<float> gelu_erf(Vector<float> x) {
    const Vector<float> z = absolute(x) * math_constants::kInvSqrt2;
    const Vector<float> t = reciprocal(z * math_constants::kGeluErfScale + 1.0f);
    Vector<float> p = t * math_constants::kGeluErf[0] + math_constants::kGeluErf[1];
    p = p * t + math_constants::kGeluErf[2];
    p = p * t + math_constants::kGeluErf[3];
    p = p * t + math_constants::kGeluErf[4];
    p = p * t;

    const Vector<float> gaussian = exp2_softmax(-(z * z * math_constants::kLog2E));
    const Vector<float> half_q = p * gaussian * 0.5f;
    const Vector<float> one_minus_half_q = 1.0f + -half_q;
    return x * select(sign_bit_set(x), half_q, one_minus_half_q);
}

template <int Count>
BENZENE_VECTOR_FUNCTION void gelu_erf_batch(Vector<float> * x) {
    Vector<float> z[Count];
    Vector<float> t[Count];
    Vector<float> p[Count];
    Vector<float> gaussian[Count];
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) z[k] = absolute(x[k]) * math_constants::kInvSqrt2;
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) p[k] = z[k] * math_constants::kGeluErfScale + 1.0f;
    reciprocal_batch<Count>(p, t);
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) p[k] = t[k] * math_constants::kGeluErf[0] + math_constants::kGeluErf[1];
#pragma clang loop unroll(full)
    for (int c = 2; c < 5; c++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < Count; k++) p[k] = p[k] * t[k] + math_constants::kGeluErf[c];
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) p[k] = p[k] * t[k];
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) gaussian[k] = exp2_softmax(-(z[k] * z[k] * math_constants::kLog2E));
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) {
        const Vector<float> half_q = p[k] * gaussian[k] * 0.5f;
        const Vector<float> one_minus_half_q = 1.0f + -half_q;
        x[k] = x[k] * select(sign_bit_set(x[k]), half_q, one_minus_half_q);
    }
}

BENZENE_VECTOR_FUNCTION Vector<float> precise_reciprocal_square_root(Vector<float> x) {
    Vector<float> y = reinterpret<float>(Vector<uint32_t>::splat(0x5f3759dfu) - (reinterpret<uint32_t>(x) >> 1));
    const Vector<float> half_x = x * 0.5f;
    for (int step = 0; step < 3; step++) y = y * (1.5f - half_x * (y * y));
    return y;
}

BENZENE_VECTOR_FUNCTION Vector<float> l2_normalization_scale(Vector<float> squares) {
    return min(precise_reciprocal_square_root(squares), Vector<float>::splat(1e12f));
}

template <int Count>
BENZENE_VECTOR_FUNCTION void precise_reciprocal_square_root_batch(Vector<float> * values) {
    Vector<float> half_x[Count];
#pragma clang loop unroll(full)
    for (int k = 0; k < Count; k++) {
        const Vector<float> x = values[k];
        values[k] = reinterpret<float>(Vector<uint32_t>::splat(0x5f3759dfu) - (reinterpret<uint32_t>(x) >> 1));
        half_x[k] = x * 0.5f;
    }

#pragma clang loop unroll(full)
    for (int step = 0; step < 3; step++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < Count; k++) values[k] = values[k] * (1.5f - half_x[k] * (values[k] * values[k]));
    }
}

}
