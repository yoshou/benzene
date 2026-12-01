#pragma once

#include "dsp/hvx/vector.h"
#include "dsp/vector_math/functions.h"

// LayerNorm of rows held as f32 vectors: y = (x - mean) / sqrt(variance + epsilon) * gamma + beta, the mean and the
// variance over the row in f32, two passes. RMSNorm below.
namespace benzene::vector_math {

using hvx::Vector;
using hvx::VectorPair;

template <int kRows, int kVectors>
[[gnu::always_inline]] inline void layer_norm(Vector<float> (&x)[kRows][kVectors], const Vector<float> * gamma,
                                              const Vector<float> * beta, float epsilon) {
    constexpr float kInverseCount = 1.0f / static_cast<float>(32 * kVectors);
    Vector<float> statistic[kRows];
#pragma clang loop unroll(full)
    for (int r = 0; r < kRows; r++) {
        Vector<float> sum = x[r][0];
#pragma clang loop unroll(full)
        for (int i = 1; i < kVectors; i++) sum = sum + x[r][i];
        statistic[r] = sum;
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < kRows; r++) {
        const Vector<float> mean = vector_math::sum_to_all_lanes(statistic[r]) * kInverseCount;
        Vector<float> squares = Vector<float>::zero();
#pragma clang loop unroll(full)
        for (int i = 0; i < kVectors; i++) {
            x[r][i] = x[r][i] - mean;
            squares = squares + x[r][i] * x[r][i];
        }
        statistic[r] = squares;
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < kRows; r++) {
        const Vector<float> scale = vector_math::precise_reciprocal_square_root(
            vector_math::sum_to_all_lanes(statistic[r]) * kInverseCount + epsilon);
#pragma clang loop unroll(full)
        for (int i = 0; i < kVectors; i++) x[r][i] = x[r][i] * scale * gamma[i] + beta[i];
    }
}

// The same for 32 rows of kCount values held lane-wise (value c of row q in lane q of x[c]), in place.
template <int kCount>
[[gnu::always_inline]] inline void layer_norm_lanes(Vector<float> (&x)[kCount], const float * gamma, const float * beta,
                                                    float epsilon) {
    constexpr float kInverseCount = 1.0f / static_cast<float>(kCount);
    Vector<float> sum = x[0];
#pragma clang loop unroll(full)
    for (int c = 1; c < kCount; c++) sum = sum + x[c];
    const Vector<float> mean = sum * kInverseCount;
    Vector<float> squares = Vector<float>::zero();
#pragma clang loop unroll(full)
    for (int c = 0; c < kCount; c++) {
        x[c] = x[c] - mean;
        squares = squares + x[c] * x[c];
    }
    const Vector<float> scale = vector_math::precise_reciprocal_square_root(squares * kInverseCount + epsilon);
#pragma clang loop unroll(full)
    for (int c = 0; c < kCount; c++) x[c] = x[c] * scale * gamma[c] + beta[c];
}

// The same for one row of `vectors` f32 vectors in memory into `out` (which may be `x`); gamma / beta nullptr: none.
[[gnu::always_inline]] inline void layer_norm_row(const Vector<float> * x, Vector<float> * out,
                                                  const Vector<float> * gamma, const Vector<float> * beta,
                                                  float epsilon, int vectors) {
    const float inverse_count = 1.0f / static_cast<float>(32 * vectors);
    Vector<float> sum = x[0];
    for (int i = 1; i < vectors; i++) sum = sum + x[i];
    const Vector<float> mean = vector_math::sum_to_all_lanes(sum) * inverse_count;
    Vector<float> squares = Vector<float>::zero();
    for (int i = 0; i < vectors; i++) {
        const Vector<float> centered = x[i] - mean;
        squares = squares + centered * centered;
    }
    const Vector<float> scale =
        vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(squares) * inverse_count + epsilon);
    for (int i = 0; i < vectors; i++) {
        const Vector<float> y = (x[i] - mean) * scale;
        out[i] = gamma != nullptr ? y * gamma[i] + beta[i] : y;
    }
}

template <int kVectors>
inline void layer_norm_row(const Vector<float> * x, Vector<float> * out, const Vector<float> * gamma,
                           const Vector<float> * beta, float epsilon) {
    layer_norm_row(x, out, gamma, beta, epsilon, kVectors);
}

// The same for a row of fp16 values (kVectors f32 vectors: 2 kVectors halfword lanes each in memory, converted again in
// each pass), into fp16.
template <int kVectors>
inline void layer_norm_f16_row(const Vector<_Float16> * x, Vector<_Float16> * out, const Vector<float> * gamma,
                               const Vector<float> * beta, float epsilon) {
    static_assert(kVectors % 2 == 0);
    constexpr float kInverseCount = 1.0f / static_cast<float>(32 * kVectors);
    VectorPair<float> values = to_float32(x[0]);
    Vector<float> sum = values.low() + values.high();
    for (int i = 1; i < kVectors / 2; i++) {
        values = to_float32(x[i]);
        sum = sum + values.low();
        sum = sum + values.high();
    }
    const Vector<float> mean = vector_math::sum_to_all_lanes(sum) * kInverseCount;
    Vector<float> squares = Vector<float>::zero();
    for (int i = 0; i < kVectors / 2; i++) {
        values = to_float32(x[i]);
        const Vector<float> low = values.low() - mean;
        const Vector<float> high = values.high() - mean;
        squares = squares + low * low;
        squares = squares + high * high;
    }
    const Vector<float> scale =
        vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(squares) * kInverseCount + epsilon);
    for (int i = 0; i < kVectors / 2; i++) {
        values = to_float32(x[i]);
        out[i] = to_float16((values.low() - mean) * scale * gamma[2 * i] + beta[2 * i],
                            (values.high() - mean) * scale * gamma[2 * i + 1] + beta[2 * i + 1]);
    }
}

// 4 rows of kVectors f32 vectors into fp16: the mean, the variance of the centered values,
// y = (x - mean) * rsqrt(variance + epsilon) * gamma + beta, all in vectors.
template <int kVectors>
[[gnu::always_inline]] inline void layer_norm_quad(const Vector<float> * const (&rows)[4], const Vector<float> * gamma,
                                                   const Vector<float> * beta, float epsilon,
                                                   Vector<_Float16> * const (&out)[4]) {
    static_assert(kVectors % 2 == 0);
    constexpr float kInverseCount = 1.0f / static_cast<float>(32 * kVectors);
    const Vector<float> * __restrict x[4] = {rows[0], rows[1], rows[2], rows[3]};
    Vector<_Float16> * __restrict y[4] = {out[0], out[1], out[2], out[3]};
    const Vector<float> * __restrict g = gamma;
    const Vector<float> * __restrict b = beta;
    Vector<float> mean[4];
    Vector<float> scale[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        mean[r] = Vector<float>::zero();
        scale[r] = Vector<float>::zero();
    }
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) mean[r] = mean[r] + x[r][i];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) mean[r] = vector_math::sum_to_all_lanes(mean[r]) * kInverseCount;
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const Vector<float> centered = x[r][i] - mean[r];
            scale[r] = scale[r] + centered * centered;
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        scale[r] = vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(scale[r]) * kInverseCount +
                                                               epsilon);
    }
    for (int i = 0; i < kVectors / 2; i++) {
        const Vector<float> g0 = g[2 * i];
        const Vector<float> g1 = g[2 * i + 1];
        const Vector<float> b0 = b[2 * i];
        const Vector<float> b1 = b[2 * i + 1];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            y[r][i] = to_float16((x[r][2 * i] - mean[r]) * scale[r] * g0 + b0,
                                 (x[r][2 * i + 1] - mean[r]) * scale[r] * g1 + b1);
        }
    }
}

// RMSNorm: y = x / sqrt(mean(x^2) + epsilon) * gamma, the mean of the squares over the row in f32.

// The scale of one row of `vectors` f32 vectors, in every lane: y = x * scale * gamma.
inline Vector<float> rms_scale(const Vector<float> * x, int vectors, float epsilon) {
    const float inverse_count = 1.0f / static_cast<float>(32 * vectors);
    Vector<float> squares = Vector<float>::zero();
    for (int i = 0; i < vectors; i++) squares = squares + x[i] * x[i];
    return vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(squares) * inverse_count +
                                                       epsilon);
}

template <int kVectors>
inline Vector<float> rms_scale(const Vector<float> * x, float epsilon) {
    return rms_scale(x, kVectors, epsilon);
}

// One row of kVectors f32 vectors into `out` (which may be `x`).
template <int kVectors>
inline void rms_norm_row(const Vector<float> * x, Vector<float> * out, const Vector<float> * gamma, float epsilon) {
    const Vector<float> scale = rms_scale<kVectors>(x, epsilon);
    for (int i = 0; i < kVectors; i++) out[i] = x[i] * scale * gamma[i];
}

// 4 rows of kVectors f32 vectors into fp16.
template <int kVectors>
[[gnu::always_inline]] inline void rms_norm_quad(const Vector<float> * const (&rows)[4], const Vector<float> * gamma,
                                                 float epsilon, Vector<_Float16> * const (&out)[4]) {
    static_assert(kVectors % 2 == 0);
    constexpr float kInverseCount = 1.0f / static_cast<float>(32 * kVectors);
    const Vector<float> * __restrict x[4] = {rows[0], rows[1], rows[2], rows[3]};
    Vector<_Float16> * __restrict y[4] = {out[0], out[1], out[2], out[3]};
    const Vector<float> * __restrict g = gamma;
    Vector<float> scale[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) scale[r] = Vector<float>::zero();
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) scale[r] = scale[r] + x[r][i] * x[r][i];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        scale[r] = vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(scale[r]) * kInverseCount +
                                                               epsilon);
    }
    for (int i = 0; i < kVectors / 2; i++) {
        const Vector<float> g0 = g[2 * i];
        const Vector<float> g1 = g[2 * i + 1];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) y[r][i] = to_float16(x[r][2 * i] * scale[r] * g0, x[r][2 * i + 1] * scale[r] * g1);
    }
}

}  // namespace benzene::vector_math
