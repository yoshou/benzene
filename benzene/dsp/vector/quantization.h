#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::vector {

struct Int8Scale {
    float scale;
    uint16_t inverse_bits;
    uint16_t padding;
};

constexpr int kInt8ScaleEntries = 32768;

extern const std::array<Int8Scale, kInt8ScaleEntries> kInt8Scales;

constexpr int kActivationTileBytes = 2048;

static inline Vector<uint8_t> int8_activation_line(Vector<float> row0, Vector<float> row1, Vector<float> row2,
                                                   Vector<float> row3) {
    const Vector<int8_t> codes =
        round_to_int8_interleaved(to_float16_interleaved(row0, row1), to_float16_interleaved(row2, row3));
    return reinterpret<uint8_t>(codes) ^ 0x80;
}

static inline Vector<float> scaled_f32_row(const Vector<float> * const rows[4], const Vector<float> inverse[4], int row,
                                           int k_tile) {
    return rows[row] != nullptr ? rows[row][k_tile] * inverse[row] : Vector<float>::zero();
}

static inline void quantize_four_rows_f32(const Vector<float> * const rows[4], int K, uint8_t * destination,
                                          float * scales) {
    Vector<float> inverse[4];
    for (int row = 0; row < 4; row++) {
        float amax = 0.0f;
        if (rows[row] != nullptr) {
            Vector<int32_t> maximum = Vector<int32_t>::zero();
            for (int k = 0; k < K / 32; k++) maximum = max(maximum, reinterpret<int32_t>(absolute(rows[row][k])));
            amax = horizontal_max_nonnegative(reinterpret<float>(maximum));
        }
        scales[row] = amax / 127.0f;
        inverse[row] = Vector<float>::splat(scales[row] > 0.0f ? 1.0f / scales[row] : 0.0f);
    }

    for (int k_tile = 0; k_tile < K / 32; k_tile++) {
        vector_at<uint8_t>(destination + static_cast<size_t>(k_tile) * kActivationTileBytes) =
            int8_activation_line(scaled_f32_row(rows, inverse, 0, k_tile), scaled_f32_row(rows, inverse, 1, k_tile),
                                 scaled_f32_row(rows, inverse, 2, k_tile), scaled_f32_row(rows, inverse, 3, k_tile));
    }
}

static inline Vector<_Float16> scaled_f16_row(const Vector<_Float16> * const rows[4], const Vector<_Float16> inverse[4],
                                              int row, int step) {
    return rows[row] != nullptr ? rows[row][step] * inverse[row] : Vector<_Float16>::zero();
}

static inline void store_int8_line_pair(Vector<_Float16> z0, Vector<_Float16> z1, Vector<_Float16> z2,
                                        Vector<_Float16> z3, Vector<uint8_t> offset_128, uint8_t * destination,
                                        int step) {
    const Vector<uint8_t> rows_0_and_2 = reinterpret<uint8_t>(round_to_int8_interleaved(z0, z2));
    const Vector<uint8_t> rows_1_and_3 = reinterpret<uint8_t>(round_to_int8_interleaved(z1, z3));
    const VectorPair<uint8_t> lines = interleave_chunks<4>(interleave_odd_lanes(rows_1_and_3, rows_0_and_2),
                                                           interleave_even_lanes(rows_1_and_3, rows_0_and_2));
    vector_at<uint8_t>(destination + static_cast<size_t>(2 * step) * kActivationTileBytes) = lines.low() ^ offset_128;
    vector_at<uint8_t>(destination + static_cast<size_t>(2 * step + 1) * kActivationTileBytes) =
        lines.high() ^ offset_128;
}

[[gnu::always_inline]] static inline void quantize_four_rows_f16(const Vector<_Float16> * const rows[4],
                                                                 const uint16_t inverse_bits[4], int K,
                                                                 uint8_t * destination) {
    const Vector<uint8_t> offset_128 = Vector<uint8_t>::splat(0x80);
    Vector<_Float16> inverse[4];
    for (int row = 0; row < 4; row++) inverse[row] = Vector<_Float16>::splat_bits(inverse_bits[row]);
    const int steps = K / 64;

    if (rows[0] == nullptr || rows[1] == nullptr || rows[2] == nullptr || rows[3] == nullptr) {
        for (int step = 0; step < steps; step++) {
            store_int8_line_pair(scaled_f16_row(rows, inverse, 0, step), scaled_f16_row(rows, inverse, 1, step),
                                 scaled_f16_row(rows, inverse, 2, step), scaled_f16_row(rows, inverse, 3, step),
                                 offset_128, destination, step);
        }
        return;
    }

    for (int pair = 0; pair < steps / 2; pair++) {
        const int step = 2 * pair;
        const Vector<_Float16> a0 = rows[0][step] * inverse[0];
        const Vector<_Float16> a1 = rows[1][step] * inverse[1];
        const Vector<_Float16> a2 = rows[2][step] * inverse[2];
        const Vector<_Float16> a3 = rows[3][step] * inverse[3];
        const Vector<_Float16> b0 = rows[0][step + 1] * inverse[0];
        const Vector<_Float16> b1 = rows[1][step + 1] * inverse[1];
        const Vector<_Float16> b2 = rows[2][step + 1] * inverse[2];
        const Vector<_Float16> b3 = rows[3][step + 1] * inverse[3];

        store_int8_line_pair(a0, a1, a2, a3, offset_128, destination, step);
        store_int8_line_pair(b0, b1, b2, b3, offset_128, destination, step + 1);
    }

    if (steps % 2 != 0) {
        const int step = steps - 1;
        store_int8_line_pair(rows[0][step] * inverse[0], rows[1][step] * inverse[1], rows[2][step] * inverse[2],
                             rows[3][step] * inverse[3], offset_128, destination, step);
    }
}

struct SeluConstants {
    Vector<float> positive_scale;
    Vector<float> positive_offset;
    Vector<float> exponent_scale;
    Vector<float> exponent_offset;
    Vector<float> negative_offset;
    Vector<float> exponential[5];
};

BENZENE_VECTOR_FUNCTION Vector<float> selu_requantize(Vector<float> a, const SeluConstants & constants) {
    constexpr float kRounding = 12582912.0f;
    const Vector<float> rounding = Vector<float>::splat(kRounding);

    const Vector<float> positive_branch = a * constants.positive_scale + constants.positive_offset;

    const Vector<float> t = a * constants.exponent_scale + constants.exponent_offset;
    const Vector<float> clamped = min(max(t, -30.0f), Vector<float>::zero());
    const Vector<float> rounded = clamped + rounding;
    const Vector<float> fraction = clamped - (rounded - rounding);

    Vector<float> power = fraction * constants.exponential[4] + constants.exponential[3];
    power = power * fraction + constants.exponential[2];
    power = power * fraction + constants.exponential[1];
    power = power * fraction + constants.exponential[0];
    const Vector<float> negative_branch =
        add_to_exponent(power, reinterpret<int32_t>(rounded)) + constants.negative_offset;

    const Vector<float> y = select(positive(t), positive_branch, negative_branch);
    return min(max(y, Vector<float>::zero()), 255.5f);
}

}
