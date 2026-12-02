#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/tile/fp16.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"

namespace benzene::tile::attention {

using fp16::kVectors;
using vector::Vector;
using vector::VectorPair;

[[gnu::always_inline]] inline void write_score_block(Vector<_Float16> * block, int dimensions) {
    fp16::write_output_block(
        block, Vector<float>::splat(1.4426950408889634f / __builtin_sqrtf(static_cast<float>(dimensions))));
}

[[gnu::always_inline]] inline void multiply_keys(const Vector<_Float16> * keys, const Vector<_Float16> * queries,
                                                 int d_tiles, int blocks, Vector<_Float16> * out) {
    for (int block = 0; block < blocks; block++) {
        fp16::multiply(keys + static_cast<size_t>(block) * d_tiles * kVectors, queries, d_tiles,
                       out + static_cast<size_t>(block) * kVectors);
    }
}

[[gnu::always_inline]] inline void multiply_values(const Vector<_Float16> * values, size_t stride,
                                                   const Vector<_Float16> * probabilities, int d_tiles, int blocks,
                                                   Vector<_Float16> * out) {
    for (int tile = 0; tile < d_tiles; tile++) {
        fp16::multiply(values + tile * stride, probabilities, blocks, out + static_cast<size_t>(tile) * kVectors);
    }
}

BENZENE_VECTOR_FUNCTION void softmax_exp2(const Vector<_Float16> * scores, Vector<_Float16> * probabilities, int tiles,
                                          Vector<_Float16> low_clamp, Vector<int16_t> exponent_bias,
                                          Vector<float> sums[4]) {
    constexpr int kBatch = 8;
    const auto two_to_minus_12 = Vector<_Float16>::splat_bits(0x0C00);
    const auto coefficient0 = Vector<_Float16>::splat_bits(0x3C00);
    const auto coefficient1 = Vector<_Float16>::splat_bits(0x398C);
    const auto coefficient2 = Vector<_Float16>::splat_bits(0x33BF);
    const auto coefficient3 = Vector<_Float16>::splat_bits(0x2B1A);
    Vector<float> sum0 = sums[0];
    Vector<float> sum1 = sums[1];
    Vector<float> sum2 = sums[2];
    Vector<float> sum3 = sums[3];

    for (int tile = 0; tile < tiles; tile++) {
        const Vector<_Float16> * vectors = scores + tile * kVectors;
        Vector<_Float16> * results = probabilities + tile * kVectors;
        for (int first = 0; first < kVectors; first += kBatch) {
            Vector<_Float16> x[kBatch];
            Vector<int16_t> n[kBatch];
            Vector<_Float16> d[kBatch];
            Vector<_Float16> q[kBatch];

            for (int k = 0; k < kBatch; k++) x[k] = max(vectors[first + k], low_clamp);
            for (int k = 0; k < kBatch; k++) n[k] = round_to_int16(x[k]);
            for (int k = 0; k < kBatch; k++) d[k] = to_float16(n[k]);
            for (int k = 0; k < kBatch; k++) d[k] = x[k] - d[k];
            for (int k = 0; k < kBatch; k++) n[k] = n[k] - exponent_bias;

            for (int k = 0; k < kBatch; k++) q[k] = coefficient3 * d[k];
            for (int k = 0; k < kBatch; k++) q[k] = q[k] + coefficient2;
            for (int k = 0; k < kBatch; k++) q[k] = q[k] * d[k];
            for (int k = 0; k < kBatch; k++) q[k] = q[k] + coefficient1;
            for (int k = 0; k < kBatch; k++) q[k] = q[k] * d[k];
            for (int k = 0; k < kBatch; k++) q[k] = q[k] + coefficient0;

            for (int k = 0; k < kBatch; k++) {
                q[k] = vector::reinterpret<_Float16>(add_shifted_left(vector::reinterpret<int16_t>(q[k]), n[k], 10));
            }

            for (int k = 0; k < kBatch; k += 4) {
                sum0 = vector::dot_product_accumulate(sum0, q[k], two_to_minus_12);
                sum1 = vector::dot_product_accumulate(sum1, q[k + 1], two_to_minus_12);
                sum2 = vector::dot_product_accumulate(sum2, q[k + 2], two_to_minus_12);
                sum3 = vector::dot_product_accumulate(sum3, q[k + 3], two_to_minus_12);
            }

            for (int k = 0; k < kBatch; k++) results[first + k] = q[k] * two_to_minus_12;
        }
    }

    sums[0] = sum0;
    sums[1] = sum1;
    sums[2] = sum2;
    sums[3] = sum3;
}

[[gnu::always_inline]] inline Vector<_Float16> mask_line(Vector<_Float16> line, int i, int valid) {
    if (2 * i + 1 < valid) return line;
    const Vector<_Float16> masked = Vector<_Float16>::splat_bits(0xFBFF);
    if (2 * i >= valid) return masked;
    return vector::reinterpret<_Float16>(
        (vector::reinterpret<uint32_t>(line) & Vector<uint32_t>::splat(0x0000FFFFu)) |
        (vector::reinterpret<uint32_t>(masked) & Vector<uint32_t>::splat(0xFFFF0000u)));
}

[[gnu::always_inline]] inline Vector<_Float16> causal_line(Vector<_Float16> line, int i) {
    alignas(128) static constexpr int16_t kLast[64] = {0,  -1, 0,  0,  1,  0,  1,  1,  2,  1,  2,  2,  3,  2,  3,  3,
                                                       4,  3,  4,  4,  5,  4,  5,  5,  6,  5,  6,  6,  7,  6,  7,  7,
                                                       8,  7,  8,  8,  9,  8,  9,  9,  10, 9,  10, 10, 11, 10, 11, 11,
                                                       12, 11, 12, 12, 13, 12, 13, 13, 14, 13, 14, 14, 15, 14, 15, 15};
    const vector::Mask masked = Vector<int16_t>::splat(static_cast<int16_t>(i)) > vector::load(kLast);
    return select(masked, Vector<_Float16>::splat_bits(0xFBFF), line);
}

struct ScoreSpan {
    int first;
    int blocks;
    int keys;
    bool causal;
};

inline void softmax_spans(const Vector<_Float16> * scores, const ScoreSpan * spans, int count, int blocks, float scale,
                          Vector<_Float16> * probabilities, Vector<float> * statistics = nullptr) {
    const Vector<_Float16> lowest = Vector<_Float16>::splat_bits(0xFBFF);
    Vector<_Float16> maxima[4] = {lowest, lowest, lowest, lowest};
    for (int s = 0; s < count; s++) {
        const int full = spans[s].keys / 32 - (spans[s].causal ? 1 : 0);
        const int valid = spans[s].keys - 32 * full;
        for (int block = spans[s].first; block < spans[s].first + full; block++) {
            const Vector<_Float16> * tile = scores + static_cast<size_t>(block) * kVectors;
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) maxima[line % 4] = max(maxima[line % 4], tile[line]);
        }
        if (spans[s].causal) {
            const Vector<_Float16> * tile = scores + static_cast<size_t>(spans[s].first + full) * kVectors;
            Vector<_Float16> * last = probabilities + static_cast<size_t>(spans[s].first + full) * kVectors;
            for (int line = 0; line < 16; line++) {
                last[line] = causal_line(tile[line], line);
                maxima[line % 4] = max(maxima[line % 4], last[line]);
            }
        } else if (valid != 0) {
            const Vector<_Float16> * tile = scores + static_cast<size_t>(spans[s].first + full) * kVectors;
            Vector<_Float16> * last = probabilities + static_cast<size_t>(spans[s].first + full) * kVectors;
            for (int line = 0; line < 16; line++) {
                last[line] = mask_line(tile[line], line, valid);
                maxima[line % 4] = max(maxima[line % 4], last[line]);
            }
        }
    }

    Vector<_Float16> maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    const Vector<uint32_t> words = vector::reinterpret<uint32_t>(maximum);
    maximum = max(maximum, vector::reinterpret<_Float16>((words >> 16) | (words << 16)));
    const Vector<int16_t> offset = round_to_int16(maximum) + Vector<int16_t>::splat(1);
    const Vector<_Float16> low_clamp = to_float16(offset - Vector<int16_t>::splat(26));
    const Vector<int16_t> exponent_bias = offset - Vector<int16_t>::splat(12);

    Vector<float> sums[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                             Vector<float>::zero()};
    for (int s = 0; s < count; s++) {
        const int full = spans[s].keys / 32 - (spans[s].causal ? 1 : 0);
        const size_t first = static_cast<size_t>(spans[s].first) * kVectors;
        softmax_exp2(scores + first, probabilities + first, full, low_clamp, exponent_bias, sums);
        if (spans[s].causal || spans[s].keys - 32 * full != 0) {
            Vector<_Float16> * last = probabilities + first + static_cast<size_t>(full) * kVectors;
            softmax_exp2(last, last, 1, low_clamp, exponent_bias, sums);
        }
    }
    const Vector<float> sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    fp16::write_output_block(probabilities + static_cast<size_t>(blocks) * kVectors,
                             vector::reciprocal(sum) * Vector<float>::splat(scale));
    if (statistics != nullptr) {
        statistics[0] = to_float((vector::reinterpret<int32_t>(offset) << 16) >> 16);
        statistics[1] = sum;
    }
}

inline void softmax(const Vector<_Float16> * scores, int keys, Vector<_Float16> * probabilities,
                    Vector<float> * statistics = nullptr) {
    const int full = keys / 32;
    const int valid = keys - 32 * full;
    const int blocks = full + (valid != 0 ? 1 : 0);
    Vector<_Float16> * last = probabilities + static_cast<size_t>(full) * kVectors;

    const Vector<_Float16> lowest = Vector<_Float16>::splat_bits(0xFBFF);
    Vector<_Float16> maxima[4] = {lowest, lowest, lowest, lowest};
    for (int block = 0; block < full; block++) {
        const Vector<_Float16> * tile = scores + static_cast<size_t>(block) * kVectors;
#pragma clang loop unroll(full)
        for (int line = 0; line < 16; line++) maxima[line % 4] = max(maxima[line % 4], tile[line]);
    }
    if (valid != 0) {
        const Vector<_Float16> * tile = scores + static_cast<size_t>(full) * kVectors;
        for (int line = 0; line < 16; line++) {
            last[line] = mask_line(tile[line], line, valid);
            maxima[line % 4] = max(maxima[line % 4], last[line]);
        }
    }

    Vector<_Float16> maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    const Vector<uint32_t> words = vector::reinterpret<uint32_t>(maximum);
    maximum = max(maximum, vector::reinterpret<_Float16>((words >> 16) | (words << 16)));
    const Vector<int16_t> offset = round_to_int16(maximum) + Vector<int16_t>::splat(1);
    const Vector<_Float16> low_clamp = to_float16(offset - Vector<int16_t>::splat(26));
    const Vector<int16_t> exponent_bias = offset - Vector<int16_t>::splat(12);

    Vector<float> sums[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                             Vector<float>::zero()};
    softmax_exp2(scores, probabilities, full, low_clamp, exponent_bias, sums);
    if (valid != 0) softmax_exp2(last, last, 1, low_clamp, exponent_bias, sums);
    const Vector<float> sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    fp16::write_output_block(probabilities + static_cast<size_t>(blocks) * kVectors, vector::reciprocal(sum));
    if (statistics != nullptr) {
        statistics[0] = to_float((vector::reinterpret<int32_t>(offset) << 16) >> 16);
        statistics[1] = sum;
    }
}

[[gnu::always_inline]] inline float power_of_two(int e) {
    if (e > 127) return __builtin_inff();
    if (e >= -126) return __builtin_bit_cast(float, static_cast<uint32_t>(e + 127) << 23);
    if (e >= -149) return __builtin_bit_cast(float, uint32_t{1} << (e + 149));
    return 0.0f;
}

[[gnu::always_inline]] inline void merge_part(float offset, float sum, float & running, float & total,
                                              float & kept_weight, float & added_weight) {
    const float maximum = offset > running ? offset : running;
    const float kept = total * power_of_two(static_cast<int>(running - maximum));
    const float added = sum * power_of_two(static_cast<int>(offset - maximum));
    total = kept + added;
    kept_weight = kept / total;
    added_weight = added / total;
    running = maximum;
}

inline void merge_weights(bool first_pass, float * s, float (&weights)[2][32]) {
    for (int q = 0; q < 32; q++) {
        if (first_pass) {
            weights[0][q] = 0.0f;
            weights[1][q] = 1.0f;
            s[64 + q] = s[q];
            s[96 + q] = s[32 + q];
            continue;
        }
        merge_part(s[q], s[32 + q], s[64 + q], s[96 + q], weights[0][q], weights[1][q]);
    }
}

[[gnu::always_inline]] inline VectorPair<float> merge_row(Vector<_Float16> row, const float (&weights)[2][32], int q,
                                                          bool first_pass, Vector<float> * state) {
    const VectorPair<float> values = to_float32(row);
    Vector<float> merged[2] = {values.low(), values.high()};
    if (!first_pass) {
        const Vector<float> keep = Vector<float>::splat(weights[0][q]);
        const Vector<float> add = Vector<float>::splat(weights[1][q]);
        merged[0] = state[0] * keep + merged[0] * add;
        merged[1] = state[1] * keep + merged[1] * add;
    }
    state[0] = merged[0];
    state[1] = merged[1];
    return vector::make_pair(merged[1], merged[0]);
}

}
