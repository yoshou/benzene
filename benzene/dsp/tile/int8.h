#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::tile::int8 {

using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr size_t kBytes = tile::kTileBytes;
constexpr int kVectors = static_cast<int>(kBytes / vector::kVectorBytes);
constexpr size_t kWeightBytes = 1024;
constexpr size_t kSumBytes = 4 * kBytes;
constexpr int kSumVectors = static_cast<int>(kSumBytes / vector::kVectorBytes);

template <int kTiles>
using Buffer = schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kTiles) * kVectors>;

template <int kBlocks>
using SumBuffer = schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kBlocks) * kSumVectors>;

template <int kBlocks>
using SaturatedBuffer = schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kBlocks) * kVectors>;

inline void build_saturated_block(uint8_t * output_block) {
    auto * words = reinterpret_cast<uint32_t *>(output_block);
    const auto * tail = reinterpret_cast<const float *>(output_block + 1024);
    for (int c = 0; c < 32; c++) {
        const float multiplier = tail[4 * c];
        const float bias = tail[128 + 4 * c];
        const int32_t base_bias = static_cast<int32_t>(words[32 + c]);
        const float clamped_bias = bias < 0.0f ? 0.0f : (bias > 255.0f ? 255.0f : bias);
        const int zero_point = static_cast<int>(clamped_bias);
        uint16_t scale_bits = 0;
        int64_t total_bias = base_bias;
        if (multiplier > 0.0f) {
            const float scaled = multiplier * 512.0f;
            const _Float16 scale = static_cast<_Float16>(scaled > 65504.0f ? 65504.0f : scaled);
            scale_bits = __builtin_bit_cast(uint16_t, scale);
            const float effective = static_cast<float>(scale) * (1.0f / 512.0f);
            if (effective > 0.0f) {
                float delta_float = (bias - static_cast<float>(zero_point)) / effective;
                if (delta_float > 2e9f) delta_float = 2e9f;
                if (delta_float < -2e9f) delta_float = -2e9f;
                int64_t delta = static_cast<int64_t>(delta_float >= 0.0f ? delta_float + 0.5f : delta_float - 0.5f);
                const int exponent = (scale_bits >> 10) & 0x1F;
                if (exponent > 0 && exponent < 20) delta += int64_t{1} << (19 - exponent);
                total_bias = static_cast<int64_t>(base_bias) + delta;
                if (total_bias > std::numeric_limits<int32_t>::max()) total_bias = std::numeric_limits<int32_t>::max();
                if (total_bias < std::numeric_limits<int32_t>::min()) total_bias = std::numeric_limits<int32_t>::min();
            }
        }
        words[c] = (static_cast<uint32_t>(zero_point) << 23) | static_cast<uint32_t>(scale_bits);
        words[32 + c] = static_cast<uint32_t>(static_cast<int32_t>(total_bias));
    }
}

[[gnu::always_inline]] inline Vector<uint8_t> unpack_saturated_quad(Vector<uint8_t> tile_line) {
    return vector::deinterleave_halves(vector::deinterleave_halves(tile_line));
}

[[gnu::always_inline]] inline Vector<uint8_t> unpack_saturated_pooled_strip(Vector<uint8_t> top0, Vector<uint8_t> top1,
                                                                            Vector<uint8_t> bottom0,
                                                                            Vector<uint8_t> bottom1) {
    const Vector<uint8_t> left = unpack_saturated_quad(max(top0, bottom0));
    const Vector<uint8_t> right = unpack_saturated_quad(max(top1, bottom1));
    const VectorPair<uint8_t> pairs = vector::deinterleave_chunks<32>(right, left);
    return max(pairs.low(), pairs.high());
}

[[gnu::always_inline]] inline Vector<uint8_t> unpack_saturated_pooled_raster(const Vector<uint8_t> * __restrict tile,
                                                                             int first_quad) {
    Vector<uint8_t> maxima[4];
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; j++) {
        const Vector<uint8_t> v = tile[first_quad + j];
        const Vector<uint8_t> pair = max(v, vector::rotate_right_bytes(v, 1));
        maxima[j] = max(pair, vector::rotate_right_bytes(pair, 2));
    }
    const Vector<uint8_t> low = vector::pack_low_halves(vector::reinterpret<uint16_t>(maxima[1]),
                                                        vector::reinterpret<uint16_t>(maxima[0]));
    const Vector<uint8_t> high = vector::pack_low_halves(vector::reinterpret<uint16_t>(maxima[3]),
                                                         vector::reinterpret<uint16_t>(maxima[2]));
    return vector::pack_low_halves(vector::reinterpret<uint16_t>(high), vector::reinterpret<uint16_t>(low));
}

template <int kK>
constexpr size_t column_block_bytes() {
    return static_cast<size_t>(kK / 32) * kWeightBytes + 1024;
}

inline void store_int32_as_uint8_slices(void * output, const uint8_t * output_blocks) {
    uint8_t * const slices = static_cast<uint8_t *>(output);
    tile::load_output_block(output_blocks);
    tile::store_uint8_and_retain(slices);
    tile::load_output_block(output_blocks + 256);
    tile::store_uint8_and_retain(slices + kBytes);
    tile::load_output_block(output_blocks + 512);
    tile::store_uint8_and_retain(slices + 2 * kBytes);
    tile::load_output_block(output_blocks + 768);
    tile::store_uint8(slices + 3 * kBytes);
}

template <class Byte>
[[gnu::always_inline]] inline void load_int32_row_quad(const Vector<Byte> * __restrict slices, int quad,
                                                       Vector<int32_t> rows[4]) {
    static_assert(sizeof(Byte) == 1);
    const Vector<uint8_t> slice0 = vector::reinterpret<uint8_t>(slices[quad]);
    const Vector<uint8_t> slice1 = vector::reinterpret<uint8_t>((slices + kVectors)[quad]);
    const Vector<uint8_t> slice2 = vector::reinterpret<uint8_t>((slices + 2 * kVectors)[quad]);
    const Vector<uint8_t> slice3 = vector::reinterpret<uint8_t>(
        average(vector::reinterpret<int8_t>((slices + 3 * kVectors)[quad]), Vector<int8_t>::zero()));

    const Vector<uint16_t> low_even_rows = vector::reinterpret<uint16_t>(interleave_even_lanes(slice1, slice0));
    const Vector<uint16_t> low_odd_rows = vector::reinterpret<uint16_t>(interleave_odd_lanes(slice1, slice0));
    const Vector<uint16_t> high_even_rows = vector::reinterpret<uint16_t>(interleave_even_lanes(slice3, slice2));
    const Vector<uint16_t> high_odd_rows = vector::reinterpret<uint16_t>(interleave_odd_lanes(slice3, slice2));

    rows[0] = vector::reinterpret<int32_t>(interleave_even_lanes(high_even_rows, low_even_rows));
    rows[1] = vector::reinterpret<int32_t>(interleave_even_lanes(high_odd_rows, low_odd_rows));
    rows[2] = vector::reinterpret<int32_t>(interleave_odd_lanes(high_even_rows, low_even_rows));
    rows[3] = vector::reinterpret<int32_t>(interleave_odd_lanes(high_odd_rows, low_odd_rows));
}

template <int kK>
[[gnu::always_inline]] inline void multiply(const Vector<uint8_t> * tiles, const uint8_t * column, int blocks,
                                            Vector<uint8_t> * sums) {
    constexpr int kKTiles = kK / 32;
    const int per_load = tile::tiles_per_load(kKTiles);
    const auto * activations = reinterpret_cast<const uint8_t *>(tiles);
    for (int block = 0; block < blocks; block++) {
        const uint8_t * weights = column + static_cast<size_t>(block) * column_block_bytes<kK>();
        for (int first = 0; first < kKTiles; first += per_load) {
            const int count = kKTiles - first < per_load ? kKTiles - first : per_load;
            tile::multiply_uint8_int8(activations + static_cast<size_t>(first) * kBytes,
                                      weights + static_cast<size_t>(first) * kWeightBytes,
                                      static_cast<uint32_t>(count) * kBytes - 1);
        }
        store_int32_as_uint8_slices(sums + static_cast<size_t>(block) * kSumVectors,
                                    weights + static_cast<size_t>(kKTiles) * kWeightBytes);
    }
}

template <int kK>
[[gnu::always_inline]] inline void multiply_deep(const Vector<uint8_t> * tiles, const uint8_t * deep, int first_block,
                                                 int blocks, Vector<uint8_t> * sums) {
    constexpr int kKTiles = kK / 32;
    const int per_load = tile::tiles_per_load(kKTiles);
    const auto * activations = reinterpret_cast<const uint8_t *>(tiles);
    for (int block = 0; block < blocks; block++) {
        const int b = first_block + block;
        const uint8_t * weights = deep + static_cast<size_t>(b / 2) * 2 * column_block_bytes<kK>() +
                                  static_cast<size_t>(b % 2) * kWeightBytes;
        tile::clear_integer_accumulator();
        for (int first = 0; first < kKTiles; first += per_load) {
            const int count = kKTiles - first < per_load ? kKTiles - first : per_load;
            tile::multiply_uint8_int8_deep_weights(activations + static_cast<size_t>(first) * kBytes,
                                                   weights + static_cast<size_t>(first) * 2 * kWeightBytes,
                                                   static_cast<uint32_t>(count) * kBytes - 1);
        }
        store_int32_as_uint8_slices(sums + static_cast<size_t>(block) * kSumVectors,
                                    weights + static_cast<size_t>(kKTiles) * 2 * kWeightBytes);
    }
}

template <int kK>
inline schedule::Transfer deep_transfer(const uint8_t * stream, int block) {
    return {
        static_cast<size_t>(block / 2) * 2 * column_block_bytes<kK>() + static_cast<size_t>(block % 2) * kWeightBytes,
        stream + static_cast<size_t>(block) * column_block_bytes<kK>(),
        static_cast<uint32_t>(kWeightBytes),
        kK / 32 + 1,
        static_cast<uint32_t>(2 * kWeightBytes),
        static_cast<uint32_t>(kWeightBytes)};
}

[[gnu::always_inline]] inline void quad_values(const Vector<uint8_t> * __restrict slices, int quad,
                                               const float * row_scales, Vector<float> column_scale, Vector<float> bias,
                                               Vector<float> (&rows)[4]) {
    Vector<int32_t> sums[4];
    load_int32_row_quad(slices, quad, sums);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        rows[r] = to_float(sums[r]) * column_scale * Vector<float>::splat(row_scales[r]) + bias;
    }
}

template <int kK>
[[gnu::always_inline]] inline void quantize_quad(const Vector<_Float16> * const (&quad)[4], int rows,
                                                 Vector<uint8_t> * line, float * row_scales) {
    const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
    Vector<int16_t> maxima[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        maxima[r] = Vector<int16_t>::zero();
        if (r < rows) {
            for (int v = 0; v < kK / 64; v++)
                maxima[r] = max(maxima[r], vector::reinterpret<int16_t>(quad[r][v]) & magnitude);
        }
    }
    uint16_t bits[4];
    vector::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
    uint16_t inverse[4];
    const Vector<_Float16> * present[4];
    for (int r = 0; r < 4; r++) {
        const vector::Int8Scale scale = r < rows ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
        inverse[r] = scale.inverse_bits;
        row_scales[r] = scale.scale;
        present[r] = r < rows ? quad[r] : nullptr;
    }
    vector::quantize_four_rows_f16(present, inverse, kK, reinterpret_cast<uint8_t *>(line));
}

template <int kK>
[[gnu::always_inline]] inline void finish_quantize_quad(Vector<int16_t> (&maxima)[4], int count,
                                                        Vector<_Float16> * const (&out)[4], Vector<uint8_t> * line,
                                                        float * row_scales) {
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        if (r >= count) maxima[r] = Vector<int16_t>::zero();
    }
    uint16_t bits[4];
    vector::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
    uint16_t inverse[4];
    const Vector<_Float16> * present[4];
    for (int r = 0; r < 4; r++) {
        const vector::Int8Scale s = r < count ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
        inverse[r] = s.inverse_bits;
        row_scales[r] = s.scale;
        present[r] = r < count ? out[r] : nullptr;
    }
    vector::quantize_four_rows_f16(present, inverse, kK, reinterpret_cast<uint8_t *>(line));
}

template <int kK>
[[gnu::always_inline]] inline void normalize_and_quantize_quad(Vector<float> * const (&rows)[4], int count,
                                                               const Vector<float> * gamma, const Vector<float> * beta,
                                                               float epsilon, Vector<_Float16> * const (&out)[4],
                                                               Vector<uint8_t> * line, float * row_scales) {
    constexpr int kVectors = kK / 32;
    constexpr float kInverseCount = 1.0f / static_cast<float>(kK);
    Vector<float> * __restrict x[4] = {rows[0], rows[1], rows[2], rows[3]};
    Vector<_Float16> * __restrict y[4] = {out[0], out[1], out[2], out[3]};
    const Vector<float> * __restrict g = gamma;
    const Vector<float> * __restrict b = beta;
    const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
    Vector<float> mean[4];
    Vector<float> scale[4];
    Vector<int16_t> maxima[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        mean[r] = Vector<float>::zero();
        scale[r] = Vector<float>::zero();
        maxima[r] = Vector<int16_t>::zero();
    }
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) mean[r] = mean[r] + x[r][i];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) mean[r] = vector::sum_to_all_lanes(mean[r]) * kInverseCount;
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const Vector<float> centered = x[r][i] - mean[r];
            x[r][i] = centered;
            scale[r] = scale[r] + centered * centered;
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        scale[r] = vector::precise_reciprocal_square_root(vector::sum_to_all_lanes(scale[r]) * kInverseCount + epsilon);
    }
    for (int i = 0; i < kVectors / 2; i++) {
        const Vector<float> g0 = g[2 * i];
        const Vector<float> g1 = g[2 * i + 1];
        const Vector<float> b0 = b[2 * i];
        const Vector<float> b1 = b[2 * i + 1];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const Vector<_Float16> v =
                to_float16(x[r][2 * i] * scale[r] * g0 + b0, x[r][2 * i + 1] * scale[r] * g1 + b1);
            y[r][i] = v;
            maxima[r] = max(maxima[r], vector::reinterpret<int16_t>(v) & magnitude);
        }
    }
    finish_quantize_quad<kK>(maxima, count, out, line, row_scales);
}

template <int kK>
[[gnu::always_inline]] inline void rms_normalize_and_quantize_quad(Vector<float> * const (&rows)[4], int count,
                                                                   const Vector<float> * gamma, float epsilon,
                                                                   Vector<_Float16> * const (&out)[4],
                                                                   Vector<uint8_t> * line, float * row_scales) {
    constexpr int kVectors = kK / 32;
    constexpr float kInverseCount = 1.0f / static_cast<float>(kK);
    const Vector<float> * __restrict x[4] = {rows[0], rows[1], rows[2], rows[3]};
    Vector<_Float16> * __restrict y[4] = {out[0], out[1], out[2], out[3]};
    const Vector<float> * __restrict g = gamma;
    const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
    Vector<float> scale[4];
    Vector<int16_t> maxima[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        scale[r] = Vector<float>::zero();
        maxima[r] = Vector<int16_t>::zero();
    }
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) scale[r] = scale[r] + x[r][i] * x[r][i];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        scale[r] = vector::precise_reciprocal_square_root(vector::sum_to_all_lanes(scale[r]) * kInverseCount + epsilon);
    }
    for (int i = 0; i < kVectors / 2; i++) {
        const Vector<float> g0 = g[2 * i];
        const Vector<float> g1 = g[2 * i + 1];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const Vector<_Float16> v = to_float16(x[r][2 * i] * scale[r] * g0, x[r][2 * i + 1] * scale[r] * g1);
            y[r][i] = v;
            maxima[r] = max(maxima[r], vector::reinterpret<int16_t>(v) & magnitude);
        }
    }
    finish_quantize_quad<kK>(maxima, count, out, line, row_scales);
}

template <int kBlocks>
[[gnu::always_inline]] inline void gelu_lines(Vector<uint8_t> * slices, int quad, const float * row_scales,
                                              const float * column_scales, const float * bias, const _Float16 * table) {
    Vector<_Float16> x[kBlocks][2];
#pragma clang loop unroll(full)
    for (int b = 0; b < kBlocks; b++) {
        Vector<float> v[4];
        quad_values(slices + static_cast<size_t>(b) * kSumVectors, quad, row_scales,
                    vector::load(column_scales + 32 * b), vector::load(bias + 32 * b), v);
        x[b][0] = to_float16_interleaved(v[0], v[1]);
        x[b][1] = to_float16_interleaved(v[2], v[3]);
    }
#pragma clang loop unroll(full)
    for (int b = 0; b < kBlocks; b++) {
        auto * lines = reinterpret_cast<Vector<_Float16> *>(slices + static_cast<size_t>(b) * kSumVectors);
        lines[quad] = x[b][0];
        lines[kVectors + quad] = x[b][1];
        vector::gather_gelu_table(table, x[b][0], lines + 2 * kVectors + quad);
        vector::gather_gelu_table(table, x[b][1], lines + 3 * kVectors + quad);
    }
}

[[gnu::always_inline]] inline Vector<_Float16> gelu_pair(const Vector<uint8_t> * slices, int quad, int pair,
                                                         Vector<_Float16> smoothing) {
    const auto * lines = reinterpret_cast<const Vector<_Float16> *>(slices);
    return (lines[(2 + pair) * kVectors + quad] + max(lines[pair * kVectors + quad], Vector<_Float16>::zero())) *
           smoothing;
}

[[gnu::always_inline]] inline Vector<int16_t> pair_magnitudes(const Vector<int16_t> (&maxima)[2]) {
    const VectorPair<int16_t> words = vector::interleave_chunks<4>(maxima[1], maxima[0]);
    Vector<int16_t> m = max(words.low(), words.high());
    for (int bytes = 64; bytes >= 8; bytes >>= 1) m = max(m, rotate_right_bytes(m, bytes));
    return m;
}

inline void pair_magnitude_bits(const Vector<int16_t> (&maxima)[2], uint16_t (&bits)[4]) {
    alignas(128) uint16_t lanes[64];
    vector::store(lanes, pair_magnitudes(maxima));
    for (int r = 0; r < 4; r++) bits[r] = lanes[r];
}

[[gnu::always_inline]] inline Vector<_Float16> pair_inverse(uint32_t first, uint32_t second) {
    return vector::reinterpret<_Float16>(Vector<uint32_t>::splat(first | second << 16));
}

[[gnu::always_inline]] inline Vector<uint8_t> hidden_line(Vector<_Float16> rows_01, Vector<_Float16> rows_23,
                                                          Vector<_Float16> inverse_01, Vector<_Float16> inverse_23) {
    return vector::reinterpret<uint8_t>(round_to_int8_interleaved(rows_01 * inverse_01, rows_23 * inverse_23)) ^ 0x80;
}

template <int kK>
inline void quantize_rows(const float * rows, int count, int stride, int row_blocks, uint8_t * tiles, float * scales) {
    for (int quad = 0; quad < 16 * row_blocks; quad++) {
        const Vector<float> * quad_rows[4];
        for (int r = 0; r < 4; r++) {
            const int row = 4 * quad + r;
            quad_rows[r] = row < count ? vector::vectors(rows + static_cast<size_t>(row) * stride) : nullptr;
        }
        vector::quantize_four_rows_f32(quad_rows, kK,
                                       tiles + static_cast<size_t>(quad / 16) * (kK / 32) * kBytes +
                                           static_cast<size_t>(quad % 16) * vector::kVectorBytes,
                                       scales + 4 * quad);
    }
}

[[gnu::always_inline]] inline void quad_sums(const Vector<uint8_t> * __restrict slices, int quad,
                                             Vector<float> (&rows)[4]) {
    Vector<int32_t> sums[4];
    load_int32_row_quad(slices, quad, sums);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) rows[r] = to_float(sums[r]);
}

[[gnu::always_inline]] inline Vector<uint8_t> codes_of_rows(const Vector<float> (&rows)[4]) {
    Vector<int32_t> codes[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) codes[r] = truncate_to_int32(min(max(rows[r], 0.0f), 255.5f));
    return pack_to_uint8_saturating(pack_to_int16_saturating(codes[3], codes[2]),
                                    pack_to_int16_saturating(codes[1], codes[0]));
}

[[gnu::always_inline]] inline Vector<uint8_t> line_of_rows(const Vector<float> (&rows)[4]) {
    Vector<uint8_t> codes[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        codes[r] = vector::reinterpret<uint8_t>(truncate_to_int32(min(max(rows[r], 0.0f), 255.5f)));
    }
    const Vector<uint8_t> low = interleave_even_lanes(codes[1], codes[0]);
    const Vector<uint8_t> high = interleave_even_lanes(codes[3], codes[2]);
    return vector::reinterpret<uint8_t>(
        interleave_even_lanes(vector::reinterpret<uint16_t>(high), vector::reinterpret<uint16_t>(low)));
}

}
