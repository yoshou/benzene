#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

// uint8 activation tiles and int32 sums of HMX (the W8A8 GEMMs, the int8 convolutions). Activation tiles hold uint8
// codes (64 rows x 32 depth positions: byte (r / 4) * 128 + k * 4 + r % 4): in the GEMMs int8 codes + 128 with a scale
// per row. The W8A8 weight stream (python/benzene/kernels/gemm_w8a8.py) has per 32-column block K / 32 tiles of 1 KB
// (byte (k / 4) * 128 + c * 4 + k % 4 holds W[c][32 kt + k]), then 4 output blocks of 256 B whose stores keep the
// slices of the int32 sum (the +128 removed by their bias), with a scale per column. The value of row r, column c:
// v = sum * row_scale[r] * column_scale[c] (+ bias), from the slices on HVX.
namespace benzene::tile::int8 {

using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr size_t kBytes = tile::kTileBytes;  // an activation tile, a slice of sums
constexpr int kVectors = static_cast<int>(kBytes / vector::kVectorBytes);
constexpr size_t kWeightBytes = 1024;     // a weight tile of the W8A8 stream
constexpr size_t kSumBytes = 4 * kBytes;  // the 4 slices of a 64 x 32 sum
constexpr int kSumVectors = static_cast<int>(kSumBytes / vector::kVectorBytes);

template <int kTiles>
using Buffer = schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kTiles) * kVectors>;

// The sums of kBlocks column blocks.
template <int kBlocks>
using SumBuffer = schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kBlocks) * kSumVectors>;

// A column block of the W8A8 stream for kK depths: its weight tiles, then its output blocks.
template <int kK>
constexpr size_t column_block_bytes() {
    return static_cast<size_t>(kK / 32) * kWeightBytes + 1024;
}

// The int32 accumulator of a W8A8 tile (64 x 32) as four uint8 slices, kBytes apart. The four 256-byte output blocks at
// `output_blocks` hold the scales 512, 2, 2^-7 and 2^-14 (bits 0-7, 8-15, 16-23 and 23-30 of acc + bias), with the bias
// that removes the +128 activation offset. The last store leaves the accumulator zero.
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

// The int32 sums of rows 4 quad .. 4 quad + 3 of a tile stored by store_int32_as_uint8_slices, one row per vector.
// The fourth slice (bits 23..30) as a signed byte averaged with 0 is bits 24..31 (|sum| < 2^30).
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

// HMX: 64 rows (kK / 32 activation tiles) times `blocks` column blocks of the stream from `column`, each block's sums
// as its 4 slices into sums (kSumBytes per block).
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

// The same from the deep layout of the stream (deep_transfer): a column block's 1 KB rows (its weight tiles, then its
// output blocks) 2 KB apart, column blocks 2i and 2i + 1 at the even and the odd KB of a region of two blocks.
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
        tile::clear_integer_accumulator();  // the deep weights' other KB accumulates too; a store clears only its own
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

// Column block `block` of a stream (DDR, read-only) to its place in the deep layout: one 2D transfer of its 1 KB rows,
// 2 KB apart, blocks 2i and 2i + 1 at the even and the odd KB of their pair's region.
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

// The values of rows 4 quad .. 4 quad + 3 of a column block (its slices): sum * row scale * column scale + bias.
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

// Quantization of 4 rows of fp16 values into one line of their activation tiles: per row its largest magnitude ->
// its int8 scale (vector/quantization.h: inverse = 127 / amax in fp16, scale = 1 / inverse), codes
// 128 + round(y * inverse). Rows past `rows` (padding) get code 128 and scale 0.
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

// tile::layer_norm_quad then quantize_quad of 4 rows (the first `rows` valid) the caller's own (VTCM): the
// centered values in place of the rows, the outputs' magnitudes taken as they are made; the same values as the two.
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

// ---- an MLP's hidden activations from fc1's sums, for fc2: per quad of rows the fp16 values of rows 0, 1 and of rows
// 2, 3 interleaved, as int8_activation_line pairs them; a line of fc2's activation tiles is 128 + round(y * inverse)
// of such a pair (hidden_line), with per row the int8 scale of its largest magnitude.

// GELU (vector/gelu_table.h) of x = fp16(v + bias) of a quad of kBlocks column blocks (their slices from
// `slices`, VTCM; column_scales and bias from their first column), in place: x into the quad's lines of slices 0 and 1,
// T(|x|) gathered into its lines of slices 2 and 3. The gathers come after all the loads (no load moves past a
// gather).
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

// The GELU of pair `pair` (rows 0, 1 or 2, 3) of a quad of a block after gelu_lines, times `smoothing` (fp16, each
// column's twice).
[[gnu::always_inline]] inline Vector<_Float16> gelu_pair(const Vector<uint8_t> * slices, int quad, int pair,
                                                         Vector<_Float16> smoothing) {
    const auto * lines = reinterpret_cast<const Vector<_Float16> *>(slices);
    return (lines[(2 + pair) * kVectors + quad] + max(lines[pair * kVectors + quad], Vector<_Float16>::zero())) *
           smoothing;
}

// The largest magnitudes (fp16 bits) of rows 0, 1 (maxima[0]'s even / odd lanes) and 2, 3 (maxima[1]'s), in lanes
// 0 .. 3.
[[gnu::always_inline]] inline Vector<int16_t> pair_magnitudes(const Vector<int16_t> (&maxima)[2]) {
    const VectorPair<int16_t> words = vector::interleave_chunks<4>(maxima[1], maxima[0]);
    Vector<int16_t> m = max(words.low(), words.high());  // even words: rows 0, 1; odd words: rows 2, 3
    for (int bytes = 64; bytes >= 8; bytes >>= 1) m = max(m, rotate_right_bytes(m, bytes));
    return m;
}

inline void pair_magnitude_bits(const Vector<int16_t> (&maxima)[2], uint16_t (&bits)[4]) {
    alignas(128) uint16_t lanes[64];
    vector::store(lanes, pair_magnitudes(maxima));
    for (int r = 0; r < 4; r++) bits[r] = lanes[r];
}

// The inverse scales (fp16 bits) of a pair of rows, each in its lanes.
[[gnu::always_inline]] inline Vector<_Float16> pair_inverse(uint32_t first, uint32_t second) {
    return vector::reinterpret<_Float16>(Vector<uint32_t>::splat(first | second << 16));
}

// A line of fc2's activation tiles from a quad's two pairs and their inverse scales.
[[gnu::always_inline]] inline Vector<uint8_t> hidden_line(Vector<_Float16> rows_01, Vector<_Float16> rows_23,
                                                          Vector<_Float16> inverse_01, Vector<_Float16> inverse_23) {
    return vector::reinterpret<uint8_t>(round_to_int8_interleaved(rows_01 * inverse_01, rows_23 * inverse_23)) ^ 0x80;
}

// rows[0 .. count) (kK f32 each, `stride` apart) quantized per row (scale amax / 127) into activation tiles, per row
// block its kK / 32.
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

// The f32 sums of a tile's row quad q in one column block: rows 4q .. 4q + 3, columns in order.
[[gnu::always_inline]] inline void quad_sums(const Vector<uint8_t> * __restrict slices, int quad,
                                             Vector<float> (&rows)[4]) {
    Vector<int32_t> sums[4];
    load_int32_row_quad(slices, quad, sums);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) rows[r] = to_float(sums[r]);
}

// trunc(clamp(v, 0, 255.5)) of 4 rows of 32 columns -> 128 codes: row r's 32 at bytes 32 r ...
[[gnu::always_inline]] inline Vector<uint8_t> codes_of_rows(const Vector<float> (&rows)[4]) {
    Vector<int32_t> codes[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) codes[r] = truncate_to_int32(min(max(rows[r], 0.0f), 255.5f));
    return pack_to_uint8_saturating(pack_to_int16_saturating(codes[3], codes[2]),
                                    pack_to_int16_saturating(codes[1], codes[0]));
}

// The same as one activation tile line (of a following layer): column k's 4 rows at bytes 4 k ...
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

}  // namespace benzene::tile::int8
