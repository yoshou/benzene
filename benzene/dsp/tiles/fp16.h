#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hmx/instructions.h"
#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/transpose.h"
#include "dsp/hvx/vector.h"
#include "dsp/schedule/pipeline.h"

// fp16 tiles: 32 x 32 values in 16 vectors, line i holding rows 2i and 2i + 1 interleaved by column (halfword 2c of
// row 2i's column c, 2c + 1 of row 2i + 1's). HMX reads activations and stores outputs in this layout; it reads weights
// in it with the reduced index as the row.
namespace benzene::tiles::fp16 {

using hvx::Vector;
using hvx::VectorPair;
using Words = hvx::transpose_network::Words;

constexpr size_t kBytes = hmx::kTileBytes;
constexpr int kVectors = static_cast<int>(kBytes / hvx::kVectorBytes);
constexpr size_t kHalfwords = kBytes / sizeof(_Float16);

template <int kTiles, int kZeroFrom = kTiles>
using Buffer = schedule::Buffer<Vector<_Float16>, static_cast<size_t>(kTiles) * kVectors,
                                static_cast<size_t>(kZeroFrom) * kVectors>;

// Row 2i (64 columns, the first tile's 32 then the second's) and row 2i + 1 as line i of two adjacent tiles.
[[gnu::always_inline]] inline VectorPair<_Float16> lines_of_rows(Vector<_Float16> even_row, Vector<_Float16> odd_row) {
    return interleave(odd_row, even_row);
}

// The inverse: low = row 2i, high = row 2i + 1, 64 columns each.
[[gnu::always_inline]] inline VectorPair<_Float16> rows_of_lines(Vector<_Float16> first_tile_line,
                                                                 Vector<_Float16> second_tile_line) {
    return deinterleave(second_tile_line, first_tile_line);
}

// 32 rows of 64 halfwords (word k of row r: its halfwords 2k, 2k + 1) -> the tiles of their transpose: line j of
// `first` holds word j of every row, line j of `second` (if any) word 16 + j.
[[gnu::always_inline]] inline void transpose_rows(Words (&rows)[32], Vector<_Float16> * first,
                                                  Vector<_Float16> * second) {
    using namespace hvx::transpose_network;
    shuffle_stage<0>(rows, StagePairs{});
    shuffle_stage<1>(rows, StagePairs{});
    shuffle_stage<2>(rows, StagePairs{});
    shuffle_stage<3>(rows, StagePairs{});
    shuffle_stage<4>(rows, StagePairs{});
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) {
        first[line] = hvx::reinterpret<_Float16>(rows[line]);
        if (second != nullptr) second[line] = hvx::reinterpret<_Float16>(rows[16 + line]);
    }
}

// The inverse: transposed tiles (the second may be absent: zeros) -> 32 rows of 64 halfwords.
[[gnu::always_inline]] inline void untranspose_rows(const Vector<_Float16> * first, const Vector<_Float16> * second,
                                                    Words (&rows)[32]) {
    using namespace hvx::transpose_network;
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) {
        rows[line] = hvx::reinterpret<uint32_t>(first[line]);
        rows[16 + line] = second != nullptr ? hvx::reinterpret<uint32_t>(second[line]) : Words::zero();
    }
    deal_stage<4>(rows, StagePairs{});
    deal_stage<3>(rows, StagePairs{});
    deal_stage<2>(rows, StagePairs{});
    deal_stage<1>(rows, StagePairs{});
    deal_stage<0>(rows, StagePairs{});
}

// The same between memory: 32 rows of 64 halfwords, `stride` halfwords apart, and their transposed tiles. Out of line,
// the network has every vector register (inlined into a pipeline's worker loop, it spills).
[[gnu::noinline]] inline void transpose_row_block(const _Float16 * rows, size_t stride, Vector<_Float16> * first,
                                                  Vector<_Float16> * second) {
    Words words[32];
#pragma clang loop unroll(full)
    for (int r = 0; r < 32; r++) words[r] = hvx::reinterpret<uint32_t>(hvx::vectors(rows + r * stride)[0]);
    transpose_rows(words, first, second);
}

[[gnu::noinline]] inline void untranspose_row_block(const Vector<_Float16> * first, const Vector<_Float16> * second,
                                                    _Float16 * rows, size_t stride) {
    Words words[32];
    untranspose_rows(first, second, words);
#pragma clang loop unroll(full)
    for (int r = 0; r < 32; r++) hvx::vectors(rows + r * stride)[0] = hvx::reinterpret<_Float16>(words[r]);
}

// Two adjacent tiles A, B of a 32 x 64 matrix M -> the tiles of M^T's two 32-row halves (A^T, B^T): line j of A^T holds
// the column pair (2j, 2j + 1) of every row r as its word r. 32 rows of 64 halfwords pass through registers.
[[gnu::always_inline]] inline void transpose_tile_pair(const Vector<_Float16> * a, const Vector<_Float16> * b,
                                                       Vector<_Float16> * a_transposed,
                                                       Vector<_Float16> * b_transposed) {
    using hvx::transpose_network::Words;
    Words rows[32];
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) {
        const VectorPair<_Float16> pair = rows_of_lines(a[line], b[line]);
        rows[2 * line] = hvx::reinterpret<uint32_t>(pair.low());
        rows[2 * line + 1] = hvx::reinterpret<uint32_t>(pair.high());
    }
    hvx::transpose_network::shuffle_stage<0>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<1>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<2>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<3>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<4>(rows, hvx::transpose_network::StagePairs{});
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) {
        a_transposed[line] = hvx::reinterpret<_Float16>(rows[line]);
        b_transposed[line] = hvx::reinterpret<_Float16>(rows[16 + line]);
    }
}

// One tile's transpose (transpose_tile_pair with B zero).
[[gnu::always_inline]] inline void transpose_tile(const Vector<_Float16> * a, Vector<_Float16> * a_transposed) {
    using hvx::transpose_network::Words;
    Words rows[32];
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) {
        const VectorPair<_Float16> pair = rows_of_lines(a[line], Vector<_Float16>::zero());
        rows[2 * line] = hvx::reinterpret<uint32_t>(pair.low());
        rows[2 * line + 1] = hvx::reinterpret<uint32_t>(pair.high());
    }
    hvx::transpose_network::shuffle_stage<0>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<1>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<2>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<3>(rows, hvx::transpose_network::StagePairs{});
    hvx::transpose_network::shuffle_stage<4>(rows, hvx::transpose_network::StagePairs{});
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) a_transposed[line] = hvx::reinterpret<_Float16>(rows[line]);
}

// An output block of 32 columns: column c scaled by fp16(scales[c]), no bias.
[[gnu::always_inline]] inline void write_output_block(Vector<_Float16> * block, Vector<float> scales) {
    block[0] = to_float16_interleaved(scales, Vector<float>::zero());
#pragma clang loop unroll(full)
    for (int v = 1; v < kVectors; v++) block[v] = Vector<_Float16>::zero();
}

// HMX (the driver: scalar and HMX instructions only): one output tile from k_tiles activation tiles and a column block
// (k_tiles weight tiles, then its output block). A store leaves the accumulator zero for the next tile.
[[gnu::always_inline]] inline void multiply(const Vector<_Float16> * activations, const void * column_block,
                                            int k_tiles, Vector<_Float16> * output) {
    const auto * weights = static_cast<const uint8_t *>(column_block);
    const int per_load = hmx::tiles_per_load(k_tiles);
    for (int first = 0; first < k_tiles; first += per_load) {
        const int tiles = k_tiles - first < per_load ? k_tiles - first : per_load;
        hmx::multiply_fp16(activations + first * kVectors, weights + first * kBytes,
                           static_cast<uint32_t>(tiles) * kBytes - 1);
    }
    hmx::load_output_block(weights + static_cast<size_t>(k_tiles) * kBytes);
    hmx::store_fp16(output);
}

}  // namespace benzene::tiles::fp16
