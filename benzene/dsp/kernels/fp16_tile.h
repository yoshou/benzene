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
namespace benzene::kernels::fp16_tile {

using hvx::Vector;
using hvx::VectorPair;

constexpr size_t kBytes = hmx::kTileBytes;
constexpr int kVectors = static_cast<int>(kBytes / hvx::kVectorBytes);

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

// The fp16 weight stream (python/benzene/kernels/gemm_fp16.py) of a [kColumnBlocks * 32][kKTiles * 32] matrix: per
// column block its kKTiles weight tiles, then a 2 KB output block (first vector: per column 1.0 | bias << 16).
template <int kKTilesValue, int kColumnBlocksValue>
struct Weights : schedule::Weights<static_cast<size_t>(kColumnBlocksValue) * (kKTilesValue + 1) * hmx::kTileBytes> {
    static constexpr int kKTiles = kKTilesValue;
    static constexpr int kColumnBlocks = kColumnBlocksValue;
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kKTilesValue + 1) * hmx::kTileBytes;
};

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

// Every row block of the unit (kRowBlocks blocks of W::kKTiles activation tiles) times all of W's column blocks, into
// the output tiles kFirstTile on of each row block's kOutputTiles.
template <class Input, class W, class Output, int kRowBlocks = 1, int kFirstTile = 0,
          int kOutputTiles = static_cast<int>(Output::kCount / kVectors) / kRowBlocks>
struct Matmul {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static_assert(Input::kCount >= static_cast<size_t>(kRowBlocks) * W::kKTiles * kVectors);
    static_assert(kFirstTile + W::kColumnBlocks <= kOutputTiles);

    static void run(schedule::In<Input> inputs, schedule::Resident<W> weights, schedule::Out<Output> outputs) {
        hmx::clear_fp16_accumulator();
        const int column_blocks = static_cast<int>(weights.bytes / W::kColumnBlockBytes);
        for (int block = 0; block < kRowBlocks; block++) {
            const Vector<_Float16> * activations = inputs.data + static_cast<size_t>(block) * W::kKTiles * kVectors;
            Vector<_Float16> * out = outputs.data + (static_cast<size_t>(block) * kOutputTiles + kFirstTile) * kVectors;
            for (int column = 0; column < column_blocks; column++) {
                multiply(activations, weights.data + column * W::kColumnBlockBytes, W::kKTiles,
                         out + static_cast<size_t>(column) * kVectors);
            }
        }
    }
};

}  // namespace benzene::kernels::fp16_tile
