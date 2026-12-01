#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hmx/instructions.h"
#include "dsp/hvx/vector.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tiles/fp16.h"

// The fp16 GEMM on HMX: fp16 activation tiles (tiles/fp16.h) times the fp16 weight stream, resident in VTCM.
namespace benzene::primitives::gemm_fp16 {

using hvx::Vector;
using tiles::fp16::kVectors;

// The fp16 weight stream (python/benzene/kernels/gemm_fp16.py) of a [kColumnBlocks * 32][kKTiles * 32] matrix: per
// column block its kKTiles weight tiles, then a 2 KB output block (first vector: per column 1.0 | bias << 16).
template <int kKTilesValue, int kColumnBlocksValue>
struct Weights : schedule::Weights<static_cast<size_t>(kColumnBlocksValue) * (kKTilesValue + 1) * hmx::kTileBytes> {
    static constexpr int kKTiles = kKTilesValue;
    static constexpr int kColumnBlocks = kColumnBlocksValue;
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kKTilesValue + 1) * hmx::kTileBytes;
};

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
                tiles::fp16::multiply(activations, weights.data + column * W::kColumnBlockBytes, W::kKTiles,
                                      out + static_cast<size_t>(column) * kVectors);
            }
        }
    }
};

}  // namespace benzene::primitives::gemm_fp16
