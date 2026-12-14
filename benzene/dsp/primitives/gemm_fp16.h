#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/accumulator.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::gemm_fp16 {

using tile::fp16::kVectors;
using vector::Vector;

template <template <size_t, runtime::DmaBypass> class Feed, int kKTilesValue, int kColumnBlocksValue>
struct ColumnBlockWeights
    : Feed<static_cast<size_t>(kColumnBlocksValue) * (kKTilesValue + 1) * tile::kTileBytes, runtime::DmaBypass::kBoth> {
    static constexpr int kKTiles = kKTilesValue;
    static constexpr int kColumnBlocks = kColumnBlocksValue;
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kKTilesValue + 1) * tile::kTileBytes;
};

template <int kKTiles, int kColumnBlocks>
using Weights = ColumnBlockWeights<schedule::Weights, kKTiles, kColumnBlocks>;

template <int kKTiles, int kColumnBlocks>
using BoundedWeights = ColumnBlockWeights<schedule::BoundedWeights, kKTiles, kColumnBlocks>;

template <class Input, class W, class Output, int kRowBlocks = 1, int kFirstTile = 0,
          int kOutputTiles = static_cast<int>(Output::kCount / kVectors) / kRowBlocks>
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static_assert(Input::kCount >= static_cast<size_t>(kRowBlocks) * W::kKTiles * kVectors);
    static_assert(kFirstTile + W::kColumnBlocks <= kOutputTiles);

    static void run(schedule::In<Input> input, schedule::Resident<W> weights, schedule::Out<Output> output) {
        tile::clear_fp16_accumulator();
        const int column_blocks = static_cast<int>(weights.bytes / W::kColumnBlockBytes);
        for (int block = 0; block < kRowBlocks; block++) {
            const Vector<_Float16> * activations = input.data + static_cast<size_t>(block) * W::kKTiles * kVectors;
            Vector<_Float16> * out = output.data + (static_cast<size_t>(block) * kOutputTiles + kFirstTile) * kVectors;
            for (int column = 0; column < column_blocks; column++) {
                tile::fp16::multiply(activations, weights.data + column * W::kColumnBlockBytes, W::kKTiles,
                                     out + static_cast<size_t>(column) * kVectors);
            }
        }
    }
};

}
