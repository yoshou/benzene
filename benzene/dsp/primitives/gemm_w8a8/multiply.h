#pragma once

#include "dsp/primitives/gemm_w8a8/stream.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"
#include "dsp/tile/accumulator.h"

namespace benzene::primitives::gemm_w8a8 {

template <class A, class S, ChunkLayout<A> L>
    requires StreamLayout<L, S>
struct StreamMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::HeldIn<ChunkTiles<L>> tiles,
                    schedule::Streamed<SliceStream<S, L>> weights, schedule::Out<StreamSums<L>> sums) {
        const StreamUnit u = stream_unit<L>(a, unit.index);
        tile::clear_integer_accumulator();
        multiply_deep<L::kK>(
            tiles.data + static_cast<size_t>(u.row_block - L::first_row_block(a)) * (L::kK / 32) * kVectors,
            weights.data, u.column_block - u.slice * L::kSliceBlocks, L::kGroup, sums.data);
    }
};

template <class A, DeepLayout<A> L>
struct DeepMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = L::kN / 32;
    struct DeepWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(L::kN / 32 + 1) / 2 * 2 * column_block_bytes<L::kK>(),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const A &) { return L::kN / 32; }
        static schedule::Transfer transfer(const A & a, int block) { return deep_transfer<L::kK>(L::stream(a), block); }
    };

    static void run(schedule::Unit unit, schedule::In<typename L::Tiles> tiles, schedule::Resident<DeepWeights> weights,
                    schedule::Out<typename L::Sums> sums) {
        tile::clear_integer_accumulator();
        if (unit.index != 0) {
            multiply_deep<L::kK>(tiles.data, weights.data, 0, kBlocks, sums.data);
            return;
        }
        for (int block = 0; block < kBlocks; block += 2) {
            const int count = kBlocks - block < 2 ? kBlocks - block : 2;
            weights.wait(block + count - 1);
            multiply_deep<L::kK>(tiles.data, weights.data, block, count,
                                 sums.data + static_cast<size_t>(block) * kSumVectors);
        }
    }
};

}
