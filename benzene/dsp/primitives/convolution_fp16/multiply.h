#pragma once

#include "dsp/primitives/convolution_fp16/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"
#include "dsp/tile/accumulator.h"

namespace benzene::primitives::convolution_fp16 {

template <class A, RunLayout<A> L>
    requires(L::kRunBlocks > 0)
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct ColumnWeights : schedule::ProgressiveWeights<static_cast<size_t>(L::kRunBlocks) * L::kColumnBlockBytes,
                                                        runtime::DmaBypass::kBoth> {
        static int transfers(const A & a) { return L::blocks(a); }
        static schedule::Transfer transfer(const A & a, int block) {
            constexpr uint32_t kBytes = static_cast<uint32_t>(L::kColumnBlockBytes);
            return {static_cast<size_t>(block) * kBytes,
                    L::stream(a) + (static_cast<size_t>(L::first_block(a)) + block) * kBytes,
                    kBytes,
                    1,
                    kBytes,
                    kBytes};
        }
    };

    static void run(const A & a, schedule::Unit unit, schedule::In<Activations<L>> activations,
                    schedule::Resident<ColumnWeights> weights, schedule::Out<Outputs<L>> outputs) {
        tile::clear_fp16_accumulator();
        constexpr int kPerLoad = tile::tiles_per_load(L::kChannelTiles);
        const int blocks = L::blocks(a);
        const bool placing = unit.index == 0;
        int rows = L::kRows;
        if constexpr (L::kFlat) {
            const int first = unit.index * 32 * L::kRows;
            const int left = (L::output_height(a) * L::output_width(a) - first + 31) / 32;
            rows = left < rows ? left : rows;
        } else {
            const int left = L::output_height(a) - unit_origin<L>(a, unit.index).y;
            rows = left < rows ? left : rows;
        }
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < blocks; column++) {
                if (placing && row == 0) weights.wait(column);
                const uint8_t * block = weights.data + column * L::kColumnBlockBytes;
                for (int tap = 0; tap < L::kTaps; tap++) {
                    const int set =
                        L::kFlat ? row * L::kTaps + tap
                                 : (row * L::kStride + tap / L::kTapColumns) * L::kTapColumns + tap % L::kTapColumns;
                    for (int first = 0; first < L::kChannelTiles; first += kPerLoad) {
                        const int count = L::kChannelTiles - first < kPerLoad ? L::kChannelTiles - first : kPerLoad;
                        tile::multiply_fp16(
                            activations.data + (static_cast<size_t>(set) * L::kChannelTiles + first) * fp16::kVectors,
                            block + (static_cast<size_t>(tap) * L::kChannelTiles + first) * fp16::kBytes,
                            static_cast<uint32_t>(count) * fp16::kBytes - 1);
                    }
                }
                tile::load_output_block(block + static_cast<size_t>(L::kTaps) * L::kChannelTiles * fp16::kBytes);
                tile::store_fp16(outputs.data + (static_cast<size_t>(row) * L::kRunBlocks + column) * fp16::kVectors);
            }
        }
    }
};

}
