#pragma once

#include "dsp/primitives/convolution_w8a8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"
#include "dsp/tile/accumulator.h"

namespace benzene::primitives::convolution_w8a8 {

template <class A, RunLayout<A> L>
    requires(L::kRunBlocks > 0)
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct ColumnWeights
        : schedule::ProgressiveWeights<static_cast<size_t>((L::kRunBlocks + 1) / 2) * 2 * L::kColumnBlockBytes,
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const A & a) { return L::blocks(a); }
        static schedule::Transfer transfer(const A & a, int block) {
            return tile::int8::deep_transfer<L::kK>(
                L::stream(a) + static_cast<size_t>(L::first_block(a)) * L::kColumnBlockBytes, block);
        }
    };

    static void run(const A & a, schedule::Unit unit, schedule::In<Activations<L>> activations,
                    schedule::Resident<ColumnWeights> weights, schedule::Out<Sums<L>> sums) {
        tile::clear_integer_accumulator();
        const int blocks = L::blocks(a);
        const int first = unit.index * 64 * L::kRows;
        const int left = (L::output_height(a) * L::output_width(a) - first + 63) / 64;
        const int rows = left < L::kRows ? left : L::kRows;
        const bool placing = unit.index == 0;
        for (int row = 0; row < rows; row++) {
            const Vector<uint8_t> * tiles =
                activations.data + static_cast<size_t>(row) * L::kKTiles * tile::int8::kVectors;
            Vector<uint8_t> * out = sums.data + static_cast<size_t>(row) * L::kRunBlocks * tile::int8::kSumVectors;
            if (!placing || row > 0) {
                tile::int8::multiply_deep<L::kK>(tiles, weights.data, 0, blocks, out);
            } else {
                for (int block = 0; block < blocks; block += 2) {
                    const int count = blocks - block < 2 ? blocks - block : 2;
                    weights.wait(block + count - 1);
                    tile::int8::multiply_deep<L::kK>(tiles, weights.data, block, count,
                                                     out + static_cast<size_t>(block) * tile::int8::kSumVectors);
                }
            }
        }
    }
};

}
