#pragma once

#include "dsp/primitives/convolution_int8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/accumulator.h"

namespace benzene::primitives::convolution_int8 {

template <class A, Layout<A> L, Tiling<A> G>
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct Weights
        : schedule::Weights<static_cast<size_t>(L::kColumnBlocks) * L::kColumnBlockBytes, runtime::DmaBypass::kBoth> {
        static const uint8_t * source(const A & a) { return L::stream(a); }
    };

    static void run(const A & a, schedule::Unit unit, schedule::In<typename G::Activations> activations,
                    schedule::Resident<Weights> weights, schedule::Out<typename G::Sums> sums) {
        tile::clear_integer_accumulator();
        const int per_load = tile::tiles_per_load(L::kKTiles);
        const int output_tiles = G::output_tiles(a, unit.index);
        for (int t = 0; t < output_tiles; t++) {
            const auto * tiles =
                reinterpret_cast<const uint8_t *>(activations.data) + static_cast<size_t>(t) * G::kTileStride * kBytes;
            for (int cb = 0; cb < L::kColumnBlocks; cb++) {
                const uint8_t * column = weights.data + static_cast<size_t>(cb) * L::kColumnBlockBytes;
                for (int first = 0; first < L::kKTiles; first += per_load) {
                    const int count = L::kKTiles - first < per_load ? L::kKTiles - first : per_load;
                    tile::multiply_uint8_int8_deep_weights(tiles + static_cast<size_t>(first) * kBytes,
                                                           column + static_cast<size_t>(first) * kBytes,
                                                           static_cast<uint32_t>(count) * kBytes - 1);
                }
                if constexpr (G::kSaturated) {
                    tile::load_output_block(column + static_cast<size_t>(L::kKTiles) * kBytes);
                    tile::store_uint8_saturated(reinterpret_cast<uint8_t *>(sums.data) +
                                                (static_cast<size_t>(t) * L::kColumnBlocks + cb) * kBytes);
                } else {
                    tile::int8::store_int32_as_uint8_slices(
                        reinterpret_cast<uint8_t *>(sums.data) +
                            (static_cast<size_t>(t) * L::kColumnBlocks + cb) * 4 * kBytes,
                        column + static_cast<size_t>(L::kKTiles) * kBytes);
                }
            }
        }
    }
};

}
