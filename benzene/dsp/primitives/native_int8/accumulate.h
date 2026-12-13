#pragma once

#include "dsp/primitives/native_int8/tiles.h"

namespace benzene::primitives::native_int8 {

template <TileArguments A, int kWeight, TileLayout I, ScoreLayout O>
    requires Weighted<A, kWeight> && std::same_as<typename O::Constants, Bias<kWeight, O::kBlocks>>
struct Accumulate {
    static constexpr Engine kEngine = Engine::kHmx;
    static void run(In<I> x, Resident<Kernel<kWeight, I::kTiles, O::kBlocks, true>> w, Out<O> y) {
        tile_int8::multiply_packed_int32_tile<I::kTiles>(x.data, w.data, O::kBlocks, y.data);
    }
};

}
