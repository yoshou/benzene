#pragma once

#include "dsp/primitives/native_int8/tiles.h"

namespace benzene::primitives::native_int8 {

template <TileArguments A, int kWeight, PackedLayout I, class O>
    requires Weighted<A, kWeight> && (TileLayout<O> || WriteMapLayout<O, A> || (MapLayout<O, A> && !PortLayout<O>))
struct Multiply {
    static constexpr Engine kEngine = Engine::kHmx;
    static void run(const A & a, Unit u, In<I> x, Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> w,
                    Shared<Bias<kWeight, O::kBlocks>> b, Out<O> y) {
        auto * dst = y.data;
        size_t stride = tile_int8::kTileBytes;
        if constexpr (WriteMapLayout<O, A>) {
            if (!O::active(a)) {
                dst = O::target(a, u);
                stride *= a.tiles;
            }
        } else if constexpr (MapLayout<O, A>)
            stride = O::plane(a);
        tile_int8::multiply_packed_saturated_tile<I::kTiles>(x.data, w.data, b.data, O::kBlocks, dst, stride);
    }
};

}
