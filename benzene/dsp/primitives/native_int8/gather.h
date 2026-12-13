#pragma once

#include "dsp/primitives/native_int8/tiles.h"

namespace benzene::primitives::native_int8 {

template <class A, MapLayout<A> I, int kKernel = 3>
    requires(!PortLayout<I> || ReadMapLayout<I, A>)
struct Gather {
    static constexpr Engine kEngine = Engine::kHvx;
    using Source = In<I, std::conditional_t<kKernel == 3, Raster, schedule::Exact>>;
    static constexpr bool kPaged = ReadMapLayout<I, A>;
    using Input = std::conditional_t<kPaged, When<I, Source>, Source>;
    static void run(const A & a, Unit u, Input map, Out<Packed<A, I, kKernel>> tiles) {
        const uint8_t * p;
        bool ring = true;
        if constexpr (kPaged) {
            ring = map.active;
            p = ring ? map.value.data : I::base(a);
        } else
            p = map.data;
        const auto * src = vector::vectors(p);
        auto * dst = vector::vectors(tiles.data);
        const int plane = (ring ? a.window.tiles : a.tiles) * tile_int8::kTileVectors;
        if constexpr (kKernel == 3)
            tile_int8::build_raster_tile_activations<I::kBlocks>(src, a.height, a.width, a.row_quads, plane,
                                                                 ring ? a.window.row_mask : -1, u.index, dst);
        else
            tile_int8::gather_pointwise_tile_activations<I::kBlocks>(src, plane, ring ? 0 : u.index, dst);
    }
};

}
