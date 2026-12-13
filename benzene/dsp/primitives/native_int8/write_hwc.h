#pragma once

#include "dsp/primitives/native_int8/tiles.h"

namespace benzene::primitives::native_int8 {

template <TileArguments A, TileLayout I, OutputPort<A> Port>
struct WriteHwc {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) {
        return a.template write<Port>() &&
               static_cast<size_t>(a.height) * a.width <= SIZE_MAX / sizeof(typename Port::Element) / 32 / I::kBlocks;
    }
    static void run(const A & a, Unit u, In<I> input) {
        tile_int8::unpack_raster_tile_to_hwc<I::kBlocks>(vector::vectors(input.data), a.template write<Port>(),
                                                         a.height, a.width, a.row_quads, u.index);
    }
};

}
