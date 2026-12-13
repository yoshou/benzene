#pragma once

#include "dsp/primitives/native_int8/tiles.h"

namespace benzene::primitives::native_int8 {

template <TileArguments A, ScoreLayout I, OutputPort<A, float> Port>
struct WriteScores {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) {
        return a.template write<Port>() &&
               static_cast<size_t>(a.height) * a.width <= SIZE_MAX / sizeof(typename Port::Element) / 32 / I::kBlocks;
    }
    static void run(const A & a, Unit u, In<I> input, Shared<typename I::Constants> bias) {
        tile_int8::write_fp32_tile<I::kBlocks>(vector::vectors(input.data),
                                               reinterpret_cast<const Vector<float> *>(bias.data),
                                               a.template write<Port>(), a.height, a.width, a.row_quads, u.index);
    }
};

}
