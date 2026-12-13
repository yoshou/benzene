#pragma once

#include "dsp/primitives/native_int8/tiles.h"

namespace benzene::primitives::native_int8 {

template <int kBlocks>
inline void move_tile(uint8_t * dst, size_t dst_pitch, const uint8_t * src, size_t src_pitch) {
    for (int b = 0; b < kBlocks; b++) {
        auto * out = vector::vectors(dst + dst_pitch * b);
        const auto * in = vector::vectors(src + src_pitch * b);
        for (int j = 0; j < tile_int8::kTileVectors; ++j) out[j] = in[j];
    }
}

template <class A, ReadMapLayout<A> I>
struct Load {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return I::active(a) ? a.tiles : 0; }
    static bool valid(const A & a) { return a.template read<typename I::Port>() && I::fits(a.height, a.width); }
    static void run(const A & a, Unit u, Out<I> tile) {
        move_tile<I::kBlocks>(tile.data, I::plane(a), I::base(a) + u.index * tile_int8::kTileBytes,
                              a.tiles * tile_int8::kTileBytes);
    }
};

template <class A, WriteMapLayout<A> O>
struct Store {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return O::active(a) ? a.tiles : 0; }
    static bool valid(const A & a) { return a.template write<typename O::Port>() && O::fits(a.height, a.width); }
    static void run(const A & a, Unit u, When<O, In<O>> tile) {
        move_tile<O::kBlocks>(O::target(a, u), a.tiles * tile_int8::kTileBytes, tile.value.data, tile_int8::kTileBytes);
    }
};

}
