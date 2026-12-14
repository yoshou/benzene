#pragma once

#include "dsp/primitives/cnn_int8/tiles.h"

namespace benzene::primitives::cnn_int8 {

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

template <TileArguments A, int kWeight, TileLayout I, ScoreLayout O>
    requires Weighted<A, kWeight> && std::same_as<typename O::Constants, Bias<kWeight, O::kBlocks>>
struct Accumulate {
    static constexpr Engine kEngine = Engine::kHmx;
    static void run(In<I> x, Resident<Kernel<kWeight, I::kTiles, O::kBlocks, true>> w, Out<O> y) {
        tile_int8::multiply_packed_int32_tile<I::kTiles>(x.data, w.data, O::kBlocks, y.data);
    }
};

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
