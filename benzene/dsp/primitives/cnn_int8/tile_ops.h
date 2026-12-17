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

template <class A>
[[gnu::always_inline]] inline int tile_batch_count(const A & a, int first_tile) {
    if constexpr (A::kBatch == 1)
        return 1;
    else
        return a.tiles - first_tile < A::kBatch ? a.tiles - first_tile : A::kBatch;
}

template <class A, ReadMapLayout<A> I>
struct Load {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return I::active(a) ? a.units() : 0; }
    static bool valid(const A & a) { return a.template read<typename I::Port>() && I::fits(a.height, a.width); }
    static void run(const A & a, Unit u, Out<I> tile) {
        const int first = A::kBatch * u.index;
        const int count = tile_batch_count(a, first);
        for (int b = 0; b < count; ++b) {
            move_tile<I::kBlocks>(tile.data + static_cast<size_t>(b) * tile_int8::kTileBytes, I::plane(a),
                                  I::base(a) + static_cast<size_t>(first + b) * tile_int8::kTileBytes,
                                  static_cast<size_t>(a.tiles) * tile_int8::kTileBytes);
        }
    }
};

template <class A, WriteMapLayout<A> O>
struct Store {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return O::active(a) ? a.units() : 0; }
    static bool valid(const A & a) { return a.template write<typename O::Port>() && O::fits(a.height, a.width); }
    static void run(const A & a, Unit u, When<O, In<O>> tile) {
        const int first = A::kBatch * u.index;
        const int count = tile_batch_count(a, first);
        for (int b = 0; b < count; ++b) {
            move_tile<O::kBlocks>(O::target(a, first + b), static_cast<size_t>(a.tiles) * tile_int8::kTileBytes,
                                  tile.value.data + static_cast<size_t>(b * O::kBlocks) * tile_int8::kTileBytes,
                                  tile_int8::kTileBytes);
        }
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
        const int first = A::kBatch * u.index;
        const int count = tile_batch_count(a, first);
        constexpr size_t kPackedVectors = static_cast<size_t>(kKernel * kKernel * I::kBlocks) * tile_int8::kTileVectors;
        for (int b = 0; b < count; ++b) {
            if constexpr (kKernel == 3)
                tile_int8::build_raster_tile_activations<I::kBlocks>(
                    src, a.height, a.width, a.row_quads, plane, ring ? a.window.row_mask : -1, first + b,
                    dst + static_cast<size_t>(b) * kPackedVectors, a.row_quads_recip);
            else
                tile_int8::gather_pointwise_tile_activations<I::kBlocks>(src, plane, ring ? b : first + b,
                                                                         dst + static_cast<size_t>(b) * kPackedVectors);
        }
    }
};

template <TileArguments A, int kWeight, PackedLayout I, class O>
    requires Weighted<A, kWeight> && (I::kBatch == A::kBatch) &&
             ((TileLayout<O> && O::kBatch == A::kBatch) || WriteMapLayout<O, A> || (MapLayout<O, A> && !PortLayout<O>))
struct Multiply {
    static constexpr Engine kEngine = Engine::kHmx;
    static void run(const A & a, Unit u, In<I> x, Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> w,
                    Shared<Bias<kWeight, O::kBlocks>> b, Out<O> y) {
        const int first = A::kBatch * u.index;
        const int count = tile_batch_count(a, first);
        for (int k = 0; k < count; ++k) {
            const uint8_t * act = x.data + static_cast<size_t>(k * I::kTiles) * tile_int8::kTileBytes;
            auto * dst = y.data;
            size_t stride = tile_int8::kTileBytes;
            if constexpr (WriteMapLayout<O, A>) {
                if (!O::active(a)) {
                    dst = O::target(a, first + k);
                    stride *= a.tiles;
                } else {
                    dst += static_cast<size_t>(k * O::kBlocks) * tile_int8::kTileBytes;
                }
            } else if constexpr (MapLayout<O, A>) {
                dst += static_cast<size_t>(k) * tile_int8::kTileBytes;
                stride = O::plane(a);
            } else {
                dst += static_cast<size_t>(k * O::kBlocks) * tile_int8::kTileBytes;
            }
            tile_int8::multiply_packed_saturated_tile<I::kTiles, O::kBlocks>(act, w.data, b.data, dst, stride);
        }
    }
};

template <TileArguments A, int kWeight, TileLayout I, ScoreLayout O>
    requires Weighted<A, kWeight> && (I::kBatch == A::kBatch) && (O::kBatch == A::kBatch) &&
             std::same_as<typename O::Constants, Bias<kWeight, O::kBlocks>>
struct Accumulate {
    static constexpr Engine kEngine = Engine::kHmx;
    static void run(const A & a, Unit u, In<I> x, Resident<Kernel<kWeight, I::kTiles, O::kBlocks, true>> w, Out<O> y) {
        const int first = A::kBatch * u.index;
        const int count = tile_batch_count(a, first);
        if constexpr (A::kBatch == 2) {
            if (count == 2) {
                tile_int8::multiply_packed_int32_tile_pair<I::kTiles, O::kBlocks>(
                    x.data, x.data + static_cast<size_t>(I::kTiles) * tile_int8::kTileBytes, w.data, y.data,
                    y.data + static_cast<size_t>(4 * O::kBlocks) * tile_int8::kTileBytes);
                return;
            }
        }
        for (int k = 0; k < count; ++k) {
            tile_int8::multiply_packed_int32_tile<I::kTiles, O::kBlocks>(
                x.data + static_cast<size_t>(k * I::kTiles) * tile_int8::kTileBytes, w.data,
                y.data + static_cast<size_t>(k * 4 * O::kBlocks) * tile_int8::kTileBytes);
        }
    }
};

template <TileArguments A, TileLayout I, OutputPort<A> Port>
    requires(I::kBatch == A::kBatch)
struct WriteHwc {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) {
        return a.template write<Port>() &&
               static_cast<size_t>(a.height) * a.width <= SIZE_MAX / sizeof(typename Port::Element) / 32 / I::kBlocks;
    }
    static void run(const A & a, Unit u, In<I> input) {
        const int first = A::kBatch * u.index;
        const int count = tile_batch_count(a, first);
        const auto * src = vector::vectors(input.data);
        for (int k = 0; k < count; ++k) {
            tile_int8::unpack_raster_tile_to_hwc<I::kBlocks>(
                src + static_cast<size_t>(k * I::kBlocks) * tile_int8::kTileVectors, a.template write<Port>(), a.height,
                a.width, a.row_quads, first + k, a.row_quads_recip);
        }
    }
};

template <TileArguments A, ScoreLayout I, OutputPort<A, float> Port>
    requires(I::kBatch == A::kBatch)
struct WriteScores {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) {
        return a.template write<Port>() &&
               static_cast<size_t>(a.height) * a.width <= SIZE_MAX / sizeof(typename Port::Element) / 32 / I::kBlocks;
    }
    static void run(const A & a, Unit u, In<I> input, Shared<typename I::Constants> bias) {
        const int first = A::kBatch * u.index;
        const int count = tile_batch_count(a, first);
        const auto * src = vector::vectors(input.data);
        const auto * constants = reinterpret_cast<const Vector<float> *>(bias.data);
        for (int k = 0; k < count; ++k) {
            tile_int8::write_fp32_tile<I::kBlocks>(
                src + static_cast<size_t>(k * 4 * I::kBlocks) * tile_int8::kTileVectors, constants,
                a.template write<Port>(), a.height, a.width, a.row_quads, first + k, a.row_quads_recip);
        }
    }
};

}
