#pragma once

#include <array>
#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "dsp/schedule/dataflow/parameters.h"
#include "dsp/schedule/dataflow/window.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/cnn_int8.h"

namespace benzene::primitives::cnn_int8 {

namespace tile_int8 = tile::cnn_int8;
using schedule::Engine;
using schedule::In;
using schedule::Out;
using schedule::Resident;
using schedule::Shared;
using schedule::Unit;
using schedule::Update;
using schedule::When;
using vector::Vector;

struct Weights {
    const uint8_t * stream;
    const uint8_t * output;
};

struct IntegerTiles {
    static void driver_init(const auto &) { tile::clear_integer_accumulator(); }
    static bool fits(int height, int width) { return height > 0 && width > 0 && width <= (INT_MAX - 63) / height; }
};

template <class A, int kIndex>
concept Weighted = kIndex >= 0 && requires(const A & a) {
    requires kIndex < std::tuple_size<decltype(a.weights)>::value;
    { a.weights[kIndex].stream } -> std::convertible_to<const uint8_t *>;
    { a.weights[kIndex].output } -> std::convertible_to<const uint8_t *>;
};

template <class P, class A>
concept InputPort = requires(const A & a) {
    { a.template read<P>() } -> std::convertible_to<const uint8_t *>;
};

template <class P, class A, class T = uint8_t>
concept OutputPort = requires(const A & a) {
    { a.template write<P>() } -> std::convertible_to<T *>;
};

template <class P, class A>
concept TapPort = std::is_void_v<P> || OutputPort<P, A>;

template <int kIndex, int kBlocks>
struct Bias {
    using Element = uint8_t;
    static constexpr size_t kBytes = kBlocks * tile_int8::kBiasBlockBytes;
    static bool valid(const Weighted<kIndex> auto & a) { return a.weights[kIndex].output != nullptr; }
    static void init(uint8_t * p, const Weighted<kIndex> auto & a) {
        static_assert(kBytes % vector::kVectorBytes == 0);
        const uint8_t * src = a.weights[kIndex].output;
        auto * dst = vector::vectors(p);
        for (size_t i = 0; i < kBytes / vector::kVectorBytes; ++i) {
            dst[i] = vector::load_unaligned<uint8_t>(src + i * vector::kVectorBytes);
        }
    }
};

template <int kIndex, int kTiles, int kBlocks, bool kWithOutput = false>
struct Kernel {
    static constexpr size_t kBytes = kWithOutput ? tile_int8::packed_weight_stream_bytes<kTiles, kBlocks>()
                                                 : tile_int8::packed_weights_only_bytes<kTiles, kBlocks>();
    static const uint8_t * source(const Weighted<kIndex> auto & a) { return a.weights[kIndex].stream; }
    static uint32_t push(runtime::DmaRing & ring, uint8_t * p, const Weighted<kIndex> auto & a) {
        if constexpr (kWithOutput)
            return tile_int8::push_packed_weights_with_output<kTiles, kBlocks>(ring, p, source(a));
        else
            return tile_int8::push_packed_weights_only<kTiles, kBlocks>(ring, p, source(a));
    }
};

template <int kChannelsValue>
struct Shape {
    static_assert(kChannelsValue > 0 && (kChannelsValue == 1 || kChannelsValue % 32 == 0));
    using Element = uint8_t;
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kBlocks = kChannelsValue / 32;
    static bool fits(int height, int width) {
        if constexpr (kChannels == 1)
            return IntegerTiles::fits(height, width);
        else
            return tile_int8::tile_count_of(height, width) <=
                   (SIZE_MAX - tile_int8::kTileBytes) / tile_int8::kTileBytes / kBlocks;
    }
};

template <class L>
concept Shaped = std::derived_from<L, Shape<L::kChannels>>;

}
