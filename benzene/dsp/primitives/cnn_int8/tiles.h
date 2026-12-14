#pragma once

#include "dsp/primitives/cnn_int8/layout.h"
#include "dsp/schedule/dataflow/buffers.h"
#include "dsp/schedule/dataflow/patterns.h"
#include "dsp/schedule/storage.h"

namespace benzene::primitives::cnn_int8 {

template <int kCount, int kDepthValue>
struct TileValues {
    static_assert(kDepthValue >= 2 && kDepthValue <= schedule::kVtcmBytes / tile_int8::kTileBytes);
    static constexpr int kDepth = kDepthValue;
    const int height;
    const int width;
    std::array<Weights, kCount> weights;
    const int row_quads = IntegerTiles::fits(height, width) ? tile_int8::row_quads_of(width) : 0;
    const int tiles = row_quads ? tile_int8::tile_count_of(height, width) : 0;
    const schedule::TileWindow window =
        schedule::TileWindow::raster<tile_int8::kTileVectors>(height, row_quads, row_quads + 1, kDepth);
    TileValues(int rows, int columns, std::array<Weights, kCount> filters)
        : height(rows), width(columns), weights(filters) {}
    int units() const { return tiles; }
};

template <class A>
concept TileArguments = requires(const A & a) {
    { A::kDepth } -> std::convertible_to<int>;
    { a.height } -> std::convertible_to<int>;
    { a.width } -> std::convertible_to<int>;
    { a.row_quads } -> std::convertible_to<int>;
    { a.tiles } -> std::convertible_to<int>;
    { a.window } -> std::convertible_to<schedule::TileWindow>;
    { a.units() } -> std::convertible_to<int>;
};

template <class L, class A>
concept MapLayout = Shaped<L> && TileArguments<A> && L::kBlocks > 0 && requires(const A & a) {
    { L::depth(a) } -> std::convertible_to<int>;
    { L::stride(a) } -> std::convertible_to<size_t>;
    { L::plane(a) } -> std::convertible_to<size_t>;
};

template <class L>
concept PortLayout = requires { typename L::Port; };

template <class L, class A>
concept ReadMapLayout = MapLayout<L, A> && InputPort<typename L::Port, A> && requires(const A & a) {
    { a.template in_vtcm<typename L::Port>() } -> std::convertible_to<bool>;
    { L::active(a) } -> std::convertible_to<bool>;
    { L::base(a) } -> std::convertible_to<const uint8_t *>;
};

template <class L, class A>
concept WriteMapLayout = Shaped<L> && L::kBlocks > 0 &&
                         TileArguments<A> && OutputPort<typename L::Port, A> && requires(const A & a, Unit u) {
                             { a.template in_vtcm<typename L::Port>() } -> std::convertible_to<bool>;
                             { L::active(a) } -> std::convertible_to<bool>;
                             { L::kDepth } -> std::convertible_to<int>;
                             { L::stride(a) } -> std::convertible_to<size_t>;
                             { L::target(a, u) } -> std::convertible_to<uint8_t *>;
                         };

template <class L>
concept PackedLayout =
    std::derived_from<L, schedule::RingBuffer<uint8_t, L::kTiles * tile_int8::kTileBytes, L::kDepth>>;

template <class L>
concept TileLayout = PackedLayout<L> && L::kTiles == L::kBlocks;

template <class L>
concept ScoreLayout =
    std::derived_from<L, schedule::RingBuffer<uint8_t, 4 * L::kBlocks * tile_int8::kTileBytes, L::kDepth>> &&
    requires { typename L::Constants; };

struct TileWindow : IntegerTiles {
    static bool valid(const auto & a) {
        return fits(a.height, a.width) && a.row_quads == tile_int8::row_quads_of(a.width) &&
               a.tiles == tile_int8::tile_count_of(a.height, a.width) && a.window.tiles > 0 &&
               a.window.tiles <= a.tiles;
    }
};

struct Raster {
    static bool valid(const auto & a, int n, int count, int depth) {
        return n == count && n == a.tiles && depth == a.window.tiles && (depth == n || depth > 2 * a.window.halo);
    }
    static schedule::Interval input(const auto & a, int i, int count) {
        return {a.window.first(i), a.window.end(i, count)};
    }
    static schedule::Interval readers(const auto & a, int i, int count) { return input(a, i, count); }
};

template <int kChannels>
struct Map : Shape<kChannels> {
    static constexpr int kPlanes = kChannels / 32;
    static int depth(const auto & a) { return a.window.tiles; }
    static size_t stride(const auto &) { return tile_int8::kTileBytes; }
    static size_t plane(const auto & a) { return depth(a) * tile_int8::kTileBytes; }
};

template <class PortType, int kChannels>
struct ReadMap : Map<kChannels> {
    using Port = PortType;
    static bool active(const auto & a) { return !a.template in_vtcm<Port>(); }
    static const uint8_t * base(const auto & a) { return tile_int8::align_tile_pointer(a.template read<Port>()); }
};

template <TileArguments A, OutputPort<A> PortType, int kChannels>
struct WriteMap : Shape<kChannels> {
    using Port = PortType;
    static constexpr int kDepth = A::kDepth;
    static bool active(const A & a) { return !a.template in_vtcm<Port>(); }
    static size_t stride(const A &) { return tile_int8::kTileBytes * (kChannels / 32); }
    static uint8_t * target(const A & a, Unit u) {
        return tile_int8::align_tile_pointer(a.template write<Port>()) + u.index * tile_int8::kTileBytes;
    }
};

template <class A, MapLayout<A> I, int kKernel = 3>
struct Packed : schedule::RingBuffer<uint8_t, kKernel * kKernel * I::kBlocks * tile_int8::kTileBytes, A::kDepth> {
    static_assert(kKernel == 1 || kKernel == 3);
    static constexpr int kTiles = kKernel * kKernel * I::kBlocks;
};

template <int kChannels, int kSlots = 1>
struct Tile : schedule::RingBuffer<uint8_t, kChannels / 32 * tile_int8::kTileBytes, kSlots> {
    static_assert(kChannels % 32 == 0);
    static constexpr int kBlocks = kChannels / 32;
    static constexpr int kTiles = kBlocks;
};

template <TileArguments A, int kChannels, int kWeight>
    requires Weighted<A, kWeight>
struct Scores : schedule::RingBuffer<uint8_t, kChannels / 32 * 4 * tile_int8::kTileBytes, A::kDepth> {
    static_assert(kChannels % 32 == 0);
    static constexpr int kBlocks = kChannels / 32;
    using Constants = Bias<kWeight, kBlocks>;
};

}
