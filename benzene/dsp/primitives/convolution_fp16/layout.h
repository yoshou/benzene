#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/tile/fp16.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::convolution_fp16 {

namespace fp16 = tile::fp16;
using vector::Vector;
using vector::VectorPair;

constexpr int kMaximumChannels = 2048;

alignas(128) inline constexpr _Float16 kZeroPixel[kMaximumChannels] = {};

template <int kChannelsValue, int kTapRowsValue, int kTapColumnsValue, int kStrideValue, int kColumnsValue,
          int kRowsValue, bool kReluInputValue = false, bool kFlatValue = false>
struct Shape {
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kTapRows = kTapRowsValue;
    static constexpr int kTapColumns = kTapColumnsValue;
    static constexpr int kTaps = kTapRows * kTapColumns;
    static constexpr int kStride = kStrideValue;
    static constexpr int kColumns = kColumnsValue;
    static constexpr int kRows = kRowsValue;
    static constexpr bool kReluInput = kReluInputValue;
    static constexpr bool kFlat = kFlatValue;
    static constexpr int kChannelTiles = kChannels / 32;
    static constexpr int kInputRows = (kRows - 1) * kStride + kTapRows;
    static constexpr int kTileSets = kFlat ? kRows * kTaps : kInputRows * kTapColumns;
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kTaps * kChannelTiles + 1) * fp16::kBytes;
    static constexpr size_t kActivationBytes = static_cast<size_t>(kTileSets) * kChannelTiles * fp16::kBytes;
    static_assert(kChannels % 64 == 0 && kChannels <= kMaximumChannels && kColumns % 32 == 0 && kTapRows % 2 == 1 &&
                  kTapColumns % 2 == 1);
};

struct Position {
    int pixel;
    int y;
    int x;
};

template <class L>
concept Shaped = std::derived_from<
    L, Shape<L::kChannels, L::kTapRows, L::kTapColumns, L::kStride, L::kColumns, L::kRows, L::kReluInput, L::kFlat>>;

template <class L, class A>
concept Layout = Shaped<L> && requires(const A & a, const Position & position, Vector<_Float16> row) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::output_height(a) } -> std::convertible_to<int>;
    { L::output_width(a) } -> std::convertible_to<int>;
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
    L::write(a, position, 0, row, 64);
};

template <class W>
concept Writer = requires(typename W::Output * out, const typename W::Arguments & a, const Position & position,
                          Vector<_Float16> row) {
    W::write(out, a, position, 0, row, 64);
};

template <class L, class A>
concept RunLayout = Layout<L, A> && requires(const A & a) {
    { L::first_block(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <Shaped L>
struct Activations : fp16::Buffer<L::kTileSets * L::kChannelTiles> {};
template <Shaped L>
    requires(L::kRunBlocks > 0)
struct Outputs : fp16::Buffer<L::kRows * L::kRunBlocks> {};

template <class L, class A>
    requires Layout<L, A>
int segments(const A & a) {
    return (L::output_width(a) + 31) / 32;
}

template <class L, class A>
    requires Layout<L, A>
int units(const A & a) {
    return L::kFlat ? (L::output_height(a) * L::output_width(a) + 32 * L::kRows - 1) / (32 * L::kRows)
                    : (L::output_height(a) + L::kRows - 1) / L::kRows * segments<L>(a);
}

template <class L, class A>
    requires Layout<L, A>
[[gnu::always_inline]] inline Position unit_origin(const A & a, int unit) {
    if constexpr (L::kFlat) {
        const int pixel = unit * L::kRows * 32;
        const int y = pixel / L::output_width(a);
        return {pixel, y, pixel - y * L::output_width(a)};
    }
    const int y = unit / segments<L>(a) * L::kRows;
    const int x = unit % segments<L>(a) * 32;
    return {y * L::output_width(a) + x, y, x};
}

[[gnu::always_inline]] inline void step(Position & position, int width) {
    position.pixel++;
    if (++position.x == width) {
        position.x = 0;
        position.y++;
    }
}

[[gnu::always_inline]] inline Position advance(const Position & position, int pixels, int width) {
    const int pixel = position.pixel + pixels;
    const int y = pixel / width;
    return {pixel, y, pixel - y * width};
}

}
