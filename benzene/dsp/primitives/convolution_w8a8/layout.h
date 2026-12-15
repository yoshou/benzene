#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/convolution_fp16/layout.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::convolution_w8a8 {

using primitives::convolution_fp16::advance;
using primitives::convolution_fp16::kZeroPixel;
using primitives::convolution_fp16::Position;
using primitives::convolution_fp16::step;
using vector::Vector;
using vector::VectorPair;

template <int kChannelsValue, int kTapRowsValue, int kTapColumnsValue, int kStrideValue, int kColumnsValue,
          int kRowsValue, bool kReluInputValue = false>
struct Shape {
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kTapRows = kTapRowsValue;
    static constexpr int kTapColumns = kTapColumnsValue;
    static constexpr int kTaps = kTapRows * kTapColumns;
    static constexpr int kStride = kStrideValue;
    static constexpr int kColumns = kColumnsValue;
    static constexpr int kRows = kRowsValue;
    static constexpr bool kReluInput = kReluInputValue;
    static constexpr int kChannelTiles = kChannels / 32;
    static constexpr int kKTiles = kTaps * kChannelTiles;
    static constexpr int kK = kTaps * kChannels;
    static constexpr int kColumnBlocks = kColumns / 32;
    static constexpr size_t kColumnBlockBytes = tile::int8::column_block_bytes<kK>();
    static constexpr size_t kActivationBytes = static_cast<size_t>(kRows) * kKTiles * tile::int8::kBytes;
    static_assert(kChannels % 64 == 0 && kChannels <= primitives::convolution_fp16::kMaximumChannels &&
                  kColumns % 32 == 0 && kTapRows % 2 == 1 && kTapColumns % 2 == 1);
};

template <class L>
concept Shaped = std::derived_from<
    L, Shape<L::kChannels, L::kTapRows, L::kTapColumns, L::kStride, L::kColumns, L::kRows, L::kReluInput>>;

template <class L, class A>
concept Layout = Shaped<L> && requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
    { L::input_amax(a) } -> std::convertible_to<const uint16_t *>;
    { L::inverse_smooth(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::output_height(a) } -> std::convertible_to<int>;
    { L::output_width(a) } -> std::convertible_to<int>;
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
    { L::output_inverse_smooth(a) } -> std::convertible_to<const float *>;
    { L::output_amax(a) } -> std::convertible_to<uint16_t *>;
    { L::residual(a) } -> std::convertible_to<const _Float16 *>;
    { L::second(a) } -> std::convertible_to<const _Float16 *>;
};

template <class L, class A>
concept RunLayout = Layout<L, A> && requires(const A & a) {
    { L::first_block(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <class W>
concept Writer = requires(typename W::Output * out, const typename W::Arguments & a, const _Float16 * tensor,
                          const Position & position, Vector<_Float16> row) {
    { W::kTransposed } -> std::convertible_to<bool>;
    { W::kScaled } -> std::convertible_to<bool>;
    { W::kResidual } -> std::convertible_to<bool>;
    { W::kSecond } -> std::convertible_to<bool>;
    { W::kDualPrefetch } -> std::convertible_to<bool>;
    W::prefetch(tensor, tensor, 0, 0, 0, 0);
    W::prefetch_primary(tensor, 0, 0, 0, 0);
    W::prefetch_secondary(tensor, 0, 0, 0, 0);
    { W::transform(a, tensor, tensor, position, 0, row) } -> std::same_as<Vector<_Float16>>;
    W::store(out, a, position, 0, row, 64);
};

template <Shaped L>
struct Activations : tile::int8::Buffer<L::kRows * L::kKTiles> {};

template <Shaped L>
    requires(L::kRunBlocks > 0)
struct Sums : tile::int8::SumBuffer<L::kRows * L::kRunBlocks> {};

template <class L, class A>
    requires Layout<L, A>
int units(const A & a) {
    return (L::output_height(a) * L::output_width(a) + 64 * L::kRows - 1) / (64 * L::kRows);
}

}
