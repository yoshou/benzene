#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/tile/int8.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::convolution_int8 {

using tile::int8::codes_of_rows;
using tile::int8::kBytes;
using tile::int8::kVectors;
using tile::int8::quad_sums;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kSeluConstantCount = static_cast<int>(sizeof(vector::SeluConstants) / sizeof(Vector<float>));

template <int kChannels>
inline constexpr bool kPairChannels = kChannels == 64 || kChannels % 128 == 0;

template <int kChannelsValue, int kTapsValue, int kStrideValue, int kColumnsValue, bool kPoolValue, int kRowBlocksValue,
          int kStripRowsValue = 0>
struct Shape {
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kTaps = kTapsValue;
    static constexpr int kStride = kStrideValue;
    static constexpr int kColumns = kColumnsValue;
    static constexpr bool kPool = kPoolValue;
    static constexpr int kRowBlocks = kRowBlocksValue;
    static constexpr int kStripRows = kStripRowsValue;
    static constexpr int kKTiles = kChannels == 1 ? 1 : kTaps * kChannels / 32;
    static constexpr int kColumnBlocks = kColumns / 32;
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kKTiles + 1) * kBytes;
    static constexpr int kTilePixels = kPool ? 16 : 64;
    static_assert(kChannels == 1 ? kTaps == 9 : kChannels % 32 == 0);
    static_assert(!kPool || kStride == 1);
    static_assert(kStripRows == 0 || (kTaps == 9 && kStride == 1 && (kChannels == 32 || kPairChannels<kChannels>) &&
                                      kStripRows % (kPool ? 2 : 1) == 0));
};

template <class L>
concept Shaped =
    std::derived_from<L,
                      Shape<L::kChannels, L::kTaps, L::kStride, L::kColumns, L::kPool, L::kRowBlocks, L::kStripRows>>;

template <class L, class A>
concept Layout = Shaped<L> && requires(const A & a) {
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
};

template <class L, class A>
concept InputLayout = Layout<L, A> && requires(const A & a, int group) {
    { L::input(a) } -> std::convertible_to<const uint8_t *>;
    { L::padding(a, group) } -> std::convertible_to<Vector<uint8_t>>;
};

template <class L, class A>
concept PointwiseLayout = InputLayout<L, A> && L::kTaps == 1 && L::kStride == 1 && !L::kPool &&
                          (L::kChannels == 32 || kPairChannels<L::kChannels>);

template <class L, class A>
concept CodesLayout = Layout<L, A> && requires(const A & a, int column_block) {
    { L::maps(a, column_block) } -> std::convertible_to<uint8_t *>;
    { L::map_stride(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept RowsLayout = Layout<L, A> && (!L::kPool) && requires(const A & a) {
    { L::out(a) } -> std::convertible_to<float *>;
    { L::out_stride(a) } -> std::convertible_to<int>;
    { L::out_columns(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept OverriddenLayout = Layout<L, A> && requires(const A & a) {
    { L::multipliers(a) } -> std::convertible_to<const float *>;
    { L::biases(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
concept SeluLayout = Layout<L, A> && requires(const A & a) {
    { L::selu(a) } -> std::convertible_to<const float *>;
};

template <class R, class A>
concept Requantization = requires(const A & a, typename R::Constants & constants, Vector<float> (&rows)[4]) {
    R::prepare(a, 0, constants);
    R::codes(constants, rows);
    { R::increasing(constants) } -> std::convertible_to<bool>;
};

struct GridPixel {
    int y;
    int x;
};

template <class G, class A>
concept Tiling = requires(const A & a, int unit) {
    typename G::Activations;
    typename G::Sums;
    { G::kSaturated } -> std::convertible_to<bool>;
    { G::kOutputTiles } -> std::convertible_to<int>;
    { G::kTileStride } -> std::convertible_to<int>;
    { G::units(a) } -> std::convertible_to<int>;
    { G::output_tiles(a, unit) } -> std::convertible_to<int>;
};

template <class G, class A>
concept StripTiling = Tiling<G, A> && requires(const A & a, int unit) {
    { G::kRowTiles } -> std::convertible_to<int>;
    { G::usable(a) } -> std::convertible_to<bool>;
    { G::origin(a, unit) } -> std::convertible_to<GridPixel>;
};

constexpr size_t kSlack = 64 * 1024;

template <int kChannels, int kTaps>
constexpr int kRowBlocks = kChannels * kTaps / 32 >= 144  ? 1
                           : kChannels * kTaps / 32 >= 64 ? 2
                                                          : 4;

template <Shaped L>
inline constexpr size_t kStageBytes = static_cast<size_t>(64) * L::kChannels;

template <class L, class A>
    requires Layout<L, A>
[[gnu::always_inline]] inline int output_height(const A & a) {
    return L::height(a) / L::kStride / (L::kPool ? 2 : 1);
}
template <class L, class A>
    requires Layout<L, A>
[[gnu::always_inline]] inline int output_width(const A & a) {
    return L::width(a) / L::kStride / (L::kPool ? 2 : 1);
}

template <Shaped L>
[[gnu::always_inline]] inline const float * stream_constants(const uint8_t * stream, int cb) {
    return reinterpret_cast<const float *>(stream + static_cast<size_t>(cb) * L::kColumnBlockBytes +
                                           static_cast<size_t>(L::kKTiles) * kBytes + 1024);
}

}
