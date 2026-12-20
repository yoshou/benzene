#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/cnn_int8/layout.h"
#include "dsp/schedule/dataflow/patterns.h"

namespace benzene::primitives::cnn_int8 {

template <int kCount>
struct StripValues {
    int height;
    int width;
    int strip_rows;
    std::array<Weights, kCount> weights;
};

template <class A>
concept StripArguments = requires(const A & a) {
    { a.height } -> std::convertible_to<int>;
    { a.width } -> std::convertible_to<int>;
    { a.strip_rows } -> std::convertible_to<int>;
};

template <int kScale = 1, int kWorkers = 3>
struct StripWindow : IntegerTiles {
    static_assert(kScale > 0 && kWorkers >= 1 && kWorkers <= runtime::kHvxThreads);
    static constexpr int kDriverWorkers = kWorkers;
    static bool valid(const auto & a) {
        return fits(a.height, a.width) && a.strip_rows > 0 && a.height % kScale == 0 && a.width % kScale == 0;
    }
    static std::array<int, 4> can_finish_key(const auto & a) { return {a.height, a.width, a.strip_rows, 0}; }
};

template <int kDepth>
[[gnu::always_inline]] inline size_t strip_ring_index(int index) {
    if constexpr ((kDepth & (kDepth - 1)) == 0)
        return static_cast<size_t>(index & (kDepth - 1));
    else
        return static_cast<size_t>(static_cast<unsigned>(index) % static_cast<unsigned>(kDepth));
}

template <int kScaleValue, int kWidthDivValue, int kDepthValue, int kRowMultValue>
struct StripGeometry {
    static_assert(kScaleValue > 0 && kWidthDivValue > 0 && kDepthValue > 0 && kRowMultValue > 0);
    static constexpr int kScale = kScaleValue;
    static constexpr int kWidthDiv = kWidthDivValue;
    static constexpr int kDepth = kDepthValue;
    static constexpr int kRowMult = kRowMultValue;
    static int height(const auto & a) { return a.height / kScale; }
    static int width(const auto & a) { return a.width / kWidthDiv; }
    static int unit_rows(const auto & a) { return a.strip_rows * kRowMult; }
    static int units(const auto & a) {
        const int r = unit_rows(a);
        return (height(a) + r - 1) / r;
    }
    static int rows_at(const auto & a, int unit) {
        const int r = unit_rows(a);
        const int rem = height(a) - unit * r;
        return rem < r ? rem : r;
    }
    static int segments(const auto & a) { return tile_int8::segments_of(width(a)); }
};

template <int kChannels, int kScaleValue, int kDepthValue, int kWidthDivValue = kScaleValue, int kRowMultValue = 1>
struct Strip : Shape<kChannels>, StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue> {
    using Base = StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue>;
    static constexpr bool kTileMajor = false;
    static size_t row_bytes(const auto & a) { return static_cast<size_t>(Base::segments(a)) * tile_int8::kTileBytes; }
    static size_t block_stride(const auto & a) { return static_cast<size_t>(Base::unit_rows(a)) * row_bytes(a); }
    static size_t stride(const auto & a) { return static_cast<size_t>(Shape<kChannels>::kBlocks) * block_stride(a); }
};

template <int kTilesValue, int kScaleValue, int kWidthDivValue, int kDepthValue, int kRowMultValue = 1>
struct StripPacked : StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue> {
    using Base = StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue>;
    static_assert(kTilesValue > 0);
    using Element = uint8_t;
    static constexpr int kTiles = kTilesValue;
    static constexpr int kBlocks = kTilesValue;
    static constexpr bool kTileMajor = true;
    static size_t row_bytes(const auto & a) {
        return static_cast<size_t>(Base::segments(a)) * kTiles * tile_int8::kTileBytes;
    }
    static size_t stride(const auto & a) { return static_cast<size_t>(Base::unit_rows(a)) * row_bytes(a); }
};

template <int kRowTilesValue, int kScaleValue, int kWidthDivValue, int kDepthValue, int kRowMultValue = 1>
struct StripPackedRows : StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue> {
    using Base = StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue>;
    static_assert(kRowTilesValue > 0);
    using Element = uint8_t;
    static constexpr int kRowTiles = kRowTilesValue;
    static constexpr int kTiles = 3 * kRowTilesValue;
    static size_t row_bytes(const auto & a) {
        return static_cast<size_t>(Base::segments(a)) * kRowTiles * tile_int8::kTileBytes;
    }
    static size_t stride(const auto & a) { return static_cast<size_t>(Base::unit_rows(a)) * row_bytes(a); }
};

template <int kRowTiles, uint8_t kPadByte = 0>
struct ZeroRow {
    using Element = uint8_t;
    static constexpr size_t kBytes = static_cast<size_t>(kRowTiles) * tile_int8::kTileBytes;
    static void init(uint8_t * p, const auto &) {
        auto * vectors = vector::vectors(p);
        const Vector<uint8_t> fill = Vector<uint8_t>::splat(kPadByte);
        for (size_t i = 0; i < kBytes / vector::kVectorBytes; ++i) vectors[i] = fill;
    }
};

template <int kChannels, int kScaleValue, int kWeight, int kDepthValue, int kWidthDivValue = kScaleValue,
          int kRowMultValue = 1>
struct StripScores : Shape<kChannels>, StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue> {
    using Base = StripGeometry<kScaleValue, kWidthDivValue, kDepthValue, kRowMultValue>;
    using Constants = Bias<kWeight, kChannels / 32>;
    static size_t stride(const auto & a) {
        return static_cast<size_t>(Base::unit_rows(a)) * Base::segments(a) * Shape<kChannels>::kBlocks * 4 *
               tile_int8::kTileBytes;
    }
};

template <class B, class A>
concept StripLayout = requires(const A & a) {
    requires std::same_as<typename B::Element, uint8_t>;
    requires B::kChannels > 0 && B::kChannels % 32 == 0 && B::kBlocks == B::kChannels / 32;
    requires B::kScale > 0 && B::kWidthDiv > 0 && B::kDepth > 0 && B::kRowMult > 0;
    requires !B::kTileMajor;
    { B::height(a) } -> std::convertible_to<int>;
    { B::width(a) } -> std::convertible_to<int>;
    { B::unit_rows(a) } -> std::convertible_to<int>;
    { B::units(a) } -> std::convertible_to<int>;
    { B::rows_at(a, 0) } -> std::convertible_to<int>;
    { B::segments(a) } -> std::convertible_to<int>;
    { B::row_bytes(a) } -> std::convertible_to<size_t>;
    { B::block_stride(a) } -> std::convertible_to<size_t>;
    { B::stride(a) } -> std::convertible_to<size_t>;
};

template <class B, class A>
concept StripPackedLayout = requires(const A & a) {
    requires std::same_as<typename B::Element, uint8_t>;
    requires B::kTiles > 0 && B::kBlocks == B::kTiles;
    requires B::kScale > 0 && B::kWidthDiv > 0 && B::kDepth > 0 && B::kRowMult > 0;
    requires B::kTileMajor;
    { B::unit_rows(a) } -> std::convertible_to<int>;
    { B::units(a) } -> std::convertible_to<int>;
    { B::rows_at(a, 0) } -> std::convertible_to<int>;
    { B::segments(a) } -> std::convertible_to<int>;
    { B::row_bytes(a) } -> std::convertible_to<size_t>;
    { B::stride(a) } -> std::convertible_to<size_t>;
};

template <class B, class A>
concept StripPackedRowsLayout = requires(const A & a) {
    requires std::same_as<typename B::Element, uint8_t>;
    requires B::kRowTiles > 0 && B::kTiles == 3 * B::kRowTiles;
    requires B::kScale > 0 && B::kWidthDiv > 0 && B::kDepth > 0 && B::kRowMult > 0;
    { B::height(a) } -> std::convertible_to<int>;
    { B::unit_rows(a) } -> std::convertible_to<int>;
    { B::units(a) } -> std::convertible_to<int>;
    { B::rows_at(a, 0) } -> std::convertible_to<int>;
    { B::segments(a) } -> std::convertible_to<int>;
    { B::row_bytes(a) } -> std::convertible_to<size_t>;
    { B::stride(a) } -> std::convertible_to<size_t>;
};

template <class B, class A>
concept StripOutputLayout = StripLayout<B, A> || StripPackedLayout<B, A>;

template <class B, class A>
concept StripScoreLayout = requires(const A & a) {
    requires std::same_as<typename B::Element, uint8_t>;
    requires B::kChannels > 0 && B::kChannels % 32 == 0 && B::kBlocks == B::kChannels / 32;
    requires B::kScale > 0 && B::kWidthDiv > 0 && B::kDepth > 0 && B::kRowMult > 0;
    typename B::Constants;
    { B::width(a) } -> std::convertible_to<int>;
    { B::unit_rows(a) } -> std::convertible_to<int>;
    { B::units(a) } -> std::convertible_to<int>;
    { B::rows_at(a, 0) } -> std::convertible_to<int>;
    { B::segments(a) } -> std::convertible_to<int>;
    { B::stride(a) } -> std::convertible_to<size_t>;
};

}
