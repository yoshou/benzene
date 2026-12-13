#pragma once

#include <type_traits>

#include "dsp/primitives/convolution_int8/layout.h"

namespace benzene::primitives::convolution_int8 {

template <Shaped L, bool kSaturatedValue = false>
struct RasterTiles {
    static constexpr bool kSaturated = kSaturatedValue;
    static constexpr int kOutputTiles = L::kRowBlocks;
    static constexpr int kTileStride = L::kKTiles;
    struct Activations : tile::int8::Buffer<kOutputTiles * L::kKTiles> {};
    struct Sums : std::conditional_t<kSaturated, tile::int8::SaturatedBuffer<kOutputTiles * L::kColumnBlocks>,
                                     tile::int8::SumBuffer<kOutputTiles * L::kColumnBlocks>> {};

    template <class A>
        requires Layout<L, A>
    static int units(const A & a) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        return (pixels + L::kTilePixels * L::kRowBlocks - 1) / (L::kTilePixels * L::kRowBlocks);
    }
    template <class A>
        requires Layout<L, A>
    static int output_tiles(const A & a, int unit) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int tiles = (pixels - unit * L::kRowBlocks * L::kTilePixels + L::kTilePixels - 1) / L::kTilePixels;
        return tiles < kOutputTiles ? tiles : kOutputTiles;
    }
    template <class A>
        requires Layout<L, A>
    [[gnu::always_inline]] static bool tile_pixel(const A & a, int block, int row, int & y, int & x) {
        const int width = output_width<L>(a);
        const int pixel = block * L::kTilePixels + (L::kPool ? row / 4 : row);
        if (pixel >= output_height<L>(a) * width) return false;
        y = pixel / width;
        x = pixel % width;
        if constexpr (L::kPool) {
            y = 2 * y + (row % 4) / 2;
            x = 2 * x + row % 2;
        }
        return true;
    }
};

template <Shaped L, bool kSaturatedValue = false>
    requires(L::kStripRows > 0)
struct StripTiles {
    static constexpr bool kSaturated = kSaturatedValue;
    static constexpr int kOutputTiles = L::kStripRows;
    static constexpr int kRowTiles = 3 * L::kChannels / 32;
    static constexpr int kTileStride = kRowTiles;
    struct Activations : tile::int8::Buffer<(kOutputTiles + 2) * kRowTiles> {};
    struct Sums : std::conditional_t<kSaturated, tile::int8::SaturatedBuffer<kOutputTiles * L::kColumnBlocks>,
                                     tile::int8::SumBuffer<kOutputTiles * L::kColumnBlocks>> {};

    template <class A>
        requires InputLayout<L, A>
    static bool usable(const A & a) {
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        return L::width(a) >= 64 && L::width(a) % 4 == 0 && (!L::kPool || L::height(a) % 2 == 0) &&
               reinterpret_cast<uintptr_t>(L::input(a)) % 128 == 0 && row_bytes % 128 == 0;
    }
    template <class A>
        requires InputLayout<L, A>
    static int segments(const A & a) {
        return (L::width(a) + 63) / 64;
    }
    template <class A>
        requires InputLayout<L, A>
    static int units(const A & a) {
        return (L::height(a) + kOutputTiles - 1) / kOutputTiles * segments(a);
    }
    template <class A>
        requires InputLayout<L, A>
    static GridPixel origin(const A & a, int unit) {
        const int count = segments(a);
        GridPixel pixel{unit / count * kOutputTiles, unit % count * 64};
        if (pixel.x > L::width(a) - 64) pixel.x = L::width(a) - 64;
        return pixel;
    }
    template <class A>
        requires InputLayout<L, A>
    static int output_tiles(const A & a, int unit) {
        const int y = origin(a, unit).y;
        return L::height(a) - y < kOutputTiles ? L::height(a) - y : kOutputTiles;
    }
};

}
