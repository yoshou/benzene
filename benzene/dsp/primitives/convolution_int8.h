#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/transpose.h"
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
concept DualCodesLayout = CodesLayout<L, A> && (!L::kPool) && requires(const A & a, int column_block) {
    { L::pooled_maps(a, column_block) } -> std::convertible_to<uint8_t *>;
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

template <class L, class A>
    requires Layout<L, A>
[[gnu::always_inline]] inline int first_input_row(const A & a) {
    if constexpr (requires { L::first_input_row(a); }) {
        return L::first_input_row(a);
    } else {
        return 0;
    }
}

template <class L, class A>
    requires Layout<L, A>
[[gnu::always_inline]] inline int end_input_row(const A & a) {
    if constexpr (requires { L::end_input_row(a); }) {
        return L::end_input_row(a);
    } else {
        return L::height(a);
    }
}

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
        const bool need_even_height = L::kPool || DualCodesLayout<L, A>;
        return L::width(a) >= 64 && L::width(a) % 4 == 0 && (!need_even_height || L::height(a) % 2 == 0) &&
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

template <class A, InputLayout<A> L, Tiling<A> G>
struct Im2col {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kTapTiles = L::kChannels / 32;
    static constexpr size_t kTapVectors = static_cast<size_t>(kTapTiles) * kVectors;
    static constexpr bool kGridRows = L::kStride == 1 ? (L::kChannels == 32 || kPairChannels<L::kChannels>)
                                                      : (L::kStride == 2 && (L::kChannels == 32 || L::kChannels == 64));
    struct Pairs {
        static constexpr int kCount = L::kChannels / 64;
        Vector<uint8_t> v[kCount > 0 ? kCount : 1];
    };

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename G::Activations> activations) {
        if constexpr (StripTiling<G, A>) {
            strip(a, unit.index, activations.data);
        } else {
            row_blocks(a, unit.index, activations.data);
        }
    }

    [[gnu::always_inline]] static Pairs padding_pairs(const A & a) {
        Pairs pairs;
        if constexpr (L::kChannels == 64) {
            const Vector<uint8_t> padding = L::padding(a, 0);
            pairs.v[0] = interleave_halves(select(Mask::first_bytes(64), padding, rotate_right_bytes(padding, 64)));
        } else {
            for (int h = 0; h < L::kChannels / 128; h++) {
                const Vector<uint8_t> padding = L::padding(a, h);
                const VectorPair<uint8_t> both = interleave(padding, padding);
                pairs.v[2 * h] = both.low();
                pairs.v[2 * h + 1] = both.high();
            }
        }
        return pairs;
    }

    [[gnu::always_inline]] static Vector<uint8_t> padding_quad(const A & a) {
        const Vector<uint8_t> padding = L::padding(a, 0);
        const Vector<uint8_t> doubled = interleave_chunks<32>(padding, padding).low();
        return interleave_chunks<64>(doubled, doubled).low();
    }

    [[gnu::always_inline]] static const uint8_t * tap_pixel(const A & a, int y, int x, int tap) {
        int row = L::kStride * y;
        int column = L::kStride * x;
        if constexpr (L::kTaps == 9) {
            row += tap / 3 - 1;
            column += tap % 3 - 1;
            if (row < first_input_row<L>(a) || row >= end_input_row<L>(a) || column < 0 || column >= L::width(a)) {
                return nullptr;
            }
        }
        return L::input(a) + (static_cast<ptrdiff_t>(row) * L::width(a) + column) * L::kChannels;
    }

    [[gnu::always_inline]] static Pairs load_pairs(const uint8_t * __restrict row, int s) {
        Pairs pairs;
        if constexpr (L::kChannels == 64) {
            pairs.v[0] = interleave_halves(vector::load<uint8_t>(row + static_cast<size_t>(s) * 64));
        } else {
#pragma clang loop unroll(full)
            for (int h = 0; h < L::kChannels / 128; h++) {
                const VectorPair<uint8_t> both =
                    interleave(vector::load<uint8_t>(row + static_cast<size_t>(s + 1) * L::kChannels + 128 * h),
                               vector::load<uint8_t>(row + static_cast<size_t>(s) * L::kChannels + 128 * h));
                pairs.v[2 * h] = both.low();
                pairs.v[2 * h + 1] = both.high();
            }
        }
        return pairs;
    }

    [[gnu::always_inline]] static Pairs middle_pairs(const Pairs & first, const Pairs & second) {
        Pairs pairs;
#pragma clang loop unroll(full)
        for (int j = 0; j < Pairs::kCount; j++) {
            pairs.v[j] = interleave_even_lanes(second.v[j], interleave_odd_lanes(first.v[j], first.v[j]));
        }
        return pairs;
    }

    [[gnu::always_inline]] static void store_tap_lines(const Pairs & first, const Pairs & last,
                                                       Vector<uint8_t> * __restrict tap_tiles, int quad) {
#pragma clang loop unroll(full)
        for (int j = 0; j < Pairs::kCount; j++) {
            const VectorPair<uint8_t> lines = interleave_chunks<2>(last.v[j], first.v[j]);
            tap_tiles[static_cast<size_t>(2 * j) * kVectors + quad] = lines.low();
            tap_tiles[static_cast<size_t>(2 * j + 1) * kVectors + quad] = lines.high();
        }
    }

    static void padding_lines(const Pairs & padding, Vector<uint8_t> * __restrict tiles, int taps, int quad,
                                     int quads) {
        for (int tap = 0; tap < taps; tap++) {
            for (int i = 0; i < quads; i++) {
                store_tap_lines(padding, padding, tiles + tap * kTapVectors, quad + i);
            }
        }
    }

    static void row_taps(const uint8_t * __restrict row, int width, int x, int quads, const Pairs & padding,
                                Vector<uint8_t> * __restrict tap_tiles, int quad) {
        Pairs even = load_pairs(row, x);
        Pairs odd = middle_pairs(x >= 2 ? load_pairs(row, x - 2) : padding, even);
        const auto quad_taps = [&] [[gnu::always_inline]] (int i, const Pairs & second, const Pairs & next) {
            const Pairs first_middle = middle_pairs(even, second);
            const Pairs second_middle = middle_pairs(second, next);
            store_tap_lines(odd, first_middle, tap_tiles, quad + i);
            store_tap_lines(even, second, tap_tiles + kTapVectors, quad + i);
            store_tap_lines(first_middle, second_middle, tap_tiles + 2 * kTapVectors, quad + i);
            odd = second_middle;
            even = next;
        };
        for (int i = 0; i + 1 < quads; i++) {
            const int s = x + 4 * i;
            quad_taps(i, load_pairs(row, s + 2), load_pairs(row, s + 4));
        }
        const int s = x + 4 * (quads - 1);
        quad_taps(quads - 1, load_pairs(row, s + 2), s + 4 < width ? load_pairs(row, s + 4) : padding);
    }

    [[gnu::always_inline]] static Vector<uint8_t> line_of_pixels(Vector<uint8_t> pixels) {
        return interleave_halves(interleave_halves(pixels));
    }

    static void row_taps32(const uint8_t * __restrict row, int width, int x, int quads, Vector<uint8_t> padding,
                                  Vector<uint8_t> * __restrict tap_tiles, int quad) {
        Vector<uint8_t> previous = x >= 4 ? vector::load<uint8_t>(row + static_cast<size_t>(x - 4) * 32) : padding;
        Vector<uint8_t> current = vector::load<uint8_t>(row + static_cast<size_t>(x) * 32);
        const auto quad_taps = [&] [[gnu::always_inline]] (int i, Vector<uint8_t> next) {
            tap_tiles[quad + i] = line_of_pixels(slide_down(current, previous, 96));
            tap_tiles[kVectors + quad + i] = line_of_pixels(current);
            tap_tiles[2 * kVectors + quad + i] = line_of_pixels(slide_down(next, current, 32));
            previous = current;
            current = next;
        };
        for (int i = 0; i + 1 < quads; i++)
            quad_taps(i, vector::load<uint8_t>(row + static_cast<size_t>(x + 4 * i + 4) * 32));
        const int s = x + 4 * (quads - 1);
        quad_taps(quads - 1, s + 4 < width ? vector::load<uint8_t>(row + static_cast<size_t>(s + 4) * 32) : padding);
    }

    static void row_taps32_stride2(const uint8_t * __restrict row, int x, int quads, Vector<uint8_t> padding,
                                          Vector<uint8_t> * __restrict tap_tiles, int quad) {
        Vector<uint8_t> previous = x > 0 ? vector::load<uint8_t>(row + static_cast<size_t>(2 * x - 4) * 32) : padding;
        for (int i = 0; i < quads; i++) {
            const size_t s = static_cast<size_t>(2 * (x + 4 * i));
            const VectorPair<uint8_t> dealt =
                deinterleave_chunks<32>(vector::load<uint8_t>(row + (s + 4) * 32), vector::load<uint8_t>(row + s * 32));
            tap_tiles[quad + i] = line_of_pixels(slide_down(dealt.high(), previous, 96));
            tap_tiles[kVectors + quad + i] = line_of_pixels(dealt.low());
            tap_tiles[2 * kVectors + quad + i] = line_of_pixels(dealt.high());
            previous = dealt.high();
        }
    }

    static void row_taps64_stride2(const uint8_t * __restrict row, int x, int quads, const Pairs & padding,
                                          Vector<uint8_t> * __restrict tap_tiles, int quad) {
        const auto pixel_pairs = [&] [[gnu::always_inline]] (size_t k) {
            return vector::load<uint8_t>(row + k * 128);
        };
        Pairs odd = padding;
        if (x > 0) {
            odd.v[0] = interleave_halves(interleave_chunks<64>(pixel_pairs(x - 1), pixel_pairs(x - 2)).high());
        }
        for (int i = 0; i < quads; i++) {
            const size_t k = static_cast<size_t>(x + 4 * i);
            const VectorPair<uint8_t> first = interleave_chunks<64>(pixel_pairs(k + 1), pixel_pairs(k));
            const VectorPair<uint8_t> second = interleave_chunks<64>(pixel_pairs(k + 3), pixel_pairs(k + 2));
            Pairs even0, even1, odd0, odd1;
            even0.v[0] = interleave_halves(first.low());
            even1.v[0] = interleave_halves(second.low());
            odd0.v[0] = interleave_halves(first.high());
            odd1.v[0] = interleave_halves(second.high());
            store_tap_lines(middle_pairs(odd, odd0), middle_pairs(odd0, odd1), tap_tiles, quad + i);
            store_tap_lines(even0, even1, tap_tiles + kTapVectors, quad + i);
            store_tap_lines(odd0, odd1, tap_tiles + 2 * kTapVectors, quad + i);
            odd = odd1;
        }
    }

    static void strip(const A & a, int unit, Vector<uint8_t> * __restrict activations) {
        prefetch_strip(a, unit + runtime::kHvxThreads);
        const auto [y, x] = G::origin(a, unit);
        const int first_row = first_input_row<L>(a);
        const int end_row = end_input_row<L>(a);
        const ptrdiff_t row_bytes = static_cast<ptrdiff_t>(L::width(a)) * L::kChannels;
        if constexpr (L::kChannels == 32) {
            const Vector<uint8_t> padding32 = padding_quad(a);
            const Vector<uint8_t> pad_line = line_of_pixels(padding32);
            for (int k = 0; k < G::kOutputTiles + 2; k++) {
                const int row = y - 1 + k;
                Vector<uint8_t> * row_tiles = activations + static_cast<size_t>(k) * G::kRowTiles * kVectors;
                if (row < first_row || row >= end_row) {
                    for (int tap = 0; tap < 3; tap++) {
                        for (int q = 0; q < 16; q++) row_tiles[static_cast<size_t>(tap) * kVectors + q] = pad_line;
                    }
                } else {
                    row_taps32(L::input(a) + static_cast<ptrdiff_t>(row) * row_bytes, L::width(a), x, 16, padding32,
                               row_tiles, 0);
                }
            }
            return;
        }
        const Pairs padding = padding_pairs(a);
        for (int k = 0; k < G::kOutputTiles + 2; k++) {
            const int row = y - 1 + k;
            Vector<uint8_t> * row_tiles = activations + static_cast<size_t>(k) * G::kRowTiles * kVectors;
            if (row < first_row || row >= end_row) {
                padding_lines(padding, row_tiles, 3, 0, 16);
            } else {
                row_taps(L::input(a) + static_cast<ptrdiff_t>(row) * row_bytes, L::width(a), x, 16, padding, row_tiles,
                         0);
            }
        }
    }

    static void prefetch_strip(const A & a, int unit) {
        if (unit >= G::units(a)) return;
        const auto [y, x] = G::origin(a, unit);
        const int valid_first = first_input_row<L>(a);
        const int valid_end = end_input_row<L>(a);
        const int first_row = y - 1 > valid_first ? y - 1 : valid_first;
        const int end_row = y + G::kOutputTiles + 1 < valid_end ? y + G::kOutputTiles + 1 : valid_end;
        const int first_column = x >= 2 ? x - 2 : 0;
        const int end_column = x + 66 < L::width(a) ? x + 66 : L::width(a);
        const ptrdiff_t row_bytes = static_cast<ptrdiff_t>(L::width(a)) * L::kChannels;
        if (end_row <= first_row) return;
        if (row_bytes > 0xFFFF) {
            vector::prefetch_bytes(L::input(a) + static_cast<ptrdiff_t>(first_row) * row_bytes,
                                   static_cast<size_t>(end_row - first_row) * static_cast<size_t>(row_bytes));
            return;
        }
        vector::prefetch_to_l2(L::input(a) + static_cast<ptrdiff_t>(first_row) * row_bytes +
                                   static_cast<ptrdiff_t>(first_column) * L::kChannels,
                               static_cast<uint32_t>(end_column - first_column) * L::kChannels,
                               static_cast<uint32_t>(row_bytes), static_cast<uint32_t>(end_row - first_row));
    }

    static void row_blocks(const A & a, int unit, Vector<uint8_t> * activations) {
        prefetch(a, unit + runtime::kHvxThreads);
        for (int rb = 0; rb < L::kRowBlocks; rb++) {
            const int block = unit * L::kRowBlocks + rb;
            Vector<uint8_t> * tiles = activations + static_cast<size_t>(rb) * L::kKTiles * kVectors;
            if constexpr (L::kChannels == 1) {
                if (!single_channel_row(a, block, tiles)) single_channel_pixels(a, block, tiles);
            } else if constexpr (PointwiseLayout<L, A>) {
                if (reinterpret_cast<uintptr_t>(L::input(a)) % 128 == 0) {
                    pointwise(a, block, tiles, L::input(a), 0);
                } else {
                    gather(a, block, tiles);
                }
            } else if constexpr (L::kTaps == 9 && L::kPool && kPairChannels<L::kChannels>) {
                if (rows_aligned(a)) {
                    pooled_rows(a, block, tiles);
                } else {
                    gather(a, block, tiles);
                }
            } else if constexpr (L::kTaps == 9 && !L::kPool && kGridRows) {
                if (rows_aligned(a)) {
                    grid_rows(a, block, tiles);
                } else {
                    gather(a, block, tiles);
                }
            } else {
                gather(a, block, tiles);
            }
        }
    }

    static bool rows_aligned(const A & a) {
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        const int columns = output_width<L>(a);
        const bool quads =
            L::kPool ? L::width(a) % 2 == 0 && L::height(a) % 2 == 0
                     : L::width(a) % L::kStride == 0 &&
                           (columns % 4 == 0 || (L::kStride == 1 && kPairChannels<L::kChannels> && columns % 2 == 0));
        return reinterpret_cast<uintptr_t>(L::input(a)) % 128 == 0 && row_bytes % 128 == 0 && quads;
    }

    template <class S>
    static void staged_row_blocks(const A & a, int unit, Vector<uint8_t> * activations, runtime::DmaRing & lane_ring,
                                  uint8_t * slots) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int first_block = unit * L::kRowBlocks;
        int blocks = (pixels + 63) / 64 - first_block;
        blocks = blocks < L::kRowBlocks ? blocks : L::kRowBlocks;
        schedule::Lane lane(lane_ring, schedule::Local<S>{slots}, runtime::DmaBypass::kDestination);
        runtime::DmaRing & ring = lane.ring();
        const auto push = [&](int rb) {
            const int first = (first_block + rb) * 64;
            const int count = pixels - first < 64 ? pixels - first : 64;
            ring.push_contiguous(lane.slot(rb), L::input(a) + static_cast<size_t>(first) * L::kChannels,
                                 static_cast<uint32_t>(count) * L::kChannels);
        };
        for (int rb = 0; rb < blocks && rb < S::kSlots - 1; rb++) push(rb);
        for (int rb = 0; rb < blocks; rb++) {
            ring.pop();
            if (rb + S::kSlots - 1 < blocks) push(rb + S::kSlots - 1);
            pointwise(a, first_block + rb, activations + static_cast<size_t>(rb) * L::kKTiles * kVectors, lane.slot(rb),
                      (first_block + rb) * 64);
        }
    }

    static void pointwise(const A & a, int block, Vector<uint8_t> * __restrict tiles, const uint8_t * __restrict source,
                          int origin) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int first = block * 64;
        int quads = (pixels - first) / 4;
        quads = quads < 0 ? 0 : quads > 16 ? 16 : quads;
        for (int quad = 0; quad < quads; quad++) {
            const int s = first + 4 * quad - origin;
            if constexpr (L::kChannels == 32) {
                tiles[quad] = line_of_pixels(vector::load<uint8_t>(source + static_cast<size_t>(s) * 32));
            } else {
                store_tap_lines(load_pairs(source, s), load_pairs(source, s + 2), tiles, quad);
            }
        }
        if (quads < 16 && first + 4 * quads < pixels) border_quad(a, block, quads++, tiles);
        if constexpr (L::kChannels == 32) {
            for (int quad = quads; quad < 16; quad++) tiles[quad] = Vector<uint8_t>::zero();
        } else {
            if (quads < 16) padding_lines(padding_pairs(a), tiles, 1, quads, 16 - quads);
        }
    }

    static void grid_rows(const A & a, int block, Vector<uint8_t> * __restrict tiles) {
        const int first_row = first_input_row<L>(a);
        const int end_row = end_input_row<L>(a);
        const int width = L::width(a);
        const ptrdiff_t row_bytes = static_cast<ptrdiff_t>(width) * L::kChannels;
        const int columns = output_width<L>(a);
        const int pixels = output_height<L>(a) * columns;
        const Pairs padding = padding_pairs(a);
        Vector<uint8_t> padding32 = Vector<uint8_t>::zero();
        if constexpr (L::kChannels == 32) padding32 = padding_quad(a);
        int quad = 0;
        while (quad < 16) {
            const int pixel = block * 64 + 4 * quad;
            if (pixel >= pixels) {
                for (int q = quad; q < 16; q++) {
                    for (int tap = 0; tap < 9; tap++) {
                        if constexpr (L::kChannels == 32) {
                            tiles[static_cast<size_t>(tap) * kVectors + q] = line_of_pixels(padding32);
                        } else {
                            store_tap_lines(padding, padding, tiles + tap * kTapVectors, q);
                        }
                    }
                }
                return;
            }
            const int y = pixel / columns;
            const int x = pixel - y * columns;
            const int quads = (columns - x) / 4 < 16 - quad ? (columns - x) / 4 : 16 - quad;
            if (quads == 0) {
                border_quad(a, block, quad++, tiles);
                continue;
            }
            for (int dy = 0; dy < 3; dy++) {
                const int row = L::kStride * y + dy - 1;
                Vector<uint8_t> * tap_tiles = tiles + 3 * dy * kTapVectors;
                if (row < first_row || row >= end_row) {
                    for (int i = 0; i < quads; i++) {
                        for (int dx = 0; dx < 3; dx++) {
                            if constexpr (L::kChannels == 32) {
                                tap_tiles[static_cast<size_t>(dx) * kVectors + quad + i] = line_of_pixels(padding32);
                            } else {
                                store_tap_lines(padding, padding, tap_tiles + dx * kTapVectors, quad + i);
                            }
                        }
                    }
                    continue;
                }
                const uint8_t * input_row = L::input(a) + static_cast<ptrdiff_t>(row) * row_bytes;
                if constexpr (L::kStride == 2 && L::kChannels == 32) {
                    row_taps32_stride2(input_row, x, quads, padding32, tap_tiles, quad);
                } else if constexpr (L::kStride == 2) {
                    row_taps64_stride2(input_row, x, quads, padding, tap_tiles, quad);
                } else if constexpr (L::kChannels == 32) {
                    row_taps32(input_row, width, x, quads, padding32, tap_tiles, quad);
                } else {
                    row_taps(input_row, width, x, quads, padding, tap_tiles, quad);
                }
            }
            quad += quads;
        }
    }

    template <bool kRows>
    static void block_taps(const uint8_t * const (&rows)[4], int width, int x, int quads, const Pairs & padding,
                           Vector<uint8_t> * __restrict tiles, int quad) {
        const auto pairs_at = [&] [[gnu::always_inline]] (int m, int s) {
            if constexpr (kRows) {
                return load_pairs(rows[m], s);
            } else {
                return rows[m] != nullptr ? load_pairs(rows[m], s) : padding;
            }
        };
        Pairs even[4];
        Pairs odd[4];
#pragma clang loop unroll(full)
        for (int m = 0; m < 4; m++) {
            even[m] = pairs_at(m, x);
            odd[m] = middle_pairs(x >= 2 ? pairs_at(m, x - 2) : padding, even[m]);
        }
        for (int i = 0; i < quads; i++) {
            const int s = x + 2 * i;
            Pairs next[4];
            Pairs middle[4];
#pragma clang loop unroll(full)
            for (int m = 0; m < 4; m++) {
                next[m] = s + 2 < width ? pairs_at(m, s + 2) : padding;
                middle[m] = middle_pairs(even[m], next[m]);
            }
#pragma clang loop unroll(full)
            for (int dy = 0; dy < 3; dy++) {
                Vector<uint8_t> * tap_tiles = tiles + 3 * dy * kTapVectors;
                store_tap_lines(odd[dy], odd[dy + 1], tap_tiles, quad + i);
                store_tap_lines(even[dy], even[dy + 1], tap_tiles + kTapVectors, quad + i);
                store_tap_lines(middle[dy], middle[dy + 1], tap_tiles + 2 * kTapVectors, quad + i);
            }
#pragma clang loop unroll(full)
            for (int m = 0; m < 4; m++) {
                odd[m] = middle[m];
                even[m] = next[m];
            }
        }
    }

    static void pooled_rows(const A & a, int block, Vector<uint8_t> * __restrict tiles) {
        const int height = L::height(a);
        const int first_row = first_input_row<L>(a);
        const int end_row = end_input_row<L>(a);
        const int width = L::width(a);
        const ptrdiff_t row_bytes = static_cast<ptrdiff_t>(width) * L::kChannels;
        const int columns = width / 2;
        const int pixels = height / 2 * columns;
        const Pairs padding = padding_pairs(a);
        int quad = 0;
        while (quad < 16) {
            const int pixel = block * 16 + quad;
            if (pixel >= pixels) {
                padding_lines(padding, tiles, 9, quad, 16 - quad);
                return;
            }
            const int y = pixel / columns;
            const int x = pixel - y * columns;
            const int quads = columns - x < 16 - quad ? columns - x : 16 - quad;
            const uint8_t * rows[4];
            bool inside = true;
            for (int m = 0; m < 4; m++) {
                const int row = 2 * y - 1 + m;
                rows[m] =
                    row >= first_row && row < end_row ? L::input(a) + static_cast<ptrdiff_t>(row) * row_bytes : nullptr;
                inside = inside && rows[m] != nullptr;
            }
            if (inside) {
                block_taps<true>(rows, width, 2 * x, quads, padding, tiles, quad);
            } else {
                block_taps<false>(rows, width, 2 * x, quads, padding, tiles, quad);
            }
            quad += quads;
        }
    }

    static void prefetch(const A & a, int unit) {
        const int output_columns = output_width<L>(a);
        const int pixels = output_height<L>(a) * output_columns;
        const int first = unit * L::kRowBlocks * L::kTilePixels;
        if (first >= pixels) return;
        const int last =
            (first + L::kRowBlocks * L::kTilePixels < pixels ? first + L::kRowBlocks * L::kTilePixels : pixels) - 1;
        if constexpr (L::kTaps == 1 && L::kStride == 1 && !L::kPool) {
            vector::prefetch_bytes(L::input(a) + static_cast<size_t>(first) * L::kChannels,
                                   static_cast<size_t>(last + 1 - first) * L::kChannels);
            return;
        }
        const int scale = L::kPool ? 2 : L::kStride;
        const int valid_first = first_input_row<L>(a);
        const int valid_end = end_input_row<L>(a);
        int first_row = scale * (first / output_columns) - (L::kTaps == 9 ? 1 : 0);
        int end_row = scale * (last / output_columns) + (L::kPool ? 2 : 1) + (L::kTaps == 9 ? 1 : 0);
        if (first_row < valid_first) first_row = valid_first;
        if (end_row > valid_end) end_row = valid_end;
        if (end_row <= first_row) return;
        const ptrdiff_t row_bytes = static_cast<ptrdiff_t>(L::width(a)) * L::kChannels;
        if (row_bytes > 0xFFFF || end_row - first_row > 0xFF) {
            vector::prefetch_bytes(L::input(a) + static_cast<ptrdiff_t>(first_row) * row_bytes,
                                   static_cast<size_t>(end_row - first_row) * static_cast<size_t>(row_bytes));
            return;
        }
        vector::prefetch_to_l2(L::input(a) + static_cast<ptrdiff_t>(first_row) * row_bytes,
                               static_cast<uint32_t>(row_bytes), static_cast<uint32_t>(row_bytes),
                               static_cast<uint32_t>(end_row - first_row));
    }

    static bool single_channel_row(const A & a, int block, Vector<uint8_t> * tile) {
        const int width = L::width(a);
        const int height = L::height(a);
        const int first_row = first_input_row<L>(a);
        const int end_row = end_input_row<L>(a);
        const long total = static_cast<long>(height) * width;
        const long min_offset = static_cast<long>(first_row) * width;
        const long max_offset = static_cast<long>(end_row) * width;
        const int first = block * 64;
        const int y = first / width;
        const int x = first % width;
        const int n = width - x;
        if (first + 64 > total || (n < 64 && width < 64)) return false;
        const Vector<uint8_t> padding = L::padding(a, 0);
        const auto lane = [](int i) {
            return vector::and_not(Mask::first_bytes_up_to_128(i + 1), Mask::first_bytes(i));
        };
        constexpr int kRowOfTap[9] = {0, 8, 4, 12, 2, 10, 6, 14, 1};
        Vector<uint8_t> rows[16];
#pragma clang loop unroll(full)
        for (int t = 0; t < 16; t++) rows[t] = padding;
#pragma clang loop unroll(full)
        for (int dy = 0; dy < 3; dy++) {
            const int upper = y + dy - 1;
            const bool upper_inside = upper >= first_row && upper < end_row;
            const bool lower_inside = n < 64 && upper + 1 >= first_row && upper + 1 < end_row;
            if (!upper_inside && !lower_inside) continue;
#pragma clang loop unroll(full)
            for (int dx = 0; dx < 3; dx++) {
                const long start = static_cast<long>(upper) * width + x + dx - 1;
                if (start < min_offset || start + 256 > max_offset) return false;
                Vector<uint8_t> taps = vector::load_unaligned<uint8_t>(L::input(a) + start);
                if (!upper_inside) taps = select(Mask::first_bytes(n), padding, taps);
                if (n < 64 && !lower_inside) taps = select(Mask::first_bytes(n), taps, padding);
                if (dx == 0) {
                    if (x == 0) taps = select(lane(0), padding, taps);
                    if (n < 64) taps = select(lane(n), padding, taps);
                } else if (dx == 2 && n <= 64) {
                    taps = select(lane(n - 1), padding, taps);
                }
                rows[kRowOfTap[3 * dy + dx]] = taps;
            }
        }
        Vector<uint8_t> words[8];
#pragma clang loop unroll(full)
        for (int t = 0; t < 8; t++) words[t] = interleave_chunks<4>(rows[t + 8], rows[t]).low();
        Vector<uint8_t> quads[8];
#pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) {
            const VectorPair<uint8_t> both = interleave_chunks<8>(words[t + 4], words[t]);
            quads[t] = both.low();
            quads[t + 4] = both.high();
        }
        Vector<uint8_t> octets[8];
#pragma clang loop unroll(full)
        for (int h = 0; h < 2; h++) {
#pragma clang loop unroll(full)
            for (int t = 0; t < 2; t++) {
                const VectorPair<uint8_t> both = interleave_chunks<16>(quads[4 * h + t + 2], quads[4 * h + t]);
                octets[4 * h + t] = both.low();
                octets[4 * h + t + 2] = both.high();
            }
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            const VectorPair<uint8_t> both = interleave_chunks<32>(octets[2 * i + 1], octets[2 * i]);
            tile[4 * i] = both.low();
            tile[4 * i + 1] = rotate_right_bytes(both.low(), 64);
            tile[4 * i + 2] = both.high();
            tile[4 * i + 3] = rotate_right_bytes(both.high(), 64);
        }
        return true;
    }

    static void single_channel_pixels(const A & a, int block, Vector<uint8_t> * tile) {
        alignas(128) uint8_t bytes[2048] = {};
        const auto padding = static_cast<uint8_t>(vector::extract_word(L::padding(a, 0), 0) & 0xFF);
        for (int row = 0; row < 64; row++) {
            int y;
            int x;
            if (!RasterTiles<L>::tile_pixel(a, block, row, y, x)) continue;
            for (int tap = 0; tap < 9; tap++) {
                const uint8_t * source = tap_pixel(a, y, x, tap);
                bytes[(row / 4) * 128 + tap * 4 + row % 4] = source != nullptr ? *source : padding;
            }
        }
        for (int line = 0; line < 16; line++) tile[line] = vector::load<uint8_t>(bytes + 128 * line);
    }

    template <bool kAligned>
    [[gnu::always_inline]] static void load_quad(const uint8_t * const (&p)[4], int g, Vector<uint8_t> (&v)[4]) {
        if constexpr (kAligned) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) v[r] = vector::load<uint8_t>(p[r] + 128 * g);
        } else if constexpr (L::kChannels >= 128 || L::kStride == 2) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) v[r] = vector::load_unaligned<uint8_t>(p[r] + 128 * g);
        } else {
            v[0] = vector::load_unaligned<uint8_t>(p[0]);
            v[2] = vector::load_unaligned<uint8_t>(p[2]);
            v[1] = rotate_right_bytes(v[0], L::kChannels);
            v[3] = rotate_right_bytes(v[2], L::kChannels);
        }
    }

    [[gnu::always_inline]] static void store_lines(const Vector<uint8_t> (&v)[4], Vector<uint8_t> * tiles, int tap,
                                                   int g, int quad) {
        constexpr int kTapTiles = L::kChannels / 32;
        Vector<uint8_t> lines[4];
        interleave_four(v[0], v[1], v[2], v[3], lines);
#pragma clang loop unroll(full)
        for (int n = 0; n < 4; n++) {
            if (4 * g + n < kTapTiles)
                tiles[static_cast<size_t>(tap * kTapTiles + 4 * g + n) * kVectors + quad] = lines[n];
        }
    }

    static void gather(const A & a, int block, Vector<uint8_t> * tiles) {
        if constexpr (L::kChannels >= 128) {
            const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
            if (reinterpret_cast<uintptr_t>(L::input(a)) % 128 == 0 && row_bytes % 128 == 0) {
                gather_from<true>(a, block, tiles);
                return;
            }
        }
        gather_from<false>(a, block, tiles);
    }

    template <bool kAligned>
    static void gather_from(const A & a, int block, Vector<uint8_t> * tiles) {
        constexpr int kGroups = (L::kChannels / 32 + 3) / 4;
        const int first_row = first_input_row<L>(a);
        const int end_row = end_input_row<L>(a);
        const int width = L::width(a);
        const size_t row_bytes = static_cast<size_t>(width) * L::kChannels;
        const int output_columns = output_width<L>(a);
        const int pixels = output_height<L>(a) * output_columns;
        for (int quad = 0; quad < 16; quad++) {
            const int pixel = block * L::kTilePixels + (L::kPool ? quad : 4 * quad);
            if (pixel >= pixels) {
                const Vector<uint8_t> padding = L::padding(a, 0);
                for (int tap = 0; tap < L::kTaps; tap++) {
                    for (int n = 0; n < L::kChannels / 32; n++) {
                        tiles[static_cast<size_t>(tap * (L::kChannels / 32) + n) * kVectors + quad] = padding;
                    }
                }
                continue;
            }
            int y = pixel / output_columns;
            int x = pixel % output_columns;
            if constexpr (L::kPool) {
                y *= 2;
                x *= 2;
            }
            const int center_row = L::kStride * y;
            const int center_column = L::kStride * x;
            const int last_column = center_column + (L::kPool ? 1 : 3 * L::kStride);
            const int last_row = center_row + (L::kPool ? 1 : 0);
            const bool interior = L::kTaps == 1 || (center_row - 1 >= first_row && last_row + 1 < end_row &&
                                                    center_column >= 1 && last_column + 1 < width);
            if (!interior) {
                border_quad(a, block, quad, tiles);
                continue;
            }
            const uint8_t * center = L::input(a) + static_cast<size_t>(center_row) * row_bytes +
                                     static_cast<size_t>(center_column) * L::kChannels;
            if constexpr (L::kTaps == 9 && L::kStride == 1 && !L::kPool) {
#pragma clang loop unroll(full)
                for (int dy = 0; dy < 3; dy++) {
                    const uint8_t * left = center + (dy - 1) * static_cast<ptrdiff_t>(row_bytes) - L::kChannels;
#pragma clang loop unroll(full)
                    for (int g = 0; g < kGroups; g++) {
                        Vector<uint8_t> pixels[6];
                        if constexpr (kAligned) {
#pragma clang loop unroll(full)
                            for (int i = 0; i < 6; i++)
                                pixels[i] = vector::load<uint8_t>(left + i * L::kChannels + 128 * g);
                        } else if constexpr (L::kChannels >= 128) {
#pragma clang loop unroll(full)
                            for (int i = 0; i < 6; i++) {
                                pixels[i] = vector::load_unaligned<uint8_t>(left + i * L::kChannels + 128 * g);
                            }
                        } else {
#pragma clang loop unroll(full)
                            for (int i = 0; i < 6; i += 2) {
                                pixels[i] = vector::load_unaligned<uint8_t>(left + i * L::kChannels);
                                pixels[i + 1] = rotate_right_bytes(pixels[i], L::kChannels);
                            }
                        }
#pragma clang loop unroll(full)
                        for (int dx = 0; dx < 3; dx++) {
                            const Vector<uint8_t> v[4] = {pixels[dx], pixels[dx + 1], pixels[dx + 2], pixels[dx + 3]};
                            store_lines(v, tiles, 3 * dy + dx, g, quad);
                        }
                    }
                }
                continue;
            }
#pragma clang loop unroll(full)
            for (int tap = 0; tap < L::kTaps; tap++) {
                const uint8_t * base = center;
                if constexpr (L::kTaps == 9) {
                    base += (tap / 3 - 1) * static_cast<ptrdiff_t>(row_bytes) + (tap % 3 - 1) * L::kChannels;
                }
                const uint8_t * p[4];
                if constexpr (L::kPool) {
                    p[0] = base;
                    p[1] = base + L::kChannels;
                    p[2] = base + row_bytes;
                    p[3] = base + row_bytes + L::kChannels;
                } else {
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) p[r] = base + static_cast<size_t>(r) * L::kStride * L::kChannels;
                }
#pragma clang loop unroll(full)
                for (int g = 0; g < kGroups; g++) {
                    Vector<uint8_t> v[4];
                    load_quad<kAligned>(p, g, v);
                    store_lines(v, tiles, tap, g, quad);
                }
            }
        }
    }

    static void border_quad(const A & a, int block, int quad, Vector<uint8_t> * tiles) {
        constexpr int kGroups = (L::kChannels / 32 + 3) / 4;
        Vector<uint8_t> padding[kGroups];
        for (int g = 0; g < kGroups; g++) padding[g] = L::padding(a, g);
        int ys[4];
        int xs[4];
        bool valid[4];
        for (int r = 0; r < 4; r++) valid[r] = RasterTiles<L>::tile_pixel(a, block, 4 * quad + r, ys[r], xs[r]);
        for (int tap = 0; tap < L::kTaps; tap++) {
            const uint8_t * sources[4];
            for (int r = 0; r < 4; r++) sources[r] = valid[r] ? tap_pixel(a, ys[r], xs[r], tap) : nullptr;
            for (int g = 0; g < kGroups; g++) {
                Vector<uint8_t> v[4];
                for (int r = 0; r < 4; r++) {
                    v[r] = sources[r] != nullptr ? vector::load_unaligned<uint8_t>(sources[r] + 128 * g) : padding[g];
                }
                store_lines(v, tiles, tap, g, quad);
            }
        }
    }
};

template <class A, PointwiseLayout<A> L, Tiling<A> G>
struct StagedIm2col : Im2col<A, L, G> {
    struct StageSlots : schedule::LaneSlots<kStageBytes<L>, schedule::kLaneSlots> {};

    static void run(const A & a, schedule::Unit unit, schedule::Local<schedule::LaneRing> lane_ring,
                    schedule::Local<StageSlots> slots, schedule::Out<typename G::Activations> activations) {
        Im2col<A, L, G>::template staged_row_blocks<StageSlots>(a, unit.index, activations.data, *lane_ring.data,
                                                                slots.data);
    }
};

template <class A, Layout<A> L, Tiling<A> G>
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct Weights
        : schedule::Weights<static_cast<size_t>(L::kColumnBlocks) * L::kColumnBlockBytes, runtime::DmaBypass::kBoth> {
        static const uint8_t * source(const A & a) { return L::stream(a); }
    };

    static void run(const A & a, schedule::Unit unit, schedule::In<typename G::Activations> activations,
                    schedule::Resident<Weights> weights, schedule::Out<typename G::Sums> sums) {
        if constexpr (G::kSaturated) {
            if (unit.index == 0) {
                auto * vtcm_weights = const_cast<uint8_t *>(weights.data);
                for (int cb = 0; cb < L::kColumnBlocks; cb++) {
                    tile::int8::build_saturated_block(vtcm_weights + static_cast<size_t>(cb) * L::kColumnBlockBytes +
                                                      static_cast<size_t>(L::kKTiles) * kBytes);
                }
            }
        }
        tile::clear_integer_accumulator();
        const int per_load = tile::tiles_per_load(L::kKTiles);
        const int output_tiles = G::output_tiles(a, unit.index);
        for (int t = 0; t < output_tiles; t++) {
            const auto * tiles =
                reinterpret_cast<const uint8_t *>(activations.data) + static_cast<size_t>(t) * G::kTileStride * kBytes;
            for (int cb = 0; cb < L::kColumnBlocks; cb++) {
                const uint8_t * column = weights.data + static_cast<size_t>(cb) * L::kColumnBlockBytes;
                for (int first = 0; first < L::kKTiles; first += per_load) {
                    const int count = L::kKTiles - first < per_load ? L::kKTiles - first : per_load;
                    tile::multiply_uint8_int8_deep_weights(tiles + static_cast<size_t>(first) * kBytes,
                                                           column + static_cast<size_t>(first) * kBytes,
                                                           static_cast<uint32_t>(count) * kBytes - 1);
                }
                if constexpr (G::kSaturated) {
                    tile::load_output_block(column + static_cast<size_t>(L::kKTiles) * kBytes);
                    tile::store_uint8_saturated(reinterpret_cast<uint8_t *>(sums.data) +
                                                (static_cast<size_t>(t) * L::kColumnBlocks + cb) * kBytes);
                } else {
                    tile::int8::store_int32_as_uint8_slices(
                        reinterpret_cast<uint8_t *>(sums.data) +
                            (static_cast<size_t>(t) * L::kColumnBlocks + cb) * 4 * kBytes,
                        column + static_cast<size_t>(L::kKTiles) * kBytes);
                }
            }
        }
    }
};

template <Shaped L>
[[gnu::always_inline]] inline const float * stream_constants(const uint8_t * stream, int cb) {
    return reinterpret_cast<const float *>(stream + static_cast<size_t>(cb) * L::kColumnBlockBytes +
                                           static_cast<size_t>(L::kKTiles) * kBytes + 1024);
}

enum class StoreLayout : uint8_t { kWhole, kHalves, kMasked };

template <int kColumnBlocks, StoreLayout kLayout>
[[gnu::always_inline]] inline void store_pixels(const Vector<uint8_t> (&codes)[kColumnBlocks], uint8_t * const * maps,
                                                int stride, size_t pixel) {
    if constexpr (kLayout == StoreLayout::kWhole && kColumnBlocks == 1) {
        vector::store(maps[0] + pixel * 32, codes[0]);
    } else if constexpr (kLayout == StoreLayout::kWhole && kColumnBlocks == 2) {
        const VectorPair<uint8_t> pixels = interleave_chunks<32>(codes[1], codes[0]);
        vector::store(maps[0] + pixel * 64, pixels.low());
        vector::store(maps[0] + pixel * 64 + 128, pixels.high());
    } else if constexpr (kLayout == StoreLayout::kWhole) {
#pragma clang loop unroll(full)
        for (int g = 0; g < kColumnBlocks; g += 4) {
            const VectorPair<uint8_t> a = interleave_chunks<32>(codes[g + 1], codes[g]);
            const VectorPair<uint8_t> b = interleave_chunks<32>(codes[g + 3], codes[g + 2]);
            const VectorPair<uint8_t> first = interleave_chunks<64>(b.low(), a.low());
            const VectorPair<uint8_t> second = interleave_chunks<64>(b.high(), a.high());
            vector::store(maps[g] + pixel * stride, first.low());
            vector::store(maps[g] + (pixel + 1) * stride, first.high());
            vector::store(maps[g] + (pixel + 2) * stride, second.low());
            vector::store(maps[g] + (pixel + 3) * stride, second.high());
        }
    } else if constexpr (kLayout == StoreLayout::kHalves) {
        const VectorPair<uint8_t> doubled = interleave_chunks<32>(codes[0], codes[0]);
        const Mask halves = Mask::first_bytes(32) | (Mask::first_bytes(96) & !Mask::first_bytes(64));
        store_masked(maps[0] + pixel * 64, halves, doubled.low());
        store_masked(maps[0] + pixel * 64 + 128, halves, doubled.high());
    } else {
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            for (int r = 0; r < 4; r++) {
                const auto address = reinterpret_cast<uintptr_t>(maps[cb] + (pixel + r) * stride);
                const int offset = static_cast<int>(address & 127);
                store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}),
                             Mask::first_bytes_up_to_128(offset + 32) & !Mask::first_bytes(offset),
                             rotate_right_bytes(codes[cb], (32 * r - offset) & 127));
            }
        }
    }
}

template <class A, CodesLayout<A> L, Tiling<A> G, Requantization<A> R>
struct WriteCodes {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kColumnBlocks = L::kColumnBlocks;
    using Constants = typename R::Constants;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename G::Sums> sums) {
        Constants constants[kColumnBlocks];
        uint8_t * maps[kColumnBlocks];
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            if constexpr (!G::kSaturated) R::prepare(a, cb, constants[cb]);
            maps[cb] = L::maps(a, cb);
        }
        const int stride = L::map_stride(a);
        if constexpr (DualCodesLayout<L, A> && StripTiling<G, A>) {
            uint8_t * pooled_maps[kColumnBlocks];
            for (int cb = 0; cb < kColumnBlocks; cb++) pooled_maps[cb] = L::pooled_maps(a, cb);
            if (store_layout(maps, stride) == StoreLayout::kWhole &&
                store_layout(pooled_maps, stride) == StoreLayout::kWhole) {
                write_dual<StoreLayout::kWhole, StoreLayout::kWhole>(a, unit.index, sums.data, constants, maps,
                                                                     pooled_maps, stride);
            } else {
                write_dual<StoreLayout::kMasked, StoreLayout::kMasked>(a, unit.index, sums.data, constants, maps,
                                                                       pooled_maps, stride);
            }
            return;
        }
        bool increasing = !G::kSaturated && L::kPool;
        for (int cb = 0; cb < kColumnBlocks && increasing; cb++) increasing = R::increasing(constants[cb]);
        switch (store_layout(maps, stride)) {
            case StoreLayout::kWhole:
                if (increasing) {
                    write<StoreLayout::kWhole, true>(a, unit.index, sums.data, constants, maps, stride);
                } else {
                    write<StoreLayout::kWhole, false>(a, unit.index, sums.data, constants, maps, stride);
                }
                break;
            case StoreLayout::kHalves:
                write<StoreLayout::kHalves, false>(a, unit.index, sums.data, constants, maps, stride);
                break;
            case StoreLayout::kMasked:
                write<StoreLayout::kMasked, false>(a, unit.index, sums.data, constants, maps, stride);
                break;
        }
    }

    static constexpr int kGroup = kColumnBlocks < 4 ? kColumnBlocks : 4;

    static StoreLayout store_layout(uint8_t * const (&maps)[kColumnBlocks], int stride) {
        if (kColumnBlocks == 1 && stride == 64 && reinterpret_cast<uintptr_t>(maps[0]) % 128 == 0) {
            return StoreLayout::kHalves;
        }
        if (kColumnBlocks % kGroup != 0 || (kGroup < 4 ? stride != 32 * kGroup : stride % 128 != 0)) {
            return StoreLayout::kMasked;
        }
        for (int g = 0; g < kColumnBlocks; g += kGroup) {
            if (reinterpret_cast<uintptr_t>(maps[g]) % 128 != 0) return StoreLayout::kMasked;
            for (int i = 1; i < kGroup; i++) {
                if (maps[g + i] != maps[g] + 32 * i) return StoreLayout::kMasked;
            }
        }
        return StoreLayout::kWhole;
    }

    template <StoreLayout kLayout, class StepCodes, class StepPixel>
    [[gnu::always_inline]] static void steps(int count, int last, StepCodes step_codes, StepPixel step_pixel,
                                             uint8_t * const (&maps)[kColumnBlocks], int stride) {
        const int whole = last < 4 ? count - 1 : count;
        int step = 0;
        for (; step + 1 < whole; step += 2) {
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb += kGroup) {
                Vector<uint8_t> codes[2][kGroup];
                step_codes(step, cb, codes[0]);
                step_codes(step + 1, cb, codes[1]);
                store_pixels<kGroup, kLayout>(codes[0], maps + cb, stride, step_pixel(step));
                store_pixels<kGroup, kLayout>(codes[1], maps + cb, stride, step_pixel(step + 1));
            }
        }
        if (step < whole) {
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb += kGroup) {
                Vector<uint8_t> codes[kGroup];
                step_codes(step, cb, codes);
                store_pixels<kGroup, kLayout>(codes, maps + cb, stride, step_pixel(step));
            }
            step++;
        }
        if (step < count) {
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb += kGroup) {
                Vector<uint8_t> codes[kGroup];
                step_codes(step, cb, codes);
                store_first_pixels(codes, maps + cb, stride, step_pixel(step), last);
            }
        }
    }

    [[gnu::always_inline]] static void store_first_pixels(const Vector<uint8_t> (&codes)[kGroup],
                                                          uint8_t * const * maps, int stride, size_t pixel, int count) {
        for (int i = 0; i < kGroup; i++) {
            for (int r = 0; r < count; r++) {
                const auto address = reinterpret_cast<uintptr_t>(maps[i] + (pixel + r) * stride);
                const int offset = static_cast<int>(address & 127);
                store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}),
                             Mask::first_bytes_up_to_128(offset + 32) & !Mask::first_bytes(offset),
                             rotate_right_bytes(codes[i], (32 * r - offset) & 127));
            }
        }
    }

    [[gnu::always_inline]] static Vector<uint8_t> quad_codes(const Vector<uint8_t> * __restrict slices, int quad,
                                                             const Constants & constants) {
        if constexpr (G::kSaturated) {
            return tile::int8::unpack_saturated_quad(slices[quad]);
        } else {
            Vector<float> rows[4];
            quad_sums(slices, quad, rows);
            R::codes(constants, rows);
            return codes_of_rows(rows);
        }
    }

    template <bool kIncreasing>
    [[gnu::always_inline]] static Vector<uint8_t> pooled_codes(const Vector<uint8_t> * __restrict (&slices)[2],
                                                               const int (&quads)[2], const Constants & constants) {
        if constexpr (G::kSaturated) {
            return tile::int8::unpack_saturated_pooled_strip(slices[0][quads[0]], slices[0][quads[1]],
                                                             slices[1][quads[0]], slices[1][quads[1]]);
        } else {
            Vector<float> rows[4];
#pragma clang loop unroll(full)
            for (int h = 0; h < 2; h++) {
                if constexpr (kIncreasing) {
                    Vector<int32_t> top[4];
                    Vector<int32_t> bottom[4];
                    tile::int8::load_int32_row_quad(slices[0], quads[h], top);
                    tile::int8::load_int32_row_quad(slices[1], quads[h], bottom);
                    rows[2 * h] = to_float(max(max(top[0], top[1]), max(bottom[0], bottom[1])));
                    rows[2 * h + 1] = to_float(max(max(top[2], top[3]), max(bottom[2], bottom[3])));
                } else {
                    Vector<float> top[4];
                    Vector<float> bottom[4];
                    quad_sums(slices[0], quads[h], top);
                    quad_sums(slices[1], quads[h], bottom);
                    R::codes(constants, top);
                    R::codes(constants, bottom);
                    rows[2 * h] = max(max(top[0], top[1]), max(bottom[0], bottom[1]));
                    rows[2 * h + 1] = max(max(top[2], top[3]), max(bottom[2], bottom[3]));
                }
            }
            if constexpr (kIncreasing) R::codes(constants, rows);
            return codes_of_rows(rows);
        }
    }

    template <StoreLayout kLayout, StoreLayout kPoolLayout>
    static void write_dual(const A & a, int unit, const Vector<uint8_t> * __restrict sums,
                           const Constants (&constants)[kColumnBlocks], uint8_t * const (&maps)[kColumnBlocks],
                           uint8_t * const (&pooled_maps)[kColumnBlocks], int stride)
        requires(DualCodesLayout<L, A> && StripTiling<G, A>)
    {
        constexpr size_t kBlockSums = (G::kSaturated ? 1 : 4) * kVectors;
        constexpr size_t kTileSums = static_cast<size_t>(kColumnBlocks) * kBlockSums;
        const GridPixel origin = G::origin(a, unit);
        const int y = origin.y;
        const int x = origin.x;
        const int rows = G::output_tiles(a, unit);
        const int width = L::width(a);
        const int pooled_width = width / 2;
        for (int p = 0; p < rows / 2; p++) {
            const Vector<uint8_t> * __restrict top_tile = sums + static_cast<size_t>(2 * p) * kTileSums;
            const Vector<uint8_t> * __restrict bottom_tile = sums + static_cast<size_t>(2 * p + 1) * kTileSums;
            const size_t top_row = static_cast<size_t>(y + 2 * p) * width + x;
            const size_t bottom_row = static_cast<size_t>(y + 2 * p + 1) * width + x;
            const size_t pooled_row = static_cast<size_t>(y / 2 + p) * pooled_width + x / 2;
            for (int k = 0; k < 8; k++) {
#pragma clang loop unroll(full)
                for (int cb = 0; cb < kColumnBlocks; cb += kGroup) {
                    Vector<uint8_t> top0[kGroup];
                    Vector<uint8_t> top1[kGroup];
                    Vector<uint8_t> bottom0[kGroup];
                    Vector<uint8_t> bottom1[kGroup];
                    Vector<uint8_t> pooled[kGroup];
#pragma clang loop unroll(full)
                    for (int i = 0; i < kGroup; i++) {
                        const Vector<uint8_t> * __restrict top_slices = top_tile + (cb + i) * kBlockSums;
                        const Vector<uint8_t> * __restrict bottom_slices = bottom_tile + (cb + i) * kBlockSums;
                        top0[i] = quad_codes(top_slices, 2 * k, constants[cb + i]);
                        top1[i] = quad_codes(top_slices, 2 * k + 1, constants[cb + i]);
                        bottom0[i] = quad_codes(bottom_slices, 2 * k, constants[cb + i]);
                        bottom1[i] = quad_codes(bottom_slices, 2 * k + 1, constants[cb + i]);
                        const VectorPair<uint8_t> pair =
                            deinterleave_chunks<32>(max(top1[i], bottom1[i]), max(top0[i], bottom0[i]));
                        pooled[i] = max(pair.low(), pair.high());
                    }
                    store_pixels<kGroup, kLayout>(top0, maps + cb, stride, top_row + 8 * k);
                    store_pixels<kGroup, kLayout>(top1, maps + cb, stride, top_row + 8 * k + 4);
                    store_pixels<kGroup, kLayout>(bottom0, maps + cb, stride, bottom_row + 8 * k);
                    store_pixels<kGroup, kLayout>(bottom1, maps + cb, stride, bottom_row + 8 * k + 4);
                    store_pixels<kGroup, kPoolLayout>(pooled, pooled_maps + cb, stride, pooled_row + 4 * k);
                }
            }
        }
    }

    template <StoreLayout kLayout, bool kIncreasing>
    static void write(const A & a, int unit, const Vector<uint8_t> * __restrict sums,
                      const Constants (&constants)[kColumnBlocks], uint8_t * const (&maps)[kColumnBlocks], int stride) {
        constexpr size_t kBlockSums = (G::kSaturated ? 1 : 4) * kVectors;
        constexpr size_t kTileSums = static_cast<size_t>(kColumnBlocks) * kBlockSums;
        if constexpr (StripTiling<G, A>) {
            const GridPixel origin = G::origin(a, unit);
            const int y = origin.y;
            const int x = origin.x;
            const int rows = G::output_tiles(a, unit);
            const int width = L::width(a);
            if constexpr (L::kPool) {
                const auto step_codes = [&] [[gnu::always_inline]] (int step, int first_cb,
                                                                    Vector<uint8_t>(&codes)[kGroup]) {
                    const int p = step / 8;
                    const int k = step % 8;
#pragma clang loop unroll(full)
                    for (int i = 0; i < kGroup; i++) {
                        const int cb = first_cb + i;
                        const Vector<uint8_t> * __restrict slices[2] = {
                            sums + static_cast<size_t>(2 * p) * kTileSums + cb * kBlockSums,
                            sums + static_cast<size_t>(2 * p + 1) * kTileSums + cb * kBlockSums};
                        const int quads[2] = {2 * k, 2 * k + 1};
                        codes[i] = pooled_codes<kIncreasing>(slices, quads, constants[cb]);
                    }
                };
                const auto step_pixel = [&] [[gnu::always_inline]] (int step) {
                    return static_cast<size_t>(y / 2 + step / 8) * (width / 2) + x / 2 + 4 * (step % 8);
                };
                steps<kLayout>(rows / 2 * 8, 4, step_codes, step_pixel, maps, stride);
            } else {
                const auto step_codes = [&] [[gnu::always_inline]] (int step, int first_cb,
                                                                    Vector<uint8_t>(&codes)[kGroup]) {
#pragma clang loop unroll(full)
                    for (int i = 0; i < kGroup; i++) {
                        const int cb = first_cb + i;
                        codes[i] = quad_codes(sums + static_cast<size_t>(step / 16) * kTileSums + cb * kBlockSums,
                                              step % 16, constants[cb]);
                    }
                };
                const auto step_pixel = [&] [[gnu::always_inline]] (int step) {
                    return static_cast<size_t>(y + step / 16) * width + x + 4 * (step % 16);
                };
                steps<kLayout>(rows * 16, 4, step_codes, step_pixel, maps, stride);
            }
        } else {
            constexpr int kTileSteps = L::kPool ? 4 : 16;
            const int pixels = output_height<L>(a) * output_width<L>(a);
            const int first = unit * L::kRowBlocks * L::kTilePixels;
            int count = (pixels - first + 3) / 4;
            count = count > L::kRowBlocks * kTileSteps ? L::kRowBlocks * kTileSteps : count;
            const int left = pixels - first - 4 * (count - 1);
            const auto step_codes = [&] [[gnu::always_inline]] (int step, int first_cb,
                                                                Vector<uint8_t>(&codes)[kGroup]) {
                const Vector<uint8_t> * __restrict tile_sums =
                    sums + static_cast<size_t>(step / kTileSteps) * kTileSums;
                const int in_tile = step % kTileSteps;
#pragma clang loop unroll(full)
                for (int i = 0; i < kGroup; i++) {
                    const int cb = first_cb + i;
                    const Vector<uint8_t> * __restrict slices = tile_sums + cb * kBlockSums;
                    if constexpr (L::kPool) {
                        if constexpr (G::kSaturated) {
                            codes[i] = tile::int8::unpack_saturated_pooled_raster(slices, 4 * in_tile);
                        } else {
                            Vector<float> rows[4];
#pragma clang loop unroll(full)
                            for (int j = 0; j < 4; j++) {
                                if constexpr (kIncreasing) {
                                    Vector<int32_t> block[4];
                                    tile::int8::load_int32_row_quad(slices, 4 * in_tile + j, block);
                                    rows[j] = to_float(max(max(block[0], block[1]), max(block[2], block[3])));
                                } else {
                                    Vector<float> block[4];
                                    quad_sums(slices, 4 * in_tile + j, block);
                                    R::codes(constants[cb], block);
                                    rows[j] = max(max(block[0], block[1]), max(block[2], block[3]));
                                }
                            }
                            if constexpr (kIncreasing) R::codes(constants[cb], rows);
                            codes[i] = codes_of_rows(rows);
                        }
                    } else {
                        codes[i] = quad_codes(slices, in_tile, constants[cb]);
                    }
                }
            };
            const auto step_pixel = [&] [[gnu::always_inline]] (int step) {
                return static_cast<size_t>(first + 4 * step);
            };
            steps<kLayout>(count, left < 4 ? left : 4, step_codes, step_pixel, maps, stride);
        }
    }
};

template <Shaped L>
struct LinearCodes {
    struct Constants {
        Vector<float> m;
        Vector<float> b;
    };
    template <class A>
        requires Layout<L, A>
    static void prepare(const A & a, int cb, Constants & c) {
        const float * line = stream_constants<L>(L::stream(a), cb);
        c.m = column_order(line);
        c.b = column_order(line + 128);
    }
    [[gnu::always_inline]] static void codes(const Constants & c, Vector<float> (&rows)[4]) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) rows[r] = rows[r] * c.m + c.b;
    }
    static bool increasing(const Constants & c) {
        alignas(128) float m[32];
        vector::store(m, c.m);
        for (int i = 0; i < 32; i++) {
            if (!(m[i] > 0.0f)) return false;
        }
        return true;
    }
    [[gnu::always_inline]] static Vector<float> column_order(const float * line) {
        const Vector<float> * v = vector::vectors(line);
        return deinterleave(deinterleave(v[3], v[2]).low(), deinterleave(v[1], v[0]).low()).low();
    }
};

template <Shaped L>
struct OverriddenCodes : LinearCodes<L> {
    template <class A>
        requires OverriddenLayout<L, A>
    static void prepare(const A & a, int cb, typename LinearCodes<L>::Constants & c) {
        c.m = vector::load(L::multipliers(a) + 32 * cb);
        c.b = vector::load(L::biases(a) + 32 * cb);
    }
};

template <Shaped L>
struct SeluCodes {
    using Constants = vector::SeluConstants;
    template <class A>
        requires SeluLayout<L, A>
    static void prepare(const A & a, int cb, Constants & c) {
        const float * selu = L::selu(a) + 32 * cb;
        const auto row = [&](int k) { return vector::load(selu + static_cast<size_t>(k) * L::kColumns); };
        c.positive_scale = row(0);
        c.positive_offset = row(1);
        c.exponent_scale = row(2);
        c.exponent_offset = row(3);
        c.negative_offset = row(4);
        for (int k = 0; k < 5; k++) c.exponential[k] = row(5 + k);
    }
    [[gnu::always_inline]] static void codes(const Constants & c, Vector<float> (&rows)[4]) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) rows[r] = vector::selu_requantize(rows[r], c);
    }
    static bool increasing(const Constants &) { return false; }
};

template <class A, RowsLayout<A> L, Tiling<A> G>
    requires(!StripTiling<G, A> && !G::kSaturated)
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kColumnBlocks = L::kColumnBlocks;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename G::Sums> sums) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int columns = L::out_columns(a);
        const int stride = L::out_stride(a);
        float * const out = L::out(a);
        Vector<float> scales[kColumnBlocks];
        Vector<float> biases[kColumnBlocks];
        Mask kept[kColumnBlocks];
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            const Vector<float> * constants = vector::vectors(stream_constants<L>(L::stream(a), cb));
            scales[cb] = constants[0];
            biases[cb] = constants[1];
            const int count = columns - 32 * cb;
            kept[cb] = count >= 32 ? Mask::uniform(true) : Mask::first_bytes(count > 0 ? 4 * count : 0);
        }
        const int blocks = (columns + 31) / 32 < kColumnBlocks ? (columns + 31) / 32 : kColumnBlocks;
        const int first = unit.index * L::kRowBlocks * 64;
        int steps = (pixels - first + 3) / 4;
        steps = steps > L::kRowBlocks * 16 ? L::kRowBlocks * 16 : steps;
        const int left = pixels - first - 4 * (steps - 1);
        const int last_rows = left < 4 ? left : 4;
        if (stride == 8 && columns == 8) {
            for (int step = 0; step < steps; step++) {
                Vector<float> rows[4];
                quad_sums(sums.data + static_cast<size_t>(step / 16) * kColumnBlocks * 4 * kVectors, step % 16, rows);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) rows[r] = rows[r] * scales[0] + biases[0];
                const Vector<float> low = interleave_chunks<32>(rows[1], rows[0]).low();
                const Vector<float> high = interleave_chunks<32>(rows[3], rows[2]).low();
                const Vector<float> quad = interleave_chunks<64>(high, low).low();
                float * at = out + static_cast<size_t>(first + 4 * step) * 8;
                if (step + 1 < steps || last_rows == 4) {
                    vector::store(at, quad);
                } else {
                    store_masked(at, Mask::first_bytes(32 * last_rows), quad);
                }
            }
            return;
        }
        const auto step_rows = [&]<bool kWhole> [[gnu::always_inline]] (int step, int count) {
            const Vector<uint8_t> * __restrict tile_sums =
                sums.data + static_cast<size_t>(step / 16) * kColumnBlocks * 4 * kVectors;
            float * pixel_rows = out + static_cast<size_t>(first + 4 * step) * stride;
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb++) {
                if (cb < blocks) {
                    Vector<float> rows[4];
                    quad_sums(tile_sums + static_cast<size_t>(cb) * 4 * kVectors, step % 16, rows);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        float * row = pixel_rows + static_cast<size_t>(r) * stride + 32 * cb;
                        if (r >= count) continue;
                        if constexpr (kWhole) {
                            vector::store(row, rows[r] * scales[cb] + biases[cb]);
                        } else {
                            store_masked(row, kept[cb], rows[r] * scales[cb] + biases[cb]);
                        }
                    }
                }
            }
        };
        const auto all_steps = [&]<bool kWhole> [[gnu::always_inline]] () {
            const int whole = last_rows < 4 ? steps - 1 : steps;
            int step = 0;
            for (; step + 1 < whole; step += 2) {
                step_rows.template operator()<kWhole>(step, 4);
                step_rows.template operator()<kWhole>(step + 1, 4);
            }
            if (step < whole) step_rows.template operator()<kWhole>(step++, 4);
            if (step < steps) step_rows.template operator()<kWhole>(step, last_rows);
        };
        if (columns % 32 == 0 && stride % 32 == 0 && reinterpret_cast<uintptr_t>(out) % 128 == 0) {
            all_steps.template operator()<true>();
        } else {
            all_steps.template operator()<false>();
        }
    }
};

}
