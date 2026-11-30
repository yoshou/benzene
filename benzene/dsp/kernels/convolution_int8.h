#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hmx/instructions.h"
#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/transpose.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fetch.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"

// 3x3 (pad 1) and 1x1 convolutions of uint8 NHWC maps on HMX. The workers write im2col activation tiles (64 rows x 32
// depth positions of uint8 codes: byte (r / 4) * 128 + k * 4 + r % 4), HMX multiplies them by the layer's weight
// stream (python/benzene/kernels/convolution_int8.py: per 32-column block its k tiles of 1 KB int8 and 1 KB zeros, its
// 4 accumulator slice blocks, its output constants) and stores the int32 sums as 4 uint8 slices, which the layer's
// writer requantizes. Two geometries:
//   Tiles   a unit is kRowBlocks tiles of 64 output pixels (pooling: of 16 pooled pixels, a tile's row quad being one
//           pooled pixel's 2x2 block), each with its own k tiles
//   Strips  3x3 with stride 1 on maps at least 64 pixels wide: a unit is kStripRows grid rows of a 64-pixel column
//           segment; each input row's three column taps are written once, an output row's k tiles being those of its
//           three input rows one after the other (pooling in the writer)
//
// The layer L gives: Arguments; kChannels (1: the 9 taps as one k tile, else a multiple of 32), kTaps (9 or 1),
// kStride (1, or 2 without pooling), kColumns (a multiple of 32), kPool, kRowBlocks, kStripRows (0: tiles only);
// stream(a) (the weight stream), input(a), height(a), width(a) (the input map), padding(a, g) (the padding pixel's
// codes as a vector of channels 128 g .., or the zero point everywhere), first_unit(a). Arguments with the members
// lanes and pool (fetch.h, set by the kernel) take a 1x1 layer's input pixels into VTCM by DMA.
namespace benzene::kernels::convolution_int8 {

using hvx::Mask;
using hvx::Vector;
using hvx::VectorPair;

constexpr size_t kTileBytes = 2048;
constexpr int kTileVectors = static_cast<int>(kTileBytes / hvx::kVectorBytes);
constexpr int kSeluConstantCount = static_cast<int>(sizeof(vector_math::SeluConstants) / sizeof(Vector<float>));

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
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kKTiles + 1) * kTileBytes;
    static constexpr int kTilePixels = kPool ? 16 : 64;  // output pixels of a tile
    static_assert(kChannels == 1 ? kTaps == 9 : kChannels % 32 == 0);
    static_assert(!kPool || kStride == 1);
    static_assert(kStripRows == 0 ||
                  (kTaps == 9 && kStride == 1 && kPairChannels<kChannels> && kStripRows % (kPool ? 2 : 1) == 0));
};

// 1x1 layers whose input comes into VTCM by DMA, a row block's pixels per lane slot: 256 channels or more (smaller row
// blocks go faster through L2, their transfers' fixed costs exceeding its misses).
template <class L>
inline constexpr bool kStaged = L::kTaps == 1 && L::kStride == 1 && !L::kPool && L::kChannels >= 256 &&
                                kPairChannels<L::kChannels> && requires(typename L::Arguments a) {
                                    a.lanes;
                                    a.pool;
                                };
template <class L>
inline constexpr size_t kStageBytes = static_cast<size_t>(64) * L::kChannels;

template <class L>
[[gnu::always_inline]] inline int output_height(const typename L::Arguments & a) {
    return L::height(a) / L::kStride / (L::kPool ? 2 : 1);
}
template <class L>
[[gnu::always_inline]] inline int output_width(const typename L::Arguments & a) {
    return L::width(a) / L::kStride / (L::kPool ? 2 : 1);
}

// Tiles: unit u's tiles are the row blocks (first_unit + u) kRowBlocks + rb.
template <class L>
struct Tiles {
    static constexpr bool kStrips = false;
    static constexpr int kOutputTiles = L::kRowBlocks;
    static constexpr int kTileStride = L::kKTiles;  // activation tiles from one output tile's k tiles to the next's
    struct Activations
        : schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kOutputTiles) * L::kKTiles * kTileVectors> {};
    struct Sums
        : schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kOutputTiles) * L::kColumnBlocks * 4 * kTileVectors> {};

    static int units(const typename L::Arguments & a) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        return (pixels + L::kTilePixels * L::kRowBlocks - 1) / (L::kTilePixels * L::kRowBlocks);
    }
    // The tiles of unit `unit` that hold output pixels.
    static int output_tiles(const typename L::Arguments & a, int unit) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int tiles =
            (pixels - (L::first_unit(a) + unit) * L::kRowBlocks * L::kTilePixels + L::kTilePixels - 1) / L::kTilePixels;
        return tiles < kOutputTiles ? tiles : kOutputTiles;
    }
};

// Strips: unit u (counted from first_unit) is grid rows [y, y + kStripRows) of column segment c, u = g segments + c,
// y = g kStripRows; segment c starts at column 64 c (the last one at width - 64, overlapping its neighbour).
template <class L>
struct Strips {
    static constexpr bool kStrips = true;
    static constexpr int kOutputTiles = L::kStripRows;
    static constexpr int kRowTiles = 3 * L::kChannels / 32;  // per input row
    static constexpr int kTileStride = kRowTiles;
    struct Activations
        : schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kOutputTiles + 2) * kRowTiles * kTileVectors> {};
    struct Sums
        : schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(kOutputTiles) * L::kColumnBlocks * 4 * kTileVectors> {};

    // 128-byte aligned rows at least 64 pixels wide, whole quads (and 2x2 blocks).
    static bool usable(const typename L::Arguments & a) {
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        return L::width(a) >= 64 && L::width(a) % 4 == 0 && (!L::kPool || L::height(a) % 2 == 0) &&
               reinterpret_cast<uintptr_t>(L::input(a)) % 128 == 0 && row_bytes % 128 == 0;
    }
    static int segments(const typename L::Arguments & a) { return (L::width(a) + 63) / 64; }
    static int units(const typename L::Arguments & a) {
        return (L::height(a) + kOutputTiles - 1) / kOutputTiles * segments(a);
    }
    static void origin(const typename L::Arguments & a, int unit, int & y, int & x) {
        const int count = segments(a);
        const int u = L::first_unit(a) + unit;
        y = u / count * kOutputTiles;
        x = u % count * 64;
        if (x > L::width(a) - 64) x = L::width(a) - 64;
    }
    static int output_tiles(const typename L::Arguments & a, int unit) {
        int y;
        int x;
        origin(a, unit, y, x);
        return L::height(a) - y < kOutputTiles ? L::height(a) - y : kOutputTiles;
    }
};

// The convolution grid pixel (y, x) of tile row `row` of row block `block` (false: past the map).
template <class L>
[[gnu::always_inline]] inline bool tile_pixel(const typename L::Arguments & a, int block, int row, int & y, int & x) {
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

// The input pixel of tap t of grid pixel (y, x) (nullptr: padding).
template <class L>
[[gnu::always_inline]] inline const uint8_t * tap_pixel(const typename L::Arguments & a, int y, int x, int tap) {
    int row = L::kStride * y;
    int column = L::kStride * x;
    if constexpr (L::kTaps == 9) {
        row += tap / 3 - 1;
        column += tap % 3 - 1;
        if (row < 0 || row >= L::height(a) || column < 0 || column >= L::width(a)) return nullptr;
    }
    return L::input(a) + (static_cast<size_t>(row) * L::width(a) + column) * L::kChannels;
}

// `bytes` contiguous bytes into L2 (one l2fetch of 128-byte rows: its width and stride fields are 16 bits).
inline void prefetch_bytes(const uint8_t * address, size_t bytes) {
    const size_t rows = (bytes + 127) / 128;
    hvx::prefetch_to_l2(address, 128, 128, static_cast<uint32_t>(rows < 0xFFFF ? rows : 0xFFFF));
}

// 64 output pixels, 1 channel: the 9 taps of a pixel as the first bytes of its tile row. With tap t's 64 pixels (16
// words, pixels 4 w .. 4 w + 3 in word w) as row bitrev4(t) of 16, four shuffle stages transpose the rows' first 64
// bytes, leaving lines 2 i and 2 i + 1 as the two halves of one vector. A tap's 64 pixels are one load of the map at
// the first pixel's tap (rows are contiguous, also for a tile ending a row and starting the next), its lanes past the
// row ends (columns -1 and width) or in a row outside the map set to the padding; false when the load would leave the
// map (the caller's buffer may have no slack) or the tile spans more than two rows.
template <class L>
inline bool single_channel_row(const typename L::Arguments & a, int block, Vector<uint8_t> * tile) {
    const int width = L::width(a);
    const int height = L::height(a);
    const long total = static_cast<long>(height) * width;
    const int first = block * 64;
    const int y = first / width;
    const int x = first % width;
    const int n = width - x;  // the tile's pixels in row y, the rest (n < 64) in row y + 1
    if (first + 64 > total || (n < 64 && width < 64)) return false;
    const Vector<uint8_t> padding = L::padding(a, 0);
    const auto lane = [](int i) { return hvx::and_not(Mask::first_bytes_up_to_128(i + 1), Mask::first_bytes(i)); };
    constexpr int kRowOfTap[9] = {0, 8, 4, 12, 2, 10, 6, 14, 1};
    Vector<uint8_t> rows[16];
#pragma clang loop unroll(full)
    for (int t = 0; t < 16; t++) rows[t] = padding;
#pragma clang loop unroll(full)
    for (int dy = 0; dy < 3; dy++) {
        const int upper = y + dy - 1;  // the row of lanes [0, n)
        const bool upper_inside = upper >= 0 && upper < height;
        const bool lower_inside = n < 64 && upper + 1 < height;
        if (!upper_inside && !lower_inside) continue;
#pragma clang loop unroll(full)
        for (int dx = 0; dx < 3; dx++) {
            const long start = static_cast<long>(upper) * width + x + dx - 1;
            if (start < 0 || start + 256 > total) return false;  // an unaligned load reads up to 256 bytes from it
            Vector<uint8_t> taps = hvx::load_unaligned<uint8_t>(L::input(a) + start);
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

// The channel pairs of two pixels s, s + 1 of a row: per 64 channels a vector whose halfword c holds channel c of
// both (pixel s in the low byte). A tile line of 4 pixels is the words of the pairs of its first two pixels and of its
// last two (for a 2x2 block: of its upper and its lower row).
template <int kChannels>
struct Pairs {
    static constexpr int kVectors = kChannels / 64;
    Vector<uint8_t> v[kVectors > 0 ? kVectors : 1];
};

// Pixels s, s + 1 of a 128-byte aligned row (s even with 64 channels).
template <int kChannels>
[[gnu::always_inline]] inline Pairs<kChannels> load_pairs(const uint8_t * __restrict row, int s) {
    Pairs<kChannels> pairs;
    if constexpr (kChannels == 64) {
        pairs.v[0] = interleave_halves(hvx::load<uint8_t>(row + static_cast<size_t>(s) * 64));
    } else {
#pragma clang loop unroll(full)
        for (int h = 0; h < kChannels / 128; h++) {
            const VectorPair<uint8_t> both =
                interleave(hvx::load<uint8_t>(row + static_cast<size_t>(s + 1) * kChannels + 128 * h),
                           hvx::load<uint8_t>(row + static_cast<size_t>(s) * kChannels + 128 * h));
            pairs.v[2 * h] = both.low();
            pairs.v[2 * h + 1] = both.high();
        }
    }
    return pairs;
}

// Pixels s + 1, s + 2 from the pairs of s, s + 1 and s + 2, s + 3.
template <int kChannels>
[[gnu::always_inline]] inline Pairs<kChannels> middle_pairs(const Pairs<kChannels> & first,
                                                            const Pairs<kChannels> & second) {
    Pairs<kChannels> pairs;
#pragma clang loop unroll(full)
    for (int j = 0; j < Pairs<kChannels>::kVectors; j++) {
        pairs.v[j] = interleave_even_lanes(second.v[j], interleave_odd_lanes(first.v[j], first.v[j]));
    }
    return pairs;
}

// The padding pixel twice.
template <class L>
[[gnu::always_inline]] inline Pairs<L::kChannels> padding_pairs(const typename L::Arguments & a) {
    Pairs<L::kChannels> pairs;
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

// Line `quad` of the C / 32 tiles of one tap from the pairs of the line's first and last two pixels.
template <int kChannels>
[[gnu::always_inline]] inline void store_tap_lines(const Pairs<kChannels> & first, const Pairs<kChannels> & last,
                                                   Vector<uint8_t> * __restrict tap_tiles, int quad) {
#pragma clang loop unroll(full)
    for (int j = 0; j < Pairs<kChannels>::kVectors; j++) {
        const VectorPair<uint8_t> lines = interleave_chunks<2>(last.v[j], first.v[j]);
        tap_tiles[static_cast<size_t>(2 * j) * kTileVectors + quad] = lines.low();
        tap_tiles[static_cast<size_t>(2 * j + 1) * kTileVectors + quad] = lines.high();
    }
}

// Lines [quad, quad + quads) of `taps` taps from padding only.
template <int kChannels>
inline void padding_lines(const Pairs<kChannels> & padding, Vector<uint8_t> * __restrict tiles, int taps, int quad,
                          int quads) {
    for (int tap = 0; tap < taps; tap++) {
        for (int i = 0; i < quads; i++) {
            store_tap_lines<kChannels>(padding, padding,
                                       tiles + static_cast<size_t>(tap) * kChannels / 32 * kTileVectors, quad + i);
        }
    }
}

// The three column taps of one input row (128-byte aligned, `width` pixels) for `quads` quads of grid pixels from
// column x (even): lines from `quad` of the tap tiles from tap_tiles on.
template <int kChannels>
inline void row_taps(const uint8_t * __restrict row, int width, int x, int quads, const Pairs<kChannels> & padding,
                     Vector<uint8_t> * __restrict tap_tiles, int quad) {
    using P = Pairs<kChannels>;
    constexpr size_t kTapVectors = static_cast<size_t>(kChannels) / 32 * kTileVectors;
    P even = load_pairs<kChannels>(row, x);
    P odd = middle_pairs(x >= 2 ? load_pairs<kChannels>(row, x - 2) : padding, even);
    const auto quad_taps = [&](int i, const P & second, const P & next) __attribute__((always_inline)) {
        const P first_middle = middle_pairs(even, second);
        const P second_middle = middle_pairs(second, next);
        store_tap_lines<kChannels>(odd, first_middle, tap_tiles, quad + i);
        store_tap_lines<kChannels>(even, second, tap_tiles + kTapVectors, quad + i);
        store_tap_lines<kChannels>(first_middle, second_middle, tap_tiles + 2 * kTapVectors, quad + i);
        odd = second_middle;
        even = next;
    };
    for (int i = 0; i + 1 < quads; i++) {
        const int s = x + 4 * i;
        quad_taps(i, load_pairs<kChannels>(row, s + 2), load_pairs<kChannels>(row, s + 4));
    }
    const int s = x + 4 * (quads - 1);
    quad_taps(quads - 1, load_pairs<kChannels>(row, s + 2),
              s + 4 < width ? load_pairs<kChannels>(row, s + 4) : padding);
}

// 32 channels: 4 consecutive pixels are one vector; byte 32 r + k -> 4 k + r is two byte shuffles (each rotates the
// byte index's 7 bits by one).
[[gnu::always_inline]] inline Vector<uint8_t> line_of_pixels(Vector<uint8_t> pixels) {
    return interleave_halves(interleave_halves(pixels));
}

// The padding pixel 4 times (32 channels).
[[gnu::always_inline]] inline Vector<uint8_t> padding_quad(Vector<uint8_t> padding) {
    const Vector<uint8_t> doubled = interleave_chunks<32>(padding, padding).low();
    return interleave_chunks<64>(doubled, doubled).low();
}

// The three column taps of one input row of 32 channels for `quads` quads of grid pixels from column x (stride 1).
inline void row_taps32(const uint8_t * __restrict row, int width, int x, int quads, Vector<uint8_t> padding,
                       Vector<uint8_t> * __restrict tap_tiles, int quad) {
    Vector<uint8_t> previous = x >= 4 ? hvx::load<uint8_t>(row + static_cast<size_t>(x - 4) * 32) : padding;
    Vector<uint8_t> current = hvx::load<uint8_t>(row + static_cast<size_t>(x) * 32);
    const auto quad_taps = [&](int i, Vector<uint8_t> next) __attribute__((always_inline)) {
        tap_tiles[quad + i] = line_of_pixels(slide_down(current, previous, 96));
        tap_tiles[kTileVectors + quad + i] = line_of_pixels(current);
        tap_tiles[2 * kTileVectors + quad + i] = line_of_pixels(slide_down(next, current, 32));
        previous = current;
        current = next;
    };
    for (int i = 0; i + 1 < quads; i++) quad_taps(i, hvx::load<uint8_t>(row + static_cast<size_t>(x + 4 * i + 4) * 32));
    const int s = x + 4 * (quads - 1);
    quad_taps(quads - 1, s + 4 < width ? hvx::load<uint8_t>(row + static_cast<size_t>(s + 4) * 32) : padding);
}

// Stride 2, 32 channels: output quad x reads input pixels 2 x - 1 .. 2 x + 7; the even and odd ones of the 8 from
// 2 x by one deal.
inline void row_taps32_stride2(const uint8_t * __restrict row, int x, int quads, Vector<uint8_t> padding,
                               Vector<uint8_t> * __restrict tap_tiles, int quad) {
    Vector<uint8_t> previous = x > 0 ? hvx::load<uint8_t>(row + static_cast<size_t>(2 * x - 4) * 32) : padding;
    for (int i = 0; i < quads; i++) {
        const size_t s = static_cast<size_t>(2 * (x + 4 * i));
        const VectorPair<uint8_t> dealt =
            deinterleave_chunks<32>(hvx::load<uint8_t>(row + (s + 4) * 32), hvx::load<uint8_t>(row + s * 32));
        tap_tiles[quad + i] = line_of_pixels(slide_down(dealt.high(), previous, 96));
        tap_tiles[kTileVectors + quad + i] = line_of_pixels(dealt.low());
        tap_tiles[2 * kTileVectors + quad + i] = line_of_pixels(dealt.high());
        previous = dealt.high();
    }
}

// Stride 2, 64 channels: the even and odd pixels of 2 x .. 2 x + 7 by 64-byte interleaves of the pixel pairs, their
// channel pairs, and the odd ones shifted by one pixel for the left tap.
inline void row_taps64_stride2(const uint8_t * __restrict row, int x, int quads, const Pairs<64> & padding,
                               Vector<uint8_t> * __restrict tap_tiles, int quad) {
    using P = Pairs<64>;
    constexpr size_t kTapVectors = 2 * kTileVectors;
    const auto pixel_pairs = [&](size_t k) __attribute__((always_inline)) {  // pixels 2 k, 2 k + 1
        return hvx::load<uint8_t>(row + k * 128);
    };
    P odd = padding;  // pixels 2 x - 3, 2 x - 1
    if (x > 0) {
        odd.v[0] = interleave_halves(interleave_chunks<64>(pixel_pairs(x - 1), pixel_pairs(x - 2)).high());
    }
    for (int i = 0; i < quads; i++) {
        const size_t k = static_cast<size_t>(x + 4 * i);
        const VectorPair<uint8_t> first = interleave_chunks<64>(pixel_pairs(k + 1), pixel_pairs(k));
        const VectorPair<uint8_t> second = interleave_chunks<64>(pixel_pairs(k + 3), pixel_pairs(k + 2));
        P even0, even1, odd0, odd1;
        even0.v[0] = interleave_halves(first.low());   // 2 x, 2 x + 2
        even1.v[0] = interleave_halves(second.low());  // 2 x + 4, 2 x + 6
        odd0.v[0] = interleave_halves(first.high());   // 2 x + 1, 2 x + 3
        odd1.v[0] = interleave_halves(second.high());  // 2 x + 5, 2 x + 7
        store_tap_lines<64>(middle_pairs(odd, odd0), middle_pairs(odd0, odd1), tap_tiles, quad + i);
        store_tap_lines<64>(even0, even1, tap_tiles + kTapVectors, quad + i);
        store_tap_lines<64>(odd0, odd1, tap_tiles + 2 * kTapVectors, quad + i);
        odd = odd1;
    }
}

template <int kChannels, int kStride>
inline constexpr bool kGridRows = kStride == 1 ? (kChannels == 32 || kPairChannels<kChannels>)
                                               : (kStride == 2 && (kChannels == 32 || kChannels == 64));

// The im2col of the unit's tiles (geometry G).
template <class L, class G>
struct Im2col {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kTapTiles = L::kChannels / 32;
    static constexpr size_t kTapVectors = static_cast<size_t>(kTapTiles) * kTileVectors;
    using Pairs = convolution_int8::Pairs<L::kChannels>;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::Out<typename G::Activations> activations) {
        if constexpr (G::kStrips) {
            strip(a, unit.index, activations.data);
        } else {
            row_blocks(a, unit.index, activations.data);
        }
    }

    // The unit's kStripRows + 2 input rows, each one's three column taps for the 16 quads of the segment.
    static void strip(const typename L::Arguments & a, int unit, Vector<uint8_t> * __restrict activations) {
        prefetch_strip(a, unit + runtime::kHvxThreads);
        int y;
        int x;
        G::origin(a, unit, y, x);
        const int height = L::height(a);
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        const Pairs padding = padding_pairs<L>(a);
        for (int k = 0; k < G::kOutputTiles + 2; k++) {
            const int row = y - 1 + k;
            Vector<uint8_t> * row_tiles = activations + static_cast<size_t>(k) * G::kRowTiles * kTileVectors;
            if (row < 0 || row >= height) {
                padding_lines<L::kChannels>(padding, row_tiles, 3, 0, 16);
            } else {
                row_taps<L::kChannels>(L::input(a) + static_cast<size_t>(row) * row_bytes, L::width(a), x, 16, padding,
                                       row_tiles, 0);
            }
        }
    }

    // The input box of a strip unit (the one the thread likely takes next) into L2.
    static void prefetch_strip(const typename L::Arguments & a, int unit) {
        if (L::first_unit(a) + unit >= G::units(a)) return;
        int y;
        int x;
        G::origin(a, unit, y, x);
        const int first_row = y > 0 ? y - 1 : 0;
        const int end_row = y + G::kOutputTiles + 1 < L::height(a) ? y + G::kOutputTiles + 1 : L::height(a);
        const int first_column = x >= 2 ? x - 2 : 0;
        const int end_column = x + 66 < L::width(a) ? x + 66 : L::width(a);
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        if (end_row <= first_row) return;
        if (row_bytes > 0xFFFF) {  // beyond the box's 16-bit stride: the rows whole
            prefetch_bytes(L::input(a) + static_cast<size_t>(first_row) * row_bytes, (end_row - first_row) * row_bytes);
            return;
        }
        hvx::prefetch_to_l2(
            L::input(a) + static_cast<size_t>(first_row) * row_bytes + static_cast<size_t>(first_column) * L::kChannels,
            static_cast<uint32_t>(end_column - first_column) * L::kChannels, static_cast<uint32_t>(row_bytes),
            static_cast<uint32_t>(end_row - first_row));
    }

    static void row_blocks(const typename L::Arguments & a, int unit, Vector<uint8_t> * activations) {
        if constexpr (kStaged<L>) {
            if (a.pool != nullptr) {
                staged_row_blocks(a, unit, activations);
                return;
            }
        }
        prefetch(a, unit + runtime::kHvxThreads);
        for (int rb = 0; rb < L::kRowBlocks; rb++) {
            const int block = (L::first_unit(a) + unit) * L::kRowBlocks + rb;
            Vector<uint8_t> * tiles = activations + static_cast<size_t>(rb) * L::kKTiles * kTileVectors;
            if constexpr (L::kChannels == 1) {
                if (!single_channel_row<L>(a, block, tiles)) single_channel_pixels(a, block, tiles);
            } else if constexpr (L::kTaps == 1 && (L::kChannels == 32 || kPairChannels<L::kChannels>) &&
                                 L::kStride == 1 && !L::kPool) {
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
            } else if constexpr (L::kTaps == 9 && !L::kPool && kGridRows<L::kChannels, L::kStride>) {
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

    // 128-byte aligned rows of whole vectors, quads (or 2x2 blocks) of output pixels within rows; or with stride 1 and
    // channel pairs, rows of an even width (each row's quads from an even column, a quad across a row's end by
    // border_quad).
    static bool rows_aligned(const typename L::Arguments & a) {
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        const int columns = output_width<L>(a);
        const bool quads =
            L::kPool ? L::width(a) % 2 == 0 && L::height(a) % 2 == 0
                     : L::width(a) % L::kStride == 0 &&
                           (columns % 4 == 0 || (L::kStride == 1 && kPairChannels<L::kChannels> && columns % 2 == 0));
        return reinterpret_cast<uintptr_t>(L::input(a)) % 128 == 0 && row_bytes % 128 == 0 && quads;
    }

    // 1x1 from VTCM: the unit's row blocks (those with pixels) streamed in by a lane's DMA, kSlots - 1 ahead of the
    // one transformed.
    static void staged_row_blocks(const typename L::Arguments & a, int unit, Vector<uint8_t> * activations) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int first_block = (L::first_unit(a) + unit) * L::kRowBlocks;
        int blocks = (pixels + 63) / 64 - first_block;
        blocks = blocks < L::kRowBlocks ? blocks : L::kRowBlocks;
        fetch::Lane lane(*a.lanes, a.pool, kStageBytes<L>, runtime::DmaBypass::kDestination);
        runtime::DmaRing & ring = lane.ring();
        const auto push = [&](int rb) {
            const int first = (first_block + rb) * 64;
            const int count = pixels - first < 64 ? pixels - first : 64;
            ring.push_contiguous(lane.slot(rb), L::input(a) + static_cast<size_t>(first) * L::kChannels,
                                 static_cast<uint32_t>(count) * L::kChannels);
        };
        for (int rb = 0; rb < blocks && rb < fetch::kSlots - 1; rb++) push(rb);
        for (int rb = 0; rb < blocks; rb++) {
            ring.pop();
            if (rb + fetch::kSlots - 1 < blocks) push(rb + fetch::kSlots - 1);
            pointwise(a, first_block + rb, activations + static_cast<size_t>(rb) * L::kKTiles * kTileVectors,
                      lane.slot(rb), (first_block + rb) * 64);
        }
    }

    // 1x1: a line's 4 pixels are consecutive in memory (rows of any width), pixel s at source + (s - origin) C; a last
    // quad of fewer pixels by border_quad.
    static void pointwise(const typename L::Arguments & a, int block, Vector<uint8_t> * __restrict tiles,
                          const uint8_t * __restrict source, int origin) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int first = block * 64;
        int quads = (pixels - first) / 4;
        quads = quads < 0 ? 0 : quads > 16 ? 16 : quads;
        for (int quad = 0; quad < quads; quad++) {
            const int s = first + 4 * quad - origin;
            if constexpr (L::kChannels == 32) {
                tiles[quad] = line_of_pixels(hvx::load<uint8_t>(source + static_cast<size_t>(s) * 32));
            } else {
                store_tap_lines<L::kChannels>(load_pairs<L::kChannels>(source, s),
                                              load_pairs<L::kChannels>(source, s + 2), tiles, quad);
            }
        }
        if (quads < 16 && first + 4 * quads < pixels) border_quad(a, block, quads++, tiles);
        if constexpr (L::kChannels == 32) {
            for (int quad = quads; quad < 16; quad++) tiles[quad] = Vector<uint8_t>::zero();
        } else {
            if (quads < 16) padding_lines<L::kChannels>(padding_pairs<L>(a), tiles, 1, quads, 16 - quads);
        }
    }

    // 3x3 (stride 1 or 2): per run of quads within one output row, per input row its three column taps (rows_aligned);
    // a quad across a row's end by border_quad.
    static void grid_rows(const typename L::Arguments & a, int block, Vector<uint8_t> * __restrict tiles) {
        const int height = L::height(a);
        const int width = L::width(a);
        const size_t row_bytes = static_cast<size_t>(width) * L::kChannels;
        const int columns = output_width<L>(a);
        const int pixels = output_height<L>(a) * columns;
        const Pairs padding = padding_pairs<L>(a);
        Vector<uint8_t> padding32 = Vector<uint8_t>::zero();
        if constexpr (L::kChannels == 32) padding32 = padding_quad(L::padding(a, 0));
        int quad = 0;
        while (quad < 16) {
            const int pixel = block * 64 + 4 * quad;
            if (pixel >= pixels) {
                for (int q = quad; q < 16; q++) {
                    for (int tap = 0; tap < 9; tap++) {
                        if constexpr (L::kChannels == 32) {
                            tiles[static_cast<size_t>(tap) * kTileVectors + q] = line_of_pixels(padding32);
                        } else {
                            store_tap_lines<L::kChannels>(padding, padding, tiles + tap * kTapVectors, q);
                        }
                    }
                }
                return;
            }
            const int y = pixel / columns;
            const int x = pixel - y * columns;
            const int quads = (columns - x) / 4 < 16 - quad ? (columns - x) / 4 : 16 - quad;
            if (quads == 0) {  // the quad across the row's end
                border_quad(a, block, quad++, tiles);
                continue;
            }
            for (int dy = 0; dy < 3; dy++) {
                const int row = L::kStride * y + dy - 1;
                Vector<uint8_t> * tap_tiles = tiles + 3 * dy * kTapVectors;
                if (row < 0 || row >= height) {
                    for (int i = 0; i < quads; i++) {
                        for (int dx = 0; dx < 3; dx++) {
                            if constexpr (L::kChannels == 32) {
                                tap_tiles[static_cast<size_t>(dx) * kTileVectors + quad + i] =
                                    line_of_pixels(padding32);
                            } else {
                                store_tap_lines<L::kChannels>(padding, padding, tap_tiles + dx * kTapVectors, quad + i);
                            }
                        }
                    }
                    continue;
                }
                const uint8_t * input_row = L::input(a) + static_cast<size_t>(row) * row_bytes;
                if constexpr (L::kStride == 2 && L::kChannels == 32) {
                    row_taps32_stride2(input_row, x, quads, padding32, tap_tiles, quad);
                } else if constexpr (L::kStride == 2) {
                    row_taps64_stride2(input_row, x, quads, padding, tap_tiles, quad);
                } else if constexpr (L::kChannels == 32) {
                    row_taps32(input_row, width, x, quads, padding32, tap_tiles, quad);
                } else {
                    row_taps<L::kChannels>(input_row, width, x, quads, padding, tap_tiles, quad);
                }
            }
            quad += quads;
        }
    }

    // 3x3 with 2x2 pooling: a quad is a pooled pixel's 2x2 block; per run of them within one pooled row the nine taps
    // from the four input rows 2 Y - 1 .. 2 Y + 2 (kRows: each of them inside the map).
    template <bool kRows>
    static void block_taps(const uint8_t * const (&rows)[4], int width, int x, int quads, const Pairs & padding,
                           Vector<uint8_t> * __restrict tiles, int quad) {
        const auto pairs_at = [&](int m, int s) __attribute__((always_inline)) {
            if constexpr (kRows) {
                return load_pairs<L::kChannels>(rows[m], s);
            } else {
                return rows[m] != nullptr ? load_pairs<L::kChannels>(rows[m], s) : padding;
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
                store_tap_lines<L::kChannels>(odd[dy], odd[dy + 1], tap_tiles, quad + i);
                store_tap_lines<L::kChannels>(even[dy], even[dy + 1], tap_tiles + kTapVectors, quad + i);
                store_tap_lines<L::kChannels>(middle[dy], middle[dy + 1], tap_tiles + 2 * kTapVectors, quad + i);
            }
#pragma clang loop unroll(full)
            for (int m = 0; m < 4; m++) {
                odd[m] = middle[m];
                even[m] = next[m];
            }
        }
    }

    static void pooled_rows(const typename L::Arguments & a, int block, Vector<uint8_t> * __restrict tiles) {
        const int height = L::height(a);
        const int width = L::width(a);
        const size_t row_bytes = static_cast<size_t>(width) * L::kChannels;
        const int columns = width / 2;
        const int pixels = height / 2 * columns;
        const Pairs padding = padding_pairs<L>(a);
        int quad = 0;
        while (quad < 16) {
            const int pixel = block * 16 + quad;
            if (pixel >= pixels) {
                padding_lines<L::kChannels>(padding, tiles, 9, quad, 16 - quad);
                return;
            }
            const int y = pixel / columns;
            const int x = pixel - y * columns;
            const int quads = columns - x < 16 - quad ? columns - x : 16 - quad;
            const uint8_t * rows[4];
            bool inside = true;
            for (int m = 0; m < 4; m++) {
                const int row = 2 * y - 1 + m;
                rows[m] = row >= 0 && row < height ? L::input(a) + static_cast<size_t>(row) * row_bytes : nullptr;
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

    // The input of a unit (the one the thread likely takes next) into L2: a 1x1 layer's pixels, else whole rows (one
    // 2D l2fetch where its 16-bit fields allow).
    static void prefetch(const typename L::Arguments & a, int unit) {
        const int output_columns = output_width<L>(a);
        const int pixels = output_height<L>(a) * output_columns;
        const int first = (L::first_unit(a) + unit) * L::kRowBlocks * L::kTilePixels;
        if (first >= pixels) return;
        const int last =
            (first + L::kRowBlocks * L::kTilePixels < pixels ? first + L::kRowBlocks * L::kTilePixels : pixels) - 1;
        if constexpr (L::kTaps == 1 && L::kStride == 1 && !L::kPool) {
            prefetch_bytes(L::input(a) + static_cast<size_t>(first) * L::kChannels,
                           static_cast<size_t>(last + 1 - first) * L::kChannels);
            return;
        }
        const int scale = L::kPool ? 2 : L::kStride;
        int first_row = scale * (first / output_columns) - (L::kTaps == 9 ? 1 : 0);
        int end_row = scale * (last / output_columns) + (L::kPool ? 2 : 1) + (L::kTaps == 9 ? 1 : 0);
        if (first_row < 0) first_row = 0;
        if (end_row > L::height(a)) end_row = L::height(a);
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        if (row_bytes > 0xFFFF || end_row - first_row > 0xFF) {
            prefetch_bytes(L::input(a) + static_cast<size_t>(first_row) * row_bytes, (end_row - first_row) * row_bytes);
            return;
        }
        hvx::prefetch_to_l2(L::input(a) + static_cast<size_t>(first_row) * row_bytes, static_cast<uint32_t>(row_bytes),
                            static_cast<uint32_t>(row_bytes), static_cast<uint32_t>(end_row - first_row));
    }

    // Any layout of the 64 pixels: their taps byte by byte.
    static void single_channel_pixels(const typename L::Arguments & a, int block, Vector<uint8_t> * tile) {
        alignas(128) uint8_t bytes[2048] = {};
        const auto padding = static_cast<uint8_t>(hvx::extract_word(L::padding(a, 0), 0) & 0xFF);
        for (int row = 0; row < 64; row++) {
            int y;
            int x;
            if (!tile_pixel<L>(a, block, row, y, x)) continue;
            for (int tap = 0; tap < 9; tap++) {
                const uint8_t * source = tap_pixel<L>(a, y, x, tap);
                bytes[(row / 4) * 128 + tap * 4 + row % 4] = source != nullptr ? *source : padding;
            }
        }
        for (int line = 0; line < 16; line++) tile[line] = hvx::load<uint8_t>(bytes + 128 * line);
    }

    // The quad's 4 pixels' channels of group g at tap pixels p[0 .. 3] (contiguous runs: p[1] = p[0] + C and p[3] =
    // p[2] + C unless the stride is 2), as v[r] with pixel r's channels 128 g .. in its first bytes.
    // kAligned: 128 channels or more in 128-byte aligned rows, every pixel at a vector boundary.
    template <bool kAligned>
    [[gnu::always_inline]] static void load_quad(const uint8_t * const (&p)[4], int g, Vector<uint8_t> (&v)[4]) {
        if constexpr (kAligned) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) v[r] = hvx::load<uint8_t>(p[r] + 128 * g);
        } else if constexpr (L::kChannels >= 128 || L::kStride == 2) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) v[r] = hvx::load_unaligned<uint8_t>(p[r] + 128 * g);
        } else {
            v[0] = hvx::load_unaligned<uint8_t>(p[0]);
            v[2] = hvx::load_unaligned<uint8_t>(p[2]);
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
                tiles[static_cast<size_t>(tap * kTapTiles + 4 * g + n) * kTileVectors + quad] = lines[n];
        }
    }

    // Per row quad and tap, the 4 pixels' channel groups of 128 interleaved into the lines of 4 k tiles; a quad away
    // from the borders reads its pixels as runs from one address per tap.
    static void gather(const typename L::Arguments & a, int block, Vector<uint8_t> * tiles) {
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
    static void gather_from(const typename L::Arguments & a, int block, Vector<uint8_t> * tiles) {
        constexpr int kGroups = (L::kChannels / 32 + 3) / 4;
        const int height = L::height(a);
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
                        tiles[static_cast<size_t>(tap * (L::kChannels / 32) + n) * kTileVectors + quad] = padding;
                    }
                }
                continue;
            }
            // the quad's first grid pixel and its input center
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
            const bool interior = L::kTaps == 1 || (center_row >= 1 && last_row + 1 < height && center_column >= 1 &&
                                                    last_column + 1 < width);
            if (!interior) {
                border_quad(a, block, quad, tiles);
                continue;
            }
            const uint8_t * center = L::input(a) + static_cast<size_t>(center_row) * row_bytes +
                                     static_cast<size_t>(center_column) * L::kChannels;
            if constexpr (L::kTaps == 9 && L::kStride == 1 && !L::kPool) {
                // per row its pixels x - 1 .. x + 4 once, the three column taps' quads from them
#pragma clang loop unroll(full)
                for (int dy = 0; dy < 3; dy++) {
                    const uint8_t * left = center + (dy - 1) * static_cast<ptrdiff_t>(row_bytes) - L::kChannels;
#pragma clang loop unroll(full)
                    for (int g = 0; g < kGroups; g++) {
                        Vector<uint8_t> pixels[6];
                        if constexpr (kAligned) {
#pragma clang loop unroll(full)
                            for (int i = 0; i < 6; i++)
                                pixels[i] = hvx::load<uint8_t>(left + i * L::kChannels + 128 * g);
                        } else if constexpr (L::kChannels >= 128) {
#pragma clang loop unroll(full)
                            for (int i = 0; i < 6; i++) {
                                pixels[i] = hvx::load_unaligned<uint8_t>(left + i * L::kChannels + 128 * g);
                            }
                        } else {  // a load's first pixel in its low half (the next in its high one)
#pragma clang loop unroll(full)
                            for (int i = 0; i < 6; i += 2) {
                                pixels[i] = hvx::load_unaligned<uint8_t>(left + i * L::kChannels);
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

    // A quad at a border: per pixel and tap its pixel or the padding.
    static void border_quad(const typename L::Arguments & a, int block, int quad, Vector<uint8_t> * tiles) {
        constexpr int kGroups = (L::kChannels / 32 + 3) / 4;
        Vector<uint8_t> padding[kGroups];
        for (int g = 0; g < kGroups; g++) padding[g] = L::padding(a, g);
        int ys[4];
        int xs[4];
        bool valid[4];
        for (int r = 0; r < 4; r++) valid[r] = tile_pixel<L>(a, block, 4 * quad + r, ys[r], xs[r]);
        for (int tap = 0; tap < L::kTaps; tap++) {
            const uint8_t * sources[4];
            for (int r = 0; r < 4; r++) sources[r] = valid[r] ? tap_pixel<L>(a, ys[r], xs[r], tap) : nullptr;
            for (int g = 0; g < kGroups; g++) {
                Vector<uint8_t> v[4];
                for (int r = 0; r < 4; r++) {
                    v[r] = sources[r] != nullptr ? hvx::load_unaligned<uint8_t>(sources[r] + 128 * g) : padding[g];
                }
                store_lines(v, tiles, tap, g, quad);
            }
        }
    }
};

// The layer's weight stream as resident weights.
template <class L>
struct WeightStream : schedule::Weights<static_cast<size_t>(L::kColumnBlocks) * L::kColumnBlockBytes> {
    static const uint8_t * source(const typename L::Arguments & a) { return L::stream(a); }
};

// HMX: per output tile (with rows of the map) and column block the int32 sums as 4 uint8 slices.
template <class L, class G>
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename G::Activations> activations, schedule::Resident<WeightStream<L>> weights,
                    schedule::Out<typename G::Sums> sums) {
        hmx::clear_integer_accumulator();
        const int per_load = hmx::tiles_per_load(L::kKTiles);
        const int output_tiles = G::output_tiles(a, unit.index);
        for (int t = 0; t < output_tiles; t++) {
            const auto * tiles = reinterpret_cast<const uint8_t *>(activations.data) +
                                 static_cast<size_t>(t) * G::kTileStride * kTileBytes;
            for (int cb = 0; cb < L::kColumnBlocks; cb++) {
                const uint8_t * column = weights.data + static_cast<size_t>(cb) * L::kColumnBlockBytes;
                for (int first = 0; first < L::kKTiles; first += per_load) {
                    const int count = L::kKTiles - first < per_load ? L::kKTiles - first : per_load;
                    hmx::multiply_uint8_int8_deep_weights(tiles + static_cast<size_t>(first) * kTileBytes,
                                                          column + static_cast<size_t>(first) * kTileBytes,
                                                          static_cast<uint32_t>(count) * kTileBytes - 1);
                }
                hmx::store_int32_as_uint8_slices(reinterpret_cast<uint8_t *>(sums.data) +
                                                     (static_cast<size_t>(t) * L::kColumnBlocks + cb) * 4 * kTileBytes,
                                                 column + static_cast<size_t>(L::kKTiles) * kTileBytes);
            }
        }
    }
};

// The f32 sums of a tile's row quad q in one column block: rows 4q .. 4q + 3, columns in order.
[[gnu::always_inline]] inline void quad_sums(const Vector<uint8_t> * __restrict slices, int quad,
                                             Vector<float> (&rows)[4]) {
    Vector<int32_t> sums[4];
    hmx::load_int32_row_quad(slices, quad, sums);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) rows[r] = to_float(sums[r]);
}

// trunc(clamp(v, 0, 255.5)) of 4 rows of 32 columns -> 128 codes: row r's 32 at bytes 32 r ...
[[gnu::always_inline]] inline Vector<uint8_t> codes_of_rows(const Vector<float> (&rows)[4]) {
    Vector<int32_t> codes[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) codes[r] = truncate_to_int32(min(max(rows[r], 0.0f), 255.5f));
    return pack_to_uint8_saturating(pack_to_int16_saturating(codes[3], codes[2]),
                                    pack_to_int16_saturating(codes[1], codes[0]));
}

// The same as one activation tile line (of a following layer): column k's 4 rows at bytes 4 k ...
[[gnu::always_inline]] inline Vector<uint8_t> line_of_rows(const Vector<float> (&rows)[4]) {
    Vector<uint8_t> codes[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        codes[r] = hvx::reinterpret<uint8_t>(truncate_to_int32(min(max(rows[r], 0.0f), 255.5f)));
    }
    const Vector<uint8_t> low = interleave_even_lanes(codes[1], codes[0]);
    const Vector<uint8_t> high = interleave_even_lanes(codes[3], codes[2]);
    return hvx::reinterpret<uint8_t>(
        interleave_even_lanes(hvx::reinterpret<uint16_t>(high), hvx::reinterpret<uint16_t>(low)));
}

// The stream's uint8 output constants of a column block (m, then b: 4 vectors each with lane i of vector k for column
// 8 k + i / 4) in column order.
[[gnu::always_inline]] inline Vector<float> column_order(const float * line) {
    const Vector<float> * v = hvx::vectors(line);
    return deinterleave(deinterleave(v[3], v[2]).low(), deinterleave(v[1], v[0]).low()).low();
}

template <class S>
[[gnu::always_inline]] inline const float * stream_constants(const uint8_t * stream, int cb) {
    return reinterpret_cast<const float *>(stream + static_cast<size_t>(cb) * S::kColumnBlockBytes +
                                           static_cast<size_t>(S::kKTiles) * kTileBytes + 1024);
}

// Where the codes of 4 consecutive pixels go: kWhole, each group of up to 4 column blocks of a pixel one 128-byte
// aligned run (1 or 2 column blocks: the whole pixel); kHalves, one column block of pixels 64 bytes apart (128-byte
// aligned); else byte masks per pixel.
enum class StoreLayout : uint8_t { kWhole, kHalves, kMasked };

template <int kColumnBlocks>
StoreLayout store_layout(uint8_t * const (&maps)[kColumnBlocks], int stride) {
    constexpr int kGroup = kColumnBlocks < 4 ? kColumnBlocks : 4;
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

// The codes of 4 consecutive pixels per column block (4 x 32 bytes) into maps of `stride` channels: column block cb at
// maps[cb] + pixel * stride.
template <int kColumnBlocks, StoreLayout kLayout>
[[gnu::always_inline]] inline void store_pixels(const Vector<uint8_t> (&codes)[kColumnBlocks], uint8_t * const * maps,
                                                int stride, size_t pixel) {
    if constexpr (kLayout == StoreLayout::kWhole && kColumnBlocks == 1) {
        hvx::store(maps[0] + pixel * 32, codes[0]);
    } else if constexpr (kLayout == StoreLayout::kWhole && kColumnBlocks == 2) {
        const VectorPair<uint8_t> pixels = interleave_chunks<32>(codes[1], codes[0]);
        hvx::store(maps[0] + pixel * 64, pixels.low());
        hvx::store(maps[0] + pixel * 64 + 128, pixels.high());
    } else if constexpr (kLayout == StoreLayout::kWhole) {
#pragma clang loop unroll(full)
        for (int g = 0; g < kColumnBlocks; g += 4) {
            const VectorPair<uint8_t> a = interleave_chunks<32>(codes[g + 1], codes[g]);
            const VectorPair<uint8_t> b = interleave_chunks<32>(codes[g + 3], codes[g + 2]);
            const VectorPair<uint8_t> first = interleave_chunks<64>(b.low(), a.low());
            const VectorPair<uint8_t> second = interleave_chunks<64>(b.high(), a.high());
            hvx::store(maps[g] + pixel * stride, first.low());
            hvx::store(maps[g] + (pixel + 1) * stride, first.high());
            hvx::store(maps[g] + (pixel + 2) * stride, second.low());
            hvx::store(maps[g] + (pixel + 3) * stride, second.high());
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

// The first `count` (< 4) of those pixels, each by its own masked store.
template <int kColumnBlocks>
[[gnu::always_inline]] inline void store_first_pixels(const Vector<uint8_t> (&codes)[kColumnBlocks],
                                                      uint8_t * const * maps, int stride, size_t pixel, int count) {
    for (int cb = 0; cb < kColumnBlocks; cb++) {
        for (int r = 0; r < count; r++) {
            const auto address = reinterpret_cast<uintptr_t>(maps[cb] + (pixel + r) * stride);
            const int offset = static_cast<int>(address & 127);
            store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}),
                         Mask::first_bytes_up_to_128(offset + 32) & !Mask::first_bytes(offset),
                         rotate_right_bytes(codes[cb], (32 * r - offset) & 127));
        }
    }
}

// Requantized codes into the layer's maps: R::codes(constants, rows) the f32 codes (before the truncation) of a column
// block's 4 rows; L::maps(a, cb) and L::map_stride(a) where its channels go. A pooled pixel's codes are the largest of
// its 2x2 block's, taken before the truncation (which keeps the order), or on the sums when R::codes increases with
// them in every column.
template <class L, class G, class R>
struct WriteCodes {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kColumnBlocks = L::kColumnBlocks;
    using Constants = typename R::Constants;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename G::Sums> sums) {
        Constants constants[kColumnBlocks];
        uint8_t * maps[kColumnBlocks];
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            R::prepare(a, cb, constants[cb]);
            maps[cb] = L::maps(a, cb);
        }
        const int stride = L::map_stride(a);
        bool increasing = L::kPool;
        for (int cb = 0; cb < kColumnBlocks && increasing; cb++) increasing = R::increasing(constants[cb]);
        switch (store_layout<kColumnBlocks>(maps, stride)) {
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

    // Per step the codes of 4 output pixels in a row (step_codes(step, cb, codes): from the sums, kGroup column blocks
    // from cb), two steps at a time.
    static constexpr int kGroup = kColumnBlocks < 4 ? kColumnBlocks : 4;

    // The last step's first `last` pixels only (the output's end).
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
                store_first_pixels<kGroup>(codes, maps + cb, stride, step_pixel(step), last);
            }
        }
    }

    // The codes of 4 consecutive pixels (rows of one tile's quad) of a column block.
    [[gnu::always_inline]] static Vector<uint8_t> quad_codes(const Vector<uint8_t> * __restrict slices, int quad,
                                                             const Constants & constants) {
        Vector<float> rows[4];
        quad_sums(slices, quad, rows);
        R::codes(constants, rows);
        return codes_of_rows(rows);
    }

    // The pooled codes of 4 pooled pixels of a column block, pixel j's block being rows (top[j], bottom[j]) of quads
    // (top_quads[j], bottom_quads[j]) for columns (first[j], first[j] + 1) of their 4.
    template <bool kIncreasing>
    [[gnu::always_inline]] static Vector<uint8_t> pooled_codes(const Vector<uint8_t> * __restrict (&slices)[2],
                                                               const int (&quads)[2], const Constants & constants) {
        Vector<float> rows[4];
#pragma clang loop unroll(full)
        for (int h = 0; h < 2; h++) {
            if constexpr (kIncreasing) {
                Vector<int32_t> top[4];
                Vector<int32_t> bottom[4];
                hmx::load_int32_row_quad(slices[0], quads[h], top);
                hmx::load_int32_row_quad(slices[1], quads[h], bottom);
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

    template <StoreLayout kLayout, bool kIncreasing>
    static void write(const typename L::Arguments & a, int unit, const Vector<uint8_t> * __restrict sums,
                      const Constants (&constants)[kColumnBlocks], uint8_t * const (&maps)[kColumnBlocks], int stride) {
        constexpr size_t kTileSums = static_cast<size_t>(kColumnBlocks) * 4 * kTileVectors;
        constexpr size_t kBlockSums = 4 * kTileVectors;
        if constexpr (G::kStrips) {
            int y;
            int x;
            G::origin(a, unit, y, x);
            const int rows = G::output_tiles(a, unit);
            const int width = L::width(a);
            if constexpr (L::kPool) {
                // step: row pair p, quads 2 k and 2 k + 1 -> pooled pixels x / 2 + 4 k ..
                const auto step_codes = [&](int step, int first_cb,
                                            Vector<uint8_t>(&codes)[kGroup]) __attribute__((always_inline)) {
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
                const auto step_pixel = [&](int step) __attribute__((always_inline)) {
                    return static_cast<size_t>(y / 2 + step / 8) * (width / 2) + x / 2 + 4 * (step % 8);
                };
                steps<kLayout>(rows / 2 * 8, 4, step_codes, step_pixel, maps, stride);
            } else {
                const auto step_codes = [&](int step, int first_cb,
                                            Vector<uint8_t>(&codes)[kGroup]) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
                    for (int i = 0; i < kGroup; i++) {
                        const int cb = first_cb + i;
                        codes[i] = quad_codes(sums + static_cast<size_t>(step / 16) * kTileSums + cb * kBlockSums,
                                              step % 16, constants[cb]);
                    }
                };
                const auto step_pixel = [&](int step) __attribute__((always_inline)) {
                    return static_cast<size_t>(y + step / 16) * width + x + 4 * (step % 16);
                };
                steps<kLayout>(rows * 16, 4, step_codes, step_pixel, maps, stride);
            }
        } else {
            constexpr int kTileSteps = L::kPool ? 4 : 16;
            const int pixels = output_height<L>(a) * output_width<L>(a);
            const int first = (L::first_unit(a) + unit) * L::kRowBlocks * L::kTilePixels;
            int count = (pixels - first + 3) / 4;
            count = count > L::kRowBlocks * kTileSteps ? L::kRowBlocks * kTileSteps : count;
            const int left = pixels - first - 4 * (count - 1);
            const auto step_codes = [&](int step, int first_cb,
                                        Vector<uint8_t>(&codes)[kGroup]) __attribute__((always_inline)) {
                const Vector<uint8_t> * __restrict tile_sums =
                    sums + static_cast<size_t>(step / kTileSteps) * kTileSums;
                const int in_tile = step % kTileSteps;
#pragma clang loop unroll(full)
                for (int i = 0; i < kGroup; i++) {
                    const int cb = first_cb + i;
                    const Vector<uint8_t> * __restrict slices = tile_sums + cb * kBlockSums;
                    if constexpr (L::kPool) {
                        // the quads of the 4 pooled pixels are their 2x2 blocks: rows (0, 1) over (2, 3)
                        Vector<float> rows[4];
#pragma clang loop unroll(full)
                        for (int j = 0; j < 4; j++) {
                            if constexpr (kIncreasing) {
                                Vector<int32_t> block[4];
                                hmx::load_int32_row_quad(slices, 4 * in_tile + j, block);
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
                    } else {
                        codes[i] = quad_codes(slices, in_tile, constants[cb]);
                    }
                }
            };
            const auto step_pixel = [&](int step) __attribute__((always_inline)) {
                return static_cast<size_t>(first + 4 * step);
            };
            steps<kLayout>(count, left < 4 ? left : 4, step_codes, step_pixel, maps, stride);
        }
    }
};

// q = trunc(clamp(sum m + b, 0, 255.5)) with the stream's m and b (L::stream(a): the weight stream in DDR).
template <class L>
struct LinearCodes {
    struct Constants {
        Vector<float> m;
        Vector<float> b;
    };
    static void prepare(const typename L::Arguments & a, int cb, Constants & c) {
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
        hvx::store(m, c.m);
        for (int i = 0; i < 32; i++) {
            if (!(m[i] > 0.0f)) return false;
        }
        return true;
    }
};

// The same with the layer's own m and b (L::multipliers(a), L::biases(a): column order, kColumns each).
template <class L>
struct OverriddenCodes : LinearCodes<L> {
    static void prepare(const typename L::Arguments & a, int cb, typename LinearCodes<L>::Constants & c) {
        c.m = hvx::load(L::multipliers(a) + 32 * cb);
        c.b = hvx::load(L::biases(a) + 32 * cb);
    }
};

// vector_math::selu_requantize with the layer's constants (L::selu(a): [10][kColumns], column order).
template <class L>
struct SeluCodes {
    using Constants = vector_math::SeluConstants;
    static void prepare(const typename L::Arguments & a, int cb, Constants & c) {
        const float * selu = L::selu(a) + 32 * cb;
        Vector<float> * fields = &c.positive_scale;
        for (int k = 0; k < 10; k++) fields[k] = hvx::load(selu + static_cast<size_t>(k) * L::kColumns);
    }
    [[gnu::always_inline]] static void codes(const Constants & c, Vector<float> (&rows)[4]) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) rows[r] = vector_math::selu_requantize(rows[r], c);
    }
    static bool increasing(const Constants &) { return false; }  // the exponent's polynomial need not be
};

// fp32 rows sum * scale + bias (the stream's: 32 scales, then 32 biases per column block) into L::rows(a) + pixel *
// L::row_stride(a) (128-byte aligned rows), the first L::row_columns(a) columns (at most kColumns).
template <class L, class G>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kColumnBlocks = L::kColumnBlocks;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename G::Sums> sums) {
        static_assert(!L::kPool && !G::kStrips);
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int columns = L::row_columns(a);
        const int stride = L::row_stride(a);
        float * const out = L::rows(a);
        Vector<float> scales[kColumnBlocks];
        Vector<float> biases[kColumnBlocks];
        Mask kept[kColumnBlocks];
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            const Vector<float> * constants = hvx::vectors(stream_constants<L>(L::stream(a), cb));
            scales[cb] = constants[0];
            biases[cb] = constants[1];
            const int count = columns - 32 * cb;
            kept[cb] = count >= 32 ? Mask::uniform(true) : Mask::first_bytes(count > 0 ? 4 * count : 0);
        }
        const int blocks = (columns + 31) / 32 < kColumnBlocks ? (columns + 31) / 32 : kColumnBlocks;
        const int first = (L::first_unit(a) + unit.index) * L::kRowBlocks * 64;
        int steps = (pixels - first + 3) / 4;
        steps = steps > L::kRowBlocks * 16 ? L::kRowBlocks * 16 : steps;
        // the last step's pixels: fewer than 4 at the end of the output, whose rows end the buffer
        const int left = pixels - first - 4 * (steps - 1);
        const int last_rows = left < 4 ? left : 4;
        if (stride == 8 && columns == 8) {  // rows of 8: a quad's in one vector
            for (int step = 0; step < steps; step++) {
                Vector<float> rows[4];
                quad_sums(sums.data + static_cast<size_t>(step / 16) * kColumnBlocks * 4 * kTileVectors, step % 16,
                          rows);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) rows[r] = rows[r] * scales[0] + biases[0];
                const Vector<float> low = interleave_chunks<32>(rows[1], rows[0]).low();
                const Vector<float> high = interleave_chunks<32>(rows[3], rows[2]).low();
                const Vector<float> quad = interleave_chunks<64>(high, low).low();
                float * at = out + static_cast<size_t>(first + 4 * step) * 8;
                if (step + 1 < steps || last_rows == 4) {
                    hvx::store(at, quad);
                } else {
                    store_masked(at, Mask::first_bytes(32 * last_rows), quad);
                }
            }
            return;
        }
        // kWhole: whole column blocks at vector boundaries, stored as whole vectors; the step's first `count` rows.
        const auto step_rows = [&]<bool kWhole>(int step, int count) __attribute__((always_inline)) {
            const Vector<uint8_t> * __restrict tile_sums =
                sums.data + static_cast<size_t>(step / 16) * kColumnBlocks * 4 * kTileVectors;
            float * pixel_rows = out + static_cast<size_t>(first + 4 * step) * stride;
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb++) {
                if (cb < blocks) {
                    Vector<float> rows[4];
                    quad_sums(tile_sums + static_cast<size_t>(cb) * 4 * kTileVectors, step % 16, rows);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        float * row = pixel_rows + static_cast<size_t>(r) * stride + 32 * cb;
                        if (r >= count) continue;
                        if constexpr (kWhole) {
                            hvx::store(row, rows[r] * scales[cb] + biases[cb]);
                        } else {
                            store_masked(row, kept[cb], rows[r] * scales[cb] + biases[cb]);
                        }
                    }
                }
            }
        };
        const auto all_steps = [&]<bool kWhole>() __attribute__((always_inline)) {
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

template <class L, class G, class Write>
using Schedule =
    schedule::Pipeline<typename L::Arguments,
                       schedule::Chain<schedule::Stage<Im2col<L, G>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                                       schedule::Stage<Multiply<L, G>, schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<Write, schedule::OnWorkers<1>>>>;

// The layer over its whole output in runs of at most kMaximumUnits units (L::first_unit(a): a.first_unit); a staged
// layer's lanes at the top of VTCM, the pipeline below them.
template <class L, class G, class Write>
runtime::Status run_units(runtime::Session & session, typename L::Arguments a) {
    const auto run = [&](runtime::Session & s) {
        const int units = G::units(a);
        for (int first = 0; first < units; first += schedule::kMaximumUnits) {
            a.first_unit = first;
            const int count = units - first < schedule::kMaximumUnits ? units - first : schedule::kMaximumUnits;
            if (const runtime::Status status = Schedule<L, G, Write>::run(s, a, count); !status) return status;
        }
        return runtime::Status{};
    };
    if constexpr (kStaged<L>) {
        fetch::Lanes * lanes = session.state<fetch::Lanes>();
        constexpr size_t kPoolBytes = fetch::pool_bytes(kStageBytes<L>);
        if (lanes != nullptr && kPoolBytes <= session.vtcm_bytes() / 4) {
            a.lanes = lanes;
            a.pool = session.vtcm() + session.vtcm_bytes() - kPoolBytes;
            runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - kPoolBytes));
            return run(below);
        }
    }
    return run(session);
}

// Codes requantized by R into the layer's maps, in strips where the layer and the map allow.
template <class L, class R>
runtime::Status run_codes(runtime::Session & session, const typename L::Arguments & a) {
    if constexpr (L::kStripRows > 0) {
        if (Strips<L>::usable(a)) return run_units<L, Strips<L>, WriteCodes<L, Strips<L>, R>>(session, a);
    }
    return run_units<L, Tiles<L>, WriteCodes<L, Tiles<L>, R>>(session, a);
}

// fp32 rows (WriteRows).
template <class L>
runtime::Status run_rows(runtime::Session & session, const typename L::Arguments & a) {
    return run_units<L, Tiles<L>, WriteRows<L, Tiles<L>>>(session, a);
}

}  // namespace benzene::kernels::convolution_int8
