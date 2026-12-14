#pragma once

#include "dsp/primitives/convolution_int8/tiling.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/primitive.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/transpose.h"

namespace benzene::primitives::convolution_int8 {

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
            if (row < 0 || row >= L::height(a) || column < 0 || column >= L::width(a)) return nullptr;
        }
        return L::input(a) + (static_cast<size_t>(row) * L::width(a) + column) * L::kChannels;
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
        const int height = L::height(a);
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        if constexpr (L::kChannels == 32) {
            const Vector<uint8_t> padding32 = padding_quad(a);
            const Vector<uint8_t> pad_line = line_of_pixels(padding32);
            for (int k = 0; k < G::kOutputTiles + 2; k++) {
                const int row = y - 1 + k;
                Vector<uint8_t> * row_tiles = activations + static_cast<size_t>(k) * G::kRowTiles * kVectors;
                if (row < 0 || row >= height) {
                    for (int tap = 0; tap < 3; tap++) {
                        for (int q = 0; q < 16; q++) row_tiles[static_cast<size_t>(tap) * kVectors + q] = pad_line;
                    }
                } else {
                    row_taps32(L::input(a) + static_cast<size_t>(row) * row_bytes, L::width(a), x, 16, padding32,
                               row_tiles, 0);
                }
            }
            return;
        }
        const Pairs padding = padding_pairs(a);
        for (int k = 0; k < G::kOutputTiles + 2; k++) {
            const int row = y - 1 + k;
            Vector<uint8_t> * row_tiles = activations + static_cast<size_t>(k) * G::kRowTiles * kVectors;
            if (row < 0 || row >= height) {
                padding_lines(padding, row_tiles, 3, 0, 16);
            } else {
                row_taps(L::input(a) + static_cast<size_t>(row) * row_bytes, L::width(a), x, 16, padding, row_tiles, 0);
            }
        }
    }

    static void prefetch_strip(const A & a, int unit) {
        if (unit >= G::units(a)) return;
        const auto [y, x] = G::origin(a, unit);
        const int first_row = y > 0 ? y - 1 : 0;
        const int end_row = y + G::kOutputTiles + 1 < L::height(a) ? y + G::kOutputTiles + 1 : L::height(a);
        const int first_column = x >= 2 ? x - 2 : 0;
        const int end_column = x + 66 < L::width(a) ? x + 66 : L::width(a);
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        if (end_row <= first_row) return;
        if (row_bytes > 0xFFFF) {
            vector::prefetch_bytes(L::input(a) + static_cast<size_t>(first_row) * row_bytes,
                                   (end_row - first_row) * row_bytes);
            return;
        }
        vector::prefetch_to_l2(
            L::input(a) + static_cast<size_t>(first_row) * row_bytes + static_cast<size_t>(first_column) * L::kChannels,
            static_cast<uint32_t>(end_column - first_column) * L::kChannels, static_cast<uint32_t>(row_bytes),
            static_cast<uint32_t>(end_row - first_row));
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
        const int height = L::height(a);
        const int width = L::width(a);
        const size_t row_bytes = static_cast<size_t>(width) * L::kChannels;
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
                if (row < 0 || row >= height) {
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
                const uint8_t * input_row = L::input(a) + static_cast<size_t>(row) * row_bytes;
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
        const int width = L::width(a);
        const size_t row_bytes = static_cast<size_t>(width) * L::kChannels;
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
        int first_row = scale * (first / output_columns) - (L::kTaps == 9 ? 1 : 0);
        int end_row = scale * (last / output_columns) + (L::kPool ? 2 : 1) + (L::kTaps == 9 ? 1 : 0);
        if (first_row < 0) first_row = 0;
        if (end_row > L::height(a)) end_row = L::height(a);
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels;
        if (row_bytes > 0xFFFF || end_row - first_row > 0xFF) {
            vector::prefetch_bytes(L::input(a) + static_cast<size_t>(first_row) * row_bytes,
                                   (end_row - first_row) * row_bytes);
            return;
        }
        vector::prefetch_to_l2(L::input(a) + static_cast<size_t>(first_row) * row_bytes,
                               static_cast<uint32_t>(row_bytes), static_cast<uint32_t>(row_bytes),
                               static_cast<uint32_t>(end_row - first_row));
    }

    static bool single_channel_row(const A & a, int block, Vector<uint8_t> * tile) {
        const int width = L::width(a);
        const int height = L::height(a);
        const long total = static_cast<long>(height) * width;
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
            const bool upper_inside = upper >= 0 && upper < height;
            const bool lower_inside = n < 64 && upper + 1 < height;
            if (!upper_inside && !lower_inside) continue;
#pragma clang loop unroll(full)
            for (int dx = 0; dx < 3; dx++) {
                const long start = static_cast<long>(upper) * width + x + dx - 1;
                if (start < 0 || start + 256 > total) return false;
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
            const bool interior = L::kTaps == 1 || (center_row >= 1 && last_row + 1 < height && center_column >= 1 &&
                                                    last_column + 1 < width);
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

}
