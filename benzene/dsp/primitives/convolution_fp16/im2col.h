#pragma once

#include "dsp/primitives/convolution_fp16/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/vector/prefetch.h"

namespace benzene::primitives::convolution_fp16 {

template <class A, Layout<A> L>
struct Im2col {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Activations<L>> activations) {
        const Position origin = unit_origin<L>(a, unit.index);
        const int first_set = L::kTileSets * part.index / kParts;
        const int end_set = L::kTileSets * (part.index + 1) / kParts;
        prefetch_sets(a, unit_origin<L>(a, unit.index + 1), first_set, end_set);
        const int pixels = L::output_height(a) * L::output_width(a);
        for (int set = first_set; set < end_set; set++) {
            const Vector<_Float16> * sources[32];
            if constexpr (L::kFlat) {
                const int tap = set % L::kTaps;
                const int dy = tap / L::kTapColumns - L::kTapRows / 2;
                const int dx = tap % L::kTapColumns - L::kTapColumns / 2;
                Position at = advance(origin, set / L::kTaps * 32, L::output_width(a));
                for (int p = 0; p < 32; p++) {
                    const int y = at.y * L::kStride + dy;
                    const int x = at.x * L::kStride + dx;
                    sources[p] = source(a, at.pixel < pixels, y, x);
                    step(at, L::output_width(a));
                }
            } else {
                const int y = origin.y * L::kStride - L::kTapRows / 2 + set / L::kTapColumns;
                const int x = origin.x * L::kStride + set % L::kTapColumns - L::kTapColumns / 2;
                if (set % L::kTapColumns == 0 &&
                    static_cast<size_t>(L::width(a)) * L::kChannels * sizeof(_Float16) > 0xFFFFu) {
                    const int ny = y + 1;
                    const int nx = origin.x * L::kStride - L::kTapColumns / 2;
                    const int cx0 = nx > 0 ? nx : 0;
                    const int cx1 = nx + 31 * L::kStride + L::kTapColumns < L::width(a)
                                        ? nx + 31 * L::kStride + L::kTapColumns
                                        : L::width(a);
                    if (ny >= 0 && ny < L::height(a) && cx1 > cx0) {
                        vector::prefetch_bytes(
                            L::input(a) + (static_cast<size_t>(ny) * L::width(a) + cx0) * L::kChannels,
                            static_cast<size_t>(cx1 - cx0) * L::kChannels * sizeof(_Float16));
                    }
                }
                Vector<_Float16> * out =
                    activations.data + static_cast<size_t>(set) * L::kChannelTiles * fp16::kVectors;
                if (y >= 0 && y < L::height(a) && x >= 0 && x + 31 * L::kStride < L::width(a) &&
                    origin.x + 32 <= L::output_width(a)) {
                    lines(vector::vectors(L::input(a) + (static_cast<size_t>(y) * L::width(a) + x) * L::kChannels),
                          out);
                    continue;
                }
                for (int p = 0; p < 32; p++) {
                    sources[p] = source(a, origin.x + p < L::output_width(a), y, x + p * L::kStride);
                }
            }
            Vector<_Float16> * out = activations.data + static_cast<size_t>(set) * L::kChannelTiles * fp16::kVectors;
            for (int pair = 0; pair < L::kChannels / 64; pair++) {
#pragma clang loop unroll(full)
                for (int line = 0; line < 16; line++) {
                    Vector<_Float16> even = sources[2 * line][pair];
                    Vector<_Float16> odd = sources[2 * line + 1][pair];
                    if constexpr (L::kReluInput) {
                        even = max(even, Vector<_Float16>::zero());
                        odd = max(odd, Vector<_Float16>::zero());
                    }
                    const VectorPair<_Float16> lines = fp16::lines_of_rows(even, odd);
                    out[(2 * pair) * fp16::kVectors + line] = lines.low();
                    out[(2 * pair + 1) * fp16::kVectors + line] = lines.high();
                }
            }
        }
    }

    static void prefetch_sets(const A & a, const Position & origin, int first_set, int end_set) {
        const int pixels = L::output_height(a) * L::output_width(a);
        if (origin.pixel >= pixels || first_set >= end_set) return;
        const uint32_t pixel_bytes = static_cast<uint32_t>(L::kChannels) * sizeof(_Float16);
        int y;
        int end_y;
        int x;
        int end_x;
        if constexpr (L::kFlat) {
            const int first = origin.pixel + first_set / L::kTaps * 32;
            int end = origin.pixel + ((end_set - 1) / L::kTaps + 1) * 32;
            end = end < pixels ? end : pixels;
            if (first >= end) return;
            if constexpr (L::kTaps == 1 && L::kStride == 1) {
                vector::prefetch_to_l2(L::input(a) + static_cast<size_t>(first) * L::kChannels, pixel_bytes,
                                       pixel_bytes, static_cast<uint32_t>(end - first));
                return;
            }
            const int row = first / L::output_width(a);
            const int last_row = (end - 1) / L::output_width(a);
            y = row * L::kStride - L::kTapRows / 2;
            end_y = last_row * L::kStride + L::kTapRows / 2 + 1;
            x = row == last_row ? (first - row * L::output_width(a)) * L::kStride - L::kTapColumns / 2 : 0;
            end_x = row == last_row ? (end - 1 - row * L::output_width(a)) * L::kStride + L::kTapColumns / 2 + 1
                                    : L::width(a);
        } else {
            y = origin.y * L::kStride - L::kTapRows / 2 + first_set / L::kTapColumns;
            end_y = origin.y * L::kStride - L::kTapRows / 2 + (end_set - 1) / L::kTapColumns + 1;
            x = origin.x * L::kStride - L::kTapColumns / 2;
            end_x = x + 31 * L::kStride + L::kTapColumns;
        }
        y = y > 0 ? y : 0;
        end_y = end_y < L::height(a) ? end_y : L::height(a);
        x = x > 0 ? x : 0;
        end_x = end_x < L::width(a) ? end_x : L::width(a);
        if (end_y <= y || end_x <= x) return;
        const size_t stride_bytes = static_cast<size_t>(L::width(a)) * pixel_bytes;
        const size_t box_width = static_cast<size_t>(end_x - x) * pixel_bytes;
        if (stride_bytes <= 0xFFFFu && box_width <= 0xFFFFu) {
            vector::prefetch_to_l2(L::input(a) + (static_cast<size_t>(y) * L::width(a) + x) * L::kChannels,
                                   static_cast<uint32_t>(box_width), static_cast<uint32_t>(stride_bytes),
                                   static_cast<uint32_t>(end_y - y));
        } else {
            // Prefetch the bottom (newest) row slice with 1D prefetch_bytes to avoid 16-bit l2fetch stride overflow.
            vector::prefetch_bytes(L::input(a) + (static_cast<size_t>(end_y - 1) * L::width(a) + x) * L::kChannels,
                                   box_width);
        }
    }

    [[gnu::always_inline]] static void lines(const Vector<_Float16> * first, Vector<_Float16> * out) {
        constexpr int kPixelVectors = L::kChannels / 64;
        for (int pair = 0; pair < kPixelVectors; pair++) {
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) {
                Vector<_Float16> even = first[(2 * line) * L::kStride * kPixelVectors + pair];
                Vector<_Float16> odd = first[(2 * line + 1) * L::kStride * kPixelVectors + pair];
                if constexpr (L::kReluInput) {
                    even = max(even, Vector<_Float16>::zero());
                    odd = max(odd, Vector<_Float16>::zero());
                }
                const VectorPair<_Float16> pairs = fp16::lines_of_rows(even, odd);
                out[(2 * pair) * fp16::kVectors + line] = pairs.low();
                out[(2 * pair + 1) * fp16::kVectors + line] = pairs.high();
            }
        }
    }

    [[gnu::always_inline]] static const Vector<_Float16> * source(const A & a, bool valid, int y, int x) {
        return vector::vectors(valid && y >= 0 && y < L::height(a) && x >= 0 && x < L::width(a)
                                   ? L::input(a) + (static_cast<size_t>(y) * L::width(a) + x) * L::kChannels
                                   : kZeroPixel);
    }
};

}
