#pragma once

#include "dsp/primitives/native_int8/tap.h"

namespace benzene::primitives::native_int8 {

template <class A, RowsLayout<A> I, ResultLayout<A> O, int kSlots, TapPort<A> Tap, class... Extra>
struct WriteRows {
    static constexpr Engine kEngine = Engine::kHvx;
    static constexpr int kScale = I::kScale * (O::kPool ? 2 : 1);
    static constexpr int kPixels = O::kPool ? 32 : 64;
    static constexpr int kBlocks = O::kBlocks;
    using Row = Vector<uint8_t>;

    static bool valid(const A & a) {
        return valid_tap<Tap, I, O>(a) && a.template write<typename O::Port>() && a.columns.extent % kScale == 0 &&
               a.width % kScale == 0 && O::fits(a.height / kScale, a.columns.extent / kScale);
    }
    static int units(const A & a) { return I::units(a); }

    static void segment(const A & a, int y, int index, int pixels, const Row * input, size_t stride) {
        const int count = O::kPool ? pixels / 2 : pixels;
        const int quads = (count + 3) / 4;
        auto * output = a.template write<typename O::Port>();
        if constexpr (O::kHwc) {
            alignas(128) Row pooled[kBlocks * 8];
            for (int cb = 0; cb < kBlocks; ++cb) {
                const auto * src = input + cb * tile_int8::kTileVectors;
                tile_int8::pool_native_segment(src, src + stride, pooled + cb * 8, quads);
            }
            auto * dst = output + (a.template column<kScale>(y) + kPixels * index) * O::kChannels;
            tile_int8::unpack_native_segment_to_hwc<kBlocks>(pooled, 8, 0, count, dst);
        } else {
            const int width = a.columns.extent / kScale;
            const int plane = tile_int8::plane_quads_of(a.height / kScale, width);
            auto * row = vector::vectors(tile_int8::align_tile_pointer(output)) + a.columns.offset / (4 * kScale) +
                         static_cast<size_t>(y) * tile_int8::row_quads_of(width) + index * (kPixels / 4);
            for (int cb = 0; cb < kBlocks; ++cb) {
                auto * dst = row + static_cast<size_t>(cb) * plane;
                const auto * src = input + cb * tile_int8::kTileVectors;
                if constexpr (O::kPool)
                    tile_int8::pool_native_segment(src, src + stride, dst, quads);
                else
                    for (int q = 0; q < quads; q++) dst[q] = src[q];
                const int tail = count - 4 * (quads - 1);
                if (tail < 4)
                    dst[quads - 1] = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(dst[quads - 1]) &
                                                                  tile_int8::tail_word_mask(tail));
            }
        }
    }

    static void run(const A & a, Unit u, In<Accumulated<I, O, kSlots>> input, Extra... extra) {
        constexpr size_t kStep = kBlocks * tile_int8::kTileVectors;
        const auto * sums = vector::vectors(input.data);
        const auto * tail = tail_vectors(extra...);
        const size_t stride = I::full(a) * kStep;
        tap<Tap, I, O>(a, u.index, sums, stride, tail);
        if constexpr (O::kHwc && !O::kPool) {
            tap<typename O::Port, I, O>(a, u.index, sums, stride, tail);
        } else {
            constexpr int kRows = O::kPool ? 1 : 2;
            const int first = I::first(a);
            const int end = I::end(a);
            const int width = I::width(a);
            for (int r = 0; r < kRows; ++r) {
                const int y = kRows * u.index + r;
                for (int s = first; s < end; ++s) {
                    const int pixels = width - 64 * s;
                    segment(a, y, s, pixels < 64 ? pixels : 64, sums + r * stride + s * kStep, stride);
                }
                if (tail && !a.columns.right) segment(a, y, I::full(a), I::remainder(a), tail + 8 * r, 8);
            }
        }
    }
};

}
