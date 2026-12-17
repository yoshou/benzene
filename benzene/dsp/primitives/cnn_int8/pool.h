#pragma once

#include "dsp/primitives/cnn_int8/tap.h"

namespace benzene::primitives::cnn_int8 {

template <class A, RowsLayout<A> I, PoolLayout<A, I> O, int kSlots, TapPort<A> Tap, class... Extra>
struct Pool {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return valid_tap<Tap, I, O>(a); }
    static int units(const A & a) { return I::units(a); }
    [[gnu::noinline]] static void pool_into_hybrid_next_ring(const A & a, const Vector<uint8_t> * sums,
                                                             const Vector<uint8_t> * tail_sums, size_t sum_row_vectors,
                                                             Vector<uint8_t> * ring_row) {
        constexpr int kBlocks = O::kBlocks;
        constexpr size_t kNextSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
        constexpr size_t kNextCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const int width = I::width(a);
        const int full = I::full(a);
        const bool half_tail = I::tail(a);
        const int tail_pixels = I::remainder(a);
        const int next_width = O::width(a);
        const int next_full = O::full(a);
        const int next_tail_pixels = O::remainder(a);
        const int tail_cap = O::three_quarter_tail(a) ? 12 : 8;

        Vector<uint8_t> * tail_center =
            ring_row + static_cast<size_t>(next_full) * kNextSegVectors + kBlocks * tail_cap;
        for (int s0 = 0; s0 < full; s0++) {
            const int s1 = s0 >> 1;
            const int half = (s0 & 1) * 8;
            const int valid_in = width - 64 * s0 < 64 ? width - 64 * s0 : 64;
            const int pooled_quads = valid_in / 8;
            if (s1 < next_full) {
                Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top =
                        sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + sum_row_vectors;
                    Vector<uint8_t> * destination =
                        center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                }
            } else {
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top =
                        sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + sum_row_vectors;
                    Vector<uint8_t> * destination = tail_center + static_cast<size_t>(cb) * tail_cap + half;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    const int clear_end =
                        (!half_tail && half == 0) ? tail_cap : (half + 8 < tail_cap ? half + 8 : tail_cap);
                    for (int q = pooled_quads; q < clear_end - half; q++) destination[q] = zero;
                }
            }
        }
        if (half_tail) {
            const int half = (full & 1) * 8;
            const int pooled_quads = tail_pixels / 8;
            for (int cb = 0; cb < kBlocks; cb++) {
                const Vector<uint8_t> * top = tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                const Vector<uint8_t> * bottom = top + 8;
                Vector<uint8_t> * destination = tail_center + static_cast<size_t>(cb) * tail_cap + half;
                tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                for (int q = pooled_quads; q < tail_cap - half; q++) destination[q] = zero;
            }
        }
        tile_int8::shift_hybrid_row_in_place<kBlocks>(ring_row, tail_center, 0, next_width, next_full, true,
                                                      next_tail_pixels, tail_cap, tail_cap);
    }

    static void run(const A & a, Unit u, In<Accumulated<I, O, kSlots>> input, Out<O> out, Extra... extra) {
        constexpr int kBlocks = O::kBlocks;
        const int full = I::full(a);
        const int width = I::width(a);
        const auto * sums = vector::vectors(input.data);
        const auto * tail_sums = tail_vectors(extra...);
        const size_t sum_row_vectors = static_cast<size_t>(full * kBlocks) * tile_int8::kTileVectors;
        tap<Tap, I, O>(a, u.index, sums, sum_row_vectors, tail_sums);

        const auto zero = Vector<uint8_t>::zero();
        const int next_width = O::width(a);
        auto * ring_base = vector::vectors(out.data);
        const size_t out_row_vectors = O::row_bytes(a) / vector::kVectorBytes;
        constexpr size_t kNextSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
        constexpr size_t kNextCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;

        for (int p = 0; p < I::kPairs; ++p) {
            const auto * pair_sums = sums + static_cast<size_t>(2 * p) * sum_row_vectors;
            const auto * pair_tail =
                tail_sums != nullptr ? tail_sums + static_cast<size_t>(p * kBlocks) * tile_int8::kTileVectors : nullptr;
            auto * ring_row = ring_base + static_cast<size_t>(p) * out_row_vectors;
            if constexpr (O::kHybrid) {
                if (O::tail(a)) {
                    pool_into_hybrid_next_ring(a, pair_sums, pair_tail, sum_row_vectors, ring_row);
                    continue;
                }
            }
            const int segments0 = I::segments(a);
            for (int s0 = 0; s0 < full; s0++) {
                const int s1 = s0 >> 1;
                const int half = (s0 & 1) * 8;
                const int valid_in = width - 64 * s0 < 64 ? width - 64 * s0 : 64;
                const int pooled_quads = valid_in / 8;
                Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top =
                        pair_sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + sum_row_vectors;
                    Vector<uint8_t> * destination =
                        center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                    if (s0 + 1 == segments0 && (s0 & 1) == 0) {
                        Vector<uint8_t> * upper = center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + 8;
                        for (int q = 0; q < 8; q++) upper[q] = zero;
                    }
                }
            }
            if constexpr (I::kHybrid) {
                if (I::tail(a)) {
                    const int s1 = full >> 1;
                    const int half = (full & 1) * 8;
                    const int pooled_quads = I::remainder(a) / 8;
                    Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                    for (int cb = 0; cb < kBlocks; cb++) {
                        const Vector<uint8_t> * top = pair_tail + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                        const Vector<uint8_t> * bottom = top + 8;
                        Vector<uint8_t> * destination =
                            center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                        tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                        for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                        if ((full & 1) == 0) {
                            Vector<uint8_t> * upper =
                                center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + 8;
                            for (int q = 0; q < 8; q++) upper[q] = zero;
                        }
                    }
                }
            }
            tile_int8::shift_row_in_place<kBlocks>(ring_row, next_width, O::segments(a));
        }
    }
};

}
