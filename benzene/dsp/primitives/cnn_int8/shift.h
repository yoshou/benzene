#pragma once

#include "dsp/primitives/cnn_int8/tap.h"

namespace benzene::primitives::cnn_int8 {

template <class A, RowsLayout<A> I, ShiftLayout<A, I> O, TapPort<A> Tap = void, class... Extra>
struct Shift {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return valid_tap<Tap, I, O>(a); }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, Update<O> rows, Extra... extra) {
        const auto * tail = tail_vectors(extra...);
        auto * pair = vector::vectors(rows.data);
        const auto stride = O::row_bytes(a) / vector::kVectorBytes;
        tap<Tap, I, O, true>(a, u.index, pair, stride, tail);
        if constexpr (I::kThreeQuarter) {
            if (I::three_quarter_tail(a)) {
                constexpr int kBlocks = O::kBlocks;
                constexpr size_t kTileGroup = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;
                constexpr size_t kSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
                const int full = I::full(a);
                const int width = I::width(a);
                const int rem = I::remainder(a);
                for (int r = 0; r < 4; ++r) {
                    auto * row = pair + r * stride;
                    auto * tail_center = row + static_cast<size_t>(full) * kSegVectors + kBlocks * 12;
                    for (int cb = 0; cb < kBlocks; ++cb) {
                        const auto * t0 = tail + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                        const auto * t1 = t0 + kTileGroup;
                        const auto * t2 = t1 + kTileGroup;
                        auto * dst = tail_center + static_cast<size_t>(cb) * 12;
                        if (r == 0) {
                            tile_int8::copy_vectors_12(dst, t0);
                        } else if (r == 1) {
                            tile_int8::copy_vectors_4(dst, t0 + 12);
                            tile_int8::copy_vectors_8(dst + 4, t1);
                        } else if (r == 2) {
                            tile_int8::copy_vectors_8(dst, t1 + 8);
                            tile_int8::copy_vectors_4(dst + 8, t2);
                        } else {
                            tile_int8::copy_vectors_12(dst, t2 + 4);
                        }
                    }
                    tile_int8::shift_hybrid_row_in_place<kBlocks>(row, tail_center, 0, width, full, true, rem, 12, 12);
                }
                return;
            }
        }
        for (int r = 0; r < I::kUnitRows; ++r) {
            auto * row = pair + r * stride;
            if constexpr (I::kHybrid) {
                if (I::tail(a)) {
                    const auto * tail_pair =
                        tail + static_cast<size_t>((r >> 1) * O::kBlocks) * tile_int8::kTileVectors;
                    tile_int8::shift_hybrid_row_in_place<O::kBlocks>(row, tail_pair, r & 1, I::width(a), I::full(a),
                                                                     true, I::remainder(a));
                } else
                    tile_int8::shift_row_in_place<O::kBlocks>(row, I::width(a), I::segments(a));
            } else {
                tile_int8::shift_row_in_place<O::kBlocks>(row, I::width(a), I::segments(a));
            }
        }
    }
};

}
