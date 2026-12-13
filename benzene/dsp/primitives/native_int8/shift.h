#pragma once

#include "dsp/primitives/native_int8/tap.h"

namespace benzene::primitives::native_int8 {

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
        for (int r = 0; r < 2; ++r) {
            auto * row = pair + r * stride;
            if constexpr (I::kHybrid)
                tile_int8::shift_hybrid_row_in_place<O::kBlocks>(row, tail, r, I::width(a), I::full(a), I::tail(a),
                                                                 I::remainder(a));
            else
                tile_int8::shift_row_in_place<O::kBlocks>(row, I::width(a), I::segments(a));
        }
    }
};

}
