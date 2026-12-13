#pragma once

#include "dsp/primitives/native_int8/rows.h"

namespace benzene::primitives::native_int8 {

template <class A, InputPort<A> Port, RowsLayout<A> I>
    requires(!I::kPool && I::kScale == 1)
struct ReadRows {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return a.template read<Port>() && I::fits(a.height, a.columns.extent); }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, Out<I> rows) {
        const auto * image = a.template read<Port>();
        const size_t pitch = I::row_bytes(a);
        for (int r = 0; r < 2; r++) {
            const int y = 2 * u.index + r;
            auto * dst = vector::vectors(rows.data + r * pitch);
            if constexpr (I::kGray) {
                tile_int8::pack_single_channel_row(image + a.columns.offset, a.height, a.width, a.columns.extent, y,
                                                   dst);
            } else if constexpr (I::kHwc) {
                tile_int8::pack_hwc_row_to_ring<I::kBlocks>(image + a.template column<1>(y) * I::kChannels,
                                                            I::kPadding ? a.padding_codes : nullptr, a.width,
                                                            I::full(a), I::tail(a), I::remainder(a), dst);
            } else {
                auto * map = vector::vectors(tile_int8::align_tile_pointer(image));
                tile_int8::shift_native_map_row<I::kBlocks>(map + a.columns.offset / 4, y, a.width,
                                                            tile_int8::row_quads_of(a.columns.extent),
                                                            tile_int8::plane_quads_of(a.height, a.columns.extent),
                                                            I::full(a), I::tail(a), I::remainder(a), dst);
            }
        }
    }
};

template <class A, RowsLayout<A> I, class T>
    requires I::kHybrid
struct GatherTail {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return I::tail(a) ? I::units(a) : 0; }
    static void run(const A & a, Unit u, When<HasTail<I>, In<I, typename I::Access>> rows, Out<T> output) {
        const size_t stride = rows.value.stride / ((I::kPool ? 1 : 2) * vector::kVectorBytes);
        const size_t offset = static_cast<size_t>(I::full(a)) * 3 * I::kBlocks * tile_int8::kTileVectors;
        tile_int8::pack_half_tail_pair<I::kBlocks, I::kMask, I::kPadding>(
            vector::vectors(rows.value.data), stride, offset, I::height(a), u.index, vector::vectors(output.data),
            I::kPadding ? a.padding_codes : nullptr);
    }
};

}
