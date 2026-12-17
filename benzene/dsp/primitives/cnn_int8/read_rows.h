#pragma once

#include "dsp/primitives/cnn_int8/rows.h"

namespace benzene::primitives::cnn_int8 {

template <class A, InputPort<A> Port, RowsLayout<A> I>
    requires(!I::kPool && I::kScale == 1)
struct ReadRows {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return a.template read<Port>() && I::fits(a.height, a.columns.extent); }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, Out<I> rows) {
        const auto * image = a.template read<Port>();
        const size_t pitch = I::row_bytes(a);
        if constexpr (I::kGray && I::kUnitRows == 4) {
            if (a.width >= 480 && (a.columns.extent & 127) != 0) {
                Vector<uint8_t> * tail_dst = I::tail(a) ? vector::vectors(rows.data + I::kUnitRows * pitch) : nullptr;
                tile_int8::pack_single_channel_4rows(image + a.columns.offset, a.height, a.width, a.columns.extent,
                                                     I::kUnitRows * u.index, vector::vectors(rows.data),
                                                     pitch / vector::kVectorBytes, I::full(a), tail_dst);
                return;
            }
        }
        for (int r = 0; r < I::kUnitRows; r++) {
            const int y = I::kUnitRows * u.index + r;
            auto * dst = vector::vectors(rows.data + r * pitch);
            if constexpr (I::kGray) {
                Vector<uint8_t> * tail_dst =
                    I::tail(a) ? vector::vectors(rows.data + I::kUnitRows * pitch) + 8 * r : nullptr;
                tile_int8::pack_single_channel_row(image + a.columns.offset, a.height, a.width, a.columns.extent, y,
                                                   dst, I::full(a), tail_dst);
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
        const size_t stride = rows.value.stride / (I::kSlotRows * vector::kVectorBytes);
        const size_t offset = static_cast<size_t>(I::full(a)) * 3 * I::kBlocks * tile_int8::kTileVectors;
        if constexpr (I::kThreeQuarter) {
            if (I::three_quarter_tail(a)) {
                tile_int8::pack_three_quarter_tail_quad<I::kBlocks, I::kRingRows, I::kPadding>(
                    vector::vectors(rows.value.data), stride, offset, I::height(a), u.index,
                    vector::vectors(output.data), I::kPadding ? a.padding_codes : nullptr);
                return;
            }
        }
        for (int p = 0; p < I::kPairs; ++p) {
            tile_int8::pack_half_tail_pair<I::kBlocks, I::kRingRows, I::kPadding>(
                vector::vectors(rows.value.data), stride, offset, I::height(a), I::kPairs * u.index + p,
                vector::vectors(output.data) + static_cast<size_t>(p * I::kTiles) * tile_int8::kTileVectors,
                I::kPadding ? a.padding_codes : nullptr);
        }
    }
};

}
