#pragma once

#include "dsp/primitives/native_int8/rows.h"

namespace benzene::primitives::native_int8 {

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O>
    requires Weighted<A, kWeight>
struct RowKernel {
    static constexpr Engine kEngine = Engine::kHmx;
    static constexpr int kBlocks = O::kBlocks;
    using W = Kernel<kWeight, I::kTiles, kBlocks>;
    using B = Bias<kWeight, kBlocks>;
    static constexpr bool kDirect = RowsLayout<O, A>;
    static constexpr size_t kBlock = kBlocks * tile_int8::kTileBytes;
    static constexpr size_t kStep = kDirect ? 3 * kBlock : kBlock;
    static int units(const A & a) { return I::units(a); }
    static constexpr size_t kCenter = kDirect ? kBlock : 0;
    static size_t output_stride(const A & a, int segments) {
        if constexpr (kDirect)
            return O::row_bytes(a);
        else
            return segments * kBlock;
    }
};

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O>
    requires Weighted<A, kWeight> && (!I::kGray)
struct ConvolveRows : RowKernel<A, kWeight, I, O> {
    using Base = RowKernel<A, kWeight, I, O>;
    static void run(const A & a, Unit u, In<I, typename I::Access> input, Resident<typename Base::W> filter,
                    Shared<typename Base::B> bias, Shared<Border<I::kBlocks, I::kPadding>> border, Out<O> output) {
        constexpr int kTileRow = 3 * I::kBlocks;
        constexpr size_t kBytes = kTileRow * tile_int8::kTileBytes;
        const int segments = I::full(a);
        const int height = I::height(a);
        const size_t stride = input.stride / (I::kPool ? 1 : 2);
        const size_t pitch = Base::output_stride(a, segments);
        const auto row = [&](int y) { return input.data + static_cast<size_t>(y & I::kMask) * stride; };
        for (int r = 0; r < 2; ++r) {
            const int y = 2 * u.index + r;
            const bool last = y + 1 == height;
            auto * top = y ? row(y - 1) : border.data;
            auto * mid = row(y);
            auto * bottom = last ? border.data : row(y + 1);
            auto * dst = output.data + r * pitch + Base::kCenter;
            for (int s = 0; s < segments; s++) {
                tile_int8::multiply_packed_saturated_3row<kTileRow>(top, mid, bottom, filter.data, bias.data,
                                                                    O::kBlocks, dst, tile_int8::kTileBytes);
                top += y ? kBytes : 0;
                mid += kBytes;
                bottom += last ? 0 : kBytes;
                dst += Base::kStep;
            }
        }
    }
};

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O>
    requires Weighted<A, kWeight> && I::kGray
struct ConvolveGray : RowKernel<A, kWeight, I, O> {
    using Base = RowKernel<A, kWeight, I, O>;
    static void run(const A & a, In<I> input, Resident<typename Base::W> filter, Shared<typename Base::B> bias,
                    Out<O> output) {
        const auto * src = input.data;
        const int segments = I::segments(a);
        const size_t pitch = Base::output_stride(a, segments);
        for (int r = 0; r < 2; ++r) {
            auto * dst = output.data + r * pitch + Base::kCenter;
            for (int s = 0; s < segments; ++s) {
                tile_int8::multiply_packed_saturated_tile<1>(src, filter.data, bias.data, O::kBlocks, dst,
                                                             tile_int8::kTileBytes);
                src += tile_int8::kTileBytes;
                dst += Base::kStep;
            }
        }
    }
};

template <class A, int kWeight, RowsLayout<A> I, OutputLayout<A, I> O, int kSlots>
    requires Weighted<A, kWeight> && I::kHybrid
struct ConvolveTail {
    static constexpr Engine kEngine = Engine::kHmx;
    static int units(const A & a) { return I::units(a); }
    static void run(When<HasTail<I>, In<Tail<I, O, kSlots, true>>> in,
                    Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> w, Shared<Bias<kWeight, O::kBlocks>> bias,
                    Out<Tail<I, O, kSlots, false>> out) {
        if (in.active)
            tile_int8::multiply_packed_saturated_tile<I::kTiles>(in.value.data, w.data, bias.data, O::kBlocks, out.data,
                                                                 tile_int8::kTileBytes);
    }
};

}
