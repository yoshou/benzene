#pragma once

#include "dsp/primitives/cnn_int8/rows.h"

namespace benzene::primitives::cnn_int8 {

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
        if constexpr (kDirect) {
            constexpr size_t kSegment = 3 * kBlock;
            if constexpr (O::kHybrid) {
                const size_t tail_bytes = O::three_quarter_tail(a)
                                              ? static_cast<size_t>(3 * O::kBlocks * 12) * vector::kVectorBytes
                                              : (O::half_tail(a) ? kSegment / 2 : 0);
                return tile_int8::round_up_tile(static_cast<size_t>(segments) * kSegment + tail_bytes);
            }
            return static_cast<size_t>(segments) * kSegment;
        } else {
            return static_cast<size_t>(segments) * kBlock;
        }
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
        const size_t stride = input.stride / I::kSlotRows;
        const size_t pitch = Base::output_stride(a, segments);
        const int y0 = I::kUnitRows * u.index;
        if constexpr ((I::kRingRows & (I::kRingRows - 1)) == 0) {
            auto row = [&](int y) { return input.data + static_cast<size_t>(I::ring_index(y)) * stride; };
#pragma clang loop unroll(full)
            for (int r = 0; r < I::kUnitRows; ++r) {
                const bool first = (r == 0) && (y0 == 0);
                const bool last = (r == I::kUnitRows - 1) && (y0 + I::kUnitRows == height);
                tile_int8::convolve_3row_segments<kTileRow, O::kBlocks, Base::kStep>(
                    first ? border.data : row(y0 + r - 1), row(y0 + r), last ? border.data : row(y0 + r + 1),
                    first ? 0 : kBytes, last ? 0 : kBytes, filter.data, bias.data,
                    output.data + r * pitch + Base::kCenter, segments);
            }
        } else if constexpr (I::kRingRows % I::kUnitRows == 0) {
            constexpr int kBlocks = I::kRingRows / I::kUnitRows;
            const uint32_t slot = static_cast<uint32_t>(u.index) % static_cast<uint32_t>(kBlocks);
            const size_t block_stride = static_cast<size_t>(I::kUnitRows) * stride;
            const uint8_t * const curr0 = input.data + static_cast<size_t>(slot) * block_stride;
            const uint8_t * const ring_end = input.data + static_cast<size_t>(I::kRingRows) * stride;
            const uint8_t * const prev0 = y0 == 0 ? border.data : (slot == 0 ? ring_end : curr0) - stride;
            const uint8_t * const next_end =
                (y0 + I::kUnitRows == height) ? border.data : (slot + 1 == kBlocks ? input.data : curr0 + block_stride);
#pragma clang loop unroll(full)
            for (int r = 0; r < I::kUnitRows; ++r) {
                const bool first = (r == 0) && (y0 == 0);
                const bool last = (r == I::kUnitRows - 1) && (y0 + I::kUnitRows == height);
                const uint8_t * const prev = (r == 0) ? prev0 : curr0 + static_cast<size_t>(r - 1) * stride;
                const uint8_t * const curr = curr0 + static_cast<size_t>(r) * stride;
                const uint8_t * const next = (r == I::kUnitRows - 1) ? next_end : curr + stride;
                tile_int8::convolve_3row_segments<kTileRow, O::kBlocks, Base::kStep>(
                    prev, curr, next, first ? 0 : kBytes, last ? 0 : kBytes, filter.data, bias.data,
                    output.data + r * pitch + Base::kCenter, segments);
            }
        } else {
            const uint8_t * const ring_end = input.data + static_cast<size_t>(I::kRingRows) * stride;
            const auto step_next = [&](const uint8_t * p) {
                p += stride;
                return p == ring_end ? input.data : p;
            };
            const uint8_t * prev = y0 ? input.data + static_cast<size_t>(I::ring_index(y0 - 1)) * stride : border.data;
            const uint8_t * curr = y0 ? step_next(prev) : input.data;
#pragma clang loop unroll(full)
            for (int r = 0; r < I::kUnitRows; ++r) {
                const bool first = (r == 0) && (y0 == 0);
                const bool last = (r == I::kUnitRows - 1) && (y0 + I::kUnitRows == height);
                const uint8_t * next = last ? border.data : step_next(curr);
                tile_int8::convolve_3row_segments<kTileRow, O::kBlocks, Base::kStep>(
                    first ? border.data : prev, curr, next, first ? 0 : kBytes, last ? 0 : kBytes, filter.data,
                    bias.data, output.data + r * pitch + Base::kCenter, segments);
                prev = curr;
                curr = next;
            }
        }
    }
};

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O, int kSlots = 4>
    requires Weighted<A, kWeight> && I::kGray && (!I::kHybrid)
struct ConvolveGray : RowKernel<A, kWeight, I, O> {
    using Base = RowKernel<A, kWeight, I, O>;
    static void run(const A & a, In<I> input, Resident<typename Base::W> filter, Shared<typename Base::B> bias,
                    Out<O> output) {
        const auto * src = input.data;
        const int segments = I::segments(a);
        const size_t pitch = Base::output_stride(a, segments);
        const size_t row_bytes = static_cast<size_t>(segments) * tile_int8::kTileBytes;
        tile_int8::convolve_gray_rows<O::kBlocks, Base::kStep, I::kPairs>(
            src, row_bytes, filter.data, bias.data, output.data + Base::kCenter, pitch, segments, nullptr, nullptr);
    }
};

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O, int kSlots = 4>
    requires Weighted<A, kWeight> && I::kGray && I::kHybrid
struct ConvolveGrayHybrid : RowKernel<A, kWeight, I, O> {
    using Base = RowKernel<A, kWeight, I, O>;
    static void run(const A & a, In<I> input, Resident<typename Base::W> filter, Shared<typename Base::B> bias,
                    Out<O> output, Out<Tail<I, O, kSlots, false>> tail_out) {
        const auto * src = input.data;
        const int segments = I::full(a);
        const size_t pitch = Base::output_stride(a, segments);
        const size_t row_bytes = static_cast<size_t>(segments) * tile_int8::kTileBytes;
        const bool has_tail = I::tail(a);
        tile_int8::convolve_gray_rows<O::kBlocks, Base::kStep, I::kPairs>(
            src, row_bytes, filter.data, bias.data, output.data + Base::kCenter, pitch, segments,
            has_tail ? src + I::kUnitRows * row_bytes : nullptr, has_tail ? tail_out.data : nullptr);
    }
};

template <class A, int kWeight, RowsLayout<A> I, OutputLayout<A, I> O, int kSlots>
    requires Weighted<A, kWeight> && I::kHybrid
struct ConvolveTail {
    static constexpr Engine kEngine = Engine::kHmx;
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, When<HasTail<I>, In<Tail<I, O, kSlots, true>>> in,
                    Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> w, Shared<Bias<kWeight, O::kBlocks>> bias,
                    Out<Tail<I, O, kSlots, false>> out) {
        if (in.active) {
            const int count = I::tail_tiles(a);
            for (int p = 0; p < count; ++p) {
                tile_int8::multiply_packed_saturated_tile<I::kTiles, O::kBlocks>(
                    in.value.data + static_cast<size_t>(p * I::kTiles) * tile_int8::kTileBytes, w.data, bias.data,
                    out.data + static_cast<size_t>(p * O::kBlocks) * tile_int8::kTileBytes, tile_int8::kTileBytes);
            }
        }
    }
};

}
