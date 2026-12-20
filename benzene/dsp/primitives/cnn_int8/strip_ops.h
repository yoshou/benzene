#pragma once

#include <type_traits>

#include "dsp/primitives/cnn_int8/strips.h"

namespace benzene::primitives::cnn_int8 {

template <StripArguments A, StripLayout<A> I, StripPackedRowsLayout<A> O, int kStride = 1, bool kNarrow = false,
          uint8_t kPadByte = 0>
    requires((kStride == 1 || kStride == 2) && O::kScale == I::kScale && O::kWidthDiv == I::kWidthDiv * kStride &&
             O::kRowMult == I::kRowMult && O::kRowTiles == (kNarrow ? 1 : 3 * I::kBlocks))
struct PackRowH3 {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, In<I> input, Out<O> output) {
        const int rows = I::rows_at(a, u.index);
        const int in_w = I::width(a);
        const size_t src_row_vecs = I::row_bytes(a) / vector::kVectorBytes;
        const size_t src_block_vecs = I::block_stride(a) / vector::kVectorBytes;
        const size_t dst_row_vecs = O::row_bytes(a) / vector::kVectorBytes;
        constexpr size_t kSegVecs = static_cast<size_t>(O::kRowTiles) * tile_int8::kTileVectors;
        const auto * src = vector::vectors(input.data);
        auto * dst = vector::vectors(output.data);
        for (int ry = 0; ry < rows; ++ry) {
            const Vector<uint8_t> * row_src = src + static_cast<size_t>(ry) * src_row_vecs;
            Vector<uint8_t> * row_dst = dst + static_cast<size_t>(ry) * dst_row_vecs;
            if constexpr (kStride == 1) {
                tile_int8::pack_native_h3_s1_row<I::kBlocks, kNarrow>(row_src, src_block_vecs, in_w, kPadByte, row_dst,
                                                                      kSegVecs);
            } else {
                tile_int8::pack_native_h3_s2_row<I::kBlocks, kNarrow>(row_src, src_block_vecs, in_w, kPadByte, row_dst,
                                                                      kSegVecs);
            }
        }
    }
};

template <StripArguments A, InputPort<A> Port, int kChannels, StripPackedRowsLayout<A> O, int kStride = 1,
          uint8_t kPadByte = 0>
    requires((kStride == 1 || kStride == 2) && kChannels % 32 == 0 && O::kWidthDiv == O::kScale * kStride &&
             O::kRowTiles == 3 * (kChannels / 32))
struct PackMapRowH3 {
    static constexpr Engine kEngine = Engine::kHvx;
    static constexpr int kBlocks = kChannels / 32;
    static bool valid(const A & a) { return a.template read<Port>() != nullptr; }
    static int units(const A & a) { return O::units(a); }
    static void run(const A & a, Unit u, Out<O> output) {
        const int in_h = O::height(a);
        const int in_w = a.width / O::kScale;
        const int y0 = u.index * O::unit_rows(a);
        const int rows = O::rows_at(a, u.index);
        const int in_row_quads = tile_int8::row_quads_of(in_w);
        const size_t in_plane_quads = static_cast<size_t>(tile_int8::plane_quads_of(in_h, in_w));
        const size_t dst_row_vecs = O::row_bytes(a) / vector::kVectorBytes;
        constexpr size_t kSegVecs = static_cast<size_t>(O::kRowTiles) * tile_int8::kTileVectors;
        const auto * base = vector::vectors(tile_int8::align_tile_pointer(a.template read<Port>()));
        auto * dst = vector::vectors(output.data);
        for (int ry = 0; ry < rows; ++ry) {
            const Vector<uint8_t> * row_src = base + static_cast<size_t>(y0 + ry) * in_row_quads;
            Vector<uint8_t> * row_dst = dst + static_cast<size_t>(ry) * dst_row_vecs;
            if constexpr (kStride == 1) {
                tile_int8::pack_native_h3_s1_row<kBlocks, false>(row_src, in_plane_quads, in_w, kPadByte, row_dst,
                                                                 kSegVecs);
            } else {
                tile_int8::pack_native_h3_s2_row<kBlocks, false>(row_src, in_plane_quads, in_w, kPadByte, row_dst,
                                                                 kSegVecs);
            }
        }
    }
};

template <StripArguments A, int kWeight, StripPackedRowsLayout<A> I, StripOutputLayout<A> O, int kStride = 1,
          uint8_t kPadByte = 0>
    requires Weighted<A, kWeight> && (kStride == 1 || kStride == 2) && (O::kScale == I::kScale * kStride) &&
             (O::kWidthDiv == I::kWidthDiv) && (I::kRowMult == kStride * O::kRowMult)
struct Multiply3RowStrip {
    static constexpr Engine kEngine = Engine::kHmx;
    using Access = std::conditional_t<kStride == 1, schedule::Stencil<1, 1>, schedule::Stencil<1, 0>>;
    static int units(const A & a) { return O::units(a); }
    static void run(const A & a, Unit u, In<I, Access> input, Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> filter,
                    Shared<Bias<kWeight, O::kBlocks>> bias, Shared<ZeroRow<I::kRowTiles, kPadByte>> pad,
                    Out<O> output) {
        const int in_h = I::height(a);
        const int in_r = I::unit_rows(a);
        const int out_r = O::unit_rows(a);
        const int y0 = u.index * out_r;
        const int rows = O::rows_at(a, u.index);
        const int segs = O::segments(a);
        const size_t in_row_bytes = I::row_bytes(a);
        const size_t out_row_bytes = O::row_bytes(a);
        constexpr size_t kSegStep = static_cast<size_t>(I::kRowTiles) * tile_int8::kTileBytes;
        const uint8_t * slots[3] = {
            u.index > 0 ? input.data + strip_ring_index<I::kDepth>(u.index - 1) * input.stride : nullptr,
            input.data + strip_ring_index<I::kDepth>(u.index) * input.stride,
            nullptr,
        };
        if constexpr (kStride == 1) {
            slots[2] = (u.index + 1) * in_r < in_h
                           ? input.data + strip_ring_index<I::kDepth>(u.index + 1) * input.stride
                           : nullptr;
        }
        const auto top_ptr = [&] [[gnu::always_inline]] (int ry) -> const uint8_t * {
            if (ry > 0) return slots[1] + static_cast<size_t>(kStride * ry - 1) * in_row_bytes;
            return slots[0] != nullptr ? slots[0] + static_cast<size_t>(in_r - 1) * in_row_bytes : pad.data;
        };
        const auto mid_ptr = [&] [[gnu::always_inline]] (int ry) -> const uint8_t * {
            return slots[1] + static_cast<size_t>(kStride * ry) * in_row_bytes;
        };
        const auto bot_ptr = [&] [[gnu::always_inline]] (int ry) -> const uint8_t * {
            if constexpr (kStride == 1) {
                if (y0 + ry + 1 >= in_h) return pad.data;
                return ry + 1 < in_r ? slots[1] + static_cast<size_t>(ry + 1) * in_row_bytes : slots[2];
            } else {
                if (2 * (y0 + ry) + 1 >= in_h) return pad.data;
                return slots[1] + static_cast<size_t>(2 * ry + 1) * in_row_bytes;
            }
        };
        if constexpr (O::kBlocks == 1) {
            tile::load_output_block(bias.data);
            const int pairs = segs >> 1;
            if (pairs > 0) {
                for (int ry = 0; ry < rows; ++ry) {
                    const int cy = kStride * (y0 + ry);
                    const bool has_top = cy > 0;
                    const bool has_bot = cy + 1 < in_h;
                    tile_int8::convolve_3row_single_column_body<I::kRowTiles>(
                        top_ptr(ry), mid_ptr(ry), bot_ptr(ry), has_top ? kSegStep : 0, has_bot ? kSegStep : 0,
                        filter.data, output.data + static_cast<size_t>(ry) * out_row_bytes, pairs);
                }
            }
            if (segs & 1) {
                const size_t tail_in = static_cast<size_t>(2 * pairs) * kSegStep;
                const size_t tail_out = static_cast<size_t>(2 * pairs) * tile_int8::kTileBytes;
                int ry = 0;
                for (; ry + 1 < rows; ry += 2) {
                    const int cy0 = kStride * (y0 + ry);
                    const int cy1 = kStride * (y0 + ry + 1);
                    tile_int8::convolve_3row_single_column_tail_pair<I::kRowTiles>(
                        cy0 > 0 ? top_ptr(ry) + tail_in : pad.data, mid_ptr(ry) + tail_in,
                        cy0 + 1 < in_h ? bot_ptr(ry) + tail_in : pad.data,
                        cy1 > 0 ? top_ptr(ry + 1) + tail_in : pad.data, mid_ptr(ry + 1) + tail_in,
                        cy1 + 1 < in_h ? bot_ptr(ry + 1) + tail_in : pad.data, filter.data,
                        output.data + static_cast<size_t>(ry) * out_row_bytes + tail_out,
                        output.data + static_cast<size_t>(ry + 1) * out_row_bytes + tail_out);
                }
                if (ry < rows) {
                    const int cy = kStride * (y0 + ry);
                    tile_int8::convolve_3row_single_column_tail_single<I::kRowTiles>(
                        cy > 0 ? top_ptr(ry) + tail_in : pad.data, mid_ptr(ry) + tail_in,
                        cy + 1 < in_h ? bot_ptr(ry) + tail_in : pad.data, filter.data,
                        output.data + static_cast<size_t>(ry) * out_row_bytes + tail_out);
                }
            }
        } else {
            constexpr size_t kDstStep =
                O::kTileMajor ? static_cast<size_t>(O::kBlocks) * tile_int8::kTileBytes : tile_int8::kTileBytes;
            const size_t block_stride = [&] {
                if constexpr (O::kTileMajor)
                    return tile_int8::kTileBytes;
                else
                    return O::block_stride(a);
            }();
            for (int ry = 0; ry < rows; ++ry) {
                const int cy = kStride * (y0 + ry);
                const bool has_top = cy > 0;
                const bool has_bot = cy + 1 < in_h;
                tile_int8::convolve_3row_segments<I::kRowTiles, O::kBlocks, kDstStep>(
                    top_ptr(ry), mid_ptr(ry), bot_ptr(ry), has_top ? kSegStep : 0, has_bot ? kSegStep : 0, filter.data,
                    bias.data, output.data + static_cast<size_t>(ry) * out_row_bytes, segs, block_stride);
            }
        }
    }
};

template <StripArguments A, int kWeight, StripPackedLayout<A> I, StripOutputLayout<A> O>
    requires Weighted<A, kWeight> && (O::kScale == I::kScale) && (O::kWidthDiv == I::kWidthDiv) &&
             (O::kRowMult == I::kRowMult)
struct MultiplyStrip {
    static constexpr Engine kEngine = Engine::kHmx;
    static int units(const A & a) { return O::units(a); }
    static void run(const A & a, Unit u, In<I> input, Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> filter,
                    Shared<Bias<kWeight, O::kBlocks>> bias, Out<O> output) {
        const int tiles = O::rows_at(a, u.index) * O::segments(a);
        const size_t block_stride = [&] {
            if constexpr (O::kTileMajor)
                return tile_int8::kTileBytes;
            else
                return O::block_stride(a);
        }();
        constexpr size_t kActStep = static_cast<size_t>(I::kTiles) * tile_int8::kTileBytes;
        constexpr size_t kTileStride =
            O::kTileMajor ? static_cast<size_t>(O::kBlocks) * tile_int8::kTileBytes : tile_int8::kTileBytes;
        for (int t = 0; t < tiles; ++t) {
            tile_int8::multiply_packed_saturated_tile<I::kTiles, O::kBlocks>(
                input.data + static_cast<size_t>(t) * kActStep, filter.data, bias.data,
                output.data + static_cast<size_t>(t) * kTileStride, block_stride);
        }
    }
};

template <StripArguments A, int kWeight, StripPackedLayout<A> I, StripScoreLayout<A> O>
    requires Weighted<A, kWeight> && (O::kScale == I::kScale) && (O::kWidthDiv == I::kWidthDiv) &&
             (O::kRowMult == I::kRowMult) && std::same_as<typename O::Constants, Bias<kWeight, O::kBlocks>>
struct AccumulateStrip {
    static constexpr Engine kEngine = Engine::kHmx;
    static int units(const A & a) { return O::units(a); }
    static void run(const A & a, Unit u, In<I> input, Resident<Kernel<kWeight, I::kTiles, O::kBlocks, true>> filter,
                    Out<O> output) {
        const int tiles = O::rows_at(a, u.index) * O::segments(a);
        constexpr size_t kActStep = static_cast<size_t>(I::kTiles) * tile_int8::kTileBytes;
        constexpr size_t kSumStep = static_cast<size_t>(4 * O::kBlocks) * tile_int8::kTileBytes;
        int t = 0;
        for (; t + 1 < tiles; t += 2) {
            tile_int8::multiply_packed_int32_tile_pair<I::kTiles, O::kBlocks>(
                input.data + static_cast<size_t>(t) * kActStep, input.data + static_cast<size_t>(t + 1) * kActStep,
                filter.data, output.data + static_cast<size_t>(t) * kSumStep,
                output.data + static_cast<size_t>(t + 1) * kSumStep);
        }
        if (t < tiles) {
            tile_int8::multiply_packed_int32_tile<I::kTiles, O::kBlocks>(
                input.data + static_cast<size_t>(t) * kActStep, filter.data,
                output.data + static_cast<size_t>(t) * kSumStep);
        }
    }
};

template <StripArguments A, StripLayout<A> I, OutputPort<A> Port>
struct StoreStripMap {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return a.template write<Port>() != nullptr; }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, In<I> input) {
        const int h = I::height(a);
        const int w = I::width(a);
        const int y0 = u.index * I::unit_rows(a);
        const int rows = I::rows_at(a, u.index);
        const int row_quads = tile_int8::row_quads_of(w);
        const size_t plane_quads = static_cast<size_t>(tile_int8::plane_quads_of(h, w));
        const size_t src_row_vecs = I::row_bytes(a) / vector::kVectorBytes;
        const size_t src_block_vecs = I::block_stride(a) / vector::kVectorBytes;
        const auto * src = vector::vectors(input.data);
        auto * dst = vector::vectors(tile_int8::align_tile_pointer(a.template write<Port>()));
        for (int cb = 0; cb < I::kBlocks; ++cb) {
            const Vector<uint8_t> * s_cb = src + static_cast<size_t>(cb) * src_block_vecs;
            Vector<uint8_t> * d_cb = dst + static_cast<size_t>(cb) * plane_quads;
            for (int ry = 0; ry < rows; ++ry) {
                const Vector<uint8_t> * s = s_cb + static_cast<size_t>(ry) * src_row_vecs;
                Vector<uint8_t> * d = d_cb + static_cast<size_t>(y0 + ry) * row_quads;
                for (int q = 0; q < row_quads; ++q) d[q] = s[q];
            }
        }
    }
};

template <StripArguments A, StripLayout<A> I, OutputPort<A> Port>
struct WriteStripHwc {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return a.template write<Port>() != nullptr; }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, In<I> input) {
        const int w = I::width(a);
        const int y0 = u.index * I::unit_rows(a);
        const int rows = I::rows_at(a, u.index);
        const size_t src_row_vecs = I::row_bytes(a) / vector::kVectorBytes;
        const size_t src_block_vecs = I::block_stride(a) / vector::kVectorBytes;
        const auto * src = vector::vectors(input.data);
        uint8_t * dst = a.template write<Port>() + static_cast<size_t>(y0) * w * I::kChannels;
        for (int ry = 0; ry < rows; ++ry) {
            tile_int8::unpack_native_segment_to_hwc<I::kBlocks>(src + static_cast<size_t>(ry) * src_row_vecs,
                                                                src_block_vecs, 0, w,
                                                                dst + static_cast<size_t>(ry) * w * I::kChannels);
        }
    }
};

template <StripArguments A, StripScoreLayout<A> I, OutputPort<A, float> Port>
struct WriteStripFp32 {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return a.template write<Port>() != nullptr; }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, In<I> input, Shared<typename I::Constants> bias) {
        const int w = I::width(a);
        const int y0 = u.index * I::unit_rows(a);
        const int rows = I::rows_at(a, u.index);
        const int segs = I::segments(a);
        tile_int8::write_fp32_strip<I::kBlocks>(
            vector::vectors(input.data), reinterpret_cast<const Vector<float> *>(bias.data),
            a.template write<Port>() + static_cast<size_t>(y0) * w * I::kChannels, rows, w, segs);
    }
};

}
