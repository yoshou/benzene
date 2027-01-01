#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/vector/lut.h"

namespace benzene::primitives::planar_int8 {

struct Conv1x1Args {
    ConvRef conv{};
    int tiles = 0;
    size_t src_cb_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
    size_t src_tile_off = 0;
    size_t dst_tile_off = 0;
    size_t stream_w_off = 0;
    size_t stream_b_off = 0;
    size_t stream_aux_off = 0;
};

template <bool kUpdate = false>
using Conv1x1Placed = UnaryUses<Conv1x1Args, kUpdate>;
using Conv1x1Uses = Conv1x1Placed<false>;
using Conv1x1UpdUses = Conv1x1Placed<true>;

struct ColPairSignal : schedule::Buffer<uint8_t, 128> {};

template <int kTileChunk>
struct AddChunkSlot : i8::Buffer<2 * kTileChunk> {};

struct AddPtrSlot : schedule::Buffer<const uint8_t *, 32> {};

template <int kInCb, int kOutCb, int kGroups = 1>
struct Conv1x1Geometry {
    static_assert(kGroups >= 1 && kInCb % kGroups == 0 && kOutCb % kGroups == 0);
    static constexpr int kGroupInCb = kInCb / kGroups;
    static constexpr int kGroupOutCb = kOutCb / kGroups;
    static constexpr int kPairsPerGroup = (kGroupOutCb + 1) / 2;
    static constexpr int kTotalPairs = kGroups * kPairsPerGroup;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kGroupInCb>();
    static constexpr size_t kTotalWeights = static_cast<size_t>(kOutCb) * kColBytes;
    static constexpr size_t kWeightBufBytes =
        cnn::round_up_tile(kTotalWeights + static_cast<size_t>(kOutCb) * kBiasBytes);

    static constexpr void pair_bounds(int pair_idx, int & g, int & cb0, int & cols) {
        g = pair_idx / kPairsPerGroup;
        const int local_p = pair_idx - g * kPairsPerGroup;
        const int local_cb = 2 * local_p;
        cb0 = g * kGroupOutCb + local_cb;
        cols = (local_cb + 1 < kGroupOutCb) ? 2 : 1;
    }
};

template <class Uses, int kInCb, int kOutCb, int kGroups = 1>
struct Conv1x1HmxBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, kGroups>;

    struct Weights : schedule::ProgressiveWeights<Geom::kWeightBufBytes, runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return Geom::kTotalPairs + 1; }
        static schedule::Transfer transfer(const Uses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(Geom::kTotalWeights, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kOutCb * kBiasBytes));
            }
            int g = 0, cb0 = 0, cols = 0;
            Geom::pair_bounds(idx - 1, g, cb0, cols);
            return schedule::contiguous_transfer(static_cast<size_t>(cb0) * Geom::kColBytes,
                                                 a.conv.weights + static_cast<size_t>(cb0) * Geom::kColBytes,
                                                 static_cast<uint32_t>(cols * Geom::kColBytes));
        }
    };

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit, schedule::Resident<Weights> weights) {
        if (unit.index == 0) {
            weights.wait(0);
            cnn::clear_both_integer_accumulators();
        }
        weights.wait(unit.index + 1);
        int g = 0, cb0 = 0, cols = 0;
        Geom::pair_bounds(unit.index, g, cb0, cols);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + Geom::kTotalWeights;
        const uint8_t * src = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes +
                              static_cast<size_t>(g * Geom::kGroupInCb) * a.src_cb_bytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + a.dst_tile_off * kTileBytes;
        if (cols == 2) {
            cnn::multiply_strided_column_pair_saturated<Geom::kGroupInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * Geom::kColBytes,
                w_base + static_cast<size_t>(cb0 + 1) * Geom::kColBytes, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, a.tiles);
        } else {
            cnn::multiply_strided_single_column_saturated<Geom::kGroupInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * Geom::kColBytes,
                b_base + static_cast<size_t>(cb0) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                a.tiles);
        }
    }
};

template <class Uses, int kInCb, int kOutCb, int kGroups = 1>
struct Conv1x1PlainHmx : Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups> {
    using Base = Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups>;
    static void run(const Uses & a, schedule::Unit unit, schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, weights);
    }
};

template <class Uses, int kInCb, int kOutCb, int kGroups = 1>
struct Conv1x1ActHmx : Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups> {
    using Base = Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups>;
    static void run(const Uses & a, schedule::Unit unit, schedule::Resident<typename Base::Weights> weights,
                    schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, weights);
    }
};

template <class Uses, int kInCb, int kOutCb, class WStream, int kGroups = 1>
struct StreamedConv1x1PlainHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, kGroups>;

    static void run(const Uses & a, schedule::Streamed<WStream> w) {
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const uint8_t * src_base = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + a.dst_tile_off * kTileBytes;
        cnn::clear_both_integer_accumulators();
        for (int p = 0; p < Geom::kTotalPairs; p++) {
            int g = 0, cb0 = 0, cols = 0;
            Geom::pair_bounds(p, g, cb0, cols);
            const uint8_t * src = src_base + static_cast<size_t>(g * Geom::kGroupInCb) * a.src_cb_bytes;
            if (cols == 2) {
                cnn::multiply_strided_column_pair_saturated<Geom::kGroupInCb>(
                    src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * Geom::kColBytes,
                    w_base + static_cast<size_t>(cb0 + 1) * Geom::kColBytes,
                    b_base + static_cast<size_t>(cb0) * kBiasBytes, b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                    dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                    dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, a.tiles);
            } else {
                cnn::multiply_strided_single_column_saturated<Geom::kGroupInCb>(
                    src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * Geom::kColBytes,
                    b_base + static_cast<size_t>(cb0) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                    a.tiles);
            }
        }
    }
};

template <class Uses, int kInCb, int kOutCb, class WStream, int kGroups = 1>
struct StreamedConv1x1ActHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, kGroups>;

    static void run(const Uses & a, schedule::Unit unit, schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        int g = 0, cb0 = 0, cols = 0;
        Geom::pair_bounds(unit.index, g, cb0, cols);
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const uint8_t * src = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes +
                              static_cast<size_t>(g * Geom::kGroupInCb) * a.src_cb_bytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + a.dst_tile_off * kTileBytes;
        if (cols == 2) {
            cnn::multiply_strided_column_pair_saturated<Geom::kGroupInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * Geom::kColBytes,
                w_base + static_cast<size_t>(cb0 + 1) * Geom::kColBytes, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, a.tiles);
        } else {
            cnn::multiply_strided_single_column_saturated<Geom::kGroupInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * Geom::kColBytes,
                b_base + static_cast<size_t>(cb0) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                a.tiles);
        }
    }
};

template <class Uses, int kInCb, int kOutCb, ActMode kAct = ActMode::kPc, int kGroups = 1>
struct Conv1x1ActHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, kGroups>;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        int g = 0, cb0 = 0, cols = 0;
        Geom::pair_bounds(unit.index, g, cb0, cols);
        const int total_vecs = a.tiles * kVecsPerTile;
        const int v0 = total_vecs * part.index / kParts;
        const int v1 = total_vecs * (part.index + 1) / kParts;
        if (v0 >= v1) return;
        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        Vector<uint8_t> * dst =
            vector::vectors(a.template write<DstPort>() + a.dst_cb_off + a.dst_tile_off * kTileBytes);
        for (int c = 0; c < cols; c++) {
            apply_act_cb<kAct>(a.conv.aux, dst + static_cast<size_t>(cb0 + c) * plane_vecs, cb0 + c, v0, v1);
        }
    }
};

template <int kInCb, int kOutCb, int kTileChunk>
struct Conv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, 1>;
    static_assert(kOutCb % 2 == 0);

    struct Weights : schedule::ProgressiveWeights<Geom::kWeightBufBytes, runtime::DmaBypass::kBoth> {
        static int transfers(const Conv1x1UpdUses &) { return kOutCb / 2 + 1; }
        static schedule::Transfer transfer(const Conv1x1UpdUses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(Geom::kTotalWeights, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kOutCb * kBiasBytes));
            }
            const int cb = 2 * (idx - 1);
            return schedule::contiguous_transfer(static_cast<size_t>(cb) * Geom::kColBytes,
                                                 a.conv.weights + static_cast<size_t>(cb) * Geom::kColBytes,
                                                 static_cast<uint32_t>(2 * Geom::kColBytes));
        }
    };

    static void run(const Conv1x1UpdUses & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<AddChunkSlot<kTileChunk>> slot) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int cb = 2 * pair;
        if (unit.index == 0) {
            weights.wait(0);
            cnn::clear_both_integer_accumulators();
        }
        weights.wait(pair + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + Geom::kTotalWeights;
        const uint8_t * src =
            a.read<SrcPort>() + a.src_cb_off + (a.src_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        cnn::multiply_strided_column_pair_saturated<kInCb>(
            src, a.src_cb_bytes, w_base + static_cast<size_t>(cb) * Geom::kColBytes,
            w_base + static_cast<size_t>(cb + 1) * Geom::kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
            b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst, dst + static_cast<size_t>(kTileChunk) * kTileBytes,
            nt);
    }
};

template <int kInCb, int kOutCb, int kTileChunk, class WStream>
struct StreamedConv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, 1>;
    static_assert(kOutCb % 2 == 0);

    static void run(const Conv1x1UpdUses & a, schedule::Unit unit, schedule::Streamed<WStream> w,
                    schedule::Out<AddChunkSlot<kTileChunk>> slot, schedule::Out<AddPtrSlot> ap_ptr) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int cb = 2 * pair;
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const uint8_t * src =
            a.read<SrcPort>() + a.src_cb_off + (a.src_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        cnn::multiply_strided_column_pair_saturated<kInCb>(
            src, a.src_cb_bytes, w_base + static_cast<size_t>(cb) * Geom::kColBytes,
            w_base + static_cast<size_t>(cb + 1) * Geom::kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
            b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst, dst + static_cast<size_t>(kTileChunk) * kTileBytes,
            nt);
        ap_ptr.data[0] = w.data + a.stream_aux_off;
    }
};

template <int kTileChunk, bool kSigned = false>
struct Conv1x1AddHvxBase {
    [[gnu::always_inline]] static void exec(const Conv1x1UpdUses & a, schedule::Unit unit, int part_index, int parts,
                                            const Vector<uint8_t> * slot_data, const uint8_t * add_base,
                                            bool aligned_params) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int total_vecs = nt * kVecsPerTile;
        const int v0 = total_vecs * part_index / parts;
        const int v1 = total_vecs * (part_index + 1) / parts;
        if (v0 >= v1) return;

        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        const size_t tile_vec_off = (a.dst_tile_off + static_cast<size_t>(t0)) * kVecsPerTile;
        Vector<uint8_t> * dst_all = vector::vectors(a.write<DstPort>() + a.dst_cb_off);
        constexpr size_t kStride = kSigned ? kSignedAddParamBytes : kAddParamBytes;
        for (int sub = 0; sub < 2; sub++) {
            const int cb = 2 * pair + sub;
            const uint8_t * ap = add_base + static_cast<size_t>(cb) * kStride;
            const Vector<uint8_t> ma = aligned_params ? vector::load(ap + 0) : vector::load_unaligned(ap + 0);
            const Vector<uint8_t> mb = aligned_params ? vector::load(ap + 128) : vector::load_unaligned(ap + 128);
            const Vector<uint8_t> * __restrict qa = slot_data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off;
            if constexpr (kSigned) {
                const Vector<uint16_t> bp = aligned_params
                                                ? vector::load(reinterpret_cast<const uint16_t *>(ap + 256))
                                                : vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
                const Vector<uint16_t> bn = aligned_params
                                                ? vector::load(reinterpret_cast<const uint16_t *>(ap + 384))
                                                : vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 384));
                const Vector<uint8_t> sh = aligned_params ? vector::load(ap + 512) : vector::load_unaligned(ap + 512);
                int v = v0;
                for (; v + 3 < v1; v += 4) {
                    qb[v + 0] = vector::combine_u8_native_signed(qa[v + 0], qb[v + 0], ma, mb, bp, bn, sh);
                    qb[v + 1] = vector::combine_u8_native_signed(qa[v + 1], qb[v + 1], ma, mb, bp, bn, sh);
                    qb[v + 2] = vector::combine_u8_native_signed(qa[v + 2], qb[v + 2], ma, mb, bp, bn, sh);
                    qb[v + 3] = vector::combine_u8_native_signed(qa[v + 3], qb[v + 3], ma, mb, bp, bn, sh);
                }
                for (; v < v1; v++) qb[v] = vector::combine_u8_native_signed(qa[v], qb[v], ma, mb, bp, bn, sh);
            } else {
                const Vector<uint16_t> bn = aligned_params
                                                ? vector::load(reinterpret_cast<const uint16_t *>(ap + 256))
                                                : vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
                const Vector<uint8_t> sh = aligned_params ? vector::load(ap + 384) : vector::load_unaligned(ap + 384);
                int v = v0;
                for (; v + 3 < v1; v += 4) {
                    qb[v + 0] = vector::combine_u8_native(qa[v + 0], qb[v + 0], ma, mb, bn, sh);
                    qb[v + 1] = vector::combine_u8_native(qa[v + 1], qb[v + 1], ma, mb, bn, sh);
                    qb[v + 2] = vector::combine_u8_native(qa[v + 2], qb[v + 2], ma, mb, bn, sh);
                    qb[v + 3] = vector::combine_u8_native(qa[v + 3], qb[v + 3], ma, mb, bn, sh);
                }
                for (; v < v1; v++) qb[v] = vector::combine_u8_native(qa[v], qb[v], ma, mb, bn, sh);
            }
        }
    }
};

template <int kTileChunk, bool kSigned = false>
struct Conv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1UpdUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk>> slot) {
        Conv1x1AddHvxBase<kTileChunk, kSigned>::exec(a, unit, part.index, kParts, slot.data, a.conv.aux, false);
    }
};

template <int kTileChunk, bool kSigned = false>
struct StreamedConv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1UpdUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk>> slot, schedule::In<AddPtrSlot> ap_ptr) {
        Conv1x1AddHvxBase<kTileChunk, kSigned>::exec(a, unit, part.index, kParts, slot.data, ap_ptr.data[0], true);
    }
};

template <int kOutCb, int kGroups = 1>
struct ColPairUnits {
    static int units(const Conv1x1Args &) { return Conv1x1Geometry<kGroups, kOutCb, kGroups>::kTotalPairs; }
};

struct OneConv1x1Unit {
    static int units(const Conv1x1Args &) { return 1; }
};

template <int kOutCb, int kTileChunk>
struct AddChunkUnits {
    static int units(const Conv1x1Args & a) { return (kOutCb / 2) * ((a.tiles + kTileChunk - 1) / kTileChunk); }
};

}
