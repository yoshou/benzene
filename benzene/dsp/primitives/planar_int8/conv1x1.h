#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/schedule/lane.h"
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

struct Conv1x1StoreArgs : Conv1x1Args {
    int batch = 1;
    int tiles_per_img = 0;
    size_t ddr_img_off = 0;
    size_t ddr_img_bytes = 0;
};

template <bool kUpdate = false>
using Conv1x1Placed = UnaryUses<Conv1x1Args, kUpdate>;
using Conv1x1Uses = Conv1x1Placed<false>;
using Conv1x1UpdUses = Conv1x1Placed<true>;
using Conv1x1AddStoreUses = schedule::Placed<Conv1x1Args, Reads<SrcPort>, Updates<DstPort>, Writes<DdrPort>>;
using Conv1x1ActStoreUses = schedule::Placed<Conv1x1StoreArgs, Reads<SrcPort>, Writes<DstPort>, Updates<DdrPort>>;

struct ColPairSignal : schedule::Buffer<uint8_t, 128> {};
struct StorePairSignal : schedule::Buffer<uint8_t, 128> {};

template <int kTileChunk>
struct AddChunkSlot : i8::Buffer<2 * kTileChunk> {};

struct AddPtrSlot : schedule::Buffer<const uint8_t *, 512> {};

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

template <class Uses, int kInCb, int kOutCb, int kGroups = 1, int kPairBatch = 1>
struct Conv1x1HmxBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, kGroups>;
    static_assert(kPairBatch >= 1 && Geom::kTotalPairs % kPairBatch == 0);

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
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + Geom::kTotalWeights;
        const uint8_t * src_base = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + a.dst_tile_off * kTileBytes;
        for (int pb = 0; pb < kPairBatch; pb++) {
            const int pair = unit.index * kPairBatch + pb;
            weights.wait(pair + 1);
            int g = 0, cb0 = 0, cols = 0;
            Geom::pair_bounds(pair, g, cb0, cols);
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

template <class Uses, int kInCb, int kOutCb, int kGroups = 1, int kPairBatch = 1>
struct Conv1x1PlainHmx : Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups, kPairBatch> {
    using Base = Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups, kPairBatch>;
    static void run(const Uses & a, schedule::Unit unit, schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, weights);
    }
};

template <class Uses, int kInCb, int kOutCb, int kGroups = 1, int kPairBatch = 1>
struct Conv1x1ActHmx : Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups, kPairBatch> {
    using Base = Conv1x1HmxBase<Uses, kInCb, kOutCb, kGroups, kPairBatch>;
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

template <class Uses, int kInCb, int kOutCb, class WStream, int kGroups = 1, int kPairBatch = 1>
struct StreamedConv1x1ActHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, kGroups>;
    static_assert(kPairBatch >= 1 && Geom::kTotalPairs % kPairBatch == 0);

    static void run(const Uses & a, schedule::Unit unit, schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const uint8_t * src_base = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + a.dst_tile_off * kTileBytes;
        for (int pb = 0; pb < kPairBatch; pb++) {
            int g = 0, cb0 = 0, cols = 0;
            Geom::pair_bounds(unit.index * kPairBatch + pb, g, cb0, cols);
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

template <class Uses, int kInCb, int kOutCb, ActMode kAct = ActMode::kPc, int kGroups = 1, int kPairBatch = 1>
struct Conv1x1ActHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, kGroups>;
    static_assert(kPairBatch >= 1 && Geom::kTotalPairs % kPairBatch == 0);

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int total_vecs = a.tiles * kVecsPerTile;
        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        Vector<uint8_t> * dst =
            vector::vectors(a.template write<DstPort>() + a.dst_cb_off + a.dst_tile_off * kTileBytes);
        if constexpr (kPairBatch == 1) {
            int g = 0, cb0 = 0, cols = 0;
            Geom::pair_bounds(unit.index, g, cb0, cols);
            const int v0 = total_vecs * part.index / kParts;
            const int v1 = total_vecs * (part.index + 1) / kParts;
            if (v0 >= v1) return;
            for (int c = 0; c < cols; c++) {
                apply_act_cb<kAct>(a.conv.aux, dst + static_cast<size_t>(cb0 + c) * plane_vecs, cb0 + c, v0, v1);
            }
        } else {
            int cbs[2 * kPairBatch];
            int n_cbs = 0;
            for (int pb = 0; pb < kPairBatch; pb++) {
                int g = 0, cb0 = 0, cols = 0;
                Geom::pair_bounds(unit.index * kPairBatch + pb, g, cb0, cols);
                for (int c = 0; c < cols; c++) cbs[n_cbs++] = cb0 + c;
            }
            const int grand = n_cbs * total_vecs;
            const int w0 = grand * part.index / kParts;
            const int w1 = grand * (part.index + 1) / kParts;
            if (w0 >= w1) return;
            for (int i = 0; i < n_cbs; i++) {
                const int v0 = std::max(w0, i * total_vecs) - i * total_vecs;
                const int v1 = std::min(w1, (i + 1) * total_vecs) - i * total_vecs;
                if (v0 >= v1) continue;
                apply_act_cb<kAct>(a.conv.aux, dst + static_cast<size_t>(cbs[i]) * plane_vecs, cbs[i], v0, v1);
            }
        }
    }
};

template <int kInCb, int kOutCb, int kTileChunk, int kPairBatch = 1>
struct Conv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, 1>;
    static_assert(kOutCb % 2 == 0 && kPairBatch >= 1 && (kOutCb / 2) % kPairBatch == 0);
    static constexpr int kPairGroups = (kOutCb / 2) / kPairBatch;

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
                    schedule::Out<AddChunkSlot<kTileChunk * kPairBatch>> slot) {
        const int chunks_per_grp = (a.tiles <= kTileChunk) ? 1 : ((a.tiles + kTileChunk - 1) / kTileChunk);
        const int grp = (chunks_per_grp == 1) ? unit.index : (unit.index / chunks_per_grp);
        const int ch = (chunks_per_grp == 1) ? 0 : (unit.index - grp * chunks_per_grp);
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        if (unit.index == 0) {
            weights.wait(0);
            cnn::clear_both_integer_accumulators();
        }
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + Geom::kTotalWeights;
        const uint8_t * src =
            a.read<SrcPort>() + a.src_cb_off + (a.src_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        for (int pb = 0; pb < kPairBatch; pb++) {
            const int pair = grp * kPairBatch + pb;
            const int cb = 2 * pair;
            weights.wait(pair + 1);
            uint8_t * d = dst + static_cast<size_t>(2 * pb) * kTileChunk * kTileBytes;
            cnn::multiply_strided_column_pair_saturated<kInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb) * Geom::kColBytes,
                w_base + static_cast<size_t>(cb + 1) * Geom::kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
                b_base + static_cast<size_t>(cb + 1) * kBiasBytes, d, d + static_cast<size_t>(kTileChunk) * kTileBytes,
                nt);
        }
    }
};

template <int kInCb, int kOutCb, int kTileChunk, class WStream, int kPairBatch = 1, class Uses = Conv1x1UpdUses>
struct StreamedConv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, 1>;
    static_assert(kOutCb % 2 == 0 && kPairBatch >= 1 && (kOutCb / 2) % kPairBatch == 0);

    static void run(const Uses & a, schedule::Unit unit, schedule::Streamed<WStream> w,
                    schedule::Out<AddChunkSlot<kTileChunk * kPairBatch>> slot, schedule::Out<AddPtrSlot> ap_ptr) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int chunks_per_grp = (a.tiles <= kTileChunk) ? 1 : ((a.tiles + kTileChunk - 1) / kTileChunk);
        const int grp = (chunks_per_grp == 1) ? unit.index : (unit.index / chunks_per_grp);
        const int ch = (chunks_per_grp == 1) ? 0 : (unit.index - grp * chunks_per_grp);
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const uint8_t * src =
            a.template read<SrcPort>() + a.src_cb_off + (a.src_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        for (int pb = 0; pb < kPairBatch; pb++) {
            const int cb = 2 * (grp * kPairBatch + pb);
            uint8_t * d = dst + static_cast<size_t>(2 * pb) * kTileChunk * kTileBytes;
            cnn::multiply_strided_column_pair_saturated<kInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb) * Geom::kColBytes,
                w_base + static_cast<size_t>(cb + 1) * Geom::kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
                b_base + static_cast<size_t>(cb + 1) * kBiasBytes, d, d + static_cast<size_t>(kTileChunk) * kTileBytes,
                nt);
        }
        ap_ptr.data[0] = w.data + a.stream_aux_off;
    }
};

template <int kTileChunk, bool kSigned = false, int kPairBatch = 1, class Uses = Conv1x1UpdUses,
          bool kSeparateRes = false>
struct Conv1x1AddHvxBase {
    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit, int part_index, int parts,
                                            const Vector<uint8_t> * slot_data, const uint8_t * add_base,
                                            bool aligned_params, const uint8_t * res_base = nullptr,
                                            size_t res_cb_bytes = 0, size_t res_tile_off = 0) {
        const int chunks_per_grp = (a.tiles <= kTileChunk) ? 1 : ((a.tiles + kTileChunk - 1) / kTileChunk);
        const int grp = (chunks_per_grp == 1) ? unit.index : (unit.index / chunks_per_grp);
        const int ch = (chunks_per_grp == 1) ? 0 : (unit.index - grp * chunks_per_grp);
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        constexpr int kCbs = 2 * kPairBatch;
        const int n_vecs = nt * kVecsPerTile;
        const int grand = kCbs * n_vecs;
        const int w0 = grand * part_index / parts;
        const int w1 = grand * (part_index + 1) / parts;
        if (w0 >= w1) return;

        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        const size_t tile_vec_off = (a.dst_tile_off + static_cast<size_t>(t0)) * kVecsPerTile;
        Vector<uint8_t> * dst_all = vector::vectors(a.template write<DstPort>() + a.dst_cb_off);
        const size_t res_plane_vecs = kSeparateRes ? (res_cb_bytes / vector::kVectorBytes) : plane_vecs;
        const size_t res_tile_vec_off =
            kSeparateRes ? ((res_tile_off + static_cast<size_t>(t0)) * kVecsPerTile) : tile_vec_off;
        const Vector<uint8_t> * res_all = kSeparateRes ? vector::vectors(res_base) : dst_all;
        constexpr size_t kStride = kSigned ? kSignedAddParamBytes : kAddParamBytes;
        for (int sub = 0; sub < kCbs; sub++) {
            const int v0 = std::max(w0, sub * n_vecs) - sub * n_vecs;
            const int v1 = std::min(w1, (sub + 1) * n_vecs) - sub * n_vecs;
            if (v0 >= v1) continue;
            const int cb = grp * kCbs + sub;
            const uint8_t * ap = add_base + static_cast<size_t>(cb) * kStride;
            const Vector<uint8_t> ma = aligned_params ? vector::load(ap + 0) : vector::load_unaligned(ap + 0);
            const Vector<uint8_t> mb = aligned_params ? vector::load(ap + 128) : vector::load_unaligned(ap + 128);
            const Vector<uint8_t> * __restrict qa =
                slot_data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile + v0;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off + v0;
            const Vector<uint8_t> * __restrict rb =
                kSeparateRes ? (res_all + static_cast<size_t>(cb) * res_plane_vecs + res_tile_vec_off + v0) : qb;
            const int cnt = v1 - v0;
            const int pairs = cnt >> 1;
            if constexpr (kSigned) {
                const Vector<uint16_t> bp = aligned_params
                                                ? vector::load(reinterpret_cast<const uint16_t *>(ap + 256))
                                                : vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
                const Vector<uint16_t> bn = aligned_params
                                                ? vector::load(reinterpret_cast<const uint16_t *>(ap + 384))
                                                : vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 384));
                const Vector<uint8_t> sh = aligned_params ? vector::load(ap + 512) : vector::load_unaligned(ap + 512);
                for (int p = 0; p < pairs; p++) {
                    const Vector<uint8_t> a0 = qa[2 * p + 0];
                    const Vector<uint8_t> a1 = qa[2 * p + 1];
                    const Vector<uint8_t> b0 = rb[2 * p + 0];
                    const Vector<uint8_t> b1 = rb[2 * p + 1];
                    VectorPair<uint16_t> p0 = vector::multiply_widening(a0, ma);
                    VectorPair<uint16_t> p1 = vector::multiply_widening(a1, ma);
                    p0 = vector::multiply_accumulate_widening(p0, b0, mb);
                    p1 = vector::multiply_accumulate_widening(p1, b1, mb);
                    const Vector<uint16_t> l0 = vector::subtract_saturate(vector::add_saturate(p0.low(), bp), bn);
                    const Vector<uint16_t> h0 = vector::subtract_saturate(vector::add_saturate(p0.high(), bp), bn);
                    const Vector<uint16_t> l1 = vector::subtract_saturate(vector::add_saturate(p1.low(), bp), bn);
                    const Vector<uint16_t> h1 = vector::subtract_saturate(vector::add_saturate(p1.high(), bp), bn);
                    qb[2 * p + 0] = vector::pack_shift_right_round_saturate(vector::make_pair(h0, l0), sh);
                    qb[2 * p + 1] = vector::pack_shift_right_round_saturate(vector::make_pair(h1, l1), sh);
                }
                if (cnt & 1) {
                    const int last = cnt - 1;
                    qb[last] = vector::combine_u8_native_signed(qa[last], rb[last], ma, mb, bp, bn, sh);
                }
            } else {
                const Vector<uint16_t> bn = aligned_params
                                                ? vector::load(reinterpret_cast<const uint16_t *>(ap + 256))
                                                : vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
                const Vector<uint8_t> sh = aligned_params ? vector::load(ap + 384) : vector::load_unaligned(ap + 384);
                for (int p = 0; p < pairs; p++) {
                    const Vector<uint8_t> a0 = qa[2 * p + 0];
                    const Vector<uint8_t> a1 = qa[2 * p + 1];
                    const Vector<uint8_t> b0 = rb[2 * p + 0];
                    const Vector<uint8_t> b1 = rb[2 * p + 1];
                    VectorPair<uint16_t> p0 = vector::multiply_widening(a0, ma);
                    VectorPair<uint16_t> p1 = vector::multiply_widening(a1, ma);
                    p0 = vector::multiply_accumulate_widening(p0, b0, mb);
                    p1 = vector::multiply_accumulate_widening(p1, b1, mb);
                    const Vector<uint16_t> l0 = vector::subtract_saturate(p0.low(), bn);
                    const Vector<uint16_t> h0 = vector::subtract_saturate(p0.high(), bn);
                    const Vector<uint16_t> l1 = vector::subtract_saturate(p1.low(), bn);
                    const Vector<uint16_t> h1 = vector::subtract_saturate(p1.high(), bn);
                    qb[2 * p + 0] = vector::pack_shift_right_round_saturate(vector::make_pair(h0, l0), sh);
                    qb[2 * p + 1] = vector::pack_shift_right_round_saturate(vector::make_pair(h1, l1), sh);
                }
                if (cnt & 1) {
                    const int last = cnt - 1;
                    qb[last] = vector::combine_u8_native(qa[last], rb[last], ma, mb, bn, sh);
                }
            }
        }
    }
};

template <int kTileChunk, bool kSigned = false, int kPairBatch = 1>
struct Conv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1UpdUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk * kPairBatch>> slot) {
        Conv1x1AddHvxBase<kTileChunk, kSigned, kPairBatch>::exec(a, unit, part.index, kParts, slot.data, a.conv.aux,
                                                                 false);
    }
};

template <int kTileChunk, bool kSigned = false, int kPairBatch = 1>
struct StreamedConv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1UpdUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk * kPairBatch>> slot, schedule::In<AddPtrSlot> ap_ptr) {
        Conv1x1AddHvxBase<kTileChunk, kSigned, kPairBatch>::exec(a, unit, part.index, kParts, slot.data, ap_ptr.data[0],
                                                                 true);
    }
};

template <int kTileChunk, bool kSigned = false, int kPairBatch = 1>
struct StreamedConv1x1AddStoreHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1AddStoreUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk * kPairBatch>> slot, schedule::In<AddPtrSlot> ap_ptr,
                    schedule::Out<ColPairSignal>) {
        Conv1x1AddHvxBase<kTileChunk, kSigned, kPairBatch, Conv1x1AddStoreUses>::exec(a, unit, part.index, kParts,
                                                                                      slot.data, ap_ptr.data[0], true);
    }
};

template <int kTileChunk, bool kTwoZp = false, int kPairBatch = 1, class Uses = Conv1x1UpdUses>
struct Conv1x1FastAddHvxBase {
    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit, int part_index, int parts,
                                            const Vector<uint8_t> * slot_data, const uint8_t * add_base,
                                            bool aligned_params) {
        const int chunks_per_grp = (a.tiles <= kTileChunk) ? 1 : ((a.tiles + kTileChunk - 1) / kTileChunk);
        const int grp = (chunks_per_grp == 1) ? unit.index : (unit.index / chunks_per_grp);
        const int ch = (chunks_per_grp == 1) ? 0 : (unit.index - grp * chunks_per_grp);
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        constexpr int kCbs = 2 * kPairBatch;
        const int n_vecs = nt * kVecsPerTile;
        const int grand = kCbs * n_vecs;
        const int w0 = grand * part_index / parts;
        const int w1 = grand * (part_index + 1) / parts;
        if (w0 >= w1) return;

        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        const size_t tile_vec_off = (a.dst_tile_off + static_cast<size_t>(t0)) * kVecsPerTile;
        Vector<uint8_t> * dst_all = vector::vectors(a.template write<DstPort>() + a.dst_cb_off);
        constexpr size_t kStride = kTwoZp ? kFastAddTwoZpParamBytes : kFastAddParamBytes;
        for (int sub = 0; sub < kCbs; sub++) {
            const int v0 = std::max(w0, sub * n_vecs) - sub * n_vecs;
            const int v1 = std::min(w1, (sub + 1) * n_vecs) - sub * n_vecs;
            if (v0 >= v1) continue;
            const int cb = grp * kCbs + sub;
            const uint8_t * ap = add_base + static_cast<size_t>(cb) * kStride;
            const Vector<uint8_t> za = aligned_params ? vector::load(ap + 0) : vector::load_unaligned(ap + 0);
            const Vector<uint8_t> * __restrict qa =
                slot_data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile + v0;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off + v0;
            const int cnt = v1 - v0;
            const int pairs = cnt >> 1;
            if constexpr (kTwoZp) {
                const Vector<uint8_t> zr = aligned_params ? vector::load(ap + 128) : vector::load_unaligned(ap + 128);
                for (int p = 0; p < pairs; p++) {
                    const Vector<uint8_t> a0 = qa[2 * p + 0];
                    const Vector<uint8_t> a1 = qa[2 * p + 1];
                    const Vector<uint8_t> b0 = qb[2 * p + 0];
                    const Vector<uint8_t> b1 = qb[2 * p + 1];
                    const Vector<uint8_t> ap0 = vector::subtract_saturate(a0, za);
                    const Vector<uint8_t> an0 = vector::subtract_saturate(za, a0);
                    const Vector<uint8_t> rp0 = vector::subtract_saturate(b0, zr);
                    const Vector<uint8_t> rn0 = vector::subtract_saturate(zr, b0);
                    const Vector<uint8_t> ap1 = vector::subtract_saturate(a1, za);
                    const Vector<uint8_t> an1 = vector::subtract_saturate(za, a1);
                    const Vector<uint8_t> rp1 = vector::subtract_saturate(b1, zr);
                    const Vector<uint8_t> rn1 = vector::subtract_saturate(zr, b1);
                    qb[2 * p + 0] =
                        vector::subtract_saturate(vector::subtract_saturate(vector::add_saturate(ap0, rp0), an0), rn0);
                    qb[2 * p + 1] =
                        vector::subtract_saturate(vector::subtract_saturate(vector::add_saturate(ap1, rp1), an1), rn1);
                }
                if (cnt & 1) {
                    const int last = cnt - 1;
                    const Vector<uint8_t> a0 = qa[last];
                    const Vector<uint8_t> b0 = qb[last];
                    qb[last] = vector::subtract_saturate(
                        vector::subtract_saturate(
                            vector::add_saturate(vector::subtract_saturate(a0, za), vector::subtract_saturate(b0, zr)),
                            vector::subtract_saturate(za, a0)),
                        vector::subtract_saturate(zr, b0));
                }
            } else {
                for (int p = 0; p < pairs; p++) {
                    const Vector<uint8_t> a0 = qa[2 * p + 0];
                    const Vector<uint8_t> a1 = qa[2 * p + 1];
                    const Vector<uint8_t> b0 = qb[2 * p + 0];
                    const Vector<uint8_t> b1 = qb[2 * p + 1];
                    const Vector<uint8_t> ap0 = vector::subtract_saturate(a0, za);
                    const Vector<uint8_t> an0 = vector::subtract_saturate(za, a0);
                    const Vector<uint8_t> ap1 = vector::subtract_saturate(a1, za);
                    const Vector<uint8_t> an1 = vector::subtract_saturate(za, a1);
                    qb[2 * p + 0] = vector::subtract_saturate(vector::add_saturate(b0, ap0), an0);
                    qb[2 * p + 1] = vector::subtract_saturate(vector::add_saturate(b1, ap1), an1);
                }
                if (cnt & 1) {
                    const int last = cnt - 1;
                    const Vector<uint8_t> a0 = qa[last];
                    qb[last] =
                        vector::subtract_saturate(vector::add_saturate(qb[last], vector::subtract_saturate(a0, za)),
                                                  vector::subtract_saturate(za, a0));
                }
            }
        }
    }
};

template <int kTileChunk, bool kTwoZp = false, int kPairBatch = 1>
struct StreamedConv1x1FastAddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1UpdUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk * kPairBatch>> slot, schedule::In<AddPtrSlot> ap_ptr) {
        Conv1x1FastAddHvxBase<kTileChunk, kTwoZp, kPairBatch>::exec(a, unit, part.index, kParts, slot.data,
                                                                    ap_ptr.data[0], true);
    }
};

template <int kTileChunk, bool kTwoZp = false, int kPairBatch = 1>
struct StreamedConv1x1FastAddStoreHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1AddStoreUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk * kPairBatch>> slot, schedule::In<AddPtrSlot> ap_ptr,
                    schedule::Out<ColPairSignal>) {
        Conv1x1FastAddHvxBase<kTileChunk, kTwoZp, kPairBatch, Conv1x1AddStoreUses>::exec(
            a, unit, part.index, kParts, slot.data, ap_ptr.data[0], true);
    }
};

template <int kTileChunk, int kPairBatch = 1, runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
struct DmaStoreAddChunkStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Conv1x1AddStoreUses & a, schedule::Unit unit, schedule::In<ColPairSignal>,
                    schedule::Local<schedule::LaneRing> lane_ring) {
        const int chunks_per_grp = (a.tiles <= kTileChunk) ? 1 : ((a.tiles + kTileChunk - 1) / kTileChunk);
        const int grp = (chunks_per_grp == 1) ? unit.index : (unit.index / chunks_per_grp);
        const int ch = (chunks_per_grp == 1) ? 0 : (unit.index - grp * chunks_per_grp);
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        constexpr int kCbs = 2 * kPairBatch;
        const size_t base_off =
            static_cast<size_t>(grp * kCbs) * a.dst_cb_bytes + (a.dst_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        const uint8_t * src = a.write<DstPort>() + a.dst_cb_off + base_off;
        uint8_t * dst = a.write<DdrPort>() + a.dst_cb_off + base_off;
        runtime::DmaRing & ring = *lane_ring.data;
        ring.initialize_single(kBypass);
        const uint32_t row_b = static_cast<uint32_t>(static_cast<size_t>(nt) * kTileBytes);
        if (chunks_per_grp == 1 && static_cast<size_t>(nt) * kTileBytes == a.dst_cb_bytes) {
            ring.push_contiguous(dst, src, static_cast<uint32_t>(static_cast<size_t>(kCbs) * a.dst_cb_bytes));
        } else {
            const uint32_t stride = static_cast<uint32_t>(a.dst_cb_bytes);
            ring.push(dst, src, row_b, static_cast<uint32_t>(kCbs), stride, stride);
        }
        ring.drain();
    }
};

template <class Uses, int kInCb, int kOutCb, ActMode kAct = ActMode::kPc, int kGroups = 1, int kPairBatch = 1>
struct Conv1x1ActStoreHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal> in,
                    schedule::Out<StorePairSignal>) {
        Conv1x1ActHvx<Uses, kInCb, kOutCb, kAct, kGroups, kPairBatch>::run(a, unit, part, in);
    }
};

template <int kInCb, int kOutCb, runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
struct DmaStoreConv1x1PairStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using Geom = Conv1x1Geometry<kInCb, kOutCb, 1>;

    static void run(const Conv1x1ActStoreUses & a, schedule::Unit unit, schedule::In<StorePairSignal>,
                    schedule::Local<schedule::LaneRing> lane_ring) {
        int g = 0, cb0 = 0, cols = 0;
        Geom::pair_bounds(unit.index, g, cb0, cols);
        const size_t img_cb_b = static_cast<size_t>(a.tiles_per_img) * kTileBytes;
        const uint8_t * vtcm_base = a.write<DstPort>() + a.dst_cb_off;
        uint8_t * ddr_base = a.write<DdrPort>() + a.ddr_img_off;
        runtime::DmaRing & ring = *lane_ring.data;
        ring.initialize_single(kBypass);
        if (a.batch == 1) {
            ring.push_contiguous(ddr_base + static_cast<size_t>(cb0) * img_cb_b,
                                 vtcm_base + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                                 static_cast<uint32_t>(static_cast<size_t>(cols) * img_cb_b));
        } else {
            for (int bi = 0; bi < a.batch; bi++) {
                ring.push(ddr_base + static_cast<size_t>(bi) * a.ddr_img_bytes + static_cast<size_t>(cb0) * img_cb_b,
                          vtcm_base + static_cast<size_t>(cb0) * a.dst_cb_bytes + static_cast<size_t>(bi) * img_cb_b,
                          static_cast<uint32_t>(img_cb_b), static_cast<uint32_t>(cols), static_cast<uint32_t>(img_cb_b),
                          static_cast<uint32_t>(a.dst_cb_bytes));
            }
        }
        ring.drain();
    }
};

template <int kOutCb, int kGroups = 1, int kPairBatch = 1>
struct ColPairUnits {
    static int units(const Conv1x1Args &) {
        return Conv1x1Geometry<kGroups, kOutCb, kGroups>::kTotalPairs / kPairBatch;
    }
};

struct OneConv1x1Unit {
    static int units(const Conv1x1Args &) { return 1; }
};

template <int kOutCb, int kTileChunk, int kPairBatch = 1>
struct AddChunkUnits {
    static int units(const Conv1x1Args & a) {
        return ((kOutCb / 2) / kPairBatch) * ((a.tiles + kTileChunk - 1) / kTileChunk);
    }
};

template <int kTileChunk>
struct TileChunkUnits {
    static int units(const Conv1x1Args & a) { return (a.tiles + kTileChunk - 1) / kTileChunk; }
};

template <int kInCb, int kTileChunk, class WStream>
struct StreamedConv1x1Chunk1CbHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const Conv1x1ActStoreUses & a, schedule::Unit unit, schedule::Streamed<WStream> w,
                    schedule::Out<ColPairSignal>) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int t0 = unit.index * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const uint8_t * src =
            a.read<SrcPort>() + a.src_cb_off + (a.src_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        uint8_t * dst = a.write<DstPort>() + a.dst_cb_off + (a.dst_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        cnn::multiply_strided_single_column_saturated<kInCb>(src, a.src_cb_bytes, w.data + a.stream_w_off,
                                                             w.data + a.stream_b_off, dst, nt);
    }
};

template <int kTileChunk, ActMode kAct>
struct Conv1x1Chunk1CbActStoreHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1ActStoreUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<ColPairSignal>, schedule::Out<StorePairSignal>) {
        const int t0 = unit.index * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int total_vecs = nt * kVecsPerTile;
        const int v0 = total_vecs * part.index / kParts;
        const int v1 = total_vecs * (part.index + 1) / kParts;
        if (v0 >= v1) return;
        Vector<uint8_t> * plane = vector::vectors(a.write<DstPort>() + a.dst_cb_off +
                                                  (a.dst_tile_off + static_cast<size_t>(t0)) * kTileBytes);
        apply_act_cb<kAct>(a.conv.aux, plane, 0, v0, v1);
    }
};

template <int kTileChunk, runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
struct DmaStoreConv1x1Chunk1CbStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Conv1x1ActStoreUses & a, schedule::Unit unit, schedule::In<StorePairSignal>,
                    schedule::Local<schedule::LaneRing> lane_ring) {
        const int t0 = unit.index * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const uint8_t * src =
            a.write<DstPort>() + a.dst_cb_off + (a.dst_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        uint8_t * dst = a.write<DdrPort>() + a.ddr_img_off + static_cast<size_t>(t0) * kTileBytes;
        runtime::DmaRing & ring = *lane_ring.data;
        ring.initialize_single(kBypass);
        ring.push_contiguous(dst, src, static_cast<uint32_t>(static_cast<size_t>(nt) * kTileBytes));
        ring.drain();
    }
};

}
