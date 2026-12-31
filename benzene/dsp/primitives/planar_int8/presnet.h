#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/conv1x1.h"
#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/lut.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::planar_int8 {

constexpr size_t kAddParamBytes = 512;

struct SatConvArgs {
    ConvRef conv{};
    int tiles = 0;
    size_t src_plane_bytes = 0;
    size_t dst_plane_bytes = 0;
    size_t src_tile_off = 0;
    size_t dst_tile_off = 0;
    int cur_cam_h = 0;
    size_t w_off = 0;
    size_t bias_off = 0;
    size_t add_off = 0;
};

using SatConvUses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Writes<DstPort>>;
using SatConvUpdUses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Updates<DstPort>>;

struct AddIn1Port : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct AddIn2Port : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct AddOutPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};

struct AuxStreamEntry {
    int conv_idx;
    size_t w_bytes;
    size_t bias_bytes;
    size_t add_bytes;
};

struct AuxStreamOff {
    size_t w_off;
    size_t bias_off;
    size_t add_off;
};

template <int kN>
struct AuxStreamLayoutInfo {
    AuxStreamEntry entries[kN];
    AuxStreamOff off[kN];
    size_t total_bytes;
    int transfers;
};

template <int kN>
consteval AuxStreamLayoutInfo<kN> make_aux_stream_layout(const std::array<AuxStreamEntry, kN> & entries) {
    AuxStreamLayoutInfo<kN> info{};
    size_t pos = 0;
    int xfers = 0;
    for (int i = 0; i < kN; i++) {
        info.entries[i] = entries[i];
        pos = cnn::round_up_tile(pos);
        info.off[i].w_off = pos;
        pos += entries[i].w_bytes;
        xfers++;
        pos = round_up_128(pos);
        info.off[i].bias_off = pos;
        pos += entries[i].bias_bytes;
        xfers++;
        if (entries[i].add_bytes > 0) {
            pos = round_up_128(pos);
            info.off[i].add_off = pos;
            pos += entries[i].add_bytes;
            xfers++;
        }
    }
    info.total_bytes = cnn::round_up_tile(pos);
    info.transfers = xfers;
    return info;
}

template <class Values, int kN, const AuxStreamLayoutInfo<kN> & kInfo>
struct ResidentAuxConvStream : schedule::Stream<runtime::DmaBypass::kBoth> {
    using Source = const Values *;
    static constexpr bool kAnchor = false;
    static constexpr int kSlots = 1;
    static constexpr size_t kSlotBytes = kInfo.total_bytes;

    static int transfers(const Source &, int) { return kInfo.transfers; }
    static schedule::Transfer transfer(const Source & v, int, int t) {
        if (t < kN) {
            const auto & e = kInfo.entries[t];
            return schedule::contiguous_transfer(kInfo.off[t].w_off, v->convs[e.conv_idx].weights,
                                                 static_cast<uint32_t>(e.w_bytes));
        }
        if (t < 2 * kN) {
            const int i = t - kN;
            const auto & e = kInfo.entries[i];
            return schedule::contiguous_transfer(kInfo.off[i].bias_off, v->convs[e.conv_idx].out_blocks,
                                                 static_cast<uint32_t>(e.bias_bytes));
        }
        int rem = t - 2 * kN;
        for (int i = 0; i < kN; i++) {
            const auto & e = kInfo.entries[i];
            if (e.add_bytes > 0) {
                if (rem == 0) {
                    return schedule::contiguous_transfer(kInfo.off[i].add_off, v->convs[e.conv_idx].aux,
                                                         static_cast<uint32_t>(e.add_bytes));
                }
                rem--;
            }
        }
        return {};
    }
    static int segment(const auto &, int) { return 0; }
};

template <int kImgSize>
[[gnu::always_inline]] inline void pack_stem0_rgb_qg(const uint8_t * img, int iy, int qg, Vector<uint8_t> out4[4]) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    if (iy < 0 || iy >= kImgSize) {
        out4[0] = zero;
        out4[1] = zero;
        out4[2] = zero;
        out4[3] = zero;
        return;
    }
    constexpr size_t kRowB = static_cast<size_t>(kImgSize) * 3;
    const uint8_t * __restrict row = img + static_cast<size_t>(iy) * kRowB;
    const Mask m36 = Mask::first_bytes(36);
    Vector<uint8_t> v_all;
    if (qg == 0) {
        v_all = vector::slide_up(vector::load_unaligned(row), zero, 3);
    } else if (qg < kImgSize / 32 - 1) {
        v_all = vector::load_unaligned(row + static_cast<size_t>(32 * qg - 1) * 3);
    } else {
        v_all = vector::slide_down(zero, vector::load_unaligned(row + kRowB - 128), 29);
    }
    const Vector<uint8_t> v1 = vector::rotate_right_bytes(v_all, 6);
    const Vector<uint8_t> v2 = vector::rotate_right_bytes(v_all, 12);
    const Vector<uint8_t> v3 = vector::rotate_right_bytes(v_all, 18);
    const VectorPair<uint8_t> p01 = vector::interleave(v1, v_all);
    const VectorPair<uint8_t> p23 = vector::interleave(v3, v2);
    const VectorPair<uint8_t> z01 = vector::interleave_chunks<2>(p23.low(), p01.low());
    const Vector<uint8_t> z23_lo = vector::interleave_chunks<2>(p23.high(), p01.high()).low();
    out4[0] = vector::select(m36, z01.low(), zero);
    out4[1] = vector::select(m36, vector::slide_down(z01.high(), z01.low(), 96), zero);
    out4[2] = vector::select(m36, vector::slide_down(z23_lo, z01.high(), 64), zero);
    out4[3] = vector::select(m36, vector::rotate_right_bytes(z23_lo, 32), zero);
}

template <int kKin, int kCamH, int kRq, int kTCam, bool kHasPad>
[[gnu::noinline]] inline void pack_native_3x3_s1_range(const uint8_t * src_u8, size_t src_plane_vecs,
                                                       const uint8_t * pad_codes, int t, uint8_t * dst_slot, int cb0,
                                                       int cb1, int cur_cam_h = kCamH) {
    constexpr size_t kCamVecs = static_cast<size_t>(kTCam) * kVecsPerTile;
    const Vector<uint8_t> * src_all = vector::vectors(src_u8);
    Vector<uint8_t> * dst = vector::vectors(dst_slot);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Vector<uint8_t> pattern0 = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
    const Mask mask0 = cnn::byte0_mask();

    const int cam = scalar::fast_div<kTCam>(t);
    const int lt = t - cam * kTCam;
    const int q_start = 16 * lt;
    const int max_q = cur_cam_h * kRq;

    int run_y[4], run_xq[4], run_off[4], run_len[4];
    int n_runs = 0;
    int valid_q = (max_q - q_start < 16) ? (max_q - q_start) : 16;
    if (valid_q < 0) valid_q = 0;
    {
        int rem = valid_q;
        int cur_q = q_start;
        int off = 0;
        while (rem > 0) {
            const int y = scalar::fast_div<kRq>(cur_q);
            const int xq = cur_q - y * kRq;
            const int len = (kRq - xq < rem) ? (kRq - xq) : rem;
            run_y[n_runs] = y;
            run_xq[n_runs] = xq;
            run_off[n_runs] = off;
            run_len[n_runs] = len;
            n_runs++;
            cur_q += len;
            off += len;
            rem -= len;
        }
    }

    for (int cb = cb0; cb < cb1; cb++) {
        const Vector<uint8_t> pad = kHasPad ? cnn::native_padding_vector(pad_codes + 32 * cb) : zero;
        const Vector<uint8_t> * __restrict cam_base =
            src_all + static_cast<size_t>(cb) * src_plane_vecs + static_cast<size_t>(cam) * kCamVecs;
        for (int dy = 0; dy < 3; dy++) {
            Vector<uint8_t> * out_l = dst + static_cast<size_t>((3 * dy + 0) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_c = dst + static_cast<size_t>((3 * dy + 1) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_r = dst + static_cast<size_t>((3 * dy + 2) * kKin + cb) * kVecsPerTile;
            for (int r = 0; r < n_runs; r++) {
                const int iy = run_y[r] + dy - 1;
                const int off = run_off[r];
                const int len = run_len[r];
                if (iy < 0 || iy >= cur_cam_h) {
                    for (int i = 0; i < len; i++) {
                        out_l[off + i] = pad;
                        out_c[off + i] = pad;
                        out_r[off + i] = pad;
                    }
                } else {
                    cnn::shift_row_run_exact<kRq>(cam_base + static_cast<size_t>(iy) * kRq, run_xq[r], len, pad,
                                                  pattern0, zero, mask0, out_l + off, out_c + off, out_r + off);
                }
            }
            for (int i = valid_q; i < 16; i++) {
                out_l[i] = pad;
                out_c[i] = pad;
                out_r[i] = pad;
            }
        }
    }
}

template <int kKin, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, bool kHasPad>
[[gnu::noinline]] inline void pack_native_3x3_s2_range(const uint8_t * src_u8, size_t src_plane_vecs,
                                                       const uint8_t * pad_codes, int t, uint8_t * dst_slot, int cb0,
                                                       int cb1) {
    constexpr size_t kInCamVecs = static_cast<size_t>(kInTCam) * kVecsPerTile;
    const Vector<uint8_t> * src_all = vector::vectors(src_u8);
    Vector<uint8_t> * dst = vector::vectors(dst_slot);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask mask0 = cnn::byte0_mask();

    const int cam = scalar::fast_div<kOutTCam>(t);
    const int lt = t - cam * kOutTCam;
    const int q_start = 16 * lt;
    const int max_q = kOutH * kOutRq;
    int valid_q = (max_q - q_start < 16) ? (max_q - q_start) : 16;
    if (valid_q < 0) valid_q = 0;

    int run_y[4], run_xq[4], run_off[4], run_len[4];
    int n_runs = 0;
    {
        int rem = valid_q;
        int cur_q = q_start;
        int off = 0;
        while (rem > 0) {
            const int y = scalar::fast_div<kOutRq>(cur_q);
            const int xq = cur_q - y * kOutRq;
            const int len = (kOutRq - xq < rem) ? (kOutRq - xq) : rem;
            run_y[n_runs] = y;
            run_xq[n_runs] = xq;
            run_off[n_runs] = off;
            run_len[n_runs] = len;
            n_runs++;
            cur_q += len;
            off += len;
            rem -= len;
        }
    }

    for (int cb = cb0; cb < cb1; cb++) {
        const Vector<uint8_t> pad = kHasPad ? cnn::native_padding_vector(pad_codes + 32 * cb) : zero;
        const Vector<uint8_t> * __restrict cam_base =
            src_all + static_cast<size_t>(cb) * src_plane_vecs + static_cast<size_t>(cam) * kInCamVecs;
        for (int dy = 0; dy < 3; dy++) {
            Vector<uint8_t> * out_l = dst + static_cast<size_t>((3 * dy + 0) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_c = dst + static_cast<size_t>((3 * dy + 1) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_r = dst + static_cast<size_t>((3 * dy + 2) * kKin + cb) * kVecsPerTile;
            for (int r = 0; r < n_runs; r++) {
                const int iy = 2 * run_y[r] + dy - 1;
                const int off = run_off[r];
                const int len = run_len[r];
                if (iy < 0 || iy >= kInH) {
                    for (int i = 0; i < len; i++) {
                        out_l[off + i] = pad;
                        out_c[off + i] = pad;
                        out_r[off + i] = pad;
                    }
                } else {
                    const Vector<uint8_t> * __restrict row = cam_base + static_cast<size_t>(iy) * kInRq;
                    const int xq0 = run_xq[r];
                    Vector<uint8_t> prev_q1 = (xq0 > 0) ? row[2 * xq0 - 1] : pad;
                    for (int i = 0; i < len; i++) {
                        const int oq = xq0 + i;
                        const Vector<uint8_t> q0 = row[2 * oq];
                        const Vector<uint8_t> q1 = (2 * oq + 1 < kInRq) ? row[2 * oq + 1] : pad;
                        const Vector<uint8_t> ev_p = vector::pack_low_halves(vector::reinterpret<uint16_t>(q1),
                                                                             vector::reinterpret<uint16_t>(q0));
                        const Vector<uint8_t> od_p = vector::pack_high_halves(vector::reinterpret<uint16_t>(q1),
                                                                              vector::reinterpret<uint16_t>(q0));
                        const Vector<uint8_t> center = vector::reinterpret<uint8_t>(
                            vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                        const Vector<uint8_t> right = vector::reinterpret<uint8_t>(
                            vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                        const Vector<uint8_t> left = vector::select(mask0, vector::rotate_right_bytes(prev_q1, 3),
                                                                    vector::rotate_right_bytes(right, 127));
                        prev_q1 = q1;
                        out_l[off + i] = left;
                        out_c[off + i] = center;
                        out_r[off + i] = right;
                    }
                }
            }
            for (int i = valid_q; i < 16; i++) {
                out_l[i] = pad;
                out_c[i] = pad;
                out_r[i] = pad;
            }
        }
    }
}

[[gnu::always_inline]] inline Vector<uint8_t> avgpool2x_quad(Vector<uint8_t> t0, Vector<uint8_t> t1, Vector<uint8_t> b0,
                                                             Vector<uint8_t> b1) {
    const Vector<uint8_t> te =
        vector::pack_low_halves(vector::reinterpret<uint16_t>(t1), vector::reinterpret<uint16_t>(t0));
    const Vector<uint8_t> to =
        vector::pack_high_halves(vector::reinterpret<uint16_t>(t1), vector::reinterpret<uint16_t>(t0));
    const Vector<uint8_t> be =
        vector::pack_low_halves(vector::reinterpret<uint16_t>(b1), vector::reinterpret<uint16_t>(b0));
    const Vector<uint8_t> bo =
        vector::pack_high_halves(vector::reinterpret<uint16_t>(b1), vector::reinterpret<uint16_t>(b0));
    const VectorPair<uint16_t> wte = vector::widen(te);
    const VectorPair<uint16_t> wto = vector::widen(to);
    const VectorPair<uint16_t> wbe = vector::widen(be);
    const VectorPair<uint16_t> wbo = vector::widen(bo);
    const Vector<int16_t> lo = (vector::reinterpret<int16_t>(wte.low()) + vector::reinterpret<int16_t>(wto.low())) +
                               (vector::reinterpret<int16_t>(wbe.low()) + vector::reinterpret<int16_t>(wbo.low()));
    const Vector<int16_t> hi = (vector::reinterpret<int16_t>(wte.high()) + vector::reinterpret<int16_t>(wto.high())) +
                               (vector::reinterpret<int16_t>(wbe.high()) + vector::reinterpret<int16_t>(wbo.high()));
    const Vector<int16_t> lo_s = (lo + Vector<int16_t>::splat(2)) >> 2;
    const Vector<int16_t> hi_s = (hi + Vector<int16_t>::splat(2)) >> 2;
    const Vector<uint8_t> packed = vector::pack_to_uint8_saturating(hi_s, lo_s);
    return vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(packed)));
}

template <int kKin, int kKout>
struct SatConv1x1Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();
    struct Weights : schedule::ProgressiveWeights<cnn::round_up_tile(static_cast<size_t>(kKout) * kColBytes +
                                                                     static_cast<size_t>(kKout) * kBiasBytes),
                                                  runtime::DmaBypass::kBoth> {
        static int transfers(const SatConvUses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const SatConvUses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kKout * kBiasBytes));
            }
            const int cb = 2 * (idx - 1);
            return schedule::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                                 a.conv.weights + static_cast<size_t>(cb) * kColBytes,
                                                 static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const SatConvUses & a, schedule::Unit unit, schedule::Resident<Weights> weights) {
        const int cb = 2 * unit.index;
        if (unit.index == 0) weights.wait(0);
        weights.wait(unit.index + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + static_cast<size_t>(kKout) * kColBytes;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileBytes;
        uint8_t * dst = a.write<DstPort>() + a.dst_tile_off * kTileBytes;
        cnn::clear_both_integer_accumulators();
        cnn::multiply_strided_column_pair_saturated<kKin>(
            src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
            w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
            b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
            dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, a.tiles);
    }
};

template <int kKin, int kKout, class WStream>
struct StreamedSatConv1x1Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();

    static void run(const SatConvUses & a, schedule::Streamed<WStream> w) {
        const uint8_t * w_base = w.data + a.w_off;
        const uint8_t * b_base = w.data + a.bias_off;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileBytes;
        uint8_t * dst = a.write<DstPort>() + a.dst_tile_off * kTileBytes;
        cnn::clear_both_integer_accumulators();
        for (int cb = 0; cb < kKout; cb += 2) {
            cnn::multiply_strided_column_pair_saturated<kKin>(
                src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
                b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
                dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, a.tiles);
        }
    }
};

struct OneSatUnit {
    static int units(const SatConvArgs &) { return 1; }
};

template <int kKin, int kKout>
struct SatConv1x1SiluHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();
    struct Weights : schedule::ProgressiveWeights<cnn::round_up_tile(static_cast<size_t>(kKout) * kColBytes +
                                                                     static_cast<size_t>(kKout) * kBiasBytes),
                                                  runtime::DmaBypass::kBoth> {
        static int transfers(const SatConvUses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const SatConvUses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kKout * kBiasBytes));
            }
            const int cb = 2 * (idx - 1);
            return schedule::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                                 a.conv.weights + static_cast<size_t>(cb) * kColBytes,
                                                 static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const SatConvUses & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<ColPairSignal>) {
        const int cb = 2 * unit.index;
        if (unit.index == 0) weights.wait(0);
        weights.wait(unit.index + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + static_cast<size_t>(kKout) * kColBytes;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileBytes;
        uint8_t * dst = a.write<DstPort>() + a.dst_tile_off * kTileBytes;
        cnn::clear_both_integer_accumulators();
        cnn::multiply_strided_column_pair_saturated<kKin>(
            src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
            w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
            b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
            dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, a.tiles);
    }
};

struct SatConv1x1SiluHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const SatConvUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<ColPairSignal>) {
        const int cb0 = 2 * unit.index;
        const int total_vecs = a.tiles * kVecsPerTile;
        const int chunk = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * chunk;
        const int v1 = (v0 + chunk < total_vecs) ? (v0 + chunk) : total_vecs;
        if (v0 >= v1) return;
        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>() + a.dst_tile_off * kTileBytes);
        vector::apply_silu_g32_u8_cb(a.conv.aux, dst + static_cast<size_t>(cb0 + 0) * plane_vecs, cb0 + 0, v0, v1);
        vector::apply_silu_g32_u8_cb(a.conv.aux, dst + static_cast<size_t>(cb0 + 1) * plane_vecs, cb0 + 1, v0, v1);
    }
};

template <int kKout>
struct SatColPairUnits {
    static int units(const SatConvArgs &) { return kKout / 2; }
};

template <int kTileChunk>
struct AddChunkSlot : i8::Buffer<2 * kTileChunk> {};
struct AddPtrSlot : schedule::Buffer<const uint8_t *, 32> {};

template <int kKin, int kKout, int kTileChunk>
struct SatConv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();
    struct Weights : schedule::ProgressiveWeights<cnn::round_up_tile(static_cast<size_t>(kKout) * kColBytes +
                                                                     static_cast<size_t>(kKout) * kBiasBytes),
                                                  runtime::DmaBypass::kBoth> {
        static int transfers(const SatConvUpdUses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const SatConvUpdUses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kKout * kBiasBytes));
            }
            const int cb = 2 * (idx - 1);
            return schedule::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                                 a.conv.weights + static_cast<size_t>(cb) * kColBytes,
                                                 static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const SatConvUpdUses & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<AddChunkSlot<kTileChunk>> slot) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int cb = 2 * pair;
        if (unit.index == 0) weights.wait(0);
        weights.wait(pair + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + static_cast<size_t>(kKout) * kColBytes;
        const uint8_t * src = a.read<SrcPort>() + (a.src_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        cnn::clear_both_integer_accumulators();
        cnn::multiply_strided_column_pair_saturated<kKin>(
            src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
            w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
            b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst, dst + static_cast<size_t>(kTileChunk) * kTileBytes,
            nt);
    }
};

template <int kKin, int kKout, int kTileChunk, class WStream>
struct StreamedSatConv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();

    static void run(const SatConvUpdUses & a, schedule::Unit unit, schedule::Streamed<WStream> w,
                    schedule::Out<AddChunkSlot<kTileChunk>> slot, schedule::Out<AddPtrSlot> ap_ptr) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int cb = 2 * pair;
        const uint8_t * w_base = w.data + a.w_off;
        const uint8_t * b_base = w.data + a.bias_off;
        const uint8_t * src = a.read<SrcPort>() + (a.src_tile_off + static_cast<size_t>(t0)) * kTileBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        cnn::clear_both_integer_accumulators();
        cnn::multiply_strided_column_pair_saturated<kKin>(
            src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
            w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
            b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst, dst + static_cast<size_t>(kTileChunk) * kTileBytes,
            nt);
        ap_ptr.data[0] = w.data + a.add_off;
    }
};

template <int kTileChunk>
struct SatConv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const SatConvUpdUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk>> slot) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int total_vecs = nt * kVecsPerTile;
        const int part_sz = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * part_sz;
        const int v1 = (v0 + part_sz < total_vecs) ? (v0 + part_sz) : total_vecs;
        if (v0 >= v1) return;

        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        const size_t tile_vec_off = (a.dst_tile_off + static_cast<size_t>(t0)) * kVecsPerTile;
        Vector<uint8_t> * dst_all = vector::vectors(a.write<DstPort>());
        for (int sub = 0; sub < 2; sub++) {
            const int cb = 2 * pair + sub;
            const uint8_t * ap = a.conv.aux + static_cast<size_t>(cb) * kAddParamBytes;
            const Vector<uint8_t> ma = vector::load_unaligned(ap + 0);
            const Vector<uint8_t> mb = vector::load_unaligned(ap + 128);
            const Vector<uint16_t> bn = vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
            const Vector<uint8_t> sh = vector::load_unaligned(ap + 384);
            const Vector<uint8_t> * __restrict qa = slot.data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off;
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
};

template <int kTileChunk>
struct StreamedSatConv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const SatConvUpdUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk>> slot, schedule::In<AddPtrSlot> ap_ptr) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int total_vecs = nt * kVecsPerTile;
        const int part_sz = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * part_sz;
        const int v1 = (v0 + part_sz < total_vecs) ? (v0 + part_sz) : total_vecs;
        if (v0 >= v1) return;

        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        const size_t tile_vec_off = (a.dst_tile_off + static_cast<size_t>(t0)) * kVecsPerTile;
        Vector<uint8_t> * dst_all = vector::vectors(a.write<DstPort>());
        const uint8_t * add_base = ap_ptr.data[0];
        for (int sub = 0; sub < 2; sub++) {
            const int cb = 2 * pair + sub;
            const uint8_t * ap = add_base + static_cast<size_t>(cb) * kAddParamBytes;
            const Vector<uint8_t> ma = vector::load(ap + 0);
            const Vector<uint8_t> mb = vector::load(ap + 128);
            const Vector<uint16_t> bn = vector::load(reinterpret_cast<const uint16_t *>(ap + 256));
            const Vector<uint8_t> sh = vector::load(ap + 384);
            const Vector<uint8_t> * __restrict qa = slot.data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off;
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
};

template <int kKout, int kTileChunk>
struct AddChunkUnits {
    static int units(const SatConvArgs & a) { return (kKout / 2) * ((a.tiles + kTileChunk - 1) / kTileChunk); }
};

template <int kKin>
struct SatPacked3x3Slot : i8::Buffer<9 * kKin> {};

template <class Uses, int kKin, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad>
struct SatPack3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<SatPacked3x3Slot<kKin>> slot) {
        static_assert(kKin % kParts == 0);
        constexpr int kPer = kKin / kParts;
        const int cb0 = part.index * kPer;
        const int cb1 = cb0 + kPer;
        const size_t src_plane_vecs = a.src_plane_bytes / vector::kVectorBytes;
        const uint8_t * src = a.template read<SrcPort>() + a.src_tile_off * kTileBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        if constexpr (kStride == 1) {
            const int h = (a.cur_cam_h > 0) ? a.cur_cam_h : kInH;
            pack_native_3x3_s1_range<kKin, kInH, kInRq, kInTCam, kHasPad>(src, src_plane_vecs, a.conv.pad_codes,
                                                                          unit.index, dst, cb0, cb1, h);
        } else {
            pack_native_3x3_s2_range<kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kHasPad>(
                src, src_plane_vecs, a.conv.pad_codes, unit.index, dst, cb0, cb1);
        }
    }
};

template <class Uses, int kKin, int kKout, int kCbStart = 0>
struct SatHmx3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kKT = 9 * kKin;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKT>();
    static constexpr size_t kTotalW = static_cast<size_t>(kKout) * kColBytes;
    struct Weights : schedule::ProgressiveWeights<cnn::round_up_tile(kTotalW + static_cast<size_t>(kKout) * kBiasBytes),
                                                  runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const Uses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(kTotalW,
                                                     a.conv.out_blocks + static_cast<size_t>(kCbStart) * kBiasBytes,
                                                     static_cast<uint32_t>(kKout * kBiasBytes));
            }
            const int cb = 2 * (idx - 1);
            return schedule::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                                 a.conv.weights + static_cast<size_t>(kCbStart + cb) * kColBytes,
                                                 static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const Uses & a, schedule::Unit unit, schedule::In<SatPacked3x3Slot<kKin>> slot,
                    schedule::Resident<Weights> weights) {
        if (unit.index == 0) weights.wait(0);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + kTotalW;
        uint8_t * dst = a.template write<DstPort>() + (a.dst_tile_off + static_cast<size_t>(unit.index)) * kTileBytes;
        cnn::clear_both_integer_accumulators();
        for (int pair = 0; pair < kKout / 2; pair++) {
            if (unit.index == 0) weights.wait(pair + 1);
            const int cb = 2 * pair;
            cnn::multiply_strided_column_pair_saturated<kKT>(
                reinterpret_cast<const uint8_t *>(slot.data), kTileBytes, w_base + static_cast<size_t>(cb) * kColBytes,
                w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
                b_base + static_cast<size_t>(cb + 1) * kBiasBytes,
                dst + static_cast<size_t>(kCbStart + cb) * a.dst_plane_bytes,
                dst + static_cast<size_t>(kCbStart + cb + 1) * a.dst_plane_bytes, 1);
        }
    }
};

template <int kKin, int kKout, class WStream>
struct StreamedSatHmx3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kKT = 9 * kKin;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKT>();

    static void run(const SatConvUses & a, schedule::Unit unit, schedule::In<SatPacked3x3Slot<kKin>> slot,
                    schedule::Streamed<WStream> w) {
        const uint8_t * w_base = w.data + a.w_off;
        const uint8_t * b_base = w.data + a.bias_off;
        uint8_t * dst = a.write<DstPort>() + (a.dst_tile_off + static_cast<size_t>(unit.index)) * kTileBytes;
        cnn::clear_both_integer_accumulators();
        for (int cb = 0; cb < kKout; cb += 2) {
            cnn::multiply_strided_column_pair_saturated<kKT>(
                reinterpret_cast<const uint8_t *>(slot.data), kTileBytes, w_base + static_cast<size_t>(cb) * kColBytes,
                w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasBytes,
                b_base + static_cast<size_t>(cb + 1) * kBiasBytes, dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
                dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, 1);
        }
    }
};

struct SatTileUnits {
    static int units(const SatConvArgs & a) { return a.tiles; }
};

template <int kKin>
constexpr int kSatPack3x3Parts = (kKin % 4 == 0) ? 4 : ((kKin % 2 == 0) ? 2 : 1);

template <int kKin>
constexpr int kSatPack3x3Ring = (kKin <= 4) ? 4 : 2;

struct SignedAddArgs {
    const uint8_t * add_aux;
    int tiles;
    size_t plane_bytes;
};
using SignedAddUses = schedule::Placed<SignedAddArgs, Reads<AddIn1Port>, Reads<AddIn2Port>, Writes<AddOutPort>>;

struct SignedAddStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const SignedAddUses & a, schedule::Unit unit, schedule::Part<kParts> part) {
        const int cb = unit.index;
        const size_t plane_vecs = a.plane_bytes / vector::kVectorBytes;
        const int total_vecs = a.tiles * kVecsPerTile;
        const int chunk = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * chunk;
        const int v1 = (v0 + chunk < total_vecs) ? (v0 + chunk) : total_vecs;
        if (v0 >= v1) return;

        const uint8_t * ap = a.add_aux + static_cast<size_t>(cb) * kSignedAddParamBytes;
        const Vector<uint8_t> ma = vector::load_unaligned(ap + 0);
        const Vector<uint8_t> mb = vector::load_unaligned(ap + 128);
        const Vector<uint16_t> bp = vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
        const Vector<uint16_t> bn = vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 384));
        const Vector<uint8_t> sh = vector::load_unaligned(ap + 512);

        const Vector<uint8_t> * __restrict s1 =
            vector::vectors(a.read<AddIn1Port>()) + static_cast<size_t>(cb) * plane_vecs;
        const Vector<uint8_t> * __restrict s2 =
            vector::vectors(a.read<AddIn2Port>()) + static_cast<size_t>(cb) * plane_vecs;
        Vector<uint8_t> * __restrict dst =
            vector::vectors(a.write<AddOutPort>()) + static_cast<size_t>(cb) * plane_vecs;
        int v = v0;
        for (; v + 3 < v1; v += 4) {
            dst[v + 0] = vector::combine_u8_native_signed(s1[v + 0], s2[v + 0], ma, mb, bp, bn, sh);
            dst[v + 1] = vector::combine_u8_native_signed(s1[v + 1], s2[v + 1], ma, mb, bp, bn, sh);
            dst[v + 2] = vector::combine_u8_native_signed(s1[v + 2], s2[v + 2], ma, mb, bp, bn, sh);
            dst[v + 3] = vector::combine_u8_native_signed(s1[v + 3], s2[v + 3], ma, mb, bp, bn, sh);
        }
        for (; v < v1; v++) dst[v] = vector::combine_u8_native_signed(s1[v], s2[v], ma, mb, bp, bn, sh);
    }
};

struct EightCbUnits {
    static int units(const SignedAddArgs &) { return 8; }
};

struct AvgPoolArgs {
    int blocks;
    int batch;
    int in_y0;
    int out_y0;
    int out_h;
    int in_rq;
    int out_rq;
    size_t in_plane_vecs;
    size_t in_cam_vecs;
    size_t out_plane_vecs;
    size_t out_cam_vecs;
};
using AvgPoolUses = schedule::Placed<AvgPoolArgs, Reads<SrcPort>, Writes<DstPort>>;
using AvgPoolUpdUses = schedule::Placed<AvgPoolArgs, Reads<SrcPort>, Updates<DstPort>>;

template <class Uses>
struct AvgPoolStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part) {
        const int cb = unit.index / a.batch;
        const int cam = unit.index - cb * a.batch;
        const int rows_per_part = (a.out_h + kWorkers - 1) / kWorkers;
        const int ry0 = part.index * rows_per_part;
        const int ry1 = (ry0 + rows_per_part < a.out_h) ? (ry0 + rows_per_part) : a.out_h;
        const Vector<uint8_t> * s_cam = vector::vectors(a.template read<SrcPort>()) +
                                        static_cast<size_t>(cb) * a.in_plane_vecs +
                                        static_cast<size_t>(cam) * a.in_cam_vecs;
        Vector<uint8_t> * d_cam = vector::vectors(a.template write<DstPort>()) +
                                  static_cast<size_t>(cb) * a.out_plane_vecs +
                                  static_cast<size_t>(cam) * a.out_cam_vecs;
        for (int ry = ry0; ry < ry1; ry++) {
            const Vector<uint8_t> * rt = s_cam + static_cast<size_t>(a.in_y0 + 2 * ry) * a.in_rq;
            const Vector<uint8_t> * rb = s_cam + static_cast<size_t>(a.in_y0 + 2 * ry + 1) * a.in_rq;
            Vector<uint8_t> * dst = d_cam + static_cast<size_t>(a.out_y0 + ry) * a.out_rq;
            for (int oq = 0; oq < a.out_rq; oq++) {
                dst[oq] = avgpool2x_quad(rt[2 * oq], rt[2 * oq + 1], rb[2 * oq], rb[2 * oq + 1]);
            }
        }
    }
};

struct AvgPoolUnits {
    static int units(const AvgPoolArgs & a) { return a.blocks * a.batch; }
};

struct UpsampleArgs {
    int batch;
    int in_h;
    int in_rq;
    size_t in_plane_vecs;
    size_t in_cam_vecs;
    size_t out_plane_vecs;
    size_t out_cam_vecs;
};
using UpsampleUses = schedule::Placed<UpsampleArgs, Reads<SrcPort>, Writes<DstPort>>;

struct UpsampleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const UpsampleUses & a, schedule::Unit unit) {
        const int cb = unit.index / a.batch;
        const int cam = unit.index - cb * a.batch;
        const int out_rq = 2 * a.in_rq;
        const Vector<uint8_t> * s_cam = vector::vectors(a.read<SrcPort>()) + static_cast<size_t>(cb) * a.in_plane_vecs +
                                        static_cast<size_t>(cam) * a.in_cam_vecs;
        Vector<uint8_t> * d_cam = vector::vectors(a.write<DstPort>()) + static_cast<size_t>(cb) * a.out_plane_vecs +
                                  static_cast<size_t>(cam) * a.out_cam_vecs;
        for (int iy = 0; iy < a.in_h; iy++) {
            const Vector<uint8_t> * sr = s_cam + static_cast<size_t>(iy) * a.in_rq;
            Vector<uint8_t> * d0 = d_cam + static_cast<size_t>(2 * iy) * out_rq;
            Vector<uint8_t> * d1 = d_cam + static_cast<size_t>(2 * iy + 1) * out_rq;
            for (int iq = 0; iq < a.in_rq; iq++) {
                const VectorPair<uint8_t> dup = vector::interleave(sr[iq], sr[iq]);
                const VectorPair<uint32_t> sp = vector::deinterleave(vector::reinterpret<uint32_t>(dup.high()),
                                                                     vector::reinterpret<uint32_t>(dup.low()));
                const Vector<uint8_t> q0 = vector::reinterpret<uint8_t>(sp.low());
                const Vector<uint8_t> q1 = vector::reinterpret<uint8_t>(sp.high());
                d0[2 * iq + 0] = q0;
                d0[2 * iq + 1] = q1;
                d1[2 * iq + 0] = q0;
                d1[2 * iq + 1] = q1;
            }
        }
    }
};

struct UpsampleUnits {
    static int units(const UpsampleArgs & a) { return 8 * a.batch; }
};

struct ContiguousDmaArgs {
    size_t ddr_off = 0;
    size_t num_bytes = 0;
    size_t vtcm_byte_off = 0;
};
using ContiguousLoadUses = schedule::Placed<ContiguousDmaArgs, Reads<DdrPort>, Writes<DstPort>>;
using ContiguousLoadUpdUses = schedule::Placed<ContiguousDmaArgs, Reads<DdrPort>, Updates<DstPort>>;
using ContiguousStoreUses = schedule::Placed<ContiguousDmaArgs, Reads<SrcPort>, Writes<DdrPort>>;
using ContiguousStoreUpdUses = schedule::Placed<ContiguousDmaArgs, Reads<SrcPort>, Updates<DdrPort>>;

template <class Uses, bool kToVtcm, runtime::DmaBypass kBypass>
struct ContiguousDmaStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const Uses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_with_scalar_stores(kBypass);
        if constexpr (kToVtcm) {
            lane_ring.data->push_contiguous(a.template write<DstPort>() + a.vtcm_byte_off,
                                            a.template read<DdrPort>() + a.ddr_off, static_cast<uint32_t>(a.num_bytes));
        } else {
            lane_ring.data->push_contiguous(a.template write<DdrPort>() + a.ddr_off,
                                            a.template read<SrcPort>() + a.vtcm_byte_off,
                                            static_cast<uint32_t>(a.num_bytes));
        }
        lane_ring.data->drain();
    }
};

struct OneContiguousUnit {
    static int units(const ContiguousDmaArgs &) { return 1; }
};

struct StridedBatchDmaArgs {
    size_t ddr_off = 0;
    int blocks = 0;
    int batch = 1;
    size_t cam_tiles_bytes = 0;
    size_t ddr_cb_stride = 0;
    size_t ddr_tile_off_bytes = 0;
    size_t img_stride_bytes = 0;
    size_t vtcm_cb_off_bytes = 0;
};
using StridedLoadUses = schedule::Placed<StridedBatchDmaArgs, Reads<DdrPort>, Writes<DstPort>>;
using StridedLoadUpdUses = schedule::Placed<StridedBatchDmaArgs, Reads<DdrPort>, Updates<DstPort>>;
using StridedStoreUses = schedule::Placed<StridedBatchDmaArgs, Reads<SrcPort>, Writes<DdrPort>>;
using StridedStoreUpdUses = schedule::Placed<StridedBatchDmaArgs, Reads<SrcPort>, Updates<DdrPort>>;

template <class Uses, bool kToVtcm, runtime::DmaBypass kBypass>
struct StridedBatchDmaStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const Uses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_with_scalar_stores(kBypass);
        const uint32_t row_b = static_cast<uint32_t>(a.cam_tiles_bytes);
        const uint32_t vtcm_stride = static_cast<uint32_t>(static_cast<size_t>(a.batch) * a.cam_tiles_bytes);
        const uint32_t ddr_stride = static_cast<uint32_t>(a.ddr_cb_stride);
        if constexpr (kToVtcm) {
            uint8_t * vtcm = a.template write<DstPort>() + a.vtcm_cb_off_bytes;
            const uint8_t * ddr = a.template read<DdrPort>() + a.ddr_off;
            for (int ib = 0; ib < a.batch; ib++) {
                lane_ring.data->push(vtcm + static_cast<size_t>(ib) * a.cam_tiles_bytes,
                                     ddr + static_cast<size_t>(ib) * a.img_stride_bytes + a.ddr_tile_off_bytes, row_b,
                                     static_cast<uint32_t>(a.blocks), vtcm_stride, ddr_stride);
            }
        } else {
            const uint8_t * vtcm = a.template read<SrcPort>() + a.vtcm_cb_off_bytes;
            uint8_t * ddr = a.template write<DdrPort>() + a.ddr_off;
            for (int ib = 0; ib < a.batch; ib++) {
                lane_ring.data->push(ddr + static_cast<size_t>(ib) * a.img_stride_bytes + a.ddr_tile_off_bytes,
                                     vtcm + static_cast<size_t>(ib) * a.cam_tiles_bytes, row_b,
                                     static_cast<uint32_t>(a.blocks), ddr_stride, vtcm_stride);
            }
        }
        lane_ring.data->drain();
    }
};

struct OneStridedBatchUnit {
    static int units(const StridedBatchDmaArgs &) { return 1; }
};

}
