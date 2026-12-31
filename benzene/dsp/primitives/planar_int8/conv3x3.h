#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/conv1x1.h"
#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/vector/lane_movement.h"

namespace benzene::primitives::planar_int8 {

struct Conv3x3Args {
    ConvRef conv{};
    int batch = 1;
    int out_h = 0;
    int in_y_offset = 0;
    int in_h_total = 0;
    size_t src_cb_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t src_img_bytes = 0;
    size_t dst_img_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
    size_t dst_tile_off = 0;
    size_t stream_w_off = 0;
    size_t stream_b_off = 0;
};

using Conv3x3Uses = schedule::Placed<Conv3x3Args, Reads<SrcPort>, Writes<DstPort>>;
using Conv3x3UpdUses = schedule::Placed<Conv3x3Args, Reads<SrcPort>, Updates<DstPort>>;

template <int kInCb, int kTU = kConv3x3TU<kInCb>>
struct Packed3x3Slot : i8::Buffer<9 * kInCb * kTU> {};

template <class Uses, int kInW, int kStride, int kInCb, int kTU = kConv3x3TU<kInCb>>
struct Pack3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kTotalPairs = 3 * kInCb;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileBytes;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Packed3x3Slot<kInCb, kTU>> slot) {
        const int p0 = kTotalPairs * part.index / kParts;
        const int p1 = kTotalPairs * (part.index + 1) / kParts;
        if (p0 >= p1) return;

        const int t_img = (a.out_h * kOutRq + 15) / 16;
        const int u_img = (t_img + kTU - 1) / kTU;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int ti0 = (unit.index - bi * u_img) * kTU;
        const int nt = std::min(kTU, t_img - ti0);
        const int g_q0 = ti0 * 16;
        const int total_out_q = a.out_h * kOutRq;
        const int valid_q = std::min(nt * 16, total_out_q - g_q0);
        const int pad_end_q = nt * 16;

        constexpr int kMaxRuns = kTU * 4 + 2;
        int run_y[kMaxRuns], run_xq[kMaxRuns], run_off[kMaxRuns], run_len[kMaxRuns];
        int n_runs = 0;
        {
            int rem = valid_q;
            int cur_q = g_q0;
            int off = 0;
            while (rem > 0) {
                const int oy = scalar::fast_div<kOutRq>(cur_q);
                const int oxq = cur_q - oy * kOutRq;
                const int len = std::min(rem, kOutRq - oxq);
                run_y[n_runs] = oy;
                run_xq[n_runs] = oxq;
                run_off[n_runs] = off;
                run_len[n_runs] = len;
                n_runs++;
                cur_q += len;
                off += len;
                rem -= len;
            }
        }

        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Vector<uint8_t> pattern0 = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
        const Mask mask0 = cnn::byte0_mask();
        const uint8_t * src_b = a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.src_img_bytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);

        int prev_ic = -1;
        Vector<uint8_t> pad = zero;
        const Vector<uint8_t> * s_ic = nullptr;

        for (int p = p0; p < p1; p++) {
            const int ic = scalar::fast_div<3>(p);
            const int dy = p - ic * 3;
            if (ic != prev_ic) {
                pad = vector::load_unaligned(a.conv.pad_codes + static_cast<size_t>(ic) * 128);
                s_ic = vector::vectors(src_b + static_cast<size_t>(ic) * a.src_cb_bytes);
                prev_ic = ic;
            }
            Vector<uint8_t> * out_l =
                vector::vectors(dst + static_cast<size_t>((dy * 3 + 0) * kInCb + ic) * kSliceBytes);
            Vector<uint8_t> * out_c =
                vector::vectors(dst + static_cast<size_t>((dy * 3 + 1) * kInCb + ic) * kSliceBytes);
            Vector<uint8_t> * out_r =
                vector::vectors(dst + static_cast<size_t>((dy * 3 + 2) * kInCb + ic) * kSliceBytes);

            for (int r = 0; r < n_runs; r++) {
                const int oy = run_y[r];
                const int oxq = run_xq[r];
                const int off = run_off[r];
                const int run_q = run_len[r];
                const int iy = oy * kStride + dy - 1 + a.in_y_offset;
                if (iy < 0 || iy >= a.in_h_total) {
                    for (int i = 0; i < run_q; i++) {
                        out_l[off + i] = pad;
                        out_c[off + i] = pad;
                        out_r[off + i] = pad;
                    }
                } else if constexpr (kStride == 1) {
                    const Vector<uint8_t> * srow = s_ic + static_cast<size_t>(iy) * kInRq;
                    if constexpr ((kInW & 3) == 0) {
                        cnn::shift_row_run_exact<kInRq>(srow, oxq, run_q, pad, pattern0, zero, mask0, out_l + off,
                                                        out_c + off, out_r + off);
                    } else {
                        Vector<uint8_t> prev = cnn::load_quad_clamped<kInW>(srow, oxq - 1, pad);
                        Vector<uint8_t> cur = cnn::load_quad_clamped<kInW>(srow, oxq, pad);
                        for (int i = 0; i < run_q; i++) {
                            const Vector<uint8_t> nxt = cnn::load_quad_clamped<kInW>(srow, oxq + i + 1, pad);
                            out_l[off + i] = vector::select(mask0, vector::rotate_right_bytes(prev, 3),
                                                            vector::rotate_right_bytes(cur, 127));
                            out_c[off + i] = cur;
                            out_r[off + i] = vector::reinterpret<uint8_t>(vector::add_shifted_left(
                                vector::reinterpret<int32_t>(vector::reinterpret<uint32_t>(cur) >> 8),
                                vector::reinterpret<int32_t>(nxt), 24));
                            prev = cur;
                            cur = nxt;
                        }
                    }
                } else {
                    const Vector<uint8_t> * srow = s_ic + static_cast<size_t>(iy) * kInRq;
                    if constexpr ((kInW & 3) == 0) {
                        if (2 * (oxq + run_q - 1) + 1 < kInRq) {
                            Vector<uint8_t> prev_q1 = (oxq > 0) ? srow[2 * oxq - 1] : pad;
                            const Vector<uint8_t> * sp = srow + 2 * oxq;
                            for (int i = 0; i < run_q; i++) {
                                const Vector<uint8_t> q0 = sp[2 * i];
                                const Vector<uint8_t> q1 = sp[2 * i + 1];
                                const Vector<uint8_t> ev_p = vector::pack_low_halves(vector::reinterpret<uint16_t>(q1),
                                                                                     vector::reinterpret<uint16_t>(q0));
                                const Vector<uint8_t> od_p = vector::pack_high_halves(
                                    vector::reinterpret<uint16_t>(q1), vector::reinterpret<uint16_t>(q0));
                                const Vector<uint8_t> center = vector::reinterpret<uint8_t>(
                                    vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                                const Vector<uint8_t> right = vector::reinterpret<uint8_t>(
                                    vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                                const Vector<uint8_t> left =
                                    vector::select(mask0, vector::rotate_right_bytes(prev_q1, 3),
                                                   vector::rotate_right_bytes(right, 127));
                                prev_q1 = q1;
                                out_l[off + i] = left;
                                out_c[off + i] = center;
                                out_r[off + i] = right;
                            }
                            continue;
                        }
                    }
                    Vector<uint8_t> prev_q1 = cnn::load_quad_clamped<kInW>(srow, 2 * oxq - 1, pad);
                    for (int i = 0; i < run_q; i++) {
                        const Vector<uint8_t> q0 = cnn::load_quad_clamped<kInW>(srow, 2 * (oxq + i), pad);
                        const Vector<uint8_t> q1 = cnn::load_quad_clamped<kInW>(srow, 2 * (oxq + i) + 1, pad);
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
            for (int i = valid_q; i < pad_end_q; i++) {
                out_l[i] = pad;
                out_c[i] = pad;
                out_r[i] = pad;
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx3x3Base {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kKT = 9 * kInCb;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
    static constexpr size_t kTotalW = static_cast<size_t>(kOutCb) * kColB;
    static constexpr int kPairs = (kOutCb + 1) / 2;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileBytes;

    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(kTotalW + static_cast<size_t>(kOutCb) * kBiasBytes),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return kPairs + 1; }
        static schedule::Transfer transfer(const Uses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(kTotalW,
                                                     a.conv.out_blocks + static_cast<size_t>(kCbStart) * kBiasBytes,
                                                     static_cast<uint32_t>(kOutCb * kBiasBytes));
            }
            const int cb0 = 2 * (idx - 1);
            const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
            return schedule::contiguous_transfer(static_cast<size_t>(cb0) * kColB,
                                                 a.conv.weights + static_cast<size_t>(kCbStart + cb0) * kColB,
                                                 static_cast<uint32_t>(cols * kColB));
        }
    };

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                                            schedule::Resident<Weights> weights) {
        if (unit.index == 0) {
            weights.wait(0);
            cnn::clear_both_integer_accumulators();
        }
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        const int u_img = (t_img + kTU - 1) / kTU;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int ti0 = (unit.index - bi * u_img) * kTU;
        const int nt = std::min(kTU, t_img - ti0);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + kTotalW;
        const auto * slot_u8 = reinterpret_cast<const uint8_t *>(slot.data);
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                        (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileBytes;
        for (int p = 0; p < kPairs; p++) {
            if (unit.index == 0) weights.wait(p + 1);
            const int cb0 = 2 * p;
            if (cb0 + 1 < kOutCb) {
                cnn::multiply_strided_column_pair_saturated<kKT>(
                    slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    w_base + static_cast<size_t>(cb0 + 1) * kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes,
                    dst + static_cast<size_t>(kCbStart + cb0 + 1) * a.dst_cb_bytes, nt);
            } else {
                cnn::multiply_strided_single_column_saturated<kKT>(
                    slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes, nt);
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx3x3PlainStage : Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU> {
    using Base = Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx3x3Stage : Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU> {
    using Base = Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0,
          int kTU = kConv3x3TU<kInCb>>
struct StreamedHmx3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kKT = 9 * kInCb;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
    static constexpr int kPairs = (kOutCb + 1) / 2;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileBytes;

    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        const int u_img = (t_img + kTU - 1) / kTU;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int ti0 = (unit.index - bi * u_img) * kTU;
        const int nt = std::min(kTU, t_img - ti0);
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const auto * slot_u8 = reinterpret_cast<const uint8_t *>(slot.data);
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                        (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileBytes;
        for (int p = 0; p < kPairs; p++) {
            const int cb0 = 2 * p;
            if (cb0 + 1 < kOutCb) {
                cnn::multiply_strided_column_pair_saturated<kKT>(
                    slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    w_base + static_cast<size_t>(cb0 + 1) * kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes,
                    dst + static_cast<size_t>(kCbStart + cb0 + 1) * a.dst_cb_bytes, nt);
            } else {
                cnn::multiply_strided_single_column_saturated<kKT>(
                    slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes, nt);
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kOutCb, int kCbStart, int kTU, SiluMode kMode>
struct Silu3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        const int u_img = (t_img + kTU - 1) / kTU;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int ti0 = (unit.index - bi * u_img) * kTU;
        const int nt = std::min(kTU, t_img - ti0);
        const int vecs_per_cb = nt * kVecsPerTile;
        const int grand = kOutCb * vecs_per_cb;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        uint8_t * dst_base = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                             (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileBytes;
        for (int c = 0; c < kOutCb; c++) {
            const int lo = std::max(w0, c * vecs_per_cb) - c * vecs_per_cb;
            const int hi = std::min(w1, (c + 1) * vecs_per_cb) - c * vecs_per_cb;
            if (lo >= hi) continue;
            const int gcb = kCbStart + c;
            Vector<uint8_t> * plane = vector::vectors(dst_base + static_cast<size_t>(gcb) * a.dst_cb_bytes);
            apply_silu_cb<kMode>(a.conv.aux, plane, gcb, lo, hi);
        }
    }
};

template <int kInW, int kStride, int kTU>
struct TileBatchUnits {
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static int units(const Conv3x3Args & a) {
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        return a.batch * ((t_img + kTU - 1) / kTU);
    }
};

struct RowStem0Args {
    int in_y0 = 0;
    int out_y0 = 0;
    int out_h = 0;
    size_t dst_cb_bytes = 0;
    size_t stream_w_off = 0;
    size_t stream_b_off = 0;
    uint8_t pad_r = 124;
    uint8_t pad_g = 116;
    uint8_t pad_b = 104;
    const uint8_t * aux = nullptr;
};

using RowStem0Uses = schedule::Placed<RowStem0Args, Reads<SrcPort>, Writes<DstPort>>;

template <int kInW>
[[gnu::always_inline]] inline void pack_rgb_stem0_4quads_vtcm(const uint8_t * strip_vtcm, int in_y0, int kInH, int iy,
                                                              int qg, Vector<uint8_t> pad_tail,
                                                              Vector<uint8_t> pad_quad_v, Vector<uint8_t> zero,
                                                              Mask m36, Vector<uint8_t> out4[4]) {
    if (iy < 0 || iy >= kInH) {
        out4[0] = pad_quad_v;
        out4[1] = pad_quad_v;
        out4[2] = pad_quad_v;
        out4[3] = pad_quad_v;
        return;
    }
    const uint8_t * __restrict row = strip_vtcm + static_cast<size_t>(iy - in_y0) * kInW * 3;
    const Vector<uint8_t> v_all = (qg == 0) ? vector::slide_up(vector::load_unaligned(row), pad_tail, 3)
                                            : vector::load_unaligned(row + static_cast<size_t>(32 * qg - 1) * 3);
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

template <int kTilesPerUnit>
struct RowStem0Slot : i8::Buffer<kTilesPerUnit> {};

template <int kInH, int kInW, int kRowsPerUnit, int kTilesPerUnit>
struct RowStem0PackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kOutRq = kInW / 8;
    static constexpr int kQGroups = kOutRq / 4;
    static_assert(kOutRq % 4 == 0);
    static_assert(kRowsPerUnit * kOutRq == kTilesPerUnit * 16);
    static_assert(kRowsPerUnit == 4);

    template <int kParts>
    static void run(const RowStem0Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<RowStem0Slot<kTilesPerUnit>> slot) {
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const int loc_y = unit.index * 4 + part.index;
        Vector<uint8_t> * dst = slot.data + static_cast<size_t>(part.index) * kOutRq;
        if (loc_y >= a.out_h) {
            for (int q = 0; q < kOutRq; q++) dst[q] = zero;
            return;
        }
        alignas(128) static constexpr uint8_t kPadTail124[128] = {
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   0,   0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   0,   0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   0,   0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 124, 116, 104,
        };
        alignas(128) static constexpr uint8_t kPadQuad124[128] = {
            124, 124, 124, 124, 116, 116, 116, 116, 104, 104, 104, 104, 124, 124, 124, 124, 116, 116,
            116, 116, 104, 104, 104, 104, 124, 124, 124, 124, 116, 116, 116, 116, 104, 104, 104, 104,
        };
        Vector<uint8_t> pad_tail, pad_quad_v;
        if (a.pad_r == 124 && a.pad_g == 116 && a.pad_b == 104) {
            pad_tail = vector::load(kPadTail124);
            pad_quad_v = vector::load(kPadQuad124);
        } else {
            alignas(128) uint8_t pt_buf[128] = {};
            pt_buf[125] = a.pad_r;
            pt_buf[126] = a.pad_g;
            pt_buf[127] = a.pad_b;
            pad_tail = vector::load(pt_buf);
            alignas(128) uint8_t pq_buf[128] = {};
            for (int dx = 0; dx < 3; dx++) {
                for (int p = 0; p < 4; p++) {
                    pq_buf[(dx * 3 + 0) * 4 + p] = a.pad_r;
                    pq_buf[(dx * 3 + 1) * 4 + p] = a.pad_g;
                    pq_buf[(dx * 3 + 2) * 4 + p] = a.pad_b;
                }
            }
            pad_quad_v = vector::load(pq_buf);
        }

        const Mask m36 = Mask::first_bytes(36);
        const Mask m72 = Mask::first_bytes(72);
        const Mask m108 = Mask::first_bytes(108);
        const uint8_t * strip_vtcm = a.read<SrcPort>();
        const int oy = a.out_y0 + loc_y;

        for (int qg = 0; qg < kQGroups; qg++) {
            Vector<uint8_t> r0[4], r1[4], r2[4];
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy - 1, qg, pad_tail, pad_quad_v, zero, m36,
                                             r0);
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy, qg, pad_tail, pad_quad_v, zero, m36,
                                             r1);
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy + 1, qg, pad_tail, pad_quad_v, zero, m36,
                                             r2);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                const Vector<uint8_t> s1 = vector::slide_up(r1[j], zero, 36);
                const Vector<uint8_t> s2 = vector::slide_up(r2[j], zero, 72);
                const Vector<uint8_t> v01 = vector::select(m36, r0[j], s1);
                const Vector<uint8_t> v012 = vector::select(m72, v01, s2);
                dst[4 * qg + j] = vector::select(m108, v012, zero);
            }
        }
    }
};

template <int kInW, int kOutCb, int kRowsPerUnit, int kTilesPerUnit, class WStream>
struct RowStem0HmxStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kOutRq = kInW / 8;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<1>();

    static void run(const RowStem0Uses & a, schedule::Unit unit, schedule::In<RowStem0Slot<kTilesPerUnit>> slot,
                    schedule::Streamed<WStream> w) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int rem_rows = std::min(kRowsPerUnit, a.out_h - unit.index * kRowsPerUnit);
        const int nt = (rem_rows * kOutRq + 15) / 16;
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * kTilesPerUnit * kTileBytes;
        for (int cb = 0; cb < kOutCb; cb++) {
            cnn::multiply_strided_single_column_saturated<1>(
                reinterpret_cast<const uint8_t *>(slot.data), kTileBytes, w_base + static_cast<size_t>(cb) * kColB,
                b_base + static_cast<size_t>(cb) * kBiasBytes, dst + static_cast<size_t>(cb) * a.dst_cb_bytes, nt);
        }
    }
};

template <int kRowsPerUnit>
struct RowStem0Units {
    static int units(const RowStem0Args & a) { return (a.out_h + kRowsPerUnit - 1) / kRowsPerUnit; }
};

struct RowStemMidArgs {
    const uint8_t * pad_codes = nullptr;
    int out_h = 0;
    int in_y_offset = 0;
    int in_h_total = 0;
    size_t dst_cb_bytes = 0;
    size_t stream_w_off = 0;
    size_t stream_b_off = 0;
    const uint8_t * aux = nullptr;
};

using RowStemMidUses = schedule::Placed<RowStemMidArgs, Reads<SrcPort>, Writes<DstPort>>;

template <int kTilesPerUnit>
struct RowStemMidSlot : i8::Buffer<9 * kTilesPerUnit> {};

template <int kW, int kRowsPerUnit, int kTilesPerUnit>
struct RowStemMidPackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kRq = quads_per_row(kW);
    static constexpr size_t kTapVecs = static_cast<size_t>(kTilesPerUnit) * kVecsPerTile;
    static_assert((kW & 3) == 0);
    static_assert(kRowsPerUnit * kRq == kTilesPerUnit * 16);

    template <int kParts>
    static void run(const RowStemMidUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<RowStemMidSlot<kTilesPerUnit>> slot) {
        const Vector<uint8_t> pad = vector::load_unaligned(a.pad_codes);
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Vector<uint8_t> pat = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
        const Mask m0 = cnn::byte0_mask();
        const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>());
        Vector<uint8_t> * dst = slot.data;

        if constexpr (kRowsPerUnit == 1) {
            if (part.index >= 3) return;
            const int dy = part.index;
            const int iy = unit.index + a.in_y_offset + dy - 1;
            Vector<uint8_t> * ol = dst + static_cast<size_t>(3 * dy + 0) * kTapVecs;
            Vector<uint8_t> * oc = dst + static_cast<size_t>(3 * dy + 1) * kTapVecs;
            Vector<uint8_t> * or_ = dst + static_cast<size_t>(3 * dy + 2) * kTapVecs;
            if (iy < 0 || iy >= a.in_h_total) {
                for (int i = 0; i < kRq; i++) {
                    ol[i] = pad;
                    oc[i] = pad;
                    or_[i] = pad;
                }
            } else {
                cnn::shift_row_run_exact<kRq>(src + static_cast<size_t>(iy) * kRq, 0, kRq, pad, pat, zero, m0, ol, oc,
                                              or_);
            }
        } else {
            static_assert(kRowsPerUnit == 4);
            const int loc_y = unit.index * 4 + part.index;
            const size_t row_off = static_cast<size_t>(part.index) * kRq;
            for (int dy = 0; dy < 3; dy++) {
                Vector<uint8_t> * ol = dst + static_cast<size_t>(3 * dy + 0) * kTapVecs + row_off;
                Vector<uint8_t> * oc = dst + static_cast<size_t>(3 * dy + 1) * kTapVecs + row_off;
                Vector<uint8_t> * or_ = dst + static_cast<size_t>(3 * dy + 2) * kTapVecs + row_off;
                const int iy = loc_y + a.in_y_offset + dy - 1;
                if (loc_y >= a.out_h || iy < 0 || iy >= a.in_h_total) {
                    for (int i = 0; i < kRq; i++) {
                        ol[i] = pad;
                        oc[i] = pad;
                        or_[i] = pad;
                    }
                } else {
                    cnn::shift_row_run_exact<kRq>(src + static_cast<size_t>(iy) * kRq, 0, kRq, pad, pat, zero, m0, ol,
                                                  oc, or_);
                }
            }
        }
    }
};

template <int kW, int kOutCb, int kRowsPerUnit, int kTilesPerUnit, class WStream>
struct RowStemMidHmxStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kRq = quads_per_row(kW);
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<9>();

    static void run(const RowStemMidUses & a, schedule::Unit unit, schedule::In<RowStemMidSlot<kTilesPerUnit>> slot,
                    schedule::Streamed<WStream> w) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int rem_rows = std::min(kRowsPerUnit, a.out_h - unit.index * kRowsPerUnit);
        const int nt = (rem_rows * kRq + 15) / 16;
        const uint8_t * wb = w.data + a.stream_w_off;
        const uint8_t * bb = w.data + a.stream_b_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * kTilesPerUnit * kTileBytes;
        if constexpr (kOutCb == 1) {
            cnn::multiply_strided_single_column_saturated<9>(reinterpret_cast<const uint8_t *>(slot.data),
                                                             static_cast<size_t>(kTilesPerUnit) * kTileBytes, wb, bb,
                                                             dst, nt);
        } else {
            static_assert(kOutCb == 2);
            cnn::multiply_strided_column_pair_saturated<9>(
                reinterpret_cast<const uint8_t *>(slot.data), static_cast<size_t>(kTilesPerUnit) * kTileBytes, wb,
                wb + kColB, bb, bb + kBiasBytes, dst, dst + a.dst_cb_bytes, nt);
        }
    }
};

template <int kRowsPerUnit>
struct RowStemMidUnits {
    static int units(const RowStemMidArgs & a) { return (a.out_h + kRowsPerUnit - 1) / kRowsPerUnit; }
};

}
