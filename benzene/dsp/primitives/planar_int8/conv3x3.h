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
    size_t src_tile_off = 0;
};

template <bool kUpdate = false>
using Conv3x3Placed = UnaryUses<Conv3x3Args, kUpdate>;
using Conv3x3Uses = Conv3x3Placed<false>;
using Conv3x3UpdUses = Conv3x3Placed<true>;

template <int kInCb, int kTU = kConv3x3TU<kInCb>>
struct Packed3x3Slot : i8::Buffer<9 * kInCb * kTU> {};

template <int kInCb, int kTU = kConv3x3TU<kInCb>>
struct Packed2x2Slot : i8::Buffer<4 * kInCb * kTU> {};

template <class Uses, int kInW, int kStride, int kInCb, int kTU = kConv3x3TU<kInCb>, PadMode kPad = PadMode::kQuad128,
          int kDil = 1, int kGroups = 1>
struct Pack3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(kStride == 1 || (kStride == 2 && kDil == 1));
    static_assert(kDil >= 1);
    static_assert(kGroups >= 1 && kInCb % kGroups == 0);
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kGroupInCb = kInCb / kGroups;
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
        const uint8_t * src_b = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes +
                                static_cast<size_t>(bi) * a.src_img_bytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);

        int prev_ic = -1;
        Vector<uint8_t> pad = zero;
        const Vector<uint8_t> * s_ic = nullptr;

        for (int p = p0; p < p1; p++) {
            const int ic = scalar::fast_div<3>(p);
            const int dy = p - ic * 3;
            if (ic != prev_ic) {
                pad = load_pad_vector<kPad>(a.conv.pad_codes, ic);
                s_ic = vector::vectors(src_b + static_cast<size_t>(ic) * a.src_cb_bytes);
                prev_ic = ic;
            }
            const int grp = (kGroups == 1) ? 0 : (ic / kGroupInCb);
            const int lic = (kGroups == 1) ? ic : (ic - grp * kGroupInCb);
            const size_t grp_off = static_cast<size_t>(grp * 9 * kGroupInCb);
            Vector<uint8_t> * out_l =
                vector::vectors(dst + (grp_off + static_cast<size_t>((dy * 3 + 0) * kGroupInCb + lic)) * kSliceBytes);
            Vector<uint8_t> * out_c =
                vector::vectors(dst + (grp_off + static_cast<size_t>((dy * 3 + 1) * kGroupInCb + lic)) * kSliceBytes);
            Vector<uint8_t> * out_r =
                vector::vectors(dst + (grp_off + static_cast<size_t>((dy * 3 + 2) * kGroupInCb + lic)) * kSliceBytes);

            for (int r = 0; r < n_runs; r++) {
                const int oy = run_y[r];
                const int oxq = run_xq[r];
                const int off = run_off[r];
                const int run_q = run_len[r];
                const int iy = oy * kStride + (dy - 1) * kDil + a.in_y_offset;
                if (iy < 0 || iy >= a.in_h_total) {
                    for (int i = 0; i < run_q; i++) {
                        out_l[off + i] = pad;
                        out_c[off + i] = pad;
                        out_r[off + i] = pad;
                    }
                } else if constexpr (kStride == 1 && kDil == 1) {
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
                } else if constexpr (kStride == 1) {
                    constexpr int kQd = kDil / 4;
                    constexpr int kRm = kDil & 3;
                    const Vector<uint8_t> * srow = s_ic + static_cast<size_t>(iy) * kInRq;
                    for (int i = 0; i < run_q; i++) {
                        const int qx = oxq + i;
                        out_c[off + i] = cnn::load_quad_clamped<kInW>(srow, qx, pad);
                        if constexpr (kRm == 0) {
                            out_l[off + i] = cnn::load_quad_clamped<kInW>(srow, qx - kQd, pad);
                            out_r[off + i] = cnn::load_quad_clamped<kInW>(srow, qx + kQd, pad);
                        } else {
                            const Vector<uint8_t> ll = cnn::load_quad_clamped<kInW>(srow, qx - kQd - 1, pad);
                            const Vector<uint8_t> lh = cnn::load_quad_clamped<kInW>(srow, qx - kQd, pad);
                            const Vector<uint8_t> rl = cnn::load_quad_clamped<kInW>(srow, qx + kQd, pad);
                            const Vector<uint8_t> rh = cnn::load_quad_clamped<kInW>(srow, qx + kQd + 1, pad);
                            out_l[off + i] = shift_merge_bytes(ll, (4 - kRm) * 8, lh, kRm * 8);
                            out_r[off + i] = shift_merge_bytes(rl, kRm * 8, rh, (4 - kRm) * 8);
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

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          int kGroups = 1>
struct Hmx3x3Base {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static_assert(kGroups >= 1 && kInCb % kGroups == 0 && kOutCb % kGroups == 0);
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kGroupInCb = kInCb / kGroups;
    static constexpr int kGroupOutCb = kOutCb / kGroups;
    static constexpr int kKT = 9 * kGroupInCb;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
    static constexpr size_t kTotalW = static_cast<size_t>(kOutCb) * kColB;
    static constexpr int kPairsPerGroup = (kGroupOutCb + 1) / 2;
    static constexpr int kPairs = kGroups * kPairsPerGroup;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileBytes;

    static constexpr void pair_bounds(int pair_idx, int & g, int & cb0, int & cols) {
        g = pair_idx / kPairsPerGroup;
        const int local_cb = 2 * (pair_idx - g * kPairsPerGroup);
        cb0 = g * kGroupOutCb + local_cb;
        cols = (local_cb + 1 < kGroupOutCb) ? 2 : 1;
    }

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
            int g = 0, cb0 = 0, cols = 0;
            pair_bounds(idx - 1, g, cb0, cols);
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
            int g = 0, cb0 = 0, cols = 0;
            pair_bounds(p, g, cb0, cols);
            const uint8_t * g_slot = slot_u8 + static_cast<size_t>(g * kKT) * kSliceBytes;
            if (cols == 2) {
                cnn::multiply_strided_column_pair_saturated<kKT>(
                    g_slot, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    w_base + static_cast<size_t>(cb0 + 1) * kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes,
                    dst + static_cast<size_t>(kCbStart + cb0 + 1) * a.dst_cb_bytes, nt);
            } else {
                cnn::multiply_strided_single_column_saturated<kKT>(
                    g_slot, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes, nt);
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          int kGroups = 1>
struct Hmx3x3PlainStage : Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU, kGroups> {
    using Base = Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU, kGroups>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          int kGroups = 1>
struct Hmx3x3Stage : Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU, kGroups> {
    using Base = Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU, kGroups>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0,
          int kTU = kConv3x3TU<kInCb>, int kGroups = 1>
struct StreamedHmx3x3Base {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static_assert(kGroups >= 1 && kInCb % kGroups == 0 && kOutCb % kGroups == 0);
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kGroupInCb = kInCb / kGroups;
    static constexpr int kGroupOutCb = kOutCb / kGroups;
    static constexpr int kKT = 9 * kGroupInCb;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
    static constexpr int kPairsPerGroup = (kGroupOutCb + 1) / 2;
    static constexpr int kPairs = kGroups * kPairsPerGroup;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileBytes;

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                                            schedule::Streamed<WStream> w) {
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
            const int g = p / kPairsPerGroup;
            const int local_cb = 2 * (p - g * kPairsPerGroup);
            const int cb0 = g * kGroupOutCb + local_cb;
            const int cols = (local_cb + 1 < kGroupOutCb) ? 2 : 1;
            const uint8_t * g_slot = slot_u8 + static_cast<size_t>(g * kKT) * kSliceBytes;
            if (cols == 2) {
                cnn::multiply_strided_column_pair_saturated<kKT>(
                    g_slot, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    w_base + static_cast<size_t>(cb0 + 1) * kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes,
                    dst + static_cast<size_t>(kCbStart + cb0 + 1) * a.dst_cb_bytes, nt);
            } else {
                cnn::multiply_strided_single_column_saturated<kKT>(
                    g_slot, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes, nt);
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0,
          int kTU = kConv3x3TU<kInCb>, int kGroups = 1>
struct StreamedHmx3x3PlainStage
    : StreamedHmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, WStream, kCbStart, kTU, kGroups> {
    using Base = StreamedHmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, WStream, kCbStart, kTU, kGroups>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Streamed<WStream> w) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0,
          int kTU = kConv3x3TU<kInCb>, int kGroups = 1>
struct StreamedHmx3x3Stage : StreamedHmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, WStream, kCbStart, kTU, kGroups> {
    using Base = StreamedHmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, WStream, kCbStart, kTU, kGroups>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kInW, int kStride, int kOutCb, int kCbStart, int kTU, ActMode kAct>
struct Act3x3Stage {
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
            apply_act_cb<kAct>(a.conv.aux, plane, gcb, lo, hi);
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

template <class Uses, int kInW, int kInCb, int kTU = kConv3x3TU<kInCb>>
struct Pack2x2S2Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert((kInW & 1) == 0);
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutW = kInW / 2;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kTotalPairs = 2 * kInCb;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileBytes;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Packed2x2Slot<kInCb, kTU>> slot) {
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
        const uint8_t * src_b = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes +
                                static_cast<size_t>(bi) * a.src_img_bytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);

        for (int p = p0; p < p1; p++) {
            const int ic = p >> 1;
            const int dy = p & 1;
            const Vector<uint8_t> * s_ic = vector::vectors(src_b + static_cast<size_t>(ic) * a.src_cb_bytes);
            Vector<uint8_t> * out0 =
                vector::vectors(dst + static_cast<size_t>((dy * 2 + 0) * kInCb + ic) * kSliceBytes);
            Vector<uint8_t> * out1 =
                vector::vectors(dst + static_cast<size_t>((dy * 2 + 1) * kInCb + ic) * kSliceBytes);

            for (int r = 0; r < n_runs; r++) {
                const int iy = 2 * run_y[r] + dy + a.in_y_offset;
                const int oxq = run_xq[r];
                const int off = run_off[r];
                const int run_q = run_len[r];
                const Vector<uint8_t> * srow = s_ic + static_cast<size_t>(iy) * kInRq;
                for (int i = 0; i < run_q; i++) {
                    const Vector<uint8_t> q0 = cnn::load_quad_clamped<kInW>(srow, 2 * (oxq + i), zero);
                    const Vector<uint8_t> q1 = cnn::load_quad_clamped<kInW>(srow, 2 * (oxq + i) + 1, zero);
                    const Vector<uint8_t> ev_p =
                        vector::pack_low_halves(vector::reinterpret<uint16_t>(q1), vector::reinterpret<uint16_t>(q0));
                    const Vector<uint8_t> od_p =
                        vector::pack_high_halves(vector::reinterpret<uint16_t>(q1), vector::reinterpret<uint16_t>(q0));
                    out0[off + i] =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                    out1[off + i] =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                }
            }
            for (int i = valid_q; i < pad_end_q; i++) {
                out0[i] = zero;
                out1[i] = zero;
            }
        }
    }
};

template <class Uses, int kInW, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx2x2S2Base {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kOutW = kInW / 2;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kKT = 4 * kInCb;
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
                                            schedule::In<Packed2x2Slot<kInCb, kTU>> slot,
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

template <class Uses, int kInW, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx2x2S2PlainStage : Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU> {
    using Base = Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed2x2Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx2x2S2ActStage : Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU> {
    using Base = Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed2x2Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, weights);
    }
};

template <int kInCb>
constexpr int kPack2x2Parts = (2 * kInCb >= kWorkers) ? kWorkers : (2 * kInCb);

[[gnu::always_inline]] inline void transpose_rgb_3x3_s2_4quads(Vector<uint8_t> v_all, Vector<uint8_t> zero, Mask m36,
                                                               Vector<uint8_t> out4[4]) {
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
    transpose_rgb_3x3_s2_4quads(v_all, zero, m36, out4);
}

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
    transpose_rgb_3x3_s2_4quads(v_all, zero, m36, out4);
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

struct RgbStemArgs {
    ConvRef conv{};
    int batch = 1;
    int in_y0 = 0;
    int out_y0 = 0;
    int out_h = 0;
    size_t src_img_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_img_bytes = 0;
    size_t dst_tile_off = 0;
    uint8_t pad_r = 0;
    uint8_t pad_g = 0;
    uint8_t pad_b = 0;
};

template <bool kUpdate = false>
using RgbStemPlaced = UnaryUses<RgbStemArgs, kUpdate>;
using RgbStemUses = RgbStemPlaced<false>;

[[gnu::always_inline]] inline Vector<uint8_t> transpose_rgb_4x4_row(Vector<uint8_t> v) {
    const Vector<uint8_t> v1 = vector::rotate_right_bytes(v, 12);
    const Vector<uint8_t> v2 = vector::rotate_right_bytes(v, 24);
    const Vector<uint8_t> v3 = vector::rotate_right_bytes(v, 36);
    const VectorPair<uint8_t> p01 = vector::interleave(v1, v);
    const VectorPair<uint8_t> p23 = vector::interleave(v3, v2);
    return vector::interleave_chunks<2>(p23.low(), p01.low()).low();
}

[[gnu::always_inline]] inline Vector<uint8_t> transpose_rgb_7x7_row(Vector<uint8_t> v) {
    const Vector<uint8_t> v1 = vector::rotate_right_bytes(v, 6);
    const Vector<uint8_t> v2 = vector::rotate_right_bytes(v, 12);
    const Vector<uint8_t> v3 = vector::rotate_right_bytes(v, 18);
    const VectorPair<uint8_t> p01 = vector::interleave(v1, v);
    const VectorPair<uint8_t> p23 = vector::interleave(v3, v2);
    return vector::interleave_chunks<2>(p23.low(), p01.low()).low();
}

[[gnu::noinline]] inline void pack_stem4x4_border_quad(const uint8_t * base_row, size_t x_byte, size_t row_bytes,
                                                       Vector<uint8_t> & out0, Vector<uint8_t> & out1) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    auto load_row = [&](int dy) {
        alignas(128) uint8_t tmp[128] = {};
        const uint8_t * row = base_row + static_cast<size_t>(dy) * row_bytes;
        const size_t avail = (x_byte < row_bytes) ? std::min<size_t>(48, row_bytes - x_byte) : 0;
        for (size_t b = 0; b < avail; b++) tmp[b] = row[x_byte + b];
        return transpose_rgb_4x4_row(vector::load(tmp));
    };
    Vector<uint8_t> acc0 = load_row(0);
    acc0 = vector::select(Mask::first_bytes(48), acc0, vector::slide_up(load_row(1), zero, 48));
    const Vector<uint8_t> r2 = load_row(2);
    out0 = vector::select(Mask::first_bytes(96), acc0, vector::slide_up(r2, zero, 96));
    const Vector<uint8_t> r2_hi = vector::rotate_right_bytes(r2, 32);
    out1 = vector::select(Mask::first_bytes(64),
                          vector::select(Mask::first_bytes(16), r2_hi, vector::slide_up(load_row(3), zero, 16)), zero);
}

[[gnu::noinline]] inline void pack_stem7x7_border_quad(const uint8_t * img, int in_y0, int in_h, int in_w, int iy0,
                                                       int ix0, uint8_t pad_r, uint8_t pad_g, uint8_t pad_b,
                                                       Vector<uint8_t> & out0, Vector<uint8_t> & out1,
                                                       Vector<uint8_t> & out2, Vector<uint8_t> & out3,
                                                       Vector<uint8_t> & out4) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const size_t row_bytes = static_cast<size_t>(in_w) * 3;
    auto load_row = [&](int dy) {
        alignas(128) uint8_t tmp[128] = {};
        const int iy = iy0 + dy;
        const bool valid_y = (iy >= 0 && iy < in_h);
        const uint8_t * row = valid_y ? (img + static_cast<size_t>(iy - in_y0) * row_bytes) : nullptr;
        for (int t = 0; t < 13; t++) {
            const int ix = ix0 + t;
            if (valid_y && ix >= 0 && ix < in_w) {
                tmp[3 * t + 0] = row[3 * ix + 0];
                tmp[3 * t + 1] = row[3 * ix + 1];
                tmp[3 * t + 2] = row[3 * ix + 2];
            } else {
                tmp[3 * t + 0] = pad_r;
                tmp[3 * t + 1] = pad_g;
                tmp[3 * t + 2] = pad_b;
            }
        }
        return transpose_rgb_7x7_row(vector::load(tmp));
    };
    const Vector<uint8_t> r0 = load_row(0);
    const Vector<uint8_t> r1 = load_row(1);
    out0 = vector::select(Mask::first_bytes(84), r0, vector::slide_up(r1, zero, 84));
    Vector<uint8_t> carry = vector::rotate_right_bytes(r1, 44);
    carry = vector::select(Mask::first_bytes(40), carry, vector::slide_up(load_row(2), zero, 40));
    const Vector<uint8_t> r3 = load_row(3);
    out1 = vector::select(Mask::first_bytes(124), carry, vector::slide_up(r3, zero, 124));
    carry = vector::rotate_right_bytes(r3, 4);
    const Vector<uint8_t> r4 = load_row(4);
    out2 = vector::select(Mask::first_bytes(80), carry, vector::slide_up(r4, zero, 80));
    carry = vector::rotate_right_bytes(r4, 48);
    carry = vector::select(Mask::first_bytes(36), carry, vector::slide_up(load_row(5), zero, 36));
    const Vector<uint8_t> r6 = load_row(6);
    out3 = vector::select(Mask::first_bytes(120), carry, vector::slide_up(r6, zero, 120));
    out4 = vector::select(Mask::first_bytes(76), vector::rotate_right_bytes(r6, 8), zero);
}

template <int kTU>
struct Stem4x4Slot : i8::Buffer<2 * kTU> {};

template <class Uses, int kInW, int kTU = 4>
struct PackStem4x4S4Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(kInW % 4 == 0);
    static constexpr int kOutW = kInW / 4;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr size_t kRowBytes = static_cast<size_t>(kInW) * 3;
    static constexpr size_t kSliceVecs = static_cast<size_t>(kTU) * kVecsPerTile;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Stem4x4Slot<kTU>> slot) {
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        const int u_img = (t_img + kTU - 1) / kTU;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int ti0 = (unit.index - bi * u_img) * kTU;
        const int nt = std::min(kTU, t_img - ti0);
        const int total_q = nt * 16;
        const int q0 = total_q * part.index / kParts;
        const int q1 = total_q * (part.index + 1) / kParts;
        if (q0 >= q1) return;

        const int g_q0 = ti0 * 16;
        const int valid_total = a.out_h * kOutRq;
        const uint8_t * img = a.template read<SrcPort>() + static_cast<size_t>(bi) * a.src_img_bytes;
        Vector<uint8_t> * kt0 = slot.data;
        Vector<uint8_t> * kt1 = slot.data + kSliceVecs;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Mask m16 = Mask::first_bytes(16);
        const Mask m48 = Mask::first_bytes(48);
        const Mask m64 = Mask::first_bytes(64);
        const Mask m96 = Mask::first_bytes(96);

        for (int iq = q0; iq < q1; iq++) {
            const int gq = g_q0 + iq;
            if (gq >= valid_total) {
                kt0[iq] = zero;
                kt1[iq] = zero;
                continue;
            }
            const int oy = scalar::fast_div<kOutRq>(gq);
            const int oq = gq - oy * kOutRq;
            const size_t x_byte = static_cast<size_t>(oq) * 48;
            const uint8_t * base_row = img + static_cast<size_t>(4 * (a.out_y0 + oy) - a.in_y0) * kRowBytes;
            if (x_byte + 128 <= kRowBytes) {
                Vector<uint8_t> acc0 = transpose_rgb_4x4_row(vector::load_unaligned(base_row + x_byte));
                const Vector<uint8_t> r1 = transpose_rgb_4x4_row(vector::load_unaligned(base_row + kRowBytes + x_byte));
                acc0 = vector::select(m48, acc0, vector::slide_up(r1, zero, 48));
                const Vector<uint8_t> r2 =
                    transpose_rgb_4x4_row(vector::load_unaligned(base_row + 2 * kRowBytes + x_byte));
                kt0[iq] = vector::select(m96, acc0, vector::slide_up(r2, zero, 96));
                const Vector<uint8_t> r2_hi = vector::rotate_right_bytes(r2, 32);
                const Vector<uint8_t> r3 =
                    transpose_rgb_4x4_row(vector::load_unaligned(base_row + 3 * kRowBytes + x_byte));
                kt1[iq] = vector::select(m64, vector::select(m16, r2_hi, vector::slide_up(r3, zero, 16)), zero);
            } else {
                pack_stem4x4_border_quad(base_row, x_byte, kRowBytes, kt0[iq], kt1[iq]);
            }
        }
    }
};

template <int kTU>
struct Stem7x7Slot : i8::Buffer<5 * kTU> {};

template <class Uses, int kInH, int kInW, int kTU = 2>
struct PackStem7x7S2Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(kInW % 2 == 0);
    static constexpr int kOutW = kInW / 2;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr size_t kRowBytes = static_cast<size_t>(kInW) * 3;
    static constexpr size_t kSliceVecs = static_cast<size_t>(kTU) * kVecsPerTile;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Stem7x7Slot<kTU>> slot) {
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        const int u_img = (t_img + kTU - 1) / kTU;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int ti0 = (unit.index - bi * u_img) * kTU;
        const int nt = std::min(kTU, t_img - ti0);
        const int total_q = nt * 16;
        const int q0 = total_q * part.index / kParts;
        const int q1 = total_q * (part.index + 1) / kParts;
        if (q0 >= q1) return;

        const int g_q0 = ti0 * 16;
        const int valid_total = a.out_h * kOutRq;
        const uint8_t * img = a.template read<SrcPort>() + static_cast<size_t>(bi) * a.src_img_bytes;
        Vector<uint8_t> * kt0 = slot.data + 0 * kSliceVecs;
        Vector<uint8_t> * kt1 = slot.data + 1 * kSliceVecs;
        Vector<uint8_t> * kt2 = slot.data + 2 * kSliceVecs;
        Vector<uint8_t> * kt3 = slot.data + 3 * kSliceVecs;
        Vector<uint8_t> * kt4 = slot.data + 4 * kSliceVecs;

        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Mask m36 = Mask::first_bytes(36);
        const Mask m40 = Mask::first_bytes(40);
        const Mask m76 = Mask::first_bytes(76);
        const Mask m80 = Mask::first_bytes(80);
        const Mask m84 = Mask::first_bytes(84);
        const Mask m120 = Mask::first_bytes(120);
        const Mask m124 = Mask::first_bytes(124);

        for (int iq = q0; iq < q1; iq++) {
            const int gq = g_q0 + iq;
            if (gq >= valid_total) {
                kt0[iq] = zero;
                kt1[iq] = zero;
                kt2[iq] = zero;
                kt3[iq] = zero;
                kt4[iq] = zero;
                continue;
            }
            const int oy = scalar::fast_div<kOutRq>(gq);
            const int oq = gq - oy * kOutRq;
            const int iy0 = 2 * (a.out_y0 + oy) - 3;
            const int ix0 = 8 * oq - 3;
            if (iy0 >= 0 && iy0 + 6 < kInH && ix0 >= 0 && static_cast<size_t>(ix0) * 3 + 128 <= kRowBytes) {
                const uint8_t * base =
                    img + static_cast<size_t>(iy0 - a.in_y0) * kRowBytes + static_cast<size_t>(ix0) * 3;
                const Vector<uint8_t> r0 = transpose_rgb_7x7_row(vector::load_unaligned(base + 0 * kRowBytes));
                const Vector<uint8_t> r1 = transpose_rgb_7x7_row(vector::load_unaligned(base + 1 * kRowBytes));
                kt0[iq] = vector::select(m84, r0, vector::slide_up(r1, zero, 84));
                Vector<uint8_t> carry = vector::rotate_right_bytes(r1, 44);

                const Vector<uint8_t> r2 = transpose_rgb_7x7_row(vector::load_unaligned(base + 2 * kRowBytes));
                carry = vector::select(m40, carry, vector::slide_up(r2, zero, 40));

                const Vector<uint8_t> r3 = transpose_rgb_7x7_row(vector::load_unaligned(base + 3 * kRowBytes));
                kt1[iq] = vector::select(m124, carry, vector::slide_up(r3, zero, 124));
                carry = vector::rotate_right_bytes(r3, 4);

                const Vector<uint8_t> r4 = transpose_rgb_7x7_row(vector::load_unaligned(base + 4 * kRowBytes));
                kt2[iq] = vector::select(m80, carry, vector::slide_up(r4, zero, 80));
                carry = vector::rotate_right_bytes(r4, 48);

                const Vector<uint8_t> r5 = transpose_rgb_7x7_row(vector::load_unaligned(base + 5 * kRowBytes));
                carry = vector::select(m36, carry, vector::slide_up(r5, zero, 36));

                const Vector<uint8_t> r6 = transpose_rgb_7x7_row(vector::load_unaligned(base + 6 * kRowBytes));
                kt3[iq] = vector::select(m120, carry, vector::slide_up(r6, zero, 120));
                kt4[iq] = vector::select(m76, vector::rotate_right_bytes(r6, 8), zero);
            } else {
                pack_stem7x7_border_quad(img, a.in_y0, kInH, kInW, iy0, ix0, a.pad_r, a.pad_g, a.pad_b, kt0[iq],
                                         kt1[iq], kt2[iq], kt3[iq], kt4[iq]);
            }
        }
    }
};

template <class Uses, int kOutW, int kKT, int kOutCb, int kTU, template <int> class SlotT>
struct RgbStemHmxBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kOutRq = quads_per_row(kOutW);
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
                return schedule::contiguous_transfer(kTotalW, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kOutCb * kBiasBytes));
            }
            const int cb0 = 2 * (idx - 1);
            const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
            return schedule::contiguous_transfer(static_cast<size_t>(cb0) * kColB,
                                                 a.conv.weights + static_cast<size_t>(cb0) * kColB,
                                                 static_cast<uint32_t>(cols * kColB));
        }
    };

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit, schedule::In<SlotT<kTU>> slot,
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
        uint8_t * dst = a.template write<DstPort>() + static_cast<size_t>(bi) * a.dst_img_bytes +
                        (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileBytes;
        for (int p = 0; p < kPairs; p++) {
            if (unit.index == 0) weights.wait(p + 1);
            const int cb0 = 2 * p;
            if (cb0 + 1 < kOutCb) {
                cnn::multiply_strided_column_pair_saturated<kKT>(
                    slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                    w_base + static_cast<size_t>(cb0 + 1) * kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                    dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, nt);
            } else {
                cnn::multiply_strided_single_column_saturated<kKT>(slot_u8, kSliceBytes,
                                                                   w_base + static_cast<size_t>(cb0) * kColB,
                                                                   b_base + static_cast<size_t>(cb0) * kBiasBytes,
                                                                   dst + static_cast<size_t>(cb0) * a.dst_cb_bytes, nt);
            }
        }
    }
};

template <class Uses, int kOutW, int kKT, int kOutCb, int kTU, template <int> class SlotT>
struct RgbStemHmxPlainStage : RgbStemHmxBase<Uses, kOutW, kKT, kOutCb, kTU, SlotT> {
    using Base = RgbStemHmxBase<Uses, kOutW, kKT, kOutCb, kTU, SlotT>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<SlotT<kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kOutW, int kKT, int kOutCb, int kTU, template <int> class SlotT>
struct RgbStemHmxActStage : RgbStemHmxBase<Uses, kOutW, kKT, kOutCb, kTU, SlotT> {
    using Base = RgbStemHmxBase<Uses, kOutW, kKT, kOutCb, kTU, SlotT>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<SlotT<kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kOutW, int kOutCb, int kTU, ActMode kAct>
struct RgbStemActStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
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
        uint8_t * dst_base = a.template write<DstPort>() + static_cast<size_t>(bi) * a.dst_img_bytes +
                             (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileBytes;
        for (int c = 0; c < kOutCb; c++) {
            const int lo = std::max(w0, c * vecs_per_cb) - c * vecs_per_cb;
            const int hi = std::min(w1, (c + 1) * vecs_per_cb) - c * vecs_per_cb;
            if (lo >= hi) continue;
            apply_act_cb<kAct>(a.conv.aux, vector::vectors(dst_base + static_cast<size_t>(c) * a.dst_cb_bytes), c, lo,
                               hi);
        }
    }
};

template <int kOutW, int kTU>
struct RgbStemUnits {
    static constexpr int kOutRq = quads_per_row(kOutW);
    static int units(const RgbStemArgs & a) {
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        return a.batch * ((t_img + kTU - 1) / kTU);
    }
};

}
