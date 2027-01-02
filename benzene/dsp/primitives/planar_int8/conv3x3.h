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
                    if constexpr ((kInW & 7) == 0) {
                        Vector<uint8_t> prev_q1 = (oxq > 0) ? srow[2 * oxq - 1] : pad;
                        const Vector<uint8_t> * sp = srow + 2 * oxq;
                        for (int i = 0; i < run_q; i++) {
                            const Vector<uint8_t> q0 = sp[2 * i];
                            const Vector<uint8_t> q1 = sp[2 * i + 1];
                            const Vector<uint8_t> ev_p = vector::pack_low_halves(vector::reinterpret<uint16_t>(q1),
                                                                                 vector::reinterpret<uint16_t>(q0));
                            const Vector<uint8_t> od_p = vector::pack_high_halves(vector::reinterpret<uint16_t>(q1),
                                                                                  vector::reinterpret<uint16_t>(q0));
                            const Vector<uint8_t> center = vector::reinterpret<uint8_t>(
                                vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                            const Vector<uint8_t> right = vector::reinterpret<uint8_t>(
                                vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                            const Vector<uint8_t> left =
                                vector::select(mask0, vector::slide_down_immediate<3>(prev_q1, prev_q1),
                                               vector::slide_up_immediate<1>(right, right));
                            prev_q1 = q1;
                            out_l[off + i] = left;
                            out_c[off + i] = center;
                            out_r[off + i] = right;
                        }
                    } else {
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
                            const Vector<uint8_t> left =
                                vector::select(mask0, vector::slide_down_immediate<3>(prev_q1, prev_q1),
                                               vector::slide_up_immediate<1>(right, right));
                            prev_q1 = q1;
                            out_l[off + i] = left;
                            out_c[off + i] = center;
                            out_r[off + i] = right;
                        }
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

template <class Uses, int kInW, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          runtime::DmaBypass kBypass = runtime::DmaBypass::kBoth>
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
                                       kBypass> {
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
            const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
            if (cols == 2) {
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

template <class Uses, int kInW, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          runtime::DmaBypass kBypass = runtime::DmaBypass::kBoth>
struct Hmx2x2S2PlainStage : Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU, kBypass> {
    using Base = Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU, kBypass>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed2x2Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          runtime::DmaBypass kBypass = runtime::DmaBypass::kBoth>
struct Hmx2x2S2ActStage : Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU, kBypass> {
    using Base = Hmx2x2S2Base<Uses, kInW, kInCb, kOutCb, kCbStart, kTU, kBypass>;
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
                                                              Vector<uint8_t> pad_head, Vector<uint8_t> pad_quad_v,
                                                              Vector<uint8_t> zero, Mask m36, Vector<uint8_t> out4[4]) {
    if (iy < 0 || iy >= kInH) {
        out4[0] = pad_quad_v;
        out4[1] = pad_quad_v;
        out4[2] = pad_quad_v;
        out4[3] = pad_quad_v;
        return;
    }
    constexpr size_t kRowB = static_cast<size_t>(kInW) * 3;
    const uint8_t * __restrict row = strip_vtcm + static_cast<size_t>(iy - in_y0) * kRowB;
    Vector<uint8_t> v_all;
    if (qg == 0) {
        v_all = vector::slide_up(vector::load_unaligned(row), pad_tail, 3);
    } else if (qg < kInW / 32 - 1) {
        v_all = vector::load_unaligned(row + static_cast<size_t>(32 * qg - 1) * 3);
    } else {
        v_all = vector::slide_down(pad_head, vector::load_unaligned(row + kRowB - 128), 29);
    }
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
        alignas(128) static constexpr uint8_t kPadHead124[128] = {
            124,
            116,
            104,
        };
        alignas(128) static constexpr uint8_t kPadQuad124[128] = {
            124, 124, 124, 124, 116, 116, 116, 116, 104, 104, 104, 104, 124, 124, 124, 124, 116, 116,
            116, 116, 104, 104, 104, 104, 124, 124, 124, 124, 116, 116, 116, 116, 104, 104, 104, 104,
        };
        Vector<uint8_t> pad_tail, pad_head, pad_quad_v;
        if (a.pad_r == 124 && a.pad_g == 116 && a.pad_b == 104) {
            pad_tail = vector::load(kPadTail124);
            pad_head = vector::load(kPadHead124);
            pad_quad_v = vector::load(kPadQuad124);
        } else if (a.pad_r == 0 && a.pad_g == 0 && a.pad_b == 0) {
            pad_tail = zero;
            pad_head = zero;
            pad_quad_v = zero;
        } else {
            alignas(128) uint8_t pt_buf[128] = {};
            pt_buf[125] = a.pad_r;
            pt_buf[126] = a.pad_g;
            pt_buf[127] = a.pad_b;
            pad_tail = vector::load(pt_buf);
            alignas(128) uint8_t ph_buf[128] = {};
            ph_buf[0] = a.pad_r;
            ph_buf[1] = a.pad_g;
            ph_buf[2] = a.pad_b;
            pad_head = vector::load(ph_buf);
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
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy - 1, qg, pad_tail, pad_head, pad_quad_v,
                                             zero, m36, r0);
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy, qg, pad_tail, pad_head, pad_quad_v,
                                             zero, m36, r1);
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy + 1, qg, pad_tail, pad_head, pad_quad_v,
                                             zero, m36, r2);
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
    size_t stream_w_off = 0;
    size_t stream_b_off = 0;
};

template <bool kUpdate = false>
using RgbStemPlaced = UnaryUses<RgbStemArgs, kUpdate>;
using RgbStemUses = RgbStemPlaced<false>;

template <int kNeedBytes>
[[gnu::always_inline]] inline Vector<uint8_t> load_unaligned_vtcm_prefix(const uint8_t * p) {
    static_assert(kNeedBytes > 0 && kNeedBytes <= 128);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const int off = static_cast<int>(addr & 127u);
    const auto * base = reinterpret_cast<const Vector<uint8_t> *>(addr & ~uintptr_t{127});
    const Vector<uint8_t> lo = base[0];
    if (off == 0) return lo;
    if (off <= 128 - kNeedBytes) return vector::rotate_right_bytes(lo, off);
    return vector::slide_down(base[1], lo, off);
}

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

[[gnu::always_inline]] inline void transpose_rgb_7x7_s2_4quads(Vector<uint8_t> v_all,
                                                               Vector<uint8_t> * __restrict out) {
    const Vector<uint8_t> v1 = vector::rotate_right_bytes(v_all, 6);
    const Vector<uint8_t> v2 = vector::rotate_right_bytes(v_all, 12);
    const Vector<uint8_t> v3 = vector::rotate_right_bytes(v_all, 18);
    const VectorPair<uint8_t> p01 = vector::interleave(v1, v_all);
    const VectorPair<uint8_t> p23 = vector::interleave(v3, v2);
    const VectorPair<uint8_t> z01 = vector::interleave_chunks<2>(p23.low(), p01.low());
    const Vector<uint8_t> z23_lo = vector::interleave_chunks<2>(p23.high(), p01.high()).low();
    out[0] = z01.low();
    out[1] = vector::slide_down(z01.high(), z01.low(), 96);
    out[2] = vector::slide_down(z23_lo, z01.high(), 64);
    out[3] = vector::rotate_right_bytes(z23_lo, 32);
}

[[gnu::noinline]] inline void build_rgb7x7_pad_vecs(uint8_t pr, uint8_t pg, uint8_t pb, Vector<uint8_t> & pad_fill,
                                                    Vector<uint8_t> & pad_tail9, Vector<uint8_t> & pad_row_t) {
    alignas(128) uint8_t pf[128] = {};
    alignas(128) uint8_t pt[128] = {};
    for (int p = 0; p < 42; p++) {
        pf[3 * p + 0] = pr;
        pf[3 * p + 1] = pg;
        pf[3 * p + 2] = pb;
    }
    for (int p = 0; p < 3; p++) {
        pt[119 + 3 * p + 0] = pr;
        pt[119 + 3 * p + 1] = pg;
        pt[119 + 3 * p + 2] = pb;
    }
    pad_fill = vector::load(pf);
    pad_tail9 = vector::load(pt);
    pad_row_t = transpose_rgb_7x7_row(pad_fill);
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
            if (x_byte + 48 <= kRowBytes) {
                Vector<uint8_t> acc0 = transpose_rgb_4x4_row(load_unaligned_vtcm_prefix<48>(base_row + x_byte));
                const Vector<uint8_t> r1 =
                    transpose_rgb_4x4_row(load_unaligned_vtcm_prefix<48>(base_row + kRowBytes + x_byte));
                acc0 = vector::select(m48, acc0, vector::slide_up(r1, zero, 48));
                const Vector<uint8_t> r2 =
                    transpose_rgb_4x4_row(load_unaligned_vtcm_prefix<48>(base_row + 2 * kRowBytes + x_byte));
                kt0[iq] = vector::select(m96, acc0, vector::slide_up(r2, zero, 96));
                const Vector<uint8_t> r2_hi = vector::rotate_right_bytes(r2, 32);
                const Vector<uint8_t> r3 =
                    transpose_rgb_4x4_row(load_unaligned_vtcm_prefix<48>(base_row + 3 * kRowBytes + x_byte));
                kt1[iq] = vector::select(m64, vector::select(m16, r2_hi, vector::slide_up(r3, zero, 16)), zero);
            } else {
                pack_stem4x4_border_quad(base_row, x_byte, kRowBytes, kt0[iq], kt1[iq]);
            }
        }
    }
};

template <int kInW, int kOutRowsPerUnit>
struct Stem7x7RowGeom {
    static_assert(kInW % 128 == 0 && kOutRowsPerUnit >= 1);
    static constexpr int kOutW = kInW / 2;
    static constexpr int kOutRq = kOutW / 4;
    static constexpr int kRowTiles = kOutRq / 16;
    static constexpr int kChunks = kOutRq / 16;
    static constexpr size_t kInRowBytes = static_cast<size_t>(kInW) * 3;
    static constexpr int kInRowsPerUnit = 2 * kOutRowsPerUnit + 5;
    static constexpr int kSlotTiles = kInRowsPerUnit * kRowTiles;
    static constexpr size_t kSlotRowBytes = static_cast<size_t>(kRowTiles) * kTileBytes;
    static constexpr int kKT = 7;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
};

template <int kInW, int kOutRowsPerUnit>
struct Stem7x7RowSlot : i8::Buffer<Stem7x7RowGeom<kInW, kOutRowsPerUnit>::kSlotTiles> {};

template <int kInW>
[[gnu::always_inline]] inline void pack_rgb7x7_s2_row(const Vector<uint8_t> * __restrict sv, Vector<uint8_t> pad_fill,
                                                      Vector<uint8_t> pad_tail9, Vector<uint8_t> * __restrict dst) {
    static_assert(kInW % 128 == 0);
    constexpr int kQGroups = kInW / 32;
    constexpr int kRowVecs = (kInW * 3) / 128;
    transpose_rgb_7x7_s2_4quads(vector::slide_down(sv[0], pad_tail9, 119), dst);
#pragma clang loop unroll(disable)
    for (int qg = 1; qg < kQGroups; qg++) {
        const int b = 96 * qg - 9;
        const int vi = b >> 7;
        const int off = b & 127;
        const Vector<uint8_t> hi = (vi + 1 < kRowVecs) ? sv[vi + 1] : pad_fill;
        transpose_rgb_7x7_s2_4quads(vector::slide_down(hi, sv[vi], off), dst + 4 * qg);
    }
}

template <class Uses, int kInH, int kInW, int kOutRowsPerUnit = 32>
struct PackStem7x7S2RowStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using G = Stem7x7RowGeom<kInW, kOutRowsPerUnit>;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot) {
        const int u_img = (a.out_h + kOutRowsPerUnit - 1) / kOutRowsPerUnit;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int u_loc = unit.index - bi * u_img;
        const int oy0 = u_loc * kOutRowsPerUnit;
        const int rem_out = std::min(kOutRowsPerUnit, a.out_h - oy0);
        const int n_in_rows = 2 * rem_out + 5;
        const int r0 = n_in_rows * part.index / kParts;
        const int r1 = n_in_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        Vector<uint8_t> pad_fill = zero;
        Vector<uint8_t> pad_tail9 = zero;
        Vector<uint8_t> pad_row_t = zero;
        if (a.pad_r != 0 || a.pad_g != 0 || a.pad_b != 0) {
            build_rgb7x7_pad_vecs(a.pad_r, a.pad_g, a.pad_b, pad_fill, pad_tail9, pad_row_t);
        }

        const uint8_t * img = a.template read<SrcPort>() + static_cast<size_t>(bi) * a.src_img_bytes;
        const int base_iy = 2 * (a.out_y0 + oy0) - 3;

        for (int r = r0; r < r1; r++) {
            Vector<uint8_t> * __restrict dst = slot.data + static_cast<size_t>(r) * G::kOutRq;
            const int iy = base_iy + r;
            if (iy < 0 || iy >= kInH) {
                for (int oq = 0; oq < G::kOutRq; oq++) dst[oq] = pad_row_t;
                continue;
            }
            const Vector<uint8_t> * __restrict sv =
                vector::vectors(img + static_cast<size_t>(iy - a.in_y0) * G::kInRowBytes);
            pack_rgb7x7_s2_row<kInW>(sv, pad_fill, pad_tail9, dst);
        }
    }
};

using RgbStemStreamUses = schedule::Placed<RgbStemArgs, Writes<DstPort>>;

template <class RgbStream>
struct TakeRgbStripStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const RgbStemStreamUses &, schedule::Streamed<RgbStream> strip, schedule::Out<AddPtrSlot> ptr) {
        ptr.data[0] = strip.data;
    }
};

template <int kInH, int kInW, int kOutRowsPerUnit = 16>
struct PackStem7x7S2StreamStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using G = Stem7x7RowGeom<kInW, kOutRowsPerUnit>;

    template <int kParts>
    static void run(const RgbStemStreamUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddPtrSlot> ptr, schedule::Out<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot) {
        const int oy0 = unit.index * kOutRowsPerUnit;
        const int rem_out = std::min(kOutRowsPerUnit, a.out_h - oy0);
        const int n_in_rows = 2 * rem_out + 5;
        const int r0 = n_in_rows * part.index / kParts;
        const int r1 = n_in_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        Vector<uint8_t> pad_fill = zero;
        Vector<uint8_t> pad_tail9 = zero;
        Vector<uint8_t> pad_row_t = zero;
        if (a.pad_r != 0 || a.pad_g != 0 || a.pad_b != 0) {
            build_rgb7x7_pad_vecs(a.pad_r, a.pad_g, a.pad_b, pad_fill, pad_tail9, pad_row_t);
        }

        const uint8_t * strip = ptr.data[0];
        const int base_iy = 2 * (a.out_y0 + oy0) - 3;
        const int strip_y0 = (base_iy > 0) ? base_iy : 0;

        for (int r = r0; r < r1; r++) {
            Vector<uint8_t> * __restrict dst = slot.data + static_cast<size_t>(r) * G::kOutRq;
            const int iy = base_iy + r;
            if (iy < 0 || iy >= kInH) {
                for (int oq = 0; oq < G::kOutRq; oq++) dst[oq] = pad_row_t;
                continue;
            }
            const Vector<uint8_t> * __restrict sv =
                vector::vectors(strip + static_cast<size_t>(iy - strip_y0) * G::kInRowBytes);
            pack_rgb7x7_s2_row<kInW>(sv, pad_fill, pad_tail9, dst);
        }
    }
};

template <class Uses, int kInW, int kOutCb, int kOutRowsPerUnit>
struct HmxStem7x7RowBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using G = Stem7x7RowGeom<kInW, kOutRowsPerUnit>;
    static constexpr size_t kTotalW = static_cast<size_t>(kOutCb) * G::kColB;
    static constexpr int kPairs = (kOutCb + 1) / 2;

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
            return schedule::contiguous_transfer(static_cast<size_t>(cb0) * G::kColB,
                                                 a.conv.weights + static_cast<size_t>(cb0) * G::kColB,
                                                 static_cast<uint32_t>(cols * G::kColB));
        }
    };

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot,
                                            schedule::Resident<Weights> weights) {
        if (unit.index == 0) {
            weights.wait(0);
            cnn::clear_both_integer_accumulators();
        }
        const int u_img = (a.out_h + kOutRowsPerUnit - 1) / kOutRowsPerUnit;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int u_loc = unit.index - bi * u_img;
        const int oy0 = u_loc * kOutRowsPerUnit;
        const int rem_out = std::min(kOutRowsPerUnit, a.out_h - oy0);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + kTotalW;
        const auto * slot_u8 = reinterpret_cast<const uint8_t *>(slot.data);
        uint8_t * dst_u = a.template write<DstPort>() + static_cast<size_t>(bi) * a.dst_img_bytes +
                          (a.dst_tile_off + static_cast<size_t>(oy0) * G::kRowTiles) * kTileBytes;
        for (int p = 0; p < kPairs; p++) {
            if (unit.index == 0) weights.wait(p + 1);
            const int cb0 = 2 * p;
            if (cb0 + 1 < kOutCb) {
                cnn::multiply_stem7x7_rows_column_pair_saturated<G::kRowTiles>(
                    slot_u8, w_base + static_cast<size_t>(cb0) * G::kColB,
                    w_base + static_cast<size_t>(cb0 + 1) * G::kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                    dst_u + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                    dst_u + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, rem_out);
            } else {
                for (int r = 0; r < rem_out; r++) {
                    cnn::multiply_strided_single_column_saturated<7>(
                        slot_u8 + static_cast<size_t>(2 * r) * G::kSlotRowBytes, G::kSlotRowBytes,
                        w_base + static_cast<size_t>(cb0) * G::kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                        dst_u + static_cast<size_t>(cb0) * a.dst_cb_bytes + static_cast<size_t>(r) * G::kSlotRowBytes,
                        G::kRowTiles);
                }
            }
        }
    }
};

template <class Uses, int kInW, int kOutCb, int kOutRowsPerUnit>
struct HmxStem7x7RowPlainStage : HmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit> {
    using Base = HmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kOutCb, int kOutRowsPerUnit>
struct HmxStem7x7RowActStage : HmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit> {
    using Base = HmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kOutCb, int kOutRowsPerUnit, class WStream>
struct StreamedHmxStem7x7RowBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using G = Stem7x7RowGeom<kInW, kOutRowsPerUnit>;
    static constexpr int kPairs = (kOutCb + 1) / 2;

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot,
                                            schedule::Streamed<WStream> w) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int u_img = (a.out_h + kOutRowsPerUnit - 1) / kOutRowsPerUnit;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int u_loc = unit.index - bi * u_img;
        const int oy0 = u_loc * kOutRowsPerUnit;
        const int rem_out = std::min(kOutRowsPerUnit, a.out_h - oy0);
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const auto * slot_u8 = reinterpret_cast<const uint8_t *>(slot.data);
        uint8_t * dst_u = a.template write<DstPort>() + static_cast<size_t>(bi) * a.dst_img_bytes +
                          (a.dst_tile_off + static_cast<size_t>(oy0) * G::kRowTiles) * kTileBytes;
        for (int p = 0; p < kPairs; p++) {
            const int cb0 = 2 * p;
            if (cb0 + 1 < kOutCb) {
                cnn::multiply_stem7x7_rows_column_pair_saturated<G::kRowTiles>(
                    slot_u8, w_base + static_cast<size_t>(cb0) * G::kColB,
                    w_base + static_cast<size_t>(cb0 + 1) * G::kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                    b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                    dst_u + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                    dst_u + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, rem_out);
            } else {
                for (int r = 0; r < rem_out; r++) {
                    cnn::multiply_strided_single_column_saturated<7>(
                        slot_u8 + static_cast<size_t>(2 * r) * G::kSlotRowBytes, G::kSlotRowBytes,
                        w_base + static_cast<size_t>(cb0) * G::kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                        dst_u + static_cast<size_t>(cb0) * a.dst_cb_bytes + static_cast<size_t>(r) * G::kSlotRowBytes,
                        G::kRowTiles);
                }
            }
        }
    }
};

template <int kInW, int kOutCb, int kOutRowsPerUnit, class WStream, class RgbStream>
struct StreamedHmxStem7x7RowFromStreamPlainStage
    : StreamedHmxStem7x7RowBase<RgbStemStreamUses, kInW, kOutCb, kOutRowsPerUnit, WStream> {
    using Base = StreamedHmxStem7x7RowBase<RgbStemStreamUses, kInW, kOutCb, kOutRowsPerUnit, WStream>;
    static void run(const RgbStemStreamUses & a, schedule::Unit unit,
                    schedule::In<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot, schedule::Streamed<WStream> w,
                    schedule::Streamed<RgbStream>) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kInW, int kOutCb, int kOutRowsPerUnit, class WStream>
struct StreamedHmxStem7x7RowPlainStage : StreamedHmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit, WStream> {
    using Base = StreamedHmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit, WStream>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot,
                    schedule::Streamed<WStream> w) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kInW, int kOutCb, int kOutRowsPerUnit, class WStream>
struct StreamedHmxStem7x7RowActStage : StreamedHmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit, WStream> {
    using Base = StreamedHmxStem7x7RowBase<Uses, kInW, kOutCb, kOutRowsPerUnit, WStream>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Stem7x7RowSlot<kInW, kOutRowsPerUnit>> slot,
                    schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kInW, int kOutCb, int kOutRowsPerUnit, ActMode kAct>
struct ActStem7x7RowStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using G = Stem7x7RowGeom<kInW, kOutRowsPerUnit>;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int u_img = (a.out_h + kOutRowsPerUnit - 1) / kOutRowsPerUnit;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int u_loc = unit.index - bi * u_img;
        const int oy0 = u_loc * kOutRowsPerUnit;
        const int rem_out = std::min(kOutRowsPerUnit, a.out_h - oy0);
        const int vecs_per_cb = rem_out * G::kOutRq;
        const int grand = kOutCb * vecs_per_cb;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        uint8_t * dst_u = a.template write<DstPort>() + static_cast<size_t>(bi) * a.dst_img_bytes +
                          (a.dst_tile_off + static_cast<size_t>(oy0) * G::kRowTiles) * kTileBytes;
        for (int c = 0; c < kOutCb; c++) {
            const int lo = std::max(w0, c * vecs_per_cb) - c * vecs_per_cb;
            const int hi = std::min(w1, (c + 1) * vecs_per_cb) - c * vecs_per_cb;
            if (lo >= hi) continue;
            apply_act_cb<kAct>(a.conv.aux, vector::vectors(dst_u + static_cast<size_t>(c) * a.dst_cb_bytes), c, lo, hi);
        }
    }
};

template <int kOutRowsPerUnit>
struct Stem7x7RowUnits {
    static int units(const RgbStemArgs & a) { return a.batch * ((a.out_h + kOutRowsPerUnit - 1) / kOutRowsPerUnit); }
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

template <int kH, int kW, int kKernel>
struct Grouped2dGeom {
    static_assert(kKernel == 3 || kKernel == 5 || kKernel == 7);
    static constexpr int kRq = quads_per_row(kW);
    static_assert((kW & 3) == 0 && (kRq == 8 || (kRq % 16 == 0)));
    static constexpr bool kTwoRowsPerTile = (kRq == 8);
    static_assert(!kTwoRowsPerTile || (kH % 2 == 0));
    static constexpr bool kContigDeep = (!kTwoRowsPerTile && kRq == 16 && kKernel * kKernel <= 32);
    static constexpr int kPad = kKernel / 2;
    static constexpr int kPadEven = kTwoRowsPerTile ? (((kPad + 1) / 2) * 2) : kPad;
    static constexpr int kPaddedRows = kH + 2 * kPadEven;
    static constexpr int kPadTiles = (kPaddedRows * kRq) / 16;
    static constexpr int kOutTiles = (kH * kRq) / 16;
    static constexpr int kNumPlanes = kKernel;
    static constexpr size_t kPlaneVecs = static_cast<size_t>(kPadTiles) * kVecsPerTile;
    static constexpr size_t kPlaneBytes = static_cast<size_t>(kPadTiles) * kTileBytes;
    static constexpr int kKT = kKernel * kKernel;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
};

template <int kH, int kW, int kKernel>
struct Grouped2dSlot
    : i8::Buffer<Grouped2dGeom<kH, kW, kKernel>::kNumPlanes * Grouped2dGeom<kH, kW, kKernel>::kPadTiles> {};

template <class Uses, int kH, int kW, int kCb, int kKernel, PadMode kPadMode = PadMode::kQuad128>
struct PackGrouped2dStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using G = Grouped2dGeom<kH, kW, kKernel>;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Grouped2dSlot<kH, kW, kKernel>> slot) {
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        const int y0 = kH * part.index / kParts;
        const int y1 = kH * (part.index + 1) / kParts;
        const Vector<uint8_t> pad = load_pad_vector<kPadMode>(a.conv.pad_codes, cb);
        const Vector<uint8_t> * src =
            vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.src_img_bytes +
                            static_cast<size_t>(cb) * a.src_cb_bytes);

        if constexpr (G::kContigDeep) {
            constexpr size_t kRowStrideVecs = static_cast<size_t>(kKernel) * kVecsPerTile;
            const int pad_vecs = G::kPadEven * static_cast<int>(kRowStrideVecs);
            const int pv0 = pad_vecs * part.index / kParts;
            const int pv1 = pad_vecs * (part.index + 1) / kParts;
            Vector<uint8_t> * bot_base = slot.data + static_cast<size_t>(G::kPadEven + kH) * kRowStrideVecs;
            for (int v = pv0; v < pv1; v++) {
                slot.data[v] = pad;
                bot_base[v] = pad;
            }
            if constexpr (kKernel == 3) {
                const Vector<uint8_t> zero = Vector<uint8_t>::zero();
                const Vector<uint8_t> pattern0 = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
                for (int y = y0; y < y1; y++) {
                    const Vector<uint8_t> * sr = src + static_cast<size_t>(y) * G::kRq;
                    Vector<uint8_t> * dr = slot.data + static_cast<size_t>(y + G::kPadEven) * kRowStrideVecs;
                    cnn::shift_quads_all_taps_even(sr, pad, pad, pattern0, zero, dr, dr + kVecsPerTile,
                                                   dr + 2 * kVecsPerTile, G::kRq);
                }
            } else {
                for (int y = y0; y < y1; y++) {
                    const Vector<uint8_t> * sr = src + static_cast<size_t>(y) * G::kRq;
                    Vector<uint8_t> * dr = slot.data + static_cast<size_t>(y + G::kPadEven) * kRowStrideVecs;
                    Vector<uint8_t> prev = pad;
                    Vector<uint8_t> cur = sr[0];
                    for (int xq = 0; xq < G::kRq; xq++) {
                        const Vector<uint8_t> nxt = (xq + 1 < G::kRq) ? sr[xq + 1] : pad;
                        dr[0 * kVecsPerTile + xq] = shift_merge_bytes(prev, 16, cur, 16);
                        dr[1 * kVecsPerTile + xq] = shift_merge_bytes(prev, 24, cur, 8);
                        dr[2 * kVecsPerTile + xq] = cur;
                        dr[3 * kVecsPerTile + xq] = shift_merge_bytes(cur, 8, nxt, 24);
                        dr[4 * kVecsPerTile + xq] = shift_merge_bytes(cur, 16, nxt, 16);
                        prev = cur;
                        cur = nxt;
                    }
                }
            }
            return;
        }

        Vector<uint8_t> * ev[kKernel];
#pragma clang loop unroll(full)
        for (int d = 0; d < kKernel; d++) {
            ev[d] = slot.data + static_cast<size_t>(d) * G::kPlaneVecs;
        }

        const int top_vecs = G::kPadEven * G::kRq;
        const int bot0 = (G::kPadEven + kH) * G::kRq;
        const int bot1 = G::kPaddedRows * G::kRq;
        for (int d = part.index; d < kKernel; d += kParts) {
            Vector<uint8_t> * pl = ev[d];
            for (int v = 0; v < top_vecs; v++) pl[v] = pad;
            for (int v = bot0; v < bot1; v++) pl[v] = pad;
        }

        if constexpr (kKernel == 3) {
            const Vector<uint8_t> zero = Vector<uint8_t>::zero();
            const Vector<uint8_t> pattern0 = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
            for (int y = y0; y < y1; y++) {
                const Vector<uint8_t> * sr = src + static_cast<size_t>(y) * G::kRq;
                const size_t ro = static_cast<size_t>(y + G::kPadEven) * G::kRq;
                cnn::shift_quads_all_taps_even(sr, pad, pad, pattern0, zero, ev[0] + ro, ev[1] + ro, ev[2] + ro,
                                               G::kRq);
            }
            return;
        }

        for (int y = y0; y < y1; y++) {
            const Vector<uint8_t> * sr = src + static_cast<size_t>(y) * G::kRq;
            const size_t ro = static_cast<size_t>(y + G::kPadEven) * G::kRq;
            Vector<uint8_t> prev = pad;
            Vector<uint8_t> cur = sr[0];
            for (int xq = 0; xq < G::kRq; xq++) {
                const Vector<uint8_t> nxt = (xq + 1 < G::kRq) ? sr[xq + 1] : pad;
                if constexpr (kKernel == 5) {
                    ev[0][ro + xq] = shift_merge_bytes(prev, 16, cur, 16);
                    ev[1][ro + xq] = shift_merge_bytes(prev, 24, cur, 8);
                    ev[2][ro + xq] = cur;
                    ev[3][ro + xq] = shift_merge_bytes(cur, 8, nxt, 24);
                    ev[4][ro + xq] = shift_merge_bytes(cur, 16, nxt, 16);
                } else {
                    ev[0][ro + xq] = shift_merge_bytes(prev, 8, cur, 24);
                    ev[1][ro + xq] = shift_merge_bytes(prev, 16, cur, 16);
                    ev[2][ro + xq] = shift_merge_bytes(prev, 24, cur, 8);
                    ev[3][ro + xq] = cur;
                    ev[4][ro + xq] = shift_merge_bytes(cur, 8, nxt, 24);
                    ev[5][ro + xq] = shift_merge_bytes(cur, 16, nxt, 16);
                    ev[6][ro + xq] = shift_merge_bytes(cur, 24, nxt, 8);
                }
                prev = cur;
                cur = nxt;
            }
        }
    }
};

template <int kH, int kW, int kKernel>
[[gnu::always_inline]] inline void grouped2d_row_bases(const uint8_t * slot_base, const uint8_t * row_bases[kKernel]) {
    using G = Grouped2dGeom<kH, kW, kKernel>;
#pragma clang loop unroll(full)
    for (int dy = 0; dy < kKernel; dy++) {
        if constexpr (!G::kTwoRowsPerTile) {
            row_bases[dy] = slot_base + static_cast<size_t>(dy * (G::kRq / 16)) * kTileBytes;
        } else {
            const int off = dy - G::kPad;
            if ((off & 1) == 0) {
                row_bases[dy] = slot_base + static_cast<size_t>((off + G::kPadEven) / 2) * kTileBytes;
            } else {
                row_bases[dy] = reinterpret_cast<const uint8_t *>(
                    reinterpret_cast<uintptr_t>(slot_base +
                                                static_cast<size_t>((off + G::kPadEven - 1) / 2) * kTileBytes) |
                    uintptr_t{0x400});
            }
        }
    }
}

template <class Uses, int kH, int kW, int kCb, int kKernel>
struct HmxGrouped2dBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using G = Grouped2dGeom<kH, kW, kKernel>;
    static constexpr size_t kTotalW = static_cast<size_t>(kCb) * G::kColB;

    struct Weights : schedule::ProgressiveWeights<cnn::round_up_tile(kTotalW + static_cast<size_t>(kCb) * kBiasBytes),
                                                  runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return kCb + 1; }
        static schedule::Transfer transfer(const Uses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(kTotalW, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kCb * kBiasBytes));
            }
            const int cb = idx - 1;
            return schedule::contiguous_transfer(static_cast<size_t>(cb) * G::kColB,
                                                 a.conv.weights + static_cast<size_t>(cb) * G::kColB,
                                                 static_cast<uint32_t>(G::kColB));
        }
    };

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Grouped2dSlot<kH, kW, kKernel>> slot,
                                            schedule::Resident<Weights> weights) {
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        if (unit.index == 0) {
            weights.wait(0);
            cnn::clear_both_integer_accumulators();
        }
        if (bi == 0) weights.wait(cb + 1);
        const uint8_t * w_col = weights.data + static_cast<size_t>(cb) * G::kColB;
        const uint8_t * bias = weights.data + kTotalW + static_cast<size_t>(cb) * kBiasBytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                        static_cast<size_t>(cb) * a.dst_cb_bytes;
        if constexpr (G::kContigDeep) {
            cnn::multiply_2d_grouped_contiguous_saturated<kKernel>(reinterpret_cast<const uint8_t *>(slot.data), w_col,
                                                                   bias, dst, G::kOutTiles);
        } else {
            const uint8_t * row_bases[kKernel];
            grouped2d_row_bases<kH, kW, kKernel>(reinterpret_cast<const uint8_t *>(slot.data), row_bases);
            cnn::multiply_2d_grouped_dual_tile_saturated<kKernel, G::kTwoRowsPerTile>(row_bases, G::kPlaneBytes, w_col,
                                                                                      bias, dst, G::kOutTiles);
        }
    }
};

template <class Uses, int kH, int kW, int kCb, int kKernel>
struct HmxGrouped2dPlainStage : HmxGrouped2dBase<Uses, kH, kW, kCb, kKernel> {
    using Base = HmxGrouped2dBase<Uses, kH, kW, kCb, kKernel>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Grouped2dSlot<kH, kW, kKernel>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kH, int kW, int kCb, int kKernel>
struct HmxGrouped2dActStage : HmxGrouped2dBase<Uses, kH, kW, kCb, kKernel> {
    using Base = HmxGrouped2dBase<Uses, kH, kW, kCb, kKernel>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Grouped2dSlot<kH, kW, kKernel>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kH, int kW, int kCb, int kKernel, class WStream>
struct StreamedHmxGrouped2dBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using G = Grouped2dGeom<kH, kW, kKernel>;

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Grouped2dSlot<kH, kW, kKernel>> slot,
                                            schedule::Streamed<WStream> w) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        const uint8_t * w_col = w.data + a.stream_w_off + static_cast<size_t>(cb) * G::kColB;
        const uint8_t * bias = w.data + a.stream_b_off + static_cast<size_t>(cb) * kBiasBytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                        static_cast<size_t>(cb) * a.dst_cb_bytes;
        if constexpr (G::kContigDeep) {
            cnn::multiply_2d_grouped_contiguous_saturated<kKernel>(reinterpret_cast<const uint8_t *>(slot.data), w_col,
                                                                   bias, dst, G::kOutTiles);
        } else {
            const uint8_t * row_bases[kKernel];
            grouped2d_row_bases<kH, kW, kKernel>(reinterpret_cast<const uint8_t *>(slot.data), row_bases);
            cnn::multiply_2d_grouped_dual_tile_saturated<kKernel, G::kTwoRowsPerTile>(row_bases, G::kPlaneBytes, w_col,
                                                                                      bias, dst, G::kOutTiles);
        }
    }
};

template <class Uses, int kH, int kW, int kCb, int kKernel, class WStream>
struct StreamedHmxGrouped2dPlainStage : StreamedHmxGrouped2dBase<Uses, kH, kW, kCb, kKernel, WStream> {
    using Base = StreamedHmxGrouped2dBase<Uses, kH, kW, kCb, kKernel, WStream>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Grouped2dSlot<kH, kW, kKernel>> slot,
                    schedule::Streamed<WStream> w) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kH, int kW, int kCb, int kKernel, class WStream>
struct StreamedHmxGrouped2dActStage : StreamedHmxGrouped2dBase<Uses, kH, kW, kCb, kKernel, WStream> {
    using Base = StreamedHmxGrouped2dBase<Uses, kH, kW, kCb, kKernel, WStream>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Grouped2dSlot<kH, kW, kKernel>> slot,
                    schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kH, int kW, int kCb, ActMode kAct>
struct ActGrouped2dStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kTotalVecs = ((kH * quads_per_row(kW)) / 16) * kVecsPerTile;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        const int v0 = kTotalVecs * part.index / kParts;
        const int v1 = kTotalVecs * (part.index + 1) / kParts;
        if (v0 >= v1) return;
        Vector<uint8_t> * plane =
            vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                            static_cast<size_t>(cb) * a.dst_cb_bytes);
        apply_act_cb<kAct>(a.conv.aux, plane, cb, v0, v1);
    }
};

template <int kCb>
struct Grouped2dUnits {
    static int units(const Conv3x3Args & a) { return a.batch * kCb; }
};

template <int kH, int kW, int kInCb, int kBandH = kH, bool kZcc = true>
struct Dense3x3SingleGeom {
    static_assert((kW & 3) == 0 && kInCb >= 1 && kBandH > 0 && kH % kBandH == 0);
    static constexpr int kRq = quads_per_row(kW);
    static constexpr int kBands = kH / kBandH;
    static_assert(kBands == 1 || ((kBandH * kRq) % 16 == 0));
    static constexpr int kOutTiles = tiles_for_hw(kBandH, kW);
    static constexpr int kPadTopTiles = (kRq + 15) / 16;
    static constexpr int kPadBotTiles = (kRq + 15) / 16;
    static constexpr int kPadTiles = kPadTopTiles + kOutTiles + kPadBotTiles;
    static constexpr int kTopQRem = kPadTopTiles * 16 - kRq;
    static constexpr int kBotTileDelta = kRq / 16;
    static constexpr int kBotQRem = kRq % 16;
    // kZcc=true: 2 shifted planes (L, R) + border center tiles for OOB rows; kZcc=false: 3 contiguous planes (L, C, R).
    static constexpr int kBandQuads = kBandH * kRq;
    static constexpr int kBotOobStart = (kBandQuads - kRq) / 16;
    static constexpr int kBotOobTileBase = kBotOobStart + kBotTileDelta;
    static constexpr int kTopBufTiles = kPadTopTiles + ((kTopQRem > 0) ? 1 : 0);
    static constexpr int kBotBufTiles = (kOutTiles - kBotOobStart) + ((kBotQRem > 0) ? 1 : 0);
    static constexpr bool kSeparateBorders = (kBands == 1);
    static constexpr int kSharedBorderTiles = (kTopBufTiles > kBotBufTiles) ? kTopBufTiles : kBotBufTiles;
    static constexpr int kTopBorderStrideTiles = kSeparateBorders ? kTopBufTiles : kSharedBorderTiles;
    static constexpr int kBotBorderStrideTiles = kSeparateBorders ? kBotBufTiles : kSharedBorderTiles;
    static constexpr int kZccSlotTiles =
        2 * kInCb * kPadTiles +
        (kSeparateBorders ? (kInCb * (kTopBufTiles + kBotBufTiles)) : (kInCb * kSharedBorderTiles));
    static constexpr int kSlotTiles = kZcc ? kZccSlotTiles : (3 * kInCb * kPadTiles);
    static constexpr size_t kPlaneVecs = static_cast<size_t>(kPadTiles) * kVecsPerTile;
    static constexpr size_t kPlaneBytes = static_cast<size_t>(kPadTiles) * kTileBytes;
    static constexpr size_t kTopBorderOffsetVecs = static_cast<size_t>(2 * kInCb) * kPlaneVecs;
    static constexpr size_t kTopBorderStrideVecs = static_cast<size_t>(kTopBorderStrideTiles) * kVecsPerTile;
    static constexpr size_t kTopBorderStrideBytes = static_cast<size_t>(kTopBorderStrideTiles) * kTileBytes;
    static constexpr size_t kBotBorderOffsetVecs =
        kTopBorderOffsetVecs + (kSeparateBorders ? (static_cast<size_t>(kInCb) * kTopBorderStrideVecs) : 0);
    static constexpr size_t kBotBorderStrideVecs = static_cast<size_t>(kBotBorderStrideTiles) * kVecsPerTile;
    static constexpr size_t kBotBorderStrideBytes = static_cast<size_t>(kBotBorderStrideTiles) * kTileBytes;
    static constexpr int kKT = 9 * kInCb;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
};

template <int kH, int kW, int kInCb, int kBandH = kH, bool kZcc = true>
struct Dense3x3SingleSlot : i8::Buffer<Dense3x3SingleGeom<kH, kW, kInCb, kBandH, kZcc>::kSlotTiles> {};

template <class G>
[[gnu::always_inline]] inline void fill_zcc_top_border(const Vector<uint8_t> * s_ic, Vector<uint8_t> pad,
                                                       Vector<uint8_t> * top_c) {
    constexpr int kTopEnd = G::kPadTopTiles * kVecsPerTile;
    for (int v = G::kTopQRem; v < kTopEnd; v++) top_c[v] = pad;
    if constexpr (G::kTopQRem > 0) {
        for (int v = 0; v < G::kTopQRem; v++) top_c[kTopEnd + v] = s_ic[v];
    }
}

template <class G>
[[gnu::always_inline]] inline void fill_zcc_bot_border(const Vector<uint8_t> * s_ic, int band_q0, Vector<uint8_t> pad,
                                                       Vector<uint8_t> * bot_c) {
    constexpr int kQBase = G::kBotOobTileBase * kVecsPerTile;
    constexpr int kValidCopy = G::kBandQuads - kQBase;
    constexpr int kBotVecs = G::kBotBufTiles * kVecsPerTile;
    for (int v = G::kBotQRem; v < kValidCopy; v++) bot_c[v] = s_ic[band_q0 + kQBase + v];
    constexpr int kPadStart = (kValidCopy > G::kBotQRem) ? kValidCopy : G::kBotQRem;
    for (int v = kPadStart; v < kBotVecs; v++) bot_c[v] = pad;
}

template <class G>
[[gnu::always_inline]] inline cnn::Dense3x3ZccBases make_zcc_bases(const uint8_t * slot_u8, const uint8_t * src_band,
                                                                   size_t src_cb_bytes, int in_cb, bool top_oob,
                                                                   bool bot_oob) {
    const uint8_t * r_u8 = slot_u8 + static_cast<size_t>(in_cb) * G::kPlaneBytes;
    const uint8_t * top_c_u8 = slot_u8 + G::kTopBorderOffsetVecs * vector::kVectorBytes;
    const uint8_t * bot_c_u8 = slot_u8 + G::kBotBorderOffsetVecs * vector::kVectorBytes;
    const auto sb = reinterpret_cast<uintptr_t>(src_band);
    cnn::Dense3x3ZccBases b{};
    b.l_rows[0] = reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(slot_u8) |
                                                    static_cast<uintptr_t>(G::kTopQRem << 7));
    b.l_rows[1] = slot_u8 + static_cast<size_t>(G::kPadTopTiles) * kTileBytes;
    b.l_rows[2] = reinterpret_cast<const uint8_t *>(
        reinterpret_cast<uintptr_t>(slot_u8 + static_cast<size_t>(G::kPadTopTiles + G::kBotTileDelta) * kTileBytes) |
        static_cast<uintptr_t>(G::kBotQRem << 7));
    b.r_rows[0] =
        reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(r_u8) | static_cast<uintptr_t>(G::kTopQRem << 7));
    b.r_rows[1] = r_u8 + static_cast<size_t>(G::kPadTopTiles) * kTileBytes;
    b.r_rows[2] = reinterpret_cast<const uint8_t *>(
        reinterpret_cast<uintptr_t>(r_u8 + static_cast<size_t>(G::kPadTopTiles + G::kBotTileDelta) * kTileBytes) |
        static_cast<uintptr_t>(G::kBotQRem << 7));
    b.c_src_rows[0] = reinterpret_cast<const uint8_t *>((sb - static_cast<size_t>(G::kPadTopTiles) * kTileBytes) |
                                                        static_cast<uintptr_t>(G::kTopQRem << 7));
    b.c_src_rows[1] = src_band;
    b.c_src_rows[2] = reinterpret_cast<const uint8_t *>((sb + static_cast<size_t>(G::kBotTileDelta) * kTileBytes) |
                                                        static_cast<uintptr_t>(G::kBotQRem << 7));
    b.c_top_border = reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(top_c_u8) |
                                                       static_cast<uintptr_t>(G::kTopQRem << 7));
    b.c_bot_border = reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(bot_c_u8) |
                                                       static_cast<uintptr_t>(G::kBotQRem << 7));
    b.lr_plane_bytes = G::kPlaneBytes;
    b.src_cb_bytes = src_cb_bytes;
    b.top_border_plane_bytes = G::kTopBorderStrideBytes;
    b.bot_border_plane_bytes = G::kBotBorderStrideBytes;
    b.top_oob = top_oob;
    b.bot_oob = bot_oob;
    return b;
}

template <class Uses, int kH, int kW, int kInCb, PadMode kPadMode = PadMode::kQuad128, int kBandH = kH,
          bool kZcc = true>
struct PackDense3x3SingleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using G = Dense3x3SingleGeom<kH, kW, kInCb, kBandH, kZcc>;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Dense3x3SingleSlot<kH, kW, kInCb, kBandH, kZcc>> slot) {
        const int bi = (G::kBands == 1) ? unit.index : (unit.index / G::kBands);
        const int band = (G::kBands == 1) ? 0 : (unit.index - bi * G::kBands);
        const int y_start = band * kBandH;
        const int band_q0 = (a.in_y_offset + y_start) * G::kRq;
        const uint8_t * src_b = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes +
                                static_cast<size_t>(bi) * a.src_img_bytes;
        const int top_end = G::kPadTopTiles * kVecsPerTile;
        const int bot_start = top_end + kBandH * G::kRq;
        const int plane_vecs = static_cast<int>(G::kPlaneVecs);
        constexpr int kRowsPerCb = kBandH + 2;
        const int total_rows = kInCb * kRowsPerCb;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Vector<uint8_t> pattern0 = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
        const Mask mask0 = cnn::byte0_mask();
        int prev_ic = -1;
        Vector<uint8_t> pad = zero;
        const Vector<uint8_t> * s_ic = nullptr;
        Vector<uint8_t> * pl_l = nullptr;
        Vector<uint8_t> * pl_c = nullptr;
        Vector<uint8_t> * pl_r = nullptr;

        const int in_h_total = (a.in_h_total > 0) ? a.in_h_total : kH;
        for (int r = r0; r < r1; r++) {
            const int ic = scalar::fast_div<kRowsPerCb>(r);
            const int ly = r - ic * kRowsPerCb;
            if (ic != prev_ic) {
                pad = load_pad_vector<kPadMode>(a.conv.pad_codes, ic);
                s_ic = vector::vectors(src_b + static_cast<size_t>(ic) * a.src_cb_bytes);
                if constexpr (kZcc) {
                    pl_l = slot.data + static_cast<size_t>(ic) * G::kPlaneVecs;
                    pl_r = slot.data + static_cast<size_t>(kInCb + ic) * G::kPlaneVecs;
                } else {
                    pl_l = slot.data + static_cast<size_t>(0 * kInCb + ic) * G::kPlaneVecs;
                    pl_c = slot.data + static_cast<size_t>(1 * kInCb + ic) * G::kPlaneVecs;
                    pl_r = slot.data + static_cast<size_t>(2 * kInCb + ic) * G::kPlaneVecs;
                }
                prev_ic = ic;
            }
            const int iy = a.in_y_offset + y_start + ly - 1;
            const int dst_off = top_end + (ly - 1) * G::kRq;
            if constexpr (kZcc) {
                if (iy < 0) {
                    for (int v = G::kTopQRem; v < top_end; v++) {
                        pl_l[v] = pad;
                        pl_r[v] = pad;
                    }
                    fill_zcc_top_border<G>(
                        s_ic, pad,
                        slot.data + G::kTopBorderOffsetVecs + static_cast<size_t>(ic) * G::kTopBorderStrideVecs);
                } else if (iy >= in_h_total) {
                    for (int v = bot_start; v < plane_vecs; v++) {
                        pl_l[v] = pad;
                        pl_r[v] = pad;
                    }
                    fill_zcc_bot_border<G>(
                        s_ic, band_q0, pad,
                        slot.data + G::kBotBorderOffsetVecs + static_cast<size_t>(ic) * G::kBotBorderStrideVecs);
                } else {
                    cnn::shift_row_run_lr_exact<G::kRq>(s_ic + static_cast<size_t>(iy) * G::kRq, 0, G::kRq, pad,
                                                        pattern0, zero, mask0, pl_l + dst_off, pl_r + dst_off);
                }
            } else {
                (void)band_q0;
                if (iy < 0) {
                    for (int v = G::kTopQRem; v < top_end; v++) {
                        pl_l[v] = pad;
                        pl_c[v] = pad;
                        pl_r[v] = pad;
                    }
                } else if (iy >= in_h_total) {
                    for (int v = bot_start; v < plane_vecs; v++) {
                        pl_l[v] = pad;
                        pl_c[v] = pad;
                        pl_r[v] = pad;
                    }
                } else {
                    cnn::shift_row_run_exact<G::kRq>(s_ic + static_cast<size_t>(iy) * G::kRq, 0, G::kRq, pad, pattern0,
                                                     zero, mask0, pl_l + dst_off, pl_c + dst_off, pl_r + dst_off);
                }
            }
        }
    }
};

template <class Uses, int kH, int kW, int kInCb, int kOutCb, class WStream, int kBandH = kH, bool kZcc = true>
struct StreamedHmxDense3x3SingleBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using G = Dense3x3SingleGeom<kH, kW, kInCb, kBandH, kZcc>;
    static constexpr int kPairs = (kOutCb + 1) / 2;

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Dense3x3SingleSlot<kH, kW, kInCb, kBandH, kZcc>> slot,
                                            schedule::Streamed<WStream> w) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int bi = (G::kBands == 1) ? unit.index : (unit.index / G::kBands);
        const int band = (G::kBands == 1) ? 0 : (unit.index - bi * G::kBands);
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                        (a.dst_tile_off + static_cast<size_t>(band) * G::kOutTiles) * kTileBytes;
        if constexpr (kZcc) {
            const int y_start = band * kBandH;
            const int in_h_total = (a.in_h_total > 0) ? a.in_h_total : kH;
            const bool top_oob = (a.in_y_offset + y_start == 0);
            const bool bot_oob = (a.in_y_offset + y_start + kBandH >= in_h_total);
            const int band_q0 = (a.in_y_offset + y_start) * G::kRq;
            const uint8_t * src_band = a.template read<SrcPort>() + a.src_cb_off +
                                       (a.src_tile_off + static_cast<size_t>(band_q0 >> 4)) * kTileBytes +
                                       static_cast<size_t>(bi) * a.src_img_bytes;
            const cnn::Dense3x3ZccBases bases = make_zcc_bases<G>(reinterpret_cast<const uint8_t *>(slot.data),
                                                                  src_band, a.src_cb_bytes, kInCb, top_oob, bot_oob);
            for (int p = 0; p < kPairs; p++) {
                const int cb0 = 2 * p;
                if (cb0 + 1 < kOutCb) {
                    cnn::multiply_dense_3x3_zcc_column_pair_saturated<kInCb, G::kTopQRem, G::kBotQRem, G::kPadTopTiles,
                                                                      G::kBotOobStart>(
                        bases, w_base + static_cast<size_t>(cb0) * G::kColB,
                        w_base + static_cast<size_t>(cb0 + 1) * G::kColB,
                        b_base + static_cast<size_t>(cb0) * kBiasBytes,
                        b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                        dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                        dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, G::kOutTiles);
                } else {
                    cnn::multiply_dense_3x3_zcc_column_saturated<kInCb, G::kTopQRem, G::kBotQRem, G::kPadTopTiles,
                                                                 G::kBotOobStart>(
                        bases, w_base + static_cast<size_t>(cb0) * G::kColB,
                        b_base + static_cast<size_t>(cb0) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                        G::kOutTiles);
                }
            }
        } else {
            const auto * slot_u8 = reinterpret_cast<const uint8_t *>(slot.data);
            const uint8_t * row_bases[3] = {
                reinterpret_cast<const uint8_t *>(reinterpret_cast<uintptr_t>(slot_u8) |
                                                  static_cast<uintptr_t>(G::kTopQRem << 7)),
                slot_u8 + static_cast<size_t>(G::kPadTopTiles) * kTileBytes,
                reinterpret_cast<const uint8_t *>(
                    reinterpret_cast<uintptr_t>(slot_u8 +
                                                static_cast<size_t>(G::kPadTopTiles + G::kBotTileDelta) * kTileBytes) |
                    static_cast<uintptr_t>(G::kBotQRem << 7)),
            };
            for (int p = 0; p < kPairs; p++) {
                const int cb0 = 2 * p;
                if (cb0 + 1 < kOutCb) {
                    cnn::multiply_dense_3x3_single_column_pair_saturated<kInCb, G::kTopQRem, G::kBotQRem>(
                        row_bases, G::kPlaneBytes, w_base + static_cast<size_t>(cb0) * G::kColB,
                        w_base + static_cast<size_t>(cb0 + 1) * G::kColB,
                        b_base + static_cast<size_t>(cb0) * kBiasBytes,
                        b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes,
                        dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                        dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, G::kOutTiles);
                } else {
                    cnn::multiply_dense_3x3_single_column_saturated<kInCb, G::kTopQRem, G::kBotQRem>(
                        row_bases, G::kPlaneBytes, w_base + static_cast<size_t>(cb0) * G::kColB,
                        b_base + static_cast<size_t>(cb0) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                        G::kOutTiles);
                }
            }
        }
    }
};

template <class Uses, int kH, int kW, int kInCb, int kOutCb, class WStream, int kBandH = kH, bool kZcc = true>
struct StreamedHmxDense3x3SinglePlainStage
    : StreamedHmxDense3x3SingleBase<Uses, kH, kW, kInCb, kOutCb, WStream, kBandH, kZcc> {
    using Base = StreamedHmxDense3x3SingleBase<Uses, kH, kW, kInCb, kOutCb, WStream, kBandH, kZcc>;
    static void run(const Uses & a, schedule::Unit unit,
                    schedule::In<Dense3x3SingleSlot<kH, kW, kInCb, kBandH, kZcc>> slot, schedule::Streamed<WStream> w) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kH, int kW, int kInCb, int kOutCb, class WStream, int kBandH = kH, bool kZcc = true>
struct StreamedHmxDense3x3SingleActStage
    : StreamedHmxDense3x3SingleBase<Uses, kH, kW, kInCb, kOutCb, WStream, kBandH, kZcc> {
    using Base = StreamedHmxDense3x3SingleBase<Uses, kH, kW, kInCb, kOutCb, WStream, kBandH, kZcc>;
    static void run(const Uses & a, schedule::Unit unit,
                    schedule::In<Dense3x3SingleSlot<kH, kW, kInCb, kBandH, kZcc>> slot, schedule::Streamed<WStream> w,
                    schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kH, int kW, int kOutCb, ActMode kAct, int kBandH = kH>
struct ActDense3x3SingleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBands = kH / kBandH;
    static constexpr int kBandOutTiles = tiles_for_hw(kBandH, kW);
    static constexpr int kVecsPerCb = kBandOutTiles * kVecsPerTile;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int bi = (kBands == 1) ? unit.index : (unit.index / kBands);
        const int band = (kBands == 1) ? 0 : (unit.index - bi * kBands);
        const int grand = kOutCb * kVecsPerCb;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        uint8_t * dst_base = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                             (a.dst_tile_off + static_cast<size_t>(band) * kBandOutTiles) * kTileBytes;
        for (int c = 0; c < kOutCb; c++) {
            const int lo = std::max(w0, c * kVecsPerCb) - c * kVecsPerCb;
            const int hi = std::min(w1, (c + 1) * kVecsPerCb) - c * kVecsPerCb;
            if (lo >= hi) continue;
            apply_act_cb<kAct>(a.conv.aux, vector::vectors(dst_base + static_cast<size_t>(c) * a.dst_cb_bytes), c, lo,
                               hi);
        }
    }
};

template <int kH, int kBandH = kH>
struct BatchDense3x3SingleUnits {
    static constexpr int kBands = kH / kBandH;
    static int units(const Conv3x3Args & a) { return a.batch * kBands; }
};

// Block-diagonal HMX depthwise 3x3 (groups = kCb) for arbitrary kW % 4 == 0 via Dense3x3Single geometry + dual-tile
// HMX.
template <class Uses, int kH, int kW, int kCb, PadMode kPadMode = PadMode::kQuad128, int kBandH = kH>
struct PackGrouped3x3SingleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using G = Dense3x3SingleGeom<kH, kW, 1, kBandH>;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Dense3x3SingleSlot<kH, kW, 1, kBandH>> slot) {
        const int slice = (G::kBands == 1) ? unit.index : scalar::fast_div<G::kBands>(unit.index);
        const int band = (G::kBands == 1) ? 0 : (unit.index - slice * G::kBands);
        const int bi = (a.batch == 1) ? 0 : scalar::fast_div<kCb>(slice);
        const int cb = (a.batch == 1) ? slice : (slice - bi * kCb);
        const int y_start = band * kBandH;
        const int band_q0 = (a.in_y_offset + y_start) * G::kRq;
        const uint8_t * src_b = a.template read<SrcPort>() + a.src_cb_off + a.src_tile_off * kTileBytes +
                                static_cast<size_t>(bi) * a.src_img_bytes;
        const int top_end = G::kPadTopTiles * kVecsPerTile;
        const int bot_start = top_end + kBandH * G::kRq;
        const int plane_vecs = static_cast<int>(G::kPlaneVecs);
        constexpr int kRowsPerCb = kBandH + 2;
        const int r0 = kRowsPerCb * part.index / kParts;
        const int r1 = kRowsPerCb * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Vector<uint8_t> pattern0 = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
        const Mask mask0 = cnn::byte0_mask();
        const Vector<uint8_t> pad = load_pad_vector<kPadMode>(a.conv.pad_codes, cb);
        const Vector<uint8_t> * s_ic = vector::vectors(src_b + static_cast<size_t>(cb) * a.src_cb_bytes);
        Vector<uint8_t> * pl_l = slot.data + 0 * G::kPlaneVecs;
        Vector<uint8_t> * pl_r = slot.data + 1 * G::kPlaneVecs;

        const int in_h_total = (a.in_h_total > 0) ? a.in_h_total : kH;
        for (int ly = r0; ly < r1; ly++) {
            const int iy = a.in_y_offset + y_start + ly - 1;
            const int dst_off = top_end + (ly - 1) * G::kRq;
            if (iy < 0) {
                for (int v = G::kTopQRem; v < top_end; v++) {
                    pl_l[v] = pad;
                    pl_r[v] = pad;
                }
                fill_zcc_top_border<G>(s_ic, pad, slot.data + G::kTopBorderOffsetVecs);
            } else if (iy >= in_h_total) {
                for (int v = bot_start; v < plane_vecs; v++) {
                    pl_l[v] = pad;
                    pl_r[v] = pad;
                }
                fill_zcc_bot_border<G>(s_ic, band_q0, pad, slot.data + G::kBotBorderOffsetVecs);
            } else {
                cnn::shift_row_run_lr_exact<G::kRq>(s_ic + static_cast<size_t>(iy) * G::kRq, 0, G::kRq, pad, pattern0,
                                                    zero, mask0, pl_l + dst_off, pl_r + dst_off);
            }
        }
    }
};

template <class Uses, int kH, int kW, int kCb, class WStream, int kBandH = kH>
struct StreamedHmxGrouped3x3SingleBase {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    using G = Dense3x3SingleGeom<kH, kW, 1, kBandH>;

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Dense3x3SingleSlot<kH, kW, 1, kBandH>> slot,
                                            schedule::Streamed<WStream> w) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int slice = (G::kBands == 1) ? unit.index : scalar::fast_div<G::kBands>(unit.index);
        const int band = (G::kBands == 1) ? 0 : (unit.index - slice * G::kBands);
        const int bi = (a.batch == 1) ? 0 : scalar::fast_div<kCb>(slice);
        const int cb = (a.batch == 1) ? slice : (slice - bi * kCb);
        const int y_start = band * kBandH;
        const int in_h_total = (a.in_h_total > 0) ? a.in_h_total : kH;
        const bool top_oob = (a.in_y_offset + y_start == 0);
        const bool bot_oob = (a.in_y_offset + y_start + kBandH >= in_h_total);
        const int band_q0 = (a.in_y_offset + y_start) * G::kRq;
        const uint8_t * src_band = a.template read<SrcPort>() + a.src_cb_off +
                                   (a.src_tile_off + static_cast<size_t>(band_q0 >> 4)) * kTileBytes +
                                   static_cast<size_t>(bi) * a.src_img_bytes + static_cast<size_t>(cb) * a.src_cb_bytes;
        const cnn::Dense3x3ZccBases bases =
            make_zcc_bases<G>(reinterpret_cast<const uint8_t *>(slot.data), src_band, 0, 1, top_oob, bot_oob);
        const uint8_t * w_col = w.data + a.stream_w_off + static_cast<size_t>(cb) * G::kColB;
        const uint8_t * bias = w.data + a.stream_b_off + static_cast<size_t>(cb) * kBiasBytes;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                        static_cast<size_t>(cb) * a.dst_cb_bytes +
                        (a.dst_tile_off + static_cast<size_t>(band) * G::kOutTiles) * kTileBytes;
        cnn::multiply_dense_3x3_zcc_dual_tile_1cb_saturated<G::kTopQRem, G::kBotQRem, G::kPadTopTiles, G::kBotOobStart>(
            bases, w_col, bias, dst, G::kOutTiles);
    }
};

template <class Uses, int kH, int kW, int kCb, class WStream, int kBandH = kH>
struct StreamedHmxGrouped3x3SinglePlainStage : StreamedHmxGrouped3x3SingleBase<Uses, kH, kW, kCb, WStream, kBandH> {
    using Base = StreamedHmxGrouped3x3SingleBase<Uses, kH, kW, kCb, WStream, kBandH>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Dense3x3SingleSlot<kH, kW, 1, kBandH>> slot,
                    schedule::Streamed<WStream> w) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kH, int kW, int kCb, class WStream, int kBandH = kH>
struct StreamedHmxGrouped3x3SingleActStage : StreamedHmxGrouped3x3SingleBase<Uses, kH, kW, kCb, WStream, kBandH> {
    using Base = StreamedHmxGrouped3x3SingleBase<Uses, kH, kW, kCb, WStream, kBandH>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Dense3x3SingleSlot<kH, kW, 1, kBandH>> slot,
                    schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, w);
    }
};

template <class Uses, int kH, int kW, int kCb, ActMode kAct, int kBandH = kH>
struct ActGrouped3x3SingleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using G = Dense3x3SingleGeom<kH, kW, 1, kBandH>;
    static constexpr int kVecs = G::kOutTiles * kVecsPerTile;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int slice = (G::kBands == 1) ? unit.index : scalar::fast_div<G::kBands>(unit.index);
        const int band = (G::kBands == 1) ? 0 : (unit.index - slice * G::kBands);
        const int bi = (a.batch == 1) ? 0 : scalar::fast_div<kCb>(slice);
        const int cb = (a.batch == 1) ? slice : (slice - bi * kCb);
        const int lo = kVecs * part.index / kParts;
        const int hi = kVecs * (part.index + 1) / kParts;
        if (lo >= hi) return;
        Vector<uint8_t> * plane =
            vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                            static_cast<size_t>(cb) * a.dst_cb_bytes +
                            (a.dst_tile_off + static_cast<size_t>(band) * G::kOutTiles) * kTileBytes);
        apply_act_cb<kAct>(a.conv.aux, plane, cb, lo, hi);
    }
};

template <int kH, int kCb, int kBandH = kH>
struct Grouped3x3SingleUnits {
    static constexpr int kBands = kH / kBandH;
    static int units(const Conv3x3Args & a) { return a.batch * kCb * kBands; }
};

}
