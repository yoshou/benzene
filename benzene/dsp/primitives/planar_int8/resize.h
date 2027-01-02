#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::planar_int8 {

struct Upsample2xArgs {
    int batch = 1;
    size_t src_cb_bytes = 0;
    size_t src_img_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_img_bytes = 0;
    size_t dst_cb_off = 0;
    size_t src_cb_off = 0;
};

template <bool kUpdate = false>
using Upsample2xPlaced = UnaryUses<Upsample2xArgs, kUpdate>;
using Upsample2xUses = Upsample2xPlaced<false>;

struct OneUpsampleUnit {
    static int units(const Upsample2xArgs &) { return 1; }
};

template <class Uses, int kInH, int kInW, int kCb>
struct Upsample2xStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutW = 2 * kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int total_rows = a.batch * kCb * kInH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;
        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kInH>(r);
            const int y_start = r - slice * kInH;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kInH, y_start + (r1 - r));
            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes +
                                static_cast<size_t>(bi) * a.src_img_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes +
                                static_cast<size_t>(bi) * a.dst_img_bytes);
            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * sr = src + static_cast<size_t>(y) * kInRq;
                Vector<uint8_t> * dr0 = dst + static_cast<size_t>(2 * y) * kOutRq;
                Vector<uint8_t> * dr1 = dst + static_cast<size_t>(2 * y + 1) * kOutRq;
                for (int q = 0; q < kInRq; q++) {
                    const VectorPair<uint8_t> dup = vector::interleave(sr[q], sr[q]);
                    const VectorPair<uint32_t> w_ev_od = vector::deinterleave(vector::reinterpret<uint32_t>(dup.high()),
                                                                              vector::reinterpret<uint32_t>(dup.low()));
                    const Vector<uint8_t> q_lo = vector::reinterpret<uint8_t>(w_ev_od.low());
                    const Vector<uint8_t> q_hi = vector::reinterpret<uint8_t>(w_ev_od.high());
                    dr0[2 * q + 0] = q_lo;
                    dr1[2 * q + 0] = q_lo;
                    if (2 * q + 1 < kOutRq) {
                        dr0[2 * q + 1] = q_hi;
                        dr1[2 * q + 1] = q_hi;
                    }
                }
            }
            r += (y_end - y_start);
        }
    }
};

template <class Uses, int kInH, int kInW, int kCb>
struct Bilinear2xStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutW = 2 * kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kLastLane = ((kInW & 3) == 0) ? 3 : ((kInW & 3) - 1);
    static constexpr uint32_t kKeepCurRight =
        (kLastLane == 0) ? 0xffffffffu
                         : ((kLastLane == 1) ? 0xffffff00u : ((kLastLane == 2) ? 0xffff0000u : 0xff000000u));

    [[gnu::always_inline]] static Vector<uint8_t> left_shifted(const Vector<uint8_t> * row, int q,
                                                               Vector<uint8_t> cur) {
        if (q == 0) {
            const Vector<uint32_t> cu = vector::reinterpret<uint32_t>(cur);
            return vector::reinterpret<uint8_t>((cu & 0x000000ffu) | ((cu << 8) & 0xffffff00u));
        }
        return shift_merge_bytes(row[q - 1], 24, cur, 8);
    }

    [[gnu::always_inline]] static Vector<uint8_t> right_shifted(const Vector<uint8_t> * row, int q,
                                                                Vector<uint8_t> cur) {
        if (q + 1 == kInRq) {
            if constexpr (kLastLane == 0) {
                return cur;
            } else {
                const Vector<uint32_t> cu = vector::reinterpret<uint32_t>(cur);
                return vector::reinterpret<uint8_t>((cu & kKeepCurRight) | ((cu >> 8) & ~kKeepCurRight));
            }
        }
        return shift_merge_bytes(cur, 8, row[q + 1], 24);
    }

    [[gnu::always_inline]] static Vector<uint8_t> blend9331(Vector<uint8_t> a, Vector<uint8_t> b, Vector<uint8_t> c,
                                                            Vector<uint8_t> d, Vector<uint8_t> v9, Vector<uint8_t> v3,
                                                            Vector<uint8_t> v1, Vector<uint8_t> v4) {
        VectorPair<uint16_t> p = vector::multiply_widening(a, v9);
        p = vector::multiply_accumulate_widening(p, b, v3);
        p = vector::multiply_accumulate_widening(p, c, v3);
        p = vector::multiply_accumulate_widening(p, d, v1);
        return vector::pack_shift_right_round_saturate(p, v4);
    }

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int total_rows = a.batch * kCb * kInH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const Vector<uint8_t> v9 = Vector<uint8_t>::splat(9);
        const Vector<uint8_t> v3 = Vector<uint8_t>::splat(3);
        const Vector<uint8_t> v1 = Vector<uint8_t>::splat(1);
        const Vector<uint8_t> v4 = Vector<uint8_t>::splat(4);

        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kInH>(r);
            const int y_start = r - slice * kInH;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kInH, y_start + (r1 - r));
            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes +
                                static_cast<size_t>(bi) * a.src_img_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes +
                                static_cast<size_t>(bi) * a.dst_img_bytes);

            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * rp = src + static_cast<size_t>((y > 0) ? (y - 1) : 0) * kInRq;
                const Vector<uint8_t> * rc = src + static_cast<size_t>(y) * kInRq;
                const Vector<uint8_t> * rn = src + static_cast<size_t>((y + 1 < kInH) ? (y + 1) : (kInH - 1)) * kInRq;
                Vector<uint8_t> * dr0 = dst + static_cast<size_t>(2 * y) * kOutRq;
                Vector<uint8_t> * dr1 = dst + static_cast<size_t>(2 * y + 1) * kOutRq;

                for (int q = 0; q < kInRq; q++) {
                    const Vector<uint8_t> c = rc[q];
                    const Vector<uint8_t> cl = left_shifted(rc, q, c);
                    const Vector<uint8_t> cr = right_shifted(rc, q, c);

                    const Vector<uint8_t> p = rp[q];
                    const Vector<uint8_t> pl = left_shifted(rp, q, p);
                    const Vector<uint8_t> pr = right_shifted(rp, q, p);
                    const Vector<uint8_t> top_ev = blend9331(c, cl, p, pl, v9, v3, v1, v4);
                    const Vector<uint8_t> top_od = blend9331(c, cr, p, pr, v9, v3, v1, v4);
                    const VectorPair<uint8_t> top_i = vector::interleave(top_od, top_ev);
                    const VectorPair<uint32_t> top_q = vector::deinterleave(vector::reinterpret<uint32_t>(top_i.high()),
                                                                            vector::reinterpret<uint32_t>(top_i.low()));
                    dr0[2 * q + 0] = vector::reinterpret<uint8_t>(top_q.low());
                    if (2 * q + 1 < kOutRq) dr0[2 * q + 1] = vector::reinterpret<uint8_t>(top_q.high());

                    const Vector<uint8_t> n = rn[q];
                    const Vector<uint8_t> nl = left_shifted(rn, q, n);
                    const Vector<uint8_t> nr = right_shifted(rn, q, n);
                    const Vector<uint8_t> bot_ev = blend9331(c, cl, n, nl, v9, v3, v1, v4);
                    const Vector<uint8_t> bot_od = blend9331(c, cr, n, nr, v9, v3, v1, v4);
                    const VectorPair<uint8_t> bot_i = vector::interleave(bot_od, bot_ev);
                    const VectorPair<uint32_t> bot_q = vector::deinterleave(vector::reinterpret<uint32_t>(bot_i.high()),
                                                                            vector::reinterpret<uint32_t>(bot_i.low()));
                    dr1[2 * q + 0] = vector::reinterpret<uint8_t>(bot_q.low());
                    if (2 * q + 1 < kOutRq) dr1[2 * q + 1] = vector::reinterpret<uint8_t>(bot_q.high());
                }
            }
            r += (y_end - y_start);
        }
    }
};

template <class Uses, int kInH, int kInW, int kOutCb>
struct DepthToSpace2xStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutW = 2 * kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int total_rows = a.batch * kOutCb * kInH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;
        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kInH>(r);
            const int y_start = r - slice * kInH;
            const int bi = scalar::fast_div<kOutCb>(slice);
            const int cb = slice - bi * kOutCb;
            const int y_end = std::min(kInH, y_start + (r1 - r));
            const uint8_t * s_base =
                a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.src_img_bytes;
            const Vector<uint8_t> * s00 =
                vector::vectors(s_base + static_cast<size_t>(0 * kOutCb + cb) * a.src_cb_bytes);
            const Vector<uint8_t> * s01 =
                vector::vectors(s_base + static_cast<size_t>(1 * kOutCb + cb) * a.src_cb_bytes);
            const Vector<uint8_t> * s10 =
                vector::vectors(s_base + static_cast<size_t>(2 * kOutCb + cb) * a.src_cb_bytes);
            const Vector<uint8_t> * s11 =
                vector::vectors(s_base + static_cast<size_t>(3 * kOutCb + cb) * a.src_cb_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes +
                                static_cast<size_t>(bi) * a.dst_img_bytes);
            for (int y = y_start; y < y_end; y++) {
                const size_t ro = static_cast<size_t>(y) * kInRq;
                const Vector<uint8_t> * __restrict r00 = s00 + ro;
                const Vector<uint8_t> * __restrict r01 = s01 + ro;
                const Vector<uint8_t> * __restrict r10 = s10 + ro;
                const Vector<uint8_t> * __restrict r11 = s11 + ro;
                Vector<uint8_t> * __restrict dr0 = dst + static_cast<size_t>(2 * y) * kOutRq;
                Vector<uint8_t> * __restrict dr1 = dst + static_cast<size_t>(2 * y + 1) * kOutRq;
                constexpr int kFullQ = kOutRq / 2;
                int q = 0;
                for (; q + 1 < kFullQ; q += 2) {
                    const Vector<uint8_t> a00 = r00[q + 0], a01 = r01[q + 0];
                    const Vector<uint8_t> a10 = r10[q + 0], a11 = r11[q + 0];
                    const Vector<uint8_t> b00 = r00[q + 1], b01 = r01[q + 1];
                    const Vector<uint8_t> b10 = r10[q + 1], b11 = r11[q + 1];
                    const VectorPair<uint8_t> p0 = vector::interleave(a01, a00);
                    const VectorPair<uint8_t> p1 = vector::interleave(a11, a10);
                    const VectorPair<uint8_t> p2 = vector::interleave(b01, b00);
                    const VectorPair<uint8_t> p3 = vector::interleave(b11, b10);
                    const VectorPair<uint32_t> q0 = vector::deinterleave(vector::reinterpret<uint32_t>(p0.high()),
                                                                         vector::reinterpret<uint32_t>(p0.low()));
                    const VectorPair<uint32_t> q1 = vector::deinterleave(vector::reinterpret<uint32_t>(p1.high()),
                                                                         vector::reinterpret<uint32_t>(p1.low()));
                    const VectorPair<uint32_t> q2 = vector::deinterleave(vector::reinterpret<uint32_t>(p2.high()),
                                                                         vector::reinterpret<uint32_t>(p2.low()));
                    const VectorPair<uint32_t> q3 = vector::deinterleave(vector::reinterpret<uint32_t>(p3.high()),
                                                                         vector::reinterpret<uint32_t>(p3.low()));
                    dr0[2 * q + 0] = vector::reinterpret<uint8_t>(q0.low());
                    dr0[2 * q + 1] = vector::reinterpret<uint8_t>(q0.high());
                    dr1[2 * q + 0] = vector::reinterpret<uint8_t>(q1.low());
                    dr1[2 * q + 1] = vector::reinterpret<uint8_t>(q1.high());
                    dr0[2 * q + 2] = vector::reinterpret<uint8_t>(q2.low());
                    dr0[2 * q + 3] = vector::reinterpret<uint8_t>(q2.high());
                    dr1[2 * q + 2] = vector::reinterpret<uint8_t>(q3.low());
                    dr1[2 * q + 3] = vector::reinterpret<uint8_t>(q3.high());
                }
                for (; q < kInRq; q++) {
                    const VectorPair<uint8_t> p0 = vector::interleave(r01[q], r00[q]);
                    const VectorPair<uint8_t> p1 = vector::interleave(r11[q], r10[q]);
                    const VectorPair<uint32_t> q0 = vector::deinterleave(vector::reinterpret<uint32_t>(p0.high()),
                                                                         vector::reinterpret<uint32_t>(p0.low()));
                    const VectorPair<uint32_t> q1 = vector::deinterleave(vector::reinterpret<uint32_t>(p1.high()),
                                                                         vector::reinterpret<uint32_t>(p1.low()));
                    dr0[2 * q + 0] = vector::reinterpret<uint8_t>(q0.low());
                    if (2 * q + 1 < kOutRq) dr0[2 * q + 1] = vector::reinterpret<uint8_t>(q0.high());
                    dr1[2 * q + 0] = vector::reinterpret<uint8_t>(q1.low());
                    if (2 * q + 1 < kOutRq) dr1[2 * q + 1] = vector::reinterpret<uint8_t>(q1.high());
                }
            }
            r += (y_end - y_start);
        }
    }
};

template <class Uses, int kInH, int kInW, int kInCb>
struct SpaceToDepth2xStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert((kInH & 1) == 0 && (kInW & 1) == 0);
    static constexpr int kOutH = kInH / 2;
    static constexpr int kOutW = kInW / 2;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutRq = quads_per_row(kOutW);

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int total_rows = a.batch * kInCb * kOutH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kOutH>(r);
            const int y_start = r - slice * kOutH;
            const int bi = scalar::fast_div<kInCb>(slice);
            const int cb = slice - bi * kInCb;
            const int y_end = std::min(kOutH, y_start + (r1 - r));
            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes +
                                static_cast<size_t>(bi) * a.src_img_bytes);
            uint8_t * d_base = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes;
            Vector<uint8_t> * d00 = vector::vectors(d_base + static_cast<size_t>(0 * kInCb + cb) * a.dst_cb_bytes);
            Vector<uint8_t> * d01 = vector::vectors(d_base + static_cast<size_t>(1 * kInCb + cb) * a.dst_cb_bytes);
            Vector<uint8_t> * d10 = vector::vectors(d_base + static_cast<size_t>(2 * kInCb + cb) * a.dst_cb_bytes);
            Vector<uint8_t> * d11 = vector::vectors(d_base + static_cast<size_t>(3 * kInCb + cb) * a.dst_cb_bytes);
            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * sr0 = src + static_cast<size_t>(2 * y) * kInRq;
                const Vector<uint8_t> * sr1 = src + static_cast<size_t>(2 * y + 1) * kInRq;
                const size_t ro = static_cast<size_t>(y) * kOutRq;
                for (int q = 0; q < kOutRq; q++) {
                    const Vector<uint8_t> a0 = cnn::load_quad_clamped<kInW>(sr0, 2 * q, zero);
                    const Vector<uint8_t> a1 = cnn::load_quad_clamped<kInW>(sr0, 2 * q + 1, zero);
                    const Vector<uint8_t> ev0 =
                        vector::pack_low_halves(vector::reinterpret<uint16_t>(a1), vector::reinterpret<uint16_t>(a0));
                    const Vector<uint8_t> od0 =
                        vector::pack_high_halves(vector::reinterpret<uint16_t>(a1), vector::reinterpret<uint16_t>(a0));
                    d00[ro + q] =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(ev0)));
                    d01[ro + q] =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(od0)));

                    const Vector<uint8_t> b0 = cnn::load_quad_clamped<kInW>(sr1, 2 * q, zero);
                    const Vector<uint8_t> b1 = cnn::load_quad_clamped<kInW>(sr1, 2 * q + 1, zero);
                    const Vector<uint8_t> ev1 =
                        vector::pack_low_halves(vector::reinterpret<uint16_t>(b1), vector::reinterpret<uint16_t>(b0));
                    const Vector<uint8_t> od1 =
                        vector::pack_high_halves(vector::reinterpret<uint16_t>(b1), vector::reinterpret<uint16_t>(b0));
                    d10[ro + q] =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(ev1)));
                    d11[ro + q] =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(od1)));
                }
            }
            r += (y_end - y_start);
        }
    }
};

}
