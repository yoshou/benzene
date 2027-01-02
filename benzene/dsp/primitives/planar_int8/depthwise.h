#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/conv1x1.h"
#include "dsp/primitives/planar_int8/conv3x3.h"
#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/lut.h"

namespace benzene::primitives::planar_int8 {

struct DwArgs {
    DwRef dw{};
    int batch = 1;
    size_t cb_bytes = 0;
    size_t img_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_img_bytes = 0;
};

template <bool kUpdate = false>
using DwPlaced = UnaryUses<DwArgs, kUpdate>;
using DwUses = DwPlaced<false>;

struct OneDwUnit {
    static int units(const DwArgs &) { return 1; }
};

[[gnu::always_inline]] inline Vector<uint8_t> make_dw_t4_perm(Vector<uint8_t> cur, Vector<uint8_t> nxt) {
    return vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
        vector::reinterpret<int16_t>(nxt), vector::reinterpret<int16_t>(vector::slide_down_immediate<2>(cur, cur))));
}

[[gnu::noinline]] inline void dw_linear_epilogue(const Vector<int32_t> (*__restrict acc_buf)[4], int cnt,
                                                 const uint8_t * __restrict pp, Vector<uint8_t> * __restrict dst) {
    const Vector<float> s_out = vector::load(reinterpret_cast<const float *>(pp + 0));
    const Vector<float> b_out = vector::load(reinterpret_cast<const float *>(pp + 128));
    for (int i = 0; i < cnt; i++) {
        const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(acc_buf[i][0]) * s_out + b_out);
        const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(acc_buf[i][1]) * s_out + b_out);
        const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(acc_buf[i][2]) * s_out + b_out);
        const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(acc_buf[i][3]) * s_out + b_out);
        const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                       vector::pack_to_int16_saturating(i1, i0));
        dst[i] = vector::interleave_halves(vector::interleave_halves(q0123));
    }
}

[[gnu::noinline]] inline void dw5x5_silu_epilogue(const Vector<int32_t> (*__restrict acc_buf)[4], int cnt,
                                                  const uint8_t * __restrict pp, Vector<uint8_t> t0,
                                                  Vector<uint8_t> v127, Vector<uint8_t> * __restrict dst) {
    const Vector<float> s_idx = vector::load_unaligned(reinterpret_cast<const float *>(pp + 0));
    const Vector<float> b_idx = vector::load_unaligned(reinterpret_cast<const float *>(pp + 128));
    const Vector<float> s_out = vector::load_unaligned(reinterpret_cast<const float *>(pp + 256));
    const Vector<float> b_out = vector::load_unaligned(reinterpret_cast<const float *>(pp + 384));
    const Vector<_Float16> z_post_hf = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 512));

    for (int i = 0; i < cnt; i++) {
        const Vector<float> f0 = vector::to_float(acc_buf[i][0]);
        const Vector<float> f1 = vector::to_float(acc_buf[i][1]);
        const Vector<float> f2 = vector::to_float(acc_buf[i][2]);
        const Vector<float> f3 = vector::to_float(acc_buf[i][3]);

        const Vector<int32_t> i0 = vector::truncate_to_int32(f0 * s_idx + b_idx);
        const Vector<int32_t> i1 = vector::truncate_to_int32(f1 * s_idx + b_idx);
        const Vector<int32_t> i2 = vector::truncate_to_int32(f2 * s_idx + b_idx);
        const Vector<int32_t> i3 = vector::truncate_to_int32(f3 * s_idx + b_idx);

        const Vector<uint8_t> idx_0123 =
            vector::min(vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                         vector::pack_to_int16_saturating(i1, i0)),
                        v127);

        const Vector<_Float16> x01 = vector::to_float16(f0 * s_out + b_out, f1 * s_out + b_out);
        const Vector<_Float16> x23 = vector::to_float16(f2 * s_out + b_out, f3 * s_out + b_out);

        const Vector<uint8_t> sig = vector::lookup_u7_table(idx_0123, t0);
        const VectorPair<uint16_t> sw = vector::widen(sig);
        const Vector<_Float16> y01 = x01 * vector::to_float16(vector::reinterpret<int16_t>(sw.low())) + z_post_hf;
        const Vector<_Float16> y23 = x23 * vector::to_float16(vector::reinterpret<int16_t>(sw.high())) + z_post_hf;

        const Vector<uint8_t> q0123 =
            vector::pack_to_uint8_saturating(vector::round_to_int16(y23), vector::round_to_int16(y01));
        dst[i] = vector::interleave_halves(vector::interleave_halves(q0123));
    }
}

template <ActMode kMode>
[[gnu::noinline]] inline void dw5x5_vlut_epilogue(const Vector<int32_t> (*__restrict acc_buf)[4], int cnt,
                                                  const uint8_t * __restrict pp, Vector<uint8_t> * __restrict dst) {
    static_assert(kMode == ActMode::kG32U8 || kMode == ActMode::kG16U7 || kMode == ActMode::kG32U7);
    const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(pp + 0));
    const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(pp + 128));
    const Vector<uint8_t> t0 = vector::load(pp + 256);
    const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);

    if constexpr (kMode == ActMode::kG32U7) {
        for (int i = 0; i < cnt; i++) {
            const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(acc_buf[i][0]) * s_pre + b_pre);
            const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(acc_buf[i][1]) * s_pre + b_pre);
            const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(acc_buf[i][2]) * s_pre + b_pre);
            const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(acc_buf[i][3]) * s_pre + b_pre);
            const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                           vector::pack_to_int16_saturating(i1, i0));
            const Vector<uint8_t> q_nat = vector::interleave_halves(vector::interleave_halves(q0123));
            dst[i] = vector::lookup_u7_table(vector::min(q_nat, v127), t0);
        }
        return;
    }

    const Vector<uint8_t> t1 = vector::load(pp + 384);
    const Mask m64 = Mask::first_bytes(64);
    for (int i = 0; i < cnt; i++) {
        const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(acc_buf[i][0]) * s_pre + b_pre);
        const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(acc_buf[i][1]) * s_pre + b_pre);
        const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(acc_buf[i][2]) * s_pre + b_pre);
        const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(acc_buf[i][3]) * s_pre + b_pre);
        const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                       vector::pack_to_int16_saturating(i1, i0));
        const Vector<uint8_t> q_nat = vector::interleave_halves(vector::interleave_halves(q0123));
        if constexpr (kMode == ActMode::kG32U8) {
            dst[i] = vector::lookup_u8_table(q_nat, t0, t1);
        } else {
            const Vector<uint8_t> idx = vector::min(q_nat, v127);
            dst[i] = vector::select(m64, vector::lookup_u7_table(idx, t0), vector::lookup_u7_table(idx, t1));
        }
    }
}

template <ActMode kMode>
constexpr size_t kDwParamsCbBytes =
    (kMode == ActMode::kNone)
        ? kDwParamsLinearCbBytes
        : ((kMode == ActMode::kPc) ? kDwParamsPcCbBytes
                                   : ((kMode == ActMode::kG32U7) ? kDwParamsG32U7CbBytes : kDwParamsLutCbBytes));

template <ActMode kMode>
[[gnu::always_inline]] inline void load_dw_params_local(const uint8_t * params_base, int cb, uint8_t * p_local) {
    const Vector<uint8_t> * pv = vector::vectors(params_base + static_cast<size_t>(cb) * kDwParamsCbBytes<kMode>);
    Vector<uint8_t> * pd = vector::vectors(p_local);
    if constexpr (kMode == ActMode::kNone) {
        pd[0] = pv[0];
        pd[1] = pv[1];
    } else if constexpr (kMode == ActMode::kPc) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 5; k++) pd[k] = pv[k];
    } else if constexpr (kMode == ActMode::kG32U7) {
        pd[0] = pv[0];
        pd[1] = pv[1];
        pd[2] = vector::interleave_halves(pv[2]);
    } else {
        pd[0] = pv[0];
        pd[1] = pv[1];
        pd[2] = vector::interleave_halves(pv[2]);
        pd[3] = vector::interleave_halves(pv[3]);
    }
}

template <ActMode kMode>
[[gnu::always_inline]] inline void run_dw_epilogue(const Vector<int32_t> (*acc_buf)[4], int cnt,
                                                   const uint8_t * p_local, Vector<uint8_t> * dst_out) {
    if constexpr (kMode == ActMode::kNone) {
        dw_linear_epilogue(acc_buf, cnt, p_local, dst_out);
    } else if constexpr (kMode == ActMode::kPc) {
        const Vector<uint8_t> t0 = vector::interleave_halves(vector::load(vector::kSigmoidLut128));
        const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);
        dw5x5_silu_epilogue(acc_buf, cnt, p_local, t0, v127, dst_out);
    } else {
        dw5x5_vlut_epilogue<kMode>(acc_buf, cnt, p_local, dst_out);
    }
}

template <ActMode kMode>
[[gnu::noinline]] inline void dw3x3_s1_interior_vlut(const Vector<uint8_t> * const rows[3], int xq0, int cnt,
                                                     const Vector<int8_t> * __restrict wv,
                                                     const uint8_t * __restrict pp, Vector<uint8_t> * __restrict dst) {
    static_assert(kMode == ActMode::kG32U7 || kMode == ActMode::kG16U7 || kMode == ActMode::kG32U8);
    if (cnt <= 0) return;
    const Vector<uint8_t> * __restrict r0 = rows[0] + xq0;
    const Vector<uint8_t> * __restrict r1 = rows[1] + xq0;
    const Vector<uint8_t> * __restrict r2 = rows[2] + xq0;

    const Vector<int8_t> w0 = wv[0];
    const Vector<int8_t> w1 = wv[1];
    const Vector<int8_t> w2 = wv[2];

    Vector<uint8_t> p0 = r0[-1], c0 = r0[0];
    Vector<uint8_t> p1 = r1[-1], c1 = r1[0];
    Vector<uint8_t> p2 = r2[-1], c2 = r2[0];

    auto do_row = [](const Vector<uint8_t> * __restrict rp, int i, Vector<int8_t> w, Vector<uint8_t> & prev,
                     Vector<uint8_t> & cur, Vector<int32_t> & a0, Vector<int32_t> & a1, Vector<int32_t> & a2,
                     Vector<int32_t> & a3) __attribute__((always_inline)) {
        const Vector<uint8_t> nxt = rp[i + 1];
        a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(prev, 24, cur, 8), w);
        a1 = vector::dot_product_accumulate(a1, cur, w);
        // Weight byte 3 is packed as 0, so pixel 2 only reads bytes [1, 2, 3] of cur.
        a2 = vector::dot_product_accumulate(a2, vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(cur) >> 8),
                                            w);
        a3 = vector::dot_product_accumulate(a3, shift_merge_bytes(cur, 16, nxt, 16), w);
        prev = cur;
        cur = nxt;
    };

    Vector<int32_t> pa0 = Vector<int32_t>::zero();
    Vector<int32_t> pa1 = Vector<int32_t>::zero();
    Vector<int32_t> pa2 = Vector<int32_t>::zero();
    Vector<int32_t> pa3 = Vector<int32_t>::zero();
    do_row(r0, 0, w0, p0, c0, pa0, pa1, pa2, pa3);
    do_row(r1, 0, w1, p1, c1, pa0, pa1, pa2, pa3);
    do_row(r2, 0, w2, p2, c2, pa0, pa1, pa2, pa3);

    const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);
    const Mask m64 = Mask::first_bytes(64);
    const Vector<float> s_pre_h = vector::load(reinterpret_cast<const float *>(pp + 0));
    const Vector<float> b_pre_h = vector::load(reinterpret_cast<const float *>(pp + 128));
    const Vector<uint8_t> t0_h = vector::load(pp + 256);

#pragma clang loop unroll(disable)
    for (int i = 1; i < cnt; i++) {
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();

        const uint8_t * p_dyn = pp;
        if constexpr (kMode != ActMode::kG32U7) vector::pin_pointer(p_dyn);

        const Vector<float> s_pre =
            (kMode == ActMode::kG32U7) ? s_pre_h : vector::load(reinterpret_cast<const float *>(p_dyn + 0));
        const Vector<float> b_pre =
            (kMode == ActMode::kG32U7) ? b_pre_h : vector::load(reinterpret_cast<const float *>(p_dyn + 128));
        const Vector<float> s0 = vector::to_float(pa0) * s_pre + b_pre;
        const Vector<float> s1 = vector::to_float(pa1) * s_pre + b_pre;
        do_row(r0, i, w0, p0, c0, a0, a1, a2, a3);

        const Vector<float> s2 = vector::to_float(pa2) * s_pre + b_pre;
        const Vector<float> s3 = vector::to_float(pa3) * s_pre + b_pre;
        const Vector<int32_t> i0 = vector::truncate_to_int32(s0);
        const Vector<int32_t> i1 = vector::truncate_to_int32(s1);
        const Vector<int32_t> i2 = vector::truncate_to_int32(s2);
        const Vector<int32_t> i3 = vector::truncate_to_int32(s3);
        const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                       vector::pack_to_int16_saturating(i1, i0));
        const Vector<uint8_t> q_nat = vector::interleave_halves(vector::interleave_halves(q0123));
        do_row(r1, i, w1, p1, c1, a0, a1, a2, a3);

        const Vector<uint8_t> t0 = (kMode == ActMode::kG32U7) ? t0_h : vector::load(p_dyn + 256);
        if constexpr (kMode == ActMode::kG32U7) {
            const Vector<uint8_t> out_v = vector::lookup_u7_table(vector::min(q_nat, v127), t0);
            do_row(r2, i, w2, p2, c2, a0, a1, a2, a3);
            dst[i - 1] = out_v;
        } else if constexpr (kMode == ActMode::kG32U8) {
            Vector<uint8_t> rl = vector::lookup_u7_table(q_nat, t0);
            do_row(r2, i, w2, p2, c2, a0, a1, a2, a3);
            const Vector<uint8_t> t1 = vector::load(p_dyn + 384);
            rl = vector::lookup_table32_or<4>(rl, q_nat, t1);
            rl = vector::lookup_table32_or<5>(rl, q_nat, t1);
            rl = vector::lookup_table32_or<6>(rl, q_nat, t1);
            rl = vector::lookup_table32_or<7>(rl, q_nat, t1);
            dst[i - 1] = rl;
        } else {
            const Vector<uint8_t> idx = vector::min(q_nat, v127);
            const Vector<uint8_t> lo = vector::lookup_u7_table(idx, t0);
            do_row(r2, i, w2, p2, c2, a0, a1, a2, a3);
            const Vector<uint8_t> t1 = vector::load(p_dyn + 384);
            dst[i - 1] = vector::select(m64, lo, vector::lookup_u7_table(idx, t1));
        }

        pa0 = a0;
        pa1 = a1;
        pa2 = a2;
        pa3 = a3;
    }

    {
        const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(pp + 0));
        const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(pp + 128));
        const Vector<uint8_t> t0 = vector::load(pp + 256);
        const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(pa0) * s_pre + b_pre);
        const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(pa1) * s_pre + b_pre);
        const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(pa2) * s_pre + b_pre);
        const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(pa3) * s_pre + b_pre);
        const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                       vector::pack_to_int16_saturating(i1, i0));
        const Vector<uint8_t> q_nat = vector::interleave_halves(vector::interleave_halves(q0123));
        if constexpr (kMode == ActMode::kG32U7) {
            dst[cnt - 1] = vector::lookup_u7_table(vector::min(q_nat, v127), t0);
        } else if constexpr (kMode == ActMode::kG32U8) {
            dst[cnt - 1] = vector::lookup_u8_table(q_nat, t0, vector::load(pp + 384));
        } else {
            const Vector<uint8_t> idx = vector::min(q_nat, v127);
            dst[cnt - 1] = vector::select(m64, vector::lookup_u7_table(idx, t0),
                                          vector::lookup_u7_table(idx, vector::load(pp + 384)));
        }
    }
}

[[gnu::noinline]] inline void dw3x3_s1_accum_interior(const Vector<uint8_t> * const rows[3], int xq0, int cnt,
                                                      const Vector<int8_t> * __restrict wv,
                                                      Vector<int32_t> (*__restrict acc_buf)[4]) {
    if (cnt <= 0) return;
    const Vector<uint8_t> * __restrict r0 = rows[0] + xq0;
    const Vector<uint8_t> * __restrict r1 = rows[1] + xq0;
    const Vector<uint8_t> * __restrict r2 = rows[2] + xq0;
    const Vector<int8_t> w0 = wv[0];
    const Vector<int8_t> w1 = wv[1];
    const Vector<int8_t> w2 = wv[2];

#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();
        auto do_row = [&](const Vector<uint8_t> * __restrict rp, Vector<int8_t> w) {
            const Vector<uint8_t> prev = rp[i - 1];
            const Vector<uint8_t> cur = rp[i];
            const Vector<uint8_t> nxt = rp[i + 1];
            a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(prev, 24, cur, 8), w);
            a1 = vector::dot_product_accumulate(a1, cur, w);
            a2 = vector::dot_product_accumulate(a2, shift_merge_bytes(cur, 8, nxt, 24), w);
            a3 = vector::dot_product_accumulate(a3, shift_merge_bytes(cur, 16, nxt, 16), w);
        };
        do_row(r0, w0);
        do_row(r1, w1);
        do_row(r2, w2);
        acc_buf[i][0] = a0;
        acc_buf[i][1] = a1;
        acc_buf[i][2] = a2;
        acc_buf[i][3] = a3;
    }
}

template <int kW>
[[gnu::noinline]] inline void dw3x3_s1_accum_border(const Vector<uint8_t> * const rows[3], int xq0, int cnt,
                                                    Vector<uint8_t> pad, const Vector<int8_t> * __restrict wv,
                                                    Vector<int32_t> (*__restrict acc_buf)[4]) {
    const Vector<int8_t> w0 = wv[0];
    const Vector<int8_t> w1 = wv[1];
    const Vector<int8_t> w2 = wv[2];
#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        const int xq = xq0 + i;
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();
        auto do_row = [&](const Vector<uint8_t> * rp, Vector<int8_t> w) {
            if (rp == nullptr) {
                a0 = vector::dot_product_accumulate(a0, pad, w);
                a1 = vector::dot_product_accumulate(a1, pad, w);
                a2 = vector::dot_product_accumulate(a2, pad, w);
                a3 = vector::dot_product_accumulate(a3, pad, w);
            } else {
                const Vector<uint8_t> prev = cnn::load_quad_clamped<kW>(rp, xq - 1, pad);
                const Vector<uint8_t> cur = cnn::load_quad_clamped<kW>(rp, xq, pad);
                const Vector<uint8_t> nxt = cnn::load_quad_clamped<kW>(rp, xq + 1, pad);
                a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(prev, 24, cur, 8), w);
                a1 = vector::dot_product_accumulate(a1, cur, w);
                a2 = vector::dot_product_accumulate(a2, shift_merge_bytes(cur, 8, nxt, 24), w);
                a3 = vector::dot_product_accumulate(a3, shift_merge_bytes(cur, 16, nxt, 16), w);
            }
        };
        do_row(rows[0], w0);
        do_row(rows[1], w1);
        do_row(rows[2], w2);
        acc_buf[i][0] = a0;
        acc_buf[i][1] = a1;
        acc_buf[i][2] = a2;
        acc_buf[i][3] = a3;
    }
}

template <int kW>
[[gnu::noinline]] inline void dw3x3_s2_accum(const Vector<uint8_t> * const rows[3], int oxq0, int cnt,
                                             Vector<uint8_t> pad, const Vector<int8_t> * __restrict wv,
                                             Vector<int32_t> (*__restrict acc_buf)[4]) {
    const Vector<int8_t> w0 = wv[0];
    const Vector<int8_t> w1 = wv[1];
    const Vector<int8_t> w2 = wv[2];
#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        const int iq = 2 * (oxq0 + i);
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();
        auto do_row = [&](const Vector<uint8_t> * rp, Vector<int8_t> w) {
            if (rp == nullptr) {
                a0 = vector::dot_product_accumulate(a0, pad, w);
                a1 = vector::dot_product_accumulate(a1, pad, w);
                a2 = vector::dot_product_accumulate(a2, pad, w);
                a3 = vector::dot_product_accumulate(a3, pad, w);
            } else {
                const Vector<uint8_t> prev = cnn::load_quad_clamped<kW>(rp, iq - 1, pad);
                const Vector<uint8_t> q0 = cnn::load_quad_clamped<kW>(rp, iq, pad);
                const Vector<uint8_t> q1 = cnn::load_quad_clamped<kW>(rp, iq + 1, pad);
                const Vector<uint8_t> nxt = cnn::load_quad_clamped<kW>(rp, iq + 2, pad);
                a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(prev, 24, q0, 8), w);
                a1 = vector::dot_product_accumulate(a1, shift_merge_bytes(q0, 8, q1, 24), w);
                a2 = vector::dot_product_accumulate(a2, shift_merge_bytes(q0, 24, q1, 8), w);
                a3 = vector::dot_product_accumulate(a3, shift_merge_bytes(q1, 8, nxt, 24), w);
            }
        };
        do_row(rows[0], w0);
        do_row(rows[1], w1);
        do_row(rows[2], w2);
        acc_buf[i][0] = a0;
        acc_buf[i][1] = a1;
        acc_buf[i][2] = a2;
        acc_buf[i][3] = a3;
    }
}

[[gnu::noinline]] inline void dw5x5_accum_interior(const Vector<uint8_t> * const rows[5], int xq0, int cnt,
                                                   const Vector<int8_t> * __restrict wv,
                                                   Vector<int32_t> (*__restrict acc_buf)[4]) {
    if (cnt <= 0) return;
    const Vector<uint8_t> * __restrict r0 = rows[0] + xq0;
    const Vector<uint8_t> * __restrict r1 = rows[1] + xq0;
    const Vector<uint8_t> * __restrict r2 = rows[2] + xq0;
    const Vector<uint8_t> * __restrict r3 = rows[3] + xq0;
    const Vector<uint8_t> * __restrict r4 = rows[4] + xq0;

    const Vector<int8_t> w0 = wv[0];
    const Vector<int8_t> w1 = wv[1];
    const Vector<int8_t> w2 = wv[2];
    const Vector<int8_t> w3 = wv[3];
    const Vector<int8_t> w4 = wv[4];

    Vector<uint8_t> t4_0 = make_dw_t4_perm(r0[-1], r0[0]);
    Vector<uint8_t> t4_1 = make_dw_t4_perm(r1[-1], r1[0]);
    Vector<uint8_t> t4_2 = make_dw_t4_perm(r2[-1], r2[0]);
    Vector<uint8_t> t4_3 = make_dw_t4_perm(r3[-1], r3[0]);
    Vector<uint8_t> t4_4 = make_dw_t4_perm(r4[-1], r4[0]);

#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();

        auto do_row = [&](const Vector<uint8_t> * __restrict rp, Vector<int8_t> w, Vector<uint8_t> & t4_reg) {
            const Vector<uint8_t> tap0 = t4_reg;
            const Vector<uint8_t> prev = rp[i - 1];
            const Vector<uint8_t> cur = rp[i];
            const Vector<uint8_t> nxt = rp[i + 1];
            const Vector<uint8_t> tap1 = shift_merge_bytes(prev, 24, cur, 8);
            const Vector<uint8_t> tap3 = shift_merge_bytes(cur, 8, nxt, 24);
            t4_reg = make_dw_t4_perm(cur, nxt);
            a0 = vector::dot_product_accumulate(a0, tap0, w);
            a1 = vector::dot_product_accumulate(a1, tap1, w);
            a2 = vector::dot_product_accumulate(a2, cur, w);
            a3 = vector::dot_product_accumulate(a3, tap3, w);
        };
        do_row(r0, w0, t4_0);
        do_row(r1, w1, t4_1);
        do_row(r2, w2, t4_2);
        do_row(r3, w3, t4_3);
        do_row(r4, w4, t4_4);

        const Vector<int8_t> * w_dyn = wv;
        vector::pin_pointer(w_dyn);
        const Vector<int8_t> w_col4 = w_dyn[5];
        const Vector<uint8_t> e01 = vector::interleave_even_lanes(t4_1, t4_0);
        const Vector<uint8_t> e23 = vector::interleave_even_lanes(t4_3, t4_2);
        const Vector<uint8_t> o01 = vector::interleave_odd_lanes(t4_1, t4_0);
        const Vector<uint8_t> o23 = vector::interleave_odd_lanes(t4_3, t4_2);
        const Vector<uint8_t> p0_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p2_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p1_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        const Vector<uint8_t> p3_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));

        a0 = vector::dot_product_accumulate(a0, p0_c4, w_col4);
        a1 = vector::dot_product_accumulate(a1, p1_c4, w_col4);
        a2 = vector::dot_product_accumulate(a2, p2_c4, w_col4);
        a3 = vector::dot_product_accumulate(a3, p3_c4, w_col4);

        acc_buf[i][0] = vector::dot_product_accumulate(a0, t4_4, w_dyn[6]);
        acc_buf[i][1] = vector::dot_product_accumulate(a1, t4_4, w_dyn[7]);
        acc_buf[i][2] = vector::dot_product_accumulate(a2, t4_4, w_dyn[8]);
        acc_buf[i][3] = vector::dot_product_accumulate(a3, t4_4, w_dyn[9]);
    }
}

template <ActMode kMode>
[[gnu::noinline]] inline void dw5x5_interior_vlut(const Vector<uint8_t> * const rows[5], int xq0, int cnt,
                                                  const Vector<int8_t> * __restrict wv, const uint8_t * __restrict pp,
                                                  Vector<uint8_t> * __restrict dst) {
    static_assert(kMode == ActMode::kG32U8 || kMode == ActMode::kG16U7);
    if (cnt <= 0) return;
    const Vector<uint8_t> * __restrict r0 = rows[0] + xq0;
    const Vector<uint8_t> * __restrict r1 = rows[1] + xq0;
    const Vector<uint8_t> * __restrict r2 = rows[2] + xq0;
    const Vector<uint8_t> * __restrict r3 = rows[3] + xq0;
    const Vector<uint8_t> * __restrict r4 = rows[4] + xq0;

    const Vector<int8_t> * w_init = wv;
    const Vector<int8_t> w0_p = w_init[0];
    const Vector<int8_t> w1_p = w_init[1];
    const Vector<int8_t> w2_p = w_init[2];
    const Vector<int8_t> w3_p = w_init[3];
    const Vector<int8_t> w4_p = w_init[4];

    Vector<uint8_t> t4_0 = make_dw_t4_perm(r0[-1], r0[0]);
    Vector<uint8_t> t4_1 = make_dw_t4_perm(r1[-1], r1[0]);
    Vector<uint8_t> t4_2 = make_dw_t4_perm(r2[-1], r2[0]);
    Vector<uint8_t> t4_3 = make_dw_t4_perm(r3[-1], r3[0]);
    Vector<uint8_t> t4_4 = make_dw_t4_perm(r4[-1], r4[0]);

    auto do_row = [](const Vector<uint8_t> * __restrict rp, int i, Vector<int8_t> w, Vector<uint8_t> & t4_reg,
                     Vector<int32_t> & a0, Vector<int32_t> & a1, Vector<int32_t> & a2, Vector<int32_t> & a3)
                      __attribute__((always_inline)) {
                          const Vector<uint8_t> tap0 = t4_reg;
                          const Vector<uint8_t> prev = rp[i - 1];
                          const Vector<uint8_t> cur = rp[i];
                          const Vector<uint8_t> nxt = rp[i + 1];
                          const Vector<uint8_t> tap1 = shift_merge_bytes(prev, 24, cur, 8);
                          const Vector<uint8_t> tap3 = shift_merge_bytes(cur, 8, nxt, 24);
                          t4_reg = make_dw_t4_perm(cur, nxt);
                          a0 = vector::dot_product_accumulate(a0, tap0, w);
                          a1 = vector::dot_product_accumulate(a1, tap1, w);
                          a2 = vector::dot_product_accumulate(a2, cur, w);
                          a3 = vector::dot_product_accumulate(a3, tap3, w);
                      };

    auto finish_col4 = [&](const Vector<int8_t> * w_dyn, Vector<int32_t> & a0, Vector<int32_t> & a1,
                           Vector<int32_t> & a2, Vector<int32_t> & a3) __attribute__((always_inline)) {
        const Vector<int8_t> w_col4 = w_dyn[5];
        const Vector<uint8_t> e01 = vector::interleave_even_lanes(t4_1, t4_0);
        const Vector<uint8_t> e23 = vector::interleave_even_lanes(t4_3, t4_2);
        const Vector<uint8_t> o01 = vector::interleave_odd_lanes(t4_1, t4_0);
        const Vector<uint8_t> o23 = vector::interleave_odd_lanes(t4_3, t4_2);
        const Vector<uint8_t> p0_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p2_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p1_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        const Vector<uint8_t> p3_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        a0 = vector::dot_product_accumulate(a0, p0_c4, w_col4);
        a1 = vector::dot_product_accumulate(a1, p1_c4, w_col4);
        a2 = vector::dot_product_accumulate(a2, p2_c4, w_col4);
        a3 = vector::dot_product_accumulate(a3, p3_c4, w_col4);
        a0 = vector::dot_product_accumulate(a0, t4_4, w_dyn[6]);
        a1 = vector::dot_product_accumulate(a1, t4_4, w_dyn[7]);
        a2 = vector::dot_product_accumulate(a2, t4_4, w_dyn[8]);
        a3 = vector::dot_product_accumulate(a3, t4_4, w_dyn[9]);
    };

    Vector<int32_t> pa0 = Vector<int32_t>::zero();
    Vector<int32_t> pa1 = Vector<int32_t>::zero();
    Vector<int32_t> pa2 = Vector<int32_t>::zero();
    Vector<int32_t> pa3 = Vector<int32_t>::zero();
    do_row(r0, 0, w0_p, t4_0, pa0, pa1, pa2, pa3);
    do_row(r1, 0, w1_p, t4_1, pa0, pa1, pa2, pa3);
    do_row(r2, 0, w2_p, t4_2, pa0, pa1, pa2, pa3);
    do_row(r3, 0, w3_p, t4_3, pa0, pa1, pa2, pa3);
    do_row(r4, 0, w4_p, t4_4, pa0, pa1, pa2, pa3);
    finish_col4(w_init, pa0, pa1, pa2, pa3);

#pragma clang loop unroll(disable)
    for (int i = 1; i < cnt; i++) {
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();

        const Vector<int8_t> * w_dyn = wv;
        const uint8_t * p_dyn = pp;
        vector::pin_pointer(w_dyn);
        vector::pin_pointer(p_dyn);

        const Vector<float> f0 = vector::to_float(pa0);
        const Vector<float> f1 = vector::to_float(pa1);
        const Vector<float> f2 = vector::to_float(pa2);
        const Vector<float> f3 = vector::to_float(pa3);
        do_row(r0, i, w_dyn[0], t4_0, a0, a1, a2, a3);

        const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(p_dyn + 0));
        const Vector<float> m0 = f0 * s_pre;
        const Vector<float> m1 = f1 * s_pre;
        const Vector<float> m2 = f2 * s_pre;
        const Vector<float> m3 = f3 * s_pre;
        do_row(r1, i, w_dyn[1], t4_1, a0, a1, a2, a3);

        const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(p_dyn + 128));
        const Vector<float> s0 = m0 + b_pre;
        const Vector<float> s1 = m1 + b_pre;
        const Vector<float> s2 = m2 + b_pre;
        const Vector<float> s3 = m3 + b_pre;
        do_row(r2, i, w_dyn[2], t4_2, a0, a1, a2, a3);

        const Vector<int32_t> i0 = vector::truncate_to_int32(s0);
        const Vector<int32_t> i1 = vector::truncate_to_int32(s1);
        const Vector<int32_t> i2 = vector::truncate_to_int32(s2);
        const Vector<int32_t> i3 = vector::truncate_to_int32(s3);
        const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                       vector::pack_to_int16_saturating(i1, i0));
        const Vector<uint8_t> q_nat = vector::interleave_halves(vector::interleave_halves(q0123));
        do_row(r3, i, w_dyn[3], t4_3, a0, a1, a2, a3);

        const Vector<uint8_t> t0 = vector::load(p_dyn + 256);
        if constexpr (kMode == ActMode::kG32U8) {
            Vector<uint8_t> rl = vector::lookup_u7_table(q_nat, t0);
            do_row(r4, i, w_dyn[4], t4_4, a0, a1, a2, a3);

            const Vector<uint8_t> t1 = vector::load(p_dyn + 384);
            rl = vector::lookup_table32_or<4>(rl, q_nat, t1);
            rl = vector::lookup_table32_or<5>(rl, q_nat, t1);
            rl = vector::lookup_table32_or<6>(rl, q_nat, t1);
            rl = vector::lookup_table32_or<7>(rl, q_nat, t1);
            finish_col4(w_dyn, a0, a1, a2, a3);
            dst[i - 1] = rl;
        } else {
            const Vector<uint8_t> idx = vector::min(q_nat, Vector<uint8_t>::splat(127));
            const Vector<uint8_t> lo = vector::lookup_u7_table(idx, t0);
            do_row(r4, i, w_dyn[4], t4_4, a0, a1, a2, a3);

            const Vector<uint8_t> t1 = vector::load(p_dyn + 384);
            const Vector<uint8_t> hi = vector::lookup_u7_table(idx, t1);
            finish_col4(w_dyn, a0, a1, a2, a3);
            dst[i - 1] = vector::select(Mask::first_bytes(64), lo, hi);
        }

        pa0 = a0;
        pa1 = a1;
        pa2 = a2;
        pa3 = a3;
    }

    {
        const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(pp + 0));
        const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(pp + 128));
        const Vector<uint8_t> t0 = vector::load(pp + 256);
        const Vector<uint8_t> t1 = vector::load(pp + 384);
        const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(pa0) * s_pre + b_pre);
        const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(pa1) * s_pre + b_pre);
        const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(pa2) * s_pre + b_pre);
        const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(pa3) * s_pre + b_pre);
        const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                       vector::pack_to_int16_saturating(i1, i0));
        const Vector<uint8_t> q_nat = vector::interleave_halves(vector::interleave_halves(q0123));
        if constexpr (kMode == ActMode::kG32U8) {
            dst[cnt - 1] = vector::lookup_u8_table(q_nat, t0, t1);
        } else {
            const Vector<uint8_t> idx = vector::min(q_nat, Vector<uint8_t>::splat(127));
            dst[cnt - 1] = vector::select(Mask::first_bytes(64), vector::lookup_u7_table(idx, t0),
                                          vector::lookup_u7_table(idx, t1));
        }
    }
}

template <int kW>
[[gnu::noinline]] inline void dw5x5_accum_border(const Vector<uint8_t> * const rows[5], int xq0, int cnt,
                                                 Vector<uint8_t> pad, const Vector<int8_t> * __restrict wv,
                                                 Vector<int32_t> (*__restrict acc_buf)[4]) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        const int xq = xq0 + i;
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();
        Vector<uint8_t> t4[5];
        const Vector<int8_t> * w_dyn = wv;
        vector::pin_pointer(w_dyn);

#pragma clang loop unroll(disable)
        for (int dy = 0; dy < 5; dy++) {
            const Vector<int8_t> w = w_dyn[dy];
            if (rows[dy] == nullptr) {
                a0 = vector::dot_product_accumulate(a0, pad, w);
                a1 = vector::dot_product_accumulate(a1, pad, w);
                a2 = vector::dot_product_accumulate(a2, pad, w);
                a3 = vector::dot_product_accumulate(a3, pad, w);
                t4[dy] = pad;
            } else {
                const Vector<uint8_t> prev = cnn::load_quad_clamped<kW>(rows[dy], xq - 1, pad);
                const Vector<uint8_t> cur = cnn::load_quad_clamped<kW>(rows[dy], xq, pad);
                const Vector<uint8_t> nxt = cnn::load_quad_clamped<kW>(rows[dy], xq + 1, pad);
                const Vector<uint8_t> tap0 = shift_merge_bytes(prev, 16, cur, 16);
                const Vector<uint8_t> tap1 = shift_merge_bytes(prev, 24, cur, 8);
                const Vector<uint8_t> tap3 = shift_merge_bytes(cur, 8, nxt, 24);
                t4[dy] = shift_merge_bytes(cur, 16, nxt, 16);
                a0 = vector::dot_product_accumulate(a0, tap0, w);
                a1 = vector::dot_product_accumulate(a1, tap1, w);
                a2 = vector::dot_product_accumulate(a2, cur, w);
                a3 = vector::dot_product_accumulate(a3, tap3, w);
            }
        }

        const Vector<int8_t> w_col4 = w_dyn[5];
        const Vector<uint8_t> e01 = vector::interleave_even_lanes(t4[1], t4[0]);
        const Vector<uint8_t> e23 = vector::interleave_even_lanes(t4[3], t4[2]);
        const Vector<uint8_t> o01 = vector::interleave_odd_lanes(t4[1], t4[0]);
        const Vector<uint8_t> o23 = vector::interleave_odd_lanes(t4[3], t4[2]);
        const Vector<uint8_t> p0_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p2_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p1_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        const Vector<uint8_t> p3_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));

        a0 = vector::dot_product_accumulate(a0, p0_c4, w_col4);
        a1 = vector::dot_product_accumulate(a1, p1_c4, w_col4);
        a2 = vector::dot_product_accumulate(a2, p2_c4, w_col4);
        a3 = vector::dot_product_accumulate(a3, p3_c4, w_col4);

        acc_buf[i][0] = vector::dot_product_accumulate(a0, t4[4], w_dyn[6]);
        acc_buf[i][1] = vector::dot_product_accumulate(a1, t4[4], w_dyn[7]);
        acc_buf[i][2] = vector::dot_product_accumulate(a2, t4[4], w_dyn[8]);
        acc_buf[i][3] = vector::dot_product_accumulate(a3, t4[4], w_dyn[9]);
    }
}

template <int kW>
[[gnu::noinline]] inline void dw5x5_s2_accum(const Vector<uint8_t> * const rows[5], int oxq0, int cnt,
                                             Vector<uint8_t> pad, const Vector<int8_t> * __restrict wv,
                                             Vector<int32_t> (*__restrict acc_buf)[4]) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        const int iq = 2 * (oxq0 + i);
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();
        Vector<uint8_t> t4[5];
        const Vector<int8_t> * w_dyn = wv;
        vector::pin_pointer(w_dyn);

#pragma clang loop unroll(disable)
        for (int dy = 0; dy < 5; dy++) {
            const Vector<int8_t> w = w_dyn[dy];
            if (rows[dy] == nullptr) {
                a0 = vector::dot_product_accumulate(a0, pad, w);
                a1 = vector::dot_product_accumulate(a1, pad, w);
                a2 = vector::dot_product_accumulate(a2, pad, w);
                a3 = vector::dot_product_accumulate(a3, pad, w);
                t4[dy] = pad;
            } else {
                const Vector<uint8_t> prev = cnn::load_quad_clamped<kW>(rows[dy], iq - 1, pad);
                const Vector<uint8_t> q0 = cnn::load_quad_clamped<kW>(rows[dy], iq, pad);
                const Vector<uint8_t> q1 = cnn::load_quad_clamped<kW>(rows[dy], iq + 1, pad);
                const Vector<uint8_t> nxt = cnn::load_quad_clamped<kW>(rows[dy], iq + 2, pad);
                const Vector<uint8_t> tap0 = shift_merge_bytes(prev, 16, q0, 16);
                const Vector<uint8_t> tap2 = shift_merge_bytes(q0, 16, q1, 16);
                const Vector<uint8_t> ev = vector::reinterpret<uint8_t>(
                    vector::interleave_halves(vector::reinterpret<uint16_t>(vector::pack_low_halves(
                        vector::reinterpret<uint16_t>(q1), vector::reinterpret<uint16_t>(q0)))));
                t4[dy] = shift_merge_bytes(ev, 8, nxt, 24);
                a0 = vector::dot_product_accumulate(a0, tap0, w);
                a1 = vector::dot_product_accumulate(a1, q0, w);
                a2 = vector::dot_product_accumulate(a2, tap2, w);
                a3 = vector::dot_product_accumulate(a3, q1, w);
            }
        }

        const Vector<int8_t> w_col4 = w_dyn[5];
        const Vector<uint8_t> e01 = vector::interleave_even_lanes(t4[1], t4[0]);
        const Vector<uint8_t> e23 = vector::interleave_even_lanes(t4[3], t4[2]);
        const Vector<uint8_t> o01 = vector::interleave_odd_lanes(t4[1], t4[0]);
        const Vector<uint8_t> o23 = vector::interleave_odd_lanes(t4[3], t4[2]);
        const Vector<uint8_t> p0_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p2_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p1_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_even_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        const Vector<uint8_t> p3_c4 = vector::reinterpret<uint8_t>(
            vector::interleave_odd_lanes(vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));

        a0 = vector::dot_product_accumulate(a0, p0_c4, w_col4);
        a1 = vector::dot_product_accumulate(a1, p1_c4, w_col4);
        a2 = vector::dot_product_accumulate(a2, p2_c4, w_col4);
        a3 = vector::dot_product_accumulate(a3, p3_c4, w_col4);

        acc_buf[i][0] = vector::dot_product_accumulate(a0, t4[4], w_dyn[6]);
        acc_buf[i][1] = vector::dot_product_accumulate(a1, t4[4], w_dyn[7]);
        acc_buf[i][2] = vector::dot_product_accumulate(a2, t4[4], w_dyn[8]);
        acc_buf[i][3] = vector::dot_product_accumulate(a3, t4[4], w_dyn[9]);
    }
}

[[gnu::noinline]] inline void dw7x7_s1_accum_interior(const Vector<uint8_t> * const rows[7], int xq0, int cnt,
                                                      const Vector<int8_t> * __restrict wv,
                                                      Vector<int32_t> (*__restrict acc_buf)[4]) {
    if (cnt <= 0) return;
#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        const int xq = xq0 + i;
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();
        const Vector<int8_t> * w_dyn = wv;
        vector::pin_pointer(w_dyn);
#pragma clang loop unroll(disable)
        for (int dy = 0; dy < 7; dy++) {
            const Vector<uint8_t> * rp = rows[dy];
            const Vector<uint8_t> prev = rp[xq - 1];
            const Vector<uint8_t> cur = rp[xq];
            const Vector<uint8_t> nxt = rp[xq + 1];
            const Vector<int8_t> wa = w_dyn[2 * dy + 0];
            const Vector<int8_t> wb = w_dyn[2 * dy + 1];
            a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(prev, 8, cur, 24), wa);
            a1 = vector::dot_product_accumulate(a1, shift_merge_bytes(prev, 16, cur, 16), wa);
            a2 = vector::dot_product_accumulate(a2, shift_merge_bytes(prev, 24, cur, 8), wa);
            a3 = vector::dot_product_accumulate(a3, cur, wa);
            a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(cur, 8, nxt, 24), wb);
            a1 = vector::dot_product_accumulate(a1, shift_merge_bytes(cur, 16, nxt, 16), wb);
            a2 = vector::dot_product_accumulate(a2, shift_merge_bytes(cur, 24, nxt, 8), wb);
            a3 = vector::dot_product_accumulate(a3, nxt, wb);
        }
        acc_buf[i][0] = a0;
        acc_buf[i][1] = a1;
        acc_buf[i][2] = a2;
        acc_buf[i][3] = a3;
    }
}

template <int kW>
[[gnu::noinline]] inline void dw7x7_s1_accum_border(const Vector<uint8_t> * const rows[7], int xq0, int cnt,
                                                    Vector<uint8_t> pad, const Vector<int8_t> * __restrict wv,
                                                    Vector<int32_t> (*__restrict acc_buf)[4]) {
#pragma clang loop unroll(disable)
    for (int i = 0; i < cnt; i++) {
        const int xq = xq0 + i;
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();
        const Vector<int8_t> * w_dyn = wv;
        vector::pin_pointer(w_dyn);
#pragma clang loop unroll(disable)
        for (int dy = 0; dy < 7; dy++) {
            const Vector<int8_t> wa = w_dyn[2 * dy + 0];
            const Vector<int8_t> wb = w_dyn[2 * dy + 1];
            const Vector<uint8_t> * rp = rows[dy];
            if (rp == nullptr) {
                a0 = vector::dot_product_accumulate(a0, pad, wa);
                a1 = vector::dot_product_accumulate(a1, pad, wa);
                a2 = vector::dot_product_accumulate(a2, pad, wa);
                a3 = vector::dot_product_accumulate(a3, pad, wa);
                a0 = vector::dot_product_accumulate(a0, pad, wb);
                a1 = vector::dot_product_accumulate(a1, pad, wb);
                a2 = vector::dot_product_accumulate(a2, pad, wb);
                a3 = vector::dot_product_accumulate(a3, pad, wb);
            } else {
                const Vector<uint8_t> prev = cnn::load_quad_clamped<kW>(rp, xq - 1, pad);
                const Vector<uint8_t> cur = cnn::load_quad_clamped<kW>(rp, xq, pad);
                const Vector<uint8_t> nxt = cnn::load_quad_clamped<kW>(rp, xq + 1, pad);
                a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(prev, 8, cur, 24), wa);
                a1 = vector::dot_product_accumulate(a1, shift_merge_bytes(prev, 16, cur, 16), wa);
                a2 = vector::dot_product_accumulate(a2, shift_merge_bytes(prev, 24, cur, 8), wa);
                a3 = vector::dot_product_accumulate(a3, cur, wa);
                a0 = vector::dot_product_accumulate(a0, shift_merge_bytes(cur, 8, nxt, 24), wb);
                a1 = vector::dot_product_accumulate(a1, shift_merge_bytes(cur, 16, nxt, 16), wb);
                a2 = vector::dot_product_accumulate(a2, shift_merge_bytes(cur, 24, nxt, 8), wb);
                a3 = vector::dot_product_accumulate(a3, nxt, wb);
            }
        }
        acc_buf[i][0] = a0;
        acc_buf[i][1] = a1;
        acc_buf[i][2] = a2;
        acc_buf[i][3] = a3;
    }
}

struct DwScratch : schedule::Staging<uint8_t, 6656> {};

template <class Uses, int kH, int kW, int kCb, int kStride = 1, ActMode kAct = ActMode::kNone,
          PadMode kPad = PadMode::kQuad128>
struct Dw3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(kStride == 1 || kStride == 2);
    static constexpr int kOutH = (kStride == 2) ? ((kH + 1) / 2) : kH;
    static constexpr int kOutW = (kStride == 2) ? ((kW + 1) / 2) : kW;
    static constexpr int kInRq = quads_per_row(kW);
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kIntEnd = ((kW & 3) == 0) ? (kInRq - 1) : (kInRq - 2);
    static constexpr int kChunk = 8;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part, schedule::Local<DwScratch> scratch) {
        const int total_rows = a.batch * kCb * kOutH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        auto * w_local = reinterpret_cast<Vector<int8_t> *>(scratch.data + 0);
        uint8_t * p_local = scratch.data + 1792;
        auto * acc_buf = reinterpret_cast<Vector<int32_t>(*)[4]>(scratch.data + 2560);

        const size_t d_cb_bytes = (a.dst_cb_bytes != 0) ? a.dst_cb_bytes : a.cb_bytes;
        const size_t d_img_bytes = (a.dst_img_bytes != 0) ? a.dst_img_bytes : a.img_bytes;

        int prev_cb = -1;
        Vector<uint8_t> pad = Vector<uint8_t>::zero();
        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kOutH>(r);
            const int y_start = r - slice * kOutH;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kOutH, y_start + (r1 - r));

            if (cb != prev_cb) {
                pad = load_pad_vector<kPad>(a.dw.pad_codes, cb);
                const Vector<int8_t> * wv = vector::vectors(
                    reinterpret_cast<const int8_t *>(a.dw.weights + static_cast<size_t>(cb) * kDw3x3WeightsCbBytes));
                w_local[0] = wv[0];
                w_local[1] = wv[1];
                w_local[2] = wv[2];
                load_dw_params_local<kAct>(a.dw.params, cb, p_local);
                prev_cb = cb;
            }

            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.img_bytes +
                                static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * d_img_bytes +
                                static_cast<size_t>(cb) * d_cb_bytes);

            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * rows[3];
#pragma clang loop unroll(full)
                for (int dy = 0; dy < 3; dy++) {
                    const int iy = y * kStride + dy - 1;
                    rows[dy] = (iy >= 0 && iy < kH) ? (src + static_cast<size_t>(iy) * kInRq) : nullptr;
                }
                Vector<uint8_t> * out_row = dst + static_cast<size_t>(y) * kOutRq;
                if constexpr (kStride == 1) {
                    if (y >= 1 && y < kH - 1 && kIntEnd > 1) {
                        dw3x3_s1_accum_border<kW>(rows, 0, 1, pad, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, 1, p_local, out_row);
                        if constexpr (kAct == ActMode::kG32U7 || kAct == ActMode::kG16U7 || kAct == ActMode::kG32U8) {
                            dw3x3_s1_interior_vlut<kAct>(rows, 1, kIntEnd - 1, w_local, p_local, out_row + 1);
                        } else {
                            for (int xq0 = 1; xq0 < kIntEnd; xq0 += kChunk) {
                                const int cnt = std::min(kChunk, kIntEnd - xq0);
                                dw3x3_s1_accum_interior(rows, xq0, cnt, w_local, acc_buf);
                                run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + xq0);
                            }
                        }
                        const int tail_cnt = kOutRq - kIntEnd;
                        dw3x3_s1_accum_border<kW>(rows, kIntEnd, tail_cnt, pad, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, tail_cnt, p_local, out_row + kIntEnd);
                    } else {
                        for (int xq0 = 0; xq0 < kOutRq; xq0 += kChunk) {
                            const int cnt = std::min(kChunk, kOutRq - xq0);
                            dw3x3_s1_accum_border<kW>(rows, xq0, cnt, pad, w_local, acc_buf);
                            run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + xq0);
                        }
                    }
                } else {
                    for (int oxq0 = 0; oxq0 < kOutRq; oxq0 += kChunk) {
                        const int cnt = std::min(kChunk, kOutRq - oxq0);
                        dw3x3_s2_accum<kW>(rows, oxq0, cnt, pad, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + oxq0);
                    }
                }
            }
            r += (y_end - y_start);
        }
    }
};

template <class Uses, int kH, int kW, int kCb, int kStride = 1, ActMode kAct = ActMode::kNone,
          PadMode kPad = PadMode::kQuad128>
struct Dw5x5Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(kStride == 1 || kStride == 2);
    static constexpr int kOutH = (kStride == 2) ? ((kH + 1) / 2) : kH;
    static constexpr int kOutW = (kStride == 2) ? ((kW + 1) / 2) : kW;
    static constexpr int kInRq = quads_per_row(kW);
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kIntEnd = ((kW & 3) == 0) ? (kInRq - 1) : (kInRq - 2);
    static constexpr int kChunk = 8;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part, schedule::Local<DwScratch> scratch) {
        const int total_rows = a.batch * kCb * kOutH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        auto * w_local = reinterpret_cast<Vector<int8_t> *>(scratch.data + 0);
        uint8_t * p_local = scratch.data + 1792;
        auto * acc_buf = reinterpret_cast<Vector<int32_t>(*)[4]>(scratch.data + 2560);

        const size_t d_cb_bytes = (a.dst_cb_bytes != 0) ? a.dst_cb_bytes : a.cb_bytes;
        const size_t d_img_bytes = (a.dst_img_bytes != 0) ? a.dst_img_bytes : a.img_bytes;

        int prev_cb = -1;
        Vector<uint8_t> pad = Vector<uint8_t>::zero();

        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kOutH>(r);
            const int y_start = r - slice * kOutH;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kOutH, y_start + (r1 - r));

            if (cb != prev_cb) {
                pad = load_pad_vector<kPad>(a.dw.pad_codes, cb);
                const Vector<int8_t> * wv = vector::vectors(
                    reinterpret_cast<const int8_t *>(a.dw.weights + static_cast<size_t>(cb) * kDw5x5WeightsCbBytes));
#pragma clang loop unroll(full)
                for (int k = 0; k < 10; k++) w_local[k] = wv[k];
                load_dw_params_local<kAct>(a.dw.params, cb, p_local);
                prev_cb = cb;
            }

            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.img_bytes +
                                static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * d_img_bytes +
                                static_cast<size_t>(cb) * d_cb_bytes);

            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * rows[5];
#pragma clang loop unroll(full)
                for (int dy = 0; dy < 5; dy++) {
                    const int iy = y * kStride + dy - 2;
                    rows[dy] = (iy >= 0 && iy < kH) ? (src + static_cast<size_t>(iy) * kInRq) : nullptr;
                }
                Vector<uint8_t> * out_row = dst + static_cast<size_t>(y) * kOutRq;

                if constexpr (kStride == 1) {
                    if (y >= 2 && y < kH - 2 && kIntEnd > 1) {
                        dw5x5_accum_border<kW>(rows, 0, 1, pad, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, 1, p_local, out_row);
                        if constexpr (kAct == ActMode::kG32U8 || kAct == ActMode::kG16U7) {
                            dw5x5_interior_vlut<kAct>(rows, 1, kIntEnd - 1, w_local, p_local, out_row + 1);
                        } else {
                            for (int xq0 = 1; xq0 < kIntEnd; xq0 += kChunk) {
                                const int cnt = std::min(kChunk, kIntEnd - xq0);
                                dw5x5_accum_interior(rows, xq0, cnt, w_local, acc_buf);
                                run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + xq0);
                            }
                        }
                        const int tail_cnt = kOutRq - kIntEnd;
                        dw5x5_accum_border<kW>(rows, kIntEnd, tail_cnt, pad, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, tail_cnt, p_local, out_row + kIntEnd);
                    } else {
                        for (int xq0 = 0; xq0 < kOutRq; xq0 += kChunk) {
                            const int cnt = std::min(kChunk, kOutRq - xq0);
                            dw5x5_accum_border<kW>(rows, xq0, cnt, pad, w_local, acc_buf);
                            run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + xq0);
                        }
                    }
                } else {
                    for (int oxq0 = 0; oxq0 < kOutRq; oxq0 += kChunk) {
                        const int cnt = std::min(kChunk, kOutRq - oxq0);
                        dw5x5_s2_accum<kW>(rows, oxq0, cnt, pad, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + oxq0);
                    }
                }
            }
            r += (y_end - y_start);
        }
    }
};

template <class Uses, int kH, int kW, int kCb, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128>
struct Dw7x7Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kRq = quads_per_row(kW);
    static constexpr int kIntEnd = ((kW & 3) == 0) ? (kRq - 1) : (kRq - 2);
    static constexpr int kChunk = 8;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part, schedule::Local<DwScratch> scratch) {
        const int total_rows = a.batch * kCb * kH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        auto * w_local = reinterpret_cast<Vector<int8_t> *>(scratch.data + 0);
        uint8_t * p_local = scratch.data + 1792;
        auto * acc_buf = reinterpret_cast<Vector<int32_t>(*)[4]>(scratch.data + 2560);

        const size_t d_cb_bytes = (a.dst_cb_bytes != 0) ? a.dst_cb_bytes : a.cb_bytes;
        const size_t d_img_bytes = (a.dst_img_bytes != 0) ? a.dst_img_bytes : a.img_bytes;

        int prev_cb = -1;
        Vector<uint8_t> pad = Vector<uint8_t>::zero();
        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kH>(r);
            const int y_start = r - slice * kH;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kH, y_start + (r1 - r));

            if (cb != prev_cb) {
                pad = load_pad_vector<kPad>(a.dw.pad_codes, cb);
                const Vector<int8_t> * wv = vector::vectors(
                    reinterpret_cast<const int8_t *>(a.dw.weights + static_cast<size_t>(cb) * kDw7x7WeightsCbBytes));
#pragma clang loop unroll(full)
                for (int k = 0; k < 14; k++) w_local[k] = wv[k];
                load_dw_params_local<kAct>(a.dw.params, cb, p_local);
                prev_cb = cb;
            }

            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.img_bytes +
                                static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * d_img_bytes +
                                static_cast<size_t>(cb) * d_cb_bytes);

            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * rows[7];
#pragma clang loop unroll(full)
                for (int dy = 0; dy < 7; dy++) {
                    const int iy = y + dy - 3;
                    rows[dy] = (iy >= 0 && iy < kH) ? (src + static_cast<size_t>(iy) * kRq) : nullptr;
                }
                Vector<uint8_t> * out_row = dst + static_cast<size_t>(y) * kRq;
                if (y >= 3 && y < kH - 3 && kIntEnd > 1) {
                    dw7x7_s1_accum_border<kW>(rows, 0, 1, pad, w_local, acc_buf);
                    run_dw_epilogue<kAct>(acc_buf, 1, p_local, out_row);
                    for (int xq0 = 1; xq0 < kIntEnd; xq0 += kChunk) {
                        const int cnt = std::min(kChunk, kIntEnd - xq0);
                        dw7x7_s1_accum_interior(rows, xq0, cnt, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + xq0);
                    }
                    const int tail_cnt = kRq - kIntEnd;
                    dw7x7_s1_accum_border<kW>(rows, kIntEnd, tail_cnt, pad, w_local, acc_buf);
                    run_dw_epilogue<kAct>(acc_buf, tail_cnt, p_local, out_row + kIntEnd);
                } else {
                    for (int xq0 = 0; xq0 < kRq; xq0 += kChunk) {
                        const int cnt = std::min(kChunk, kRq - xq0);
                        dw7x7_s1_accum_border<kW>(rows, xq0, cnt, pad, w_local, acc_buf);
                        run_dw_epilogue<kAct>(acc_buf, cnt, p_local, out_row + xq0);
                    }
                }
            }
            r += (y_end - y_start);
        }
    }
};

struct Dw7x7ToeplitzSlot : i8::Buffer<176> {};
struct Dw7x7ToeplitzActSlot : i8::Buffer<64> {};
struct Dw7x7ToeplitzOutSlot : i8::Buffer<32> {};
struct Dw7x7UnpackScratch : schedule::Staging<Vector<uint8_t>, 32> {};

template <bool kUpdate = false>
using Dw7x7PreExpPlaced = BinaryUses<Conv3x3Args, kUpdate>;

template <class Uses, class WStream>
struct TakeConvWPtrStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const Uses & a, schedule::Streamed<WStream> w, schedule::Out<AddPtrSlot> ptr) {
        ptr.data[0] = w.data + a.stream_w_off;
    }
};

[[gnu::always_inline]] inline VectorPair<uint8_t> dw7x7_row_transpose_8ch(const Vector<uint8_t> * __restrict sr,
                                                                          int half, int qtr) {
    const VectorPair<uint8_t> a01 = vector::interleave_chunks<4>(sr[1], sr[0]);
    const VectorPair<uint8_t> a23 = vector::interleave_chunks<4>(sr[3], sr[2]);
    const VectorPair<uint8_t> a45 = vector::interleave_chunks<4>(sr[5], sr[4]);
    const VectorPair<uint8_t> a67 = vector::interleave_chunks<4>(sr[7], sr[6]);
    const Vector<uint8_t> h01 = half ? a01.high() : a01.low();
    const Vector<uint8_t> h23 = half ? a23.high() : a23.low();
    const Vector<uint8_t> h45 = half ? a45.high() : a45.low();
    const Vector<uint8_t> h67 = half ? a67.high() : a67.low();
    const VectorPair<uint8_t> b0 = vector::interleave_chunks<8>(h23, h01);
    const VectorPair<uint8_t> b1 = vector::interleave_chunks<8>(h67, h45);
    const Vector<uint8_t> q0 = qtr ? b0.high() : b0.low();
    const Vector<uint8_t> q1 = qtr ? b1.high() : b1.low();
    return vector::interleave_chunks<16>(q1, q0);
}

[[gnu::always_inline]] inline void dw7x7_store_interleaved_4ch(Vector<uint8_t> r0, Vector<uint8_t> r1,
                                                               Vector<uint8_t> r2, Vector<uint8_t> r3,
                                                               Vector<uint8_t> * __restrict dst_ch0, int vec_idx) {
    Vector<uint8_t> out[4];
    vector::interleave_four(r0, r1, r2, r3, out);
    dst_ch0[0 * 32 + vec_idx] = out[0];
    dst_ch0[1 * 32 + vec_idx] = out[1];
    dst_ch0[2 * 32 + vec_idx] = out[2];
    dst_ch0[3 * 32 + vec_idx] = out[3];
}

[[gnu::noinline]] inline void pack_dw7x7_toeplitz_act_8ch(const Vector<uint8_t> * __restrict src, Vector<uint8_t> pad,
                                                          int part_idx, Vector<uint8_t> * __restrict act_slot) {
    const int half = part_idx >> 1;
    const int qtr = part_idx & 1;
    const VectorPair<uint8_t> pa = vector::interleave_chunks<4>(pad, pad);
    const Vector<uint8_t> ph = half ? pa.high() : pa.low();
    const VectorPair<uint8_t> pb = vector::interleave_chunks<8>(ph, ph);
    const Vector<uint8_t> pq = qtr ? pb.high() : pb.low();
    const VectorPair<uint8_t> pad_p = vector::interleave_chunks<16>(pq, pq);
    const Vector<uint8_t> pad_lo = pad_p.low();
    const Vector<uint8_t> pad_hi = pad_p.high();

    Vector<uint8_t> * __restrict ev_lo = act_slot + static_cast<size_t>(part_idx * 8) * 32;
    Vector<uint8_t> * __restrict od_lo = ev_lo + 16;
    Vector<uint8_t> * __restrict ev_hi = ev_lo + 4 * 32;
    Vector<uint8_t> * __restrict od_hi = ev_hi + 16;

    const VectorPair<uint8_t> p0 = dw7x7_row_transpose_8ch(src + 0 * 8, half, qtr);
    const VectorPair<uint8_t> p1 = dw7x7_row_transpose_8ch(src + 1 * 8, half, qtr);
    dw7x7_store_interleaved_4ch(pad_lo, pad_lo, pad_lo, p0.low(), ev_lo, 0);
    dw7x7_store_interleaved_4ch(pad_hi, pad_hi, pad_hi, p0.high(), ev_hi, 0);
    dw7x7_store_interleaved_4ch(pad_lo, pad_lo, p0.low(), p1.low(), od_lo, 0);
    dw7x7_store_interleaved_4ch(pad_hi, pad_hi, p0.high(), p1.high(), od_hi, 0);

    Vector<uint8_t> r0_lo = p1.low();
    Vector<uint8_t> r0_hi = p1.high();
    for (int k = 1; k <= 7; k++) {
        const int y = 4 * k - 2;
        const VectorPair<uint8_t> q1 = dw7x7_row_transpose_8ch(src + static_cast<size_t>(y + 0) * 8, half, qtr);
        const VectorPair<uint8_t> q2 = dw7x7_row_transpose_8ch(src + static_cast<size_t>(y + 1) * 8, half, qtr);
        const VectorPair<uint8_t> q3 = dw7x7_row_transpose_8ch(src + static_cast<size_t>(y + 2) * 8, half, qtr);
        dw7x7_store_interleaved_4ch(r0_lo, q1.low(), q2.low(), q3.low(), ev_lo, k);
        dw7x7_store_interleaved_4ch(r0_hi, q1.high(), q2.high(), q3.high(), ev_hi, k);
        const VectorPair<uint8_t> q4 = dw7x7_row_transpose_8ch(src + static_cast<size_t>(y + 3) * 8, half, qtr);
        dw7x7_store_interleaved_4ch(q1.low(), q2.low(), q3.low(), q4.low(), od_lo, k);
        dw7x7_store_interleaved_4ch(q1.high(), q2.high(), q3.high(), q4.high(), od_hi, k);
        r0_lo = q4.low();
        r0_hi = q4.high();
    }

    const VectorPair<uint8_t> t30 = dw7x7_row_transpose_8ch(src + 30 * 8, half, qtr);
    const VectorPair<uint8_t> t31 = dw7x7_row_transpose_8ch(src + 31 * 8, half, qtr);
    dw7x7_store_interleaved_4ch(r0_lo, t30.low(), t31.low(), pad_lo, ev_lo, 8);
    dw7x7_store_interleaved_4ch(r0_hi, t30.high(), t31.high(), pad_hi, ev_hi, 8);
    dw7x7_store_interleaved_4ch(t30.low(), t31.low(), pad_lo, pad_lo, od_lo, 8);
    dw7x7_store_interleaved_4ch(t30.high(), t31.high(), pad_hi, pad_hi, od_hi, 8);
    dw7x7_store_interleaved_4ch(pad_lo, pad_lo, pad_lo, pad_lo, ev_lo, 9);
    dw7x7_store_interleaved_4ch(pad_hi, pad_hi, pad_hi, pad_hi, ev_hi, 9);
}

[[gnu::noinline]] inline void expand_dw7x7_toeplitz_w_8ch(const Vector<uint8_t> * __restrict tpl_src,
                                                          Vector<uint8_t> * __restrict dst_w) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask m64 = Mask::first_bytes(64);
    for (int i = 0; i < 28; i++) {
        const Vector<uint8_t> pair = tpl_src[i];
        const Vector<uint8_t> t0 = vector::select(m64, pair, zero);
        Vector<uint8_t> * __restrict o0 = dst_w + static_cast<size_t>(2 * i) * 8;
        o0[0] = vector::slide_down(zero, t0, 12);
        o0[1] = vector::slide_up_immediate<4>(t0, zero);
        o0[2] = vector::slide_up(t0, zero, 20);
        o0[3] = vector::slide_up(t0, zero, 36);
        o0[4] = vector::slide_up(t0, zero, 52);
        o0[5] = vector::slide_up(t0, zero, 68);
        o0[6] = vector::slide_up(t0, zero, 84);
        o0[7] = vector::slide_up(t0, zero, 100);

        const Vector<uint8_t> t1 = vector::slide_down(zero, pair, 64);
        Vector<uint8_t> * __restrict o1 = o0 + 8;
        o1[0] = vector::slide_down(zero, t1, 12);
        o1[1] = vector::slide_up_immediate<4>(t1, zero);
        o1[2] = vector::slide_up(t1, zero, 20);
        o1[3] = vector::slide_up(t1, zero, 36);
        o1[4] = vector::slide_up(t1, zero, 52);
        o1[5] = vector::slide_up(t1, zero, 68);
        o1[6] = vector::slide_up(t1, zero, 84);
        o1[7] = vector::slide_up(t1, zero, 100);
    }
}

[[gnu::noinline]] inline void unpack_dw7x7_toeplitz_4rows(const Vector<uint8_t> * __restrict out_slot, int yq,
                                                          Vector<uint8_t> * __restrict scratch,
                                                          Vector<uint8_t> * __restrict dst_4rows) {
    for (int g = 0; g < 8; g++) {
        const Vector<uint8_t> * base = out_slot + static_cast<size_t>(4 * g) * 16 + yq;
        Vector<uint8_t> r[4];
        vector::deinterleave_four(base[0 * 16], base[1 * 16], base[2 * 16], base[3 * 16], r);
        scratch[0 * 8 + g] = r[0];
        scratch[1 * 8 + g] = r[1];
        scratch[2 * 8 + g] = r[2];
        scratch[3 * 8 + g] = r[3];
    }
    for (int ly = 0; ly < 4; ly++) {
        const Vector<uint8_t> * u = scratch + ly * 8;
        const VectorPair<uint8_t> p0 = vector::deinterleave_chunks<16>(u[1], u[0]);
        const VectorPair<uint8_t> p1 = vector::deinterleave_chunks<16>(u[3], u[2]);
        const VectorPair<uint8_t> p2 = vector::deinterleave_chunks<16>(u[5], u[4]);
        const VectorPair<uint8_t> p3 = vector::deinterleave_chunks<16>(u[7], u[6]);
        const VectorPair<uint8_t> q0 = vector::deinterleave_chunks<8>(p1.low(), p0.low());
        const VectorPair<uint8_t> q1 = vector::deinterleave_chunks<8>(p1.high(), p0.high());
        const VectorPair<uint8_t> q2 = vector::deinterleave_chunks<8>(p3.low(), p2.low());
        const VectorPair<uint8_t> q3 = vector::deinterleave_chunks<8>(p3.high(), p2.high());
        const VectorPair<uint8_t> r0 = vector::deinterleave_chunks<4>(q2.low(), q0.low());
        const VectorPair<uint8_t> r1 = vector::deinterleave_chunks<4>(q2.high(), q0.high());
        const VectorPair<uint8_t> r2 = vector::deinterleave_chunks<4>(q3.low(), q1.low());
        const VectorPair<uint8_t> r3 = vector::deinterleave_chunks<4>(q3.high(), q1.high());
        Vector<uint8_t> * __restrict dr = dst_4rows + ly * 8;
        dr[0] = r0.low();
        dr[1] = r0.high();
        dr[2] = r1.low();
        dr[3] = r1.high();
        dr[4] = r2.low();
        dr[5] = r2.high();
        dr[6] = r3.low();
        dr[7] = r3.high();
    }
}

template <class Uses, int kH, int kW, int kCb, PadMode kPad = PadMode::kQuad128>
struct PackDw7x7ToeplitzStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(kH == 32 && kW == 32);

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<AddPtrSlot> w_ptr,
                    schedule::Out<Dw7x7ToeplitzSlot> slot) {
        static_assert(kParts == 4);
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        const Vector<uint8_t> pad = load_pad_vector<kPad>(a.conv.pad_codes, cb);
        const Vector<uint8_t> * src =
            vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.src_img_bytes +
                            static_cast<size_t>(cb) * a.src_cb_bytes);
        pack_dw7x7_toeplitz_act_8ch(src, pad, part.index, slot.data);
        const Vector<uint8_t> * tpl =
            vector::vectors(w_ptr.data[0]) + static_cast<size_t>(cb) * 112 + static_cast<size_t>(part.index) * 28;
        Vector<uint8_t> * w_dst = slot.data + 64 * kVecsPerTile + static_cast<size_t>(part.index) * 56 * 8;
        expand_dw7x7_toeplitz_w_8ch(tpl, w_dst);
    }
};

template <class Uses, int kCb, class WStream>
struct StreamedHmxDw7x7ToeplitzStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const Uses & a, schedule::Unit unit, schedule::In<Dw7x7ToeplitzSlot> slot,
                    schedule::Streamed<WStream> w, schedule::Out<Dw7x7ToeplitzOutSlot> out_slot) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        const auto * slot_u8 = reinterpret_cast<const uint8_t *>(slot.data);
        const uint8_t * bias_base = w.data + a.stream_b_off + static_cast<size_t>(cb) * 32 * kBiasBytes;
        cnn::multiply_dw7x7_toeplitz_pair_saturated(slot_u8, slot_u8 + 64 * kTileBytes, bias_base,
                                                    reinterpret_cast<uint8_t *>(out_slot.data), 16);
    }
};

template <class Uses, int kCb, ActMode kAct = ActMode::kNone>
struct UnpackDw7x7ToeplitzStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<Dw7x7ToeplitzOutSlot> out_slot, schedule::Local<Dw7x7UnpackScratch> scratch) {
        static_assert(kParts == 4);
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        Vector<uint8_t> * dst_cb =
            vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                            static_cast<size_t>(cb) * a.dst_cb_bytes);
        const int yq0 = 2 * part.index;
        unpack_dw7x7_toeplitz_4rows(out_slot.data, yq0 + 0, scratch.data, dst_cb + static_cast<size_t>(yq0 + 0) * 32);
        unpack_dw7x7_toeplitz_4rows(out_slot.data, yq0 + 1, scratch.data, dst_cb + static_cast<size_t>(yq0 + 1) * 32);
        if constexpr (kAct != ActMode::kNone) {
            apply_act_cb<kAct>(a.conv.aux, dst_cb, cb, yq0 * 32, (yq0 + 2) * 32);
        }
    }
};

template <class Uses, int kH, int kW, int kCb, PadMode kPad = PadMode::kQuad128>
struct PackDw7x7ToeplitzActStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(kH == 32 && kW == 32);

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Dw7x7ToeplitzActSlot> slot) {
        static_assert(kParts == 4);
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        const Vector<uint8_t> pad = load_pad_vector<kPad>(a.conv.pad_codes, cb);
        const Vector<uint8_t> * src =
            vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.src_img_bytes +
                            static_cast<size_t>(cb) * a.src_cb_bytes);
        pack_dw7x7_toeplitz_act_8ch(src, pad, part.index, slot.data);
    }
};

template <class Uses, int kCb, class WStream>
struct StreamedHmxDw7x7ToeplitzPreExpStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const Uses & a, schedule::Unit unit, schedule::In<Dw7x7ToeplitzActSlot> slot,
                    schedule::Streamed<WStream> w, schedule::Out<Dw7x7ToeplitzOutSlot> out_slot) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const int bi = (a.batch == 1) ? 0 : (unit.index / kCb);
        const int cb = unit.index - bi * kCb;
        const auto * act_u8 = reinterpret_cast<const uint8_t *>(slot.data);
        const uint8_t * w_base = a.template read<SrcBPort>() + static_cast<size_t>(cb) * 112 * kTileBytes;
        const uint8_t * bias_base = w.data + a.stream_b_off + static_cast<size_t>(cb) * 32 * kBiasBytes;
        cnn::multiply_dw7x7_toeplitz_pair_saturated(act_u8, w_base, bias_base,
                                                    reinterpret_cast<uint8_t *>(out_slot.data), 16);
    }
};

}
