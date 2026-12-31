#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/lut.h"

namespace benzene::primitives::planar_int8 {

struct Dw5x5Args {
    DwRef dw{};
    int batch = 1;
    size_t cb_bytes = 0;
    size_t img_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
};

using Dw5x5Uses = schedule::Placed<Dw5x5Args, Reads<SrcPort>, Writes<DstPort>>;

struct OneDwUnit {
    static int units(const Dw5x5Args &) { return 1; }
};

[[gnu::always_inline]] inline Vector<uint8_t> make_dw_t4_perm(Vector<uint8_t> cur, Vector<uint8_t> nxt) {
    return vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
        vector::reinterpret<int16_t>(nxt), vector::reinterpret<int16_t>(vector::slide_down_immediate<2>(cur, cur))));
}

[[gnu::always_inline]] inline Vector<uint8_t> shift_merge_bytes(Vector<uint8_t> low_src, int rshift,
                                                                Vector<uint8_t> high_src, int lshift) {
    return vector::reinterpret<uint8_t>(
        vector::add_shifted_left(vector::reinterpret<int32_t>(vector::reinterpret<uint32_t>(low_src) >> rshift),
                                 vector::reinterpret<int32_t>(high_src), lshift));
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

template <SiluMode kMode>
[[gnu::noinline]] inline void dw5x5_interior_vlut(const Vector<uint8_t> * const rows[5], int xq0, int cnt,
                                                  const Vector<int8_t> * __restrict wv, const uint8_t * __restrict pp,
                                                  Vector<uint8_t> * __restrict dst) {
    static_assert(kMode == SiluMode::kG32U8 || kMode == SiluMode::kG16U7);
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
        if constexpr (kMode == SiluMode::kG32U8) {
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
        if constexpr (kMode == SiluMode::kG32U8) {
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

#pragma clang loop unroll(full)
        for (int dy = 0; dy < 5; dy++) {
            const Vector<int8_t> w = wv[dy];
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

        const Vector<int8_t> w_col4 = wv[5];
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

        acc_buf[i][0] = vector::dot_product_accumulate(a0, t4[4], wv[6]);
        acc_buf[i][1] = vector::dot_product_accumulate(a1, t4[4], wv[7]);
        acc_buf[i][2] = vector::dot_product_accumulate(a2, t4[4], wv[8]);
        acc_buf[i][3] = vector::dot_product_accumulate(a3, t4[4], wv[9]);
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

template <SiluMode kMode>
[[gnu::noinline]] inline void dw5x5_vlut_epilogue(const Vector<int32_t> (*__restrict acc_buf)[4], int cnt,
                                                  const uint8_t * __restrict pp, Vector<uint8_t> * __restrict dst) {
    static_assert(kMode == SiluMode::kG32U8 || kMode == SiluMode::kG16U7);
    const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(pp + 0));
    const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(pp + 128));
    const Vector<uint8_t> t0 = vector::load(pp + 256);
    const Vector<uint8_t> t1 = vector::load(pp + 384);
    const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);
    const Mask m64 = Mask::first_bytes(64);

    for (int i = 0; i < cnt; i++) {
        const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(acc_buf[i][0]) * s_pre + b_pre);
        const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(acc_buf[i][1]) * s_pre + b_pre);
        const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(acc_buf[i][2]) * s_pre + b_pre);
        const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(acc_buf[i][3]) * s_pre + b_pre);
        const Vector<uint8_t> q0123 = vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(i3, i2),
                                                                       vector::pack_to_int16_saturating(i1, i0));
        const Vector<uint8_t> q_nat = vector::interleave_halves(vector::interleave_halves(q0123));
        if constexpr (kMode == SiluMode::kG32U8) {
            dst[i] = vector::lookup_u8_table(q_nat, t0, t1);
        } else {
            const Vector<uint8_t> idx = vector::min(q_nat, v127);
            dst[i] = vector::select(m64, vector::lookup_u7_table(idx, t0), vector::lookup_u7_table(idx, t1));
        }
    }
}

struct DwScratch : schedule::Staging<uint8_t, 6144> {};

template <int kH, int kW, int kCb, SiluMode kMode = SiluMode::kPc>
struct Dw5x5SiluStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kRq = quads_per_row(kW);
    static constexpr int kIntEnd = ((kW & 3) == 0) ? (kRq - 1) : (kRq - 2);
    static constexpr int kChunk = 8;
    static constexpr size_t kParamsCbB = (kMode == SiluMode::kPc) ? kDwParamsPcCbBytes : kDwParamsLutCbBytes;

    template <int kParts>
    static void run(const Dw5x5Uses & a, schedule::Part<kParts> part, schedule::Local<DwScratch> scratch) {
        const int total_rows = a.batch * kCb * kH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const Vector<uint8_t> t0 = vector::interleave_halves(vector::load(vector::kSigmoidLut128));
        const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);

        auto * w_local = reinterpret_cast<Vector<int8_t> *>(scratch.data + 0);
        uint8_t * p_local = scratch.data + 1280;
        auto * acc_buf = reinterpret_cast<Vector<int32_t>(*)[4]>(scratch.data + 2048);

        int prev_cb = -1;
        Vector<uint8_t> pad = Vector<uint8_t>::zero();

        auto run_epilogue = [&](int cnt, Vector<uint8_t> * dst_out) {
            if constexpr (kMode == SiluMode::kPc) {
                dw5x5_silu_epilogue(acc_buf, cnt, p_local, t0, v127, dst_out);
            } else {
                dw5x5_vlut_epilogue<kMode>(acc_buf, cnt, p_local, dst_out);
            }
        };

        int r = r0;
        while (r < r1) {
            const int slice = scalar::fast_div<kH>(r);
            const int y_start = r - slice * kH;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kH, y_start + (r1 - r));

            if (cb != prev_cb) {
                pad = vector::load_unaligned(a.dw.pad_codes + static_cast<size_t>(cb) * 128);
                const Vector<int8_t> * wv = vector::vectors(
                    reinterpret_cast<const int8_t *>(a.dw.weights + static_cast<size_t>(cb) * kDwWeightsCbBytes));
#pragma clang loop unroll(full)
                for (int k = 0; k < 10; k++) w_local[k] = wv[k];
                const Vector<uint8_t> * pv = vector::vectors(a.dw.params + static_cast<size_t>(cb) * kParamsCbB);
                Vector<uint8_t> * pd = vector::vectors(p_local);
                if constexpr (kMode == SiluMode::kPc) {
#pragma clang loop unroll(full)
                    for (int k = 0; k < 5; k++) pd[k] = pv[k];
                } else {
                    pd[0] = pv[0];
                    pd[1] = pv[1];
                    pd[2] = vector::interleave_halves(pv[2]);
                    pd[3] = vector::interleave_halves(pv[3]);
                }
                prev_cb = cb;
            }

            const Vector<uint8_t> * src =
                vector::vectors(a.read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.img_bytes +
                                static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.img_bytes +
                                static_cast<size_t>(cb) * a.cb_bytes);

            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * rows[5];
#pragma clang loop unroll(full)
                for (int dy = 0; dy < 5; dy++) {
                    const int iy = y + dy - 2;
                    rows[dy] = (iy >= 0 && iy < kH) ? (src + static_cast<size_t>(iy) * kRq) : nullptr;
                }
                Vector<uint8_t> * out_row = dst + static_cast<size_t>(y) * kRq;

                if (y >= 2 && y < kH - 2 && kIntEnd > 1) {
                    dw5x5_accum_border<kW>(rows, 0, 1, pad, w_local, acc_buf);
                    run_epilogue(1, out_row);
                    if constexpr (kMode == SiluMode::kPc) {
                        for (int xq0 = 1; xq0 < kIntEnd; xq0 += kChunk) {
                            const int cnt = std::min(kChunk, kIntEnd - xq0);
                            dw5x5_accum_interior(rows, xq0, cnt, w_local, acc_buf);
                            run_epilogue(cnt, out_row + xq0);
                        }
                    } else {
                        dw5x5_interior_vlut<kMode>(rows, 1, kIntEnd - 1, w_local, p_local, out_row + 1);
                    }
                    const int tail_cnt = kRq - kIntEnd;
                    dw5x5_accum_border<kW>(rows, kIntEnd, tail_cnt, pad, w_local, acc_buf);
                    run_epilogue(tail_cnt, out_row + kIntEnd);
                } else {
                    for (int xq0 = 0; xq0 < kRq; xq0 += kChunk) {
                        const int cnt = std::min(kChunk, kRq - xq0);
                        dw5x5_accum_border<kW>(rows, xq0, cnt, pad, w_local, acc_buf);
                        run_epilogue(cnt, out_row + xq0);
                    }
                }
            }
            r += (y_end - y_start);
        }
    }
};

}
