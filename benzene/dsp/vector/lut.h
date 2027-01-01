#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"

namespace benzene::vector {

constexpr size_t kSiluPcParamBytes = 10 * kVectorBytes;
constexpr size_t kLutParamBytes = 2 * kVectorBytes;
constexpr size_t kMulParamBytes = 8 * kVectorBytes;

alignas(128) inline constexpr uint8_t kSigmoidLut128[128] = {
    0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,   1,   1,   1,   1,   1,   1,
    1,   2,   2,   2,   2,   3,   3,   3,   4,   4,   5,   5,   6,   7,   8,   9,   10,  11,  13,  14,  16,  18,
    20,  23,  25,  28,  32,  35,  39,  44,  48,  54,  59,  65,  71,  78,  85,  92,  100, 108, 115, 123, 132, 140,
    147, 155, 163, 170, 177, 184, 190, 196, 201, 207, 211, 216, 220, 223, 227, 230, 232, 235, 237, 239, 241, 242,
    244, 245, 246, 247, 248, 249, 250, 250, 251, 251, 252, 252, 252, 253, 253, 253, 253, 254, 254, 254, 254, 254,
    254, 254, 254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
};

BENZENE_VECTOR_FUNCTION Vector<uint8_t> lookup_u7_table(Vector<uint8_t> index, Vector<uint8_t> shuffled_table) {
    Vector<uint8_t> r = lookup_table32<0>(index, shuffled_table);
    r = lookup_table32_or<1>(r, index, shuffled_table);
    r = lookup_table32_or<2>(r, index, shuffled_table);
    r = lookup_table32_or<3>(r, index, shuffled_table);
    return r;
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> lookup_u7_clamped(Vector<uint8_t> index, Vector<uint8_t> shuffled_table,
                                                          Vector<uint8_t> max_index) {
    return lookup_u7_table(min(index, max_index), shuffled_table);
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> lookup_u8_table(Vector<uint8_t> index, Vector<uint8_t> table_lo,
                                                        Vector<uint8_t> table_hi) {
    Vector<uint8_t> r = lookup_table32<0>(index, table_lo);
    r = lookup_table32_or<1>(r, index, table_lo);
    r = lookup_table32_or<2>(r, index, table_lo);
    r = lookup_table32_or<3>(r, index, table_lo);
    r = lookup_table32_or<4>(r, index, table_hi);
    r = lookup_table32_or<5>(r, index, table_hi);
    r = lookup_table32_or<6>(r, index, table_hi);
    r = lookup_table32_or<7>(r, index, table_hi);
    return r;
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> combine_u8_native(Vector<uint8_t> qa, Vector<uint8_t> qb, Vector<uint8_t> ma,
                                                          Vector<uint8_t> mb, Vector<uint16_t> bneg,
                                                          Vector<uint8_t> shift) {
    VectorPair<uint16_t> p = multiply_widening(qa, ma);
    p = multiply_accumulate_widening(p, qb, mb);
    const Vector<uint16_t> lo = subtract_saturate(p.low(), bneg);
    const Vector<uint16_t> hi = subtract_saturate(p.high(), bneg);
    return pack_shift_right_round_saturate(make_pair(hi, lo), shift);
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> combine_u8_native_signed(Vector<uint8_t> qa, Vector<uint8_t> qb,
                                                                 Vector<uint8_t> ma, Vector<uint8_t> mb,
                                                                 Vector<uint16_t> bpos, Vector<uint16_t> bneg,
                                                                 Vector<uint8_t> shift) {
    VectorPair<uint16_t> p = multiply_widening(qa, ma);
    p = multiply_accumulate_widening(p, qb, mb);
    const Vector<uint16_t> lo = subtract_saturate(add_saturate(p.low(), bpos), bneg);
    const Vector<uint16_t> hi = subtract_saturate(add_saturate(p.high(), bpos), bneg);
    return pack_shift_right_round_saturate(make_pair(hi, lo), shift);
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> combine_u8_affine_signed(Vector<uint8_t> qa, Vector<uint8_t> ma,
                                                                 Vector<uint16_t> bpos, Vector<uint16_t> bneg,
                                                                 Vector<uint8_t> shift) {
    const VectorPair<uint16_t> p = multiply_widening(qa, ma);
    const Vector<uint16_t> lo = subtract_saturate(add_saturate(p.low(), bpos), bneg);
    const Vector<uint16_t> hi = subtract_saturate(add_saturate(p.high(), bpos), bneg);
    return pack_shift_right_round_saturate(make_pair(hi, lo), shift);
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> affine_u8_native(Vector<uint8_t> q, Vector<_Float16> alpha_lo,
                                                         Vector<_Float16> alpha_hi, Vector<_Float16> beta_lo,
                                                         Vector<_Float16> beta_hi) {
    const VectorPair<uint16_t> w = widen(q);
    const Vector<_Float16> y_lo = to_float16(reinterpret<int16_t>(w.low())) * alpha_lo + beta_lo;
    const Vector<_Float16> y_hi = to_float16(reinterpret<int16_t>(w.high())) * alpha_hi + beta_hi;
    return pack_to_uint8_saturating(round_to_int16(y_hi), round_to_int16(y_lo));
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> multiply_u8_native(Vector<uint8_t> qa, Vector<uint8_t> qb,
                                                           Vector<_Float16> alpha_lo, Vector<_Float16> alpha_hi,
                                                           Vector<_Float16> ba_lo, Vector<_Float16> ba_hi,
                                                           Vector<_Float16> bb_lo, Vector<_Float16> bb_hi,
                                                           Vector<_Float16> zout_lo, Vector<_Float16> zout_hi) {
    const VectorPair<uint16_t> wa = widen(qa);
    const VectorPair<uint16_t> wb = widen(qb);
    const Vector<_Float16> ua_lo = to_float16(reinterpret<int16_t>(wa.low())) * alpha_lo + ba_lo;
    const Vector<_Float16> ua_hi = to_float16(reinterpret<int16_t>(wa.high())) * alpha_hi + ba_hi;
    const Vector<_Float16> ub_lo = to_float16(reinterpret<int16_t>(wb.low())) * alpha_lo + bb_lo;
    const Vector<_Float16> ub_hi = to_float16(reinterpret<int16_t>(wb.high())) * alpha_hi + bb_hi;
    const Vector<_Float16> y_lo = ua_lo * ub_lo + zout_lo;
    const Vector<_Float16> y_hi = ua_hi * ub_hi + zout_hi;
    return pack_to_uint8_saturating(round_to_int16(y_hi), round_to_int16(y_lo));
}

[[gnu::noinline]] inline void apply_silu_pc_lut_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst, int cb,
                                                   int v0, int v1) {
    const Vector<uint8_t> t0 = interleave_halves(load(kSigmoidLut128));
    const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);
    const Vector<_Float16> * p =
        vectors(reinterpret_cast<const _Float16 *>(param_base + static_cast<size_t>(cb) * kSiluPcParamBytes));
    const Vector<_Float16> s_idx_lo = p[0], s_idx_hi = p[1];
    const Vector<_Float16> b_idx_lo = p[2], b_idx_hi = p[3];
    const Vector<_Float16> s_out_lo = p[4], s_out_hi = p[5];
    const Vector<_Float16> b_out_lo = p[6], b_out_hi = p[7];
    const Vector<_Float16> z_post_lo = p[8], z_post_hi = p[9];

    for (int v = v0; v < v1; v++) {
        const VectorPair<uint16_t> w0 = widen(dst[v]);
        const Vector<_Float16> q0_lo = to_float16(reinterpret<int16_t>(w0.low()));
        const Vector<_Float16> q0_hi = to_float16(reinterpret<int16_t>(w0.high()));
        const Vector<_Float16> i0_lo = q0_lo * s_idx_lo + b_idx_lo;
        const Vector<_Float16> i0_hi = q0_hi * s_idx_hi + b_idx_hi;
        const Vector<_Float16> x0_lo = q0_lo * s_out_lo + b_out_lo;
        const Vector<_Float16> x0_hi = q0_hi * s_out_hi + b_out_hi;
        const Vector<uint8_t> idx0 = min(pack_to_uint8_saturating(round_to_int16(i0_hi), round_to_int16(i0_lo)), v127);
        const Vector<uint8_t> s0 = lookup_u7_table(idx0, t0);
        const VectorPair<uint16_t> sw0 = widen(s0);
        const Vector<_Float16> y0_lo = x0_lo * to_float16(reinterpret<int16_t>(sw0.low())) + z_post_lo;
        const Vector<_Float16> y0_hi = x0_hi * to_float16(reinterpret<int16_t>(sw0.high())) + z_post_hi;
        dst[v] = pack_to_uint8_saturating(round_to_int16(y0_hi), round_to_int16(y0_lo));
    }
}

[[gnu::noinline]] inline void apply_lut_g32_u8_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst, int cb,
                                                  int v0, int v1) {
    const uint8_t * lp = param_base + static_cast<size_t>(cb) * kLutParamBytes;
    const Vector<uint8_t> t0 = interleave_halves(load_unaligned(lp));
    const Vector<uint8_t> t1 = interleave_halves(load_unaligned(lp + 128));
    const int n = v1 - v0;
    const int pairs = n >> 1;
    Vector<uint8_t> * __restrict p = dst + v0;
    for (int i = 0; i < pairs; i++) {
        const Vector<uint8_t> x0 = p[2 * i + 0];
        const Vector<uint8_t> x1 = p[2 * i + 1];
        Vector<uint8_t> r0 = lookup_table32<0>(x0, t0);
        Vector<uint8_t> r1 = lookup_table32<0>(x1, t0);
        r0 = lookup_table32_or<1>(r0, x0, t0);
        r1 = lookup_table32_or<1>(r1, x1, t0);
        r0 = lookup_table32_or<2>(r0, x0, t0);
        r1 = lookup_table32_or<2>(r1, x1, t0);
        r0 = lookup_table32_or<3>(r0, x0, t0);
        r1 = lookup_table32_or<3>(r1, x1, t0);
        r0 = lookup_table32_or<4>(r0, x0, t1);
        r1 = lookup_table32_or<4>(r1, x1, t1);
        r0 = lookup_table32_or<5>(r0, x0, t1);
        r1 = lookup_table32_or<5>(r1, x1, t1);
        r0 = lookup_table32_or<6>(r0, x0, t1);
        r1 = lookup_table32_or<6>(r1, x1, t1);
        r0 = lookup_table32_or<7>(r0, x0, t1);
        r1 = lookup_table32_or<7>(r1, x1, t1);
        p[2 * i + 0] = r0;
        p[2 * i + 1] = r1;
    }
    if (n & 1) {
        p[n - 1] = lookup_u8_table(p[n - 1], t0, t1);
    }
}

[[gnu::noinline]] inline void apply_lut_g16_u7_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst, int cb,
                                                  int v0, int v1) {
    const uint8_t * lp = param_base + static_cast<size_t>(cb) * kLutParamBytes;
    const Vector<uint8_t> t_lo = interleave_halves(load_unaligned(lp));
    const Vector<uint8_t> t_hi = interleave_halves(load_unaligned(lp + 128));
    const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);
    const Mask m64 = Mask::first_bytes(64);
    const int n = v1 - v0;
    const int pairs = n >> 1;
    Vector<uint8_t> * __restrict p = dst + v0;
    for (int i = 0; i < pairs; i++) {
        const Vector<uint8_t> x0 = min(p[2 * i + 0], v127);
        const Vector<uint8_t> x1 = min(p[2 * i + 1], v127);
        Vector<uint8_t> l0 = lookup_table32<0>(x0, t_lo);
        Vector<uint8_t> l1 = lookup_table32<0>(x1, t_lo);
        l0 = lookup_table32_or<1>(l0, x0, t_lo);
        l1 = lookup_table32_or<1>(l1, x1, t_lo);
        l0 = lookup_table32_or<2>(l0, x0, t_lo);
        l1 = lookup_table32_or<2>(l1, x1, t_lo);
        l0 = lookup_table32_or<3>(l0, x0, t_lo);
        l1 = lookup_table32_or<3>(l1, x1, t_lo);
        Vector<uint8_t> h0 = lookup_table32<0>(x0, t_hi);
        Vector<uint8_t> h1 = lookup_table32<0>(x1, t_hi);
        h0 = lookup_table32_or<1>(h0, x0, t_hi);
        h1 = lookup_table32_or<1>(h1, x1, t_hi);
        h0 = lookup_table32_or<2>(h0, x0, t_hi);
        h1 = lookup_table32_or<2>(h1, x1, t_hi);
        h0 = lookup_table32_or<3>(h0, x0, t_hi);
        h1 = lookup_table32_or<3>(h1, x1, t_hi);
        p[2 * i + 0] = select(m64, l0, h0);
        p[2 * i + 1] = select(m64, l1, h1);
    }
    if (n & 1) {
        const Vector<uint8_t> x0 = min(p[n - 1], v127);
        p[n - 1] = select(m64, lookup_u7_table(x0, t_lo), lookup_u7_table(x0, t_hi));
    }
}

[[gnu::noinline]] inline void apply_lut_g32_u7_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst, int cb,
                                                  int v0, int v1) {
    const Vector<uint8_t> t0 = interleave_halves(load_unaligned(param_base + static_cast<size_t>(cb) * kVectorBytes));
    const Vector<uint8_t> v127 = Vector<uint8_t>::splat(127);
    const int n = v1 - v0;
    const int pairs = n >> 1;
    Vector<uint8_t> * __restrict p = dst + v0;
    for (int i = 0; i < pairs; i++) {
        const Vector<uint8_t> x0 = min(p[2 * i + 0], v127);
        const Vector<uint8_t> x1 = min(p[2 * i + 1], v127);
        Vector<uint8_t> r0 = lookup_table32<0>(x0, t0);
        Vector<uint8_t> r1 = lookup_table32<0>(x1, t0);
        r0 = lookup_table32_or<1>(r0, x0, t0);
        r1 = lookup_table32_or<1>(r1, x1, t0);
        r0 = lookup_table32_or<2>(r0, x0, t0);
        r1 = lookup_table32_or<2>(r1, x1, t0);
        r0 = lookup_table32_or<3>(r0, x0, t0);
        r1 = lookup_table32_or<3>(r1, x1, t0);
        p[2 * i + 0] = r0;
        p[2 * i + 1] = r1;
    }
    if (n & 1) {
        p[n - 1] = lookup_u7_clamped(p[n - 1], t0, v127);
    }
}

}
