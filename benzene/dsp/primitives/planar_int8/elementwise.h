#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/lut.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"

namespace benzene::primitives::planar_int8 {

struct LutInplaceArgs {
    const uint8_t * aux = nullptr;
    int total_vecs = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_cb_off = 0;
    size_t dst_vec_off = 0;
};

using LutInplaceUses = schedule::Placed<LutInplaceArgs, Updates<DstPort>>;

struct OneLutUnit {
    static int units(const LutInplaceArgs &) { return 1; }
};

template <int kOutCb, int kCbStart = 0, ActMode kAct = ActMode::kG32U8>
struct LutInplaceStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const LutInplaceUses & a, schedule::Part<kParts> part) {
        const int grand = kOutCb * a.total_vecs;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        Vector<uint8_t> * base = vector::vectors(a.write<DstPort>() + a.dst_cb_off) + a.dst_vec_off;
        for (int c = 0; c < kOutCb; c++) {
            const int lo = std::max(w0, c * a.total_vecs) - c * a.total_vecs;
            const int hi = std::min(w1, (c + 1) * a.total_vecs) - c * a.total_vecs;
            if (lo >= hi) continue;
            const int gcb = kCbStart + c;
            apply_act_cb<kAct>(a.aux, base + static_cast<size_t>(gcb) * plane_vecs, gcb, lo, hi);
        }
    }
};

struct AddArgs {
    AddRef add{};
    int tiles = 0;
    size_t cb_bytes = 0;
    size_t src_cb_off = 0;
    size_t src_b_cb_off = 0;
    size_t dst_cb_off = 0;
};

template <bool kInplace, bool kUpdate = kInplace>
using AddPlaced = std::conditional_t<kInplace, UnaryUses<AddArgs, true>, BinaryUses<AddArgs, kUpdate>>;

struct OneAddUnit {
    static int units(const AddArgs &) { return 1; }
};

template <class Uses, int kCb, bool kInplace = true, bool kSigned = true>
struct AddStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int n_vecs = a.tiles * kVecsPerTile;
        const int grand = kCb * n_vecs;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        constexpr size_t kStride = kSigned ? kSignedAddParamBytes : kAddParamBytes;
        for (int cb = 0; cb < kCb; cb++) {
            const int lo = std::max(w0, cb * n_vecs) - cb * n_vecs;
            const int hi = std::min(w1, (cb + 1) * n_vecs) - cb * n_vecs;
            if (lo >= hi) continue;
            const uint8_t * pp = a.add.params + static_cast<size_t>(cb) * kStride;
            const Vector<uint8_t> ma = vector::load_unaligned(pp + 0);
            const Vector<uint8_t> mb = vector::load_unaligned(pp + 128);
            const Vector<uint8_t> * __restrict pa =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * __restrict pd =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.cb_bytes);
            const Vector<uint8_t> * __restrict pb = nullptr;
            if constexpr (kInplace) {
                pb = pd;
            } else {
                pb = vector::vectors(a.template read<SrcBPort>() + a.src_b_cb_off +
                                     static_cast<size_t>(cb) * a.cb_bytes);
            }
            if constexpr (kSigned) {
                const Vector<uint16_t> bpos = vector::load_unaligned(reinterpret_cast<const uint16_t *>(pp + 256));
                const Vector<uint16_t> bneg = vector::load_unaligned(reinterpret_cast<const uint16_t *>(pp + 384));
                const Vector<uint8_t> shift = vector::load_unaligned(pp + 512);
                int v = lo;
                for (; v + 3 < hi; v += 4) {
                    pd[v + 0] = vector::combine_u8_native_signed(pa[v + 0], pb[v + 0], ma, mb, bpos, bneg, shift);
                    pd[v + 1] = vector::combine_u8_native_signed(pa[v + 1], pb[v + 1], ma, mb, bpos, bneg, shift);
                    pd[v + 2] = vector::combine_u8_native_signed(pa[v + 2], pb[v + 2], ma, mb, bpos, bneg, shift);
                    pd[v + 3] = vector::combine_u8_native_signed(pa[v + 3], pb[v + 3], ma, mb, bpos, bneg, shift);
                }
                for (; v < hi; v++) pd[v] = vector::combine_u8_native_signed(pa[v], pb[v], ma, mb, bpos, bneg, shift);
            } else {
                const Vector<uint16_t> bneg = vector::load_unaligned(reinterpret_cast<const uint16_t *>(pp + 256));
                const Vector<uint8_t> shift = vector::load_unaligned(pp + 384);
                int v = lo;
                for (; v + 3 < hi; v += 4) {
                    pd[v + 0] = vector::combine_u8_native(pa[v + 0], pb[v + 0], ma, mb, bneg, shift);
                    pd[v + 1] = vector::combine_u8_native(pa[v + 1], pb[v + 1], ma, mb, bneg, shift);
                    pd[v + 2] = vector::combine_u8_native(pa[v + 2], pb[v + 2], ma, mb, bneg, shift);
                    pd[v + 3] = vector::combine_u8_native(pa[v + 3], pb[v + 3], ma, mb, bneg, shift);
                }
                for (; v < hi; v++) pd[v] = vector::combine_u8_native(pa[v], pb[v], ma, mb, bneg, shift);
            }
        }
    }
};

template <class Uses, int kCb, bool kInplace = true>
struct FastAddStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int n_vecs = a.tiles * kVecsPerTile;
        const int grand = kCb * n_vecs;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        for (int cb = 0; cb < kCb; cb++) {
            const int lo = std::max(w0, cb * n_vecs) - cb * n_vecs;
            const int hi = std::min(w1, (cb + 1) * n_vecs) - cb * n_vecs;
            if (lo >= hi) continue;
            const Vector<uint8_t> za =
                vector::load_unaligned(a.add.params + static_cast<size_t>(cb) * kFastAddParamBytes);
            const Vector<uint8_t> * __restrict pa =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * __restrict pd =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.cb_bytes);
            const Vector<uint8_t> * __restrict pb = nullptr;
            if constexpr (kInplace) {
                pb = pd;
            } else {
                pb = vector::vectors(a.template read<SrcBPort>() + a.src_b_cb_off +
                                     static_cast<size_t>(cb) * a.cb_bytes);
            }
            int v = lo;
            for (; v + 1 < hi; v += 2) {
                const Vector<uint8_t> a0 = pa[v + 0];
                const Vector<uint8_t> a1 = pa[v + 1];
                const Vector<uint8_t> b0 = pb[v + 0];
                const Vector<uint8_t> b1 = pb[v + 1];
                pd[v + 0] = vector::subtract_saturate(vector::add_saturate(b0, vector::subtract_saturate(a0, za)),
                                                      vector::subtract_saturate(za, a0));
                pd[v + 1] = vector::subtract_saturate(vector::add_saturate(b1, vector::subtract_saturate(a1, za)),
                                                      vector::subtract_saturate(za, a1));
            }
            if (v < hi) {
                const Vector<uint8_t> a0 = pa[v];
                pd[v] = vector::subtract_saturate(vector::add_saturate(pb[v], vector::subtract_saturate(a0, za)),
                                                  vector::subtract_saturate(za, a0));
            }
        }
    }
};

struct MulArgs {
    MulRef mul{};
    int batch = 1;
    int tiles_per_img = 0;
    size_t cb_bytes = 0;
    size_t img_bytes = 0;
    size_t src_cb_off = 0;
    size_t src_b_cb_bytes = 0;
    size_t src_b_img_bytes = 0;
    size_t src_b_cb_off = 0;
    size_t dst_cb_off = 0;
};

template <bool kUpdate = false>
using MulPlaced = BinaryUses<MulArgs, kUpdate>;

struct OneMulUnit {
    static int units(const MulArgs &) { return 1; }
};

template <class Uses, int kCb>
struct MulStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int n_vecs = a.batch * a.tiles_per_img * kVecsPerTile;
        const int grand = kCb * n_vecs;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        const size_t sb_cb = (a.src_b_cb_bytes != 0) ? a.src_b_cb_bytes : a.cb_bytes;
        for (int cb = 0; cb < kCb; cb++) {
            const int lo = std::max(w0, cb * n_vecs) - cb * n_vecs;
            const int hi = std::min(w1, (cb + 1) * n_vecs) - cb * n_vecs;
            if (lo >= hi) continue;
            const uint8_t * pp = a.mul.params + static_cast<size_t>(cb) * kMulParamBytes;
            const Vector<_Float16> alpha_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 0));
            const Vector<_Float16> alpha_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 128));
            const Vector<_Float16> ba_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 256));
            const Vector<_Float16> ba_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 384));
            const Vector<_Float16> bb_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 512));
            const Vector<_Float16> bb_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 640));
            const Vector<_Float16> zo_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 768));
            const Vector<_Float16> zo_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 896));
            const Vector<uint8_t> * __restrict pa =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.cb_bytes);
            const Vector<uint8_t> * __restrict pb =
                vector::vectors(a.template read<SrcBPort>() + a.src_b_cb_off + static_cast<size_t>(cb) * sb_cb);
            Vector<uint8_t> * __restrict pd =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.cb_bytes);
            for (int v = lo; v < hi; v++) {
                pd[v] = vector::multiply_u8_native(pa[v], pb[v], alpha_lo, alpha_hi, ba_lo, ba_hi, bb_lo, bb_hi, zo_lo,
                                                   zo_hi);
            }
        }
    }
};

template <class Uses, int kCb>
struct MulChannelStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    [[gnu::always_inline]] static bool mask_any(Mask m) {
        const Vector<uint32_t> v = vector::pattern_where<uint32_t>(m, 0x01010101u);
        Vector<uint32_t> r = v | vector::rotate_right_bytes(v, 64);
        r = r | vector::rotate_right_bytes(r, 32);
        r = r | vector::rotate_right_bytes(r, 16);
        r = r | vector::rotate_right_bytes(r, 8);
        r = r | vector::rotate_right_bytes(r, 4);
        return vector::extract_word(r, 0) != 0;
    }

    [[gnu::always_inline]] static void run_affine_q(const Vector<uint8_t> * __restrict pa,
                                                    Vector<uint8_t> * __restrict pd, int n_vecs,
                                                    Vector<_Float16> eff_a_lo, Vector<_Float16> eff_a_hi,
                                                    Vector<_Float16> eff_b_lo, Vector<_Float16> eff_b_hi,
                                                    _Float16 scale_hf, uint8_t shift_u8) {
        const Vector<_Float16> zero_hf = Vector<_Float16>::zero();
        const Vector<_Float16> sc_hf = Vector<_Float16>::splat(scale_hf);
        const Vector<uint8_t> ma =
            vector::pack_to_uint8_saturating(vector::round_to_int16(vector::max(eff_a_hi, zero_hf) * sc_hf),
                                             vector::round_to_int16(vector::max(eff_a_lo, zero_hf) * sc_hf));
        const Vector<int16_t> bp_lo = vector::round_to_int16(vector::max(eff_b_lo, zero_hf) * sc_hf);
        const Vector<int16_t> bp_hi = vector::round_to_int16(vector::max(eff_b_hi, zero_hf) * sc_hf);
        const Vector<int16_t> bn_lo = vector::round_to_int16(vector::max(zero_hf - eff_b_lo, zero_hf) * sc_hf);
        const Vector<int16_t> bn_hi = vector::round_to_int16(vector::max(zero_hf - eff_b_hi, zero_hf) * sc_hf);
        const Vector<uint16_t> bpos =
            vector::pack_low_halves(vector::reinterpret<uint32_t>(bp_hi), vector::reinterpret<uint32_t>(bp_lo));
        const Vector<uint16_t> bneg =
            vector::pack_low_halves(vector::reinterpret<uint32_t>(bn_hi), vector::reinterpret<uint32_t>(bn_lo));
        const Vector<uint8_t> sh = Vector<uint8_t>::splat(shift_u8);
        int v = 0;
        for (; v + 3 < n_vecs; v += 4) {
            pd[v + 0] = vector::combine_u8_affine_signed(pa[v + 0], ma, bpos, bneg, sh);
            pd[v + 1] = vector::combine_u8_affine_signed(pa[v + 1], ma, bpos, bneg, sh);
            pd[v + 2] = vector::combine_u8_affine_signed(pa[v + 2], ma, bpos, bneg, sh);
            pd[v + 3] = vector::combine_u8_affine_signed(pa[v + 3], ma, bpos, bneg, sh);
        }
        for (; v < n_vecs; v++) pd[v] = vector::combine_u8_affine_signed(pa[v], ma, bpos, bneg, sh);
    }

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int total = a.batch * kCb;
        const int u0 = total * part.index / kParts;
        const int u1 = total * (part.index + 1) / kParts;
        if (u0 >= u1) return;
        const int n_vecs = a.tiles_per_img * kVecsPerTile;
        const size_t img_b = (a.img_bytes != 0) ? a.img_bytes : (static_cast<size_t>(a.tiles_per_img) * kTileBytes);
        const size_t sb_img = (a.src_b_img_bytes != 0) ? a.src_b_img_bytes : kTileBytes;
        const size_t sb_cb = (a.src_b_cb_bytes != 0) ? a.src_b_cb_bytes : (static_cast<size_t>(a.batch) * sb_img);
        const Vector<_Float16> neg_eps = Vector<_Float16>::splat(static_cast<_Float16>(-0.001f));
        const Vector<_Float16> q6_max_a = Vector<_Float16>::splat(static_cast<_Float16>(3.0f));
        const Vector<_Float16> q6_max_b = Vector<_Float16>::splat(static_cast<_Float16>(256.0f));
        const Vector<_Float16> q6_min_b = Vector<_Float16>::splat(static_cast<_Float16>(-500.0f));
        const Vector<_Float16> q5_max_a = Vector<_Float16>::splat(static_cast<_Float16>(6.0f));
        const Vector<_Float16> q5_max_b = Vector<_Float16>::splat(static_cast<_Float16>(512.0f));
        const Vector<_Float16> q5_min_b = Vector<_Float16>::splat(static_cast<_Float16>(-512.0f));

        for (int u = u0; u < u1; u++) {
            const int bi = scalar::fast_div<kCb>(u);
            const int cb = u - bi * kCb;
            const uint8_t * pp = a.mul.params + static_cast<size_t>(cb) * kMulParamBytes;
            const Vector<_Float16> alpha_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 0));
            const Vector<_Float16> alpha_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 128));
            const Vector<_Float16> ba_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 256));
            const Vector<_Float16> ba_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 384));
            const Vector<_Float16> bb_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 512));
            const Vector<_Float16> bb_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 640));
            const Vector<_Float16> zo_lo = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 768));
            const Vector<_Float16> zo_hi = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 896));
            const Vector<uint8_t> qb = vector::load(a.template read<SrcBPort>() + a.src_b_cb_off +
                                                    static_cast<size_t>(cb) * sb_cb + static_cast<size_t>(bi) * sb_img);
            const VectorPair<uint16_t> wb = vector::widen(qb);
            const Vector<_Float16> ub_lo =
                vector::to_float16(vector::reinterpret<int16_t>(wb.low())) * alpha_lo + bb_lo;
            const Vector<_Float16> ub_hi =
                vector::to_float16(vector::reinterpret<int16_t>(wb.high())) * alpha_hi + bb_hi;
            const Vector<_Float16> eff_a_lo = alpha_lo * ub_lo;
            const Vector<_Float16> eff_a_hi = alpha_hi * ub_hi;
            const Vector<_Float16> eff_b_lo = ba_lo * ub_lo + zo_lo;
            const Vector<_Float16> eff_b_hi = ba_hi * ub_hi + zo_hi;
            const Vector<uint8_t> * __restrict pa =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.cb_bytes +
                                static_cast<size_t>(bi) * img_b);
            Vector<uint8_t> * __restrict pd =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.cb_bytes +
                                static_cast<size_t>(bi) * img_b);

            if (n_vecs >= 16) {
                const Mask neg_a = (neg_eps > eff_a_lo) | (neg_eps > eff_a_hi);
                const Mask bad_q6 = neg_a | (eff_a_lo > q6_max_a) | (eff_a_hi > q6_max_a) | (eff_b_lo > q6_max_b) |
                                    (eff_b_hi > q6_max_b) | (q6_min_b > eff_b_lo) | (q6_min_b > eff_b_hi);
                if (!mask_any(bad_q6)) {
                    run_affine_q(pa, pd, n_vecs, eff_a_lo, eff_a_hi, eff_b_lo, eff_b_hi, static_cast<_Float16>(64.0f),
                                 6);
                    continue;
                }
                const Mask bad_q5 = neg_a | (eff_a_lo > q5_max_a) | (eff_a_hi > q5_max_a) | (eff_b_lo > q5_max_b) |
                                    (eff_b_hi > q5_max_b) | (q5_min_b > eff_b_lo) | (q5_min_b > eff_b_hi);
                if (!mask_any(bad_q5)) {
                    run_affine_q(pa, pd, n_vecs, eff_a_lo, eff_a_hi, eff_b_lo, eff_b_hi, static_cast<_Float16>(32.0f),
                                 5);
                    continue;
                }
            }

            int v = 0;
            for (; v + 1 < n_vecs; v += 2) {
                pd[v + 0] = vector::affine_u8_native(pa[v + 0], eff_a_lo, eff_a_hi, eff_b_lo, eff_b_hi);
                pd[v + 1] = vector::affine_u8_native(pa[v + 1], eff_a_lo, eff_a_hi, eff_b_lo, eff_b_hi);
            }
            if (v < n_vecs) pd[v] = vector::affine_u8_native(pa[v], eff_a_lo, eff_a_hi, eff_b_lo, eff_b_hi);
        }
    }
};

struct CaArgs {
    CaRef ca{};
    int batch = 1;
    size_t cb_bytes = 0;
    size_t img_bytes = 0;
};

using CaGapUses = schedule::Placed<CaArgs, Reads<SrcPort>, Reads<SrcBPort>, Writes<TmpPort>>;
using CaScaleUses = schedule::Placed<CaArgs, Reads<SrcPort>, Reads<SrcBPort>, Reads<TmpPort>, Writes<DstPort>>;

struct OneCaUnit {
    static int units(const CaArgs &) { return 1; }
};

template <int kH, int kW, int kCb>
struct CaGapStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kC = kCb * 32;
    static constexpr int kMidCb = kCb / 2;
    static constexpr int kRq = quads_per_row(kW);

    template <int kParts>
    static void run(const CaGapUses & a, schedule::Part<kParts> part) {
        const int total = a.batch * kCb;
        const int u0 = total * part.index / kParts;
        const int u1 = total * (part.index + 1) / kParts;
        if (u0 >= u1) return;
        const float inv_hw = 1.0f / static_cast<float>(kH * kW);
        const float * s_in = a.ca.in_q;
        const float * z_in = a.ca.in_q + kC;
        constexpr int kRem = kW & 3;
        constexpr uint32_t kTailPat =
            (kRem == 0) ? 0x01010101u : ((kRem == 1) ? 0x00000001u : ((kRem == 2) ? 0x00000101u : 0x00010101u));
        constexpr uint32_t kOnes = 0x01010101u;

        for (int u = u0; u < u1; u++) {
            const int bi = scalar::fast_div<kCb>(u);
            const int cb = u - bi * kCb;
            _Float16 * gap_hf = reinterpret_cast<_Float16 *>(a.write<TmpPort>()) + static_cast<size_t>(bi) * kC;
            const uint8_t * base =
                (cb < kMidCb)
                    ? (a.read<SrcPort>() + static_cast<size_t>(cb) * a.cb_bytes + static_cast<size_t>(bi) * a.img_bytes)
                    : (a.read<SrcBPort>() + static_cast<size_t>(cb - kMidCb) * a.cb_bytes +
                       static_cast<size_t>(bi) * a.img_bytes);
            const Vector<uint8_t> * src = vector::vectors(base);
            Vector<uint32_t> acc = Vector<uint32_t>::zero();
            if constexpr (kRem == 0) {
                const int nq = kH * kRq;
                for (int q = 0; q < nq; q++) acc = vector::dot_product_accumulate_scalar(acc, src[q], kOnes);
            } else {
                for (int y = 0; y < kH; y++) {
                    const Vector<uint8_t> * r = src + y * kRq;
                    for (int xq = 0; xq < kRq - 1; xq++) acc = vector::dot_product_accumulate_scalar(acc, r[xq], kOnes);
                    acc = vector::dot_product_accumulate_scalar(acc, r[kRq - 1], kTailPat);
                }
            }
            alignas(128) uint32_t sums[32];
            vector::store(sums, acc);
            for (int c = 0; c < 32; c++) {
                const int gc = cb * 32 + c;
                gap_hf[gc] = static_cast<_Float16>((static_cast<float>(sums[c]) * inv_hw - z_in[gc]) * s_in[gc]);
            }
        }
    }
};

template <int kH, int kW, int kCb, int kMaxB = 8>
struct CaScaleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kC = kCb * 32;
    static constexpr int kMidCb = kCb / 2;
    static constexpr int kTiles = tiles_for_hw(kH, kW);

    template <int kParts>
    static void run(const CaScaleUses & a, schedule::Part<kParts> part) {
        const int cb0 = kCb * part.index / kParts;
        const int cb1 = kCb * (part.index + 1) / kParts;
        if (cb0 >= cb1) return;
        const _Float16 * gap_vtcm = reinterpret_cast<const _Float16 *>(a.read<TmpPort>());
        const float * s_in = a.ca.in_q;
        const float * z_in = a.ca.in_q + kC;
        const float * inv_s_out = a.ca.out_q;
        const float * z_out = a.ca.out_q + kC;
        const int n_vecs = kTiles * kVecsPerTile;
        const int B = a.batch;
        static_assert(kC % 64 == 0);
        constexpr int kHalfVecs = kC / 64;

        for (int cb = cb0; cb < cb1; cb++) {
            alignas(128) _Float16 al_lo[kMaxB][64], al_hi[kMaxB][64], be_lo[kMaxB][64], be_hi[kMaxB][64];
            for (int c = 0; c < 32; c += 2) {
                const int oc0 = cb * 32 + c;
                const int oc1 = oc0 + 1;
                const _Float16 * w0 = a.ca.fc_weights + static_cast<size_t>(oc0) * kC;
                const _Float16 * w1 = a.ca.fc_weights + static_cast<size_t>(oc1) * kC;
                if (oc0 + 4 < cb1 * 32) {
                    vector::prefetch_to_l2(a.ca.fc_weights + static_cast<size_t>(oc0 + 4) * kC, kC * 2, kC * 2, 2);
                }

                for (int b0 = 0; b0 < B; b0 += 5) {
                    const int nb = std::min(5, B - b0);
                    Vector<float> a0[5] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                           Vector<float>::zero(), Vector<float>::zero()};
                    Vector<float> a1[5] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                           Vector<float>::zero(), Vector<float>::zero()};
                    const Vector<_Float16> * g0 = vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 0) * kC);
                    const Vector<_Float16> * g1 =
                        (nb > 1) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 1) * kC) : g0;
                    const Vector<_Float16> * g2 =
                        (nb > 2) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 2) * kC) : g0;
                    const Vector<_Float16> * g3 =
                        (nb > 3) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 3) * kC) : g0;
                    const Vector<_Float16> * g4 =
                        (nb > 4) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 4) * kC) : g0;

                    for (int h = 0; h < kHalfVecs; h++) {
                        const Vector<_Float16> wv0 = vector::load_unaligned(w0 + 64 * h);
                        const Vector<_Float16> wv1 = vector::load_unaligned(w1 + 64 * h);
                        const Vector<_Float16> gv0 = g0[h];
                        a0[0] = vector::dot_product_accumulate(a0[0], wv0, gv0);
                        a1[0] = vector::dot_product_accumulate(a1[0], wv1, gv0);
                        if (nb > 1) {
                            const Vector<_Float16> gv1 = g1[h];
                            a0[1] = vector::dot_product_accumulate(a0[1], wv0, gv1);
                            a1[1] = vector::dot_product_accumulate(a1[1], wv1, gv1);
                        }
                        if (nb > 2) {
                            const Vector<_Float16> gv2 = g2[h];
                            a0[2] = vector::dot_product_accumulate(a0[2], wv0, gv2);
                            a1[2] = vector::dot_product_accumulate(a1[2], wv1, gv2);
                        }
                        if (nb > 3) {
                            const Vector<_Float16> gv3 = g3[h];
                            a0[3] = vector::dot_product_accumulate(a0[3], wv0, gv3);
                            a1[3] = vector::dot_product_accumulate(a1[3], wv1, gv3);
                        }
                        if (nb > 4) {
                            const Vector<_Float16> gv4 = g4[h];
                            a0[4] = vector::dot_product_accumulate(a0[4], wv0, gv4);
                            a1[4] = vector::dot_product_accumulate(a1[4], wv1, gv4);
                        }
                    }

                    vector::sum_to_all_lanes_batch<5>(a0);
                    vector::sum_to_all_lanes_batch<5>(a1);
                    alignas(128) float s0_buf[32], s1_buf[32];
                    vector::store(s0_buf, vector::collect_lane0_of_four(a0[0], a0[1], a0[2], a0[3]));
                    vector::store(s1_buf, vector::collect_lane0_of_four(a1[0], a1[1], a1[2], a1[3]));
                    if (nb > 4) {
                        s0_buf[4] = vector::extract_lane(a0[4], 0);
                        s1_buf[4] = vector::extract_lane(a1[4], 0);
                    }

                    auto store_ch = [&](int lc, int oc, const float * sbuf) {
                        const float fcb = a.ca.fc_bias[oc];
                        const float sin_c = s_in[oc];
                        const float zin_c = z_in[oc];
                        const float iso_c = inv_s_out[oc];
                        const float zout_c = z_out[oc];
                        for (int k = 0; k < nb; k++) {
                            const int bi = b0 + k;
                            const float sum = sbuf[k] + fcb;
                            const float hs = std::min(1.0f, std::max(0.0f, sum * (1.0f / 6.0f) + 0.5f));
                            const float alpha = sin_c * hs * iso_c;
                            const float beta = zout_c - zin_c * alpha;
                            const _Float16 ah = static_cast<_Float16>(alpha);
                            const _Float16 bh = static_cast<_Float16>(beta);
                            if (lc < 16) {
                                for (int p = 0; p < 4; p++) {
                                    al_lo[bi][lc * 4 + p] = ah;
                                    be_lo[bi][lc * 4 + p] = bh;
                                }
                            } else {
                                for (int p = 0; p < 4; p++) {
                                    al_hi[bi][(lc - 16) * 4 + p] = ah;
                                    be_hi[bi][(lc - 16) * 4 + p] = bh;
                                }
                            }
                        }
                    };
                    store_ch(c, oc0, s0_buf);
                    store_ch(c + 1, oc1, s1_buf);
                }
            }
            for (int bi = 0; bi < B; bi++) {
                const Vector<_Float16> va_lo = vector::load(al_lo[bi]);
                const Vector<_Float16> va_hi = vector::load(al_hi[bi]);
                const Vector<_Float16> vb_lo = vector::load(be_lo[bi]);
                const Vector<_Float16> vb_hi = vector::load(be_hi[bi]);
                const uint8_t * s_ptr = (cb < kMidCb)
                                            ? (a.read<SrcPort>() + static_cast<size_t>(cb) * a.cb_bytes +
                                               static_cast<size_t>(bi) * a.img_bytes)
                                            : (a.read<SrcBPort>() + static_cast<size_t>(cb - kMidCb) * a.cb_bytes +
                                               static_cast<size_t>(bi) * a.img_bytes);
                uint8_t * d_ptr =
                    a.write<DstPort>() + static_cast<size_t>(cb) * a.cb_bytes + static_cast<size_t>(bi) * a.img_bytes;
                const Vector<uint8_t> * __restrict src = vector::vectors(s_ptr);
                Vector<uint8_t> * __restrict dst = vector::vectors(d_ptr);
                int v = 0;
                for (; v + 1 < n_vecs; v += 2) {
                    dst[v + 0] = vector::affine_u8_native(src[v + 0], va_lo, va_hi, vb_lo, vb_hi);
                    dst[v + 1] = vector::affine_u8_native(src[v + 1], va_lo, va_hi, vb_lo, vb_hi);
                }
                if (v < n_vecs) dst[v] = vector::affine_u8_native(src[v], va_lo, va_hi, vb_lo, vb_hi);
            }
        }
    }
};

struct CopyPlanesArgs {
    int tiles = 0;
    size_t src_cb_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
};

template <bool kUpdate = true>
using CopyPlanesPlaced = UnaryUses<CopyPlanesArgs, kUpdate>;
using CopyPlanesUses = CopyPlanesPlaced<true>;

struct OneCopyUnit {
    static int units(const CopyPlanesArgs &) { return 1; }
};

template <class Uses, int kCb>
struct CopyPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int n_vecs = a.tiles * kVecsPerTile;
        const int grand = kCb * n_vecs;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        for (int cb = 0; cb < kCb; cb++) {
            const int lo = std::max(w0, cb * n_vecs) - cb * n_vecs;
            const int hi = std::min(w1, (cb + 1) * n_vecs) - cb * n_vecs;
            if (lo >= hi) continue;
            const Vector<uint8_t> * s =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes);
            Vector<uint8_t> * d =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes);
            for (int v = lo; v < hi; v++) d[v] = s[v];
        }
    }
};

struct DmaRgbStripArgs {
    const uint8_t * img_ddr = nullptr;
    int y_lo = 0;
    int rows = 0;
    size_t row_bytes = 0;
};

using DmaRgbStripUses = schedule::Placed<DmaRgbStripArgs, Writes<DstPort>>;

struct OneRgbDmaUnit {
    static int units(const DmaRgbStripArgs &) { return 1; }
};

struct DmaRgbStripStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const DmaRgbStripUses & a, schedule::Local<schedule::LaneRing> ring_l) {
        runtime::DmaRing & ring = *ring_l.data;
        ring.initialize_single(runtime::DmaBypass::kBoth);
        const uint32_t bytes = static_cast<uint32_t>(static_cast<size_t>(a.rows) * a.row_bytes);
        ring.push(a.write<DstPort>(), a.img_ddr + static_cast<size_t>(a.y_lo) * a.row_bytes, bytes, 1, bytes, bytes);
        ring.drain();
    }
};

struct ContiguousDmaArgs {
    size_t ddr_off = 0;
    size_t num_bytes = 0;
    size_t vtcm_byte_off = 0;
};

struct OneContiguousUnit {
    static int units(const ContiguousDmaArgs &) { return 1; }
};

template <class Uses, bool kToVtcm, runtime::DmaBypass kBypass>
struct ContiguousDmaStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Uses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_single(kBypass);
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

struct DmaPlanesArgs {
    size_t ddr_off = 0;
    int batch = 1;
    int cb_count = 0;
    size_t img_cb_bytes = 0;
    size_t vtcm_cb_bytes = 0;
    size_t vtcm_cb_off = 0;
    size_t ddr_cb_stride = 0;
    size_t ddr_tile_off = 0;
    size_t ddr_img_bytes = 0;
};

struct OneDmaUnit {
    static int units(const DmaPlanesArgs &) { return 1; }
};

template <class Uses, bool kToVtcm,
          runtime::DmaBypass kBypass = kToVtcm ? runtime::DmaBypass::kDestination : runtime::DmaBypass::kSource>
struct DmaPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Uses & a, schedule::Local<schedule::LaneRing> ring_l) {
        runtime::DmaRing & ring = *ring_l.data;
        ring.initialize_single(kBypass);
        const uint32_t row_b = static_cast<uint32_t>(a.img_cb_bytes);
        const uint32_t vtcm_stride = static_cast<uint32_t>(
            (a.vtcm_cb_bytes != 0) ? a.vtcm_cb_bytes : (static_cast<size_t>(a.batch) * a.img_cb_bytes));
        const uint32_t ddr_stride = static_cast<uint32_t>((a.ddr_cb_stride != 0) ? a.ddr_cb_stride : a.img_cb_bytes);
        const size_t ddr_img_b =
            (a.ddr_img_bytes != 0) ? a.ddr_img_bytes : (static_cast<size_t>(a.cb_count) * a.img_cb_bytes);
        for (int bi = 0; bi < a.batch; bi++) {
            if constexpr (kToVtcm) {
                const uint8_t * dp =
                    a.template read<DdrPort>() + a.ddr_off + static_cast<size_t>(bi) * ddr_img_b + a.ddr_tile_off;
                uint8_t * vp = a.template write<DstPort>() + a.vtcm_cb_off + static_cast<size_t>(bi) * a.img_cb_bytes;
                ring.push(vp, dp, row_b, static_cast<uint32_t>(a.cb_count), vtcm_stride, ddr_stride);
            } else {
                uint8_t * dp =
                    a.template write<DdrPort>() + a.ddr_off + static_cast<size_t>(bi) * ddr_img_b + a.ddr_tile_off;
                const uint8_t * vp =
                    a.template read<SrcPort>() + a.vtcm_cb_off + static_cast<size_t>(bi) * a.img_cb_bytes;
                ring.push(dp, vp, row_b, static_cast<uint32_t>(a.cb_count), ddr_stride, vtcm_stride);
            }
        }
        ring.drain();
    }
};

}
