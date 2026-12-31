#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/depthwise5x5.h"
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

struct SiluInplaceArgs {
    const uint8_t * aux = nullptr;
    int total_vecs = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_cb_off = 0;
    size_t dst_vec_off = 0;
};

using SiluInplaceUses = schedule::Placed<SiluInplaceArgs, Updates<DstPort>>;

struct OneSiluUnit {
    static int units(const SiluInplaceArgs &) { return 1; }
};

template <int kOutCb, int kCbStart = 0, SiluMode kMode = SiluMode::kPc>
struct SiluInplaceStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const SiluInplaceUses & a, schedule::Part<kParts> part) {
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
            apply_silu_cb<kMode>(a.aux, base + static_cast<size_t>(gcb) * plane_vecs, gcb, lo, hi);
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
        ring.initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        const uint32_t bytes = static_cast<uint32_t>(static_cast<size_t>(a.rows) * a.row_bytes);
        ring.push(a.write<DstPort>(), a.img_ddr + static_cast<size_t>(a.y_lo) * a.row_bytes, bytes, 1, bytes, bytes);
        ring.drain();
    }
};

struct ResAddArgs {
    AddRef add{};
    int tiles = 0;
    size_t cb_bytes = 0;
};

using ResAddUses = schedule::Placed<ResAddArgs, Reads<SrcPort>, Updates<DstPort>>;

struct OneResAddUnit {
    static int units(const ResAddArgs &) { return 1; }
};

template <int kCb>
struct ResAddStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const ResAddUses & a, schedule::Part<kParts> part) {
        const int n_vecs = a.tiles * kVecsPerTile;
        const int grand = kCb * n_vecs;
        const int w0 = grand * part.index / kParts;
        const int w1 = grand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        for (int cb = 0; cb < kCb; cb++) {
            const int lo = std::max(w0, cb * n_vecs) - cb * n_vecs;
            const int hi = std::min(w1, (cb + 1) * n_vecs) - cb * n_vecs;
            if (lo >= hi) continue;
            const uint8_t * pp = a.add.params + static_cast<size_t>(cb) * kSignedAddParamBytes;
            const Vector<uint8_t> ma = vector::load_unaligned(pp + 0);
            const Vector<uint8_t> mb = vector::load_unaligned(pp + 128);
            const Vector<uint16_t> bpos = vector::load_unaligned(reinterpret_cast<const uint16_t *>(pp + 256));
            const Vector<uint16_t> bneg = vector::load_unaligned(reinterpret_cast<const uint16_t *>(pp + 384));
            const Vector<uint8_t> shift = vector::load_unaligned(pp + 512);
            const Vector<uint8_t> * __restrict pa =
                vector::vectors(a.read<SrcPort>() + static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * __restrict pd =
                vector::vectors(a.write<DstPort>() + static_cast<size_t>(cb) * a.cb_bytes);
            int v = lo;
            for (; v + 3 < hi; v += 4) {
                pd[v + 0] = vector::combine_u8_native_signed(pa[v + 0], pd[v + 0], ma, mb, bpos, bneg, shift);
                pd[v + 1] = vector::combine_u8_native_signed(pa[v + 1], pd[v + 1], ma, mb, bpos, bneg, shift);
                pd[v + 2] = vector::combine_u8_native_signed(pa[v + 2], pd[v + 2], ma, mb, bpos, bneg, shift);
                pd[v + 3] = vector::combine_u8_native_signed(pa[v + 3], pd[v + 3], ma, mb, bpos, bneg, shift);
            }
            for (; v < hi; v++) pd[v] = vector::combine_u8_native_signed(pa[v], pd[v], ma, mb, bpos, bneg, shift);
        }
    }
};

struct SppPoolArgs {
    int batch = 1;
    size_t cb_bytes = 0;
    size_t img_bytes = 0;
};

using SppPoolUses = schedule::Placed<SppPoolArgs, Reads<SrcPort>, Writes<DstPort>>;

struct OneSppUnit {
    static int units(const SppPoolArgs &) { return 1; }
};

template <int kH, int kW, int kCb>
struct SppMaxPoolStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kRq = quads_per_row(kW);
    static constexpr int kTiles = tiles_for_hw(kH, kW);

    static void maxpool5x5_one(const Vector<uint8_t> * __restrict src, Vector<uint8_t> * __restrict dst) {
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        for (int y = 0; y < kH; y++) {
            const int y_lo = std::max(0, y - 2);
            const int y_hi = std::min(kH - 1, y + 2);
            auto vmax_col = [&](int xq) __attribute__((always_inline)) -> Vector<uint8_t> {
                if (xq < 0 || xq >= kRq) return zero;
                Vector<uint8_t> m = src[y_lo * kRq + xq];
                for (int iy = y_lo + 1; iy <= y_hi; iy++) m = vector::max(m, src[iy * kRq + xq]);
                if constexpr ((kW & 3) != 0) {
                    if (xq == kRq - 1) m = vector::select(cnn::row_tail_valid_mask<kW>(), m, zero);
                }
                return m;
            };
            Vector<uint8_t> prev = zero;
            Vector<uint8_t> cur = vmax_col(0);
            Vector<uint8_t> * dr = dst + y * kRq;
            for (int xq = 0; xq < kRq; xq++) {
                const Vector<uint8_t> nxt = vmax_col(xq + 1);
                const Vector<uint8_t> tm2 = shift_merge_bytes(prev, 16, cur, 16);
                const Vector<uint8_t> tm1 = shift_merge_bytes(prev, 24, cur, 8);
                const Vector<uint8_t> tp1 = shift_merge_bytes(cur, 8, nxt, 24);
                const Vector<uint8_t> tp2 = shift_merge_bytes(cur, 16, nxt, 16);
                dr[xq] = vector::max(vector::max(tm2, tm1), vector::max(cur, vector::max(tp1, tp2)));
                prev = cur;
                cur = nxt;
            }
        }
    }

    template <int kParts>
    static void run(const SppPoolUses & a, schedule::Part<kParts> part) {
        const int total = a.batch * kCb;
        const int u0 = total * part.index / kParts;
        const int u1 = total * (part.index + 1) / kParts;
        if (u0 >= u1) return;
        for (int u = u0; u < u1; u++) {
            const int bi = scalar::fast_div<kCb>(u);
            const int cb = u - bi * kCb;
            const Vector<uint8_t> * s0 = vector::vectors(a.read<SrcPort>() + static_cast<size_t>(bi) * a.img_bytes +
                                                         static_cast<size_t>(cb) * a.cb_bytes);
            uint8_t * d_base = a.write<DstPort>() + static_cast<size_t>(bi) * a.img_bytes;
            Vector<uint8_t> * d0 = vector::vectors(d_base + static_cast<size_t>(0 * kCb + cb) * a.cb_bytes);
            Vector<uint8_t> * d1 = vector::vectors(d_base + static_cast<size_t>(1 * kCb + cb) * a.cb_bytes);
            Vector<uint8_t> * d2 = vector::vectors(d_base + static_cast<size_t>(2 * kCb + cb) * a.cb_bytes);
            Vector<uint8_t> * d3 = vector::vectors(d_base + static_cast<size_t>(3 * kCb + cb) * a.cb_bytes);
            for (int v = 0; v < kTiles * kVecsPerTile; v++) d0[v] = s0[v];
            maxpool5x5_one(d0, d1);
            maxpool5x5_one(d1, d2);
            maxpool5x5_one(d2, d3);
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
                    const VectorPair<uint16_t> w0 = vector::widen(src[v]);
                    const VectorPair<uint16_t> w1 = vector::widen(src[v + 1]);
                    const Vector<_Float16> y0_lo =
                        vector::to_float16(vector::reinterpret<int16_t>(w0.low())) * va_lo + vb_lo;
                    const Vector<_Float16> y0_hi =
                        vector::to_float16(vector::reinterpret<int16_t>(w0.high())) * va_hi + vb_hi;
                    const Vector<_Float16> y1_lo =
                        vector::to_float16(vector::reinterpret<int16_t>(w1.low())) * va_lo + vb_lo;
                    const Vector<_Float16> y1_hi =
                        vector::to_float16(vector::reinterpret<int16_t>(w1.high())) * va_hi + vb_hi;
                    dst[v] =
                        vector::pack_to_uint8_saturating(vector::round_to_int16(y0_hi), vector::round_to_int16(y0_lo));
                    dst[v + 1] =
                        vector::pack_to_uint8_saturating(vector::round_to_int16(y1_hi), vector::round_to_int16(y1_lo));
                }
                if (v < n_vecs) {
                    const VectorPair<uint16_t> w0 = vector::widen(src[v]);
                    const Vector<_Float16> y0_lo =
                        vector::to_float16(vector::reinterpret<int16_t>(w0.low())) * va_lo + vb_lo;
                    const Vector<_Float16> y0_hi =
                        vector::to_float16(vector::reinterpret<int16_t>(w0.high())) * va_hi + vb_hi;
                    dst[v] =
                        vector::pack_to_uint8_saturating(vector::round_to_int16(y0_hi), vector::round_to_int16(y0_lo));
                }
            }
        }
    }
};

struct Upsample2xArgs {
    int batch = 1;
    size_t src_cb_bytes = 0;
    size_t src_img_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_img_bytes = 0;
    size_t dst_cb_off = 0;
};

using Upsample2xUses = schedule::Placed<Upsample2xArgs, Reads<SrcPort>, Writes<DstPort>>;

struct OneUpsampleUnit {
    static int units(const Upsample2xArgs &) { return 1; }
};

template <int kInH, int kInW, int kCb>
struct Upsample2xStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutRq = 2 * kInRq;

    template <int kParts>
    static void run(const Upsample2xUses & a, schedule::Part<kParts> part) {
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
            const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>() + static_cast<size_t>(cb) * a.src_cb_bytes +
                                                          static_cast<size_t>(bi) * a.src_img_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes +
                                static_cast<size_t>(bi) * a.dst_img_bytes);
            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * sr = src + y * kInRq;
                Vector<uint8_t> * dr0 = dst + (2 * y) * kOutRq;
                Vector<uint8_t> * dr1 = dst + (2 * y + 1) * kOutRq;
                for (int q = 0; q < kInRq; q++) {
                    const VectorPair<uint8_t> dup = vector::interleave(sr[q], sr[q]);
                    const VectorPair<uint32_t> w_ev_od = vector::deinterleave(vector::reinterpret<uint32_t>(dup.high()),
                                                                              vector::reinterpret<uint32_t>(dup.low()));
                    const Vector<uint8_t> q_lo = vector::reinterpret<uint8_t>(w_ev_od.low());
                    const Vector<uint8_t> q_hi = vector::reinterpret<uint8_t>(w_ev_od.high());
                    dr0[2 * q + 0] = q_lo;
                    dr0[2 * q + 1] = q_hi;
                    dr1[2 * q + 0] = q_lo;
                    dr1[2 * q + 1] = q_hi;
                }
            }
            r += (y_end - y_start);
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

using CopyPlanesUses = schedule::Placed<CopyPlanesArgs, Reads<SrcPort>, Updates<DstPort>>;

struct OneCopyUnit {
    static int units(const CopyPlanesArgs &) { return 1; }
};

template <int kCb>
struct CopyPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const CopyPlanesUses & a, schedule::Part<kParts> part) {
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
                vector::vectors(a.read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes);
            Vector<uint8_t> * d =
                vector::vectors(a.write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes);
            for (int v = lo; v < hi; v++) d[v] = s[v];
        }
    }
};

struct DmaPlanesArgs {
    size_t ddr_off = 0;
    int batch = 1;
    int cb_count = 0;
    size_t img_cb_bytes = 0;
    size_t vtcm_cb_bytes = 0;
    size_t vtcm_cb_off = 0;
};

using DmaLoadUses = schedule::Placed<DmaPlanesArgs, Reads<DdrPort>, Writes<DstPort>>;
using DmaLoadUpdUses = schedule::Placed<DmaPlanesArgs, Reads<DdrPort>, Updates<DstPort>>;
using DmaStoreUses = schedule::Placed<DmaPlanesArgs, Reads<SrcPort>, Writes<DdrPort>>;
using DmaStoreUpdUses = schedule::Placed<DmaPlanesArgs, Reads<SrcPort>, Updates<DdrPort>>;

struct OneDmaUnit {
    static int units(const DmaPlanesArgs &) { return 1; }
};

template <class Uses, bool kToVtcm,
          runtime::DmaBypass kBypass = kToVtcm ? runtime::DmaBypass::kDestination : runtime::DmaBypass::kSource>
struct DmaPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Uses & a, schedule::Local<schedule::LaneRing> ring_l) {
        runtime::DmaRing & ring = *ring_l.data;
        ring.initialize_with_scalar_stores(kBypass);
        const uint32_t row_b = static_cast<uint32_t>(a.img_cb_bytes);
        const uint32_t vtcm_stride = static_cast<uint32_t>(a.vtcm_cb_bytes);
        const uint32_t ddr_stride = static_cast<uint32_t>(a.img_cb_bytes);
        const size_t ddr_img_bytes = static_cast<size_t>(a.cb_count) * a.img_cb_bytes;
        for (int bi = 0; bi < a.batch; bi++) {
            if constexpr (kToVtcm) {
                const uint8_t * dp = a.template read<DdrPort>() + a.ddr_off + static_cast<size_t>(bi) * ddr_img_bytes;
                uint8_t * vp = a.template write<DstPort>() + a.vtcm_cb_off + static_cast<size_t>(bi) * a.img_cb_bytes;
                ring.push(vp, dp, row_b, static_cast<uint32_t>(a.cb_count), vtcm_stride, ddr_stride);
            } else {
                uint8_t * dp = a.template write<DdrPort>() + a.ddr_off + static_cast<size_t>(bi) * ddr_img_bytes;
                const uint8_t * vp =
                    a.template read<SrcPort>() + a.vtcm_cb_off + static_cast<size_t>(bi) * a.img_cb_bytes;
                ring.push(dp, vp, row_b, static_cast<uint32_t>(a.cb_count), ddr_stride, vtcm_stride);
            }
        }
        ring.drain();
    }
};

}
