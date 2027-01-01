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
#include "dsp/vector/vector.h"

namespace benzene::primitives::planar_int8 {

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

struct AvgPoolArgs {
    int blocks = 0;
    int batch = 1;
    int in_y0 = 0;
    int out_y0 = 0;
    int out_h = 0;
    int in_rq = 0;
    int out_rq = 0;
    size_t in_plane_vecs = 0;
    size_t in_cam_vecs = 0;
    size_t out_plane_vecs = 0;
    size_t out_cam_vecs = 0;
};

template <bool kUpdate = false>
using AvgPoolPlaced = UnaryUses<AvgPoolArgs, kUpdate>;
using AvgPoolUses = AvgPoolPlaced<false>;
using AvgPoolUpdUses = AvgPoolPlaced<true>;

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

struct MaxPoolArgs {
    int batch = 1;
    int in_y0 = 0;
    int out_y0 = 0;
    int out_h = 0;
    int in_h_total = 0;
    size_t src_cb_bytes = 0;
    size_t src_img_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_img_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
    const uint8_t * pad_codes = nullptr;
};

template <bool kUpdate = false>
using MaxPoolPlaced = UnaryUses<MaxPoolArgs, kUpdate>;

struct OneMaxPoolUnit {
    static int units(const MaxPoolArgs &) { return 1; }
};

template <class Uses, int kInH, int kInW, int kCb>
struct MaxPool2x2S2Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kOutH = kInH / 2;
    static constexpr int kOutW = kInW / 2;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutRq = quads_per_row(kOutW);

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int out_h = (a.out_h > 0) ? a.out_h : kOutH;
        const int total_rows = a.batch * kCb * out_h;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        int r = r0;
        while (r < r1) {
            const int slice = r / out_h;
            const int y_start = r - slice * out_h;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(out_h, y_start + (r1 - r));
            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes +
                                static_cast<size_t>(bi) * a.src_img_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes +
                                static_cast<size_t>(bi) * a.dst_img_bytes);
            for (int ry = y_start; ry < y_end; ry++) {
                const Vector<uint8_t> * rt = src + static_cast<size_t>(a.in_y0 + 2 * ry) * kInRq;
                const Vector<uint8_t> * rb = src + static_cast<size_t>(a.in_y0 + 2 * ry + 1) * kInRq;
                Vector<uint8_t> * out = dst + static_cast<size_t>(a.out_y0 + ry) * kOutRq;
                for (int oq = 0; oq < kOutRq; oq++) {
                    const Vector<uint8_t> t0 = cnn::load_quad_clamped<kInW>(rt, 2 * oq, zero);
                    const Vector<uint8_t> t1 = cnn::load_quad_clamped<kInW>(rt, 2 * oq + 1, zero);
                    const Vector<uint8_t> b0 = cnn::load_quad_clamped<kInW>(rb, 2 * oq, zero);
                    const Vector<uint8_t> b1 = cnn::load_quad_clamped<kInW>(rb, 2 * oq + 1, zero);
                    out[oq] = cnn::pool_native_quad(t0, t1, b0, b1);
                }
            }
            r += (y_end - y_start);
        }
    }
};

template <class Uses, int kInH, int kInW, int kCb, PadMode kPad = PadMode::kNone>
struct MaxPool3x3S2Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kOutH = (kInH + 1) / 2;
    static constexpr int kOutW = (kInW + 1) / 2;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutRq = quads_per_row(kOutW);

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int out_h = (a.out_h > 0) ? a.out_h : kOutH;
        const int in_h_total = (a.in_h_total > 0) ? a.in_h_total : kInH;
        const int total_rows = a.batch * kCb * out_h;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;
        const Mask mask0 = cnn::byte0_mask();

        int prev_cb = -1;
        Vector<uint8_t> pad = Vector<uint8_t>::zero();
        int r = r0;
        while (r < r1) {
            const int slice = r / out_h;
            const int y_start = r - slice * out_h;
            const int bi = scalar::fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(out_h, y_start + (r1 - r));
            if (cb != prev_cb) {
                pad = load_pad_vector<kPad>(a.pad_codes, cb);
                prev_cb = cb;
            }
            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes +
                                static_cast<size_t>(bi) * a.src_img_bytes);
            Vector<uint8_t> * dst =
                vector::vectors(a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(cb) * a.dst_cb_bytes +
                                static_cast<size_t>(bi) * a.dst_img_bytes);

            for (int ry = y_start; ry < y_end; ry++) {
                const int global_py = a.out_y0 + ry;
                const int iy0 = 2 * global_py - 1;
                const int iy1 = 2 * global_py;
                const int iy2 = 2 * global_py + 1;
                const Vector<uint8_t> * r0p =
                    (iy0 >= 0 && iy0 < in_h_total) ? (src + static_cast<size_t>(iy0 - a.in_y0) * kInRq) : nullptr;
                const Vector<uint8_t> * r1p =
                    (iy1 >= 0 && iy1 < in_h_total) ? (src + static_cast<size_t>(iy1 - a.in_y0) * kInRq) : nullptr;
                const Vector<uint8_t> * r2p =
                    (iy2 >= 0 && iy2 < in_h_total) ? (src + static_cast<size_t>(iy2 - a.in_y0) * kInRq) : nullptr;
                Vector<uint8_t> * out = dst + static_cast<size_t>(global_py) * kOutRq;

                auto vmax_q = [&](int q) __attribute__((always_inline)) -> Vector<uint8_t> {
                    Vector<uint8_t> v = (r1p != nullptr) ? cnn::load_quad_clamped<kInW>(r1p, q, pad) : pad;
                    if (r0p != nullptr) v = vector::max(v, cnn::load_quad_clamped<kInW>(r0p, q, pad));
                    if (r2p != nullptr) v = vector::max(v, cnn::load_quad_clamped<kInW>(r2p, q, pad));
                    return v;
                };

                Vector<uint8_t> prev_q1 = pad;
                for (int oq = 0; oq < kOutRq; oq++) {
                    const Vector<uint8_t> q0 = vmax_q(2 * oq);
                    const Vector<uint8_t> q1 = vmax_q(2 * oq + 1);
                    const Vector<uint8_t> ev_p =
                        vector::pack_low_halves(vector::reinterpret<uint16_t>(q1), vector::reinterpret<uint16_t>(q0));
                    const Vector<uint8_t> od_p =
                        vector::pack_high_halves(vector::reinterpret<uint16_t>(q1), vector::reinterpret<uint16_t>(q0));
                    const Vector<uint8_t> center =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                    const Vector<uint8_t> right =
                        vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                    const Vector<uint8_t> left = vector::select(mask0, vector::rotate_right_bytes(prev_q1, 3),
                                                                vector::rotate_right_bytes(right, 127));
                    prev_q1 = q1;
                    out[oq] = vector::max(vector::max(left, center), right);
                }
            }
            r += (y_end - y_start);
        }
    }
};

template <int kH, int kW>
[[gnu::always_inline]] inline void maxpool5x5_s1_plane(const Vector<uint8_t> * __restrict src,
                                                       Vector<uint8_t> * __restrict dst) {
    constexpr int kRq = quads_per_row(kW);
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

struct SppPoolArgs {
    int batch = 1;
    size_t cb_bytes = 0;
    size_t img_bytes = 0;
};

template <bool kUpdate = false>
using SppPoolPlaced = UnaryUses<SppPoolArgs, kUpdate>;
using SppPoolUses = SppPoolPlaced<false>;

struct OneSppUnit {
    static int units(const SppPoolArgs &) { return 1; }
};

template <class Uses, int kH, int kW, int kCb>
struct MaxPool5x5S1Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int total = a.batch * kCb;
        const int u0 = total * part.index / kParts;
        const int u1 = total * (part.index + 1) / kParts;
        if (u0 >= u1) return;
        for (int u = u0; u < u1; u++) {
            const int bi = scalar::fast_div<kCb>(u);
            const int cb = u - bi * kCb;
            const Vector<uint8_t> * s0 =
                vector::vectors(a.template read<SrcPort>() + static_cast<size_t>(bi) * a.img_bytes +
                                static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * d0 = vector::vectors(a.template write<DstPort>() + static_cast<size_t>(bi) * a.img_bytes +
                                                   static_cast<size_t>(cb) * a.cb_bytes);
            maxpool5x5_s1_plane<kH, kW>(s0, d0);
        }
    }
};

template <int kH, int kW, int kCb>
struct SppMaxPoolStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kTiles = tiles_for_hw(kH, kW);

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
            maxpool5x5_s1_plane<kH, kW>(d0, d1);
            maxpool5x5_s1_plane<kH, kW>(d1, d2);
            maxpool5x5_s1_plane<kH, kW>(d2, d3);
        }
    }
};

struct GlobalAvgPoolArgs {
    int batch = 1;
    size_t src_cb_bytes = 0;
    size_t src_img_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_bytes = 0;
    size_t dst_img_bytes = 0;
    const float * in_q = nullptr;
    const float * out_q = nullptr;
};

using GlobalAvgPoolFp32Uses = schedule::Placed<GlobalAvgPoolArgs, Reads<SrcPort>, Writes<OutFp32Port>>;
template <bool kUpdate = false>
using GlobalAvgPoolU8Placed = UnaryUses<GlobalAvgPoolArgs, kUpdate>;

struct OneGapUnit {
    static int units(const GlobalAvgPoolArgs &) { return 1; }
};

template <class Uses, int kH, int kW, int kCb, bool kOutFp32 = true>
struct GlobalAvgPoolStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kC = kCb * 32;
    static constexpr int kRq = quads_per_row(kW);
    static constexpr int kRem = kW & 3;
    static constexpr uint32_t kOnes = 0x01010101u;
    static constexpr uint32_t kTailPat =
        (kRem == 0) ? 0x01010101u : ((kRem == 1) ? 0x00000001u : ((kRem == 2) ? 0x00000101u : 0x00010101u));

    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const int total = a.batch * kCb;
        const int u0 = total * part.index / kParts;
        const int u1 = total * (part.index + 1) / kParts;
        if (u0 >= u1) return;
        const float inv_hw = 1.0f / static_cast<float>(kH * kW);

        for (int u = u0; u < u1; u++) {
            const int bi = scalar::fast_div<kCb>(u);
            const int cb = u - bi * kCb;
            const Vector<uint8_t> * src =
                vector::vectors(a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(cb) * a.src_cb_bytes +
                                static_cast<size_t>(bi) * a.src_img_bytes);
            Vector<uint32_t> acc = Vector<uint32_t>::zero();
            if constexpr (kRem == 0) {
                const int nq = kH * kRq;
                for (int q = 0; q < nq; q++) acc = vector::dot_product_accumulate_scalar(acc, src[q], kOnes);
            } else {
                for (int y = 0; y < kH; y++) {
                    const Vector<uint8_t> * row = src + static_cast<size_t>(y) * kRq;
                    for (int xq = 0; xq < kRq - 1; xq++) {
                        acc = vector::dot_product_accumulate_scalar(acc, row[xq], kOnes);
                    }
                    acc = vector::dot_product_accumulate_scalar(acc, row[kRq - 1], kTailPat);
                }
            }
            alignas(128) uint32_t sums[32];
            vector::store(sums, acc);

            if constexpr (kOutFp32) {
                float * dst = a.template write<OutFp32Port>() + static_cast<size_t>(bi) * kC + cb * 32;
                if (a.in_q != nullptr) {
                    const float * s_in = a.in_q + cb * 32;
                    const float * z_in = a.in_q + kC + cb * 32;
                    for (int c = 0; c < 32; c++) {
                        dst[c] = (static_cast<float>(sums[c]) * inv_hw - z_in[c]) * s_in[c];
                    }
                } else {
                    for (int c = 0; c < 32; c++) dst[c] = static_cast<float>(sums[c]) * inv_hw;
                }
            } else {
                alignas(128) uint8_t qbuf[128] = {};
                if (a.in_q != nullptr && a.out_q != nullptr) {
                    const float * s_in = a.in_q + cb * 32;
                    const float * z_in = a.in_q + kC + cb * 32;
                    const float * inv_so = a.out_q + cb * 32;
                    const float * z_out = a.out_q + kC + cb * 32;
                    for (int c = 0; c < 32; c++) {
                        const float real_v = (static_cast<float>(sums[c]) * inv_hw - z_in[c]) * s_in[c];
                        const int qv = static_cast<int>(real_v * inv_so[c] + z_out[c] + 0.5f);
                        const uint8_t cl = static_cast<uint8_t>(std::clamp(qv, 0, 255));
                        qbuf[4 * c + 0] = cl;
                        qbuf[4 * c + 1] = cl;
                        qbuf[4 * c + 2] = cl;
                        qbuf[4 * c + 3] = cl;
                    }
                } else {
                    for (int c = 0; c < 32; c++) {
                        const int qv = static_cast<int>(static_cast<float>(sums[c]) * inv_hw + 0.5f);
                        const uint8_t cl = static_cast<uint8_t>(std::clamp(qv, 0, 255));
                        qbuf[4 * c + 0] = cl;
                        qbuf[4 * c + 1] = cl;
                        qbuf[4 * c + 2] = cl;
                        qbuf[4 * c + 3] = cl;
                    }
                }
                const size_t d_img_b = (a.dst_img_bytes != 0) ? a.dst_img_bytes : kTileBytes;
                const size_t d_cb_b = (a.dst_cb_bytes != 0) ? a.dst_cb_bytes : (static_cast<size_t>(a.batch) * d_img_b);
                uint8_t * dst =
                    a.template write<DstPort>() + static_cast<size_t>(cb) * d_cb_b + static_cast<size_t>(bi) * d_img_b;
                vector::store(dst, vector::load(qbuf));
            }
        }
    }
};

}
