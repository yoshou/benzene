#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/rtdetrv2/rtdetrv2.h"
#include "dsp/models/rtdetrv2/w8a8_ops.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {
namespace {

namespace rtd = protocol::rtdetrv2;
namespace conv_part = rtd::sat_conv_part;
namespace aifi_part = rtd::aifi_meta_part;
namespace cnn = tile::cnn_int8;
namespace i8 = tile::int8;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kWorkers = runtime::kHvxThreads;
constexpr size_t kTileB = tile::kTileBytes;
constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kBiasB = cnn::kBiasBlockBytes;
constexpr size_t kAddParamB = 512;
constexpr size_t kSignedAddParamB = 640;

constexpr int kImgSize = rtd::kImageSize;  // 640
constexpr int kH1 = 320;
constexpr int kH2 = 160;
constexpr int kH3 = 80;
constexpr int kH4 = 40;
constexpr int kH5 = 20;

constexpr int kRq1 = 80;  // 320 / 4 -> 5 tiles/row
constexpr int kRq2 = 40;  // 160 / 4 -> 400 tiles/cb
constexpr int kRq3 = 20;  // 80 / 4  -> 100 tiles/cb
constexpr int kRq4 = 10;  // 40 / 4  -> 25 tiles/cb
constexpr int kRq5 = 5;   // 20 / 4  -> 7 tiles/cb (100 valid quads, 112 padded)

constexpr int kT2 = 400;
constexpr int kT3 = 100;
constexpr int kT4 = 25;
constexpr int kT5 = 7;

constexpr size_t kP3ImgBytes = 8 * kT3 * kTileB;   // 1,638,400 B
constexpr size_t kC3ImgBytes = 32 * kT4 * kTileB;  // 1,638,400 B
constexpr size_t kL4ImgBytes = 8 * kT4 * kTileB;   //   409,600 B
constexpr size_t kL5ImgBytes = 8 * kT5 * kTileB;   //   114,688 B
constexpr size_t kD4ImgBytes = 8 * kT4 * kTileB;   //   409,600 B
constexpr size_t kMemCbStride = static_cast<size_t>(rtd::kMemTiles) * kTileB;  // 270,336 B
constexpr size_t kMemImgBytes = static_cast<size_t>(rtd::kMemU8ImgBytes);      // 2,162,688 B

struct AlignedDeleter {
    void operator()(uint8_t * p) const { std::free(p); }
};
using AlignedBuf = std::unique_ptr<uint8_t[], AlignedDeleter>;

AlignedBuf alloc_aligned(size_t bytes) {
    void * p = nullptr;
    if (posix_memalign(&p, kTileB, ((bytes + kTileB - 1) / kTileB) * kTileB) != 0) return nullptr;
    return AlignedBuf(static_cast<uint8_t *>(p));
}

// Persistent DDR scratch allocated once per session and reused across calls (accessed strictly via DmaBypass::kBoth UDMA).
struct Workspace {
    int capacity = 0;
    AlignedBuf p3_ddr;
    AlignedBuf c3_ddr;
    AlignedBuf l4_ddr;
    AlignedBuf l5_ddr;
    AlignedBuf d4_ddr;
    AlignedBuf memory_u8;

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const int cap = (batch < 2) ? 2 : batch;
        p3_ddr = alloc_aligned(static_cast<size_t>(cap) * kP3ImgBytes);
        c3_ddr = alloc_aligned(static_cast<size_t>(cap) * kC3ImgBytes);
        l4_ddr = alloc_aligned(static_cast<size_t>(cap) * kL4ImgBytes);
        l5_ddr = alloc_aligned(static_cast<size_t>(cap) * kL5ImgBytes);
        d4_ddr = alloc_aligned(static_cast<size_t>(cap) * kD4ImgBytes);
        memory_u8 = alloc_aligned(static_cast<size_t>(cap) * kMemImgBytes);
        if (!p3_ddr || !c3_ddr || !l4_ddr || !l5_ddr || !d4_ddr || !memory_u8) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        // Flush any stale L2 lines on newly allocated heap pages before DmaBypass::kBoth UDMA traffic.
        runtime::flush_data_cache();
        capacity = cap;
        return {};
    }
};

struct ConvRef {
    const uint8_t * weights;
    const uint8_t * out_blocks;
    const uint8_t * aux;
    const uint8_t * pad_codes;
};

template <int kDiv>
[[gnu::always_inline]] inline int fast_div(int x) {
    static_assert(kDiv >= 1 && kDiv <= 256);
    if constexpr (kDiv == 1) return x;
    if constexpr ((kDiv & (kDiv - 1)) == 0) return x >> __builtin_ctz(kDiv);
    constexpr uint64_t kShift = 32;
    constexpr uint64_t kMul =
        ((uint64_t{1} << kShift) % static_cast<uint64_t>(kDiv) == 0)
            ? ((uint64_t{1} << kShift) / static_cast<uint64_t>(kDiv))
            : ((uint64_t{1} << kShift) / static_cast<uint64_t>(kDiv) + 1);
    return static_cast<int>((static_cast<uint64_t>(static_cast<uint32_t>(x)) * kMul) >> kShift);
}

// --------------------------------------------------------------------------- HVX Native-Quad Helpers
[[gnu::always_inline]] inline Vector<uint8_t> combine_u8_native(Vector<uint8_t> qa, Vector<uint8_t> qb,
                                                                Vector<uint8_t> ma, Vector<uint8_t> mb,
                                                                Vector<uint16_t> bneg, Vector<uint8_t> shift) {
    HVX_VectorPair p = Q6_Wuh_vmpy_VubVub(qa.bits, ma.bits);
    p = Q6_Wuh_vmpyacc_WuhVubVub(p, qb.bits, mb.bits);
    const HVX_Vector lo = Q6_Vuh_vsub_VuhVuh_sat(Q6_V_lo_W(p), bneg.bits);
    const HVX_Vector hi = Q6_Vuh_vsub_VuhVuh_sat(Q6_V_hi_W(p), bneg.bits);
    return {Q6_Vub_vasr_WuhVub_rnd_sat(Q6_W_vcombine_VV(hi, lo), shift.bits)};
}

[[gnu::always_inline]] inline Vector<uint8_t> combine_u8_native_signed(Vector<uint8_t> qa, Vector<uint8_t> qb,
                                                                       Vector<uint8_t> ma, Vector<uint8_t> mb,
                                                                       Vector<uint16_t> bpos, Vector<uint16_t> bneg,
                                                                       Vector<uint8_t> shift) {
    HVX_VectorPair p = Q6_Wuh_vmpy_VubVub(qa.bits, ma.bits);
    p = Q6_Wuh_vmpyacc_WuhVubVub(p, qb.bits, mb.bits);
    const HVX_Vector lo = Q6_Vuh_vsub_VuhVuh_sat(Q6_Vuh_vadd_VuhVuh_sat(Q6_V_lo_W(p), bpos.bits), bneg.bits);
    const HVX_Vector hi = Q6_Vuh_vsub_VuhVuh_sat(Q6_Vuh_vadd_VuhVuh_sat(Q6_V_hi_W(p), bpos.bits), bneg.bits);
    return {Q6_Vub_vasr_WuhVub_rnd_sat(Q6_W_vcombine_VV(hi, lo), shift.bits)};
}

// 8-cycle HVX 256-entry LUT SiLU (exact group-32 uint8->uint8, 2x unrolled!)
[[gnu::always_inline]] inline void apply_silu_lut_cb(const uint8_t * lut_base, Vector<uint8_t> * __restrict dst, int cb,
                                                     int v0, int v1) {
    const uint8_t * lut = lut_base + static_cast<size_t>(cb) * 256;
    const HVX_Vector t0 = Q6_Vb_vshuff_Vb(vector::load_unaligned(lut).bits);
    const HVX_Vector t1 = Q6_Vb_vshuff_Vb(vector::load_unaligned(lut + 128).bits);
    int v = v0;
    for (; v + 1 < v1; v += 2) {
        const HVX_Vector i0 = dst[v].bits;
        const HVX_Vector i1 = dst[v + 1].bits;
        HVX_Vector r0 = Q6_Vb_vlut32_VbVbI(i0, t0, 0);
        HVX_Vector r1 = Q6_Vb_vlut32_VbVbI(i1, t0, 0);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t0, 1);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, i1, t0, 1);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t0, 2);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, i1, t0, 2);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t0, 3);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, i1, t0, 3);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 4);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, i1, t1, 4);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 5);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, i1, t1, 5);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 6);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, i1, t1, 6);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 7);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, i1, t1, 7);
        dst[v] = {r0};
        dst[v + 1] = {r1};
    }
    if (v < v1) {
        const HVX_Vector i0 = dst[v].bits;
        HVX_Vector r0 = Q6_Vb_vlut32_VbVbI(i0, t0, 0);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t0, 1);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t0, 2);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t0, 3);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 4);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 5);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 6);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, i0, t1, 7);
        dst[v] = {r0};
    }
}

// Pack 4 quads (qg in 0..19) of 1 RGB image row `iy` (`640*3 = 1920 B`) into 4 vectors of 36 bytes.
[[gnu::always_inline]] inline void pack_stem0_rgb_qg(const uint8_t * img, int iy, int qg, Vector<uint8_t> out4[4]) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    if (iy < 0 || iy >= kImgSize) {
        out4[0] = zero;
        out4[1] = zero;
        out4[2] = zero;
        out4[3] = zero;
        return;
    }
    constexpr size_t kRowB = static_cast<size_t>(kImgSize) * 3;  // 1920
    const uint8_t * __restrict row = img + static_cast<size_t>(iy) * kRowB;
    const Mask m36 = Mask::first_bytes(36);
    Vector<uint8_t> v_all;
    if (qg == 0) {
        v_all = vector::slide_up(vector::load_unaligned(row), zero, 3);
    } else if (qg < 19) {
        v_all = vector::load_unaligned(row + static_cast<size_t>(32 * qg - 1) * 3);
    } else {
        v_all = vector::slide_down(zero, vector::load_unaligned(row + kRowB - 128), 29);
    }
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

// Shift a contiguous horizontal run of quads on one row to produce left/center/right 3x3 taps (exact multiple-of-4 W).
template <int kRq>
[[gnu::always_inline]] inline void shift_row_run_exact(const Vector<uint8_t> * __restrict src_row, int xq0, int run_q,
                                                       Vector<uint8_t> pad, Vector<uint8_t> pattern0,
                                                       Vector<uint8_t> zero, Mask mask0,
                                                       Vector<uint8_t> * __restrict out_l,
                                                       Vector<uint8_t> * __restrict out_c,
                                                       Vector<uint8_t> * __restrict out_r) {
    const Vector<uint8_t> lb = (xq0 > 0) ? src_row[xq0 - 1] : pad;
    const Vector<uint8_t> rb = (xq0 + run_q < kRq) ? src_row[xq0 + run_q] : pad;
    if (run_q >= 4 && (run_q & 1) == 0) {
        cnn::shift_quads_all_taps_even(src_row + xq0, lb, rb, pattern0, zero, out_l, out_c, out_r, run_q);
        return;
    }
    Vector<uint8_t> prev = lb;
    Vector<uint8_t> cur = src_row[xq0];
    for (int i = 0; i < run_q; i++) {
        const Vector<uint8_t> nxt = (i + 1 < run_q) ? src_row[xq0 + i + 1] : rb;
        out_l[i] = vector::select(mask0, vector::rotate_right_bytes(prev, 3), vector::rotate_right_bytes(cur, 127));
        out_c[i] = cur;
        out_r[i] = {Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 8), nxt.bits, 24)};
        prev = cur;
        cur = nxt;
    }
}

template <int kKin, int kCamH, int kRq, int kTCam, bool kHasPad>
[[gnu::noinline]] void pack_native_3x3_s1_range(const uint8_t * src_u8, size_t src_plane_vecs,
                                                const uint8_t * pad_codes, int t, uint8_t * dst_slot, int cb0, int cb1,
                                                int cur_cam_h = kCamH) {
    constexpr size_t kCamVecs = static_cast<size_t>(kTCam) * kVecsPerTile;
    const Vector<uint8_t> * src_all = vector::vectors(src_u8);
    Vector<uint8_t> * dst = vector::vectors(dst_slot);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Vector<uint8_t> pattern0 = {Q6_V_vsplat_R(0x03020100)};
    const Mask mask0 = cnn::byte0_mask();

    const int cam = fast_div<kTCam>(t);
    const int lt = t - cam * kTCam;
    const int q_start = 16 * lt;
    const int max_q = cur_cam_h * kRq;

    int run_y[4], run_xq[4], run_off[4], run_len[4];
    int n_runs = 0;
    int valid_q = (max_q - q_start < 16) ? (max_q - q_start) : 16;
    if (valid_q < 0) valid_q = 0;
    {
        int rem = valid_q;
        int cur_q = q_start;
        int off = 0;
        while (rem > 0) {
            const int y = fast_div<kRq>(cur_q);
            const int xq = cur_q - y * kRq;
            const int len = (kRq - xq < rem) ? (kRq - xq) : rem;
            run_y[n_runs] = y;
            run_xq[n_runs] = xq;
            run_off[n_runs] = off;
            run_len[n_runs] = len;
            n_runs++;
            cur_q += len;
            off += len;
            rem -= len;
        }
    }

    for (int cb = cb0; cb < cb1; cb++) {
        const Vector<uint8_t> pad = kHasPad ? cnn::native_padding_vector(pad_codes + 32 * cb) : zero;
        const Vector<uint8_t> * __restrict cam_base =
            src_all + static_cast<size_t>(cb) * src_plane_vecs + static_cast<size_t>(cam) * kCamVecs;
        for (int dy = 0; dy < 3; dy++) {
            Vector<uint8_t> * out_l = dst + static_cast<size_t>((3 * dy + 0) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_c = dst + static_cast<size_t>((3 * dy + 1) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_r = dst + static_cast<size_t>((3 * dy + 2) * kKin + cb) * kVecsPerTile;
            for (int r = 0; r < n_runs; r++) {
                const int iy = run_y[r] + dy - 1;
                const int off = run_off[r];
                const int len = run_len[r];
                if (iy < 0 || iy >= cur_cam_h) {
                    for (int i = 0; i < len; i++) {
                        out_l[off + i] = pad;
                        out_c[off + i] = pad;
                        out_r[off + i] = pad;
                    }
                } else {
                    shift_row_run_exact<kRq>(cam_base + static_cast<size_t>(iy) * kRq, run_xq[r], len, pad, pattern0,
                                             zero, mask0, out_l + off, out_c + off, out_r + off);
                }
            }
            for (int i = valid_q; i < 16; i++) {
                out_l[i] = pad;
                out_c[i] = pad;
                out_r[i] = pad;
            }
        }
    }
}

template <int kKin, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, bool kHasPad>
[[gnu::noinline]] void pack_native_3x3_s2_range(const uint8_t * src_u8, size_t src_plane_vecs,
                                                const uint8_t * pad_codes, int t, uint8_t * dst_slot, int cb0,
                                                int cb1) {
    constexpr size_t kInCamVecs = static_cast<size_t>(kInTCam) * kVecsPerTile;
    const Vector<uint8_t> * src_all = vector::vectors(src_u8);
    Vector<uint8_t> * dst = vector::vectors(dst_slot);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask mask0 = cnn::byte0_mask();

    const int cam = fast_div<kOutTCam>(t);
    const int lt = t - cam * kOutTCam;
    const int q_start = 16 * lt;
    const int max_q = kOutH * kOutRq;
    int valid_q = (max_q - q_start < 16) ? (max_q - q_start) : 16;
    if (valid_q < 0) valid_q = 0;

    int run_y[4], run_xq[4], run_off[4], run_len[4];
    int n_runs = 0;
    {
        int rem = valid_q;
        int cur_q = q_start;
        int off = 0;
        while (rem > 0) {
            const int y = fast_div<kOutRq>(cur_q);
            const int xq = cur_q - y * kOutRq;
            const int len = (kOutRq - xq < rem) ? (kOutRq - xq) : rem;
            run_y[n_runs] = y;
            run_xq[n_runs] = xq;
            run_off[n_runs] = off;
            run_len[n_runs] = len;
            n_runs++;
            cur_q += len;
            off += len;
            rem -= len;
        }
    }

    for (int cb = cb0; cb < cb1; cb++) {
        const Vector<uint8_t> pad = kHasPad ? cnn::native_padding_vector(pad_codes + 32 * cb) : zero;
        const Vector<uint8_t> * __restrict cam_base =
            src_all + static_cast<size_t>(cb) * src_plane_vecs + static_cast<size_t>(cam) * kInCamVecs;
        for (int dy = 0; dy < 3; dy++) {
            Vector<uint8_t> * out_l = dst + static_cast<size_t>((3 * dy + 0) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_c = dst + static_cast<size_t>((3 * dy + 1) * kKin + cb) * kVecsPerTile;
            Vector<uint8_t> * out_r = dst + static_cast<size_t>((3 * dy + 2) * kKin + cb) * kVecsPerTile;
            for (int r = 0; r < n_runs; r++) {
                const int iy = 2 * run_y[r] + dy - 1;
                const int off = run_off[r];
                const int len = run_len[r];
                if (iy < 0 || iy >= kInH) {
                    for (int i = 0; i < len; i++) {
                        out_l[off + i] = pad;
                        out_c[off + i] = pad;
                        out_r[off + i] = pad;
                    }
                } else {
                    const Vector<uint8_t> * __restrict row = cam_base + static_cast<size_t>(iy) * kInRq;
                    const int xq0 = run_xq[r];
                    Vector<uint8_t> prev_q1 = (xq0 > 0) ? row[2 * xq0 - 1] : pad;
                    for (int i = 0; i < len; i++) {
                        const int oq = xq0 + i;
                        const Vector<uint8_t> q0 = row[2 * oq];
                        const Vector<uint8_t> q1 = (2 * oq + 1 < kInRq) ? row[2 * oq + 1] : pad;
                        const Vector<uint8_t> ev_p{Q6_Vb_vpacke_VhVh(q1.bits, q0.bits)};
                        const Vector<uint8_t> od_p{Q6_Vb_vpacko_VhVh(q1.bits, q0.bits)};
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
            for (int i = valid_q; i < 16; i++) {
                out_l[i] = pad;
                out_c[i] = pad;
                out_r[i] = pad;
            }
        }
    }
}

// Exact 2x2 AvgPool (round((a+b+c+d)/4)) on native-quad uint8 rows (even kInRq).
[[gnu::always_inline]] inline Vector<uint8_t> avgpool2x_quad(Vector<uint8_t> t0, Vector<uint8_t> t1,
                                                             Vector<uint8_t> b0, Vector<uint8_t> b1) {
    const Vector<uint8_t> te{Q6_Vb_vpacke_VhVh(t1.bits, t0.bits)};
    const Vector<uint8_t> to{Q6_Vb_vpacko_VhVh(t1.bits, t0.bits)};
    const Vector<uint8_t> be{Q6_Vb_vpacke_VhVh(b1.bits, b0.bits)};
    const Vector<uint8_t> bo{Q6_Vb_vpacko_VhVh(b1.bits, b0.bits)};
    const VectorPair<uint16_t> wte = vector::widen(te);
    const VectorPair<uint16_t> wto = vector::widen(to);
    const VectorPair<uint16_t> wbe = vector::widen(be);
    const VectorPair<uint16_t> wbo = vector::widen(bo);
    const Vector<int16_t> lo =
        (vector::reinterpret<int16_t>(wte.low()) + vector::reinterpret<int16_t>(wto.low())) +
        (vector::reinterpret<int16_t>(wbe.low()) + vector::reinterpret<int16_t>(wbo.low()));
    const Vector<int16_t> hi =
        (vector::reinterpret<int16_t>(wte.high()) + vector::reinterpret<int16_t>(wto.high())) +
        (vector::reinterpret<int16_t>(wbe.high()) + vector::reinterpret<int16_t>(wbo.high()));
    const Vector<int16_t> lo_s{Q6_Vh_vasr_VhR((lo + Vector<int16_t>::splat(2)).bits, 2)};
    const Vector<int16_t> hi_s{Q6_Vh_vasr_VhR((hi + Vector<int16_t>::splat(2)).bits, 2)};
    const Vector<uint8_t> packed = vector::pack_to_uint8_saturating(hi_s, lo_s);
    return vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(packed)));
}

// --------------------------------------------------------------------------- Reusable Generic CNN Pipelines
struct SatConvArgs {
    ConvRef conv{};
    int tiles = 0;
    size_t src_plane_bytes = 0;
    size_t dst_plane_bytes = 0;
    size_t src_tile_off = 0;
    size_t dst_tile_off = 0;
    int cur_cam_h = 0;
    size_t w_off = 0;
    size_t bias_off = 0;
    size_t add_off = 0;
};

struct SrcPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct DstPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};

using Conv1x1Uses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Writes<DstPort>>;
using Conv1x1AddUses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Updates<DstPort>>;
using Conv3x3Uses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Writes<DstPort>>;

template <int kKin, int kKout>
struct Conv1x1Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();
    struct Weights
        : schedule::ProgressiveWeights<
              cnn::round_up_tile(static_cast<size_t>(kKout) * kColBytes + static_cast<size_t>(kKout) * kBiasB),
              runtime::DmaBypass::kBoth> {
        static int transfers(const Conv1x1Uses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const Conv1x1Uses & a, int idx) {
            if (idx == 0) {
                return w8a8::contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                                 static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return w8a8::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                             a.conv.weights + static_cast<size_t>(cb) * kColBytes,
                                             static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const Conv1x1Uses & a, schedule::Unit unit, schedule::Resident<Weights> weights) {
        const int cb = 2 * unit.index;
        if (unit.index == 0) weights.wait(0);
        weights.wait(unit.index + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + static_cast<size_t>(kKout) * kColBytes;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileB;
        uint8_t * dst = a.write<DstPort>() + a.dst_tile_off * kTileB;
        w8a8::hmx_clear_both_int8();
        w8a8::hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                                              w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                              b_base + static_cast<size_t>(cb) * kBiasB,
                                              b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                              dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
                                              dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, a.tiles);
    }
};

// Streamed 1x1 sat.ub Conv2d (weights already resident in VTCM via schedule::Stream — 1 single HMX unit!).
template <int kKin, int kKout, class WStream>
struct StreamedConv1x1Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();

    static void run(const Conv1x1Uses & a, schedule::Streamed<WStream> w) {
        const uint8_t * w_base = w.data + a.w_off;
        const uint8_t * b_base = w.data + a.bias_off;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileB;
        uint8_t * dst = a.write<DstPort>() + a.dst_tile_off * kTileB;
        w8a8::hmx_clear_both_int8();
        for (int cb = 0; cb < kKout; cb += 2) {
            w8a8::hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                                                  w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                                  b_base + static_cast<size_t>(cb) * kBiasB,
                                                  b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                                  dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
                                                  dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, a.tiles);
        }
    }
};

struct OneSatUnit {
    static int units(const SatConvArgs &) { return 1; }
};

template <int kKin, int kKout, class WStream>
using StreamedConv1x1Pipe = schedule::Pipeline<
    Conv1x1Uses, schedule::Chain<schedule::Stage<StreamedConv1x1Stage<kKin, kKout, WStream>, schedule::OnDriver<0>>>,
    OneSatUnit>;

struct ColPairSignal : schedule::Buffer<uint8_t, 128> {};

template <int kKin, int kKout>
struct Conv1x1SiluHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();
    struct Weights
        : schedule::ProgressiveWeights<
              cnn::round_up_tile(static_cast<size_t>(kKout) * kColBytes + static_cast<size_t>(kKout) * kBiasB),
              runtime::DmaBypass::kBoth> {
        static int transfers(const Conv1x1Uses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const Conv1x1Uses & a, int idx) {
            if (idx == 0) {
                return w8a8::contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                                 static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return w8a8::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                             a.conv.weights + static_cast<size_t>(cb) * kColBytes,
                                             static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const Conv1x1Uses & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<ColPairSignal>) {
        const int cb = 2 * unit.index;
        if (unit.index == 0) weights.wait(0);
        weights.wait(unit.index + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + static_cast<size_t>(kKout) * kColBytes;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileB;
        uint8_t * dst = a.write<DstPort>() + a.dst_tile_off * kTileB;
        w8a8::hmx_clear_both_int8();
        w8a8::hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                                              w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                              b_base + static_cast<size_t>(cb) * kBiasB,
                                              b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                              dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
                                              dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, a.tiles);
    }
};

template <class A, class... Ts>
struct DeclareTensors {
    static void run(const schedule::Placed<A, Writes<Ts>...> &) {}
};

struct Conv1x1SiluHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<ColPairSignal>) {
        const int cb0 = 2 * unit.index;
        const int total_vecs = a.tiles * kVecsPerTile;
        const int chunk = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * chunk;
        const int v1 = (v0 + chunk < total_vecs) ? (v0 + chunk) : total_vecs;
        if (v0 >= v1) return;
        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>() + a.dst_tile_off * kTileB);
        apply_silu_lut_cb(a.conv.aux, dst + static_cast<size_t>(cb0 + 0) * plane_vecs, cb0 + 0, v0, v1);
        apply_silu_lut_cb(a.conv.aux, dst + static_cast<size_t>(cb0 + 1) * plane_vecs, cb0 + 1, v0, v1);
    }
};

template <int kKout>
struct ColPairUnits {
    static int units(const SatConvArgs &) { return kKout / 2; }
};

template <int kKin, int kKout>
using Conv1x1Pipe = schedule::Pipeline<
    Conv1x1Uses, schedule::Chain<schedule::Stage<Conv1x1Stage<kKin, kKout>, schedule::OnDriver<0>>>,
    ColPairUnits<kKout>>;

template <int kKin, int kKout>
using Conv1x1SiluPipe = schedule::Pipeline<
    Conv1x1Uses,
    schedule::Chain<schedule::Stage<Conv1x1SiluHmx<kKin, kKout>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<Conv1x1SiluHvx, schedule::OnWorkers<0>, schedule::Split<4>>>,
    ColPairUnits<kKout>>;

// 1x1 sat.ub Conv2d + fused native-u8 Residual Add + ReLU in-place into DstPort (chunked by kTileChunk tiles!).
template <int kTileChunk>
struct AddChunkSlot : i8::Buffer<2 * kTileChunk> {};
struct AddPtrSlot : schedule::Buffer<const uint8_t *, 32> {};

template <int kKin, int kKout, int kTileChunk>
struct Conv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();
    struct Weights
        : schedule::ProgressiveWeights<
              cnn::round_up_tile(static_cast<size_t>(kKout) * kColBytes + static_cast<size_t>(kKout) * kBiasB),
              runtime::DmaBypass::kBoth> {
        static int transfers(const Conv1x1AddUses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const Conv1x1AddUses & a, int idx) {
            if (idx == 0) {
                return w8a8::contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                                 static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return w8a8::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                             a.conv.weights + static_cast<size_t>(cb) * kColBytes,
                                             static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const Conv1x1AddUses & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<AddChunkSlot<kTileChunk>> slot) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int cb = 2 * pair;
        if (unit.index == 0) weights.wait(0);
        weights.wait(pair + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + static_cast<size_t>(kKout) * kColBytes;
        const uint8_t * src = a.read<SrcPort>() + (a.src_tile_off + static_cast<size_t>(t0)) * kTileB;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        w8a8::hmx_clear_both_int8();
        w8a8::hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                                              w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                              b_base + static_cast<size_t>(cb) * kBiasB,
                                              b_base + static_cast<size_t>(cb + 1) * kBiasB, dst,
                                              dst + static_cast<size_t>(kTileChunk) * kTileB, nt);
    }
};

template <int kKin, int kKout, int kTileChunk, class WStream>
struct StreamedConv1x1AddHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKin>();

    static void run(const Conv1x1AddUses & a, schedule::Unit unit, schedule::Streamed<WStream> w,
                    schedule::Out<AddChunkSlot<kTileChunk>> slot, schedule::Out<AddPtrSlot> ap_ptr) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int cb = 2 * pair;
        const uint8_t * w_base = w.data + a.w_off;
        const uint8_t * b_base = w.data + a.bias_off;
        const uint8_t * src = a.read<SrcPort>() + (a.src_tile_off + static_cast<size_t>(t0)) * kTileB;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        w8a8::hmx_clear_both_int8();
        w8a8::hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                                              w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                              b_base + static_cast<size_t>(cb) * kBiasB,
                                              b_base + static_cast<size_t>(cb + 1) * kBiasB, dst,
                                              dst + static_cast<size_t>(kTileChunk) * kTileB, nt);
        ap_ptr.data[0] = w.data + a.add_off;
    }
};

template <int kTileChunk>
struct Conv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1AddUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk>> slot) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int total_vecs = nt * kVecsPerTile;
        const int part_sz = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * part_sz;
        const int v1 = (v0 + part_sz < total_vecs) ? (v0 + part_sz) : total_vecs;
        if (v0 >= v1) return;

        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        const size_t tile_vec_off = (a.dst_tile_off + static_cast<size_t>(t0)) * kVecsPerTile;
        Vector<uint8_t> * dst_all = vector::vectors(a.write<DstPort>());
        for (int sub = 0; sub < 2; sub++) {
            const int cb = 2 * pair + sub;
            const uint8_t * ap = a.conv.aux + static_cast<size_t>(cb) * kAddParamB;
            const Vector<uint8_t> ma = vector::load_unaligned(ap + 0);
            const Vector<uint8_t> mb = vector::load_unaligned(ap + 128);
            const Vector<uint16_t> bn = vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
            const Vector<uint8_t> sh = vector::load_unaligned(ap + 384);
            const Vector<uint8_t> * __restrict qa = slot.data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off;
            int v = v0;
            for (; v + 3 < v1; v += 4) {
                qb[v + 0] = combine_u8_native(qa[v + 0], qb[v + 0], ma, mb, bn, sh);
                qb[v + 1] = combine_u8_native(qa[v + 1], qb[v + 1], ma, mb, bn, sh);
                qb[v + 2] = combine_u8_native(qa[v + 2], qb[v + 2], ma, mb, bn, sh);
                qb[v + 3] = combine_u8_native(qa[v + 3], qb[v + 3], ma, mb, bn, sh);
            }
            for (; v < v1; v++) qb[v] = combine_u8_native(qa[v], qb[v], ma, mb, bn, sh);
        }
    }
};

template <int kTileChunk>
struct StreamedConv1x1AddHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv1x1AddUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<AddChunkSlot<kTileChunk>> slot, schedule::In<AddPtrSlot> ap_ptr) {
        const int chunks_per_pair = (a.tiles + kTileChunk - 1) / kTileChunk;
        const int pair = unit.index / chunks_per_pair;
        const int ch = unit.index - pair * chunks_per_pair;
        const int t0 = ch * kTileChunk;
        const int nt = (a.tiles - t0 < kTileChunk) ? (a.tiles - t0) : kTileChunk;
        const int total_vecs = nt * kVecsPerTile;
        const int part_sz = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * part_sz;
        const int v1 = (v0 + part_sz < total_vecs) ? (v0 + part_sz) : total_vecs;
        if (v0 >= v1) return;

        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        const size_t tile_vec_off = (a.dst_tile_off + static_cast<size_t>(t0)) * kVecsPerTile;
        Vector<uint8_t> * dst_all = vector::vectors(a.write<DstPort>());
        const uint8_t * add_base = ap_ptr.data[0];
        for (int sub = 0; sub < 2; sub++) {
            const int cb = 2 * pair + sub;
            const uint8_t * ap = add_base + static_cast<size_t>(cb) * kAddParamB;
            const Vector<uint8_t> ma = vector::load(ap + 0);
            const Vector<uint8_t> mb = vector::load(ap + 128);
            const Vector<uint16_t> bn = vector::load(reinterpret_cast<const uint16_t *>(ap + 256));
            const Vector<uint8_t> sh = vector::load(ap + 384);
            const Vector<uint8_t> * __restrict qa = slot.data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off;
            int v = v0;
            for (; v + 3 < v1; v += 4) {
                qb[v + 0] = combine_u8_native(qa[v + 0], qb[v + 0], ma, mb, bn, sh);
                qb[v + 1] = combine_u8_native(qa[v + 1], qb[v + 1], ma, mb, bn, sh);
                qb[v + 2] = combine_u8_native(qa[v + 2], qb[v + 2], ma, mb, bn, sh);
                qb[v + 3] = combine_u8_native(qa[v + 3], qb[v + 3], ma, mb, bn, sh);
            }
            for (; v < v1; v++) qb[v] = combine_u8_native(qa[v], qb[v], ma, mb, bn, sh);
        }
    }
};

template <int kKout, int kTileChunk>
struct AddChunkUnits {
    static int units(const SatConvArgs & a) { return (kKout / 2) * ((a.tiles + kTileChunk - 1) / kTileChunk); }
};

template <int kKin, int kKout, int kTileChunk = 25>
using Conv1x1AddPipe = schedule::Pipeline<
    Conv1x1AddUses,
    schedule::Chain<schedule::Stage<Conv1x1AddHmx<kKin, kKout, kTileChunk>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<Conv1x1AddHvx<kTileChunk>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    AddChunkUnits<kKout, kTileChunk>>;

template <int kKin, int kKout, int kTileChunk, class WStream>
using StreamedConv1x1AddPipe = schedule::Pipeline<
    Conv1x1AddUses,
    schedule::Chain<
        schedule::Stage<StreamedConv1x1AddHmx<kKin, kKout, kTileChunk, WStream>, schedule::OnDriver<0>,
                        schedule::Ring<2>>,
        schedule::Stage<StreamedConv1x1AddHvx<kTileChunk>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    AddChunkUnits<kKout, kTileChunk>>;

// 3x3 sat.ub Conv2d (parallel Split<kPackParts> HVX packing -> HMX -> optional 8-cycle vlut32 SiLU!)
template <int kKin>
struct Packed3x3Slot : i8::Buffer<9 * kKin> {};

template <class Uses, int kKin, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad>
struct Pack3x3StageT {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Packed3x3Slot<kKin>> slot) {
        static_assert(kKin % kParts == 0);
        constexpr int kPer = kKin / kParts;
        const int cb0 = part.index * kPer;
        const int cb1 = cb0 + kPer;
        const size_t src_plane_vecs = a.src_plane_bytes / vector::kVectorBytes;
        const uint8_t * src = a.template read<SrcPort>() + a.src_tile_off * kTileB;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        if constexpr (kStride == 1) {
            const int h = (a.cur_cam_h > 0) ? a.cur_cam_h : kInH;
            pack_native_3x3_s1_range<kKin, kInH, kInRq, kInTCam, kHasPad>(src, src_plane_vecs, a.conv.pad_codes,
                                                                          unit.index, dst, cb0, cb1, h);
        } else {
            pack_native_3x3_s2_range<kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kHasPad>(
                src, src_plane_vecs, a.conv.pad_codes, unit.index, dst, cb0, cb1);
        }
    }
};

template <int kKin, int kKout, bool kEmitSignal, int kCbStart = 0>
struct Hmx3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kKT = 9 * kKin;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKT>();
    static constexpr size_t kTotalW = static_cast<size_t>(kKout) * kColBytes;
    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(kTotalW + static_cast<size_t>(kKout) * kBiasB),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Conv3x3Uses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const Conv3x3Uses & a, int idx) {
            if (idx == 0) {
                return w8a8::contiguous_transfer(kTotalW, a.conv.out_blocks + static_cast<size_t>(kCbStart) * kBiasB,
                                                 static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return w8a8::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                             a.conv.weights + static_cast<size_t>(kCbStart + cb) * kColBytes,
                                             static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void exec(const Conv3x3Uses & a, schedule::Unit unit, const uint8_t * slot_u8,
                     schedule::Resident<Weights> & weights) {
        if (unit.index == 0) weights.wait(0);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + kTotalW;
        uint8_t * dst = a.write<DstPort>() + (a.dst_tile_off + static_cast<size_t>(unit.index)) * kTileB;
        w8a8::hmx_clear_both_int8();
        for (int pair = 0; pair < kKout / 2; pair++) {
            if (unit.index == 0) weights.wait(pair + 1);
            const int cb = 2 * pair;
            w8a8::hmx_colpair_strided_tiles<kKT>(slot_u8, kTileB, w_base + static_cast<size_t>(cb) * kColBytes,
                                                 w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                                 b_base + static_cast<size_t>(cb) * kBiasB,
                                                 b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                                 dst + static_cast<size_t>(kCbStart + cb) * a.dst_plane_bytes,
                                                 dst + static_cast<size_t>(kCbStart + cb + 1) * a.dst_plane_bytes, 1);
        }
    }
};

template <int kKin, int kKout, int kCbStart = 0>
struct Hmx3x3Plain : Hmx3x3Stage<kKin, kKout, false, kCbStart> {
    using Base = Hmx3x3Stage<kKin, kKout, false, kCbStart>;
    static void run(const Conv3x3Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kKin>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, reinterpret_cast<const uint8_t *>(slot.data), weights);
    }
};

template <int kKin, int kKout, class WStream>
struct StreamedHmx3x3Plain {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kKT = 9 * kKin;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<kKT>();

    static void run(const Conv3x3Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kKin>> slot,
                    schedule::Streamed<WStream> w) {
        const uint8_t * w_base = w.data + a.w_off;
        const uint8_t * b_base = w.data + a.bias_off;
        uint8_t * dst = a.write<DstPort>() + (a.dst_tile_off + static_cast<size_t>(unit.index)) * kTileB;
        w8a8::hmx_clear_both_int8();
        for (int cb = 0; cb < kKout; cb += 2) {
            w8a8::hmx_colpair_strided_tiles<kKT>(reinterpret_cast<const uint8_t *>(slot.data), kTileB,
                                                 w_base + static_cast<size_t>(cb) * kColBytes,
                                                 w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                                 b_base + static_cast<size_t>(cb) * kBiasB,
                                                 b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                                 dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
                                                 dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, 1);
        }
    }
};

template <int kKin, int kKout, int kCbStart = 0>
struct Hmx3x3PlainUpd : Hmx3x3Stage<kKin, kKout, false, kCbStart> {
    using Base = Hmx3x3Stage<kKin, kKout, false, kCbStart>;
    struct WeightsUpd
        : schedule::ProgressiveWeights<cnn::round_up_tile(Base::kTotalW + static_cast<size_t>(kKout) * kBiasB),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Conv1x1AddUses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const Conv1x1AddUses & a, int idx) {
            if (idx == 0) {
                return w8a8::contiguous_transfer(Base::kTotalW,
                                                 a.conv.out_blocks + static_cast<size_t>(kCbStart) * kBiasB,
                                                 static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return w8a8::contiguous_transfer(static_cast<size_t>(cb) * Base::kColBytes,
                                             a.conv.weights + static_cast<size_t>(kCbStart + cb) * Base::kColBytes,
                                             static_cast<uint32_t>(2 * Base::kColBytes));
        }
    };
    static void run(const Conv1x1AddUses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kKin>> slot,
                    schedule::Resident<WeightsUpd> weights) {
        if (unit.index == 0) weights.wait(0);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + Base::kTotalW;
        uint8_t * dst = a.write<DstPort>() + (a.dst_tile_off + static_cast<size_t>(unit.index)) * kTileB;
        w8a8::hmx_clear_both_int8();
        for (int pair = 0; pair < kKout / 2; pair++) {
            if (unit.index == 0) weights.wait(pair + 1);
            const int cb = 2 * pair;
            w8a8::hmx_colpair_strided_tiles<Base::kKT>(reinterpret_cast<const uint8_t *>(slot.data), kTileB,
                                                       w_base + static_cast<size_t>(cb) * Base::kColBytes,
                                                       w_base + static_cast<size_t>(cb + 1) * Base::kColBytes,
                                                       b_base + static_cast<size_t>(cb) * kBiasB,
                                                       b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                                       dst + static_cast<size_t>(kCbStart + cb) * a.dst_plane_bytes,
                                                       dst + static_cast<size_t>(kCbStart + cb + 1) * a.dst_plane_bytes,
                                                       1);
        }
    }
};

// Standalone 8-cycle vlut32 SiLU in-place sweep (zero per-tile barrier contention with 3x3 Pack3x3!)
struct SiluInplaceArgs {
    const uint8_t * lut_base;
    int tiles;
    size_t plane_bytes;
};
using SiluInplaceUses = schedule::Placed<SiluInplaceArgs, Updates<DstPort>>;

struct SiluInplaceStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const SiluInplaceUses & a, schedule::Part<kParts> part) {
        const int cb0 = part.index * 2;
        const size_t plane_vecs = a.plane_bytes / vector::kVectorBytes;
        const int total_vecs = a.tiles * kVecsPerTile;
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>());
        apply_silu_lut_cb(a.lut_base, dst + static_cast<size_t>(cb0 + 0) * plane_vecs, cb0 + 0, 0, total_vecs);
        apply_silu_lut_cb(a.lut_base, dst + static_cast<size_t>(cb0 + 1) * plane_vecs, cb0 + 1, 0, total_vecs);
    }
};
struct OneSiluUnit {
    static int units(const SiluInplaceArgs &) { return 1; }
};
using SiluInplacePipe = schedule::Pipeline<
    SiluInplaceUses, schedule::Chain<schedule::Stage<SiluInplaceStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneSiluUnit>;

struct TileUnits {
    static int units(const SatConvArgs & a) { return a.tiles; }
};

template <int kKin>
constexpr int kPack3x3Parts = (kKin % 4 == 0) ? 4 : ((kKin % 2 == 0) ? 2 : 1);

template <int kKin>
constexpr int kPack3x3Ring = (kKin <= 4) ? 4 : 2;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, int kCbStart = 0>
using Conv3x3Pipe = schedule::Pipeline<
    Conv3x3Uses,
    schedule::Chain<
        schedule::Stage<Pack3x3StageT<Conv3x3Uses, kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kStride, kHasPad>,
                        schedule::OnWorkers<0>, schedule::Split<kPack3x3Parts<kKin>>,
                        schedule::Ring<kPack3x3Ring<kKin>>>,
        schedule::Stage<Hmx3x3Plain<kKin, kKout, kCbStart>, schedule::OnDriver<0>>>,
    TileUnits>;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, class WStream>
using StreamedConv3x3Pipe = schedule::Pipeline<
    Conv3x3Uses,
    schedule::Chain<
        schedule::Stage<Pack3x3StageT<Conv3x3Uses, kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kStride, kHasPad>,
                        schedule::OnWorkers<0>, schedule::Split<kPack3x3Parts<kKin>>,
                        schedule::Ring<kPack3x3Ring<kKin>>>,
        schedule::Stage<StreamedHmx3x3Plain<kKin, kKout, WStream>, schedule::OnDriver<0>>>,
    TileUnits>;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, int kCbStart>
using Conv3x3UpdPipe = schedule::Pipeline<
    Conv1x1AddUses,
    schedule::Chain<
        schedule::Stage<
            Pack3x3StageT<Conv1x1AddUses, kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kStride, kHasPad>,
            schedule::OnWorkers<0>, schedule::Split<kPack3x3Parts<kKin>>, schedule::Ring<kPack3x3Ring<kKin>>>,
        schedule::Stage<Hmx3x3PlainUpd<kKin, kKout, kCbStart>, schedule::OnDriver<0>>>,
    TileUnits>;

// 7-cycle integer Signed uint8 Add (CSPRepLayer x1 + x2 -> out, using conv2 kAux + 2048 B: 8 x 640 B).
struct SignedAddArgs {
    const uint8_t * add_aux;  // 8 x 640 B: [ma[128], mb[128], bpos[128], bneg[128], shift[128]]
    int tiles;
    size_t plane_bytes;
};
struct AddIn1Port : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct AddIn2Port : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct AddOutPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
using SignedAddUses = schedule::Placed<SignedAddArgs, Reads<AddIn1Port>, Reads<AddIn2Port>, Writes<AddOutPort>>;

struct SignedAddStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const SignedAddUses & a, schedule::Unit unit, schedule::Part<kParts> part) {
        const int cb = unit.index;
        const size_t plane_vecs = a.plane_bytes / vector::kVectorBytes;
        const int total_vecs = a.tiles * kVecsPerTile;
        const int chunk = (total_vecs + kWorkers - 1) / kWorkers;
        const int v0 = part.index * chunk;
        const int v1 = (v0 + chunk < total_vecs) ? (v0 + chunk) : total_vecs;
        if (v0 >= v1) return;

        const uint8_t * ap = a.add_aux + static_cast<size_t>(cb) * kSignedAddParamB;
        const Vector<uint8_t> ma = vector::load_unaligned(ap + 0);
        const Vector<uint8_t> mb = vector::load_unaligned(ap + 128);
        const Vector<uint16_t> bp = vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 256));
        const Vector<uint16_t> bn = vector::load_unaligned(reinterpret_cast<const uint16_t *>(ap + 384));
        const Vector<uint8_t> sh = vector::load_unaligned(ap + 512);

        const Vector<uint8_t> * __restrict s1 = vector::vectors(a.read<AddIn1Port>()) + static_cast<size_t>(cb) * plane_vecs;
        const Vector<uint8_t> * __restrict s2 = vector::vectors(a.read<AddIn2Port>()) + static_cast<size_t>(cb) * plane_vecs;
        Vector<uint8_t> * __restrict dst = vector::vectors(a.write<AddOutPort>()) + static_cast<size_t>(cb) * plane_vecs;
        int v = v0;
        for (; v + 3 < v1; v += 4) {
            dst[v + 0] = combine_u8_native_signed(s1[v + 0], s2[v + 0], ma, mb, bp, bn, sh);
            dst[v + 1] = combine_u8_native_signed(s1[v + 1], s2[v + 1], ma, mb, bp, bn, sh);
            dst[v + 2] = combine_u8_native_signed(s1[v + 2], s2[v + 2], ma, mb, bp, bn, sh);
            dst[v + 3] = combine_u8_native_signed(s1[v + 3], s2[v + 3], ma, mb, bp, bn, sh);
        }
        for (; v < v1; v++) dst[v] = combine_u8_native_signed(s1[v], s2[v], ma, mb, bp, bn, sh);
    }
};

struct EightCbUnits {
    static int units(const SignedAddArgs &) { return 8; }
};
using SignedAddPipe = schedule::Pipeline<
    SignedAddUses, schedule::Chain<schedule::Stage<SignedAddStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    EightCbUnits>;

// AvgPool2x2 Pipeline (native-quad, exact round((a+b+c+d)/4), arbitrary kBlocks and kBatch).
struct AvgPoolArgs {
    int blocks;
    int batch;
    int in_y0;
    int out_y0;
    int out_h;
    int in_rq;
    int out_rq;
    size_t in_plane_vecs;
    size_t in_cam_vecs;
    size_t out_plane_vecs;
    size_t out_cam_vecs;
};
using AvgPoolUses = schedule::Placed<AvgPoolArgs, Reads<SrcPort>, Writes<DstPort>>;
using AvgPoolUpdUses = schedule::Placed<AvgPoolArgs, Reads<SrcPort>, Updates<DstPort>>;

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
        const Vector<uint8_t> * s_cam =
            vector::vectors(a.template read<SrcPort>()) + static_cast<size_t>(cb) * a.in_plane_vecs +
            static_cast<size_t>(cam) * a.in_cam_vecs;
        Vector<uint8_t> * d_cam = vector::vectors(a.template write<DstPort>()) + static_cast<size_t>(cb) * a.out_plane_vecs +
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
using AvgPoolPipe = schedule::Pipeline<
    AvgPoolUses, schedule::Chain<schedule::Stage<AvgPoolStage<AvgPoolUses>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    AvgPoolUnits>;
using AvgPoolUpdPipe = schedule::Pipeline<
    AvgPoolUpdUses,
    schedule::Chain<schedule::Stage<AvgPoolStage<AvgPoolUpdUses>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    AvgPoolUnits>;

// Nearest 2x Upsample Pipeline (native-quad, writes into DstPort[0..7] for zero-copy CCFF concat).
struct UpsampleArgs {
    int batch;
    int in_h;
    int in_rq;
    size_t in_plane_vecs;
    size_t in_cam_vecs;
    size_t out_plane_vecs;
    size_t out_cam_vecs;
};
using UpsampleUses = schedule::Placed<UpsampleArgs, Reads<SrcPort>, Writes<DstPort>>;

struct UpsampleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const UpsampleUses & a, schedule::Unit unit) {
        const int cb = unit.index / a.batch;
        const int cam = unit.index - cb * a.batch;
        const int out_rq = 2 * a.in_rq;
        const Vector<uint8_t> * s_cam =
            vector::vectors(a.read<SrcPort>()) + static_cast<size_t>(cb) * a.in_plane_vecs +
            static_cast<size_t>(cam) * a.in_cam_vecs;
        Vector<uint8_t> * d_cam = vector::vectors(a.write<DstPort>()) + static_cast<size_t>(cb) * a.out_plane_vecs +
                                  static_cast<size_t>(cam) * a.out_cam_vecs;
        for (int iy = 0; iy < a.in_h; iy++) {
            const Vector<uint8_t> * sr = s_cam + static_cast<size_t>(iy) * a.in_rq;
            Vector<uint8_t> * d0 = d_cam + static_cast<size_t>(2 * iy) * out_rq;
            Vector<uint8_t> * d1 = d_cam + static_cast<size_t>(2 * iy + 1) * out_rq;
            for (int iq = 0; iq < a.in_rq; iq++) {
                const VectorPair<uint8_t> dup = vector::interleave(sr[iq], sr[iq]);
                const VectorPair<uint32_t> sp = vector::deinterleave(vector::reinterpret<uint32_t>(dup.high()),
                                                                     vector::reinterpret<uint32_t>(dup.low()));
                const Vector<uint8_t> q0 = vector::reinterpret<uint8_t>(sp.low());
                const Vector<uint8_t> q1 = vector::reinterpret<uint8_t>(sp.high());
                d0[2 * iq + 0] = q0;
                d0[2 * iq + 1] = q1;
                d1[2 * iq + 0] = q0;
                d1[2 * iq + 1] = q1;
            }
        }
    }
};

struct UpsampleUnits {
    static int units(const UpsampleArgs & a) { return 8 * a.batch; }
};
using UpsamplePipe = schedule::Pipeline<
    UpsampleUses, schedule::Chain<schedule::Stage<UpsampleStage, schedule::OnWorkers<0>>>, UpsampleUnits>;

// Hardware UDMA DDR <-> VTCM transfers (DmaBypass::kBoth via schedule::Local<schedule::LaneRing>, zero L2 pollution!).
struct CopyArgs {
    const uint8_t * src_ddr;
    uint8_t * dst_ddr;
    size_t num_bytes;
    size_t vtcm_byte_off;
};
using LoadFromDdrUses = schedule::Placed<CopyArgs, Writes<DstPort>>;
using LoadFromDdrUpdUses = schedule::Placed<CopyArgs, Updates<DstPort>>;
using StoreToDdrUses = schedule::Placed<CopyArgs, Reads<SrcPort>>;

template <class Uses>
struct LoadFromDdrStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const Uses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        lane_ring.data->push_contiguous(a.template write<DstPort>() + a.vtcm_byte_off, a.src_ddr,
                                        static_cast<uint32_t>(a.num_bytes));
        lane_ring.data->drain();
    }
};
struct StoreToDdrStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const StoreToDdrUses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        lane_ring.data->push_contiguous(a.dst_ddr, a.read<SrcPort>() + a.vtcm_byte_off,
                                        static_cast<uint32_t>(a.num_bytes));
        lane_ring.data->drain();
    }
};
struct OneUnit {
    static int units(const CopyArgs &) { return 1; }
};
using LoadFromDdrPipe = schedule::Pipeline<
    LoadFromDdrUses, schedule::Chain<schedule::Stage<LoadFromDdrStage<LoadFromDdrUses>, schedule::OnWorkers<0>>>,
    OneUnit>;
using LoadFromDdrUpdPipe = schedule::Pipeline<
    LoadFromDdrUpdUses, schedule::Chain<schedule::Stage<LoadFromDdrStage<LoadFromDdrUpdUses>, schedule::OnWorkers<0>>>,
    OneUnit>;
using StoreToDdrPipe = schedule::Pipeline<
    StoreToDdrUses, schedule::Chain<schedule::Stage<StoreToDdrStage, schedule::OnWorkers<0>>>, OneUnit>;

// 2D Hardware UDMA for interleaved batch planes & strided memory_u8 level slices!
struct BatchPlaneCopyArgs {
    const uint8_t * ddr_base;
    uint8_t * ddr_out;
    int blocks;
    int batch;
    size_t cam_tiles_bytes;    // row_bytes per cb per image (e.g. 25 * 2048)
    size_t ddr_cb_stride;      // stride between cb in DDR (= cam_tiles_bytes, or kMemCbStride for memory_u8)
    size_t ddr_tile_off_bytes; // byte offset inside each DDR cb (0, 100*2048, or 125*2048)
    size_t img_stride_bytes;   // stride between images in DDR
    size_t vtcm_cb_off_bytes;  // byte offset inside VTCM tensor (e.g. 8 * 25*kB * 2048)
};
using LoadBatchPlanesUses = schedule::Placed<BatchPlaneCopyArgs, Writes<DstPort>>;
using LoadBatchPlanesUpdUses = schedule::Placed<BatchPlaneCopyArgs, Updates<DstPort>>;
using StoreBatchPlanesUses = schedule::Placed<BatchPlaneCopyArgs, Reads<SrcPort>>;

template <class Uses>
struct LoadBatchPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const Uses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        const uint32_t row_b = static_cast<uint32_t>(a.cam_tiles_bytes);
        const uint32_t vtcm_stride = static_cast<uint32_t>(static_cast<size_t>(a.batch) * a.cam_tiles_bytes);
        const uint32_t ddr_stride = static_cast<uint32_t>(a.ddr_cb_stride);
        uint8_t * vtcm = a.template write<DstPort>() + a.vtcm_cb_off_bytes;
        for (int ib = 0; ib < a.batch; ib++) {
            lane_ring.data->push(vtcm + static_cast<size_t>(ib) * a.cam_tiles_bytes,
                                 a.ddr_base + static_cast<size_t>(ib) * a.img_stride_bytes + a.ddr_tile_off_bytes,
                                 row_b, static_cast<uint32_t>(a.blocks), vtcm_stride, ddr_stride);
        }
        lane_ring.data->drain();
    }
};
struct StoreBatchPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const StoreBatchPlanesUses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        const uint32_t row_b = static_cast<uint32_t>(a.cam_tiles_bytes);
        const uint32_t vtcm_stride = static_cast<uint32_t>(static_cast<size_t>(a.batch) * a.cam_tiles_bytes);
        const uint32_t ddr_stride = static_cast<uint32_t>(a.ddr_cb_stride);
        const uint8_t * vtcm = a.read<SrcPort>() + a.vtcm_cb_off_bytes;
        for (int ib = 0; ib < a.batch; ib++) {
            lane_ring.data->push(a.ddr_out + static_cast<size_t>(ib) * a.img_stride_bytes + a.ddr_tile_off_bytes,
                                 vtcm + static_cast<size_t>(ib) * a.cam_tiles_bytes, row_b,
                                 static_cast<uint32_t>(a.blocks), ddr_stride, vtcm_stride);
        }
        lane_ring.data->drain();
    }
};
struct OneBatchCopyUnit {
    static int units(const BatchPlaneCopyArgs &) { return 1; }
};
using LoadBatchPlanesPipe = schedule::Pipeline<
    LoadBatchPlanesUses,
    schedule::Chain<schedule::Stage<LoadBatchPlanesStage<LoadBatchPlanesUses>, schedule::OnWorkers<0>>>,
    OneBatchCopyUnit>;
using LoadBatchPlanesUpdPipe = schedule::Pipeline<
    LoadBatchPlanesUpdUses,
    schedule::Chain<schedule::Stage<LoadBatchPlanesStage<LoadBatchPlanesUpdUses>, schedule::OnWorkers<0>>>,
    OneBatchCopyUnit>;
using StoreBatchPlanesPipe = schedule::Pipeline<
    StoreBatchPlanesUses, schedule::Chain<schedule::Stage<StoreBatchPlanesStage, schedule::OnWorkers<0>>>,
    OneBatchCopyUnit>;

// ===========================================================================
// GRAPH 1: Phase1Graph (Per-Image Stem + MaxPool + Fused L1/L2.0 + L2.1..3 + P3_in + L3.0)
// ===========================================================================
struct Phase1Values {
    const uint8_t * image;
    uint8_t * p3_ddr;
    uint8_t * c3_ddr;
    ConvRef convs[rtd::kSatConvs];
};

// Precomputed VTCM stream layouts for Stem (convs 0..2) and L1+L2.0 prefix (convs 3..14) — zero multi-strip reloads!
struct ConvStreamEntry {
    int conv_idx;
    size_t w_bytes;
    size_t bias_bytes;
    size_t add_bytes;
};
struct ConvStreamOff {
    size_t w_off;
    size_t bias_off;
    size_t add_off;
};

template <int kN>
struct StreamLayoutInfo {
    ConvStreamEntry entries[kN];
    ConvStreamOff off[kN];
    size_t total_bytes;
    int transfers;
};

consteval size_t round_up_128(size_t b) {
    return (b + 127) & ~size_t{127};
}

template <int kN>
consteval StreamLayoutInfo<kN> make_stream_layout(const std::array<ConvStreamEntry, kN> & entries) {
    StreamLayoutInfo<kN> info{};
    size_t pos = 0;
    int xfers = 0;
    for (int i = 0; i < kN; i++) {
        info.entries[i] = entries[i];
        pos = cnn::round_up_tile(pos);
        info.off[i].w_off = pos;
        pos += entries[i].w_bytes;
        xfers++;
        pos = round_up_128(pos);
        info.off[i].bias_off = pos;
        pos += entries[i].bias_bytes;
        xfers++;
        if (entries[i].add_bytes > 0) {
            pos = round_up_128(pos);
            info.off[i].add_off = pos;
            pos += entries[i].add_bytes;
            xfers++;
        }
    }
    info.total_bytes = cnn::round_up_tile(pos);
    info.transfers = xfers;
    return info;
}

inline constexpr auto kStemLayout = make_stream_layout<3>({{
    {0, 1 * cnn::packed_weight_column_bytes<1>(), 1 * kBiasB, 0},
    {1, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasB, 0},
    {2, 2 * cnn::packed_weight_column_bytes<9>(), 2 * kBiasB, 0},
}});

inline constexpr auto kL1Layout = make_stream_layout<12>({{
    {3, 2 * cnn::packed_weight_column_bytes<2>(), 2 * kBiasB, 0},
    {4, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasB, 0},
    {5, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasB, 8 * kAddParamB},
    {6, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasB, 0},
    {7, 2 * cnn::packed_weight_column_bytes<8>(), 2 * kBiasB, 0},
    {8, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasB, 0},
    {9, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasB, 8 * kAddParamB},
    {10, 2 * cnn::packed_weight_column_bytes<8>(), 2 * kBiasB, 0},
    {11, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasB, 0},
    {12, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasB, 8 * kAddParamB},
    {13, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasB, 0},
    {14, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasB, 0},
}});

template <int kN, const StreamLayoutInfo<kN> & kInfo>
struct P1WeightStreamBase : schedule::Stream<runtime::DmaBypass::kBoth> {
    using Source = const Phase1Values *;
    static constexpr bool kAnchor = false;
    static constexpr int kSlots = 1;
    static constexpr size_t kSlotBytes = kInfo.total_bytes;

    static int transfers(const Source &, int) { return kInfo.transfers; }
    static schedule::Transfer transfer(const Source & p1, int, int t) {
        if (t < kN) {
            const auto & e = kInfo.entries[t];
            return w8a8::contiguous_transfer(kInfo.off[t].w_off, p1->convs[e.conv_idx].weights,
                                             static_cast<uint32_t>(e.w_bytes));
        }
        if (t < 2 * kN) {
            const int i = t - kN;
            const auto & e = kInfo.entries[i];
            return w8a8::contiguous_transfer(kInfo.off[i].bias_off, p1->convs[e.conv_idx].out_blocks,
                                             static_cast<uint32_t>(e.bias_bytes));
        }
        int rem = t - 2 * kN;
        for (int i = 0; i < kN; i++) {
            const auto & e = kInfo.entries[i];
            if (e.add_bytes > 0) {
                if (rem == 0) {
                    return w8a8::contiguous_transfer(kInfo.off[i].add_off, p1->convs[e.conv_idx].aux,
                                                     static_cast<uint32_t>(e.add_bytes));
                }
                rem--;
            }
        }
        return {};
    }
    static int segment(const auto &, int) { return 0; }
};

struct P1StemWeightsStream : P1WeightStreamBase<3, kStemLayout> {};
struct P1L1WeightsStream : P1WeightStreamBase<12, kL1Layout> {};

struct P1StemFeed {
    static schedule::StreamFeed<P1StemWeightsStream> of(const Phase1Values & a) { return {&a, 1}; }
};
struct P1L1Feed {
    static schedule::StreamFeed<P1L1WeightsStream> of(const Phase1Values & a) { return {&a, 1}; }
};

// Phase1 VTCM Tensors (Graph automatically reuses lifetimes!)
struct P1Pool : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 2 * kT2 * kTileB; }  // 1.56 MiB
};
struct P1StemA : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 48 * 5 * kTileB; }  // 480 KiB
};
struct P1StemB : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 48 * 5 * kTileB; }  // 480 KiB
};
struct P1StemC : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 2 * 48 * 5 * kTileB; }  // 960 KiB
};
struct P1Sub1 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }  // 1.56 MiB
};
struct P1Mid2B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 4 * kT3 * kTileB; }  // 781 KiB
};
struct P1C1Strip : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * 100 * kTileB; }  // 1.56 MiB
};
struct P1MidStrip : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 4 * 100 * kTileB; }  // 781 KiB
};
struct P1MidStripB : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 2 * 100 * kTileB; }  // 390 KiB
};
struct P1C2Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 16 * kT3 * kTileB; }  // 3.125 MiB
};
struct P1Mid4A : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 4 * kT3 * kTileB; }  // 781 KiB
};
struct P1Mid4B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 4 * kT3 * kTileB; }  // 781 KiB
};
struct P1P3Tmp : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }  // 1.56 MiB
};
struct P1Sub2 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 16 * kT4 * kTileB; }  // 781 KiB
};
struct P1Mid8_80 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }  // 1.56 MiB
};
struct P1Mid8_40 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT4 * kTileB; }  // 390 KiB
};
struct P1C3Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 32 * kT4 * kTileB; }  // 1.56 MiB
};

struct Phase1Layout {
    static constexpr Phase1Values planned() { return {}; }
    template <class T>
    static constexpr size_t bytes(const Phase1Values &, const T *) {
        return T::bytes();
    }
};

// --- Stem Strip Pipelines (8 strips, Split<4> RGB pack + 5-tile/unit row Stem1/Stem2 + Streamed weights!) ---
struct StemStripArgs {
    const uint8_t * image;
    int s;
    int y1_lo, h1;
    int y2_lo, h2;
    int y3_lo, h3;
};

struct Stem0Slot : i8::Buffer<5> {};  // 1 row = 5 tiles = 10 KiB
using Stem0Uses = schedule::Placed<StemStripArgs, Writes<DstPort>>;

struct Stem0Pack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Stem0Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Stem0Slot> slot) {
        const int oy = a.y1_lo + unit.index;
        if (part.index == 0 && unit.index + 1 < a.h1) {
            const int ny = 2 * (oy + 1);
            if (ny + 1 < kImgSize) {
                vector::prefetch_to_l2(a.image + static_cast<size_t>(ny) * kImgSize * 3, kImgSize * 3, kImgSize * 3, 2);
            }
        }
        const int qg0 = part.index * 5;
        const int qg1 = qg0 + 5;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Mask m36 = Mask::first_bytes(36);
        const Mask m72 = Mask::first_bytes(72);
        const Mask m108 = Mask::first_bytes(108);
        for (int qg = qg0; qg < qg1; qg++) {
            Vector<uint8_t> r0[4], r1[4], r2[4];
            pack_stem0_rgb_qg(a.image, 2 * oy - 1, qg, r0);
            pack_stem0_rgb_qg(a.image, 2 * oy, qg, r1);
            pack_stem0_rgb_qg(a.image, 2 * oy + 1, qg, r2);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                const Vector<uint8_t> s1 = vector::slide_up(r1[j], zero, 36);
                const Vector<uint8_t> s2 = vector::slide_up(r2[j], zero, 72);
                const Vector<uint8_t> v01 = vector::select(m36, r0[j], s1);
                const Vector<uint8_t> v012 = vector::select(m72, v01, s2);
                slot.data[4 * qg + j] = vector::select(m108, v012, zero);
            }
        }
    }
};

struct Stem0Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static void run(const Stem0Uses & a, schedule::Unit unit, schedule::In<Stem0Slot> slot,
                    schedule::Streamed<P1StemWeightsStream> w) {
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * 5 * kTileB;
        w8a8::hmx_single_col_strided<1>(reinterpret_cast<const uint8_t *>(slot.data), kTileB,
                                        w.data + kStemLayout.off[0].w_off, w.data + kStemLayout.off[0].bias_off, dst,
                                        5);
    }
};

struct Stem0Units {
    static int units(const StemStripArgs & a) { return a.h1; }
};
using Stem0Pipe = schedule::Pipeline<
    Stem0Uses,
    schedule::Chain<schedule::Stage<Stem0Pack, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<4>>,
                    schedule::Stage<Stem0Hmx, schedule::OnDriver<0>>>,
    Stem0Units>;

// Stem1 & Stem2: 1 full row (5 tiles = 80 quads) per unit! 3 HVX workers shift dy=0,1,2 in parallel!
struct StemRowSlot : i8::Buffer<9 * 5> {};  // 9 taps x 5 tiles = 90 KiB
using StemMidUses = schedule::Placed<StemStripArgs, Reads<SrcPort>, Writes<DstPort>>;

template <int kStageIdx>
struct StemMidPackRow {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const StemMidUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<StemRowSlot> slot) {
        if (part.index >= 3) return;
        const int dy = part.index;
        const int ry = unit.index;
        const int y_in_lo = (kStageIdx == 1) ? a.y1_lo : a.y2_lo;
        const int y_out_lo = (kStageIdx == 1) ? a.y2_lo : a.y3_lo;
        const int global_iy = y_out_lo + ry + dy - 1;
        const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>());
        Vector<uint8_t> * dst = slot.data;
        constexpr size_t kTapVecs = 5 * kVecsPerTile;  // 80 vecs per tap
        Vector<uint8_t> * ol = dst + static_cast<size_t>(3 * dy + 0) * kTapVecs;
        Vector<uint8_t> * oc = dst + static_cast<size_t>(3 * dy + 1) * kTapVecs;
        Vector<uint8_t> * or_ = dst + static_cast<size_t>(3 * dy + 2) * kTapVecs;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        if (global_iy < 0 || global_iy >= kH1) {
            for (int i = 0; i < kRq1; i++) {
                ol[i] = zero;
                oc[i] = zero;
                or_[i] = zero;
            }
        } else {
            const Vector<uint8_t> pat = {Q6_V_vsplat_R(0x03020100)};
            const Mask m0 = cnn::byte0_mask();
            const int local_iy = global_iy - y_in_lo;
            shift_row_run_exact<kRq1>(src + static_cast<size_t>(local_iy) * kRq1, 0, kRq1, zero, pat, zero, m0, ol, oc,
                                      or_);
        }
    }
};

struct Stem1Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static void run(const StemMidUses & a, schedule::Unit unit, schedule::In<StemRowSlot> slot,
                    schedule::Streamed<P1StemWeightsStream> w) {
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * 5 * kTileB;
        w8a8::hmx_single_col_strided<9>(reinterpret_cast<const uint8_t *>(slot.data), 5 * kTileB,
                                        w.data + kStemLayout.off[1].w_off, w.data + kStemLayout.off[1].bias_off, dst,
                                        5);
    }
};

struct Stem2Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<9>();
    static void run(const StemMidUses & a, schedule::Unit unit, schedule::In<StemRowSlot> slot,
                    schedule::Streamed<P1StemWeightsStream> w) {
        constexpr size_t kStripPlaneB = 48 * 5 * kTileB;
        const uint8_t * wb = w.data + kStemLayout.off[2].w_off;
        const uint8_t * bb = w.data + kStemLayout.off[2].bias_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * 5 * kTileB;
        w8a8::hmx_clear_both_int8();
        w8a8::hmx_colpair_strided_tiles<9>(reinterpret_cast<const uint8_t *>(slot.data), 5 * kTileB, wb, wb + kColB,
                                           bb, bb + kBiasB, dst, dst + kStripPlaneB, 5);
    }
};

struct Stem1Units {
    static int units(const StemStripArgs & a) { return a.h2; }
};
struct Stem2Units {
    static int units(const StemStripArgs & a) { return a.h3; }
};
using Stem1Pipe = schedule::Pipeline<
    StemMidUses,
    schedule::Chain<schedule::Stage<StemMidPackRow<1>, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<2>>,
                    schedule::Stage<Stem1Hmx, schedule::OnDriver<0>>>,
    Stem1Units>;
using Stem2Pipe = schedule::Pipeline<
    StemMidUses,
    schedule::Chain<schedule::Stage<StemMidPackRow<2>, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<2>>,
                    schedule::Stage<Stem2Hmx, schedule::OnDriver<0>>>,
    Stem2Units>;

// MaxPool2d(3, stride=2, pad=1) from StemC (320x320, 2cb) -> Pool (160x160, 2cb)
using StemPoolUses = schedule::Placed<StemStripArgs, Reads<SrcPort>, Updates<DstPort>>;

struct StemPoolStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const StemPoolUses & a, schedule::Unit unit, schedule::Part<kParts> part) {
        const int cb = unit.index;
        const int py_base = 20 * a.s;
        const int ry0 = part.index * 5;
        const int ry1 = ry0 + 5;
        constexpr size_t kInPlaneVecs = 48 * 5 * kVecsPerTile;
        constexpr size_t kOutPlaneVecs = static_cast<size_t>(kT2) * kVecsPerTile;
        const Vector<uint8_t> * s_cb = vector::vectors(a.read<SrcPort>()) + static_cast<size_t>(cb) * kInPlaneVecs;
        Vector<uint8_t> * d_cb = vector::vectors(a.write<DstPort>()) + static_cast<size_t>(cb) * kOutPlaneVecs;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Mask mask0 = cnn::byte0_mask();

        for (int py_loc = ry0; py_loc < ry1; py_loc++) {
            const int global_py = py_base + py_loc;
            const int iy0 = 2 * global_py - 1;
            const int iy1 = 2 * global_py;
            const int iy2 = 2 * global_py + 1;
            const Vector<uint8_t> * r0 = (iy0 >= 0) ? (s_cb + static_cast<size_t>(iy0 - a.y3_lo) * kRq1) : nullptr;
            const Vector<uint8_t> * r1 = s_cb + static_cast<size_t>(iy1 - a.y3_lo) * kRq1;
            const Vector<uint8_t> * r2 = (iy2 < kH1) ? (s_cb + static_cast<size_t>(iy2 - a.y3_lo) * kRq1) : nullptr;
            Vector<uint8_t> * dst = d_cb + static_cast<size_t>(global_py) * kRq2;

            auto vmax_q = [&](int q) __attribute__((always_inline)) -> Vector<uint8_t> {
                Vector<uint8_t> v = r1[q];
                if (r0 != nullptr) v = max(v, r0[q]);
                if (r2 != nullptr) v = max(v, r2[q]);
                return v;
            };

            Vector<uint8_t> prev_q1 = zero;
            for (int oq = 0; oq < kRq2; oq++) {
                const Vector<uint8_t> q0 = vmax_q(2 * oq);
                const Vector<uint8_t> q1 = vmax_q(2 * oq + 1);
                const Vector<uint8_t> ev_p{Q6_Vb_vpacke_VhVh(q1.bits, q0.bits)};
                const Vector<uint8_t> od_p{Q6_Vb_vpacko_VhVh(q1.bits, q0.bits)};
                const Vector<uint8_t> center =
                    vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                const Vector<uint8_t> right =
                    vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                const Vector<uint8_t> left = vector::select(mask0, vector::rotate_right_bytes(prev_q1, 3),
                                                            vector::rotate_right_bytes(right, 127));
                prev_q1 = q1;
                dst[oq] = max(max(left, center), right);
            }
        }
    }
};
struct TwoCbUnits {
    static int units(const StemStripArgs &) { return 2; }
};
using StemPoolPipe = schedule::Pipeline<
    StemPoolUses, schedule::Chain<schedule::Stage<StemPoolStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    TwoCbUnits>;

// --- L2.0.branch2b Strip 3x3 s2 (Split<4> packing + Streamed weights + Ring<4>!) ---
struct L20StripArgs {
    int s;
    int p_lo;
    int y2_0;
};
using L20StripUses = schedule::Placed<L20StripArgs, Reads<SrcPort>, Updates<DstPort>>;

struct L20StripPack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const L20StripUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Packed3x3Slot<4>> slot) {
        const int cb = part.index;  // kParts == 4 -> 1 cb per worker!
        const Vector<uint8_t> * src_all = vector::vectors(a.read<SrcPort>());
        Vector<uint8_t> * dst = slot.data;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Mask mask0 = cnn::byte0_mask();
        constexpr size_t kInPlaneVecs = 100 * kVecsPerTile;

        const int q_start = 16 * unit.index;
        int run_y[4], run_xq[4], run_off[4], run_len[4];
        int n_runs = 0;
        {
            int rem = 16, cur_q = q_start, off = 0;
            while (rem > 0) {
                const int y = fast_div<kRq3>(cur_q);
                const int xq = cur_q - y * kRq3;
                const int len = (kRq3 - xq < rem) ? (kRq3 - xq) : rem;
                run_y[n_runs] = y;
                run_xq[n_runs] = xq;
                run_off[n_runs] = off;
                run_len[n_runs] = len;
                n_runs++;
                cur_q += len;
                off += len;
                rem -= len;
            }
        }
        const Vector<uint8_t> * s_cb = src_all + static_cast<size_t>(cb) * kInPlaneVecs;
        for (int dy = 0; dy < 3; dy++) {
            Vector<uint8_t> * ol = dst + static_cast<size_t>((3 * dy + 0) * 4 + cb) * kVecsPerTile;
            Vector<uint8_t> * oc = dst + static_cast<size_t>((3 * dy + 1) * 4 + cb) * kVecsPerTile;
            Vector<uint8_t> * or_ = dst + static_cast<size_t>((3 * dy + 2) * 4 + cb) * kVecsPerTile;
            for (int r = 0; r < n_runs; r++) {
                const int global_iy = 2 * (a.y2_0 + run_y[r]) + dy - 1;
                const int off = run_off[r];
                const int len = run_len[r];
                if (global_iy < 0 || global_iy >= kH2) {
                    for (int i = 0; i < len; i++) {
                        ol[off + i] = zero;
                        oc[off + i] = zero;
                        or_[off + i] = zero;
                    }
                } else {
                    const Vector<uint8_t> * row = s_cb + static_cast<size_t>(global_iy - a.p_lo) * kRq2;
                    const int xq0 = run_xq[r];
                    Vector<uint8_t> prev_q1 = (xq0 > 0) ? row[2 * xq0 - 1] : zero;
                    for (int i = 0; i < len; i++) {
                        const int oq = xq0 + i;
                        const Vector<uint8_t> q0 = row[2 * oq];
                        const Vector<uint8_t> q1 = row[2 * oq + 1];
                        const Vector<uint8_t> ev_p{Q6_Vb_vpacke_VhVh(q1.bits, q0.bits)};
                        const Vector<uint8_t> od_p{Q6_Vb_vpacko_VhVh(q1.bits, q0.bits)};
                        const Vector<uint8_t> center = vector::reinterpret<uint8_t>(
                            vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                        const Vector<uint8_t> right = vector::reinterpret<uint8_t>(
                            vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                        const Vector<uint8_t> left = vector::select(mask0, vector::rotate_right_bytes(prev_q1, 3),
                                                                    vector::rotate_right_bytes(right, 127));
                        prev_q1 = q1;
                        ol[off + i] = left;
                        oc[off + i] = center;
                        or_[off + i] = right;
                    }
                }
            }
        }
    }
};

struct L20StripHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<36>();
    static void run(const L20StripUses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<4>> slot,
                    schedule::Streamed<P1L1WeightsStream> w) {
        constexpr size_t kDstPlaneB = static_cast<size_t>(kT3) * kTileB;
        const uint8_t * w_base = w.data + kL1Layout.off[11].w_off;
        const uint8_t * b_base = w.data + kL1Layout.off[11].bias_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(20 * a.s + unit.index) * kTileB;
        w8a8::hmx_clear_both_int8();
        for (int cb = 0; cb < 4; cb += 2) {
            w8a8::hmx_colpair_strided_tiles<36>(reinterpret_cast<const uint8_t *>(slot.data), kTileB,
                                                w_base + static_cast<size_t>(cb) * kColB,
                                                w_base + static_cast<size_t>(cb + 1) * kColB,
                                                b_base + static_cast<size_t>(cb) * kBiasB,
                                                b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                                dst + static_cast<size_t>(cb) * kDstPlaneB,
                                                dst + static_cast<size_t>(cb + 1) * kDstPlaneB, 1);
        }
    }
};
struct TwentyTiles {
    static int units(const L20StripArgs &) { return 20; }
};
using L20StripPipe = schedule::Pipeline<
    L20StripUses,
    schedule::Chain<schedule::Stage<L20StripPack, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<4>>,
                    schedule::Stage<L20StripHmx, schedule::OnDriver<0>>>,
    TwentyTiles>;

// --- Phase1 Scope & Binding Helpers ---
struct StemStripCount {
    static constexpr int count(const Phase1Values &) { return 8; }
};
struct StemStripScope {
    static constexpr StemStripArgs of(const Phase1Values & a, int s) {
        const int y3_lo = (40 * s - 1 > 0) ? (40 * s - 1) : 0;
        const int y3_hi = (40 * s + 40 < kH1) ? (40 * s + 40) : kH1;
        const int y2_lo = (y3_lo - 1 > 0) ? (y3_lo - 1) : 0;
        const int y2_hi = (y3_hi + 1 < kH1) ? (y3_hi + 1) : kH1;
        const int y1_lo = (y2_lo - 1 > 0) ? (y2_lo - 1) : 0;
        const int y1_hi = (y2_hi + 1 < kH1) ? (y2_hi + 1) : kH1;
        return {a.image, s, y1_lo, y1_hi - y1_lo, y2_lo, y2_hi - y2_lo, y3_lo, y3_hi - y3_lo};
    }
};

struct L1StripValues {
    const Phase1Values * p1;
    int s;
    int y2_0;
    int y1_0;
    int p_lo;
    int h_strip;
    int t_strip;
    size_t pool_tile_off;
};
struct L1StripCount {
    static constexpr int count(const Phase1Values &) { return 5; }
};
struct L1StripScope {
    static constexpr L1StripValues of(const Phase1Values & a, int s) {
        const int y2_0 = 16 * s;
        const int y1_0 = 32 * s;
        const int y1_1 = y1_0 + 32;
        const int p_lo = (y1_0 >= 4) ? (y1_0 - 4) : 0;
        const int p_hi = (y1_1 + 3 <= kH2) ? (y1_1 + 3) : kH2;
        const int h_strip = p_hi - p_lo;
        const int t_strip = (h_strip * kRq2 + 15) / 16;
        return {&a, s, y2_0, y1_0, p_lo, h_strip, t_strip, static_cast<size_t>(p_lo * kRq2 / 16)};
    }
};

template <int kConvIdx, bool kFromPool, bool kIs3x3 = false>
struct L1ConvOf {
    static constexpr int kSlot = kConvIdx - 3;
    static SatConvArgs of(const L1StripValues & v) {
        return {v.p1->convs[kConvIdx],
                v.t_strip,
                (kFromPool ? static_cast<size_t>(kT2) : size_t{100}) * kTileB,
                size_t{100} * kTileB,
                kFromPool ? v.pool_tile_off : size_t{0},
                0,
                kIs3x3 ? v.h_strip : 0,
                kL1Layout.off[kSlot].w_off,
                kL1Layout.off[kSlot].bias_off,
                kL1Layout.off[kSlot].add_off};
    }
};

struct L1AvgPoolOf {
    static AvgPoolArgs of(const L1StripValues & v) {
        return {8, 1, v.y1_0 - v.p_lo, v.y2_0, 16, kRq2, kRq3, 100 * kVecsPerTile, 100 * kVecsPerTile,
                static_cast<size_t>(kT3) * kVecsPerTile, static_cast<size_t>(kT3) * kVecsPerTile};
    }
};
struct L20StripOf {
    static L20StripArgs of(const L1StripValues & v) { return {v.s, v.p_lo, v.y2_0}; }
};

template <int kConvIdx, int kSrcTiles, int kDstTiles>
struct P1ConvOf {
    static SatConvArgs of(const Phase1Values & a) {
        return {a.convs[kConvIdx], kDstTiles, static_cast<size_t>(kSrcTiles) * kTileB,
                static_cast<size_t>(kDstTiles) * kTileB, 0, 0, 0, 0, 0, 0};
    }
};

struct P1P3StoreOf {
    static CopyArgs of(const Phase1Values & a) { return {nullptr, a.p3_ddr, kP3ImgBytes, 0}; }
};
struct P1C3StoreOf {
    static CopyArgs of(const Phase1Values & a) { return {nullptr, a.c3_ddr, kC3ImgBytes, 0}; }
};
struct P1AvgL3Of {
    static AvgPoolArgs of(const Phase1Values &) {
        return {16, 1, 0, 0, kH4, kRq3, kRq4, static_cast<size_t>(kT3) * kVecsPerTile,
                static_cast<size_t>(kT3) * kVecsPerTile, static_cast<size_t>(kT4) * kVecsPerTile,
                static_cast<size_t>(kT4) * kVecsPerTile};
    }
};

template <int kBase>
using L2ResBlockSeq = schedule::Sequence<
    schedule::Bound<Conv1x1Pipe<16, 4>, P1ConvOf<kBase + 0, kT3, kT3>, P1C2Buf, P1Mid4A>,
    schedule::Bound<Conv3x3Pipe<4, 4, kH3, kRq3, kT3, kH3, kRq3, kT3, 1, false>, P1ConvOf<kBase + 1, kT3, kT3>,
                    P1Mid4A, P1Mid4B>,
    schedule::Bound<Conv1x1AddPipe<4, 16, 25>, P1ConvOf<kBase + 2, kT3, kT3>, P1Mid4B, P1C2Buf>>;

using Phase1Sequence = schedule::Sequence<
    // Preload Stem (34 KiB) + L1/L2.0 (404 KiB) weights ONCE into VTCM via schedule::Stream!
    schedule::Start<P1StemWeightsStream, P1StemFeed>,
    schedule::Start<P1L1WeightsStream, P1L1Feed>,
    // 1. 3-Conv Stem + MaxPool -> P1Pool (8 strips, zero weight reloads, zero DDR spill!)
    schedule::Serial<DeclareTensors<Phase1Values, P1Pool>>,
    schedule::Repeat<
        StemStripCount,
        schedule::With<StemStripScope,
                       schedule::Bound<Stem0Pipe, schedule::Value<StemStripArgs>, P1StemA>,
                       schedule::Bound<Stem1Pipe, schedule::Value<StemStripArgs>, P1StemA, P1StemB>,
                       schedule::Bound<Stem2Pipe, schedule::Value<StemStripArgs>, P1StemB, P1StemC>,
                       schedule::Bound<StemPoolPipe, schedule::Value<StemStripArgs>, P1StemC, P1Pool>>>,
    // 2. Fused L1 (3 blocks) + L2.0 prefix in 5 strips -> P1Sub1 & P1Mid2B (weights already VTCM-resident!)
    schedule::Serial<DeclareTensors<Phase1Values, P1Sub1, P1Mid2B>>,
    schedule::Repeat<
        L1StripCount,
        schedule::With<
            L1StripScope,
            // L1.0
            schedule::Bound<StreamedConv1x1Pipe<2, 8, P1L1WeightsStream>, L1ConvOf<6, true>, P1Pool, P1C1Strip>,
            schedule::Bound<StreamedConv1x1Pipe<2, 2, P1L1WeightsStream>, L1ConvOf<3, true>, P1Pool, P1MidStrip>,
            schedule::Bound<StreamedConv3x3Pipe<2, 2, 40, kRq2, 100, 40, kRq2, 100, 1, false, P1L1WeightsStream>,
                            L1ConvOf<4, false, true>, P1MidStrip, P1MidStripB>,
            schedule::Bound<StreamedConv1x1AddPipe<2, 8, 25, P1L1WeightsStream>, L1ConvOf<5, false>, P1MidStripB,
                            P1C1Strip>,
            // L1.1
            schedule::Bound<StreamedConv1x1Pipe<8, 2, P1L1WeightsStream>, L1ConvOf<7, false>, P1C1Strip, P1MidStrip>,
            schedule::Bound<StreamedConv3x3Pipe<2, 2, 40, kRq2, 100, 40, kRq2, 100, 1, false, P1L1WeightsStream>,
                            L1ConvOf<8, false, true>, P1MidStrip, P1MidStripB>,
            schedule::Bound<StreamedConv1x1AddPipe<2, 8, 25, P1L1WeightsStream>, L1ConvOf<9, false>, P1MidStripB,
                            P1C1Strip>,
            // L1.2
            schedule::Bound<StreamedConv1x1Pipe<8, 2, P1L1WeightsStream>, L1ConvOf<10, false>, P1C1Strip, P1MidStrip>,
            schedule::Bound<StreamedConv3x3Pipe<2, 2, 40, kRq2, 100, 40, kRq2, 100, 1, false, P1L1WeightsStream>,
                            L1ConvOf<11, false, true>, P1MidStrip, P1MidStripB>,
            schedule::Bound<StreamedConv1x1AddPipe<2, 8, 25, P1L1WeightsStream>, L1ConvOf<12, false>, P1MidStripB,
                            P1C1Strip>,
            // L2.0 prefix: AvgPool2 -> P1Sub1, branch2a -> P1MidStrip, branch2b s2 -> P1Mid2B
            schedule::Bound<AvgPoolUpdPipe, L1AvgPoolOf, P1C1Strip, P1Sub1>,
            schedule::Bound<StreamedConv1x1Pipe<8, 4, P1L1WeightsStream>, L1ConvOf<13, false>, P1C1Strip, P1MidStrip>,
            schedule::Bound<L20StripPipe, L20StripOf, P1MidStrip, P1Mid2B>>>,
    // 3. L2.0 finish -> P1C2Buf, then L2.1..L2.3 -> S3
    schedule::Bound<Conv1x1Pipe<8, 16>, P1ConvOf<16, kT3, kT3>, P1Sub1, P1C2Buf>,
    schedule::Bound<Conv1x1AddPipe<4, 16, 25>, P1ConvOf<15, kT3, kT3>, P1Mid2B, P1C2Buf>,
    L2ResBlockSeq<17>,
    L2ResBlockSeq<20>,
    L2ResBlockSeq<23>,
    // 4. encoder.input_proj.0 -> p3_ddr (UDMA)
    schedule::Bound<Conv1x1Pipe<16, 8>, P1ConvOf<55, kT3, kT3>, P1C2Buf, P1P3Tmp>,
    schedule::Bound<StoreToDdrPipe, P1P3StoreOf, P1P3Tmp>,
    // 5. L3.0 -> c3_ddr (UDMA)
    schedule::Bound<Conv1x1Pipe<16, 8>, P1ConvOf<26, kT3, kT3>, P1C2Buf, P1Mid8_80>,
    schedule::Bound<Conv3x3Pipe<8, 8, kH3, kRq3, kT3, kH4, kRq4, kT4, 2, false>, P1ConvOf<27, kT3, kT4>, P1Mid8_80,
                    P1Mid8_40>,
    schedule::Bound<AvgPoolPipe, P1AvgL3Of, P1C2Buf, P1Sub2>,
    schedule::Bound<Conv1x1Pipe<16, 32>, P1ConvOf<29, kT4, kT4>, P1Sub2, P1C3Buf>,
    schedule::Bound<Conv1x1AddPipe<8, 32, 25>, P1ConvOf<28, kT4, kT4>, P1Mid8_40, P1C3Buf>,
    schedule::Bound<StoreToDdrPipe, P1C3StoreOf, P1C3Buf>>;

using Phase1Graph = schedule::Graph<Phase1Values, Phase1Layout, Phase1Sequence>;

// ===========================================================================
// GRAPH 2: Phase2AifiFpn40Graph<kB> (L3.1..5 + P4_in + L4.0..2 + P5_in + AIFI + Lat0 + FPN0 + Lat1)
// ===========================================================================
struct Phase2Values {
    const uint8_t * c3_ddr;
    uint8_t * l4_ddr;
    uint8_t * l5_ddr;
    ConvRef convs[rtd::kSatConvs];
    w8a8::LinearRef aifi_lin[rtd::kAifiLinears];  // 0: qk (512), 1: v, 2: out, 3: fc1, 4: fc2
    const float * aifi_norm1;                     // [256 gamma, 256 beta]
    const float * aifi_norm2;                     // [256 gamma, 256 beta]
    const _Float16 * aifi_pos;                    // [400, 256] FP16
    const float * p5_out_q;                       // [256 inv_s, 256 zp]
};

struct AifiConvertArgs {
    const float * params;
    int ib;
    size_t plane_vecs;
};
struct AifiFp16Port : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {};
using AifiUnpackUses = schedule::Placed<AifiConvertArgs, Reads<SrcPort>, Writes<AifiFp16Port>>;
using AifiPackUses = schedule::Placed<AifiConvertArgs, Reads<AifiFp16Port>, Updates<DstPort>>;

struct AifiUnpackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const AifiUnpackUses & a, schedule::Part<kParts> part) {
        const int q0 = part.index * 25;
        const int q1 = q0 + 25;
        const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>());
        _Float16 * dst = a.write<AifiFp16Port>();
        const size_t ib_off = static_cast<size_t>(a.ib) * kT5 * kVecsPerTile;
        Vector<float> sc[8], off[8];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < 8; cb++) {
            sc[cb] = vector::load_unaligned(a.params + 32 * cb);
            off[cb] = vector::load_unaligned(a.params + 256 + 32 * cb);
        }
        for (int q = q0; q < q1; q++) {
            for (int h = 0; h < 4; h++) {
                Vector<float> f0[4], f1[4];
                w8a8::unpack_quad_to_4_f32(src[static_cast<size_t>(2 * h + 0) * a.plane_vecs + ib_off + q], sc[2 * h],
                                           off[2 * h], f0);
                w8a8::unpack_quad_to_4_f32(src[static_cast<size_t>(2 * h + 1) * a.plane_vecs + ib_off + q],
                                           sc[2 * h + 1], off[2 * h + 1], f1);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    vector::vectors(dst + static_cast<size_t>(4 * q + r) * rtd::kHidden)[h] =
                        vector::to_float16(f0[r], f1[r]);
                }
            }
        }
    }
};

struct AifiPackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const AifiPackUses & a, schedule::Part<kParts> part) {
        const int q0 = part.index * 25;
        const int q1 = q0 + 25;
        const _Float16 * src = a.read<AifiFp16Port>();
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>());
        const size_t ib_off = static_cast<size_t>(a.ib) * kT5 * kVecsPerTile;
        Vector<float> inv[8], zm[8];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < 8; cb++) {
            inv[cb] = vector::load_unaligned(a.params + 32 * cb);
            zm[cb] = vector::load_unaligned(a.params + 256 + 32 * cb) + 0.5f;
        }
        for (int q = q0; q < q1; q++) {
            const Vector<_Float16> * s0 = vector::vectors(src + static_cast<size_t>(4 * q + 0) * rtd::kHidden);
            const Vector<_Float16> * s1 = vector::vectors(src + static_cast<size_t>(4 * q + 1) * rtd::kHidden);
            const Vector<_Float16> * s2 = vector::vectors(src + static_cast<size_t>(4 * q + 2) * rtd::kHidden);
            const Vector<_Float16> * s3 = vector::vectors(src + static_cast<size_t>(4 * q + 3) * rtd::kHidden);
            for (int h = 0; h < 4; h++) {
                const VectorPair<float> f0 = vector::to_float32(s0[h]);
                const VectorPair<float> f1 = vector::to_float32(s1[h]);
                const VectorPair<float> f2 = vector::to_float32(s2[h]);
                const VectorPair<float> f3 = vector::to_float32(s3[h]);
                dst[static_cast<size_t>(2 * h + 0) * a.plane_vecs + ib_off + q] =
                    w8a8::quant_4_f32_to_quad(f0.low(), f1.low(), f2.low(), f3.low(), inv[2 * h], zm[2 * h]);
                dst[static_cast<size_t>(2 * h + 1) * a.plane_vecs + ib_off + q] =
                    w8a8::quant_4_f32_to_quad(f0.high(), f1.high(), f2.high(), f3.high(), inv[2 * h + 1], zm[2 * h + 1]);
            }
        }
    }
};
struct OneAifiUnit {
    static int units(const AifiConvertArgs &) { return 1; }
};
using AifiUnpackPipe = schedule::Pipeline<
    AifiUnpackUses, schedule::Chain<schedule::Stage<AifiUnpackStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneAifiUnit>;
using AifiPackPipe = schedule::Pipeline<
    AifiPackUses, schedule::Chain<schedule::Stage<AifiPackStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneAifiUnit>;

template <int kB>
struct Phase2Template {
    static constexpr int kT4B = kB * kT4;
    static constexpr int kT5B = kB * kT5;
    static constexpr int kAifiBlocks = 13;  // ceil(400 / 32)

    struct C3Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 32 * kT4B * kTileB; }
    };
    struct Mid8A : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct Mid8B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct P4Tmp : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct Cat40 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 16 * kT4B * kTileB; }
    };
    struct Sub3 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 32 * kT5B * kTileB; }
    };
    struct Mid16_40 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 16 * kT4B * kTileB; }
    };
    struct Mid16_20A : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 16 * kT5B * kTileB; }
    };
    struct Mid16_20B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 16 * kT5B * kTileB; }
    };
    struct C4Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 64 * kT5B * kTileB; }
    };
    struct P5In : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };
    struct P5Enc : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };
    struct L5Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };
    struct AifiX : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
    };
    struct AifiQ : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
    };
    struct AifiK : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
    };
    struct AifiV : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
    };
    struct AifiAttnOut : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
    };
    struct AifiY1 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
    };
    struct AifiH : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kFfnDim * sizeof(_Float16); }
    };
    struct AifiY2 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
    };
    struct AifiKTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return w8a8::AttnKTiles<kAifiBlocks>::bytes(); }
    };
    struct AifiVTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return w8a8::AttnVTiles<kAifiBlocks>::bytes(); }
    };
    struct X2_40 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct X1_40A : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct X1_40B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct F4Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct L4Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };

    struct Layout {
        static constexpr Phase2Values planned() { return {}; }
        template <class T>
        static constexpr size_t bytes(const Phase2Values &, const T *) {
            return T::bytes();
        }
    };

    struct LoadC3Of {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {a.c3_ddr, nullptr, 32, kB, kT4 * kTileB, kT4 * kTileB, 0, kC3ImgBytes, 0};
        }
    };
    struct StoreP4TmpOf {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {nullptr, a.l4_ddr, 8, kB, kT4 * kTileB, kT4 * kTileB, 0, kL4ImgBytes, 0};
        }
    };
    struct LoadP4ToCat40Of {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {a.l4_ddr, nullptr, 8, kB, kT4 * kTileB, kT4 * kTileB, 0, kL4ImgBytes, 8 * kT4B * kTileB};
        }
    };
    struct StoreL5Of {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {nullptr, a.l5_ddr, 8, kB, kT5 * kTileB, kT5 * kTileB, 0, kL5ImgBytes, 0};
        }
    };
    struct StoreL4Of {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {nullptr, a.l4_ddr, 8, kB, kT4 * kTileB, kT4 * kTileB, 0, kL4ImgBytes, 0};
        }
    };

    template <int kConvIdx, int kSrcT, int kDstT, size_t kDstTileOff = 0>
    struct ConvOf {
        static SatConvArgs of(const Phase2Values & a) {
            return {a.convs[kConvIdx], kDstT, static_cast<size_t>(kSrcT) * kTileB,
                    static_cast<size_t>(kDstT) * kTileB, 0, kDstTileOff, 0, 0, 0, 0};
        }
    };

    struct AvgL4Of {
        static AvgPoolArgs of(const Phase2Values &) {
            return {32, kB, 0, 0, kH5, kRq4, kRq5, static_cast<size_t>(kT4B) * kVecsPerTile,
                    static_cast<size_t>(kT4) * kVecsPerTile, static_cast<size_t>(kT5B) * kVecsPerTile,
                    static_cast<size_t>(kT5) * kVecsPerTile};
        }
    };
    struct UpL5Of {
        static UpsampleArgs of(const Phase2Values &) {
            return {kB, kH5, kRq5, static_cast<size_t>(kT5B) * kVecsPerTile, static_cast<size_t>(kT5) * kVecsPerTile,
                    static_cast<size_t>(kT4B) * kVecsPerTile, static_cast<size_t>(kT4) * kVecsPerTile};
        }
    };
    struct Fpn0AddOf {
        static SignedAddArgs of(const Phase2Values & a) {
            return {a.convs[64].aux + 2048, kT4B, static_cast<size_t>(kT4B) * kTileB};
        }
    };
    template <int kConvIdx, int kDstT>
    struct SiluOf {
        static SiluInplaceArgs of(const Phase2Values & a) {
            return {a.convs[kConvIdx].aux, kDstT, static_cast<size_t>(kDstT) * kTileB};
        }
    };

    struct AifiLoopCount {
        static constexpr int count(const Phase2Values &) { return kB; }
    };
    struct AifiScope {
        struct Item {
            const Phase2Values * p2;
            int ib;
        };
        static constexpr Item of(const Phase2Values & a, int ib) { return {&a, ib}; }
    };
    using AifiItem = typename AifiScope::Item;

    struct AifiUnpackOf {
        static AifiConvertArgs of(const AifiItem & it) {
            return {reinterpret_cast<const float *>(it.p2->convs[57].aux), it.ib,
                    static_cast<size_t>(kT5B) * kVecsPerTile};
        }
    };
    struct AifiPackOf {
        static AifiConvertArgs of(const AifiItem & it) {
            return {it.p2->p5_out_q, it.ib, static_cast<size_t>(kT5B) * kVecsPerTile};
        }
    };

    struct AifiQkOf {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiX>, Writes<AifiQ>, Writes<AifiK>> & a) {
            return {.lin = a.p2->aifi_lin[0],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiX>(),
                    .src_b = a.p2->aifi_pos,
                    .dst = a.template write<AifiQ>(),
                    .dst2 = a.template write<AifiK>()};
        }
    };
    struct AifiVOf {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiX>, Writes<AifiV>> & a) {
            return {.lin = a.p2->aifi_lin[1],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiX>(),
                    .dst = a.template write<AifiV>()};
        }
    };
    struct AifiPackKvOf {
        static w8a8::SelfAttnArgs plan(const AifiItem &) {
            return {nullptr, nullptr, nullptr, nullptr, rtd::kAifiTokens, kAifiBlocks};
        }
        static w8a8::SelfAttnArgs of(const schedule::Placed<AifiItem, Reads<AifiK>, Reads<AifiV>> & a) {
            return {nullptr, a.template read<AifiK>(), a.template read<AifiV>(), nullptr, rtd::kAifiTokens,
                    kAifiBlocks};
        }
    };
    struct AifiAttnOf {
        static w8a8::SelfAttnArgs plan(const AifiItem &) {
            return {nullptr, nullptr, nullptr, nullptr, rtd::kAifiTokens, kAifiBlocks};
        }
        static w8a8::SelfAttnArgs of(const schedule::Placed<AifiItem, Reads<AifiQ>, Writes<AifiAttnOut>> & a) {
            return {a.template read<AifiQ>(), nullptr, nullptr, a.template write<AifiAttnOut>(), rtd::kAifiTokens,
                    kAifiBlocks};
        }
    };
    struct AifiOutOf {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<AifiItem, Reads<AifiAttnOut>, Reads<AifiX>, Writes<AifiY1>> & a) {
            return {.lin = a.p2->aifi_lin[2],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiAttnOut>(),
                    .dst = a.template write<AifiY1>(),
                    .residual = a.template read<AifiX>(),
                    .ln_gamma = a.p2->aifi_norm1,
                    .ln_beta = a.p2->aifi_norm1 + rtd::kHidden};
        }
    };
    struct AifiFc1Of {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiY1>, Writes<AifiH>> & a) {
            return {.lin = a.p2->aifi_lin[3],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiY1>(),
                    .dst = a.template write<AifiH>()};
        }
    };
    struct AifiFc2Of {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiH>, Reads<AifiY1>, Writes<AifiY2>> & a) {
            return {.lin = a.p2->aifi_lin[4],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiH>(),
                    .dst = a.template write<AifiY2>(),
                    .residual = a.template read<AifiY1>(),
                    .ln_gamma = a.p2->aifi_norm2,
                    .ln_beta = a.p2->aifi_norm2 + rtd::kHidden};
        }
    };

    template <int kBase>
    using L3BlockSeq = schedule::Sequence<
        schedule::Bound<Conv1x1Pipe<32, 8>, ConvOf<kBase + 0, kT4B, kT4B>, C3Buf, Mid8A>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, false>, ConvOf<kBase + 1, kT4B, kT4B>,
                        Mid8A, Mid8B>,
        schedule::Bound<Conv1x1AddPipe<8, 32, 25>, ConvOf<kBase + 2, kT4B, kT4B>, Mid8B, C3Buf>>;

    template <int kBase>
    using L4BlockSeq = schedule::Sequence<
        schedule::Bound<Conv1x1Pipe<64, 16>, ConvOf<kBase + 0, kT5B, kT5B>, C4Buf, Mid16_20A>,
        schedule::Bound<Conv3x3Pipe<16, 16, kH5, kRq5, kT5, kH5, kRq5, kT5, 1, false>, ConvOf<kBase + 1, kT5B, kT5B>,
                        Mid16_20A, Mid16_20B>,
        schedule::Bound<Conv1x1AddPipe<16, 64, 14>, ConvOf<kBase + 2, kT5B, kT5B>, Mid16_20B, C4Buf>>;

    using Sequence = schedule::Sequence<
        schedule::Bound<LoadBatchPlanesPipe, LoadC3Of, C3Buf>,
        L3BlockSeq<30>,
        L3BlockSeq<33>,
        L3BlockSeq<36>,
        L3BlockSeq<39>,
        L3BlockSeq<42>,
        schedule::Bound<Conv1x1Pipe<32, 8>, ConvOf<56, kT4B, kT4B>, C3Buf, P4Tmp>,
        schedule::Bound<StoreBatchPlanesPipe, StoreP4TmpOf, P4Tmp>,
        schedule::Bound<AvgPoolPipe, AvgL4Of, C3Buf, Sub3>,
        schedule::Bound<Conv1x1Pipe<32, 16>, ConvOf<45, kT4B, kT4B>, C3Buf, Mid16_40>,
        schedule::Bound<Conv3x3Pipe<16, 8, kH4, kRq4, kT4, kH5, kRq5, kT5, 2, false, 0>, ConvOf<46, kT4B, kT5B>,
                        Mid16_40, Mid16_20A>,
        schedule::Bound<Conv3x3UpdPipe<16, 8, kH4, kRq4, kT4, kH5, kRq5, kT5, 2, false, 8>, ConvOf<46, kT4B, kT5B>,
                        Mid16_40, Mid16_20A>,
        schedule::Bound<Conv1x1Pipe<32, 64>, ConvOf<48, kT5B, kT5B>, Sub3, C4Buf>,
        schedule::Bound<Conv1x1AddPipe<16, 64, 14>, ConvOf<47, kT5B, kT5B>, Mid16_20A, C4Buf>,
        L4BlockSeq<49>,
        L4BlockSeq<52>,
        schedule::Bound<Conv1x1Pipe<64, 8>, ConvOf<57, kT5B, kT5B>, C4Buf, P5In>,
        // AIFI Transformer (1-pass FP16 pos add + fused QK!)
        schedule::Serial<DeclareTensors<Phase2Values, P5Enc>>,
        schedule::Repeat<
            AifiLoopCount,
            schedule::With<
                AifiScope,
                schedule::Bound<AifiUnpackPipe, AifiUnpackOf, P5In, AifiX>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 512, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp16Split2>,
                                AifiQkOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, AifiVOf>,
                schedule::Bound<w8a8::PackKvPipe<kAifiBlocks>, AifiPackKvOf, AifiKTiles, AifiVTiles>,
                schedule::Bound<w8a8::SelfAttnCorePipe<kAifiBlocks>, AifiAttnOf, AifiKTiles, AifiVTiles>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, AifiOutOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 1024, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Gelu>, AifiFc1Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<1024, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, AifiFc2Of>,
                schedule::Bound<AifiPackPipe, AifiPackOf, AifiY2, P5Enc>>>,
        // CCFF (8-cycle vlut32 SiLU + 7-cycle integer SignedAdd!)
        schedule::Bound<Conv1x1SiluPipe<8, 8>, ConvOf<58, kT5B, kT5B>, P5Enc, L5Buf>,
        schedule::Bound<StoreBatchPlanesPipe, StoreL5Of, L5Buf>,
        schedule::Bound<UpsamplePipe, UpL5Of, L5Buf, Cat40>,
        schedule::Bound<LoadBatchPlanesUpdPipe, LoadP4ToCat40Of, Cat40>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<64, kT4B, kT4B>, Cat40, X2_40>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<60, kT4B, kT4B>, Cat40, X1_40A>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<61, kT4B, kT4B>, X1_40A,
                        X1_40B>,
        schedule::Bound<SiluInplacePipe, SiluOf<61, kT4B>, X1_40B>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<62, kT4B, kT4B>, X1_40B,
                        X1_40A>,
        schedule::Bound<SiluInplacePipe, SiluOf<62, kT4B>, X1_40A>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<63, kT4B, kT4B>, X1_40A,
                        X1_40B>,
        schedule::Bound<SiluInplacePipe, SiluOf<63, kT4B>, X1_40B>,
        schedule::Bound<SignedAddPipe, Fpn0AddOf, X1_40B, X2_40, F4Buf>,
        schedule::Bound<Conv1x1SiluPipe<8, 8>, ConvOf<59, kT4B, kT4B>, F4Buf, L4Buf>,
        schedule::Bound<StoreBatchPlanesPipe, StoreL4Of, L4Buf>>;

    using Graph = schedule::Graph<Phase2Values, Layout, Sequence>;
};

// ===========================================================================
// GRAPH 3: Phase3Fpn80Graph (Per-Image 80x80: Up(L4)+P3 -> fpn_blocks.1 -> sat.ub input_proj.0 & downsample_convs.0)
// ===========================================================================
struct Phase3Values {
    const uint8_t * l4_ddr;
    const uint8_t * p3_ddr;
    uint8_t * d4_ddr;
    uint8_t * memory_u8;  // this image's [8 cb][132 tiles][2048 B] in DDR
    ConvRef convs[rtd::kSatConvs];
};

struct P3L4 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return kL4ImgBytes; }
};
struct P3Cat80 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 16 * kT3 * kTileB; }
};
struct P3X2 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }
};
struct P3X1A : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }
};
struct P3X1B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }
};
struct P3O3 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }
};
struct P3Mem0 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 8 * kT3 * kTileB; }
};
struct P3D4 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return kD4ImgBytes; }
};

struct Phase3Layout {
    static constexpr Phase3Values planned() { return {}; }
    template <class T>
    static constexpr size_t bytes(const Phase3Values &, const T *) {
        return T::bytes();
    }
};

struct P3LoadL4Of {
    static CopyArgs of(const Phase3Values & a) { return {a.l4_ddr, nullptr, kL4ImgBytes, 0}; }
};
struct P3UpL4Of {
    static UpsampleArgs of(const Phase3Values &) {
        return {1, kH4, kRq4, static_cast<size_t>(kT4) * kVecsPerTile, static_cast<size_t>(kT4) * kVecsPerTile,
                static_cast<size_t>(kT3) * kVecsPerTile, static_cast<size_t>(kT3) * kVecsPerTile};
    }
};
struct P3LoadP3Of {
    static CopyArgs of(const Phase3Values & a) { return {a.p3_ddr, nullptr, kP3ImgBytes, 8 * kT3 * kTileB}; }
};
template <int kConvIdx, int kSrcT, int kDstT>
struct P3ConvOf {
    static SatConvArgs of(const Phase3Values & a) {
        return {a.convs[kConvIdx], kDstT, static_cast<size_t>(kSrcT) * kTileB,
                static_cast<size_t>(kDstT) * kTileB, 0, 0, 0, 0, 0, 0};
    }
};
struct P3Fpn1AddOf {
    static SignedAddArgs of(const Phase3Values & a) {
        return {a.convs[69].aux + 2048, kT3, static_cast<size_t>(kT3) * kTileB};
    }
};
template <int kConvIdx, int kDstT>
struct P3SiluOf {
    static SiluInplaceArgs of(const Phase3Values & a) {
        return {a.convs[kConvIdx].aux, kDstT, static_cast<size_t>(kDstT) * kTileB};
    }
};
struct P3StoreMem0Of {
    static BatchPlaneCopyArgs of(const Phase3Values & a) {
        return {nullptr, a.memory_u8, 8, 1, kT3 * kTileB, kMemCbStride, 0, kMemImgBytes, 0};
    }
};
struct P3StoreD4Of {
    static CopyArgs of(const Phase3Values & a) { return {nullptr, a.d4_ddr, kD4ImgBytes, 0}; }
};

using Phase3Sequence = schedule::Sequence<
    schedule::Bound<LoadFromDdrPipe, P3LoadL4Of, P3L4>,
    schedule::Bound<UpsamplePipe, P3UpL4Of, P3L4, P3Cat80>,
    schedule::Bound<LoadFromDdrUpdPipe, P3LoadP3Of, P3Cat80>,
    schedule::Bound<Conv1x1SiluPipe<16, 8>, P3ConvOf<69, kT3, kT3>, P3Cat80, P3X2>,
    schedule::Bound<Conv1x1SiluPipe<16, 8>, P3ConvOf<65, kT3, kT3>, P3Cat80, P3X1A>,
    schedule::Bound<Conv3x3Pipe<8, 8, kH3, kRq3, kT3, kH3, kRq3, kT3, 1, true>, P3ConvOf<66, kT3, kT3>, P3X1A, P3X1B>,
    schedule::Bound<SiluInplacePipe, P3SiluOf<66, kT3>, P3X1B>,
    schedule::Bound<Conv3x3Pipe<8, 8, kH3, kRq3, kT3, kH3, kRq3, kT3, 1, true>, P3ConvOf<67, kT3, kT3>, P3X1B, P3X1A>,
    schedule::Bound<SiluInplacePipe, P3SiluOf<67, kT3>, P3X1A>,
    schedule::Bound<Conv3x3Pipe<8, 8, kH3, kRq3, kT3, kH3, kRq3, kT3, 1, true>, P3ConvOf<68, kT3, kT3>, P3X1A, P3X1B>,
    schedule::Bound<SiluInplacePipe, P3SiluOf<68, kT3>, P3X1B>,
    schedule::Bound<SignedAddPipe, P3Fpn1AddOf, P3X1B, P3X2, P3O3>,
    // Unified sat.ub decoder.input_proj.0 (conv 82) -> 2D UDMA into memory_u8 tiles [0..99]!
    schedule::Bound<Conv1x1Pipe<8, 8>, P3ConvOf<82, kT3, kT3>, P3O3, P3Mem0>,
    schedule::Bound<StoreBatchPlanesPipe, P3StoreMem0Of, P3Mem0>,
    schedule::Bound<Conv3x3Pipe<8, 8, kH3, kRq3, kT3, kH4, kRq4, kT4, 2, true>, P3ConvOf<70, kT3, kT4>, P3O3, P3D4>,
    schedule::Bound<SiluInplacePipe, P3SiluOf<70, kT4>, P3D4>,
    schedule::Bound<StoreToDdrPipe, P3StoreD4Of, P3D4>>;

using Phase3Graph = schedule::Graph<Phase3Values, Phase3Layout, Phase3Sequence>;

// ===========================================================================
// GRAPH 4: Phase4PanGraph<kB> (PAN 40x40 + 20x20 -> sat.ub input_proj.1 & input_proj.2)
// ===========================================================================
struct Phase4Values {
    const uint8_t * d4_ddr;
    const uint8_t * l4_ddr;
    const uint8_t * l5_ddr;
    uint8_t * memory_u8;  // first image of chunk [kB][8 cb][132 tiles][2048 B] in DDR
    ConvRef convs[rtd::kSatConvs];
};

template <int kB>
struct Phase4Template {
    static constexpr int kT4B = kB * kT4;
    static constexpr int kT5B = kB * kT5;

    struct Cat40 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 16 * kT4B * kTileB; }
    };
    struct X2_40 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct X1_40A : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct X1_40B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct O4Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct Mem1Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT4B * kTileB; }
    };
    struct Cat20 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 16 * kT5B * kTileB; }
    };
    struct X2_20 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };
    struct X1_20A : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };
    struct X1_20B : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };
    struct O5Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };
    struct Mem2Buf : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * kT5B * kTileB; }
    };

    struct Layout {
        static constexpr Phase4Values planned() { return {}; }
        template <class T>
        static constexpr size_t bytes(const Phase4Values &, const T *) {
            return T::bytes();
        }
    };

    struct LoadD4Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {a.d4_ddr, nullptr, 8, kB, kT4 * kTileB, kT4 * kTileB, 0, kD4ImgBytes, 0};
        }
    };
    struct LoadL4Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {a.l4_ddr, nullptr, 8, kB, kT4 * kTileB, kT4 * kTileB, 0, kL4ImgBytes, 8 * kT4B * kTileB};
        }
    };
    struct LoadL5Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {a.l5_ddr, nullptr, 8, kB, kT5 * kTileB, kT5 * kTileB, 0, kL5ImgBytes, 8 * kT5B * kTileB};
        }
    };
    template <int kConvIdx, int kSrcT, int kDstT>
    struct ConvOf {
        static SatConvArgs of(const Phase4Values & a) {
            return {a.convs[kConvIdx], kDstT, static_cast<size_t>(kSrcT) * kTileB,
                    static_cast<size_t>(kDstT) * kTileB, 0, 0, 0, 0, 0, 0};
        }
    };
    struct Pan0AddOf {
        static SignedAddArgs of(const Phase4Values & a) {
            return {a.convs[76].aux + 2048, kT4B, static_cast<size_t>(kT4B) * kTileB};
        }
    };
    struct Pan1AddOf {
        static SignedAddArgs of(const Phase4Values & a) {
            return {a.convs[81].aux + 2048, kT5B, static_cast<size_t>(kT5B) * kTileB};
        }
    };
    template <int kConvIdx, int kDstT>
    struct SiluOf {
        static SiluInplaceArgs of(const Phase4Values & a) {
            return {a.convs[kConvIdx].aux, kDstT, static_cast<size_t>(kDstT) * kTileB};
        }
    };
    struct StoreMem1Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {nullptr, a.memory_u8, 8, kB, kT4 * kTileB, kMemCbStride, static_cast<size_t>(kT3) * kTileB,
                    kMemImgBytes, 0};
        }
    };
    struct StoreMem2Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {nullptr, a.memory_u8, 8, kB, kT5 * kTileB, kMemCbStride,
                    static_cast<size_t>(kT3 + kT4) * kTileB, kMemImgBytes, 0};
        }
    };

    using Sequence = schedule::Sequence<
        schedule::Bound<LoadBatchPlanesPipe, LoadD4Of, Cat40>,
        schedule::Bound<LoadBatchPlanesUpdPipe, LoadL4Of, Cat40>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<76, kT4B, kT4B>, Cat40, X2_40>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<72, kT4B, kT4B>, Cat40, X1_40A>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<73, kT4B, kT4B>, X1_40A,
                        X1_40B>,
        schedule::Bound<SiluInplacePipe, SiluOf<73, kT4B>, X1_40B>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<74, kT4B, kT4B>, X1_40B,
                        X1_40A>,
        schedule::Bound<SiluInplacePipe, SiluOf<74, kT4B>, X1_40A>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<75, kT4B, kT4B>, X1_40A,
                        X1_40B>,
        schedule::Bound<SiluInplacePipe, SiluOf<75, kT4B>, X1_40B>,
        schedule::Bound<SignedAddPipe, Pan0AddOf, X1_40B, X2_40, O4Buf>,
        schedule::Bound<Conv1x1Pipe<8, 8>, ConvOf<83, kT4B, kT4B>, O4Buf, Mem1Buf>,
        schedule::Bound<StoreBatchPlanesPipe, StoreMem1Of, Mem1Buf>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH4, kRq4, kT4, kH5, kRq5, kT5, 2, true>, ConvOf<71, kT4B, kT5B>, O4Buf,
                        Cat20>,
        schedule::Bound<SiluInplacePipe, SiluOf<71, kT5B>, Cat20>,
        schedule::Bound<LoadBatchPlanesUpdPipe, LoadL5Of, Cat20>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<81, kT5B, kT5B>, Cat20, X2_20>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<77, kT5B, kT5B>, Cat20, X1_20A>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH5, kRq5, kT5, kH5, kRq5, kT5, 1, true>, ConvOf<78, kT5B, kT5B>, X1_20A,
                        X1_20B>,
        schedule::Bound<SiluInplacePipe, SiluOf<78, kT5B>, X1_20B>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH5, kRq5, kT5, kH5, kRq5, kT5, 1, true>, ConvOf<79, kT5B, kT5B>, X1_20B,
                        X1_20A>,
        schedule::Bound<SiluInplacePipe, SiluOf<79, kT5B>, X1_20A>,
        schedule::Bound<Conv3x3Pipe<8, 8, kH5, kRq5, kT5, kH5, kRq5, kT5, 1, true>, ConvOf<80, kT5B, kT5B>, X1_20A,
                        X1_20B>,
        schedule::Bound<SiluInplacePipe, SiluOf<80, kT5B>, X1_20B>,
        schedule::Bound<SignedAddPipe, Pan1AddOf, X1_20B, X2_20, O5Buf>,
        schedule::Bound<Conv1x1Pipe<8, 8>, ConvOf<84, kT5B, kT5B>, O5Buf, Mem2Buf>,
        schedule::Bound<StoreBatchPlanesPipe, StoreMem2Of, Mem2Buf>>;

    using Graph = schedule::Graph<Phase4Values, Layout, Sequence>;
};

runtime::Status load_model(runtime::Session & session, const int32_t * references, LoadedModel & out) {
    const int32_t * ref = references;
    constexpr int kConvStride = protocol::blob_references(conv_part::kCount);
    if (const auto st = layers_in_model<kConvStride>(session, ref, rtd::kSatConvs, out.sat_convs); !st) return st;
    ref += rtd::kSatConvs * kConvStride;

    constexpr int kSatLinStride = protocol::blob_references(rtd::sat_linear_part::kCount);
    if (const auto st = layers_in_model<kSatLinStride>(session, ref, rtd::kSatLinears, out.sat_linears); !st) {
        return st;
    }
    ref += rtd::kSatLinears * kSatLinStride;

    constexpr int kI32LinStride = protocol::blob_references(rtd::i32_linear_part::kCount);
    if (const auto st = layers_in_model<kI32LinStride>(session, ref, rtd::kI32Linears, out.i32_linears); !st) {
        return st;
    }
    ref += rtd::kI32Linears * kI32LinStride;

    constexpr int kLinStride = protocol::blob_references(rtd::w8a8_linear_part::kCount);
    if (const auto st = layers_in_model<kLinStride>(session, ref, rtd::kTotalLinears, out.linears); !st) return st;
    ref += rtd::kTotalLinears * kLinStride;

    const auto aifi = layer_in_model(session, ref);
    if (!aifi) return std::unexpected(aifi.error());
    out.aifi_meta = *aifi;
    ref += protocol::blob_references(aifi_part::kCount);

    const auto dc = layer_in_model(session, ref);
    if (!dc) return std::unexpected(dc.error());
    out.dec_common = *dc;
    ref += protocol::blob_references(rtd::dec_common_part::kCount);

    constexpr int kDecMetaStride = protocol::blob_references(rtd::dec_layer_meta_part::kCount);
    if (const auto st = layers_in_model<kDecMetaStride>(session, ref, rtd::kDecoderLayers, out.dec_meta); !st) {
        return st;
    }
    return {};
}

}  // namespace

runtime::Status run_backbone_encoder(runtime::Session & session, const schedule::GraphUse & use,
                                     const LoadedModel & model, const uint8_t * images, int batch,
                                     uint8_t * memory_u8) {
    Workspace * ws = session.state<Workspace>();
    if (ws == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (const runtime::Status st = ws->ensure(batch); !st) return st;

    ConvRef convs[rtd::kSatConvs];
    for (int i = 0; i < rtd::kSatConvs; i++) {
        convs[i] = {model.sat_convs[i].part<uint8_t>(conv_part::kWeights),
                    model.sat_convs[i].part<uint8_t>(conv_part::kOutputBlocks),
                    model.sat_convs[i].part<uint8_t>(conv_part::kAux),
                    model.sat_convs[i].part<uint8_t>(conv_part::kPadCodes)};
    }

    // 1. Phase 1 per image (Stem + L1/L2 + P3_in + L3.0)
    Phase1Values p1{};
    std::memcpy(p1.convs, convs, sizeof(convs));
    for (int b = 0; b < batch; b++) {
        p1.image = images + static_cast<size_t>(b) * rtd::kImageBytes;
        p1.p3_ddr = ws->p3_ddr.get() + static_cast<size_t>(b) * kP3ImgBytes;
        p1.c3_ddr = ws->c3_ddr.get() + static_cast<size_t>(b) * kC3ImgBytes;
        if (const runtime::Status st = Phase1Graph::run(use, p1); !st) return st;
    }

    // 2. Phase 2 in chunks of kB = 2 (or 1): L3.1..5 + L4 + AIFI + FPN0 -> L4 & L5
    Phase2Values p2{};
    std::memcpy(p2.convs, convs, sizeof(convs));
    p2.aifi_lin[0] = w8a8::linear_ref(model.linears[0], 512);  // fused Q+K
    p2.aifi_lin[1] = w8a8::linear_ref(model.linears[1], 256);
    p2.aifi_lin[2] = w8a8::linear_ref(model.linears[2], 256);
    p2.aifi_lin[3] = w8a8::linear_ref(model.linears[3], 1024);
    p2.aifi_lin[4] = w8a8::linear_ref(model.linears[4], 256);
    p2.aifi_norm1 = model.aifi_meta.part<float>(aifi_part::kNorm1);
    p2.aifi_norm2 = model.aifi_meta.part<float>(aifi_part::kNorm2);
    p2.aifi_pos = model.aifi_meta.part<_Float16>(aifi_part::kPosEmbed);
    p2.p5_out_q = model.aifi_meta.part<float>(aifi_part::kP5OutQ);

    for (int b = 0; b < batch;) {
        const int kb = (batch - b >= 2) ? 2 : 1;
        p2.c3_ddr = ws->c3_ddr.get() + static_cast<size_t>(b) * kC3ImgBytes;
        p2.l4_ddr = ws->l4_ddr.get() + static_cast<size_t>(b) * kL4ImgBytes;
        p2.l5_ddr = ws->l5_ddr.get() + static_cast<size_t>(b) * kL5ImgBytes;
        const runtime::Status st = (kb == 2) ? Phase2Template<2>::Graph::run(use, p2)
                                             : Phase2Template<1>::Graph::run(use, p2);
        if (!st) return st;
        b += kb;
    }

    // 3. Phase 3 per image (80x80 FPN1 + sat.ub input_proj.0 + downsample_convs.0)
    Phase3Values p3{};
    std::memcpy(p3.convs, convs, sizeof(convs));
    for (int b = 0; b < batch; b++) {
        p3.l4_ddr = ws->l4_ddr.get() + static_cast<size_t>(b) * kL4ImgBytes;
        p3.p3_ddr = ws->p3_ddr.get() + static_cast<size_t>(b) * kP3ImgBytes;
        p3.d4_ddr = ws->d4_ddr.get() + static_cast<size_t>(b) * kD4ImgBytes;
        p3.memory_u8 = memory_u8 + static_cast<size_t>(b) * kMemImgBytes;
        if (const runtime::Status st = Phase3Graph::run(use, p3); !st) return st;
    }

    // 4. Phase 4 in chunks of kB = 2 (or 1): PAN0 + sat.ub input_proj.1 + downsample_convs.1 + PAN1 + sat.ub input_proj.2
    Phase4Values p4{};
    std::memcpy(p4.convs, convs, sizeof(convs));
    for (int b = 0; b < batch;) {
        const int kb = (batch - b >= 2) ? 2 : 1;
        p4.d4_ddr = ws->d4_ddr.get() + static_cast<size_t>(b) * kD4ImgBytes;
        p4.l4_ddr = ws->l4_ddr.get() + static_cast<size_t>(b) * kL4ImgBytes;
        p4.l5_ddr = ws->l5_ddr.get() + static_cast<size_t>(b) * kL5ImgBytes;
        p4.memory_u8 = memory_u8 + static_cast<size_t>(b) * kMemImgBytes;
        const runtime::Status st = (kb == 2) ? Phase4Template<2>::Graph::run(use, p4)
                                             : Phase4Template<1>::Graph::run(use, p4);
        if (!st) return st;
        b += kb;
    }

    return {};
}

runtime::Status run(runtime::Session & session, const Arguments & a) {
    if (a.references == nullptr || a.images == nullptr || a.pred_logits == nullptr || a.pred_boxes == nullptr ||
        a.batch <= 0 || a.batch > rtd::kMaxBatch) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LoadedModel model{};
    if (const runtime::Status st = load_model(session, a.references, model); !st) return st;

    Workspace * ws = session.state<Workspace>();
    if (ws == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (const runtime::Status st = ws->ensure(a.batch); !st) return st;

    const schedule::GraphUse use(session);
    if (const runtime::Status st = use.status(); !st) return st;

    uint8_t * memory_u8 = ws->memory_u8.get();
    {
        const runtime::HmxHold hmx_hold(session);
        if (const runtime::Status st = run_backbone_encoder(session, use, model, a.images, a.batch, memory_u8); !st) {
            return st;
        }
        if (const runtime::Status st =
                run_decoder(session, use, model, memory_u8, a.batch, a.pred_logits, a.pred_boxes);
            !st) {
            return st;
        }
    }
    return {};
}

}  // namespace benzene::models::rtdetrv2
