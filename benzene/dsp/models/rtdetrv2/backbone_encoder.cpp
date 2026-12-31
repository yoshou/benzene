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
namespace mem_part = rtd::mem_proj_part;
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
constexpr size_t kWBytes = i8::kWeightBytes;
constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kBiasB = cnn::kBiasBlockBytes;
constexpr size_t kAddParamB = 512;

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
constexpr size_t kMemImgBytes = static_cast<size_t>(rtd::kMemoryTokens) * rtd::kHidden * sizeof(_Float16);

struct AlignedDeleter {
    void operator()(uint8_t * p) const { std::free(p); }
};
using AlignedBuf = std::unique_ptr<uint8_t[], AlignedDeleter>;

AlignedBuf alloc_aligned(size_t bytes) {
    void * p = nullptr;
    if (posix_memalign(&p, kTileB, ((bytes + kTileB - 1) / kTileB) * kTileB) != 0) return nullptr;
    return AlignedBuf(static_cast<uint8_t *>(p));
}

// Persistent DDR scratch allocated once per session and reused across calls.
struct Workspace {
    int capacity = 0;
    AlignedBuf p3_ddr;
    AlignedBuf c3_ddr;
    AlignedBuf l4_ddr;
    AlignedBuf l5_ddr;
    AlignedBuf d4_ddr;
    AlignedBuf memory_fp16;

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const int cap = (batch < 2) ? 2 : batch;
        p3_ddr = alloc_aligned(static_cast<size_t>(cap) * kP3ImgBytes);
        c3_ddr = alloc_aligned(static_cast<size_t>(cap) * kC3ImgBytes);
        l4_ddr = alloc_aligned(static_cast<size_t>(cap) * kL4ImgBytes);
        l5_ddr = alloc_aligned(static_cast<size_t>(cap) * kL5ImgBytes);
        d4_ddr = alloc_aligned(static_cast<size_t>(cap) * kD4ImgBytes);
        memory_fp16 = alloc_aligned(static_cast<size_t>(cap) * kMemImgBytes);
        if (!p3_ddr || !c3_ddr || !l4_ddr || !l5_ddr || !d4_ddr || !memory_fp16) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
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

struct MemProjRef {
    const uint8_t * stream;
    const float * scales;
    const float * bias;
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

// --------------------------------------------------------------------------- HMX INT8 sat.ub Microkernels
[[gnu::always_inline]] inline void hmx_clear_both_int8() {
    tile::clear_integer_accumulator();
    tile::swap_accumulator();
    tile::clear_integer_accumulator();
    tile::swap_accumulator();
}

[[gnu::always_inline]] inline schedule::Transfer contiguous_transfer(size_t offset, const void * source,
                                                                     uint32_t bytes) {
    return {offset, source, bytes, 1, bytes, bytes};
}

template <int kKTiles>
[[gnu::always_inline]] inline void hmx_single_col_strided(const uint8_t * act_base, size_t k_step,
                                                          const uint8_t * w_col0, const uint8_t * bias0,
                                                          uint8_t * dst_col0, int tiles) {
    const uint32_t ar = kTileB - 1;
    const uint32_t wr = kWBytes - 1;
    const uint32_t zero = 0;
    const uint8_t * tb = act_base;
    uint8_t * d0 = dst_col0;
    hmx_clear_both_int8();
    for (int t = 0; t < tiles; t++) {
        const uint8_t * a = tb;
        const uint8_t * w = w_col0;
        for (int k = 0; k < kKTiles; k++) {
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):deep\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                "}\n"
                :
                : [a] "r"(a), [w] "r"(w), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
            a += k_step;
            w += kWBytes;
        }
        asm volatile(
            "bias = mxmem2(%[b0])\n"
            "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            :
            : [b0] "r"(bias0), [d0] "r"(d0), [z] "r"(zero)
            : "memory");
        tb += kTileB;
        d0 += kTileB;
    }
}

template <int kKTiles>
[[gnu::always_inline]] inline void hmx_colpair_strided_tiles(const uint8_t * act_base, size_t k_step,
                                                             const uint8_t * w_col0, const uint8_t * w_col1,
                                                             const uint8_t * bias0, const uint8_t * bias1,
                                                             uint8_t * dst_col0, uint8_t * dst_col1, int tiles) {
    static_assert(kKTiles >= 2 && kKTiles <= 1023);
    const uint32_t act_range = kTileB - 1;
    const uint32_t w_range = kWBytes - 1;
    const uint32_t zero = 0;
    const uint8_t * tb = act_base;
    uint8_t * d0 = dst_col0;
    uint8_t * d1 = dst_col1;
    const uint8_t * a;
    const uint8_t * w0;
    const uint8_t * w1;
    asm volatile(
        "loop1(0f, %[tiles])\n"
        "0:\n"
        "{\n"
        " %[a] = %[tb]\n"
        " %[w0] = %[w0b]\n"
        " %[w1] = %[w1b]\n"
        " loop0(1f, #%[kt])\n"
        "}\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], %[kstep])\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " bias = mxmem2(%[b0])\n"
        " %[tb] = add(%[tb], #2048)\n"
        "}\n"
        "{\n"
        " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
        " %[d0] = add(%[d0], #2048)\n"
        "}\n"
        "bias = mxmem2(%[b1])\n"
        "{\n"
        " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
        " %[d1] = add(%[d1], #2048)\n"
        "}:endloop1\n"
        : [tb] "+&r"(tb), [d0] "+&r"(d0), [d1] "+&r"(d1), [a] "=&r"(a), [w0] "=&r"(w0), [w1] "=&r"(w1)
        : [w0b] "r"(w_col0), [w1b] "r"(w_col1), [b0] "r"(bias0), [b1] "r"(bias1), [kstep] "r"(k_step),
          [ar] "r"(act_range), [wr] "r"(w_range), [z] "r"(zero), [tiles] "r"(tiles), [kt] "i"(kKTiles)
        : "lc0", "sa0", "lc1", "sa1", "memory");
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

[[gnu::always_inline]] inline void apply_silu_inplace_cb(const float * aux, Vector<uint8_t> * __restrict dst, int cb,
                                                         int v0, int v1) {
    const Vector<float> s_pre = vector::load_unaligned(aux + 0 * 256 + 32 * cb);
    const Vector<float> o_pre = vector::load_unaligned(aux + 1 * 256 + 32 * cb);
    const Vector<float> inv_sp = vector::load_unaligned(aux + 2 * 256 + 32 * cb);
    const Vector<float> zp_p05 = vector::load_unaligned(aux + 3 * 256 + 32 * cb) + 0.5f;
    for (int v = v0; v < v1; v++) {
        Vector<float> x[4];
        w8a8::unpack_quad_to_4_f32(dst[v], s_pre, o_pre, x);
        w8a8::silu_batch4(x);
        dst[v] = w8a8::quant_4_f32_to_quad(x[0], x[1], x[2], x[3], inv_sp, zp_p05);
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
[[gnu::noinline]] void pack_native_3x3_s1_tile(const uint8_t * src_u8, size_t src_plane_vecs,
                                               const Vector<uint8_t> * pad_native, int t, uint8_t * dst_slot,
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

    for (int cb = 0; cb < kKin; cb++) {
        const Vector<uint8_t> pad = kHasPad ? pad_native[cb] : zero;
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
[[gnu::noinline]] void pack_native_3x3_s2_tile(const uint8_t * src_u8, size_t src_plane_vecs,
                                               const Vector<uint8_t> * pad_native, int t, uint8_t * dst_slot) {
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

    for (int cb = 0; cb < kKin; cb++) {
        const Vector<uint8_t> pad = kHasPad ? pad_native[cb] : zero;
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
};

struct SrcPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct DstPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};

using Conv1x1Uses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Writes<DstPort>>;
using Conv1x1AddUses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Updates<DstPort>>;
using Conv3x3Uses = schedule::Placed<SatConvArgs, Reads<SrcPort>, Writes<DstPort>>;

// 1x1 sat.ub Conv2d (with optional fused HVX SiLU on output).
// Processes 1 colpair (2 output cb) per unit -> overlaps HMX with weight DMA and optional HVX SiLU!
template <int kKin, int kKout, bool kSilu>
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
                return contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                           static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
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
        hmx_clear_both_int8();
        hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                                        w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                        b_base + static_cast<size_t>(cb) * kBiasB,
                                        b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                        dst + static_cast<size_t>(cb) * a.dst_plane_bytes,
                                        dst + static_cast<size_t>(cb + 1) * a.dst_plane_bytes, a.tiles);
    }
};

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
                return contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                           static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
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
        hmx_clear_both_int8();
        hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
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
        const auto * aux = reinterpret_cast<const float *>(a.conv.aux);
        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>() + a.dst_tile_off * kTileB);
        apply_silu_inplace_cb(aux, dst + static_cast<size_t>(cb0 + 0) * plane_vecs, cb0 + 0, v0, v1);
        apply_silu_inplace_cb(aux, dst + static_cast<size_t>(cb0 + 1) * plane_vecs, cb0 + 1, v0, v1);
    }
};

template <int kKout>
struct ColPairUnits {
    static int units(const SatConvArgs &) { return kKout / 2; }
};

template <int kKin, int kKout>
using Conv1x1Pipe = schedule::Pipeline<
    Conv1x1Uses, schedule::Chain<schedule::Stage<Conv1x1Stage<kKin, kKout, false>, schedule::OnDriver<0>>>,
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
                return contiguous_transfer(static_cast<size_t>(kKout) * kColBytes, a.conv.out_blocks,
                                           static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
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
        hmx_clear_both_int8();
        hmx_colpair_strided_tiles<kKin>(src, a.src_plane_bytes, w_base + static_cast<size_t>(cb) * kColBytes,
                                        w_base + static_cast<size_t>(cb + 1) * kColBytes,
                                        b_base + static_cast<size_t>(cb) * kBiasB,
                                        b_base + static_cast<size_t>(cb + 1) * kBiasB, dst,
                                        dst + static_cast<size_t>(kTileChunk) * kTileB, nt);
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
            const Vector<uint8_t> ma = vector::load(ap + 0);
            const Vector<uint8_t> mb = vector::load(ap + 128);
            const Vector<uint16_t> bn = vector::load(reinterpret_cast<const uint16_t *>(ap + 256));
            const Vector<uint8_t> sh = vector::load(ap + 384);
            const Vector<uint8_t> * __restrict qa = slot.data + static_cast<size_t>(sub) * kTileChunk * kVecsPerTile;
            Vector<uint8_t> * __restrict qb = dst_all + static_cast<size_t>(cb) * plane_vecs + tile_vec_off;
            for (int v = v0; v < v1; v++) {
                qb[v] = combine_u8_native(qa[v], qb[v], ma, mb, bn, sh);
            }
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

// 3x3 sat.ub Conv2d (s1 or s2, optional kPadCodes, optional fused HVX SiLU).
// 1 tile per unit: HVX packs 9*kKin K-tiles -> HMX computes all kKout cb -> optional HVX SiLU!
template <int kKin>
struct Packed3x3Slot : i8::Buffer<9 * kKin> {};
struct TileSignal : schedule::Buffer<uint8_t, 128> {};

template <int kKin, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride, bool kHasPad>
struct Pack3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Conv3x3Uses & a, schedule::Unit unit, schedule::Out<Packed3x3Slot<kKin>> slot) {
        Vector<uint8_t> pad_vec[kHasPad ? kKin : 1];
        if constexpr (kHasPad) {
            for (int cb = 0; cb < kKin; cb++) {
                pad_vec[cb] = cnn::native_padding_vector(a.conv.pad_codes + 32 * cb);
            }
        }
        const size_t src_plane_vecs = a.src_plane_bytes / vector::kVectorBytes;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileB;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        if constexpr (kStride == 1) {
            const int h = (a.cur_cam_h > 0) ? a.cur_cam_h : kInH;
            pack_native_3x3_s1_tile<kKin, kInH, kInRq, kInTCam, kHasPad>(src, src_plane_vecs, pad_vec, unit.index, dst,
                                                                         h);
        } else {
            pack_native_3x3_s2_tile<kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kHasPad>(
                src, src_plane_vecs, pad_vec, unit.index, dst);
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
                return contiguous_transfer(kTotalW, a.conv.out_blocks + static_cast<size_t>(kCbStart) * kBiasB,
                                           static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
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
        hmx_clear_both_int8();
        for (int pair = 0; pair < kKout / 2; pair++) {
            if (unit.index == 0) weights.wait(pair + 1);
            const int cb = 2 * pair;
            hmx_colpair_strided_tiles<kKT>(slot_u8, kTileB, w_base + static_cast<size_t>(cb) * kColBytes,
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

template <int kKin, int kKout, int kCbStart = 0>
struct Hmx3x3PlainUpd : Hmx3x3Stage<kKin, kKout, false, kCbStart> {
    using Base = Hmx3x3Stage<kKin, kKout, false, kCbStart>;
    struct WeightsUpd
        : schedule::ProgressiveWeights<cnn::round_up_tile(Base::kTotalW + static_cast<size_t>(kKout) * kBiasB),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Conv1x1AddUses &) { return kKout / 2 + 1; }
        static schedule::Transfer transfer(const Conv1x1AddUses & a, int idx) {
            if (idx == 0) {
                return contiguous_transfer(Base::kTotalW, a.conv.out_blocks + static_cast<size_t>(kCbStart) * kBiasB,
                                           static_cast<uint32_t>(kKout * kBiasB));
            }
            const int cb = 2 * (idx - 1);
            return contiguous_transfer(static_cast<size_t>(cb) * Base::kColBytes,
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
        hmx_clear_both_int8();
        for (int pair = 0; pair < kKout / 2; pair++) {
            if (unit.index == 0) weights.wait(pair + 1);
            const int cb = 2 * pair;
            hmx_colpair_strided_tiles<Base::kKT>(reinterpret_cast<const uint8_t *>(slot.data), kTileB,
                                                 w_base + static_cast<size_t>(cb) * Base::kColBytes,
                                                 w_base + static_cast<size_t>(cb + 1) * Base::kColBytes,
                                                 b_base + static_cast<size_t>(cb) * kBiasB,
                                                 b_base + static_cast<size_t>(cb + 1) * kBiasB,
                                                 dst + static_cast<size_t>(kCbStart + cb) * a.dst_plane_bytes,
                                                 dst + static_cast<size_t>(kCbStart + cb + 1) * a.dst_plane_bytes, 1);
        }
    }
};

template <int kKin, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride, bool kHasPad>
struct Pack3x3StageUpd {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Conv1x1AddUses & a, schedule::Unit unit, schedule::Out<Packed3x3Slot<kKin>> slot) {
        Vector<uint8_t> pad_vec[kHasPad ? kKin : 1];
        if constexpr (kHasPad) {
            for (int cb = 0; cb < kKin; cb++) {
                pad_vec[cb] = cnn::native_padding_vector(a.conv.pad_codes + 32 * cb);
            }
        }
        const size_t src_plane_vecs = a.src_plane_bytes / vector::kVectorBytes;
        const uint8_t * src = a.read<SrcPort>() + a.src_tile_off * kTileB;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        if constexpr (kStride == 1) {
            const int h = (a.cur_cam_h > 0) ? a.cur_cam_h : kInH;
            pack_native_3x3_s1_tile<kKin, kInH, kInRq, kInTCam, kHasPad>(src, src_plane_vecs, pad_vec, unit.index, dst,
                                                                         h);
        } else {
            pack_native_3x3_s2_tile<kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kHasPad>(
                src, src_plane_vecs, pad_vec, unit.index, dst);
        }
    }
};

template <int kKin, int kKout>
struct Hmx3x3WithSilu : Hmx3x3Stage<kKin, kKout, true> {
    using Base = Hmx3x3Stage<kKin, kKout, true>;
    static void run(const Conv3x3Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kKin>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<TileSignal>) {
        Base::exec(a, unit, reinterpret_cast<const uint8_t *>(slot.data), weights);
    }
};

template <int kKout>
struct TileSiluStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Conv3x3Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<TileSignal>) {
        static_assert(kKout % kParts == 0);
        constexpr int kPerPart = kKout / kParts;
        const int cb0 = part.index * kPerPart;
        const auto * aux = reinterpret_cast<const float *>(a.conv.aux);
        const size_t plane_vecs = a.dst_plane_bytes / vector::kVectorBytes;
        const size_t tile_vec = (a.dst_tile_off + static_cast<size_t>(unit.index)) * kVecsPerTile;
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>());
        for (int cb = cb0; cb < cb0 + kPerPart; cb++) {
            apply_silu_inplace_cb(aux, dst + static_cast<size_t>(cb) * plane_vecs + tile_vec, cb, 0, kVecsPerTile);
        }
    }
};

struct TileUnits {
    static int units(const SatConvArgs & a) { return a.tiles; }
};

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, int kCbStart = 0>
using Conv3x3Pipe = schedule::Pipeline<
    Conv3x3Uses,
    schedule::Chain<
        schedule::Stage<Pack3x3Stage<kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kStride, kHasPad>,
                        schedule::OnWorkers<0>, schedule::Ring<2>>,
        schedule::Stage<Hmx3x3Plain<kKin, kKout, kCbStart>, schedule::OnDriver<0>>>,
    TileUnits>;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, int kCbStart>
using Conv3x3UpdPipe = schedule::Pipeline<
    Conv1x1AddUses,
    schedule::Chain<
        schedule::Stage<Pack3x3StageUpd<kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kStride, kHasPad>,
                        schedule::OnWorkers<0>, schedule::Ring<2>>,
        schedule::Stage<Hmx3x3PlainUpd<kKin, kKout, kCbStart>, schedule::OnDriver<0>>>,
    TileUnits>;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad>
using Conv3x3SiluPipe = schedule::Pipeline<
    Conv3x3Uses,
    schedule::Chain<
        schedule::Stage<Pack3x3Stage<kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam, kStride, kHasPad>,
                        schedule::OnWorkers<0>, schedule::Ring<2>>,
        schedule::Stage<Hmx3x3WithSilu<kKin, kKout>, schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<TileSiluStage<kKout>, schedule::OnWorkers<1>, schedule::Split<4>>>,
    TileUnits>;

// Signed uint8 add (CSPRepLayer x1 + x2 -> out, using conv2 kAux + 1024 floats: [m1, m2, b_add]).
struct SignedAddArgs {
    const float * add_aux;  // [m1[256], m2[256], b_add[256]]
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

        const Vector<float> m1 = vector::load_unaligned(a.add_aux + 0 * 256 + 32 * cb);
        const Vector<float> m2 = vector::load_unaligned(a.add_aux + 1 * 256 + 32 * cb);
        const Vector<float> ba = vector::load_unaligned(a.add_aux + 2 * 256 + 32 * cb) + 0.5f;
        const Vector<float> zero = Vector<float>::zero();
        const Vector<float> one = Vector<float>::splat(1.0f);
        const Vector<uint8_t> * s1 = vector::vectors(a.read<AddIn1Port>()) + static_cast<size_t>(cb) * plane_vecs;
        const Vector<uint8_t> * s2 = vector::vectors(a.read<AddIn2Port>()) + static_cast<size_t>(cb) * plane_vecs;
        Vector<uint8_t> * dst = vector::vectors(a.write<AddOutPort>()) + static_cast<size_t>(cb) * plane_vecs;
        for (int v = v0; v < v1; v++) {
            Vector<float> f1[4], f2[4];
            w8a8::unpack_quad_to_4_f32(s1[v], one, zero, f1);
            w8a8::unpack_quad_to_4_f32(s2[v], one, zero, f2);
            dst[v] = w8a8::quant_4_prescaled_to_quad(f1[0] * m1 + f2[0] * m2 + ba, f1[1] * m1 + f2[1] * m2 + ba,
                                                     f1[2] * m1 + f2[2] * m2 + ba, f1[3] * m1 + f2[3] * m2 + ba);
        }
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
using UpsampleUpdUses = schedule::Placed<UpsampleArgs, Reads<SrcPort>, Updates<DstPort>>;

template <class Uses>
struct UpsampleStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Uses & a, schedule::Unit unit) {
        const int cb = unit.index / a.batch;
        const int cam = unit.index - cb * a.batch;
        const int out_rq = 2 * a.in_rq;
        const Vector<uint8_t> * s_cam =
            vector::vectors(a.template read<SrcPort>()) + static_cast<size_t>(cb) * a.in_plane_vecs +
            static_cast<size_t>(cam) * a.in_cam_vecs;
        Vector<uint8_t> * d_cam = vector::vectors(a.template write<DstPort>()) + static_cast<size_t>(cb) * a.out_plane_vecs +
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
    UpsampleUses, schedule::Chain<schedule::Stage<UpsampleStage<UpsampleUses>, schedule::OnWorkers<0>>>, UpsampleUnits>;
using UpsampleUpdPipe = schedule::Pipeline<
    UpsampleUpdUses, schedule::Chain<schedule::Stage<UpsampleStage<UpsampleUpdUses>, schedule::OnWorkers<0>>>,
    UpsampleUnits>;

// INT8 -> FP16 decoder.input_proj.{0,1,2} (256->256 1x1) writing straight to DDR memory_fp16!
struct MemProjArgs {
    MemProjRef proj{};
    _Float16 * mem_base;  // memory_fp16 for first image in chunk
    size_t token_offset;  // 0, 6400, or 8000
    int cam_tiles;        // 100, 25, or 7
    int cam_pixels;       // 6400, 1600, or 400
    int batch;
    size_t src_plane_bytes;
};
using MemProjUses = schedule::Placed<MemProjArgs, Reads<SrcPort>>;
struct MemProjSumsSlot : i8::SumBuffer<8> {};

struct MemProjHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct DeepWeights
        : schedule::ProgressiveWeights<8 * i8::column_block_bytes<256>(), runtime::DmaBypass::kBoth> {
        static int transfers(const MemProjUses &) { return 8; }
        static schedule::Transfer transfer(const MemProjUses & a, int block) {
            return i8::deep_transfer<256>(a.proj.stream, block);
        }
    };

    static void run(const MemProjUses & a, schedule::Unit unit, schedule::Resident<DeepWeights> weights,
                    schedule::Out<MemProjSumsSlot> sums) {
        const uint8_t * act0 = a.read<SrcPort>() + static_cast<size_t>(unit.index) * kTileB;
        for (int b = 0; b < 8; b++) {
            if (unit.index == 0) weights.wait(b);
            const uint8_t * w = weights.data + static_cast<size_t>(b / 2) * 2 * i8::column_block_bytes<256>() +
                                static_cast<size_t>(b % 2) * kWBytes;
            tile::clear_integer_accumulator();
            for (int k = 0; k < 8; k++) {
                tile::multiply_uint8_int8_deep_weights(act0 + static_cast<size_t>(k) * a.src_plane_bytes,
                                                       w + static_cast<size_t>(k) * 2 * kWBytes, kTileB - 1);
            }
            i8::store_int32_as_uint8_slices(sums.data + static_cast<size_t>(b) * i8::kSumVectors,
                                            w + 8 * 2 * kWBytes);
        }
    }
};

struct MemProjWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const MemProjUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<MemProjSumsSlot> sums) {
        const int cam = unit.index / a.cam_tiles;
        const int lt = unit.index - cam * a.cam_tiles;
        const int p_tile = 64 * lt;
        _Float16 * cam_mem = a.mem_base + static_cast<size_t>(cam) * rtd::kMemoryTokens * rtd::kHidden +
                             a.token_offset * rtd::kHidden;
        const float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        for (int q = 0; q < 4; q++) {
            const int quad = part.index * 4 + q;
            const int p0 = p_tile + 4 * quad;
            if (p0 >= a.cam_pixels) break;
            for (int h = 0; h < 4; h++) {
                const int b0 = 2 * h;
                const int b1 = 2 * h + 1;
                Vector<float> v0[4], v1[4];
                i8::quad_values(sums.data + static_cast<size_t>(b0) * i8::kSumVectors, quad, ones,
                                vector::load_unaligned(a.proj.scales + 32 * b0),
                                vector::load_unaligned(a.proj.bias + 32 * b0), v0);
                i8::quad_values(sums.data + static_cast<size_t>(b1) * i8::kSumVectors, quad, ones,
                                vector::load_unaligned(a.proj.scales + 32 * b1),
                                vector::load_unaligned(a.proj.bias + 32 * b1), v1);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    if (p0 + r >= a.cam_pixels) break;
                    vector::vectors(cam_mem + static_cast<size_t>(p0 + r) * rtd::kHidden)[h] =
                        vector::to_float16(v0[r], v1[r]);
                }
            }
        }
    }
};

struct MemProjUnits {
    static int units(const MemProjArgs & a) { return a.batch * a.cam_tiles; }
};
using MemProjPipe = schedule::Pipeline<
    MemProjUses,
    schedule::Chain<schedule::Stage<MemProjHmx, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<MemProjWrite, schedule::OnWorkers<0>, schedule::Split<4>>>,
    MemProjUnits>;

// Parallel DDR <-> VTCM plane copy (exact 128B vectors across 4 HVX workers).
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
    template <int kParts>
    static void run(const Uses & a, schedule::Part<kParts> part) {
        const size_t total_vecs = a.num_bytes / vector::kVectorBytes;
        const size_t chunk = (total_vecs + kWorkers - 1) / kWorkers;
        const size_t v0 = static_cast<size_t>(part.index) * chunk;
        const size_t v1 = (v0 + chunk < total_vecs) ? (v0 + chunk) : total_vecs;
        const Vector<uint8_t> * s = vector::vectors(a.src_ddr);
        Vector<uint8_t> * d = vector::vectors(a.template write<DstPort>() + a.vtcm_byte_off);
        for (size_t v = v0; v < v1; v++) d[v] = s[v];
    }
};
struct StoreToDdrStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const StoreToDdrUses & a, schedule::Part<kParts> part) {
        const size_t total_vecs = a.num_bytes / vector::kVectorBytes;
        const size_t chunk = (total_vecs + kWorkers - 1) / kWorkers;
        const size_t v0 = static_cast<size_t>(part.index) * chunk;
        const size_t v1 = (v0 + chunk < total_vecs) ? (v0 + chunk) : total_vecs;
        const Vector<uint8_t> * s = vector::vectors(a.read<SrcPort>() + a.vtcm_byte_off);
        Vector<uint8_t> * d = vector::vectors(a.dst_ddr);
        for (size_t v = v0; v < v1; v++) d[v] = s[v];
    }
};
struct OneUnit {
    static int units(const CopyArgs &) { return 1; }
};
using LoadFromDdrPipe = schedule::Pipeline<
    LoadFromDdrUses,
    schedule::Chain<schedule::Stage<LoadFromDdrStage<LoadFromDdrUses>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneUnit>;
using LoadFromDdrUpdPipe = schedule::Pipeline<
    LoadFromDdrUpdUses,
    schedule::Chain<schedule::Stage<LoadFromDdrStage<LoadFromDdrUpdUses>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneUnit>;
using StoreToDdrPipe = schedule::Pipeline<
    StoreToDdrUses, schedule::Chain<schedule::Stage<StoreToDdrStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneUnit>;

// Interleaved per-image plane load/store (when batch == 2, image 0 and image 1 sit at cam_plane_bytes inside each cb).
struct BatchPlaneCopyArgs {
    const uint8_t * ddr_base;
    uint8_t * ddr_out;
    int blocks;
    int batch;
    size_t cam_tiles_bytes;   // e.g. 25 * 2048 for 40x40
    size_t img_stride_bytes;  // e.g. 32 * 25 * 2048 for C3
    size_t vtcm_cb_off_bytes; // e.g. 8 * 25*kB * 2048 when loading into Cat40[8..15]
};
using LoadBatchPlanesUses = schedule::Placed<BatchPlaneCopyArgs, Writes<DstPort>>;
using LoadBatchPlanesUpdUses = schedule::Placed<BatchPlaneCopyArgs, Updates<DstPort>>;
using StoreBatchPlanesUses = schedule::Placed<BatchPlaneCopyArgs, Reads<SrcPort>>;

template <class Uses>
struct LoadBatchPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part) {
        const int cb = unit.index / a.batch;
        const int ib = unit.index - cb * a.batch;
        const size_t vecs = a.cam_tiles_bytes / vector::kVectorBytes;
        const size_t chunk = (vecs + kWorkers - 1) / kWorkers;
        const size_t v0 = static_cast<size_t>(part.index) * chunk;
        const size_t v1 = (v0 + chunk < vecs) ? (v0 + chunk) : vecs;
        const Vector<uint8_t> * s = vector::vectors(a.ddr_base + static_cast<size_t>(ib) * a.img_stride_bytes +
                                                    static_cast<size_t>(cb) * a.cam_tiles_bytes);
        Vector<uint8_t> * d =
            vector::vectors(a.template write<DstPort>() + a.vtcm_cb_off_bytes +
                            static_cast<size_t>(cb) * static_cast<size_t>(a.batch) * a.cam_tiles_bytes +
                            static_cast<size_t>(ib) * a.cam_tiles_bytes);
        for (size_t v = v0; v < v1; v++) d[v] = s[v];
    }
};
struct StoreBatchPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const StoreBatchPlanesUses & a, schedule::Unit unit, schedule::Part<kParts> part) {
        const int cb = unit.index / a.batch;
        const int ib = unit.index - cb * a.batch;
        const size_t vecs = a.cam_tiles_bytes / vector::kVectorBytes;
        const size_t chunk = (vecs + kWorkers - 1) / kWorkers;
        const size_t v0 = static_cast<size_t>(part.index) * chunk;
        const size_t v1 = (v0 + chunk < vecs) ? (v0 + chunk) : vecs;
        const Vector<uint8_t> * s =
            vector::vectors(a.read<SrcPort>() + a.vtcm_cb_off_bytes +
                            static_cast<size_t>(cb) * static_cast<size_t>(a.batch) * a.cam_tiles_bytes +
                            static_cast<size_t>(ib) * a.cam_tiles_bytes);
        Vector<uint8_t> * d = vector::vectors(a.ddr_out + static_cast<size_t>(ib) * a.img_stride_bytes +
                                              static_cast<size_t>(cb) * a.cam_tiles_bytes);
        for (size_t v = v0; v < v1; v++) d[v] = s[v];
    }
};
struct BatchPlaneUnits {
    static int units(const BatchPlaneCopyArgs & a) { return a.blocks * a.batch; }
};
using LoadBatchPlanesPipe = schedule::Pipeline<
    LoadBatchPlanesUses,
    schedule::Chain<schedule::Stage<LoadBatchPlanesStage<LoadBatchPlanesUses>, schedule::OnWorkers<0>,
                                    schedule::Split<4>>>,
    BatchPlaneUnits>;
using LoadBatchPlanesUpdPipe = schedule::Pipeline<
    LoadBatchPlanesUpdUses,
    schedule::Chain<schedule::Stage<LoadBatchPlanesStage<LoadBatchPlanesUpdUses>, schedule::OnWorkers<0>,
                                    schedule::Split<4>>>,
    BatchPlaneUnits>;
using StoreBatchPlanesPipe = schedule::Pipeline<
    StoreBatchPlanesUses,
    schedule::Chain<schedule::Stage<StoreBatchPlanesStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    BatchPlaneUnits>;

// ===========================================================================
// GRAPH 1: Phase1Graph (Per-Image Stem + MaxPool + Fused L1/L2.0 + L2.1..3 + P3_in + L3.0)
// ===========================================================================
struct Phase1Values {
    const uint8_t * image;
    uint8_t * p3_ddr;
    uint8_t * c3_ddr;
    ConvRef convs[rtd::kSatConvs];
};

// Phase1 VTCM Tensors (Graph automatically reuses lifetimes!)
struct P1Pool : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 2 * kT2 * kTileB; }  // 1.56 MiB
};
struct P1StemA : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return 48 * 5 * kTileB; }  // 480 KiB (48 rows x 5 tiles x 1cb)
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
    static constexpr size_t bytes() { return 8 * 100 * kTileB; }  // 1.56 MiB (40 rows x 40q / 16 = 100t)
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

// --- Stem Strip Pipelines (8 strips of 40 conv1_3 rows -> 20 Pool rows) ---
struct StemStripArgs {
    const uint8_t * image;
    ConvRef c0, c1, c2;
    int s;
    int y1_lo, h1;
    int y2_lo, h2;
    int y3_lo, h3;
};

struct Stem0Slot : i8::Buffer<5> {};  // 1 row = 5 tiles = 10 KiB
using Stem0Uses = schedule::Placed<StemStripArgs, Writes<DstPort>>;

struct Stem0Pack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const Stem0Uses & a, schedule::Unit unit, schedule::Out<Stem0Slot> slot) {
        const int oy = a.y1_lo + unit.index;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Mask m36 = Mask::first_bytes(36);
        const Mask m72 = Mask::first_bytes(72);
        const Mask m108 = Mask::first_bytes(108);
        for (int qg = 0; qg < 20; qg++) {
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
    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(cnn::packed_weight_column_bytes<1>() + kBiasB),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Stem0Uses &) { return 2; }
        static schedule::Transfer transfer(const Stem0Uses & a, int idx) {
            if (idx == 0) return contiguous_transfer(cnn::packed_weight_column_bytes<1>(), a.c0.out_blocks, kBiasB);
            return contiguous_transfer(0, a.c0.weights, static_cast<uint32_t>(cnn::packed_weight_column_bytes<1>()));
        }
    };
    static void run(const Stem0Uses & a, schedule::Unit unit, schedule::In<Stem0Slot> slot,
                    schedule::Resident<Weights> weights) {
        if (unit.index == 0) {
            weights.wait(0);
            weights.wait(1);
        }
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * 5 * kTileB;
        hmx_single_col_strided<1>(reinterpret_cast<const uint8_t *>(slot.data), kTileB, weights.data,
                                  weights.data + cnn::packed_weight_column_bytes<1>(), dst, 5);
    }
};

struct Stem0Units {
    static int units(const StemStripArgs & a) { return a.h1; }
};
using Stem0Pipe = schedule::Pipeline<
    Stem0Uses,
    schedule::Chain<schedule::Stage<Stem0Pack, schedule::OnWorkers<0>, schedule::Ring<2>>,
                    schedule::Stage<Stem0Hmx, schedule::OnDriver<0>>>,
    Stem0Units>;

// Stem1 (32->32, 3x3 s1) & Stem2 (32->64, 3x3 s1) — 1 row (5 tiles) per unit? 1 tile per unit keeps slot at 18 KiB!
using StemMidUses = schedule::Placed<StemStripArgs, Reads<SrcPort>, Writes<DstPort>>;

template <int kStageIdx>  // 1 for conv1_2, 2 for conv1_3
struct StemMidPack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const StemMidUses & a, schedule::Unit unit, schedule::Out<Packed3x3Slot<1>> slot) {
        const int ry = unit.index / 5;
        const int tx = unit.index - 5 * ry;
        const int y_in_lo = (kStageIdx == 1) ? a.y1_lo : a.y2_lo;
        const int y_out_lo = (kStageIdx == 1) ? a.y2_lo : a.y3_lo;
        const int global_oy = y_out_lo + ry;
        const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>());
        Vector<uint8_t> * dst = slot.data;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Vector<uint8_t> pat = {Q6_V_vsplat_R(0x03020100)};
        const Mask m0 = cnn::byte0_mask();
        for (int dy = 0; dy < 3; dy++) {
            const int global_iy = global_oy + dy - 1;
            Vector<uint8_t> * ol = dst + static_cast<size_t>(3 * dy + 0) * kVecsPerTile;
            Vector<uint8_t> * oc = dst + static_cast<size_t>(3 * dy + 1) * kVecsPerTile;
            Vector<uint8_t> * or_ = dst + static_cast<size_t>(3 * dy + 2) * kVecsPerTile;
            if (global_iy < 0 || global_iy >= kH1) {
                for (int i = 0; i < 16; i++) {
                    ol[i] = zero;
                    oc[i] = zero;
                    or_[i] = zero;
                }
            } else {
                const int local_iy = global_iy - y_in_lo;
                shift_row_run_exact<kRq1>(src + static_cast<size_t>(local_iy) * kRq1, 16 * tx, 16, zero, pat, zero, m0,
                                          ol, oc, or_);
            }
        }
    }
};

struct Stem1Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<9>();
    struct Weights : schedule::ProgressiveWeights<cnn::round_up_tile(kColB + kBiasB), runtime::DmaBypass::kBoth> {
        static int transfers(const StemMidUses &) { return 2; }
        static schedule::Transfer transfer(const StemMidUses & a, int idx) {
            if (idx == 0) return contiguous_transfer(kColB, a.c1.out_blocks, kBiasB);
            return contiguous_transfer(0, a.c1.weights, static_cast<uint32_t>(kColB));
        }
    };
    static void run(const StemMidUses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<1>> slot,
                    schedule::Resident<Weights> weights) {
        if (unit.index == 0) {
            weights.wait(0);
            weights.wait(1);
        }
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * kTileB;
        hmx_single_col_strided<9>(reinterpret_cast<const uint8_t *>(slot.data), kTileB, weights.data,
                                  weights.data + kColB, dst, 1);
    }
};

struct Stem2Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<9>();
    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(2 * kColB + 2 * kBiasB), runtime::DmaBypass::kBoth> {
        static int transfers(const StemMidUses &) { return 2; }
        static schedule::Transfer transfer(const StemMidUses & a, int idx) {
            if (idx == 0) return contiguous_transfer(2 * kColB, a.c2.out_blocks, 2 * kBiasB);
            return contiguous_transfer(0, a.c2.weights, static_cast<uint32_t>(2 * kColB));
        }
    };
    static void run(const StemMidUses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<1>> slot,
                    schedule::Resident<Weights> weights) {
        if (unit.index == 0) {
            weights.wait(0);
            weights.wait(1);
        }
        constexpr size_t kStripPlaneB = 48 * 5 * kTileB;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * kTileB;
        hmx_clear_both_int8();
        hmx_colpair_strided_tiles<9>(reinterpret_cast<const uint8_t *>(slot.data), kTileB, weights.data,
                                     weights.data + kColB, weights.data + 2 * kColB, weights.data + 2 * kColB + kBiasB,
                                     dst, dst + kStripPlaneB, 1);
    }
};

struct Stem1Units {
    static int units(const StemStripArgs & a) { return 5 * a.h2; }
};
struct Stem2Units {
    static int units(const StemStripArgs & a) { return 5 * a.h3; }
};
using Stem1Pipe = schedule::Pipeline<
    StemMidUses,
    schedule::Chain<schedule::Stage<StemMidPack<1>, schedule::OnWorkers<0>, schedule::Ring<2>>,
                    schedule::Stage<Stem1Hmx, schedule::OnDriver<0>>>,
    Stem1Units>;
using Stem2Pipe = schedule::Pipeline<
    StemMidUses,
    schedule::Chain<schedule::Stage<StemMidPack<2>, schedule::OnWorkers<0>, schedule::Ring<2>>,
                    schedule::Stage<Stem2Hmx, schedule::OnDriver<0>>>,
    Stem2Units>;

// MaxPool2d(3, stride=2, pad=1) from StemC (320x320, 2cb) -> Pool (160x160, 2cb)
using StemPoolUses = schedule::Placed<StemStripArgs, Reads<SrcPort>, Updates<DstPort>>;

struct StemPoolStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const StemPoolUses & a, schedule::Unit unit, schedule::Part<kParts> part) {
        const int cb = unit.index;  // 0..1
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

// --- L2.0.branch2b Strip 3x3 s2 (reads MidStrip [h_strip rows at global p_lo], writes Mid2B [20*s .. 20*s+19]) ---
struct L20StripArgs {
    ConvRef conv{};
    int s;
    int p_lo;
    int y2_0;
};
using L20StripUses = schedule::Placed<L20StripArgs, Reads<SrcPort>, Updates<DstPort>>;

struct L20StripPack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const L20StripUses & a, schedule::Unit unit, schedule::Out<Packed3x3Slot<4>> slot) {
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
        for (int cb = 0; cb < 4; cb++) {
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
    }
};

struct L20StripHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<36>();
    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(4 * kColB + 4 * kBiasB), runtime::DmaBypass::kBoth> {
        static int transfers(const L20StripUses &) { return 3; }
        static schedule::Transfer transfer(const L20StripUses & a, int idx) {
            if (idx == 0) return contiguous_transfer(4 * kColB, a.conv.out_blocks, 4 * kBiasB);
            const int cb = 2 * (idx - 1);
            return contiguous_transfer(static_cast<size_t>(cb) * kColB,
                                       a.conv.weights + static_cast<size_t>(cb) * kColB,
                                       static_cast<uint32_t>(2 * kColB));
        }
    };
    static void run(const L20StripUses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<4>> slot,
                    schedule::Resident<Weights> weights) {
        if (unit.index == 0) weights.wait(0);
        constexpr size_t kDstPlaneB = static_cast<size_t>(kT3) * kTileB;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(20 * a.s + unit.index) * kTileB;
        hmx_clear_both_int8();
        for (int pair = 0; pair < 2; pair++) {
            if (unit.index == 0) weights.wait(pair + 1);
            const int cb = 2 * pair;
            hmx_colpair_strided_tiles<36>(reinterpret_cast<const uint8_t *>(slot.data), kTileB,
                                          weights.data + static_cast<size_t>(cb) * kColB,
                                          weights.data + static_cast<size_t>(cb + 1) * kColB,
                                          weights.data + 4 * kColB + static_cast<size_t>(cb) * kBiasB,
                                          weights.data + 4 * kColB + static_cast<size_t>(cb + 1) * kBiasB,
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
    schedule::Chain<schedule::Stage<L20StripPack, schedule::OnWorkers<0>, schedule::Ring<2>>,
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
        return {a.image, a.convs[0], a.convs[1], a.convs[2], s, y1_lo, y1_hi - y1_lo, y2_lo, y2_hi - y2_lo, y3_lo,
                y3_hi - y3_lo};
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
    static SatConvArgs of(const L1StripValues & v) {
        return {v.p1->convs[kConvIdx],
                v.t_strip,
                (kFromPool ? static_cast<size_t>(kT2) : size_t{100}) * kTileB,
                size_t{100} * kTileB,
                kFromPool ? v.pool_tile_off : size_t{0},
                0,
                kIs3x3 ? v.h_strip : 0};
    }
};

struct L1AvgPoolOf {
    static AvgPoolArgs of(const L1StripValues & v) {
        return {8, 1, v.y1_0 - v.p_lo, v.y2_0, 16, kRq2, kRq3, 100 * kVecsPerTile, 100 * kVecsPerTile,
                static_cast<size_t>(kT3) * kVecsPerTile, static_cast<size_t>(kT3) * kVecsPerTile};
    }
};
struct L20StripOf {
    static L20StripArgs of(const L1StripValues & v) { return {v.p1->convs[14], v.s, v.p_lo, v.y2_0}; }
};

template <int kConvIdx, int kSrcTiles, int kDstTiles>
struct P1ConvOf {
    static SatConvArgs of(const Phase1Values & a) {
        return {a.convs[kConvIdx], kDstTiles, static_cast<size_t>(kSrcTiles) * kTileB,
                static_cast<size_t>(kDstTiles) * kTileB, 0, 0, 0};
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
    // 1. 3-Conv Stem + MaxPool -> P1Pool (8 strips, zero DDR spill!)
    schedule::Serial<DeclareTensors<Phase1Values, P1Pool>>,
    schedule::Repeat<
        StemStripCount,
        schedule::With<StemStripScope,
                       schedule::Bound<Stem0Pipe, schedule::Value<StemStripArgs>, P1StemA>,
                       schedule::Bound<Stem1Pipe, schedule::Value<StemStripArgs>, P1StemA, P1StemB>,
                       schedule::Bound<Stem2Pipe, schedule::Value<StemStripArgs>, P1StemB, P1StemC>,
                       schedule::Bound<StemPoolPipe, schedule::Value<StemStripArgs>, P1StemC, P1Pool>>>,
    // 2. Fused L1 (3 blocks) + L2.0 (branch2a + AvgPool2 + branch2b) in 5 strips -> P1Sub1 & P1Mid2B!
    schedule::Serial<DeclareTensors<Phase1Values, P1Sub1, P1Mid2B>>,
    schedule::Repeat<
        L1StripCount,
        schedule::With<
            L1StripScope,
            // L1.0
            schedule::Bound<Conv1x1Pipe<2, 8>, L1ConvOf<6, true>, P1Pool, P1C1Strip>,
            schedule::Bound<Conv1x1Pipe<2, 2>, L1ConvOf<3, true>, P1Pool, P1MidStrip>,
            schedule::Bound<Conv3x3Pipe<2, 2, 40, kRq2, 100, 40, kRq2, 100, 1, false>, L1ConvOf<4, false, true>,
                            P1MidStrip, P1MidStripB>,
            schedule::Bound<Conv1x1AddPipe<2, 8, 25>, L1ConvOf<5, false>, P1MidStripB, P1C1Strip>,
            // L1.1
            schedule::Bound<Conv1x1Pipe<8, 2>, L1ConvOf<7, false>, P1C1Strip, P1MidStrip>,
            schedule::Bound<Conv3x3Pipe<2, 2, 40, kRq2, 100, 40, kRq2, 100, 1, false>, L1ConvOf<8, false, true>,
                            P1MidStrip, P1MidStripB>,
            schedule::Bound<Conv1x1AddPipe<2, 8, 25>, L1ConvOf<9, false>, P1MidStripB, P1C1Strip>,
            // L1.2
            schedule::Bound<Conv1x1Pipe<8, 2>, L1ConvOf<10, false>, P1C1Strip, P1MidStrip>,
            schedule::Bound<Conv3x3Pipe<2, 2, 40, kRq2, 100, 40, kRq2, 100, 1, false>, L1ConvOf<11, false, true>,
                            P1MidStrip, P1MidStripB>,
            schedule::Bound<Conv1x1AddPipe<2, 8, 25>, L1ConvOf<12, false>, P1MidStripB, P1C1Strip>,
            // L2.0 prefix: AvgPool2 -> P1Sub1, branch2a -> P1MidStrip, branch2b s2 -> P1Mid2B
            schedule::Bound<AvgPoolUpdPipe, L1AvgPoolOf, P1C1Strip, P1Sub1>,
            schedule::Bound<Conv1x1Pipe<8, 4>, L1ConvOf<13, false>, P1C1Strip, P1MidStrip>,
            schedule::Bound<L20StripPipe, L20StripOf, P1MidStrip, P1Mid2B>>>,
    // 3. L2.0 finish -> P1C2Buf, then L2.1..L2.3 -> S3
    schedule::Bound<Conv1x1Pipe<8, 16>, P1ConvOf<16, kT3, kT3>, P1Sub1, P1C2Buf>,
    schedule::Bound<Conv1x1AddPipe<4, 16, 25>, P1ConvOf<15, kT3, kT3>, P1Mid2B, P1C2Buf>,
    L2ResBlockSeq<17>,
    L2ResBlockSeq<20>,
    L2ResBlockSeq<23>,
    // 4. encoder.input_proj.0 -> p3_ddr
    schedule::Bound<Conv1x1Pipe<16, 8>, P1ConvOf<55, kT3, kT3>, P1C2Buf, P1P3Tmp>,
    schedule::Bound<StoreToDdrPipe, P1P3StoreOf, P1P3Tmp>,
    // 5. L3.0 -> c3_ddr (run branch2a/2b BEFORE AvgPool so Mid8_80 and Sub2 never overlap!)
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
    w8a8::LinearRef aifi_lin[rtd::kAifiLinears];
    const float * aifi_norm1;  // [256 gamma, 256 beta]
    const float * aifi_norm2;  // [256 gamma, 256 beta]
    const float * aifi_pos;    // [400, 256] FP32
    const float * p5_out_q;    // [256 inv_s, 256 zp]
};

// AIFI Unpack (P5In[ib] native uint8 -> FP16 AifiX [400, 256]) & Pack (FP16 AifiX -> P5Enc[ib] native uint8)
struct AifiConvertArgs {
    const float * params;  // dequant: [s, off], quant: [inv_s, zp]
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
            return {a.c3_ddr, nullptr, 32, kB, kT4 * kTileB, kC3ImgBytes, 0};
        }
    };
    struct StoreP4TmpOf {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {nullptr, a.l4_ddr, 8, kB, kT4 * kTileB, kL4ImgBytes, 0};
        }
    };
    struct LoadP4ToCat40Of {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {a.l4_ddr, nullptr, 8, kB, kT4 * kTileB, kL4ImgBytes, 8 * kT4B * kTileB};
        }
    };
    struct StoreL5Of {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {nullptr, a.l5_ddr, 8, kB, kT5 * kTileB, kL5ImgBytes, 0};
        }
    };
    struct StoreL4Of {
        static BatchPlaneCopyArgs of(const Phase2Values & a) {
            return {nullptr, a.l4_ddr, 8, kB, kT4 * kTileB, kL4ImgBytes, 0};
        }
    };

    template <int kConvIdx, int kSrcT, int kDstT, size_t kDstTileOff = 0>
    struct ConvOf {
        static SatConvArgs of(const Phase2Values & a) {
            return {a.convs[kConvIdx], kDstT, static_cast<size_t>(kSrcT) * kTileB,
                    static_cast<size_t>(kDstT) * kTileB, 0, kDstTileOff, 0};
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
            return {reinterpret_cast<const float *>(a.convs[64].aux) + 1024, kT4B, static_cast<size_t>(kT4B) * kTileB};
        }
    };

    // Per-image AIFI Scope inside Phase2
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

    struct AifiQOf {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiX>, Writes<AifiQ>> & a) {
            return {.lin = a.p2->aifi_lin[0],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiX>(),
                    .src_b = a.p2->aifi_pos,
                    .dst = a.template write<AifiQ>()};
        }
    };
    struct AifiKOf {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiX>, Writes<AifiK>> & a) {
            return {.lin = a.p2->aifi_lin[1],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiX>(),
                    .src_b = a.p2->aifi_pos,
                    .dst = a.template write<AifiK>()};
        }
    };
    struct AifiVOf {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiX>, Writes<AifiV>> & a) {
            return {.lin = a.p2->aifi_lin[2],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiX>(),
                    .dst = a.template write<AifiV>()};
        }
    };
    struct AifiPackKvOf {
        static w8a8::SelfAttnArgs plan(const AifiItem &) { return {nullptr, nullptr, nullptr, nullptr, rtd::kAifiTokens, kAifiBlocks}; }
        static w8a8::SelfAttnArgs of(const schedule::Placed<AifiItem, Reads<AifiK>, Reads<AifiV>> & a) {
            return {nullptr, a.template read<AifiK>(), a.template read<AifiV>(), nullptr, rtd::kAifiTokens,
                    kAifiBlocks};
        }
    };
    struct AifiAttnOf {
        static w8a8::SelfAttnArgs plan(const AifiItem &) { return {nullptr, nullptr, nullptr, nullptr, rtd::kAifiTokens, kAifiBlocks}; }
        static w8a8::SelfAttnArgs of(const schedule::Placed<AifiItem, Reads<AifiQ>, Writes<AifiAttnOut>> & a) {
            return {a.template read<AifiQ>(), nullptr, nullptr, a.template write<AifiAttnOut>(), rtd::kAifiTokens,
                    kAifiBlocks};
        }
    };
    struct AifiOutOf {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<AifiItem, Reads<AifiAttnOut>, Reads<AifiX>, Writes<AifiY1>> & a) {
            return {.lin = a.p2->aifi_lin[3],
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
            return {.lin = a.p2->aifi_lin[4],
                    .rows = rtd::kAifiTokens,
                    .src_a = a.template read<AifiY1>(),
                    .dst = a.template write<AifiH>()};
        }
    };
    struct AifiFc2Of {
        static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
        static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiH>, Reads<AifiY1>, Writes<AifiY2>> & a) {
            return {.lin = a.p2->aifi_lin[5],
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
        // 1. Load C3 from DDR -> L3.1..L3.5 -> S4
        schedule::Bound<LoadBatchPlanesPipe, LoadC3Of, C3Buf>,
        L3BlockSeq<30>,
        L3BlockSeq<33>,
        L3BlockSeq<36>,
        L3BlockSeq<39>,
        L3BlockSeq<42>,
        // 2. encoder.input_proj.1 -> stash P4_in into l4_ddr temporarily so L4+AIFI have 2.4 MiB extra VTCM!
        schedule::Bound<Conv1x1Pipe<32, 8>, ConvOf<56, kT4B, kT4B>, C3Buf, P4Tmp>,
        schedule::Bound<StoreBatchPlanesPipe, StoreP4TmpOf, P4Tmp>,
        // 3. Finish all consumers of C3Buf (AvgPool, L4.0.2a) BEFORE L4.0.2b (2.83 MiB weights+ring)!
        schedule::Bound<AvgPoolPipe, AvgL4Of, C3Buf, Sub3>,
        schedule::Bound<Conv1x1Pipe<32, 16>, ConvOf<45, kT4B, kT4B>, C3Buf, Mid16_40>,
        // C3Buf (3.125 MiB) is now DEAD before L4.0.2b runs! Split L4.0.2b into 2x8 cb (1.125 MiB weights each).
        schedule::Bound<Conv3x3Pipe<16, 8, kH4, kRq4, kT4, kH5, kRq5, kT5, 2, false, 0>, ConvOf<46, kT4B, kT5B>,
                        Mid16_40, Mid16_20A>,
        schedule::Bound<Conv3x3UpdPipe<16, 8, kH4, kRq4, kT4, kH5, kRq5, kT5, 2, false, 8>, ConvOf<46, kT4B, kT5B>,
                        Mid16_40, Mid16_20A>,
        // 4. L4.0 finish + L4.1..L4.2 -> S5
        schedule::Bound<Conv1x1Pipe<32, 64>, ConvOf<48, kT5B, kT5B>, Sub3, C4Buf>,
        schedule::Bound<Conv1x1AddPipe<16, 64, 14>, ConvOf<47, kT5B, kT5B>, Mid16_20A, C4Buf>,
        L4BlockSeq<49>,
        L4BlockSeq<52>,
        // 5. encoder.input_proj.2 -> P5In
        schedule::Bound<Conv1x1Pipe<64, 8>, ConvOf<57, kT5B, kT5B>, C4Buf, P5In>,
        // 6. AIFI Transformer on P5In -> P5Enc (per image ib in 0..kB-1)
        schedule::Serial<DeclareTensors<Phase2Values, P5Enc>>,
        schedule::Repeat<
            AifiLoopCount,
            schedule::With<
                AifiScope,
                schedule::Bound<AifiUnpackPipe, AifiUnpackOf, P5In, AifiX>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16AddFp32, w8a8::OutMode::kFp16>, AifiQOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16AddFp32, w8a8::OutMode::kFp16>, AifiKOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, AifiVOf>,
                schedule::Bound<w8a8::PackKvPipe<kAifiBlocks>, AifiPackKvOf, AifiKTiles, AifiVTiles>,
                schedule::Bound<w8a8::SelfAttnCorePipe<kAifiBlocks>, AifiAttnOf, AifiKTiles, AifiVTiles>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, AifiOutOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 1024, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Gelu>, AifiFc1Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<1024, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, AifiFc2Of>,
                schedule::Bound<AifiPackPipe, AifiPackOf, AifiY2, P5Enc>>>,
        // 6. CCFF: lateral_convs.0 (58) -> L5 -> Upsample -> Cat40[0..7] -> fpn_blocks.0 (60..64) -> lateral_convs.1 (59) -> L4
        schedule::Bound<Conv1x1SiluPipe<8, 8>, ConvOf<58, kT5B, kT5B>, P5Enc, L5Buf>,
        schedule::Bound<StoreBatchPlanesPipe, StoreL5Of, L5Buf>,
        schedule::Bound<UpsamplePipe, UpL5Of, L5Buf, Cat40>,
        schedule::Bound<LoadBatchPlanesUpdPipe, LoadP4ToCat40Of, Cat40>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<64, kT4B, kT4B>, Cat40, X2_40>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<60, kT4B, kT4B>, Cat40, X1_40A>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<61, kT4B, kT4B>,
                        X1_40A, X1_40B>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<62, kT4B, kT4B>,
                        X1_40B, X1_40A>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<63, kT4B, kT4B>,
                        X1_40A, X1_40B>,
        schedule::Bound<SignedAddPipe, Fpn0AddOf, X1_40B, X2_40, F4Buf>,
        schedule::Bound<Conv1x1SiluPipe<8, 8>, ConvOf<59, kT4B, kT4B>, F4Buf, L4Buf>,
        schedule::Bound<StoreBatchPlanesPipe, StoreL4Of, L4Buf>>;

    using Graph = schedule::Graph<Phase2Values, Layout, Sequence>;
};

// ===========================================================================
// GRAPH 3: Phase3Fpn80Graph (Per-Image 80x80: Up(L4)+P3 -> fpn_blocks.1 -> memproj.0 & downsample_convs.0)
// ===========================================================================
struct Phase3Values {
    const uint8_t * l4_ddr;
    const uint8_t * p3_ddr;
    uint8_t * d4_ddr;
    _Float16 * memory_fp16;
    ConvRef convs[rtd::kSatConvs];
    MemProjRef memproj0;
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
                static_cast<size_t>(kDstT) * kTileB, 0, 0, 0};
    }
};
struct P3Fpn1AddOf {
    static SignedAddArgs of(const Phase3Values & a) {
        return {reinterpret_cast<const float *>(a.convs[69].aux) + 1024, kT3, static_cast<size_t>(kT3) * kTileB};
    }
};
struct P3MemProj0Of {
    static MemProjArgs of(const Phase3Values & a) {
        return {a.memproj0, a.memory_fp16, 0, kT3, 6400, 1, static_cast<size_t>(kT3) * kTileB};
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
    // P3Cat80 (3.125 MiB) is now DEAD!
    schedule::Bound<Conv3x3SiluPipe<8, 8, kH3, kRq3, kT3, kH3, kRq3, kT3, 1, true>, P3ConvOf<66, kT3, kT3>, P3X1A, P3X1B>,
    schedule::Bound<Conv3x3SiluPipe<8, 8, kH3, kRq3, kT3, kH3, kRq3, kT3, 1, true>, P3ConvOf<67, kT3, kT3>, P3X1B, P3X1A>,
    schedule::Bound<Conv3x3SiluPipe<8, 8, kH3, kRq3, kT3, kH3, kRq3, kT3, 1, true>, P3ConvOf<68, kT3, kT3>, P3X1A, P3X1B>,
    schedule::Bound<SignedAddPipe, P3Fpn1AddOf, P3X1B, P3X2, P3O3>,
    schedule::Bound<MemProjPipe, P3MemProj0Of, P3O3>,
    schedule::Bound<Conv3x3SiluPipe<8, 8, kH3, kRq3, kT3, kH4, kRq4, kT4, 2, true>, P3ConvOf<70, kT3, kT4>, P3O3, P3D4>,
    schedule::Bound<StoreToDdrPipe, P3StoreD4Of, P3D4>>;

using Phase3Graph = schedule::Graph<Phase3Values, Phase3Layout, Phase3Sequence>;

// ===========================================================================
// GRAPH 4: Phase4PanGraph<kB> (PAN 40x40 + 20x20 -> memproj.1 & memproj.2)
// ===========================================================================
struct Phase4Values {
    const uint8_t * d4_ddr;
    const uint8_t * l4_ddr;
    const uint8_t * l5_ddr;
    _Float16 * memory_fp16;
    ConvRef convs[rtd::kSatConvs];
    MemProjRef memproj1;
    MemProjRef memproj2;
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

    struct Layout {
        static constexpr Phase4Values planned() { return {}; }
        template <class T>
        static constexpr size_t bytes(const Phase4Values &, const T *) {
            return T::bytes();
        }
    };

    struct LoadD4Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {a.d4_ddr, nullptr, 8, kB, kT4 * kTileB, kD4ImgBytes, 0};
        }
    };
    struct LoadL4Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {a.l4_ddr, nullptr, 8, kB, kT4 * kTileB, kL4ImgBytes, 8 * kT4B * kTileB};
        }
    };
    struct LoadL5Of {
        static BatchPlaneCopyArgs of(const Phase4Values & a) {
            return {a.l5_ddr, nullptr, 8, kB, kT5 * kTileB, kL5ImgBytes, 8 * kT5B * kTileB};
        }
    };
    template <int kConvIdx, int kSrcT, int kDstT>
    struct ConvOf {
        static SatConvArgs of(const Phase4Values & a) {
            return {a.convs[kConvIdx], kDstT, static_cast<size_t>(kSrcT) * kTileB,
                    static_cast<size_t>(kDstT) * kTileB, 0, 0, 0};
        }
    };
    struct Pan0AddOf {
        static SignedAddArgs of(const Phase4Values & a) {
            return {reinterpret_cast<const float *>(a.convs[76].aux) + 1024, kT4B, static_cast<size_t>(kT4B) * kTileB};
        }
    };
    struct Pan1AddOf {
        static SignedAddArgs of(const Phase4Values & a) {
            return {reinterpret_cast<const float *>(a.convs[81].aux) + 1024, kT5B, static_cast<size_t>(kT5B) * kTileB};
        }
    };
    struct MemProj1Of {
        static MemProjArgs of(const Phase4Values & a) {
            return {a.memproj1, a.memory_fp16, 6400, kT4, 1600, kB, static_cast<size_t>(kT4B) * kTileB};
        }
    };
    struct MemProj2Of {
        static MemProjArgs of(const Phase4Values & a) {
            return {a.memproj2, a.memory_fp16, 8000, kT5, 400, kB, static_cast<size_t>(kT5B) * kTileB};
        }
    };

    using Sequence = schedule::Sequence<
        schedule::Bound<LoadBatchPlanesPipe, LoadD4Of, Cat40>,
        schedule::Bound<LoadBatchPlanesUpdPipe, LoadL4Of, Cat40>,
        // pan_blocks.0 (72..76) -> O4
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<76, kT4B, kT4B>, Cat40, X2_40>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<72, kT4B, kT4B>, Cat40, X1_40A>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<73, kT4B, kT4B>,
                        X1_40A, X1_40B>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<74, kT4B, kT4B>,
                        X1_40B, X1_40A>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH4, kRq4, kT4, kH4, kRq4, kT4, 1, true>, ConvOf<75, kT4B, kT4B>,
                        X1_40A, X1_40B>,
        schedule::Bound<SignedAddPipe, Pan0AddOf, X1_40B, X2_40, O4Buf>,
        schedule::Bound<MemProjPipe, MemProj1Of, O4Buf>,
        // downsample_convs.1 (71) -> Cat20[0..7], Load L5 -> Cat20[8..15]
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH4, kRq4, kT4, kH5, kRq5, kT5, 2, true>, ConvOf<71, kT4B, kT5B>, O4Buf,
                        Cat20>,
        schedule::Bound<LoadBatchPlanesUpdPipe, LoadL5Of, Cat20>,
        // pan_blocks.1 (77..81) -> O5
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<81, kT5B, kT5B>, Cat20, X2_20>,
        schedule::Bound<Conv1x1SiluPipe<16, 8>, ConvOf<77, kT5B, kT5B>, Cat20, X1_20A>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH5, kRq5, kT5, kH5, kRq5, kT5, 1, true>, ConvOf<78, kT5B, kT5B>,
                        X1_20A, X1_20B>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH5, kRq5, kT5, kH5, kRq5, kT5, 1, true>, ConvOf<79, kT5B, kT5B>,
                        X1_20B, X1_20A>,
        schedule::Bound<Conv3x3SiluPipe<8, 8, kH5, kRq5, kT5, kH5, kRq5, kT5, 1, true>, ConvOf<80, kT5B, kT5B>,
                        X1_20A, X1_20B>,
        schedule::Bound<SignedAddPipe, Pan1AddOf, X1_20B, X2_20, O5Buf>,
        schedule::Bound<MemProjPipe, MemProj2Of, O5Buf>>;

    using Graph = schedule::Graph<Phase4Values, Layout, Sequence>;
};

runtime::Status load_model(runtime::Session & session, const int32_t * references, LoadedModel & out) {
    const int32_t * ref = references;
    constexpr int kConvStride = protocol::blob_references(conv_part::kCount);
    if (const auto st = layers_in_model<kConvStride>(session, ref, rtd::kSatConvs, out.sat_convs); !st) return st;
    ref += rtd::kSatConvs * kConvStride;

    constexpr int kMemStride = protocol::blob_references(mem_part::kCount);
    if (const auto st = layers_in_model<kMemStride>(session, ref, rtd::kMemProjConvs, out.mem_projs); !st) return st;
    ref += rtd::kMemProjConvs * kMemStride;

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
                                     _Float16 * memory_fp16) {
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
    MemProjRef memproj[3];
    for (int i = 0; i < 3; i++) {
        const float * sb = model.mem_projs[i].part<float>(mem_part::kScalesBias);
        memproj[i] = {model.mem_projs[i].part<uint8_t>(mem_part::kStream), sb, sb + rtd::kHidden};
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

    // 2. Phase 2 in chunks of kB = 2 (or 1 for single-view / odd tail): L3.1..5 + L4 + AIFI + FPN0 -> L4 & L5
    Phase2Values p2{};
    std::memcpy(p2.convs, convs, sizeof(convs));
    p2.aifi_lin[0] = w8a8::linear_ref(model.linears[0], 256);
    p2.aifi_lin[1] = w8a8::linear_ref(model.linears[1], 256);
    p2.aifi_lin[2] = w8a8::linear_ref(model.linears[2], 256);
    p2.aifi_lin[3] = w8a8::linear_ref(model.linears[3], 256);
    p2.aifi_lin[4] = w8a8::linear_ref(model.linears[4], 1024);
    p2.aifi_lin[5] = w8a8::linear_ref(model.linears[5], 256);
    p2.aifi_norm1 = model.aifi_meta.part<float>(aifi_part::kNorm1);
    p2.aifi_norm2 = model.aifi_meta.part<float>(aifi_part::kNorm2);
    p2.aifi_pos = model.aifi_meta.part<float>(aifi_part::kPosEmbed);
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

    // 3. Phase 3 per image (80x80 FPN1 + memproj.0 + downsample_convs.0)
    Phase3Values p3{};
    std::memcpy(p3.convs, convs, sizeof(convs));
    p3.memproj0 = memproj[0];
    for (int b = 0; b < batch; b++) {
        p3.l4_ddr = ws->l4_ddr.get() + static_cast<size_t>(b) * kL4ImgBytes;
        p3.p3_ddr = ws->p3_ddr.get() + static_cast<size_t>(b) * kP3ImgBytes;
        p3.d4_ddr = ws->d4_ddr.get() + static_cast<size_t>(b) * kD4ImgBytes;
        p3.memory_fp16 = memory_fp16 + static_cast<size_t>(b) * rtd::kMemoryTokens * rtd::kHidden;
        if (const runtime::Status st = Phase3Graph::run(use, p3); !st) return st;
    }

    // 4. Phase 4 in chunks of kB = 2 (or 1): PAN0 + memproj.1 + downsample_convs.1 + PAN1 + memproj.2
    Phase4Values p4{};
    std::memcpy(p4.convs, convs, sizeof(convs));
    p4.memproj1 = memproj[1];
    p4.memproj2 = memproj[2];
    for (int b = 0; b < batch;) {
        const int kb = (batch - b >= 2) ? 2 : 1;
        p4.d4_ddr = ws->d4_ddr.get() + static_cast<size_t>(b) * kD4ImgBytes;
        p4.l4_ddr = ws->l4_ddr.get() + static_cast<size_t>(b) * kL4ImgBytes;
        p4.l5_ddr = ws->l5_ddr.get() + static_cast<size_t>(b) * kL5ImgBytes;
        p4.memory_fp16 = memory_fp16 + static_cast<size_t>(b) * rtd::kMemoryTokens * rtd::kHidden;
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

    auto * memory_fp16 = reinterpret_cast<_Float16 *>(ws->memory_fp16.get());
    {
        const runtime::HmxHold hmx_hold(session);
        if (const runtime::Status st = run_backbone_encoder(session, use, model, a.images, a.batch, memory_fp16); !st) {
            return st;
        }
        if (const runtime::Status st =
                run_decoder(session, use, model, memory_fp16, a.batch, a.pred_logits, a.pred_boxes);
            !st) {
            return st;
        }
    }
    return {};
}

}  // namespace benzene::models::rtdetrv2
