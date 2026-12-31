#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::cspnext {

namespace proto = protocol::cspnext;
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
constexpr size_t kWBytes = i8::kWeightBytes;
constexpr size_t kBiasB = cnn::kBiasBlockBytes;
constexpr size_t kSiluPcParamB = 10 * vector::kVectorBytes;   // 10 FP16 vecs = 1280 B / cb
constexpr size_t kSiluLutParamB = 2 * vector::kVectorBytes;   // 2 LUT vecs = 256 B / cb (g32_u8 or g16_u7)
constexpr size_t kDwWeightsCbB = 10 * vector::kVectorBytes;   // 10 int8 vrmpy vecs = 1280 B / cb
constexpr size_t kDwParamsPcCbB = 5 * vector::kVectorBytes;   // 4 FP32 + 1 FP16 vec = 640 B / cb
constexpr size_t kDwParamsLutCbB = 4 * vector::kVectorBytes;  // 2 FP32 + 2 LUT vecs = 512 B / cb
constexpr size_t kSignedAddParamB = 640;                      // 5 HVX vectors / cb

enum class SiluMode : uint8_t {
    kPc = 0,     // Per-channel FP16 + 128-entry vlut32 sigmoid (1280 B/cb)
    kG32U8 = 1,  // Sorted group-32 256-entry u8->u8 vlut32 (256 B/cb, 8 ops/vec!)
    kG16U7 = 2,  // Sorted group-16 128-entry u7->u8 vlut32 (256 B/cb, 8 ops + vmux!)
};

constexpr int quads_per_row(int w) { return (w + 3) / 4; }
constexpr int tiles_for_hw(int h, int w) { return (h * quads_per_row(w) + 15) / 16; }

template <int kDiv>
[[gnu::always_inline]] inline int fast_div(int x) {
    static_assert(kDiv >= 1 && kDiv <= 1024);
    if constexpr (kDiv == 1) return x;
    if constexpr ((kDiv & (kDiv - 1)) == 0) return x >> __builtin_ctz(kDiv);
    constexpr uint64_t kShift = 32;
    constexpr uint64_t kMul = ((uint64_t{1} << kShift) % static_cast<uint64_t>(kDiv) == 0)
                                  ? ((uint64_t{1} << kShift) / static_cast<uint64_t>(kDiv))
                                  : ((uint64_t{1} << kShift) / static_cast<uint64_t>(kDiv) + 1);
    return static_cast<int>((static_cast<uint64_t>(static_cast<uint32_t>(x)) * kMul) >> kShift);
}

// Universal 128-entry sigmoid LUT for x in [-8.0, +8.0], scaled to [0, 255] with endpoints pinned (0, 255).
// Uses only 4 vlut32 instructions and 1 HVX table register with zero accuracy loss (verified on 500-img/500-crop).
alignas(128) inline constexpr uint8_t kSigmoidLut128[128] = {
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   1,
      1,   1,   1,   1,   1,   1,   1,   2,   2,   2,   2,   3,   3,   3,   4,   4,
      5,   5,   6,   7,   8,   9,  10,  11,  13,  14,  16,  18,  20,  23,  25,  28,
     32,  35,  39,  44,  48,  54,  59,  65,  71,  78,  85,  92, 100, 108, 115, 123,
    132, 140, 147, 155, 163, 170, 177, 184, 190, 196, 201, 207, 211, 216, 220, 223,
    227, 230, 232, 235, 237, 239, 241, 242, 244, 245, 246, 247, 248, 249, 250, 250,
    251, 251, 252, 252, 252, 253, 253, 253, 253, 254, 254, 254, 254, 254, 254, 254,
    254, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
};

struct ConvRef {
    const uint8_t * weights;
    const uint8_t * out_blocks;
    const uint8_t * aux;
    const uint8_t * pad_codes;
};

struct DwRef {
    const uint8_t * weights;
    const uint8_t * params;
    const uint8_t * pad_codes;
};

struct AddRef {
    const uint8_t * params;
};

struct CaRef {
    const _Float16 * fc_weights;  // [C][C]
    const float * fc_bias;        // [C]
    const float * in_q;           // [2][C]: s_in, z_in
    const float * out_q;          // [2][C]: inv_s_out, z_out
};

inline ConvRef conv_ref(const LayerWeights & lw) {
    return {lw.part<uint8_t>(proto::sat_conv_part::kWeights),
            lw.part<uint8_t>(proto::sat_conv_part::kOutputBlocks),
            lw.part<uint8_t>(proto::sat_conv_part::kAux),
            lw.part<uint8_t>(proto::sat_conv_part::kPadCodes)};
}

inline DwRef dw_ref(const LayerWeights & lw) {
    return {lw.part<uint8_t>(proto::dw5x5_part::kWeights),
            lw.part<uint8_t>(proto::dw5x5_part::kParams),
            lw.part<uint8_t>(proto::dw5x5_part::kPadCodes)};
}

inline AddRef add_ref(const LayerWeights & lw) {
    return {lw.part<uint8_t>(proto::add_part::kParams)};
}

inline CaRef ca_ref(const LayerWeights & lw) {
    return {lw.part<_Float16>(proto::ca_part::kFcWeights),
            lw.part<float>(proto::ca_part::kFcBias),
            lw.part<float>(proto::ca_part::kInQ),
            lw.part<float>(proto::ca_part::kOutQ)};
}

[[gnu::always_inline]] inline schedule::Transfer contiguous_transfer(size_t offset, const void * source,
                                                                     uint32_t bytes) {
    return {offset, source, bytes, 1, bytes, bytes};
}

// Generic VTCM ports for schedule::Bound bindings.
struct SrcPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct SrcBPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct DstPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct TmpPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};

template <class A, class... Ts>
struct DeclareTensors {
    static void run(const schedule::Placed<A, Writes<Ts>...> &) {}
};

// Precomputed resident VTCM weight stream layout (reusable for Stem/Stage prefixes).
struct ConvStreamEntry {
    int conv_idx;
    size_t w_bytes;
    size_t bias_bytes;
};

struct ConvStreamOff {
    size_t w_off;
    size_t bias_off;
};

template <int kN>
struct StreamLayoutInfo {
    ConvStreamEntry entries[kN];
    ConvStreamOff off[kN];
    size_t total_bytes;
    int transfers;
};

consteval size_t round_up_128(size_t b) { return (b + 127) & ~size_t{127}; }

template <int kN>
consteval StreamLayoutInfo<kN> make_stream_layout(const std::array<ConvStreamEntry, kN> & entries) {
    StreamLayoutInfo<kN> info{};
    size_t pos = 0;
    for (int i = 0; i < kN; i++) {
        info.entries[i] = entries[i];
        pos = cnn::round_up_tile(pos);
        info.off[i].w_off = pos;
        pos += entries[i].w_bytes;
        pos = round_up_128(pos);
        info.off[i].bias_off = pos;
        pos += entries[i].bias_bytes;
    }
    info.total_bytes = cnn::round_up_tile(pos);
    info.transfers = 2 * kN;
    return info;
}

template <class Values, int kN, const StreamLayoutInfo<kN> & kInfo>
struct ResidentConvStream : schedule::Stream<runtime::DmaBypass::kBoth> {
    using Source = const Values *;
    static constexpr bool kAnchor = false;
    static constexpr int kSlots = 1;
    static constexpr size_t kSlotBytes = kInfo.total_bytes;

    static int transfers(const Source &, int) { return kInfo.transfers; }
    static schedule::Transfer transfer(const Source & v, int, int t) {
        if (t < kN) {
            const auto & e = kInfo.entries[t];
            return contiguous_transfer(kInfo.off[t].w_off, v->convs[e.conv_idx].weights,
                                       static_cast<uint32_t>(e.w_bytes));
        }
        const int i = t - kN;
        const auto & e = kInfo.entries[i];
        return contiguous_transfer(kInfo.off[i].bias_off, v->convs[e.conv_idx].out_blocks,
                                   static_cast<uint32_t>(e.bias_bytes));
    }
    static int segment(const auto &, int) { return 0; }
};

// --------------------------------------------------------------------------- HVX Native-Tile Microkernels

[[gnu::always_inline]] inline HVX_Vector vlut32_u7(HVX_Vector idx, HVX_Vector t0, HVX_Vector v127) {
    const HVX_Vector cidx = Q6_Vub_vmin_VubVub(idx, v127);
    HVX_Vector r = Q6_Vb_vlut32_VbVbI(cidx, t0, 0);
    r = Q6_Vb_vlut32or_VbVbVbI(r, cidx, t0, 1);
    r = Q6_Vb_vlut32or_VbVbVbI(r, cidx, t0, 2);
    r = Q6_Vb_vlut32or_VbVbVbI(r, cidx, t0, 3);
    return r;
}

// Clean 1x loop so Hexagon's modulo scheduler software-pipelines 4-op vlut32 in parallel with FP16 ALU (0 spills!).
[[gnu::noinline]] inline void apply_silu_pc_lut_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst,
                                                   int cb, int v0, int v1) {
    const HVX_Vector t0 = Q6_Vb_vshuff_Vb(vector::load(kSigmoidLut128).bits);
    const HVX_Vector v127 = Q6_V_vsplat_R(0x7F7F7F7F);
    const Vector<_Float16> * p = vector::vectors(reinterpret_cast<const _Float16 *>(
        param_base + static_cast<size_t>(cb) * kSiluPcParamB));
    const HVX_Vector s_idx_lo = p[0].bits, s_idx_hi = p[1].bits;
    const HVX_Vector b_idx_lo = p[2].bits, b_idx_hi = p[3].bits;
    const HVX_Vector s_out_lo = p[4].bits, s_out_hi = p[5].bits;
    const HVX_Vector b_out_lo = p[6].bits, b_out_hi = p[7].bits;
    const HVX_Vector z_post_lo = p[8].bits, z_post_hi = p[9].bits;

    for (int v = v0; v < v1; v++) {
        const HVX_VectorPair w0 = Q6_Wuh_vunpack_Vub(dst[v].bits);
        const HVX_Vector q0_lo = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w0));
        const HVX_Vector q0_hi = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w0));
        const HVX_Vector i0_lo = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(q0_lo, s_idx_lo), b_idx_lo);
        const HVX_Vector i0_hi = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(q0_hi, s_idx_hi), b_idx_hi);
        const HVX_Vector x0_lo = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(q0_lo, s_out_lo), b_out_lo);
        const HVX_Vector x0_hi = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(q0_hi, s_out_hi), b_out_hi);
        const HVX_Vector idx0 =
            Q6_Vub_vmin_VubVub(Q6_Vub_vpack_VhVh_sat(Q6_Vh_vcvt_Vhf(i0_hi), Q6_Vh_vcvt_Vhf(i0_lo)), v127);
        HVX_Vector s0 = Q6_Vb_vlut32_VbVbI(idx0, t0, 0);
        s0 = Q6_Vb_vlut32or_VbVbVbI(s0, idx0, t0, 1);
        s0 = Q6_Vb_vlut32or_VbVbVbI(s0, idx0, t0, 2);
        s0 = Q6_Vb_vlut32or_VbVbVbI(s0, idx0, t0, 3);
        const HVX_VectorPair sw0 = Q6_Wuh_vunpack_Vub(s0);
        const HVX_Vector y0_lo =
            Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x0_lo, Q6_Vhf_vcvt_Vh(Q6_V_lo_W(sw0))), z_post_lo);
        const HVX_Vector y0_hi =
            Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x0_hi, Q6_Vhf_vcvt_Vh(Q6_V_hi_W(sw0))), z_post_hi);
        dst[v] = {Q6_Vub_vpack_VhVh_sat(Q6_Vh_vcvt_Vhf(y0_hi), Q6_Vh_vcvt_Vhf(y0_lo))};
    }
}

// 2x unrolled 8-op u8->u8 256-entry vlut32 SiLU (~8 cycles/vec, ZERO FP16 math, ZERO spills!).
[[gnu::noinline]] inline void apply_silu_g32_u8_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst,
                                                   int cb, int v0, int v1) {
    const uint8_t * lp = param_base + static_cast<size_t>(cb) * kSiluLutParamB;
    const HVX_Vector t0 = Q6_Vb_vshuff_Vb(vector::load_unaligned(lp).bits);
    const HVX_Vector t1 = Q6_Vb_vshuff_Vb(vector::load_unaligned(lp + 128).bits);
    int v = v0;
    for (; v + 1 < v1; v += 2) {
        const HVX_Vector x0 = dst[v].bits;
        const HVX_Vector x1 = dst[v + 1].bits;
        HVX_Vector r0 = Q6_Vb_vlut32_VbVbI(x0, t0, 0);
        HVX_Vector r1 = Q6_Vb_vlut32_VbVbI(x1, t0, 0);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t0, 1);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, x1, t0, 1);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t0, 2);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, x1, t0, 2);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t0, 3);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, x1, t0, 3);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 4);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, x1, t1, 4);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 5);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, x1, t1, 5);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 6);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, x1, t1, 6);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 7);
        r1 = Q6_Vb_vlut32or_VbVbVbI(r1, x1, t1, 7);
        dst[v] = {r0};
        dst[v + 1] = {r1};
    }
    if (v < v1) {
        const HVX_Vector x0 = dst[v].bits;
        HVX_Vector r0 = Q6_Vb_vlut32_VbVbI(x0, t0, 0);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t0, 1);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t0, 2);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t0, 3);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 4);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 5);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 6);
        r0 = Q6_Vb_vlut32or_VbVbVbI(r0, x0, t1, 7);
        dst[v] = {r0};
    }
}

// 2x unrolled 8-op u7->u8 group-16 vlut32 SiLU (lo=ch 0..15, hi=ch 16..31; ~8-9 cycles/vec, ZERO spills!).
[[gnu::noinline]] inline void apply_silu_g16_u7_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst,
                                                   int cb, int v0, int v1) {
    const uint8_t * lp = param_base + static_cast<size_t>(cb) * kSiluLutParamB;
    const HVX_Vector t_lo = Q6_Vb_vshuff_Vb(vector::load_unaligned(lp).bits);
    const HVX_Vector t_hi = Q6_Vb_vshuff_Vb(vector::load_unaligned(lp + 128).bits);
    const HVX_Vector v127 = Q6_V_vsplat_R(0x7F7F7F7F);
    const HVX_VectorPred m64 = Mask::first_bytes(64).bits;
    int v = v0;
    for (; v + 1 < v1; v += 2) {
        const HVX_Vector x0 = Q6_Vub_vmin_VubVub(dst[v].bits, v127);
        const HVX_Vector x1 = Q6_Vub_vmin_VubVub(dst[v + 1].bits, v127);
        HVX_Vector l0 = Q6_Vb_vlut32_VbVbI(x0, t_lo, 0);
        HVX_Vector l1 = Q6_Vb_vlut32_VbVbI(x1, t_lo, 0);
        l0 = Q6_Vb_vlut32or_VbVbVbI(l0, x0, t_lo, 1);
        l1 = Q6_Vb_vlut32or_VbVbVbI(l1, x1, t_lo, 1);
        l0 = Q6_Vb_vlut32or_VbVbVbI(l0, x0, t_lo, 2);
        l1 = Q6_Vb_vlut32or_VbVbVbI(l1, x1, t_lo, 2);
        l0 = Q6_Vb_vlut32or_VbVbVbI(l0, x0, t_lo, 3);
        l1 = Q6_Vb_vlut32or_VbVbVbI(l1, x1, t_lo, 3);
        HVX_Vector h0 = Q6_Vb_vlut32_VbVbI(x0, t_hi, 0);
        HVX_Vector h1 = Q6_Vb_vlut32_VbVbI(x1, t_hi, 0);
        h0 = Q6_Vb_vlut32or_VbVbVbI(h0, x0, t_hi, 1);
        h1 = Q6_Vb_vlut32or_VbVbVbI(h1, x1, t_hi, 1);
        h0 = Q6_Vb_vlut32or_VbVbVbI(h0, x0, t_hi, 2);
        h1 = Q6_Vb_vlut32or_VbVbVbI(h1, x1, t_hi, 2);
        h0 = Q6_Vb_vlut32or_VbVbVbI(h0, x0, t_hi, 3);
        h1 = Q6_Vb_vlut32or_VbVbVbI(h1, x1, t_hi, 3);
        dst[v] = {Q6_V_vmux_QVV(m64, l0, h0)};
        dst[v + 1] = {Q6_V_vmux_QVV(m64, l1, h1)};
    }
    if (v < v1) {
        const HVX_Vector x0 = Q6_Vub_vmin_VubVub(dst[v].bits, v127);
        HVX_Vector l0 = Q6_Vb_vlut32_VbVbI(x0, t_lo, 0);
        l0 = Q6_Vb_vlut32or_VbVbVbI(l0, x0, t_lo, 1);
        l0 = Q6_Vb_vlut32or_VbVbVbI(l0, x0, t_lo, 2);
        l0 = Q6_Vb_vlut32or_VbVbVbI(l0, x0, t_lo, 3);
        HVX_Vector h0 = Q6_Vb_vlut32_VbVbI(x0, t_hi, 0);
        h0 = Q6_Vb_vlut32or_VbVbVbI(h0, x0, t_hi, 1);
        h0 = Q6_Vb_vlut32or_VbVbVbI(h0, x0, t_hi, 2);
        h0 = Q6_Vb_vlut32or_VbVbVbI(h0, x0, t_hi, 3);
        dst[v] = {Q6_V_vmux_QVV(m64, l0, h0)};
    }
}

template <SiluMode kMode>
[[gnu::always_inline]] inline void apply_silu_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst,
                                                 int cb, int v0, int v1) {
    if constexpr (kMode == SiluMode::kG32U8) {
        apply_silu_g32_u8_cb(param_base, dst, cb, v0, v1);
    } else if constexpr (kMode == SiluMode::kG16U7) {
        apply_silu_g16_u7_cb(param_base, dst, cb, v0, v1);
    } else {
        apply_silu_pc_lut_cb(param_base, dst, cb, v0, v1);
    }
}

[[gnu::always_inline]] inline Vector<uint8_t> combine_u8_native_signed(
    Vector<uint8_t> qa, Vector<uint8_t> qb, Vector<uint8_t> ma, Vector<uint8_t> mb, Vector<uint16_t> bpos,
    Vector<uint16_t> bneg, Vector<uint8_t> shift) {
    HVX_VectorPair p = Q6_Wuh_vmpy_VubVub(qa.bits, ma.bits);
    p = Q6_Wuh_vmpyacc_WuhVubVub(p, qb.bits, mb.bits);
    const HVX_Vector lo = Q6_Vuh_vsub_VuhVuh_sat(Q6_Vuh_vadd_VuhVuh_sat(Q6_V_lo_W(p), bpos.bits), bneg.bits);
    const HVX_Vector hi = Q6_Vuh_vsub_VuhVuh_sat(Q6_Vuh_vadd_VuhVuh_sat(Q6_V_hi_W(p), bpos.bits), bneg.bits);
    return {Q6_Vub_vasr_WuhVub_rnd_sat(Q6_W_vcombine_VV(hi, lo), shift.bits)};
}

template <int kW>
[[gnu::always_inline]] inline Mask row_tail_valid_mask() {
    constexpr int kRem = kW & 3;
    static_assert(kRem != 0);
    constexpr uint32_t kPattern = (kRem == 1) ? 0x000000FFu : ((kRem == 2) ? 0x0000FFFFu : 0x00FFFFFFu);
    return {Q6_Q_vcmp_gt_VubVub(vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(kPattern)).bits,
                                Vector<uint8_t>::zero().bits)};
}

template <int kW>
[[gnu::always_inline]] inline Vector<uint8_t> load_quad_clamped(const Vector<uint8_t> * row, int xq,
                                                                Vector<uint8_t> pad) {
    constexpr int kRq = quads_per_row(kW);
    if (xq < 0 || xq >= kRq) return pad;
    const Vector<uint8_t> v = row[xq];
    if constexpr ((kW & 3) != 0) {
        if (xq == kRq - 1) return vector::select(row_tail_valid_mask<kW>(), v, pad);
    }
    return v;
}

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

// --------------------------------------------------------------------------- HMX INT8 sat.ub Microkernels

[[gnu::always_inline]] inline void hmx_clear_both_int8() {
    tile::clear_integer_accumulator();
    tile::swap_accumulator();
    tile::clear_integer_accumulator();
    tile::swap_accumulator();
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
[[gnu::always_inline]] inline void hmx_dual_col_strided(const uint8_t * act_base, size_t k_step,
                                                        const uint8_t * w_col0, const uint8_t * w_col1,
                                                        const uint8_t * bias0, const uint8_t * bias1,
                                                        uint8_t * dst_col0, uint8_t * dst_col1, int tiles) {
    if constexpr (kKTiles == 1) {
        hmx_single_col_strided<1>(act_base, k_step, w_col0, bias0, dst_col0, tiles);
        hmx_single_col_strided<1>(act_base, k_step, w_col1, bias1, dst_col1, tiles);
        return;
    } else {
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
}

// --------------------------------------------------------------------------- 0) Bulk In-Place Per-Channel SiLU Sweep

struct SiluInplaceArgs {
    const uint8_t * aux = nullptr;
    int total_vecs = 0;       // vectors per cb (e.g., batch * tiles * 16 or strip_vecs)
    size_t dst_cb_bytes = 0;
    size_t dst_cb_off = 0;
    size_t dst_vec_off = 0;   // starting vector offset inside each cb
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

template <int kOutCb, int kCbStart = 0, SiluMode kMode = SiluMode::kPc>
using SiluInplacePipe = schedule::Pipeline<
    SiluInplaceUses,
    schedule::Chain<
        schedule::Stage<SiluInplaceStage<kOutCb, kCbStart, kMode>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneSiluUnit>;

// --------------------------------------------------------------------------- 1) Batched 1x1 Conv + Per-Channel SiLU

struct Conv1x1Args {
    ConvRef conv{};
    int tiles = 0;
    size_t src_cb_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
};

using Conv1x1Uses = schedule::Placed<Conv1x1Args, Reads<SrcPort>, Writes<DstPort>>;
using Conv1x1UpdUses = schedule::Placed<Conv1x1Args, Reads<SrcPort>, Updates<DstPort>>;

struct ColPairSignal : schedule::Buffer<uint8_t, 128> {};

template <class Uses, int kInCb, int kOutCb>
struct Conv1x1SiluHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kInCb>();
    static constexpr size_t kTotalW = static_cast<size_t>(kOutCb) * kColB;
    static constexpr int kPairs = (kOutCb + 1) / 2;

    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(kTotalW + static_cast<size_t>(kOutCb) * kBiasB),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return kPairs + 1; }
        static schedule::Transfer transfer(const Uses & a, int idx) {
            if (idx == 0) {
                return contiguous_transfer(kTotalW, a.conv.out_blocks, static_cast<uint32_t>(kOutCb * kBiasB));
            }
            const int cb0 = 2 * (idx - 1);
            const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
            return contiguous_transfer(static_cast<size_t>(cb0) * kColB,
                                       a.conv.weights + static_cast<size_t>(cb0) * kColB,
                                       static_cast<uint32_t>(cols * kColB));
        }
    };

    static void run(const Uses & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<ColPairSignal>) {
        if (unit.index == 0) {
            weights.wait(0);
            hmx_clear_both_int8();
        }
        weights.wait(unit.index + 1);
        const int cb0 = 2 * unit.index;
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + kTotalW;
        const uint8_t * src = a.template read<SrcPort>() + a.src_cb_off;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off;
        if (cb0 + 1 < kOutCb) {
            hmx_dual_col_strided<kInCb>(src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * kColB,
                                        w_base + static_cast<size_t>(cb0 + 1) * kColB,
                                        b_base + static_cast<size_t>(cb0) * kBiasB,
                                        b_base + static_cast<size_t>(cb0 + 1) * kBiasB,
                                        dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                                        dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, a.tiles);
        } else {
            hmx_single_col_strided<kInCb>(src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * kColB,
                                          b_base + static_cast<size_t>(cb0) * kBiasB,
                                          dst + static_cast<size_t>(cb0) * a.dst_cb_bytes, a.tiles);
        }
    }
};

template <class Uses, int kOutCb, SiluMode kMode = SiluMode::kPc>
struct Conv1x1SiluHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int cb0 = 2 * unit.index;
        const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
        const int total_vecs = a.tiles * kVecsPerTile;
        const int v0 = total_vecs * part.index / kParts;
        const int v1 = total_vecs * (part.index + 1) / kParts;
        if (v0 >= v1) return;
        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        Vector<uint8_t> * dst = vector::vectors(a.template write<DstPort>() + a.dst_cb_off);
        for (int c = 0; c < cols; c++) {
            apply_silu_cb<kMode>(a.conv.aux, dst + static_cast<size_t>(cb0 + c) * plane_vecs, cb0 + c, v0, v1);
        }
    }
};

template <int kOutCb>
struct ColPairUnits {
    static int units(const Conv1x1Args &) { return (kOutCb + 1) / 2; }
};

template <int kInCb, int kOutCb, SiluMode kMode = SiluMode::kPc>
using Conv1x1SiluPipe = schedule::Pipeline<
    Conv1x1Uses,
    schedule::Chain<
        schedule::Stage<Conv1x1SiluHmx<Conv1x1Uses, kInCb, kOutCb>, schedule::OnDriver<0>, schedule::Ring<4>>,
        schedule::Stage<Conv1x1SiluHvx<Conv1x1Uses, kOutCb, kMode>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ColPairUnits<kOutCb>>;

template <int kInCb, int kOutCb, SiluMode kMode = SiluMode::kPc>
using Conv1x1SiluUpdPipe = schedule::Pipeline<
    Conv1x1UpdUses,
    schedule::Chain<
        schedule::Stage<Conv1x1SiluHmx<Conv1x1UpdUses, kInCb, kOutCb>, schedule::OnDriver<0>, schedule::Ring<4>>,
        schedule::Stage<Conv1x1SiluHvx<Conv1x1UpdUses, kOutCb, kMode>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ColPairUnits<kOutCb>>;

// --------------------------------------------------------------------------- 2) Batched 3x3 Conv (s1/s2) — Pure 2-Stage (Pack3x3 + HMX, bulk SiLU follows!)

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
};

using Conv3x3Uses = schedule::Placed<Conv3x3Args, Reads<SrcPort>, Writes<DstPort>>;
using Conv3x3UpdUses = schedule::Placed<Conv3x3Args, Reads<SrcPort>, Updates<DstPort>>;

template <int kInCb>
constexpr int kConv3x3TU = (kInCb <= 2) ? 4 : ((kInCb <= 6) ? 2 : 1);

template <int kInCb, int kTU = kConv3x3TU<kInCb>>
struct Packed3x3Slot : i8::Buffer<9 * kInCb * kTU> {};

template <class Uses, int kInW, int kStride, int kInCb, int kTU = kConv3x3TU<kInCb>>
struct Pack3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kInRq = quads_per_row(kInW);
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kTotalPairs = 3 * kInCb;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileB;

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

        // Hoist row-run decomposition ONCE for all nt tiles (zero divisions inside inner loops!).
        constexpr int kMaxRuns = kTU * 4 + 2;
        int run_y[kMaxRuns], run_xq[kMaxRuns], run_off[kMaxRuns], run_len[kMaxRuns];
        int n_runs = 0;
        {
            int rem = valid_q;
            int cur_q = g_q0;
            int off = 0;
            while (rem > 0) {
                const int oy = fast_div<kOutRq>(cur_q);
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
        const Vector<uint8_t> pattern0 = {Q6_V_vsplat_R(0x03020100)};
        const Mask mask0 = cnn::byte0_mask();
        const uint8_t * src_b = a.template read<SrcPort>() + a.src_cb_off + static_cast<size_t>(bi) * a.src_img_bytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);

        int prev_ic = -1;
        Vector<uint8_t> pad = zero;
        const Vector<uint8_t> * s_ic = nullptr;

        for (int p = p0; p < p1; p++) {
            const int ic = fast_div<3>(p);
            const int dy = p - ic * 3;
            if (ic != prev_ic) {
                pad = vector::load_unaligned(a.conv.pad_codes + static_cast<size_t>(ic) * 128);
                s_ic = vector::vectors(src_b + static_cast<size_t>(ic) * a.src_cb_bytes);
                prev_ic = ic;
            }
            Vector<uint8_t> * out_l = vector::vectors(dst + static_cast<size_t>((dy * 3 + 0) * kInCb + ic) * kSliceBytes);
            Vector<uint8_t> * out_c = vector::vectors(dst + static_cast<size_t>((dy * 3 + 1) * kInCb + ic) * kSliceBytes);
            Vector<uint8_t> * out_r = vector::vectors(dst + static_cast<size_t>((dy * 3 + 2) * kInCb + ic) * kSliceBytes);

            for (int r = 0; r < n_runs; r++) {
                const int oy = run_y[r];
                const int oxq = run_xq[r];
                const int off = run_off[r];
                const int run_q = run_len[r];
                const int iy = oy * kStride + dy - 1 + a.in_y_offset;
                if (iy < 0 || iy >= a.in_h_total) {
                    for (int i = 0; i < run_q; i++) {
                        out_l[off + i] = pad;
                        out_c[off + i] = pad;
                        out_r[off + i] = pad;
                    }
                } else if constexpr (kStride == 1) {
                    const Vector<uint8_t> * srow = s_ic + static_cast<size_t>(iy) * kInRq;
                    if constexpr ((kInW & 3) == 0) {
                        shift_row_run_exact<kInRq>(srow, oxq, run_q, pad, pattern0, zero, mask0, out_l + off,
                                                   out_c + off, out_r + off);
                    } else {
                        Vector<uint8_t> prev = load_quad_clamped<kInW>(srow, oxq - 1, pad);
                        Vector<uint8_t> cur = load_quad_clamped<kInW>(srow, oxq, pad);
                        for (int i = 0; i < run_q; i++) {
                            const Vector<uint8_t> nxt = load_quad_clamped<kInW>(srow, oxq + i + 1, pad);
                            out_l[off + i] = vector::select(mask0, vector::rotate_right_bytes(prev, 3),
                                                            vector::rotate_right_bytes(cur, 127));
                            out_c[off + i] = cur;
                            out_r[off + i] = {Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 8), nxt.bits, 24)};
                            prev = cur;
                            cur = nxt;
                        }
                    }
                } else {
                    const Vector<uint8_t> * srow = s_ic + static_cast<size_t>(iy) * kInRq;
                    if constexpr ((kInW & 3) == 0) {
                        if (2 * (oxq + run_q - 1) + 1 < kInRq) {
                            Vector<uint8_t> prev_q1 = (oxq > 0) ? srow[2 * oxq - 1] : pad;
                            const Vector<uint8_t> * sp = srow + 2 * oxq;
                            for (int i = 0; i < run_q; i++) {
                                const Vector<uint8_t> q0 = sp[2 * i];
                                const Vector<uint8_t> q1 = sp[2 * i + 1];
                                const Vector<uint8_t> ev_p{Q6_Vb_vpacke_VhVh(q1.bits, q0.bits)};
                                const Vector<uint8_t> od_p{Q6_Vb_vpacko_VhVh(q1.bits, q0.bits)};
                                const Vector<uint8_t> center = vector::reinterpret<uint8_t>(
                                    vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
                                const Vector<uint8_t> right = vector::reinterpret<uint8_t>(
                                    vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
                                const Vector<uint8_t> left =
                                    vector::select(mask0, vector::rotate_right_bytes(prev_q1, 3),
                                                   vector::rotate_right_bytes(right, 127));
                                prev_q1 = q1;
                                out_l[off + i] = left;
                                out_c[off + i] = center;
                                out_r[off + i] = right;
                            }
                            continue;
                        }
                    }
                    Vector<uint8_t> prev_q1 = load_quad_clamped<kInW>(srow, 2 * oxq - 1, pad);
                    for (int i = 0; i < run_q; i++) {
                        const Vector<uint8_t> q0 = load_quad_clamped<kInW>(srow, 2 * (oxq + i), pad);
                        const Vector<uint8_t> q1 = load_quad_clamped<kInW>(srow, 2 * (oxq + i) + 1, pad);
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
            for (int i = valid_q; i < pad_end_q; i++) {
                out_l[i] = pad;
                out_c[i] = pad;
                out_r[i] = pad;
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx3x3Base {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kKT = 9 * kInCb;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
    static constexpr size_t kTotalW = static_cast<size_t>(kOutCb) * kColB;
    static constexpr int kPairs = (kOutCb + 1) / 2;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileB;

    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(kTotalW + static_cast<size_t>(kOutCb) * kBiasB),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return kPairs + 1; }
        static schedule::Transfer transfer(const Uses & a, int idx) {
            if (idx == 0) {
                return contiguous_transfer(kTotalW, a.conv.out_blocks + static_cast<size_t>(kCbStart) * kBiasB,
                                           static_cast<uint32_t>(kOutCb * kBiasB));
            }
            const int cb0 = 2 * (idx - 1);
            const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
            return contiguous_transfer(static_cast<size_t>(cb0) * kColB,
                                       a.conv.weights + static_cast<size_t>(kCbStart + cb0) * kColB,
                                       static_cast<uint32_t>(cols * kColB));
        }
    };

    [[gnu::always_inline]] static void exec(const Uses & a, schedule::Unit unit,
                                            schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                                            schedule::Resident<Weights> weights) {
        if (unit.index == 0) {
            weights.wait(0);
            hmx_clear_both_int8();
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
                        (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileB;
        for (int p = 0; p < kPairs; p++) {
            if (unit.index == 0) weights.wait(p + 1);
            const int cb0 = 2 * p;
            if (cb0 + 1 < kOutCb) {
                hmx_dual_col_strided<kKT>(slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                                          w_base + static_cast<size_t>(cb0 + 1) * kColB,
                                          b_base + static_cast<size_t>(cb0) * kBiasB,
                                          b_base + static_cast<size_t>(cb0 + 1) * kBiasB,
                                          dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes,
                                          dst + static_cast<size_t>(kCbStart + cb0 + 1) * a.dst_cb_bytes, nt);
            } else {
                hmx_single_col_strided<kKT>(slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                                            b_base + static_cast<size_t>(cb0) * kBiasB,
                                            dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes, nt);
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx3x3PlainStage : Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU> {
    using Base = Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
struct Hmx3x3Stage : Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU> {
    using Base = Hmx3x3Base<Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>;
    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Resident<typename Base::Weights> weights, schedule::Out<ColPairSignal>) {
        Base::exec(a, unit, slot, weights);
    }
};

template <class Uses, int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0,
          int kTU = kConv3x3TU<kInCb>>
struct StreamedHmx3x3Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kOutRq = quads_per_row(kOutW);
    static constexpr int kKT = 9 * kInCb;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kKT>();
    static constexpr int kPairs = (kOutCb + 1) / 2;
    static constexpr size_t kSliceBytes = static_cast<size_t>(kTU) * kTileB;

    static void run(const Uses & a, schedule::Unit unit, schedule::In<Packed3x3Slot<kInCb, kTU>> slot,
                    schedule::Streamed<WStream> w, schedule::Out<ColPairSignal>) {
        if (unit.index == 0) hmx_clear_both_int8();
        const int t_img = (a.out_h * kOutRq + 15) / 16;
        const int u_img = (t_img + kTU - 1) / kTU;
        const int bi = (a.batch == 1) ? 0 : (unit.index / u_img);
        const int ti0 = (unit.index - bi * u_img) * kTU;
        const int nt = std::min(kTU, t_img - ti0);
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        const auto * slot_u8 = reinterpret_cast<const uint8_t *>(slot.data);
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off + static_cast<size_t>(bi) * a.dst_img_bytes +
                        (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileB;
        for (int p = 0; p < kPairs; p++) {
            const int cb0 = 2 * p;
            if (cb0 + 1 < kOutCb) {
                hmx_dual_col_strided<kKT>(slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                                          w_base + static_cast<size_t>(cb0 + 1) * kColB,
                                          b_base + static_cast<size_t>(cb0) * kBiasB,
                                          b_base + static_cast<size_t>(cb0 + 1) * kBiasB,
                                          dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes,
                                          dst + static_cast<size_t>(kCbStart + cb0 + 1) * a.dst_cb_bytes, nt);
            } else {
                hmx_single_col_strided<kKT>(slot_u8, kSliceBytes, w_base + static_cast<size_t>(cb0) * kColB,
                                            b_base + static_cast<size_t>(cb0) * kBiasB,
                                            dst + static_cast<size_t>(kCbStart + cb0) * a.dst_cb_bytes, nt);
            }
        }
    }
};

template <class Uses, int kInW, int kStride, int kOutCb, int kCbStart, int kTU, SiluMode kMode>
struct Silu3x3Stage {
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
                             (a.dst_tile_off + static_cast<size_t>(ti0)) * kTileB;
        for (int c = 0; c < kOutCb; c++) {
            const int lo = std::max(w0, c * vecs_per_cb) - c * vecs_per_cb;
            const int hi = std::min(w1, (c + 1) * vecs_per_cb) - c * vecs_per_cb;
            if (lo >= hi) continue;
            const int gcb = kCbStart + c;
            Vector<uint8_t> * plane = vector::vectors(dst_base + static_cast<size_t>(gcb) * a.dst_cb_bytes);
            apply_silu_cb<kMode>(a.conv.aux, plane, gcb, lo, hi);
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

template <int kInCb>
constexpr int kPack3x3Parts = (3 * kInCb >= kWorkers) ? kWorkers : (3 * kInCb);

template <int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
using Conv3x3Pipe = schedule::Pipeline<
    Conv3x3Uses,
    schedule::Chain<schedule::Stage<Pack3x3Stage<Conv3x3Uses, kInW, kStride, kInCb, kTU>, schedule::OnWorkers<0>,
                                    schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
                    schedule::Stage<Hmx3x3PlainStage<Conv3x3Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>,
                                    schedule::OnDriver<0>>>,
    TileBatchUnits<kInW, kStride, kTU>>;

template <int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          SiluMode kMode = SiluMode::kPc>
using Conv3x3SiluPipe = schedule::Pipeline<
    Conv3x3Uses,
    schedule::Chain<schedule::Stage<Pack3x3Stage<Conv3x3Uses, kInW, kStride, kInCb, kTU>, schedule::OnWorkers<1>,
                                    schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
                    schedule::Stage<Hmx3x3Stage<Conv3x3Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<Silu3x3Stage<Conv3x3Uses, kInW, kStride, kOutCb, kCbStart, kTU, kMode>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    TileBatchUnits<kInW, kStride, kTU>>;

template <int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          SiluMode kMode = SiluMode::kPc>
using Conv3x3SiluUpdPipe = schedule::Pipeline<
    Conv3x3UpdUses,
    schedule::Chain<schedule::Stage<Pack3x3Stage<Conv3x3UpdUses, kInW, kStride, kInCb, kTU>, schedule::OnWorkers<1>,
                                    schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
                    schedule::Stage<Hmx3x3Stage<Conv3x3UpdUses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<Silu3x3Stage<Conv3x3UpdUses, kInW, kStride, kOutCb, kCbStart, kTU, kMode>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    TileBatchUnits<kInW, kStride, kTU>>;

template <int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          SiluMode kMode = SiluMode::kPc>
using StreamedConv3x3SiluUpdPipe = schedule::Pipeline<
    Conv3x3UpdUses,
    schedule::Chain<
        schedule::Stage<Pack3x3Stage<Conv3x3UpdUses, kInW, kStride, kInCb, kTU>, schedule::OnWorkers<1>,
                        schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
        schedule::Stage<StreamedHmx3x3Stage<Conv3x3UpdUses, kInW, kStride, kInCb, kOutCb, WStream, kCbStart, kTU>,
                        schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<Silu3x3Stage<Conv3x3UpdUses, kInW, kStride, kOutCb, kCbStart, kTU, kMode>,
                        schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    TileBatchUnits<kInW, kStride, kTU>>;

// --------------------------------------------------------------------------- 3) UDMA RGB Strip + Row-Level Split<4> Streamed Stem0 / Stem1 / Stem2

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

using DmaRgbStripPipe = schedule::Pipeline<
    DmaRgbStripUses,
    schedule::Chain<schedule::Stage<DmaRgbStripStage, schedule::OnWorkers<0>>>,
    OneRgbDmaUnit>;

struct RowStem0Args {
    int in_y0 = 0;   // first global RGB row stored in VTCM SrcPort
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
[[gnu::always_inline]] inline void pack_rgb_stem0_4quads_vtcm(
    const uint8_t * strip_vtcm, int in_y0, int kInH, int iy, int qg, Vector<uint8_t> pad_tail,
    Vector<uint8_t> pad_quad_v, Vector<uint8_t> zero, Mask m36, Vector<uint8_t> out4[4]) {
    if (iy < 0 || iy >= kInH) {
        out4[0] = pad_quad_v;
        out4[1] = pad_quad_v;
        out4[2] = pad_quad_v;
        out4[3] = pad_quad_v;
        return;
    }
    const uint8_t * __restrict row = strip_vtcm + static_cast<size_t>(iy - in_y0) * kInW * 3;
    const Vector<uint8_t> v_all = (qg == 0)
                                      ? vector::slide_up(vector::load_unaligned(row), pad_tail, 3)
                                      : vector::load_unaligned(row + static_cast<size_t>(32 * qg - 1) * 3);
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
        // Prebuilt constexpr pad vectors for ImageNet RGB (124, 116, 104) -> zero per-unit stack memset/L2 load!
        alignas(128) static constexpr uint8_t kPadTail124[128] = {
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 124, 116, 104,
        };
        alignas(128) static constexpr uint8_t kPadQuad124[128] = {
            124, 124, 124, 124, 116, 116, 116, 116, 104, 104, 104, 104,
            124, 124, 124, 124, 116, 116, 116, 116, 104, 104, 104, 104,
            124, 124, 124, 124, 116, 116, 116, 116, 104, 104, 104, 104,
        };
        Vector<uint8_t> pad_tail, pad_quad_v;
        if (a.pad_r == 124 && a.pad_g == 116 && a.pad_b == 104) {
            pad_tail = vector::load(kPadTail124);
            pad_quad_v = vector::load(kPadQuad124);
        } else {
            alignas(128) uint8_t pt_buf[128] = {};
            pt_buf[125] = a.pad_r;
            pt_buf[126] = a.pad_g;
            pt_buf[127] = a.pad_b;
            pad_tail = vector::load(pt_buf);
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
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy - 1, qg, pad_tail, pad_quad_v, zero, m36,
                                             r0);
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy, qg, pad_tail, pad_quad_v, zero, m36, r1);
            pack_rgb_stem0_4quads_vtcm<kInW>(strip_vtcm, a.in_y0, kInH, 2 * oy + 1, qg, pad_tail, pad_quad_v, zero, m36,
                                             r2);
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
        if (unit.index == 0) hmx_clear_both_int8();
        const int rem_rows = std::min(kRowsPerUnit, a.out_h - unit.index * kRowsPerUnit);
        const int nt = (rem_rows * kOutRq + 15) / 16;
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * kTilesPerUnit * kTileB;
        for (int cb = 0; cb < kOutCb; cb++) {
            hmx_single_col_strided<1>(reinterpret_cast<const uint8_t *>(slot.data), kTileB,
                                      w_base + static_cast<size_t>(cb) * kColB,
                                      b_base + static_cast<size_t>(cb) * kBiasB,
                                      dst + static_cast<size_t>(cb) * a.dst_cb_bytes, nt);
        }
    }
};

template <int kRowsPerUnit>
struct RowStem0Units {
    static int units(const RowStem0Args & a) { return (a.out_h + kRowsPerUnit - 1) / kRowsPerUnit; }
};

template <int kInH, int kInW, int kOutCb, int kRowsPerUnit, int kTilesPerUnit, class WStream>
using RowStem0Pipe = schedule::Pipeline<
    RowStem0Uses,
    schedule::Chain<
        schedule::Stage<RowStem0PackStage<kInH, kInW, kRowsPerUnit, kTilesPerUnit>, schedule::OnWorkers<0>,
                        schedule::Split<kWorkers>, schedule::Ring<2>>,
        schedule::Stage<RowStem0HmxStage<kInW, kOutCb, kRowsPerUnit, kTilesPerUnit, WStream>, schedule::OnDriver<0>>>,
    RowStem0Units<kRowsPerUnit>>;

// Row-level Stem1/Stem2 (1 in-cb -> 1 or 2 out-cb, s=1, streamed weights + overlapped SiLU!)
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
        const Vector<uint8_t> pat = {Q6_V_vsplat_R(0x03020100)};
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
                shift_row_run_exact<kRq>(src + static_cast<size_t>(iy) * kRq, 0, kRq, pad, pat, zero, m0, ol, oc, or_);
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
                    shift_row_run_exact<kRq>(src + static_cast<size_t>(iy) * kRq, 0, kRq, pad, pat, zero, m0, ol, oc,
                                             or_);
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
        if (unit.index == 0) hmx_clear_both_int8();
        const int rem_rows = std::min(kRowsPerUnit, a.out_h - unit.index * kRowsPerUnit);
        const int nt = (rem_rows * kRq + 15) / 16;
        const uint8_t * wb = w.data + a.stream_w_off;
        const uint8_t * bb = w.data + a.stream_b_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * kTilesPerUnit * kTileB;
        if constexpr (kOutCb == 1) {
            hmx_single_col_strided<9>(reinterpret_cast<const uint8_t *>(slot.data),
                                      static_cast<size_t>(kTilesPerUnit) * kTileB, wb, bb, dst, nt);
        } else {
            static_assert(kOutCb == 2);
            hmx_dual_col_strided<9>(reinterpret_cast<const uint8_t *>(slot.data),
                                    static_cast<size_t>(kTilesPerUnit) * kTileB, wb, wb + kColB, bb, bb + kBiasB, dst,
                                    dst + a.dst_cb_bytes, nt);
        }
    }
};

template <int kRowsPerUnit>
struct RowStemMidUnits {
    static int units(const RowStemMidArgs & a) { return (a.out_h + kRowsPerUnit - 1) / kRowsPerUnit; }
};

template <int kW, int kOutCb, int kRowsPerUnit, int kTilesPerUnit, class WStream>
using RowStemMidPipe = schedule::Pipeline<
    RowStemMidUses,
    schedule::Chain<
        schedule::Stage<RowStemMidPackStage<kW, kRowsPerUnit, kTilesPerUnit>, schedule::OnWorkers<0>,
                        schedule::Split<(kRowsPerUnit == 1) ? 3 : kWorkers>, schedule::Ring<2>>,
        schedule::Stage<RowStemMidHmxStage<kW, kOutCb, kRowsPerUnit, kTilesPerUnit, WStream>, schedule::OnDriver<0>>>,
    RowStemMidUnits<kRowsPerUnit>>;

// --------------------------------------------------------------------------- 4) Zero-Spill Branchless 8-Quad-Chunked vrmpy 5x5 Depthwise + 4-op vlut32 SiLU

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

// Permute-slot t4 = [cur.b2, cur.b3, nxt.b0, nxt.b1] for all 32 channels (2 permute ops, ZERO shift ops!).
[[gnu::always_inline]] inline Vector<uint8_t> make_dw_t4_perm(Vector<uint8_t> cur, Vector<uint8_t> nxt) {
    return {Q6_Vh_vshuffe_VhVh(nxt.bits, Q6_V_valign_VVI(cur.bits, cur.bits, 2))};
}

// Phase A (interior, kPc path): zero L2 spills, t4->tap0 reuse + permute-slot t4 (20 shifts instead of 40!).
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
            const Vector<uint8_t> tap1{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(prev.bits, 24), cur.bits, 8)};
            const Vector<uint8_t> tap3{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 8), nxt.bits, 24)};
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
        asm volatile("" : "+r"(w_dyn));
        const Vector<int8_t> w_col4 = w_dyn[5];
        const Vector<uint8_t> e01 = vector::interleave_even_lanes(t4_1, t4_0);
        const Vector<uint8_t> e23 = vector::interleave_even_lanes(t4_3, t4_2);
        const Vector<uint8_t> o01 = vector::interleave_odd_lanes(t4_1, t4_0);
        const Vector<uint8_t> o23 = vector::interleave_odd_lanes(t4_3, t4_2);
        const Vector<uint8_t> p0_c4 = vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
            vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p2_c4 = vector::reinterpret<uint8_t>(vector::interleave_odd_lanes(
            vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p1_c4 = vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
            vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        const Vector<uint8_t> p3_c4 = vector::reinterpret<uint8_t>(vector::interleave_odd_lanes(
            vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));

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

// Fused 1-stage software-pipelined interior DW5x5 + vlut32 SiLU:
// Overlaps quad (i-1)'s FP32 affine + vpack + vshuff + 8x vlut32 DIRECTLY inside quad i's 5-row vrmpy/shift body!
// ZERO acc_buf round-trip, ZERO L2 stack spills, ZERO serial epilogue stall chain!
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
            const Vector<uint8_t> tap1{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(prev.bits, 24), cur.bits, 8)};
            const Vector<uint8_t> tap3{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 8), nxt.bits, 24)};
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
        const Vector<uint8_t> p0_c4 = vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
            vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p2_c4 = vector::reinterpret<uint8_t>(vector::interleave_odd_lanes(
            vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p1_c4 = vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
            vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        const Vector<uint8_t> p3_c4 = vector::reinterpret<uint8_t>(vector::interleave_odd_lanes(
            vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        a0 = vector::dot_product_accumulate(a0, p0_c4, w_col4);
        a1 = vector::dot_product_accumulate(a1, p1_c4, w_col4);
        a2 = vector::dot_product_accumulate(a2, p2_c4, w_col4);
        a3 = vector::dot_product_accumulate(a3, p3_c4, w_col4);
        a0 = vector::dot_product_accumulate(a0, t4_4, w_dyn[6]);
        a1 = vector::dot_product_accumulate(a1, t4_4, w_dyn[7]);
        a2 = vector::dot_product_accumulate(a2, t4_4, w_dyn[8]);
        a3 = vector::dot_product_accumulate(a3, t4_4, w_dyn[9]);
    };

    // Prologue: accumulate quad 0 into pa0..pa3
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

    // Steady-state pipelined loop: ALL weights & pre-vshuff'd LUTs read directly from 1-cycle VTCM -> ZERO L2 spills!
#pragma clang loop unroll(disable)
    for (int i = 1; i < cnt; i++) {
        Vector<int32_t> a0 = Vector<int32_t>::zero();
        Vector<int32_t> a1 = Vector<int32_t>::zero();
        Vector<int32_t> a2 = Vector<int32_t>::zero();
        Vector<int32_t> a3 = Vector<int32_t>::zero();

        const Vector<int8_t> * w_dyn = wv;
        const uint8_t * p_dyn = pp;
        asm volatile("" : "+r"(w_dyn), "+r"(p_dyn));

        // Row 0 + prev int32 -> fp32
        const Vector<float> f0 = vector::to_float(pa0);
        const Vector<float> f1 = vector::to_float(pa1);
        const Vector<float> f2 = vector::to_float(pa2);
        const Vector<float> f3 = vector::to_float(pa3);
        do_row(r0, i, w_dyn[0], t4_0, a0, a1, a2, a3);

        // Row 1 + prev fp32 * s_pre
        const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(p_dyn + 0));
        const Vector<float> m0 = f0 * s_pre;
        const Vector<float> m1 = f1 * s_pre;
        const Vector<float> m2 = f2 * s_pre;
        const Vector<float> m3 = f3 * s_pre;
        do_row(r1, i, w_dyn[1], t4_1, a0, a1, a2, a3);

        // Row 2 + prev + b_pre
        const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(p_dyn + 128));
        const Vector<float> s0 = m0 + b_pre;
        const Vector<float> s1 = m1 + b_pre;
        const Vector<float> s2 = m2 + b_pre;
        const Vector<float> s3 = m3 + b_pre;
        do_row(r2, i, w_dyn[2], t4_2, a0, a1, a2, a3);

        // Row 3 + prev fp32 -> int32 -> u8 pack -> vshuff(vshuff)
        const Vector<int32_t> i0 = vector::truncate_to_int32(s0);
        const Vector<int32_t> i1 = vector::truncate_to_int32(s1);
        const Vector<int32_t> i2 = vector::truncate_to_int32(s2);
        const Vector<int32_t> i3 = vector::truncate_to_int32(s3);
        const HVX_Vector q0123 =
            Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(i3.bits, i2.bits), Q6_Vh_vpack_VwVw_sat(i1.bits, i0.bits));
        const HVX_Vector q_nat = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(q0123));
        do_row(r3, i, w_dyn[3], t4_3, a0, a1, a2, a3);

        // Row 4 + first half of prev vlut32 (t0/t1 already pre-vshuff'd in VTCM p_local!)
        const HVX_Vector t0 = vector::load(p_dyn + 256).bits;
        if constexpr (kMode == SiluMode::kG32U8) {
            HVX_Vector rl = Q6_Vb_vlut32_VbVbI(q_nat, t0, 0);
            rl = Q6_Vb_vlut32or_VbVbVbI(rl, q_nat, t0, 1);
            rl = Q6_Vb_vlut32or_VbVbVbI(rl, q_nat, t0, 2);
            rl = Q6_Vb_vlut32or_VbVbVbI(rl, q_nat, t0, 3);
            do_row(r4, i, w_dyn[4], t4_4, a0, a1, a2, a3);

            // Col4 + second half of prev vlut32 -> store dst[i - 1]
            const HVX_Vector t1 = vector::load(p_dyn + 384).bits;
            rl = Q6_Vb_vlut32or_VbVbVbI(rl, q_nat, t1, 4);
            rl = Q6_Vb_vlut32or_VbVbVbI(rl, q_nat, t1, 5);
            rl = Q6_Vb_vlut32or_VbVbVbI(rl, q_nat, t1, 6);
            rl = Q6_Vb_vlut32or_VbVbVbI(rl, q_nat, t1, 7);
            finish_col4(w_dyn, a0, a1, a2, a3);
            dst[i - 1] = {rl};
        } else {
            const HVX_Vector idx = Q6_Vub_vmin_VubVub(q_nat, Q6_V_vsplat_R(0x7F7F7F7F));
            HVX_Vector lo = Q6_Vb_vlut32_VbVbI(idx, t0, 0);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 1);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 2);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 3);
            do_row(r4, i, w_dyn[4], t4_4, a0, a1, a2, a3);

            const HVX_Vector t1 = vector::load(p_dyn + 384).bits;
            HVX_Vector hi = Q6_Vb_vlut32_VbVbI(idx, t1, 0);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 1);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 2);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 3);
            finish_col4(w_dyn, a0, a1, a2, a3);
            dst[i - 1] = {Q6_V_vmux_QVV(Mask::first_bytes(64).bits, lo, hi)};
        }

        pa0 = a0;
        pa1 = a1;
        pa2 = a2;
        pa3 = a3;
    }

    // Epilogue: finalize last quad (cnt - 1)
    {
        const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(pp + 0));
        const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(pp + 128));
        const HVX_Vector t0 = vector::load(pp + 256).bits;
        const HVX_Vector t1 = vector::load(pp + 384).bits;
        const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(pa0) * s_pre + b_pre);
        const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(pa1) * s_pre + b_pre);
        const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(pa2) * s_pre + b_pre);
        const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(pa3) * s_pre + b_pre);
        const HVX_Vector q0123 =
            Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(i3.bits, i2.bits), Q6_Vh_vpack_VwVw_sat(i1.bits, i0.bits));
        const HVX_Vector q_nat = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(q0123));
        if constexpr (kMode == SiluMode::kG32U8) {
            HVX_Vector r = Q6_Vb_vlut32_VbVbI(q_nat, t0, 0);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t0, 1);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t0, 2);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t0, 3);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 4);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 5);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 6);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 7);
            dst[cnt - 1] = {r};
        } else {
            const HVX_Vector idx = Q6_Vub_vmin_VubVub(q_nat, Q6_V_vsplat_R(0x7F7F7F7F));
            HVX_Vector lo = Q6_Vb_vlut32_VbVbI(idx, t0, 0);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 1);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 2);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 3);
            HVX_Vector hi = Q6_Vb_vlut32_VbVbI(idx, t1, 0);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 1);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 2);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 3);
            dst[cnt - 1] = {Q6_V_vmux_QVV(Mask::first_bytes(64).bits, lo, hi)};
        }
    }
}

// Phase A (border): handles OOB rows and left/right edge quads cleanly with zero spills.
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
                const Vector<uint8_t> prev = load_quad_clamped<kW>(rows[dy], xq - 1, pad);
                const Vector<uint8_t> cur = load_quad_clamped<kW>(rows[dy], xq, pad);
                const Vector<uint8_t> nxt = load_quad_clamped<kW>(rows[dy], xq + 1, pad);
                const Vector<uint8_t> tap0{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(prev.bits, 16), cur.bits, 16)};
                const Vector<uint8_t> tap1{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(prev.bits, 24), cur.bits, 8)};
                const Vector<uint8_t> tap3{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 8), nxt.bits, 24)};
                t4[dy] = {Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 16), nxt.bits, 16)};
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
        const Vector<uint8_t> p0_c4 = vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
            vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p2_c4 = vector::reinterpret<uint8_t>(vector::interleave_odd_lanes(
            vector::reinterpret<uint16_t>(e23), vector::reinterpret<uint16_t>(e01)));
        const Vector<uint8_t> p1_c4 = vector::reinterpret<uint8_t>(vector::interleave_even_lanes(
            vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));
        const Vector<uint8_t> p3_c4 = vector::reinterpret<uint8_t>(vector::interleave_odd_lanes(
            vector::reinterpret<uint16_t>(o23), vector::reinterpret<uint16_t>(o01)));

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

// Phase B: zero-spill FP32 -> FP16 + 4-op vlut32-sigmoid SiLU epilogue (+0.5 pre-folded in b_idx!).
[[gnu::noinline]] inline void dw5x5_silu_epilogue(const Vector<int32_t> (*__restrict acc_buf)[4], int cnt,
                                                  const uint8_t * __restrict pp, HVX_Vector t0, HVX_Vector v127,
                                                  Vector<uint8_t> * __restrict dst) {
    const Vector<float> s_idx = vector::load_unaligned(reinterpret_cast<const float *>(pp + 0));
    const Vector<float> b_idx = vector::load_unaligned(reinterpret_cast<const float *>(pp + 128));
    const Vector<float> s_out = vector::load_unaligned(reinterpret_cast<const float *>(pp + 256));
    const Vector<float> b_out = vector::load_unaligned(reinterpret_cast<const float *>(pp + 384));
    const HVX_Vector z_post_hf = vector::load_unaligned(reinterpret_cast<const _Float16 *>(pp + 512)).bits;

    for (int i = 0; i < cnt; i++) {
        const Vector<float> f0 = vector::to_float(acc_buf[i][0]);
        const Vector<float> f1 = vector::to_float(acc_buf[i][1]);
        const Vector<float> f2 = vector::to_float(acc_buf[i][2]);
        const Vector<float> f3 = vector::to_float(acc_buf[i][3]);

        const Vector<int32_t> i0 = vector::truncate_to_int32(f0 * s_idx + b_idx);
        const Vector<int32_t> i1 = vector::truncate_to_int32(f1 * s_idx + b_idx);
        const Vector<int32_t> i2 = vector::truncate_to_int32(f2 * s_idx + b_idx);
        const Vector<int32_t> i3 = vector::truncate_to_int32(f3 * s_idx + b_idx);

        const HVX_Vector idx_0123 = Q6_Vub_vmin_VubVub(
            Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(i3.bits, i2.bits), Q6_Vh_vpack_VwVw_sat(i1.bits, i0.bits)),
            v127);

        const HVX_Vector x01 = vector::to_float16(f0 * s_out + b_out, f1 * s_out + b_out).bits;
        const HVX_Vector x23 = vector::to_float16(f2 * s_out + b_out, f3 * s_out + b_out).bits;

        HVX_Vector sig = Q6_Vb_vlut32_VbVbI(idx_0123, t0, 0);
        sig = Q6_Vb_vlut32or_VbVbVbI(sig, idx_0123, t0, 1);
        sig = Q6_Vb_vlut32or_VbVbVbI(sig, idx_0123, t0, 2);
        sig = Q6_Vb_vlut32or_VbVbVbI(sig, idx_0123, t0, 3);

        const HVX_VectorPair sw = Q6_Wuh_vunpack_Vub(sig);
        const HVX_Vector y01 =
            Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x01, Q6_Vhf_vcvt_Vh(Q6_V_lo_W(sw))), z_post_hf);
        const HVX_Vector y23 =
            Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(x23, Q6_Vhf_vcvt_Vh(Q6_V_hi_W(sw))), z_post_hf);

        const HVX_Vector q0123 = Q6_Vub_vpack_VhVh_sat(Q6_Vh_vcvt_Vhf(y23), Q6_Vh_vcvt_Vhf(y01));
        dst[i] = {Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(q0123))};
    }
}

// Phase B (fast vlut32): single FP32 affine -> pack_sat -> vshuff -> 8-op vlut32 (ZERO FP16 math, ZERO spills!).
template <SiluMode kMode>
[[gnu::noinline]] inline void dw5x5_vlut_epilogue(const Vector<int32_t> (*__restrict acc_buf)[4], int cnt,
                                                  const uint8_t * __restrict pp, Vector<uint8_t> * __restrict dst) {
    static_assert(kMode == SiluMode::kG32U8 || kMode == SiluMode::kG16U7);
    const Vector<float> s_pre = vector::load(reinterpret_cast<const float *>(pp + 0));
    const Vector<float> b_pre = vector::load(reinterpret_cast<const float *>(pp + 128));
    const HVX_Vector t0 = vector::load(pp + 256).bits;
    const HVX_Vector t1 = vector::load(pp + 384).bits;
    const HVX_Vector v127 = Q6_V_vsplat_R(0x7F7F7F7F);
    const HVX_VectorPred m64 = Mask::first_bytes(64).bits;

    for (int i = 0; i < cnt; i++) {
        const Vector<int32_t> i0 = vector::truncate_to_int32(vector::to_float(acc_buf[i][0]) * s_pre + b_pre);
        const Vector<int32_t> i1 = vector::truncate_to_int32(vector::to_float(acc_buf[i][1]) * s_pre + b_pre);
        const Vector<int32_t> i2 = vector::truncate_to_int32(vector::to_float(acc_buf[i][2]) * s_pre + b_pre);
        const Vector<int32_t> i3 = vector::truncate_to_int32(vector::to_float(acc_buf[i][3]) * s_pre + b_pre);
        const HVX_Vector q0123 =
            Q6_Vub_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(i3.bits, i2.bits), Q6_Vh_vpack_VwVw_sat(i1.bits, i0.bits));
        const HVX_Vector q_nat = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(q0123));
        if constexpr (kMode == SiluMode::kG32U8) {
            HVX_Vector r = Q6_Vb_vlut32_VbVbI(q_nat, t0, 0);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t0, 1);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t0, 2);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t0, 3);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 4);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 5);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 6);
            r = Q6_Vb_vlut32or_VbVbVbI(r, q_nat, t1, 7);
            dst[i] = {r};
        } else {
            const HVX_Vector idx = Q6_Vub_vmin_VubVub(q_nat, v127);
            HVX_Vector lo = Q6_Vb_vlut32_VbVbI(idx, t0, 0);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 1);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 2);
            lo = Q6_Vb_vlut32or_VbVbVbI(lo, idx, t0, 3);
            HVX_Vector hi = Q6_Vb_vlut32_VbVbI(idx, t1, 0);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 1);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 2);
            hi = Q6_Vb_vlut32or_VbVbVbI(hi, idx, t1, 3);
            dst[i] = {Q6_V_vmux_QVV(m64, lo, hi)};
        }
    }
}

struct DwScratch : schedule::Staging<uint8_t, 6144> {};  // Per-thread VTCM: w[10] + p[5] + acc_buf[8][4]

template <int kH, int kW, int kCb, SiluMode kMode = SiluMode::kPc>
struct Dw5x5SiluStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kRq = quads_per_row(kW);
    static constexpr int kIntEnd = ((kW & 3) == 0) ? (kRq - 1) : (kRq - 2);
    static constexpr int kChunk = 8;
    static constexpr size_t kParamsCbB = (kMode == SiluMode::kPc) ? kDwParamsPcCbB : kDwParamsLutCbB;

    template <int kParts>
    static void run(const Dw5x5Uses & a, schedule::Part<kParts> part, schedule::Local<DwScratch> scratch) {
        const int total_rows = a.batch * kCb * kH;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const HVX_Vector t0 = Q6_Vb_vshuff_Vb(vector::load(kSigmoidLut128).bits);
        const HVX_Vector v127 = Q6_V_vsplat_R(0x7F7F7F7F);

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
            const int slice = fast_div<kH>(r);
            const int y_start = r - slice * kH;
            const int bi = fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kH, y_start + (r1 - r));

            if (cb != prev_cb) {
                pad = vector::load_unaligned(a.dw.pad_codes + static_cast<size_t>(cb) * 128);
                const Vector<int8_t> * wv = vector::vectors(
                    reinterpret_cast<const int8_t *>(a.dw.weights + static_cast<size_t>(cb) * kDwWeightsCbB));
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
                    pd[2] = {Q6_Vb_vshuff_Vb(pv[2].bits)};
                    pd[3] = {Q6_Vb_vshuff_Vb(pv[3].bits)};
                }
                prev_cb = cb;
            }

            const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>() + a.src_cb_off +
                                                          static_cast<size_t>(bi) * a.img_bytes +
                                                          static_cast<size_t>(cb) * a.cb_bytes);
            Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>() + a.dst_cb_off +
                                                    static_cast<size_t>(bi) * a.img_bytes +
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

template <int kH, int kW, int kCb, SiluMode kMode = SiluMode::kPc>
using Dw5x5SiluPipe = schedule::Pipeline<
    Dw5x5Uses,
    schedule::Chain<schedule::Stage<Dw5x5SiluStage<kH, kW, kCb, kMode>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneDwUnit>;

// --------------------------------------------------------------------------- 5) Residual SignedAdd (1 single unit!)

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
            const uint8_t * pp = a.add.params + static_cast<size_t>(cb) * kSignedAddParamB;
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
                pd[v + 0] = combine_u8_native_signed(pa[v + 0], pd[v + 0], ma, mb, bpos, bneg, shift);
                pd[v + 1] = combine_u8_native_signed(pa[v + 1], pd[v + 1], ma, mb, bpos, bneg, shift);
                pd[v + 2] = combine_u8_native_signed(pa[v + 2], pd[v + 2], ma, mb, bpos, bneg, shift);
                pd[v + 3] = combine_u8_native_signed(pa[v + 3], pd[v + 3], ma, mb, bpos, bneg, shift);
            }
            for (; v < hi; v++) pd[v] = combine_u8_native_signed(pa[v], pd[v], ma, mb, bpos, bneg, shift);
        }
    }
};

template <int kCb>
using ResAddPipe = schedule::Pipeline<
    ResAddUses,
    schedule::Chain<schedule::Stage<ResAddStage<kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneResAddUnit>;

// --------------------------------------------------------------------------- 6) Fast Stack-Free SPPBottleneck MaxPool 5x5 x3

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
                    if (xq == kRq - 1) m = vector::select(row_tail_valid_mask<kW>(), m, zero);
                }
                return m;
            };
            Vector<uint8_t> prev = zero;
            Vector<uint8_t> cur = vmax_col(0);
            Vector<uint8_t> * dr = dst + y * kRq;
            for (int xq = 0; xq < kRq; xq++) {
                const Vector<uint8_t> nxt = vmax_col(xq + 1);
                const Vector<uint8_t> tm2{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(prev.bits, 16), cur.bits, 16)};
                const Vector<uint8_t> tm1{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(prev.bits, 24), cur.bits, 8)};
                const Vector<uint8_t> tp1{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 8), nxt.bits, 24)};
                const Vector<uint8_t> tp2{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 16), nxt.bits, 16)};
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
            const int bi = fast_div<kCb>(u);
            const int cb = u - bi * kCb;
            const Vector<uint8_t> * s0 = vector::vectors(
                a.read<SrcPort>() + static_cast<size_t>(bi) * a.img_bytes + static_cast<size_t>(cb) * a.cb_bytes);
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

template <int kH, int kW, int kCb>
using SppMaxPoolPipe = schedule::Pipeline<
    SppPoolUses,
    schedule::Chain<schedule::Stage<SppMaxPoolStage<kH, kW, kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneSppUnit>;

// --------------------------------------------------------------------------- 7) Batched ChannelAttention + Cat (Reads FC Weights ONCE per Batch!)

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
            const int bi = fast_div<kCb>(u);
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

                // Process B in groups of up to 5 -> single pass over DDR fc_weights for B=1..5 (10 HVX accs, 0 spills!).
                for (int b0 = 0; b0 < B; b0 += 5) {
                    const int nb = std::min(5, B - b0);
                    Vector<float> a0[5] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                           Vector<float>::zero(), Vector<float>::zero()};
                    Vector<float> a1[5] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                           Vector<float>::zero(), Vector<float>::zero()};
                    const Vector<_Float16> * g0 = vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 0) * kC);
                    const Vector<_Float16> * g1 = (nb > 1) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 1) * kC) : g0;
                    const Vector<_Float16> * g2 = (nb > 2) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 2) * kC) : g0;
                    const Vector<_Float16> * g3 = (nb > 3) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 3) * kC) : g0;
                    const Vector<_Float16> * g4 = (nb > 4) ? vector::vectors(gap_vtcm + static_cast<size_t>(b0 + 4) * kC) : g0;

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
                const HVX_Vector va_lo = vector::load(al_lo[bi]).bits;
                const HVX_Vector va_hi = vector::load(al_hi[bi]).bits;
                const HVX_Vector vb_lo = vector::load(be_lo[bi]).bits;
                const HVX_Vector vb_hi = vector::load(be_hi[bi]).bits;
                const uint8_t * s_ptr =
                    (cb < kMidCb)
                        ? (a.read<SrcPort>() + static_cast<size_t>(cb) * a.cb_bytes +
                           static_cast<size_t>(bi) * a.img_bytes)
                        : (a.read<SrcBPort>() + static_cast<size_t>(cb - kMidCb) * a.cb_bytes +
                           static_cast<size_t>(bi) * a.img_bytes);
                uint8_t * d_ptr = a.write<DstPort>() + static_cast<size_t>(cb) * a.cb_bytes +
                                  static_cast<size_t>(bi) * a.img_bytes;
                const Vector<uint8_t> * __restrict src = vector::vectors(s_ptr);
                Vector<uint8_t> * __restrict dst = vector::vectors(d_ptr);
                int v = 0;
                for (; v + 1 < n_vecs; v += 2) {
                    const HVX_VectorPair w0 = Q6_Wuh_vunpack_Vub(src[v].bits);
                    const HVX_VectorPair w1 = Q6_Wuh_vunpack_Vub(src[v + 1].bits);
                    const HVX_Vector y0_lo = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w0)), va_lo), vb_lo);
                    const HVX_Vector y0_hi = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w0)), va_hi), vb_hi);
                    const HVX_Vector y1_lo = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w1)), va_lo), vb_lo);
                    const HVX_Vector y1_hi = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w1)), va_hi), vb_hi);
                    dst[v] = {Q6_Vub_vpack_VhVh_sat(Q6_Vh_vcvt_Vhf(y0_hi), Q6_Vh_vcvt_Vhf(y0_lo))};
                    dst[v + 1] = {Q6_Vub_vpack_VhVh_sat(Q6_Vh_vcvt_Vhf(y1_hi), Q6_Vh_vcvt_Vhf(y1_lo))};
                }
                if (v < n_vecs) {
                    const HVX_VectorPair w0 = Q6_Wuh_vunpack_Vub(src[v].bits);
                    const HVX_Vector y0_lo = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w0)), va_lo), vb_lo);
                    const HVX_Vector y0_hi = Q6_Vhf_vadd_VhfVhf(Q6_Vhf_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w0)), va_hi), vb_hi);
                    dst[v] = {Q6_Vub_vpack_VhVh_sat(Q6_Vh_vcvt_Vhf(y0_hi), Q6_Vh_vcvt_Vhf(y0_lo))};
                }
            }
        }
    }
};

template <int kH, int kW, int kCb>
using CaGapPipe = schedule::Pipeline<
    CaGapUses, schedule::Chain<schedule::Stage<CaGapStage<kH, kW, kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneCaUnit>;

template <int kH, int kW, int kCb, int kMaxB = 8>
using CaScalePipe = schedule::Pipeline<
    CaScaleUses,
    schedule::Chain<schedule::Stage<CaScaleStage<kH, kW, kCb, kMaxB>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneCaUnit>;

// --------------------------------------------------------------------------- 8) Nearest 2x Upsample & Cat Copy (1 single unit!)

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
            const int slice = fast_div<kInH>(r);
            const int y_start = r - slice * kInH;
            const int bi = fast_div<kCb>(slice);
            const int cb = slice - bi * kCb;
            const int y_end = std::min(kInH, y_start + (r1 - r));
            const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>() + static_cast<size_t>(cb) * a.src_cb_bytes +
                                                          static_cast<size_t>(bi) * a.src_img_bytes);
            Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>() + a.dst_cb_off +
                                                    static_cast<size_t>(cb) * a.dst_cb_bytes +
                                                    static_cast<size_t>(bi) * a.dst_img_bytes);
            for (int y = y_start; y < y_end; y++) {
                const Vector<uint8_t> * sr = src + y * kInRq;
                Vector<uint8_t> * dr0 = dst + (2 * y) * kOutRq;
                Vector<uint8_t> * dr1 = dst + (2 * y + 1) * kOutRq;
                for (int q = 0; q < kInRq; q++) {
                    const VectorPair<uint8_t> dup = vector::interleave(sr[q], sr[q]);
                    const VectorPair<uint32_t> w_ev_od = vector::deinterleave(
                        vector::reinterpret<uint32_t>(dup.high()), vector::reinterpret<uint32_t>(dup.low()));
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

template <int kInH, int kInW, int kCb>
using Upsample2xPipe = schedule::Pipeline<
    Upsample2xUses,
    schedule::Chain<schedule::Stage<Upsample2xStage<kInH, kInW, kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneUpsampleUnit>;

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

template <int kCb>
using CopyPlanesPipe = schedule::Pipeline<
    CopyPlanesUses,
    schedule::Chain<schedule::Stage<CopyPlanesStage<kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneCopyUnit>;

// --------------------------------------------------------------------------- 9) UDMA DDR <-> VTCM Transfer (kBoth)

struct DmaPlanesArgs {
    uint8_t * ddr_base = nullptr;  // [batch][cb_count][img_cb_bytes]
    int batch = 1;
    int cb_count = 0;
    size_t img_cb_bytes = 0;
    size_t vtcm_cb_bytes = 0;
    size_t vtcm_cb_off = 0;
    bool to_vtcm = true;
};

using DmaPlanesWriteUses = schedule::Placed<DmaPlanesArgs, Writes<DstPort>>;
using DmaPlanesReadUses = schedule::Placed<DmaPlanesArgs, Reads<SrcPort>>;
using DmaPlanesUpdUses = schedule::Placed<DmaPlanesArgs, Updates<DstPort>>;

struct OneDmaUnit {
    static int units(const DmaPlanesArgs &) { return 1; }
};

template <class Uses, bool kWritePort>
struct DmaPlanesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Uses & a, schedule::Local<schedule::LaneRing> ring_l) {
        runtime::DmaRing & ring = *ring_l.data;
        ring.initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        const uint32_t row_b = static_cast<uint32_t>(a.img_cb_bytes);
        const uint32_t vtcm_stride = static_cast<uint32_t>(a.vtcm_cb_bytes);
        const uint32_t ddr_stride = static_cast<uint32_t>(a.img_cb_bytes);
        const size_t ddr_img_bytes = static_cast<size_t>(a.cb_count) * a.img_cb_bytes;
        for (int bi = 0; bi < a.batch; bi++) {
            uint8_t * dp = a.ddr_base + static_cast<size_t>(bi) * ddr_img_bytes;
            if constexpr (kWritePort) {
                uint8_t * vp = a.template write<DstPort>() + a.vtcm_cb_off + static_cast<size_t>(bi) * a.img_cb_bytes;
                ring.push(vp, dp, row_b, static_cast<uint32_t>(a.cb_count), vtcm_stride, ddr_stride);
            } else {
                const uint8_t * vp =
                    a.template read<SrcPort>() + a.vtcm_cb_off + static_cast<size_t>(bi) * a.img_cb_bytes;
                ring.push(dp, vp, row_b, static_cast<uint32_t>(a.cb_count), ddr_stride, vtcm_stride);
            }
        }
        ring.drain();
    }
};

using DmaLoadPlanesPipe = schedule::Pipeline<
    DmaPlanesWriteUses,
    schedule::Chain<schedule::Stage<DmaPlanesStage<DmaPlanesWriteUses, true>, schedule::OnWorkers<0>>>,
    OneDmaUnit>;

using DmaLoadPlanesUpdPipe = schedule::Pipeline<
    DmaPlanesUpdUses,
    schedule::Chain<schedule::Stage<DmaPlanesStage<DmaPlanesUpdUses, true>, schedule::OnWorkers<0>>>,
    OneDmaUnit>;

using DmaStorePlanesPipe = schedule::Pipeline<
    DmaPlanesReadUses,
    schedule::Chain<schedule::Stage<DmaPlanesStage<DmaPlanesReadUses, false>, schedule::OnWorkers<0>>>,
    OneDmaUnit>;

}  // namespace benzene::models::cspnext
