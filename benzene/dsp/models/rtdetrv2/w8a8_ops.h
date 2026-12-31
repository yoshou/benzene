#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2::w8a8 {

namespace rtd = protocol::rtdetrv2;
namespace lin_part = rtd::w8a8_linear_part;
namespace sat_lin_part = rtd::sat_linear_part;
namespace i32_lin_part = rtd::i32_linear_part;
namespace cnn = tile::cnn_int8;
namespace fp16 = tile::fp16;
namespace i8 = tile::int8;
using vector::Vector;
using vector::VectorPair;

constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kTileB = tile::kTileBytes;
constexpr size_t kWBytes = i8::kWeightBytes;
constexpr size_t kBiasB = cnn::kBiasBlockBytes;
constexpr int kValHeadPad = 4;  // 4 zero guard tokens (128B aligned) before & after each head plane
constexpr size_t kValHeadStride = static_cast<size_t>(rtd::kMemoryTokens + 2 * kValHeadPad) * rtd::kHeadDim;

struct LinearRef {
    const uint8_t * stream;
    const float * col_scales;
    const float * bias;
    const float * inv_smooth;
};

struct SatLinearRef {
    const uint8_t * weights;
    const uint8_t * out_blocks;
    const uint8_t * aux;
};

struct I32LinearRef {
    const uint8_t * stream;
    const float * col_scales;
    const float * bias;
};

inline LinearRef linear_ref(const LayerWeights & lw, int n_pad) {
    const float * sb = lw.part<float>(lin_part::kScalesBias);
    return {lw.part<uint8_t>(lin_part::kStream), sb, sb + n_pad, lw.part<float>(lin_part::kInvSmooth)};
}

inline SatLinearRef sat_linear_ref(const LayerWeights & lw) {
    return {lw.part<uint8_t>(sat_lin_part::kWeights), lw.part<uint8_t>(sat_lin_part::kOutputBlocks),
            lw.part<uint8_t>(sat_lin_part::kAux)};
}

inline I32LinearRef i32_linear_ref(const LayerWeights & lw, int n) {
    const float * sb = lw.part<float>(i32_lin_part::kScalesBias);
    return {lw.part<uint8_t>(i32_lin_part::kStream), sb, sb + n};
}

// --------------------------------------------------------------------------- Shared HMX INT8 sat.ub Microkernels
[[gnu::always_inline]] inline schedule::Transfer contiguous_transfer(size_t offset, const void * source,
                                                                     uint32_t bytes) {
    return {offset, source, bytes, 1, bytes, bytes};
}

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

// --------------------------------------------------------------------------- HVX Vector Utilities
[[gnu::always_inline]] inline Vector<uint8_t> quant_4_prescaled_to_quad(Vector<float> q0, Vector<float> q1,
                                                                        Vector<float> q2, Vector<float> q3) {
    const Vector<float> rows[4] = {q0, q1, q2, q3};
    return i8::line_of_rows(rows);
}

[[gnu::always_inline]] inline Vector<uint8_t> quant_4_f32_to_quad(Vector<float> r0, Vector<float> r1, Vector<float> r2,
                                                                  Vector<float> r3, Vector<float> inv_s,
                                                                  Vector<float> zp_p05) {
    return quant_4_prescaled_to_quad(r0 * inv_s + zp_p05, r1 * inv_s + zp_p05, r2 * inv_s + zp_p05,
                                     r3 * inv_s + zp_p05);
}

[[gnu::always_inline]] inline void unpack_quad_to_4_f32(Vector<uint8_t> quad, Vector<float> sc, Vector<float> off,
                                                        Vector<float> out[4]) {
    const VectorPair<uint16_t> h = vector::widen(i8::unpack_saturated_quad(quad));
    const VectorPair<uint32_t> w01 = vector::widen(h.low());
    const VectorPair<uint32_t> w23 = vector::widen(h.high());
    out[0] = vector::to_float(vector::reinterpret<int32_t>(w01.low())) * sc + off;
    out[1] = vector::to_float(vector::reinterpret<int32_t>(w01.high())) * sc + off;
    out[2] = vector::to_float(vector::reinterpret<int32_t>(w23.low())) * sc + off;
    out[3] = vector::to_float(vector::reinterpret<int32_t>(w23.high())) * sc + off;
}

template <int kVecs>
[[gnu::always_inline]] inline void ln_4_rows(Vector<float> (&x)[4][kVecs], const Vector<float> * gamma,
                                             const Vector<float> * beta) {
    constexpr float kInvN = 1.0f / static_cast<float>(kVecs * 32);
    Vector<float> sums[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        Vector<float> s = x[r][0];
#pragma clang loop unroll(full)
        for (int v = 1; v < kVecs; v++) s = s + x[r][v];
        sums[r] = s;
    }
    vector::sum_to_all_lanes_batch<4>(sums);

    Vector<float> sq[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        const Vector<float> mean = sums[r] * kInvN;
        Vector<float> s2 = Vector<float>::zero();
#pragma clang loop unroll(full)
        for (int v = 0; v < kVecs; v++) {
            const Vector<float> d = x[r][v] - mean;
            x[r][v] = d;
            s2 = s2 + d * d;
        }
        sq[r] = s2;
    }
    vector::sum_to_all_lanes_batch<4>(sq);

#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) sq[r] = sq[r] * kInvN + 1e-5f;
    vector::precise_reciprocal_square_root_batch<4>(sq);

#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        const Vector<float> inv_std = sq[r];
#pragma clang loop unroll(full)
        for (int v = 0; v < kVecs; v++) {
            x[r][v] = x[r][v] * inv_std * gamma[v] + beta[v];
        }
    }
}

// --------------------------------------------------------------------------- General W8A8 Linear Pipeline
enum class InMode {
    kFp16,
    kFp16AddFp32,
    kFp16AddFp16,
    kFp16Masked,
    kFp32,
};

enum class OutMode {
    kFp16,
    kFp16Relu,
    kFp16Gelu,
    kFp16AddLn,
    kFp16Ln,
    kFp16Split2,
    kFp32,
    kFp32Trunc,
    kFp32Split2,
    kMaxScore80,
};

struct LinearArgs {
    LinearRef lin{};
    int rows = 0;
    const void * src_a = nullptr;
    const void * src_b = nullptr;
    const uint8_t * valid_mask = nullptr;
    void * dst = nullptr;
    void * dst2 = nullptr;
    const _Float16 * residual = nullptr;
    const float * ln_gamma = nullptr;
    const float * ln_beta = nullptr;
    int out_cols = 0;
    int split_cols = 0;
};

template <int kK>
struct ActTilesBuf : i8::Buffer<kK / 32> {};
// Pad each slot to 2048 B so following HMX Buffers (SumsBuf) stay strictly 2048 B aligned in VtcmLayout<128>!
struct RowScalesBuf : schedule::Buffer<float, 512> {};
template <int kN>
struct SumsBuf : i8::SumBuffer<kN / 32> {};

template <int kK, InMode kIn>
struct QuantizeLinearInput {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const LinearArgs & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<ActTilesBuf<kK>> tiles, schedule::Out<RowScalesBuf> scales) {
        static_assert(kK % 64 == 0);
        constexpr int kVecs = kK / 32;
        constexpr int kHalfVecs = kK / 64;
        const int base_quad = unit.index * 16 + part.index * 4;

        // Fast 1-pass native FP16 quantization (uses kInt8Scales + store_int8_line_pair: 0 re-reads, 0 to_float32!)
        if constexpr (kIn == InMode::kFp16 || kIn == InMode::kFp16Masked || kIn == InMode::kFp16AddFp16) {
            Vector<_Float16> is_hf[kHalfVecs];
#pragma clang loop unroll(full)
            for (int hv = 0; hv < kHalfVecs; hv++) {
                is_hf[hv] = vector::to_float16(vector::load_unaligned(a.lin.inv_smooth + 64 * hv),
                                               vector::load_unaligned(a.lin.inv_smooth + 64 * hv + 32));
            }
            const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
            const Vector<uint8_t> offset_128 = Vector<uint8_t>::splat(0x80);
            const Vector<_Float16> zero_hf = Vector<_Float16>::zero();

            for (int q = 0; q < 4; q++) {
                const int quad_idx = part.index * 4 + q;
                const int r0 = (base_quad + q) * 4;
                if (q + 1 < 4 && r0 + 4 < a.rows) {
                    vector::prefetch_to_l2(
                        static_cast<const _Float16 *>(a.src_a) + static_cast<size_t>(r0 + 4) * kK,
                        static_cast<uint32_t>(kK * sizeof(_Float16)), static_cast<uint32_t>(kK * sizeof(_Float16)), 4);
                }
                Vector<int16_t> maxima[4];
                bool valid[4];
                Vector<_Float16> xs[4][kHalfVecs];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    const int row = r0 + r;
                    maxima[r] = Vector<int16_t>::zero();
                    valid[r] = (row < a.rows) &&
                               !(kIn == InMode::kFp16Masked && a.valid_mask != nullptr && a.valid_mask[row] == 0);
                    if (!valid[r]) continue;
                    const Vector<_Float16> * pa =
                        vector::vectors(static_cast<const _Float16 *>(a.src_a) + static_cast<size_t>(row) * kK);
                    const Vector<_Float16> * pb =
                        (kIn == InMode::kFp16AddFp16)
                            ? vector::vectors(static_cast<const _Float16 *>(a.src_b) + static_cast<size_t>(row) * kK)
                            : nullptr;
#pragma clang loop unroll(full)
                    for (int hv = 0; hv < kHalfVecs; hv++) {
                        Vector<_Float16> x = pa[hv];
                        if constexpr (kIn == InMode::kFp16AddFp16) x = x + pb[hv];
                        x = x * is_hf[hv];
                        xs[r][hv] = x;
                        maxima[r] = max(maxima[r], vector::reinterpret<int16_t>(x) & magnitude);
                    }
                }
                uint16_t bits[4];
                vector::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
                Vector<_Float16> inv_hf[4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    const vector::Int8Scale s =
                        valid[r] ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
                    scales.data[quad_idx * 4 + r] = s.scale;
                    inv_hf[r] = Vector<_Float16>::splat_bits(s.inverse_bits);
                }
                uint8_t * dst_quad = reinterpret_cast<uint8_t *>(tiles.data + quad_idx);
#pragma clang loop unroll(full)
                for (int hv = 0; hv < kHalfVecs; hv++) {
                    const Vector<_Float16> z0 = valid[0] ? (xs[0][hv] * inv_hf[0]) : zero_hf;
                    const Vector<_Float16> z1 = valid[1] ? (xs[1][hv] * inv_hf[1]) : zero_hf;
                    const Vector<_Float16> z2 = valid[2] ? (xs[2][hv] * inv_hf[2]) : zero_hf;
                    const Vector<_Float16> z3 = valid[3] ? (xs[3][hv] * inv_hf[3]) : zero_hf;
                    vector::store_int8_line_pair(z0, z1, z2, z3, offset_128, dst_quad, hv);
                }
            }
            return;
        }

        const Vector<float> zero = Vector<float>::zero();
        const Vector<float> lo = Vector<float>::splat(-127.0f);
        const Vector<float> hi = Vector<float>::splat(127.0f);

        auto load_vec = [&](int row, int v) __attribute__((always_inline)) -> Vector<float> {
            if (row >= a.rows) return zero;
            if constexpr (kIn == InMode::kFp32) {
                return vector::load_unaligned(static_cast<const float *>(a.src_a) + static_cast<size_t>(row) * kK +
                                              32 * v);
            } else {
                const auto * pa = static_cast<const _Float16 *>(a.src_a) + static_cast<size_t>(row) * kK;
                const VectorPair<float> fa = vector::to_float32(vector::vectors(pa)[v >> 1]);
                Vector<float> x = (v & 1) ? fa.high() : fa.low();
                if constexpr (kIn == InMode::kFp16AddFp32) {
                    const auto * pb = static_cast<const float *>(a.src_b) + static_cast<size_t>(row) * kK;
                    x = x + vector::load_unaligned(pb + 32 * v);
                }
                return x;
            }
        };

        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int r0 = (base_quad + q) * 4;
            Vector<int32_t> vmax[4] = {Vector<int32_t>::zero(), Vector<int32_t>::zero(), Vector<int32_t>::zero(),
                                       Vector<int32_t>::zero()};

            for (int v = 0; v < kVecs; v++) {
                const Vector<float> is = vector::load_unaligned(a.lin.inv_smooth + 32 * v);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    const Vector<float> x = load_vec(r0 + r, v) * is;
                    vmax[r] = max(vmax[r], vector::reinterpret<int32_t>(vector::absolute(x)));
                }
            }

            Vector<float> inv[4];
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
                const float amax =
                    (r0 + r < a.rows) ? vector::horizontal_max_nonnegative(vector::reinterpret<float>(vmax[r])) : 0.0f;
                const float sc = amax * (1.0f / 127.0f);
                scales.data[quad_idx * 4 + r] = sc;
                inv[r] = Vector<float>::splat(sc > 0.0f ? (1.0f / sc) : 0.0f);
            }

            for (int v = 0; v < kVecs; v++) {
                const Vector<float> is = vector::load_unaligned(a.lin.inv_smooth + 32 * v);
                Vector<float> y[4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    y[r] = min(max(load_vec(r0 + r, v) * is * inv[r], lo), hi);
                }
                tiles.data[v * kVecsPerTile + quad_idx] = vector::int8_activation_line(y[0], y[1], y[2], y[3]);
            }
        }
    }
};

template <int kK, int kN>
struct MultiplyLinear {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = kN / 32;
    struct DeepWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(kBlocks + 1) / 2 * 2 * i8::column_block_bytes<kK>(),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const LinearArgs &) { return kBlocks; }
        static schedule::Transfer transfer(const LinearArgs & a, int block) {
            return i8::deep_transfer<kK>(a.lin.stream, block);
        }
    };

    static void run(schedule::Unit unit, schedule::In<ActTilesBuf<kK>> tiles, schedule::Resident<DeepWeights> weights,
                    schedule::Out<SumsBuf<kN>> sums) {
        tile::clear_integer_accumulator();
        if (unit.index != 0) {
            i8::multiply_deep<kK>(tiles.data, weights.data, 0, kBlocks, sums.data);
            return;
        }
        for (int block = 0; block < kBlocks; block += 2) {
            const int count = (kBlocks - block < 2) ? (kBlocks - block) : 2;
            weights.wait(block + count - 1);
            i8::multiply_deep<kK>(tiles.data, weights.data, block, count,
                                  sums.data + static_cast<size_t>(block) * i8::kSumVectors);
        }
    }
};

template <int kN, OutMode kOut>
struct WriteLinearOutput {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlocks = kN / 32;

    template <int kParts>
    static void run(const LinearArgs & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<SumsBuf<kN>> sums, schedule::In<RowScalesBuf> scales) {
        const int base_quad = unit.index * 16 + part.index * 4;
        const Vector<float> zero = Vector<float>::zero();

        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int r0 = (base_quad + q) * 4;
            if (r0 >= a.rows) return;
            const float * rsc = scales.data + quad_idx * 4;

            if constexpr (kOut == OutMode::kFp16AddLn || kOut == OutMode::kFp16Ln) {
                static_assert(kBlocks == 8, "LN output expects hidden=256");
                Vector<float> x[4][8];
                Vector<float> vg[8], vb[8];
#pragma clang loop unroll(full)
                for (int b = 0; b < 8; b++) {
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b),
                                    vector::load_unaligned(a.lin.bias + 32 * b), rows);
                    vg[b] = vector::load_unaligned(a.ln_gamma + 32 * b);
                    vb[b] = vector::load_unaligned(a.ln_beta + 32 * b);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) x[r][b] = rows[r];
                }
                if constexpr (kOut == OutMode::kFp16AddLn) {
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) continue;
                        const Vector<_Float16> * res =
                            vector::vectors(a.residual + static_cast<size_t>(r0 + r) * kN);
#pragma clang loop unroll(full)
                        for (int h = 0; h < 4; h++) {
                            const VectorPair<float> fr = vector::to_float32(res[h]);
                            x[r][2 * h + 0] = x[r][2 * h + 0] + fr.low();
                            x[r][2 * h + 1] = x[r][2 * h + 1] + fr.high();
                        }
                    }
                }
                ln_4_rows<8>(x, vg, vb);
                auto * dst = static_cast<_Float16 *>(a.dst);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    if (r0 + r >= a.rows) break;
                    Vector<_Float16> * out = vector::vectors(dst + static_cast<size_t>(r0 + r) * kN);
#pragma clang loop unroll(full)
                    for (int h = 0; h < 4; h++) {
                        out[h] = vector::to_float16(x[r][2 * h + 0], x[r][2 * h + 1]);
                    }
                }
            } else if constexpr (kOut == OutMode::kFp16 || kOut == OutMode::kFp16Relu || kOut == OutMode::kFp16Gelu) {
                static_assert(kBlocks % 2 == 0);
                auto * dst = static_cast<_Float16 *>(a.dst);
                for (int h = 0; h < kBlocks / 2; h++) {
                    const int b0 = 2 * h;
                    const int b1 = 2 * h + 1;
                    Vector<float> v0[4], v1[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b0) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b0),
                                    vector::load_unaligned(a.lin.bias + 32 * b0), v0);
                    i8::quad_values(sums.data + static_cast<size_t>(b1) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b1),
                                    vector::load_unaligned(a.lin.bias + 32 * b1), v1);
                    if constexpr (kOut == OutMode::kFp16Relu) {
#pragma clang loop unroll(full)
                        for (int r = 0; r < 4; r++) {
                            v0[r] = max(v0[r], zero);
                            v1[r] = max(v1[r], zero);
                        }
                    } else if constexpr (kOut == OutMode::kFp16Gelu) {
                        vector::gelu_erf_batch<4>(v0);
                        vector::gelu_erf_batch<4>(v1);
                    }
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::vectors(dst + static_cast<size_t>(r0 + r) * kN)[h] = vector::to_float16(v0[r], v1[r]);
                    }
                }
            } else if constexpr (kOut == OutMode::kFp16Split2) {
                static_assert(kBlocks % 4 == 0);
                constexpr int kHalfBlocks = kBlocks / 2;
                constexpr int kHalfN = kN / 2;
                auto * dst1 = static_cast<_Float16 *>(a.dst);
                auto * dst2 = static_cast<_Float16 *>(a.dst2);
                for (int h = 0; h < kHalfBlocks / 2; h++) {
                    const int b0 = 2 * h;
                    const int b1 = 2 * h + 1;
                    Vector<float> v0[4], v1[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b0) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b0),
                                    vector::load_unaligned(a.lin.bias + 32 * b0), v0);
                    i8::quad_values(sums.data + static_cast<size_t>(b1) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b1),
                                    vector::load_unaligned(a.lin.bias + 32 * b1), v1);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::vectors(dst1 + static_cast<size_t>(r0 + r) * kHalfN)[h] =
                            vector::to_float16(v0[r], v1[r]);
                    }
                }
                for (int h = 0; h < kHalfBlocks / 2; h++) {
                    const int b0 = kHalfBlocks + 2 * h;
                    const int b1 = kHalfBlocks + 2 * h + 1;
                    Vector<float> v0[4], v1[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b0) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b0),
                                    vector::load_unaligned(a.lin.bias + 32 * b0), v0);
                    i8::quad_values(sums.data + static_cast<size_t>(b1) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b1),
                                    vector::load_unaligned(a.lin.bias + 32 * b1), v1);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::vectors(dst2 + static_cast<size_t>(r0 + r) * kHalfN)[h] =
                            vector::to_float16(v0[r], v1[r]);
                    }
                }
            } else if constexpr (kOut == OutMode::kFp32) {
                auto * dst = static_cast<float *>(a.dst);
                for (int b = 0; b < kBlocks; b++) {
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b),
                                    vector::load_unaligned(a.lin.bias + 32 * b), rows);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::store_unaligned(dst + static_cast<size_t>(r0 + r) * kN + 32 * b, rows[r]);
                    }
                }
            } else if constexpr (kOut == OutMode::kFp32Split2) {
                auto * dst1 = static_cast<float *>(a.dst);
                auto * dst2 = static_cast<float *>(a.dst2);
                const int split_blocks = a.split_cols / 32;
                const int cols2 = kN - a.split_cols;
                for (int b = 0; b < split_blocks; b++) {
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b),
                                    vector::load_unaligned(a.lin.bias + 32 * b), rows);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::store_unaligned(dst1 + static_cast<size_t>(r0 + r) * a.split_cols + 32 * b, rows[r]);
                    }
                }
                for (int b = split_blocks; b < kBlocks; b++) {
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b),
                                    vector::load_unaligned(a.lin.bias + 32 * b), rows);
                    const int c2 = 32 * (b - split_blocks);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::store_unaligned(dst2 + static_cast<size_t>(r0 + r) * cols2 + c2, rows[r]);
                    }
                }
            } else if constexpr (kOut == OutMode::kFp32Trunc) {
                auto * dst = static_cast<float *>(a.dst);
                const int cols = a.out_cols;
                alignas(128) float tail[32];
                for (int b = 0; b < kBlocks; b++) {
                    const int c0 = 32 * b;
                    if (c0 >= cols) break;
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + c0),
                                    vector::load_unaligned(a.lin.bias + c0), rows);
                    if (c0 + 32 <= cols) {
#pragma clang loop unroll(full)
                        for (int r = 0; r < 4; r++) {
                            if (r0 + r >= a.rows) break;
                            vector::store_unaligned(dst + static_cast<size_t>(r0 + r) * cols + c0, rows[r]);
                        }
                    } else {
                        const int rem = cols - c0;
                        for (int r = 0; r < 4; r++) {
                            if (r0 + r >= a.rows) break;
                            vector::store(tail, rows[r]);
                            std::memcpy(dst + static_cast<size_t>(r0 + r) * cols + c0, tail,
                                        static_cast<size_t>(rem) * sizeof(float));
                        }
                    }
                }
            } else if constexpr (kOut == OutMode::kMaxScore80) {
                static_assert(kBlocks == 3, "kMaxScore80 expects N_pad=96 (80 classes)");
                auto * dst = static_cast<float *>(a.dst);
                Vector<float> v0[4], v1[4], v2[4];
                i8::quad_values(sums.data + 0 * i8::kSumVectors, quad_idx, rsc,
                                vector::load_unaligned(a.lin.col_scales + 0), vector::load_unaligned(a.lin.bias + 0), v0);
                i8::quad_values(sums.data + 1 * i8::kSumVectors, quad_idx, rsc,
                                vector::load_unaligned(a.lin.col_scales + 32), vector::load_unaligned(a.lin.bias + 32), v1);
                i8::quad_values(sums.data + 2 * i8::kSumVectors, quad_idx, rsc,
                                vector::load_unaligned(a.lin.col_scales + 64), vector::load_unaligned(a.lin.bias + 64), v2);
                const vector::Mask m16 = vector::Mask::first_bytes(64);
                const Vector<float> neg_inf = Vector<float>::splat(-1e30f);
                Vector<float> best[4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    best[r] = vector::max_to_all_lanes(max(max(v0[r], v1[r]), vector::select(m16, v2[r], neg_inf)));
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    const int row = r0 + r;
                    if (row >= a.rows) break;
                    dst[row] = (a.valid_mask != nullptr && a.valid_mask[row] == 0) ? -1e9f : vector::extract_lane(best[r], 0);
                }
            }
        }
    }
};

struct LinearUnits {
    static constexpr int units(const LinearArgs & a) { return (a.rows + 63) / 64; }
};

template <int kK, int kN, InMode kIn, OutMode kOut>
using W8A8LinearPipe = schedule::Pipeline<
    LinearArgs,
    schedule::Chain<schedule::Stage<QuantizeLinearInput<kK, kIn>, schedule::OnWorkers<0>, schedule::Split<4>,
                                    schedule::Ring<2>>,
                    schedule::Stage<MultiplyLinear<kK, kN>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<WriteLinearOutput<kN, kOut>, schedule::OnWorkers<1>, schedule::Split<4>>>,
    LinearUnits>;

// --------------------------------------------------------------------------- Static INT8 -> INT32 Slice Linear Pipeline
// Reads native-tile uint8 directly from VTCM (zero input quant!), produces exact FP32->LN->FP16 (zero output quant!).
enum class StaticI32Out {
    kFp16Ln,
    kFp16AddLn,
};

struct StaticI32Args {
    I32LinearRef lin{};
    const uint8_t * src_u8 = nullptr;  // [kK/32][tiles][2048 B] in VTCM
    size_t src_plane_bytes = 0;
    int rows = 0;
    int tiles = 0;
    _Float16 * dst = nullptr;
    const _Float16 * residual = nullptr;  // may alias dst for in-place Add+LN
    const float * ln_gamma = nullptr;
    const float * ln_beta = nullptr;
};

template <int kK, int kN>
struct StaticI32Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kKT = kK / 32;
    static constexpr int kBlocks = kN / 32;
    struct DeepWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(kBlocks + 1) / 2 * 2 * i8::column_block_bytes<kK>(),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const StaticI32Args &) { return kBlocks; }
        static schedule::Transfer transfer(const StaticI32Args & a, int block) {
            return i8::deep_transfer<kK>(a.lin.stream, block);
        }
    };

    static void run(const StaticI32Args & a, schedule::Unit unit, schedule::Resident<DeepWeights> weights,
                    schedule::Out<SumsBuf<kN>> sums) {
        const uint8_t * act0 = a.src_u8 + static_cast<size_t>(unit.index) * kTileB;
        for (int b = 0; b < kBlocks; b++) {
            if (unit.index == 0) weights.wait(b);
            const uint8_t * w = weights.data + static_cast<size_t>(b / 2) * 2 * i8::column_block_bytes<kK>() +
                                static_cast<size_t>(b % 2) * kWBytes;
            tile::clear_integer_accumulator();
            for (int k = 0; k < kKT; k++) {
                tile::multiply_uint8_int8_deep_weights(act0 + static_cast<size_t>(k) * a.src_plane_bytes,
                                                       w + static_cast<size_t>(k) * 2 * kWBytes, kTileB - 1);
            }
            i8::store_int32_as_uint8_slices(sums.data + static_cast<size_t>(b) * i8::kSumVectors,
                                            w + static_cast<size_t>(kKT) * 2 * kWBytes);
        }
    }
};

template <int kN, StaticI32Out kOut>
struct StaticI32Write {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlocks = kN / 32;

    template <int kParts>
    static void run(const StaticI32Args & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<SumsBuf<kN>> sums) {
        static_assert(kBlocks == 8, "StaticI32Write LN expects N=256");
        const int base_quad = unit.index * 16 + part.index * 4;
        Vector<float> sc[8], bi[8], vg[8], vb[8];
#pragma clang loop unroll(full)
        for (int b = 0; b < 8; b++) {
            sc[b] = vector::load_unaligned(a.lin.col_scales + 32 * b);
            bi[b] = vector::load_unaligned(a.lin.bias + 32 * b);
            vg[b] = vector::load_unaligned(a.ln_gamma + 32 * b);
            vb[b] = vector::load_unaligned(a.ln_beta + 32 * b);
        }
        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int r0 = (base_quad + q) * 4;
            if (r0 >= a.rows) return;
            Vector<float> x[4][8];
#pragma clang loop unroll(full)
            for (int b = 0; b < 8; b++) {
                Vector<int32_t> isum[4];
                i8::load_int32_row_quad(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, isum);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) x[r][b] = vector::to_float(isum[r]) * sc[b] + bi[b];
            }
            if constexpr (kOut == StaticI32Out::kFp16AddLn) {
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    if (r0 + r >= a.rows) continue;
                    const Vector<_Float16> * res = vector::vectors(a.residual + static_cast<size_t>(r0 + r) * kN);
#pragma clang loop unroll(full)
                    for (int h = 0; h < 4; h++) {
                        const VectorPair<float> fr = vector::to_float32(res[h]);
                        x[r][2 * h + 0] = x[r][2 * h + 0] + fr.low();
                        x[r][2 * h + 1] = x[r][2 * h + 1] + fr.high();
                    }
                }
            }
            ln_4_rows<8>(x, vg, vb);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
                if (r0 + r >= a.rows) break;
                Vector<_Float16> * out = vector::vectors(a.dst + static_cast<size_t>(r0 + r) * kN);
#pragma clang loop unroll(full)
                for (int h = 0; h < 4; h++) {
                    out[h] = vector::to_float16(x[r][2 * h + 0], x[r][2 * h + 1]);
                }
            }
        }
    }
};

struct StaticI32Units {
    static constexpr int units(const StaticI32Args & a) { return a.tiles; }
};

template <int kK, int kN, StaticI32Out kOut>
using StaticI32LinearPipe = schedule::Pipeline<
    StaticI32Args,
    schedule::Chain<schedule::Stage<StaticI32Hmx<kK, kN>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<StaticI32Write<kN, kOut>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    StaticI32Units>;

// --------------------------------------------------------------------------- FP16 Self-Attention (8 heads x head_dim 32)
struct SelfAttnArgs {
    const _Float16 * q;
    const _Float16 * k;
    const _Float16 * v;
    _Float16 * out;
    int tokens;
    int blocks;  // ceil(tokens / 32)
};

template <int kMaxBlocks>
struct AttnKTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(rtd::kHeads) * kMaxBlocks * kTileB; }
};
template <int kMaxBlocks>
struct AttnVTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(rtd::kHeads) * kMaxBlocks * kTileB; }
};

template <int kMaxBlocks>
using PackKvUses = schedule::Placed<SelfAttnArgs, schedule::Writes<AttnKTiles<kMaxBlocks>>,
                                    schedule::Writes<AttnVTiles<kMaxBlocks>>>;

template <int kMaxBlocks>
using SelfAttnUses = schedule::Placed<SelfAttnArgs, schedule::Reads<AttnKTiles<kMaxBlocks>>,
                                      schedule::Reads<AttnVTiles<kMaxBlocks>>>;

template <int kMaxBlocks>
struct PackKvStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const PackKvUses<kMaxBlocks> & a, schedule::Unit unit) {
        const int pair = unit.index / a.blocks;
        const int block = unit.index - pair * a.blocks;
        const int h0 = 2 * pair;
        const int h1 = 2 * pair + 1;
        const int t0 = 32 * block;
        const Vector<_Float16> zero = Vector<_Float16>::zero();

        auto * k_all = vector::vectors(reinterpret_cast<_Float16 *>(a.template write<AttnKTiles<kMaxBlocks>>()));
        auto * v_all = vector::vectors(reinterpret_cast<_Float16 *>(a.template write<AttnVTiles<kMaxBlocks>>()));

        Vector<_Float16> * k0 = k_all + (static_cast<size_t>(h0) * kMaxBlocks + block) * kVecsPerTile;
        Vector<_Float16> * k1 = k_all + (static_cast<size_t>(h1) * kMaxBlocks + block) * kVecsPerTile;
        for (int line = 0; line < 16; line++) {
            const int r_even = t0 + 2 * line;
            const int r_odd = t0 + 2 * line + 1;
            const Vector<_Float16> ev =
                (r_even < a.tokens) ? vector::vectors(a.k + static_cast<size_t>(r_even) * rtd::kHidden)[pair] : zero;
            const Vector<_Float16> od =
                (r_odd < a.tokens) ? vector::vectors(a.k + static_cast<size_t>(r_odd) * rtd::kHidden)[pair] : zero;
            const VectorPair<_Float16> p = fp16::lines_of_rows(ev, od);
            k0[line] = p.low();
            k1[line] = p.high();
        }

        fp16::Words v_words[32];
        for (int r = 0; r < 32; r++) {
            const int row = t0 + r;
            v_words[r] =
                (row < a.tokens)
                    ? vector::reinterpret<uint32_t>(vector::vectors(a.v + static_cast<size_t>(row) * rtd::kHidden)[pair])
                    : fp16::Words::zero();
        }
        Vector<_Float16> * v0 = v_all + (static_cast<size_t>(h0) * kMaxBlocks + block) * kVecsPerTile;
        Vector<_Float16> * v1 = v_all + (static_cast<size_t>(h1) * kMaxBlocks + block) * kVecsPerTile;
        fp16::transpose_rows(v_words, v0, v1);
    }
};

struct PairBlockUnits {
    static constexpr int units(const SelfAttnArgs & a) { return 4 * a.blocks; }
};

template <int kMaxBlocks>
using PackKvPipe =
    schedule::Pipeline<PackKvUses<kMaxBlocks>, schedule::Chain<schedule::Stage<PackKvStage<kMaxBlocks>, schedule::OnWorkers<0>>>,
                       PairBlockUnits>;

struct AttnQSlot : fp16::Buffer<4> {};
template <int kMaxBlocks>
struct AttnScoreSlot : fp16::Buffer<2 * kMaxBlocks> {};
template <int kMaxBlocks>
struct AttnProbSlot : fp16::Buffer<2 * (kMaxBlocks + 1)> {};
struct AttnOutSlot : fp16::Buffer<2> {};

template <int kMaxBlocks>
struct AttnPackQ {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const SelfAttnUses<kMaxBlocks> & a, schedule::Unit unit, schedule::Out<AttnQSlot> q_slot) {
        const int pair = unit.index / a.blocks;
        const int block = unit.index - pair * a.blocks;
        const int t0 = 32 * block;
        fp16::Words q_words[32];
        for (int r = 0; r < 32; r++) {
            const int row = t0 + r;
            q_words[r] =
                (row < a.tokens)
                    ? vector::reinterpret<uint32_t>(vector::vectors(a.q + static_cast<size_t>(row) * rtd::kHidden)[pair])
                    : fp16::Words::zero();
        }
        fp16::transpose_rows(q_words, q_slot.data + 0 * kVecsPerTile, q_slot.data + 2 * kVecsPerTile);
        tile::attention::write_score_block(q_slot.data + 1 * kVecsPerTile, rtd::kHeadDim);
        tile::attention::write_score_block(q_slot.data + 3 * kVecsPerTile, rtd::kHeadDim);
    }
};

template <int kMaxBlocks>
struct AttnScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const SelfAttnUses<kMaxBlocks> & a, schedule::Unit unit, schedule::In<AttnQSlot> q_slot,
                    schedule::Out<AttnScoreSlot<kMaxBlocks>> scores) {
        const int pair = unit.index / a.blocks;
        const auto * k_all = vector::vectors(reinterpret_cast<const _Float16 *>(a.template read<AttnKTiles<kMaxBlocks>>()));
        tile::clear_fp16_accumulator();
        for (int sub = 0; sub < 2; sub++) {
            const int head = 2 * pair + sub;
            tile::attention::multiply_keys(k_all + static_cast<size_t>(head) * kMaxBlocks * kVecsPerTile,
                                           q_slot.data + static_cast<size_t>(sub) * 2 * kVecsPerTile, 1, a.blocks,
                                           scores.data + static_cast<size_t>(sub) * kMaxBlocks * kVecsPerTile);
        }
    }
};

template <int kMaxBlocks>
struct AttnSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const SelfAttnUses<kMaxBlocks> & a, schedule::In<AttnScoreSlot<kMaxBlocks>> scores,
                    schedule::Out<AttnProbSlot<kMaxBlocks>> probs) {
        for (int sub = 0; sub < 2; sub++) {
            tile::attention::softmax(scores.data + static_cast<size_t>(sub) * kMaxBlocks * kVecsPerTile, a.tokens,
                                     probs.data + static_cast<size_t>(sub) * (kMaxBlocks + 1) * kVecsPerTile);
        }
    }
};

template <int kMaxBlocks>
struct AttnValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const SelfAttnUses<kMaxBlocks> & a, schedule::Unit unit,
                    schedule::In<AttnProbSlot<kMaxBlocks>> probs, schedule::Out<AttnOutSlot> out_slot) {
        const int pair = unit.index / a.blocks;
        const auto * v_all = vector::vectors(reinterpret_cast<const _Float16 *>(a.template read<AttnVTiles<kMaxBlocks>>()));
        tile::clear_fp16_accumulator();
        for (int sub = 0; sub < 2; sub++) {
            const int head = 2 * pair + sub;
            tile::attention::multiply_values(v_all + static_cast<size_t>(head) * kMaxBlocks * kVecsPerTile,
                                             static_cast<size_t>(a.blocks) * kVecsPerTile,
                                             probs.data + static_cast<size_t>(sub) * (kMaxBlocks + 1) * kVecsPerTile, 1,
                                             a.blocks, out_slot.data + static_cast<size_t>(sub) * kVecsPerTile);
        }
    }
};

template <int kMaxBlocks>
struct AttnUnpackOut {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const SelfAttnUses<kMaxBlocks> & a, schedule::Unit unit, schedule::In<AttnOutSlot> out_slot) {
        const int pair = unit.index / a.blocks;
        const int block = unit.index - pair * a.blocks;
        const int t0 = 32 * block;
        fp16::Words rows[32];
        fp16::untranspose_rows(out_slot.data + 0 * kVecsPerTile, out_slot.data + 1 * kVecsPerTile, rows);
        const int valid = (a.tokens - t0 < 32) ? (a.tokens - t0) : 32;
        for (int r = 0; r < valid; r++) {
            vector::vectors(a.out + static_cast<size_t>(t0 + r) * rtd::kHidden)[pair] =
                vector::reinterpret<_Float16>(rows[r]);
        }
    }
};

template <int kMaxBlocks>
using SelfAttnCorePipe = schedule::Pipeline<
    SelfAttnUses<kMaxBlocks>,
    schedule::Chain<schedule::Stage<AttnPackQ<kMaxBlocks>, schedule::OnWorkers<0>, schedule::Ring<2>>,
                    schedule::Stage<AttnScores<kMaxBlocks>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<AttnSoftmax<kMaxBlocks>, schedule::OnWorkers<1>, schedule::Ring<2>>,
                    schedule::Stage<AttnValues<kMaxBlocks>, schedule::OnDriver<1>, schedule::Ring<2>>,
                    schedule::Stage<AttnUnpackOut<kMaxBlocks>, schedule::OnWorkers<2>>>,
    PairBlockUnits>;

}  // namespace benzene::models::rtdetrv2::w8a8
