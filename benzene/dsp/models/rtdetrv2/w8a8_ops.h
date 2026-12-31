#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/attention.h"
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
namespace fp16 = tile::fp16;
namespace i8 = tile::int8;
using vector::Vector;
using vector::VectorPair;

constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kTileB = tile::kTileBytes;

struct LinearRef {
    const uint8_t * stream;
    const float * col_scales;
    const float * bias;
    const float * inv_smooth;
};

inline LinearRef linear_ref(const LayerWeights & lw, int n_pad) {
    const float * sb = lw.part<float>(lin_part::kScalesBias);
    return {lw.part<uint8_t>(lin_part::kStream), sb, sb + n_pad, lw.part<float>(lin_part::kInvSmooth)};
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

[[gnu::always_inline]] inline void silu_batch4(Vector<float> x[4]) {
    Vector<float> t[4], d[4], inv[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        t[r] = vector::exp2_softmax(vector::minus_absolute(x[r]) * vector::math_constants::kLog2E);
        d[r] = t[r] + 1.0f;
        inv[r] = vector::reinterpret<float>(0x7EF311C3 - vector::reinterpret<int32_t>(d[r]));
    }
    // 2 Newton steps on d in [1, 2] -> < 1e-6 rel error (4000x finer than uint8)
#pragma clang loop unroll(full)
    for (int step = 0; step < 2; step++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) inv[r] = inv[r] * (2.0f - d[r] * inv[r]);
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        const Vector<float> sig = vector::select(vector::sign_bit_set(x[r]), t[r] * inv[r], inv[r]);
        x[r] = x[r] * sig;
    }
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
    kFp32,
    kFp32Trunc,
    kMaxScore80,
    kQuantU8,
};

struct LinearArgs {
    LinearRef lin{};
    int rows = 0;
    const void * src_a = nullptr;
    const void * src_b = nullptr;
    const uint8_t * valid_mask = nullptr;
    void * dst = nullptr;
    const _Float16 * residual = nullptr;
    const float * ln_gamma = nullptr;
    const float * ln_beta = nullptr;
    const float * quant_inv = nullptr;
    const float * quant_zp = nullptr;
    int out_cols = 0;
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

        // Fast 1-pass native FP16 quantization (uses kInt8Scales + store_int8_line_pair: 0 DDR re-reads, 0 to_float32!)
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
            if constexpr (kIn == InMode::kFp16Masked) {
                if (a.valid_mask != nullptr && a.valid_mask[row] == 0) return zero;
            }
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
                } else if constexpr (kIn == InMode::kFp16AddFp16) {
                    const auto * pb = static_cast<const _Float16 *>(a.src_b) + static_cast<size_t>(row) * kK;
                    const VectorPair<float> fb = vector::to_float32(vector::vectors(pb)[v >> 1]);
                    x = x + ((v & 1) ? fb.high() : fb.low());
                }
                return x;
            }
        };

        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int r0 = (base_quad + q) * 4;
            Vector<int32_t> vmax[4] = {Vector<int32_t>::zero(), Vector<int32_t>::zero(), Vector<int32_t>::zero(),
                                       Vector<int32_t>::zero()};

            if constexpr (kIn != InMode::kFp32) {
                for (int hv = 0; hv < kHalfVecs; hv++) {
                    const int v0 = 2 * hv;
                    const int v1 = 2 * hv + 1;
                    const Vector<float> is0 = vector::load_unaligned(a.lin.inv_smooth + 32 * v0);
                    const Vector<float> is1 = vector::load_unaligned(a.lin.inv_smooth + 32 * v1);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        const int row = r0 + r;
                        if (row >= a.rows) continue;
                        if constexpr (kIn == InMode::kFp16Masked) {
                            if (a.valid_mask != nullptr && a.valid_mask[row] == 0) continue;
                        }
                        const auto * pa = static_cast<const _Float16 *>(a.src_a) + static_cast<size_t>(row) * kK;
                        const VectorPair<float> fa = vector::to_float32(vector::vectors(pa)[hv]);
                        Vector<float> x0 = fa.low();
                        Vector<float> x1 = fa.high();
                        if constexpr (kIn == InMode::kFp16AddFp32) {
                            const auto * pb = static_cast<const float *>(a.src_b) + static_cast<size_t>(row) * kK;
                            x0 = x0 + vector::load_unaligned(pb + 32 * v0);
                            x1 = x1 + vector::load_unaligned(pb + 32 * v1);
                        } else if constexpr (kIn == InMode::kFp16AddFp16) {
                            const auto * pb = static_cast<const _Float16 *>(a.src_b) + static_cast<size_t>(row) * kK;
                            const VectorPair<float> fb = vector::to_float32(vector::vectors(pb)[hv]);
                            x0 = x0 + fb.low();
                            x1 = x1 + fb.high();
                        }
                        vmax[r] = max(vmax[r], vector::reinterpret<int32_t>(vector::absolute(x0 * is0)));
                        vmax[r] = max(vmax[r], vector::reinterpret<int32_t>(vector::absolute(x1 * is1)));
                    }
                }
            } else {
                for (int v = 0; v < kVecs; v++) {
                    const Vector<float> is = vector::load_unaligned(a.lin.inv_smooth + 32 * v);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        const Vector<float> x = load_vec(r0 + r, v) * is;
                        vmax[r] = max(vmax[r], vector::reinterpret<int32_t>(vector::absolute(x)));
                    }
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

            if constexpr (kIn != InMode::kFp32) {
                for (int hv = 0; hv < kHalfVecs; hv++) {
                    const int v0 = 2 * hv;
                    const int v1 = 2 * hv + 1;
                    const Vector<float> is0 = vector::load_unaligned(a.lin.inv_smooth + 32 * v0);
                    const Vector<float> is1 = vector::load_unaligned(a.lin.inv_smooth + 32 * v1);
                    Vector<float> y0[4], y1[4];
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        const int row = r0 + r;
                        if (row >= a.rows || (kIn == InMode::kFp16Masked && a.valid_mask != nullptr && a.valid_mask[row] == 0)) {
                            y0[r] = zero;
                            y1[r] = zero;
                            continue;
                        }
                        const auto * pa = static_cast<const _Float16 *>(a.src_a) + static_cast<size_t>(row) * kK;
                        const VectorPair<float> fa = vector::to_float32(vector::vectors(pa)[hv]);
                        Vector<float> x0 = fa.low();
                        Vector<float> x1 = fa.high();
                        if constexpr (kIn == InMode::kFp16AddFp32) {
                            const auto * pb = static_cast<const float *>(a.src_b) + static_cast<size_t>(row) * kK;
                            x0 = x0 + vector::load_unaligned(pb + 32 * v0);
                            x1 = x1 + vector::load_unaligned(pb + 32 * v1);
                        } else if constexpr (kIn == InMode::kFp16AddFp16) {
                            const auto * pb = static_cast<const _Float16 *>(a.src_b) + static_cast<size_t>(row) * kK;
                            const VectorPair<float> fb = vector::to_float32(vector::vectors(pb)[hv]);
                            x0 = x0 + fb.low();
                            x1 = x1 + fb.high();
                        }
                        y0[r] = min(max(x0 * is0 * inv[r], lo), hi);
                        y1[r] = min(max(x1 * is1 * inv[r], lo), hi);
                    }
                    tiles.data[v0 * kVecsPerTile + quad_idx] = vector::int8_activation_line(y0[0], y0[1], y0[2], y0[3]);
                    tiles.data[v1 * kVecsPerTile + quad_idx] = vector::int8_activation_line(y1[0], y1[1], y1[2], y1[3]);
                }
            } else {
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
                alignas(128) float buf[32];
                for (int r = 0; r < 4; r++) {
                    const int row = r0 + r;
                    if (row >= a.rows) break;
                    if (a.valid_mask != nullptr && a.valid_mask[row] == 0) {
                        dst[row] = -1e9f;
                        continue;
                    }
                    Vector<float> m = max(max(v0[r], v1[r]), vector::select(m16, v2[r], neg_inf));
                    vector::store(buf, m);
                    float best = buf[0];
                    for (int i = 1; i < 32; i++) {
                        if (buf[i] > best) best = buf[i];
                    }
                    dst[row] = best;
                }
            } else if constexpr (kOut == OutMode::kQuantU8) {
                static_assert(kBlocks == 8, "kQuantU8 expects N=256");
                auto * dst = static_cast<uint8_t *>(a.dst);
                const Vector<float> half = Vector<float>::splat(0.5f);
                for (int half_idx = 0; half_idx < 2; half_idx++) {
                    Vector<uint8_t> packed[4];
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; k++) {
                        const int b = 4 * half_idx + k;
                        Vector<float> rows[4];
                        i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                        vector::load_unaligned(a.lin.col_scales + 32 * b),
                                        vector::load_unaligned(a.lin.bias + 32 * b), rows);
                        const Vector<float> qinv = vector::load_unaligned(a.quant_inv + 32 * b);
                        const Vector<float> qzp = vector::load_unaligned(a.quant_zp + 32 * b) + half;
#pragma clang loop unroll(full)
                        for (int r = 0; r < 4; r++) rows[r] = rows[r] * qinv + qzp;
                        packed[k] = i8::codes_of_rows(rows);
                    }
                    const VectorPair<uint8_t> p01 = vector::interleave_chunks<32>(packed[1], packed[0]);
                    const VectorPair<uint8_t> p23 = vector::interleave_chunks<32>(packed[3], packed[2]);
                    const VectorPair<uint8_t> r01 = vector::interleave_chunks<64>(p23.low(), p01.low());
                    const VectorPair<uint8_t> r23 = vector::interleave_chunks<64>(p23.high(), p01.high());
                    const Vector<uint8_t> out_rows[4] = {r01.low(), r01.high(), r23.low(), r23.high()};
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::store(dst + static_cast<size_t>(r0 + r) * 256 + 128 * half_idx, out_rows[r]);
                    }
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

        // Pack K (not transposed): lines_of_rows(row[2*i], row[2*i+1]) -> h0 (.low) and h1 (.high)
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

        // Pack V (transposed): 32 tokens x 64 dims -> V^T[h0] and V^T[h1]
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

struct AttnQSlot : fp16::Buffer<4> {};  // 2 heads x (1 Q tile + 1 score output block)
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
