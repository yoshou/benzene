#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/primitives/w8a8_linear/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"

namespace benzene::primitives::w8a8_linear {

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
    kFp16Silu,
    kFp16Add,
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
                    vector::prefetch_to_l2(static_cast<const _Float16 *>(a.src_a) + static_cast<size_t>(r0 + 4) * kK,
                                           static_cast<uint32_t>(kK * sizeof(_Float16)),
                                           static_cast<uint32_t>(kK * sizeof(_Float16)), 4);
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
                    const vector::Int8Scale s = valid[r] ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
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

[[gnu::noinline]] inline void write_fp16_silu_pair(const Vector<uint8_t> * __restrict sums0,
                                                   const Vector<uint8_t> * __restrict sums1, int quad_idx,
                                                   const float * __restrict rsc, const float * __restrict sc0,
                                                   const float * __restrict bi0, const float * __restrict sc1,
                                                   const float * __restrict bi1, _Float16 * __restrict dst_h,
                                                   int stride_n, int valid_rows) {
    Vector<float> v0[4], v1[4];
    i8::quad_values(sums0, quad_idx, rsc, vector::load_unaligned(sc0), vector::load_unaligned(bi0), v0);
    vector::silu_batch<2, 2>(v0);
    vector::silu_batch<2, 2>(v0 + 2);
    i8::quad_values(sums1, quad_idx, rsc, vector::load_unaligned(sc1), vector::load_unaligned(bi1), v1);
    vector::silu_batch<2, 2>(v1);
    vector::silu_batch<2, 2>(v1 + 2);
    if (valid_rows > 0) vector::vectors(dst_h + 0 * stride_n)[0] = vector::to_float16(v0[0], v1[0]);
    if (valid_rows > 1) vector::vectors(dst_h + 1 * stride_n)[0] = vector::to_float16(v0[1], v1[1]);
    if (valid_rows > 2) vector::vectors(dst_h + 2 * stride_n)[0] = vector::to_float16(v0[2], v1[2]);
    if (valid_rows > 3) vector::vectors(dst_h + 3 * stride_n)[0] = vector::to_float16(v0[3], v1[3]);
}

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
                static_assert(kBlocks == 8);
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
            } else if constexpr (kOut == OutMode::kFp16Silu) {
                static_assert(kBlocks % 2 == 0);
                auto * dst = static_cast<_Float16 *>(a.dst);
                const int valid_rows = std::min(4, a.rows - r0);
                for (int h = 0; h < kBlocks / 2; h++) {
                    const int b0 = 2 * h;
                    const int b1 = 2 * h + 1;
                    write_fp16_silu_pair(sums.data + static_cast<size_t>(b0) * i8::kSumVectors,
                                         sums.data + static_cast<size_t>(b1) * i8::kSumVectors, quad_idx, rsc,
                                         a.lin.col_scales + 32 * b0, a.lin.bias + 32 * b0, a.lin.col_scales + 32 * b1,
                                         a.lin.bias + 32 * b1, dst + static_cast<size_t>(r0) * kN + 64 * h, kN,
                                         valid_rows);
                }
            } else if constexpr (kOut == OutMode::kFp16 || kOut == OutMode::kFp16Relu || kOut == OutMode::kFp16Gelu ||
                                 kOut == OutMode::kFp16Add) {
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
                    } else if constexpr (kOut == OutMode::kFp16Add) {
#pragma clang loop unroll(full)
                        for (int r = 0; r < 4; r++) {
                            if (r0 + r >= a.rows) break;
                            const VectorPair<float> fr =
                                vector::to_float32(vector::vectors(a.residual + static_cast<size_t>(r0 + r) * kN)[h]);
                            v0[r] = v0[r] + fr.low();
                            v1[r] = v1[r] + fr.high();
                        }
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
                static_assert(kBlocks == 3);
                auto * dst = static_cast<float *>(a.dst);
                Vector<float> v0[4], v1[4], v2[4];
                i8::quad_values(sums.data + 0 * i8::kSumVectors, quad_idx, rsc,
                                vector::load_unaligned(a.lin.col_scales + 0), vector::load_unaligned(a.lin.bias + 0),
                                v0);
                i8::quad_values(sums.data + 1 * i8::kSumVectors, quad_idx, rsc,
                                vector::load_unaligned(a.lin.col_scales + 32), vector::load_unaligned(a.lin.bias + 32),
                                v1);
                i8::quad_values(sums.data + 2 * i8::kSumVectors, quad_idx, rsc,
                                vector::load_unaligned(a.lin.col_scales + 64), vector::load_unaligned(a.lin.bias + 64),
                                v2);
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
                    dst[row] =
                        (a.valid_mask != nullptr && a.valid_mask[row] == 0) ? -1e9f : vector::extract_lane(best[r], 0);
                }
            }
        }
    }
};

struct LinearUnits {
    static constexpr int units(const LinearArgs & a) { return (a.rows + 63) / 64; }
};

enum class StaticI32Out {
    kFp16Ln,
    kFp16AddLn,
};

struct StaticI32Args {
    I32LinearRef lin{};
    const uint8_t * src_u8 = nullptr;
    size_t src_plane_bytes = 0;
    int rows = 0;
    int tiles = 0;
    _Float16 * dst = nullptr;
    const _Float16 * residual = nullptr;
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
        const uint8_t * act0 = a.src_u8 + static_cast<size_t>(unit.index) * kTileBytes;
        for (int b = 0; b < kBlocks; b++) {
            if (unit.index == 0) weights.wait(b);
            const uint8_t * w = weights.data + static_cast<size_t>(b / 2) * 2 * i8::column_block_bytes<kK>() +
                                static_cast<size_t>(b % 2) * kWeightBytes;
            tile::clear_integer_accumulator();
            for (int k = 0; k < kKT; k++) {
                tile::multiply_uint8_int8_deep_weights(act0 + static_cast<size_t>(k) * a.src_plane_bytes,
                                                       w + static_cast<size_t>(k) * 2 * kWeightBytes, kTileBytes - 1);
            }
            i8::store_int32_as_uint8_slices(sums.data + static_cast<size_t>(b) * i8::kSumVectors,
                                            w + static_cast<size_t>(kKT) * 2 * kWeightBytes);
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
        static_assert(kBlocks == 8);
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

}
