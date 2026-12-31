#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::w8a8_linear {

namespace cnn = tile::cnn_int8;
namespace fp16 = tile::fp16;
namespace i8 = tile::int8;
using vector::Vector;
using vector::VectorPair;

constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kTileBytes = tile::kTileBytes;
constexpr size_t kWeightBytes = i8::kWeightBytes;
constexpr size_t kBiasBytes = cnn::kBiasBlockBytes;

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

}
