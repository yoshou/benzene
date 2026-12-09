#include "dsp/models/lightglue/layer_norm_gelu.h"

#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"

namespace benzene::models::lightglue {
namespace {

using vector::Vector;
using vector::VectorPair;
namespace mc = vector::math_constants;

[[gnu::always_inline]] inline void gelu_z(const Vector<float> x[4], Vector<float> z[4]) {
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) z[k] = absolute(x[k]) * mc::kInvSqrt2;
}

[[gnu::always_inline]] inline void gelu_r(const Vector<float> z[4], Vector<float> r[4]) {
    Vector<float> denominator[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) denominator[k] = z[k] * mc::kGeluErfScale + 1.0f;
    vector::reciprocal_batch<4>(denominator, r);
}

[[gnu::always_inline]] inline void gelu_power(const Vector<float> z[4], Vector<float> power[4]) {
    const Vector<float> sign_bit = Vector<float>::splat_bits(0x80000000u);
    Vector<float> y[4];
    Vector<int32_t> n[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) y[k] = max((z[k] * z[k] * mc::kLog2E) ^ sign_bit, -26.0f);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) n[k] = truncate_to_int32(y[k]);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) y[k] = y[k] - to_float(n[k]);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) power[k] = y[k] * mc::kExp2Softmax[0] + mc::kExp2Softmax[1];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) power[k] = power[k] * y[k] + mc::kExp2Softmax[2];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) power[k] = power[k] * y[k] + mc::kExp2Softmax[3];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) power[k] = reinterpret<float>(reinterpret<int32_t>(power[k]) + (n[k] << 23));
}

[[gnu::always_inline]] inline Vector<float> gelu_combine(Vector<float> x, Vector<float> half_q,
                                                         Vector<float> sign_bit) {
    const Vector<float> other = 1.0f + (half_q ^ sign_bit);
    return x * select(Vector<int32_t>::zero() > reinterpret<int32_t>(x), half_q, other);
}

[[gnu::always_inline]] inline void gelu_finish(Vector<float> x[4], const Vector<float> r[4],
                                               const Vector<float> power[4]) {
    const Vector<float> sign_bit = Vector<float>::splat_bits(0x80000000u);
    Vector<float> p[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) p[k] = r[k] * (0.5f * mc::kGeluErf[0]) + 0.5f * mc::kGeluErf[1];
    constexpr float kHalvedCoefficients[3] = {0.5f * mc::kGeluErf[2], 0.5f * mc::kGeluErf[3], 0.5f * mc::kGeluErf[4]};
#pragma clang loop unroll(full)
    for (int c = 0; c < 3; c++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) p[k] = p[k] * r[k] + kHalvedCoefficients[c];
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) p[k] = p[k] * r[k];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) x[k] = gelu_combine(x[k], p[k] * power[k], sign_bit);
}

[[gnu::always_inline]] inline void normalize(const Vector<float> x[4], const Vector<float> * statistics,
                                             const Vector<float> * gamma, const Vector<float> * beta, int line,
                                             int tile, Vector<float> v[4]) {
    v[0] = (x[0] - statistics[4 * line]) * statistics[4 * line + 2] * gamma[tile] + beta[tile];
    v[1] = (x[1] - statistics[4 * line + 1]) * statistics[4 * line + 3] * gamma[tile] + beta[tile];
    v[2] = (x[2] - statistics[4 * line]) * statistics[4 * line + 2] * gamma[tile + 1] + beta[tile + 1];
    v[3] = (x[3] - statistics[4 * line + 1]) * statistics[4 * line + 3] * gamma[tile + 1] + beta[tile + 1];
}

[[gnu::always_inline]] inline void store(Vector<_Float16> * activations, int line, int tile, const Vector<float> v[4]) {
    activations[16 * tile + line] = to_float16_interleaved(v[0], v[1]);
    activations[16 * tile + 16 + line] = to_float16_interleaved(v[2], v[3]);
}

}

template <int kLines>
void layer_norm_gelu_lines(int pairs, const Vector<_Float16> * __restrict outputs,
                           Vector<_Float16> * __restrict activations, Vector<float> * __restrict statistics,
                           Vector<float> * __restrict rows, const Vector<float> * __restrict gamma_beta,
                           int valid_lines) {
    const Vector<float> zero = Vector<float>::zero();
    Vector<float> sums[2 * kLines];
    Vector<float> means[2 * kLines];
#pragma clang loop unroll(full)
    for (int r = 0; r < 2 * kLines; r++) sums[r] = zero;

    for (int k = 0; k < pairs; k++) {
#pragma clang loop unroll(full)
        for (int line = 0; line < kLines; line++) {
            const VectorPair<float> first = to_float32_deinterleaved(outputs[32 * k + line]);
            const VectorPair<float> second = to_float32_deinterleaved(outputs[32 * k + 16 + line]);
            Vector<float> * x = rows + 4 * (pairs * line + k);
            x[0].bits = first.low().bits;
            x[1].bits = first.high().bits;
            x[2].bits = second.low().bits;
            x[3].bits = second.high().bits;
            sums[2 * line] = sums[2 * line] + (first.low() + second.low());
            sums[2 * line + 1] = sums[2 * line + 1] + (first.high() + second.high());
        }
    }
    vector::sum_to_all_lanes_batch<2 * kLines>(sums);
#pragma clang loop unroll(full)
    for (int r = 0; r < 2 * kLines; r++) {
        means[r] = sums[r] * (1.0f / (64 * pairs));
        sums[r] = zero;
    }

    for (int k = 0; k < pairs; k++) {
#pragma clang loop unroll(full)
        for (int line = 0; line < kLines; line++) {
            const Vector<float> * x = rows + 4 * (pairs * line + k);
            const Vector<float> d0 = x[0] - means[2 * line];
            const Vector<float> d1 = x[2] - means[2 * line];
            const Vector<float> e0 = x[1] - means[2 * line + 1];
            const Vector<float> e1 = x[3] - means[2 * line + 1];
            sums[2 * line] = sums[2 * line] + d0 * d0 + d1 * d1;
            sums[2 * line + 1] = sums[2 * line + 1] + e0 * e0 + e1 * e1;
        }
    }
    vector::sum_to_all_lanes_batch<2 * kLines>(sums);
#pragma clang loop unroll(full)
    for (int r = 0; r < 2 * kLines; r++) sums[r] = sums[r] * (1.0f / (64 * pairs)) + 1e-5f;
    vector::precise_reciprocal_square_root_batch<2 * kLines>(sums);

#pragma clang loop unroll(full)
    for (int line = 0; line < kLines; line++) {
        statistics[4 * line] = means[2 * line];
        statistics[4 * line + 1] = means[2 * line + 1];
        statistics[4 * line + 2] = sums[2 * line];
        statistics[4 * line + 3] = sums[2 * line + 1];
    }

    const Vector<float> * __restrict beta = gamma_beta + 2 * pairs;
    for (int line = valid_lines; line < kLines; line++) {
        for (int tile = 0; tile < 2 * pairs; tile++) activations[16 * tile + line] = reinterpret<_Float16>(zero);
    }

    const int groups = pairs * valid_lines;
    if (!groups) return;

    Vector<float> previous[4];
    Vector<float> previous_r[4];
    Vector<float> previous_power[4];
    {
        Vector<float> z[4];
        normalize(rows, statistics, gamma_beta, beta, 0, 0, previous);
        gelu_z(previous, z);
        gelu_r(z, previous_r);
        gelu_power(z, previous_power);
    }

    int line = 0;
    int tile = 0;
    for (int group = 1; group < groups; group++) {
        const int previous_line = line;
        const int previous_tile = tile;
        tile += 2;
        if (tile == 2 * pairs) {
            tile = 0;
            line++;
        }

        Vector<float> current[4];
        Vector<float> z[4];
        Vector<float> current_r[4];
        Vector<float> current_power[4];
        gelu_finish(previous, previous_r, previous_power);
        normalize(rows + 4 * group, statistics, gamma_beta, beta, line, tile, current);
        gelu_z(current, z);
        gelu_r(z, current_r);
        gelu_power(z, current_power);
        store(activations, previous_line, previous_tile, previous);

#pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) {
            previous[k] = current[k];
            previous_r[k] = current_r[k];
            previous_power[k] = current_power[k];
        }
    }

    gelu_finish(previous, previous_r, previous_power);
    store(activations, line, tile, previous);
}

template void layer_norm_gelu_lines<4>(int, const Vector<_Float16> *, Vector<_Float16> *, Vector<float> *,
                                       Vector<float> *, const Vector<float> *, int);
template void layer_norm_gelu_lines<2>(int, const Vector<_Float16> *, Vector<_Float16> *, Vector<float> *,
                                       Vector<float> *, const Vector<float> *, int);
template void layer_norm_gelu_lines<1>(int, const Vector<_Float16> *, Vector<_Float16> *, Vector<float> *,
                                       Vector<float> *, const Vector<float> *, int);

}
