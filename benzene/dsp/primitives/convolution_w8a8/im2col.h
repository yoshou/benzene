#pragma once

#include <type_traits>

#include "dsp/primitives/convolution_w8a8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"

namespace benzene::primitives::convolution_w8a8 {

template <class A, Layout<A> L>
struct Im2colPointwise {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kVectors = L::kChannels / 64;
    static_assert(L::kTaps == 1 && L::kStride == 1);

    struct ScaledQuad : schedule::Staging<Vector<_Float16>, static_cast<size_t>(4) * kVectors> {};

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Local<ScaledQuad> staged, schedule::Out<Activations<L>> activations) {
        constexpr int kTotalQuads = L::kRows * 16;
        const int first_quad = kTotalQuads * part.index / kParts;
        const int end_quad = kTotalQuads * (part.index + 1) / kParts;
        const int pixels = L::output_height(a) * L::output_width(a);
        const int base_pixel = unit.index * 64 * L::kRows;
        const uint32_t pixel_bytes = static_cast<uint32_t>(L::kChannels) * sizeof(_Float16);

        const int next_first = base_pixel + 64 * L::kRows + 4 * first_quad;
        int next_end = base_pixel + 64 * L::kRows + 4 * end_quad;
        if (next_end > pixels) next_end = pixels;
        if (next_first < next_end) {
            vector::prefetch_to_l2(L::input(a) + static_cast<size_t>(next_first) * L::kChannels, pixel_bytes,
                                   pixel_bytes, static_cast<uint32_t>(next_end - next_first));
        }

        const float * inv_s = L::inverse_smooth(a);
        const _Float16 * input = L::input(a);
        float * row_scales = L::row_scales(a);
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        const Vector<_Float16> zero = Vector<_Float16>::zero();
        const Vector<uint8_t> offset_128 = Vector<uint8_t>::splat(0x80);
        const Vector<_Float16> * zero_pixel = vector::vectors(kZeroPixel);

        Vector<_Float16> cached_inv_s[kVectors <= 4 ? kVectors : 1];
        if constexpr (kVectors <= 4) {
#pragma clang loop unroll(full)
            for (int v = 0; v < kVectors; v++) {
                cached_inv_s[v] = to_float16(vector::load(inv_s + 64 * v), vector::load(inv_s + 64 * v + 32));
            }
        }

        Vector<_Float16> * const q0 = staged.data;
        Vector<_Float16> * const q1 = q0 + kVectors;
        Vector<_Float16> * const q2 = q1 + kVectors;
        Vector<_Float16> * const q3 = q2 + kVectors;

        for (int q = first_quad; q < end_quad; q++) {
            const int rb = q / 16;
            const int quad = q % 16;
            const int first_pixel = base_pixel + 4 * q;
            if (first_pixel >= pixels) break;
            const int count = pixels - first_pixel < 4 ? pixels - first_pixel : 4;

            const Vector<_Float16> * s0 = vector::vectors(input + static_cast<size_t>(first_pixel) * L::kChannels);
            const Vector<_Float16> * s1 = count > 1 ? s0 + kVectors : zero_pixel;
            const Vector<_Float16> * s2 = count > 2 ? s0 + 2 * kVectors : zero_pixel;
            const Vector<_Float16> * s3 = count > 3 ? s0 + 3 * kVectors : zero_pixel;

            Vector<int16_t> m0 = Vector<int16_t>::zero();
            Vector<int16_t> m1 = Vector<int16_t>::zero();
            Vector<int16_t> m2 = Vector<int16_t>::zero();
            Vector<int16_t> m3 = Vector<int16_t>::zero();

            if constexpr (kVectors <= 4) {
#pragma clang loop unroll(full)
                for (int v = 0; v < kVectors; v++) {
                    const Vector<_Float16> sv = cached_inv_s[v];
                    Vector<_Float16> x0 = s0[v];
                    Vector<_Float16> x1 = s1[v];
                    Vector<_Float16> x2 = s2[v];
                    Vector<_Float16> x3 = s3[v];
                    if constexpr (L::kReluInput) {
                        x0 = max(x0, zero);
                        x1 = max(x1, zero);
                        x2 = max(x2, zero);
                        x3 = max(x3, zero);
                    }
                    x0 = x0 * sv;
                    x1 = x1 * sv;
                    x2 = x2 * sv;
                    x3 = x3 * sv;
                    q0[v] = x0;
                    q1[v] = x1;
                    q2[v] = x2;
                    q3[v] = x3;
                    m0 = max(m0, vector::reinterpret<int16_t>(x0) & magnitude);
                    m1 = max(m1, vector::reinterpret<int16_t>(x1) & magnitude);
                    m2 = max(m2, vector::reinterpret<int16_t>(x2) & magnitude);
                    m3 = max(m3, vector::reinterpret<int16_t>(x3) & magnitude);
                }
            } else {
                for (int v = 0; v < kVectors; v++) {
                    const Vector<_Float16> sv =
                        to_float16(vector::load(inv_s + 64 * v), vector::load(inv_s + 64 * v + 32));
                    Vector<_Float16> x0 = s0[v];
                    Vector<_Float16> x1 = s1[v];
                    Vector<_Float16> x2 = s2[v];
                    Vector<_Float16> x3 = s3[v];
                    if constexpr (L::kReluInput) {
                        x0 = max(x0, zero);
                        x1 = max(x1, zero);
                        x2 = max(x2, zero);
                        x3 = max(x3, zero);
                    }
                    x0 = x0 * sv;
                    x1 = x1 * sv;
                    x2 = x2 * sv;
                    x3 = x3 * sv;
                    q0[v] = x0;
                    q1[v] = x1;
                    q2[v] = x2;
                    q3[v] = x3;
                    m0 = max(m0, vector::reinterpret<int16_t>(x0) & magnitude);
                    m1 = max(m1, vector::reinterpret<int16_t>(x1) & magnitude);
                    m2 = max(m2, vector::reinterpret<int16_t>(x2) & magnitude);
                    m3 = max(m3, vector::reinterpret<int16_t>(x3) & magnitude);
                }
            }

            uint16_t bits[4];
            vector::max_f16_magnitude_bits_of_four(m0, m1, m2, m3, bits);
            const vector::Int8Scale sc0 = vector::kInt8Scales[bits[0]];
            const vector::Int8Scale sc1 = count > 1 ? vector::kInt8Scales[bits[1]] : vector::Int8Scale{0.0f, 0, 0};
            const vector::Int8Scale sc2 = count > 2 ? vector::kInt8Scales[bits[2]] : vector::Int8Scale{0.0f, 0, 0};
            const vector::Int8Scale sc3 = count > 3 ? vector::kInt8Scales[bits[3]] : vector::Int8Scale{0.0f, 0, 0};
            row_scales[first_pixel] = sc0.scale;
            row_scales[first_pixel + 1] = sc1.scale;
            row_scales[first_pixel + 2] = sc2.scale;
            row_scales[first_pixel + 3] = sc3.scale;

            const Vector<_Float16> inv0 = Vector<_Float16>::splat_bits(sc0.inverse_bits);
            const Vector<_Float16> inv1 = Vector<_Float16>::splat_bits(sc1.inverse_bits);
            const Vector<_Float16> inv2 = Vector<_Float16>::splat_bits(sc2.inverse_bits);
            const Vector<_Float16> inv3 = Vector<_Float16>::splat_bits(sc3.inverse_bits);

            uint8_t * dst = reinterpret_cast<uint8_t *>(activations.data) +
                            static_cast<size_t>(rb) * L::kKTiles * tile::int8::kBytes +
                            static_cast<size_t>(quad) * vector::kVectorBytes;
            for (int v = 0; v < kVectors; v++) {
                vector::store_int8_line_pair(q0[v] * inv0, q1[v] * inv1, q2[v] * inv2, q3[v] * inv3, offset_128, dst,
                                             v);
            }
        }
    }
};

template <class A, Layout<A> L>
struct Im2colSpatial {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(L::kTaps == 9);

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Activations<L>> activations) {
        constexpr int kTotalQuads = L::kRows * 16;
        const int first_quad = kTotalQuads * part.index / kParts;
        const int end_quad = kTotalQuads * (part.index + 1) / kParts;
        const int out_h = L::output_height(a);
        const int out_w = L::output_width(a);
        const int pixels = out_h * out_w;
        const int base_pixel = unit.index * 64 * L::kRows;
        const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::kChannels * sizeof(_Float16);

        const int next_first = base_pixel + 64 * L::kRows + 4 * first_quad;
        const int next_end = base_pixel + 64 * L::kRows + 4 * end_quad;
        if (row_bytes <= 0xFFFFu) {
            prefetch_span(a, next_first, next_end, pixels, out_w);
        }

        const _Float16 * input = L::input(a);
        const uint16_t * amax = L::input_amax(a);
        float * row_scales = L::row_scales(a);
        const int in_h = L::height(a);
        const int in_w = L::width(a);

        // When row_bytes > 65535 (e.g. output_conv1 152 KB, output_conv2.0 132 KB), 2D l2fetch stride overflows
        // 16 bits. Stagger three 1D prefetch_bytes calls across the worker's quads so each completes before the next.
        const int span_quads = end_quad - first_quad;
        const int pf_q1 = first_quad + span_quads / 3;
        const int pf_q2 = first_quad + (2 * span_quads) / 3;

        for (int q = first_quad; q < end_quad; q++) {
            if (row_bytes > 0xFFFFu) {
                if (q == first_quad) {
                    prefetch_wide_row(a, next_first, next_end, pixels, out_w, -1);
                } else if (q == pf_q1) {
                    prefetch_wide_row(a, next_first, next_end, pixels, out_w, 0);
                } else if (q == pf_q2) {
                    prefetch_wide_row(a, next_first, next_end, pixels, out_w, 1);
                }
            }
            const int rb = q / 16;
            const int quad = q % 16;
            const int first_pixel = base_pixel + 4 * q;
            if (first_pixel >= pixels) break;
            uint8_t * dst_base = reinterpret_cast<uint8_t *>(activations.data) +
                                 static_cast<size_t>(rb) * L::kKTiles * tile::int8::kBytes +
                                 static_cast<size_t>(quad) * vector::kVectorBytes;

            const Position first = advance({0, 0, 0}, first_pixel, out_w);
            if constexpr (L::kStride == 1) {
                if (first_pixel + 4 <= pixels && first.y >= 1 && first.y + 1 < in_h && first.x >= 1 &&
                    first.x + 4 < in_w) {
                    quantize_interior_quad(input, amax, in_w, first.y, first.x, row_scales + first_pixel, dst_base);
                    continue;
                }
            }
            quantize_general_quad(input, amax, in_h, in_w, out_w, pixels, first, row_scales + first_pixel, dst_base);
        }
    }

    static void prefetch_wide_row(const A & a, int first, int end, int pixels, int out_w, int dy) {
        if (end > pixels) end = pixels;
        if (first >= end) return;
        const int row = first / out_w;
        const int iy = row * L::kStride + dy;
        if (iy < 0 || iy >= L::height(a)) return;
        const int x0 = (first - row * out_w) * L::kStride - 1;
        const int cx0 = x0 > 0 ? x0 : 0;
        const size_t start_px = static_cast<size_t>(iy) * L::width(a) + cx0;
        const size_t total_px = static_cast<size_t>(L::height(a)) * L::width(a);
        if (start_px >= total_px) return;
        size_t span_px = static_cast<size_t>(end - first) * L::kStride + 2;
        if (start_px + span_px > total_px) span_px = total_px - start_px;
        const size_t pixel_bytes = static_cast<size_t>(L::kChannels) * sizeof(_Float16);
        vector::prefetch_bytes(L::input(a) + start_px * L::kChannels, span_px * pixel_bytes);
    }

    static void prefetch_box(const A & a, int y, int end_y, int x, int end_x) {
        if (y < 0) y = 0;
        if (end_y > L::height(a)) end_y = L::height(a);
        if (x < 0) x = 0;
        if (end_x > L::width(a)) end_x = L::width(a);
        if (end_y <= y || end_x <= x) return;
        const uint32_t pixel_bytes = static_cast<uint32_t>(L::kChannels) * sizeof(_Float16);
        vector::prefetch_to_l2(L::input(a) + (static_cast<size_t>(y) * L::width(a) + x) * L::kChannels,
                               static_cast<uint32_t>(end_x - x) * pixel_bytes,
                               static_cast<uint32_t>(L::width(a)) * pixel_bytes, static_cast<uint32_t>(end_y - y));
    }

    static void prefetch_span(const A & a, int first, int end, int pixels, int out_w) {
        if (end > pixels) end = pixels;
        if (first >= end) return;
        const int row = first / out_w;
        const int last_row = (end - 1) / out_w;
        const int x0 = (first - row * out_w) * L::kStride - 1;
        const int x1 = (end - 1 - last_row * out_w) * L::kStride + 2;
        if (row == last_row) {
            prefetch_box(a, row * L::kStride - 1, row * L::kStride + 2, x0, x1);
        } else if (last_row == row + 1) {
            prefetch_box(a, row * L::kStride - 1, row * L::kStride + 2, x0, L::width(a));
            prefetch_box(a, last_row * L::kStride - 1, last_row * L::kStride + 2, 0, x1);
        } else {
            prefetch_box(a, row * L::kStride - 1, last_row * L::kStride + 2, 0, L::width(a));
        }
    }

    [[gnu::noinline]] static void quantize_interior_quad(const _Float16 * __restrict input,
                                                         const uint16_t * __restrict amax, int in_w, int y, int x,
                                                         float * __restrict row_scales, uint8_t * __restrict dst_base) {
        const uint16_t * a0 = amax + static_cast<size_t>(y - 1) * in_w + (x - 1);
        const uint16_t * a1 = amax + static_cast<size_t>(y) * in_w + (x - 1);
        const uint16_t * a2 = amax + static_cast<size_t>(y + 1) * in_w + (x - 1);
        uint16_t col_max[6];
#pragma clang loop unroll(full)
        for (int c = 0; c < 6; c++) {
            uint16_t m = a0[c] > a1[c] ? a0[c] : a1[c];
            col_max[c] = m > a2[c] ? m : a2[c];
        }
        uint16_t m0 = col_max[0] > col_max[1] ? col_max[0] : col_max[1];
        if (col_max[2] > m0) m0 = col_max[2];
        uint16_t m1 = col_max[1] > col_max[2] ? col_max[1] : col_max[2];
        if (col_max[3] > m1) m1 = col_max[3];
        uint16_t m2 = col_max[2] > col_max[3] ? col_max[2] : col_max[3];
        if (col_max[4] > m2) m2 = col_max[4];
        uint16_t m3 = col_max[3] > col_max[4] ? col_max[3] : col_max[4];
        if (col_max[5] > m3) m3 = col_max[5];

        const vector::Int8Scale sc0 = vector::kInt8Scales[m0];
        const vector::Int8Scale sc1 = vector::kInt8Scales[m1];
        const vector::Int8Scale sc2 = vector::kInt8Scales[m2];
        const vector::Int8Scale sc3 = vector::kInt8Scales[m3];
        row_scales[0] = sc0.scale;
        row_scales[1] = sc1.scale;
        row_scales[2] = sc2.scale;
        row_scales[3] = sc3.scale;

        const Vector<_Float16> inv0 = Vector<_Float16>::splat_bits(sc0.inverse_bits);
        const Vector<_Float16> inv1 = Vector<_Float16>::splat_bits(sc1.inverse_bits);
        const Vector<_Float16> inv2 = Vector<_Float16>::splat_bits(sc2.inverse_bits);
        const Vector<_Float16> inv3 = Vector<_Float16>::splat_bits(sc3.inverse_bits);
        const Vector<uint8_t> offset_128 = Vector<uint8_t>::splat(0x80);

        constexpr int kSteps = L::kChannels / 64;
        constexpr size_t kTapBytes = static_cast<size_t>(L::kChannelTiles) * tile::int8::kBytes;

        for (int dy = 0; dy < 3; dy++) {
            const auto * row_base =
                vector::vectors(input + (static_cast<size_t>(y + dy - 1) * in_w + (x - 1)) * L::kChannels);
            uint8_t * dst0 = dst_base + static_cast<size_t>(dy * 3) * kTapBytes;
            uint8_t * dst1 = dst0 + kTapBytes;
            uint8_t * dst2 = dst1 + kTapBytes;
            for (int step = 0; step < kSteps; step++) {
                const Vector<_Float16> p0 = row_base[step];
                const Vector<_Float16> p1 = row_base[kSteps + step];
                const Vector<_Float16> p2 = row_base[2 * kSteps + step];
                const Vector<_Float16> p3 = row_base[3 * kSteps + step];
                const Vector<_Float16> p4 = row_base[4 * kSteps + step];
                const Vector<_Float16> p5 = row_base[5 * kSteps + step];
                vector::store_int8_line_pair(p0 * inv0, p1 * inv1, p2 * inv2, p3 * inv3, offset_128, dst0, step);
                vector::store_int8_line_pair(p1 * inv0, p2 * inv1, p3 * inv2, p4 * inv3, offset_128, dst1, step);
                vector::store_int8_line_pair(p2 * inv0, p3 * inv1, p4 * inv2, p5 * inv3, offset_128, dst2, step);
            }
        }
    }

    [[gnu::noinline]] static void quantize_general_quad(const _Float16 * __restrict input,
                                                        const uint16_t * __restrict amax, int in_h, int in_w, int out_w,
                                                        int pixels, Position first, float * __restrict row_scales,
                                                        uint8_t * __restrict dst_base) {
        Position pos[4];
        bool valid[4];
        Position at = first;
        uint16_t inverse_bits[4];
        for (int r = 0; r < 4; r++) {
            pos[r] = at;
            valid[r] = at.pixel < pixels;
            uint16_t m = 0;
            if (valid[r]) {
                const int cy = at.y * L::kStride;
                const int cx = at.x * L::kStride;
                for (int dy = -1; dy <= 1; dy++) {
                    const int iy = cy + dy;
                    if (iy < 0 || iy >= in_h) continue;
                    const uint16_t * arow = amax + static_cast<size_t>(iy) * in_w;
                    for (int dx = -1; dx <= 1; dx++) {
                        const int ix = cx + dx;
                        if (ix >= 0 && ix < in_w && arow[ix] > m) m = arow[ix];
                    }
                }
            }
            const vector::Int8Scale sc = valid[r] ? vector::kInt8Scales[m] : vector::Int8Scale{0.0f, 0, 0};
            inverse_bits[r] = sc.inverse_bits;
            row_scales[r] = sc.scale;
            step(at, out_w);
        }
        const Vector<_Float16> * zero_pixel = vector::vectors(kZeroPixel);
        for (int tap = 0; tap < 9; tap++) {
            const int dy = tap / 3 - 1;
            const int dx = tap % 3 - 1;
            const Vector<_Float16> * rows[4];
            for (int r = 0; r < 4; r++) {
                const int iy = pos[r].y * L::kStride + dy;
                const int ix = pos[r].x * L::kStride + dx;
                rows[r] = valid[r] && iy >= 0 && iy < in_h && ix >= 0 && ix < in_w
                              ? vector::vectors(input + (static_cast<size_t>(iy) * in_w + ix) * L::kChannels)
                              : zero_pixel;
            }
            vector::quantize_four_rows_f16(rows, inverse_bits, L::kChannels,
                                           dst_base + static_cast<size_t>(tap) * L::kChannelTiles * tile::int8::kBytes);
        }
    }
};

template <class A, Layout<A> L>
using Im2col = std::conditional_t<L::kTaps == 1, Im2colPointwise<A, L>, Im2colSpatial<A, L>>;

}
