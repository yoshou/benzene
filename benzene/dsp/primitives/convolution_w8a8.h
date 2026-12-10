#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/primitives/convolution_fp16.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::convolution_w8a8 {

using primitives::convolution_fp16::advance;
using primitives::convolution_fp16::kZeroPixel;
using primitives::convolution_fp16::Position;
using primitives::convolution_fp16::step;
using vector::Vector;
using vector::VectorPair;

template <int kChannelsValue, int kTapRowsValue, int kTapColumnsValue, int kStrideValue, int kColumnsValue,
          int kRowsValue, bool kReluInputValue = false>
struct Shape {
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kTapRows = kTapRowsValue;
    static constexpr int kTapColumns = kTapColumnsValue;
    static constexpr int kTaps = kTapRows * kTapColumns;
    static constexpr int kStride = kStrideValue;
    static constexpr int kColumns = kColumnsValue;
    static constexpr int kRows = kRowsValue;
    static constexpr bool kReluInput = kReluInputValue;
    static constexpr int kChannelTiles = kChannels / 32;
    static constexpr int kKTiles = kTaps * kChannelTiles;
    static constexpr int kK = kTaps * kChannels;
    static constexpr int kColumnBlocks = kColumns / 32;
    static constexpr size_t kColumnBlockBytes = tile::int8::column_block_bytes<kK>();
    static constexpr size_t kActivationBytes = static_cast<size_t>(kRows) * kKTiles * tile::int8::kBytes;
    static_assert(kChannels % 64 == 0 && kChannels <= primitives::convolution_fp16::kMaximumChannels &&
                  kColumns % 32 == 0 && kTapRows % 2 == 1 && kTapColumns % 2 == 1);
};

template <class L>
concept Shaped = std::derived_from<
    L, Shape<L::kChannels, L::kTapRows, L::kTapColumns, L::kStride, L::kColumns, L::kRows, L::kReluInput>>;

template <class L, class A>
concept Layout = Shaped<L> && requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
    { L::input_amax(a) } -> std::convertible_to<const uint16_t *>;
    { L::inverse_smooth(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::output_height(a) } -> std::convertible_to<int>;
    { L::output_width(a) } -> std::convertible_to<int>;
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
    { L::output_inverse_smooth(a) } -> std::convertible_to<const float *>;
    { L::output_amax(a) } -> std::convertible_to<uint16_t *>;
};

template <class L, class A>
concept RunLayout = Layout<L, A> && requires(const A & a) {
    { L::first_block(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <class W>
concept Writer = requires(typename W::Output * out, const typename W::Arguments & a, const Position & position,
                          Vector<_Float16> row) {
    { W::kTransposed } -> std::convertible_to<bool>;
    { W::has_dual_prefetch(a) } -> std::convertible_to<bool>;
    W::prefetch(a, 0, 0, 0, 0);
    W::prefetch_primary(a, 0, 0, 0, 0);
    W::prefetch_secondary(a, 0, 0, 0, 0);
    { W::transform(a, position, 0, row) } -> std::same_as<Vector<_Float16>>;
    W::store(out, a, position, 0, row, 64);
};

template <Shaped L>
struct Activations : tile::int8::Buffer<L::kRows * L::kKTiles> {};

template <Shaped L>
    requires(L::kRunBlocks > 0)
struct Sums : tile::int8::SumBuffer<L::kRows * L::kRunBlocks> {};

template <class L, class A>
    requires Layout<L, A>
int units(const A & a) {
    return (L::output_height(a) * L::output_width(a) + 64 * L::kRows - 1) / (64 * L::kRows);
}

struct ScaleAndAmaxArguments {
    const _Float16 * input;
    const float * inverse_smooth;
    _Float16 * scaled;
    uint16_t * amax;
    int pixels;
};

constexpr int kScaleUnitPixels = 64;

template <int kChannels, bool kReluInput>
struct ScaleAndAmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kVectors = kChannels / 64;
    static_assert(kChannels % 64 == 0 && kVectors <= 16);

    static int units(const ScaleAndAmaxArguments & a) {
        return (a.pixels + kScaleUnitPixels - 1) / kScaleUnitPixels;
    }

    static void run(const ScaleAndAmaxArguments & a, schedule::Unit unit) {
        const int first = unit.index * kScaleUnitPixels;
        const int count = a.pixels - first < kScaleUnitPixels ? a.pixels - first : kScaleUnitPixels;
        if (count <= 0) return;
        const int next = first + kScaleUnitPixels;
        if (next < a.pixels) {
            const int next_count = a.pixels - next < kScaleUnitPixels ? a.pixels - next : kScaleUnitPixels;
            vector::prefetch_to_l2(a.input + static_cast<size_t>(next) * kChannels,
                                   static_cast<uint32_t>(kChannels * 2), static_cast<uint32_t>(kChannels * 2),
                                   static_cast<uint32_t>(next_count));
        }
        Vector<_Float16> inv_s[kVectors];
#pragma clang loop unroll(full)
        for (int k = 0; k < kVectors; k++) {
            inv_s[k] = to_float16(vector::load(a.inverse_smooth + 64 * k), vector::load(a.inverse_smooth + 64 * k + 32));
        }
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        const Vector<_Float16> zero = Vector<_Float16>::zero();

        for (int p = 0; p < count; p += 4) {
            const int rem = count - p < 4 ? count - p : 4;
            Vector<int16_t> m0 = Vector<int16_t>::zero();
            Vector<int16_t> m1 = Vector<int16_t>::zero();
            Vector<int16_t> m2 = Vector<int16_t>::zero();
            Vector<int16_t> m3 = Vector<int16_t>::zero();
            auto scale_pixel = [&](int r) __attribute__((always_inline)) {
                const int px = first + p + r;
                const auto * src = vector::vectors(a.input + static_cast<size_t>(px) * kChannels);
                auto * dst = vector::vectors(a.scaled + static_cast<size_t>(px) * kChannels);
                Vector<int16_t> m = Vector<int16_t>::zero();
#pragma clang loop unroll(full)
                for (int k = 0; k < kVectors; k++) {
                    Vector<_Float16> v = src[k];
                    if constexpr (kReluInput) v = max(v, zero);
                    v = v * inv_s[k];
                    dst[k] = v;
                    m = max(m, vector::reinterpret<int16_t>(v) & magnitude);
                }
                return m;
            };
            if (rem == 4) {
                m0 = scale_pixel(0);
                m1 = scale_pixel(1);
                m2 = scale_pixel(2);
                m3 = scale_pixel(3);
                uint16_t bits[4];
                vector::max_f16_magnitude_bits_of_four(m0, m1, m2, m3, bits);
                a.amax[first + p] = bits[0];
                a.amax[first + p + 1] = bits[1];
                a.amax[first + p + 2] = bits[2];
                a.amax[first + p + 3] = bits[3];
            } else {
                for (int r = 0; r < rem; r++) a.amax[first + p + r] = vector::max_f16_magnitude_bits(scale_pixel(r));
            }
        }
    }
};

template <int kChannels, bool kReluInput>
using ScaleAndAmaxSchedule = schedule::WorkerPipeline<ScaleAndAmaxArguments, ScaleAndAmax<kChannels, kReluInput>>;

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

template <class A, RunLayout<A> L>
    requires(L::kRunBlocks > 0)
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct ColumnWeights
        : schedule::ProgressiveWeights<static_cast<size_t>((L::kRunBlocks + 1) / 2) * 2 * L::kColumnBlockBytes,
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const A & a) { return L::blocks(a); }
        static schedule::Transfer transfer(const A & a, int block) {
            return tile::int8::deep_transfer<L::kK>(
                L::stream(a) + static_cast<size_t>(L::first_block(a)) * L::kColumnBlockBytes, block);
        }
    };

    static void run(const A & a, schedule::Unit unit, schedule::In<Activations<L>> activations,
                    schedule::Resident<ColumnWeights> weights, schedule::Out<Sums<L>> sums) {
        tile::clear_integer_accumulator();
        const int blocks = L::blocks(a);
        const int first = unit.index * 64 * L::kRows;
        const int left = (L::output_height(a) * L::output_width(a) - first + 63) / 64;
        const int rows = left < L::kRows ? left : L::kRows;
        const bool placing = unit.index == 0;
        for (int row = 0; row < rows; row++) {
            const Vector<uint8_t> * tiles =
                activations.data + static_cast<size_t>(row) * L::kKTiles * tile::int8::kVectors;
            Vector<uint8_t> * out = sums.data + static_cast<size_t>(row) * L::kRunBlocks * tile::int8::kSumVectors;
            if (!placing || row > 0) {
                tile::int8::multiply_deep<L::kK>(tiles, weights.data, 0, blocks, out);
            } else {
                for (int block = 0; block < blocks; block += 2) {
                    const int count = blocks - block < 2 ? blocks - block : 2;
                    weights.wait(block + count - 1);
                    tile::int8::multiply_deep<L::kK>(tiles, weights.data, block, count,
                                                     out + static_cast<size_t>(block) * tile::int8::kSumVectors);
                }
            }
        }
    }
};

template <class A, RunLayout<A> L, Writer W>
    requires(L::kRunBlocks > 0)
struct Write {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<Sums<L>> sums) {
        constexpr int kTotalQuads = L::kRows * 16;
        const int first_quad = kTotalQuads * part.index / kParts;
        const int end_quad = kTotalQuads * (part.index + 1) / kParts;
        if (L::output_inverse_smooth(a) != nullptr && L::output_amax(a) != nullptr) {
            write_quads<true>(a, unit.index, first_quad, end_quad, sums.data);
        } else {
            write_quads<false>(a, unit.index, first_quad, end_quad, sums.data);
        }
    }

    template <bool kHasOutScale>
    [[gnu::noinline]] static void write_tail_quad(const A & a, int first_pixel, int count, int out_w, int rb, int quad,
                                                  const Vector<uint8_t> * __restrict sums) {
        const int first_block = L::first_block(a);
        const int blocks = L::blocks(a);
        const float * col_scales = L::column_scales(a);
        const float * bias = L::bias(a);
        const float * row_scales = L::row_scales(a) + first_pixel;
        const float * out_inv_s = L::output_inverse_smooth(a);
        uint16_t * out_amax = L::output_amax(a);
        typename W::Output * out = L::output(a);
        const typename W::Arguments & out_args = L::output_arguments(a);
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);

        Position pos[4];
        Position at = advance({0, 0, 0}, first_pixel, out_w);
        for (int r = 0; r < count; r++) {
            pos[r] = at;
            step(at, out_w);
        }
        const Vector<uint8_t> * rb_sums =
            sums + static_cast<size_t>(rb) * L::kRunBlocks * tile::int8::kSumVectors;

        Vector<int16_t> maxima[4];
        if constexpr (kHasOutScale) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) maxima[r] = Vector<int16_t>::zero();
        }
        for (int cb = 0; cb < blocks; cb += 2) {
            const int ch = 32 * (first_block + cb);
            const bool has_right = cb + 1 < blocks;
            const int cols = has_right ? 64 : 32;
            Vector<float> lo[4];
            tile::int8::quad_values(rb_sums + static_cast<size_t>(cb) * tile::int8::kSumVectors, quad, row_scales,
                                    vector::load(col_scales + ch), vector::load(bias + ch), lo);
            Vector<float> hi[4];
            if (has_right) {
                tile::int8::quad_values(rb_sums + static_cast<size_t>(cb + 1) * tile::int8::kSumVectors, quad,
                                        row_scales, vector::load(col_scales + ch + 32), vector::load(bias + ch + 32),
                                        hi);
            } else {
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) hi[r] = Vector<float>::zero();
            }
            Vector<_Float16> inv_s{};
            if constexpr (kHasOutScale) {
                const int s_ch = W::kTransposed ? (ch % W::kTransposedChannels) : ch;
                if constexpr (W::kTransposed) {
                    if (s_ch == 0) {
#pragma clang loop unroll(full)
                        for (int r = 0; r < 4; r++) maxima[r] = Vector<int16_t>::zero();
                    }
                }
                inv_s = to_float16(vector::load(out_inv_s + s_ch),
                                   has_right ? vector::load(out_inv_s + s_ch + 32) : Vector<float>::zero());
            }
            for (int r = 0; r < count; r++) {
                Vector<_Float16> row = W::transform(out_args, pos[r], ch, to_float16(lo[r], hi[r]));
                if constexpr (kHasOutScale) {
                    row = row * inv_s;
                    maxima[r] = max(maxima[r], vector::reinterpret<int16_t>(row) & magnitude);
                }
                W::store(out, out_args, pos[r], ch, row, cols);
            }
            if constexpr (kHasOutScale && W::kTransposed) {
                const int s_ch = ch % W::kTransposedChannels;
                if (s_ch + 64 == W::kTransposedChannels) {
                    uint16_t bits[4];
                    vector::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
                    const int tap = ch / W::kTransposedChannels;
                    for (int r = 0; r < count; r++) {
                        const int oy = pos[r].y * W::kTransposedKernel + tap / W::kTransposedKernel;
                        const int ox = pos[r].x * W::kTransposedKernel + tap % W::kTransposedKernel;
                        out_amax[static_cast<size_t>(oy) * out_args.input_width * W::kTransposedKernel + ox] = bits[r];
                    }
                }
            }
        }
        if constexpr (kHasOutScale && !W::kTransposed) {
            uint16_t bits[4];
            vector::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
            for (int r = 0; r < count; r++) {
                const int px = pos[r].pixel;
                out_amax[px] = first_block == 0 ? bits[r] : (bits[r] > out_amax[px] ? bits[r] : out_amax[px]);
            }
        }
    }

    template <bool kHasOutScale>
    [[gnu::noinline]] static void write_quads(const A & a, int unit_index, int first_quad, int end_quad,
                                              const Vector<uint8_t> * __restrict sums) {
        const int out_w = L::output_width(a);
        const int pixels = L::output_height(a) * out_w;
        const int base_pixel = unit_index * 64 * L::kRows;
        const int first_block = L::first_block(a);
        const int blocks = L::blocks(a);
        const float * col_scales = L::column_scales(a);
        const float * bias = L::bias(a);
        const float * all_row_scales = L::row_scales(a);
        const float * out_inv_s = L::output_inverse_smooth(a);
        uint16_t * out_amax = L::output_amax(a);
        typename W::Output * out = L::output(a);
        const typename W::Arguments & out_args = L::output_arguments(a);
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);

        const int chunk_first = base_pixel + 4 * first_quad;
        int chunk_end = base_pixel + 4 * end_quad;
        if (chunk_end > pixels) chunk_end = pixels;
        const bool dual_prefetch = W::has_dual_prefetch(out_args);
        if (chunk_first < chunk_end) {
            if (dual_prefetch) {
                W::prefetch_primary(out_args, chunk_first, chunk_end - chunk_first, 32 * first_block, 32 * blocks);
            } else {
                W::prefetch(out_args, chunk_first, chunk_end - chunk_first, 32 * first_block, 32 * blocks);
            }
        }
        const int second_pf_quad = first_quad + 2;

        for (int q = first_quad; q < end_quad; q++) {
            const int first_pixel = base_pixel + 4 * q;
            if (first_pixel >= pixels) break;
            if (dual_prefetch && q == second_pf_quad && first_pixel < chunk_end) {
                W::prefetch_secondary(out_args, first_pixel, chunk_end - first_pixel, 32 * first_block, 32 * blocks);
            }
            const int rb = q / 16;
            const int quad = q % 16;
            if (first_pixel + 4 > pixels) {
                write_tail_quad<kHasOutScale>(a, first_pixel, pixels - first_pixel, out_w, rb, quad, sums);
                break;
            }

            Position p0 = advance({0, 0, 0}, first_pixel, out_w);
            Position p1 = p0;
            step(p1, out_w);
            Position p2 = p1;
            step(p2, out_w);
            Position p3 = p2;
            step(p3, out_w);

            const float * row_scales = all_row_scales + first_pixel;
            const Vector<uint8_t> * rb_sums =
                sums + static_cast<size_t>(rb) * L::kRunBlocks * tile::int8::kSumVectors;

            Vector<int16_t> m0 = Vector<int16_t>::zero();
            Vector<int16_t> m1 = Vector<int16_t>::zero();
            Vector<int16_t> m2 = Vector<int16_t>::zero();
            Vector<int16_t> m3 = Vector<int16_t>::zero();

            for (int cb = 0; cb < blocks; cb += 2) {
                const int ch = 32 * (first_block + cb);
                const bool has_right = cb + 1 < blocks;
                const int cols = has_right ? 64 : 32;

                Vector<float> lo[4];
                tile::int8::quad_values(rb_sums + static_cast<size_t>(cb) * tile::int8::kSumVectors, quad, row_scales,
                                        vector::load(col_scales + ch), vector::load(bias + ch), lo);
                Vector<float> hi[4];
                if (has_right) {
                    tile::int8::quad_values(rb_sums + static_cast<size_t>(cb + 1) * tile::int8::kSumVectors, quad,
                                            row_scales, vector::load(col_scales + ch + 32),
                                            vector::load(bias + ch + 32), hi);
                } else {
                    hi[0] = Vector<float>::zero();
                    hi[1] = Vector<float>::zero();
                    hi[2] = Vector<float>::zero();
                    hi[3] = Vector<float>::zero();
                }

                Vector<_Float16> r0 = W::transform(out_args, p0, ch, to_float16(lo[0], hi[0]));
                Vector<_Float16> r1 = W::transform(out_args, p1, ch, to_float16(lo[1], hi[1]));
                Vector<_Float16> r2 = W::transform(out_args, p2, ch, to_float16(lo[2], hi[2]));
                Vector<_Float16> r3 = W::transform(out_args, p3, ch, to_float16(lo[3], hi[3]));

                if constexpr (kHasOutScale) {
                    const int s_ch = W::kTransposed ? (ch % W::kTransposedChannels) : ch;
                    if constexpr (W::kTransposed) {
                        if (s_ch == 0) {
                            m0 = Vector<int16_t>::zero();
                            m1 = Vector<int16_t>::zero();
                            m2 = Vector<int16_t>::zero();
                            m3 = Vector<int16_t>::zero();
                        }
                    }
                    const Vector<_Float16> inv_s =
                        to_float16(vector::load(out_inv_s + s_ch),
                                   has_right ? vector::load(out_inv_s + s_ch + 32) : Vector<float>::zero());
                    r0 = r0 * inv_s;
                    r1 = r1 * inv_s;
                    r2 = r2 * inv_s;
                    r3 = r3 * inv_s;
                    m0 = max(m0, vector::reinterpret<int16_t>(r0) & magnitude);
                    m1 = max(m1, vector::reinterpret<int16_t>(r1) & magnitude);
                    m2 = max(m2, vector::reinterpret<int16_t>(r2) & magnitude);
                    m3 = max(m3, vector::reinterpret<int16_t>(r3) & magnitude);
                }

                W::store(out, out_args, p0, ch, r0, cols);
                W::store(out, out_args, p1, ch, r1, cols);
                W::store(out, out_args, p2, ch, r2, cols);
                W::store(out, out_args, p3, ch, r3, cols);

                if constexpr (kHasOutScale && W::kTransposed) {
                    const int s_ch = ch % W::kTransposedChannels;
                    if (s_ch + 64 == W::kTransposedChannels) {
                        uint16_t bits[4];
                        vector::max_f16_magnitude_bits_of_four(m0, m1, m2, m3, bits);
                        const int tap = ch / W::kTransposedChannels;
                        const int stride = out_args.input_width * W::kTransposedKernel;
                        const int dy = tap / W::kTransposedKernel;
                        const int dx = tap % W::kTransposedKernel;
                        out_amax[static_cast<size_t>(p0.y * W::kTransposedKernel + dy) * stride +
                                 p0.x * W::kTransposedKernel + dx] = bits[0];
                        out_amax[static_cast<size_t>(p1.y * W::kTransposedKernel + dy) * stride +
                                 p1.x * W::kTransposedKernel + dx] = bits[1];
                        out_amax[static_cast<size_t>(p2.y * W::kTransposedKernel + dy) * stride +
                                 p2.x * W::kTransposedKernel + dx] = bits[2];
                        out_amax[static_cast<size_t>(p3.y * W::kTransposedKernel + dy) * stride +
                                 p3.x * W::kTransposedKernel + dx] = bits[3];
                    }
                }
            }

            if constexpr (kHasOutScale && !W::kTransposed) {
                uint16_t bits[4];
                vector::max_f16_magnitude_bits_of_four(m0, m1, m2, m3, bits);
                if (first_block == 0) {
                    out_amax[first_pixel] = bits[0];
                    out_amax[first_pixel + 1] = bits[1];
                    out_amax[first_pixel + 2] = bits[2];
                    out_amax[first_pixel + 3] = bits[3];
                } else {
                    if (bits[0] > out_amax[first_pixel]) out_amax[first_pixel] = bits[0];
                    if (bits[1] > out_amax[first_pixel + 1]) out_amax[first_pixel + 1] = bits[1];
                    if (bits[2] > out_amax[first_pixel + 2]) out_amax[first_pixel + 2] = bits[2];
                    if (bits[3] > out_amax[first_pixel + 3]) out_amax[first_pixel + 3] = bits[3];
                }
            }
        }
    }
};

template <int kColumns, bool kReluResidual = false, bool kRelu = false>
struct ToRows {
    using Output = _Float16;
    static constexpr bool kTransposed = false;
    static constexpr int kTransposedKernel = 1;
    static constexpr int kTransposedChannels = kColumns;
    struct Arguments {
        const _Float16 * residual = nullptr;
        const _Float16 * second = nullptr;
    };
    static constexpr bool kAligned = kColumns % 64 == 0;

    [[gnu::always_inline]] static bool has_dual_prefetch(const Arguments & a) {
        return a.residual != nullptr && a.second != nullptr;
    }

    [[gnu::always_inline]] static void prefetch_primary(const Arguments & a, int first_pixel, int count, int first_col,
                                                        int cols) {
        if (a.residual == nullptr) return;
        const uint32_t width = static_cast<uint32_t>(cols) * sizeof(_Float16);
        const uint32_t stride = static_cast<uint32_t>(kColumns) * sizeof(_Float16);
        const size_t offset = static_cast<size_t>(first_pixel) * kColumns + first_col;
        vector::prefetch_to_l2(a.residual + offset, width, stride, static_cast<uint32_t>(count));
    }

    [[gnu::always_inline]] static void prefetch_secondary(const Arguments & a, int first_pixel, int count,
                                                          int first_col, int cols) {
        if (a.second == nullptr) return;
        const uint32_t width = static_cast<uint32_t>(cols) * sizeof(_Float16);
        const uint32_t stride = static_cast<uint32_t>(kColumns) * sizeof(_Float16);
        const size_t offset = static_cast<size_t>(first_pixel) * kColumns + first_col;
        vector::prefetch_to_l2(a.second + offset, width, stride, static_cast<uint32_t>(count));
    }

    [[gnu::always_inline]] static void prefetch(const Arguments & a, int first_pixel, int count, int first_col,
                                                int cols) {
        if (a.residual != nullptr) {
            prefetch_primary(a, first_pixel, count, first_col, cols);
        } else if (a.second != nullptr) {
            prefetch_secondary(a, first_pixel, count, first_col, cols);
        }
    }

    [[gnu::always_inline]] static Vector<_Float16> transform(const Arguments & a, const Position & position, int column,
                                                             Vector<_Float16> row) {
        const size_t at = static_cast<size_t>(position.pixel) * kColumns + column;
        if (a.residual != nullptr) {
            const Vector<_Float16> residual = load(a.residual + at);
            row = row + (kReluResidual ? max(residual, Vector<_Float16>::zero()) : residual);
        }
        if (a.second != nullptr) row = row + load(a.second + at);
        if constexpr (kRelu) row = max(row, Vector<_Float16>::zero());
        return row;
    }

    [[gnu::always_inline]] static void store(_Float16 * out, const Arguments &, const Position & position, int column,
                                             Vector<_Float16> row, int columns) {
        const size_t at = static_cast<size_t>(position.pixel) * kColumns + column;
        if constexpr (kAligned) {
            vector::store(out + at, row);
        } else if (columns == 64) {
            vector::store_unaligned(out + at, row);
        } else {
            vector::store_first_bytes(out + at, row, 2 * columns);
        }
    }

    [[gnu::always_inline]] static Vector<_Float16> load(const _Float16 * at) {
        return kAligned ? vector::load(at) : vector::load_unaligned(at);
    }
};

template <int kKernel, int kChannels>
struct ToTransposed {
    using Output = _Float16;
    static constexpr bool kTransposed = true;
    static constexpr int kTransposedKernel = kKernel;
    static constexpr int kTransposedChannels = kChannels;
    struct Arguments {
        int input_width;
    };

    [[gnu::always_inline]] static bool has_dual_prefetch(const Arguments &) { return false; }
    [[gnu::always_inline]] static void prefetch(const Arguments &, int, int, int, int) {}
    [[gnu::always_inline]] static void prefetch_primary(const Arguments &, int, int, int, int) {}
    [[gnu::always_inline]] static void prefetch_secondary(const Arguments &, int, int, int, int) {}

    [[gnu::always_inline]] static Vector<_Float16> transform(const Arguments &, const Position &, int,
                                                             Vector<_Float16> row) {
        return row;
    }

    [[gnu::always_inline]] static void store(_Float16 * out, const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int) {
        const int tap = column / kChannels;
        const int y = position.y * kKernel + tap / kKernel;
        const int x = position.x * kKernel + tap % kKernel;
        vector::store(out + (static_cast<size_t>(y) * a.input_width * kKernel + x) * kChannels + column % kChannels,
                      row);
    }
};

}
