#pragma once

#include "dsp/primitives/convolution_w8a8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"

namespace benzene::primitives::convolution_w8a8 {

template <class A, RunLayout<A> L, Writer W>
    requires(L::kRunBlocks > 0)
struct Write {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<Sums<L>> sums) {
        constexpr int kTotalQuads = L::kRows * 16;
        const int first_quad = kTotalQuads * part.index / kParts;
        const int end_quad = kTotalQuads * (part.index + 1) / kParts;
        write_quads<W::kScaled>(a, unit.index, first_quad, end_quad, sums.data);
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
        const _Float16 * residual = L::residual(a);
        const _Float16 * second = L::second(a);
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
                Vector<_Float16> row = W::transform(out_args, residual, second, pos[r], ch, to_float16(lo[r], hi[r]));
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
        const _Float16 * residual = L::residual(a);
        const _Float16 * second = L::second(a);
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);

        const int chunk_first = base_pixel + 4 * first_quad;
        int chunk_end = base_pixel + 4 * end_quad;
        if (chunk_end > pixels) chunk_end = pixels;
        const bool dual_prefetch = W::kDualPrefetch;
        if (chunk_first < chunk_end) {
            if (dual_prefetch) {
                W::prefetch_primary(residual, chunk_first, chunk_end - chunk_first, 32 * first_block, 32 * blocks);
            } else {
                W::prefetch(residual, second, chunk_first, chunk_end - chunk_first, 32 * first_block, 32 * blocks);
            }
        }
        const int second_pf_quad = first_quad + 2;

        for (int q = first_quad; q < end_quad; q++) {
            const int first_pixel = base_pixel + 4 * q;
            if (first_pixel >= pixels) break;
            if (dual_prefetch && q == second_pf_quad && first_pixel < chunk_end) {
                W::prefetch_secondary(second, first_pixel, chunk_end - first_pixel, 32 * first_block, 32 * blocks);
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

                Vector<_Float16> r0 = W::transform(out_args, residual, second, p0, ch, to_float16(lo[0], hi[0]));
                Vector<_Float16> r1 = W::transform(out_args, residual, second, p1, ch, to_float16(lo[1], hi[1]));
                Vector<_Float16> r2 = W::transform(out_args, residual, second, p2, ch, to_float16(lo[2], hi[2]));
                Vector<_Float16> r3 = W::transform(out_args, residual, second, p3, ch, to_float16(lo[3], hi[3]));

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

template <int kColumns, bool kReluResidual = false, bool kRelu = false, bool kSecondValue = false>
struct ToRows {
    using Output = _Float16;
    static constexpr bool kTransposed = false;
    static constexpr int kTransposedKernel = 1;
    static constexpr int kTransposedChannels = kColumns;
    static constexpr bool kScaled = false;
    static constexpr bool kResidual = kReluResidual;
    static constexpr bool kSecond = kSecondValue;
    static constexpr bool kDualPrefetch = kResidual && kSecond;
    struct Arguments {};
    static constexpr bool kAligned = kColumns % 64 == 0;

    [[gnu::always_inline]] static void prefetch_primary(const _Float16 * residual, int first_pixel, int count,
                                                        int first_col, int cols) {
        if constexpr (kResidual) {
            const uint32_t width = static_cast<uint32_t>(cols) * sizeof(_Float16);
            const uint32_t stride = static_cast<uint32_t>(kColumns) * sizeof(_Float16);
            const size_t offset = static_cast<size_t>(first_pixel) * kColumns + first_col;
            vector::prefetch_to_l2(residual + offset, width, stride, static_cast<uint32_t>(count));
        }
    }

    [[gnu::always_inline]] static void prefetch_secondary(const _Float16 * second, int first_pixel, int count,
                                                          int first_col, int cols) {
        if constexpr (kSecond) {
            const uint32_t width = static_cast<uint32_t>(cols) * sizeof(_Float16);
            const uint32_t stride = static_cast<uint32_t>(kColumns) * sizeof(_Float16);
            const size_t offset = static_cast<size_t>(first_pixel) * kColumns + first_col;
            vector::prefetch_to_l2(second + offset, width, stride, static_cast<uint32_t>(count));
        }
    }

    [[gnu::always_inline]] static void prefetch(const _Float16 * residual, const _Float16 * second, int first_pixel,
                                                int count, int first_col, int cols) {
        if constexpr (kResidual) {
            prefetch_primary(residual, first_pixel, count, first_col, cols);
        } else if constexpr (kSecond) {
            prefetch_secondary(second, first_pixel, count, first_col, cols);
        }
    }

    [[gnu::always_inline]] static Vector<_Float16> transform(const Arguments &, const _Float16 * residual,
                                                             const _Float16 * second, const Position & position,
                                                             int column, Vector<_Float16> row) {
        const size_t at = static_cast<size_t>(position.pixel) * kColumns + column;
        if constexpr (kResidual) row = row + max(load(residual + at), Vector<_Float16>::zero());
        if constexpr (kSecond) row = row + load(second + at);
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
    static constexpr bool kScaled = false;
    static constexpr bool kResidual = false;
    static constexpr bool kSecond = false;
    static constexpr bool kDualPrefetch = false;
    struct Arguments {
        int input_width;
    };

    [[gnu::always_inline]] static void prefetch(const _Float16 *, const _Float16 *, int, int, int, int) {}
    [[gnu::always_inline]] static void prefetch_primary(const _Float16 *, int, int, int, int) {}
    [[gnu::always_inline]] static void prefetch_secondary(const _Float16 *, int, int, int, int) {}

    [[gnu::always_inline]] static Vector<_Float16> transform(const Arguments &, const _Float16 *, const _Float16 *,
                                                             const Position &, int, Vector<_Float16> row) {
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

template <Writer W>
struct Scaled : W {
    static constexpr bool kScaled = true;
};

}
