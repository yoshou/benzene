#pragma once

#include "dsp/primitives/convolution_int8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/transpose.h"

namespace benzene::primitives::convolution_int8 {

enum class StoreLayout : uint8_t { kWhole, kHalves, kMasked };

template <int kColumnBlocks, StoreLayout kLayout>
[[gnu::always_inline]] inline void store_pixels(const Vector<uint8_t> (&codes)[kColumnBlocks], uint8_t * const * maps,
                                                int stride, size_t pixel) {
    if constexpr (kLayout == StoreLayout::kWhole && kColumnBlocks == 1) {
        vector::store(maps[0] + pixel * 32, codes[0]);
    } else if constexpr (kLayout == StoreLayout::kWhole && kColumnBlocks == 2) {
        const VectorPair<uint8_t> pixels = interleave_chunks<32>(codes[1], codes[0]);
        vector::store(maps[0] + pixel * 64, pixels.low());
        vector::store(maps[0] + pixel * 64 + 128, pixels.high());
    } else if constexpr (kLayout == StoreLayout::kWhole) {
#pragma clang loop unroll(full)
        for (int g = 0; g < kColumnBlocks; g += 4) {
            const VectorPair<uint8_t> a = interleave_chunks<32>(codes[g + 1], codes[g]);
            const VectorPair<uint8_t> b = interleave_chunks<32>(codes[g + 3], codes[g + 2]);
            const VectorPair<uint8_t> first = interleave_chunks<64>(b.low(), a.low());
            const VectorPair<uint8_t> second = interleave_chunks<64>(b.high(), a.high());
            vector::store(maps[g] + pixel * stride, first.low());
            vector::store(maps[g] + (pixel + 1) * stride, first.high());
            vector::store(maps[g] + (pixel + 2) * stride, second.low());
            vector::store(maps[g] + (pixel + 3) * stride, second.high());
        }
    } else if constexpr (kLayout == StoreLayout::kHalves) {
        const VectorPair<uint8_t> doubled = interleave_chunks<32>(codes[0], codes[0]);
        const Mask halves = Mask::first_bytes(32) | (Mask::first_bytes(96) & !Mask::first_bytes(64));
        store_masked(maps[0] + pixel * 64, halves, doubled.low());
        store_masked(maps[0] + pixel * 64 + 128, halves, doubled.high());
    } else {
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            for (int r = 0; r < 4; r++) {
                const auto address = reinterpret_cast<uintptr_t>(maps[cb] + (pixel + r) * stride);
                const int offset = static_cast<int>(address & 127);
                store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}),
                             Mask::first_bytes_up_to_128(offset + 32) & !Mask::first_bytes(offset),
                             rotate_right_bytes(codes[cb], (32 * r - offset) & 127));
            }
        }
    }
}

template <class A, CodesLayout<A> L, Tiling<A> G, Requantization<A> R>
struct WriteCodes {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kColumnBlocks = L::kColumnBlocks;
    using Constants = typename R::Constants;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename G::Sums> sums) {
        Constants constants[kColumnBlocks];
        uint8_t * maps[kColumnBlocks];
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            if constexpr (!G::kSaturated) R::prepare(a, cb, constants[cb]);
            maps[cb] = L::maps(a, cb);
        }
        const int stride = L::map_stride(a);
        bool increasing = !G::kSaturated && L::kPool;
        for (int cb = 0; cb < kColumnBlocks && increasing; cb++) increasing = R::increasing(constants[cb]);
        switch (store_layout(maps, stride)) {
            case StoreLayout::kWhole:
                if (increasing) {
                    write<StoreLayout::kWhole, true>(a, unit.index, sums.data, constants, maps, stride);
                } else {
                    write<StoreLayout::kWhole, false>(a, unit.index, sums.data, constants, maps, stride);
                }
                break;
            case StoreLayout::kHalves:
                write<StoreLayout::kHalves, false>(a, unit.index, sums.data, constants, maps, stride);
                break;
            case StoreLayout::kMasked:
                write<StoreLayout::kMasked, false>(a, unit.index, sums.data, constants, maps, stride);
                break;
        }
    }

    static constexpr int kGroup = kColumnBlocks < 4 ? kColumnBlocks : 4;

    static StoreLayout store_layout(uint8_t * const (&maps)[kColumnBlocks], int stride) {
        if (kColumnBlocks == 1 && stride == 64 && reinterpret_cast<uintptr_t>(maps[0]) % 128 == 0) {
            return StoreLayout::kHalves;
        }
        if (kColumnBlocks % kGroup != 0 || (kGroup < 4 ? stride != 32 * kGroup : stride % 128 != 0)) {
            return StoreLayout::kMasked;
        }
        for (int g = 0; g < kColumnBlocks; g += kGroup) {
            if (reinterpret_cast<uintptr_t>(maps[g]) % 128 != 0) return StoreLayout::kMasked;
            for (int i = 1; i < kGroup; i++) {
                if (maps[g + i] != maps[g] + 32 * i) return StoreLayout::kMasked;
            }
        }
        return StoreLayout::kWhole;
    }

    template <StoreLayout kLayout, class StepCodes, class StepPixel>
    [[gnu::always_inline]] static void steps(int count, int last, StepCodes step_codes, StepPixel step_pixel,
                                             uint8_t * const (&maps)[kColumnBlocks], int stride) {
        const int whole = last < 4 ? count - 1 : count;
        int step = 0;
        for (; step + 1 < whole; step += 2) {
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb += kGroup) {
                Vector<uint8_t> codes[2][kGroup];
                step_codes(step, cb, codes[0]);
                step_codes(step + 1, cb, codes[1]);
                store_pixels<kGroup, kLayout>(codes[0], maps + cb, stride, step_pixel(step));
                store_pixels<kGroup, kLayout>(codes[1], maps + cb, stride, step_pixel(step + 1));
            }
        }
        if (step < whole) {
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb += kGroup) {
                Vector<uint8_t> codes[kGroup];
                step_codes(step, cb, codes);
                store_pixels<kGroup, kLayout>(codes, maps + cb, stride, step_pixel(step));
            }
            step++;
        }
        if (step < count) {
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb += kGroup) {
                Vector<uint8_t> codes[kGroup];
                step_codes(step, cb, codes);
                store_first_pixels(codes, maps + cb, stride, step_pixel(step), last);
            }
        }
    }

    [[gnu::always_inline]] static void store_first_pixels(const Vector<uint8_t> (&codes)[kGroup],
                                                          uint8_t * const * maps, int stride, size_t pixel, int count) {
        for (int i = 0; i < kGroup; i++) {
            for (int r = 0; r < count; r++) {
                const auto address = reinterpret_cast<uintptr_t>(maps[i] + (pixel + r) * stride);
                const int offset = static_cast<int>(address & 127);
                store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}),
                             Mask::first_bytes_up_to_128(offset + 32) & !Mask::first_bytes(offset),
                             rotate_right_bytes(codes[i], (32 * r - offset) & 127));
            }
        }
    }

    [[gnu::always_inline]] static Vector<uint8_t> quad_codes(const Vector<uint8_t> * __restrict slices, int quad,
                                                             const Constants & constants) {
        if constexpr (G::kSaturated) {
            return tile::int8::unpack_saturated_quad(slices[quad]);
        } else {
            Vector<float> rows[4];
            quad_sums(slices, quad, rows);
            R::codes(constants, rows);
            return codes_of_rows(rows);
        }
    }

    template <bool kIncreasing>
    [[gnu::always_inline]] static Vector<uint8_t> pooled_codes(const Vector<uint8_t> * __restrict (&slices)[2],
                                                               const int (&quads)[2], const Constants & constants) {
        if constexpr (G::kSaturated) {
            return tile::int8::unpack_saturated_pooled_strip(slices[0][quads[0]], slices[0][quads[1]],
                                                             slices[1][quads[0]], slices[1][quads[1]]);
        } else {
            Vector<float> rows[4];
#pragma clang loop unroll(full)
            for (int h = 0; h < 2; h++) {
                if constexpr (kIncreasing) {
                    Vector<int32_t> top[4];
                    Vector<int32_t> bottom[4];
                    tile::int8::load_int32_row_quad(slices[0], quads[h], top);
                    tile::int8::load_int32_row_quad(slices[1], quads[h], bottom);
                    rows[2 * h] = to_float(max(max(top[0], top[1]), max(bottom[0], bottom[1])));
                    rows[2 * h + 1] = to_float(max(max(top[2], top[3]), max(bottom[2], bottom[3])));
                } else {
                    Vector<float> top[4];
                    Vector<float> bottom[4];
                    quad_sums(slices[0], quads[h], top);
                    quad_sums(slices[1], quads[h], bottom);
                    R::codes(constants, top);
                    R::codes(constants, bottom);
                    rows[2 * h] = max(max(top[0], top[1]), max(bottom[0], bottom[1]));
                    rows[2 * h + 1] = max(max(top[2], top[3]), max(bottom[2], bottom[3]));
                }
            }
            if constexpr (kIncreasing) R::codes(constants, rows);
            return codes_of_rows(rows);
        }
    }

    template <StoreLayout kLayout, bool kIncreasing>
    static void write(const A & a, int unit, const Vector<uint8_t> * __restrict sums,
                      const Constants (&constants)[kColumnBlocks], uint8_t * const (&maps)[kColumnBlocks], int stride) {
        constexpr size_t kBlockSums = (G::kSaturated ? 1 : 4) * kVectors;
        constexpr size_t kTileSums = static_cast<size_t>(kColumnBlocks) * kBlockSums;
        if constexpr (StripTiling<G, A>) {
            const GridPixel origin = G::origin(a, unit);
            const int y = origin.y;
            const int x = origin.x;
            const int rows = G::output_tiles(a, unit);
            const int width = L::width(a);
            if constexpr (L::kPool) {
                const auto step_codes = [&] [[gnu::always_inline]] (int step, int first_cb,
                                                                    Vector<uint8_t>(&codes)[kGroup]) {
                    const int p = step / 8;
                    const int k = step % 8;
#pragma clang loop unroll(full)
                    for (int i = 0; i < kGroup; i++) {
                        const int cb = first_cb + i;
                        const Vector<uint8_t> * __restrict slices[2] = {
                            sums + static_cast<size_t>(2 * p) * kTileSums + cb * kBlockSums,
                            sums + static_cast<size_t>(2 * p + 1) * kTileSums + cb * kBlockSums};
                        const int quads[2] = {2 * k, 2 * k + 1};
                        codes[i] = pooled_codes<kIncreasing>(slices, quads, constants[cb]);
                    }
                };
                const auto step_pixel = [&] [[gnu::always_inline]] (int step) {
                    return static_cast<size_t>(y / 2 + step / 8) * (width / 2) + x / 2 + 4 * (step % 8);
                };
                steps<kLayout>(rows / 2 * 8, 4, step_codes, step_pixel, maps, stride);
            } else {
                const auto step_codes = [&] [[gnu::always_inline]] (int step, int first_cb,
                                                                    Vector<uint8_t>(&codes)[kGroup]) {
#pragma clang loop unroll(full)
                    for (int i = 0; i < kGroup; i++) {
                        const int cb = first_cb + i;
                        codes[i] = quad_codes(sums + static_cast<size_t>(step / 16) * kTileSums + cb * kBlockSums,
                                              step % 16, constants[cb]);
                    }
                };
                const auto step_pixel = [&] [[gnu::always_inline]] (int step) {
                    return static_cast<size_t>(y + step / 16) * width + x + 4 * (step % 16);
                };
                steps<kLayout>(rows * 16, 4, step_codes, step_pixel, maps, stride);
            }
        } else {
            constexpr int kTileSteps = L::kPool ? 4 : 16;
            const int pixels = output_height<L>(a) * output_width<L>(a);
            const int first = unit * L::kRowBlocks * L::kTilePixels;
            int count = (pixels - first + 3) / 4;
            count = count > L::kRowBlocks * kTileSteps ? L::kRowBlocks * kTileSteps : count;
            const int left = pixels - first - 4 * (count - 1);
            const auto step_codes = [&] [[gnu::always_inline]] (int step, int first_cb,
                                                                Vector<uint8_t>(&codes)[kGroup]) {
                const Vector<uint8_t> * __restrict tile_sums =
                    sums + static_cast<size_t>(step / kTileSteps) * kTileSums;
                const int in_tile = step % kTileSteps;
#pragma clang loop unroll(full)
                for (int i = 0; i < kGroup; i++) {
                    const int cb = first_cb + i;
                    const Vector<uint8_t> * __restrict slices = tile_sums + cb * kBlockSums;
                    if constexpr (L::kPool) {
                        if constexpr (G::kSaturated) {
                            codes[i] = tile::int8::unpack_saturated_pooled_raster(slices, 4 * in_tile);
                        } else {
                            Vector<float> rows[4];
#pragma clang loop unroll(full)
                            for (int j = 0; j < 4; j++) {
                                if constexpr (kIncreasing) {
                                    Vector<int32_t> block[4];
                                    tile::int8::load_int32_row_quad(slices, 4 * in_tile + j, block);
                                    rows[j] = to_float(max(max(block[0], block[1]), max(block[2], block[3])));
                                } else {
                                    Vector<float> block[4];
                                    quad_sums(slices, 4 * in_tile + j, block);
                                    R::codes(constants[cb], block);
                                    rows[j] = max(max(block[0], block[1]), max(block[2], block[3]));
                                }
                            }
                            if constexpr (kIncreasing) R::codes(constants[cb], rows);
                            codes[i] = codes_of_rows(rows);
                        }
                    } else {
                        codes[i] = quad_codes(slices, in_tile, constants[cb]);
                    }
                }
            };
            const auto step_pixel = [&] [[gnu::always_inline]] (int step) {
                return static_cast<size_t>(first + 4 * step);
            };
            steps<kLayout>(count, left < 4 ? left : 4, step_codes, step_pixel, maps, stride);
        }
    }
};

}
