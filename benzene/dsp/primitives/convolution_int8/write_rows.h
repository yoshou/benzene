#pragma once

#include "dsp/primitives/convolution_int8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/transpose.h"

namespace benzene::primitives::convolution_int8 {

template <class A, RowsLayout<A> L, Tiling<A> G>
    requires(!StripTiling<G, A> && !G::kSaturated)
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kColumnBlocks = L::kColumnBlocks;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename G::Sums> sums) {
        const int pixels = output_height<L>(a) * output_width<L>(a);
        const int columns = L::out_columns(a);
        const int stride = L::out_stride(a);
        float * const out = L::out(a);
        Vector<float> scales[kColumnBlocks];
        Vector<float> biases[kColumnBlocks];
        Mask kept[kColumnBlocks];
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            const Vector<float> * constants = vector::vectors(stream_constants<L>(L::stream(a), cb));
            scales[cb] = constants[0];
            biases[cb] = constants[1];
            const int count = columns - 32 * cb;
            kept[cb] = count >= 32 ? Mask::uniform(true) : Mask::first_bytes(count > 0 ? 4 * count : 0);
        }
        const int blocks = (columns + 31) / 32 < kColumnBlocks ? (columns + 31) / 32 : kColumnBlocks;
        const int first = unit.index * L::kRowBlocks * 64;
        int steps = (pixels - first + 3) / 4;
        steps = steps > L::kRowBlocks * 16 ? L::kRowBlocks * 16 : steps;
        const int left = pixels - first - 4 * (steps - 1);
        const int last_rows = left < 4 ? left : 4;
        if (stride == 8 && columns == 8) {
            for (int step = 0; step < steps; step++) {
                Vector<float> rows[4];
                quad_sums(sums.data + static_cast<size_t>(step / 16) * kColumnBlocks * 4 * kVectors, step % 16, rows);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) rows[r] = rows[r] * scales[0] + biases[0];
                const Vector<float> low = interleave_chunks<32>(rows[1], rows[0]).low();
                const Vector<float> high = interleave_chunks<32>(rows[3], rows[2]).low();
                const Vector<float> quad = interleave_chunks<64>(high, low).low();
                float * at = out + static_cast<size_t>(first + 4 * step) * 8;
                if (step + 1 < steps || last_rows == 4) {
                    vector::store(at, quad);
                } else {
                    store_masked(at, Mask::first_bytes(32 * last_rows), quad);
                }
            }
            return;
        }
        const auto step_rows = [&]<bool kWhole> [[gnu::always_inline]] (int step, int count) {
            const Vector<uint8_t> * __restrict tile_sums =
                sums.data + static_cast<size_t>(step / 16) * kColumnBlocks * 4 * kVectors;
            float * pixel_rows = out + static_cast<size_t>(first + 4 * step) * stride;
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kColumnBlocks; cb++) {
                if (cb < blocks) {
                    Vector<float> rows[4];
                    quad_sums(tile_sums + static_cast<size_t>(cb) * 4 * kVectors, step % 16, rows);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        float * row = pixel_rows + static_cast<size_t>(r) * stride + 32 * cb;
                        if (r >= count) continue;
                        if constexpr (kWhole) {
                            vector::store(row, rows[r] * scales[cb] + biases[cb]);
                        } else {
                            store_masked(row, kept[cb], rows[r] * scales[cb] + biases[cb]);
                        }
                    }
                }
            }
        };
        const auto all_steps = [&]<bool kWhole> [[gnu::always_inline]] () {
            const int whole = last_rows < 4 ? steps - 1 : steps;
            int step = 0;
            for (; step + 1 < whole; step += 2) {
                step_rows.template operator()<kWhole>(step, 4);
                step_rows.template operator()<kWhole>(step + 1, 4);
            }
            if (step < whole) step_rows.template operator()<kWhole>(step++, 4);
            if (step < steps) step_rows.template operator()<kWhole>(step, last_rows);
        };
        if (columns % 32 == 0 && stride % 32 == 0 && reinterpret_cast<uintptr_t>(out) % 128 == 0) {
            all_steps.template operator()<true>();
        } else {
            all_steps.template operator()<false>();
        }
    }
};

}
