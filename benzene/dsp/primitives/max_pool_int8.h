#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/schedule/pipeline.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"

// 2 x 2 max pool of uint8 NHWC maps on HVX (channels a multiple of 64, pixels input_stride bytes apart) into a compact
// map ([height / 2][width / 2][channels]): a unit per output row.
namespace benzene::primitives::max_pool_int8 {

using vector::Mask;
using vector::Vector;

struct Arguments {
    const uint8_t * input;
    int width;
    int channels;
    int input_stride;
    uint8_t * out;
};

struct Pool {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    [[gnu::always_inline]] static Vector<uint8_t> window_maximum(const uint8_t * a, const uint8_t * b,
                                                                 const uint8_t * c, const uint8_t * d) {
        return max(max(vector::load_unaligned(a), vector::load_unaligned(b)),
                   max(vector::load_unaligned(c), vector::load_unaligned(d)));
    }

    static void run(const Arguments & args, schedule::Unit unit) {
        const int y = unit.index;
        const int output_width = args.width / 2;
        const int channels = args.channels;
        const size_t stride = args.input_stride;
        const uint8_t * top = args.input + static_cast<size_t>(2 * y) * args.width * stride;
        const uint8_t * bottom = top + static_cast<size_t>(args.width) * stride;
        uint8_t * out = args.out + static_cast<size_t>(y) * output_width * channels;

        int x = 0;
        if (channels == 64) {
            const Mask first_half = Mask::first_bytes(64);
            for (; x + 1 < output_width; x += 2) {
                const uint8_t * a = top + static_cast<size_t>(2 * x) * stride;
                const uint8_t * c = bottom + static_cast<size_t>(2 * x) * stride;
                const Vector<uint8_t> left = window_maximum(a, a + stride, c, c + stride);
                const Vector<uint8_t> right =
                    window_maximum(a + 2 * stride, a + 3 * stride, c + 2 * stride, c + 3 * stride);
                store_unaligned(out + static_cast<size_t>(x) * 64,
                                select(first_half, left, rotate_right_bytes(right, 64)));
            }
        } else if (channels % 128 == 0) {
            for (; x < output_width; x++) {
                const uint8_t * a = top + static_cast<size_t>(2 * x) * stride;
                const uint8_t * c = bottom + static_cast<size_t>(2 * x) * stride;
                for (int k = 0; k < channels; k += 128) {
                    store_unaligned(out + static_cast<size_t>(x) * channels + k,
                                    window_maximum(a + k, a + stride + k, c + k, c + stride + k));
                }
            }
        }

        for (; x < output_width; x++) {
            const uint8_t * a = top + static_cast<size_t>(2 * x) * args.input_stride;
            const uint8_t * b = a + args.input_stride;
            const uint8_t * c = bottom + static_cast<size_t>(2 * x) * args.input_stride;
            const uint8_t * d = c + args.input_stride;
            uint8_t * o = out + static_cast<size_t>(x) * channels;
            for (int k = 0; k < channels; k += 64) {
                const Vector<uint8_t> m = window_maximum(a + k, b + k, c + k, d + k);
                alignas(128) uint8_t bytes[128];
                store(bytes, m);
                memcpy(o + k, bytes, 64);
            }
        }
    }
};

}  // namespace benzene::primitives::max_pool_int8
