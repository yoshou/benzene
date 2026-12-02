#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/schedule/pipeline.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::max_pool_int8 {

using vector::Mask;
using vector::Vector;

struct Arguments {
    const uint8_t * input;
    int height;
    int width;
    int channels;
    int input_stride;
    uint8_t * out;
};

struct Pool {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Arguments & a, schedule::Unit unit) {
        const int y = unit.index;
        const int output_width = a.width / 2;
        const int channels = a.channels;
        const size_t stride = a.input_stride;
        const uint8_t * top = a.input + static_cast<size_t>(2 * y) * a.width * stride;
        const uint8_t * bottom = top + static_cast<size_t>(a.width) * stride;
        uint8_t * out = a.out + static_cast<size_t>(y) * output_width * channels;

        int x = 0;
        if (channels == 64) {
            const Mask first_half = Mask::first_bytes(64);
            for (; x + 1 < output_width; x += 2) {
                const uint8_t * upper = top + static_cast<size_t>(2 * x) * stride;
                const uint8_t * lower = bottom + static_cast<size_t>(2 * x) * stride;
                const Vector<uint8_t> left = window_maximum(upper, upper + stride, lower, lower + stride);
                const Vector<uint8_t> right =
                    window_maximum(upper + 2 * stride, upper + 3 * stride, lower + 2 * stride, lower + 3 * stride);
                store_unaligned(out + static_cast<size_t>(x) * 64,
                                select(first_half, left, rotate_right_bytes(right, 64)));
            }
        } else if (channels % 128 == 0) {
            for (; x < output_width; x++) {
                const uint8_t * upper = top + static_cast<size_t>(2 * x) * stride;
                const uint8_t * lower = bottom + static_cast<size_t>(2 * x) * stride;
                for (int k = 0; k < channels; k += 128) {
                    store_unaligned(out + static_cast<size_t>(x) * channels + k,
                                    window_maximum(upper + k, upper + stride + k, lower + k, lower + stride + k));
                }
            }
        }

        for (; x < output_width; x++) {
            const uint8_t * top_left = top + static_cast<size_t>(2 * x) * a.input_stride;
            const uint8_t * top_right = top_left + a.input_stride;
            const uint8_t * bottom_left = bottom + static_cast<size_t>(2 * x) * a.input_stride;
            const uint8_t * bottom_right = bottom_left + a.input_stride;
            uint8_t * o = out + static_cast<size_t>(x) * channels;
            for (int k = 0; k < channels; k += 64) {
                const Vector<uint8_t> m =
                    window_maximum(top_left + k, top_right + k, bottom_left + k, bottom_right + k);
                alignas(128) uint8_t bytes[128];
                store(bytes, m);
                memcpy(o + k, bytes, 64);
            }
        }
    }

    [[gnu::always_inline]] static Vector<uint8_t> window_maximum(const uint8_t * top_left, const uint8_t * top_right,
                                                                 const uint8_t * bottom_left,
                                                                 const uint8_t * bottom_right) {
        return max(max(vector::load_unaligned(top_left), vector::load_unaligned(top_right)),
                   max(vector::load_unaligned(bottom_left), vector::load_unaligned(bottom_right)));
    }
};

}
