#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/schedule/primitive.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::max_pool_int8 {

using vector::Mask;
using vector::Vector;

template <class L, class A>
concept Layout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const uint8_t *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::channels(a) } -> std::convertible_to<int>;
    { L::input_stride(a) } -> std::convertible_to<int>;
    { L::out(a) } -> std::convertible_to<uint8_t *>;
};

template <class A, Layout<A> L>
struct Pool {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const int output_width = L::width(a) / 2;
        const int channels = L::channels(a);
        const size_t stride = L::input_stride(a);
        const uint8_t * top = L::input(a) + static_cast<size_t>(2 * y) * L::width(a) * stride;
        const uint8_t * bottom = top + static_cast<size_t>(L::width(a)) * stride;
        uint8_t * out = L::out(a) + static_cast<size_t>(y) * output_width * channels;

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
            const uint8_t * top_left = top + static_cast<size_t>(2 * x) * L::input_stride(a);
            const uint8_t * top_right = top_left + L::input_stride(a);
            const uint8_t * bottom_left = bottom + static_cast<size_t>(2 * x) * L::input_stride(a);
            const uint8_t * bottom_right = bottom_left + L::input_stride(a);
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
