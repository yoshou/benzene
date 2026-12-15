#pragma once

#include <concepts>
#include <cstdint>

#include "dsp/schedule/primitive.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::convolution_w8a8 {

using vector::Vector;
using vector::VectorPair;

constexpr int kScaleUnitPixels = 64;

template <class L, class A>
concept ScaleLayout = requires(const A & a) {
    { L::kChannels } -> std::convertible_to<int>;
    { L::kReluInput } -> std::convertible_to<bool>;
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
    { L::inverse_smooth(a) } -> std::convertible_to<const float *>;
    { L::scaled(a) } -> std::convertible_to<_Float16 *>;
    { L::amax(a) } -> std::convertible_to<uint16_t *>;
    { L::pixels(a) } -> std::convertible_to<int>;
};

template <class A, ScaleLayout<A> L>
struct ScaleAndAmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kChannels = L::kChannels;
    static constexpr bool kReluInput = L::kReluInput;
    static constexpr int kVectors = kChannels / 64;
    static_assert(kChannels % 64 == 0 && kVectors <= 16);

    static int units(const A & a) { return (L::pixels(a) + kScaleUnitPixels - 1) / kScaleUnitPixels; }

    static void run(const A & a, schedule::Unit unit) {
        const int pixels = L::pixels(a);
        const int first = unit.index * kScaleUnitPixels;
        const int count = pixels - first < kScaleUnitPixels ? pixels - first : kScaleUnitPixels;
        if (count <= 0) return;
        const _Float16 * input = L::input(a);
        const float * inverse_smooth = L::inverse_smooth(a);
        _Float16 * scaled = L::scaled(a);
        uint16_t * amax = L::amax(a);
        const int next = first + kScaleUnitPixels;
        if (next < pixels) {
            const int next_count = pixels - next < kScaleUnitPixels ? pixels - next : kScaleUnitPixels;
            vector::prefetch_to_l2(input + static_cast<size_t>(next) * kChannels, static_cast<uint32_t>(kChannels * 2),
                                   static_cast<uint32_t>(kChannels * 2), static_cast<uint32_t>(next_count));
        }
        Vector<_Float16> inv_s[kVectors];
#pragma clang loop unroll(full)
        for (int k = 0; k < kVectors; k++) {
            inv_s[k] = to_float16(vector::load(inverse_smooth + 64 * k), vector::load(inverse_smooth + 64 * k + 32));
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
                const auto * src = vector::vectors(input + static_cast<size_t>(px) * kChannels);
                auto * dst = vector::vectors(scaled + static_cast<size_t>(px) * kChannels);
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
                amax[first + p] = bits[0];
                amax[first + p + 1] = bits[1];
                amax[first + p + 2] = bits[2];
                amax[first + p + 3] = bits[3];
            } else {
                for (int r = 0; r < rem; r++) amax[first + p + r] = vector::max_f16_magnitude_bits(scale_pixel(r));
            }
        }
    }
};

}
