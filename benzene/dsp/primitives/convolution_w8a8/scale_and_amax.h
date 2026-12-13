#pragma once

#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::convolution_w8a8 {

using vector::Vector;
using vector::VectorPair;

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

}
