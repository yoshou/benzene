#pragma once

#include "dsp/primitives/cnn_int8/rows.h"

namespace benzene::primitives::cnn_int8 {

inline const Vector<uint8_t> * tail_vectors() {
    return nullptr;
}
template <class C, class T>
inline const Vector<uint8_t> * tail_vectors(When<C, In<T>> tail) {
    return tail.active ? vector::vectors(tail.value.data) : nullptr;
}

template <class Port, class I, class O, bool kShifted = false>
inline void tap(const auto & a, int unit, const Vector<uint8_t> * input, size_t stride, const Vector<uint8_t> * tail) {
    if constexpr (!std::is_void_v<Port>) {
        constexpr size_t kSize = O::kBlocks * tile_int8::kTileVectors;
        auto * base = a.template write<Port>();
        const int first = I::first(a);
        const int end = I::end(a);
        const int width = I::width(a);
        for (int row = 0; row < I::kUnitRows; row++) {
            auto * dst = base + a.template column<I::kScale>(I::kUnitRows * unit + row) * O::kChannels;
            const auto * src = input + row * stride;
            for (int s = first; s < end; s++) {
                const int pixels = width - 64 * s;
                tile_int8::unpack_native_segment_to_hwc<O::kBlocks>(
                    src + (kShifted ? 3 * s + 1 : s) * kSize, tile_int8::kTileVectors, 0, pixels < 64 ? pixels : 64,
                    dst + static_cast<size_t>(64 * s) * O::kChannels);
            }
            if (tail && !a.columns.right) {
                if constexpr (I::kThreeQuarter) {
                    if (I::three_quarter_tail(a)) {
                        constexpr size_t kTileGroup = static_cast<size_t>(O::kBlocks) * tile_int8::kTileVectors;
                        alignas(128) Vector<uint8_t> gathered[O::kBlocks * 12];
                        for (int cb = 0; cb < O::kBlocks; ++cb) {
                            const auto * t0 = tail + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                            const auto * t1 = t0 + kTileGroup;
                            const auto * t2 = t1 + kTileGroup;
                            auto * out = gathered + static_cast<size_t>(cb) * 12;
                            if (row == 0) {
                                for (int q = 0; q < 12; ++q) out[q] = t0[q];
                            } else if (row == 1) {
                                for (int q = 0; q < 4; ++q) out[q] = t0[12 + q];
                                for (int q = 0; q < 8; ++q) out[4 + q] = t1[q];
                            } else if (row == 2) {
                                for (int q = 0; q < 8; ++q) out[q] = t1[8 + q];
                                for (int q = 0; q < 4; ++q) out[8 + q] = t2[q];
                            } else {
                                for (int q = 0; q < 12; ++q) out[q] = t2[4 + q];
                            }
                        }
                        tile_int8::unpack_native_segment_to_hwc<O::kBlocks>(
                            gathered, 12, 0, I::remainder(a),
                            dst + static_cast<size_t>(64 * I::full(a)) * O::kChannels);
                        continue;
                    }
                }
                const auto * tail_pair = tail + static_cast<size_t>((row >> 1) * O::kBlocks) * tile_int8::kTileVectors;
                tile_int8::unpack_native_segment_to_hwc<O::kBlocks>(
                    tail_pair, tile_int8::kTileVectors, (row & 1) * 8, I::remainder(a),
                    dst + static_cast<size_t>(64 * I::full(a)) * O::kChannels);
            }
        }
    }
}

template <class Port, class I, class O>
bool valid_tap(const auto & a) {
    if constexpr (std::is_void_v<Port>)
        return true;
    else
        return a.template write<Port>() && O::fits(I::height(a), a.columns.extent / I::kScale);
}

}
