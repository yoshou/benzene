#pragma once

#include "dsp/primitives/native_int8/rows.h"

namespace benzene::primitives::native_int8 {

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
        for (int row = 0; row < 2; row++) {
            auto * dst = base + a.template column<I::kScale>(2 * unit + row) * O::kChannels;
            const auto * src = input + row * stride;
            for (int s = first; s < end; s++) {
                const int pixels = width - 64 * s;
                tile_int8::unpack_native_segment_to_hwc<O::kBlocks>(
                    src + (kShifted ? 3 * s + 1 : s) * kSize, tile_int8::kTileVectors, 0, pixels < 64 ? pixels : 64,
                    dst + static_cast<size_t>(64 * s) * O::kChannels);
            }
            if (tail && !a.columns.right)
                tile_int8::unpack_native_segment_to_hwc<O::kBlocks>(
                    tail, tile_int8::kTileVectors, row * 8, I::remainder(a),
                    dst + static_cast<size_t>(64 * I::full(a)) * O::kChannels);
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
