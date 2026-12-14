#pragma once

#include <cstddef>

#include "dsp/schedule/storage.h"

namespace benzene::schedule {

template <class T, size_t kCount, int kSlots>
struct RingBuffer : Buffer<T, kCount> {
    static_assert(kSlots > 0 && kCount > 0, "empty ring");
    static_assert(kSlots <= 0 || kCount <= kVtcmBytes / sizeof(T) / kSlots, "ring exceeds VTCM");
    static constexpr int kDepth = kSlots;
};

namespace detail {

template <class B>
constexpr int kSlots = [] {
    if constexpr (requires { B::kDepth; }) return B::kDepth;
    return 1;
}();

template <class R>
constexpr bool enabled(const auto & a) {
    if constexpr (requires { R::active(a); }) return R::active(a);
    return true;
}

template <class B>
int slots(const auto & a) {
    if constexpr (requires { B::depth(a); }) return B::depth(a);
    return kSlots<B>;
}

template <class B>
size_t pitch(const auto & a) {
    if constexpr (requires { B::kCount; })
        return B::kCount;
    else {
        const auto count = B::stride(a);
        return count > 0 ? count : 0;
    }
}

}
}
