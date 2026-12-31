#pragma once

#include <cstdint>

namespace benzene::scalar {

template <class T>
constexpr T round_up(T value, T multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

template <int kDiv>
[[gnu::always_inline]] inline int fast_div(int x) {
    static_assert(kDiv >= 1 && kDiv <= 1024);
    if constexpr (kDiv == 1) return x;
    if constexpr ((kDiv & (kDiv - 1)) == 0) return x >> __builtin_ctz(kDiv);
    constexpr uint64_t kShift = 32;
    constexpr uint64_t kMul = ((uint64_t{1} << kShift) % static_cast<uint64_t>(kDiv) == 0)
                                  ? ((uint64_t{1} << kShift) / static_cast<uint64_t>(kDiv))
                                  : ((uint64_t{1} << kShift) / static_cast<uint64_t>(kDiv) + 1);
    return static_cast<int>((static_cast<uint64_t>(static_cast<uint32_t>(x)) * kMul) >> kShift);
}

}
