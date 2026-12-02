#pragma once

namespace benzene::scalar {

template <class T>
constexpr T round_up(T value, T multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

}  // namespace benzene::scalar
