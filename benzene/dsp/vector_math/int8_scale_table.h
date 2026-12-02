#pragma once

#include <array>
#include <cstdint>

namespace benzene::vector_math {

// The int8 scale of a row whose largest magnitude is the fp16 value amax: inverse = 127 / amax rounded to fp16
// (inverse_bits), scale = 1 / inverse exactly; both 0 for amax 0. Codes are 128 + round(x * inverse).
struct Int8Scale {
    float scale;
    uint16_t inverse_bits;
    uint16_t padding;
};

constexpr int kInt8ScaleEntries = 32768;  // the non-negative fp16 magnitudes

// The scales of all of them, computed at compile time (int8_scale_table.cpp): entry amax_bits (the bits of a
// non-negative fp16 magnitude: < 0x8000) is its scale.
extern const std::array<Int8Scale, kInt8ScaleEntries> kInt8Scales;

}  // namespace benzene::vector_math
