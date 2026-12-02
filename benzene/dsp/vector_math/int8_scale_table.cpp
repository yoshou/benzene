#include "dsp/vector_math/int8_scale_table.h"

#include <bit>
#include <limits>

namespace benzene::vector_math {
namespace {

constexpr float kLargestFp16 = 65504.0f;

// IEEE single division and conversions to fp16 rounded to nearest even, as the DSP computes them.
consteval Int8Scale compute_int8_scale(uint16_t amax_bits) {
    const auto amax = std::bit_cast<_Float16>(amax_bits);
    Int8Scale result = {0.0f, 0, 0};
    if (static_cast<float>(amax) > 0.0f) {
        const float inverse = 127.0f / static_cast<float>(amax);
        const _Float16 inverse_fp16 = static_cast<_Float16>(inverse < kLargestFp16 ? inverse : kLargestFp16);
        result.inverse_bits = std::bit_cast<uint16_t>(inverse_fp16);
        // amax inf: inverse 0 and scale inf (1 / 0, which a constant expression cannot compute)
        result.scale = static_cast<float>(inverse_fp16) > 0.0f ? 1.0f / static_cast<float>(inverse_fp16)
                                                               : std::numeric_limits<float>::infinity();
    }
    return result;
}

consteval std::array<Int8Scale, kInt8ScaleEntries> compute_int8_scales() {
    std::array<Int8Scale, kInt8ScaleEntries> scales{};
    for (int bits = 0; bits < kInt8ScaleEntries; bits++) scales[bits] = compute_int8_scale(static_cast<uint16_t>(bits));
    return scales;
}

}  // namespace

constexpr std::array<Int8Scale, kInt8ScaleEntries> kInt8Scales = compute_int8_scales();

}  // namespace benzene::vector_math
