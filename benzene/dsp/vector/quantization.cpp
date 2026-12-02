#include "dsp/vector/quantization.h"

#include <bit>
#include <limits>

namespace benzene::vector {
namespace {

constexpr float kLargestFp16 = 65504.0f;

consteval Int8Scale compute_int8_scale(uint16_t amax_bits) {
    const auto amax = std::bit_cast<_Float16>(amax_bits);
    Int8Scale result = {0.0f, 0, 0};
    if (static_cast<float>(amax) > 0.0f) {
        const float inverse = 127.0f / static_cast<float>(amax);
        const _Float16 inverse_fp16 = static_cast<_Float16>(inverse < kLargestFp16 ? inverse : kLargestFp16);
        result.inverse_bits = std::bit_cast<uint16_t>(inverse_fp16);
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

}

constexpr std::array<Int8Scale, kInt8ScaleEntries> kInt8Scales = compute_int8_scales();

}
