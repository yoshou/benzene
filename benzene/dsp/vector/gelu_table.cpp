#include "dsp/vector/gelu_table.h"

#include <array>
#include <cstdint>

#include "dsp/vector/math.h"

namespace benzene::vector {
namespace {

namespace lane {

consteval float exp2_softmax(float y) {
    y = y > -26.0f ? y : -26.0f;
    const auto integer_part = static_cast<int32_t>(y);
    const float fraction = y - static_cast<float>(integer_part);
    float power = fraction * math_constants::kExp2Softmax[0] + math_constants::kExp2Softmax[1];
    power = power * fraction + math_constants::kExp2Softmax[2];
    power = power * fraction + math_constants::kExp2Softmax[3];
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, power) + (static_cast<uint32_t>(integer_part) << 23));
}

consteval float reciprocal(float x) {
    float estimate = __builtin_bit_cast(float, 0x7EF311C3u - __builtin_bit_cast(uint32_t, x));
    estimate = estimate * (2.0f - x * estimate);
    estimate = estimate * (2.0f - x * estimate);
    return estimate * (2.0f - x * estimate);
}

consteval float gelu_tanh(float x) {
    const float z_log2e = x * (x * x * math_constants::kGeluTanhCubic + math_constants::kGeluTanhLinear);
    const float t = exp2_softmax(__builtin_bit_cast(float, __builtin_bit_cast(uint32_t, z_log2e) | 0x80000000u));
    float r = t * math_constants::kGeluTanh[0] + math_constants::kGeluTanh[1];
    r = r * t + math_constants::kGeluTanh[2];
    r = r * t + math_constants::kGeluTanh[3];
    r = r * t + math_constants::kGeluTanh[4];
    r = r * t + math_constants::kGeluTanh[5];
    return x * (__builtin_bit_cast(int32_t, z_log2e) < 0 ? r * t : r);
}

consteval float gelu_erf(float x) {
    const float z =
        __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, x) & 0x7fffffffu) * math_constants::kInvSqrt2;
    const float t = reciprocal(z * math_constants::kGeluErfScale + 1.0f);
    float p = t * math_constants::kGeluErf[0] + math_constants::kGeluErf[1];
    p = p * t + math_constants::kGeluErf[2];
    p = p * t + math_constants::kGeluErf[3];
    p = p * t + math_constants::kGeluErf[4];
    p = p * t;

    const float gaussian = exp2_softmax(-(z * z * math_constants::kLog2E));
    const float half_q = p * gaussian * 0.5f;
    const float one_minus_half_q = 1.0f + -half_q;
    return x * (__builtin_bit_cast(int32_t, x) < 0 ? half_q : one_minus_half_q);
}

}

using GeluValues = std::array<_Float16, kGeluTableEntries>;

consteval GeluValues gelu_values(GeluForm form) {
    constexpr int kFirstMagnitudeOf16 = 0x4C00;
    GeluValues values{};
    for (int bits = 0; bits < kFirstMagnitudeOf16; bits++) {
        const auto x = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits | 0x8000)));
        values[bits] = static_cast<_Float16>(form == GeluForm::kTanh ? lane::gelu_tanh(x) : lane::gelu_erf(x));
    }
    return values;
}

alignas(128) constexpr GeluValues kErfValues = gelu_values(GeluForm::kErf);
alignas(128) constexpr GeluValues kTanhValues = gelu_values(GeluForm::kTanh);

}

void place_gelu_table(void * destination, GeluForm form) {
    const Vector<_Float16> * values = vectors((form == GeluForm::kTanh ? kTanhValues : kErfValues).data());
    auto * table = static_cast<Vector<_Float16> *>(destination);
    for (int v = 0; v < kGeluTableVectors; v++) table[v] = values[v];
}

}
