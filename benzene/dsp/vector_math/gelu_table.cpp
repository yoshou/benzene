#include "dsp/vector_math/gelu_table.h"

#include <array>
#include <cstdint>

namespace benzene::vector_math {
namespace {

// vector_math/functions.h's exp2_softmax, reciprocal, gelu_tanh and gelu_erf on one lane: the same f32 operations in
// the same order, each rounded to nearest even on its own as on HVX (hvx/vector.h); absolute, minus_absolute, the
// sign test and the exponent add on the bits.
namespace lane {

consteval float exp2_softmax(float y) {
    y = y > -26.0f ? y : -26.0f;
    const auto integer_part = static_cast<int32_t>(y);  // toward zero
    const float fraction = y - static_cast<float>(integer_part);
    float power = fraction * 0.039662234485149384f + 0.23124286532402039f;
    power = power * fraction + 0.6916316747665405f;
    power = power * fraction + 1.000005841255188f;
    return __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, power) + (static_cast<uint32_t>(integer_part) << 23));
}

consteval float reciprocal(float x) {
    float estimate = __builtin_bit_cast(float, 0x7EF311C3u - __builtin_bit_cast(uint32_t, x));
    estimate = estimate * (2.0f - x * estimate);
    estimate = estimate * (2.0f - x * estimate);
    return estimate * (2.0f - x * estimate);
}

consteval float gelu_tanh(float x) {
    const float z_log2e = x * (x * x * 0.1029432396f + 2.302208198f);
    const float t = exp2_softmax(__builtin_bit_cast(float, __builtin_bit_cast(uint32_t, z_log2e) | 0x80000000u));
    float r = t * -0.10448431223630905f + 0.4179374575614929f;
    r = r * t + -0.7705726027488708f;
    r = r * t + 0.9534206390380859f;
    r = r * t + -0.9962756633758545f;
    r = r * t + 0.9999489784240723f;
    return x * (__builtin_bit_cast(int32_t, z_log2e) < 0 ? r * t : r);
}

consteval float gelu_erf(float x) {
    const float z = __builtin_bit_cast(float, __builtin_bit_cast(uint32_t, x) & 0x7fffffffu) * 0.70710678118654752f;
    const float t = reciprocal(z * 0.3275911f + 1.0f);
    float p = t * 1.061405429f + -1.453152027f;
    p = p * t + 1.421413741f;
    p = p * t + -0.284496736f;
    p = p * t + 0.254829592f;
    p = p * t;

    const float gaussian = exp2_softmax(-(z * z * 1.4426950408889634f));
    const float half_q = p * gaussian * 0.5f;
    const float one_minus_half_q = 1.0f + -half_q;
    return x * (__builtin_bit_cast(int32_t, x) < 0 ? half_q : one_minus_half_q);
}

}  // namespace lane

using GeluValues = std::array<_Float16, kGeluTableEntries>;

// values[b]: the fp16 magnitude with bits b negated, to f32, the form's GELU, to fp16; 0 from 16 on.
consteval GeluValues gelu_values(GeluForm form) {
    constexpr int kFirstMagnitudeOf16 = 0x4C00;  // fp16 bits of 16.0
    GeluValues values{};
    for (int bits = 0; bits < kFirstMagnitudeOf16; bits++) {
        const auto x = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(bits | 0x8000)));
        values[bits] = static_cast<_Float16>(form == GeluForm::kTanh ? lane::gelu_tanh(x) : lane::gelu_erf(x));
    }
    return values;
}

alignas(128) constexpr GeluValues kErfValues = gelu_values(GeluForm::kErf);
alignas(128) constexpr GeluValues kTanhValues = gelu_values(GeluForm::kTanh);

}  // namespace

void place_gelu_table(void * destination, GeluForm form) {
    const Vector<_Float16> * values = hvx::vectors((form == GeluForm::kTanh ? kTanhValues : kErfValues).data());
    auto * table = static_cast<Vector<_Float16> *>(destination);
    for (int v = 0; v < kGeluTableVectors; v++) table[v] = values[v];
}

}  // namespace benzene::vector_math
