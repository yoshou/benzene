#include "rt/vm.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace {

inline float bits_to_float(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

inline uint32_t float_to_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return bits;
}

inline double bits_to_double(uint64_t bits) {
    double value;
    std::memcpy(&value, &bits, 8);
    return value;
}

inline uint64_t double_to_bits(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, 8);
    return bits;
}

inline uint32_t canonicalize_f32_nan(uint32_t bits) {
    return ((bits & 0x7fffffffu) > 0x7f800000u) ? 0x7fffffffu : bits;
}

inline uint16_t canonicalize_f16_nan(uint16_t bits) {
    return ((bits & 0x7fffu) > 0x7c00u) ? 0x7fffu : bits;
}

inline uint16_t f16_order_key(uint16_t bits) {
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

inline float f16_to_f32(uint16_t bits) {
    _Float16 half;
    std::memcpy(&half, &bits, 2);
    return static_cast<float>(half);
}

inline uint16_t f32_to_f16(float value) {
    const _Float16 half = static_cast<_Float16>(value);
    uint16_t bits;
    std::memcpy(&bits, &half, 2);
    return canonicalize_f16_nan(bits);
}

struct Qf32Value {
    int32_t mantissa;
    int32_t exponent;
};

inline Qf32Value unpack_qf32(uint32_t word) {
    return {static_cast<int32_t>(word) >> 8, static_cast<int32_t>(word & 0xffu)};
}

inline uint32_t pack_qf32(int32_t mantissa, int32_t exponent) {
    if (exponent < 0) return (mantissa < 0) ? 0xffffff00u : 0u;
    if (exponent > 255) exponent = 255;
    return (static_cast<uint32_t>(mantissa) << 8) | static_cast<uint32_t>(exponent & 0xff);
}

inline void unpack_sf25(uint32_t bits, int32_t * significand, int32_t * exponent) {
    const uint32_t sign = bits >> 31;
    const int32_t raw_exponent = static_cast<int32_t>((bits >> 23) & 0xffu);
    const uint32_t fraction = bits & 0x7fffffu;
    if (raw_exponent == 0) {
        if (fraction == 0) {
            *significand = 0;
            *exponent = 0;
            return;
        }
        *significand = sign ? -static_cast<int32_t>(fraction) : static_cast<int32_t>(fraction);
        *exponent = 1;
        return;
    }
    const int32_t magnitude = static_cast<int32_t>(0x800000u | fraction);
    *significand = sign ? -magnitude : magnitude;
    *exponent = raw_exponent;
}

inline int64_t shift_right_sticky_twos_complement(int64_t value, int shift) {
    if (shift <= 0 || value == 0) return value;
    if (shift >= 60) return (value < 0) ? -1 : 1;
    int64_t quotient = value >> shift;
    const uint64_t remainder = static_cast<uint64_t>(value) & ((1ull << shift) - 1ull);
    if (remainder != 0) quotient |= 1;
    return quotient;
}

inline uint32_t pack_qf32_scaled4(int64_t scaled4, int32_t exponent, bool overflow_twos_complement) {
    if (scaled4 == 0) return 0;
    if (scaled4 >= (1ll << 26) || scaled4 <= -(1ll << 26)) {
        if (overflow_twos_complement) {
            const int64_t numerator = scaled4 - 8;
            int64_t quotient = numerator >> 4;
            const uint64_t remainder = static_cast<uint64_t>(numerator) & 15ull;
            if (remainder > 8ull || (remainder == 8ull && (quotient & 1ll))) quotient += 1;
            return pack_qf32(static_cast<int32_t>(quotient), exponent + 1);
        }
        const bool negative = scaled4 < 0;
        const int64_t magnitude4 = negative ? -scaled4 : scaled4;
        const int64_t numerator = magnitude4 - 8;
        int64_t quotient = numerator >> 4;
        const uint64_t remainder = static_cast<uint64_t>(numerator) & 15ull;
        if (remainder > 8ull || (remainder == 8ull && (quotient & 1ll))) quotient += 1;
        return pack_qf32(static_cast<int32_t>(negative ? ~quotient : quotient), exponent + 1);
    }
    const int64_t floor_value = scaled4 >> 2;
    const uint64_t fraction4 = static_cast<uint64_t>(scaled4) & 3ull;
    const uint64_t floor_low = static_cast<uint64_t>(floor_value) & 3ull;
    const int64_t rounded = floor_value + ((fraction4 == 3ull && (floor_low == 1ull || floor_low == 2ull)) ? 1 : 0);
    if ((static_cast<uint64_t>(rounded) & 3ull) == 2ull && exponent < 255) {
        return pack_qf32(static_cast<int32_t>(rounded >> 2), exponent + 1);
    }
    return pack_qf32(static_cast<int32_t>(rounded >> 1), exponent);
}

inline uint32_t add_qf32_from_sf(uint32_t left_bits, uint32_t right_bits) {
    if (((left_bits & right_bits) >> 31) == 1u) {
        const uint32_t positive = add_qf32_from_sf(left_bits & 0x7fffffffu, right_bits & 0x7fffffffu);
        const Qf32Value unpacked = unpack_qf32(positive);
        return pack_qf32(~unpacked.mantissa, unpacked.exponent);
    }
    int32_t left_sig = 0;
    int32_t left_exp = 0;
    int32_t right_sig = 0;
    int32_t right_exp = 0;
    unpack_sf25(left_bits, &left_sig, &left_exp);
    unpack_sf25(right_bits, &right_sig, &right_exp);
    if (left_sig == 0 && right_sig == 0) return 0;
    if (left_sig == 0) left_exp = right_exp;
    if (right_sig == 0) right_exp = left_exp;

    const int32_t exponent = (left_exp >= right_exp) ? left_exp : right_exp;
    int64_t left4 = static_cast<int64_t>(left_sig) << 2;
    int64_t right4 = static_cast<int64_t>(right_sig) << 2;
    if (left_exp < exponent) {
        left4 = shift_right_sticky_twos_complement(left4, exponent - left_exp);
    } else if (right_exp < exponent) {
        right4 = shift_right_sticky_twos_complement(right4, exponent - right_exp);
    }
    return pack_qf32_scaled4(left4 + right4, exponent, false);
}

inline uint32_t add_qf32(Qf32Value left, Qf32Value right) {
    int32_t left_exp = left.exponent;
    int32_t right_exp = right.exponent;
    int64_t left_sig = static_cast<int64_t>((left.mantissa << 1) | 1);
    int64_t right_sig = static_cast<int64_t>((right.mantissa << 1) | 1);
    if (left_exp != right_exp) {
        const uint32_t left_magnitude = static_cast<uint32_t>(left_sig < 0 ? -left_sig : left_sig);
        const int left_top = 31 - __builtin_clz(left_magnitude);
        if (left_top < 23 && left_exp > 0) {
            const int shift = ((23 - left_top) < left_exp) ? (23 - left_top) : left_exp;
            left_sig <<= shift;
            left_exp -= shift;
        }
        const uint32_t right_magnitude = static_cast<uint32_t>(right_sig < 0 ? -right_sig : right_sig);
        const int right_top = 31 - __builtin_clz(right_magnitude);
        if (right_top < 23 && right_exp > 0) {
            const int shift = ((23 - right_top) < right_exp) ? (23 - right_top) : right_exp;
            right_sig <<= shift;
            right_exp -= shift;
        }
    }
    const int32_t exponent = (left_exp >= right_exp) ? left_exp : right_exp;
    int64_t left4 = left_sig << 2;
    int64_t right4 = right_sig << 2;
    if (left_exp < exponent) {
        left4 = shift_right_sticky_twos_complement(left4, exponent - left_exp);
    } else if (right_exp < exponent) {
        right4 = shift_right_sticky_twos_complement(right4, exponent - right_exp);
    }
    return pack_qf32_scaled4(left4 + right4, exponent, true);
}

inline uint32_t qf32_to_sf(uint32_t word) {
    const Qf32Value unpacked = unpack_qf32(word);
    if (unpacked.exponent == 0) return (unpacked.mantissa < 0) ? 0x80000000u : 0u;

    const int32_t mantissa25 = (unpacked.mantissa << 1) | 1;
    const uint32_t sign = (mantissa25 < 0) ? 0x80000000u : 0u;
    const uint32_t magnitude = (mantissa25 < 0) ? static_cast<uint32_t>(-static_cast<int64_t>(mantissa25))
                                                : static_cast<uint32_t>(mantissa25);
    const int top = 31 - __builtin_clz(magnitude);
    const int exponent = unpacked.exponent + (top - 23);
    const uint32_t significand = (top <= 23) ? (magnitude << (23 - top)) : (magnitude >> (top - 23));
    if (exponent <= 0) {
        const int right_shift = 1 - exponent;
        if (right_shift >= 25) return sign;
        return sign | ((significand >> right_shift) & 0x7fffffu);
    }
    if (exponent > 255) return sign | 0x7f800000u;
    return sign | (static_cast<uint32_t>(exponent) << 23) | (significand & 0x7fffffu);
}

inline uint32_t multiply_f16_to_qf32(uint16_t left_bits, uint16_t right_bits) {
    const uint32_t sign = ((left_bits ^ right_bits) >> 15) & 1u;
    const int32_t left_raw_exp = (left_bits >> 10) & 0x1f;
    const int32_t right_raw_exp = (right_bits >> 10) & 0x1f;
    const uint32_t left_fraction = left_bits & 0x3ffu;
    const uint32_t right_fraction = right_bits & 0x3ffu;
    if ((left_raw_exp == 0 && left_fraction == 0) || (right_raw_exp == 0 && right_fraction == 0)) {
        return sign ? 0xffffff00u : 0u;
    }
    const uint32_t left_mantissa = (left_raw_exp == 0) ? left_fraction : (0x400u | left_fraction);
    const uint32_t right_mantissa = (right_raw_exp == 0) ? right_fraction : (0x400u | right_fraction);
    const int32_t left_exp = (left_raw_exp == 0) ? -14 : (left_raw_exp - 15);
    const int32_t right_exp = (right_raw_exp == 0) ? -14 : (right_raw_exp - 15);
    const uint32_t product = left_mantissa * right_mantissa;
    int32_t exponent = left_exp + right_exp + 127;
    uint32_t magnitude = 0;
    if (product & (1u << 21)) {
        magnitude = product << 1;
        exponent += 1;
    } else {
        magnitude = product << 2;
    }
    const int32_t mantissa = sign ? static_cast<int32_t>(~magnitude) : static_cast<int32_t>(magnitude);
    return pack_qf32(mantissa, exponent);
}

inline int16_t f16_to_int16_round_nearest(uint16_t bits) {
    if ((bits & 0x7fffu) > 0x7c00u) return 32767;
    const float value = f16_to_f32(bits);
    if (value >= 32767.0f) return 32767;
    if (value <= -32768.0f) return -32768;
    return static_cast<int16_t>(std::nearbyintf(value));
}

inline int16_t f16_to_int16_truncate(uint16_t bits) {
    if ((bits & 0x7fffu) > 0x7c00u) return (bits & 0x8000u) ? -32768 : 32767;
    const float value = f16_to_f32(bits);
    if (value >= 32767.0f) return 32767;
    if (value <= -32768.0f) return -32768;
    return static_cast<int16_t>(value);
}

inline int8_t f16_to_int8_round_nearest(uint16_t bits) {
    if ((bits & 0x7fffu) > 0x7c00u) return 127;
    const float value = f16_to_f32(bits);
    if (value >= 127.0f) return 127;
    if (value <= -128.0f) return -128;
    return static_cast<int8_t>(std::nearbyintf(value));
}

constexpr uint8_t kReciprocalLookupTable[128] = {
    0xfe, 0xfa, 0xf6, 0xf2, 0xef, 0xeb, 0xe7, 0xe4, 0xe0, 0xdd, 0xd9, 0xd6, 0xd2, 0xcf, 0xcc, 0xc9,
    0xc6, 0xc2, 0xbf, 0xbc, 0xb9, 0xb6, 0xb3, 0xb1, 0xae, 0xab, 0xa8, 0xa5, 0xa3, 0xa0, 0x9d, 0x9b,
    0x98, 0x96, 0x93, 0x91, 0x8e, 0x8c, 0x8a, 0x87, 0x85, 0x83, 0x80, 0x7e, 0x7c, 0x7a, 0x78, 0x75,
    0x73, 0x71, 0x6f, 0x6d, 0x6b, 0x69, 0x67, 0x65, 0x63, 0x61, 0x5f, 0x5e, 0x5c, 0x5a, 0x58, 0x56,
    0x54, 0x53, 0x51, 0x4f, 0x4e, 0x4c, 0x4a, 0x49, 0x47, 0x45, 0x44, 0x42, 0x40, 0x3f, 0x3d, 0x3c,
    0x3a, 0x39, 0x37, 0x36, 0x34, 0x33, 0x32, 0x30, 0x2f, 0x2d, 0x2c, 0x2b, 0x29, 0x28, 0x27, 0x25,
    0x24, 0x23, 0x21, 0x20, 0x1f, 0x1e, 0x1c, 0x1b, 0x1a, 0x19, 0x17, 0x16, 0x15, 0x14, 0x13, 0x12,
    0x11, 0x0f, 0x0e, 0x0d, 0x0c, 0x0b, 0x0a, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x00,
};

constexpr uint8_t kInverseSquareRootLookupTable[128] = {
    0x69, 0x66, 0x63, 0x61, 0x5e, 0x5b, 0x59, 0x57, 0x54, 0x52, 0x50, 0x4d, 0x4b, 0x49, 0x47, 0x45,
    0x43, 0x41, 0x3f, 0x3d, 0x3b, 0x39, 0x37, 0x36, 0x34, 0x32, 0x30, 0x2f, 0x2d, 0x2c, 0x2a, 0x28,
    0x27, 0x25, 0x24, 0x22, 0x21, 0x1f, 0x1e, 0x1d, 0x1b, 0x1a, 0x19, 0x17, 0x16, 0x15, 0x14, 0x12,
    0x11, 0x10, 0x0f, 0x0d, 0x0c, 0x0b, 0x0a, 0x09, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
    0xfe, 0xfa, 0xf6, 0xf3, 0xef, 0xeb, 0xe8, 0xe4, 0xe1, 0xde, 0xdb, 0xd7, 0xd4, 0xd1, 0xce, 0xcb,
    0xc9, 0xc6, 0xc3, 0xc0, 0xbe, 0xbb, 0xb8, 0xb6, 0xb3, 0xb1, 0xaf, 0xac, 0xaa, 0xa8, 0xa5, 0xa3,
    0xa1, 0x9f, 0x9d, 0x9b, 0x99, 0x97, 0x95, 0x93, 0x91, 0x8f, 0x8d, 0x8b, 0x89, 0x87, 0x86, 0x84,
    0x82, 0x80, 0x7f, 0x7d, 0x7b, 0x7a, 0x78, 0x77, 0x75, 0x74, 0x72, 0x71, 0x6f, 0x6e, 0x6c, 0x6b,
};

inline bool is_f32_nan(uint32_t bits) {
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

inline bool is_f32_infinite(uint32_t bits) {
    return (bits & 0x7fffffffu) == 0x7f800000u;
}

inline bool is_f32_zero(uint32_t bits) {
    return (bits & 0x7fffffffu) == 0u;
}

inline bool is_f32_finite(uint32_t bits) {
    return ((bits >> 23) & 0xffu) != 0xffu;
}

inline uint32_t scale_f32_exponent(uint32_t bits, int exponent_delta) {
    return float_to_bits(std::ldexp(bits_to_float(bits), exponent_delta));
}

inline int single_reciprocal_common(uint32_t * numerator_io,
                                    uint32_t * denominator_io,
                                    uint32_t * result_out,
                                    uint8_t * adjust_out) {
    uint32_t numerator = *numerator_io;
    uint32_t denominator = *denominator_io;
    uint32_t result = 0;
    uint8_t adjust = 0;
    int valid = 0;
    if (is_f32_nan(numerator) || is_f32_nan(denominator) ||
        (is_f32_infinite(numerator) && is_f32_infinite(denominator)) ||
        (is_f32_zero(numerator) && is_f32_zero(denominator))) {
        result = numerator = denominator = 0xffffffffu;
    } else if (is_f32_zero(denominator) || is_f32_infinite(numerator)) {
        numerator = ((numerator ^ denominator) & 0x80000000u) | 0x7f800000u;
        denominator = 0x3f800000u;
        result = 0x3f800000u;
    } else if (is_f32_infinite(denominator) || is_f32_zero(numerator)) {
        numerator = (numerator ^ denominator) & 0x80000000u;
        denominator = 0x3f800000u;
        result = 0x3f800000u;
    } else {
        const int32_t numerator_exponent = static_cast<int32_t>((numerator >> 23) & 0xffu);
        const int32_t denominator_exponent = static_cast<int32_t>((denominator >> 23) & 0xffu);
        if ((numerator_exponent - denominator_exponent + 127) <= 23) {
            adjust = 0x80u;
            denominator = scale_f32_exponent(denominator, -64);
            numerator = scale_f32_exponent(numerator, 64);
        } else if ((numerator_exponent - denominator_exponent + 127) > (254 - 24)) {
            adjust = 0x40u;
            denominator = scale_f32_exponent(denominator, 32);
            numerator = scale_f32_exponent(numerator, -32);
        } else if (numerator_exponent <= 25) {
            denominator = scale_f32_exponent(denominator, 64);
            numerator = scale_f32_exponent(numerator, 64);
        } else if (denominator_exponent <= 1) {
            denominator = scale_f32_exponent(denominator, 32);
            numerator = scale_f32_exponent(numerator, 32);
        } else if (denominator_exponent > 252) {
            denominator = scale_f32_exponent(denominator, -32);
            numerator = scale_f32_exponent(numerator, -32);
        }
        result = 0;
        valid = 1;
    }
    *numerator_io = numerator;
    *denominator_io = denominator;
    *result_out = result;
    *adjust_out = adjust;
    return valid;
}

inline int single_inverse_square_root_common(uint32_t * radicand_io, uint32_t * result_out, uint8_t * adjust_out) {
    uint32_t radicand = *radicand_io;
    uint32_t result = 0;
    uint8_t adjust = 0;
    int valid = 0;
    if (is_f32_nan(radicand)) {
        result = radicand = 0xffffffffu;
    } else if (!is_f32_zero(radicand) && (radicand & 0x80000000u)) {
        result = radicand = 0xffffffffu;
    } else if (is_f32_infinite(radicand)) {
        radicand = 0xff800000u;
        result = 0xff800000u;
    } else if (is_f32_zero(radicand)) {
        result = 0x3f800000u;
    } else {
        const int32_t raw_exponent = static_cast<int32_t>((radicand >> 23) & 0xffu);
        const int32_t radicand_exponent = (raw_exponent == 0) ? 1 : raw_exponent;
        if (radicand_exponent <= 24) {
            radicand = scale_f32_exponent(radicand, 64);
            adjust = 0xe0u;
        }
        result = 0;
        valid = 1;
    }
    *radicand_io = radicand;
    *result_out = result;
    *adjust_out = adjust;
    return valid;
}

struct ExactAccumulator {
    __uint128_t mantissa = 0;
    int32_t exponent = 0;
    uint8_t sign = 0;
    uint8_t guard = 0;
    uint8_t round = 0;
    uint8_t sticky = 0;

    bool is_zero() const { return mantissa == 0 && (guard | round | sticky) == 0; }
};

inline ExactAccumulator exact_from_f32(uint32_t bits) {
    ExactAccumulator value;
    value.sign = static_cast<uint8_t>(bits >> 31);
    const int32_t raw_exponent = static_cast<int32_t>((bits >> 23) & 0xffu);
    const uint32_t fraction = bits & 0x7fffffu;
    if (raw_exponent == 0 && fraction == 0) return value;
    value.mantissa = (raw_exponent == 0) ? fraction : (0x800000u | fraction);
    value.exponent = (raw_exponent == 0) ? (1 - 127 - 23) : (raw_exponent - 127 - 23);
    return value;
}

inline ExactAccumulator exact_from_f16_product(uint16_t left, uint16_t right) {
    ExactAccumulator value;
    value.sign = static_cast<uint8_t>(((left ^ right) >> 15) & 1u);
    const int32_t left_exponent = static_cast<int32_t>((left >> 10) & 0x1fu);
    const int32_t right_exponent = static_cast<int32_t>((right >> 10) & 0x1fu);
    const uint32_t left_fraction = left & 0x3ffu;
    const uint32_t right_fraction = right & 0x3ffu;
    if ((left_exponent == 0 && left_fraction == 0) || (right_exponent == 0 && right_fraction == 0)) return value;
    const uint32_t left_mantissa = (left_exponent == 0) ? left_fraction : (0x400u | left_fraction);
    const uint32_t right_mantissa = (right_exponent == 0) ? right_fraction : (0x400u | right_fraction);
    value.mantissa = static_cast<__uint128_t>(left_mantissa) * static_cast<__uint128_t>(right_mantissa);
    value.exponent = ((left_exponent == 0) ? (1 - 15 - 10) : (left_exponent - 15 - 10)) +
                     ((right_exponent == 0) ? (1 - 15 - 10) : (right_exponent - 15 - 10));
    return value;
}

inline int highest_bit_uint128(__uint128_t value) {
    const uint64_t high = static_cast<uint64_t>(value >> 64);
    const uint64_t low = static_cast<uint64_t>(value);
    return high ? (127 - __builtin_clzll(high)) : (63 - __builtin_clzll(low));
}

inline ExactAccumulator exact_normalize_left(ExactAccumulator value, int amount) {
    if (amount <= 0) return value;
    if (amount == 1) {
        value.exponent -= 1;
        value.mantissa = (value.mantissa << 1) | value.guard;
        value.guard = value.round;
        value.round = value.sticky;
        return value;
    }
    value.exponent -= amount;
    if (amount == 2) {
        value.mantissa = (value.mantissa << 2) | (static_cast<__uint128_t>(value.guard) << 1) | value.round;
        value.guard = value.sticky;
        value.round = value.sticky;
        return value;
    }
    __uint128_t tail = (static_cast<__uint128_t>(value.guard) << (amount - 1)) |
                       (static_cast<__uint128_t>(value.round) << (amount - 2));
    if (value.sticky) {
        const __uint128_t low_mask = (amount - 2 >= 128) ? ~static_cast<__uint128_t>(0)
                                                         : ((static_cast<__uint128_t>(1) << (amount - 2)) - 1);
        tail |= low_mask;
    }
    value.mantissa = (value.mantissa << amount) | tail;
    value.guard = value.sticky;
    value.round = value.sticky;
    return value;
}

inline ExactAccumulator exact_normalize_right(ExactAccumulator value, int amount) {
    if (amount <= 0) return value;
    if (amount > 130) {
        value.sticky =
            static_cast<uint8_t>((value.sticky | value.round | value.guard | (value.mantissa != 0 ? 1 : 0)) != 0);
        value.guard = 0;
        value.round = 0;
        value.mantissa = 0;
        value.exponent += amount;
        return value;
    }
    value.exponent += amount;
    if (amount == 1) {
        value.sticky = static_cast<uint8_t>((value.sticky | value.round) != 0);
        value.round = value.guard;
        value.guard = static_cast<uint8_t>(value.mantissa & 1u);
        value.mantissa >>= 1;
        return value;
    }
    if (amount == 2) {
        value.sticky = static_cast<uint8_t>((value.sticky | value.round | value.guard) != 0);
        value.round = static_cast<uint8_t>(value.mantissa & 1u);
        value.guard = static_cast<uint8_t>((value.mantissa >> 1) & 1u);
        value.mantissa >>= 2;
        return value;
    }
    if (amount <= 128) {
        const int dropped_low = amount - 2;
        const __uint128_t mask = (static_cast<__uint128_t>(1) << dropped_low) - 1;
        const uint8_t low_nonzero = (value.mantissa & mask) != 0 ? 1u : 0u;
        value.sticky = static_cast<uint8_t>((value.sticky | value.round | value.guard | low_nonzero) != 0);
        value.round = static_cast<uint8_t>((value.mantissa >> (amount - 2)) & 1u);
        value.guard = static_cast<uint8_t>((value.mantissa >> (amount - 1)) & 1u);
        value.mantissa = (amount == 128) ? 0 : (value.mantissa >> amount);
        return value;
    }
    if (amount == 129) {
        const __uint128_t mask = (static_cast<__uint128_t>(1) << 127) - 1;
        const uint8_t low_nonzero = (value.mantissa & mask) != 0 ? 1u : 0u;
        value.sticky = static_cast<uint8_t>((value.sticky | value.round | value.guard | low_nonzero) != 0);
        value.round = static_cast<uint8_t>((value.mantissa >> 127) & 1u);
        value.guard = 0;
        value.mantissa = 0;
        return value;
    }
    value.sticky =
        static_cast<uint8_t>((value.sticky | value.round | value.guard | (value.mantissa != 0 ? 1 : 0)) != 0);
    value.round = 0;
    value.guard = 0;
    value.mantissa = 0;
    return value;
}

inline ExactAccumulator exact_add(ExactAccumulator left, ExactAccumulator right) {
    if (left.is_zero()) return right;
    if (right.is_zero()) return left;
    if (right.exponent > left.exponent || (right.exponent == left.exponent && right.mantissa > left.mantissa)) {
        const ExactAccumulator temporary = left;
        left = right;
        right = temporary;
    }
    if (left.exponent > right.exponent) {
        const int difference = left.exponent - right.exponent;
        int shift_amount = 0;
        if (left.mantissa == 0) {
            shift_amount = difference;
        } else {
            const int top = highest_bit_uint128(left.mantissa);
            if (top < 126) shift_amount = std::min(difference, 126 - top);
        }
        if (shift_amount > 0) left = exact_normalize_left(left, shift_amount);
    }
    if (left.exponent > right.exponent) {
        right = exact_normalize_right(right, left.exponent - right.exponent);
    }
    if (right.mantissa > left.mantissa) {
        const ExactAccumulator temporary = left;
        left = right;
        right = temporary;
    }
    ExactAccumulator result;
    result.sign = left.sign;
    result.exponent = left.exponent;
    if (left.sign == right.sign) {
        result.mantissa = left.mantissa + right.mantissa;
        result.guard = right.guard;
        result.round = right.round;
        result.sticky = right.sticky;
    } else {
        const int borrow = (right.guard << 2) | (right.round << 1) | right.sticky;
        result.mantissa = left.mantissa - right.mantissa - (borrow != 0 ? 1u : 0u);
        if (borrow != 0) {
            const int remainder = 8 - borrow;
            result.guard = static_cast<uint8_t>((remainder >> 2) & 1);
            result.round = static_cast<uint8_t>((remainder >> 1) & 1);
            result.sticky = static_cast<uint8_t>(remainder & 1);
        }
    }
    return result;
}

inline uint32_t exact_round_f32(ExactAccumulator value, int32_t scale, uint8_t zero_sign) {
    if (value.is_zero()) return static_cast<uint32_t>(zero_sign) << 31;
    value.exponent += scale;
    if (value.mantissa != 0) {
        const int top = highest_bit_uint128(value.mantissa);
        if (top > 23) value = exact_normalize_right(value, top - 23);
        else if (top < 23) value = exact_normalize_left(value, 23 - top);
    } else {
        while ((value.mantissa & (static_cast<__uint128_t>(1) << 23)) == 0) {
            value = exact_normalize_left(value, 1);
        }
    }
    int32_t biased_exponent = value.exponent + 150;
    if (biased_exponent <= 0) {
        value = exact_normalize_right(value, 1 - biased_exponent);
        biased_exponent = 1;
    }
    if (value.guard && (value.round || value.sticky || (value.mantissa & 1u))) {
        value.mantissa += 1;
    }
    if ((value.mantissa >> 24) != 0) {
        value.mantissa >>= 1;
        biased_exponent += 1;
    }
    const uint32_t sign_bit = static_cast<uint32_t>(value.sign) << 31;
    if (biased_exponent >= 255) return sign_bit | 0x7f800000u;
    const uint32_t mantissa32 = static_cast<uint32_t>(value.mantissa);
    if ((mantissa32 & 0x800000u) == 0) return sign_bit | (mantissa32 & 0x7fffffu);
    return sign_bit | (static_cast<uint32_t>(biased_exponent) << 23) | (mantissa32 & 0x7fffffu);
}

inline uint64_t exact_round_f64(ExactAccumulator value) {
    if (value.is_zero()) return 0;
    if (value.mantissa != 0) {
        const int top = highest_bit_uint128(value.mantissa);
        if (top > 52) value = exact_normalize_right(value, top - 52);
        else if (top < 52) value = exact_normalize_left(value, 52 - top);
    } else {
        while ((value.mantissa & (static_cast<__uint128_t>(1) << 52)) == 0) {
            value = exact_normalize_left(value, 1);
        }
    }
    int32_t biased_exponent = value.exponent + 1023 + 52;
    if (biased_exponent <= 0) {
        value = exact_normalize_right(value, 1 - biased_exponent);
        biased_exponent = 1;
    }
    if (value.guard && (value.round || value.sticky || (value.mantissa & 1u))) {
        value.mantissa += 1;
    }
    if ((value.mantissa >> 53) != 0) {
        value.mantissa >>= 1;
        biased_exponent += 1;
    }
    const uint64_t sign_bit = static_cast<uint64_t>(value.sign) << 63;
    if (biased_exponent >= 0x7ff) return sign_bit | 0x7ff0000000000000ull;
    const uint64_t mantissa64 = static_cast<uint64_t>(value.mantissa);
    if ((mantissa64 & (1ull << 52)) == 0) return sign_bit | (mantissa64 & 0xfffffffffffffull);
    return sign_bit | (static_cast<uint64_t>(biased_exponent) << 52) | (mantissa64 & 0xfffffffffffffull);
}

using Uint8x128 = uint8_t __attribute__((vector_size(128)));

template <int Stage, size_t... Indices>
__attribute__((always_inline)) inline void apply_delta_stage_impl(Uint8x128 & current,
                                                                  const Uint8x128 & control,
                                                                  std::index_sequence<Indices...>) {
    constexpr size_t kDistance = size_t{1} << Stage;
    const Uint8x128 swapped = __builtin_shufflevector(current, current, (Indices ^ kDistance)...);
    const Uint8x128 bit = (control >> static_cast<uint8_t>(Stage)) & static_cast<uint8_t>(1);
    const Uint8x128 mask = static_cast<uint8_t>(0) - bit;
    current = (current & ~mask) | (swapped & mask);
}

template <int Stage>
__attribute__((always_inline)) inline void apply_delta_stage(Uint8x128 & current, const Uint8x128 & control) {
    apply_delta_stage_impl<Stage>(current, control, std::make_index_sequence<128>{});
}

}

extern "C" {

uint32_t dsp_sfrecipa(uint32_t numerator, uint32_t denominator, uint8_t * predicate_out) {
    uint32_t adjusted_numerator = numerator;
    uint32_t adjusted_denominator = denominator;
    uint32_t result = 0;
    uint8_t adjust = 0;
    if (single_reciprocal_common(&adjusted_numerator, &adjusted_denominator, &result, &adjust)) {
        if (predicate_out != nullptr) *predicate_out = adjust;
        const uint32_t index = (adjusted_denominator >> 16) & 0x7fu;
        const uint32_t mantissa = (static_cast<uint32_t>(kReciprocalLookupTable[index]) << 15) | 1u;
        const int32_t denominator_exponent = static_cast<int32_t>((adjusted_denominator >> 23) & 0xffu);
        const int32_t exponent = 127 - (denominator_exponent - 127) - 1;
        result = (adjusted_denominator & 0x80000000u) |
                 ((static_cast<uint32_t>(exponent) & 0xffu) << 23) |
                 (mantissa & 0x7fffffu);
    } else if (predicate_out != nullptr) {
        *predicate_out = 0;
    }
    return result;
}

uint32_t dsp_sffixupn(uint32_t numerator, uint32_t denominator) {
    uint32_t adjusted_numerator = numerator;
    uint32_t adjusted_denominator = denominator;
    uint32_t result = 0;
    uint8_t adjust = 0;
    single_reciprocal_common(&adjusted_numerator, &adjusted_denominator, &result, &adjust);
    return adjusted_numerator;
}

uint32_t dsp_sffixupd(uint32_t numerator, uint32_t denominator) {
    uint32_t adjusted_numerator = numerator;
    uint32_t adjusted_denominator = denominator;
    uint32_t result = 0;
    uint8_t adjust = 0;
    single_reciprocal_common(&adjusted_numerator, &adjusted_denominator, &result, &adjust);
    return adjusted_denominator;
}

uint32_t dsp_sffixupr(uint32_t radicand) {
    uint32_t adjusted_radicand = radicand;
    uint32_t result = 0;
    uint8_t adjust = 0;
    single_inverse_square_root_common(&adjusted_radicand, &result, &adjust);
    return adjusted_radicand;
}

uint32_t dsp_sfinvsqrta(uint32_t radicand, uint8_t * predicate_out) {
    uint32_t adjusted_radicand = radicand;
    uint32_t result = 0;
    uint8_t adjust = 0;
    if (single_inverse_square_root_common(&adjusted_radicand, &result, &adjust)) {
        if (predicate_out != nullptr) *predicate_out = adjust;
        const uint32_t index = (adjusted_radicand >> 17) & 0x7fu;
        const uint32_t mantissa = static_cast<uint32_t>(kInverseSquareRootLookupTable[index]) << 15;
        const int32_t radicand_exponent = static_cast<int32_t>((adjusted_radicand >> 23) & 0xffu);
        const int32_t exponent = 127 - ((radicand_exponent - 127) >> 1) - 1;
        result = (adjusted_radicand & 0x80000000u) |
                 ((static_cast<uint32_t>(exponent) & 0xffu) << 23) |
                 (mantissa & 0x7fffffu);
    } else if (predicate_out != nullptr) {
        *predicate_out = 0;
    }
    return result;
}

uint32_t dsp_sffma_lib(uint32_t accumulator, uint32_t left, uint32_t right, uint32_t is_subtract) {
    if (is_subtract != 0) left ^= 0x80000000u;
    const bool accumulator_infinite = is_f32_infinite(accumulator);
    const bool left_infinite = is_f32_infinite(left);
    const bool right_infinite = is_f32_infinite(right);
    const bool left_finite = is_f32_finite(left);
    const bool right_finite = is_f32_finite(right);
    const bool is_infinite_product = (left_infinite && right_infinite) ||
                                     (left_infinite && right_finite && !is_f32_zero(right)) ||
                                     (right_infinite && left_finite && !is_f32_zero(left));
    const bool infinite_minus_infinite =
        accumulator_infinite && is_infinite_product && (((left ^ accumulator ^ right) >> 31) != 0);
    const bool has_infinite_input = accumulator_infinite || left_infinite || right_infinite;
    const bool is_zero_product = (is_f32_zero(left) && right_finite) || (is_f32_zero(right) && left_finite);

    if (is_f32_nan(accumulator) || is_f32_nan(left) || is_f32_nan(right)) return 0xffffffffu;
    uint32_t result = accumulator;
    if (!(is_f32_zero(accumulator) && is_zero_product)) {
        const float temporary = std::fmaf(bits_to_float(left), bits_to_float(right), bits_to_float(accumulator));
        result = float_to_bits(temporary);
        if (is_f32_nan(result)) result = 0xffffffffu;
    }
    if (is_f32_infinite(result) && !has_infinite_input) result -= 1u;
    if (infinite_minus_infinite) result = 0u;
    return result;
}

uint32_t dsp_sffma_sc(uint32_t accumulator, uint32_t left, uint32_t right, uint32_t predicate_scale) {
    if (is_f32_nan(accumulator) || is_f32_nan(left) || is_f32_nan(right)) return 0xffffffffu;
    const bool left_finite = is_f32_finite(left);
    const bool right_finite = is_f32_finite(right);
    const bool is_zero_product = (is_f32_zero(left) && right_finite) || (is_f32_zero(right) && left_finite);
    if (is_f32_zero(accumulator) && is_zero_product) return accumulator;

    const bool accumulator_infinite = is_f32_infinite(accumulator);
    const bool left_infinite = is_f32_infinite(left);
    const bool right_infinite = is_f32_infinite(right);
    if (accumulator_infinite || left_infinite || right_infinite) {
        const float temporary = std::fmaf(bits_to_float(left), bits_to_float(right), bits_to_float(accumulator));
        const uint32_t bits = float_to_bits(temporary);
        return is_f32_nan(bits) ? 0xffffffffu : bits;
    }

    const int32_t scale = static_cast<int32_t>(static_cast<int8_t>(predicate_scale & 0xffu));
    const ExactAccumulator left_value = exact_from_f32(left);
    const ExactAccumulator right_value = exact_from_f32(right);
    ExactAccumulator product;
    if (!left_value.is_zero() && !right_value.is_zero()) {
        product.sign = left_value.sign ^ right_value.sign;
        product.mantissa = left_value.mantissa * right_value.mantissa;
        product.exponent = left_value.exponent + right_value.exponent;
    }
    const ExactAccumulator accumulator_value = exact_from_f32(accumulator);
    const ExactAccumulator sum = exact_add(product, accumulator_value);
    const uint8_t zero_sign = (accumulator_value.is_zero() && product.is_zero())
                                  ? static_cast<uint8_t>((accumulator >> 31) & 1u)
                                  : 0u;
    return exact_round_f32(sum, scale, zero_sign);
}

uint64_t dsp_dfmpyfix(uint64_t left, uint64_t right) {
    const auto is_subnormal = [](uint64_t bits) {
        return (((bits >> 52) & 0x7ffull) == 0ull) && ((bits & 0xfffffffffffffull) != 0ull);
    };
    const auto is_normal = [](uint64_t bits) {
        const uint64_t exponent = (bits >> 52) & 0x7ffull;
        return exponent > 0ull && exponent < 0x7ffull;
    };
    const auto is_large = [](uint64_t bits) { return ((bits >> 52) & 0x7ffull) >= 512ull; };

    if (is_subnormal(left) && is_large(right) && is_normal(right)) {
        return double_to_bits(bits_to_double(left) * 0x1.0p52);
    }
    if (is_subnormal(right) && is_large(left) && is_normal(left)) {
        return double_to_bits(bits_to_double(left) * 0x1.0p-52);
    }
    return left;
}

uint64_t dsp_dfmpyll(uint64_t left, uint64_t right) {
    const uint64_t product = static_cast<uint64_t>(static_cast<uint32_t>(left)) *
                             static_cast<uint64_t>(static_cast<uint32_t>(right));
    uint64_t result = (product >> 32) << 1;
    if (static_cast<uint32_t>(product) != 0u) result |= 1ull;
    return result;
}

uint64_t dsp_dfmpylh(uint64_t accumulator, uint64_t left, uint64_t right) {
    const uint64_t high_right = 0x00100000ull | ((right >> 32) & 0xfffffull);
    return accumulator + ((static_cast<uint64_t>(static_cast<uint32_t>(left)) * high_right) << 1);
}

uint64_t dsp_dfmpyhh(uint64_t accumulator, uint64_t left, uint64_t right) {
    const auto is_zero = [](uint64_t bits) { return (bits & 0x7fffffffffffffffull) == 0ull; };
    const auto is_infinite_or_nan = [](uint64_t bits) { return ((bits >> 52) & 0x7ffull) == 0x7ffull; };
    const auto is_normal = [](uint64_t bits) {
        const uint64_t exponent = (bits >> 52) & 0x7ffull;
        return exponent > 0ull && exponent < 0x7ffull;
    };

    if (is_zero(left) || is_infinite_or_nan(left) || is_zero(right) || is_infinite_or_nan(right)) {
        const uint64_t bits = double_to_bits(bits_to_double(left) * bits_to_double(right));
        return (((bits & 0x7fffffffffffffffull) > 0x7ff0000000000000ull) ? 0xffffffffffffffffull : bits);
    }

    const uint8_t sticky = static_cast<uint8_t>(accumulator & 1ull);
    const uint64_t shifted_accumulator = accumulator >> 1;
    const uint64_t left_mantissa = (is_normal(left) ? (1ull << 52) : 0ull) | (left & 0xfffffffffffffull);
    const uint64_t right_mantissa = (is_normal(right) ? (1ull << 52) : 0ull) | (right & 0xfffffffffffffull);
    const uint64_t high_product = (left_mantissa >> 32) * (right_mantissa >> 32);

    ExactAccumulator result;
    result.mantissa = static_cast<__uint128_t>(shifted_accumulator) + (static_cast<__uint128_t>(high_product) << 32);
    result.sticky = sticky;
    const int32_t left_exponent = is_normal(left) ? static_cast<int32_t>((left >> 52) & 0x7ffull) : 1;
    const int32_t right_exponent = is_normal(right) ? static_cast<int32_t>((right >> 52) & 0x7ffull) : 1;
    result.exponent = left_exponent + right_exponent - 2046 - 72;
    if (!is_normal(left) || !is_normal(right)) {
        result.sticky = 1;
        result.exponent = -4096;
    }
    result.sign = static_cast<uint8_t>(((left ^ right) >> 63) & 1ull);
    return exact_round_f64(result);
}

void dsp_hvx_vadd_qf32(uint8_t * __restrict destination,
                       const uint8_t * __restrict left,
                       const uint8_t * __restrict right) {
    auto * __restrict output = reinterpret_cast<uint32_t *>(__builtin_assume_aligned(destination, 64));
    const auto * __restrict left_words = reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(left, 64));
    const auto * __restrict right_words = reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(right, 64));
    for (int lane = 0; lane < 32; ++lane) {
        output[lane] = add_qf32(unpack_qf32(left_words[lane]), unpack_qf32(right_words[lane]));
    }
}

void dsp_hvx_vadd_qf32_sf(uint8_t * __restrict destination,
                          const uint8_t * __restrict left,
                          const uint8_t * __restrict right) {
    auto * __restrict output = reinterpret_cast<uint32_t *>(__builtin_assume_aligned(destination, 64));
    const auto * __restrict left_words = reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(left, 64));
    const auto * __restrict right_words = reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(right, 64));
    for (int lane = 0; lane < 32; ++lane) output[lane] = add_qf32_from_sf(left_words[lane], right_words[lane]);
}

void dsp_hvx_vmpy_qf32_hf(uint8_t * __restrict destination_low,
                          uint8_t * __restrict destination_high,
                          const uint8_t * __restrict left,
                          const uint8_t * __restrict right) {
    auto * __restrict output_low = reinterpret_cast<uint32_t *>(__builtin_assume_aligned(destination_low, 64));
    auto * __restrict output_high = reinterpret_cast<uint32_t *>(__builtin_assume_aligned(destination_high, 64));
    const auto * __restrict left_halves = reinterpret_cast<const uint16_t *>(__builtin_assume_aligned(left, 64));
    const auto * __restrict right_halves = reinterpret_cast<const uint16_t *>(__builtin_assume_aligned(right, 64));
    for (int lane = 0; lane < 32; ++lane) {
        output_low[lane] = multiply_f16_to_qf32(left_halves[2 * lane], right_halves[2 * lane]);
        output_high[lane] = multiply_f16_to_qf32(left_halves[2 * lane + 1], right_halves[2 * lane + 1]);
    }
}

void dsp_hvx_vconv_sf_qf32(uint8_t * __restrict destination, const uint8_t * __restrict source) {
    auto * __restrict output = reinterpret_cast<uint32_t *>(__builtin_assume_aligned(destination, 64));
    const auto * __restrict input = reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(source, 64));
    for (int lane = 0; lane < 32; ++lane) output[lane] = qf32_to_sf(input[lane]);
}

void dsp_hvx_vdmpy_sf_hf_acc(uint8_t * __restrict accumulator,
                             const uint8_t * __restrict left,
                             const uint8_t * __restrict right) {
    auto * __restrict output = reinterpret_cast<uint32_t *>(__builtin_assume_aligned(accumulator, 64));
    const auto * __restrict left_halves = reinterpret_cast<const uint16_t *>(__builtin_assume_aligned(left, 64));
    const auto * __restrict right_halves = reinterpret_cast<const uint16_t *>(__builtin_assume_aligned(right, 64));
    const auto is_f16_finite = [](uint16_t bits) { return ((bits >> 10) & 0x1fu) != 0x1fu; };
    for (int lane = 0; lane < 32; ++lane) {
        const uint32_t accumulator_bits = output[lane];
        const uint16_t left0 = left_halves[2 * lane];
        const uint16_t right0 = right_halves[2 * lane];
        const uint16_t left1 = left_halves[2 * lane + 1];
        const uint16_t right1 = right_halves[2 * lane + 1];
        if (!is_f32_finite(accumulator_bits) || !is_f16_finite(left0) || !is_f16_finite(right0) ||
            !is_f16_finite(left1) || !is_f16_finite(right1)) {
            const double product0 = static_cast<double>(f16_to_f32(left0)) * static_cast<double>(f16_to_f32(right0));
            const double product1 = static_cast<double>(f16_to_f32(left1)) * static_cast<double>(f16_to_f32(right1));
            const double sum = static_cast<double>(bits_to_float(accumulator_bits)) + product0 + product1;
            output[lane] = canonicalize_f32_nan(float_to_bits(static_cast<float>(sum)));
            continue;
        }
        const double product0_double = static_cast<double>(f16_to_f32(left0)) * static_cast<double>(f16_to_f32(right0));
        const double product1_double = static_cast<double>(f16_to_f32(left1)) * static_cast<double>(f16_to_f32(right1));
        const double accumulator_double = static_cast<double>(bits_to_float(accumulator_bits));
        const double pair_sum = product0_double + product1_double;
        const double pair_virtual = pair_sum - product0_double;
        const double pair_error =
            (product0_double - (pair_sum - pair_virtual)) + (product1_double - pair_virtual);
        const double total_sum = pair_sum + accumulator_double;
        const double total_virtual = total_sum - pair_sum;
        const double total_error =
            (pair_sum - (total_sum - total_virtual)) + (accumulator_double - total_virtual);
        if (pair_error == 0.0 && total_error == 0.0) {
            if (total_sum == 0.0) {
                const uint32_t zero_sign =
                    (accumulator_double == 0.0 && product0_double == 0.0 && product1_double == 0.0)
                        ? ((accumulator_bits >> 31) & (((left0 ^ right0) >> 15) & 1u) & (((left1 ^ right1) >> 15) & 1u))
                        : 0u;
                output[lane] = zero_sign << 31;
            } else {
                output[lane] = float_to_bits(static_cast<float>(total_sum));
            }
            continue;
        }
        const double absolute_total_sum = std::fabs(total_sum);
        if (absolute_total_sum >= 0x1.0p-120 && absolute_total_sum < 0x1.0p127 &&
            (std::fabs(pair_error) + std::fabs(total_error)) < absolute_total_sum * 0x1.0p-50) {
            const uint64_t low_29_bits = double_to_bits(total_sum) & 0x1fffffffull;
            const uint64_t midpoint_distance =
                (low_29_bits >= 0x10000000ull) ? (low_29_bits - 0x10000000ull) : (0x10000000ull - low_29_bits);
            if (midpoint_distance > 16ull) {
                output[lane] = float_to_bits(static_cast<float>(total_sum));
                continue;
            }
        }
        const ExactAccumulator product0 = exact_from_f16_product(left0, right0);
        const ExactAccumulator product1 = exact_from_f16_product(left1, right1);
        const ExactAccumulator product_sum = exact_add(product0, product1);
        const ExactAccumulator accumulator_value = exact_from_f32(accumulator_bits);
        const ExactAccumulator sum = exact_add(product_sum, accumulator_value);
        const uint8_t zero_sign =
            (accumulator_value.is_zero() && product0.is_zero() && product1.is_zero())
                ? static_cast<uint8_t>(accumulator_value.sign & product0.sign & product1.sign)
                : 0u;
        output[lane] = exact_round_f32(sum, 0, zero_sign);
    }
}

void dsp_hvx_vcvt_hf_sf(uint8_t * destination, const uint8_t * even_sf, const uint8_t * odd_sf) {
    auto * output = reinterpret_cast<uint16_t *>(destination);
    const auto * even_words = reinterpret_cast<const uint32_t *>(even_sf);
    const auto * odd_words = reinterpret_cast<const uint32_t *>(odd_sf);
    for (int lane = 0; lane < 32; ++lane) {
        output[2 * lane] = f32_to_f16(bits_to_float(even_words[lane]));
        output[2 * lane + 1] = f32_to_f16(bits_to_float(odd_words[lane]));
    }
}

void dsp_hvx_vcvt_sf_hf(uint8_t * destination_low, uint8_t * destination_high, const uint8_t * source) {
    auto * output_low = reinterpret_cast<uint32_t *>(destination_low);
    auto * output_high = reinterpret_cast<uint32_t *>(destination_high);
    const auto * input = reinterpret_cast<const uint16_t *>(source);
    for (int lane = 0; lane < 32; ++lane) {
        output_low[lane] = canonicalize_f32_nan(float_to_bits(f16_to_f32(input[2 * lane])));
        output_high[lane] = canonicalize_f32_nan(float_to_bits(f16_to_f32(input[2 * lane + 1])));
    }
}

void dsp_hvx_vcvt_b_hf(uint8_t * destination, const uint8_t * first_half, const uint8_t * second_half) {
    auto * output = reinterpret_cast<int8_t *>(destination);
    const auto * input0 = reinterpret_cast<const uint16_t *>(first_half);
    const auto * input1 = reinterpret_cast<const uint16_t *>(second_half);
    for (int lane = 0; lane < 32; ++lane) {
        output[4 * lane + 0] = f16_to_int8_round_nearest(input0[2 * lane + 0]);
        output[4 * lane + 1] = f16_to_int8_round_nearest(input0[2 * lane + 1]);
        output[4 * lane + 2] = f16_to_int8_round_nearest(input1[2 * lane + 0]);
        output[4 * lane + 3] = f16_to_int8_round_nearest(input1[2 * lane + 1]);
    }
}

void dsp_hvx_vcvt_h_hf(uint8_t * destination, const uint8_t * source) {
    auto * output = reinterpret_cast<int16_t *>(destination);
    const auto * input = reinterpret_cast<const uint16_t *>(source);
    for (int lane = 0; lane < 64; ++lane) output[lane] = f16_to_int16_round_nearest(input[lane]);
}

void dsp_hvx_vcvt_hf_h(uint8_t * destination, const uint8_t * source) {
    auto * output = reinterpret_cast<uint16_t *>(destination);
    const auto * input = reinterpret_cast<const int16_t *>(source);
    for (int lane = 0; lane < 64; ++lane) output[lane] = f32_to_f16(static_cast<float>(input[lane]));
}

void dsp_hvx_vconv_h_hf(uint8_t * destination, const uint8_t * source) {
    auto * output = reinterpret_cast<int16_t *>(destination);
    const auto * input = reinterpret_cast<const uint16_t *>(source);
    for (int lane = 0; lane < 64; ++lane) output[lane] = f16_to_int16_truncate(input[lane]);
}

void dsp_hvx_vconv_hf_h(uint8_t * destination, const uint8_t * source) {
    dsp_hvx_vcvt_hf_h(destination, source);
}

void dsp_hvx_vadd_hf_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right) {
    auto * output = reinterpret_cast<uint16_t *>(destination);
    const auto * left_halves = reinterpret_cast<const uint16_t *>(left);
    const auto * right_halves = reinterpret_cast<const uint16_t *>(right);
    for (int lane = 0; lane < 64; ++lane) {
        _Float16 left_value;
        _Float16 right_value;
        std::memcpy(&left_value, &left_halves[lane], 2);
        std::memcpy(&right_value, &right_halves[lane], 2);
        const _Float16 result = left_value + right_value;
        uint16_t bits;
        std::memcpy(&bits, &result, 2);
        output[lane] = canonicalize_f16_nan(bits);
    }
}

void dsp_hvx_vsub_hf_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right) {
    auto * output = reinterpret_cast<uint16_t *>(destination);
    const auto * left_halves = reinterpret_cast<const uint16_t *>(left);
    const auto * right_halves = reinterpret_cast<const uint16_t *>(right);
    for (int lane = 0; lane < 64; ++lane) {
        _Float16 left_value;
        _Float16 right_value;
        std::memcpy(&left_value, &left_halves[lane], 2);
        std::memcpy(&right_value, &right_halves[lane], 2);
        const _Float16 result = left_value - right_value;
        uint16_t bits;
        std::memcpy(&bits, &result, 2);
        output[lane] = canonicalize_f16_nan(bits);
    }
}

void dsp_hvx_vmpy_hf_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right) {
    auto * output = reinterpret_cast<uint16_t *>(destination);
    const auto * left_halves = reinterpret_cast<const uint16_t *>(left);
    const auto * right_halves = reinterpret_cast<const uint16_t *>(right);
    for (int lane = 0; lane < 64; ++lane) {
        _Float16 left_value;
        _Float16 right_value;
        std::memcpy(&left_value, &left_halves[lane], 2);
        std::memcpy(&right_value, &right_halves[lane], 2);
        const _Float16 result = left_value * right_value;
        uint16_t bits;
        std::memcpy(&bits, &result, 2);
        output[lane] = canonicalize_f16_nan(bits);
    }
}

void dsp_hvx_vmax_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right) {
    auto * output = reinterpret_cast<uint16_t *>(destination);
    const auto * left_halves = reinterpret_cast<const uint16_t *>(left);
    const auto * right_halves = reinterpret_cast<const uint16_t *>(right);
    for (int lane = 0; lane < 64; ++lane) {
        output[lane] = (f16_order_key(left_halves[lane]) >= f16_order_key(right_halves[lane])) ? left_halves[lane]
                                                                                               : right_halves[lane];
    }
}

void dsp_hvx_vmin_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right) {
    auto * output = reinterpret_cast<uint16_t *>(destination);
    const auto * left_halves = reinterpret_cast<const uint16_t *>(left);
    const auto * right_halves = reinterpret_cast<const uint16_t *>(right);
    for (int lane = 0; lane < 64; ++lane) {
        output[lane] = (f16_order_key(left_halves[lane]) <= f16_order_key(right_halves[lane])) ? left_halves[lane]
                                                                                               : right_halves[lane];
    }
}

void dsp_hvx_vgthf(uint8_t * predicate_destination, const uint8_t * left, const uint8_t * right) {
    const auto * left_halves = reinterpret_cast<const uint16_t *>(left);
    const auto * right_halves = reinterpret_cast<const uint16_t *>(right);
    for (int lane = 0; lane < 64; ++lane) {
        const bool both_zero = ((left_halves[lane] | right_halves[lane]) & 0x7fffu) == 0;
        const bool greater = !both_zero && (f16_order_key(left_halves[lane]) > f16_order_key(right_halves[lane]));
        const uint8_t mask = greater ? 0xff : 0x00;
        predicate_destination[2 * lane] = mask;
        predicate_destination[2 * lane + 1] = mask;
    }
}

void dsp_hvx_vdelta(uint8_t * __restrict destination,
                    const uint8_t * __restrict source,
                    const uint8_t * __restrict control) {
    Uint8x128 current;
    Uint8x128 control_vector;
    std::memcpy(&current, __builtin_assume_aligned(source, 64), 128);
    std::memcpy(&control_vector, __builtin_assume_aligned(control, 64), 128);
    apply_delta_stage<6>(current, control_vector);
    apply_delta_stage<5>(current, control_vector);
    apply_delta_stage<4>(current, control_vector);
    apply_delta_stage<3>(current, control_vector);
    apply_delta_stage<2>(current, control_vector);
    apply_delta_stage<1>(current, control_vector);
    apply_delta_stage<0>(current, control_vector);
    std::memcpy(__builtin_assume_aligned(destination, 64), &current, 128);
}

void dsp_hvx_vrdelta(uint8_t * __restrict destination,
                     const uint8_t * __restrict source,
                     const uint8_t * __restrict control) {
    Uint8x128 current;
    Uint8x128 control_vector;
    std::memcpy(&current, __builtin_assume_aligned(source, 64), 128);
    std::memcpy(&control_vector, __builtin_assume_aligned(control, 64), 128);
    apply_delta_stage<0>(current, control_vector);
    apply_delta_stage<1>(current, control_vector);
    apply_delta_stage<2>(current, control_vector);
    apply_delta_stage<3>(current, control_vector);
    apply_delta_stage<4>(current, control_vector);
    apply_delta_stage<5>(current, control_vector);
    apply_delta_stage<6>(current, control_vector);
    std::memcpy(__builtin_assume_aligned(destination, 64), &current, 128);
}

void dsp_hvx_vlutvvb(uint8_t * __restrict destination,
                     const uint8_t * __restrict indices,
                     const uint8_t * __restrict table,
                     uint32_t selector) {
    const uint8_t match = static_cast<uint8_t>((selector & 7u) << 5);
    const uint32_t base = ((selector & 1u) << 6) | ((selector >> 1) & 1u);
    auto * __restrict out = static_cast<uint8_t *>(__builtin_assume_aligned(destination, 64));
    const auto * __restrict idx_ptr = static_cast<const uint8_t *>(__builtin_assume_aligned(indices, 64));
    const auto * __restrict tbl_ptr = static_cast<const uint8_t *>(__builtin_assume_aligned(table, 64));
    alignas(32) uint8_t lut[32];
    for (int k = 0; k < 32; ++k) lut[k] = tbl_ptr[base + 2 * k];
    for (int i = 0; i < 128; ++i) {
        const uint8_t idx = idx_ptr[i];
        out[i] = ((idx & 0xe0u) == match) ? lut[idx & 31u] : 0u;
    }
}

void dsp_hvx_vgathermh(dsp2x86::CpuState * cpu, uint8_t * destination, uint8_t * mask_destination,
                       uint32_t base_address, uint32_t region_size, const uint8_t * offsets) {
    const auto * offset_halves = reinterpret_cast<const uint16_t *>(offsets);
    const uint32_t aligned_base = base_address & ~1u;
    const uint32_t limit = region_size | 1u;
    for (int lane = 0; lane < 64; ++lane) {
        const uint32_t byte_offset = static_cast<uint32_t>(offset_halves[lane]);
        for (uint32_t byte_index = 0; byte_index < 2; ++byte_index) {
            if (byte_offset + byte_index <= limit) {
                destination[2 * lane + byte_index] = cpu->memory_base[aligned_base + byte_offset + byte_index];
                mask_destination[2 * lane + byte_index] = 0xffu;
            } else {
                destination[2 * lane + byte_index] = 0u;
                mask_destination[2 * lane + byte_index] = 0x00u;
            }
        }
    }
}

}
