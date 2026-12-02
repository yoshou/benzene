#pragma once

#include <cstdint>

// exp, log, pow, sin and cos in double precision as constant expressions, for tables computed at compile time (the
// <cmath> functions are not constexpr in C++23). fdlibm's methods: the argument reduced by exact multiples of ln 2 or
// pi / 2 (constants split so that the products are exact), then Taylor series; a few ulps from the exact values.
// consteval: none of it runs on the DSP.
namespace benzene::vector_math::constexpr_math {

consteval double magnitude(double x) {
    return x < 0.0 ? -x : x;
}

consteval double nearest_integer(double x) {
    return static_cast<double>(static_cast<int64_t>(x < 0.0 ? x - 0.5 : x + 0.5));
}

// ln 2 in two parts: k kLn2High exact for |k| < 2^21.
constexpr double kLn2High = 0x1.62e42fee00000p-1;
constexpr double kLn2Low = 0x1.a39ef35793c76p-33;

// e^x for |x| < 700: x = k ln 2 + r with |r| <= ln 2 / 2, e^r by its Taylor series, times 2^k.
consteval double exp(double x) {
    const double k = nearest_integer(x * 0x1.71547652b82fep+0);  // x / ln 2
    const double r = (x - k * kLn2High) - k * kLn2Low;
    double term = 1.0;
    double sum = 1.0;
    for (int n = 1; magnitude(term) > 0x1p-60 * sum; n++) {
        term = term * r / n;
        sum = sum + term;
    }
    return sum * __builtin_bit_cast(double, static_cast<uint64_t>(1023 + static_cast<int64_t>(k)) << 52);
}

// ln x for x > 0: x = m 2^e with m in [1 / sqrt 2, sqrt 2), ln m = 2 atanh(s) with s = (m - 1) / (m + 1), its series.
consteval double log(double x) {
    int e = 0;
    for (; x >= 0x1.6a09e667f3bcdp+0; e++) x /= 2.0;
    for (; x < 0x1.6a09e667f3bcdp-1; e--) x *= 2.0;
    const double s = (x - 1.0) / (x + 1.0);
    const double s2 = s * s;
    double power = s;
    double sum = s;
    for (int n = 3; magnitude(power) > 0x1p-60 * magnitude(sum); n += 2) {
        power = power * s2;
        sum = sum + power / n;
    }
    return e * kLn2High + (e * kLn2Low + 2.0 * sum);
}

// base^exponent for base > 0.
consteval double pow(double base, double exponent) {
    return exp(exponent * log(base));
}

struct SineCosine {
    double sine;
    double cosine;
};

// sin x and cos x for |x| < 2^20: x = k pi / 2 + r with |r| <= pi / 4 (pi / 2 in parts of at most 32 bits: k pi / 2
// exact), the Taylor series of sin r and cos r, then the quadrant k mod 4.
consteval SineCosine sine_cosine(double x) {
    const double k = nearest_integer(x * 0x1.45f306dc9c883p-1);  // x 2 / pi
    const double r = (((x - k * 0x1.921fb54400000p+0) - k * 0x1.0b4611a600000p-34) - k * 0x1.3198a2e000000p-69) -
                     k * 0x1.b839a252049c1p-104;
    const double r2 = r * r;
    double sine_term = r;
    double cosine_term = 1.0;
    double sine = r;
    double cosine = 1.0;
    for (int n = 2; magnitude(cosine_term) > 0x1p-60; n += 2) {
        sine_term = -sine_term * r2 / (n * (n + 1));
        cosine_term = -cosine_term * r2 / ((n - 1) * n);
        sine = sine + sine_term;
        cosine = cosine + cosine_term;
    }
    switch (static_cast<int64_t>(k) & 3) {
        case 0:
            return {sine, cosine};
        case 1:
            return {cosine, -sine};
        case 2:
            return {-sine, -cosine};
        default:
            return {-cosine, sine};
    }
}

}  // namespace benzene::vector_math::constexpr_math
