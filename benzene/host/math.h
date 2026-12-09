#pragma once

#include <bit>
#include <cstdint>
#include <limits>

namespace benzene::host::math {

constexpr double kLn2High = 0x1.62e42fee00000p-1;
constexpr double kLn2Low = 0x1.a39ef35793c76p-33;

inline double magnitude(double x) {
    return std::bit_cast<double>(std::bit_cast<uint64_t>(x) & 0x7fffffffffffffffull);
}

inline double scale_power_of_two(int exponent) {
    return std::bit_cast<double>(static_cast<uint64_t>(1023 + exponent) << 52);
}

inline double exp(double x) {
    if (!(x == x)) return x;
    if (x > 709.782712893384) return std::numeric_limits<double>::infinity();
    if (x < -745.1332191019412) return 0.0;
    const double scaled = x * 0x1.71547652b82fep+0;
    const auto ki = static_cast<int64_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5);
    const double k = static_cast<double>(ki);
    const double r = (x - k * kLn2High) - k * kLn2Low;
    double term = 1.0;
    double sum = 1.0;
    for (int n = 1; magnitude(term) > 0x1p-60 * sum; n++) {
        term = term * r / n;
        sum = sum + term;
    }
    if (ki < -1022) {
        return (sum * scale_power_of_two(-1022)) * scale_power_of_two(static_cast<int>(ki + 1022));
    }
    if (ki > 1023) {
        return (sum * scale_power_of_two(1023)) * scale_power_of_two(static_cast<int>(ki - 1023));
    }
    return sum * scale_power_of_two(static_cast<int>(ki));
}

inline double log(double x) {
    if (!(x == x) || x < 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (x == 0.0) return -std::numeric_limits<double>::infinity();
    if (x == std::numeric_limits<double>::infinity()) return x;
    int e = 0;
    if (x < 0x1p-1022) {
        x *= 0x1p54;
        e -= 54;
    }
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    e += static_cast<int>((bits >> 52) & 0x7ffu) - 1023;
    x = std::bit_cast<double>((bits & 0x000fffffffffffffull) | (uint64_t{1023} << 52));
    if (x >= 0x1.6a09e667f3bcdp+0) {
        x *= 0.5;
        e++;
    }
    const double s = (x - 1.0) / (x + 1.0);
    const double s2 = s * s;
    double power = s;
    double sum = s;
    for (int n = 3; magnitude(power) > 0x1p-60 * magnitude(sum); n += 2) {
        power = power * s2;
        sum = sum + power / n;
    }
    return static_cast<double>(e) * kLn2High + (static_cast<double>(e) * kLn2Low + 2.0 * sum);
}

inline double log1p(double x) {
    if (!(x == x) || x < -1.0) return std::numeric_limits<double>::quiet_NaN();
    if (x == -1.0) return -std::numeric_limits<double>::infinity();
    if (x == std::numeric_limits<double>::infinity()) return x;
    if (magnitude(x) <= 0.35) {
        if (x == 0.0) return x;
        const double s = x / (2.0 + x);
        const double s2 = s * s;
        double power = s;
        double sum = s;
        for (int n = 3; magnitude(power) > 0x1p-60 * magnitude(sum); n += 2) {
            power = power * s2;
            sum = sum + power / n;
        }
        return 2.0 * sum;
    }
    return log(1.0 + x);
}

inline double pow(double base, double exponent) {
    if (exponent == 0.0 || base == 1.0) return 1.0;
    if (!(base == base) || !(exponent == exponent)) return std::numeric_limits<double>::quiet_NaN();
    if (base == 0.0) return exponent > 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return exp(exponent * log(base));
}

struct SineCosine {
    double sine;
    double cosine;
};

inline SineCosine sine_cosine(double x) {
    if (!(x == x) || magnitude(x) >= 0x1p52) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan};
    }
    const double scaled = x * 0x1.45f306dc9c883p-1;
    const auto ki = static_cast<int64_t>(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5);
    const double k = static_cast<double>(ki);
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
    switch (ki & 3) {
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

inline double sin(double x) {
    return sine_cosine(x).sine;
}

inline double cos(double x) {
    return sine_cosine(x).cosine;
}

inline float sinf(float x) {
    return static_cast<float>(sine_cosine(static_cast<double>(x)).sine);
}

inline float cosf(float x) {
    return static_cast<float>(sine_cosine(static_cast<double>(x)).cosine);
}

inline float tanf(float x) {
    const SineCosine sc = sine_cosine(static_cast<double>(x));
    return static_cast<float>(sc.sine / sc.cosine);
}

inline float expf(float x) {
    return static_cast<float>(exp(static_cast<double>(x)));
}

inline float logf(float x) {
    return static_cast<float>(log(static_cast<double>(x)));
}

inline float log1pf(float x) {
    return static_cast<float>(log1p(static_cast<double>(x)));
}

inline float powf(float base, float exponent) {
    return static_cast<float>(pow(static_cast<double>(base), static_cast<double>(exponent)));
}

}
