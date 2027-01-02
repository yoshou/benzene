#include "rt/hmx.h"
#include "rt/vm.h"

#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <thread>

namespace dsp2x86 {
namespace {

using Int128 = __int128;
using Uint128 = unsigned __int128;

using Int8x16 = int8_t __attribute__((vector_size(16)));
using Int8x32 = int8_t __attribute__((vector_size(32)));
using Int16x8 = int16_t __attribute__((vector_size(16)));
using Int16x16 = int16_t __attribute__((vector_size(32)));
using Int32x4 = int32_t __attribute__((vector_size(16)));
using Uint32x4 = uint32_t __attribute__((vector_size(16)));
using Int64x4 = int64_t __attribute__((vector_size(32)));
using Uint64x4 = uint64_t __attribute__((vector_size(32)));
using Float32x8 = float __attribute__((vector_size(32)));
using Int32x8 = int32_t __attribute__((vector_size(32)));
using Uint32x8 = uint32_t __attribute__((vector_size(32)));
using Int32x16 = int32_t __attribute__((vector_size(64)));

constexpr int kFractionBits = 64;
constexpr int kNoEstimate = -100000;
constexpr int kWorkerSpinLimit = 16000;
constexpr int kCallerSpinLimit = 16000;

int default_hmx_thread_count() {
    static const int thread_count = []() {
        const int hardware_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (hardware_threads <= 1) return 1;
        if (hardware_threads <= 4) return hardware_threads;
        if (hardware_threads <= 8) return hardware_threads - 2;
        const int reserved = std::max(4, hardware_threads / 4);
        return std::min<int>(HmxWorkerPool::kMaxWorkers + 1, std::max(1, hardware_threads - reserved));
    }();
    return thread_count;
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

struct HalfFields {
    int sign;
    int mantissa;
    int lsb;
    int exponent;
};

inline HalfFields unpack_half(uint16_t bits) {
    const int sign = (bits & 0x8000u) ? -1 : 1;
    const int exponent = (bits >> 10) & 0x1f;
    const int fraction = bits & 0x3ff;
    if (exponent == 0) return {sign, fraction, -24, -14};
    return {sign, fraction | 0x400, exponent - 25, exponent - 15};
}

inline Uint128 absolute_int128(Int128 value) {
    return value < 0 ? -static_cast<Uint128>(value) : static_cast<Uint128>(value);
}

inline uint64_t absolute_int64(int64_t value) {
    return value < 0 ? -static_cast<uint64_t>(value) : static_cast<uint64_t>(value);
}

inline int highest_bit_uint128(Uint128 value) {
    const uint64_t high = static_cast<uint64_t>(value >> 64);
    const uint64_t low = static_cast<uint64_t>(value);
    return high ? (127 - __builtin_clzll(high)) : (63 - __builtin_clzll(low));
}

inline Int128 sticky_jam(Int128 value, int shift) {
    if (shift <= 0 || value == 0) return value;
    const Uint128 magnitude = absolute_int128(value);
    Uint128 shifted = magnitude >> shift;
    if ((shifted << shift) != magnitude) shifted |= 1;
    shifted <<= shift;
    return value < 0 ? -static_cast<Int128>(shifted) : static_cast<Int128>(shifted);
}

inline int64_t sticky_shift_right_int64(int64_t value, int shift) {
    if (value == 0 || shift <= 0) return value;
    if (shift >= 63) return value < 0 ? -1 : 1;
    const uint64_t magnitude = absolute_int64(value);
    uint64_t quotient = magnitude >> shift;
    if ((magnitude & ((1ull << shift) - 1ull)) != 0ull) quotient |= 1ull;
    return value < 0 ? -static_cast<int64_t>(quotient) : static_cast<int64_t>(quotient);
}

inline int leading_zero_anticipator(int64_t left, int64_t right) {
    const uint64_t x = static_cast<uint64_t>(left);
    const uint64_t y = static_cast<uint64_t>(right);
    const uint64_t propagate = x ^ y;
    const uint64_t generate = x & y;
    const uint64_t kill = ~(x | y);
    const uint64_t propagate_next = propagate >> 1;
    const uint64_t generate_previous = generate << 1;
    const uint64_t kill_previous = (kill << 1) | 1;
    uint64_t flags = (propagate_next & ((generate & ~kill_previous) | (kill & ~generate_previous))) |
                     (~propagate_next & ((kill & ~kill_previous) | (generate & ~generate_previous)));
    flags &= ~(1ull << 63);
    return flags ? (63 - __builtin_clzll(flags)) : kNoEstimate;
}

inline int64_t shift_signed_left_int64(int64_t value, int shift) {
    return static_cast<int64_t>(static_cast<uint64_t>(value) << shift);
}

inline Int128 multiply_half_exact_int128(int64_t mantissa_product, int shift) {
    const Uint128 magnitude =
        static_cast<Uint128>(mantissa_product < 0 ? -mantissa_product : mantissa_product) << shift;
    return (mantissa_product < 0) ? -static_cast<Int128>(magnitude) : static_cast<Int128>(magnitude);
}

struct ScalarFp16Accumulator {
    int32_t mantissa = 0;
    int32_t shift = 0;
    int32_t frame = 0;
    int32_t estimate = kNoEstimate;
    bool started = false;
};

struct Simd8Fp16Accumulator {
    Int32x8 mantissa;
    Int32x8 shift;
    Int32x8 frame;
    Int32x8 estimate;
    Int32x8 started;
    Int32x8 min_next_frame;
};

__attribute__((always_inline)) inline void accumulate_fp16_pair_scalar(
    ScalarFp16Accumulator * accumulator,
    int32_t activation0_mantissa,
    int32_t activation0_exponent,
    int32_t weight0_mantissa,
    int32_t weight0_exponent,
    int32_t activation1_mantissa,
    int32_t activation1_exponent,
    int32_t weight1_mantissa,
    int32_t weight1_exponent) {
    if ((activation0_mantissa | activation1_mantissa) == 0 || (weight0_mantissa | weight1_mantissa) == 0) return;
    const int64_t product0 = static_cast<int64_t>(activation0_mantissa) * weight0_mantissa;
    const int64_t product1 = static_cast<int64_t>(activation1_mantissa) * weight1_mantissa;
    const bool nonzero0 = (product0 != 0);
    const bool nonzero1 = (product1 != 0);
    if (!nonzero0 && !nonzero1 && !accumulator->started) return;

    const int exponent0 = activation0_exponent + weight0_exponent;
    const int exponent1 = activation1_exponent + weight1_exponent;
    int next_frame;
    if (!accumulator->started) {
        next_frame = (nonzero0 && nonzero1) ? std::max(exponent0, exponent1) : (nonzero0 ? exponent0 : exponent1);
    } else {
        next_frame = accumulator->frame - 2;
        if (nonzero0) next_frame = std::max(next_frame, exponent0);
        if (nonzero1) next_frame = std::max(next_frame, exponent1);
        if (accumulator->mantissa != 0) {
            const uint64_t absolute_mantissa = absolute_int64(accumulator->mantissa);
            const int top = (63 - __builtin_clzll(absolute_mantissa)) + accumulator->shift - kFractionBits;
            const bool under_estimated = (accumulator->estimate != kNoEstimate) && (top > accumulator->estimate);
            next_frame = std::max(next_frame, top - (under_estimated ? 1 : 0) - 3);
        }
    }

    const int grid = next_frame + 40;
    int64_t aligned_accumulator = 0;
    if (accumulator->mantissa != 0) {
        const int delta = grid - accumulator->shift;
        if (delta > 0) {
            aligned_accumulator = sticky_shift_right_int64(accumulator->mantissa, delta);
        } else if (delta < 0) {
            aligned_accumulator = shift_signed_left_int64(accumulator->mantissa, -delta);
        } else {
            aligned_accumulator = accumulator->mantissa;
        }
    }

    int64_t aligned_pair = 0;
    if (nonzero0 || nonzero1) {
        Int128 pair_sum = 0;
        if (nonzero0) pair_sum += multiply_half_exact_int128(product0, exponent0 + 44);
        if (nonzero1) pair_sum += multiply_half_exact_int128(product1, exponent1 + 44);
        const Int128 jammed = sticky_jam(pair_sum, grid);
        aligned_pair = (grid > 0) ? static_cast<int64_t>(jammed >> grid) : static_cast<int64_t>(jammed);
    }

    const int64_t sum = aligned_accumulator + aligned_pair;
    int stored_frame = next_frame;
    if (sum != 0) {
        const uint64_t absolute_sum = absolute_int64(sum);
        const int sum_highest_bit = 63 - __builtin_clzll(absolute_sum);
        if (sum_highest_bit > 27) stored_frame = next_frame + sum_highest_bit - 27;
    }

    const int lza_position = leading_zero_anticipator(aligned_accumulator, aligned_pair);
    accumulator->estimate = (lza_position == kNoEstimate) ? kNoEstimate : (lza_position - 1 + next_frame - 24);
    if (sum == 0) {
        accumulator->mantissa = 0;
        accumulator->shift = std::max(grid + 1, 0);
    } else if (grid >= 0) {
        const uint64_t absolute_sum = absolute_int64(sum);
        const uint64_t jammed = (absolute_sum >> 1) | (absolute_sum & 1ull);
        accumulator->mantissa = static_cast<int32_t>(
            (sum < 0) ? -static_cast<int64_t>(jammed) : static_cast<int64_t>(jammed));
        accumulator->shift = grid + 1;
    } else {
        accumulator->mantissa = static_cast<int32_t>(sum);
        accumulator->shift = 0;
    }
    accumulator->frame = stored_frame;
    accumulator->started = true;
}

__attribute__((always_inline)) inline Int32x8 exact_log2_positive8(const Uint32x8 & value) {
    const Uint32x8 clear_low_mask =
        __builtin_bit_cast(Uint32x8, (__builtin_bit_cast(Int32x8, value) > 0x00ffffff)) & 0xffu;
    const Uint32x8 truncated = value & ~clear_low_mask;
    const Float32x8 as_float = __builtin_convertvector(__builtin_bit_cast(Int32x8, truncated), Float32x8);
    const Uint32x8 bits = __builtin_bit_cast(Uint32x8, as_float);
    return __builtin_bit_cast(Int32x8, bits >> 23) - 127;
}

__attribute__((always_inline)) inline Int32x8 compute_min_next_frame8(const Simd8Fp16Accumulator & accumulator) {
    const Int32x8 negative_infinity = Int32x8{} + kNoEstimate;
    const Int32x8 mantissa_nonzero = (accumulator.mantissa != 0);
    const Int32x8 absolute_mantissa = (accumulator.mantissa < 0) ? -accumulator.mantissa : accumulator.mantissa;
    const Int32x8 mantissa_highest_bit =
        exact_log2_positive8(__builtin_bit_cast(Uint32x8, mantissa_nonzero ? absolute_mantissa : (Int32x8{} + 1)));
    const Int32x8 top = mantissa_highest_bit + accumulator.shift - kFractionBits;
    const Int32x8 under_estimated = (accumulator.estimate != kNoEstimate) & (top > accumulator.estimate);
    const Int32x8 top_candidate = mantissa_nonzero ? (top + under_estimated - 3) : negative_infinity;
    const Int32x8 frame_floor = accumulator.frame - 2;
    return (frame_floor > top_candidate) ? frame_floor : top_candidate;
}

__attribute__((always_inline)) inline Int32x4 compute_aligned_pair4(const Int32x4 & product0,
                                                                    const Int32x4 & product1,
                                                                    const Int32x4 & shift0,
                                                                    const Int32x4 & shift1) {
    const Int64x4 product0_64 = __builtin_convertvector(product0, Int64x4);
    const Int64x4 product1_64 = __builtin_convertvector(product1, Int64x4);
    const Uint64x4 shift0_64 = __builtin_bit_cast(Uint64x4, __builtin_convertvector(shift0, Int64x4));
    const Uint64x4 shift1_64 = __builtin_bit_cast(Uint64x4, __builtin_convertvector(shift1, Int64x4));
    const Int64x4 scaled = __builtin_bit_cast(Int64x4, __builtin_bit_cast(Uint64x4, product0_64) << shift0_64) +
                           __builtin_bit_cast(Int64x4, __builtin_bit_cast(Uint64x4, product1_64) << shift1_64);
    const Uint64x4 absolute_scaled = __builtin_bit_cast(Uint64x4, (scaled < 0) ? -scaled : scaled);
    constexpr uint64_t kLow35Mask = (1ull << 35) - 1ull;
    const Uint64x4 sticky = __builtin_bit_cast(Uint64x4, (absolute_scaled & kLow35Mask) != 0) & 1ull;
    const Int64x4 quotient = __builtin_bit_cast(Int64x4, (absolute_scaled >> 35) | sticky);
    return __builtin_convertvector((scaled < 0) ? -quotient : quotient, Int32x4);
}

__attribute__((noinline, cold)) void accumulate_fp16_pair_fallback(
    Simd8Fp16Accumulator & accumulator,
    const Int32x8 & active,
    int32_t activation0_mantissa,
    int32_t activation0_exponent,
    int32_t activation1_mantissa,
    int32_t activation1_exponent,
    const Fp16WeightPair8 & weight_pair) {
    for (int lane = 0; lane < 8; ++lane) {
        if (!active[lane]) continue;
        ScalarFp16Accumulator scalar{accumulator.mantissa[lane], accumulator.shift[lane], accumulator.frame[lane],
                                     accumulator.estimate[lane], accumulator.started[lane] != 0};
        accumulate_fp16_pair_scalar(&scalar, activation0_mantissa, activation0_exponent, weight_pair.mantissa0[lane],
                                    weight_pair.exponent0[lane], activation1_mantissa, activation1_exponent,
                                    weight_pair.mantissa1[lane], weight_pair.exponent1[lane]);
        accumulator.mantissa[lane] = scalar.mantissa;
        accumulator.shift[lane] = scalar.shift;
        accumulator.frame[lane] = scalar.frame;
        accumulator.estimate[lane] = scalar.estimate;
        accumulator.started[lane] = scalar.started ? -1 : 0;
    }
    accumulator.min_next_frame = compute_min_next_frame8(accumulator);
}

__attribute__((always_inline)) inline void accumulate_fp16_pair_simd8(
    Simd8Fp16Accumulator & accumulator,
    int32_t activation0_mantissa,
    int32_t activation0_exponent,
    int32_t activation1_mantissa,
    int32_t activation1_exponent,
    const Fp16WeightPair8 & weight_pair) {
    Int16x8 packed_mantissa0;
    Int16x8 packed_mantissa1;
    std::memcpy(&packed_mantissa0, weight_pair.mantissa0, 16);
    std::memcpy(&packed_mantissa1, weight_pair.mantissa1, 16);
    const Int32x8 weight0_mantissa = __builtin_convertvector(packed_mantissa0, Int32x8);
    const Int32x8 weight1_mantissa = __builtin_convertvector(packed_mantissa1, Int32x8);

    const Int32x8 weight_nonzero = (weight0_mantissa | weight1_mantissa) != 0;
    const Int32x8 product0 = weight0_mantissa * activation0_mantissa;
    const Int32x8 product1 = weight1_mantissa * activation1_mantissa;
    const Int32x8 nonzero0 = (product0 != 0);
    const Int32x8 nonzero1 = (product1 != 0);
    const Int32x8 active = weight_nonzero & (nonzero0 | nonzero1 | accumulator.started);
    const Uint64x4 active_words = __builtin_bit_cast(Uint64x4, active);
    if ((active_words[0] | active_words[1] | active_words[2] | active_words[3]) == 0ull) return;

    Int16x8 packed_exponent0;
    Int16x8 packed_exponent1;
    std::memcpy(&packed_exponent0, weight_pair.exponent0, 16);
    std::memcpy(&packed_exponent1, weight_pair.exponent1, 16);
    const Int32x8 exponent0 = __builtin_convertvector(packed_exponent0, Int32x8) + activation0_exponent;
    const Int32x8 exponent1 = __builtin_convertvector(packed_exponent1, Int32x8) + activation1_exponent;
    const Int32x8 negative_infinity = Int32x8{} + kNoEstimate;
    const Int32x8 effective_exponent0 = nonzero0 ? exponent0 : negative_infinity;
    const Int32x8 effective_exponent1 = nonzero1 ? exponent1 : negative_infinity;
    const Int32x8 unstarted_frame =
        (effective_exponent0 > effective_exponent1) ? effective_exponent0 : effective_exponent1;
    const Int32x8 started_frame =
        (accumulator.min_next_frame > unstarted_frame) ? accumulator.min_next_frame : unstarted_frame;

    const Int32x8 next_frame = accumulator.started ? started_frame : unstarted_frame;
    const Int32x8 grid = next_frame + 40;
    const Int32x8 distance0 = next_frame - exponent0 - 4;
    const Int32x8 distance1 = next_frame - exponent1 - 4;
    const Int32x8 slow_mask =
        active & ((nonzero0 & (distance0 > 35)) | (nonzero1 & (distance1 > 35)) | (grid <= 0));
    const Uint64x4 slow_words = __builtin_bit_cast(Uint64x4, slow_mask);
    if (__builtin_expect((slow_words[0] | slow_words[1] | slow_words[2] | slow_words[3]) != 0ull, 0)) {
        accumulate_fp16_pair_fallback(accumulator, active, activation0_mantissa, activation0_exponent,
                                      activation1_mantissa, activation1_exponent, weight_pair);
        return;
    }

    const Int32x8 shift0 = nonzero0 ? (35 - distance0) : Int32x8{};
    const Int32x8 shift1 = nonzero1 ? (35 - distance1) : Int32x8{};
    const Int32x4 pair_low = compute_aligned_pair4(__builtin_shufflevector(product0, product0, 0, 1, 2, 3),
                                                   __builtin_shufflevector(product1, product1, 0, 1, 2, 3),
                                                   __builtin_shufflevector(shift0, shift0, 0, 1, 2, 3),
                                                   __builtin_shufflevector(shift1, shift1, 0, 1, 2, 3));
    const Int32x4 pair_high = compute_aligned_pair4(__builtin_shufflevector(product0, product0, 4, 5, 6, 7),
                                                    __builtin_shufflevector(product1, product1, 4, 5, 6, 7),
                                                    __builtin_shufflevector(shift0, shift0, 4, 5, 6, 7),
                                                    __builtin_shufflevector(shift1, shift1, 4, 5, 6, 7));
    const Int32x8 aligned_pair = __builtin_shufflevector(pair_low, pair_high, 0, 1, 2, 3, 4, 5, 6, 7);

    const Int32x8 mantissa_nonzero = (accumulator.mantissa != 0);
    const Int32x8 absolute_mantissa = (accumulator.mantissa < 0) ? -accumulator.mantissa : accumulator.mantissa;
    const Int32x8 delta = grid - accumulator.shift;
    Int32x8 right_shift = (delta > 0) ? delta : Int32x8{};
    right_shift = (right_shift < 31) ? right_shift : (Int32x8{} + 31);
    const Uint32x8 right_shift_unsigned = __builtin_bit_cast(Uint32x8, right_shift);
    const Uint32x8 absolute_mantissa_unsigned = __builtin_bit_cast(Uint32x8, absolute_mantissa);
    const Uint32x8 ones8 = Uint32x8{} + 1u;
    const Uint32x8 sticky_right =
        __builtin_bit_cast(Uint32x8, (absolute_mantissa_unsigned & ((ones8 << right_shift_unsigned) - 1u)) != 0) & 1u;
    const Int32x8 quotient_right =
        __builtin_bit_cast(Int32x8, (absolute_mantissa_unsigned >> right_shift_unsigned) | sticky_right);
    const Int32x8 aligned_right = (accumulator.mantissa < 0) ? -quotient_right : quotient_right;
    Int32x8 left_shift = (-delta > 0) ? -delta : Int32x8{};
    left_shift = (left_shift < 30) ? left_shift : (Int32x8{} + 30);
    const Int32x8 aligned_left = __builtin_bit_cast(
        Int32x8, __builtin_bit_cast(Uint32x8, accumulator.mantissa) << __builtin_bit_cast(Uint32x8, left_shift));
    const Int32x8 aligned_accumulator = mantissa_nonzero ? ((delta > 0) ? aligned_right : aligned_left) : Int32x8{};

    const Int32x8 sum = aligned_accumulator + aligned_pair;
    const Int32x8 sum_nonzero = (sum != 0);
    const Int32x8 absolute_sum = (sum < 0) ? -sum : sum;
    const Int32x8 sum_highest_bit = exact_log2_positive8(__builtin_bit_cast(Uint32x8, absolute_sum));
    const Int32x8 stored_frame = (sum_nonzero & (sum_highest_bit > 27)) ? (next_frame + sum_highest_bit - 27)
                                                                        : next_frame;

    const Uint32x8 x = __builtin_bit_cast(Uint32x8, aligned_accumulator);
    const Uint32x8 y = __builtin_bit_cast(Uint32x8, aligned_pair);
    const Uint32x8 propagate = x ^ y;
    const Uint32x8 generate = x & y;
    const Uint32x8 kill_previous = (~(x | y) << 1) | 1u;
    const Uint32x8 generate_previous = generate << 1;
    const Uint32x8 same = (propagate >> 1) ^ generate;
    const Uint32x8 blocked = (same & generate_previous) | (~same & kill_previous);
    const Uint32x8 flags = (~propagate) & (~blocked) & 0x7fffffffu;
    const Int32x8 lza_position = exact_log2_positive8(flags);
    const Int32x8 next_estimate =
        __builtin_bit_cast(Int32x8, flags != 0) ? (lza_position - 1 + next_frame - 24) : negative_infinity;

    const Uint32x8 absolute_sum_unsigned = __builtin_bit_cast(Uint32x8, absolute_sum);
    const Int32x8 jammed = __builtin_bit_cast(Int32x8, (absolute_sum_unsigned >> 1) | (absolute_sum_unsigned & 1u));
    const Int32x8 next_mantissa = sum_nonzero ? ((sum < 0) ? -jammed : jammed) : Int32x8{};
    const Int32x8 next_shift = grid + 1;
    const Int32x8 next_mantissa_highest_bit = (sum_highest_bit > 0) ? (sum_highest_bit - 1) : Int32x8{};
    const Int32x8 next_top = next_mantissa_highest_bit + next_shift - kFractionBits;
    const Int32x8 next_under_estimated = (next_estimate != kNoEstimate) & (next_top > next_estimate);
    const Int32x8 next_top_candidate = sum_nonzero ? (next_top + next_under_estimated - 3) : negative_infinity;
    const Int32x8 stored_frame_floor = stored_frame - 2;
    const Int32x8 next_min_frame =
        (stored_frame_floor > next_top_candidate) ? stored_frame_floor : next_top_candidate;

    accumulator.mantissa = active ? next_mantissa : accumulator.mantissa;
    accumulator.shift = active ? next_shift : accumulator.shift;
    accumulator.frame = active ? stored_frame : accumulator.frame;
    accumulator.estimate = active ? next_estimate : accumulator.estimate;
    accumulator.started = active ? (Int32x8{} - 1) : accumulator.started;
    accumulator.min_next_frame = active ? next_min_frame : accumulator.min_next_frame;
}

inline uint16_t pack_half_round_nearest_even(Int128 value, int lsb) {
    if (value == 0) return 0;
    const uint16_t sign = (value < 0) ? 0x8000u : 0u;
    const Uint128 magnitude = absolute_int128(value);
    const int exponent = highest_bit_uint128(magnitude) + lsb;
    int quantum = std::max(exponent, -14) - 10;
    const int shift = quantum - lsb;
    Uint128 mantissa;
    if (shift > 0) {
        if (shift >= 128) {
            mantissa = 0;
        } else {
            mantissa = magnitude >> shift;
            const Uint128 remainder = magnitude - (mantissa << shift);
            const Uint128 half = static_cast<Uint128>(1) << (shift - 1);
            if (remainder > half || (remainder == half && (mantissa & 1))) mantissa += 1;
        }
    } else {
        mantissa = magnitude << (-shift);
    }
    if (mantissa >= 0x800u) {
        mantissa >>= 1;
        quantum += 1;
    }
    if (quantum + 10 > 16) return sign | 0x7fffu;
    if (mantissa < 0x400u) return sign | static_cast<uint16_t>(mantissa);
    return sign | static_cast<uint16_t>((quantum + 25) << 10) | static_cast<uint16_t>(mantissa & 0x3ffu);
}

inline uint16_t pack_half_round_nearest_even_int64(int64_t value, int lsb) {
    if (value == 0) return 0;
    const uint16_t sign = (value < 0) ? 0x8000u : 0u;
    const uint64_t magnitude = absolute_int64(value);
    const int exponent = (63 - __builtin_clzll(magnitude)) + lsb;
    int quantum = std::max(exponent, -14) - 10;
    const int shift = quantum - lsb;
    uint64_t mantissa;
    if (shift > 0) {
        if (shift >= 64) {
            mantissa = 0;
        } else {
            mantissa = magnitude >> shift;
            const uint64_t remainder = magnitude - (mantissa << shift);
            const uint64_t half = 1ull << (shift - 1);
            if (remainder > half || (remainder == half && (mantissa & 1ull))) mantissa += 1;
        }
    } else {
        mantissa = magnitude << (-shift);
    }
    if (mantissa >= 0x800u) {
        mantissa >>= 1;
        quantum += 1;
    }
    if (quantum + 10 > 16) return sign | 0x7fffu;
    if (mantissa < 0x400u) return sign | static_cast<uint16_t>(mantissa);
    return sign | static_cast<uint16_t>((quantum + 25) << 10) | static_cast<uint16_t>(mantissa & 0x3ffu);
}

inline uint16_t finalize_fp16(int32_t accumulator_mantissa,
                              int32_t accumulator_shift,
                              int32_t accumulator_started,
                              const HalfFields & scale,
                              const HalfFields & bias) {
    int64_t mantissa = 0;
    int mantissa_lsb = 0;
    if (accumulator_started && accumulator_mantissa != 0) {
        const uint32_t absolute_mantissa = static_cast<uint32_t>(
            accumulator_mantissa < 0 ? -static_cast<int64_t>(accumulator_mantissa)
                                     : static_cast<int64_t>(accumulator_mantissa));
        const int total_highest_bit = (31 - __builtin_clz(absolute_mantissa)) + accumulator_shift;
        const int shift = std::max(total_highest_bit - 14, 0);
        const int relative_shift = shift - accumulator_shift;
        uint32_t quotient;
        if (relative_shift > 0) {
            quotient = absolute_mantissa >> relative_shift;
            if ((absolute_mantissa & ((1u << relative_shift) - 1u)) != 0u) quotient |= 1u;
        } else {
            quotient = absolute_mantissa << (-relative_shift);
        }
        mantissa = (accumulator_mantissa < 0) ? -static_cast<int64_t>(quotient) : static_cast<int64_t>(quotient);
        mantissa_lsb = shift - kFractionBits;
    }
    const int64_t scaled_term = mantissa * scale.mantissa * scale.sign;
    const int scaled_lsb = mantissa_lsb + scale.lsb;
    const int64_t bias_term = static_cast<int64_t>(bias.mantissa) * bias.sign;
    const int bias_lsb = bias.lsb;
    if (scaled_term == 0 && bias_term == 0) return 0;
    if (scaled_term == 0) return pack_half_round_nearest_even_int64(bias_term, bias_lsb);
    if (bias_term == 0) return pack_half_round_nearest_even_int64(scaled_term, scaled_lsb);
    const bool scaled_higher = scaled_lsb >= bias_lsb;
    const int64_t higher = scaled_higher ? scaled_term : bias_term;
    const int64_t lower = scaled_higher ? bias_term : scaled_term;
    const int higher_lsb = scaled_higher ? scaled_lsb : bias_lsb;
    const int lower_lsb = scaled_higher ? bias_lsb : scaled_lsb;
    const int delta = higher_lsb - lower_lsb;
    if (delta <= 36) {
        return pack_half_round_nearest_even_int64(shift_signed_left_int64(higher, delta) + lower, lower_lsb);
    }
    if (delta <= 96) {
        return pack_half_round_nearest_even((static_cast<Int128>(higher) << delta) + static_cast<Int128>(lower),
                                            lower_lsb);
    }
    return pack_half_round_nearest_even((static_cast<Int128>(higher) << 60) + (lower < 0 ? -1 : 1), higher_lsb - 60);
}

__attribute__((always_inline)) inline void unpack_half_fast_simd8(const Uint32x8 & bits,
                                                                  Int32x8 * signed_mantissa,
                                                                  Int32x8 * unbiased_exponent) {
    const Int32x8 raw = __builtin_bit_cast(Int32x8, bits);
    const Int32x8 raw_exponent = (raw >> 10) & 0x1f;
    const Int32x8 fraction = raw & 0x3ff;
    const Int32x8 is_normal = (raw_exponent != 0);
    const Int32x8 magnitude = fraction | (is_normal & 0x400);
    const Int32x8 is_negative = ((raw & 0x8000) != 0);
    *signed_mantissa = (magnitude ^ is_negative) - is_negative;
    *unbiased_exponent =
        (is_normal & (raw_exponent - 15)) | (~is_normal & Int32x8{-14, -14, -14, -14, -14, -14, -14, -14});
}

struct WorkerStartArguments {
    HmxWorkerPool * pool;
    int worker_index;
    uint32_t initial_generation;
};

void * hmx_worker_main(void * raw) {
    auto * arguments = static_cast<WorkerStartArguments *>(raw);
    HmxWorkerPool * pool = arguments->pool;
    const int worker_index = arguments->worker_index;
    uint32_t seen_generation = arguments->initial_generation;
    delete arguments;

    for (;;) {
        uint32_t current = pool->generation.load(std::memory_order_acquire);
        if (current == seen_generation) {
            for (int spin = 0; spin < kWorkerSpinLimit; ++spin) {
                cpu_relax();
                current = pool->generation.load(std::memory_order_acquire);
                if (current != seen_generation) break;
            }
        }
        while (current == seen_generation) {
            if (pool->shutdown.load(std::memory_order_acquire)) return nullptr;
            pool->sleepers.fetch_add(1, std::memory_order_acq_rel);
            current = pool->generation.load(std::memory_order_acquire);
            if (current == seen_generation && !pool->shutdown.load(std::memory_order_acquire)) {
                syscall(SYS_futex, reinterpret_cast<uint32_t *>(&pool->generation), FUTEX_WAIT_PRIVATE,
                        seen_generation, nullptr, nullptr, 0);
            }
            pool->sleepers.fetch_sub(1, std::memory_order_acq_rel);
            current = pool->generation.load(std::memory_order_acquire);
        }
        if (pool->shutdown.load(std::memory_order_acquire)) return nullptr;
        seen_generation = current;

        const HmxWorkerPool::Task task = pool->current_task;
        if (worker_index < task.total_threads) {
            task.function(task.context, worker_index, task.total_threads);
        }
        if (pool->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            if (pool->caller_sleeping.load(std::memory_order_acquire)) {
                syscall(SYS_futex, reinterpret_cast<uint32_t *>(&pool->remaining), FUTEX_WAKE_PRIVATE, 1, nullptr,
                        nullptr, 0);
            }
        }
    }
}

struct Fp16MultiplyContext {
    HmxUnit * hmx;
    const uint16_t * activations;
    const uint16_t * weights;
    uint32_t tile_count;
    uint32_t batch_generation;
    bool start_zeroed;
    alignas(64) std::atomic<uint32_t> next_weight_item;
    alignas(64) std::atomic<uint32_t> next_activation_pair;
    alignas(64) std::atomic<uint32_t> next_work_item;
};

void unpack_fp16_weight_group(HmxUnit * hmx,
                              uint32_t tile,
                              int group,
                              uint32_t batch_generation,
                              const uint16_t * weight_tile) {
    uint32_t group_mask = 0;
    const int column_base = group * 8;
    for (int pair = 0; pair < 16; ++pair) {
        const uint16_t * pair_source = weight_tile + pair * 64 + column_base * 2;
        alignas(32) uint32_t bits0[8];
        alignas(32) uint32_t bits1[8];
        uint32_t pair_nonzero = 0;
        for (int lane = 0; lane < 8; ++lane) {
            const uint32_t even_bits = pair_source[lane * 2 + 0];
            const uint32_t odd_bits = pair_source[lane * 2 + 1];
            bits0[lane] = even_bits;
            bits1[lane] = odd_bits;
            pair_nonzero |= ((even_bits | odd_bits) & 0x7fffu);
        }
        if (pair_nonzero == 0u) continue;
        group_mask |= (1u << pair);
        Uint32x8 even_vector;
        Uint32x8 odd_vector;
        std::memcpy(&even_vector, bits0, 32);
        std::memcpy(&odd_vector, bits1, 32);
        Int32x8 mantissa0;
        Int32x8 exponent0;
        Int32x8 mantissa1;
        Int32x8 exponent1;
        unpack_half_fast_simd8(even_vector, &mantissa0, &exponent0);
        unpack_half_fast_simd8(odd_vector, &mantissa1, &exponent1);
        Fp16WeightPair8 & destination = hmx->fp16_weights[tile][group][pair];
        const Int16x8 packed_mantissa0 = __builtin_convertvector(mantissa0, Int16x8);
        const Int16x8 packed_exponent0 = __builtin_convertvector(exponent0, Int16x8);
        const Int16x8 packed_mantissa1 = __builtin_convertvector(mantissa1, Int16x8);
        const Int16x8 packed_exponent1 = __builtin_convertvector(exponent1, Int16x8);
        std::memcpy(destination.mantissa0, &packed_mantissa0, 16);
        std::memcpy(destination.exponent0, &packed_exponent0, 16);
        std::memcpy(destination.mantissa1, &packed_mantissa1, 16);
        std::memcpy(destination.exponent1, &packed_exponent1, 16);
    }
    Fp16WeightGroupState & group_state = hmx->fp16_weight_groups[tile][group];
    group_state.group_mask = group_mask;
    group_state.ready_generation.store(batch_generation, std::memory_order_release);
}

void unpack_fp16_activation_row_pair(HmxUnit * hmx,
                                     uint32_t row_pair,
                                     uint32_t tile_count,
                                     uint32_t batch_generation,
                                     const uint16_t * activations) {
    const uint32_t even_row = row_pair * 2;
    const uint32_t odd_row = even_row + 1;
    Fp16ActivationPairState & pair_state = hmx->fp16_activation_pairs[row_pair];
    uint32_t even_any_mask = 0;
    uint32_t odd_any_mask = 0;
    const size_t pair_offset = static_cast<size_t>(row_pair) * 64;
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        const uint16_t * source = activations + tile * 1024 + pair_offset;
        Fp16UnpackedHalf * even_destination = hmx->fp16_activations[even_row][tile];
        Fp16UnpackedHalf * odd_destination = hmx->fp16_activations[odd_row][tile];
        uint32_t even_mask = 0;
        uint32_t odd_mask = 0;
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int base_k = chunk * 8;
            alignas(32) uint32_t even_bits[8];
            alignas(32) uint32_t odd_bits[8];
            for (int lane = 0; lane < 8; ++lane) {
                const int k = base_k + lane;
                even_bits[lane] = source[k * 2 + 0];
                odd_bits[lane] = source[k * 2 + 1];
            }
            Uint32x8 even_vector;
            Uint32x8 odd_vector;
            std::memcpy(&even_vector, even_bits, 32);
            std::memcpy(&odd_vector, odd_bits, 32);
            Int32x8 even_mantissa;
            Int32x8 even_exponent;
            Int32x8 odd_mantissa;
            Int32x8 odd_exponent;
            unpack_half_fast_simd8(even_vector, &even_mantissa, &even_exponent);
            unpack_half_fast_simd8(odd_vector, &odd_mantissa, &odd_exponent);
            for (int lane = 0; lane < 8; ++lane) {
                const int k = base_k + lane;
                const int16_t even_mantissa_value = static_cast<int16_t>(even_mantissa[lane]);
                const int16_t odd_mantissa_value = static_cast<int16_t>(odd_mantissa[lane]);
                even_destination[k] = {even_mantissa_value, static_cast<int16_t>(even_exponent[lane])};
                odd_destination[k] = {odd_mantissa_value, static_cast<int16_t>(odd_exponent[lane])};
                if (even_mantissa_value != 0) even_mask |= (1u << (k >> 1));
                if (odd_mantissa_value != 0) odd_mask |= (1u << (k >> 1));
            }
        }
        pair_state.even_tile_masks[tile] = even_mask;
        pair_state.odd_tile_masks[tile] = odd_mask;
        even_any_mask |= even_mask;
        odd_any_mask |= odd_mask;
    }
    pair_state.even_any_mask = even_any_mask;
    pair_state.odd_any_mask = odd_any_mask;
    pair_state.ready_generation.store(batch_generation, std::memory_order_release);
}

inline void accumulate_fp16_row_group(HmxUnit * hmx,
                                      int row,
                                      int group,
                                      uint32_t tile_count,
                                      uint32_t batch_generation,
                                      bool start_zeroed,
                                      const uint32_t * row_tile_masks,
                                      uint32_t any_tile_mask) {
    Fp16AccumulatorGroup8 & stored = hmx->fp16_accumulators[row][group];
    if (any_tile_mask == 0u) {
        if (start_zeroed) {
            std::memset(&stored, 0, sizeof(stored));
        }
        return;
    }

    Simd8Fp16Accumulator accumulator{};
    if (!start_zeroed) {
        std::memcpy(&accumulator.mantissa, stored.mantissa, 32);
        std::memcpy(&accumulator.shift, stored.shift, 32);
        std::memcpy(&accumulator.frame, stored.frame, 32);
        std::memcpy(&accumulator.estimate, stored.estimate, 32);
        std::memcpy(&accumulator.started, stored.started, 32);
        accumulator.min_next_frame = compute_min_next_frame8(accumulator);
    } else {
        accumulator.min_next_frame = Int32x8{} + kNoEstimate;
    }

    bool modified = false;
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        const uint32_t row_mask = row_tile_masks[tile];
        if (row_mask == 0u) continue;
        const Fp16WeightGroupState & weight_state = hmx->fp16_weight_groups[tile][group];
        while (weight_state.ready_generation.load(std::memory_order_acquire) != batch_generation) {
            cpu_relax();
        }
        uint32_t pair_mask = row_mask & weight_state.group_mask;
        if (!pair_mask) continue;
        modified = true;
        const Fp16UnpackedHalf * activation_row = hmx->fp16_activations[row][tile];
        const Fp16WeightPair8 * weight_pairs = hmx->fp16_weights[tile][group];
        while (pair_mask) {
            const int pair = __builtin_ctz(pair_mask);
            pair_mask &= pair_mask - 1;
            const int index = pair * 2;
            accumulate_fp16_pair_simd8(accumulator,
                                       activation_row[index].signed_mantissa,
                                       activation_row[index].exponent,
                                       activation_row[index + 1].signed_mantissa,
                                       activation_row[index + 1].exponent,
                                       weight_pairs[pair]);
        }
    }

    if (modified || start_zeroed) {
        std::memcpy(stored.mantissa, &accumulator.mantissa, 32);
        std::memcpy(stored.shift, &accumulator.shift, 32);
        std::memcpy(stored.frame, &accumulator.frame, 32);
        std::memcpy(stored.estimate, &accumulator.estimate, 32);
        std::memcpy(stored.started, &accumulator.started, 32);
    }
}

void fp16_multiply_worker(void * raw, int, int) {
    auto * context = static_cast<Fp16MultiplyContext *>(raw);
    HmxUnit * hmx = context->hmx;
    const uint32_t tile_count = context->tile_count;
    const uint32_t batch_generation = context->batch_generation;
    const uint32_t total_weight_items = tile_count * 4u;
    const bool start_zeroed = context->start_zeroed;

    for (;;) {
        const uint32_t item = context->next_weight_item.fetch_add(1, std::memory_order_relaxed);
        if (item >= total_weight_items) break;
        const int group = static_cast<int>(item / tile_count);
        const uint32_t tile = item - static_cast<uint32_t>(group) * tile_count;
        unpack_fp16_weight_group(hmx, tile, group, batch_generation, context->weights + tile * 1024);
    }

    for (;;) {
        const uint32_t row_pair = context->next_activation_pair.fetch_add(1, std::memory_order_relaxed);
        if (row_pair >= 16u) break;
        unpack_fp16_activation_row_pair(hmx, row_pair, tile_count, batch_generation, context->activations);
    }

    for (;;) {
        const uint32_t item = context->next_work_item.fetch_add(1, std::memory_order_relaxed);
        if (item >= 128u) break;
        const int group = static_cast<int>(item >> 5);
        const int row = static_cast<int>(item & 31u);
        const int row_pair = row >> 1;

        const Fp16ActivationPairState & pair_state = hmx->fp16_activation_pairs[row_pair];
        while (pair_state.ready_generation.load(std::memory_order_acquire) != batch_generation) {
            cpu_relax();
        }

        const bool is_odd = (row & 1) != 0;
        accumulate_fp16_row_group(hmx, row, group, tile_count, batch_generation, start_zeroed,
                                  is_odd ? pair_state.odd_tile_masks : pair_state.even_tile_masks,
                                  is_odd ? pair_state.odd_any_mask : pair_state.even_any_mask);
    }
}

struct Fp16StoreContext {
    const HmxUnit * hmx;
    const HalfFields * scales;
    const HalfFields * biases;
    uint16_t * output;
    alignas(64) std::atomic<int> next_block;
};

void fp16_store_worker(void * raw, int, int) {
    auto * context = static_cast<Fp16StoreContext *>(raw);
    const HmxUnit * hmx = context->hmx;
    const HalfFields * scales = context->scales;
    const HalfFields * biases = context->biases;
    uint16_t * output = context->output;

    for (;;) {
        const int block = context->next_block.fetch_add(1, std::memory_order_relaxed);
        if (block >= 32) break;
        const int row_pair = block >> 1;
        const int group_start = (block & 1) * 2;
        const int even_row = row_pair * 2;
        const int odd_row = even_row + 1;
        uint16_t * pair_output = output + row_pair * 64;
        for (int group = group_start; group < group_start + 2; ++group) {
            const Fp16AccumulatorGroup8 & even_accumulator = hmx->fp16_accumulators[even_row][group];
            const Fp16AccumulatorGroup8 & odd_accumulator = hmx->fp16_accumulators[odd_row][group];
            const int column_base = group * 8;
            for (int lane = 0; lane < 8; ++lane) {
                const int column = column_base + lane;
                pair_output[column * 2 + 0] = finalize_fp16(
                    even_accumulator.mantissa[lane], even_accumulator.shift[lane], even_accumulator.started[lane],
                    scales[column], biases[column]);
                pair_output[column * 2 + 1] = finalize_fp16(
                    odd_accumulator.mantissa[lane], odd_accumulator.shift[lane], odd_accumulator.started[lane],
                    scales[column], biases[column]);
            }
        }
    }
}

struct U8S8MultiplyContext {
    HmxUnit * hmx;
    const uint8_t * activations;
    const int8_t * weights;
    uint32_t bank;
    uint32_t tile_count;
    uint32_t weight_stride;
    uint32_t batch_generation;
    bool start_zeroed;
};

__attribute__((always_inline)) inline Int32x8 multiply_add_i16x16(const Int16x16 & left, const Int16x16 & right) {
    const Int32x16 products = __builtin_convertvector(left, Int32x16) * __builtin_convertvector(right, Int32x16);
    const Int32x8 even = __builtin_shufflevector(products, products, 0, 2, 4, 6, 8, 10, 12, 14);
    const Int32x8 odd = __builtin_shufflevector(products, products, 1, 3, 5, 7, 9, 11, 13, 15);
    return even + odd;
}

__attribute__((always_inline)) inline Int16x16 broadcast_u8_pair_to_i16x16(uint8_t first, uint8_t second) {
    const uint32_t packed = static_cast<uint32_t>(first) | (static_cast<uint32_t>(second) << 16);
    const Uint32x8 broadcasted = Uint32x8{} + packed;
    return __builtin_bit_cast(Int16x16, broadcasted);
}

void unpack_u8s8_weight_tile(HmxUnit * hmx, uint32_t tile, const int8_t * weight_tile) {
    for (int k_block = 0; k_block < 8; ++k_block) {
        const int8_t * source = weight_tile + k_block * 128;
        const int even_k_pair = k_block * 2 + 0;
        const int odd_k_pair = k_block * 2 + 1;
        for (int group = 0; group < 4; ++group) {
            Int8x32 raw;
            std::memcpy(&raw, source + group * 32, 32);
            const Int8x16 even_bytes =
                __builtin_shufflevector(raw, raw, 0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29);
            const Int8x16 odd_bytes =
                __builtin_shufflevector(raw, raw, 2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31);
            const Int16x16 even_weights = __builtin_convertvector(even_bytes, Int16x16);
            const Int16x16 odd_weights = __builtin_convertvector(odd_bytes, Int16x16);
            std::memcpy(hmx->u8s8_weight_pairs[tile][even_k_pair][group], &even_weights, 32);
            std::memcpy(hmx->u8s8_weight_pairs[tile][odd_k_pair][group], &odd_weights, 32);
        }
    }
}

__attribute__((always_inline)) inline void accumulate_u8s8_row_pair(HmxUnit * hmx,
                                                                    int32_t (*accumulators)[32],
                                                                    uint32_t row_pair,
                                                                    uint32_t tile_count,
                                                                    uint32_t batch_generation,
                                                                    bool check_ready,
                                                                    bool start_zeroed,
                                                                    const uint8_t * activations) {
    const uint32_t row_block = row_pair >> 1;
    const uint32_t row_offset = (row_pair & 1u) * 2u;
    const uint32_t row0 = row_block * 4u + row_offset;

    Int32x8 accumulator0_group0{};
    Int32x8 accumulator0_group1{};
    Int32x8 accumulator0_group2{};
    Int32x8 accumulator0_group3{};
    Int32x8 accumulator1_group0{};
    Int32x8 accumulator1_group1{};
    Int32x8 accumulator1_group2{};
    Int32x8 accumulator1_group3{};
    if (!start_zeroed) {
        std::memcpy(&accumulator0_group0, accumulators[row0 + 0] + 0, 32);
        std::memcpy(&accumulator0_group1, accumulators[row0 + 0] + 8, 32);
        std::memcpy(&accumulator0_group2, accumulators[row0 + 0] + 16, 32);
        std::memcpy(&accumulator0_group3, accumulators[row0 + 0] + 24, 32);
        std::memcpy(&accumulator1_group0, accumulators[row0 + 1] + 0, 32);
        std::memcpy(&accumulator1_group1, accumulators[row0 + 1] + 8, 32);
        std::memcpy(&accumulator1_group2, accumulators[row0 + 1] + 16, 32);
        std::memcpy(&accumulator1_group3, accumulators[row0 + 1] + 24, 32);
    }

    const size_t activation_offset = static_cast<size_t>(row_block) * 128u + row_offset;
    for (uint32_t tile = 0; tile < tile_count; ++tile) {
        if (check_ready) {
            const U8S8WeightTileState & tile_state = hmx->u8s8_weight_tiles[tile];
            while (tile_state.ready_generation.load(std::memory_order_acquire) != batch_generation) {
                cpu_relax();
            }
        }
        const uint8_t * activation_source = activations + static_cast<size_t>(tile) * 2048u + activation_offset;
        for (int k_pair = 0; k_pair < 16; ++k_pair) {
            const int pair_base = k_pair * 8;
            const Int16x16 activation0 =
                broadcast_u8_pair_to_i16x16(activation_source[pair_base + 0], activation_source[pair_base + 4]);
            const Int16x16 activation1 =
                broadcast_u8_pair_to_i16x16(activation_source[pair_base + 1], activation_source[pair_base + 5]);
            Int16x16 weight0;
            Int16x16 weight1;
            Int16x16 weight2;
            Int16x16 weight3;
            std::memcpy(&weight0, hmx->u8s8_weight_pairs[tile][k_pair][0], 32);
            std::memcpy(&weight1, hmx->u8s8_weight_pairs[tile][k_pair][1], 32);
            std::memcpy(&weight2, hmx->u8s8_weight_pairs[tile][k_pair][2], 32);
            std::memcpy(&weight3, hmx->u8s8_weight_pairs[tile][k_pair][3], 32);
            accumulator0_group0 += multiply_add_i16x16(activation0, weight0);
            accumulator0_group1 += multiply_add_i16x16(activation0, weight1);
            accumulator0_group2 += multiply_add_i16x16(activation0, weight2);
            accumulator0_group3 += multiply_add_i16x16(activation0, weight3);
            accumulator1_group0 += multiply_add_i16x16(activation1, weight0);
            accumulator1_group1 += multiply_add_i16x16(activation1, weight1);
            accumulator1_group2 += multiply_add_i16x16(activation1, weight2);
            accumulator1_group3 += multiply_add_i16x16(activation1, weight3);
        }
    }

    std::memcpy(accumulators[row0 + 0] + 0, &accumulator0_group0, 32);
    std::memcpy(accumulators[row0 + 0] + 8, &accumulator0_group1, 32);
    std::memcpy(accumulators[row0 + 0] + 16, &accumulator0_group2, 32);
    std::memcpy(accumulators[row0 + 0] + 24, &accumulator0_group3, 32);
    std::memcpy(accumulators[row0 + 1] + 0, &accumulator1_group0, 32);
    std::memcpy(accumulators[row0 + 1] + 8, &accumulator1_group1, 32);
    std::memcpy(accumulators[row0 + 1] + 16, &accumulator1_group2, 32);
    std::memcpy(accumulators[row0 + 1] + 24, &accumulator1_group3, 32);
}

void u8s8_multiply_worker(void * raw, int worker_index, int worker_count) {
    auto * context = static_cast<U8S8MultiplyContext *>(raw);
    HmxUnit * hmx = context->hmx;
    int32_t (*accumulators)[32] = hmx->int32_accumulators[context->bank];
    const uint32_t tile_count = context->tile_count;
    const uint32_t weight_stride = context->weight_stride;
    const uint32_t batch_generation = context->batch_generation;
    const bool start_zeroed = context->start_zeroed;
    const uint32_t index = static_cast<uint32_t>(worker_index);
    const uint32_t stride = static_cast<uint32_t>(worker_count);

    for (uint32_t tile = index; tile < tile_count; tile += stride) {
        unpack_u8s8_weight_tile(hmx, tile, context->weights + static_cast<size_t>(tile) * weight_stride);
        hmx->u8s8_weight_tiles[tile].ready_generation.store(batch_generation, std::memory_order_release);
    }

    for (uint32_t row_pair = index; row_pair < 32u; row_pair += stride) {
        accumulate_u8s8_row_pair(hmx, accumulators, row_pair, tile_count, batch_generation, true, start_zeroed,
                                 context->activations);
    }
}

inline uint8_t saturate_u8_value(int32_t acc, int32_t bias, int64_t mantissa, int shift, int64_t zero) {
    const int64_t total = static_cast<int64_t>(acc) + static_cast<int64_t>(bias);
    const int64_t steps =
        (shift >= 0) ? (total >> shift) : static_cast<int64_t>(static_cast<uint64_t>(total) << (-shift));
    const int64_t quantized = zero + ((steps * mantissa) >> 14);
    if (quantized <= 0) return 0u;
    if (quantized >= 255) return 255u;
    return static_cast<uint8_t>(quantized);
}

}

void HmxWorkerPool::ensure_initialized(int desired_workers) {
    static const int hardware_limit = []() {
        const unsigned hardware_threads = std::thread::hardware_concurrency();
        return (hardware_threads > 1) ? std::min<int>(kMaxWorkers, static_cast<int>(hardware_threads) - 1) : 0;
    }();
    const int target = std::min(desired_workers, hardware_limit);
    const uint32_t current_generation = generation.load(std::memory_order_acquire);
    while (worker_count < target) {
        initialized = true;
        auto * arguments = new WorkerStartArguments{this, worker_count + 1, current_generation};
        if (pthread_create(&threads[worker_count], nullptr, hmx_worker_main, arguments) == 0) {
            ++worker_count;
        } else {
            delete arguments;
            break;
        }
    }
}

void HmxWorkerPool::run(int total_threads, void (*function)(void *, int, int), void * context) {
    if (total_threads - 1 > worker_count) ensure_initialized(total_threads - 1);
    const int effective_threads = std::min<int>(total_threads, worker_count + 1);
    if (effective_threads <= 1) {
        function(context, 0, 1);
        return;
    }

    current_task = {function, context, effective_threads};
    remaining.store(worker_count, std::memory_order_release);
    generation.fetch_add(1, std::memory_order_acq_rel);
    if (sleepers.load(std::memory_order_acquire) > 0) {
        syscall(SYS_futex, reinterpret_cast<uint32_t *>(&generation), FUTEX_WAKE_PRIVATE, kMaxWorkers, nullptr,
                nullptr, 0);
    }

    function(context, 0, effective_threads);

    int left = remaining.load(std::memory_order_acquire);
    while (left > 0) {
        for (int spin = 0; spin < kCallerSpinLimit && left > 0; ++spin) {
            cpu_relax();
            left = remaining.load(std::memory_order_acquire);
        }
        if (left > 0) {
            caller_sleeping.store(true, std::memory_order_seq_cst);
            left = remaining.load(std::memory_order_acquire);
            if (left > 0) {
                syscall(SYS_futex, reinterpret_cast<uint32_t *>(&remaining), FUTEX_WAIT_PRIVATE, left, nullptr,
                        nullptr, 0);
            }
            caller_sleeping.store(false, std::memory_order_relaxed);
            left = remaining.load(std::memory_order_acquire);
        }
    }
}

HmxWorkerPool::~HmxWorkerPool() {
    if (!initialized || worker_count == 0) return;
    shutdown.store(true, std::memory_order_release);
    generation.fetch_add(1, std::memory_order_acq_rel);
    syscall(SYS_futex, reinterpret_cast<uint32_t *>(&generation), FUTEX_WAKE_PRIVATE, kMaxWorkers, nullptr, nullptr, 0);
    for (int i = 0; i < worker_count; ++i) pthread_join(threads[i], nullptr);
}

void HmxUnit::clear_fp16() {
    if (fp16_dirty) {
        fp16_accumulators_zeroed = true;
        fp16_dirty = false;
    }
    has_pending_fp16_activation = false;
    has_pending_fp16_weight = false;
}

void HmxUnit::clear_int32() {
    const uint32_t bank = int32_active;
    if (int32_dirty[bank]) {
        int32_accumulators_zeroed[bank] = true;
        int32_dirty[bank] = false;
    }
    has_pending_u8_activation = false;
    has_pending_u8_single = false;
    has_pending_s8_weight = false;
}

void HmxUnit::swap_acc() {
    int32_active ^= 1u;
}

}

extern "C" {

void dsp_hmx_clear_fp16(dsp2x86::CpuState * cpu) {
    cpu->hmx->clear_fp16();
}

void dsp_hmx_clear_int32(dsp2x86::CpuState * cpu) {
    cpu->hmx->clear_int32();
}

void dsp_hmx_swap_acc(dsp2x86::CpuState * cpu) {
    cpu->hmx->swap_acc();
}

void dsp_hmx_load_bias(dsp2x86::CpuState * cpu, uint32_t block_address) {
    cpu->hmx->bias_address = block_address;
}

void dsp_hmx_stage_activation_fp16(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t range) {
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    if (hmx->has_pending_fp16_weight) {
        const uint32_t weight_address = hmx->pending_fp16_weight_address;
        hmx->has_pending_fp16_weight = false;
        hmx->has_pending_fp16_activation = false;
        dsp_hmx_mul_fp16(cpu, activation_address, weight_address, range);
    } else {
        hmx->has_pending_fp16_activation = true;
        hmx->pending_fp16_activation_address = activation_address;
        hmx->pending_fp16_range = range;
    }
}

void dsp_hmx_stage_weight_fp16(dsp2x86::CpuState * cpu, uint32_t weight_address, uint32_t range) {
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    if (hmx->has_pending_fp16_activation) {
        const uint32_t activation_address = hmx->pending_fp16_activation_address;
        const uint32_t effective_range = hmx->pending_fp16_range;
        hmx->has_pending_fp16_activation = false;
        hmx->has_pending_fp16_weight = false;
        dsp_hmx_mul_fp16(cpu, activation_address, weight_address, effective_range);
    } else {
        hmx->has_pending_fp16_weight = true;
        hmx->pending_fp16_weight_address = weight_address;
        hmx->pending_fp16_range = range;
    }
}

void dsp_hmx_stage_activation_u8(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t range) {
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    if (hmx->has_pending_s8_weight) {
        const uint32_t weight_address = hmx->pending_s8_weight_address;
        const uint32_t deep_weights = hmx->pending_s8_deep_weights;
        hmx->has_pending_s8_weight = false;
        hmx->has_pending_u8_activation = false;
        hmx->has_pending_u8_single = false;
        dsp_hmx_mul_u8s8(cpu, activation_address, weight_address, range, deep_weights);
    } else {
        hmx->has_pending_u8_activation = true;
        hmx->has_pending_u8_single = false;
        hmx->pending_u8_activation_address = activation_address;
        hmx->pending_u8_range = range;
    }
}

void dsp_hmx_stage_activation_u8_single(dsp2x86::CpuState * cpu, uint32_t activation_rs, uint32_t activation_rt) {
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    if (hmx->has_pending_s8_weight) {
        const uint32_t weight_address = hmx->pending_s8_weight_address;
        const uint32_t deep_weights = hmx->pending_s8_deep_weights;
        hmx->has_pending_s8_weight = false;
        hmx->has_pending_u8_activation = false;
        hmx->has_pending_u8_single = false;
        dsp_hmx_mul_u8s8_single(cpu, activation_rs, activation_rt, weight_address, deep_weights);
    } else {
        hmx->has_pending_u8_activation = true;
        hmx->has_pending_u8_single = true;
        hmx->pending_u8_activation_address = activation_rs;
        hmx->pending_u8_range = activation_rt;
    }
}

void dsp_hmx_stage_weight_s8(dsp2x86::CpuState * cpu, uint32_t weight_address, uint32_t range, uint32_t deep_weights) {
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    if (hmx->has_pending_u8_activation) {
        const uint32_t activation_address = hmx->pending_u8_activation_address;
        const uint32_t effective_range = hmx->pending_u8_range;
        const bool is_single = hmx->has_pending_u8_single;
        hmx->has_pending_u8_activation = false;
        hmx->has_pending_u8_single = false;
        hmx->has_pending_s8_weight = false;
        if (is_single) {
            dsp_hmx_mul_u8s8_single(cpu, activation_address, effective_range, weight_address, deep_weights);
        } else {
            dsp_hmx_mul_u8s8(cpu, activation_address, weight_address, effective_range, deep_weights);
        }
    } else {
        hmx->has_pending_s8_weight = true;
        hmx->pending_s8_weight_address = weight_address;
        hmx->pending_u8_range = range;
        hmx->pending_s8_deep_weights = deep_weights;
    }
}

void dsp_hmx_mul_fp16(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t weight_address, uint32_t range) {
    const uint32_t tile_count = (range + 1u) / 2048u;
    if (tile_count == 0) return;

    const auto * activations = reinterpret_cast<const uint16_t *>(cpu->memory_base + activation_address);
    const auto * weights = reinterpret_cast<const uint16_t *>(cpu->memory_base + weight_address);
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    hmx->fp16_dirty = true;

    const int worker_threads = dsp2x86::default_hmx_thread_count();

    for (uint32_t base_tile = 0; base_tile < tile_count; base_tile += dsp2x86::HmxUnit::kMaxFp16BatchTiles) {
        const uint32_t batch = std::min<uint32_t>(dsp2x86::HmxUnit::kMaxFp16BatchTiles, tile_count - base_tile);
        ++hmx->fp16_batch_generation;
        if (hmx->fp16_batch_generation == 0u) {
            for (uint32_t tile = 0; tile < dsp2x86::HmxUnit::kMaxFp16BatchTiles; ++tile) {
                for (int group = 0; group < 4; ++group) {
                    hmx->fp16_weight_groups[tile][group].ready_generation.store(0u, std::memory_order_relaxed);
                }
            }
            for (int row_pair = 0; row_pair < 16; ++row_pair) {
                hmx->fp16_activation_pairs[row_pair].ready_generation.store(0u, std::memory_order_relaxed);
            }
            hmx->fp16_batch_generation = 1u;
        }
        dsp2x86::Fp16MultiplyContext context;
        context.hmx = hmx;
        context.activations = activations + base_tile * 1024;
        context.weights = weights + base_tile * 1024;
        context.tile_count = batch;
        context.batch_generation = hmx->fp16_batch_generation;
        context.start_zeroed = hmx->fp16_accumulators_zeroed;
        context.next_weight_item.store(0, std::memory_order_relaxed);
        context.next_activation_pair.store(0, std::memory_order_relaxed);
        context.next_work_item.store(0, std::memory_order_relaxed);
        hmx->worker_pool.run(worker_threads, dsp2x86::fp16_multiply_worker, &context);
        hmx->fp16_accumulators_zeroed = false;
    }
}

void dsp_hmx_store_fp16(dsp2x86::CpuState * cpu, uint32_t output_address) {
    const auto * block = reinterpret_cast<const uint32_t *>(cpu->memory_base + cpu->hmx->bias_address);
    auto * output = reinterpret_cast<uint16_t *>(cpu->memory_base + output_address);
    dsp2x86::HmxUnit * hmx = cpu->hmx;

    dsp2x86::HalfFields scales[32];
    dsp2x86::HalfFields biases[32];
    for (int column = 0; column < 32; ++column) {
        scales[column] = dsp2x86::unpack_half(static_cast<uint16_t>(block[column] & 0xffffu));
        biases[column] = dsp2x86::unpack_half(static_cast<uint16_t>(block[column] >> 16));
    }

    if (hmx->fp16_accumulators_zeroed) {
        for (int column = 0; column < 32; ++column) {
            const uint16_t value = dsp2x86::finalize_fp16(0, 0, 0, scales[column], biases[column]);
            for (int row = 0; row < 32; ++row) {
                output[(row >> 1) * 64 + column * 2 + (row & 1)] = value;
            }
        }
        hmx->fp16_dirty = false;
        return;
    }

    const int store_threads = dsp2x86::default_hmx_thread_count();
    dsp2x86::Fp16StoreContext context;
    context.hmx = hmx;
    context.scales = scales;
    context.biases = biases;
    context.output = output;
    context.next_block.store(0, std::memory_order_relaxed);
    hmx->worker_pool.run(store_threads, dsp2x86::fp16_store_worker, &context);
    hmx->fp16_accumulators_zeroed = true;
    hmx->fp16_dirty = false;
}

void dsp_hmx_mul_u8s8(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t weight_address, uint32_t range,
                      uint32_t deep_weights) {
    const uint32_t tile_count = (range + 1u) / 2048u;
    if (tile_count == 0) return;

    const uint32_t weight_stride = deep_weights ? 2048u : 1024u;
    const uint8_t * activation_base = cpu->memory_base + activation_address;
    const int8_t * weight_base = reinterpret_cast<const int8_t *>(cpu->memory_base + weight_address);
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    const uint32_t bank = hmx->int32_active;
    int32_t (*accumulators)[32] = hmx->int32_accumulators[bank];
    hmx->int32_dirty[bank] = true;

    constexpr uint32_t kParallelMinTiles = 4u;
    const int worker_threads = std::min(16, dsp2x86::default_hmx_thread_count());

    for (uint32_t base_tile = 0; base_tile < tile_count; base_tile += dsp2x86::HmxUnit::kMaxInt8BatchTiles) {
        const uint32_t batch = std::min<uint32_t>(dsp2x86::HmxUnit::kMaxInt8BatchTiles, tile_count - base_tile);
        const uint8_t * batch_activations = activation_base + static_cast<size_t>(base_tile) * 2048u;
        const int8_t * batch_weights = weight_base + static_cast<size_t>(base_tile) * weight_stride;
        const bool start_zeroed = hmx->int32_accumulators_zeroed[bank];

        if (worker_threads <= 1 || batch < kParallelMinTiles) {
            for (uint32_t tile = 0; tile < batch; ++tile) {
                dsp2x86::unpack_u8s8_weight_tile(hmx, tile, batch_weights + static_cast<size_t>(tile) * weight_stride);
            }
            for (uint32_t row_pair = 0; row_pair < 32u; ++row_pair) {
                dsp2x86::accumulate_u8s8_row_pair(hmx, accumulators, row_pair, batch, 0u, false, start_zeroed,
                                                  batch_activations);
            }
        } else {
            ++hmx->u8s8_batch_generation;
            if (hmx->u8s8_batch_generation == 0u) {
                for (uint32_t tile = 0; tile < dsp2x86::HmxUnit::kMaxInt8BatchTiles; ++tile) {
                    hmx->u8s8_weight_tiles[tile].ready_generation.store(0u, std::memory_order_relaxed);
                }
                hmx->u8s8_batch_generation = 1u;
            }
            dsp2x86::U8S8MultiplyContext context;
            context.hmx = hmx;
            context.activations = batch_activations;
            context.weights = batch_weights;
            context.bank = bank;
            context.tile_count = batch;
            context.weight_stride = weight_stride;
            context.batch_generation = hmx->u8s8_batch_generation;
            context.start_zeroed = start_zeroed;
            hmx->worker_pool.run(worker_threads, dsp2x86::u8s8_multiply_worker, &context);
        }
        hmx->int32_accumulators_zeroed[bank] = false;
    }
}

void dsp_hmx_mul_u8s8_single(dsp2x86::CpuState * cpu, uint32_t activation_rs, uint32_t activation_rt,
                             uint32_t weight_address, uint32_t deep_weights) {
    (void)deep_weights;
    const uint32_t base0 = activation_rs & ~0x7ffu;
    const int32_t dy = static_cast<int32_t>(activation_rt & ~0x7ffu);
    const uint32_t base1 = static_cast<uint32_t>(static_cast<int64_t>(base0) + static_cast<int64_t>(dy));
    const uint32_t spatial_offset = (((activation_rs >> 7) & 0xfu) << 1) | ((activation_rs >> 1) & 1u);
    const uint32_t spatial_mask = (((activation_rt >> 7) & 0xfu) << 1) | ((activation_rt >> 1) & 1u);
    const uint32_t channel_start = (activation_rs >> 2) & 0x1fu;
    const uint32_t channel_stop = (activation_rt >> 2) & 0x1fu;

    const uint8_t * crouton0 = cpu->memory_base + base0;
    const uint8_t * crouton1 = cpu->memory_base + base1;
    const int8_t * weight_tile = reinterpret_cast<const int8_t *>(cpu->memory_base + weight_address);
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    const uint32_t bank = hmx->int32_active;
    int32_t (*accumulators)[32] = hmx->int32_accumulators[bank];
    hmx->int32_dirty[bank] = true;
    const bool start_zeroed = hmx->int32_accumulators_zeroed[bank];

    dsp2x86::unpack_u8s8_weight_tile(hmx, 0u, weight_tile);

    uint32_t y_so = 0;
    uint32_t y_bits = 0;
    for (uint32_t bit = 0; bit < 5u; ++bit) {
        if ((spatial_mask >> bit) & 1u) {
            y_so |= ((spatial_offset >> bit) & 1u) << y_bits;
            ++y_bits;
        }
    }
    const uint32_t y_limit = 1u << y_bits;
    const bool all_channels = (channel_start == 0u && channel_stop == 31u);
    const bool any_channels = (channel_start <= channel_stop);

    for (uint32_t row_pair = 0; row_pair < 32u; ++row_pair) {
        const uint32_t row0 = row_pair * 2u;
        dsp2x86::Int32x8 acc0_group0{};
        dsp2x86::Int32x8 acc0_group1{};
        dsp2x86::Int32x8 acc0_group2{};
        dsp2x86::Int32x8 acc0_group3{};
        dsp2x86::Int32x8 acc1_group0{};
        dsp2x86::Int32x8 acc1_group1{};
        dsp2x86::Int32x8 acc1_group2{};
        dsp2x86::Int32x8 acc1_group3{};
        if (!start_zeroed) {
            std::memcpy(&acc0_group0, accumulators[row0 + 0] + 0, 32);
            std::memcpy(&acc0_group1, accumulators[row0 + 0] + 8, 32);
            std::memcpy(&acc0_group2, accumulators[row0 + 0] + 16, 32);
            std::memcpy(&acc0_group3, accumulators[row0 + 0] + 24, 32);
            std::memcpy(&acc1_group0, accumulators[row0 + 1] + 0, 32);
            std::memcpy(&acc1_group1, accumulators[row0 + 1] + 8, 32);
            std::memcpy(&acc1_group2, accumulators[row0 + 1] + 16, 32);
            std::memcpy(&acc1_group3, accumulators[row0 + 1] + 24, 32);
        }

        if (any_channels) {
            uint32_t y_p = 0;
            uint32_t y_idx = 0;
            for (uint32_t bit = 0; bit < 5u; ++bit) {
                if ((spatial_mask >> bit) & 1u) {
                    y_p |= ((row_pair >> bit) & 1u) << y_idx;
                    ++y_idx;
                }
            }
            const uint32_t y_sum = y_p + y_so;
            const bool use_second = (y_sum >= y_limit);
            const uint32_t y_wrapped = y_sum & (y_limit - 1u);
            uint32_t src_pair = row_pair & ~spatial_mask;
            y_idx = 0;
            for (uint32_t bit = 0; bit < 5u; ++bit) {
                if ((spatial_mask >> bit) & 1u) {
                    src_pair |= ((y_wrapped >> y_idx) & 1u) << bit;
                    ++y_idx;
                }
            }
            const uint8_t * crouton = use_second ? crouton1 : crouton0;
            const uint8_t * activation_source =
                crouton + static_cast<size_t>(src_pair >> 1) * 128u + static_cast<size_t>((src_pair & 1u) * 2u);
            for (int k_pair = 0; k_pair < 16; ++k_pair) {
                const uint32_t k0 = static_cast<uint32_t>(k_pair * 2);
                const uint32_t k1 = k0 + 1u;
                const bool k0_valid = all_channels || (k0 >= channel_start && k0 <= channel_stop);
                const bool k1_valid = all_channels || (k1 >= channel_start && k1 <= channel_stop);
                if (!k0_valid && !k1_valid) continue;
                const int pair_base = k_pair * 8;
                const uint8_t a00 = k0_valid ? activation_source[pair_base + 0] : 0u;
                const uint8_t a01 = k1_valid ? activation_source[pair_base + 4] : 0u;
                const uint8_t a10 = k0_valid ? activation_source[pair_base + 1] : 0u;
                const uint8_t a11 = k1_valid ? activation_source[pair_base + 5] : 0u;
                const dsp2x86::Int16x16 activation0 = dsp2x86::broadcast_u8_pair_to_i16x16(a00, a01);
                const dsp2x86::Int16x16 activation1 = dsp2x86::broadcast_u8_pair_to_i16x16(a10, a11);
                dsp2x86::Int16x16 weight0;
                dsp2x86::Int16x16 weight1;
                dsp2x86::Int16x16 weight2;
                dsp2x86::Int16x16 weight3;
                std::memcpy(&weight0, hmx->u8s8_weight_pairs[0][k_pair][0], 32);
                std::memcpy(&weight1, hmx->u8s8_weight_pairs[0][k_pair][1], 32);
                std::memcpy(&weight2, hmx->u8s8_weight_pairs[0][k_pair][2], 32);
                std::memcpy(&weight3, hmx->u8s8_weight_pairs[0][k_pair][3], 32);
                acc0_group0 += dsp2x86::multiply_add_i16x16(activation0, weight0);
                acc0_group1 += dsp2x86::multiply_add_i16x16(activation0, weight1);
                acc0_group2 += dsp2x86::multiply_add_i16x16(activation0, weight2);
                acc0_group3 += dsp2x86::multiply_add_i16x16(activation0, weight3);
                acc1_group0 += dsp2x86::multiply_add_i16x16(activation1, weight0);
                acc1_group1 += dsp2x86::multiply_add_i16x16(activation1, weight1);
                acc1_group2 += dsp2x86::multiply_add_i16x16(activation1, weight2);
                acc1_group3 += dsp2x86::multiply_add_i16x16(activation1, weight3);
            }
        }

        std::memcpy(accumulators[row0 + 0] + 0, &acc0_group0, 32);
        std::memcpy(accumulators[row0 + 0] + 8, &acc0_group1, 32);
        std::memcpy(accumulators[row0 + 0] + 16, &acc0_group2, 32);
        std::memcpy(accumulators[row0 + 0] + 24, &acc0_group3, 32);
        std::memcpy(accumulators[row0 + 1] + 0, &acc1_group0, 32);
        std::memcpy(accumulators[row0 + 1] + 8, &acc1_group1, 32);
        std::memcpy(accumulators[row0 + 1] + 16, &acc1_group2, 32);
        std::memcpy(accumulators[row0 + 1] + 24, &acc1_group3, 32);
    }

    hmx->int32_accumulators_zeroed[bank] = false;
}

void dsp_hmx_store_u8(dsp2x86::CpuState * cpu, uint32_t output_address, uint32_t retain) {
    const auto * __restrict block = reinterpret_cast<const uint32_t *>(cpu->memory_base + cpu->hmx->bias_address);
    uint8_t * __restrict output = cpu->memory_base + output_address;
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    const uint32_t bank = hmx->int32_active;

    alignas(32) int32_t biases[32];
    alignas(32) int32_t shifts[32];
    for (int column = 0; column < 32; ++column) {
        const uint32_t scale_word = block[column];
        biases[column] = static_cast<int32_t>(block[32 + column]);
        const int exponent = static_cast<int>((scale_word >> 10) & 0x1fu);
        shifts[column] = (exponent <= 24) ? (24 - exponent) : 0;
    }

    if (hmx->int32_accumulators_zeroed[bank]) {
        alignas(32) uint32_t zero_words[32];
        for (int column = 0; column < 32; ++column) {
            const uint32_t byte_value = static_cast<uint32_t>((biases[column] >> shifts[column]) & 0xff);
            zero_words[column] = byte_value * 0x01010101u;
        }
        for (int row_block = 0; row_block < 16; ++row_block) {
            std::memcpy(output + row_block * 128, zero_words, 128);
        }
        if (!retain) {
            hmx->clear_int32();
            hmx->swap_acc();
        }
        return;
    }

    dsp2x86::Int32x8 bias_vectors[4];
    dsp2x86::Int32x8 shift_vectors[4];
    for (int group = 0; group < 4; ++group) {
        std::memcpy(&bias_vectors[group], biases + group * 8, 32);
        std::memcpy(&shift_vectors[group], shifts + group * 8, 32);
    }

    const int32_t (* __restrict accumulators)[32] = hmx->int32_accumulators[bank];
    const dsp2x86::Uint32x8 byte_mask = dsp2x86::Uint32x8{} + 0xffu;
    for (int row_block = 0; row_block < 16; ++row_block) {
        const int row0 = row_block * 4;
        uint8_t * __restrict output_block = output + row_block * 128;
        for (int group = 0; group < 4; ++group) {
            const int column_base = group * 8;
            const dsp2x86::Int32x8 bias = bias_vectors[group];
            const dsp2x86::Int32x8 shift = shift_vectors[group];
            dsp2x86::Int32x8 value0;
            dsp2x86::Int32x8 value1;
            dsp2x86::Int32x8 value2;
            dsp2x86::Int32x8 value3;
            std::memcpy(&value0, accumulators[row0 + 0] + column_base, 32);
            std::memcpy(&value1, accumulators[row0 + 1] + column_base, 32);
            std::memcpy(&value2, accumulators[row0 + 2] + column_base, 32);
            std::memcpy(&value3, accumulators[row0 + 3] + column_base, 32);
            const dsp2x86::Uint32x8 byte0 = __builtin_bit_cast(dsp2x86::Uint32x8, (value0 + bias) >> shift) & byte_mask;
            const dsp2x86::Uint32x8 byte1 = __builtin_bit_cast(dsp2x86::Uint32x8, (value1 + bias) >> shift) & byte_mask;
            const dsp2x86::Uint32x8 byte2 = __builtin_bit_cast(dsp2x86::Uint32x8, (value2 + bias) >> shift) & byte_mask;
            const dsp2x86::Uint32x8 byte3 = __builtin_bit_cast(dsp2x86::Uint32x8, (value3 + bias) >> shift) & byte_mask;
            const dsp2x86::Uint32x8 packed = byte0 | (byte1 << 8) | (byte2 << 16) | (byte3 << 24);
            std::memcpy(output_block + group * 32, &packed, 32);
        }
    }
    if (!retain) {
        hmx->clear_int32();
        hmx->swap_acc();
    }
}

void dsp_hmx_store_u8_sat(dsp2x86::CpuState * cpu, uint32_t output_address) {
    const auto * __restrict block = reinterpret_cast<const uint32_t *>(cpu->memory_base + cpu->hmx->bias_address);
    uint8_t * __restrict output = cpu->memory_base + output_address;
    dsp2x86::HmxUnit * hmx = cpu->hmx;
    const uint32_t bank = hmx->int32_active;

    int32_t biases[32];
    int64_t mantissas[32];
    int shifts[32];
    int64_t zeros[32];
    for (int column = 0; column < 32; ++column) {
        const uint32_t scale_word = block[column];
        const int exponent = static_cast<int>((scale_word >> 10) & 0x1fu);
        const int64_t fraction = static_cast<int64_t>(scale_word & 0x3ffu);
        biases[column] = static_cast<int32_t>(block[32 + column]);
        mantissas[column] = (exponent > 0) ? (1024 + fraction) : fraction;
        shifts[column] = 20 - exponent;
        zeros[column] = static_cast<int64_t>((scale_word >> 23) & 0xffu);
    }

    if (hmx->int32_accumulators_zeroed[bank]) {
        alignas(32) uint32_t zero_words[32];
        for (int column = 0; column < 32; ++column) {
            const uint32_t byte_value =
                dsp2x86::saturate_u8_value(0, biases[column], mantissas[column], shifts[column], zeros[column]);
            zero_words[column] = byte_value * 0x01010101u;
        }
        for (int row_block = 0; row_block < 16; ++row_block) {
            std::memcpy(output + row_block * 128, zero_words, 128);
        }
        hmx->clear_int32();
        hmx->swap_acc();
        return;
    }

    const int32_t (* __restrict accumulators)[32] = hmx->int32_accumulators[bank];
    for (int row_block = 0; row_block < 16; ++row_block) {
        const int row0 = row_block * 4;
        uint8_t * __restrict output_block = output + row_block * 128;
        for (int column = 0; column < 32; ++column) {
            const int32_t bias = biases[column];
            const int64_t mantissa = mantissas[column];
            const int shift = shifts[column];
            const int64_t zero = zeros[column];
            output_block[column * 4 + 0] =
                dsp2x86::saturate_u8_value(accumulators[row0 + 0][column], bias, mantissa, shift, zero);
            output_block[column * 4 + 1] =
                dsp2x86::saturate_u8_value(accumulators[row0 + 1][column], bias, mantissa, shift, zero);
            output_block[column * 4 + 2] =
                dsp2x86::saturate_u8_value(accumulators[row0 + 2][column], bias, mantissa, shift, zero);
            output_block[column * 4 + 3] =
                dsp2x86::saturate_u8_value(accumulators[row0 + 3][column], bias, mantissa, shift, zero);
        }
    }
    hmx->clear_int32();
    hmx->swap_acc();
}

}
