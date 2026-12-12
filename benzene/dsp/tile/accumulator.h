#pragma once

#include <cstddef>
#include <cstdint>

namespace benzene::tile {

constexpr size_t kTileBytes = 2048;

constexpr int tiles_per_load(int k_tiles) {
    constexpr int kMaximumTilesPerLoad = 32;
    const int loads = (k_tiles + kMaximumTilesPerLoad - 1) / kMaximumTilesPerLoad;
    return (k_tiles + loads - 1) / loads;
}

inline void clear_fp16_accumulator() {
    asm volatile("mxclracc.hf\n");
}
inline void clear_integer_accumulator() {
    asm volatile("mxclracc\n");
}

inline void load_output_block(const void * block) {
    asm volatile("bias = mxmem2(%0)\n" ::"r"(block) : "memory");
}

inline void multiply_fp16(const void * activations, const void * weights, uint32_t range) {
    asm volatile("{\n activation.hf = mxmem(%0, %2):deep\n weight.hf = mxmem(%1, %2)\n}\n" ::"r"(activations),
                 "r"(weights), "r"(range)
                 : "memory");
}

inline void multiply_uint8_int8(const void * activations, const void * weights, uint32_t range) {
    asm volatile("{\n activation.ub = mxmem(%0, %2):deep\n weight.b = mxmem(%1, %2)\n}\n" ::"r"(activations),
                 "r"(weights), "r"(range)
                 : "memory");
}

inline void multiply_uint8_int8_packed(const void * activations, uint32_t activation_range, const void * weights,
                                       uint32_t weight_range) {
    asm volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(activations),
                 "r"(activation_range), "r"(weights), "r"(weight_range)
                 : "memory");
}

inline void swap_accumulator() {
    asm volatile("mxswapacc\n" ::: "memory");
}

inline void multiply_uint8_int8_deep_weights(const void * activations, const void * weights, uint32_t range) {
    asm volatile("{\n activation.ub = mxmem(%0, %2):deep\n weight.b = mxmem(%1, %2):deep\n}\n" ::"r"(activations),
                 "r"(weights), "r"(range)
                 : "memory");
}

inline void store_fp16(void * output) {
    asm volatile("mxmem(%0, %1):after.hf = acc\n" ::"r"(output), "r"(0) : "memory");
}

inline void store_uint8_and_retain(void * output) {
    asm volatile("mxmem(%0, %1):after:retain.ub = acc\n" ::"r"(output), "r"(0) : "memory");
}

inline void store_uint8(void * output) {
    asm volatile("mxmem(%0, %1):after.ub = acc\n" ::"r"(output), "r"(0) : "memory");
}

inline void store_uint8_saturated(void * output) {
    asm volatile("mxmem(%0, %1):after:sat.ub = acc\n" ::"r"(output), "r"(0) : "memory");
}

}
