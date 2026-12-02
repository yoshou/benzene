#pragma once

#include <cstddef>
#include <cstdint>

namespace benzene::tile {

// A tile: 32 x 32 fp16, or 64 rows x 32 uint8 activations.
constexpr size_t kTileBytes = 2048;

// One multiply covers at most 32 k tiles: the tiles per multiply of a run of k_tiles, spread evenly.
constexpr int tiles_per_load(int k_tiles) {
    constexpr int kMaximumTilesPerLoad = 32;
    const int loads = (k_tiles + kMaximumTilesPerLoad - 1) / kMaximumTilesPerLoad;
    return (k_tiles + loads - 1) / loads;
}

// HMX instructions are queued: the issuing thread blocks only when the queue is full, at mxclracc (which waits for the
// queued work) or at a scalar store after an HMX store (ordered behind it).
inline void clear_fp16_accumulator() {
    asm volatile("mxclracc.hf\n");
}
inline void clear_integer_accumulator() {
    asm volatile("mxclracc\n");
}

// The output block register ("bias"): per column the output scale and bias of the next store.
inline void load_output_block(const void * block) {
    asm volatile("bias = mxmem2(%0)\n" ::"r"(block) : "memory");
}

// Accumulates fp16 activation tiles (:deep) times fp16 weight tiles; `range` = bytes of the activation run - 1.
inline void multiply_fp16(const void * activations, const void * weights, uint32_t range) {
    asm volatile("{\n activation.hf = mxmem(%0, %2):deep\n weight.hf = mxmem(%1, %2)\n}\n" ::"r"(activations),
                 "r"(weights), "r"(range)
                 : "memory");
}

// Accumulates uint8 activation tiles (:deep) times int8 weight tiles.
inline void multiply_uint8_int8(const void * activations, const void * weights, uint32_t range) {
    asm volatile("{\n activation.ub = mxmem(%0, %2):deep\n weight.b = mxmem(%1, %2)\n}\n" ::"r"(activations),
                 "r"(weights), "r"(range)
                 : "memory");
}

// The same with the weights also read :deep (weight tiles laid out as the activation tiles' depth pairs).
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

}  // namespace benzene::tile
