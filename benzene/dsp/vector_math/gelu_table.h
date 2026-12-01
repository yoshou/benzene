#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/vector.h"
#include "dsp/runtime/heap.h"
#include "dsp/vector_math/functions.h"

namespace benzene::vector_math {

// The GELU table of the GEMM output stages: values[b] = T(x) = GELU(-x) for the fp16 magnitude x with bits b (0 from 16
// on), so that GELU(x) = T(|x|) + max(x, 0); a halfword gather (gather_halfwords on a VTCM copy) finds T(|x|) at byte
// offset bits(x) << 1 (the shift drops the sign).
constexpr int kGeluTableEntries = 32768;
constexpr int kGeluTableVectors = kGeluTableEntries / 64;
constexpr size_t kGeluTableBytes = static_cast<size_t>(kGeluTableEntries) * sizeof(_Float16);

enum class GeluForm : uint8_t { kErf, kTanh };

inline runtime::HeapArray<Vector<_Float16>> build_gelu_table(GeluForm form) {
    constexpr int kFirstMagnitudeOf16 = 0x4C00;  // fp16 bits of 16.0
    runtime::HeapArray<Vector<_Float16>> table = runtime::allocate_array<Vector<_Float16>>(kGeluTableVectors);
    if (!table) return table;

    alignas(128) int16_t lane_indices[64];
    for (int i = 0; i < 64; i++) lane_indices[i] = static_cast<int16_t>(i);
    const Vector<int16_t> lanes = hvx::load(lane_indices);
    const bool tanh_form = form == GeluForm::kTanh;

    for (int vector = 0; vector < kGeluTableVectors; vector++) {
        if (vector * 64 >= kFirstMagnitudeOf16) {
            table[vector] = Vector<_Float16>::zero();
            continue;
        }

        const Vector<_Float16> negative_values = reinterpret<_Float16>(
            (lanes + Vector<int16_t>::splat(vector * 64)) | Vector<int16_t>::splat(static_cast<int16_t>(0x8000)));
        const hvx::VectorPair<float> values = to_float32(negative_values);
        const Vector<float> low = tanh_form ? gelu_tanh(values.low()) : gelu_erf(values.low());
        const Vector<float> high = tanh_form ? gelu_tanh(values.high()) : gelu_erf(values.high());
        table[vector] = to_float16(low, high);
    }
    return table;
}

// The table of `form` into VTCM at `destination`, from a copy built once per session in `kept`.
inline bool place_gelu_table(runtime::HeapArray<Vector<_Float16>> & kept, void * destination,
                             GeluForm form = GeluForm::kErf) {
    if (!kept) kept = build_gelu_table(form);
    if (!kept) return false;
    auto * table = static_cast<Vector<_Float16> *>(destination);
    for (int v = 0; v < kGeluTableVectors; v++) table[v] = kept[v];
    return true;
}

// T(|x|) of the 64 values x into `destination` (VTCM), asynchronously: GELU(x) = what it holds + max(x, 0).
[[gnu::always_inline]] inline void gather_gelu_table(const _Float16 * table, Vector<_Float16> x,
                                                     Vector<_Float16> * destination) {
    gather_halfwords(destination, reinterpret_cast<uint32_t>(table), static_cast<int32_t>(kGeluTableBytes - 1),
                     reinterpret<int16_t>(x) << 1);
}

// GELU of the 64 values x into `destination` (VTCM).
[[gnu::always_inline]] inline void gelu_from_table(const _Float16 * table, Vector<_Float16> x,
                                                   Vector<_Float16> * destination) {
    gather_gelu_table(table, x, destination);
    *destination = *destination + max(x, Vector<_Float16>::zero());
}

}  // namespace benzene::vector_math
