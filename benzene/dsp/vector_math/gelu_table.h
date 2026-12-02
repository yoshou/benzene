#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/vector.h"

namespace benzene::vector_math {

using hvx::Vector;

// The GELU table of the GEMM output stages: values[b] = T(x) = GELU(-x) for the fp16 magnitude x with bits b (0 from 16
// on), so that GELU(x) = T(|x|) + max(x, 0); a halfword gather (gather_halfwords on a VTCM copy) finds T(|x|) at byte
// offset bits(x) << 1 (the shift drops the sign).
constexpr int kGeluTableEntries = 32768;
constexpr int kGeluTableVectors = kGeluTableEntries / 64;
constexpr size_t kGeluTableBytes = static_cast<size_t>(kGeluTableEntries) * sizeof(_Float16);

enum class GeluForm : uint8_t { kErf, kTanh };

// The table of `form` into VTCM at `destination`, from its copy computed at compile time (gelu_table.cpp: GELU as
// vector_math/functions.h's gelu_erf / gelu_tanh compute it on HVX).
void place_gelu_table(void * destination, GeluForm form = GeluForm::kErf);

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
