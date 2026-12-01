#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/vector.h"
#include "dsp/runtime/heap.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/gelu_table.h"

// GELU (erf or tanh form) of fp16 values: GELU(x) = T(|x|) + max(x, 0), T the 64 KB table of GELU(-m) for every fp16
// magnitude m (vector_math::build_gelu_table), gathered by halfword from a copy in VTCM into VTCM.
namespace benzene::kernels::gelu {

using hvx::Vector;

constexpr size_t kTableBytes = static_cast<size_t>(vector_math::kGeluTableEntries) * sizeof(_Float16);

// The table in VTCM as a frame's region (schedule::Frame), filled by place_table.
struct Table : schedule::Region<_Float16, vector_math::kGeluTableEntries> {};

// The table of `form` into VTCM at `destination`, from a copy built once per session in `kept`.
inline bool place_table(runtime::HeapArray<Vector<_Float16>> & kept, void * destination,
                        vector_math::GeluForm form = vector_math::GeluForm::kErf) {
    if (!kept) kept = vector_math::build_gelu_table(form);
    if (!kept) return false;
    auto * table = static_cast<Vector<_Float16> *>(destination);
    for (int v = 0; v < vector_math::kGeluTableVectors; v++) table[v] = kept[v];
    return true;
}

// T(|x|) of the 64 values x into `destination` (VTCM), asynchronously: GELU(x) = what it holds + max(x, 0).
[[gnu::always_inline]] inline void gather(const _Float16 * table, Vector<_Float16> x, Vector<_Float16> * destination) {
    gather_halfwords(destination, reinterpret_cast<uint32_t>(table), static_cast<int32_t>(kTableBytes - 1),
                     reinterpret<int16_t>(x) << 1);
}

// GELU of the 64 values x into `destination` (VTCM).
[[gnu::always_inline]] inline void apply(const _Float16 * table, Vector<_Float16> x, Vector<_Float16> * destination) {
    gather(table, x, destination);
    *destination = *destination + max(x, Vector<_Float16>::zero());
}

}  // namespace benzene::kernels::gelu
