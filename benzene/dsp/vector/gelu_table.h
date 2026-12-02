#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/vector/vector.h"

namespace benzene::vector {

constexpr int kGeluTableEntries = 32768;
constexpr int kGeluTableVectors = kGeluTableEntries / 64;
constexpr size_t kGeluTableBytes = static_cast<size_t>(kGeluTableEntries) * sizeof(_Float16);

enum class GeluForm : uint8_t { kErf, kTanh };

void place_gelu_table(void * destination, GeluForm form = GeluForm::kErf);

[[gnu::always_inline]] inline void gather_gelu_table(const _Float16 * table, Vector<_Float16> x,
                                                     Vector<_Float16> * destination) {
    gather_halfwords(destination, reinterpret_cast<uint32_t>(table), static_cast<int32_t>(kGeluTableBytes - 1),
                     reinterpret<int16_t>(x) << 1);
}

[[gnu::always_inline]] inline void gelu_from_table(const _Float16 * table, Vector<_Float16> x,
                                                   Vector<_Float16> * destination) {
    gather_gelu_table(table, x, destination);
    *destination = *destination + max(x, Vector<_Float16>::zero());
}

}
