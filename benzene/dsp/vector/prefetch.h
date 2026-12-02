#pragma once

#include <cstddef>
#include <cstdint>

#include <hexagon_protos.h>

namespace benzene::vector {

// Asynchronous: a new l2fetch on the same thread replaces the one still running.
inline void prefetch_to_l2(const void * address, uint32_t width, uint32_t stride, uint32_t rows) {
    const uint64_t control = Q6_P_combine_RR(stride, Q6_R_combine_RlRl(width, rows));
    Q6_l2fetch_AP(const_cast<void *>(address), control);
}

// `bytes` contiguous bytes into L2 (one l2fetch of 128-byte rows: its width and stride fields are 16 bits).
inline void prefetch_bytes(const void * address, size_t bytes) {
    const size_t rows = (bytes + 127) / 128;
    prefetch_to_l2(address, 128, 128, static_cast<uint32_t>(rows < 0xFFFF ? rows : 0xFFFF));
}

inline void prefetch_to_l1(const void * address) {
    Q6_dcfetch_A(const_cast<void *>(address));
}

}  // namespace benzene::vector
