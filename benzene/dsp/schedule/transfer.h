#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/dma_ring.h"

namespace benzene::schedule {

struct Transfer {
    size_t offset;
    const void * source;
    uint32_t row_bytes;
    uint32_t rows;
    uint32_t destination_stride;
    uint32_t source_stride;
};

inline void push_transfer(runtime::DmaRing & ring, uint8_t * base, const Transfer & t) {
    if (ring.depth() >= runtime::DmaRing::kCapacity - 1) ring.pop();
    ring.push(base + t.offset, t.source, t.row_bytes, t.rows, t.destination_stride, t.source_stride);
}

struct Progressive {
    runtime::DmaRing * ring;
    uint8_t * region;
    const void * arguments;
    Transfer (*transfer)(const void * arguments, int index);
    runtime::DmaBypass bypass;
    int transfers;
    int pushed;
    int arrived;
    uint32_t first;

    void top_up() {
        if (pushed < transfers) ring->set_bypass(bypass);
#pragma clang loop vectorize(disable) unroll(disable)
        while (pushed < transfers && ring->depth() < runtime::DmaRing::kCapacity - 1) {
            push_transfer(*ring, region, transfer(arguments, pushed));
            pushed++;
        }
    }

    void wait(int index) {
        if (index < arrived) return;
#pragma clang loop vectorize(disable) unroll(disable)
        while (index >= pushed) {
            ring->pop();
            top_up();
        }
        ring->wait_through(first + static_cast<uint32_t>(index));
        arrived = index + 1;
        top_up();
    }

    bool pending() const { return pushed < transfers; }
};

}
