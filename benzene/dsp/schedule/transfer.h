#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/storage.h"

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

[[gnu::noinline]] inline void drain_driver_main(void * ring) {
    static_cast<runtime::DmaRing *>(ring)->drain();
}

inline void no_work(void *, int) {}

inline void drain_on_driver(runtime::Session & session, runtime::DmaRing & ring) {
    if (ring.depth() == 0) return;
    static_cast<void>(runtime::run_parallel_with_driver(session, 1, no_work, drain_driver_main, &ring));
}

struct StreamState {
    const void * source;
    int segments;
    int pushed;
    int released;
    int slots;
    size_t slot_bytes;
    uint8_t * base;
    uint32_t ends[kMaximumSlots];
};

inline int slot_of(const StreamState & s, int segment) {
    return s.slots == 2 ? (segment & 1) : s.slots == 1 ? 0 : segment % s.slots;
}

}
