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

class StreamState {
  public:
    StreamState() = default;
    StreamState(int slots, size_t slot_bytes)
        : source_(nullptr),
          segments_(0),
          pushed_(0),
          released_(0),
          slots_(slots),
          slot_bytes_(slot_bytes),
          base_(nullptr),
          ends_{} {}

    int slots() const { return slots_; }
    size_t bytes() const { return static_cast<size_t>(slots_) * slot_bytes_; }
    bool fed() const { return pushed_ > 0; }

    void place(uint8_t * base) { base_ = base; }

    void start(const void * source, int segments) {
        source_ = source;
        segments_ = segments;
        pushed_ = 0;
        released_ = 0;
    }

    template <class SegmentOf>
    [[gnu::always_inline]] bool serves(int units, SegmentOf segment_of) const {
        if (source_ == nullptr || slots_ <= 0 || slot_bytes_ == 0) return false;
        int previous = released_;
        for (int unit = 0; unit < units; unit++) {
            const int segment = segment_of(unit);
            if (segment < previous || segment >= segments_) return false;
            previous = segment;
        }
        return true;
    }

    template <class W>
    [[gnu::always_inline]] void refill(runtime::DmaRing & ring, int ahead) {
        if (source_ == nullptr) return;
        const auto & source = *static_cast<const typename W::Source *>(source_);
        ring.set_bypass(W::kBypass);
#pragma clang loop vectorize(disable) unroll(disable)
        while (pushed_ < segments_ && pushed_ - released_ < ahead) {
            const int slot = slot_of(pushed_);
            uint8_t * base = base_ + static_cast<size_t>(slot) * slot_bytes_;
            const int transfers = W::transfers(source, pushed_);
#pragma clang loop vectorize(disable) unroll(disable)
            for (int t = 0; t < transfers; t++) push_transfer(ring, base, W::transfer(source, pushed_, t));
            ends_[slot] = ring.pushed() - 1;
            pushed_++;
        }
    }

    bool release(int segment) {
        if (segment <= released_) return false;
        released_ = segment;
        return true;
    }

    [[gnu::always_inline]] bool arrived(runtime::DmaRing & ring, int segment, const uint8_t *& data) const {
        const int slot = slot_of(segment);
        if (segment >= pushed_ || !ring.try_wait_through(ends_[slot])) return false;
        data = base_ + static_cast<size_t>(slot) * slot_bytes_;
        return true;
    }

  private:
    int slot_of(int segment) const { return slots_ == 2 ? (segment & 1) : slots_ == 1 ? 0 : segment % slots_; }

    const void * source_;
    int segments_;
    int pushed_;
    int released_;
    int slots_;
    size_t slot_bytes_;
    uint8_t * base_;
    uint32_t ends_[kMaximumSlots];
};
}
