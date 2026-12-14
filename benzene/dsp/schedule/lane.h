#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"

namespace benzene::schedule {

constexpr int kLanes = runtime::kHvxThreads;
constexpr int kLaneSlots = 3;

struct LaneRing : Scratch<runtime::DmaRing, 1> {};

template <size_t kSlotBytesValue, int kSlotsValue>
struct LaneSlots : Staging<uint8_t, kSlotBytesValue * kSlotsValue> {
    static constexpr size_t kSlotBytes = kSlotBytesValue;
    static constexpr int kSlots = kSlotsValue;
};

class Lane {
  public:
    template <class S>
    Lane(runtime::DmaRing & ring, Local<S> slots, runtime::DmaBypass bypass)
        : Lane(ring, slots.data, S::kSlotBytes, S::kSlots, bypass) {}
    template <class S, class A>
    Lane(runtime::DmaRing & ring, Local<S> slots, const A & a, runtime::DmaBypass bypass)
        : Lane(ring, slots.data, S::slot_bytes(a), S::kSlots, bypass) {}
    Lane(const Lane &) = delete;
    Lane & operator=(const Lane &) = delete;

    runtime::DmaRing & ring() { return *ring_; }
    uint8_t * slot(int group) const { return slots_ + static_cast<size_t>(group % count_) * slot_bytes_; }

  private:
    Lane(runtime::DmaRing & ring, uint8_t * slots, size_t slot_bytes, int count, runtime::DmaBypass bypass)
        : ring_(&ring), slots_(slots), slot_bytes_(slot_bytes), count_(count) {
        ring.initialize_with_scalar_stores(bypass);
    }

    runtime::DmaRing * ring_;
    uint8_t * slots_;
    size_t slot_bytes_;
    int count_;
};

template <class S>
constexpr size_t lane_slots_bytes() {
    return static_cast<size_t>(kLanes) * S::kSlots * S::kSlotBytes;
}

}
