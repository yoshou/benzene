#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::schedule {

constexpr int kLanes = runtime::kHvxThreads;
constexpr int kLaneSlots = 3;

struct LaneRing : Scratch<runtime::DmaRing, 1> {};

template <size_t kSlotBytes, int kCount = kLaneSlots>
struct LaneSlots : Staging<uint8_t, kSlotBytes * kCount> {};

class Lane {
  public:
    Lane(runtime::DmaRing & ring, uint8_t * slots, size_t slot_bytes, runtime::DmaBypass bypass, int count = kLaneSlots)
        : ring_(&ring), slots_(slots), slot_bytes_(slot_bytes), count_(count) {
        ring.initialize_with_scalar_stores(bypass);
    }
    Lane(const Lane &) = delete;
    Lane & operator=(const Lane &) = delete;

    runtime::DmaRing & ring() { return *ring_; }
    uint8_t * slot(int group) const { return slots_ + static_cast<size_t>(group % count_) * slot_bytes_; }

  private:
    runtime::DmaRing * ring_;
    uint8_t * slots_;
    size_t slot_bytes_;
    int count_;
};

constexpr size_t lane_slots_bytes(size_t slot_bytes, int slots = kLaneSlots) {
    return static_cast<size_t>(kLanes) * slots * slot_bytes;
}

}
