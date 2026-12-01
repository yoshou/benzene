#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"

// Inputs streamed into VTCM by DMA for HVX primitives. Per worker unit a DMA stream of its own: a unit's lane is its
// thread's ring (a pipeline's scratch LaneRing) and slots (a pipeline's staging LaneSlots, `count` slots, kLaneSlots by
// default); the ring initialized for the unit by scalar stores, the unit streams its input group by group into the
// slots, up to count - 1 groups ahead of the one it computes: several workers keep several DMA streams going (more
// reads in flight than one stream gets).
namespace benzene::schedule {

constexpr int kLanes = runtime::kHvxThreads;  // units running at once
constexpr int kLaneSlots = 3;

// A worker's ring (DDR) and slots (VTCM) in a pipeline: Local<LaneRing>, Local<LaneSlots<...>>.
struct LaneRing : Scratch<runtime::DmaRing, 1> {};

template <size_t kSlotBytes, int kCount = kLaneSlots>
struct LaneSlots : Staging<uint8_t, kSlotBytes * kCount> {};

// A unit's lane: its ring (ready, `bypass` for the transfers: read-only sources such as weights bypass L2 (kBoth),
// data HVX stores wrote must come through it (kDestination)) and its slots.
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

// The VTCM of the workers' slots.
constexpr size_t lane_slots_bytes(size_t slot_bytes, int slots = kLaneSlots) {
    return static_cast<size_t>(kLanes) * slots * slot_bytes;
}

}  // namespace benzene::schedule
