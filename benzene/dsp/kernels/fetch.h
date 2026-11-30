#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/thread_pool.h"

// Inputs streamed into VTCM by DMA for HVX kernels.
//   Lanes: per worker unit a DMA stream of its own. A unit claims a lane (`slots` slots of VTCM from the call's pool,
//   kSlots by default, and a ring, initialized by scalar stores), streams its input group by group into them, up to
//   slots - 1 groups
//   ahead of the one it computes, and releases the lane: several workers keep several DMA streams going (more reads
//   in flight than one stream gets).
//   Driver ring: a driver stage (no HVX: scalar code only) copying each unit's input into its entry of a buffer,
//   initialized at the first unit of a run as the pipeline's driver initializes its own.
namespace benzene::kernels::fetch {

constexpr int kLanes = runtime::kHvxThreads;  // units running at once
constexpr int kSlots = 3;

struct Lanes {
    std::atomic<int> busy[kLanes];
    runtime::DmaRing rings[kLanes];
};

// A claimed lane: its ring (ready, `bypass` for the transfers: read-only sources such as weights bypass L2 (kBoth),
// data HVX stores wrote must come through it (kDestination)) and its slots.
class Lane {
  public:
    Lane(Lanes & lanes, uint8_t * pool, size_t slot_bytes, runtime::DmaBypass bypass, int slots = kSlots)
        : lanes_(lanes), slot_bytes_(slot_bytes), slots_count_(slots) {
        for (index_ = 0;; index_ = (index_ + 1) % kLanes) {
            int idle = 0;
            if (lanes_.busy[index_].compare_exchange_strong(idle, 1)) break;
        }
        lanes_.rings[index_].initialize_with_scalar_stores(bypass);
        slots_ = pool + static_cast<size_t>(index_) * slots * slot_bytes;
    }
    ~Lane() { lanes_.busy[index_].store(0); }
    Lane(const Lane &) = delete;
    Lane & operator=(const Lane &) = delete;

    runtime::DmaRing & ring() { return lanes_.rings[index_]; }
    uint8_t * slot(int group) const { return slots_ + static_cast<size_t>(group % slots_count_) * slot_bytes_; }

  private:
    Lanes & lanes_;
    size_t slot_bytes_;
    int slots_count_;
    int index_;
    uint8_t * slots_;
};

// The VTCM a pool of lanes takes.
constexpr size_t pool_bytes(size_t slot_bytes, int slots = kSlots) {
    return static_cast<size_t>(kLanes) * slots * slot_bytes;
}

struct DriverRing {
    runtime::HeapObject<runtime::DmaRing> ring;
};

// The session's ring for driver fetch stages, nullptr when out of memory.
inline runtime::DmaRing * driver_ring(runtime::Session & session) {
    DriverRing * state = session.state<DriverRing>();
    if (state == nullptr) return nullptr;
    if (!state->ring) state->ring = runtime::allocate_object<runtime::DmaRing>(64);
    return state->ring.get();
}

// At a driver fetch stage's unit of a run (unit index `unit`): the ring ready for its transfers.
inline void begin(runtime::DmaRing & ring, int unit, runtime::DmaBypass bypass) {
    if (unit == 0) ring.initialize_with_scalar_stores(bypass);
}

}  // namespace benzene::kernels::fetch
