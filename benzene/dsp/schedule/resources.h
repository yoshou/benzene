#pragma once

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/transfer.h"

namespace benzene::schedule {

constexpr int kMaximumStages = 8;

struct alignas(128) Counter {
    int value;
};

struct Progress {
    Counter counters[kMaximumStages];
};

struct Resources {
    std::atomic<int> in_use{0};
    runtime::HeapObject<Progress> progress;
    runtime::HeapObject<runtime::DmaRing> driver_ring;
    runtime::GrowingArray<int> finished;
    runtime::GrowingArray<uint8_t> scratch;
};

constexpr int finished_stride(int units) {
    return (units + 31) / 32 * 32;
}

constexpr size_t kFinishedReserved = 1024;

[[gnu::noinline]] inline bool allocate_resources(Resources & resources) {
    static_assert(std::is_trivially_destructible_v<Progress>, "freed without a destructor call");
    if (!resources.progress) {
        resources.progress = runtime::allocate_object<Progress>(128);
        if (resources.progress) new (resources.progress.get()) Progress();
        if (resources.finished.reserve(kFinishedReserved) == nullptr) resources.progress.reset();
    }
    if (!resources.driver_ring) {
        resources.driver_ring = runtime::allocate_object<runtime::DmaRing>(64);
        if (resources.driver_ring) resources.driver_ring->initialize(runtime::DmaBypass::kBoth);
    }
    return resources.progress && resources.driver_ring;
}

inline Resources * session_resources(runtime::Session & session) {
    Resources * resources = session.state<Resources>();
    if (resources == nullptr) return nullptr;
    if (!resources->progress || !resources->driver_ring) [[unlikely]] {
        if (!allocate_resources(*resources)) return nullptr;
    }
    return resources;
}

template <class F>
concept Frame = F::kIsFrame && requires(F & frame) {
    typename F::RegionList;
    typename F::StreamList;
    { frame.status() } -> std::same_as<runtime::Status>;
    { frame.session() } -> std::same_as<runtime::Session &>;
    { frame.streams() } -> std::same_as<StreamState * const *>;
};
}
