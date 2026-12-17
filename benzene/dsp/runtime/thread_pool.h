#pragma once

#include <cstddef>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::runtime {

constexpr int kHvxThreads = 4;

using ThreadFunction = void (*)(void * job, int thread);
using DriverFunction = void (*)(void * job);
using ItemFunction = void (*)(void * context, int item, int thread);

Status run_parallel(Session & session, int thread_count, ThreadFunction worker, void * job);

Status run_parallel_with_driver(Session & session, int thread_count, ThreadFunction worker, DriverFunction driver,
                                void * job);

void wake_thread_pool(Session & session, int thread_count, bool with_driver);

class HmxHold {
  public:
    explicit HmxHold(Session & session);
    ~HmxHold();
    HmxHold(const HmxHold &) = delete;
    HmxHold & operator=(const HmxHold &) = delete;

  private:
    Session & session_;
};

Status parallel_for(Session & session, int thread_count, int item_count, ItemFunction function, void * context);

Status copy_memory(Session & session, void * destination, const void * source, size_t bytes);
Status copy_memory_parallel(Session & session, void * destination, const void * source, size_t bytes);

}
