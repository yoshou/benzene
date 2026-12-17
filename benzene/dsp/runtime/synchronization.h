#pragma once

#include <atomic>

namespace benzene::runtime {

class ExclusiveUse {
  public:
    explicit ExclusiveUse(std::atomic<int> & in_use) : in_use_(in_use) {
        int idle = 0;
        taken_ = in_use_.compare_exchange_strong(idle, 1, std::memory_order_acquire, std::memory_order_relaxed);
    }
    ~ExclusiveUse() {
        if (taken_) in_use_.store(0, std::memory_order_release);
    }
    ExclusiveUse(const ExclusiveUse &) = delete;
    ExclusiveUse & operator=(const ExclusiveUse &) = delete;

    bool taken() const { return taken_; }

  private:
    std::atomic<int> & in_use_;
    bool taken_;
};

}
