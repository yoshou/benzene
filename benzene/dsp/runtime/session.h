#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::runtime {

constexpr int kModelSlots = protocol::kModelSlots;

class Session {
  public:
    struct Closer {
        void operator()(Session * session) const;
    };
    using Owner = std::unique_ptr<Session, Closer>;

    static Result<Owner> open();

    const void * identity() const { return shared_; }
    uint8_t * vtcm() const { return vtcm_; }
    uint32_t vtcm_bytes() const { return vtcm_bytes_; }

    void lock_hmx() const {
        if (shared_->hmx_held.load(std::memory_order_relaxed) == 0) lock_hmx_slow();
    }
    void unlock_hmx() const {
        if (shared_->hmx_held.load(std::memory_order_relaxed) == 0) unlock_hmx_slow();
    }
    void begin_hmx_hold() const { shared_->hmx_hold.fetch_add(1, std::memory_order_acq_rel); }
    bool end_hmx_hold() const {
        return shared_->hmx_hold.fetch_sub(1, std::memory_order_acq_rel) == 1 &&
               shared_->hmx_held.load(std::memory_order_acquire) != 0;
    }
    void release_held_hmx() const;

    Status map_model(int slot, int file_descriptor, uint32_t bytes);
    Status unmap_model(int slot);
    bool model_mapped(int slot) const {
        return slot >= 0 && slot < kModelSlots && shared_->model_base[slot] != nullptr;
    }
    uint8_t * model_base(int slot) const { return shared_->model_base[slot]; }
    uint32_t model_bytes(int slot) const { return shared_->model_bytes[slot]; }

    Session with_vtcm_bytes(uint32_t bytes) const {
        Session limited(*this);
        limited.vtcm_bytes_ = bytes < vtcm_bytes_ ? bytes : vtcm_bytes_;
        return limited;
    }

    template <class T>
    T * state() const {
        return static_cast<T *>(state(&kStateKey<T>, sizeof(T), alignof(T), make_state<T>, destroy_state<T>));
    }

  private:
    struct States;
    struct Shared {
        uint32_t compute_resource = 0;
        std::atomic<int> hmx_hold{0};
        std::atomic<int> hmx_held{0};
        uint8_t * model_base[kModelSlots] = {};
        uint32_t model_bytes[kModelSlots] = {};
        States * states = nullptr;
    };

    void lock_hmx_slow() const;
    void unlock_hmx_slow() const;

    template <class T>
    static constexpr char kStateKey = 0;
    template <class T>
    static void make_state(void * memory) {
        new (memory) T();
    }
    template <class T>
    static void destroy_state(void * object) {
        static_cast<T *>(object)->~T();
    }
    void * state(const void * key, size_t bytes, size_t alignment, void (*make)(void *), void (*destroy)(void *)) const;

    Session() = default;
    Session(const Session & other) = default;

    Shared * shared_ = nullptr;
    uint8_t * vtcm_ = nullptr;
    uint32_t vtcm_bytes_ = 0;
};

}
