#pragma once

#include <cstddef>
#include <cstdlib>
#include <memory>

namespace benzene::runtime {

struct FreeDeleter {
    void operator()(void * memory) const { free(memory); }
};

template <class T>
using HeapArray = std::unique_ptr<T[], FreeDeleter>;

template <class T>
using HeapObject = std::unique_ptr<T, FreeDeleter>;

template <class T>
HeapArray<T> allocate_array(size_t count, size_t alignment = 128) {
    return HeapArray<T>(static_cast<T *>(memalign(alignment, count * sizeof(T))));
}

template <class T>
bool allocate(HeapArray<T> & buffer, size_t count, size_t alignment = 128) {
    buffer = allocate_array<T>(count, alignment);
    return static_cast<bool>(buffer);
}

template <class T>
bool allocate_bytes(HeapArray<T> & buffer, size_t bytes, size_t alignment = 128) {
    return allocate(buffer, (bytes + sizeof(T) - 1) / sizeof(T), alignment);
}

template <class T>
HeapObject<T> allocate_object(size_t alignment = alignof(T), size_t bytes = sizeof(T)) {
    return HeapObject<T>(static_cast<T *>(memalign(alignment, bytes)));
}

template <class T>
class GrowingArray {
  public:
    T * reserve(size_t count, size_t alignment = 128) {
        if (capacity_ < count) {
            data_.reset();
            data_ = allocate_array<T>(count, alignment);
            capacity_ = data_ ? count : 0;
        }
        return data_.get();
    }
    T * get() const { return data_.get(); }
    size_t capacity() const { return capacity_; }
    void reset() {
        data_.reset();
        capacity_ = 0;
    }

  private:
    HeapArray<T> data_;
    size_t capacity_ = 0;
};

}
