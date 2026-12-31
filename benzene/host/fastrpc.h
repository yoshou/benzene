#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "benzene.h"

namespace benzene::host {

void install_signal_guard();
bool stop_requested();
bool stopped_by_signal();

bool open_session();
void close_session();

remote_handle64 session();

bool rpc_succeeded(int error, const char * call, ...) __attribute__((format(printf, 2, 3)));

void * allocate_rpc_memory(uint64_t bytes);
void free_rpc_memory(void * buffer);

void * load_file_into_rpc_memory(const char * path, size_t * bytes);

struct RpcDeleter {
    void operator()(void * buffer) const { free_rpc_memory(buffer); }
};

template <class T>
using RpcBuffer = std::unique_ptr<T[], RpcDeleter>;

template <class T>
RpcBuffer<T> allocate_rpc_buffer(size_t count) {
    return RpcBuffer<T>(static_cast<T *>(allocate_rpc_memory(static_cast<uint64_t>(count) * sizeof(T))));
}

template <class T>
RpcBuffer<T> load_file_into_rpc_buffer(const char * path, size_t * bytes) {
    return RpcBuffer<T>(static_cast<T *>(load_file_into_rpc_memory(path, bytes)));
}

bool fill_from_file(uint8_t * buffer, const char * path, uint64_t offset, uint64_t bytes, bool mapped);

bool keep_mapped(uint8_t * buffer, uint64_t bytes);

bool map_into_slot(uint8_t * buffer, uint64_t bytes, int slot);
bool unmap_slot(uint8_t * buffer, uint64_t bytes, int slot);
bool load_into_slot(const char * path, uint64_t offset, uint64_t bytes, int slot);

}
