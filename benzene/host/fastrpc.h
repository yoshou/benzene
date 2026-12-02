#pragma once

#include <cstdint>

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

void * load_file_into_rpc_memory(const char * path, size_t * bytes);

bool fill_from_file(uint8_t * buffer, const char * path, uint64_t offset, uint64_t bytes, bool mapped);

bool keep_mapped(uint8_t * buffer, uint64_t bytes);

bool map_into_slot(uint8_t * buffer, uint64_t bytes, int slot);
bool unmap_slot(uint8_t * buffer, uint64_t bytes, int slot);
bool load_into_slot(const char * path, uint64_t offset, uint64_t bytes, int slot);

}
