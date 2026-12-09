#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#define __QAIC_HEADER_EXPORT __attribute__((visibility("default")))
#include "benzene.h"

namespace benzene::rpc {

inline runtime::Session * session_from_handle(remote_handle64 handle) {
    return reinterpret_cast<runtime::Session *>(static_cast<uintptr_t>(handle));
}

inline bool same_length(int length, uint64_t expected) {
    return length >= 0 && static_cast<uint64_t>(length) == expected;
}

}
