#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene.h"

namespace benzene::rpc {

inline runtime::Session * session_from_handle(remote_handle64 handle) {
    return reinterpret_cast<runtime::Session *>(static_cast<uintptr_t>(handle));
}

}
