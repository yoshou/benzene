#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::camera_head {

constexpr int kMaximumTokens = 128;

struct Arguments {
    const int32_t * references = nullptr;
    const float * tokens = nullptr;
    int groups = 0;
    int group_tokens = 0;
    bool first_window_mask = false;
    float * pose = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run(runtime::Session & session, const Arguments & arguments);

}
