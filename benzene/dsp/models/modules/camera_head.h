#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::camera_head {

constexpr int kMaximumTokens = 128;

struct Arguments {
    const int32_t * references = nullptr;
    const float * tokens = nullptr;
    const _Float16 * half_tokens = nullptr;
    size_t half_token_stride = 0;
    int groups = 0;
    int group_tokens = 0;
    bool first_window_mask = false;
    float * pose = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run(const schedule::GraphUse & use, const Arguments & arguments);

}
