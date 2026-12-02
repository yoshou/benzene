#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::superpoint {

struct Arguments {
    const int32_t * references = nullptr;
    const uint8_t * image = nullptr;
    int height = 0;
    int width = 0;
    int max_keypoints = 0;
    float threshold = 0.0f;
    int slot = 0;
    float * keypoints = nullptr;
    float * scores = nullptr;
    _Float16 * descriptors = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run(runtime::Session & session, const Arguments & arguments);

}
