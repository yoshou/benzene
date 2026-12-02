#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::loma {

struct Arguments {
    const int32_t * references = nullptr;
    const uint8_t * detector_image = nullptr;
    int detector_height = 0;
    int detector_width = 0;
    int detector_zero_point = 0;
    const uint8_t * descriptor_image = nullptr;
    int descriptor_height = 0;
    int descriptor_width = 0;
    const _Float16 * patches = nullptr;
    const float * positions = nullptr;
    int count = 0;
    int slot = 0;
    float * keypoints = nullptr;
    float * scores = nullptr;
    float * descriptors = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run(runtime::Session & session, const Arguments & arguments);

}
