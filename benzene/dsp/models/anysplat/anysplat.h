#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::anysplat {

struct GaussianHeadArguments {
    const int32_t * references = nullptr;
    const float * position_tables = nullptr;
    int position_values = 0;
    int frame = 0;
    const uint8_t * image = nullptr;
    int image_values = 0;
    _Float16 * out = nullptr;
    int out_values = 0;
    int32_t * statistics = nullptr;
};

runtime::Status run_gaussian_head(runtime::Session & session, const GaussianHeadArguments & arguments);

}
