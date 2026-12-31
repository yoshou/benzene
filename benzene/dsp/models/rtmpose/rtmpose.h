#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::rtmpose {

struct Arguments {
    const int32_t * references;
    const uint8_t * images;
    int batch;
    float * simcc_x;
    float * simcc_y;
};

runtime::Status run(runtime::Session & session, const Arguments & a);

}
