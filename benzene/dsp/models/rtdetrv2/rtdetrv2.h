#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::rtdetrv2 {

struct Arguments {
    const int32_t * references;
    const uint8_t * images;
    int batch;
    float * pred_logits;
    float * pred_boxes;
};

runtime::Status run(runtime::Session & session, const Arguments & a);

}
