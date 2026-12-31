#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::rtmdet {

struct Arguments {
    const int32_t * references;
    const uint8_t * images;
    int batch;
    float * cls_logits;
    float * reg_dists;
};

runtime::Status run(runtime::Session & session, const Arguments & a);

}
