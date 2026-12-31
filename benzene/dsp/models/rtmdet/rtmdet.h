#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::rtmdet {

struct Arguments {
    const int32_t * references;
    const uint8_t * images;
    int batch;
    float * cls_logits;  // [batch][8400]
    float * reg_dists;   // [batch][8400][4]
};

runtime::Status run(runtime::Session & session, const Arguments & a);

}  // namespace benzene::models::rtmdet
