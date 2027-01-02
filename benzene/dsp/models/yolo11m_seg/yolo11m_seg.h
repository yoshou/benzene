#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::yolo11m_seg {

struct Arguments {
    const int32_t * references;
    const uint8_t * images;
    int batch;
    float * reg_dists;
    uint16_t * cls_logits;
    uint16_t * mask_coeffs;
    uint8_t * protos_u8;
    float * proto_q;
};

runtime::Status run(runtime::Session & session, const Arguments & arguments);

}
