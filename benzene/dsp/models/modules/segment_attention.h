#pragma once

#include <cstdint>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::segment_attention {

struct KeyRange {
    int source;
    int first;
    int keys;
};

struct Segments {
    int count;
    const int * first;
    const int * rows;
    const int * range_first;
    const int * range_count;
    const KeyRange * ranges;
    const float * scales;
    const float * gates;
};

struct Cache {
    const uint8_t * keys;
    const uint8_t * values;
    int blocks;
};

runtime::Status attend(runtime::Session & session, vision_transformer::Workspace * w, int layout_rows,
                       const Segments & segments, const Cache & cache);

}
