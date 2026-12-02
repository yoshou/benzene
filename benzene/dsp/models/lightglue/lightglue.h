#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::lightglue {

struct Arguments {
    protocol::lightglue::Model model = protocol::lightglue::Model::kSuperPoint;
    const int32_t * references = nullptr;
    int first_slot = 0;
    int second_slot = 0;
    float threshold = 0.0f;
    float depth_confidence = 0.0f;
    float width_confidence = 0.0f;
    int32_t * matches = nullptr;
    float * match_scores = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run(runtime::Session & session, const Arguments & arguments);

}
