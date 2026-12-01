#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::camera_head {

// The camera head of VGGT's architecture (protocol::camera_head): token_norm, then kIterations refinements of the pose
// encodings, each an adaLN modulation of the tokens by the embedded previous encoding, the trunk blocks and the pose
// branch. Its tokens come in groups whose attention stays within the group: VGGT's one group of its frames' camera
// tokens, HorizonStream's per frame the window slots' pose tokens.

constexpr int kMaximumTokens = 128;

struct Arguments {
    const int32_t * references = nullptr;  // protocol::camera_head::kReferences
    const float * tokens = nullptr;        // [groups * group_tokens][kHidden]
    int groups = 0;
    int group_tokens = 0;
    // HorizonStream's first chunk: in group g, queries q <= g see the tokens 0 .. g, the later ones token 0 only
    bool first_window_mask = false;
    // [kIterations][groups * group_tokens][kPoseValues]: every iteration's activated encoding (FoV through ReLU)
    float * pose = nullptr;
    int32_t * statistics = nullptr;  // protocol::camera_head::stat
};

runtime::Status run(runtime::Session & session, const Arguments & arguments);

}  // namespace benzene::models::camera_head
