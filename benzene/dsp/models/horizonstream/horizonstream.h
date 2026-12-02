#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {

struct StreamArguments {
    int patch_rows = 0;
    int patch_columns = 0;
};
runtime::Status begin_stream(runtime::Session & session, const StreamArguments & arguments);

struct FramesArguments {
    const int32_t * blocks = nullptr;
    const int32_t * kda = nullptr;
    const int32_t * tail = nullptr;
    const int32_t * kv_caches = nullptr;
    const _Float16 * patches = nullptr;
    const float * positions = nullptr;
    const float * special_tokens = nullptr;
    int frames = 0;
    bool first_chunk = false;
    int chunk_frame = 0;
    int rope_start = 0;
    _Float16 * kept_outputs = nullptr;
    int32_t * statistics = nullptr;
};
runtime::Status run_frames(runtime::Session & session, const FramesArguments & arguments);

struct CameraHeadArguments {
    const int32_t * references = nullptr;
    float * pose = nullptr;
    int pose_values = 0;
    int32_t * statistics = nullptr;
};
runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & arguments);

struct DptHeadArguments {
    const int32_t * references = nullptr;
    const float * position_tables = nullptr;
    int position_values = 0;
    float * out = nullptr;
    int out_values = 0;
    int32_t * statistics = nullptr;
};
runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & arguments);

runtime::Status metric_scale(runtime::Session & session, const int32_t * references, float * scale,
                             int32_t * statistics);

}
