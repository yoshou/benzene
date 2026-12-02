#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {

struct StreamArguments {
    int patch_rows = 0;
    int patch_columns = 0;
};
runtime::Status begin_stream(runtime::Session & session, const StreamArguments & arguments);

struct FrameArguments {
    const int32_t * blocks = nullptr;
    const int32_t * tail = nullptr;
    const int32_t * kv_caches = nullptr;
    const _Float16 * patches = nullptr;
    const float * positions = nullptr;
    const float * special_tokens = nullptr;
    _Float16 * output = nullptr;
    int32_t * statistics = nullptr;
};
runtime::Status run_frame(runtime::Session & session, const FrameArguments & arguments);

struct PointHeadArguments {
    const int32_t * point = nullptr;
    const int32_t * confidence = nullptr;
    float * points = nullptr;
    int point_values = 0;
    float * confidence_out = nullptr;
    int confidence_values = 0;
    int32_t * statistics = nullptr;
};
runtime::Status run_point_head(runtime::Session & session, const PointHeadArguments & arguments);

struct CameraHeadArguments {
    const int32_t * decoder = nullptr;
    const int32_t * head = nullptr;
    float * pose = nullptr;
    int32_t * statistics = nullptr;
};
runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & arguments);

}
