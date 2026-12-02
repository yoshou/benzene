#pragma once

#include <atomic>
#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::vggt {

struct TransformerArguments {
    const int32_t * references = nullptr;
    int blocks = 0;
    const int32_t * tail = nullptr;
    const _Float16 * patches = nullptr;
    const float * positions = nullptr;
    const float * special_tokens = nullptr;
    int frames = 0;
    int tokens_per_frame = 0;
    int patch_rows = 0;
    int patch_columns = 0;
    _Float16 * kept_outputs = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run_transformer(runtime::Session & session, const TransformerArguments & arguments);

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
    int channels = 0;
    float * out = nullptr;
    int out_values = 0;
    int32_t * statistics = nullptr;
};

runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & arguments);

std::atomic<int> * call_guard(runtime::Session & session);

struct KeptOutputs {
    const _Float16 * outputs[protocol::vggt::kKeptOutputs];
    int frames;
    int tokens_per_frame;
    int patch_rows;
    int patch_columns;
};
KeptOutputs kept_outputs(runtime::Session & session);

}
