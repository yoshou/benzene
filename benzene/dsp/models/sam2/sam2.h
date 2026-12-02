#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {

struct ImageEncoderArguments {
    const int32_t * references = nullptr;
    const uint8_t * image = nullptr;
    float * embedding = nullptr;
    _Float16 * feat_s0 = nullptr;
    _Float16 * feat_s1 = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run_image_encoder(runtime::Session & session, const ImageEncoderArguments & arguments);

runtime::Status allocate_memory_bank(runtime::Session & session, int slots);

struct MemoryAttentionArguments {
    const int32_t * references = nullptr;
    const int32_t * memory_slots = nullptr;
    const int32_t * memory_times = nullptr;
    int memories = 0;
    const float * pointers = nullptr;
    const int32_t * pointer_distances = nullptr;
    int pointer_count = 0;
    int distance_scale = 1;
    float * conditioned = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run_memory_attention(runtime::Session & session, const MemoryAttentionArguments & arguments);

struct MaskDecoderArguments {
    const int32_t * references = nullptr;
    protocol::sam2::DecoderPrompt prompt = protocol::sam2::DecoderPrompt::kPoints;
    const float * points = nullptr;
    const int32_t * labels = nullptr;
    int point_count = 0;
    bool multimask = false;
    const uint8_t * mask = nullptr;
    float * low_res = nullptr;
    float * ious = nullptr;
    int32_t * chosen = nullptr;
    float * object_score = nullptr;
    float * obj_ptr = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run_mask_decoder(runtime::Session & session, const MaskDecoderArguments & arguments);

struct MemoryEncoderArguments {
    const int32_t * references = nullptr;
    int slot = 0;
    _Float16 * features = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run_memory_encoder(runtime::Session & session, const MemoryEncoderArguments & arguments);

}
