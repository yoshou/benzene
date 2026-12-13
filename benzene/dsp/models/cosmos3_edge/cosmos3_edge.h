#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::cosmos3_edge {

constexpr int kMaximumLayers = 64;

struct PrefillArguments {
    const int32_t * references = nullptr;
    int layers = 0;
    const float * x = nullptr;
    const float * rope = nullptr;
    int tokens = 0;
    bool all_rows = false;
    float * y = nullptr;
};

runtime::Status run_prefill(runtime::Session & session, const PrefillArguments & arguments);

struct DecodeStepArguments {
    const int32_t * references = nullptr;
    int layers = 0;
    const int32_t * head = nullptr;
    const int32_t * references_4bit = nullptr;
    int layers_4bit = 0;
    protocol::cosmos3_edge::Decode4BitFormat format_4bit = protocol::cosmos3_edge::Decode4BitFormat::kGroup32;
    const float * x = nullptr;
    const float * rope = nullptr;
    float * logits = nullptr;
};

runtime::Status run_decode_step(runtime::Session & session, const DecodeStepArguments & arguments);

struct VisionEncoderArguments {
    const int32_t * references = nullptr;
    int layers = 0;
    const int32_t * tail = nullptr;
    const float * x = nullptr;
    const int32_t * image_offsets = nullptr;
    int images = 0;
    float * y = nullptr;
};

runtime::Status run_vision_encoder(runtime::Session & session, const VisionEncoderArguments & arguments);

runtime::Status initialize_kv_cache(runtime::Session & session, int layers, int capacity);

runtime::Status prepare_workspaces(runtime::Session & session, int prefill_tokens);

}
