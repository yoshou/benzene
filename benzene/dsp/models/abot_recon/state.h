#pragma once

#include <atomic>
#include <cstdint>

#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {

constexpr int kHidden = protocol::abot_recon::kHidden;
constexpr int kHeads = protocol::abot_recon::kHeads;
constexpr int kHeadDimensions = kHidden / kHeads;
constexpr int kRegisterTokens = protocol::abot_recon::kRegisterTokens;
constexpr int kLayers = protocol::abot_recon::kLayers;
constexpr int kOutputWidth = protocol::abot_recon::kOutputWidth;
constexpr int kKvCacheFrames = protocol::abot_recon::kKvCacheFrames;
constexpr int kKvCacheLayers = protocol::abot_recon::kKvCacheLayers;
constexpr int kCameraWidth = protocol::abot_recon::kCameraWidth;
constexpr int kRefinerTaps = protocol::abot_recon::kRefinerTaps;
constexpr int kRopeAxes = 3;

struct CameraState {
    int frames;
    runtime::HeapArray<float> previous_tokens;
    alignas(128) float previous_descriptor[512];
    alignas(128) float previous_mean[kCameraWidth];
    alignas(128) float features[kRefinerTaps][512];
};

struct State {
    std::atomic<int> in_use;

    bool begun;
    int patch_rows;
    int patch_columns;
    int patches;
    int tokens;
    int frame_tiles;
    int frames_seen;
    uint8_t * cache_keys[kKvCacheLayers];
    uint8_t * cache_values[kKvCacheLayers];
    alignas(128) float time_rope[128];
    runtime::HeapArray<int16_t> rope_positions;
    runtime::HeapArray<float> gates;

    runtime::HeapArray<_Float16> output;
    bool output_ready;
    runtime::HeapArray<_Float16> head_rows;
    runtime::HeapArray<_Float16> head_output;
    runtime::HeapArray<float> prediction;
    CameraState camera;
    runtime::HeapArray<float> camera_tokens;

    vision_transformer::Workspace blocks;
};

struct BlockForm {
    bool global = false;
    bool gated = false;
    bool qk_norm = false;
    int cache_layer = -1;
};
runtime::Status run_block(runtime::Session & session, State & state, const LayerWeights & layer, const BlockForm & form,
                          int32_t * statistics);

}
