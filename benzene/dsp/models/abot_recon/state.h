#pragma once

#include "dsp/runtime/heap.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {

constexpr int kHidden = protocol::abot_recon::kHidden;
constexpr int kHeads = protocol::abot_recon::kHeads;
constexpr int kRegisterTokens = protocol::abot_recon::kRegisterTokens;
constexpr int kLayers = protocol::abot_recon::kLayers;
constexpr int kOutputWidth = protocol::abot_recon::kOutputWidth;
constexpr int kKvCacheFrames = protocol::abot_recon::kKvCacheFrames;
constexpr int kKvCacheLayers = protocol::abot_recon::kKvCacheLayers;
constexpr int kCameraWidth = protocol::abot_recon::kCameraWidth;
constexpr int kRefinerTaps = protocol::abot_recon::kRefinerTaps;
constexpr int kDescriptor = 512;

struct CameraState {
    int frames;
    runtime::HeapArray<float> previous_tokens;
    alignas(128) float previous_descriptor[kDescriptor];
    alignas(128) float previous_mean[kCameraWidth];
    alignas(128) float features[kRefinerTaps][kDescriptor];
};

struct State {
    bool begun;
    int patch_rows;
    int patch_columns;
    int patches;
    int tokens;
    int frame_tiles;
    int frames_seen;
    alignas(128) float time_rope[128];

    runtime::HeapArray<_Float16> output;
    bool output_ready;
    CameraState camera;
};

}
