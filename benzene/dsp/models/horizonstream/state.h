#pragma once

#include "dsp/runtime/heap.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {

constexpr int kHidden = protocol::horizonstream::kHidden;
constexpr int kHeads = protocol::horizonstream::kHeads;
constexpr int kHeadDimensions = kHidden / kHeads;
constexpr int kMlpHidden = 4096;
constexpr int kWindow = protocol::horizonstream::kWindow;
constexpr int kPoseTokens = protocol::horizonstream::kPoseTokens;
constexpr int kLayers = protocol::horizonstream::kLayers;
constexpr int kKeptOutputs = protocol::horizonstream::kKeptOutputs;
constexpr int kKeptWidth = protocol::horizonstream::kKeptOutputWidth;
constexpr int kMaximumFrames = protocol::horizonstream::kMaximumFrames;
constexpr int kKvCacheFrames = protocol::horizonstream::kKvCacheFrames;
constexpr int kKvCacheLayers = protocol::horizonstream::kKvCacheLayers;
constexpr int kKeptLayers[kKeptOutputs] = {4, 11, 17, 23};
constexpr int kKdaProjections = 3 * kHidden;
constexpr int kKdaConvolutionTaps = 4;

struct State {
    bool begun;
    int patch_rows;
    int patch_columns;
    int patch_tokens;
    int patch_tiles;
    int frames_seen;
    int window;
    int frame_tokens;
    int frame_rows;
    runtime::HeapArray<float> kda_states;
    runtime::HeapArray<float> kda_inputs;

    int frames;
    bool first_chunk;
    runtime::GrowingArray<_Float16> kept[kKeptOutputs];
    runtime::GrowingArray<float> pose;
    alignas(128) float readout_sum[kKeptWidth];
    int readout_frames;
};

}
