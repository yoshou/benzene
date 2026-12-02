#pragma once

#include <atomic>
#include <cstdint>

#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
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

struct KdaBuffers {
    int tokens;
    runtime::HeapArray<_Float16> normalized;
    runtime::HeapArray<float> projections;
    runtime::HeapArray<float> low_rank;
    runtime::HeapArray<_Float16> low_rank_f16[2];
    runtime::HeapArray<float> decay;
    runtime::HeapArray<float> gate;
    runtime::HeapArray<float> q;
    runtime::HeapArray<float> k;
    runtime::HeapArray<float> v;
    runtime::HeapArray<float> beta;
    runtime::HeapArray<float> o;
    runtime::HeapArray<_Float16> output;
};

struct State {
    std::atomic<int> in_use;

    bool begun;
    int patch_rows;
    int patch_columns;
    int patch_tokens;
    int patch_tiles;
    int frames_seen;
    int window;
    int frame_tokens;
    int frame_rows;
    uint8_t * cache_keys[kKvCacheLayers];
    uint8_t * cache_values[kKvCacheLayers];
    runtime::HeapArray<float> kda_states;
    runtime::HeapArray<float> kda_inputs;
    KdaBuffers kda_buffers;

    int frames;
    bool first_chunk;
    runtime::HeapArray<_Float16> kept[kKeptOutputs];
    runtime::HeapArray<float> pose;
    alignas(128) float readout_sum[kKeptWidth];
    int readout_frames;

    vision_transformer::Workspace dinov2;
};

runtime::Status run_kda_block(runtime::Session & session, State & state, vision_transformer::Workspace * w,
                              const LayerWeights & layer, int kept, int32_t * statistics);

}
