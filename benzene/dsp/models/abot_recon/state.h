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

// The adjacent pose head's state: what it keeps of the frames before.
struct CameraState {
    int frames;                                      // the frames through the head
    runtime::HeapArray<float> previous_tokens;       // [patches][kCameraWidth]: the frame before's patch tokens
    alignas(128) float previous_descriptor[512];     // its descriptor
    alignas(128) float previous_mean[kCameraWidth];  // its patch tokens' mean
    alignas(128) float features[kRefinerTaps][512];  // the rotation refiner's last features, slot f % kRefinerTaps
};

// The calls' guard and what they keep between them (Session::state).
struct State {
    std::atomic<int> in_use;

    // The stream (begin_stream).
    bool begun;
    int patch_rows;
    int patch_columns;
    int patches;
    int tokens;       // kRegisterTokens + patches
    int frame_tiles;  // the tokens' 32-row tiles
    int frames_seen;  // the stream's frames through the decoder so far
    // The KV caches as mapped for the current frame call: per global block K tiles [kHeads][kKvCacheFrames *
    // frame_tiles][2], V^T tiles [kHeads][2][kKvCacheFrames * frame_tiles]
    uint8_t * cache_keys[kKvCacheLayers];
    uint8_t * cache_values[kKvCacheLayers];
    // The global blocks' 3D RoPE (vision_transformer::Rope axes 3): the time axis's entry (128 values) at the current
    // frame's stream index; the row and column axes' tables are computed at compile time (decoder.cpp)
    alignas(128) float time_rope[128];
    runtime::HeapArray<int16_t> rope_positions;  // [frame_tiles * 32][3]
    runtime::HeapArray<float> gates;             // [kHeads][frame_tiles * 32][64]: a block's attention output gates

    // The last frame call's decoder output (the heads' input) [tokens][kOutputWidth]
    runtime::HeapArray<_Float16> output;
    bool output_ready;
    // The head decoders' output projections: fp16 rows [tokens][kHidden], then the projection's output rows
    runtime::HeapArray<_Float16> head_rows;
    runtime::HeapArray<_Float16> head_output;
    runtime::HeapArray<float> prediction;  // [patches][the point head's padded columns]
    CameraState camera;
    runtime::HeapArray<float> camera_tokens;  // [tokens][kCameraWidth]: the camera decoder's output, fp32

    // One frame's blocks: DINOv2's, the decoder's and the head decoders' (x, tiles, layouts, 2D RoPE)
    vision_transformer::Workspace blocks;
};

// A block on state.blocks.x (one frame): attention over the frame's tokens (2D RoPE), or a global block's over the KV
// caches' frames and the frame (3D RoPE; the frame's K / V then into cache cache_layer), the attention output times the
// elementwise gate when gated, QK norm when qk_norm; then the MLP. LayerNorm epsilon 1e-6. Stage times into statistics
// (block_stat).
struct BlockForm {
    bool global = false;
    bool gated = false;
    bool qk_norm = false;
    int cache_layer = -1;
};
runtime::Status run_block(runtime::Session & session, State & state, const LayerWeights & layer, const BlockForm & form,
                          int32_t * statistics);

}  // namespace benzene::models::abot_recon
