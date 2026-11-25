#pragma once

#include <atomic>
#include <cstdint>

#include "dsp/kernels/gemm_w8a8/gemm_w8a8.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/models/shared/vision_transformer.h"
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
constexpr int kKdaProjections = 3 * kHidden;  // q | k | v
constexpr int kKdaConvolutionTaps = 4;

// A KDA block's buffers for a chunk of `tokens` tokens (kda.cpp), kept for the stream.
struct KdaBuffers {
    int tokens;
    runtime::HeapArray<_Float16> normalized;       // [C][1024] norm1's output
    runtime::HeapArray<float> projections;         // [kKdaConvolutionTaps - 1 + C][3072]: carried inputs, q | k | v
    runtime::HeapArray<float> low_rank;            // [C][kKdaLowRankColumns]: f_proj.0 | g_proj.0 | b_proj
    runtime::HeapArray<_Float16> low_rank_f16[2];  // [C][64] f_proj.0, g_proj.0 as the second GEMMs' input
    runtime::HeapArray<float> decay;               // [C][1024] f_proj's output, then the decay factors
    runtime::HeapArray<float> gate;                // [C][1024] g_proj's output
    runtime::HeapArray<float> q;
    runtime::HeapArray<float> k;
    runtime::HeapArray<float> v;
    runtime::HeapArray<float> beta;       // [C][kHeads]
    runtime::HeapArray<float> o;          // [C][1024]
    runtime::HeapArray<_Float16> output;  // [C][1024] o_proj's input
};

// The calls' guard and what they keep between them (Session::state).
struct State {
    std::atomic<int> in_use;

    // The stream (begin_stream).
    bool begun;
    int patch_rows;
    int patch_columns;
    int patch_tokens;  // the readout token and the patches
    int patch_tiles;   // the patch tokens' 32-row tiles
    int frames_seen;   // the stream's frames through the aggregator so far
    // A frame's window slots: the frames of the stream's first chunk (kWindow, or all of a shorter stream; its first
    // frames call sets them)
    int window;
    int frame_tokens;  // patch_tokens + window * kPoseTokens
    int frame_rows;    // patch_tiles * 32 + window * kPoseTokens: a frame's rows in the attention layout
    // The KV caches as mapped for the current frames call: per layer K tiles [kHeads][kKvCacheFrames * patch_tiles][2],
    // V^T tiles [kHeads][2][kKvCacheFrames * patch_tiles]
    uint8_t * cache_keys[kKvCacheLayers];
    uint8_t * cache_values[kKvCacheLayers];
    runtime::HeapArray<float> kda_states;  // [kKeptOutputs][kHeads][64][64]
    // [kKeptOutputs][kKdaConvolutionTaps - 1][kKdaProjections]: the short convolutions' inputs of the last tokens
    runtime::HeapArray<float> kda_inputs;
    KdaBuffers kda_buffers;
    // The 3D RoPE table of gemm_w8a8 Output::rope_axes 3: per axis (time, row, column) and position 128 values
    runtime::HeapArray<float> rope_table;
    int rope_table_positions;

    // The last frames call: the heads' inputs.
    int frames;
    bool first_chunk;
    runtime::HeapArray<_Float16> kept[kKeptOutputs];  // [frames][patch_tokens][kKeptWidth]
    runtime::HeapArray<float> pose;                   // [frames][window][kKeptWidth]
    alignas(128) float readout_sum[kKeptWidth];       // the chunk's frames' readout tokens (frame | global block 23)
    int readout_frames;

    // The DINOv2 blocks' workspace (one frame).
    vision_transformer::Workspace dinov2;
};

// A block's MLP (W8A8, SmoothQuant folded as in vision_transformer::block_part).
struct MlpWeights {
    const float * norm_gamma;  // norm2 times the inverse smoothing of fc1
    const float * norm_beta;
    kernels::gemm_w8a8::Weights fc1;
    const float * fc1_bias;
    kernels::gemm_w8a8::Weights fc2;  // scales and bias times ls2
    const float * fc2_bias;
    const float * fc2_inverse_scale;
};

// x + MLP(norm2(x)) on the w->tokens rows of w->x: norm2 into the input tiles, then fc1 / fc2 in chunks of tokens
// through w->handover. Stage times into statistics (block_stat) unless nullptr.
runtime::Status run_mlp(runtime::Session & session, vision_transformer::Workspace * w, const MlpWeights & mlp,
                        int32_t * statistics);

// The KDA block of kept layer `kept` on the residual stream w->x (tokens in stream order), its MLP included; the
// KDA state and the convolution inputs of the state advanced over the tokens.
runtime::Status run_kda_block(runtime::Session & session, State & state, vision_transformer::Workspace * w,
                              const LayerWeights & layer, int kept, int32_t * statistics);

}  // namespace benzene::models::horizonstream
