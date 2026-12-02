#pragma once

#include <array>
#include <cstdint>

#include "dsp/models/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector/gelu_table.h"
#include "benzene/protocol.h"

namespace benzene::models::vision_transformer {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDimensions = 64;
constexpr int kMlpHidden = 4096;
constexpr int kNarrowWidth = 768;
constexpr int kMaximumFrames = 64;
constexpr int kMlpChunkTokens = 16384;

struct GemmWeights {
    const uint8_t * stream;
    const float * column_scales;
};

struct Workspace {
    int width;
    int frames;
    int tokens_per_frame;
    int special_tokens;
    int patch_rows;
    int patch_columns;
    int tokens;
    int padded_frame_tokens;
    int frame_layout_rows;
    int global_layout_rows;
    int token_capacity;
    int row_capacity;
    runtime::HeapArray<float> x;
    runtime::HeapArray<uint8_t> input_tiles;
    runtime::HeapArray<float> input_row_scales;
    runtime::HeapArray<_Float16> query_tiles;
    runtime::HeapArray<_Float16> key_tiles;
    runtime::HeapArray<_Float16> value_tiles;
    runtime::HeapArray<float> attention_state;
    runtime::HeapArray<_Float16> attention_output;
    runtime::HeapArray<float> row_scales;
    runtime::HeapArray<uint8_t> hidden_tiles;
    runtime::HeapArray<float> hidden_scales;
    runtime::HeapArray<int> frame_rows;
    runtime::HeapArray<int> global_rows;
    runtime::HeapArray<int> token_frame_rows;
    runtime::HeapArray<int16_t> frame_positions;
    runtime::HeapArray<int16_t> global_positions;
    int frame_first_tokens[kMaximumFrames];
    int frame_token_counts[kMaximumFrames];
};

runtime::Status allocate_workspace(Workspace * w, int tokens, int rows, int width = kHidden);

runtime::Status set_geometry(Workspace * w, int frames, int tokens_per_frame, int patch_rows, int patch_columns,
                             int special_tokens);

runtime::Status normalize(runtime::Session & session, Workspace * w, const float * gamma, const float * beta,
                          float epsilon, const int * rows, int layout_rows);

runtime::Status run_block(runtime::Session & session, const LayerWeights & layer,
                          protocol::vision_transformer::BlockKind kind, Workspace * w, int32_t * statistics);

struct Rope {
    int axes;
    const int16_t * positions;
    const float * tables[3];
};

constexpr int kRopeTablePositions = 128;
constexpr int kRopeTableValues = 64;
alignas(128) extern const std::array<float, kRopeTablePositions * kRopeTableValues> kRopeTable;

runtime::Status qkv(runtime::Session & session, const LayerWeights & layer, Workspace * w, const int * rows,
                    int layout_rows, const float * qk_norm, const Rope & rope, float epsilon, float * gates = nullptr);

runtime::Status attend(runtime::Session & session, Workspace * w, int layout_rows, int segment_blocks,
                       int segment_tokens);

void copy_to_cache(const Workspace & w, int head, int stride, int first, int blocks, uint8_t * keys, uint8_t * values,
                   int capacity, int slot);

runtime::Status project(runtime::Session & session, const LayerWeights & layer, Workspace * w, const int * token_rows);

template <int kK, int kColumns, bool kAccumulate>
runtime::Status linear(runtime::Session & session, float * row_scales, const _Float16 * rows, int tokens,
                       const float * inverse_scale, const GemmWeights & weights, const float * bias, float * out);

struct MlpWeights {
    const float * norm_gamma;
    const float * norm_beta;
    GemmWeights fc1;
    const float * fc1_bias;
    GemmWeights fc2;
    const float * fc2_bias;
    const float * fc2_inverse_scale;
};

MlpWeights mlp_weights(const LayerWeights & layer);

struct MlpBuffers {
    float * x;
    int tokens;
    float * row_scales;
    uint8_t * hidden_tiles;
    float * hidden_scales;
};

template <int kH, int kM>
runtime::Status mlp(runtime::Session & session, const MlpBuffers & buffers, const MlpWeights & weights, float epsilon,
                    vector::GeluForm form, int32_t * statistics);

runtime::Status run_mlp(runtime::Session & session, Workspace * w, const MlpWeights & weights, float epsilon,
                        int32_t * statistics);

runtime::Status embed(runtime::Session & session, Workspace * w, const uint8_t * embedding, const _Float16 * patches,
                      int patch_inputs, const float * positions, const float * special_tokens);

runtime::Status normalize_patch_tokens(runtime::Session & session, Workspace * w, const float * gamma,
                                       const float * beta);

}
