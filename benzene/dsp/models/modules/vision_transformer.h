#pragma once

#include <array>
#include <cstdint>

#include "dsp/models/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/gelu_table.h"
#include "benzene/protocol.h"

namespace benzene::models::vision_transformer {

constexpr int kHidden = 1024;  // a Workspace's width by default
constexpr int kHeads = 16;
constexpr int kHeadDimensions = 64;
constexpr int kMlpHidden = 4096;
constexpr int kNarrowWidth = 768;  // the other width a Workspace may have: 12 heads, MLP 3072
constexpr int kMaximumFrames = 64;
constexpr int kMlpChunkTokens = 16384;  // run_mlp's most tokens per fc1 / fc2 pass

// A W8A8 GEMM's weights: the stream (tiles/int8.h) and its column scales.
struct GemmWeights {
    const uint8_t * stream;
    const float * column_scales;
};

// The blocks' state; callers read the geometry and the residual stream x. Its width: kHidden (kHeads heads, MLP
// kMlpHidden) or kNarrowWidth (kNarrowWidth / kHeadDimensions heads, MLP 4 kNarrowWidth).
struct Workspace {
    int width;
    int frames;
    int tokens_per_frame;
    int special_tokens;  // per frame, before the patch tokens
    int patch_rows;
    int patch_columns;
    int tokens;
    int padded_frame_tokens;
    int frame_layout_rows;
    int global_layout_rows;
    int token_capacity;
    int row_capacity;
    runtime::HeapArray<float> x;  // the residual stream [tokens][width], frame-major
    // normalize(): per 64-row block its 32 activation tiles (tiles/int8.h), and the rows' scales
    runtime::HeapArray<uint8_t> input_tiles;
    runtime::HeapArray<float> input_row_scales;
    // the attention's fp16 tiles: Q^T [head][32-row block][2], K [head][block][2], V^T [head][2][block]
    runtime::HeapArray<_Float16> query_tiles;
    runtime::HeapArray<_Float16> key_tiles;
    runtime::HeapArray<_Float16> value_tiles;
    runtime::HeapArray<float> attention_state;      // a head's running output and statistics across key passes
    runtime::HeapArray<_Float16> attention_output;  // [layout rows][width]
    runtime::HeapArray<float> row_scales;           // the GEMM rows' activation scales of the running pass
    // fc1 -> fc2: GELU(fc1) times fc2's inverse smoothing as fc2's activation tiles (per 64-row block 4 width / 32),
    // their rows' scales
    runtime::HeapArray<uint8_t> hidden_tiles;
    runtime::HeapArray<float> hidden_scales;
    runtime::HeapArray<int> frame_rows;   // frame layout row -> token (-1: padding)
    runtime::HeapArray<int> global_rows;  // global layout row -> token (-1: padding)
    runtime::HeapArray<int> token_frame_rows;
    runtime::HeapArray<int16_t> frame_positions;  // RoPE positions (row, column) per layout row
    runtime::HeapArray<int16_t> global_positions;
    int frame_first_tokens[kMaximumFrames];  // the frame segments of the frame layout
    int frame_token_counts[kMaximumFrames];
};

// Buffers for `tokens` tokens and `rows` layout rows (rows >= both layouts' rows, a multiple of 32) of `width`
// columns (kHidden or kNarrowWidth).
runtime::Status allocate_workspace(Workspace * w, int tokens, int rows, int width = kHidden);

// The frame layout puts every frame on a 32-row boundary (padded_frame_tokens rows each); the global layout keeps
// token order (rows tokens .. global_layout_rows: padding).
runtime::Status set_geometry(Workspace * w, int frames, int tokens_per_frame, int patch_rows, int patch_columns,
                             int special_tokens);

// LayerNorm (epsilon; gamma, beta) of residual stream rows into w->input_tiles as int8 activation tiles in layout
// order with their row scales in w->input_row_scales: layout row r is token rows[r] of w->x (-1: a padding row), or
// with rows nullptr token r (rows past w->tokens: padding). layout_rows a multiple of 4. Width kHidden.
runtime::Status normalize(runtime::Session & session, Workspace * w, const float * gamma, const float * beta,
                          float epsilon, const int * rows, int layout_rows);

// One block on w->x in place; adds its stage times to statistics (protocol::block_stat). Width kHidden.
runtime::Status run_block(runtime::Session & session, const LayerWeights & layer,
                          protocol::vision_transformer::BlockKind kind, Workspace * w, int32_t * statistics);

// The q / k RoPE: per layout row `axes` positions. axes 2 (VGGT): position t of a row rotates half t of a head by
// tables[0] [position][cos 32, sin 32]; axes 3 (HorizonStream, ABot-Recon): both halves by tables[axis]
// [position][half][cos 32, sin 32] of each axis (the lanes of the other axes cos 1, sin 0). A rotation: v cos + v' sin,
// v' the half's lanes 16 apart.
struct Rope {
    int axes;  // 0: none
    const int16_t * positions;
    const float * tables[3];
};

// The 2D RoPE table of axes 2, computed at compile time: per position p (patch rows and columns <= 126) its cos lanes,
// then its -sin / +sin lanes, lanes i and i + 16 of the angle p / 100^(2 i / 32) (f32, i < 16).
constexpr int kRopeTablePositions = 128;
constexpr int kRopeTableValues = 64;
alignas(128) extern const std::array<float, kRopeTablePositions * kRopeTableValues> kRopeTable;

// A block's attention input: norm1 (LayerNorm with epsilon) of layout row r = token rows[r] of w->x (-1: padding), the
// QKV GEMM, the QK LayerNorm (qk_norm: q gamma, q beta, k gamma, k beta [4][64]; nullptr: none) and the RoPE, into
// w->query_tiles, key_tiles and value_tiles of layout_rows rows; with `gates` (width kHidden), the GEMM's fourth group
// through sigmoid into gates [kHeads][layout rows][64].
runtime::Status qkv(runtime::Session & session, const LayerWeights & layer, Workspace * w, const int * rows,
                    int layout_rows, const float * qk_norm, const Rope & rope, float epsilon, float * gates = nullptr);

// The attention of every head of w's width over the tiles qkv() wrote for layout_rows rows: per segment of
// segment_blocks 32-row blocks (the layout's rows from its first), softmax(Q K^T / 8) V over the segment's first
// segment_tokens rows, into w->attention_output.
runtime::Status attend(runtime::Session & session, Workspace * w, int layout_rows, int segment_blocks,
                       int segment_tokens);

// Head `head`'s K and V^T tiles of 32-row blocks [first, first + blocks) (of `stride` blocks per head) into a KV cache
// of `capacity` blocks per head (K [head][block][2], V^T [head][2][block]) from block `slot` on.
void copy_to_cache(const Workspace & w, int head, int stride, int first, int blocks, uint8_t * keys, uint8_t * values,
                   int capacity, int slot);

// x[token] += the output projection of w->attention_output's row token_rows[token] (nullptr: the token) times the
// inverse smoothing, for the w->tokens tokens.
runtime::Status project(runtime::Session & session, const LayerWeights & layer, Workspace * w, const int * token_rows);

// out[token] = (kAccumulate: +=) bias + the W8A8 GEMM (kK deep, kColumns columns) of rows[token] (fp16, kK apart)
// times inverse_scale, for `tokens` tokens: f32 rows kColumns apart (bias nullptr: none); row_scales (at least the
// tokens rounded up to 64) takes the rows' scales. Instantiated for (kHidden, kHidden, true), (kHidden, 3 kHidden,
// false), (2 kHidden, kHidden, false), (2 kHidden, 2 kHidden, true), (1152, 1152, true), (2 kHidden, kNarrowWidth,
// false) and (kNarrowWidth, kHidden, false).
template <int kK, int kColumns, bool kAccumulate>
runtime::Status linear(runtime::Session & session, float * row_scales, const _Float16 * rows, int tokens,
                       const float * inverse_scale, const GemmWeights & weights, const float * bias, float * out);

// A block's MLP (W8A8, SmoothQuant folded as in block_part).
struct MlpWeights {
    const float * norm_gamma;  // norm2 times the inverse smoothing of fc1
    const float * norm_beta;
    GemmWeights fc1;
    const float * fc1_bias;
    GemmWeights fc2;  // scales and bias times ls2
    const float * fc2_bias;
    const float * fc2_inverse_scale;
};

// The MLP of a block_part blob.
MlpWeights mlp_weights(const LayerWeights & layer);

// An MLP's buffers: the residual stream x [tokens][kH]; per chunk of kMlpChunkTokens tokens the rows' scales, fc2's
// activation tiles (per 64-row block kM / 32) and their rows' scales.
struct MlpBuffers {
    float * x;
    int tokens;
    float * row_scales;
    uint8_t * hidden_tiles;
    float * hidden_scales;
};

// x + MLP(norm2(x)) of kH -> kM -> kH on the rows of x in chunks of kMlpChunkTokens tokens: norm2 (LayerNorm with
// epsilon), fc1 and the GELU of `form` into the hidden tiles, then fc2 into x. Stage times into statistics
// (protocol::block_stat) unless nullptr. Instantiated for (kHidden, kMlpHidden), (1152, 4320) and (kNarrowWidth,
// 4 kNarrowWidth).
template <int kH, int kM>
runtime::Status mlp(runtime::Session & session, const MlpBuffers & buffers, const MlpWeights & weights, float epsilon,
                    vector_math::GeluForm form, int32_t * statistics);

// mlp<width, 4 width> (GELU erf) on the w->tokens rows of w->x through w's buffers.
runtime::Status run_mlp(runtime::Session & session, Workspace * w, const MlpWeights & weights, float epsilon,
                        int32_t * statistics);

// Fills w->x (width kHidden): per frame the special tokens (special_tokens [w->special_tokens][1024], position
// included), then the patch tokens: patches [frames * patch_rows * patch_columns][patch_inputs] (fp16, patch_inputs
// 640, 768 or 256) through the fp16 weight stream `embedding` (primitives/gemm_fp16.h), plus positions [patch_rows *
// patch_columns][1024] (nullptr: none).
runtime::Status embed(runtime::Session & session, Workspace * w, const uint8_t * embedding, const _Float16 * patches,
                      int patch_inputs, const float * positions, const float * special_tokens);

// The patch tokens normalized in place (LayerNorm eps 1e-6, f32 throughout; width kHidden); the special tokens
// unchanged.
runtime::Status normalize_patch_tokens(runtime::Session & session, Workspace * w, const float * gamma,
                                       const float * beta);

}  // namespace benzene::models::vision_transformer
