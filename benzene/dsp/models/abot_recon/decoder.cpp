// ABot-Recon's DINOv2 encoder and decoder on the DSP: the stream (KV caches, 3D RoPE) and the frame calls.
//
// A frame call's rows: the frame's tokens (the residual stream x: the register tokens, the patches), and its attention
// layout, the tokens padded to their tiles, in which a block's queries, keys and values are tiles. The attention of a
// decoder block (the checkout's ABotReconNetwork, Pi3's decoder):
//   frame block   the frame's tokens among themselves, 2D RoPE (vision_transformer's)
//   global block  the frame's tokens over the KV caches' frames (the kWindow - 1 frames before it) and its own, 3D
//                 RoPE at the frames' stream indices (the cached keys keep theirs)
// each attention output times its elementwise gate sigmoid(gate_proj(norm1's output)), which the qkv GEMM writes as
// its fourth group.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/flash_attention/flash_attention.h"
#include "dsp/kernels/gemm_w8a8/gemm_w8a8.h"
#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

namespace attention = kernels::flash_attention;
namespace block_stat = protocol::block_stat;
namespace frame_stat = protocol::abot_recon::frame_stat;
namespace gemm = kernels::gemm_w8a8;
namespace tail_part = protocol::abot_recon::tail_part;
namespace vt_part = protocol::vision_transformer::block_part;
using protocol::abot_recon::kBlockReferences;
using protocol::vision_transformer::BlockKind;

constexpr int kDinov2Blocks = 24;
constexpr int kDinov2Special = protocol::abot_recon::kDinov2SpecialTokens;
static_assert(kDinov2Special == kRegisterTokens, "DINOv2's special tokens and the decoder's share the frame layout");

// The 3D RoPE of the global blocks' heads: the checkout rotates the 32 dim pairs (2p, 2p + 1) of a head, pairs 0..9 by
// the frame's stream index (20 dims), 10..20 by the row position, 21..31 by the column position (22 dims each), pair
// j of an axis of n dims by the angle position / 10000^(2 j / n). The export moves pair p to device lanes (p % 16,
// p % 16 + 16) of half p / 16 (python benzene.models.abot_recon.device_layout ROPE3D_LANES). Positions: the register
// token r at row and column r, the patch (i, j) at kRegisterTokens + i, kRegisterTokens + j.
struct PairAxis {
    int axis;
    int index;
    int dimensions;
};

PairAxis pair_axis(int pair) {
    if (pair < 10) return {0, pair, 20};
    if (pair < 21) return {1, pair - 10, 22};
    return {2, pair - 21, 22};
}

// The table entry of axis `axis` at `position` (gemm_w8a8 Output::rope_axes): the angles in double precision, as the
// checkout's float64 tables, rounded to f32.
void fill_rope_entry(float * entry, int axis, double position) {
    for (int half = 0; half < 2; half++) {
        float * cosines = entry + 64 * half;
        float * sines = cosines + 32;
        for (int lane = 0; lane < 16; lane++) {
            const PairAxis pair = pair_axis(16 * half + lane);
            double angle = 0.0;
            if (pair.axis == axis) angle = position / pow(10000.0, 2.0 * pair.index / pair.dimensions);
            const auto c = static_cast<float>(cos(angle));
            const auto s = static_cast<float>(sin(angle));
            cosines[lane] = c;
            cosines[lane + 16] = c;
            sines[lane] = -s;
            sines[lane + 16] = s;
        }
    }
}

float * rope_entry(State & state, int axis, int position) {
    return state.rope_table.get() + (static_cast<size_t>(axis) * state.rope_table_positions + position) * 128;
}

// The KV cache's first key row of stream frame n.
int cache_row(const State & state, int n) {
    return n % kKvCacheFrames * state.frame_tiles * 32;
}

// --- the frame's K / V into a KV cache

struct CacheJob {
    const State * state;
    int layer;
};

void copy_to_cache(void * context, int head, int) {
    const auto * job = static_cast<const CacheJob *>(context);
    const State & state = *job->state;
    const vision_transformer::Workspace & w = state.blocks;
    const int stride = state.frame_tiles;
    const int capacity = kKvCacheFrames * state.frame_tiles;
    const int slot_tile = cache_row(state, state.frames_seen) / 32;
    const size_t tiles = state.frame_tiles;
    memcpy(state.cache_keys[job->layer] + (static_cast<size_t>(head) * capacity + slot_tile) * 2 * 2048,
           w.key_tiles.get() + static_cast<size_t>(head) * stride * 2 * 2048, tiles * 2 * 2048);
    for (int dt = 0; dt < 2; dt++) {
        memcpy(state.cache_values[job->layer] + ((static_cast<size_t>(head) * 2 + dt) * capacity + slot_tile) * 2048,
               w.value_tiles.get() + (static_cast<size_t>(head) * 2 + dt) * stride * 2048, tiles * 2048);
    }
}

// --- the DINOv2 blocks, then the decoder's input tokens in x

runtime::Status run_dinov2(runtime::Session & session, State & state, const FrameArguments & a,
                           const LayerWeights & tail) {
    vision_transformer::Workspace & w = state.blocks;
    runtime::Status status =
        vision_transformer::embed(session, &w, tail.part<uint8_t>(tail_part::kPatchEmbedding), a.patches,
                                  protocol::abot_recon::kPatchInputs, a.positions, a.special_tokens);
    if (!status) return status;
    int32_t block_statistics[block_stat::kCount] = {};
    for (int block = 0; block < kDinov2Blocks; block++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.blocks + block * kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        status = vision_transformer::run_block(session, *layer, BlockKind::kDinov2, &w, block_statistics);
        if (!status) return status;
    }
    status = vision_transformer::normalize_patch_tokens(session, &w, tail.part<float>(tail_part::kDinov2NormGamma),
                                                        tail.part<float>(tail_part::kDinov2NormBeta));
    if (!status) return status;
    // the decoder's register tokens in place of DINOv2's special tokens (x_norm_patchtokens drops those)
    memcpy(w.x.get(), tail.part<float>(tail_part::kRegisterTokens),
           static_cast<size_t>(kRegisterTokens) * kHidden * sizeof(float));
    return {};
}

// --- the decoder's output: blocks 34 | 35 as fp16 rows

struct KeepJob {
    State * state;
    int half;
};

void keep_rows(void * context, int token, int) {
    const auto * job = static_cast<const KeepJob *>(context);
    State & state = *job->state;
    const auto * x = hvx::vectors(state.blocks.x.get() + static_cast<size_t>(token) * kHidden);
    auto * out = hvx::vectors(state.output.get() + static_cast<size_t>(token) * kOutputWidth + job->half * kHidden);
    for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(x[2 * k], x[2 * k + 1]);
}

}  // namespace

runtime::Status run_block(runtime::Session & session, State & state, const LayerWeights & layer, const BlockForm & form,
                          int32_t * statistics) {
    vision_transformer::Workspace & w = state.blocks;
    const int layout_rows = w.frame_layout_rows;
    runtime::StageTimer timer(statistics);
    runtime::Status status =
        vision_transformer::normalize(session, &w, layer.part<float>(vt_part::kNorm1Gamma),
                                      layer.part<float>(vt_part::kNorm1Beta), 1e-6f, w.frame_rows.get(), layout_rows);
    if (!status) return status;
    timer.lap(block_stat::kNorm1Microseconds);

    {
        gemm::Input input;
        input.form = gemm::InputForm::kPrequantizedTiles;
        input.tiles = w.input_tiles.get();
        input.tile_row_scales = w.input_row_scales.get();
        gemm::Output output;
        output.form = gemm::OutputForm::kAttentionTiles64;
        output.bias = layer.part<float>(vt_part::kQkvBias);
        output.attention_q = w.query_tiles.get();
        output.attention_k = w.key_tiles.get();
        output.attention_v = w.value_tiles.get();
        output.attention_gates = form.gated ? state.gates.get() : nullptr;
        output.attention_group_blocks = kHidden / 32;
        output.attention_key_tile_stride = layout_rows / 32;
        output.qk_norm_parameters = form.qk_norm ? layer.part<float>(vt_part::kQkNorm) : nullptr;
        output.qk_norm_epsilon = 1e-5f;
        if (form.global) {
            output.rope_positions = state.rope_positions.get();
            output.rope_table = state.rope_table.get();
            output.rope_table_positions = state.rope_table_positions;
            output.rope_axes = kRopeAxes;
        } else {
            output.rope_positions = w.frame_positions.get();
            output.rope_table = w.rope_table.get();
            output.rope_table_positions = w.rope_positions;
        }
        status = gemm::run(session, {.M = layout_rows,
                                     .K = kHidden,
                                     .N = (form.gated ? 4 : 3) * kHidden,
                                     .weights = layer.gemm(vt_part::kQkvWeights, vt_part::kQkvScales),
                                     .input = input,
                                     .output = output});
        if (!status) return status;
    }
    timer.lap(block_stat::kQkvMicroseconds);

    {
        // the global block's keys: the cached frames from the oldest on, then the frame's own (the checkout's order)
        attention::KeyRange ranges[kKvCacheFrames + 1];
        int range_count = 0;
        if (form.global) {
            const int cached = state.frames_seen < kKvCacheFrames ? state.frames_seen : kKvCacheFrames;
            for (int back = cached; back >= 1; back--) {
                ranges[range_count++] = {1, cache_row(state, state.frames_seen - back), state.tokens};
            }
        }
        ranges[range_count++] = {0, 0, state.tokens};
        const int first_token = 0;
        const int range_first = 0;
        attention::Segments segments;
        segments.count = 1;
        segments.first_tokens = &first_token;
        segments.token_counts = &state.tokens;
        segments.key_ranges = ranges;
        segments.key_range_first = &range_first;
        segments.key_range_counts = &range_count;
        segments.output_gates = form.gated ? state.gates.get() : nullptr;
        const int capacity = kKvCacheFrames * state.frame_tiles;
        attention::KeyValueTiles cache{};
        if (form.global) cache = {state.cache_keys[form.cache_layer], state.cache_values[form.cache_layer], capacity};
        status = attention::run(session, {.source = attention::Source::kTiles,
                                          .queries = layout_rows,
                                          .keys = layout_rows,
                                          .query_heads = kHeads,
                                          .kv_heads = kHeads,
                                          .head_dimensions = kHeadDimensions,
                                          .segments = &segments,
                                          .o = w.attention_output.get(),
                                          .tiles = {w.key_tiles.get(), w.value_tiles.get(), layout_rows / 32},
                                          .query_tiles = w.query_tiles.get(),
                                          .cache = cache});
        if (!status) return status;
    }
    timer.lap(block_stat::kAttentionMicroseconds);

    {
        gemm::Input input;
        input.form = gemm::InputForm::kRowsF16Scaled;
        input.rows_f16 = w.attention_output.get();
        input.row_map = w.token_frame_rows.get();
        input.column_scale = layer.part<float>(vt_part::kOutputInverseScale);
        input.row_stride = kHidden;
        gemm::Output output;
        output.form = gemm::OutputForm::kRowsF32Accumulate;
        output.rows_f32 = w.x.get();
        output.bias = layer.part<float>(vt_part::kOutputBias);
        status = gemm::run(session, {.M = w.tokens,
                                     .K = kHidden,
                                     .N = kHidden,
                                     .weights = layer.gemm(vt_part::kOutputWeights, vt_part::kOutputScales),
                                     .input = input,
                                     .output = output});
        if (!status) return status;
    }
    timer.lap(block_stat::kOutputMicroseconds);

    if (form.global) {
        runtime::StageTimer cache_timer(statistics);
        CacheJob cache_job{&state, form.cache_layer};
        status = runtime::parallel_for(session, runtime::kHvxThreads, kHeads, copy_to_cache, &cache_job);
        if (!status) return status;
        cache_timer.lap(frame_stat::kKvCacheMicroseconds);
    }

    return vision_transformer::run_mlp(session, &w, vision_transformer::mlp_weights(layer), 1e-6f, statistics);
}

runtime::Status begin_stream(runtime::Session & session, const StreamArguments & a) {
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    if (a.patch_rows < 1 || a.patch_columns < 1 || a.patch_rows > 126 || a.patch_columns > 126) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    state->begun = false;
    state->patch_rows = a.patch_rows;
    state->patch_columns = a.patch_columns;
    state->patches = a.patch_rows * a.patch_columns;
    state->tokens = kRegisterTokens + state->patches;
    state->frame_tiles = (state->tokens + 31) / 32;
    state->frames_seen = 0;
    state->output_ready = false;
    state->camera.frames = 0;
    const int rows = state->frame_tiles * 32;

    runtime::Status status = vision_transformer::allocate_workspace(&state->blocks, state->tokens, rows);
    if (!status) return status;
    status = vision_transformer::set_geometry(&state->blocks, 1, state->tokens, a.patch_rows, a.patch_columns,
                                              kDinov2Special);
    if (!status) return status;

    const int longest = a.patch_rows > a.patch_columns ? a.patch_rows : a.patch_columns;
    state->rope_table_positions = kRegisterTokens + longest;
    const size_t tokens = static_cast<size_t>(state->tokens);
    const size_t point_columns = (protocol::abot_recon::kPointChannels * 196 + 31) / 32 * 32;
    if (!runtime::allocate(state->rope_table, static_cast<size_t>(kRopeAxes) * state->rope_table_positions * 128) ||
        !runtime::allocate(state->rope_positions, static_cast<size_t>(rows) * kRopeAxes) ||
        !runtime::allocate(state->gates, static_cast<size_t>(rows) * kHidden) ||
        !runtime::allocate(state->output, tokens * kOutputWidth) ||
        !runtime::allocate(state->head_rows, tokens * kHidden) ||
        !runtime::allocate(state->head_output, tokens * kHidden) ||
        !runtime::allocate(state->prediction, static_cast<size_t>(state->patches) * point_columns) ||
        !runtime::allocate(state->camera_tokens, tokens * kCameraWidth) ||
        !runtime::allocate(state->camera.previous_tokens, static_cast<size_t>(state->patches) * kCameraWidth)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    for (int axis = 0; axis < kRopeAxes; axis++) {
        for (int p = 0; p < state->rope_table_positions; p++) fill_rope_entry(rope_entry(*state, axis, p), axis, p);
    }
    for (int row = 0; row < rows; row++) {
        int16_t * position = state->rope_positions.get() + static_cast<size_t>(row) * kRopeAxes;
        const int patch = row - kRegisterTokens;
        position[0] = 0;  // the time axis's entry 0: the current frame's index
        if (row >= state->tokens) {
            position[1] = 0;
            position[2] = 0;
        } else if (patch < 0) {
            position[1] = static_cast<int16_t>(row);
            position[2] = static_cast<int16_t>(row);
        } else {
            position[1] = static_cast<int16_t>(kRegisterTokens + patch / a.patch_columns);
            position[2] = static_cast<int16_t>(kRegisterTokens + patch % a.patch_columns);
        }
    }
    state->begun = true;
    return {};
}

runtime::Status run_frame(runtime::Session & session, const FrameArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    if (!state->begun || state->frames_seen >= (1 << 24)) return std::unexpected(runtime::Error::kBadParameter);
    const runtime::Result<LayerWeights> tail = layer_in_model(session, a.tail);
    if (!tail) return std::unexpected(tail.error());
    const uint32_t cache_bytes = protocol::abot_recon::kv_cache_bytes(state->frame_tiles);
    for (int layer = 0; layer < kKvCacheLayers; layer++) {
        const int slot = a.kv_caches[2 * layer];
        const auto offset = static_cast<uint32_t>(a.kv_caches[2 * layer + 1]);
        if (!session.model_mapped(slot) || offset > session.model_bytes(slot) ||
            session.model_bytes(slot) - offset < cache_bytes) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        state->cache_keys[layer] = session.model_base(slot) + offset;
        state->cache_values[layer] = state->cache_keys[layer] + cache_bytes / 2;
    }
    state->output_ready = false;
    fill_rope_entry(rope_entry(*state, 0, 0), 0, state->frames_seen);

    {
        runtime::StageTimer dinov2_timer(a.statistics);
        const runtime::Status status = run_dinov2(session, *state, a, *tail);
        if (!status) return status;
        dinov2_timer.lap(frame_stat::kDinov2Microseconds);
    }

    for (int block = 0; block < kLayers; block++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, a.blocks + (kDinov2Blocks + block) * kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        const bool global = block % 2 == 1;
        runtime::Status status =
            run_block(session, *state, *layer,
                      {.global = global, .gated = true, .qk_norm = true, .cache_layer = block / 2}, a.statistics);
        if (!status) return status;
        if (block >= kLayers - 2) {
            KeepJob keep{state, block - (kLayers - 2)};
            status = runtime::parallel_for(session, runtime::kHvxThreads, state->tokens, keep_rows, &keep);
            if (!status) return status;
        }
    }

    if (a.output != nullptr) {
        memcpy(a.output, state->output.get(), static_cast<size_t>(state->tokens) * kOutputWidth * sizeof(_Float16));
    }
    state->output_ready = true;
    state->frames_seen++;
    call_timer.lap(frame_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::abot_recon
