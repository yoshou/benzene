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
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/state.h"
#include "dsp/models/modules/segment_attention.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/constexpr_math.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

namespace block_stat = protocol::block_stat;
namespace frame_stat = protocol::abot_recon::frame_stat;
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

constexpr PairAxis pair_axis(int pair) {
    if (pair < 10) return {0, pair, 20};
    if (pair < 21) return {1, pair - 10, 22};
    return {2, pair - 21, 22};
}

// The table entry of axis `axis` at `position` (vision_transformer::Rope axes 3): the angles in double precision, as
// the checkout's float64 tables, rounded to f32.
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

// The row and column axes' entries (fill_rope_entry's) for positions 0 .. kRopePositions - 1 (patch rows and columns
// <= 126), computed at compile time.
constexpr int kRopePositions = kRegisterTokens + 126;
using RopeTable = std::array<float, kRopePositions * 128>;

consteval RopeTable rope_table(int axis) {
    namespace math = vector_math::constexpr_math;
    RopeTable table{};
    for (int half = 0; half < 2; half++) {
        for (int lane = 0; lane < 16; lane++) {
            const PairAxis pair = pair_axis(16 * half + lane);
            const double divisor = pair.axis == axis ? math::pow(10000.0, 2.0 * pair.index / pair.dimensions) : 0.0;
            for (int position = 0; position < kRopePositions; position++) {
                float * cosines = table.data() + static_cast<size_t>(position) * 128 + 64 * half;
                float * sines = cosines + 32;
                float c = 1.0f;  // cos 0 and sin 0: the other axes' lanes
                float s = 0.0f;
                if (pair.axis == axis) {
                    const math::SineCosine rotation = math::sine_cosine(position / divisor);
                    c = static_cast<float>(rotation.cosine);
                    s = static_cast<float>(rotation.sine);
                }
                cosines[lane] = c;
                cosines[lane + 16] = c;
                sines[lane] = -s;
                sines[lane + 16] = s;
            }
        }
    }
    return table;
}

alignas(128) constexpr RopeTable kRowRopeTable = rope_table(1);
alignas(128) constexpr RopeTable kColumnRopeTable = rope_table(2);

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
    vision_transformer::copy_to_cache(state.blocks, head, state.frame_tiles, 0, state.frame_tiles,
                                      state.cache_keys[job->layer], state.cache_values[job->layer],
                                      kKvCacheFrames * state.frame_tiles, cache_row(state, state.frames_seen) / 32);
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
    const vision_transformer::Rope rope =
        form.global ? vision_transformer::Rope{kRopeAxes,
                                               state.rope_positions.get(),
                                               {state.time_rope, kRowRopeTable.data(), kColumnRopeTable.data()}}
                    : vision_transformer::Rope{2, w.frame_positions.get(), {vision_transformer::kRopeTable.data()}};
    runtime::Status status = vision_transformer::qkv(session, layer, &w, w.frame_rows.get(), layout_rows,
                                                     form.qk_norm ? layer.part<float>(vt_part::kQkNorm) : nullptr, rope,
                                                     1e-6f, form.gated ? state.gates.get() : nullptr);
    if (!status) return status;
    timer.lap(block_stat::kQkvMicroseconds);

    {
        // the global block's keys: the cached frames from the oldest on, then the frame's own (the checkout's order)
        segment_attention::KeyRange ranges[kKvCacheFrames + 1];
        int range_count = 0;
        if (form.global) {
            const int cached = state.frames_seen < kKvCacheFrames ? state.frames_seen : kKvCacheFrames;
            for (int back = cached; back >= 1; back--) {
                ranges[range_count++] = {1, cache_row(state, state.frames_seen - back), state.tokens};
            }
        }
        ranges[range_count++] = {0, 0, state.tokens};
        const int first_row = 0;
        const int range_first = 0;
        const segment_attention::Segments segments{1,
                                                   &first_row,
                                                   &state.tokens,
                                                   &range_first,
                                                   &range_count,
                                                   ranges,
                                                   nullptr,
                                                   form.gated ? state.gates.get() : nullptr};
        segment_attention::Cache cache{};
        if (form.global) {
            cache = {state.cache_keys[form.cache_layer], state.cache_values[form.cache_layer],
                     kKvCacheFrames * state.frame_tiles};
        }
        status = segment_attention::attend(session, &w, layout_rows, segments, cache);
        if (!status) return status;
    }
    timer.lap(block_stat::kAttentionMicroseconds);

    status = vision_transformer::project(session, layer, &w, w.token_frame_rows.get());
    if (!status) return status;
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

    const size_t tokens = static_cast<size_t>(state->tokens);
    const size_t point_columns = (protocol::abot_recon::kPointChannels * 196 + 31) / 32 * 32;
    if (!runtime::allocate(state->rope_positions, static_cast<size_t>(rows) * kRopeAxes) ||
        !runtime::allocate(state->gates, static_cast<size_t>(rows) * kHidden) ||
        !runtime::allocate(state->output, tokens * kOutputWidth) ||
        !runtime::allocate(state->head_rows, tokens * kHidden) ||
        !runtime::allocate(state->head_output, tokens * kHidden) ||
        !runtime::allocate(state->prediction, static_cast<size_t>(state->patches) * point_columns) ||
        !runtime::allocate(state->camera_tokens, tokens * kCameraWidth) ||
        !runtime::allocate(state->camera.previous_tokens, static_cast<size_t>(state->patches) * kCameraWidth)) {
        return std::unexpected(runtime::Error::kNoMemory);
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
    fill_rope_entry(state->time_rope, 0, state->frames_seen);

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
