// HorizonStream's aggregator on the DSP: the stream (KV caches, KDA states) and the frames calls.
//
// A frames call's rows: per frame its tokens in stream order (the residual stream x: the readout token, the patches,
// the pose tokens of window slot 0 .. window - 1), and the attention layout (frame_rows per frame: the patch tokens
// padded to their tiles, then the pose tokens), in which a block's queries, keys and values are tiles. The attention
// of a block (the checkout's HorizonStreamAggregator):
//   frame block   each frame's patch tokens among themselves; the pose tokens of window slot w over the patch tokens
//                 of the slot's frame and themselves (first chunk: frame w of the chunk; later: the frame kWindow - 1 -
//                 w frames back, from the frame block's KV cache, or the frame itself)
//   global block  later frames: every token over the patch tokens of its window (the KV cache's frames, itself) and the
//                 frame's pose tokens; the first chunk: frame f's patch tokens and the pose tokens of slots <= f over
//                 the patch tokens of frames <= f and those pose tokens, the later slots' pose tokens over themselves
//                 alone
// each attention output times its headwise gate: sigmoid(gate_proj(mean of norm1's output)) over the attending tokens
// (frame block: a frame's patch tokens, a slot's pose tokens; global block: a frame's tokens, the first chunk's all).
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

#include "dsp/hvx/reductions.h"
#include "dsp/hvx/scalar_math.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/flash_attention/flash_attention.h"
#include "dsp/kernels/gemm_fp16/gemm_fp16.h"
#include "dsp/kernels/gemm_w8a8/gemm_w8a8.h"
#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {
namespace {

namespace attention = kernels::flash_attention;
namespace block_part = protocol::horizonstream::block_part;
namespace block_stat = protocol::block_stat;
namespace frames_stat = protocol::horizonstream::frames_stat;
namespace gemm = kernels::gemm_w8a8;
namespace tail_part = protocol::horizonstream::tail_part;
namespace vt_part = protocol::vision_transformer::block_part;
using hvx::Vector;
using protocol::horizonstream::kBlockReferences;
using protocol::horizonstream::kKdaReferences;
using protocol::vision_transformer::BlockKind;

constexpr int kDinov2Blocks = 24;
constexpr int kDinov2Special = protocol::horizonstream::kDinov2SpecialTokens;
constexpr int kMlpChunkTokens = 2048;
constexpr int kRopeAxes = 3;
constexpr int kMaximumSegments = kMaximumFrames * (1 + kWindow);
constexpr int kMaximumRanges = kMaximumSegments * (kKvCacheFrames + 3);
constexpr int kGatePartTokens = 128;  // a gate's tokens in parts of at most this many, summed in parallel
constexpr int kVectors = kHidden / 32;

// The head's 3D RoPE lanes on the DSP: per half (lanes 0..31, 32..63) and lane pair (i, i + 16) its axis (0 time, 1
// row, 2 column, -1 none) and frequency index j: 1 / 100^(2 j / kRotated[axis]). The checkout rotates the halves
// (i, i + n / 2) of each part of 21 / 21 / 22 dims (n = 20 / 20 / 22, a part's last dim unrotated for the 21's); the
// export permutes the q / k dims to these pairs (python benzene.models.horizonstream.device_layout ROPE_PAIRS).
struct LanePair {
    int8_t axis;
    int8_t index;
};
constexpr LanePair kLanePairs[2][16] = {{{0, 0},
                                         {0, 1},
                                         {0, 2},
                                         {0, 3},
                                         {0, 4},
                                         {0, 5},
                                         {0, 6},
                                         {0, 7},
                                         {0, 8},
                                         {0, 9},
                                         {1, 0},
                                         {1, 1},
                                         {1, 2},
                                         {1, 3},
                                         {1, 4},
                                         {1, 5}},
                                        {{1, 6},
                                         {1, 7},
                                         {1, 8},
                                         {1, 9},
                                         {2, 0},
                                         {2, 1},
                                         {2, 2},
                                         {2, 3},
                                         {2, 4},
                                         {2, 5},
                                         {2, 6},
                                         {2, 7},
                                         {2, 8},
                                         {2, 9},
                                         {2, 10},
                                         {-1, 0}}};
constexpr int kRotated[kRopeAxes] = {20, 20, 22};

// A frames call's buffers.
struct Workspace {
    int frames;
    int tokens;
    int layout_rows;
    vision_transformer::Workspace blocks;  // x, the input tiles, the DMA rings, the MLP's hand-over tiles
    runtime::HeapArray<uint8_t> query_tiles;
    runtime::HeapArray<uint8_t> key_tiles;
    runtime::HeapArray<uint8_t> value_tiles;
    runtime::HeapArray<_Float16> attention_output;  // [layout_rows][kHidden]
    runtime::HeapArray<int> layout_tokens;          // layout row -> token (-1: padding)
    runtime::HeapArray<int> token_rows;             // token -> layout row
    runtime::HeapArray<int16_t> rope_positions;     // [layout_rows][3]
    int segments;
    int segment_first[kMaximumSegments];
    int segment_tokens[kMaximumSegments];
    int range_first[kMaximumSegments];
    int range_counts[kMaximumSegments];
    attention::KeyRange ranges[kMaximumRanges];
    int gate_first[kMaximumSegments];  // the gate's tokens [first, + count) of x per segment
    int gate_count[kMaximumSegments];
    // segment s's gate tokens in parts gate_part_first[s] .. gate_part_first[s + 1] - 1 of kGatePartTokens tokens
    int gate_part_first[kMaximumSegments + 1];
    runtime::HeapArray<float> gate_sums;  // [parts][kHidden]: per part the sum of norm1's output over its tokens
    alignas(128) float gates[kMaximumSegments * kHeads];
    runtime::HeapArray<float> readout_frame;  // [frames][kKeptWidth]: the readout token after frame | global block 23
};

// The Workspace's heap block, destroyed with its arrays (the DSP process has no operator new / delete).
struct WorkspaceDeleter {
    void operator()(Workspace * w) const {
        w->~Workspace();
        free(w);
    }
};

Workspace * new_workspace() {
    void * memory = memalign(128, sizeof(Workspace));
    return memory != nullptr ? new (memory) Workspace() : nullptr;
}

runtime::Status allocate_workspace(Workspace * w, const State & state, int frames) {
    w->frames = frames;
    w->tokens = frames * state.frame_tokens;
    w->layout_rows = frames * state.frame_rows;
    const auto tokens = static_cast<size_t>(w->tokens);
    const auto rows = static_cast<size_t>(w->layout_rows);
    const size_t rows64 = ((tokens > rows ? tokens : rows) + 63) / 64 * 64;
    const size_t tile_bytes = static_cast<size_t>(kHeads) * (rows / 32) * 2 * 2048;
    vision_transformer::Workspace & b = w->blocks;
    b.tokens = w->tokens;
    bool allocated =
        runtime::allocate(b.x, tokens * kHidden) && runtime::allocate(b.input_tiles, rows64 * kHidden, 4096) &&
        runtime::allocate(b.input_row_scales, rows64) &&
        runtime::allocate(b.handover_tiles, static_cast<size_t>(kMlpChunkTokens) * kMlpHidden) &&
        runtime::allocate(b.handover_row_scales, kMlpChunkTokens) &&
        runtime::allocate(b.handover_inverse_bits, kMlpChunkTokens) &&
        runtime::allocate(w->query_tiles, tile_bytes, 4096) && runtime::allocate(w->key_tiles, tile_bytes, 4096) &&
        runtime::allocate(w->value_tiles, tile_bytes, 4096) && runtime::allocate(w->attention_output, rows * kHidden) &&
        runtime::allocate(w->layout_tokens, rows) && runtime::allocate(w->token_rows, tokens) &&
        runtime::allocate(w->rope_positions, rows * kRopeAxes) &&
        runtime::allocate(w->gate_sums, (tokens / kGatePartTokens + kMaximumSegments) * kHidden) &&
        runtime::allocate(w->readout_frame, static_cast<size_t>(frames) * kKeptWidth);
    for (runtime::HeapObject<runtime::DmaRing> & ring : b.rings) {
        ring = runtime::allocate_object<runtime::DmaRing>(64);
        allocated = allocated && ring;
    }
    if (!allocated) return std::unexpected(runtime::Error::kNoMemory);
    b.handover = {b.handover_tiles.get(), b.handover_row_scales.get(), b.handover_inverse_bits.get()};
    return {};
}

// The layout maps and every layout row's 3D RoPE positions (t, row, column) + 1 (0 for the readout and pose tokens and
// the padding).
void set_layout(Workspace * w, const State & state, int chunk_frame, int rope_start) {
    const int pose_row = state.patch_tiles * 32;
    for (int f = 0; f < w->frames; f++) {
        const int t = rope_start + chunk_frame + f + 1;
        for (int row = 0; row < state.frame_rows; row++) {
            const int layout_row = f * state.frame_rows + row;
            int token = -1;
            if (row < state.patch_tokens) {
                token = f * state.frame_tokens + row;
            } else if (row >= pose_row) {
                token = f * state.frame_tokens + state.patch_tokens + row - pose_row;
            }
            w->layout_tokens[layout_row] = token;
            if (token >= 0) w->token_rows[token] = layout_row;
            int16_t * position = w->rope_positions.get() + static_cast<size_t>(layout_row) * kRopeAxes;
            const int patch = row - 1;
            const bool rotated = row >= 1 && row < state.patch_tokens;
            position[0] = static_cast<int16_t>(rotated ? t : 0);
            position[1] = static_cast<int16_t>(rotated ? patch / state.patch_columns + 1 : 0);
            position[2] = static_cast<int16_t>(rotated ? patch % state.patch_columns + 1 : 0);
        }
    }
}

// --- segments of a block's attention

void add_segment(Workspace * w, int first_token, int tokens, int gate_first, int gate_count) {
    const int s = w->segments++;
    w->segment_first[s] = first_token;
    w->segment_tokens[s] = tokens;
    w->range_first[s] = s == 0 ? 0 : w->range_first[s - 1] + w->range_counts[s - 1];
    w->range_counts[s] = 0;
    w->gate_first[s] = gate_first;
    w->gate_count[s] = gate_count;
}

void add_range(Workspace * w, int source, int first_token, int keys) {
    const int s = w->segments - 1;
    w->ranges[w->range_first[s] + w->range_counts[s]++] = {source, first_token, keys};
}

// The KV cache slot's first key row of stream frame n.
int cache_row(const State & state, int n) {
    return n % kKvCacheFrames * state.patch_tiles * 32;
}

void plan_frame_segments(Workspace * w, const State & state, bool first_chunk) {
    w->segments = 0;
    const int pose_row = state.patch_tiles * 32;
    for (int f = 0; f < w->frames; f++) {
        const int frame_row = f * state.frame_rows;
        const int frame_token = f * state.frame_tokens;
        add_segment(w, frame_row, state.patch_tokens, frame_token, state.patch_tokens);
        add_range(w, 0, frame_row, state.patch_tokens);
        for (int slot = 0; slot < state.window; slot++) {
            const int row = frame_row + pose_row + slot * kPoseTokens;
            add_segment(w, row, kPoseTokens, frame_token + state.patch_tokens + slot * kPoseTokens, kPoseTokens);
            if (first_chunk) {
                add_range(w, 0, slot * state.frame_rows, state.patch_tokens);
            } else if (slot == state.window - 1) {
                add_range(w, 0, frame_row, state.patch_tokens);
            } else {
                add_range(w, 1, cache_row(state, state.frames_seen + f + slot + 1 - state.window), state.patch_tokens);
            }
            add_range(w, 0, row, kPoseTokens);
        }
    }
}

void plan_global_segments(Workspace * w, const State & state, bool first_chunk) {
    w->segments = 0;
    const int pose_row = state.patch_tiles * 32;
    if (!first_chunk) {  // one frame
        add_segment(w, 0, state.frame_rows, 0, state.frame_tokens);
        for (int back = kKvCacheFrames; back >= 1; back--) {
            add_range(w, 1, cache_row(state, state.frames_seen - back), state.patch_tokens);
        }
        add_range(w, 0, 0, state.patch_tokens);
        add_range(w, 0, pose_row, state.window * kPoseTokens);
        return;
    }
    for (int f = 0; f < w->frames; f++) {
        add_segment(w, f * state.frame_rows, pose_row + (f + 1) * kPoseTokens, 0, w->tokens);
        for (int j = 0; j <= f; j++) add_range(w, 0, j * state.frame_rows, state.patch_tokens);
        add_range(w, 0, f * state.frame_rows + pose_row, (f + 1) * kPoseTokens);
    }
}

// --- the headwise gates

struct GateJob {
    Workspace * workspace;
    const float * gamma;  // norm1's (smoothed: the gate weights are times the smoothing vector)
    const float * beta;
    const float * weights;  // [kHeads][kHidden]
    const float * bias;
    bool shared;  // one gate for all segments (the first chunk's global block): segment 0's
};

// The parts of the segments' gate tokens (segment 0's alone when shared).
void plan_gate_parts(Workspace * w, bool shared) {
    w->gate_part_first[0] = 0;
    for (int segment = 0; segment < w->segments; segment++) {
        const int parts = shared && segment > 0 ? 0 : (w->gate_count[segment] + kGatePartTokens - 1) / kGatePartTokens;
        w->gate_part_first[segment + 1] = w->gate_part_first[segment] + parts;
    }
}

// A part's sum of norm1(x) over its tokens.
void sum_gate_part(void * context, int part, int) {
    const auto * job = static_cast<const GateJob *>(context);
    Workspace * w = job->workspace;
    int segment = 0;
    while (w->gate_part_first[segment + 1] <= part) segment++;
    const int first = w->gate_first[segment] + (part - w->gate_part_first[segment]) * kGatePartTokens;
    const int end_of_segment = w->gate_first[segment] + w->gate_count[segment];
    const int end = first + kGatePartTokens < end_of_segment ? first + kGatePartTokens : end_of_segment;
    const auto * gamma = hvx::vectors(job->gamma);
    const auto * beta = hvx::vectors(job->beta);
    Vector<float> sum[kVectors];
    for (int c = 0; c < kVectors; c++) sum[c] = Vector<float>::zero();
    for (int token = first; token < end; token++) {
        const auto * x = hvx::vectors(w->blocks.x.get() + static_cast<size_t>(token) * kHidden);
        Vector<float> s = Vector<float>::zero();
        Vector<float> q = Vector<float>::zero();
        for (int c = 0; c < kVectors; c++) {
            s = s + x[c];
            q = q + x[c] * x[c];
        }
        const float mean = hvx::horizontal_sum(s) * (1.0f / kHidden);
        const float variance = hvx::horizontal_sum(q) * (1.0f / kHidden) - mean * mean;
        const Vector<float> inverse =
            Vector<float>::splat(hvx::reciprocal_square_root((variance > 0 ? variance : 0) + 1e-5f));
        const Vector<float> negative = Vector<float>::splat(-mean);
        for (int c = 0; c < kVectors; c++) sum[c] = sum[c] + ((x[c] + negative) * inverse * gamma[c] + beta[c]);
    }
    auto * out = hvx::vectors(w->gate_sums.get() + static_cast<size_t>(part) * kHidden);
    for (int c = 0; c < kVectors; c++) out[c] = sum[c];
}

// The segment's gate: its parts' sums in order, their mean, then sigmoid(weights . mean + bias) per head (every
// segment's when shared).
void finish_gate(void * context, int segment, int) {
    const auto * job = static_cast<const GateJob *>(context);
    Workspace * w = job->workspace;
    if (job->shared && segment > 0) return;
    Vector<float> sum[kVectors];
    for (int c = 0; c < kVectors; c++) sum[c] = Vector<float>::zero();
    for (int part = w->gate_part_first[segment]; part < w->gate_part_first[segment + 1]; part++) {
        const auto * partial = hvx::vectors(w->gate_sums.get() + static_cast<size_t>(part) * kHidden);
        for (int c = 0; c < kVectors; c++) sum[c] = sum[c] + partial[c];
    }
    alignas(128) float means[kHidden];
    auto * mean_vectors = hvx::vectors(means);
    for (int c = 0; c < kVectors; c++) mean_vectors[c] = sum[c] * (1.0f / w->gate_count[segment]);
    for (int h = 0; h < kHeads; h++) {
        const float * row = job->weights + static_cast<size_t>(h) * kHidden;
        float a = job->bias[h];
        for (int c = 0; c < kHidden; c++) a += row[c] * means[c];
        const float gate = 1.0f / (1.0f + expf(-a));
        for (int s = job->shared ? 0 : segment; s < (job->shared ? w->segments : segment + 1); s++) {
            w->gates[s * kHeads + h] = gate;
        }
    }
}

// The first chunk's later window slots in the global block: their pose tokens attend to themselves alone, their output
// is their values (times the gate).
struct SelfJob {
    Workspace * workspace;
    const State * state;
};

void copy_value_rows(void * context, int item, int) {
    const auto * job = static_cast<const SelfJob *>(context);
    Workspace * w = job->workspace;
    const int f = item / job->state->window;
    const int slot = item % job->state->window;
    if (slot <= f) return;
    const int stride = w->layout_rows / 32;
    const int first_row = f * job->state->frame_rows + job->state->patch_tiles * 32 + slot * kPoseTokens;
    const int tile = first_row / 32;
    for (int h = 0; h < kHeads; h++) {
        const float gate = w->gates[h];  // the shared gate
        for (int dt = 0; dt < 2; dt++) {
            const auto * values = reinterpret_cast<const _Float16 *>(
                w->value_tiles.get() + ((static_cast<size_t>(h) * 2 + dt) * stride + tile) * 2048);
            for (int key = 0; key < kPoseTokens; key++) {
                _Float16 * out =
                    w->attention_output.get() + static_cast<size_t>(first_row + key) * kHidden + h * 64 + dt * 32;
                for (int d = 0; d < 32; d++) {
                    out[d] = static_cast<_Float16>(static_cast<float>(values[(d / 2) * 64 + key * 2 + d % 2]) * gate);
                }
            }
        }
    }
}

// --- the new frames' K / V into the KV caches

struct CacheJob {
    const Workspace * workspace;
    const State * state;
    int layer;  // the cache's: frame layers, then global layers
};

void copy_to_cache(void * context, int item, int) {
    const auto * job = static_cast<const CacheJob *>(context);
    const Workspace * w = job->workspace;
    const State & state = *job->state;
    const int f = item / kHeads;
    const int h = item % kHeads;
    const int stride = w->layout_rows / 32;
    const int capacity = kKvCacheFrames * state.patch_tiles;
    const int source_tile = f * state.frame_rows / 32;
    const int slot_tile = (state.frames_seen + f) % kKvCacheFrames * state.patch_tiles;
    const size_t tiles = state.patch_tiles;
    memcpy(state.cache_keys[job->layer] + (static_cast<size_t>(h) * capacity + slot_tile) * 2 * 2048,
           w->key_tiles.get() + (static_cast<size_t>(h) * stride + source_tile) * 2 * 2048, tiles * 2 * 2048);
    for (int dt = 0; dt < 2; dt++) {
        memcpy(state.cache_values[job->layer] + ((static_cast<size_t>(h) * 2 + dt) * capacity + slot_tile) * 2048,
               w->value_tiles.get() + ((static_cast<size_t>(h) * 2 + dt) * stride + source_tile) * 2048, tiles * 2048);
    }
}

// --- the kept outputs

struct KeepJob {
    const Workspace * workspace;
    State * state;
    int kept;
    int half;  // 0: frame block, 1: global block
};

void keep_frame(void * context, int f, int) {
    const auto * job = static_cast<const KeepJob *>(context);
    const Workspace * w = job->workspace;
    State & state = *job->state;
    for (int token = 0; token < state.patch_tokens; token++) {
        const auto * x =
            hvx::vectors(w->blocks.x.get() + static_cast<size_t>(f * state.frame_tokens + token) * kHidden);
        auto * out =
            hvx::vectors(state.kept[job->kept].get() +
                         (static_cast<size_t>(f) * state.patch_tokens + token) * kKeptWidth + job->half * kHidden);
        for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(x[2 * k], x[2 * k + 1]);
    }
    if (job->kept != kKeptOutputs - 1) return;
    for (int slot = 0; slot < state.window; slot++) {
        const int token = f * state.frame_tokens + state.patch_tokens + slot * kPoseTokens;
        memcpy(state.pose.get() + (static_cast<size_t>(f) * state.window + slot) * kKeptWidth + job->half * kHidden,
               w->blocks.x.get() + static_cast<size_t>(token) * kHidden, kHidden * sizeof(float));
    }
    memcpy(w->readout_frame.get() + static_cast<size_t>(f) * kKeptWidth + job->half * kHidden,
           w->blocks.x.get() + static_cast<size_t>(f * state.frame_tokens) * kHidden, kHidden * sizeof(float));
}

// --- a frame / global block

runtime::Status run_block(runtime::Session & session, State & state, Workspace * w, const LayerWeights & layer,
                          bool global, bool first_chunk, int cache_layer, int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    runtime::Status status = vision_transformer::normalize(session, &w->blocks, layer.part<float>(vt_part::kNorm1Gamma),
                                                           layer.part<float>(vt_part::kNorm1Beta), 1e-5f,
                                                           w->layout_tokens.get(), w->layout_rows);
    if (!status) return status;
    timer.lap(block_stat::kNorm1Microseconds);

    {
        gemm::Input input;
        input.form = gemm::InputForm::kPrequantizedTiles;
        input.tiles = w->blocks.input_tiles.get();
        input.tile_row_scales = w->blocks.input_row_scales.get();
        gemm::Output output;
        output.form = gemm::OutputForm::kAttentionTiles64;
        output.bias = layer.part<float>(vt_part::kQkvBias);
        output.attention_q = w->query_tiles.get();
        output.attention_k = w->key_tiles.get();
        output.attention_v = w->value_tiles.get();
        output.attention_group_blocks = kHidden / 32;
        output.attention_key_tile_stride = w->layout_rows / 32;
        output.qk_norm_parameters = layer.part<float>(vt_part::kQkNorm);
        output.qk_norm_epsilon = 1e-5f;
        output.rope_positions = w->rope_positions.get();
        output.rope_table = state.rope_table.get();
        output.rope_table_positions = state.rope_table_positions;
        output.rope_axes = kRopeAxes;
        status = gemm::run(session, {.M = w->layout_rows,
                                     .K = kHidden,
                                     .N = 3 * kHidden,
                                     .weights = layer.gemm(vt_part::kQkvWeights, vt_part::kQkvScales),
                                     .input = input,
                                     .output = output});
        if (!status) return status;
    }
    timer.lap(block_stat::kQkvMicroseconds);

    if (global) {
        plan_global_segments(w, state, first_chunk);
    } else {
        plan_frame_segments(w, state, first_chunk);
    }
    GateJob gate_job{w,
                     layer.part<float>(vt_part::kNorm1Gamma),
                     layer.part<float>(vt_part::kNorm1Beta),
                     layer.part<float>(block_part::kGateWeights),
                     layer.part<float>(block_part::kGateBias),
                     global && first_chunk};
    plan_gate_parts(w, gate_job.shared);
    status =
        runtime::parallel_for(session, runtime::kHvxThreads, w->gate_part_first[w->segments], sum_gate_part, &gate_job);
    if (!status) return status;
    status = runtime::parallel_for(session, runtime::kHvxThreads, w->segments, finish_gate, &gate_job);
    if (!status) return status;
    timer.lap(frames_stat::kGateMicroseconds);

    {
        attention::Segments segments;
        segments.count = w->segments;
        segments.first_tokens = w->segment_first;
        segments.token_counts = w->segment_tokens;
        segments.key_ranges = w->ranges;
        segments.key_range_first = w->range_first;
        segments.key_range_counts = w->range_counts;
        segments.output_scales = w->gates;
        const int capacity = kKvCacheFrames * state.patch_tiles;
        status = attention::run(session,
                                {.source = attention::Source::kTiles,
                                 .queries = w->layout_rows,
                                 .keys = w->layout_rows,
                                 .query_heads = kHeads,
                                 .kv_heads = kHeads,
                                 .head_dimensions = kHeadDimensions,
                                 .segments = &segments,
                                 .o = w->attention_output.get(),
                                 .tiles = {w->key_tiles.get(), w->value_tiles.get(), w->layout_rows / 32},
                                 .query_tiles = w->query_tiles.get(),
                                 .cache = {state.cache_keys[cache_layer], state.cache_values[cache_layer], capacity}});
        if (!status) return status;
        if (global && first_chunk) {
            SelfJob self{w, &state};
            status =
                runtime::parallel_for(session, runtime::kHvxThreads, w->frames * state.window, copy_value_rows, &self);
            if (!status) return status;
        }
    }
    timer.lap(block_stat::kAttentionMicroseconds);

    {
        gemm::Input input;
        input.form = gemm::InputForm::kRowsF16Scaled;
        input.rows_f16 = w->attention_output.get();
        input.row_map = w->token_rows.get();
        input.column_scale = layer.part<float>(vt_part::kOutputInverseScale);
        input.row_stride = kHidden;
        gemm::Output output;
        output.form = gemm::OutputForm::kRowsF32Accumulate;
        output.rows_f32 = w->blocks.x.get();
        output.bias = layer.part<float>(vt_part::kOutputBias);
        status = gemm::run(session, {.M = w->tokens,
                                     .K = kHidden,
                                     .N = kHidden,
                                     .weights = layer.gemm(vt_part::kOutputWeights, vt_part::kOutputScales),
                                     .input = input,
                                     .output = output});
        if (!status) return status;
    }
    timer.lap(block_stat::kOutputMicroseconds);

    CacheJob cache_job{w, &state, cache_layer};
    status = runtime::parallel_for(session, runtime::kHvxThreads, w->frames * kHeads, copy_to_cache, &cache_job);
    if (!status) return status;
    timer.lap(frames_stat::kKvCacheMicroseconds);

    return run_mlp(session, &w->blocks,
                   {layer.part<float>(vt_part::kNorm2Gamma), layer.part<float>(vt_part::kNorm2Beta),
                    layer.gemm(vt_part::kFc1Weights, vt_part::kFc1Scales), layer.part<float>(vt_part::kFc1Bias),
                    layer.gemm(vt_part::kFc2Weights, vt_part::kFc2Scales), layer.part<float>(vt_part::kFc2Bias),
                    layer.part<float>(vt_part::kFc2InverseScale)},
                   statistics);
}

// --- the DINOv2 blocks, one frame at a time, into x

runtime::Status run_dinov2(runtime::Session & session, State & state, Workspace * w, const FramesArguments & a,
                           const LayerWeights & tail) {
    vision_transformer::Workspace & d = state.dinov2;
    const int patches = state.patch_rows * state.patch_columns;
    const int dino_tokens = kDinov2Special + patches;
    runtime::Status status = vision_transformer::allocate_workspace(&d, dino_tokens, (dino_tokens + 31) / 32 * 32);
    if (!status) return status;
    status =
        vision_transformer::set_geometry(&d, 1, dino_tokens, state.patch_rows, state.patch_columns, kDinov2Special);
    if (!status) return status;
    int32_t block_statistics[block_stat::kCount] = {};
    for (int f = 0; f < a.frames; f++) {
        status = vision_transformer::embed(
            session, &d, tail.part<uint8_t>(tail_part::kPatchEmbedding),
            a.patches + static_cast<size_t>(f) * patches * protocol::horizonstream::kPatchInputs,
            protocol::horizonstream::kPatchInputs, a.positions, a.special_tokens);
        if (!status) return status;
        for (int block = 0; block < kDinov2Blocks; block++) {
            const runtime::Result<LayerWeights> layer = layer_in_model(session, a.blocks + block * kBlockReferences);
            if (!layer) return std::unexpected(layer.error());
            status = vision_transformer::run_block(session, *layer, BlockKind::kDinov2, &d, block_statistics);
            if (!status) return status;
        }
        status = vision_transformer::normalize_patch_tokens(session, &d, tail.part<float>(tail_part::kDinov2NormGamma),
                                                            tail.part<float>(tail_part::kDinov2NormBeta));
        if (!status) return status;
        // the readout token, the patch tokens, the window slots' pose tokens (pose_token[0] for the frame's own slot)
        float * x = w->blocks.x.get() + static_cast<size_t>(f) * state.frame_tokens * kHidden;
        memcpy(x, tail.part<float>(tail_part::kReadoutToken), kHidden * sizeof(float));
        memcpy(x + kHidden, d.x.get() + static_cast<size_t>(kDinov2Special) * kHidden,
               static_cast<size_t>(patches) * kHidden * sizeof(float));
        const float * pose_tokens = tail.part<float>(tail_part::kPoseTokens);
        for (int slot = 0; slot < state.window; slot++) {
            const bool own = a.first_chunk ? slot == f : slot == state.window - 1;
            memcpy(x + (static_cast<size_t>(state.patch_tokens) + slot * kPoseTokens) * kHidden,
                   pose_tokens + (own ? 0 : static_cast<size_t>(kPoseTokens) * kHidden),
                   static_cast<size_t>(kPoseTokens) * kHidden * sizeof(float));
        }
    }
    return {};
}

void build_rope_table(State * state) {
    for (int axis = 0; axis < kRopeAxes; axis++) {
        for (int p = 0; p < state->rope_table_positions; p++) {
            float * entry =
                state->rope_table.get() + (static_cast<size_t>(axis) * state->rope_table_positions + p) * 128;
            for (int half = 0; half < 2; half++) {
                float * cosines = entry + 64 * half;
                float * sines = cosines + 32;
                for (int pair = 0; pair < 16; pair++) {
                    const LanePair lanes = kLanePairs[half][pair];
                    float c = 1.0f;
                    float s = 0.0f;
                    if (lanes.axis == axis) {
                        const float frequency = 1.0f / powf(100.0f, static_cast<float>(2 * lanes.index) /
                                                                        static_cast<float>(kRotated[axis]));
                        const float angle = static_cast<float>(p) * frequency;
                        c = cosf(angle);
                        s = sinf(angle);
                    }
                    cosines[pair] = c;
                    cosines[pair + 16] = c;
                    sines[pair] = -s;
                    sines[pair + 16] = s;
                }
            }
        }
    }
}

}  // namespace

runtime::Status run_mlp(runtime::Session & session, vision_transformer::Workspace * w, const MlpWeights & mlp,
                        int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    runtime::Status status = vision_transformer::normalize(session, w, mlp.norm_gamma, mlp.norm_beta, 1e-5f, nullptr,
                                                           (w->tokens + 3) / 4 * 4);
    if (!status) return status;
    if (statistics != nullptr) timer.lap(block_stat::kNorm2Microseconds);

    for (int first = 0; first < w->tokens; first += kMlpChunkTokens) {
        const int rows = w->tokens - first < kMlpChunkTokens ? w->tokens - first : kMlpChunkTokens;
        {
            gemm::Input input;
            input.form = gemm::InputForm::kPrequantizedTiles;
            input.tiles = w->input_tiles.get() + static_cast<size_t>(first / 64) * (kHidden / 32) * 2048;
            input.tile_row_scales = w->input_row_scales.get() + first;
            gemm::Output output;
            output.form = gemm::OutputForm::kHandoverTiles;
            output.activation = gemm::Activation::kGeluErf;
            output.bias = mlp.fc1_bias;
            output.column_scale = mlp.fc2_inverse_scale;
            output.handover = &w->handover;
            status = gemm::run(
                session,
                {.M = rows, .K = kHidden, .N = kMlpHidden, .weights = mlp.fc1, .input = input, .output = output});
            if (!status) return status;
        }
        if (statistics != nullptr) timer.lap(block_stat::kFc1Microseconds);
        {
            gemm::Input input;
            input.form = gemm::InputForm::kHandoverTiles;
            input.handover = &w->handover;
            gemm::Output output;
            output.form = gemm::OutputForm::kRowsF32Accumulate;
            output.rows_f32 = w->x.get() + static_cast<size_t>(first) * kHidden;
            output.bias = mlp.fc2_bias;
            status = gemm::run(
                session,
                {.M = rows, .K = kMlpHidden, .N = kHidden, .weights = mlp.fc2, .input = input, .output = output});
            if (!status) return status;
        }
        if (statistics != nullptr) timer.lap(block_stat::kFc2Microseconds);
    }
    return {};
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
    state->patch_tokens = 1 + a.patch_rows * a.patch_columns;
    state->patch_tiles = (state->patch_tokens + 31) / 32;
    state->frames_seen = 0;
    state->window = 0;
    state->frames = 0;
    const size_t state_floats = static_cast<size_t>(kKeptOutputs) * kHeads * kHeadDimensions * kHeadDimensions;
    const size_t input_floats = static_cast<size_t>(kKeptOutputs) * (kKdaConvolutionTaps - 1) * kKdaProjections;
    if (!state->kda_states && !runtime::allocate(state->kda_states, state_floats)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    if (!state->kda_inputs && !runtime::allocate(state->kda_inputs, input_floats)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    memset(state->kda_states.get(), 0, state_floats * sizeof(float));
    memset(state->kda_inputs.get(), 0, input_floats * sizeof(float));

    // time positions up to rope_start + chunk frame + 1 <= 2 kTemporalPeriod - 1; rows and columns + 1
    int positions = 2 * protocol::horizonstream::kTemporalPeriod;
    if (a.patch_rows + 2 > positions) positions = a.patch_rows + 2;
    if (a.patch_columns + 2 > positions) positions = a.patch_columns + 2;
    state->rope_table_positions = positions;
    if (!runtime::allocate(state->rope_table, static_cast<size_t>(kRopeAxes) * positions * 128)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    build_rope_table(state);
    state->begun = true;
    return {};
}

runtime::Status run_frames(runtime::Session & session, const FramesArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    if (!state->begun || a.frames < 1 || a.frames > kMaximumFrames || (a.first_chunk && state->frames_seen != 0) ||
        (!a.first_chunk && (a.frames != 1 || state->window != kWindow)) || a.rope_start < 0 || a.chunk_frame < 0 ||
        a.rope_start + a.chunk_frame + a.frames >= state->rope_table_positions) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    if (a.first_chunk) {
        state->window = a.frames;
        state->frame_tokens = state->patch_tokens + state->window * kPoseTokens;
        state->frame_rows = state->patch_tiles * 32 + state->window * kPoseTokens;
    }
    const runtime::Result<LayerWeights> tail = layer_in_model(session, a.tail);
    if (!tail) return std::unexpected(tail.error());
    const uint32_t cache_bytes = protocol::horizonstream::kv_cache_bytes(state->patch_tiles);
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

    runtime::StageTimer workspace_timer(a.statistics);
    const std::unique_ptr<Workspace, WorkspaceDeleter> workspace(new_workspace());
    if (!workspace) return std::unexpected(runtime::Error::kNoMemory);
    Workspace * w = workspace.get();
    runtime::Status status = allocate_workspace(w, *state, a.frames);
    if (!status) return status;
    state->frames = 0;
    for (runtime::HeapArray<_Float16> & kept : state->kept) kept.reset();
    state->pose.reset();
    bool allocated = runtime::allocate(state->pose, static_cast<size_t>(a.frames) * state->window * kKeptWidth);
    for (runtime::HeapArray<_Float16> & kept : state->kept) {
        allocated =
            allocated && runtime::allocate(kept, static_cast<size_t>(a.frames) * state->patch_tokens * kKeptWidth);
    }
    if (!allocated) return std::unexpected(runtime::Error::kNoMemory);
    set_layout(w, *state, a.chunk_frame, a.rope_start);
    workspace_timer.lap(frames_stat::kWorkspaceMicroseconds);

    {
        runtime::StageTimer dinov2_timer(a.statistics);
        status = run_dinov2(session, *state, w, a, *tail);
        if (!status) return status;
        dinov2_timer.lap(frames_stat::kDinov2Microseconds);
    }

    if (a.chunk_frame == 0) {
        memset(state->readout_sum, 0, sizeof(state->readout_sum));
        state->readout_frames = 0;
    }
    for (int pair = 0; pair < kLayers; pair++) {
        int kept = -1;
        for (int k = 0; k < kKeptOutputs; k++) kept = kKeptLayers[k] == pair ? k : kept;
        for (int half = 0; half < 2; half++) {
            const int block = kDinov2Blocks + 2 * pair + half;
            const runtime::Result<LayerWeights> layer = layer_in_model(session, a.blocks + block * kBlockReferences);
            if (!layer) return std::unexpected(layer.error());
            if (half == 1 && kept >= 0) {
                const runtime::Result<LayerWeights> kda = layer_in_model(session, a.kda + kept * kKdaReferences);
                if (!kda) return std::unexpected(kda.error());
                status = run_kda_block(session, *state, &w->blocks, *kda, kept, a.statistics);
                if (!status) return status;
            }
            status =
                run_block(session, *state, w, *layer, half == 1, a.first_chunk, half * kLayers + pair, a.statistics);
            if (!status) return status;
            if (kept >= 0) {
                runtime::StageTimer keep_timer(a.statistics);
                KeepJob keep{w, state, kept, half};
                status = runtime::parallel_for(session, runtime::kHvxThreads, w->frames, keep_frame, &keep);
                if (!status) return status;
                if (kept == kKeptOutputs - 1 && half == 1) {
                    for (int f = 0; f < w->frames; f++) {
                        const float * readout = w->readout_frame.get() + static_cast<size_t>(f) * kKeptWidth;
                        for (int c = 0; c < kKeptWidth; c++) state->readout_sum[c] += readout[c];
                    }
                }
                keep_timer.lap(frames_stat::kKeptOutputsMicroseconds);
            }
        }
    }

    if (a.kept_outputs != nullptr) {
        const size_t values = static_cast<size_t>(a.frames) * state->patch_tokens * kKeptWidth;
        for (int k = 0; k < kKeptOutputs; k++) {
            memcpy(a.kept_outputs + k * values, state->kept[k].get(), values * sizeof(_Float16));
        }
    }
    state->frames = a.frames;
    state->first_chunk = a.first_chunk;
    state->readout_frames += a.frames;
    state->frames_seen += a.frames;
    call_timer.lap(frames_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::horizonstream
