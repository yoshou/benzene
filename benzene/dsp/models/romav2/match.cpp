#include <cstddef>
#include <cstdint>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/attention.h"
#include "dsp/kernels/conv_fp16.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/models/shared/dpt_head.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/models/shared/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace matcher_part = protocol::romav2::matcher_part;
namespace match_stat = protocol::romav2::match_stat;
namespace block_stat = protocol::block_stat;
namespace prediction_part = protocol::dpt_head::prediction_part;
namespace convolution = protocol::dpt_head::convolution;
namespace attention = kernels::attention;
namespace fp16_tile = kernels::fp16_tile;
namespace conv = kernels::conv_fp16;
using hvx::Vector;
using hvx::VectorPair;
using vision_transformer::kNarrowWidth;

constexpr float kMatcherEpsilon = 1e-6f;           // the ViT-B's LayerNorms
constexpr int kMatchTiles = rv::kMatchWidth / 32;  // the match attention's d tiles
constexpr int kTileVectors = fp16_tile::kVectors;  // vectors of a tile
constexpr size_t kTileHalfwords = fp16_tile::kBytes / 2;
constexpr int kPassBlocks = 16;        // key blocks per pass of the match attention
constexpr int kStatisticValues = 128;  // per query block: pass offsets, sums, running offsets, sums
constexpr int kCoarseScale = 4;        // the coarse warp's grid: 4 times the patch grid

int round_up(int value, int multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

// ---- buffers

runtime::Status allocate_match(State * state, int patches) {
    if (state->match_patches == patches && state->hidden_rows) return {};
    state->match_patches = 0;
    const size_t P = static_cast<size_t>(patches);
    const size_t rows = static_cast<size_t>(round_up(patches, 32));
    const size_t blocks = rows / 32;
    bool ok = true;
    ok &= runtime::allocate(state->matcher_rows, 2 * P * kNarrowWidth);
    ok &= runtime::allocate(state->matched, 2 * P * rv::kMatchWidth);
    ok &= static_cast<bool>(state->query_tiles = runtime::allocate_array<_Float16>(rows * rv::kMatchWidth, 4096));
    ok &= static_cast<bool>(state->key_tiles = runtime::allocate_array<_Float16>(rows * rv::kMatchWidth, 4096));
    ok &= static_cast<bool>(state->value_tiles = runtime::allocate_array<_Float16>(rows * rv::kMatchWidth, 4096));
    ok &= runtime::allocate(state->tile_rows, static_cast<size_t>(runtime::kHvxThreads) * 32 * rv::kMatchWidth);
    ok &= runtime::allocate(state->match_state, rows * rv::kMatchWidth + blocks * kStatisticValues);
    ok &= runtime::allocate(state->embedding, P * rv::kMatchWidth);
    ok &= runtime::allocate(state->dpt_tokens, 2 * P * rv::kDinov3Hidden);
    ok &= runtime::allocate(state->hidden_rows, 16 * P * 32);
    ok &= runtime::allocate(state->coarse, 16 * P * rv::kCoarseChannels);
    if (!ok) return std::unexpected(runtime::Error::kNoMemory);
    state->match_patches = patches;
    return {};
}

// ---- the ViT-B's final norm into fp16 rows (the output projector's input)

struct FinalNormJob {
    const float * x;
    const float * gamma;
    const float * beta;
    _Float16 * rows;
};

void final_norm_row(void * context, int token, int) {
    const auto * job = static_cast<const FinalNormJob *>(context);
    const auto * x = hvx::vectors(job->x + static_cast<size_t>(token) * kNarrowWidth);
    hvx::prefetch_to_l2(x + kNarrowWidth / 32, kNarrowWidth * 4, kNarrowWidth * 4, 1);
    Vector<float> y[kNarrowWidth / 32];
    kernels::layer_norm::normalize_row<kNarrowWidth / 32>(x, y, hvx::vectors(job->gamma), hvx::vectors(job->beta),
                                                          kMatcherEpsilon);
    auto * out = hvx::vectors(job->rows + static_cast<size_t>(token) * kNarrowWidth);
    for (int k = 0; k < kNarrowWidth / 64; k++) out[k] = to_float16(y[2 * k], y[2 * k + 1]);
}

// ---- the match attention's tiles: per 32-row block its rows (L2-normalized, times `factor`; or as they are) in fp16,
// then as Q^T (per block its 32 d tiles, transposed), K (per block its 32 d tiles of row lines) or V^T (per d tile its
// blocks, transposed)

enum class TileKind { kQueries, kKeys, kValues };

struct TileJob {
    const float * rows;  // [count][kMatchWidth]
    int count;
    bool normalize;
    float factor;
    TileKind kind;
    int blocks;  // V^T: the key blocks
    _Float16 * tiles;
    _Float16 * scratch;  // per thread 32 rows
};

void block_tiles(void * context, int block, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    _Float16 * rows = job->scratch + static_cast<size_t>(thread) * 32 * rv::kMatchWidth;
    for (int r = 0; r < 32; r++) {
        const int row = 32 * block + r;
        auto * out = hvx::vectors(rows + static_cast<size_t>(r) * rv::kMatchWidth);
        if (row >= job->count) {
            for (int k = 0; k < rv::kMatchWidth / 64; k++) out[k] = Vector<_Float16>::zero();
            continue;
        }
        const auto * in = hvx::vectors(job->rows + static_cast<size_t>(row) * rv::kMatchWidth);
        Vector<float> scale = Vector<float>::splat(job->factor);
        if (job->normalize) {
            Vector<float> squares = Vector<float>::zero();
            for (int k = 0; k < rv::kMatchWidth / 32; k++) squares = squares + in[k] * in[k];
            scale = scale * vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(squares));
        }
        for (int k = 0; k < rv::kMatchWidth / 64; k++) out[k] = to_float16(in[2 * k] * scale, in[2 * k + 1] * scale);
    }
    for (int chunk = 0; chunk < rv::kMatchWidth / 64; chunk++) {
        const _Float16 * chunk_rows = rows + 64 * chunk;
        if (job->kind == TileKind::kKeys) {
            auto * tiles =
                hvx::vectors(job->tiles + (static_cast<size_t>(block) * kMatchTiles + 2 * chunk) * kTileHalfwords);
            for (int line = 0; line < 16; line++) {
                const VectorPair<_Float16> lines = fp16_tile::lines_of_rows(
                    hvx::vectors(chunk_rows + static_cast<size_t>(2 * line) * rv::kMatchWidth)[0],
                    hvx::vectors(chunk_rows + static_cast<size_t>(2 * line + 1) * rv::kMatchWidth)[0]);
                tiles[line] = lines.low();
                tiles[kTileVectors + line] = lines.high();
            }
        } else if (job->kind == TileKind::kQueries) {
            auto * first =
                hvx::vectors(job->tiles + (static_cast<size_t>(block) * kMatchTiles + 2 * chunk) * kTileHalfwords);
            attention::transpose_row_block(chunk_rows, rv::kMatchWidth, first, first + kTileVectors);
        } else {
            auto * first =
                hvx::vectors(job->tiles + (static_cast<size_t>(2 * chunk) * job->blocks + block) * kTileHalfwords);
            attention::transpose_row_block(chunk_rows, rv::kMatchWidth, first,
                                           first + static_cast<size_t>(job->blocks) * kTileVectors);
        }
    }
}

// ---- the match attention: per pass of kPassBlocks key blocks (a segment of the frame's stream: its K tiles, then its
// V^T tiles, kPassBlocks tiles apart per d tile) every query block's scores, softmax and values; passes merged in f32

struct MatchAttentionArguments {
    const _Float16 * queries;  // Q^T [query blocks][kMatchTiles]
    float * state;             // running outputs [query rows][kMatchWidth], then per query block its statistics
    float * outputs;           // the match embedding [query_count][kMatchWidth]
    float score_scale;         // log2 e / temperature (the queries and keys are of unit length)
    int query_count;
    int query_blocks;
    int key_count;
    int pass;
    int passes;
};

struct MatchTiles {
    const _Float16 * keys;    // K [key blocks][kMatchTiles]
    const _Float16 * values;  // V^T [kMatchTiles][key blocks]
    int key_blocks;
};

struct MatchKeyValues : schedule::Stream {
    using Source = MatchTiles;
    static constexpr runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination;
    static int transfers(const Source &, int) { return 2; }
    static schedule::Transfer transfer(const Source & s, int pass, int part) {
        const int first = pass * kPassBlocks;
        const int blocks = s.key_blocks - first < kPassBlocks ? s.key_blocks - first : kPassBlocks;
        if (part == 0) {
            const auto bytes = static_cast<uint32_t>(static_cast<size_t>(blocks) * kMatchTiles * fp16_tile::kBytes);
            return {0, s.keys + static_cast<size_t>(first) * kMatchTiles * kTileHalfwords, bytes, 1, bytes, bytes};
        }
        return {static_cast<size_t>(kPassBlocks) * kMatchTiles * fp16_tile::kBytes,
                s.values + static_cast<size_t>(first) * kTileHalfwords,
                static_cast<uint32_t>(static_cast<size_t>(blocks) * fp16_tile::kBytes),
                static_cast<uint32_t>(kMatchTiles),
                static_cast<uint32_t>(static_cast<size_t>(kPassBlocks) * fp16_tile::kBytes),
                static_cast<uint32_t>(static_cast<size_t>(s.key_blocks) * fp16_tile::kBytes)};
    }
    static int segment(const MatchAttentionArguments & a, int) { return a.pass; }
};

struct MatchLayout {
    using Arguments = MatchAttentionArguments;
    static constexpr int kDTiles = kMatchTiles;
    struct Queries : fp16_tile::Buffer<kMatchTiles + 1> {};
    struct Scores : fp16_tile::Buffer<kPassBlocks> {};
    struct Probabilities : fp16_tile::Buffer<kPassBlocks + 1> {};
    struct Outputs : fp16_tile::Buffer<kMatchTiles> {};
    using KeyValues = MatchKeyValues;
    static attention::KeyRange keys(const Arguments & a, int) {
        int keys = a.key_count - 32 * kPassBlocks * a.pass;
        keys = keys < 32 * kPassBlocks ? keys : 32 * kPassBlocks;
        return {(keys + 31) / 32, keys, 0, 0};
    }
    static size_t value_offset(const Arguments &) {
        return static_cast<size_t>(kPassBlocks) * kMatchTiles * kTileVectors;
    }
    static int value_stride(const Arguments &) { return kPassBlocks; }
};

float * block_statistics(const MatchAttentionArguments & a, int block) {
    return a.state + static_cast<size_t>(a.query_blocks) * 32 * rv::kMatchWidth +
           static_cast<size_t>(block) * kStatisticValues;
}

struct MatchQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const MatchAttentionArguments & a, schedule::Unit unit, schedule::Out<MatchLayout::Queries> out) {
        const auto * tiles = hvx::vectors(a.queries + static_cast<size_t>(unit.index) * kMatchTiles * kTileHalfwords);
        for (int v = 0; v < kMatchTiles * kTileVectors; v++) out.data[v] = tiles[v];
        attention::write_output_block(out.data + kMatchTiles * kTileVectors, Vector<float>::splat(a.score_scale));
    }
};

struct MatchSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const MatchAttentionArguments & a, schedule::Unit unit, schedule::In<MatchLayout::Scores> in,
                    schedule::Out<MatchLayout::Probabilities> out) {
        const attention::KeyRange range = MatchLayout::keys(a, unit.index);
        if (a.passes == 1) {
            attention::softmax(in.data, out.data, range.keys);
            return;
        }
        Vector<float> statistics[2];
        attention::softmax(in.data, out.data, range.keys, statistics);
        float * s = block_statistics(a, unit.index);
        hvx::store(s, statistics[0]);
        hvx::store(s + 32, statistics[1]);
    }
};

// Per thread: a d-tile pair's 32 rows of 64 halfwords.
struct RowScratch : schedule::Scratch<Vector<_Float16>, 32> {};

// The block's rows: one pass written as f32 rows, passes merged in f32 (attention::merge_weights), the last written.
struct MatchRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const MatchAttentionArguments & a, schedule::Unit unit, schedule::In<MatchLayout::Outputs> in,
                    schedule::Local<RowScratch> scratch) {
        const int block = unit.index;
        const int valid = a.query_count - 32 * block < 32 ? a.query_count - 32 * block : 32;
        const bool first_pass = a.pass == 0;
        const bool last_pass = a.pass + 1 == a.passes;
        alignas(128) float weights[2][32];
        if (a.passes > 1) attention::merge_weights(block_statistics(a, block), first_pass, weights);
        auto * rows = reinterpret_cast<_Float16 *>(scratch.data);
        for (int chunk = 0; chunk < rv::kMatchWidth / 64; chunk++) {
            attention::untranspose_row_block(in.data + 2 * chunk * kTileVectors,
                                             in.data + (2 * chunk + 1) * kTileVectors, rows, 64);
            for (int r = 0; r < valid; r++) {
                const Vector<_Float16> row = hvx::vectors(rows + 64 * r)[0];
                const size_t at = static_cast<size_t>(32 * block + r) * rv::kMatchWidth + 64 * chunk;
                if (a.passes == 1) {
                    const VectorPair<float> values = to_float32(row);
                    auto * out = hvx::vectors(a.outputs + at);
                    out[0] = values.low();
                    out[1] = values.high();
                    continue;
                }
                const VectorPair<float> merged =
                    attention::merge_row(hvx::vectors(a.state + at), row, weights, r, first_pass);
                if (last_pass) {
                    auto * out = hvx::vectors(a.outputs + at);
                    out[0] = merged.low();
                    out[1] = merged.high();
                }
            }
        }
    }
};

using MatchSchedule = schedule::Pipeline<
    MatchAttentionArguments,
    schedule::Chain<schedule::Stage<MatchQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<attention::StreamedScores<MatchLayout>, schedule::OnDriver<0>, schedule::Ring<4>>,
                    schedule::Stage<MatchSoftmax, schedule::OnWorkers<1>, schedule::Ring<4>>,
                    schedule::Stage<attention::StreamedValues<MatchLayout>, schedule::OnDriver<1>, schedule::Ring<3>>,
                    schedule::Stage<MatchRows, schedule::OnWorkers<2>>>>;

// softmax_B(cos(m_A, m_B) / temperature) times B's Fourier embedding -> state->embedding.
runtime::Status match_embedding(runtime::Session & session, State * state, int patches, const float * fourier,
                                float temperature) {
    const int blocks = round_up(patches, 32) / 32;
    const float * m_A = state->matched.get();
    const float * m_B = m_A + static_cast<size_t>(patches) * rv::kMatchWidth;
    TileJob jobs[3] = {
        {m_A, patches, true, 1.0f, TileKind::kQueries, blocks, state->query_tiles.get(), state->tile_rows.get()},
        {m_B, patches, true, 1.0f, TileKind::kKeys, blocks, state->key_tiles.get(), state->tile_rows.get()},
        {fourier, patches, false, 1.0f, TileKind::kValues, blocks, state->value_tiles.get(), state->tile_rows.get()}};
    for (TileJob & job : jobs) {
        const runtime::Status status = runtime::parallel_for(session, runtime::kHvxThreads, blocks, block_tiles, &job);
        if (!status) return status;
    }

    const int passes = (blocks + kPassBlocks - 1) / kPassBlocks;
    const MatchTiles tiles{state->key_tiles.get(), state->value_tiles.get(), blocks};
    schedule::Frame<MatchKeyValues> frame(
        session,
        schedule::Slots<MatchKeyValues>{2, static_cast<size_t>(2) * kPassBlocks * kMatchTiles * fp16_tile::kBytes});
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    frame.start<MatchKeyValues>(tiles, passes);
    MatchAttentionArguments a{};
    a.queries = state->query_tiles.get();
    a.state = state->match_state.get();
    a.outputs = state->embedding.get();
    a.score_scale = 1.4426950408889634f / temperature;
    a.query_count = patches;
    a.query_blocks = blocks;
    a.key_count = patches;
    a.passes = passes;
    for (int pass = 0; pass < passes; pass++) {
        a.pass = pass;
        const runtime::Status status = MatchSchedule::run(frame, a, blocks);
        if (!status) return status;
    }
    return {};
}

// ---- the DPT head's inputs: A's block 11 features, and its block 17 features + m_A + the match embedding

struct DptTokensJob {
    const _Float16 * features;  // slot 0's [patches][kFeatureWidth]
    const float * m_A;
    const float * embedding;
    _Float16 * first;   // [patches][1024]
    _Float16 * second;  // [patches][1024]
};

void dpt_tokens(void * context, int patch, int) {
    const auto * job = static_cast<const DptTokensJob *>(context);
    const auto * features = hvx::vectors(job->features + static_cast<size_t>(patch) * rv::kFeatureWidth);
    const auto * m = hvx::vectors(job->m_A + static_cast<size_t>(patch) * rv::kMatchWidth);
    const auto * e = hvx::vectors(job->embedding + static_cast<size_t>(patch) * rv::kMatchWidth);
    auto * first = hvx::vectors(job->first + static_cast<size_t>(patch) * rv::kDinov3Hidden);
    auto * second = hvx::vectors(job->second + static_cast<size_t>(patch) * rv::kDinov3Hidden);
    for (int k = 0; k < rv::kDinov3Hidden / 64; k++) {
        first[k] = features[k];
        const VectorPair<float> f = to_float32(features[rv::kDinov3Hidden / 64 + k]);
        second[k] = to_float16(f.low() + m[2 * k] + e[2 * k], f.high() + m[2 * k + 1] + e[2 * k + 1]);
    }
}

// output_conv2.2 (32 -> kCoarseChannels, no activation) on 32 pixels: per channel the dot products of their rows (lane
// p: pixel p).
struct LastConvolutionJob {
    const float * hidden_rows;  // [pixels][32]
    const float * weights;      // [kCoarseChannels][32]
    const float * bias;
    float * out;  // [pixels][kCoarseChannels]
    int pixels;
};

template <int kBytes = 4, int kCount = 32>
[[gnu::always_inline]] inline Vector<float> lane_sums(Vector<float> (&v)[32]) {
    if constexpr (kCount == 1) {
        return v[0];
    } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < kCount / 2; k++) {
            const VectorPair<float> pair = hvx::interleave_chunks<kBytes>(v[2 * k + 1], v[2 * k]);
            v[k] = pair.low() + pair.high();
        }
        return lane_sums<2 * kBytes, kCount / 2>(v);
    }
}

void last_convolution(void * context, int item, int) {
    const auto * job = static_cast<const LastConvolutionJob *>(context);
    const int first = 32 * item;
    const int pixels = job->pixels - first < 32 ? job->pixels - first : 32;
    const auto * hidden = hvx::vectors(job->hidden_rows + static_cast<size_t>(first) * 32);
    alignas(128) float values[rv::kCoarseChannels][32];
    for (int o = 0; o < rv::kCoarseChannels; o++) {
        const Vector<float> weights = hvx::load(job->weights + 32 * o);
        Vector<float> products[32];
#pragma clang loop unroll(full)
        for (int p = 0; p < 32; p++) products[p] = hidden[p < pixels ? p : 0] * weights;
        hvx::store(values[o], lane_sums(products) + job->bias[o]);
    }
    float * out = job->out + static_cast<size_t>(first) * rv::kCoarseChannels;
    for (int p = 0; p < pixels; p++) {
        for (int o = 0; o < rv::kCoarseChannels; o++) out[p * rv::kCoarseChannels + o] = values[o][p];
    }
}

struct HalfRowsJob {
    const float * rows;  // [count][kMatchWidth]
    _Float16 * out;
};

void half_row(void * context, int row, int) {
    const auto * job = static_cast<const HalfRowsJob *>(context);
    const auto * in = hvx::vectors(job->rows + static_cast<size_t>(row) * rv::kMatchWidth);
    auto * out = hvx::vectors(job->out + static_cast<size_t>(row) * rv::kMatchWidth);
    for (int k = 0; k < rv::kMatchWidth / 64; k++) out[k] = to_float16(in[2 * k], in[2 * k + 1]);
}

}  // namespace

runtime::Status run_match(runtime::Session & session, const MatchArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    if (a.rope_table == nullptr || a.fourier == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    if (!state->filled[0] || !state->filled[1]) return std::unexpected(runtime::Error::kBadParameter);
    state->coarse_ready = false;
    const int patch_rows = state->patch_rows;
    const int patch_columns = state->patch_columns;
    const int patches = patch_rows * patch_columns;
    if (a.rope_values != rv::rope_table_values(patch_rows, patch_columns) ||
        a.fourier_values != patches * rv::kMatchWidth ||
        (a.coarse != nullptr && a.coarse_values != 16 * patches * rv::kCoarseChannels) ||
        (a.matched != nullptr && a.matched_values != 2 * patches * rv::kMatchWidth)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const runtime::Result<LayerWeights> matcher = layer_in_model(session, a.references);
    if (!matcher) return std::unexpected(matcher.error());
    const int32_t * block_references = a.references + protocol::blob_references(matcher_part::kCount);
    LayerWeights blocks[rv::kMatcherBlocks];
    for (int block = 0; block < rv::kMatcherBlocks; block++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, block_references + block * rv::kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        blocks[block] = *layer;
    }
    dpt_head::HeadWeights head{};
    if (const runtime::Status loaded =
            dpt_head::load_head(session, block_references + rv::kMatcherBlocks * rv::kBlockReferences, &head);
        !loaded) {
        return loaded;
    }

    runtime::StageTimer workspace_timer(a.statistics);
    vision_transformer::Workspace & w = state->matcher;
    const int layout_rows = 2 * round_up(patches, 32);
    runtime::Status status = vision_transformer::allocate_workspace(&w, 2 * patches, layout_rows, kNarrowWidth);
    if (!status) return status;
    status = vision_transformer::set_geometry(&w, 2, patches, patch_rows, patch_columns, 0);
    if (!status) return status;
    status = set_positions(state, w);
    if (!status) return status;
    status = allocate_match(state, patches);
    if (!status) return status;
    workspace_timer.lap(match_stat::kWorkspaceMicroseconds);

    {
        runtime::StageTimer timer(a.statistics);
        status = vision_transformer::linear<rv::kFeatureWidth, kNarrowWidth, false>(
            session, w.row_scales.get(), state->features.get(), 2 * patches,
            matcher->part<float>(matcher_part::kProjectorInverseScale),
            {matcher->part<uint8_t>(matcher_part::kProjectorWeights),
             matcher->part<float>(matcher_part::kProjectorScales)},
            matcher->part<float>(matcher_part::kProjectorBias), w.x.get());
        if (!status) return status;
        timer.lap(match_stat::kProjectorMicroseconds);
    }

    const vision_transformer::Rope rope{2, state->positions.get(), a.rope_table, 1 + patch_rows + patch_columns};
    for (int block = 0; block < rv::kMatcherBlocks; block++) {
        const bool within = block % 2 == 1;  // within each image, with RoPE; even blocks over both images
        runtime::StageTimer timer(a.statistics);
        status = vision_transformer::qkv(session, blocks[block], &w, within ? w.frame_rows.get() : w.global_rows.get(),
                                         within ? w.frame_layout_rows : w.global_layout_rows, nullptr,
                                         within ? rope : vision_transformer::Rope{}, kMatcherEpsilon);
        if (!status) return status;
        timer.lap(block_stat::kQkvMicroseconds);
        status =
            within ? vision_transformer::attend(session, &w, w.frame_layout_rows, w.padded_frame_tokens / 32,
                                                w.tokens_per_frame)
                   : vision_transformer::attend(session, &w, w.global_layout_rows, w.global_layout_rows / 32, w.tokens);
        if (!status) return status;
        timer.lap(block_stat::kAttentionMicroseconds);
        status = vision_transformer::project(session, blocks[block], &w, within ? w.token_frame_rows.get() : nullptr);
        if (!status) return status;
        timer.lap(block_stat::kOutputMicroseconds);
        status = vision_transformer::run_mlp(session, &w, vision_transformer::mlp_weights(blocks[block]),
                                             kMatcherEpsilon, a.statistics);
        if (!status) return status;
    }

    {
        runtime::StageTimer timer(a.statistics);
        FinalNormJob job{w.x.get(), matcher->part<float>(matcher_part::kNormGamma),
                         matcher->part<float>(matcher_part::kNormBeta), state->matcher_rows.get()};
        status = runtime::parallel_for(session, runtime::kHvxThreads, 2 * patches, final_norm_row, &job);
        if (!status) return status;
        status = vision_transformer::linear<kNarrowWidth, rv::kMatchWidth, false>(
            session, w.row_scales.get(), state->matcher_rows.get(), 2 * patches,
            matcher->part<float>(matcher_part::kOutputInverseScale),
            {matcher->part<uint8_t>(matcher_part::kOutputWeights), matcher->part<float>(matcher_part::kOutputScales)},
            matcher->part<float>(matcher_part::kOutputBias), state->matched.get());
        if (!status) return status;
        timer.lap(match_stat::kOutputMicroseconds);
    }

    {
        runtime::StageTimer timer(a.statistics);
        status =
            match_embedding(session, state, patches, a.fourier, matcher->part<float>(matcher_part::kTemperature)[0]);
        if (!status) return status;
        DptTokensJob job{state->features.get(), state->matched.get(), state->embedding.get(), state->dpt_tokens.get(),
                         state->dpt_tokens.get() + static_cast<size_t>(patches) * rv::kDinov3Hidden};
        status = runtime::parallel_for(session, runtime::kHvxThreads, patches, dpt_tokens, &job);
        if (!status) return status;
        timer.lap(match_stat::kMatchEmbeddingMicroseconds);
    }

    {
        runtime::StageTimer timer(a.statistics);
        int32_t * dpt_statistics = a.statistics + match_stat::kDptStatistics;
        const runtime::Result<dpt_head::Workspace *> workspace =
            dpt_head::session_workspace(session, patch_rows, patch_columns, rv::kPatchSize, nullptr);
        if (!workspace) return std::unexpected(workspace.error());
        dpt_head::Workspace * dpt = *workspace;
        const _Float16 * first = state->dpt_tokens.get();
        const _Float16 * second = first + static_cast<size_t>(patches) * rv::kDinov3Hidden;
        const _Float16 * kept[dpt_head::kKeptOutputs] = {first, first, second, second};
        const LayerWeights & misc = head.parts[convolution::kCount];
        status = dpt_head::run_trunk(session, head, dpt, kept, 0, misc.part<float>(prediction_part::kNormGamma),
                                     misc.part<float>(prediction_part::kNormBeta), dpt_statistics, rv::kDinov3Hidden);
        if (!status) return status;
        const int rows = kCoarseScale * patch_rows;
        const int columns = kCoarseScale * patch_columns;
        status = dpt_head::resample_head_features(session, dpt, rows, columns);
        if (!status) return status;
        status = conv::run<conv::Shape<dpt_head::kHeadFeatures, 3, 3, 1, 32, 8>, conv::ToF32Relu>(
            session, {dpt->image_features.get(), rows, columns, dpt_head::kHeadFeatures}, rows, columns,
            dpt_head::convolution_weights(head, convolution::kOutputConv2), {state->hidden_rows.get()});
        if (!status) return status;
        LastConvolutionJob job{state->hidden_rows.get(), misc.part<float>(prediction_part::kLastConvWeights),
                               misc.part<float>(prediction_part::kLastConvBias), state->coarse.get(), rows * columns};
        status =
            runtime::parallel_for(session, runtime::kHvxThreads, (rows * columns + 31) / 32, last_convolution, &job);
        if (!status) return status;
        timer.lap(match_stat::kDptMicroseconds);
    }
    state->coarse_ready = true;

    if (a.coarse != nullptr) {
        status = runtime::copy_memory(session, a.coarse, state->coarse.get(),
                                      static_cast<size_t>(16) * patches * rv::kCoarseChannels * sizeof(float));
        if (!status) return status;
    }
    if (a.matched != nullptr) {  // m_A, m_B as fp16 rows (the check's view of the matcher)
        HalfRowsJob job{state->matched.get(), a.matched};
        status = runtime::parallel_for(session, runtime::kHvxThreads, 2 * patches, half_row, &job);
        if (!status) return status;
    }
    call_timer.lap(match_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::romav2
