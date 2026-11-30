#include "dsp/models/shared/camera_head.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dsp/hvx/vector.h"
#include "dsp/kernels/attention.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/kernels/gelu.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/kernels/w8a8.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/int8_scale_table.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "benzene/protocol.h"

namespace benzene::models::camera_head {
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace camera_part = protocol::camera_head::camera_part;
namespace camera_stat = protocol::camera_head::stat;
namespace attention = kernels::attention;
namespace fp16_tile = kernels::fp16_tile;
namespace gelu = kernels::gelu;
namespace w8a8 = kernels::w8a8;
using hvx::Vector;
using protocol::camera_head::kHidden;
using protocol::camera_head::kPoseValues;
using Words = attention::Words;

constexpr int kMlpHidden = 8192;
constexpr int kHeads = 16;
constexpr int kHeadDimensions = 128;
constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kTrunkBlocks = protocol::camera_head::kTrunkBlocks;
constexpr int kTrunkBlockReferences = protocol::blob_references(block_part::kCount);
constexpr int kBranchHidden = 1024;
constexpr int kMaximumBlocks = kMaximumTokens / 32;  // the query / key blocks of a group
constexpr size_t kTileHalfwords = 1024;
constexpr size_t kAttentionStreamBytes = size_t{1} << 21;  // a run's resident K (V^T) tiles
constexpr size_t kGatherVectors = 8;                       // per thread, VTCM

template <size_t kVectors>
using HalfTiles = schedule::Buffer<Vector<_Float16>, kVectors>;

// The GELU table's copy, built once per session.
struct GeluState {
    runtime::HeapArray<Vector<_Float16>> table;
};

// An attention unit: a head's queries [first, first + count) of a group against the group's first `keys` tokens.
struct AttentionUnit {
    int16_t head;
    int16_t group;
    int16_t first;
    int16_t count;
    int16_t keys;
};

struct Workspace {
    int tokens;
    int groups;
    int group_tokens;
    int key_blocks;  // per group
    bool first_window_mask;
    const runtime::Int8Scale * int8_scales;
    const _Float16 * gelu_table;        // VTCM
    Vector<_Float16> * gather_vectors;  // VTCM, kGatherVectors per thread
    runtime::HeapArray<float> normalized_tokens;
    runtime::HeapArray<float> x;
    runtime::HeapArray<float> values;      // a GEMM's f32 rows
    runtime::HeapArray<_Float16> rows;     // fp16 rows: the attention's output, the hidden activations
    runtime::HeapArray<_Float16> scratch;  // per thread a quad of fp16 rows
    runtime::HeapArray<uint8_t> tiles;     // the next GEMM's activation tiles
    runtime::HeapArray<float> row_scales;
    runtime::HeapArray<_Float16> key_tiles;    // per head and group its key blocks' d tiles
    runtime::HeapArray<_Float16> value_tiles;  // per head and group per d tile its key blocks
    runtime::HeapArray<AttentionUnit> units;
};

// ---- the GEMMs: few rows (the workspace's activation tiles) against a weight stream, into f32 rows

struct GemmArguments {
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    const uint8_t * tiles;
    const float * row_scales;
    int rows;
    float * y;
    int stride;
    bool accumulate;
};

template <int kKValue, int kNValue, int kGroupValue>
struct Gemm {
    using Arguments = GemmArguments;
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    static constexpr int kGroup = kGroupValue;
    static constexpr int kRowBlocks = kMaximumTokens / 64;
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    static const uint8_t * tiles(const Arguments & a) { return a.tiles; }
    static const float * row_scales(const Arguments & a) { return a.row_scales; }
    static int rows(const Arguments & a) { return a.rows; }
    static const float * column_scales(const Arguments & a) { return a.column_scales; }
    static const float * bias(const Arguments & a) { return a.bias; }
    static void write(const Arguments & a, int row, int column, Vector<float> v) {
        Vector<float> & out = hvx::vectors(a.y + static_cast<size_t>(row) * a.stride + column)[0];
        out = a.accumulate ? out + v : v;
    }
};

// y = the activation tiles times the stream (+= with `accumulate`), f32 rows kN apart.
template <int kK, int kN, int kGroup>
runtime::Status run_gemm(runtime::Session & session, Workspace * w, const uint8_t * stream, const float * column_scales,
                         const float * bias, float * y, bool accumulate) {
    runtime::flush_data_cache();  // the resident tiles come by DMA from DDR
    const GemmArguments a{stream, column_scales, bias, w->tiles.get(), w->row_scales.get(), w->tokens, y,
                          kN,     accumulate};
    return w8a8::run_groups<Gemm<kK, kN, kGroup>>(session, a);
}

// ---- the GEMMs' activation tiles, per quad of rows (padding rows: code 128, scale 0)

struct TileJob {
    Workspace * w;
    const float * x;       // f32 rows
    const _Float16 * f16;  // or fp16 rows
    const float * gamma;   // LayerNorm of the f32 rows (gamma nullptr: none)
    const float * beta;
    float epsilon;
    const float * scale;  // the fp16 rows times fp16(scale) per column (nullptr: none)
};

// The quad's rows (valid ones first) as fp16 into the thread's scratch, then quantized into the tiles.
template <int kK>
void quantize_scratch(Workspace * w, int quad, int rows, Vector<_Float16> * scratch) {
    const Vector<_Float16> * quad_rows[4];
    for (int r = 0; r < 4; r++) quad_rows[r] = scratch + r * (kK / 64);
    float scales[4];
    w8a8::quantize_quad<kK>(
        quad_rows, rows, w->int8_scales,
        hvx::vectors(w->tiles.get() + static_cast<size_t>(quad / 16) * (kK / 32) * w8a8::kTileBytes) + quad % 16,
        scales);
    for (int r = 0; r < 4; r++) w->row_scales[4 * quad + r] = scales[r];
}

inline int quad_rows(const Workspace * w, int quad) {
    const int rows = w->tokens - 4 * quad;
    return rows < 4 ? rows : 4;
}

inline Vector<_Float16> * thread_scratch(const Workspace * w, int thread) {
    return hvx::vectors(w->scratch.get() + static_cast<size_t>(thread) * 4 * kMlpHidden);
}

// LayerNorm (two passes, as kernels/layer_norm.h) of kHidden-wide f32 rows into fp16.
void norm_quad(void * context, int quad, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    Workspace * w = job->w;
    const int rows = quad_rows(w, quad);
    Vector<_Float16> * scratch = thread_scratch(w, thread);
    const Vector<float> * inputs[4];
    Vector<_Float16> * outputs[4];
    for (int r = 0; r < 4; r++) {
        inputs[r] = hvx::vectors(job->x + static_cast<size_t>(r < rows ? 4 * quad + r : 4 * quad) * kHidden);
        outputs[r] = scratch + r * (kHidden / 64);
    }
    w8a8::normalize_quad<kHidden>(inputs, hvx::vectors(job->gamma), hvx::vectors(job->beta), job->epsilon, outputs);
    quantize_scratch<kHidden>(w, quad, rows, scratch);
}

// kHidden-wide f32 rows into fp16.
void convert_quad(void * context, int quad, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    Workspace * w = job->w;
    const int rows = quad_rows(w, quad);
    Vector<_Float16> * scratch = thread_scratch(w, thread);
    for (int r = 0; r < rows; r++) {
        const Vector<float> * in = hvx::vectors(job->x + static_cast<size_t>(4 * quad + r) * kHidden);
        for (int v = 0; v < kHidden / 64; v++) scratch[r * (kHidden / 64) + v] = to_float16(in[2 * v], in[2 * v + 1]);
    }
    quantize_scratch<kHidden>(w, quad, rows, scratch);
}

// kHidden-wide fp16 rows times fp16(scale).
void scaled_quad(void * context, int quad, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    Workspace * w = job->w;
    const int rows = quad_rows(w, quad);
    Vector<_Float16> * scratch = thread_scratch(w, thread);
    for (int r = 0; r < rows; r++) {
        const Vector<_Float16> * in = hvx::vectors(job->f16 + static_cast<size_t>(4 * quad + r) * kHidden);
        for (int v = 0; v < kHidden / 64; v++) {
            scratch[r * (kHidden / 64) + v] =
                in[v] * to_float16(hvx::load(job->scale + 64 * v), hvx::load(job->scale + 64 * v + 32));
        }
    }
    quantize_scratch<kHidden>(w, quad, rows, scratch);
}

// GELU (the table) of kK-wide f32 rows into fp16, times fp16(scale) (nullptr: none): into the activation tiles
// (`quantize`) or as fp16 rows (w->rows).
template <int kK, bool kQuantize>
void gelu_quad(void * context, int quad, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    Workspace * w = job->w;
    const int rows = quad_rows(w, quad);
    Vector<_Float16> * scratch = thread_scratch(w, thread);
    Vector<_Float16> * gathered = w->gather_vectors + static_cast<size_t>(thread) * kGatherVectors;
    for (int v = 0; v < kK / 64; v++) {
        Vector<_Float16> x[4];
        for (int r = 0; r < rows; r++) {
            const Vector<float> * in = hvx::vectors(job->x + static_cast<size_t>(4 * quad + r) * kK);
            x[r] = to_float16(in[2 * v], in[2 * v + 1]);
            gelu::gather(w->gelu_table, x[r], gathered + r);
        }
        const Vector<_Float16> scale =
            job->scale != nullptr ? to_float16(hvx::load(job->scale + 64 * v), hvx::load(job->scale + 64 * v + 32))
                                  : Vector<_Float16>::splat(1.0f);
        for (int r = 0; r < rows; r++) {
            const Vector<_Float16> y = gathered[r] + max(x[r], Vector<_Float16>::zero());
            Vector<_Float16> & out = kQuantize
                                         ? scratch[r * (kK / 64) + v]
                                         : hvx::vectors(w->rows.get() + static_cast<size_t>(4 * quad + r) * kK)[v];
            out = job->scale != nullptr ? y * scale : y;
        }
    }
    if constexpr (kQuantize) quantize_scratch<kK>(w, quad, rows, scratch);
}

runtime::Status prepare(runtime::Session & session, const Workspace * w, runtime::ItemFunction quad,
                        const TileJob & job) {
    return runtime::parallel_for(session, runtime::kHvxThreads, (w->tokens + 3) / 4, quad, const_cast<TileJob *>(&job));
}

// ---- attention within the groups: per head and group the K / V^T tiles (resident), per unit its queries' Q^T, the
// scores, softmax and values (kernels/attention.h), the output rows (fp16)

struct AttentionArguments {
    const Workspace * w;
    const float * qkv;  // [tokens][3 kHidden]
    int first_head;     // of the run
    int heads;
    int first_unit;
};

inline size_t head_group(const AttentionArguments & a, int head, int group) {
    return static_cast<size_t>(head - a.first_head) * a.w->groups + group;
}

struct AttentionLayout {
    using Arguments = AttentionArguments;
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : HalfTiles<static_cast<size_t>(kHeadTiles + 1) * 16> {};
    struct Scores : HalfTiles<static_cast<size_t>(kMaximumBlocks) * 16> {};
    struct Probabilities : HalfTiles<static_cast<size_t>(kMaximumBlocks + 1) * 16> {};
    struct Outputs : HalfTiles<static_cast<size_t>(kHeadTiles) * 16> {};
    static uint32_t stream_bytes(const Arguments & a) {
        return static_cast<uint32_t>(static_cast<size_t>(a.heads) * a.w->groups * a.w->key_blocks * kHeadTiles *
                                     fp16_tile::kBytes);
    }
    struct KeyTiles : schedule::Weights<kAttentionStreamBytes> {
        static const uint8_t * source(const Arguments & a) {
            return reinterpret_cast<const uint8_t *>(a.w->key_tiles.get() + static_cast<size_t>(a.first_head) *
                                                                                a.w->groups * a.w->key_blocks *
                                                                                kHeadTiles * kTileHalfwords);
        }
        static uint32_t bytes(const Arguments & a) { return stream_bytes(a); }
    };
    struct ValueTiles : schedule::Weights<kAttentionStreamBytes> {
        static const uint8_t * source(const Arguments & a) {
            return reinterpret_cast<const uint8_t *>(a.w->value_tiles.get() + static_cast<size_t>(a.first_head) *
                                                                                  a.w->groups * a.w->key_blocks *
                                                                                  kHeadTiles * kTileHalfwords);
        }
        static uint32_t bytes(const Arguments & a) { return stream_bytes(a); }
    };
    static attention::KeyRange keys(const Arguments & a, int unit) {
        const AttentionUnit & u = a.w->units[a.first_unit + unit];
        const size_t tiles = head_group(a, u.head, u.group) * a.w->key_blocks * kHeadTiles;
        return {(u.keys + 31) / 32, u.keys, tiles, tiles};
    }
    static int value_stride(const Arguments & a) { return a.w->key_blocks; }
};

// The unit's queries (f32) as Q^T tiles, then the scores' output block (scale log2(e) / sqrt(d)).
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const AttentionArguments & a, schedule::Unit unit, schedule::Out<AttentionLayout::Queries> out) {
        const AttentionUnit & u = a.w->units[a.first_unit + unit.index];
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            for (int r = 0; r < 32; r++) {
                if (r >= u.count) {
                    rows[r] = Words::zero();
                    continue;
                }
                const float * q = a.qkv + static_cast<size_t>(u.group * a.w->group_tokens + u.first + r) * 3 * kHidden +
                                  u.head * kHeadDimensions + 64 * half;
                rows[r] = hvx::reinterpret<uint32_t>(to_float16(hvx::load(q), hvx::load(q + 32)));
            }
            attention::transpose_rows(rows, out.data + 2 * half * 16, out.data + (2 * half + 1) * 16);
        }
        attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

// The unit's output rows (fp16) at their head's columns.
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const AttentionArguments & a, schedule::Unit unit, schedule::In<AttentionLayout::Outputs> in) {
        const AttentionUnit & u = a.w->units[a.first_unit + unit.index];
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            attention::untranspose_rows(in.data + 2 * half * 16, in.data + (2 * half + 1) * 16, rows);
            for (int r = 0; r < u.count; r++) {
                hvx::vectors(a.w->rows.get() +
                             static_cast<size_t>(u.group * a.w->group_tokens + u.first + r) * kHidden +
                             u.head * kHeadDimensions + 64 * half)[0] = hvx::reinterpret<_Float16>(rows[r]);
            }
        }
    }
};

using AttentionSchedule = schedule::Pipeline<
    AttentionArguments,
    schedule::Chain<
        schedule::Stage<LoadQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::ResidentScores<AttentionLayout>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<attention::Softmax<AttentionLayout>, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<attention::ResidentValues<AttentionLayout>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteRows, schedule::OnWorkers<2>>>>;

struct KeyValueJob {
    Workspace * w;
    const float * qkv;
};

// Head `item / groups`, group `item % groups`: its keys as K tiles (rows), its values as V^T tiles, padding keys zero.
void key_value_tiles(void * context, int item, int) {
    const auto * job = static_cast<const KeyValueJob *>(context);
    Workspace * w = job->w;
    const int head = item / w->groups;
    const int group = item % w->groups;
    const size_t first_tile = static_cast<size_t>(item) * w->key_blocks * kHeadTiles;
    for (int block = 0; block < w->key_blocks; block++) {
        for (int half = 0; half < 2; half++) {
            Words keys[32];
            Words values[32];
            for (int r = 0; r < 32; r++) {
                const int token = 32 * block + r;
                if (token >= w->group_tokens) {
                    keys[r] = Words::zero();
                    values[r] = Words::zero();
                    continue;
                }
                const float * row = job->qkv + static_cast<size_t>(group * w->group_tokens + token) * 3 * kHidden +
                                    head * kHeadDimensions + 64 * half;
                keys[r] =
                    hvx::reinterpret<uint32_t>(to_float16(hvx::load(row + kHidden), hvx::load(row + kHidden + 32)));
                values[r] = hvx::reinterpret<uint32_t>(
                    to_float16(hvx::load(row + 2 * kHidden), hvx::load(row + 2 * kHidden + 32)));
            }
            Vector<_Float16> * key_tiles =
                hvx::vectors(w->key_tiles.get() +
                             (first_tile + static_cast<size_t>(block) * kHeadTiles + 2 * half) * kTileHalfwords);
            for (int line = 0; line < 16; line++) {
                const hvx::VectorPair<_Float16> lines = fp16_tile::lines_of_rows(
                    hvx::reinterpret<_Float16>(keys[2 * line]), hvx::reinterpret<_Float16>(keys[2 * line + 1]));
                key_tiles[line] = lines.low();
                key_tiles[16 + line] = lines.high();
            }
            _Float16 * value_tiles = w->value_tiles.get() + first_tile * kTileHalfwords;
            attention::transpose_rows(
                values,
                hvx::vectors(value_tiles + (static_cast<size_t>(2 * half) * w->key_blocks + block) * kTileHalfwords),
                hvx::vectors(value_tiles +
                             (static_cast<size_t>(2 * half + 1) * w->key_blocks + block) * kTileHalfwords));
        }
    }
}

// The units of heads [first_head, first_head + heads): per head and group its query blocks against the group, or with
// the first window's mask a group's queries q <= g against its tokens 0 .. g and the later ones against token 0.
int attention_units(Workspace * w, int first_head, int heads) {
    int count = 0;
    for (int head = first_head; head < first_head + heads; head++) {
        for (int group = 0; group < w->groups; group++) {
            const auto add = [&](int first, int queries, int keys) {
                if (queries > 0) {
                    w->units[count++] = {static_cast<int16_t>(head), static_cast<int16_t>(group),
                                         static_cast<int16_t>(first), static_cast<int16_t>(queries),
                                         static_cast<int16_t>(keys)};
                }
            };
            if (w->first_window_mask) {
                const int seeing = group + 1 < w->group_tokens ? group + 1 : w->group_tokens;
                add(0, seeing, seeing);
                add(seeing, w->group_tokens - seeing, 1);
                continue;
            }
            for (int first = 0; first < w->group_tokens; first += 32) {
                add(first, w->group_tokens - first < 32 ? w->group_tokens - first : 32, w->group_tokens);
            }
        }
    }
    return count;
}

// The attention of the qkv rows into w->rows (fp16, head-major columns).
runtime::Status attend(runtime::Session & session, Workspace * w, const float * qkv) {
    KeyValueJob job{w, qkv};
    runtime::Status status =
        runtime::parallel_for(session, runtime::kHvxThreads, kHeads * w->groups, key_value_tiles, &job);
    if (!status) return status;
    runtime::flush_data_cache();  // the resident tiles come by DMA from DDR

    const size_t head_bytes = static_cast<size_t>(w->groups) * w->key_blocks * kHeadTiles * fp16_tile::kBytes;
    int heads = static_cast<int>(kAttentionStreamBytes / head_bytes);
    const int units_per_head = (w->first_window_mask ? 2 : w->key_blocks) * w->groups;
    if (heads * units_per_head > schedule::kMaximumUnits) heads = schedule::kMaximumUnits / units_per_head;
    if (heads < 1) return std::unexpected(runtime::Error::kBadParameter);
    heads = heads < kHeads ? heads : kHeads;
    for (int first = 0; first < kHeads; first += heads) {
        const int count = kHeads - first < heads ? kHeads - first : heads;
        const AttentionArguments a{w, qkv, first, count, 0};
        status = AttentionSchedule::run(session, a, attention_units(w, first, count));
        if (!status) return status;
    }
    return {};
}

// ---- the head

runtime::Status run_trunk_block(runtime::Session & session, const LayerWeights & layer, Workspace * w) {
    float * values = w->values.get();
    TileJob norm1{w,
                  w->x.get(),
                  nullptr,
                  layer.part<float>(block_part::kNorm1Gamma),
                  layer.part<float>(block_part::kNorm1Beta),
                  1e-5f,
                  nullptr};
    runtime::Status status = prepare(session, w, norm_quad, norm1);
    if (!status) return status;
    status = run_gemm<kHidden, 3 * kHidden, 8>(session, w, layer.part<uint8_t>(block_part::kQkvWeights),
                                               layer.part<float>(block_part::kQkvScales),
                                               layer.part<float>(block_part::kQkvBias), values, false);
    if (!status) return status;

    status = attend(session, w, values);
    if (!status) return status;
    TileJob scaled{
        w, nullptr, w->rows.get(), nullptr, nullptr, 0.0f, layer.part<float>(block_part::kOutputInverseScale)};
    status = prepare(session, w, scaled_quad, scaled);
    if (!status) return status;
    status = run_gemm<kHidden, kHidden, 2>(session, w, layer.part<uint8_t>(block_part::kOutputWeights),
                                           layer.part<float>(block_part::kOutputScales),
                                           layer.part<float>(block_part::kOutputBias), w->x.get(), true);
    if (!status) return status;

    TileJob norm2{w,
                  w->x.get(),
                  nullptr,
                  layer.part<float>(block_part::kNorm2Gamma),
                  layer.part<float>(block_part::kNorm2Beta),
                  1e-5f,
                  nullptr};
    status = prepare(session, w, norm_quad, norm2);
    if (!status) return status;
    status = run_gemm<kHidden, kMlpHidden, 8>(session, w, layer.part<uint8_t>(block_part::kFc1Weights),
                                              layer.part<float>(block_part::kFc1Scales),
                                              layer.part<float>(block_part::kFc1Bias), values, false);
    if (!status) return status;
    TileJob hidden{w, values, nullptr, nullptr, nullptr, 0.0f, layer.part<float>(block_part::kFc2InverseScale)};
    status = prepare(session, w, gelu_quad<kMlpHidden, true>, hidden);
    if (!status) return status;
    return run_gemm<kMlpHidden, kHidden, 2>(session, w, layer.part<uint8_t>(block_part::kFc2Weights),
                                            layer.part<float>(block_part::kFc2Scales),
                                            layer.part<float>(block_part::kFc2Bias), w->x.get(), true);
}

runtime::Status run_head(runtime::Session & session, const LayerWeights blocks[kTrunkBlocks], const LayerWeights & head,
                         Workspace & w, const float * tokens, float * pose) {
    const int count = w.tokens;
    const auto * embed_weights = head.part<float>(camera_part::kPoseEmbedWeights);
    const auto * embed_bias = head.part<float>(camera_part::kPoseEmbedBias);
    const auto * modulation_inverse = head.part<float>(camera_part::kModulationInverseScale);
    const auto * branch2_weights = head.part<float>(camera_part::kPoseBranch2Weights);
    const auto * branch2_bias = head.part<float>(camera_part::kPoseBranch2Bias);
    const auto * token_gamma = hvx::vectors(head.part<float>(camera_part::kTokenNormGamma));
    const auto * token_beta = hvx::vectors(head.part<float>(camera_part::kTokenNormBeta));
    float prediction[kMaximumTokens][kPoseValues];
    for (int s = 0; s < count; s++) {
        kernels::layer_norm::normalize_row<kHidden / 32>(
            hvx::vectors(tokens + static_cast<size_t>(s) * kHidden),
            hvx::vectors(w.normalized_tokens.get() + static_cast<size_t>(s) * kHidden), token_gamma, token_beta, 1e-5f);
    }

    float * values = w.values.get();
    for (int iteration = 0; iteration < protocol::camera_head::kIterations; iteration++) {
        for (int s = 0; s < count; s++) {
            const float * previous = iteration == 0 ? head.part<float>(camera_part::kEmptyPoseTokens) : prediction[s];
            float * e = values + static_cast<size_t>(s) * kHidden;
            for (int i = 0; i < kHidden; i++) {
                float a = embed_bias[i];
                for (int k = 0; k < kPoseValues; k++) a += embed_weights[i * kPoseValues + k] * previous[k];
                e[i] = a / (1.0f + expf(-a)) * modulation_inverse[i];
            }
        }
        TileJob embedding{&w, values, nullptr, nullptr, nullptr, 0.0f, nullptr};
        runtime::Status status = prepare(session, &w, convert_quad, embedding);
        if (!status) return status;
        status = run_gemm<kHidden, 3 * kHidden, 8>(session, &w, head.part<uint8_t>(camera_part::kModulationWeights),
                                                   head.part<float>(camera_part::kModulationScales),
                                                   head.part<float>(camera_part::kModulationBias), values, false);
        if (!status) return status;

        for (int s = 0; s < count; s++) {  // x = gate * (LN(pt) * (1 + scale) + shift) + pt
            const auto * m = hvx::vectors(values + static_cast<size_t>(s) * 3 * kHidden);
            const auto * pt = hvx::vectors(w.normalized_tokens.get() + static_cast<size_t>(s) * kHidden);
            auto * x = hvx::vectors(w.x.get() + static_cast<size_t>(s) * kHidden);
            kernels::layer_norm::normalize_row<kHidden / 32>(pt, x, nullptr, nullptr, 1e-6f);
            for (int i = 0; i < kHidden / 32; i++) {
                x[i] = m[2 * kHidden / 32 + i] * (x[i] * (Vector<float>::splat(1.0f) + m[kHidden / 32 + i]) + m[i]) +
                       pt[i];
            }
        }

        for (int block = 0; block < kTrunkBlocks; block++) {
            status = run_trunk_block(session, blocks[block], &w);
            if (!status) return status;
        }

        TileJob trunk{&w,
                      w.x.get(),
                      nullptr,
                      head.part<float>(camera_part::kTrunkNormGamma),
                      head.part<float>(camera_part::kTrunkNormBeta),
                      1e-5f,
                      nullptr};
        status = prepare(session, &w, norm_quad, trunk);
        if (!status) return status;
        status = run_gemm<kHidden, kBranchHidden, 2>(session, &w, head.part<uint8_t>(camera_part::kPoseBranch1Weights),
                                                     head.part<float>(camera_part::kPoseBranch1Scales),
                                                     head.part<float>(camera_part::kPoseBranch1Bias), values, false);
        if (!status) return status;
        TileJob branch{&w, values, nullptr, nullptr, nullptr, 0.0f, nullptr};
        status = prepare(session, &w, gelu_quad<kBranchHidden, false>, branch);
        if (!status) return status;

        for (int s = 0; s < count; s++) {
            const _Float16 * h = w.rows.get() + static_cast<size_t>(s) * kBranchHidden;
            for (int k = 0; k < kPoseValues; k++) {
                float a = branch2_bias[k];
                for (int i = 0; i < kBranchHidden; i++)
                    a += branch2_weights[k * kBranchHidden + i] * static_cast<float>(h[i]);
                prediction[s][k] = iteration == 0 ? a : prediction[s][k] + a;
            }
            float * out = pose + (static_cast<size_t>(iteration) * count + s) * kPoseValues;
            for (int k = 0; k < kPoseValues; k++)
                out[k] = (k >= 7 && prediction[s][k] < 0.0f) ? 0.0f : prediction[s][k];  // FoV: relu
        }
    }
    return {};
}

}  // namespace

runtime::Status run(runtime::Session & session, const Arguments & a) {
    const int count = a.groups * a.group_tokens;
    if (a.references == nullptr || a.tokens == nullptr || a.pose == nullptr || a.groups < 1 || a.group_tokens < 1 ||
        count > kMaximumTokens || (a.first_window_mask && a.group_tokens > 32)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights blocks[kTrunkBlocks];
    for (int b = 0; b < kTrunkBlocks; b++) {
        const runtime::Result<LayerWeights> block = layer_in_model(session, a.references + b * kTrunkBlockReferences);
        if (!block) return std::unexpected(block.error());
        blocks[b] = *block;
    }
    const runtime::Result<LayerWeights> head =
        layer_in_model(session, a.references + kTrunkBlocks * kTrunkBlockReferences);
    if (!head) return std::unexpected(head.error());

    runtime::StageTimer timer(a.statistics);
    Workspace w{};
    w.tokens = count;
    w.groups = a.groups;
    w.group_tokens = a.group_tokens;
    w.key_blocks = (a.group_tokens + 31) / 32;
    w.first_window_mask = a.first_window_mask;
    w.int8_scales = runtime::int8_scales(session);

    // the GELU table and the threads' gather vectors at the top of VTCM, the pipelines below
    constexpr size_t kReserved = gelu::kTableBytes + kGatherVectors * runtime::kHvxThreads * hvx::kVectorBytes;
    GeluState * gelu_state = session.state<GeluState>();
    if (gelu_state == nullptr || session.vtcm_bytes() < kReserved) return std::unexpected(runtime::Error::kNoMemory);
    uint8_t * reserved = session.vtcm() + session.vtcm_bytes() - kReserved;
    if (!gelu::place_table(gelu_state->table, reserved)) return std::unexpected(runtime::Error::kNoMemory);
    w.gelu_table = reinterpret_cast<const _Float16 *>(reserved);
    w.gather_vectors = reinterpret_cast<Vector<_Float16> *>(reserved + gelu::kTableBytes);
    runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - kReserved));

    const auto rows = static_cast<size_t>(count);
    const size_t head_group_halfwords =
        static_cast<size_t>(kHeads) * a.groups * w.key_blocks * kHeadTiles * kTileHalfwords;
    w.normalized_tokens = runtime::allocate_array<float>(rows * kHidden);
    w.x = runtime::allocate_array<float>(rows * kHidden);
    w.values = runtime::allocate_array<float>(rows * kMlpHidden);
    w.rows = runtime::allocate_array<_Float16>(rows * kMlpHidden);
    w.scratch = runtime::allocate_array<_Float16>(static_cast<size_t>(runtime::kHvxThreads) * 4 * kMlpHidden);
    w.tiles = runtime::allocate_array<uint8_t>(static_cast<size_t>(kMaximumTokens) * kMlpHidden, 4096);
    w.row_scales = runtime::allocate_array<float>(kMaximumTokens);
    w.key_tiles = runtime::allocate_array<_Float16>(head_group_halfwords, 4096);
    w.value_tiles = runtime::allocate_array<_Float16>(head_group_halfwords, 4096);
    w.units = runtime::allocate_array<AttentionUnit>(static_cast<size_t>(kHeads) * a.groups * 2 * kMaximumBlocks);
    if (!w.normalized_tokens || !w.x || !w.values || !w.rows || !w.scratch || !w.tiles || !w.row_scales ||
        !w.key_tiles || !w.value_tiles || !w.units) {
        return std::unexpected(runtime::Error::kNoMemory);
    }

    const runtime::Status ran = run_head(below, blocks, *head, w, a.tokens, a.pose);
    if (!ran) return ran;
    timer.lap(camera_stat::kMicroseconds);
    return {};
}

}  // namespace benzene::models::camera_head
