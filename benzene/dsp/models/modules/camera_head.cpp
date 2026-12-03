#include "dsp/models/modules/camera_head.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/gemm_w8a8.h"
#include "dsp/models/layer_weights.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::camera_head {
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace camera_part = protocol::camera_head::camera_part;
namespace camera_stat = protocol::camera_head::stat;
namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
namespace activations = primitives::activations;
namespace int8 = tile::int8;
using protocol::camera_head::kHidden;
using protocol::camera_head::kPoseValues;
using vector::Vector;
using Words = fp16::Words;

constexpr int kMlpHidden = 8192;
constexpr int kHeads = 16;
constexpr int kHeadDimensions = 128;
constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kTrunkBlocks = protocol::camera_head::kTrunkBlocks;
constexpr int kTrunkBlockReferences = protocol::blob_references(block_part::kCount);
constexpr int kBranchHidden = 1024;
constexpr int kMaximumBlocks = kMaximumTokens / 32;
constexpr size_t kGatherVectors = 8;
struct GatherVectors : schedule::Region<Vector<_Float16>, kGatherVectors * runtime::kHvxThreads> {};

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
    int key_blocks;
    bool first_window_mask;
    const _Float16 * gelu_table;
    Vector<_Float16> * gather_vectors;
    runtime::HeapArray<float> normalized_tokens;
    runtime::HeapArray<float> x;
    runtime::HeapArray<float> values;
    runtime::HeapArray<_Float16> rows;
    runtime::HeapArray<_Float16> scratch;
    runtime::HeapArray<uint8_t> tiles;
    runtime::HeapArray<float> row_scales;
    runtime::HeapArray<_Float16> key_tiles;
    runtime::HeapArray<_Float16> value_tiles;
    runtime::HeapArray<AttentionUnit> units;
};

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
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    static constexpr int kGroup = kGroupValue;
    static constexpr int kRowBlocks = kMaximumTokens / 64;
    static const uint8_t * stream(const GemmArguments & a) { return a.stream; }
    static const uint8_t * tiles(const GemmArguments & a) { return a.tiles; }
    static const float * row_scales(const GemmArguments & a) { return a.row_scales; }
    static int rows(const GemmArguments & a) { return a.rows; }
    static const float * column_scales(const GemmArguments & a) { return a.column_scales; }
    static const float * bias(const GemmArguments & a) { return a.bias; }
    static void write(const GemmArguments & a, int row, int column, Vector<float> v) {
        Vector<float> & out = vector::vectors(a.y + static_cast<size_t>(row) * a.stride + column)[0];
        out = a.accumulate ? out + v : v;
    }
};

template <int kK, int kN, int kGroup>
runtime::Status run_gemm(runtime::Session & session, Workspace * w, const uint8_t * stream, const float * column_scales,
                         const float * bias, float * y, bool accumulate) {
    runtime::flush_data_cache();
    const GemmArguments a{stream, column_scales, bias, w->tiles.get(), w->row_scales.get(), w->tokens, y,
                          kN,     accumulate};
    return kernels::gemm_w8a8::run_groups<Gemm<kK, kN, kGroup>>(session, a);
}

struct TileJob {
    Workspace * w;
    const float * x;
    const _Float16 * f16;
    const float * gamma;
    const float * beta;
    float epsilon;
    const float * scale;
};

template <int kK>
void quantize_scratch(Workspace * w, int quad, int rows, Vector<_Float16> * scratch) {
    const Vector<_Float16> * quad_rows[4];
    for (int r = 0; r < 4; r++) quad_rows[r] = scratch + r * (kK / 64);
    float scales[4];
    int8::quantize_quad<kK>(
        quad_rows, rows,
        vector::vectors(w->tiles.get() + static_cast<size_t>(quad / 16) * (kK / 32) * int8::kBytes) + quad % 16,
        scales);
    for (int r = 0; r < 4; r++) w->row_scales[4 * quad + r] = scales[r];
}

inline int quad_rows(const Workspace * w, int quad) {
    const int rows = w->tokens - 4 * quad;
    return rows < 4 ? rows : 4;
}

inline Vector<_Float16> * thread_scratch(const Workspace * w, int thread) {
    return vector::vectors(w->scratch.get() + static_cast<size_t>(thread) * 4 * kMlpHidden);
}

void norm_quad(void * context, int quad, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    Workspace * w = job->w;
    const int rows = quad_rows(w, quad);
    Vector<_Float16> * scratch = thread_scratch(w, thread);
    const Vector<float> * inputs[4];
    Vector<_Float16> * outputs[4];
    for (int r = 0; r < 4; r++) {
        inputs[r] = vector::vectors(job->x + static_cast<size_t>(r < rows ? 4 * quad + r : 4 * quad) * kHidden);
        outputs[r] = scratch + r * (kHidden / 64);
    }
    tile::layer_norm_quad<kHidden / 32>(inputs, vector::vectors(job->gamma), vector::vectors(job->beta), job->epsilon,
                                        outputs);
    quantize_scratch<kHidden>(w, quad, rows, scratch);
}

void convert_quad(void * context, int quad, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    Workspace * w = job->w;
    const int rows = quad_rows(w, quad);
    Vector<_Float16> * scratch = thread_scratch(w, thread);
    for (int r = 0; r < rows; r++) {
        const Vector<float> * in = vector::vectors(job->x + static_cast<size_t>(4 * quad + r) * kHidden);
        for (int v = 0; v < kHidden / 64; v++) scratch[r * (kHidden / 64) + v] = to_float16(in[2 * v], in[2 * v + 1]);
    }
    quantize_scratch<kHidden>(w, quad, rows, scratch);
}

void scaled_quad(void * context, int quad, int thread) {
    const auto * job = static_cast<const TileJob *>(context);
    Workspace * w = job->w;
    const int rows = quad_rows(w, quad);
    Vector<_Float16> * scratch = thread_scratch(w, thread);
    for (int r = 0; r < rows; r++) {
        const Vector<_Float16> * in = vector::vectors(job->f16 + static_cast<size_t>(4 * quad + r) * kHidden);
        for (int v = 0; v < kHidden / 64; v++) {
            scratch[r * (kHidden / 64) + v] =
                in[v] * to_float16(vector::load(job->scale + 64 * v), vector::load(job->scale + 64 * v + 32));
        }
    }
    quantize_scratch<kHidden>(w, quad, rows, scratch);
}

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
            const Vector<float> * in = vector::vectors(job->x + static_cast<size_t>(4 * quad + r) * kK);
            x[r] = to_float16(in[2 * v], in[2 * v + 1]);
            vector::gather_gelu_table(w->gelu_table, x[r], gathered + r);
        }
        const Vector<_Float16> scale = job->scale != nullptr ? to_float16(vector::load(job->scale + 64 * v),
                                                                          vector::load(job->scale + 64 * v + 32))
                                                             : Vector<_Float16>::splat(1.0f);
        for (int r = 0; r < rows; r++) {
            const Vector<_Float16> y = gathered[r] + max(x[r], Vector<_Float16>::zero());
            Vector<_Float16> & out = kQuantize
                                         ? scratch[r * (kK / 64) + v]
                                         : vector::vectors(w->rows.get() + static_cast<size_t>(4 * quad + r) * kK)[v];
            out = job->scale != nullptr ? y * scale : y;
        }
    }
    if constexpr (kQuantize) quantize_scratch<kK>(w, quad, rows, scratch);
}

runtime::Status prepare(runtime::Session & session, const Workspace * w, runtime::ItemFunction quad,
                        const TileJob & job) {
    return runtime::parallel_for(session, runtime::kHvxThreads, (w->tokens + 3) / 4, quad, const_cast<TileJob *>(&job));
}

struct AttentionArguments {
    const Workspace * w;
    const float * qkv;
};

struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kBoth> {
    using Source = Workspace;
    static int transfers(const Source &, int) { return 2; }
    static schedule::Transfer transfer(const Source & w, int head, int part) {
        const size_t halfwords = static_cast<size_t>(w.groups) * w.key_blocks * kHeadTiles * fp16::kHalfwords;
        const uint32_t bytes = static_cast<uint32_t>(halfwords * sizeof(_Float16));
        return {static_cast<size_t>(part) * bytes,
                (part == 0 ? w.key_tiles.get() : w.value_tiles.get()) + head * halfwords,
                bytes,
                1,
                bytes,
                bytes};
    }
    static int segment(const AttentionArguments & a, int unit) { return a.w->units[unit].head; }
};

struct AttentionLayout {
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kMaximumBlocks> {};
    struct Probabilities : fp16::Buffer<kMaximumBlocks + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    using KeyValues = HeadKeyValues;
    static size_t value_offset(const AttentionArguments & a) {
        return static_cast<size_t>(a.w->groups) * a.w->key_blocks * kHeadTiles * 16;
    }
    static attention::KeyRange keys(const AttentionArguments & a, int unit) {
        const AttentionUnit & u = a.w->units[unit];
        const size_t tiles = static_cast<size_t>(u.group) * a.w->key_blocks * kHeadTiles;
        return {(u.keys + 31) / 32, u.keys, tiles, tiles};
    }
    static int value_stride(const AttentionArguments & a) { return a.w->key_blocks; }
    static const Workspace * w(const AttentionArguments & a) { return a.w; }
    static const float * qkv(const AttentionArguments & a) { return a.qkv; }
};

template <class L, class A>
concept WorkspaceLayout = requires(const A & a) {
    { L::w(a) } -> std::convertible_to<const Workspace *>;
};

template <class L, class A>
concept QkvLayout = WorkspaceLayout<L, A> && requires(const A & a) {
    { L::qkv(a) } -> std::convertible_to<const float *>;
};

template <class A, QkvLayout<A> L>
    requires attention::Shaped<L>
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const AttentionUnit & u = L::w(a)->units[unit.index];
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            for (int r = 0; r < 32; r++) {
                if (r >= u.count) {
                    rows[r] = Words::zero();
                    continue;
                }
                const float * q = L::qkv(a) +
                                  static_cast<size_t>(u.group * L::w(a)->group_tokens + u.first + r) * 3 * kHidden +
                                  u.head * kHeadDimensions + 64 * half;
                rows[r] = vector::reinterpret<uint32_t>(to_float16(vector::load(q), vector::load(q + 32)));
            }
            fp16::transpose_rows(rows, out.data + 2 * half * 16, out.data + (2 * half + 1) * 16);
        }
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class A, WorkspaceLayout<A> L>
    requires attention::Shaped<L>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in) {
        const AttentionUnit & u = L::w(a)->units[unit.index];
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            fp16::untranspose_rows(in.data + 2 * half * 16, in.data + (2 * half + 1) * 16, rows);
            for (int r = 0; r < u.count; r++) {
                vector::vectors(L::w(a)->rows.get() +
                                static_cast<size_t>(u.group * L::w(a)->group_tokens + u.first + r) * kHidden +
                                u.head * kHeadDimensions + 64 * half)[0] = vector::reinterpret<_Float16>(rows[r]);
            }
        }
    }
};

using AttentionSchedule = schedule::Pipeline<
    AttentionArguments,
    schedule::Chain<
        schedule::Stage<LoadQueries<AttentionArguments, AttentionLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::StreamedScores<AttentionArguments, AttentionLayout>, schedule::OnDriver<0>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::Softmax<AttentionArguments, AttentionLayout>, schedule::OnWorkers<1>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::StreamedValues<AttentionArguments, AttentionLayout>, schedule::OnDriver<1>,
                        schedule::Ring<3>>,
        schedule::Stage<WriteRows<AttentionArguments, AttentionLayout>, schedule::OnWorkers<2>>>>;

struct KeyValueJob {
    Workspace * w;
    const float * qkv;
};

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
                keys[r] = vector::reinterpret<uint32_t>(
                    to_float16(vector::load(row + kHidden), vector::load(row + kHidden + 32)));
                values[r] = vector::reinterpret<uint32_t>(
                    to_float16(vector::load(row + 2 * kHidden), vector::load(row + 2 * kHidden + 32)));
            }
            Vector<_Float16> * key_tiles =
                vector::vectors(w->key_tiles.get() +
                                (first_tile + static_cast<size_t>(block) * kHeadTiles + 2 * half) * fp16::kHalfwords);
            for (int line = 0; line < 16; line++) {
                const vector::VectorPair<_Float16> lines = fp16::lines_of_rows(
                    vector::reinterpret<_Float16>(keys[2 * line]), vector::reinterpret<_Float16>(keys[2 * line + 1]));
                key_tiles[line] = lines.low();
                key_tiles[16 + line] = lines.high();
            }
            _Float16 * value_tiles = w->value_tiles.get() + first_tile * fp16::kHalfwords;
            fp16::transpose_rows(
                values,
                vector::vectors(value_tiles +
                                (static_cast<size_t>(2 * half) * w->key_blocks + block) * fp16::kHalfwords),
                vector::vectors(value_tiles +
                                (static_cast<size_t>(2 * half + 1) * w->key_blocks + block) * fp16::kHalfwords));
        }
    }
}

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

runtime::Status attend(runtime::Session & session, Workspace * w, const float * qkv) {
    KeyValueJob job{w, qkv};
    runtime::Status status =
        runtime::parallel_for(session, runtime::kHvxThreads, kHeads * w->groups, key_value_tiles, &job);
    if (!status) return status;
    runtime::flush_data_cache();

    const size_t head_bytes = static_cast<size_t>(w->groups) * w->key_blocks * kHeadTiles * fp16::kBytes;
    schedule::Frame<HeadKeyValues> frame(session, schedule::Slots<HeadKeyValues>{2, 2 * head_bytes});
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    frame.start<HeadKeyValues>(*w, kHeads);
    const AttentionArguments a{w, qkv};
    return AttentionSchedule::run(frame, a, attention_units(w, 0, kHeads));
}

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
    const auto * token_gamma = vector::vectors(head.part<float>(camera_part::kTokenNormGamma));
    const auto * token_beta = vector::vectors(head.part<float>(camera_part::kTokenNormBeta));
    float prediction[kMaximumTokens][kPoseValues];
    for (int s = 0; s < count; s++) {
        tile::layer_norm_row<kHidden / 32>(
            vector::vectors(tokens + static_cast<size_t>(s) * kHidden),
            vector::vectors(w.normalized_tokens.get() + static_cast<size_t>(s) * kHidden), token_gamma, token_beta,
            1e-5f);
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

        for (int s = 0; s < count; s++) {
            const auto * m = vector::vectors(values + static_cast<size_t>(s) * 3 * kHidden);
            const auto * pt = vector::vectors(w.normalized_tokens.get() + static_cast<size_t>(s) * kHidden);
            auto * x = vector::vectors(w.x.get() + static_cast<size_t>(s) * kHidden);
            tile::layer_norm_row<kHidden / 32>(pt, x, nullptr, nullptr, 1e-6f);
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
                out[k] = (k >= 7 && prediction[s][k] < 0.0f) ? 0.0f : prediction[s][k];
        }
    }
    return {};
}

}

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

    schedule::Frame<activations::GeluTable, GatherVectors> frame(session);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    vector::place_gelu_table(frame.get<activations::GeluTable>());
    w.gelu_table = frame.get<activations::GeluTable>();
    w.gather_vectors = frame.get<GatherVectors>();

    const auto rows = static_cast<size_t>(count);
    const size_t head_group_halfwords =
        static_cast<size_t>(kHeads) * a.groups * w.key_blocks * kHeadTiles * fp16::kHalfwords;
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

    const runtime::Status ran = run_head(frame.session(), blocks, *head, w, a.tokens, a.pose);
    if (!ran) return ran;
    timer.lap(camera_stat::kMicroseconds);
    return {};
}

}
