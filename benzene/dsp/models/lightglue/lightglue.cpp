#include "dsp/models/lightglue/lightglue.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/tile/attention.h"

#include <atomic>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/feature_slots.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/lightglue/layer_norm_gelu.h"
#include "dsp/primitives/attention.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/rows.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/transpose.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::lightglue {
namespace {

namespace part = protocol::lightglue::part;
namespace stat = protocol::lightglue::stat;
namespace fp16 = tile::fp16;
namespace gemm_fp16 = primitives::gemm_fp16;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
using Model = protocol::lightglue::Model;

constexpr int kMaximumTokens = 4096;

template <int DimensionsValue, int HeadsValue, int LayersValue, int InputDimensionsValue>
struct LightGlueShape {
    static constexpr int kDimensions = DimensionsValue;
    static constexpr int kHeads = HeadsValue;
    static constexpr int kHeadDimensions = DimensionsValue / HeadsValue;
    static constexpr int kLayers = LayersValue;
    static constexpr int kInputDimensions = InputDimensionsValue;
    static constexpr bool kInputProjection = InputDimensionsValue != DimensionsValue;
    static constexpr int kHeadStride = scalar::round_up(kHeadDimensions, 64);
    static constexpr int kAttentionRowStride = kHeads * kHeadStride;
    static constexpr int kTokenRowStride = scalar::round_up(DimensionsValue, 64);
    static constexpr int kTiles = DimensionsValue / 32;
    static constexpr int kTilePairs = (kTiles + 1) / 2;
    static constexpr int kFfnTiles = 2 * kTiles;
    static_assert(DimensionsValue % 32 == 0 && kHeadDimensions % 32 == 0 && InputDimensionsValue % 64 == 0);
    static_assert(kHeads == 1 || kHeadDimensions == 64, "several heads: one vector each");
};

using SuperPointLightGlue = LightGlueShape<256, 4, protocol::lightglue::layers(Model::kSuperPoint),
                                           protocol::superpoint::kDescriptorDimensions>;
using XFeatLightGlue =
    LightGlueShape<96, 1, protocol::lightglue::layers(Model::kXFeat), protocol::xfeat::kDescriptorDimensions>;
using AlikedLightGlue =
    LightGlueShape<256, 4, protocol::lightglue::layers(Model::kAliked), protocol::aliked::kDescriptorDimensions>;

template <protocol::lightglue::Model kModel>
struct Variant;

struct LightGlueConventions {
    static constexpr bool kPixelKeypoints = true;
    static constexpr bool kMatchability = true;
    static constexpr float kPreciseScoreBound = 0.0f;
};

template <>
struct Variant<protocol::lightglue::Model::kSuperPoint> : LightGlueConventions {
    using Shape = SuperPointLightGlue;
};

template <>
struct Variant<protocol::lightglue::Model::kXFeat> : LightGlueConventions {
    using Shape = XFeatLightGlue;
};

template <>
struct Variant<protocol::lightglue::Model::kAliked> : LightGlueConventions {
    using Shape = AlikedLightGlue;
};

template <>
struct Variant<protocol::lightglue::Model::kLoma> {
    using Shape = SuperPointLightGlue;
    static constexpr bool kPixelKeypoints = false;
    static constexpr bool kMatchability = false;
    static constexpr float kPreciseScoreBound = 8192.0f;
};

struct RotaryTableJob {
    _Float16 * table;
    const float * keypoints[2];
    const float * frequencies;
    int first_image_tokens;
    int second_image_tokens;
    int second_image_first_row;
    int rows;
    float half_size[2][2];
    float half_max_size[2];
};

struct RotationJob {
    _Float16 * queries;
    _Float16 * keys;
    const _Float16 * table;
    int rows;
    const int * table_rows;
};

constexpr int kRotationRowsPerItem = 8;

struct PreciseAttentionArguments {
    const _Float16 * queries;
    const _Float16 * keys;
    const _Float16 * values;
    _Float16 * outputs;
    int row_stride;
    int heads;
    int segment_count;
    const int * first_tokens;
    const int * token_counts;
    const int * key_segments;
};

struct BlockPipelineArguments {
    _Float16 * attention_output;
    _Float16 * token_rows;
    int rows;
    const uint8_t * weights[4];
    const float * layer_norm;
    int projection_blocks;
    _Float16 * projection_rows[3];
    int first_image_tokens;
    int second_image_first_row;
    int second_image_tokens;
};

struct BlockPipelineLayout {
    static _Float16 * attention_output(const BlockPipelineArguments & a) { return a.attention_output; }
    static _Float16 * token_rows(const BlockPipelineArguments & a) { return a.token_rows; }
    static const float * layer_norm(const BlockPipelineArguments & a) { return a.layer_norm; }
    static int projection_blocks(const BlockPipelineArguments & a) { return a.projection_blocks; }
    static _Float16 * projection_rows(const BlockPipelineArguments & a, int group) { return a.projection_rows[group]; }
    static int first_image_tokens(const BlockPipelineArguments & a) { return a.first_image_tokens; }
    static int second_image_first_row(const BlockPipelineArguments & a) { return a.second_image_first_row; }
    static int second_image_tokens(const BlockPipelineArguments & a) { return a.second_image_tokens; }
    static int units(const BlockPipelineArguments & a) { return a.rows / 32; }
    static int stages(const BlockPipelineArguments & a) { return a.weights[3] != nullptr ? 7 : 5; }
};

template <class Shape>
constexpr int matchability_parameters() {
    return scalar::round_up(Shape::kTokenRowStride + 1, 32);
}
template <class Shape>
constexpr int head_parameter_floats() {
    return 2 * matchability_parameters<Shape>();
}

struct HeadJob {
    const _Float16 * token_rows;
    const float * parameters;
    float * confidence_logits;
    float * matchability_logits;
    int confidence;
    int matchability;
};

struct MoveJob {
    _Float16 * arrays[4];
    const int * source_rows;
    int rows;
};

struct MatchabilityJob {
    const _Float16 * token_rows;
    const float * parameters;
    float * log_sigmoids;
    int first_image_tokens;
    int second_image_first_row;
    int second_image_tokens;
};

template <class Shape>
constexpr int similarity_k_tiles() {
    return Shape::kTokenRowStride / 32;
}

struct SimilarityWeightsJob {
    const _Float16 * second_image_descriptors;
    vector::Vector<uint32_t> * stream;
};

struct AssignmentJob {
    const float * similarity;
    int first_image_tokens;
    int second_image_tokens;
    int stride;
    float * row_lse;
    float * column_lse;
    const float * first_log_sigmoids;
    float * row_max_scores;
    int * row_matches;
    int * column_matches;
    float * column_terms;
    float * row_terms;
    const int32_t * lane_indices;
};

struct MatchFilterJob {
    const int * row_matches;
    const int * column_matches;
    const int * first_keypoints;
    const int * second_keypoints;
    const float * row_max_scores;
    float threshold;
    int first_image_tokens;
    int32_t * matches;
    float * match_scores;
    std::atomic<int> match_count;
};

inline void sine_and_cosine(Vector<float> x, Vector<float> * sine, Vector<float> * cosine) {
    const Vector<float> rounding = Vector<float>::splat(12582912.0f);
    const Vector<float> t = x * 0.63661977236758134f + rounding;
    const Vector<float> k = t - rounding;
    Vector<float> r = x - k * 1.5703125f;
    r = r - k * 4.837512969970703125e-4f;
    r = r - k * 7.54978995489188216e-8f;

    const Vector<float> z = r * r;
    Vector<float> sine_polynomial = z * -1.9515295891e-4f + 8.3321608736e-3f;
    sine_polynomial = sine_polynomial * z + -1.6666654611e-1f;
    const Vector<float> sine_r = sine_polynomial * z * r + r;

    Vector<float> cosine_polynomial = z * 2.443315711809948e-5f + -1.388731625493765e-3f;
    cosine_polynomial = cosine_polynomial * z + 4.166664568298827e-2f;
    const Vector<float> cosine_r = Vector<float>::splat(1.0f) - z * 0.5f + cosine_polynomial * z * z;

    const Mask swap = (reinterpret<int32_t>(t) & 1) == Vector<int32_t>::splat(1);
    const Vector<int32_t> sine_sign = (reinterpret<int32_t>(t) & 2) << 30;
    const Vector<int32_t> cosine_sign = ((reinterpret<int32_t>(t) + 1) & 2) << 30;
    *sine = select(swap, cosine_r, sine_r) ^ reinterpret<float>(sine_sign);
    *cosine = select(swap, sine_r, cosine_r) ^ reinterpret<float>(cosine_sign);
}

template <class Shape>
inline void rotate_row(const RotationJob * job, int row) {
    constexpr int kVectors = Shape::kHeadStride / 64;
    const Vector<_Float16> * table_row = vector::vectors(job->table) + 2 * kVectors * job->table_rows[row];
    Vector<_Float16> cosine[kVectors];
    Vector<_Float16> sine[kVectors];
    for (int v = 0; v < kVectors; v++) {
        cosine[v] = table_row[v];
        sine[v] = table_row[kVectors + v];
    }

    const Vector<uint32_t> negate_low = Vector<uint32_t>::splat(0x8000);
    for (int w = 0; w < 2; w++) {
        auto * values = vector::vectors((w != 0 ? job->keys : job->queries) +
                                        static_cast<size_t>(row) * Shape::kAttentionRowStride);
        for (int head = 0; head < Shape::kHeads; head++) {
            for (int v = 0; v < kVectors; v++) {
                const Vector<_Float16> t = values[head * kVectors + v];
                const Vector<_Float16> rotated = reinterpret<_Float16>(
                    ((reinterpret<uint32_t>(t) >> 16) | (reinterpret<uint32_t>(t) << 16)) ^ negate_low);
                values[head * kVectors + v] = t * cosine[v] + rotated * sine[v];
            }
        }
    }
}

template <class Shape>
void compute_rotary_rows(void * context, int item, int) {
    constexpr int kPairs = Shape::kHeadDimensions / 2;
    constexpr int kAngleVectors = (kPairs + 31) / 32;
    constexpr int kVectors = Shape::kHeadStride / 64;
    const auto * job = static_cast<const RotaryTableJob *>(context);

    alignas(128) float first_frequencies[kAngleVectors][32];
    alignas(128) float second_frequencies[kAngleVectors][32];
    for (int p = 0; p < 32 * kAngleVectors; p++) {
        first_frequencies[p / 32][p % 32] = p < kPairs ? job->frequencies[2 * p] : 0.0f;
        second_frequencies[p / 32][p % 32] = p < kPairs ? job->frequencies[2 * p + 1] : 0.0f;
    }

    Vector<float> first_weights[kAngleVectors];
    Vector<float> second_weights[kAngleVectors];
    for (int a = 0; a < kAngleVectors; a++) {
        first_weights[a] = vector::load(first_frequencies[a]);
        second_weights[a] = vector::load(second_frequencies[a]);
    }

    for (int row = item * 32; row < item * 32 + 32 && row < job->rows; row++) {
        auto * out = vector::vectors(job->table + static_cast<size_t>(row) * 2 * Shape::kHeadStride);
        const int image = row >= job->second_image_first_row;
        const int index = image != 0 ? row - job->second_image_first_row : row;
        if (index >= (image != 0 ? job->second_image_tokens : job->first_image_tokens)) {
            for (int v = 0; v < 2 * kVectors; v++) out[v] = Vector<_Float16>::zero();
            continue;
        }

        const float * keypoint = job->keypoints[image] + 2 * static_cast<size_t>(index);
        const auto x0 = static_cast<float>(
            static_cast<_Float16>((keypoint[0] - job->half_size[image][0]) / job->half_max_size[image]));
        const auto x1 = static_cast<float>(
            static_cast<_Float16>((keypoint[1] - job->half_size[image][1]) / job->half_max_size[image]));

        for (int a = 0; a < kAngleVectors; a++) {
            const Vector<float> angle_f32 = first_weights[a] * x0 + second_weights[a] * x1;
            const Vector<float> angle = to_float32_deinterleaved(to_float16_interleaved(angle_f32, angle_f32)).low();
            Vector<float> sine;
            Vector<float> cosine;
            sine_and_cosine(angle, &sine, &cosine);
            if (32 * (a + 1) > kPairs) {
                const Mask pairs = Mask::first_bytes(4 * (kPairs - 32 * a));
                sine = select(pairs, sine, Vector<float>::zero());
                cosine = select(pairs, cosine, Vector<float>::zero());
            }
            out[a] = to_float16_interleaved(cosine, cosine);
            out[kVectors + a] = to_float16_interleaved(sine, sine);
        }
    }
}

template <class Shape>
void rotate_rows(void * context, int item, int) {
    constexpr size_t kTableRowHalfwords = 2 * Shape::kHeadStride;
    const auto * job = static_cast<const RotationJob *>(context);

    if ((item + 4) * kRotationRowsPerItem < job->rows) {
        const uint32_t bytes = (kRotationRowsPerItem + 4) * kTableRowHalfwords * 2;
        vector::prefetch_to_l2(
            job->table + static_cast<size_t>(job->table_rows[(item + 4) * kRotationRowsPerItem]) * kTableRowHalfwords,
            bytes, bytes, 1);
    }

    for (int row = item * kRotationRowsPerItem; row < (item + 1) * kRotationRowsPerItem && row < job->rows; row++) {
        rotate_row<Shape>(job, row);
    }
}

constexpr int kPreciseHeadDimensions = 64;
constexpr int kMaximumHeads = 4;
constexpr int kChunkBlocks = 8;
constexpr float kScoreScale = 1.4426950408889634f / 8.0f;

struct PreciseAttentionWorkspace {
    runtime::HeapArray<float> scores;
};

constexpr size_t kScoreFloats = kMaximumTokens + 32;

runtime::Status allocate_precise_attention_workspace(PreciseAttentionWorkspace & workspace) {
    if (workspace.scores) return {};
    workspace.scores = runtime::allocate_array<float>(static_cast<size_t>(runtime::kHvxThreads) * 2 * kScoreFloats);
    if (!workspace.scores) return std::unexpected(runtime::Error::kNoMemory);
    return {};
}

inline Vector<_Float16> splat_word(Vector<_Float16> v, int word) {
    return reinterpret<_Float16>(Vector<int32_t>::splat(extract_word(v, word)));
}

inline int key_segment(const PreciseAttentionArguments & arguments, int segment) {
    return arguments.key_segments != nullptr ? arguments.key_segments[segment] : segment;
}

inline int segment_blocks(const PreciseAttentionArguments & arguments, int segment) {
    return (arguments.token_counts[segment] + 31) / 32;
}

template <class T>
inline T * head_columns(T * rows, int row_stride, int row, int head) {
    return rows + static_cast<size_t>(row) * row_stride + head * kPreciseHeadDimensions;
}

struct PrepareJob {
    const PreciseAttentionArguments * arguments;
    int blocks;
    Vector<uint32_t> * key_pairs;
    Vector<_Float16> * value_pairs;
};

void prepare_block(void * context, int item, int) {
    const auto * job = static_cast<const PrepareJob *>(context);
    const PreciseAttentionArguments & arguments = *job->arguments;
    const int head = item / job->blocks;
    const int block = item % job->blocks;
    const size_t first_vector = (static_cast<size_t>(head) * job->blocks + block) * 32;

    const size_t row_bytes = static_cast<size_t>(arguments.row_stride) * 2;
    const _Float16 * keys =
        arguments.keys + static_cast<size_t>(block) * 32 * arguments.row_stride + head * kPreciseHeadDimensions;
    Vector<uint32_t> * key_pairs = job->key_pairs + first_vector;
    Vector<uint32_t> scratch[2][32];
    vector::transpose_words_32x32(keys, row_bytes, 32, key_pairs, key_pairs + 16, scratch[0], scratch[1]);

    Vector<_Float16> * value_pairs = job->value_pairs + first_vector;
    for (int m = 0; m < 16; m++) {
        const _Float16 * even_row = arguments.values +
                                    (static_cast<size_t>(block) * 32 + 2 * m) * arguments.row_stride +
                                    head * kPreciseHeadDimensions;
        const auto * even = vector::vectors(even_row);
        const auto * odd = vector::vectors(even_row + arguments.row_stride);
        const VectorPair<_Float16> interleaved = interleave(*odd, *even);
        value_pairs[2 * m] = interleaved.low();
        value_pairs[2 * m + 1] = interleaved.high();
    }
}

struct QueryJob {
    const PreciseAttentionArguments * arguments;
    int query_blocks[2];
    int blocks;
    const Vector<uint32_t> * key_pairs;
    const Vector<_Float16> * value_pairs;
    float * scores;
};

void score_pair(HVX_Vector q0, HVX_Vector q1, const Vector<uint32_t> * key_pairs, int keys, float * s0, float * s1) {
    const int blocks = (keys + 31) / 32;

    for (int chunk = 0; chunk < blocks; chunk += kChunkBlocks) {
        const int count = blocks - chunk < kChunkBlocks ? blocks - chunk : kChunkBlocks;
        Vector<float> a0[kChunkBlocks];
        Vector<float> a1[kChunkBlocks];
        for (int b = 0; b < kChunkBlocks; b++) a0[b] = a1[b] = Vector<float>::zero();
        const Vector<uint32_t> * pairs = key_pairs + static_cast<size_t>(chunk) * 32;

        if (count == kChunkBlocks) {
            for (int j = 0; j < 32; j++) {
                const Vector<_Float16> w0 = splat_word(Vector<_Float16>{q0}, j);
                const Vector<_Float16> w1 = splat_word(Vector<_Float16>{q1}, j);
#pragma clang loop unroll(full)
                for (int b = 0; b < kChunkBlocks; b++) {
                    const Vector<_Float16> k = reinterpret<_Float16>(pairs[b * 32 + j]);
                    a0[b] = dot_product_accumulate(a0[b], k, w0);
                    a1[b] = dot_product_accumulate(a1[b], k, w1);
                }
            }
        } else {
            for (int j = 0; j < 32; j++) {
                const Vector<_Float16> w0 = splat_word(Vector<_Float16>{q0}, j);
                const Vector<_Float16> w1 = splat_word(Vector<_Float16>{q1}, j);
                for (int b = 0; b < count; b++) {
                    const Vector<_Float16> k = reinterpret<_Float16>(pairs[b * 32 + j]);
                    a0[b] = dot_product_accumulate(a0[b], k, w0);
                    a1[b] = dot_product_accumulate(a1[b], k, w1);
                }
            }
        }

        for (int b = 0; b < count; b++) {
            vector::vectors(s0)[chunk + b] = a0[b];
            vector::vectors(s1)[chunk + b] = a1[b];
        }
    }
}

float exponentials(float * s, int keys) {
    const int vectors = (keys + 31) / 32;
    auto * v = vector::vectors(s);
    const Vector<float> scale = Vector<float>::splat(kScoreScale);
    const Vector<float> lowest = Vector<float>::splat(-3.0e38f);
    const Mask last_lanes = Mask::first_bytes_up_to_128(4 * (keys - 32 * (vectors - 1)));
    Vector<float> maximum = lowest;

    for (int i = 0; i < vectors; i++) {
        Vector<float> x = v[i] * scale;
        if (i + 1 == vectors) x = select(last_lanes, x, lowest);
        v[i] = x;
        maximum = max(maximum, x);
    }
    maximum = vector::max_to_all_lanes(maximum);
    Vector<float> sum = Vector<float>::zero();

    const Vector<float> clamp = Vector<float>::splat(-100.0f);
    const Vector<float> at_clamp = Vector<float>::splat(0x1p-100f);
    int i = 0;
    for (; i + 8 <= vectors; i += 8) {
        Vector<float> e[8];
        Mask above = clamp > clamp;
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
            e[k] = v[i + k] - maximum;
            above = above | (e[k] > clamp);
        }

        if (any_lane(above)) {
            vector::exp2_batch<8>(e);
        } else {
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; k++) e[k] = at_clamp;
        }

#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
            if (i + k + 1 == vectors) e[k] = select(last_lanes, e[k], Vector<float>::zero());
            v[i + k] = e[k];
            sum = sum + e[k];
        }
    }
    for (; i < vectors; i++) {
        Vector<float> e = vector::exp2(v[i] - maximum);
        if (i + 1 == vectors) e = select(last_lanes, e, Vector<float>::zero());
        v[i] = e;
        sum = sum + e;
    }

    if (vectors % 2 != 0) v[vectors] = Vector<float>::zero();
    return horizontal_sum(sum);
}

void attend_block(void * context, int item, int thread) {
    const auto * job = static_cast<const QueryJob *>(context);
    const PreciseAttentionArguments & arguments = *job->arguments;
    const int blocks_per_head = job->query_blocks[0] + (arguments.segment_count > 1 ? job->query_blocks[1] : 0);
    const int head = item / blocks_per_head;
    int block = item % blocks_per_head;
    const int segment = block < job->query_blocks[0] ? 0 : 1;
    if (segment == 1) block -= job->query_blocks[0];

    const int keys_segment = key_segment(arguments, segment);
    const int keys = arguments.token_counts[keys_segment];
    const size_t first_block = static_cast<size_t>(head) * job->blocks + arguments.first_tokens[keys_segment] / 32;
    const Vector<uint32_t> * key_pairs = job->key_pairs + first_block * 32;
    const Vector<_Float16> * value_pairs = job->value_pairs + first_block * 32;
    float * scores = job->scores + static_cast<size_t>(thread) * 2 * kScoreFloats;
    const int first_query = block * 32;
    const int queries =
        arguments.token_counts[segment] - first_query < 32 ? arguments.token_counts[segment] - first_query : 32;

    for (int pair = 0; pair < 32; pair += 2) {
        const int token0 = arguments.first_tokens[segment] + first_query + pair;
        _Float16 * out[2] = {head_columns(arguments.outputs, arguments.row_stride, token0, head),
                             head_columns(arguments.outputs, arguments.row_stride, token0 + 1, head)};
        if (pair >= queries) {
            vector::vector_at<_Float16>(out[0]) = Vector<_Float16>::zero();
            vector::vector_at<_Float16>(out[1]) = Vector<_Float16>::zero();
            continue;
        }

        const Vector<_Float16> q0 =
            vector::load<_Float16>(head_columns(arguments.queries, arguments.row_stride, token0, head));
        const Vector<_Float16> q1 =
            vector::load<_Float16>(head_columns(arguments.queries, arguments.row_stride, token0 + 1, head));
        float * s[2] = {scores, scores + kScoreFloats};
        score_pair(q0.bits, q1.bits, key_pairs, keys, s[0], s[1]);
        const float sums[2] = {exponentials(s[0], keys), exponentials(s[1], keys)};

        Vector<float> o[2][2] = {{Vector<float>::zero(), Vector<float>::zero()},
                                 {Vector<float>::zero(), Vector<float>::zero()}};
        const auto * e0 = vector::vectors(s[0]);
        const auto * e1 = vector::vectors(s[1]);
        for (int group = 0; group < (keys + 63) / 64; group++) {
            const Vector<_Float16> p0 = to_float16(e0[2 * group], e0[2 * group + 1]);
            const Vector<_Float16> p1 = to_float16(e1[2 * group], e1[2 * group + 1]);
            if (!any_lane(reinterpret<uint16_t>(p0 | p1) > Vector<uint16_t>::zero())) continue;

            const Vector<_Float16> * pairs = value_pairs + static_cast<size_t>(group) * 64;
            for (int m = 0; m < 32; m++) {
                const int w0 = extract_word(p0, m);
                const int w1 = extract_word(p1, m);
                if ((w0 | w1) == 0) continue;
                const Vector<_Float16> s0 = reinterpret<_Float16>(Vector<int32_t>::splat(w0));
                const Vector<_Float16> s1 = reinterpret<_Float16>(Vector<int32_t>::splat(w1));
                o[0][0] = dot_product_accumulate(o[0][0], pairs[2 * m], s0);
                o[0][1] = dot_product_accumulate(o[0][1], pairs[2 * m + 1], s0);
                o[1][0] = dot_product_accumulate(o[1][0], pairs[2 * m], s1);
                o[1][1] = dot_product_accumulate(o[1][1], pairs[2 * m + 1], s1);
            }
        }

        for (int q = 0; q < 2; q++) {
            if (pair + q >= queries) {
                vector::vector_at<_Float16>(out[q]) = Vector<_Float16>::zero();
                continue;
            }

            const Vector<float> inverse = Vector<float>::splat(1.0f / sums[q]);
            vector::vector_at<_Float16>(out[q]) = to_float16(o[q][0] * inverse, o[q][1] * inverse);
        }
    }
}

struct BoundJob {
    const PreciseAttentionArguments * arguments;
    int blocks;
    int block_starts[3];
    float maxima[runtime::kHvxThreads][2][32];
};

inline float block_maximum(const _Float16 * rows, int row_stride, int head) {
    Vector<float> v[32];
#pragma clang loop unroll(full)
    for (int r = 0; r < 32; r++) {
        const Vector<_Float16> row =
            vector::load<_Float16>(rows + static_cast<size_t>(r) * row_stride + head * kPreciseHeadDimensions);
        v[r] = dot_product_accumulate(Vector<float>::zero(), row, row);
    }

#pragma clang loop unroll(full)
    for (int count = 32; count > 1; count /= 2) {
#pragma clang loop unroll(full)
        for (int i = 0; i < count / 2; i++) {
            const VectorPair<float> dealt = deinterleave(v[2 * i + 1], v[2 * i]);
            v[i] = dealt.low() + dealt.high();
        }
    }

    Vector<float> m = v[0];
    for (int shift = 16; shift >= 1; shift /= 2) m = max(m, rotate_right_bytes(m, 4 * shift));
    alignas(128) float lanes[32];
    store(lanes, m);
    return lanes[0];
}

void block_norms(void * context, int item, int thread) {
    auto * job = static_cast<BoundJob *>(context);
    const PreciseAttentionArguments & arguments = *job->arguments;
    const int segment = item < job->block_starts[1] ? 0 : 1;
    const size_t first_row =
        static_cast<size_t>(arguments.first_tokens[segment]) + 32 * (item - job->block_starts[segment]);

    for (int side = 0; side < 2; side++) {
        const _Float16 * rows = (side == 0 ? arguments.queries : arguments.keys) + first_row * arguments.row_stride;
        for (int head = 0; head < arguments.heads; head++) {
            float & maximum = job->maxima[thread][side][segment * kMaximumHeads + head];
            const float squared = block_maximum(rows, arguments.row_stride, head);
            maximum = squared > maximum ? squared : maximum;
        }
    }
}

runtime::Result<float> attention_score_bound(runtime::Session & session, const PreciseAttentionArguments & arguments) {
    BoundJob job{};
    job.arguments = &arguments;
    for (int segment = 0; segment < arguments.segment_count; segment++) {
        job.block_starts[segment + 1] = job.block_starts[segment] + segment_blocks(arguments, segment);
    }
    job.blocks = job.block_starts[arguments.segment_count];
    const runtime::Status status = runtime::parallel_for(session, runtime::kHvxThreads, job.blocks, block_norms, &job);
    if (!status) return std::unexpected(status.error());

    float bound = 0.0f;
    for (int segment = 0; segment < arguments.segment_count; segment++) {
        const int keys = key_segment(arguments, segment);
        for (int head = 0; head < arguments.heads; head++) {
            float queries = 0.0f;
            float key_rows = 0.0f;
            for (int t = 0; t < runtime::kHvxThreads; t++) {
                const float q = job.maxima[t][0][segment * kMaximumHeads + head];
                const float k = job.maxima[t][1][keys * kMaximumHeads + head];
                queries = q > queries ? q : queries;
                key_rows = k > key_rows ? k : key_rows;
            }
            const float b = __builtin_sqrtf(queries) * __builtin_sqrtf(key_rows);
            bound = b > bound ? b : bound;
        }
    }
    return bound;
}

runtime::Status run_precise_attention(runtime::Session & session, const PreciseAttentionArguments & arguments) {
    if (arguments.heads < 1 || arguments.heads > kMaximumHeads || arguments.segment_count < 1 ||
        arguments.segment_count > 2 || arguments.row_stride % 64 != 0) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    int end = 0;
    for (int segment = 0; segment < arguments.segment_count; segment++) {
        if (arguments.first_tokens[segment] % 32 != 0 || arguments.token_counts[segment] < 1) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        const int segment_end = arguments.first_tokens[segment] + segment_blocks(arguments, segment) * 32;
        end = segment_end > end ? segment_end : end;
    }
    if (end > kMaximumTokens) return std::unexpected(runtime::Error::kBadParameter);

    PreciseAttentionWorkspace * workspace = session.state<PreciseAttentionWorkspace>();
    if (workspace == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (const runtime::Status allocated = allocate_precise_attention_workspace(*workspace); !allocated) {
        return allocated;
    }

    const int blocks = end / 32;
    const size_t pair_bytes = static_cast<size_t>(arguments.heads) * blocks * 32 * 128;
    if (2 * pair_bytes > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
    auto * key_pairs = reinterpret_cast<Vector<uint32_t> *>(session.vtcm());
    auto * value_pairs = reinterpret_cast<Vector<_Float16> *>(session.vtcm() + pair_bytes);

    PrepareJob prepare{&arguments, blocks, key_pairs, value_pairs};
    const runtime::Status prepared =
        runtime::parallel_for(session, runtime::kHvxThreads, arguments.heads * blocks, prepare_block, &prepare);
    if (!prepared) return prepared;

    QueryJob job{
        .arguments = &arguments,
        .query_blocks = {segment_blocks(arguments, 0), arguments.segment_count > 1 ? segment_blocks(arguments, 1) : 0},
        .blocks = blocks,
        .key_pairs = key_pairs,
        .value_pairs = value_pairs,
        .scores = workspace->scores.get()};
    return runtime::parallel_for(session, runtime::kHvxThreads,
                                 arguments.heads * (job.query_blocks[0] + job.query_blocks[1]), attend_block, &job);
}

struct TokenRows : schedule::Tensor<_Float16> {};
template <class Shape>
struct AttentionRows : schedule::Tensor<_Float16, Shape::kHeadStride != Shape::kHeadDimensions> {};
struct SimilarityWeights : schedule::Tensor<uint8_t, true> {};
struct SimilarityRows : schedule::Tensor<float> {};

template <class Shape>
struct PipelineTiles {
    static constexpr int kOutputInput = Shape::kAttentionRowStride / 32;
    static constexpr int kFfn = Shape::kFfnTiles;
    static constexpr int kFfnPairs = kFfn / 2;
    static constexpr int kFfn2Output = 2 * Shape::kTilePairs;
    static constexpr int kProjectionInput = Shape::kTokenRowStride / 32;
    static constexpr int kProjectionOutput = 3 * Shape::kTiles;
    static_assert(kFfn % 2 == 0 && kOutputInput % 2 == 0 && kProjectionInput % 2 == 0);
};

template <class Shape>
struct AttentionTiles : fp16::Buffer<PipelineTiles<Shape>::kOutputInput> {};

template <class Shape>
struct FfnInputTiles : fp16::Buffer<PipelineTiles<Shape>::kFfn> {};

template <class Shape>
struct Ffn1OutputTiles : fp16::Buffer<PipelineTiles<Shape>::kFfn> {};

template <class Shape>
struct FfnHiddenTiles : fp16::Buffer<PipelineTiles<Shape>::kFfn> {};

template <class Shape>
struct Ffn2OutputTiles : fp16::Buffer<PipelineTiles<Shape>::kFfn2Output, Shape::kTiles> {};

template <class Shape>
struct ProjectionInputTiles : fp16::Buffer<PipelineTiles<Shape>::kProjectionInput> {};

template <class Shape>
struct ProjectionOutputTiles : fp16::Buffer<PipelineTiles<Shape>::kProjectionOutput> {};

template <class Shape>
struct OutProjectionWeights : gemm_fp16::Weights<PipelineTiles<Shape>::kOutputInput, Shape::kTiles> {
    static const uint8_t * source(const BlockPipelineArguments & arguments) { return arguments.weights[0]; }
};

template <class Shape>
struct Ffn1Weights : gemm_fp16::Weights<PipelineTiles<Shape>::kFfn, PipelineTiles<Shape>::kFfn> {
    static const uint8_t * source(const BlockPipelineArguments & arguments) { return arguments.weights[1]; }
};

template <class Shape>
struct Ffn2Weights : gemm_fp16::Weights<PipelineTiles<Shape>::kFfn, Shape::kTiles> {
    static const uint8_t * source(const BlockPipelineArguments & arguments) { return arguments.weights[2]; }
};

template <class Shape>
struct ProjectionWeights : gemm_fp16::BoundedWeights<PipelineTiles<Shape>::kProjectionInput, 3 * Shape::kTiles> {
    static const uint8_t * source(const BlockPipelineArguments & arguments) { return arguments.weights[3]; }
    static uint32_t bytes(const BlockPipelineArguments & arguments) {
        return static_cast<uint32_t>(arguments.projection_blocks * ProjectionWeights::kColumnBlockBytes);
    }
};

template <class Shape, int kLines>
struct LayerNormRows : schedule::Scratch<Vector<float>, 4 * kLines * PipelineTiles<Shape>::kFfnPairs> {};

template <int kLines>
struct LayerNormStatistics : schedule::Scratch<Vector<float>, 4 * kLines> {};

inline Vector<_Float16> * row_block_start(_Float16 * rows, int row_stride, int row_block) {
    return vector::vectors(rows + static_cast<size_t>(row_block) * 32 * row_stride);
}

inline void multiply_tile(const Vector<_Float16> * activations, const uint8_t * weights, int k_tiles,
                          Vector<_Float16> * output) {
    tile::clear_fp16_accumulator();
    tile::multiply_fp16(activations, weights, static_cast<uint32_t>(k_tiles) * fp16::kBytes - 1);
    tile::load_output_block(weights + static_cast<size_t>(k_tiles) * fp16::kBytes);
    tile::store_fp16(output);
}

template <class L, class A>
concept TokenRowsLayout = requires(const A & a) {
    { L::token_rows(a) } -> std::convertible_to<_Float16 *>;
};

template <class L, class A>
concept AttentionOutputLayout = TokenRowsLayout<L, A> && requires(const A & a) {
    { L::attention_output(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, AttentionOutputLayout<A> L, class Shape>
struct GatherTile {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & arguments, schedule::Unit unit, schedule::Out<AttentionTiles<Shape>> attention,
                    schedule::Out<FfnInputTiles<Shape>> ffn_inputs) {
        constexpr int kOutputVectors = Shape::kAttentionRowStride / 64;
        constexpr int kTokenVectors = Shape::kTokenRowStride / 64;
        static_assert(kOutputVectors == kTokenVectors, "one loop over both row kinds");
        const auto * o = row_block_start(L::attention_output(arguments), Shape::kAttentionRowStride, unit.index);
        const auto * x = row_block_start(L::token_rows(arguments), Shape::kTokenRowStride, unit.index);

        for (int i = 0; i < 16; i++) {
            for (int c = 0; c < kOutputVectors; c++) {
                const VectorPair<_Float16> o_line =
                    interleave(o[(2 * i + 1) * kOutputVectors + c], o[2 * i * kOutputVectors + c]);
                const VectorPair<_Float16> x_line =
                    interleave(x[(2 * i + 1) * kTokenVectors + c], x[2 * i * kTokenVectors + c]);
                attention.data[2 * c * 16 + i] = o_line.low();
                attention.data[(2 * c + 1) * 16 + i] = o_line.high();
                ffn_inputs.data[2 * c * 16 + i] = x_line.low();
                ffn_inputs.data[(2 * c + 1) * 16 + i] = x_line.high();
            }
        }
    }
};

template <class Input, class Weights, class Output, int kFirstTile = 0>
struct MatmulTile {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<Input> inputs, schedule::Resident<Weights> weights, schedule::Out<Output> outputs) {
        const int column_blocks = static_cast<int>(weights.bytes / Weights::kColumnBlockBytes);
        for (int cb = 0; cb < column_blocks; cb++) {
            multiply_tile(inputs.data, weights.data + cb * Weights::kColumnBlockBytes, Weights::kKTiles,
                          outputs.data + static_cast<size_t>(kFirstTile + cb) * fp16::kVectors);
        }
    }
};

template <class Shape>
using OutProjectionTile =
    MatmulTile<AttentionTiles<Shape>, OutProjectionWeights<Shape>, FfnInputTiles<Shape>, Shape::kTiles>;

template <class Shape>
using Ffn1Tile = MatmulTile<FfnInputTiles<Shape>, Ffn1Weights<Shape>, Ffn1OutputTiles<Shape>>;

template <class Shape>
using Ffn2Tile = MatmulTile<FfnHiddenTiles<Shape>, Ffn2Weights<Shape>, Ffn2OutputTiles<Shape>>;

template <class Shape>
using ProjectionTile = MatmulTile<ProjectionInputTiles<Shape>, ProjectionWeights<Shape>, ProjectionOutputTiles<Shape>>;

template <class L, class A>
concept ImageTokensLayout = requires(const A & a) {
    { L::first_image_tokens(a) } -> std::convertible_to<int>;
    { L::second_image_first_row(a) } -> std::convertible_to<int>;
    { L::second_image_tokens(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept LayerNormLayout = ImageTokensLayout<L, A> && requires(const A & a) {
    { L::layer_norm(a) } -> std::convertible_to<const float *>;
};

template <class A, LayerNormLayout<A> L, class Shape>
struct LayerNormGeluTile {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & arguments, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<Ffn1OutputTiles<Shape>> outputs, schedule::Out<FfnHiddenTiles<Shape>> hidden,
                    schedule::Local<LayerNormRows<Shape, 16 / kParts>> rows,
                    schedule::Local<LayerNormStatistics<16 / kParts>> statistics) {
        constexpr int kLines = 16 / kParts;
        static_assert(kLines * kParts == 16 && kLines <= 4,
                      "whole lines, few enough for the sums to stay in registers");

        int valid_lines = 0;
        while (valid_lines < kLines) {
            const int row = 32 * unit.index + 2 * kLines * part.index + 2 * valid_lines;
            if ((row >= L::first_image_tokens(arguments) && row < L::second_image_first_row(arguments)) ||
                row >= L::second_image_first_row(arguments) + L::second_image_tokens(arguments)) {
                break;
            }
            valid_lines++;
        }

        layer_norm_gelu_lines<kLines>(PipelineTiles<Shape>::kFfnPairs, outputs.data + kLines * part.index,
                                      hidden.data + kLines * part.index, statistics.data, rows.data,
                                      vector::vectors(L::layer_norm(arguments)), valid_lines);
    }
};

template <class A, TokenRowsLayout<A> L, class Shape>
struct ResidualTile {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & arguments, schedule::Unit unit, schedule::In<Ffn2OutputTiles<Shape>> outputs,
                    schedule::Out<ProjectionInputTiles<Shape>> projection_inputs) {
        constexpr int kTokenVectors = Shape::kTokenRowStride / 64;
        auto * x = row_block_start(L::token_rows(arguments), Shape::kTokenRowStride, unit.index);

        for (int p = 0; p < Shape::kTilePairs; p++) {
            for (int i = 0; i < 16; i++) {
                const VectorPair<_Float16> rows =
                    deinterleave(outputs.data[(2 * p + 1) * 16 + i], outputs.data[2 * p * 16 + i]);
                Vector<_Float16> * x0 = x + static_cast<size_t>(2 * i) * kTokenVectors + p;
                Vector<_Float16> * x1 = x0 + kTokenVectors;
                const Vector<_Float16> y0 = rows.low() + *x0;
                const Vector<_Float16> y1 = rows.high() + *x1;
                *x0 = y0;
                *x1 = y1;
                if (projection_inputs.data) {
                    const VectorPair<_Float16> line = interleave(y1, y0);
                    projection_inputs.data[2 * p * 16 + i] = line.low();
                    projection_inputs.data[(2 * p + 1) * 16 + i] = line.high();
                }
            }
        }
    }
};

template <class L, class A>
concept ProjectionRowsLayout = requires(const A & a, int group) {
    { L::projection_blocks(a) } -> std::convertible_to<int>;
    { L::projection_rows(a, group) } -> std::convertible_to<_Float16 *>;
};

template <class A, ProjectionRowsLayout<A> L, class Shape>
struct ProjectionRowsTile {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & arguments, schedule::Unit unit, schedule::In<ProjectionOutputTiles<Shape>> outputs) {
        constexpr int kRowVectors = Shape::kAttentionRowStride / 64;
        const int groups = L::projection_blocks(arguments) / Shape::kTiles;

        for (int g = 0; g < groups; g++) {
            const Vector<_Float16> * group_outputs = outputs.data + static_cast<size_t>(g) * Shape::kTiles * 16;
            auto * group_rows =
                row_block_start(L::projection_rows(arguments, g), Shape::kAttentionRowStride, unit.index);

            for (int p = 0; p < Shape::kTiles / 2; p++) {
                Vector<_Float16> * out = group_rows + p;
                for (int i = 0; i < 16; i++) {
                    const VectorPair<_Float16> rows =
                        deinterleave(group_outputs[(2 * p + 1) * 16 + i], group_outputs[2 * p * 16 + i]);
                    out[(2 * i) * kRowVectors] = rows.low();
                    out[(2 * i + 1) * kRowVectors] = rows.high();
                }
            }

            if constexpr (Shape::kTiles % 2 != 0) {
                const Mask first_half = Mask::first_bytes(64);
                Vector<_Float16> * out = group_rows + Shape::kTiles / 2;
                for (int i = 0; i < 16; i++) {
                    const Vector<_Float16> line = group_outputs[(Shape::kTiles - 1) * 16 + i];
                    const VectorPair<_Float16> rows = deinterleave(line, line);
                    store_masked(out + (2 * i) * kRowVectors, first_half, rows.low());
                    store_masked(out + (2 * i + 1) * kRowVectors, first_half, rows.high());
                }
            }
        }
    }
};

template <class Shape>
using BlockSchedule = schedule::Pipeline<
    BlockPipelineArguments,
    schedule::Chain<
        schedule::Stage<GatherTile<BlockPipelineArguments, BlockPipelineLayout, Shape>, schedule::OnWorkers<0>,
                        schedule::Ring<4>>,
        schedule::Stage<schedule::Fuse<OutProjectionTile<Shape>, Ffn1Tile<Shape>>, schedule::OnDriver<0>,
                        schedule::Ring<8>>,
        schedule::Stage<LayerNormGeluTile<BlockPipelineArguments, BlockPipelineLayout, Shape>, schedule::OnWorkers<1>,
                        schedule::Split<4>, schedule::Ring<4>>,
        schedule::Stage<Ffn2Tile<Shape>, schedule::OnDriver<2>, schedule::Ring<4>>,
        schedule::Stage<ResidualTile<BlockPipelineArguments, BlockPipelineLayout, Shape>, schedule::OnWorkers<2>,
                        schedule::Ring<4>>,
        schedule::Stage<ProjectionTile<Shape>, schedule::OnDriver<1>, schedule::Ring<4>, schedule::Optional>,
        schedule::Stage<ProjectionRowsTile<BlockPipelineArguments, BlockPipelineLayout, Shape>, schedule::OnWorkers<3>,
                        schedule::Optional>>,
    BlockPipelineLayout>;

struct ProjectionArguments {
    const _Float16 * input;
    int input_stride;
    const uint8_t * weights;
    _Float16 * output;
    int output_stride;
    float * similarity;
    int columns;
    const uint8_t * similarity_weights;
    int rows;
};

struct ProjectionLayout {
    static const _Float16 * input(const ProjectionArguments & a) { return a.input; }
    static int input_stride(const ProjectionArguments & a) { return a.input_stride; }
    static _Float16 * output(const ProjectionArguments & a) { return a.output; }
    static int output_stride(const ProjectionArguments & a) { return a.output_stride; }
    static float * similarity(const ProjectionArguments & a) { return a.similarity; }
    static int columns(const ProjectionArguments & a) { return a.columns; }
    static const uint8_t * similarity_weights(const ProjectionArguments & a) { return a.similarity_weights; }
    static int units(const ProjectionArguments & a) { return a.rows / 32; }
};

template <int kColumns>
struct ProjectionInput : fp16::Buffer<kColumns / 32> {};
template <int kColumns>
struct ProjectionOutput : fp16::Buffer<kColumns / 32> {};
template <int kInput, int kOutput>
struct ProjectionStream : gemm_fp16::Weights<kInput / 32, kOutput / 32> {
    static const uint8_t * source(const ProjectionArguments & a) { return a.weights; }
};

template <class L, class A>
concept InputRowsLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
    { L::input_stride(a) } -> std::convertible_to<int>;
};

template <class A, InputRowsLayout<A> L, int kColumns>
struct GatherProjectionRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<ProjectionInput<kColumns>> tiles) {
        const _Float16 * rows = L::input(a) + static_cast<size_t>(32 * unit.index) * L::input_stride(a);
        for (int line = 0; line < 16; line++) {
            tile::rows::pair_to_tiles<kColumns>(rows + static_cast<size_t>(2 * line) * L::input_stride(a),
                                                rows + static_cast<size_t>(2 * line + 1) * L::input_stride(a),
                                                tiles.data, line);
        }
    }
};

template <class L, class A>
concept OutputRowsLayout = requires(const A & a) {
    { L::output(a) } -> std::convertible_to<_Float16 *>;
    { L::output_stride(a) } -> std::convertible_to<int>;
};

template <class A, OutputRowsLayout<A> L, int kColumns>
struct WriteProjectionRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<ProjectionOutput<kColumns>> tiles) {
        _Float16 * rows = L::output(a) + static_cast<size_t>(32 * unit.index) * L::output_stride(a);
        for (int line = 0; line < 16; line++) {
            tile::rows::tiles_to_pair<kColumns>(tiles.data, line,
                                                rows + static_cast<size_t>(2 * line) * L::output_stride(a),
                                                rows + static_cast<size_t>(2 * line + 1) * L::output_stride(a));
        }
    }
};

template <int kInput, int kOutput>
using ProjectionSchedule = schedule::Pipeline<
    ProjectionArguments,
    schedule::Chain<
        schedule::Stage<GatherProjectionRows<ProjectionArguments, ProjectionLayout, kInput>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<
            MatmulTile<ProjectionInput<kInput>, ProjectionStream<kInput, kOutput>, ProjectionOutput<kOutput>>,
            schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WriteProjectionRows<ProjectionArguments, ProjectionLayout, kOutput>, schedule::OnWorkers<1>>>,
    ProjectionLayout>;

template <class A, TokenRowsLayout<A> L, class Shape>
struct GatherTokenTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & arguments, schedule::Unit unit, schedule::Out<ProjectionInputTiles<Shape>> tiles) {
        const _Float16 * rows =
            L::token_rows(arguments) + static_cast<size_t>(32 * unit.index) * Shape::kTokenRowStride;
        for (int line = 0; line < 16; line++) {
            tile::rows::pair_to_tiles<Shape::kTokenRowStride>(
                rows + static_cast<size_t>(2 * line) * Shape::kTokenRowStride,
                rows + static_cast<size_t>(2 * line + 1) * Shape::kTokenRowStride, tiles.data, line);
        }
    }
};

template <class Shape>
using FirstProjectionSchedule = schedule::Pipeline<
    BlockPipelineArguments,
    schedule::Chain<schedule::Stage<GatherTokenTiles<BlockPipelineArguments, BlockPipelineLayout, Shape>,
                                    schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<ProjectionTile<Shape>, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<ProjectionRowsTile<BlockPipelineArguments, BlockPipelineLayout, Shape>,
                                    schedule::OnWorkers<1>>>,
    BlockPipelineLayout>;

constexpr int kSimilarityColumnBlocks = kMaximumTokens / 32;

struct SimilarityOutput : fp16::Buffer<kSimilarityColumnBlocks> {};

template <class L, class A>
concept ColumnsLayout = requires(const A & a) {
    { L::columns(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept SimilarityWeightsLayout = ColumnsLayout<L, A> && requires(const A & a) {
    { L::similarity_weights(a) } -> std::convertible_to<const uint8_t *>;
};

template <class A, SimilarityWeightsLayout<A> L, class Shape>
struct SimilarityTile {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::In<ProjectionInput<Shape::kTokenRowStride>> inputs,
                    schedule::Out<SimilarityOutput> outputs) {
        constexpr int kKTiles = similarity_k_tiles<Shape>();
        tile::clear_fp16_accumulator();
        for (int cb = 0; cb < L::columns(a) / 32; cb++) {
            fp16::multiply(inputs.data,
                           L::similarity_weights(a) + static_cast<size_t>(cb) * (kKTiles + 1) * fp16::kBytes, kKTiles,
                           outputs.data + static_cast<size_t>(cb) * fp16::kVectors);
        }
    }
};

template <class L, class A>
concept SimilarityLayout = ColumnsLayout<L, A> && requires(const A & a) {
    { L::similarity(a) } -> std::convertible_to<float *>;
};

template <class A, SimilarityLayout<A> L>
struct WriteSimilarity {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<SimilarityOutput> outputs) {
        for (int cb = 0; cb < L::columns(a) / 32; cb++) {
            const Vector<_Float16> * tile = outputs.data + static_cast<size_t>(cb) * fp16::kVectors;
            for (int line = 0; line < 16; line++) {
                const VectorPair<_Float16> rows = deinterleave(tile[line], tile[line]);
                for (int p = 0; p < 2; p++) {
                    const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                    vector::vector_at<float>(L::similarity(a) + row * L::columns(a) + 32 * cb) =
                        to_float32(p != 0 ? rows.high() : rows.low()).low();
                }
            }
        }
    }
};

template <class Shape>
using SimilaritySchedule = schedule::Pipeline<
    ProjectionArguments,
    schedule::Chain<schedule::Stage<GatherProjectionRows<ProjectionArguments, ProjectionLayout, Shape::kTokenRowStride>,
                                    schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<SimilarityTile<ProjectionArguments, ProjectionLayout, Shape>, schedule::OnDriver<0>,
                                    schedule::Ring<2>>,
                    schedule::Stage<WriteSimilarity<ProjectionArguments, ProjectionLayout>, schedule::OnWorkers<1>>>,
    ProjectionLayout>;

struct AttentionArguments {
    const _Float16 * queries;
    const _Float16 * keys;
    const _Float16 * values;
    _Float16 * outputs;
    int blocks;
    bool cross;
    int first_image_tokens;
    int second_image_first_row;
    int second_image_tokens;
};

struct PackedKeys : schedule::Region<Vector<_Float16>> {};
struct PackedValues : schedule::Region<Vector<_Float16>> {};

template <class Shape>
struct AttendLayout {
    using Sizes = schedule::Placed<AttentionArguments, schedule::Sized<PackedKeys>>;

    static constexpr size_t head_bytes(int blocks) {
        return static_cast<size_t>(blocks) * (Shape::kHeadDimensions / 32) * fp16::kBytes;
    }
    static constexpr size_t group_bytes(int blocks, size_t room) {
        const size_t heads = room / head_bytes(blocks);
        return (heads < 1 ? 1 : heads < Shape::kHeads ? heads : Shape::kHeads) * head_bytes(blocks);
    }
    static int group_heads(const Sizes & a) {
        return static_cast<int>(a.template bytes<PackedKeys>() / head_bytes(a.blocks));
    }
};

template <class Shape>
struct HeadGroupArguments : AttentionArguments {
    int head;
    int heads;

    static HeadGroupArguments of(const typename AttendLayout<Shape>::Sizes & a, int group) {
        const int most = AttendLayout<Shape>::group_heads(a);
        const int head = group * most;
        return {a, head, Shape::kHeads - head < most ? Shape::kHeads - head : most};
    }
};

template <class Shape>
struct HeadGroups {
    static int count(const typename AttendLayout<Shape>::Sizes & a) {
        const int most = AttendLayout<Shape>::group_heads(a);
        return (Shape::kHeads + most - 1) / most;
    }
};

template <class Shape>
struct HeadGroupLayout {
    static const _Float16 * queries(const AttentionArguments & a) { return a.queries; }
    static const _Float16 * keys(const AttentionArguments & a) { return a.keys; }
    static const _Float16 * values(const AttentionArguments & a) { return a.values; }
    static _Float16 * outputs(const AttentionArguments & a) { return a.outputs; }
    static int head(const HeadGroupArguments<Shape> & a) { return a.head; }
    static int heads(const HeadGroupArguments<Shape> & a) { return a.heads; }
    static int blocks(const AttentionArguments & a) { return a.blocks; }
    static size_t head_rows(const HeadGroupArguments<Shape> & a, int unit) {
        const int h = unit / a.blocks;
        return 32 * static_cast<size_t>(unit - h * a.blocks) * Shape::kAttentionRowStride +
               static_cast<size_t>(a.head + h) * Shape::kHeadStride;
    }
    static int units(const AttentionArguments & a) { return a.blocks; }
};

template <class Shape>
void transposed_tiles(const _Float16 * rows, Vector<_Float16> * tiles, size_t stride) {
    constexpr int kDTiles = Shape::kHeadDimensions / 32;
    for (int t = 0; t < kDTiles; t += 2) {
        fp16::transpose_row_block(rows + 32 * t, Shape::kAttentionRowStride, tiles + t * stride,
                                  t + 1 < kDTiles ? tiles + (t + 1) * stride : nullptr);
    }
}

template <class L, class A>
concept KeyValueLayout = requires(const A & a) {
    { L::keys(a) } -> std::convertible_to<const _Float16 *>;
    { L::values(a) } -> std::convertible_to<const _Float16 *>;
    { L::head(a) } -> std::convertible_to<int>;
    { L::heads(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <class A, KeyValueLayout<A> L, class Shape>
struct PackKeys {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kDTiles = Shape::kHeadDimensions / 32;

    static void tiles_of(const _Float16 * rows, int head, Vector<_Float16> * tiles) {
        const _Float16 * first = rows + static_cast<size_t>(head) * Shape::kHeadStride;
        for (int line = 0; line < 16; line++) {
            const Vector<_Float16> * even =
                vector::vectors(first + static_cast<size_t>(2 * line) * Shape::kAttentionRowStride);
            const Vector<_Float16> * odd = even + Shape::kAttentionRowStride / 64;
            for (int v = 0; v < kDTiles / 2; v++) {
                const VectorPair<_Float16> lines = fp16::lines_of_rows(even[v], odd[v]);
                tiles[(2 * v) * fp16::kVectors + line] = lines.low();
                tiles[(2 * v + 1) * fp16::kVectors + line] = lines.high();
            }
            if constexpr (kDTiles % 2 != 0) {
                tiles[(kDTiles - 1) * fp16::kVectors + line] =
                    fp16::lines_of_rows(even[kDTiles / 2], odd[kDTiles / 2]).low();
            }
        }
    }

    static void run(const A & a, schedule::Unit unit, schedule::HeldOut<PackedKeys> keys,
                    schedule::HeldOut<PackedValues> values) {
        const size_t first = 32 * static_cast<size_t>(unit.index) * Shape::kAttentionRowStride;
        const size_t head_tiles = static_cast<size_t>(L::blocks(a)) * kDTiles;
        for (int h = 0; h < L::heads(a); h++) {
            tiles_of(L::keys(a) + first, L::head(a) + h,
                     keys.data + (h * head_tiles + static_cast<size_t>(unit.index) * kDTiles) * fp16::kVectors);
            transposed_tiles<Shape>(L::values(a) + first + static_cast<size_t>(L::head(a) + h) * Shape::kHeadStride,
                                    values.data + (h * head_tiles + unit.index) * fp16::kVectors,
                                    static_cast<size_t>(L::blocks(a)) * fp16::kVectors);
        }
    }
};

template <class Shape>
using PackSchedule =
    schedule::Pipeline<HeadGroupArguments<Shape>,
                       schedule::Chain<schedule::Stage<
                           PackKeys<HeadGroupArguments<Shape>, HeadGroupLayout<Shape>, Shape>, schedule::OnWorkers<0>>>,
                       HeadGroupLayout<Shape>>;

template <class Shape, int kKeys>
struct AttentionLayout : HeadGroupLayout<Shape> {
    static constexpr int kDTiles = Shape::kHeadDimensions / 32;
    struct Queries : fp16::Buffer<kDTiles + 1> {};
    struct Scores : fp16::Buffer<kKeys / 32> {};
    struct Probabilities : fp16::Buffer<kKeys / 32 + 1> {};
    struct Outputs : fp16::Buffer<kDTiles> {};
    static primitives::attention::KeyRange keys(const AttentionArguments & a, int unit) {
        const int h = unit / a.blocks;
        const int block = unit - h * a.blocks;
        const int image = 32 * block >= a.second_image_first_row ? 1 : 0;
        const int segment = a.cross ? 1 - image : image;
        const int first_block = segment != 0 ? a.second_image_first_row / 32 : 0;
        const int keys = segment != 0 ? a.second_image_tokens : a.first_image_tokens;
        const size_t head_tiles = static_cast<size_t>(a.blocks) * kDTiles;
        return {(keys + 31) / 32, keys, h * head_tiles + static_cast<size_t>(first_block) * kDTiles,
                h * head_tiles + static_cast<size_t>(first_block)};
    }
    using KeyTiles = PackedKeys;
    using ValueTiles = PackedValues;
    static int value_stride(const AttentionArguments & a) { return a.blocks; }
    static int units(const HeadGroupArguments<Shape> & a) { return a.heads * a.blocks; }
};

template <class L, class A>
concept HeadRowsLayout = requires(const A & a, int unit) {
    { L::head_rows(a, unit) } -> std::convertible_to<size_t>;
};

template <class L, class A>
concept HeadQueryLayout = HeadRowsLayout<L, A> && requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, HeadQueryLayout<A> L, class Shape>
    requires primitives::attention::Shaped<L>
struct HeadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kDTiles = Shape::kHeadDimensions / 32;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> queries) {
        transposed_tiles<Shape>(L::queries(a) + L::head_rows(a, unit.index), queries.data, fp16::kVectors);
        tile::attention::write_score_block(queries.data + kDTiles * fp16::kVectors, Shape::kHeadDimensions);
    }
};

template <class L, class A>
concept HeadOutputLayout = HeadRowsLayout<L, A> && requires(const A & a) {
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, HeadOutputLayout<A> L, class Shape>
    requires primitives::attention::Shaped<L>
struct HeadOutputs {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kDTiles = Shape::kHeadDimensions / 32;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> outputs) {
        _Float16 * rows = L::outputs(a) + L::head_rows(a, unit.index);
        for (int t = 0; t < kDTiles; t += 2) {
            fp16::untranspose_row_block(outputs.data + t * fp16::kVectors,
                                        t + 1 < kDTiles ? outputs.data + (t + 1) * fp16::kVectors : nullptr,
                                        rows + 32 * t, Shape::kAttentionRowStride);
        }
    }
};

template <class Shape, int kKeys>
using AttentionSchedule = schedule::Pipeline<
    HeadGroupArguments<Shape>,
    schedule::Chain<
        schedule::Stage<HeadQueries<HeadGroupArguments<Shape>, AttentionLayout<Shape, kKeys>, Shape>,
                        schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<primitives::attention::HeldScores<HeadGroupArguments<Shape>, AttentionLayout<Shape, kKeys>>,
                        schedule::OnDriver<0>,
                        schedule::Ring<kKeys <= 1024   ? 6
                                       : kKeys <= 2048 ? 4
                                                       : 2>>,
        schedule::Stage<primitives::attention::Softmax<HeadGroupArguments<Shape>, AttentionLayout<Shape, kKeys>>,
                        schedule::OnWorkers<1>,
                        schedule::Ring<kKeys <= 1024   ? 6
                                       : kKeys <= 2048 ? 4
                                                       : 2>>,
        schedule::Stage<primitives::attention::HeldValues<HeadGroupArguments<Shape>, AttentionLayout<Shape, kKeys>>,
                        schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<HeadOutputs<HeadGroupArguments<Shape>, AttentionLayout<Shape, kKeys>, Shape>,
                        schedule::OnWorkers<2>>>,
    AttentionLayout<Shape, kKeys>>;

template <int kKeys>
struct Within {
    static bool usable(const AttentionArguments & a) {
        return a.first_image_tokens <= kKeys && a.second_image_tokens <= kKeys;
    }
};

template <class Shape>
using AttendEntries = schedule::Repeat<HeadGroups<Shape>, PackSchedule<Shape>,
                                       schedule::Either<Within<1024>, AttentionSchedule<Shape, 1024>,
                                                        schedule::Either<Within<2048>, AttentionSchedule<Shape, 2048>,
                                                                         AttentionSchedule<Shape, kMaximumTokens>>>>;

float ordered_f16(int k) {
    const auto bits = static_cast<uint16_t>(k >= 0 ? k : (0x8000 | -k));
    return static_cast<float>(std::bit_cast<_Float16>(bits));
}

float sigmoid_f16(float z) {
    return z < -88.0f ? 0.0f : static_cast<float>(static_cast<_Float16>(1.0f / (1.0f + expf(-z))));
}

template <class Shape>
void evaluate_heads(void * context, int item, int) {
    constexpr int kVectors = Shape::kTokenRowStride / 64;
    constexpr int kMatchability = matchability_parameters<Shape>();
    const auto * job = static_cast<const HeadJob *>(context);
    const auto * confidence_weights = vector::vectors(job->parameters);
    const auto * matchability_weights = vector::vectors(job->parameters + kMatchability);
    Vector<float> confidence_sums = Vector<float>::zero();
    Vector<float> matchability_sums = Vector<float>::zero();

    for (int first_row = 32 * item; first_row < 32 * item + 32; first_row += 4) {
        Vector<float> confidence[4];
        Vector<float> matchability[4];
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; q++) {
            confidence[q] = Vector<float>::zero();
            matchability[q] = Vector<float>::zero();
        }

#pragma clang loop unroll(full)
        for (int k = 0; k < kVectors; k++) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; q++) {
                const VectorPair<float> x = to_float32(
                    vector::vectors(job->token_rows + static_cast<size_t>(first_row + q) * Shape::kTokenRowStride)[k]);
                confidence[q] =
                    confidence[q] + (x.low() * confidence_weights[2 * k] + x.high() * confidence_weights[2 * k + 1]);
                matchability[q] = matchability[q] +
                                  (x.low() * matchability_weights[2 * k] + x.high() * matchability_weights[2 * k + 1]);
            }
        }

        vector::sum_to_all_lanes_batch<4>(confidence);
        vector::sum_to_all_lanes_batch<4>(matchability);
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; q++) {
            confidence_sums = slide_down(confidence[q], confidence_sums, 4);
            matchability_sums = slide_down(matchability[q], matchability_sums, 4);
        }
    }

    if (job->confidence) {
        confidence_sums = confidence_sums + job->parameters[Shape::kTokenRowStride];
        store(job->confidence_logits + 32 * item,
              to_float32_deinterleaved(to_float16_interleaved(confidence_sums, confidence_sums)).low());
    }
    if (job->matchability) {
        matchability_sums = matchability_sums + job->parameters[kMatchability + Shape::kTokenRowStride];
        store(job->matchability_logits + 32 * item,
              to_float32_deinterleaved(to_float16_interleaved(matchability_sums, matchability_sums)).low());
    }
}

[[gnu::noinline]] float sigmoid_threshold_logit(float threshold, int strict) {
    int low = -0x7BFF;
    int high = 0x7BFF + 1;

    while (low < high) {
        const int middle = low + (high - low) / 2;
        const float sigmoid = sigmoid_f16(ordered_f16(middle));
        if (strict ? sigmoid > threshold : sigmoid >= threshold) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    return low > 0x7BFF ? INFINITY : ordered_f16(low);
}

float confidence_threshold(int layer, int layers) {
    return static_cast<float>(static_cast<_Float16>(static_cast<float>(0.8 + 0.1 * exp(-4.0 * layer / layers))));
}

int keep_tokens(int * table_rows, int * keypoint_indices, int * source_rows, const float * confidence_logits,
                const float * matchability_logits, float confidence_limit, float matchability_limit, int confidence,
                int first_row, int count, int first_new_row) {
    int kept = 0;
    for (int i = 0; i < count; i++) {
        const int row = first_row + i;
        if (!(matchability_logits[row] >= matchability_limit ||
              (confidence && confidence_logits[row] < confidence_limit))) {
            continue;
        }

        source_rows[first_new_row + kept] = row;
        table_rows[first_new_row + kept] = table_rows[row];
        keypoint_indices[kept++] = keypoint_indices[i];
    }
    return kept;
}

template <class Shape>
void move_rows(void * context, int item, int) {
    const auto * job = static_cast<const MoveJob *>(context);
    if (job->arrays[item] == nullptr) return;

    const size_t stride = item != 0 ? Shape::kAttentionRowStride : Shape::kTokenRowStride;
    const int vectors = static_cast<int>(stride / 64);

    for (int row = 0; row < job->rows; row++) {
        const int source = job->source_rows[row];
        if (source == row) continue;

        auto * destination = vector::vectors(job->arrays[item] + static_cast<size_t>(row) * stride);
        if (source < 0) {
            for (int k = 0; k < vectors; k++) destination[k] = Vector<_Float16>::zero();
        } else {
            const auto * x = vector::vectors(job->arrays[item] + static_cast<size_t>(source) * stride);
            for (int k = 0; k < vectors; k++) destination[k] = x[k];
        }
    }
}

constexpr uint32_t kMinusInfinityBits = 0xff800000u;
constexpr float kLog2e = 1.4426950408889634f;

float log_sigmoid(float z) {
    return z >= 0 ? -log1pf(expf(-z)) : z - log1pf(expf(z));
}

inline float horizontal_max_f32(Vector<float> v) {
    alignas(128) float lanes[32];
    store(lanes, vector::max_to_all_lanes(v));
    return lanes[0];
}

inline const Vector<float> * similarity_row(const AssignmentJob * job, int row) {
    return vector::vectors(job->similarity + static_cast<size_t>(row) * job->stride);
}

[[gnu::always_inline]] inline void row_argmax_step(const Vector<float> * const * rows,
                                                   const Vector<float> * column_terms, Vector<int32_t> lane,
                                                   Mask last_lanes, Vector<float> minus_infinity, int v, bool last,
                                                   Vector<float> * best, Vector<int32_t> * argument) {
    const Vector<int32_t> index = lane + 32 * v;
#pragma clang loop unroll(full)
    for (int q = 0; q < 2; q++) {
        Vector<float> x = rows[q][v] + rows[q][v] + column_terms[v];
        if (last) x = select(last_lanes, x, minus_infinity);
        const Mask greater = x > best[q];
        best[q] = select(greater, x, best[q]);
        argument[q] = select(greater, index, argument[q]);
    }
}

template <class Shape>
void compute_matchability(void * context, int item, int) {
    constexpr int kVectors = Shape::kTokenRowStride / 64;
    const auto * job = static_cast<const MatchabilityJob *>(context);
    const auto * weights = vector::vectors(job->parameters);
    Vector<float> z = Vector<float>::zero();

    for (int first_row = 32 * item; first_row < 32 * item + 32; first_row += 4) {
        Vector<float> sums[4];
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; q++) sums[q] = Vector<float>::zero();

#pragma clang loop unroll(full)
        for (int k = 0; k < kVectors; k++) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; q++) {
                const VectorPair<float> x = to_float32(
                    vector::vectors(job->token_rows + static_cast<size_t>(first_row + q) * Shape::kTokenRowStride)[k]);
                sums[q] = sums[q] + (x.low() * weights[2 * k] + x.high() * weights[2 * k + 1]);
            }
        }

        vector::sum_to_all_lanes_batch<4>(sums);
#pragma clang loop unroll(full)
        for (int q = 0; q < 4; q++) z = slide_down(sums[q], z, 4);
    }

    alignas(128) float logits[32];
    store(logits, z + job->parameters[Shape::kTokenRowStride]);
    for (int i = 0; i < 32; i++) {
        const int row = 32 * item + i;
        const bool token =
            row < job->first_image_tokens ||
            (row >= job->second_image_first_row && row < job->second_image_first_row + job->second_image_tokens);
        job->log_sigmoids[row] = token ? log_sigmoid(logits[i]) : 0.0f;
    }
}

template <class Shape>
void write_similarity_weights(void * context, int item, int) {
    constexpr int kTiles = similarity_k_tiles<Shape>();
    const auto * job = static_cast<const SimilarityWeightsJob *>(context);
    Vector<uint32_t> * tiles = job->stream + static_cast<size_t>(item) * (kTiles + 1) * 16;
    Vector<uint32_t> scratch_a[32];
    Vector<uint32_t> scratch_b[32];
    const _Float16 * rows = job->second_image_descriptors + static_cast<size_t>(32 * item) * Shape::kTokenRowStride;

    for (int v = 0; v < kTiles / 2; v++) {
        vector::transpose_words_32x32(rows + v * 64, Shape::kTokenRowStride * 2, 32, tiles + v * 32,
                                      tiles + v * 32 + 16, scratch_b, scratch_a);
    }

    tiles[16 * kTiles] = Vector<uint32_t>::splat(0x3C00);
    for (int k = 1; k < 16; k++) tiles[16 * kTiles + k] = Vector<uint32_t>::zero();
}

void row_log_sum_exp(void * context, int item, int) {
    const auto * job = static_cast<const AssignmentJob *>(context);
    const int first_row = 2 * item;
    const int rows_here = job->first_image_tokens - first_row < 2 ? 1 : 2;
    const int vectors = (job->second_image_tokens + 31) / 32;
    const Vector<float> * rows[2] = {similarity_row(job, first_row), similarity_row(job, first_row + rows_here - 1)};
    const Vector<float> minus_infinity = Vector<float>::splat_bits(kMinusInfinityBits);
    const Vector<float> log2e = Vector<float>::splat(kLog2e);
    const Mask last_lanes = Mask::first_bytes_up_to_128(4 * (job->second_image_tokens - 32 * (vectors - 1)));
    Vector<float> maxima[2] = {minus_infinity, minus_infinity};
    Vector<float> maximum_vectors[2];
    Vector<float> sums[2] = {Vector<float>::zero(), Vector<float>::zero()};

    for (int v = 0; v < vectors; v++) {
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; q++) {
            maxima[q] = max(maxima[q], v + 1 < vectors ? rows[q][v] : select(last_lanes, rows[q][v], minus_infinity));
        }
    }

    float maximum[2];
#pragma clang loop unroll(full)
    for (int q = 0; q < 2; q++) {
        maximum[q] = horizontal_max_f32(maxima[q]);
        maximum_vectors[q] = Vector<float>::splat(maximum[q]);
    }

    int v = 0;
    for (; v + 4 < vectors; v += 4) {
        Vector<float> e[8];
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; q++) {
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; k++) e[4 * q + k] = (rows[q][v + k] - maximum_vectors[q]) * log2e;
        }
        vector::exp2_batch<8>(e);
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) {
#pragma clang loop unroll(full)
            for (int q = 0; q < 2; q++) sums[q] = sums[q] + e[4 * q + k];
        }
    }
    {
        Vector<float> e[8];
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; q++) {
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; k++) {
                e[4 * q + k] = ((v + k < vectors ? rows[q][v + k] : maximum_vectors[q]) - maximum_vectors[q]) * log2e;
            }
        }
        vector::exp2_batch<8>(e);
        for (int k = 0; k < 4 && v + k < vectors; k++) {
            for (int q = 0; q < 2; q++) {
                sums[q] = sums[q] + (v + k + 1 < vectors ? e[4 * q + k]
                                                         : select(last_lanes, e[4 * q + k], Vector<float>::zero()));
            }
        }
    }

    for (int q = 0; q < rows_here; q++) job->row_lse[first_row + q] = maximum[q] + logf(horizontal_sum(sums[q]));
}

void column_log_sum_exp(void * context, int item, int) {
    const auto * job = static_cast<const AssignmentJob *>(context);
    const int column_vectors = job->stride / 32;
    const int count = column_vectors - 2 * item < 2 ? 1 : 2;
    const int columns[2] = {2 * item, 2 * item + count - 1};
    const Vector<float> minus_infinity = Vector<float>::splat_bits(kMinusInfinityBits);
    const Vector<float> log2e = Vector<float>::splat(kLog2e);
    Vector<float> maxima[2] = {minus_infinity, minus_infinity};
    Vector<float> sums[2] = {Vector<float>::zero(), Vector<float>::zero()};

    for (int i = 0; i < job->first_image_tokens; i++) {
        const auto * row = vector::vectors(job->similarity + static_cast<size_t>(i) * job->stride);
        maxima[0] = max(maxima[0], row[columns[0]]);
        maxima[1] = max(maxima[1], row[columns[1]]);
    }

    int i = 0;
    for (; i + 4 <= job->first_image_tokens; i += 4) {
        Vector<float> e[8];
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; q++) {
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; k++) {
                e[4 * q + k] =
                    (vector::vectors(job->similarity + static_cast<size_t>(i + k) * job->stride)[columns[q]] -
                     maxima[q]) *
                    log2e;
            }
        }
        vector::exp2_batch<8>(e);
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) {
            sums[0] = sums[0] + e[k];
            sums[1] = sums[1] + e[4 + k];
        }
    }
    if (i < job->first_image_tokens) {
        Vector<float> e[8];
#pragma clang loop unroll(full)
        for (int q = 0; q < 2; q++) {
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; k++) {
                e[4 * q + k] =
                    ((i + k < job->first_image_tokens
                          ? vector::vectors(job->similarity + static_cast<size_t>(i + k) * job->stride)[columns[q]]
                          : maxima[q]) -
                     maxima[q]) *
                    log2e;
            }
        }
        vector::exp2_batch<8>(e);
        for (int k = 0; k < 4 && i + k < job->first_image_tokens; k++) {
            sums[0] = sums[0] + e[k];
            sums[1] = sums[1] + e[4 + k];
        }
    }

    for (int q = 0; q < count; q++) {
        alignas(128) float lane_maxima[32];
        alignas(128) float lane_sums[32];
        store(lane_maxima, maxima[q]);
        store(lane_sums, sums[q]);
        for (int k = 0; k < 32 && 32 * columns[q] + k < job->second_image_tokens; k++) {
            job->column_lse[32 * columns[q] + k] = lane_maxima[k] + logf(lane_sums[k]);
        }
    }
}

void row_argmax(void * context, int item, int) {
    const auto * job = static_cast<const AssignmentJob *>(context);
    const int first_row = 2 * item;
    const int rows_here = job->first_image_tokens - first_row < 2 ? 1 : 2;
    const int vectors = (job->second_image_tokens + 31) / 32;
    const Vector<float> * rows[2] = {similarity_row(job, first_row), similarity_row(job, first_row + rows_here - 1)};
    const auto * column_terms = vector::vectors(job->column_terms);
    const Mask last_lanes = Mask::first_bytes_up_to_128(4 * (job->second_image_tokens - 32 * (vectors - 1)));
    const Vector<float> minus_infinity = Vector<float>::splat_bits(kMinusInfinityBits);
    const Vector<int32_t> lane = vector::load(job->lane_indices);
    Vector<float> best[2] = {minus_infinity, minus_infinity};
    Vector<int32_t> argument[2] = {Vector<int32_t>::zero(), Vector<int32_t>::zero()};

    for (int v = 0; v + 1 < vectors; v++) {
        row_argmax_step(rows, column_terms, lane, last_lanes, minus_infinity, v, false, best, argument);
    }
    row_argmax_step(rows, column_terms, lane, last_lanes, minus_infinity, vectors - 1, true, best, argument);

    for (int q = 0; q < rows_here; q++) {
        alignas(128) float best_values[32];
        alignas(128) int32_t best_arguments[32];
        store(best_values, best[q]);
        store(best_arguments, argument[q]);

        int k = 0;
        for (int l = 1; l < 32; l++) {
            if (best_values[l] > best_values[k] ||
                (best_values[l] == best_values[k] && best_arguments[l] < best_arguments[k])) {
                k = l;
            }
        }

        job->row_matches[first_row + q] = best_arguments[k];
        job->row_max_scores[first_row + q] =
            best_values[k] - job->row_lse[first_row + q] + job->first_log_sigmoids[first_row + q];
    }
}

void column_argmax(void * context, int item, int) {
    const auto * job = static_cast<const AssignmentJob *>(context);
    Vector<float> best = Vector<float>::splat_bits(kMinusInfinityBits);
    Vector<int32_t> argument = Vector<int32_t>::zero();

    for (int i = 0; i < job->first_image_tokens; i++) {
        const auto * row = vector::vectors(job->similarity + static_cast<size_t>(i) * job->stride);
        const Vector<float> x = row[item] + row[item] + job->row_terms[i];
        const Mask greater = x > best;
        best = select(greater, x, best);
        argument = select(greater, Vector<int32_t>::splat(i), argument);
    }

    alignas(128) int32_t best_arguments[32];
    store(best_arguments, argument);
    for (int k = 0; k < 32 && 32 * item + k < job->second_image_tokens; k++) {
        job->column_matches[32 * item + k] = best_arguments[k];
    }
}

void filter_matches(void * context, int item, int) {
    auto * job = static_cast<MatchFilterJob *>(context);
    int matches = 0;

    for (int i = 32 * item; i < 32 * item + 32 && i < job->first_image_tokens; i++) {
        const int k = job->row_matches[i];
        const int mutual = job->column_matches[k] == i;
        const float score = mutual ? expf(job->row_max_scores[i]) : 0.0f;
        job->match_scores[job->first_keypoints[i]] = score;
        if (mutual && score > job->threshold) {
            job->matches[job->first_keypoints[i]] = job->second_keypoints[k];
            matches++;
        }
    }

    job->match_count.fetch_add(matches);
}

alignas(128) constexpr int32_t kLaneIndices[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                                   16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

template <class V>
runtime::Result<bool> runs_precisely(runtime::Session & session, const PreciseAttentionArguments & arguments) {
    if constexpr (V::kPreciseScoreBound > 0.0f) {
        const runtime::Result<float> bound = attention_score_bound(session, arguments);
        if (!bound) return std::unexpected(bound.error());
        return *bound > V::kPreciseScoreBound;
    } else {
        return false;
    }
}

constexpr int kMaximumTokenRowStride = SuperPointLightGlue::kTokenRowStride;
constexpr int kMaximumTableRowHalfwords = 2 * 128;
constexpr int kParameterFloats = 4 * SuperPointLightGlue::kDimensions + 128;
static_assert(kMaximumTokenRowStride >= XFeatLightGlue::kTokenRowStride &&
              kMaximumTableRowHalfwords >= 2 * XFeatLightGlue::kHeadStride &&
              kMaximumTableRowHalfwords >= 2 * SuperPointLightGlue::kHeadStride &&
              kParameterFloats >= head_parameter_floats<SuperPointLightGlue>());

struct Workspace {
    int capacity;
    runtime::HeapArray<_Float16> projected_descriptors;
    runtime::HeapArray<_Float16> rotary_table;
    runtime::HeapArray<float> log_sigmoids;
    runtime::HeapArray<int> table_rows;
    runtime::HeapArray<int> source_rows;
    runtime::HeapArray<float> row_lse;
    runtime::HeapArray<float> column_lse;
    runtime::HeapArray<int> row_matches;
    runtime::HeapArray<int> column_matches;
    runtime::HeapArray<float> row_max_scores;
    runtime::HeapArray<float> column_terms;
    runtime::HeapArray<float> row_terms;
    runtime::HeapArray<float> parameters;
    runtime::HeapArray<int> first_keypoints;
    runtime::HeapArray<int> second_keypoints;
    runtime::HeapArray<float> confidence_logits;
    runtime::HeapArray<float> matchability_logits;
};

runtime::Status allocate_workspace(Workspace & workspace) {
    if (workspace.capacity != 0) return {};

    const size_t rows = kMaximumTokens;
    bool allocated = runtime::allocate(workspace.projected_descriptors, rows * kMaximumTokenRowStride);
    allocated &= runtime::allocate(workspace.rotary_table, (rows + 1) * kMaximumTableRowHalfwords);
    allocated &= runtime::allocate(workspace.log_sigmoids, rows);
    allocated &= runtime::allocate(workspace.table_rows, rows);
    allocated &= runtime::allocate(workspace.source_rows, rows);
    allocated &= runtime::allocate(workspace.row_lse, rows);
    allocated &= runtime::allocate(workspace.column_lse, rows);
    allocated &= runtime::allocate(workspace.row_matches, rows);
    allocated &= runtime::allocate(workspace.column_matches, rows);
    allocated &= runtime::allocate(workspace.row_max_scores, rows);
    allocated &= runtime::allocate(workspace.column_terms, rows);
    allocated &= runtime::allocate(workspace.row_terms, rows);
    allocated &= runtime::allocate(workspace.parameters, kParameterFloats);
    allocated &= runtime::allocate(workspace.first_keypoints, rows);
    allocated &= runtime::allocate(workspace.second_keypoints, rows);
    allocated &= runtime::allocate(workspace.confidence_logits, rows);
    allocated &= runtime::allocate(workspace.matchability_logits, rows);
    if (!allocated) {
        workspace = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }

    workspace.capacity = kMaximumTokens;
    return {};
}

inline const uint8_t * block_part(const LayerWeights & model, int layer, int block, int which) {
    return model.part<uint8_t>(protocol::lightglue::block_part_reference(layer, block, which));
}

struct DescriptorRowsJob {
    _Float16 * rows;
    int row_stride;
    int input_dimensions;
    const _Float16 * first_descriptors;
    const _Float16 * second_descriptors;
    int first_image_tokens;
    int second_image_tokens;
    int second_image_first_row;
};

inline const _Float16 * descriptor_of_row(const DescriptorRowsJob * job, int row) {
    const auto dimensions = static_cast<size_t>(job->input_dimensions);
    if (row < job->first_image_tokens) return job->first_descriptors + static_cast<size_t>(row) * dimensions;
    if (row >= job->second_image_first_row && row < job->second_image_first_row + job->second_image_tokens) {
        return job->second_descriptors + static_cast<size_t>(row - job->second_image_first_row) * dimensions;
    }
    return nullptr;
}

void write_descriptor_rows(void * context, int item, int) {
    const auto * job = static_cast<const DescriptorRowsJob *>(context);
    const int vectors = job->input_dimensions / 64;
    const uint32_t item_bytes = static_cast<uint32_t>(32 * 2 * job->input_dimensions);
    const _Float16 * const ahead = descriptor_of_row(job, (item + 2) * 32);
    if (ahead) vector::prefetch_to_l2(ahead, item_bytes, item_bytes, 1);

    for (int row = item * 32; row < item * 32 + 32; row++) {
        auto * destination = vector::vectors(job->rows + static_cast<size_t>(row) * job->row_stride);
        const _Float16 * source = descriptor_of_row(job, row);
        for (int k = 0; k < vectors; k++)
            destination[k] = source ? vector::vectors(source)[k] : Vector<_Float16>::zero();
    }
}

void zero_rows(_Float16 * rows, int row_stride, int first, int end, int first_vector, int vectors) {
    for (int row = first; row < end; row++) {
        for (int k = first_vector; k < vectors; k++) {
            vector::vectors(rows + static_cast<size_t>(row) * row_stride)[k] = Vector<_Float16>::zero();
        }
    }
}

template <class Shape>
void copy_head_parameters(float * destination, const uint8_t * source) {
    memcpy(destination, source, Shape::kDimensions * 4);
    for (int k = Shape::kDimensions; k < Shape::kTokenRowStride; k++) destination[k] = 0.0f;
    memcpy(destination + Shape::kTokenRowStride, source + Shape::kDimensions * 4, 4);
}

struct CallGuard {
    std::atomic<int> in_use;
};

struct MatchState {
    int first_image_tokens;
    int second_image_tokens;
    int second_image_first_row;
    int rows;
    int last_layer;
    runtime::StageTimer timer;
    runtime::StageTimer stage;
};

struct MatchArguments {
    const Arguments * call;
    const Features * first;
    const Features * second;
    LayerWeights weights;
    Workspace * workspace;
    MatchState * state;
    int first_image_keypoints;
    int second_image_keypoints;
};

template <class Shape>
struct MatchLayout {
    static constexpr MatchArguments planned() {
        return MatchArguments{nullptr, nullptr, nullptr, LayerWeights{nullptr, nullptr}, nullptr, nullptr, 1024, 1024};
    }
    static constexpr int first_rows(const MatchArguments & a) { return scalar::round_up(a.first_image_keypoints, 32); }
    static constexpr int second_rows(const MatchArguments & a) {
        return scalar::round_up(a.second_image_keypoints, 32);
    }
    static constexpr int rows(const MatchArguments & a) { return first_rows(a) + second_rows(a); }
    static constexpr size_t bytes(const MatchArguments & a, const TokenRows *) {
        return static_cast<size_t>(rows(a)) * Shape::kTokenRowStride * 2;
    }
    static constexpr size_t bytes(const MatchArguments & a, const AttentionRows<Shape> *) {
        return static_cast<size_t>(3) * rows(a) * Shape::kAttentionRowStride * 2;
    }
    static constexpr size_t bytes(const MatchArguments & a, const SimilarityWeights *) {
        return static_cast<size_t>(second_rows(a) / 32) * (similarity_k_tiles<Shape>() + 1) * fp16::kBytes;
    }
    static constexpr size_t bytes(const MatchArguments & a, const SimilarityRows *) {
        return static_cast<size_t>(first_rows(a)) * second_rows(a) * 4;
    }
    static constexpr size_t bytes(const MatchArguments & a, const PackedKeys *, size_t room) {
        return AttendLayout<Shape>::group_bytes(rows(a) / 32, room);
    }
    static constexpr size_t bytes(const MatchArguments & a, const PackedValues *, size_t room) {
        return AttendLayout<Shape>::group_bytes(rows(a) / 32, room);
    }
    static _Float16 * keys(const MatchArguments & a, _Float16 * queries) {
        return queries + static_cast<size_t>(rows(a)) * Shape::kAttentionRowStride;
    }
    static _Float16 * values(const MatchArguments & a, _Float16 * queries) {
        return queries + static_cast<size_t>(2) * rows(a) * Shape::kAttentionRowStride;
    }
};

template <class... Edges>
using Match = schedule::Placed<MatchArguments, Edges...>;

struct LayerArguments : MatchArguments {
    int layer;

    static LayerArguments of(const MatchArguments & a, int layer) { return LayerArguments{a, layer}; }
};

template <class... Edges>
using Layer = schedule::Placed<LayerArguments, Edges...>;

template <class Shape>
struct Layers {
    static constexpr int count(const MatchArguments &) { return Shape::kLayers; }
};

template <int kStage>
struct Lap {
    static runtime::Status run(const MatchArguments & a) {
        a.state->timer.lap(kStage);
        return {};
    }
};

struct StartStage {
    static runtime::Status run(const MatchArguments & a) {
        a.state->stage = runtime::StageTimer(a.call->statistics);
        return {};
    }
};

template <int kStage>
struct StageLap {
    static runtime::Status run(const MatchArguments & a) {
        a.state->stage.lap(kStage);
        return {};
    }
};

template <class Shape>
using DescriptorRows = std::conditional_t<Shape::kInputProjection, AttentionRows<Shape>, TokenRows>;

template <class Shape>
struct WriteDescriptorRows {
    static runtime::Status run(runtime::Session & session, const Match<schedule::Writes<DescriptorRows<Shape>>> & a) {
        const MatchState & state = *a.state;
        DescriptorRowsJob job{a.template write<DescriptorRows<Shape>>(),
                              Shape::kInputProjection ? Shape::kInputDimensions : Shape::kTokenRowStride,
                              Shape::kInputDimensions,
                              a.first->descriptors.get(),
                              a.second->descriptors.get(),
                              state.first_image_tokens,
                              state.second_image_tokens,
                              state.second_image_first_row};
        return runtime::parallel_for(session, runtime::kHvxThreads, state.rows / 32, write_descriptor_rows, &job);
    }
};

template <class Shape>
struct ClearTokenColumns {
    static runtime::Status run(const Match<schedule::Writes<TokenRows>> & a) {
        zero_rows(a.template write<TokenRows>(), Shape::kTokenRowStride, 0, a.state->rows, Shape::kDimensions / 64,
                  Shape::kTokenRowStride / 64);
        return {};
    }
};

template <class Shape>
struct InputProjection {
    static ProjectionArguments of(
        const Match<schedule::Reads<AttentionRows<Shape>>, schedule::Updates<TokenRows>> & a) {
        return ProjectionArguments{
            a.template read<AttentionRows<Shape>>(),
            Shape::kInputDimensions,
            a.weights.template part<uint8_t>(protocol::lightglue::input_projection_reference(Shape::kLayers)),
            a.template write<TokenRows>(),
            Shape::kTokenRowStride,
            nullptr,
            0,
            nullptr,
            a.state->rows};
    }
};

template <class Shape>
struct ClearTokenPadding {
    static runtime::Status run(const Match<schedule::Updates<TokenRows>> & a) {
        const MatchState & state = *a.state;
        _Float16 * tokens = a.template write<TokenRows>();
        zero_rows(tokens, Shape::kTokenRowStride, state.first_image_tokens, state.second_image_first_row, 0,
                  Shape::kTokenRowStride / 64);
        zero_rows(tokens, Shape::kTokenRowStride, state.second_image_first_row + state.second_image_tokens, state.rows,
                  0, Shape::kTokenRowStride / 64);
        return {};
    }
};

template <class Shape>
using InputEntries = std::conditional_t<
    Shape::kInputProjection,
    schedule::Sequence<
        schedule::Serial<ClearTokenColumns<Shape>>,
        schedule::Bound<ProjectionSchedule<Shape::kInputDimensions, Shape::kDimensions>, InputProjection<Shape>>,
        schedule::Serial<ClearTokenPadding<Shape>>>,
    schedule::Sequence<>>;

template <class V>
struct WriteRotaryTable {
    using Shape = typename V::Shape;

    static runtime::Status run(runtime::Session & session, const MatchArguments & a) {
        const MatchState & state = *a.state;
        Workspace & workspace = *a.workspace;
        float frequencies[Shape::kHeadDimensions];
        memcpy(frequencies,
               a.weights.template part<uint8_t>(protocol::lightglue::positional_encoding_reference(Shape::kLayers)),
               sizeof frequencies);
        RotaryTableJob job{workspace.rotary_table.get(),
                           {a.first->keypoints.get(), a.second->keypoints.get()},
                           frequencies,
                           state.first_image_tokens,
                           state.second_image_tokens,
                           state.second_image_first_row,
                           state.rows,
                           {},
                           {}};
        for (int image = 0; image < 2; image++) {
            const int height = image != 0 ? a.second->height : a.first->height;
            const int width = image != 0 ? a.second->width : a.first->width;
            const int longer = width > height ? width : height;
            job.half_size[image][0] = V::kPixelKeypoints ? 0.5f * static_cast<float>(width) : 0.0f;
            job.half_size[image][1] = V::kPixelKeypoints ? 0.5f * static_cast<float>(height) : 0.0f;
            job.half_max_size[image] = V::kPixelKeypoints ? 0.5f * static_cast<float>(longer) : 1.0f;
        }
        const runtime::Status status =
            runtime::parallel_for(session, runtime::kHvxThreads, state.rows / 32, compute_rotary_rows<Shape>, &job);
        if (!status) return status;
        memset(workspace.rotary_table.get() + static_cast<size_t>(state.rows) * 2 * Shape::kHeadStride, 0,
               4 * Shape::kHeadStride);

        for (int i = 0; i < state.rows; i++) workspace.table_rows[i] = i;
        for (int i = 0; i < a.first_image_keypoints; i++) workspace.first_keypoints[i] = i;
        for (int i = 0; i < a.second_image_keypoints; i++) workspace.second_keypoints[i] = i;
        return {};
    }
};

template <class Shape>
struct FirstProjection {
    static BlockPipelineArguments of(
        const Match<schedule::Reads<TokenRows>, schedule::Writes<AttentionRows<Shape>>> & a) {
        _Float16 * queries = a.template write<AttentionRows<Shape>>();
        BlockPipelineArguments projection{};
        projection.token_rows = const_cast<_Float16 *>(a.template read<TokenRows>());
        projection.rows = a.state->rows;
        projection.weights[3] = block_part(a.weights, 0, 0, part::kQkv);
        projection.projection_blocks = 3 * Shape::kTiles;
        projection.projection_rows[0] = queries;
        projection.projection_rows[1] = MatchLayout<Shape>::keys(a, queries);
        projection.projection_rows[2] = MatchLayout<Shape>::values(a, queries);
        return projection;
    }
};

struct CountLayerTokens {
    static runtime::Status run(const LayerArguments & a) {
        a.call->statistics[stat::kFirstLayerTokens + a.layer] =
            a.state->first_image_tokens + a.state->second_image_tokens;
        return {};
    }
};

template <class Shape, int kBlock>
struct PrepareAttentionRows {
    static runtime::Status run(runtime::Session & session, const Layer<schedule::Updates<AttentionRows<Shape>>> & a) {
        const MatchState & state = *a.state;
        _Float16 * queries = a.template write<AttentionRows<Shape>>();
        _Float16 * keys = MatchLayout<Shape>::keys(a, queries);
        _Float16 * values = MatchLayout<Shape>::values(a, queries);
        for (_Float16 * rows : {queries, keys, values}) {
            zero_rows(rows, Shape::kAttentionRowStride, state.first_image_tokens, state.second_image_first_row, 0,
                      Shape::kAttentionRowStride / 64);
            zero_rows(rows, Shape::kAttentionRowStride, state.second_image_first_row + state.second_image_tokens,
                      state.rows, 0, Shape::kAttentionRowStride / 64);
        }
        if constexpr (kBlock == 0) {
            RotationJob job{queries, keys, a.workspace->rotary_table.get(), state.rows, a.workspace->table_rows.get()};
            return runtime::parallel_for(session, runtime::kHvxThreads,
                                         (state.rows + kRotationRowsPerItem - 1) / kRotationRowsPerItem,
                                         rotate_rows<Shape>, &job);
        } else {
            static_cast<void>(session);
            return {};
        }
    }
};

template <class Shape, int kBlock>
struct Attention {
    static AttentionArguments of(const Layer<schedule::Updates<AttentionRows<Shape>>> & a) {
        const MatchState & state = *a.state;
        _Float16 * queries = a.template write<AttentionRows<Shape>>();
        _Float16 * keys = MatchLayout<Shape>::keys(a, queries);
        return AttentionArguments{queries,
                                  kBlock != 0 ? queries : keys,
                                  MatchLayout<Shape>::values(a, queries),
                                  keys,
                                  state.rows / 32,
                                  kBlock != 0,
                                  state.first_image_tokens,
                                  state.second_image_first_row,
                                  state.second_image_tokens};
    }
};

template <class V, int kBlock>
struct PreciseAttention {
    using Shape = typename V::Shape;
    using Uses = Layer<schedule::Updates<AttentionRows<Shape>>>;
    static constexpr int kKeySegments[2] = {1, 0};
    static constexpr size_t kFixedVtcmBytes = 0;

    template <class F>
    [[gnu::always_inline]] static auto with(const Uses & a, F function) {
        const MatchState & state = *a.state;
        _Float16 * queries = a.template write<AttentionRows<Shape>>();
        _Float16 * keys = MatchLayout<Shape>::keys(a, queries);
        const int first_tokens[2] = {0, state.second_image_first_row};
        const int token_counts[2] = {state.first_image_tokens, state.second_image_tokens};
        const PreciseAttentionArguments precise{queries,
                                                kBlock != 0 ? queries : keys,
                                                MatchLayout<Shape>::values(a, queries),
                                                keys,
                                                Shape::kAttentionRowStride,
                                                Shape::kHeads,
                                                2,
                                                first_tokens,
                                                token_counts,
                                                kBlock != 0 ? kKeySegments : nullptr};
        return function(precise);
    }
    static runtime::Result<bool> usable(runtime::Session & session, const Uses & a) {
        return with(a, [&](const PreciseAttentionArguments & precise) { return runs_precisely<V>(session, precise); });
    }
    static size_t vtcm_bytes(const Uses & a) {
        return static_cast<size_t>(2) * Shape::kHeads * (a.state->rows / 32) * 32 * 128;
    }
    static runtime::Status run(runtime::Session & session, const Uses & a) {
        return with(a,
                    [&](const PreciseAttentionArguments & precise) { return run_precise_attention(session, precise); });
    }
};

template <class V, int kBlock>
using AttentionEntry = std::conditional_t<
    (V::kPreciseScoreBound > 0.0f),
    schedule::Either<PreciseAttention<V, kBlock>, schedule::SerialInVtcm<PreciseAttention<V, kBlock>>,
                     schedule::With<Attention<typename V::Shape, kBlock>, AttendEntries<typename V::Shape>>>,
    schedule::With<Attention<typename V::Shape, kBlock>, AttendEntries<typename V::Shape>>>;

template <class Shape, int kBlock>
struct CopyLayerNorm {
    static runtime::Status run(const LayerArguments & a) {
        memcpy(a.workspace->parameters.get(), block_part(a.weights, a.layer, kBlock, part::kLayerNorm),
               4 * Shape::kDimensions * 4);
        return {};
    }
};

template <class Shape, int kBlock>
struct OutputAndFfn {
    static BlockPipelineArguments of(
        const Layer<schedule::Updates<TokenRows>, schedule::Updates<AttentionRows<Shape>>> & a) {
        const MatchState & state = *a.state;
        _Float16 * queries = a.template write<AttentionRows<Shape>>();
        _Float16 * keys = MatchLayout<Shape>::keys(a, queries);
        _Float16 * values = MatchLayout<Shape>::values(a, queries);
        const bool next_projections = kBlock == 0 || a.layer + 1 < Shape::kLayers;
        BlockPipelineArguments pipeline;
        pipeline.attention_output = keys;
        pipeline.token_rows = a.template write<TokenRows>();
        pipeline.rows = state.rows;
        pipeline.weights[0] = block_part(a.weights, a.layer, kBlock, part::kOutput);
        pipeline.weights[1] = block_part(a.weights, a.layer, kBlock, part::kFfn1);
        pipeline.weights[2] = block_part(a.weights, a.layer, kBlock, part::kFfn2);
        pipeline.weights[3] =
            next_projections ? block_part(a.weights, a.layer + kBlock, kBlock ^ 1, part::kQkv) : nullptr;
        pipeline.layer_norm = a.workspace->parameters.get();
        pipeline.projection_blocks = (kBlock != 0 ? 3 : 2) * Shape::kTiles;
        pipeline.projection_rows[0] = queries;
        pipeline.projection_rows[1] = kBlock != 0 ? keys : values;
        pipeline.projection_rows[2] = values;
        pipeline.first_image_tokens = state.first_image_tokens;
        pipeline.second_image_first_row = state.second_image_first_row;
        pipeline.second_image_tokens = state.second_image_tokens;
        return pipeline;
    }
};

template <class V, int kBlock>
using BlockEntries =
    schedule::Sequence<schedule::Serial<StartStage>, schedule::Serial<PrepareAttentionRows<typename V::Shape, kBlock>>,
                       schedule::Serial<StageLap<stat::kHvxPassesMicroseconds>>, AttentionEntry<V, kBlock>,
                       schedule::Serial<StageLap<stat::kAttentionMicroseconds>>,
                       schedule::Serial<CopyLayerNorm<typename V::Shape, kBlock>>, schedule::Serial<StartStage>,
                       schedule::Bound<BlockSchedule<typename V::Shape>, OutputAndFfn<typename V::Shape, kBlock>>,
                       schedule::Serial<StageLap<stat::kOutputAndFfnMicroseconds>>>;

template <class Shape>
struct PruneTokens {
    static runtime::Status run(runtime::Session & session,
                               const Layer<schedule::Updates<TokenRows>, schedule::Updates<AttentionRows<Shape>>> & a) {
        const float depth_confidence = a.call->depth_confidence;
        const float width_confidence = a.call->width_confidence;
        if (a.layer + 1 >= Shape::kLayers || !(depth_confidence > 0 || width_confidence > 0)) return {};

        MatchState & state = *a.state;
        Workspace & workspace = *a.workspace;
        _Float16 * tokens = a.template write<TokenRows>();
        _Float16 * queries = a.template write<AttentionRows<Shape>>();
        const float layer_threshold = confidence_threshold(a.layer, Shape::kLayers);
        if (depth_confidence > 0) {
            copy_head_parameters<Shape>(workspace.parameters.get(),
                                        a.weights.template part<uint8_t>(
                                            protocol::lightglue::token_confidence_reference(Shape::kLayers, a.layer)));
        }
        if (width_confidence > 0) {
            copy_head_parameters<Shape>(
                workspace.parameters.get() + matchability_parameters<Shape>(),
                a.weights.template part<uint8_t>(protocol::lightglue::matchability_reference(Shape::kLayers, a.layer)));
        }
        HeadJob head_job{tokens,
                         workspace.parameters.get(),
                         workspace.confidence_logits.get(),
                         workspace.matchability_logits.get(),
                         depth_confidence > 0,
                         width_confidence > 0};
        runtime::Status status =
            runtime::parallel_for(session, runtime::kHvxThreads, state.rows / 32, evaluate_heads<Shape>, &head_job);
        if (!status) return status;

        const int n0 = state.first_image_tokens;
        const int n1 = state.second_image_tokens;
        const int n0p = state.second_image_first_row;
        if (depth_confidence > 0) {
            const float low_limit = sigmoid_threshold_logit(layer_threshold, 0);
            int low = 0;
            for (int i = 0; i < n0; i++) low += workspace.confidence_logits[i] < low_limit;
            for (int i = 0; i < n1; i++) low += workspace.confidence_logits[n0p + i] < low_limit;
            if (1.0f -
                    static_cast<float>(low) / static_cast<float>(a.first_image_keypoints + a.second_image_keypoints) >
                depth_confidence) {
                state.last_layer = a.layer;
            }
        }
        if (state.last_layer == a.layer || !(width_confidence > 0)) return {};

        const float confidence_limit = sigmoid_threshold_logit(layer_threshold, 1);
        const float matchability_limit =
            sigmoid_threshold_logit(static_cast<float>(static_cast<_Float16>(1.0f - width_confidence)), 1);
        const int kept0 =
            keep_tokens(workspace.table_rows.get(), workspace.first_keypoints.get(), workspace.source_rows.get(),
                        workspace.confidence_logits.get(), workspace.matchability_logits.get(), confidence_limit,
                        matchability_limit, depth_confidence > 0, 0, n0, 0);
        const int kept0_padded = scalar::round_up(kept0, 32);
        const int kept1 =
            keep_tokens(workspace.table_rows.get(), workspace.second_keypoints.get(), workspace.source_rows.get(),
                        workspace.confidence_logits.get(), workspace.matchability_logits.get(), confidence_limit,
                        matchability_limit, depth_confidence > 0, n0p, n1, kept0_padded);
        if (kept0 == n0 && kept1 == n1) return {};

        const int zero_table_row = MatchLayout<Shape>::rows(a);
        state.first_image_tokens = kept0;
        state.second_image_tokens = kept1;
        state.second_image_first_row = kept0_padded;
        state.rows = kept0_padded + scalar::round_up(kept1, 32);
        for (int row = kept0; row < kept0_padded; row++) {
            workspace.source_rows[row] = -1;
            workspace.table_rows[row] = zero_table_row;
        }
        for (int row = kept0_padded + kept1; row < state.rows; row++) {
            workspace.source_rows[row] = -1;
            workspace.table_rows[row] = zero_table_row;
        }

        MoveJob move_job{
            {tokens, queries, MatchLayout<Shape>::keys(a, queries), MatchLayout<Shape>::values(a, queries)},
            workspace.source_rows.get(),
            state.rows};
        return runtime::parallel_for(session, runtime::kHvxThreads, 4, move_rows<Shape>, &move_job);
    }
};

struct LayerLap {
    static runtime::Status run(const LayerArguments & a) {
        a.state->timer.lap(stat::kFirstLayerMicroseconds + a.layer);
        return {};
    }
};

struct LayersDone {
    static bool taken(const LayerArguments & a) {
        return a.state->last_layer == a.layer || a.state->first_image_tokens == 0 || a.state->second_image_tokens == 0;
    }
};

struct ClearMatches {
    static runtime::Status run(const MatchArguments & a) {
        a.call->statistics[stat::kLayersRun] = a.state->last_layer + 1;
        for (int i = 0; i < a.first_image_keypoints; i++) {
            a.call->matches[i] = -1;
            a.call->match_scores[i] = 0.0f;
        }
        return {};
    }
};

struct TokensLeft {
    static bool usable(const MatchArguments & a) {
        return a.state->first_image_tokens != 0 && a.state->second_image_tokens != 0;
    }
};

template <class Shape>
struct ClearProjectedColumns {
    static runtime::Status run(const MatchArguments & a) {
        if constexpr (Shape::kTokenRowStride > Shape::kDimensions) {
            zero_rows(a.workspace->projected_descriptors.get(), Shape::kTokenRowStride, 0, a.state->rows,
                      Shape::kDimensions / 64, Shape::kTokenRowStride / 64);
        }
        return {};
    }
};

template <class Shape>
struct FinalProjection {
    static ProjectionArguments of(const Match<schedule::Reads<TokenRows>> & a) {
        return ProjectionArguments{a.template read<TokenRows>(),
                                   Shape::kTokenRowStride,
                                   a.weights.template part<uint8_t>(protocol::lightglue::final_projection_reference(
                                       Shape::kLayers, a.state->last_layer)),
                                   a.workspace->projected_descriptors.get(),
                                   Shape::kTokenRowStride,
                                   nullptr,
                                   0,
                                   nullptr,
                                   a.state->rows};
    }
};

template <class V>
struct WriteLogSigmoids {
    using Shape = typename V::Shape;

    static runtime::Status run(runtime::Session & session, const Match<schedule::Reads<TokenRows>> & a) {
        const MatchState & state = *a.state;
        Workspace & workspace = *a.workspace;
        if constexpr (V::kMatchability) {
            copy_head_parameters<Shape>(workspace.parameters.get(),
                                        a.weights.template part<uint8_t>(protocol::lightglue::matchability_reference(
                                            Shape::kLayers, state.last_layer)));
            MatchabilityJob job{a.template read<TokenRows>(), workspace.parameters.get(),
                                workspace.log_sigmoids.get(), state.first_image_tokens,
                                state.second_image_first_row, state.second_image_tokens};
            return runtime::parallel_for(session, runtime::kHvxThreads, state.rows / 32, compute_matchability<Shape>,
                                         &job);
        } else {
            static_cast<void>(session);
            memset(workspace.log_sigmoids.get(), 0, static_cast<size_t>(state.rows) * 4);
            return {};
        }
    }
};

template <class Shape>
struct WriteSimilarityWeights {
    static runtime::Status run(runtime::Session & session, const Match<schedule::Writes<SimilarityWeights>> & a) {
        const MatchState & state = *a.state;
        SimilarityWeightsJob job{a.workspace->projected_descriptors.get() +
                                     static_cast<size_t>(state.second_image_first_row) * Shape::kTokenRowStride,
                                 reinterpret_cast<vector::Vector<uint32_t> *>(a.template write<SimilarityWeights>())};
        return runtime::parallel_for(session, runtime::kHvxThreads, (state.rows - state.second_image_first_row) / 32,
                                     write_similarity_weights<Shape>, &job);
    }
};

template <class Shape>
struct Similarity {
    static ProjectionArguments of(
        const Match<schedule::Reads<SimilarityWeights>, schedule::Writes<SimilarityRows>> & a) {
        const MatchState & state = *a.state;
        return ProjectionArguments{a.workspace->projected_descriptors.get(),
                                   Shape::kTokenRowStride,
                                   nullptr,
                                   nullptr,
                                   0,
                                   a.template write<SimilarityRows>(),
                                   state.rows - state.second_image_first_row,
                                   a.template read<SimilarityWeights>(),
                                   state.second_image_first_row};
    }
};

struct Assign {
    static runtime::Status run(runtime::Session & session, const Match<schedule::Reads<SimilarityRows>> & a) {
        MatchState & state = *a.state;
        Workspace & workspace = *a.workspace;
        const int n0 = state.first_image_tokens;
        const int n1 = state.second_image_tokens;
        const int n0p = state.second_image_first_row;
        const int n1p = state.rows - n0p;
        AssignmentJob assignment_job{a.template read<SimilarityRows>(),
                                     n0,
                                     n1,
                                     n1p,
                                     workspace.row_lse.get(),
                                     workspace.column_lse.get(),
                                     workspace.log_sigmoids.get(),
                                     workspace.row_max_scores.get(),
                                     workspace.row_matches.get(),
                                     workspace.column_matches.get(),
                                     workspace.column_terms.get(),
                                     workspace.row_terms.get(),
                                     kLaneIndices};
        runtime::Status status =
            runtime::parallel_for(session, runtime::kHvxThreads, (n0 + 1) / 2, row_log_sum_exp, &assignment_job);
        if (!status) return status;
        status = runtime::parallel_for(session, runtime::kHvxThreads, (n1p / 32 + 1) / 2, column_log_sum_exp,
                                       &assignment_job);
        if (!status) return status;

        for (int k = 0; k < n1p; k++) {
            workspace.column_terms[k] = k < n1 ? workspace.log_sigmoids[n0p + k] - workspace.column_lse[k] : 0.0f;
        }
        for (int i = 0; i < n0; i++) workspace.row_terms[i] = workspace.log_sigmoids[i] - workspace.row_lse[i];

        status = runtime::parallel_for(session, runtime::kHvxThreads, (n0 + 1) / 2, row_argmax, &assignment_job);
        if (!status) return status;
        status = runtime::parallel_for(session, runtime::kHvxThreads, n1p / 32, column_argmax, &assignment_job);
        if (!status) return status;

        MatchFilterJob filter_job{workspace.row_matches.get(),
                                  workspace.column_matches.get(),
                                  workspace.first_keypoints.get(),
                                  workspace.second_keypoints.get(),
                                  workspace.row_max_scores.get(),
                                  a.call->threshold,
                                  n0,
                                  a.call->matches,
                                  a.call->match_scores,
                                  0};
        status = runtime::parallel_for(session, runtime::kHvxThreads, (n0 + 31) / 32, filter_matches, &filter_job);
        if (!status) return status;
        a.call->statistics[stat::kMatches] = filter_job.match_count.load();
        state.timer.lap(stat::kAssignmentMicroseconds);
        return {};
    }
};

template <class V, class Shape = typename V::Shape>
using MatchGraphOf = schedule::Graph<
    MatchArguments, MatchLayout<Shape>,
    schedule::Sequence<
        schedule::Serial<WriteDescriptorRows<Shape>>, InputEntries<Shape>, schedule::Serial<WriteRotaryTable<V>>,
        schedule::Serial<Lap<stat::kSetupMicroseconds>>, schedule::Serial<StartStage>,
        schedule::Bound<FirstProjectionSchedule<Shape>, FirstProjection<Shape>>,
        schedule::Serial<StageLap<stat::kQkvGemmMicroseconds>>,
        schedule::Repeat<Layers<Shape>,
                         schedule::With<LayerArguments, schedule::Serial<CountLayerTokens>, BlockEntries<V, 0>,
                                        BlockEntries<V, 1>, schedule::Serial<PruneTokens<Shape>>,
                                        schedule::Serial<LayerLap>, schedule::Break<LayersDone>>>,
        schedule::Serial<ClearMatches>,
        schedule::Either<
            TokensLeft,
            schedule::Sequence<
                schedule::Serial<ClearProjectedColumns<Shape>>,
                schedule::Bound<ProjectionSchedule<Shape::kTokenRowStride, Shape::kDimensions>, FinalProjection<Shape>>,
                schedule::Serial<WriteLogSigmoids<V>>, schedule::Serial<WriteSimilarityWeights<Shape>>,
                schedule::Bound<SimilaritySchedule<Shape>, Similarity<Shape>>,
                schedule::Serial<Lap<stat::kFinalProjectionMicroseconds>>, schedule::Serial<Assign>>,
            schedule::Sequence<>>>>;

template <protocol::lightglue::Model kModel>
using MatchGraph = MatchGraphOf<Variant<kModel>>;

template <protocol::lightglue::Model kModel>
runtime::Status run_variant(runtime::Session & session, const Arguments & arguments) {
    using Shape = typename Variant<kModel>::Shape;
    if (!protocol::lightglue::token_confidences(kModel) &&
        (arguments.depth_confidence > 0 || arguments.width_confidence > 0)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const Features * first = feature_slot(session, arguments.first_slot);
    const Features * second = feature_slot(session, arguments.second_slot);
    const int model_slot = arguments.references[0];
    if (!session.model_mapped(model_slot) || first == nullptr || second == nullptr || first->count < 1 ||
        second->count < 1 || first->dimensions != Shape::kInputDimensions ||
        second->dimensions != Shape::kInputDimensions) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const int first_rows = scalar::round_up(first->count, 32);
    const int rows = first_rows + scalar::round_up(second->count, 32);
    MatchState state{first->count,
                     second->count,
                     first_rows,
                     rows,
                     Shape::kLayers - 1,
                     runtime::StageTimer(arguments.statistics),
                     runtime::StageTimer(arguments.statistics)};
    if (rows > kMaximumTokens) return std::unexpected(runtime::Error::kBadParameter);

    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    Workspace * workspace = session.state<Workspace>();
    if (workspace == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (const runtime::Status status = allocate_workspace(*workspace); !status) return status;

    const MatchArguments match{
        &arguments, first,  second,       LayerWeights{session.model_base(model_slot), arguments.references},
        workspace,  &state, first->count, second->count};
    return MatchGraph<kModel>::run(session, match);
}

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    switch (arguments.model) {
        case Model::kSuperPoint:
            return run_variant<Model::kSuperPoint>(session, arguments);
        case Model::kXFeat:
            return run_variant<Model::kXFeat>(session, arguments);
        case Model::kAliked:
            return run_variant<Model::kAliked>(session, arguments);
        case Model::kLoma:
            return run_variant<Model::kLoma>(session, arguments);
    }
    return std::unexpected(runtime::Error::kBadParameter);
}

}
