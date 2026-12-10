#include "dsp/models/modules/camera_head.h"

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::camera_head {
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace camera_part = protocol::camera_head::camera_part;
namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
namespace activations = primitives::activations;
namespace int8 = tile::int8;
using protocol::camera_head::kHidden;
using protocol::camera_head::kPoseValues;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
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

struct HeadValues {
    const LayerWeights * blocks;
    LayerWeights head;
    const float * tokens;
    const _Float16 * half_tokens;
    size_t half_token_stride;
    int count;
    int groups;
    int group_tokens;
    int key_blocks;
    bool first_window_mask;
    float * pose;
};

template <class... Edges>
using Head = schedule::Placed<HeadValues, Edges...>;

struct HeadLayout {
    static constexpr HeadValues planned() {
        HeadValues a{};
        a.count = 8;
        a.groups = 1;
        a.group_tokens = 8;
        a.key_blocks = 1;
        return a;
    }
};

struct AttentionUnit {
    int16_t head;
    int16_t group;
    int16_t first;
    int16_t count;
    int16_t keys;
};

template <class F>
constexpr int attention_units(const HeadValues & a, F && unit) {
    int count = 0;
    for (int head = 0; head < kHeads; head++) {
        for (int group = 0; group < a.groups; group++) {
            const auto add = [&](int first, int queries, int keys) {
                if (queries <= 0) return;
                unit(count++,
                     AttentionUnit{static_cast<int16_t>(head), static_cast<int16_t>(group), static_cast<int16_t>(first),
                                   static_cast<int16_t>(queries), static_cast<int16_t>(keys)});
            };
            if (a.first_window_mask) {
                const int seeing = group + 1 < a.group_tokens ? group + 1 : a.group_tokens;
                add(0, seeing, seeing);
                add(seeing, a.group_tokens - seeing, 1);
                continue;
            }
            for (int first = 0; first < a.group_tokens; first += 32) {
                add(first, a.group_tokens - first < 32 ? a.group_tokens - first : 32, a.group_tokens);
            }
        }
    }
    return count;
}

constexpr int attention_unit_count(const HeadValues & a) {
    return attention_units(a, [](int, const AttentionUnit &) {});
}

constexpr size_t head_halfwords(const HeadValues & a) {
    return static_cast<size_t>(a.groups) * a.key_blocks * kHeadTiles * fp16::kHalfwords;
}

constexpr size_t token_bytes(const HeadValues & a, int width, size_t element) {
    return static_cast<size_t>(a.count) * width * element;
}

struct NormalizedTokens : schedule::Tensor<float> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kHidden, sizeof(float)); }
};

struct Residual : schedule::Tensor<float> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kHidden, sizeof(float)); }
};

struct PoseEmbedWeightsT : schedule::Tensor<float> {
    static constexpr size_t bytes(const HeadValues &) {
        return static_cast<size_t>(kPoseValues) * kHidden * sizeof(float);
    }
};

struct Modulation : schedule::Tensor<float> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, 3 * kHidden, sizeof(float)); }
};

struct Qkv : schedule::Tensor<float> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, 3 * kHidden, sizeof(float)); }
};

struct Hidden : schedule::Tensor<float> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kMlpHidden, sizeof(float)); }
};

struct Branch : schedule::Tensor<float> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kBranchHidden, sizeof(float)); }
};

struct AttentionRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kHidden, sizeof(_Float16)); }
};

struct BranchRows : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kBranchHidden, sizeof(_Float16)); }
};

struct RowTilesRegion
    : schedule::Region<Vector<uint8_t>,
                       static_cast<size_t>(kMaximumTokens / 64) * (kMlpHidden / 32) * int8::kVectors> {};

struct RowScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) {
        return static_cast<size_t>(a.count + 63) / 64 * 64 * sizeof(float);
    }
};

struct KeyTiles : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) { return kHeads * head_halfwords(a) * sizeof(_Float16); }
};

struct ValueTiles : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) { return kHeads * head_halfwords(a) * sizeof(_Float16); }
};

struct AttentionUnits : schedule::Tensor<AttentionUnit, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) {
        return static_cast<size_t>(attention_unit_count(a)) * sizeof(AttentionUnit);
    }
};

struct Prediction : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kPoseValues, sizeof(float)); }
};

struct AttentionUnitTable {
    static runtime::Status run(const Head<Writes<AttentionUnits>> & a) {
        AttentionUnit * units = a.write<AttentionUnits>();
        attention_units(a, [units](int index, const AttentionUnit & unit) { units[index] = unit; });
        return {};
    }
};

struct PoseStart {
    static runtime::Status run(const Head<Writes<Prediction>> & a) {
        const float * empty = a.head.part<float>(camera_part::kEmptyPoseTokens);
        float * prediction = a.write<Prediction>();
        for (int s = 0; s < a.count; s++) {
            for (int k = 0; k < kPoseValues; k++) prediction[s * kPoseValues + k] = empty[k];
        }
        return {};
    }
};

struct TokenRow : schedule::Staging<float, kHidden> {};

using TokenNormUses = Head<Writes<NormalizedTokens>>;

struct TokenNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HeadValues & a) { return a.count; }

    static void run(const TokenNormUses & a, schedule::Unit unit, schedule::Local<TokenRow> row) {
        const float * token = a.tokens;
        if (token != nullptr) {
            token += static_cast<size_t>(unit.index) * kHidden;
        } else {
            const _Float16 * half = a.half_tokens + static_cast<size_t>(unit.index) * a.half_token_stride;
            Vector<float> * dst = vector::vectors(row.data);
            for (int v = 0; v < kHidden / 64; v++) {
                const vector::VectorPair<float> f = vector::to_float32(vector::load_unaligned(half + 64 * v));
                dst[2 * v] = f.low();
                dst[2 * v + 1] = f.high();
            }
            token = row.data;
        }
        tile::layer_norm_row<kHidden / 32>(
            vector::vectors(token), vector::vectors(a.write<NormalizedTokens>() + static_cast<size_t>(unit.index) * kHidden),
            vector::vectors(a.head.part<float>(camera_part::kTokenNormGamma)),
            vector::vectors(a.head.part<float>(camera_part::kTokenNormBeta)), 1e-5f);
    }
};

using TokenNormSchedule = schedule::WorkerPipeline<TokenNormUses, TokenNorm>;

using PoseEmbedTransposeUses = Head<Writes<PoseEmbedWeightsT>>;

struct PoseEmbedTranspose {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kUnits = 4;
    static int units(const HeadValues &) { return kUnits; }

    static void run(const PoseEmbedTransposeUses & a, schedule::Unit unit) {
        constexpr int kVectorsPerUnit = (kHidden / 32) / kUnits;
        const float * src = a.head.part<float>(camera_part::kPoseEmbedWeights);
        float * dst = a.write<PoseEmbedWeightsT>();
        const int first_vector = unit.index * kVectorsPerUnit;
        for (int b = 0; b < kVectorsPerUnit; b++) {
            const int vec = first_vector + b;
            Vector<float> acc[kPoseValues];
            for (int k = 0; k < kPoseValues; k++) acc[k] = Vector<float>::zero();
            for (int lane = 0; lane < 32; lane++) {
                const float * row = src + static_cast<size_t>(32 * vec + lane) * kPoseValues;
                for (int k = 0; k < kPoseValues; k++) {
                    acc[k] = vector::slide_down(Vector<float>::splat(row[k]), acc[k], 4);
                }
            }
            for (int k = 0; k < kPoseValues; k++) {
                vector::store(dst + static_cast<size_t>(k) * kHidden + 32 * vec, acc[k]);
            }
        }
    }
};

using PoseEmbedTransposeSchedule = schedule::WorkerPipeline<PoseEmbedTransposeUses, PoseEmbedTranspose>;

using ModulateUses = Head<Reads<Modulation>, Reads<NormalizedTokens>, Writes<Residual>>;

struct Modulate {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HeadValues & a) { return a.count; }

    static void run(const ModulateUses & a, schedule::Unit unit) {
        const auto * m = vector::vectors(a.read<Modulation>() + static_cast<size_t>(unit.index) * 3 * kHidden);
        const auto * pt = vector::vectors(a.read<NormalizedTokens>() + static_cast<size_t>(unit.index) * kHidden);
        auto * x = vector::vectors(a.write<Residual>() + static_cast<size_t>(unit.index) * kHidden);
        tile::layer_norm_row<kHidden / 32>(pt, x, nullptr, nullptr, 1e-6f);
        for (int i = 0; i < kHidden / 32; i++) {
            x[i] = m[2 * kHidden / 32 + i] * (x[i] * (Vector<float>::splat(1.0f) + m[kHidden / 32 + i]) + m[i]) + pt[i];
        }
    }
};

using ModulateSchedule = schedule::WorkerPipeline<ModulateUses, Modulate>;

struct IterationValues : HeadValues {
    int iteration;
};

using PoseUses = schedule::Placed<IterationValues, Reads<BranchRows>, Updates<Prediction>>;

struct PoseOutput {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const IterationValues & a) { return a.count; }

    static void run(const PoseUses & a, schedule::Unit unit) {
        const Vector<_Float16> * h = vector::vectors(a.read<BranchRows>() + static_cast<size_t>(unit.index) * kBranchHidden);
        const float * weights = a.head.part<float>(camera_part::kPoseBranch2Weights);
        const float * bias = a.head.part<float>(camera_part::kPoseBranch2Bias);
        const int iteration = a.iteration;
        float * prediction = a.write<Prediction>() + static_cast<size_t>(unit.index) * kPoseValues;
        Vector<float> acc[kPoseValues];
        for (int k = 0; k < kPoseValues; k++) acc[k] = Vector<float>::zero();
        for (int v = 0; v < kBranchHidden / 64; v++) {
            const vector::VectorPair<float> x = vector::to_float32(h[v]);
            const Vector<float> x0 = x.low();
            const Vector<float> x1 = x.high();
            for (int k = 0; k < kPoseValues; k++) {
                const Vector<float> * w = vector::vectors(weights + static_cast<size_t>(k) * kBranchHidden);
                acc[k] = acc[k] + w[2 * v] * x0 + w[2 * v + 1] * x1;
            }
        }
        vector::sum_to_all_lanes_batch<kPoseValues>(acc);
        for (int k = 0; k < kPoseValues; k++) {
            const float value = bias[k] + vector::extract_lane(acc[k], 0);
            prediction[k] = iteration == 0 ? value : prediction[k] + value;
        }
        float * out = a.pose + (static_cast<size_t>(iteration) * a.count + unit.index) * kPoseValues;
        for (int k = 0; k < kPoseValues; k++) out[k] = (k >= 7 && prediction[k] < 0.0f) ? 0.0f : prediction[k];
    }
};

using PoseSchedule = schedule::WorkerPipeline<PoseUses, PoseOutput>;

struct QuadArguments {
    const float * x;
    const _Float16 * rows;
    const float * gamma;
    const float * beta;
    float epsilon;
    const float * scale;
    float * row_scales;
    _Float16 * hidden_rows;
    int count;
};

template <int kK>
struct QuadScratch : schedule::Staging<Vector<_Float16>, 4 * kK / 64> {};
struct GatherVectors : schedule::Staging<Vector<_Float16>, 4> {};

inline int quad_rows(int count, int quad) {
    const int rows = count - 4 * quad;
    return rows < 4 ? rows : 4;
}

template <int kK>
void quantize_scratch(const QuadArguments & a, int quad, int rows, const Vector<_Float16> * scratch,
                      Vector<uint8_t> * tiles) {
    const Vector<_Float16> * inputs[4];
    for (int r = 0; r < 4; r++) inputs[r] = scratch + r * (kK / 64);
    float scales[4];
    int8::quantize_quad<kK>(inputs, rows, tiles + static_cast<size_t>(quad / 16) * (kK / 32) * int8::kVectors + quad % 16,
                            scales);
    for (int r = 0; r < 4; r++) a.row_scales[4 * quad + r] = scales[r];
}

template <int kK>
[[gnu::always_inline]] inline void gather_gelu_quad(const float * x, int quad, int rows, int v, const _Float16 * table,
                                                    Vector<_Float16> * gathered, Vector<_Float16> (&inputs)[4]) {
    for (int r = 0; r < rows; r++) {
        const Vector<float> * in = vector::vectors(x + static_cast<size_t>(4 * quad + r) * kK);
        inputs[r] = to_float16(in[2 * v], in[2 * v + 1]);
        vector::gather_gelu_table(table, inputs[r], gathered + r);
    }
}

struct NormQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const QuadArguments & a, schedule::Unit unit, schedule::Local<QuadScratch<kHidden>> scratch,
                    schedule::HeldOut<RowTilesRegion> tiles) {
        const int quad = unit.index;
        const int rows = quad_rows(a.count, quad);
        const Vector<float> * inputs[4];
        Vector<_Float16> * outputs[4];
        for (int r = 0; r < 4; r++) {
            inputs[r] = vector::vectors(a.x + static_cast<size_t>(r < rows ? 4 * quad + r : 4 * quad) * kHidden);
            outputs[r] = scratch.data + r * (kHidden / 64);
        }
        tile::layer_norm_quad<kHidden / 32>(inputs, vector::vectors(a.gamma), vector::vectors(a.beta), a.epsilon,
                                            outputs);
        quantize_scratch<kHidden>(a, quad, rows, scratch.data, tiles.data);
    }
};

struct PoseEmbedQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const QuadArguments & a, schedule::Unit unit, schedule::Local<QuadScratch<kHidden>> scratch,
                    schedule::HeldOut<RowTilesRegion> tiles) {
        const int quad = unit.index;
        const int rows = quad_rows(a.count, quad);
        const Vector<float> * wt = vector::vectors(a.gamma);
        const Vector<float> * bias = vector::vectors(a.beta);
        const Vector<float> * inv_scale = vector::vectors(a.scale);
        for (int r = 0; r < rows; r++) {
            const float * prev = a.x + static_cast<size_t>(4 * quad + r) * kPoseValues;
            Vector<float> p[kPoseValues];
            for (int k = 0; k < kPoseValues; k++) p[k] = Vector<float>::splat(prev[k]);
            Vector<_Float16> * dst = scratch.data + r * (kHidden / 64);
            for (int v = 0; v < kHidden / 64; v++) {
                Vector<float> v0 = bias[2 * v];
                Vector<float> v1 = bias[2 * v + 1];
                for (int k = 0; k < kPoseValues; k++) {
                    const Vector<float> * wk = wt + static_cast<size_t>(k) * (kHidden / 32);
                    v0 = v0 + wk[2 * v] * p[k];
                    v1 = v1 + wk[2 * v + 1] * p[k];
                }
                const Vector<float> y0 = v0 * vector::sigmoid(v0) * inv_scale[2 * v];
                const Vector<float> y1 = v1 * vector::sigmoid(v1) * inv_scale[2 * v + 1];
                dst[v] = to_float16(y0, y1);
            }
        }
        quantize_scratch<kHidden>(a, quad, rows, scratch.data, tiles.data);
    }
};

struct ScaledQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const QuadArguments & a, schedule::Unit unit, schedule::Local<QuadScratch<kHidden>> scratch,
                    schedule::HeldOut<RowTilesRegion> tiles) {
        const int quad = unit.index;
        const int rows = quad_rows(a.count, quad);
        const float * scale = a.scale;
        for (int r = 0; r < rows; r++) {
            const Vector<_Float16> * in = vector::vectors(a.rows + static_cast<size_t>(4 * quad + r) * kHidden);
            for (int v = 0; v < kHidden / 64; v++) {
                scratch.data[r * (kHidden / 64) + v] =
                    in[v] * to_float16(vector::load(scale + 64 * v), vector::load(scale + 64 * v + 32));
            }
        }
        quantize_scratch<kHidden>(a, quad, rows, scratch.data, tiles.data);
    }
};

template <int kK>
struct GeluQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const QuadArguments & a, schedule::Unit unit, schedule::HeldIn<activations::GeluTable> table,
                    schedule::Local<GatherVectors> gathered, schedule::Local<QuadScratch<kK>> scratch,
                    schedule::HeldOut<RowTilesRegion> tiles) {
        const int quad = unit.index;
        const int rows = quad_rows(a.count, quad);
        const float * scale = a.scale;
        for (int v = 0; v < kK / 64; v++) {
            Vector<_Float16> x[4];
            gather_gelu_quad<kK>(a.x, quad, rows, v, table.data, gathered.data, x);
            const Vector<_Float16> s = to_float16(vector::load(scale + 64 * v), vector::load(scale + 64 * v + 32));
            for (int r = 0; r < rows; r++) {
                scratch.data[r * (kK / 64) + v] = (gathered.data[r] + max(x[r], Vector<_Float16>::zero())) * s;
            }
        }
        quantize_scratch<kK>(a, quad, rows, scratch.data, tiles.data);
    }
};

template <int kK>
struct GeluRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const QuadArguments & a, schedule::Unit unit, schedule::HeldIn<activations::GeluTable> table,
                    schedule::Local<GatherVectors> gathered) {
        const int quad = unit.index;
        const int rows = quad_rows(a.count, quad);
        for (int v = 0; v < kK / 64; v++) {
            Vector<_Float16> x[4];
            gather_gelu_quad<kK>(a.x, quad, rows, v, table.data, gathered.data, x);
            for (int r = 0; r < rows; r++) {
                vector::vectors(a.hidden_rows + static_cast<size_t>(4 * quad + r) * kK)[v] =
                    gathered.data[r] + max(x[r], Vector<_Float16>::zero());
            }
        }
    }
};

struct QuadUnits {
    static int units(const QuadArguments & a) { return (a.count + 3) / 4; }
};

template <class S>
using QuadSchedule = schedule::WorkerPipeline<QuadArguments, S, QuadUnits>;

using NormQuadSchedule = QuadSchedule<NormQuads>;
using PoseEmbedQuadSchedule = QuadSchedule<PoseEmbedQuads>;
using ScaledQuadSchedule = QuadSchedule<ScaledQuads>;
using GeluQuadSchedule = QuadSchedule<GeluQuads<kMlpHidden>>;
using GeluRowSchedule = QuadSchedule<GeluRows<kBranchHidden>>;

struct TrunkValues : HeadValues {
    LayerWeights layer;
};

template <class... Edges>
using Trunk = schedule::Placed<TrunkValues, Edges...>;

template <int kGamma, int kBeta>
struct BlockNormQuads {
    static QuadArguments of(const Trunk<Reads<Residual>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Residual>();
        q.gamma = a.layer.part<float>(kGamma);
        q.beta = a.layer.part<float>(kBeta);
        q.epsilon = 1e-5f;
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct TrunkNormQuads {
    static QuadArguments of(const Head<Reads<Residual>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Residual>();
        q.gamma = a.head.part<float>(camera_part::kTrunkNormGamma);
        q.beta = a.head.part<float>(camera_part::kTrunkNormBeta);
        q.epsilon = 1e-5f;
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct PoseEmbedQuadsOf {
    static QuadArguments of(const Head<Reads<Prediction>, Reads<PoseEmbedWeightsT>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Prediction>();
        q.gamma = a.read<PoseEmbedWeightsT>();
        q.beta = a.head.part<float>(camera_part::kPoseEmbedBias);
        q.scale = a.head.part<float>(camera_part::kModulationInverseScale);
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct OutputQuads {
    static QuadArguments of(const Trunk<Reads<AttentionRows>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.rows = a.read<AttentionRows>();
        q.scale = a.layer.part<float>(block_part::kOutputInverseScale);
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct HiddenQuads {
    static QuadArguments of(const Trunk<Reads<Hidden>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Hidden>();
        q.scale = a.layer.part<float>(block_part::kFc2InverseScale);
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct BranchQuads {
    static QuadArguments of(const Head<Reads<Branch>, Writes<BranchRows>> & a) {
        QuadArguments q{};
        q.x = a.read<Branch>();
        q.hidden_rows = a.write<BranchRows>();
        q.count = a.count;
        return q;
    }
};

struct GemmArguments {
    const float * column_scales;
    const float * bias;
    const float * row_scales;
    int rows;
    float * y;
};

template <int kK, int kGroup, int kSlotsValue>
struct WeightStream : schedule::Stream<runtime::DmaBypass::kBoth> {
    using Source = const uint8_t *;
    static constexpr int kSlots = kSlotsValue;
    static constexpr size_t kTransferBytes = static_cast<size_t>(kGroup) * int8::column_block_bytes<kK>();
    // int8::multiply passes range = 32 * 2048 - 1 to non-deep weight.b = mxmem even though only 32 KiB + 1 KiB
    // remain in the last column block; keep 32 KiB headroom so the top-most slot never crosses the end of VTCM.
    static constexpr size_t kSlotBytes = kTransferBytes + 32 * int8::kWeightBytes;
    static int transfers(const Source &, int) { return 1; }
    static schedule::Transfer transfer(const Source & stream, int segment, int) {
        constexpr uint32_t kBytes = static_cast<uint32_t>(kTransferBytes);
        return {0, stream + static_cast<size_t>(segment) * kBytes, kBytes, 1, kBytes, kBytes};
    }
    static int segment(const GemmArguments &, int unit) { return unit; }
};

template <int kKValue, int kNValue, int kGroupValue, int kSlotsValue, bool kAccumulate>
struct GemmLayout {
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    static constexpr int kGroup = kGroupValue;
    static constexpr int kRowBlocks = kMaximumTokens / 64;
    static constexpr int kUnits = (kN / 32) / kGroup;
    static_assert(kN % (32 * kGroup) == 0);
    using Weights = WeightStream<kK, kGroup, kSlotsValue>;
    struct Sums : int8::SumBuffer<kRowBlocks * kGroup> {};
    static void write(const GemmArguments & a, int row, int column, Vector<float> v) {
        Vector<float> & out = vector::vectors(a.y + static_cast<size_t>(row) * kN + column)[0];
        out = kAccumulate ? out + v : v;
    }
};

template <class L>
struct StreamGemmMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const GemmArguments & a, schedule::HeldIn<RowTilesRegion> tiles,
                    schedule::Streamed<typename L::Weights> weights, schedule::Out<typename L::Sums> sums) {
        tile::clear_integer_accumulator();
        const int row_blocks = (a.rows + 63) / 64;
        for (int rb = 0; rb < row_blocks; rb++) {
            int8::multiply<L::kK>(tiles.data + static_cast<size_t>(rb) * (L::kK / 32) * int8::kVectors, weights.data,
                                  L::kGroup, sums.data + static_cast<size_t>(rb) * L::kGroup * int8::kSumVectors);
        }
    }
};

template <class L>
struct StreamGemmWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const GemmArguments & a, schedule::Unit unit, schedule::In<typename L::Sums> sums) {
        const int rows = a.rows;
        for (int block = 0; block < L::kGroup; block++) {
            const int column = 32 * (unit.index * L::kGroup + block);
            const Vector<float> scale = vector::load(a.column_scales + column);
            const Vector<float> bias = a.bias != nullptr ? vector::load(a.bias + column) : Vector<float>::zero();
            for (int quad = 0; 4 * quad < rows; quad++) {
                Vector<float> values[4];
                int8::quad_values(sums.data + (static_cast<size_t>(quad / 16) * L::kGroup + block) * int8::kSumVectors,
                                  quad % 16, a.row_scales + 4 * quad, scale, bias, values);
                for (int r = 0; r < 4 && 4 * quad + r < rows; r++) L::write(a, 4 * quad + r, column, values[r]);
            }
        }
    }
};

template <class L>
struct StreamGemmUnits {
    static int units(const GemmArguments &) { return L::kUnits; }
};

template <class L>
using StreamGemmSchedule = schedule::Pipeline<
    GemmArguments,
    schedule::Chain<schedule::Stage<StreamGemmMultiply<L>, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<StreamGemmWrite<L>, schedule::OnWorkers<0>>>,
    StreamGemmUnits<L>>;

template <int kWeights, class L>
struct BlockWeightFeed {
    static schedule::StreamFeed<typename L::Weights> of(const TrunkValues & a) {
        return {a.layer.part<uint8_t>(kWeights), L::kUnits};
    }
};

template <int kWeights, class L>
struct HeadWeightFeed {
    static schedule::StreamFeed<typename L::Weights> of(const HeadValues & a) {
        return {a.head.part<uint8_t>(kWeights), L::kUnits};
    }
};

template <int kScales, int kBias, class Y>
struct BlockGemm {
    static GemmArguments of(const Trunk<Reads<RowScales>, Writes<Y>> & a) {
        const TrunkValues & values = a;
        return {values.layer.part<float>(kScales), values.layer.part<float>(kBias), a.template read<RowScales>(),
                values.count, a.template write<Y>()};
    }
};

template <int kScales, int kBias>
struct ResidualGemm {
    static GemmArguments of(const Trunk<Reads<RowScales>, Updates<Residual>> & a) {
        return {a.layer.part<float>(kScales), a.layer.part<float>(kBias), a.read<RowScales>(), a.count,
                a.write<Residual>()};
    }
};

template <int kScales, int kBias, class Y>
struct HeadGemm {
    static GemmArguments of(const Head<Reads<RowScales>, Writes<Y>> & a) {
        const HeadValues & values = a;
        return {values.head.part<float>(kScales), values.head.part<float>(kBias), a.template read<RowScales>(),
                values.count, a.template write<Y>()};
    }
};

using QkvLayout = GemmLayout<kHidden, 3 * kHidden, 4, 4, false>;
using OutputLayout = GemmLayout<kHidden, kHidden, 4, 4, true>;
using Fc1Layout = GemmLayout<kHidden, kMlpHidden, 4, 4, false>;
using Fc2Layout = GemmLayout<kMlpHidden, kHidden, 2, 3, true>;
using ModulationLayout = GemmLayout<kHidden, 3 * kHidden, 4, 4, false>;
using Branch1Layout = GemmLayout<kHidden, kBranchHidden, 4, 4, false>;

using QkvGemm = BlockGemm<block_part::kQkvScales, block_part::kQkvBias, Qkv>;
using OutputGemm = ResidualGemm<block_part::kOutputScales, block_part::kOutputBias>;
using Fc1Gemm = BlockGemm<block_part::kFc1Scales, block_part::kFc1Bias, Hidden>;
using Fc2Gemm = ResidualGemm<block_part::kFc2Scales, block_part::kFc2Bias>;
using ModulationGemm = HeadGemm<camera_part::kModulationScales, camera_part::kModulationBias, Modulation>;
using Branch1Gemm = HeadGemm<camera_part::kPoseBranch1Scales, camera_part::kPoseBranch1Bias, Branch>;

using KeyValueUses = Head<Reads<Qkv>, Writes<KeyTiles>, Writes<ValueTiles>>;

struct KeyValueTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HeadValues & a) { return kHeads * a.groups; }

    static void run(const KeyValueUses & a, schedule::Unit unit) {
        const int head = unit.index / a.groups;
        const int group = unit.index % a.groups;
        const int group_tokens = a.group_tokens;
        const int key_blocks = a.key_blocks;
        const float * qkv = a.read<Qkv>();
        _Float16 * out_keys = a.write<KeyTiles>();
        _Float16 * out_values = a.write<ValueTiles>();
        const size_t first_tile = static_cast<size_t>(unit.index) * key_blocks * kHeadTiles;
        for (int block = 0; block < key_blocks; block++) {
            for (int half = 0; half < 2; half++) {
                Words keys[32];
                Words values[32];
                for (int r = 0; r < 32; r++) {
                    const int token = 32 * block + r;
                    if (token >= group_tokens) {
                        keys[r] = Words::zero();
                        values[r] = Words::zero();
                        continue;
                    }
                    const float * row = qkv + static_cast<size_t>(group * group_tokens + token) * 3 * kHidden +
                                        head * kHeadDimensions + 64 * half;
                    keys[r] = vector::reinterpret<uint32_t>(
                        to_float16(vector::load(row + kHidden), vector::load(row + kHidden + 32)));
                    values[r] = vector::reinterpret<uint32_t>(
                        to_float16(vector::load(row + 2 * kHidden), vector::load(row + 2 * kHidden + 32)));
                }
                Vector<_Float16> * key_tiles = vector::vectors(
                    out_keys + (first_tile + static_cast<size_t>(block) * kHeadTiles + 2 * half) * fp16::kHalfwords);
                for (int line = 0; line < 16; line++) {
                    const vector::VectorPair<_Float16> lines =
                        fp16::lines_of_rows(vector::reinterpret<_Float16>(keys[2 * line]),
                                            vector::reinterpret<_Float16>(keys[2 * line + 1]));
                    key_tiles[line] = lines.low();
                    key_tiles[16 + line] = lines.high();
                }
                _Float16 * value_tiles = out_values + first_tile * fp16::kHalfwords;
                fp16::transpose_rows(
                    values,
                    vector::vectors(value_tiles +
                                    (static_cast<size_t>(2 * half) * key_blocks + block) * fp16::kHalfwords),
                    vector::vectors(value_tiles +
                                    (static_cast<size_t>(2 * half + 1) * key_blocks + block) * fp16::kHalfwords));
            }
        }
    }
};

using KeyValueSchedule = schedule::WorkerPipeline<KeyValueUses, KeyValueTiles>;

struct AttentionArguments {
    const AttentionUnit * units;
    const float * qkv;
    _Float16 * rows;
    int groups;
    int group_tokens;
    int key_blocks;
    int count;
};

struct HeadTiles {
    const _Float16 * keys;
    const _Float16 * values;
    size_t halfwords;
};

struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = HeadTiles;
    static constexpr schedule::Slots<HeadKeyValues> slots(const HeadValues & a) {
        return {2, 2 * head_halfwords(a) * sizeof(_Float16)};
    }
    static int transfers(const Source &, int) { return 2; }
    static schedule::Transfer transfer(const Source & s, int head, int part) {
        const uint32_t bytes = static_cast<uint32_t>(s.halfwords * sizeof(_Float16));
        return {static_cast<size_t>(part) * bytes,
                (part == 0 ? s.keys : s.values) + head * s.halfwords,
                bytes,
                1,
                bytes,
                bytes};
    }
    static int segment(const AttentionArguments & a, int unit) { return a.units[unit].head; }
};

struct KeyValuesFeed {
    static schedule::StreamFeed<HeadKeyValues> of(const Head<Reads<KeyTiles>, Reads<ValueTiles>> & a) {
        return {HeadTiles{a.read<KeyTiles>(), a.read<ValueTiles>(), head_halfwords(a)}, kHeads};
    }
};

struct AttentionLayout {
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kMaximumBlocks> {};
    struct Probabilities : fp16::Buffer<kMaximumBlocks + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    using KeyValues = HeadKeyValues;
    static size_t value_offset(const AttentionArguments & a) {
        return static_cast<size_t>(a.groups) * a.key_blocks * kHeadTiles * 16;
    }
    static attention::KeyRange keys(const AttentionArguments & a, int unit) {
        const AttentionUnit & u = a.units[unit];
        const size_t tiles = static_cast<size_t>(u.group) * a.key_blocks * kHeadTiles;
        return {(u.keys + 31) / 32, u.keys, tiles, tiles};
    }
    static int value_stride(const AttentionArguments & a) { return a.key_blocks; }
    static const AttentionUnit & unit(const AttentionArguments & a, int unit) { return a.units[unit]; }
    static const float * qkv(const AttentionArguments & a) { return a.qkv; }
    static _Float16 * rows(const AttentionArguments & a) { return a.rows; }
    static int group_tokens(const AttentionArguments & a) { return a.group_tokens; }
};

template <class L, class A>
concept UnitLayout = requires(const A & a, int unit) {
    { L::unit(a, unit) } -> std::convertible_to<AttentionUnit>;
    { L::group_tokens(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept QueryLayout = UnitLayout<L, A> && requires(const A & a) {
    { L::qkv(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
concept UnitRowsLayout = UnitLayout<L, A> && requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, QueryLayout<A> L>
    requires attention::Shaped<L>
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const AttentionUnit & u = L::unit(a, unit.index);
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            for (int r = 0; r < 32; r++) {
                if (r >= u.count) {
                    rows[r] = Words::zero();
                    continue;
                }
                const float * q = L::qkv(a) +
                                  static_cast<size_t>(u.group * L::group_tokens(a) + u.first + r) * 3 * kHidden +
                                  u.head * kHeadDimensions + 64 * half;
                rows[r] = vector::reinterpret<uint32_t>(to_float16(vector::load(q), vector::load(q + 32)));
            }
            fp16::transpose_rows(rows, out.data + 2 * half * 16, out.data + (2 * half + 1) * 16);
        }
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class A, UnitRowsLayout<A> L>
    requires attention::Shaped<L>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in) {
        const AttentionUnit & u = L::unit(a, unit.index);
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            fp16::untranspose_rows(in.data + 2 * half * 16, in.data + (2 * half + 1) * 16, rows);
            for (int r = 0; r < u.count; r++) {
                vector::vectors(L::rows(a) + static_cast<size_t>(u.group * L::group_tokens(a) + u.first + r) * kHidden +
                                u.head * kHeadDimensions + 64 * half)[0] = vector::reinterpret<_Float16>(rows[r]);
            }
        }
    }
};

struct TableUnits {
    static int units(const AttentionArguments & a) { return a.count; }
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
        schedule::Stage<WriteRows<AttentionArguments, AttentionLayout>, schedule::OnWorkers<2>>>,
    TableUnits>;

struct AttentionOf {
    static AttentionArguments of(const Head<Reads<AttentionUnits>, Reads<Qkv>, Writes<AttentionRows>> & a) {
        return {a.read<AttentionUnits>(), a.read<Qkv>(), a.write<AttentionRows>(), a.groups,
                a.group_tokens,           a.key_blocks,  attention_unit_count(a)};
    }
};

struct TrunkBlocks {
    static constexpr int count(const HeadValues &) { return kTrunkBlocks; }
};

struct TrunkBlock {
    static TrunkValues of(const HeadValues & a, int block) { return {a, a.blocks[block]}; }
};

using TrunkEntries = schedule::Sequence<
    schedule::Start<QkvLayout::Weights, BlockWeightFeed<block_part::kQkvWeights, QkvLayout>>,
    schedule::Bound<NormQuadSchedule, BlockNormQuads<block_part::kNorm1Gamma, block_part::kNorm1Beta>>,
    schedule::Bound<StreamGemmSchedule<QkvLayout>, QkvGemm>, KeyValueSchedule,
    schedule::Start<HeadKeyValues, KeyValuesFeed>, schedule::Bound<AttentionSchedule, AttentionOf>,
    schedule::Start<OutputLayout::Weights, BlockWeightFeed<block_part::kOutputWeights, OutputLayout>>,
    schedule::Bound<ScaledQuadSchedule, OutputQuads>, schedule::Bound<StreamGemmSchedule<OutputLayout>, OutputGemm>,
    schedule::Start<Fc1Layout::Weights, BlockWeightFeed<block_part::kFc1Weights, Fc1Layout>>,
    schedule::Bound<NormQuadSchedule, BlockNormQuads<block_part::kNorm2Gamma, block_part::kNorm2Beta>>,
    schedule::Bound<StreamGemmSchedule<Fc1Layout>, Fc1Gemm>,
    schedule::Start<Fc2Layout::Weights, BlockWeightFeed<block_part::kFc2Weights, Fc2Layout>>,
    schedule::Bound<GeluQuadSchedule, HiddenQuads>, schedule::Bound<StreamGemmSchedule<Fc2Layout>, Fc2Gemm>>;

struct Iterations {
    static constexpr int count(const HeadValues &) { return protocol::camera_head::kIterations; }
};

struct Iteration {
    static IterationValues of(const HeadValues & a, int iteration) { return {a, iteration}; }
};

using IterationEntries = schedule::Sequence<
    schedule::Start<ModulationLayout::Weights, HeadWeightFeed<camera_part::kModulationWeights, ModulationLayout>>,
    schedule::Bound<PoseEmbedQuadSchedule, PoseEmbedQuadsOf>,
    schedule::Bound<StreamGemmSchedule<ModulationLayout>, ModulationGemm>, ModulateSchedule,
    schedule::Repeat<TrunkBlocks, schedule::With<TrunkBlock, TrunkEntries>>,
    schedule::Start<Branch1Layout::Weights, HeadWeightFeed<camera_part::kPoseBranch1Weights, Branch1Layout>>,
    schedule::Bound<NormQuadSchedule, TrunkNormQuads>,
    schedule::Bound<StreamGemmSchedule<Branch1Layout>, Branch1Gemm>, schedule::Bound<GeluRowSchedule, BranchQuads>,
    PoseSchedule>;

using HeadGraph =
    schedule::Graph<HeadValues, HeadLayout,
                    schedule::Sequence<schedule::Serial<activations::FillGeluTable<HeadValues>>,
                                       schedule::Serial<AttentionUnitTable>,
                                       schedule::Serial<PoseStart>, TokenNormSchedule, PoseEmbedTransposeSchedule,
                                       schedule::Repeat<Iterations, schedule::With<Iteration, IterationEntries>>>>;

}

runtime::Status run(const schedule::GraphUse & use, const Arguments & a) {
    const int count = a.groups * a.group_tokens;
    if (a.references == nullptr || (a.tokens == nullptr) == (a.half_tokens == nullptr) ||
        (a.half_tokens != nullptr && a.half_token_stride < static_cast<size_t>(kHidden)) || a.pose == nullptr ||
        a.groups < 1 || a.group_tokens < 1 || count > kMaximumTokens || (a.first_window_mask && a.group_tokens > 32)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    runtime::Session & session = use.session();
    LayerWeights blocks[kTrunkBlocks];
    if (const runtime::Status resolved =
            layers_in_model<kTrunkBlockReferences>(session, a.references, kTrunkBlocks, blocks);
        !resolved) {
        return resolved;
    }
    const runtime::Result<LayerWeights> head =
        layer_in_model(session, a.references + kTrunkBlocks * kTrunkBlockReferences);
    if (!head) return std::unexpected(head.error());

    HeadValues values{};
    values.blocks = blocks;
    values.head = *head;
    values.tokens = a.tokens;
    values.half_tokens = a.half_tokens;
    values.half_token_stride = a.half_token_stride;
    values.count = count;
    values.groups = a.groups;
    values.group_tokens = a.group_tokens;
    values.key_blocks = (a.group_tokens + 31) / 32;
    values.first_window_mask = a.first_window_mask;
    values.pose = a.pose;
    return HeadGraph::run(use, values);
}

}
