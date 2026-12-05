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
#include "dsp/runtime/stage_timer.h"
#include "dsp/schedule/graph.h"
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

struct Embedded : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) { return token_bytes(a, kHidden, sizeof(float)); }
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

struct RowTiles : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const HeadValues & a) {
        return static_cast<size_t>(a.count + 63) / 64 * 64 * kMlpHidden;
    }
};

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

struct CacheFlush {
    static runtime::Status run(const HeadValues &) {
        runtime::flush_data_cache();
        return {};
    }
};

struct GeluStart {
    static runtime::Status run(const Head<Writes<activations::GeluTable>> & a) {
        vector::place_gelu_table(a.write<activations::GeluTable>());
        return {};
    }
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

template <class X>
struct TokenUnits {
    static int units(const X & a) { return a.count; }
};

template <class S>
using WorkerChain = schedule::Chain<schedule::Stage<S, schedule::OnWorkers<0>>>;

struct TokenArguments {
    const float * tokens;
    const _Float16 * half_tokens;
    size_t half_token_stride;
    const float * gamma;
    const float * beta;
    float * normalized;
    int count;
};

struct TokenLayout {
    static const float * tokens(const TokenArguments & a) { return a.tokens; }
    static const _Float16 * half_tokens(const TokenArguments & a) { return a.half_tokens; }
    static size_t half_token_stride(const TokenArguments & a) { return a.half_token_stride; }
    static const float * gamma(const TokenArguments & a) { return a.gamma; }
    static const float * beta(const TokenArguments & a) { return a.beta; }
    static float * normalized(const TokenArguments & a) { return a.normalized; }
};

template <class L, class A>
concept TokenInputLayout = requires(const A & a) {
    { L::tokens(a) } -> std::convertible_to<const float *>;
    { L::half_tokens(a) } -> std::convertible_to<const _Float16 *>;
    { L::half_token_stride(a) } -> std::convertible_to<size_t>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::normalized(a) } -> std::convertible_to<float *>;
};

struct TokenRow : schedule::Scratch<float, kHidden> {};

template <class A, TokenInputLayout<A> L>
struct TokenNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Local<TokenRow> row) {
        const float * token = L::tokens(a);
        if (token != nullptr) {
            token += static_cast<size_t>(unit.index) * kHidden;
        } else {
            const _Float16 * half = L::half_tokens(a) + static_cast<size_t>(unit.index) * L::half_token_stride(a);
            for (int i = 0; i < kHidden; i++) row.data[i] = static_cast<float>(half[i]);
            token = row.data;
        }
        tile::layer_norm_row<kHidden / 32>(
            vector::vectors(token), vector::vectors(L::normalized(a) + static_cast<size_t>(unit.index) * kHidden),
            vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)), 1e-5f);
    }
};

using TokenNormSchedule =
    schedule::Pipeline<TokenArguments, WorkerChain<TokenNorm<TokenArguments, TokenLayout>>, TokenUnits<TokenArguments>>;

struct TokenNormOf {
    static TokenArguments of(const Head<Writes<NormalizedTokens>> & a) {
        return {a.tokens,
                a.half_tokens,
                a.half_token_stride,
                a.head.part<float>(camera_part::kTokenNormGamma),
                a.head.part<float>(camera_part::kTokenNormBeta),
                a.write<NormalizedTokens>(),
                a.count};
    }
};

struct EmbeddingArguments {
    const float * prediction;
    const float * weights;
    const float * bias;
    const float * inverse_scale;
    float * embedded;
    int count;
};

struct EmbeddingLayout {
    static const float * prediction(const EmbeddingArguments & a) { return a.prediction; }
    static const float * weights(const EmbeddingArguments & a) { return a.weights; }
    static const float * bias(const EmbeddingArguments & a) { return a.bias; }
    static const float * inverse_scale(const EmbeddingArguments & a) { return a.inverse_scale; }
    static float * embedded(const EmbeddingArguments & a) { return a.embedded; }
};

template <class L, class A>
concept PoseInputLayout = requires(const A & a) {
    { L::prediction(a) } -> std::convertible_to<const float *>;
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::inverse_scale(a) } -> std::convertible_to<const float *>;
    { L::embedded(a) } -> std::convertible_to<float *>;
};

template <class A, PoseInputLayout<A> L>
struct PoseEmbedding {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const float * previous = L::prediction(a) + static_cast<size_t>(unit.index) * kPoseValues;
        const float * weights = L::weights(a);
        const float * bias = L::bias(a);
        const float * inverse_scale = L::inverse_scale(a);
        float * e = L::embedded(a) + static_cast<size_t>(unit.index) * kHidden;
        for (int i = 0; i < kHidden; i++) {
            float value = bias[i];
            for (int k = 0; k < kPoseValues; k++) value += weights[i * kPoseValues + k] * previous[k];
            e[i] = value / (1.0f + expf(-value)) * inverse_scale[i];
        }
    }
};

using EmbeddingSchedule =
    schedule::Pipeline<EmbeddingArguments, WorkerChain<PoseEmbedding<EmbeddingArguments, EmbeddingLayout>>,
                       TokenUnits<EmbeddingArguments>>;

struct EmbeddingOf {
    static EmbeddingArguments of(const Head<Reads<Prediction>, Writes<Embedded>> & a) {
        return {a.read<Prediction>(),
                a.head.part<float>(camera_part::kPoseEmbedWeights),
                a.head.part<float>(camera_part::kPoseEmbedBias),
                a.head.part<float>(camera_part::kModulationInverseScale),
                a.write<Embedded>(),
                a.count};
    }
};

struct ModulationArguments {
    const float * modulation;
    const float * normalized;
    float * residual;
    int count;
};

struct ModulationLayout {
    static const float * modulation(const ModulationArguments & a) { return a.modulation; }
    static const float * normalized(const ModulationArguments & a) { return a.normalized; }
    static float * residual(const ModulationArguments & a) { return a.residual; }
};

template <class L, class A>
concept ModulatedRowsLayout = requires(const A & a) {
    { L::modulation(a) } -> std::convertible_to<const float *>;
    { L::normalized(a) } -> std::convertible_to<const float *>;
    { L::residual(a) } -> std::convertible_to<float *>;
};

template <class A, ModulatedRowsLayout<A> L>
struct Modulate {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const auto * m = vector::vectors(L::modulation(a) + static_cast<size_t>(unit.index) * 3 * kHidden);
        const auto * pt = vector::vectors(L::normalized(a) + static_cast<size_t>(unit.index) * kHidden);
        auto * x = vector::vectors(L::residual(a) + static_cast<size_t>(unit.index) * kHidden);
        tile::layer_norm_row<kHidden / 32>(pt, x, nullptr, nullptr, 1e-6f);
        for (int i = 0; i < kHidden / 32; i++) {
            x[i] = m[2 * kHidden / 32 + i] * (x[i] * (Vector<float>::splat(1.0f) + m[kHidden / 32 + i]) + m[i]) + pt[i];
        }
    }
};

using ModulateSchedule =
    schedule::Pipeline<ModulationArguments, WorkerChain<Modulate<ModulationArguments, ModulationLayout>>,
                       TokenUnits<ModulationArguments>>;

struct ModulateOf {
    static ModulationArguments of(const Head<Reads<Modulation>, Reads<NormalizedTokens>, Writes<Residual>> & a) {
        return {a.read<Modulation>(), a.read<NormalizedTokens>(), a.write<Residual>(), a.count};
    }
};

struct PoseArguments {
    const _Float16 * branch_rows;
    const float * weights;
    const float * bias;
    float * prediction;
    float * pose;
    int iteration;
    int count;
};

struct PoseLayout {
    static const _Float16 * branch_rows(const PoseArguments & a) { return a.branch_rows; }
    static const float * weights(const PoseArguments & a) { return a.weights; }
    static const float * bias(const PoseArguments & a) { return a.bias; }
    static float * prediction(const PoseArguments & a) { return a.prediction; }
    static float * pose(const PoseArguments & a) { return a.pose; }
    static int iteration(const PoseArguments & a) { return a.iteration; }
    static int count(const PoseArguments & a) { return a.count; }
};

template <class L, class A>
concept PoseOutputLayout = requires(const A & a) {
    { L::branch_rows(a) } -> std::convertible_to<const _Float16 *>;
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::prediction(a) } -> std::convertible_to<float *>;
    { L::pose(a) } -> std::convertible_to<float *>;
    { L::iteration(a) } -> std::convertible_to<int>;
    { L::count(a) } -> std::convertible_to<int>;
};

template <class A, PoseOutputLayout<A> L>
struct PoseOutput {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const _Float16 * h = L::branch_rows(a) + static_cast<size_t>(unit.index) * kBranchHidden;
        const float * weights = L::weights(a);
        const float * bias = L::bias(a);
        const int iteration = L::iteration(a);
        float * prediction = L::prediction(a) + static_cast<size_t>(unit.index) * kPoseValues;
        for (int k = 0; k < kPoseValues; k++) {
            float value = bias[k];
            for (int i = 0; i < kBranchHidden; i++) value += weights[k * kBranchHidden + i] * static_cast<float>(h[i]);
            prediction[k] = iteration == 0 ? value : prediction[k] + value;
        }
        float * out = L::pose(a) + (static_cast<size_t>(iteration) * L::count(a) + unit.index) * kPoseValues;
        for (int k = 0; k < kPoseValues; k++) out[k] = (k >= 7 && prediction[k] < 0.0f) ? 0.0f : prediction[k];
    }
};

using PoseSchedule =
    schedule::Pipeline<PoseArguments, WorkerChain<PoseOutput<PoseArguments, PoseLayout>>, TokenUnits<PoseArguments>>;

struct IterationValues : HeadValues {
    int iteration;
};

struct PoseOf {
    static PoseArguments of(const schedule::Placed<IterationValues, Reads<BranchRows>, Updates<Prediction>> & a) {
        return {a.read<BranchRows>(),
                a.head.part<float>(camera_part::kPoseBranch2Weights),
                a.head.part<float>(camera_part::kPoseBranch2Bias),
                a.write<Prediction>(),
                a.pose,
                a.iteration,
                a.count};
    }
};

struct QuadArguments {
    const float * x;
    const _Float16 * rows;
    const float * gamma;
    const float * beta;
    float epsilon;
    const float * scale;
    uint8_t * tiles;
    float * row_scales;
    _Float16 * hidden_rows;
    int count;
};

struct QuadLayout {
    static const float * x(const QuadArguments & a) { return a.x; }
    static const _Float16 * rows(const QuadArguments & a) { return a.rows; }
    static const float * gamma(const QuadArguments & a) { return a.gamma; }
    static const float * beta(const QuadArguments & a) { return a.beta; }
    static float epsilon(const QuadArguments & a) { return a.epsilon; }
    static const float * scale(const QuadArguments & a) { return a.scale; }
    static uint8_t * tiles(const QuadArguments & a) { return a.tiles; }
    static float * row_scales(const QuadArguments & a) { return a.row_scales; }
    static _Float16 * hidden_rows(const QuadArguments & a) { return a.hidden_rows; }
    static int count(const QuadArguments & a) { return a.count; }
};

template <class L, class A>
concept QuadCountLayout = requires(const A & a) {
    { L::count(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept QuadTilesLayout = QuadCountLayout<L, A> && requires(const A & a) {
    { L::tiles(a) } -> std::convertible_to<uint8_t *>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
concept FloatQuadLayout = QuadTilesLayout<L, A> && requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
concept NormQuadLayout = FloatQuadLayout<L, A> && requires(const A & a) {
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::epsilon(a) } -> std::convertible_to<float>;
};

template <class L, class A>
concept ScaledQuadLayout = QuadTilesLayout<L, A> && requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const _Float16 *>;
    { L::scale(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
concept GeluQuadLayout = FloatQuadLayout<L, A> && requires(const A & a) {
    { L::scale(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
concept GeluRowsLayout = QuadCountLayout<L, A> && requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::hidden_rows(a) } -> std::convertible_to<_Float16 *>;
};

struct QuadScratch : schedule::Scratch<Vector<_Float16>, 4 * kMlpHidden / 64> {};
struct GatherVectors : schedule::Staging<Vector<_Float16>, 4> {};

inline int quad_rows(int count, int quad) {
    const int rows = count - 4 * quad;
    return rows < 4 ? rows : 4;
}

template <class L, int kK, class A>
    requires QuadTilesLayout<L, A>
void quantize_scratch(const A & a, int quad, int rows, const Vector<_Float16> * scratch) {
    const Vector<_Float16> * inputs[4];
    for (int r = 0; r < 4; r++) inputs[r] = scratch + r * (kK / 64);
    float scales[4];
    int8::quantize_quad<kK>(
        inputs, rows,
        vector::vectors(L::tiles(a) + static_cast<size_t>(quad / 16) * (kK / 32) * int8::kBytes) + quad % 16, scales);
    for (int r = 0; r < 4; r++) L::row_scales(a)[4 * quad + r] = scales[r];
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

template <class A, NormQuadLayout<A> L>
struct NormQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Local<QuadScratch> scratch) {
        const int quad = unit.index;
        const int rows = quad_rows(L::count(a), quad);
        const Vector<float> * inputs[4];
        Vector<_Float16> * outputs[4];
        for (int r = 0; r < 4; r++) {
            inputs[r] = vector::vectors(L::x(a) + static_cast<size_t>(r < rows ? 4 * quad + r : 4 * quad) * kHidden);
            outputs[r] = scratch.data + r * (kHidden / 64);
        }
        tile::layer_norm_quad<kHidden / 32>(inputs, vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)),
                                            L::epsilon(a), outputs);
        quantize_scratch<L, kHidden>(a, quad, rows, scratch.data);
    }
};

template <class A, FloatQuadLayout<A> L>
struct ConvertQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Local<QuadScratch> scratch) {
        const int quad = unit.index;
        const int rows = quad_rows(L::count(a), quad);
        for (int r = 0; r < rows; r++) {
            const Vector<float> * in = vector::vectors(L::x(a) + static_cast<size_t>(4 * quad + r) * kHidden);
            for (int v = 0; v < kHidden / 64; v++) {
                scratch.data[r * (kHidden / 64) + v] = to_float16(in[2 * v], in[2 * v + 1]);
            }
        }
        quantize_scratch<L, kHidden>(a, quad, rows, scratch.data);
    }
};

template <class A, ScaledQuadLayout<A> L>
struct ScaledQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Local<QuadScratch> scratch) {
        const int quad = unit.index;
        const int rows = quad_rows(L::count(a), quad);
        const float * scale = L::scale(a);
        for (int r = 0; r < rows; r++) {
            const Vector<_Float16> * in = vector::vectors(L::rows(a) + static_cast<size_t>(4 * quad + r) * kHidden);
            for (int v = 0; v < kHidden / 64; v++) {
                scratch.data[r * (kHidden / 64) + v] =
                    in[v] * to_float16(vector::load(scale + 64 * v), vector::load(scale + 64 * v + 32));
            }
        }
        quantize_scratch<L, kHidden>(a, quad, rows, scratch.data);
    }
};

template <class A, GeluQuadLayout<A> L, int kK>
struct GeluQuads {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::HeldIn<activations::GeluTable> table,
                    schedule::Local<GatherVectors> gathered, schedule::Local<QuadScratch> scratch) {
        const int quad = unit.index;
        const int rows = quad_rows(L::count(a), quad);
        const float * scale = L::scale(a);
        for (int v = 0; v < kK / 64; v++) {
            Vector<_Float16> x[4];
            gather_gelu_quad<kK>(L::x(a), quad, rows, v, table.data, gathered.data, x);
            const Vector<_Float16> s = to_float16(vector::load(scale + 64 * v), vector::load(scale + 64 * v + 32));
            for (int r = 0; r < rows; r++) {
                scratch.data[r * (kK / 64) + v] = (gathered.data[r] + max(x[r], Vector<_Float16>::zero())) * s;
            }
        }
        quantize_scratch<L, kK>(a, quad, rows, scratch.data);
    }
};

template <class A, GeluRowsLayout<A> L, int kK>
struct GeluRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::HeldIn<activations::GeluTable> table,
                    schedule::Local<GatherVectors> gathered) {
        const int quad = unit.index;
        const int rows = quad_rows(L::count(a), quad);
        for (int v = 0; v < kK / 64; v++) {
            Vector<_Float16> x[4];
            gather_gelu_quad<kK>(L::x(a), quad, rows, v, table.data, gathered.data, x);
            for (int r = 0; r < rows; r++) {
                vector::vectors(L::hidden_rows(a) + static_cast<size_t>(4 * quad + r) * kK)[v] =
                    gathered.data[r] + max(x[r], Vector<_Float16>::zero());
            }
        }
    }
};

struct QuadUnits {
    static int units(const QuadArguments & a) { return (a.count + 3) / 4; }
};

template <class S>
using QuadSchedule = schedule::Pipeline<QuadArguments, WorkerChain<S>, QuadUnits>;

using NormQuadSchedule = QuadSchedule<NormQuads<QuadArguments, QuadLayout>>;
using ConvertQuadSchedule = QuadSchedule<ConvertQuads<QuadArguments, QuadLayout>>;
using ScaledQuadSchedule = QuadSchedule<ScaledQuads<QuadArguments, QuadLayout>>;
using GeluQuadSchedule = QuadSchedule<GeluQuads<QuadArguments, QuadLayout, kMlpHidden>>;
using GeluRowSchedule = QuadSchedule<GeluRows<QuadArguments, QuadLayout, kBranchHidden>>;

struct TrunkValues : HeadValues {
    LayerWeights layer;
};

template <class... Edges>
using Trunk = schedule::Placed<TrunkValues, Edges...>;

template <int kGamma, int kBeta>
struct BlockNormQuads {
    static QuadArguments of(const Trunk<Reads<Residual>, Writes<RowTiles>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Residual>();
        q.gamma = a.layer.part<float>(kGamma);
        q.beta = a.layer.part<float>(kBeta);
        q.epsilon = 1e-5f;
        q.tiles = a.write<RowTiles>();
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct TrunkNormQuads {
    static QuadArguments of(const Head<Reads<Residual>, Writes<RowTiles>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Residual>();
        q.gamma = a.head.part<float>(camera_part::kTrunkNormGamma);
        q.beta = a.head.part<float>(camera_part::kTrunkNormBeta);
        q.epsilon = 1e-5f;
        q.tiles = a.write<RowTiles>();
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct EmbeddedQuads {
    static QuadArguments of(const Head<Reads<Embedded>, Writes<RowTiles>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Embedded>();
        q.tiles = a.write<RowTiles>();
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct OutputQuads {
    static QuadArguments of(const Trunk<Reads<AttentionRows>, Writes<RowTiles>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.rows = a.read<AttentionRows>();
        q.scale = a.layer.part<float>(block_part::kOutputInverseScale);
        q.tiles = a.write<RowTiles>();
        q.row_scales = a.write<RowScales>();
        q.count = a.count;
        return q;
    }
};

struct HiddenQuads {
    static QuadArguments of(const Trunk<Reads<Hidden>, Writes<RowTiles>, Writes<RowScales>> & a) {
        QuadArguments q{};
        q.x = a.read<Hidden>();
        q.scale = a.layer.part<float>(block_part::kFc2InverseScale);
        q.tiles = a.write<RowTiles>();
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
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    const uint8_t * tiles;
    const float * row_scales;
    int rows;
    float * y;
};

template <int kKValue, int kNValue, int kGroupValue, bool kAccumulate>
struct GemmLayout {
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
        Vector<float> & out = vector::vectors(a.y + static_cast<size_t>(row) * kN + column)[0];
        out = kAccumulate ? out + v : v;
    }
};

template <class L>
struct GemmRuns {
    static constexpr int count(const GemmArguments &) { return kernels::gemm_w8a8::kRuns<L>; }
};

template <class L>
struct GemmRun {
    static kernels::gemm_w8a8::RunArguments<GemmArguments> of(const GemmArguments & a, int run) {
        return kernels::gemm_w8a8::run_arguments<L>(a, run);
    }
};

template <class L, class Of>
using GemmEntries = schedule::Sequence<
    schedule::Serial<CacheFlush>,
    schedule::With<Of,
                   schedule::Repeat<GemmRuns<L>,
                                    schedule::Bound<kernels::gemm_w8a8::GroupSchedule<GemmArguments, L>, GemmRun<L>>>>>;

template <int kWeights, int kScales, int kBias, class Y>
struct BlockGemm {
    static GemmArguments of(const Trunk<Reads<RowTiles>, Reads<RowScales>, Writes<Y>> & a) {
        const TrunkValues & values = a;
        return {values.layer.part<uint8_t>(kWeights),
                values.layer.part<float>(kScales),
                values.layer.part<float>(kBias),
                a.template read<RowTiles>(),
                a.template read<RowScales>(),
                values.count,
                a.template write<Y>()};
    }
};

template <int kWeights, int kScales, int kBias>
struct ResidualGemm {
    static GemmArguments of(const Trunk<Reads<RowTiles>, Reads<RowScales>, Updates<Residual>> & a) {
        return {a.layer.part<uint8_t>(kWeights),
                a.layer.part<float>(kScales),
                a.layer.part<float>(kBias),
                a.read<RowTiles>(),
                a.read<RowScales>(),
                a.count,
                a.write<Residual>()};
    }
};

template <int kWeights, int kScales, int kBias, class Y>
struct HeadGemm {
    static GemmArguments of(const Head<Reads<RowTiles>, Reads<RowScales>, Writes<Y>> & a) {
        const HeadValues & values = a;
        return {values.head.part<uint8_t>(kWeights),
                values.head.part<float>(kScales),
                values.head.part<float>(kBias),
                a.template read<RowTiles>(),
                a.template read<RowScales>(),
                values.count,
                a.template write<Y>()};
    }
};

using QkvGemm = BlockGemm<block_part::kQkvWeights, block_part::kQkvScales, block_part::kQkvBias, Qkv>;
using OutputGemm = ResidualGemm<block_part::kOutputWeights, block_part::kOutputScales, block_part::kOutputBias>;
using Fc1Gemm = BlockGemm<block_part::kFc1Weights, block_part::kFc1Scales, block_part::kFc1Bias, Hidden>;
using Fc2Gemm = ResidualGemm<block_part::kFc2Weights, block_part::kFc2Scales, block_part::kFc2Bias>;
using ModulationGemm =
    HeadGemm<camera_part::kModulationWeights, camera_part::kModulationScales, camera_part::kModulationBias, Modulation>;
using Branch1Gemm =
    HeadGemm<camera_part::kPoseBranch1Weights, camera_part::kPoseBranch1Scales, camera_part::kPoseBranch1Bias, Branch>;

struct KeyValueArguments {
    const float * qkv;
    _Float16 * keys;
    _Float16 * values;
    int groups;
    int group_tokens;
    int key_blocks;
};

struct KeyValueLayout {
    static const float * qkv(const KeyValueArguments & a) { return a.qkv; }
    static _Float16 * keys(const KeyValueArguments & a) { return a.keys; }
    static _Float16 * values(const KeyValueArguments & a) { return a.values; }
    static int groups(const KeyValueArguments & a) { return a.groups; }
    static int group_tokens(const KeyValueArguments & a) { return a.group_tokens; }
    static int key_blocks(const KeyValueArguments & a) { return a.key_blocks; }
};

template <class L, class A>
concept KeyValueRowsLayout = requires(const A & a) {
    { L::qkv(a) } -> std::convertible_to<const float *>;
    { L::keys(a) } -> std::convertible_to<_Float16 *>;
    { L::values(a) } -> std::convertible_to<_Float16 *>;
    { L::groups(a) } -> std::convertible_to<int>;
    { L::group_tokens(a) } -> std::convertible_to<int>;
    { L::key_blocks(a) } -> std::convertible_to<int>;
};

template <class A, KeyValueRowsLayout<A> L>
struct KeyValueTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int head = unit.index / L::groups(a);
        const int group = unit.index % L::groups(a);
        const int group_tokens = L::group_tokens(a);
        const int key_blocks = L::key_blocks(a);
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
                    const float * row = L::qkv(a) + static_cast<size_t>(group * group_tokens + token) * 3 * kHidden +
                                        head * kHeadDimensions + 64 * half;
                    keys[r] = vector::reinterpret<uint32_t>(
                        to_float16(vector::load(row + kHidden), vector::load(row + kHidden + 32)));
                    values[r] = vector::reinterpret<uint32_t>(
                        to_float16(vector::load(row + 2 * kHidden), vector::load(row + 2 * kHidden + 32)));
                }
                Vector<_Float16> * key_tiles = vector::vectors(
                    L::keys(a) + (first_tile + static_cast<size_t>(block) * kHeadTiles + 2 * half) * fp16::kHalfwords);
                for (int line = 0; line < 16; line++) {
                    const vector::VectorPair<_Float16> lines =
                        fp16::lines_of_rows(vector::reinterpret<_Float16>(keys[2 * line]),
                                            vector::reinterpret<_Float16>(keys[2 * line + 1]));
                    key_tiles[line] = lines.low();
                    key_tiles[16 + line] = lines.high();
                }
                _Float16 * value_tiles = L::values(a) + first_tile * fp16::kHalfwords;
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

struct HeadGroupUnits {
    static int units(const KeyValueArguments & a) { return kHeads * a.groups; }
};

using KeyValueSchedule =
    schedule::Pipeline<KeyValueArguments, WorkerChain<KeyValueTiles<KeyValueArguments, KeyValueLayout>>,
                       HeadGroupUnits>;

struct KeyValuesOf {
    static KeyValueArguments of(const Head<Reads<Qkv>, Writes<KeyTiles>, Writes<ValueTiles>> & a) {
        return {a.read<Qkv>(), a.write<KeyTiles>(), a.write<ValueTiles>(), a.groups, a.group_tokens, a.key_blocks};
    }
};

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

struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kBoth> {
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
    schedule::Bound<NormQuadSchedule, BlockNormQuads<block_part::kNorm1Gamma, block_part::kNorm1Beta>>,
    GemmEntries<GemmLayout<kHidden, 3 * kHidden, 8, false>, QkvGemm>, schedule::Bound<KeyValueSchedule, KeyValuesOf>,
    schedule::Serial<CacheFlush>, schedule::Start<HeadKeyValues, KeyValuesFeed>,
    schedule::Bound<AttentionSchedule, AttentionOf>, schedule::Bound<ScaledQuadSchedule, OutputQuads>,
    GemmEntries<GemmLayout<kHidden, kHidden, 2, true>, OutputGemm>,
    schedule::Bound<NormQuadSchedule, BlockNormQuads<block_part::kNorm2Gamma, block_part::kNorm2Beta>>,
    GemmEntries<GemmLayout<kHidden, kMlpHidden, 8, false>, Fc1Gemm>, schedule::Bound<GeluQuadSchedule, HiddenQuads>,
    GemmEntries<GemmLayout<kMlpHidden, kHidden, 2, true>, Fc2Gemm>>;

struct Iterations {
    static constexpr int count(const HeadValues &) { return protocol::camera_head::kIterations; }
};

struct Iteration {
    static IterationValues of(const HeadValues & a, int iteration) { return {a, iteration}; }
};

using IterationEntries =
    schedule::Sequence<schedule::Bound<EmbeddingSchedule, EmbeddingOf>,
                       schedule::Bound<ConvertQuadSchedule, EmbeddedQuads>,
                       GemmEntries<GemmLayout<kHidden, 3 * kHidden, 8, false>, ModulationGemm>,
                       schedule::Bound<ModulateSchedule, ModulateOf>,
                       schedule::Repeat<TrunkBlocks, schedule::With<TrunkBlock, TrunkEntries>>,
                       schedule::Bound<NormQuadSchedule, TrunkNormQuads>,
                       GemmEntries<GemmLayout<kHidden, kBranchHidden, 2, false>, Branch1Gemm>,
                       schedule::Bound<GeluRowSchedule, BranchQuads>, schedule::Bound<PoseSchedule, PoseOf>>;

using HeadGraph =
    schedule::Graph<HeadValues, HeadLayout,
                    schedule::Sequence<schedule::Serial<GeluStart>, schedule::Serial<AttentionUnitTable>,
                                       schedule::Serial<PoseStart>, schedule::Bound<TokenNormSchedule, TokenNormOf>,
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
    for (int b = 0; b < kTrunkBlocks; b++) {
        const runtime::Result<LayerWeights> block = layer_in_model(session, a.references + b * kTrunkBlockReferences);
        if (!block) return std::unexpected(block.error());
        blocks[b] = *block;
    }
    const runtime::Result<LayerWeights> head =
        layer_in_model(session, a.references + kTrunkBlocks * kTrunkBlockReferences);
    if (!head) return std::unexpected(head.error());

    runtime::StageTimer timer(a.statistics);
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
    const runtime::Status ran = HeadGraph::run(use, values);
    if (!ran) return ran;
    timer.lap(camera_stat::kMicroseconds);
    return {};
}

}
