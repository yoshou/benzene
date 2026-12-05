#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "dsp/models/layer_weights.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/tile/rows.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace activations = primitives::activations;
namespace attention = primitives::attention;
namespace attention_part = protocol::sam2::memory_attention_part;
namespace fp16 = tile::fp16;
namespace gemm_fp16 = primitives::gemm_fp16;
namespace layer_part = protocol::sam2::memory_layer_part;
namespace rows = tile::rows;
namespace stat = protocol::sam2::memory_attention_stat;
using fp16::kVectors;
using protocol::sam2::kHidden;
using protocol::sam2::kMaximumMemories;
using protocol::sam2::kMaximumPointers;
using protocol::sam2::kMemoryDimensions;
using protocol::sam2::kMemoryFrames;
using protocol::sam2::kMemoryLayers;
using protocol::sam2::kPointerFrames;
using protocol::sam2::kPointerTokens;
using protocol::sam2::kTokens;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;
using Words = vector::transpose_network::Words;

constexpr float kNormEpsilon = 1e-5f;
constexpr float kPositionScale = 0.1f;
constexpr int kMlpHidden = 2048;
constexpr int kHiddenTiles = kHidden / 32;
constexpr int kMemoryTiles = kMemoryDimensions / 32;
constexpr int kMlpTiles = kMlpHidden / 32;
constexpr int kBlocks = kTokens / 32;
constexpr int kPassKeys = kBlocks * 32;
constexpr int kPointerValues = kMaximumPointers * kPointerTokens * kMemoryDimensions;
constexpr int kRowsPerItem = 16;
constexpr int kLayerReferences = protocol::blob_references(layer_part::kCount);
constexpr int kSineDimensions = kHidden / 2;
constexpr size_t kKeyTiles = static_cast<size_t>(kBlocks) * kHiddenTiles;
struct KeyTileRegion : schedule::Region<Vector<_Float16>, kKeyTiles * kVectors> {};
struct ValueTileRegion : schedule::Region<Vector<_Float16>, kKeyTiles * kVectors> {};

void pointer_position(const float * weights, const float * bias, int distance, int scale, float * out) {
    const float t = static_cast<float>(distance) / static_cast<float>(scale);
    float encoding[kHidden];
    for (int i = 0; i < kSineDimensions; i++) {
        const float frequency = powf(10000.0f, static_cast<float>(2 * (i / 2)) / static_cast<float>(kSineDimensions));
        encoding[i] = sinf(t / frequency);
        encoding[kSineDimensions + i] = cosf(t / frequency);
    }
    for (int o = 0; o < kMemoryDimensions; o++) {
        float sum = bias[o];
        for (int i = 0; i < kHidden; i++) sum += weights[o * kHidden + i] * encoding[i];
        out[o] = sum;
    }
}

struct LayerArguments {
    float * x;
    const float * embedding;
    const float * positions;
    const float * gamma;
    const float * beta;
    const uint8_t * weights;
    const uint8_t * weights2;
    const float * rotations;
    _Float16 * queries;
    const _Float16 * key_inputs;
    const _Float16 * bank;
    const int * value_rows;
    int first_key;
    int keys;
    int spatial;
    bool first_pass;
    float * state;
    float * statistics;
    float * conditioned;
    const float * final_gamma;
    const float * final_beta;
};

struct HiddenTiles : fp16::Buffer<kHiddenTiles> {};
struct QkvTiles : fp16::Buffer<3 * kHiddenTiles> {};
struct QueryOutputTiles : fp16::Buffer<kHiddenTiles> {};
struct ProjectionInput : fp16::Buffer<kHiddenTiles> {};
struct ProjectionOutput : fp16::Buffer<kHiddenTiles> {};
struct KeyInputTiles : fp16::Buffer<kMemoryTiles> {};
struct ValueInputTiles : fp16::Buffer<kMemoryTiles> {};
struct MemoryKeyTiles : fp16::Buffer<kHiddenTiles> {};
struct MemoryValueTiles : fp16::Buffer<kHiddenTiles> {};
struct MlpHiddenTiles : fp16::Buffer<kMlpTiles> {};
struct MlpActivatedTiles : fp16::Buffer<kMlpTiles> {};
struct MlpOutputTiles : fp16::Buffer<kHiddenTiles> {};

struct LayerLayout {
    static constexpr int kDTiles = kHiddenTiles;
    struct Queries : fp16::Buffer<kHiddenTiles + 1> {};
    struct Scores : fp16::Buffer<kBlocks> {};
    struct Probabilities : fp16::Buffer<kBlocks + 1> {};
    struct Outputs : fp16::Buffer<kHiddenTiles> {};
    static attention::KeyRange keys(const LayerArguments & a, int) { return {(a.keys + 31) / 32, a.keys, 0, 0}; }
    using KeyTiles = KeyTileRegion;
    using ValueTiles = ValueTileRegion;
    static int value_stride(const LayerArguments &) { return kBlocks; }
    static float * x(const LayerArguments & a) { return a.x; }
    static const float * embedding(const LayerArguments & a) { return a.embedding; }
    static const float * positions(const LayerArguments & a) { return a.positions; }
    static const float * gamma(const LayerArguments & a) { return a.gamma; }
    static const float * beta(const LayerArguments & a) { return a.beta; }
    static const float * rotations(const LayerArguments & a) { return a.rotations; }
    static _Float16 * queries(const LayerArguments & a) { return a.queries; }
    static const _Float16 * key_inputs(const LayerArguments & a) { return a.key_inputs; }
    static const _Float16 * bank(const LayerArguments & a) { return a.bank; }
    static const int * value_rows(const LayerArguments & a) { return a.value_rows; }
    static int first_key(const LayerArguments & a) { return a.first_key; }
    static int keys(const LayerArguments & a) { return a.keys; }
    static int spatial(const LayerArguments & a) { return a.spatial; }
    static bool first_pass(const LayerArguments & a) { return a.first_pass; }
    static float * state(const LayerArguments & a) { return a.state; }
    static float * statistics(const LayerArguments & a) { return a.statistics; }
    static float * conditioned(const LayerArguments & a) { return a.conditioned; }
    static const float * final_gamma(const LayerArguments & a) { return a.final_gamma; }
    static const float * final_beta(const LayerArguments & a) { return a.final_beta; }
};

template <int kK, int kN>
struct LayerWeightsOf : gemm_fp16::Weights<kK, kN> {
    static const uint8_t * source(const LayerArguments & a) { return a.weights; }
};
template <int kK, int kN>
struct LayerWeights2Of : gemm_fp16::Weights<kK, kN> {
    static const uint8_t * source(const LayerArguments & a) { return a.weights2; }
};
using QkvWeights = LayerWeightsOf<kHiddenTiles, 3 * kHiddenTiles>;
using SquareWeights = LayerWeightsOf<kHiddenTiles, kHiddenTiles>;
using MemoryKeyWeights = LayerWeightsOf<kMemoryTiles, kHiddenTiles>;
using MemoryValueWeights = LayerWeights2Of<kMemoryTiles, kHiddenTiles>;
using Fc1Weights = LayerWeightsOf<kHiddenTiles, kMlpTiles>;
using Fc2Weights = LayerWeights2Of<kMlpTiles, kHiddenTiles>;

struct BlockUnits {
    static int units(const LayerArguments &) { return kBlocks; }
};

struct KeyBlockUnits {
    static int units(const LayerArguments & a) { return (a.keys + 31) / 32; }
};

[[gnu::always_inline]] inline Vector<_Float16> rotate(Vector<_Float16> values, const float * rotations, int position,
                                                      int group) {
    const Vector<float> * rotation = vector::vectors(rotations + static_cast<size_t>(position) * 4 * 64);
    const VectorPair<float> pairs = to_float32_deinterleaved(values);
    const Vector<float> c = rotation[2 * group];
    const Vector<float> s = rotation[2 * group + 1];
    return to_float16_interleaved(pairs.low() * c - pairs.high() * s, pairs.low() * s + pairs.high() * c);
}

template <class L, class A>
concept HiddenLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
concept NormLayout = HiddenLayout<L, A> && requires(const A & a) {
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
concept EmbeddingLayout = requires(const A & a) {
    { L::embedding(a) } -> std::convertible_to<const float *>;
    { L::positions(a) } -> std::convertible_to<const float *>;
};

template <class A, NormLayout<A> L, bool kFirst>
    requires(!kFirst || EmbeddingLayout<L, A>)
struct NormalizeX {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<HiddenTiles> tiles) {
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                Vector<float> * stream = vector::vectors(L::x(a) + row * kHidden);
                if constexpr (kFirst) {
                    const Vector<float> * embedding = vector::vectors(L::embedding(a) + row * kHidden);
                    const Vector<float> * positions = vector::vectors(L::positions(a) + row * kHidden);
                    for (int i = 0; i < kHiddenTiles; i++) {
                        x[p][i] = embedding[i] + positions[i] * kPositionScale;
                        stream[i] = x[p][i];
                    }
                } else {
                    for (int i = 0; i < kHiddenTiles; i++) x[p][i] = stream[i];
                }
            }
            tile::layer_norm<2, kHiddenTiles>(x, gamma, beta, kNormEpsilon);
            rows::store_pair_to_tiles<kHidden>(x[0], x[1], tiles.data, line);
        }
    }
};

inline void write_queries(const Vector<_Float16> * q, const float * rotations, int block, Vector<_Float16> * queries) {
    for (int group = 0; group < kHiddenTiles / 2; group++) {
        Words rotated[32];
        for (int line = 0; line < 16; line++) {
            const VectorPair<_Float16> pair =
                fp16::rows_of_lines(q[(2 * group) * kVectors + line], q[(2 * group + 1) * kVectors + line]);
            rotated[2 * line] =
                vector::reinterpret<uint32_t>(rotate(pair.low(), rotations, 32 * block + 2 * line, group));
            rotated[2 * line + 1] =
                vector::reinterpret<uint32_t>(rotate(pair.high(), rotations, 32 * block + 2 * line + 1, group));
        }
        fp16::transpose_rows(rotated, queries + (2 * group) * kVectors, queries + (2 * group + 1) * kVectors);
    }
    tile::attention::write_score_block(queries + kHiddenTiles * kVectors, kHidden);
}

inline void write_keys(const Vector<_Float16> * k, const Vector<_Float16> * v, const float * rotations, int position,
                       bool rotated, int block, Vector<_Float16> * keys, Vector<_Float16> * values) {
    Vector<_Float16> * key = keys + static_cast<size_t>(block) * kHiddenTiles * kVectors;
    for (int group = 0; group < kHiddenTiles / 2; group++) {
        for (int line = 0; line < 16; line++) {
            const Vector<_Float16> * first = k + (2 * group) * kVectors;
            const Vector<_Float16> * second = k + (2 * group + 1) * kVectors;
            if (!rotated) {
                key[(2 * group) * kVectors + line] = first[line];
                key[(2 * group + 1) * kVectors + line] = second[line];
                continue;
            }
            const VectorPair<_Float16> pair = fp16::rows_of_lines(first[line], second[line]);
            const VectorPair<_Float16> lines =
                fp16::lines_of_rows(rotate(pair.low(), rotations, position + 2 * line, group),
                                    rotate(pair.high(), rotations, position + 2 * line + 1, group));
            key[(2 * group) * kVectors + line] = lines.low();
            key[(2 * group + 1) * kVectors + line] = lines.high();
        }
        fp16::transpose_tile_pair(v + (2 * group) * kVectors, v + (2 * group + 1) * kVectors,
                                  values + (static_cast<size_t>(2 * group) * kBlocks + block) * kVectors,
                                  values + (static_cast<size_t>(2 * group + 1) * kBlocks + block) * kVectors);
    }
}

template <class L, class A>
concept QueryLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<_Float16 *>;
};

template <class L, class A>
concept RotatedQueryLayout = QueryLayout<L, A> && requires(const A & a) {
    { L::rotations(a) } -> std::convertible_to<const float *>;
};

template <class A, RotatedQueryLayout<A> L>
struct SelfArrange {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles> qkv, schedule::HeldOut<KeyTileRegion> keys,
                    schedule::HeldOut<ValueTileRegion> values) {
        write_queries(qkv.data, L::rotations(a), unit.index,
                      vector::vectors(L::queries(a)) + static_cast<size_t>(unit.index) * (kHiddenTiles + 1) * kVectors);
        write_keys(qkv.data + kHiddenTiles * kVectors, qkv.data + 2 * kHiddenTiles * kVectors, L::rotations(a),
                   32 * unit.index, true, unit.index, keys.data, values.data);
    }
};

template <class A, RotatedQueryLayout<A> L>
struct QueryArrange {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<QueryOutputTiles> q) {
        write_queries(q.data, L::rotations(a), unit.index,
                      vector::vectors(L::queries(a)) + static_cast<size_t>(unit.index) * (kHiddenTiles + 1) * kVectors);
    }
};

using SelfQkvSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<NormalizeX<LayerArguments, LayerLayout, false>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<HiddenTiles, QkvWeights, QkvTiles>, schedule::OnDriver<0>,
                        schedule::Ring<3>>,
        schedule::Stage<SelfArrange<LayerArguments, LayerLayout>, schedule::OnWorkers<1>>>,
    BlockUnits>;

using FirstSelfQkvSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<NormalizeX<LayerArguments, LayerLayout, true>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<HiddenTiles, QkvWeights, QkvTiles>, schedule::OnDriver<0>,
                        schedule::Ring<3>>,
        schedule::Stage<SelfArrange<LayerArguments, LayerLayout>, schedule::OnWorkers<1>>>,
    BlockUnits>;

using CrossQuerySchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<NormalizeX<LayerArguments, LayerLayout, false>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<HiddenTiles, SquareWeights, QueryOutputTiles>, schedule::OnDriver<0>,
                        schedule::Ring<3>>,
        schedule::Stage<QueryArrange<LayerArguments, LayerLayout>, schedule::OnWorkers<1>>>,
    BlockUnits>;

template <class A, QueryLayout<A> L>
    requires attention::Shaped<L>
struct CopyQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> queries) {
        const Vector<_Float16> * source =
            vector::vectors(L::queries(a)) + static_cast<size_t>(unit.index) * (kHiddenTiles + 1) * kVectors;
        for (int i = 0; i < (kHiddenTiles + 1) * kVectors; i++) queries.data[i] = source[i];
    }
};

struct OutputsToTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<LayerLayout::Outputs> outputs, schedule::Out<ProjectionInput> tiles) {
        for (int tile = 0; tile < kHiddenTiles; tile += 2) {
            fp16::transpose_tile_pair(outputs.data + tile * kVectors, outputs.data + (tile + 1) * kVectors,
                                      tiles.data + tile * kVectors, tiles.data + (tile + 1) * kVectors);
        }
    }
};

template <class Tiles>
inline void accumulate_x(float * x, int block, const Vector<_Float16> * tiles) {
    for (int line = 0; line < 16; line++) {
        Vector<float> values[2][kHiddenTiles];
        rows::tile_rows_f32<kHidden>(tiles, line, values[0], values[1]);
        for (int p = 0; p < 2; p++) {
            Vector<float> * stream = vector::vectors(x + (32 * static_cast<size_t>(block) + 2 * line + p) * kHidden);
            for (int i = 0; i < kHiddenTiles; i++) stream[i] = stream[i] + values[p][i];
        }
    }
}

template <class A, HiddenLayout<A> L>
struct AccumulateProjection {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<ProjectionOutput> projection) {
        accumulate_x<ProjectionOutput>(L::x(a), unit.index, projection.data);
    }
};

using SelfAttentionSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<CopyQueries<LayerArguments, LayerLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::HeldScores<LayerArguments, LayerLayout>, schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<attention::Softmax<LayerArguments, LayerLayout>, schedule::OnWorkers<1>, schedule::Ring<2>>,
        schedule::Stage<attention::HeldValues<LayerArguments, LayerLayout>, schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<OutputsToTiles, schedule::OnWorkers<2>, schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<ProjectionInput, SquareWeights, ProjectionOutput>, schedule::OnDriver<2>,
                        schedule::Ring<2>>,
        schedule::Stage<AccumulateProjection<LayerArguments, LayerLayout>, schedule::OnWorkers<3>>>,
    BlockUnits>;

template <class L, class A>
concept MemoryLayout = requires(const A & a) {
    { L::first_key(a) } -> std::convertible_to<int>;
    { L::keys(a) } -> std::convertible_to<int>;
    { L::key_inputs(a) } -> std::convertible_to<const _Float16 *>;
    { L::bank(a) } -> std::convertible_to<const _Float16 *>;
    { L::value_rows(a) } -> std::convertible_to<const int *>;
};

template <class A, MemoryLayout<A> L>
struct GatherMemory {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<KeyInputTiles> keys,
                    schedule::Out<ValueInputTiles> values) {
        const int first = L::first_key(a) + 32 * unit.index;
        const _Float16 * zero = kZeroRow;
        for (int line = 0; line < 16; line++) {
            const _Float16 * key_rows[2];
            const _Float16 * value_rows[2];
            for (int p = 0; p < 2; p++) {
                const int token = first + 2 * line + p;
                const bool valid = token < L::first_key(a) + L::keys(a);
                key_rows[p] = valid ? L::key_inputs(a) + static_cast<size_t>(token) * kMemoryDimensions : zero;
                value_rows[p] =
                    valid ? L::bank(a) + static_cast<size_t>(L::value_rows(a)[token]) * kMemoryDimensions : zero;
            }
            rows::pair_to_tiles<kMemoryDimensions>(key_rows[0], key_rows[1], keys.data, line);
            rows::pair_to_tiles<kMemoryDimensions>(value_rows[0], value_rows[1], values.data, line);
        }
    }

    alignas(128) static constexpr _Float16 kZeroRow[kMemoryDimensions] = {};
};

template <class L, class A>
concept RotatedKeyLayout = requires(const A & a) {
    { L::first_key(a) } -> std::convertible_to<int>;
    { L::spatial(a) } -> std::convertible_to<int>;
    { L::rotations(a) } -> std::convertible_to<const float *>;
};

template <class A, RotatedKeyLayout<A> L>
struct MemoryArrange {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<MemoryKeyTiles> keys,
                    schedule::In<MemoryValueTiles> values, schedule::HeldOut<KeyTileRegion> key_tiles,
                    schedule::HeldOut<ValueTileRegion> value_tiles) {
        const int first = L::first_key(a) + 32 * unit.index;
        write_keys(keys.data, values.data, L::rotations(a), first % kTokens, first < L::spatial(a), unit.index,
                   key_tiles.data, value_tiles.data);
    }
};

using MemoryKvSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<GatherMemory<LayerArguments, LayerLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<schedule::Fuse<gemm_fp16::Multiply<KeyInputTiles, MemoryKeyWeights, MemoryKeyTiles>,
                                       gemm_fp16::Multiply<ValueInputTiles, MemoryValueWeights, MemoryValueTiles>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<MemoryArrange<LayerArguments, LayerLayout>, schedule::OnWorkers<1>>>,
    KeyBlockUnits>;

template <class L, class A>
concept StatisticsLayout = requires(const A & a) {
    { L::keys(a) } -> std::convertible_to<int>;
    { L::statistics(a) } -> std::convertible_to<float *>;
};

template <class A, StatisticsLayout<A> L>
    requires attention::Shaped<L>
struct PassSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Scores> scores,
                    schedule::Out<typename L::Probabilities> probabilities) {
        tile::attention::softmax(scores.data, L::keys(a), probabilities.data,
                                 vector::vectors(L::statistics(a) + static_cast<size_t>(unit.index) * 4 * 32));
    }
};

template <class L, class A>
concept StateLayout = requires(const A & a) {
    { L::state(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
concept PassStateLayout = StateLayout<L, A> && requires(const A & a) {
    { L::first_pass(a) } -> std::convertible_to<bool>;
    { L::statistics(a) } -> std::convertible_to<const float *>;
};

template <class A, PassStateLayout<A> L>
    requires attention::Shaped<L>
struct MergePass {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> outputs) {
        alignas(128) float weights[2][32];
        tile::attention::merge_weights(L::first_pass(a), L::statistics(a) + static_cast<size_t>(unit.index) * 4 * 32,
                                       weights);
        for (int pair = 0; pair < kHiddenTiles / 2; pair++) {
            Words o[32];
            fp16::untranspose_rows(outputs.data + (2 * pair) * kVectors, outputs.data + (2 * pair + 1) * kVectors, o);
            for (int q = 0; q < 32; q++) {
                Vector<float> * state =
                    vector::vectors(L::state(a) + (32 * static_cast<size_t>(unit.index) + q) * kHidden + 64 * pair);
                tile::attention::merge_row(vector::reinterpret<_Float16>(o[q]), weights, q, L::first_pass(a), state);
            }
        }
    }
};

using PassSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<CopyQueries<LayerArguments, LayerLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::HeldScores<LayerArguments, LayerLayout>, schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<PassSoftmax<LayerArguments, LayerLayout>, schedule::OnWorkers<1>, schedule::Ring<2>>,
        schedule::Stage<attention::HeldValues<LayerArguments, LayerLayout>, schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<MergePass<LayerArguments, LayerLayout>, schedule::OnWorkers<2>>>,
    BlockUnits>;

template <class A, StateLayout<A> L>
struct StateTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<ProjectionInput> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            const Vector<float> * even = vector::vectors(L::state(a) + row * kHidden);
            const Vector<float> * odd = vector::vectors(L::state(a) + (row + 1) * kHidden);
            Vector<float> x[2][kHiddenTiles];
            for (int i = 0; i < kHiddenTiles; i++) {
                x[0][i] = even[i];
                x[1][i] = odd[i];
            }
            rows::store_pair_to_tiles<kHidden>(x[0], x[1], tiles.data, line);
        }
    }
};

using CrossProjectionSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<schedule::Stage<StateTiles<LayerArguments, LayerLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<gemm_fp16::Multiply<ProjectionInput, SquareWeights, ProjectionOutput>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<AccumulateProjection<LayerArguments, LayerLayout>, schedule::OnWorkers<1>>>,
    BlockUnits>;

template <class L, class A>
concept ConditionedLayout = requires(const A & a) {
    { L::final_gamma(a) } -> std::convertible_to<const float *>;
    { L::final_beta(a) } -> std::convertible_to<const float *>;
    { L::conditioned(a) } -> std::convertible_to<float *>;
};

template <class A, HiddenLayout<A> L, bool kLast>
    requires(!kLast || ConditionedLayout<L, A>)
struct AccumulateMlp {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<MlpOutputTiles> out) {
        accumulate_x<MlpOutputTiles>(L::x(a), unit.index, out.data);
        if constexpr (kLast) {
            const auto * gamma = vector::vectors(L::final_gamma(a));
            const auto * beta = vector::vectors(L::final_beta(a));
            for (int pair = 0; pair < 16; pair++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * pair;
                Vector<float> x[2][kHiddenTiles];
                for (int p = 0; p < 2; p++) {
                    const Vector<float> * stream = vector::vectors(L::x(a) + (row + p) * kHidden);
                    for (int i = 0; i < kHiddenTiles; i++) x[p][i] = stream[i];
                }
                tile::layer_norm<2, kHiddenTiles>(x, gamma, beta, kNormEpsilon);
                for (int p = 0; p < 2; p++) {
                    Vector<float> * conditioned = vector::vectors(L::conditioned(a) + (row + p) * kHidden);
                    for (int i = 0; i < kHiddenTiles; i++) conditioned[i] = x[p][i];
                }
            }
        }
    }
};

template <bool kLast>
using MlpSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<NormalizeX<LayerArguments, LayerLayout, false>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<HiddenTiles, Fc1Weights, MlpHiddenTiles>, schedule::OnDriver<0>,
                        schedule::Ring<2>>,
        schedule::Stage<activations::Relu<MlpHiddenTiles, MlpActivatedTiles>, schedule::OnWorkers<1>,
                        schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<MlpActivatedTiles, Fc2Weights, MlpOutputTiles>, schedule::OnDriver<1>,
                        schedule::Ring<3>>,
        schedule::Stage<AccumulateMlp<LayerArguments, LayerLayout, kLast>, schedule::OnWorkers<2>>>,
    BlockUnits>;

struct Timing {
    runtime::StageTimer * timer;
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const Timing & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct ConditioningArguments : Timing {
    const LayerWeights * layers;
    LayerWeights own;
    const FrameFeatures * features;
    MemoryBank * bank;
    Conditioned * conditioned;
    const int32_t * memory_slots;
    const int32_t * memory_times;
    int memories;
    const float * pointers;
    const int32_t * pointer_distances;
    int pointer_count;
    int distance_scale;
    float * host_conditioned;
};

constexpr int memory_tokens(const ConditioningArguments & a) {
    return a.memories * kTokens + a.pointer_count * kPointerTokens;
}

struct ConditioningLayout {
    static constexpr ConditioningArguments planned() {
        ConditioningArguments a{};
        a.memories = kMemoryFrames;
        a.pointer_count = kPointerFrames;
        return a;
    }
};

template <class... Edges>
using Conditioning = schedule::Placed<ConditioningArguments, Edges...>;

struct Embedding {
    using Element = float;
    static const float * address(const ConditioningArguments & a) { return a.features->embedding.get(); }
};

struct ConditionedRows {
    using Element = float;
    static float * address(const ConditioningArguments & a) { return a.conditioned->embedding.get(); }
};

struct Bank {
    using Element = _Float16;
    static _Float16 * address(const ConditioningArguments & a) { return a.bank->features.get(); }
};

struct PointerPositions : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumPointers) * kMemoryDimensions;
};

struct KeyInputs : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const ConditioningArguments & a) {
        return static_cast<size_t>(memory_tokens(a)) * kMemoryDimensions * sizeof(_Float16);
    }
};

struct ValueRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const ConditioningArguments & a) {
        return static_cast<size_t>(memory_tokens(a)) * sizeof(int);
    }
};

struct TokenRows : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct QueryTiles : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kBlocks) * (kHiddenTiles + 1) * 1024;
};

struct StateRows : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct PassStatistics : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kBlocks) * 4 * 32;
};

using NoMemoryUses = Conditioning<Reads<Embedding>, Writes<ConditionedRows>>;

struct NoMemoryLayout {
    static const float * no_memory_embedding(const NoMemoryUses & a) {
        return a.own.part<float>(attention_part::kNoMemoryEmbedding);
    }
    static const float * embedding(const NoMemoryUses & a) { return a.read<Embedding>(); }
    static float * conditioned_rows(const NoMemoryUses & a) { return a.write<ConditionedRows>(); }
};

template <class L, class A>
concept NoMemoryRowsLayout = requires(const A & a) {
    { L::no_memory_embedding(a) } -> std::convertible_to<const float *>;
    { L::embedding(a) } -> std::convertible_to<const float *>;
    { L::conditioned_rows(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires NoMemoryRowsLayout<L, A>
[[gnu::noinline]] void no_memory_row_block(const A & a, int block) {
    const Vector<float> * added = vector::vectors(L::no_memory_embedding(a));
    for (int row = block * kRowsPerItem; row < (block + 1) * kRowsPerItem; row++) {
        const Vector<float> * x = vector::vectors(L::embedding(a) + static_cast<size_t>(row) * kHidden);
        Vector<float> * out = vector::vectors(L::conditioned_rows(a) + static_cast<size_t>(row) * kHidden);
        for (int i = 0; i < kHidden / 32; i++) out[i] = x[i] + added[i];
    }
}

template <class A, NoMemoryRowsLayout<A> L>
struct NoMemoryRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { no_memory_row_block<L>(a, unit.index); }
};

struct TokenItemUnits {
    static int units(const ConditioningArguments &) { return kTokens / kRowsPerItem; }
};

using NoMemorySchedule = schedule::Pipeline<
    NoMemoryUses, schedule::Chain<schedule::Stage<NoMemoryRows<NoMemoryUses, NoMemoryLayout>, schedule::OnWorkers<0>>>,
    TokenItemUnits>;

struct WithoutMemories {
    static bool usable(const ConditioningArguments & a) { return a.memories == 0; }
};

struct PointerSetup {
    static runtime::Status run(const Conditioning<Updates<Bank>, Writes<PointerPositions>> & a) {
        _Float16 * pointer_rows = a.write<Bank>() + static_cast<size_t>(a.bank->slots) * kTokens * kMemoryDimensions;
        float * positions = a.write<PointerPositions>();
        for (int p = 0; p < a.pointer_count; p++) {
            for (int v = 0; v < kHidden / 64; v++) {
                const float * values = a.pointers + p * kHidden + 64 * v;
                vector::vectors(pointer_rows + p * kHidden)[v] =
                    to_float16(vector::load_unaligned(values), vector::load_unaligned(values + 32));
            }
            pointer_position(a.own.part<float>(attention_part::kPointerPositionWeights),
                             a.own.part<float>(attention_part::kPointerPositionBias), a.pointer_distances[p],
                             a.distance_scale, positions + p * kMemoryDimensions);
        }
        return {};
    }
};

using MemoryInputUses = Conditioning<Reads<Bank>, Reads<PointerPositions>, Writes<KeyInputs>, Writes<ValueRows>>;

struct MemoryInputLayout {
    static int memory_tokens(const MemoryInputUses & a) { return sam2::memory_tokens(a); }
    static int memories(const MemoryInputUses & a) { return a.memories; }
    static const float * memory_position(const MemoryInputUses & a) {
        return a.own.part<float>(attention_part::kMemoryPosition);
    }
    static const float * temporal_encodings(const MemoryInputUses & a) {
        return a.own.part<float>(attention_part::kTemporalEncodings);
    }
    static const int32_t * memory_times(const MemoryInputUses & a) { return a.memory_times; }
    static const int32_t * memory_slots(const MemoryInputUses & a) { return a.memory_slots; }
    static int bank_slots(const MemoryInputUses & a) { return a.bank->slots; }
    static const _Float16 * bank(const MemoryInputUses & a) { return a.read<Bank>(); }
    static const float * pointer_positions(const MemoryInputUses & a) { return a.read<PointerPositions>(); }
    static _Float16 * key_inputs(const MemoryInputUses & a) { return a.write<KeyInputs>(); }
    static int * value_rows(const MemoryInputUses & a) { return a.write<ValueRows>(); }
};

template <class L, class A>
concept MemoryInputRowsLayout = requires(const A & a) {
    { L::memory_tokens(a) } -> std::convertible_to<int>;
    { L::memories(a) } -> std::convertible_to<int>;
    { L::memory_position(a) } -> std::convertible_to<const float *>;
    { L::temporal_encodings(a) } -> std::convertible_to<const float *>;
    { L::memory_times(a) } -> std::convertible_to<const int32_t *>;
    { L::memory_slots(a) } -> std::convertible_to<const int32_t *>;
    { L::bank_slots(a) } -> std::convertible_to<int>;
    { L::bank(a) } -> std::convertible_to<const _Float16 *>;
    { L::pointer_positions(a) } -> std::convertible_to<const float *>;
    { L::key_inputs(a) } -> std::convertible_to<_Float16 *>;
    { L::value_rows(a) } -> std::convertible_to<int *>;
};

template <class A, MemoryInputRowsLayout<A> L>
struct MemoryInputRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int count = L::memory_tokens(a);
        const int spatial = L::memories(a) * kTokens;
        const int end = (unit.index + 1) * kRowsPerItem < count ? (unit.index + 1) * kRowsPerItem : count;
        const float * memory_position = L::memory_position(a);
        const float * temporal_encodings = L::temporal_encodings(a);
        for (int row = unit.index * kRowsPerItem; row < end; row++) {
            const Vector<float> * position;
            Vector<float> addend[2];
            int bank_row;
            if (row < spatial) {
                const int memory = row / kTokens;
                const int token = row % kTokens;
                const Vector<float> * time = vector::vectors(
                    temporal_encodings + (kMemoryFrames - 1 - L::memory_times(a)[memory]) * kMemoryDimensions);
                position = vector::vectors(memory_position + static_cast<size_t>(token) * kMemoryDimensions);
                addend[0] = position[0] + time[0];
                addend[1] = position[1] + time[1];
                bank_row = L::memory_slots(a)[memory] * kTokens + token;
            } else {
                const int pointer_token = row - spatial;
                position =
                    vector::vectors(L::pointer_positions(a) + (pointer_token / kPointerTokens) * kMemoryDimensions);
                addend[0] = position[0];
                addend[1] = position[1];
                bank_row = L::bank_slots(a) * kTokens + pointer_token;
            }
            const VectorPair<float> memory =
                to_float32(vector::vectors(L::bank(a) + static_cast<size_t>(bank_row) * 64)[0]);
            vector::vectors(L::key_inputs(a) + static_cast<size_t>(row) * kMemoryDimensions)[0] =
                to_float16(memory.low() + addend[0], memory.high() + addend[1]);
            L::value_rows(a)[row] = bank_row;
        }
    }
};

struct MemoryInputUnits {
    static int units(const ConditioningArguments & a) { return (memory_tokens(a) + kRowsPerItem - 1) / kRowsPerItem; }
};

using MemoryInputSchedule = schedule::Pipeline<
    MemoryInputUses,
    schedule::Chain<schedule::Stage<MemoryInputRows<MemoryInputUses, MemoryInputLayout>, schedule::OnWorkers<0>>>,
    MemoryInputUnits>;

LayerArguments norm_arguments(const ConditioningArguments & a, const LayerWeights & layer, int gamma, int beta,
                              int weights) {
    LayerArguments b{};
    b.gamma = layer.part<float>(gamma);
    b.beta = layer.part<float>(beta);
    b.weights = layer.part<uint8_t>(weights);
    b.rotations = a.own.part<float>(attention_part::kRotations);
    return b;
}

struct FirstSelfQkvOf {
    static LayerArguments of(const Conditioning<Reads<Embedding>, Writes<TokenRows>, Writes<QueryTiles>> & a) {
        LayerArguments b =
            norm_arguments(a, a.layers[0], layer_part::kNorm1Gamma, layer_part::kNorm1Beta, layer_part::kSelfQkv);
        b.x = a.write<TokenRows>();
        b.embedding = a.read<Embedding>();
        b.positions = a.own.part<float>(attention_part::kEmbeddingPosition);
        b.queries = a.write<QueryTiles>();
        return b;
    }
};

template <int kLayer>
struct SelfQkvOf {
    static LayerArguments of(const Conditioning<Reads<TokenRows>, Writes<QueryTiles>> & a) {
        LayerArguments b =
            norm_arguments(a, a.layers[kLayer], layer_part::kNorm1Gamma, layer_part::kNorm1Beta, layer_part::kSelfQkv);
        b.x = const_cast<float *>(a.read<TokenRows>());
        b.queries = a.write<QueryTiles>();
        return b;
    }
};

template <int kLayer>
struct SelfAttentionOf {
    static LayerArguments of(const Conditioning<Reads<QueryTiles>, Updates<TokenRows>> & a) {
        LayerArguments b{};
        b.x = a.write<TokenRows>();
        b.weights = a.layers[kLayer].part<uint8_t>(layer_part::kSelfOutput);
        b.queries = const_cast<_Float16 *>(a.read<QueryTiles>());
        b.keys = kTokens;
        return b;
    }
};

template <int kLayer>
struct CrossQueryOf {
    static LayerArguments of(const Conditioning<Reads<TokenRows>, Writes<QueryTiles>> & a) {
        LayerArguments b = norm_arguments(a, a.layers[kLayer], layer_part::kNorm2Gamma, layer_part::kNorm2Beta,
                                          layer_part::kCrossQuery);
        b.x = const_cast<float *>(a.read<TokenRows>());
        b.queries = a.write<QueryTiles>();
        return b;
    }
};

struct PassValues : LayerArguments, Timing {
    int memory_tokens;
};

template <int kLayer>
struct CrossPassesOf {
    static PassValues of(const Conditioning<Reads<QueryTiles>, Reads<KeyInputs>, Reads<Bank>, Reads<ValueRows>,
                                            Writes<PassStatistics>, Writes<StateRows>> & a) {
        const LayerWeights & layer = a.layers[kLayer];
        LayerArguments b{};
        b.weights = layer.part<uint8_t>(layer_part::kCrossKey);
        b.weights2 = layer.part<uint8_t>(layer_part::kCrossValue);
        b.rotations = a.own.part<float>(attention_part::kRotations);
        b.queries = const_cast<_Float16 *>(a.read<QueryTiles>());
        b.key_inputs = a.read<KeyInputs>();
        b.bank = a.read<Bank>();
        b.value_rows = a.read<ValueRows>();
        b.spatial = a.memories * kTokens;
        b.state = a.write<StateRows>();
        b.statistics = a.write<PassStatistics>();
        return {b, {a.timer}, memory_tokens(a)};
    }
};

struct Passes {
    static constexpr int count(const PassValues & a) { return (a.memory_tokens + kPassKeys - 1) / kPassKeys; }
};

struct PassOf {
    static LayerArguments of(const PassValues & a, int pass) {
        LayerArguments b = a;
        b.first_key = pass * kPassKeys;
        b.keys = a.memory_tokens - b.first_key < kPassKeys ? a.memory_tokens - b.first_key : kPassKeys;
        b.first_pass = pass == 0;
        return b;
    }
};

template <int kLayer>
using CrossPassEntries =
    schedule::With<CrossPassesOf<kLayer>, schedule::Repeat<Passes, schedule::Bound<MemoryKvSchedule, PassOf>,
                                                           schedule::Serial<Lap<stat::kCrossProjectionsMicroseconds>>,
                                                           schedule::Bound<PassSchedule, PassOf>,
                                                           schedule::Serial<Lap<stat::kCrossAttentionMicroseconds>>>>;

template <int kLayer>
struct CrossProjectionOf {
    static LayerArguments of(const Conditioning<Reads<StateRows>, Updates<TokenRows>> & a) {
        LayerArguments b{};
        b.x = a.write<TokenRows>();
        b.weights = a.layers[kLayer].part<uint8_t>(layer_part::kCrossOutput);
        b.state = const_cast<float *>(a.read<StateRows>());
        return b;
    }
};

constexpr bool last_layer(int layer) {
    return layer == kMemoryLayers - 1;
}

template <int kLayer>
struct MlpOf {
    static LayerArguments of(
        const std::conditional_t<last_layer(kLayer), Conditioning<Updates<TokenRows>, Writes<ConditionedRows>>,
                                 Conditioning<Updates<TokenRows>>> & a) {
        LayerArguments b =
            norm_arguments(a, a.layers[kLayer], layer_part::kNorm3Gamma, layer_part::kNorm3Beta, layer_part::kFc1);
        b.x = a.template write<TokenRows>();
        b.weights2 = a.layers[kLayer].template part<uint8_t>(layer_part::kFc2);
        if constexpr (last_layer(kLayer)) {
            b.conditioned = a.template write<ConditionedRows>();
            b.final_gamma = a.own.template part<float>(attention_part::kNormGamma);
            b.final_beta = a.own.template part<float>(attention_part::kNormBeta);
        }
        return b;
    }
};

template <int kLayer>
using SelfQkvEntry = std::conditional_t<kLayer == 0, schedule::Bound<FirstSelfQkvSchedule, FirstSelfQkvOf>,
                                        schedule::Bound<SelfQkvSchedule, SelfQkvOf<kLayer>>>;

template <int kLayer>
using LayerEntries = schedule::Sequence<
    SelfQkvEntry<kLayer>, schedule::Serial<Lap<stat::kSelfProjectionsMicroseconds>>,
    schedule::Bound<SelfAttentionSchedule, SelfAttentionOf<kLayer>>,
    schedule::Serial<Lap<stat::kSelfAttentionMicroseconds>>, schedule::Bound<CrossQuerySchedule, CrossQueryOf<kLayer>>,
    schedule::Serial<Lap<stat::kCrossProjectionsMicroseconds>>, CrossPassEntries<kLayer>,
    schedule::Bound<CrossProjectionSchedule, CrossProjectionOf<kLayer>>,
    schedule::Serial<Lap<stat::kOutputsMicroseconds>>, schedule::Bound<MlpSchedule<last_layer(kLayer)>, MlpOf<kLayer>>,
    schedule::Serial<Lap<stat::kMlpMicroseconds>>>;

template <int... kLayer>
schedule::Sequence<LayerEntries<kLayer>...> layer_entries(std::integer_sequence<int, kLayer...>);

using MemoryEntries = schedule::Sequence<schedule::Serial<PointerSetup>, MemoryInputSchedule,
                                         schedule::Serial<Lap<stat::kMemoryInputsMicroseconds>>,
                                         decltype(layer_entries(std::make_integer_sequence<int, kMemoryLayers>{}))>;

struct HostCopy {
    static runtime::Status run(runtime::Session & session, const Conditioning<Reads<ConditionedRows>> & a) {
        if (a.host_conditioned == nullptr) return {};
        return runtime::copy_memory(session, a.host_conditioned, a.read<ConditionedRows>(),
                                    static_cast<size_t>(kTokens) * kHidden * sizeof(float));
    }
};

using ConditioningGraph = schedule::Graph<
    ConditioningArguments, ConditioningLayout,
    schedule::Sequence<schedule::Either<WithoutMemories, NoMemorySchedule, MemoryEntries>, schedule::Serial<HostCopy>>>;

}

runtime::Status allocate_memory_bank(runtime::Session & session, int slots) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    MemoryBank * bank = memory_bank(session);
    if (bank == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (slots < 0) return std::unexpected(runtime::Error::kBadParameter);
    bank->features.reset();
    bank->slots = 0;
    if (slots == 0) return {};
    if (!runtime::allocate(bank->features, (static_cast<size_t>(slots) + 1) * kTokens * kMemoryDimensions)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    static_assert(kPointerValues <= kTokens * kMemoryDimensions);
    memset(bank->features.get(), 0, (static_cast<size_t>(slots) + 1) * kTokens * kMemoryDimensions * 2);
    bank->slots = slots;
    return {};
}

runtime::Status run_memory_attention(runtime::Session & session, const MemoryAttentionArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    FrameFeatures * features = frame_features(session);
    MemoryBank * bank = memory_bank(session);
    Conditioned * conditioned = conditioned_embedding(session);
    if (features == nullptr || bank == nullptr || conditioned == nullptr)
        return std::unexpected(runtime::Error::kNoMemory);
    if (!features->valid || a.memories < 0 || a.memories > kMaximumMemories || a.pointer_count < 0 ||
        a.pointer_count > kMaximumPointers || (a.memories == 0 && a.pointer_count != 0) || a.distance_scale < 1) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    for (int m = 0; m < a.memories; m++) {
        if (a.memory_slots[m] < 0 || a.memory_slots[m] >= bank->slots || a.memory_times[m] < 0 ||
            a.memory_times[m] >= kMemoryFrames) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
    }

    LayerWeights layers[kMemoryLayers];
    for (int l = 0; l < kMemoryLayers; l++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.references + l * kLayerReferences);
        if (!layer) return std::unexpected(layer.error());
        layers[l] = *layer;
    }
    const runtime::Result<LayerWeights> own = layer_in_model(session, a.references + kMemoryLayers * kLayerReferences);
    if (!own) return std::unexpected(own.error());

    conditioned->valid = false;
    if (!conditioned->embedding && !runtime::allocate(conditioned->embedding, static_cast<size_t>(kTokens) * kHidden)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    runtime::StageTimer timer(a.statistics);
    const ConditioningArguments arguments{{&timer},
                                          layers,
                                          *own,
                                          features,
                                          bank,
                                          conditioned,
                                          a.memory_slots,
                                          a.memory_times,
                                          a.memories,
                                          a.pointers,
                                          a.pointer_distances,
                                          a.pointer_count,
                                          a.distance_scale,
                                          a.conditioned};
    if (a.memories > 0) a.statistics[stat::kMemoryTokens] = memory_tokens(arguments);
    const runtime::Status status = ConditioningGraph::run(use, arguments);
    if (!status) return status;
    conditioned->valid = true;
    call_timer.lap(stat::kTotalMicroseconds);
    return {};
}

}
