#include <cstddef>
#include <cstdint>

#include "dsp/models/cosmos3_edge/cosmos3_edge.h"
#include "dsp/models/cosmos3_edge/gemm.h"
#include "dsp/models/cosmos3_edge/head_tiles.h"
#include "dsp/models/cosmos3_edge/language_model.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/vision_transformer/projection.h"
#include "dsp/primitives/attention/scores.h"
#include "dsp/primitives/attention/softmax.h"
#include "dsp/primitives/attention/values.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::cosmos3_edge {
namespace {

namespace attention = primitives::attention;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

constexpr int kMaximumKeyBlocks = 128;
constexpr int kPlannedTokens = 1024;

constexpr int key_blocks_of(int tokens) {
    return (tokens + 31) / 32;
}

struct RmsNorm {
    const float * gamma;
    float epsilon;
    template <int kK>
    void quantize(Vector<float> * const (&rows)[4], int count, Vector<_Float16> * const (&out)[4],
                  Vector<uint8_t> * line, float * scales) const {
        int8::rms_normalize_and_quantize_quad<kK>(rows, count, vector::vectors(gamma), epsilon, out, line, scales);
    }
};

template <class A, HiddenLayout<A> L>
struct ReluSquared : WriteHidden<L, Activation::kReluSquared> {
    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<gemm_w8a8::StreamSums<L>> in) {
        WriteHidden<L, Activation::kReluSquared>::write(a, unit, part, in, nullptr);
    }
};

struct QkvArguments {
    float * row_scales;
    int rows;
    const uint8_t * stream;
    const float * column_scales;
    const float * rope;
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
    _Float16 * cache_keys;
    _Float16 * cache_values;
    int cache_capacity;
    int blocks;
};

struct QkvLayout {
    static constexpr int kK = kLlmHidden;
    static constexpr int kN = kQkvColumns;
    static constexpr int kGroup = kHeadTiles;
    static constexpr int kSliceBlocks = 32;
    static constexpr int kChunkBlocks = 24;
    static const uint8_t * stream(const QkvArguments & a) { return a.stream; }
    static float * row_scales(const QkvArguments & a) { return a.row_scales; }
    static int rows(const QkvArguments & a) { return a.rows; }
    static const float * column_scales(const QkvArguments & a) { return a.column_scales; }
    static const float * rope(const QkvArguments & a) { return a.rope; }
    static _Float16 * queries(const QkvArguments & a) { return a.queries; }
    static _Float16 * keys(const QkvArguments & a) { return a.keys; }
    static _Float16 * values(const QkvArguments & a) { return a.values; }
    static _Float16 * cache_keys(const QkvArguments & a) { return a.cache_keys; }
    static _Float16 * cache_values(const QkvArguments & a) { return a.cache_values; }
    static int cache_capacity(const QkvArguments & a) { return a.cache_capacity; }
    static int blocks(const QkvArguments & a) { return a.blocks; }
};

template <class L, class A>
concept QkvOutputLayout = gemm_w8a8::ChunkLayout<L, A> && requires(const A & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::rope(a) } -> std::convertible_to<const float *>;
    { L::queries(a) } -> std::convertible_to<_Float16 *>;
    { L::keys(a) } -> std::convertible_to<_Float16 *>;
    { L::values(a) } -> std::convertible_to<_Float16 *>;
    { L::cache_keys(a) } -> std::convertible_to<_Float16 *>;
    { L::cache_values(a) } -> std::convertible_to<_Float16 *>;
    { L::cache_capacity(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <class A, QkvOutputLayout<A> L>
struct WriteQkv {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<gemm_w8a8::StreamSums<L>> sums);
};

template <class A, QkvOutputLayout<A> L>
template <int kParts>
void WriteQkv<A, L>::run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                         schedule::In<gemm_w8a8::StreamSums<L>> sums) {
    static_assert(kParts == 4);
    const int block = 2 * gemm_w8a8::stream_row_block<L>(a, unit.index) + part.index / 2;
    if (block >= L::blocks(a)) return;
    const int pair = part.index % 2;
    const int column_block = gemm_w8a8::stream_column_block<L>(a, unit.index);
    const int section = column_block < kQueryWidth / 32 ? 0 : column_block < (kQueryWidth + kKvWidth) / 32 ? 1 : 2;
    const int head =
        (section == 0 ? column_block : column_block - kQueryWidth / 32 - (section - 1) * kKvWidth / 32) / kHeadTiles;
    const int first_block = column_block + 2 * pair;
    Words words[32];
    for (int quad = 0; quad < 8; quad++) {
        const int row = 32 * block + 4 * quad;
        Vector<float> v[2][4];
#pragma clang loop unroll(full)
        for (int t = 0; t < 2; t++) {
            int8::quad_values(sums.data + static_cast<size_t>(2 * pair + t) * int8::kSumVectors,
                              8 * (part.index / 2) + quad, L::row_scales(a) + row,
                              vector::load(L::column_scales(a) + 32 * (first_block + t)), Vector<float>::zero(), v[t]);
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            if (section < 2) {
                const int token = row + i < L::rows(a) ? row + i : L::rows(a) - 1;
                rotate_pair(v[0][i], v[1][i], L::rope(a) + static_cast<size_t>(token) * kRopeValuesPerToken + 32 * pair);
            }
            words[4 * quad + i] = vector::reinterpret<uint32_t>(to_float16(v[0][i], v[1][i]));
        }
    }

    const size_t pair_tile = static_cast<size_t>(2 * pair) * fp16::kHalfwords;
    if (section == 0) {
        const vt::HeadStripes<kHeadTiles> query_stripes =
            vt::head_stripes<kQueryHeads, kHeadTiles, 3, false>(L::blocks(a));
        Vector<_Float16> * tiles =
            vector::vectors(L::queries(a) + query_stripes.head_block(head, block) * kHeadTiles * fp16::kHalfwords +
                            pair_tile);
        fp16::transpose_rows(words, tiles, tiles + 16);
    } else if (section == 1) {
        const vt::HeadStripes<kHeadTiles> kv_stripes = vt::head_stripes<kKvHeads, kHeadTiles, 3, false>(L::blocks(a));
        Vector<_Float16> * tiles =
            vector::vectors(L::keys(a) + kv_stripes.head_block(head, block) * kHeadTiles * fp16::kHalfwords +
                            pair_tile);
        row_pair_lines(words, tiles, tiles + 16);
        if (L::cache_keys(a) != nullptr) {
            Vector<_Float16> * transposed = vector::vectors(
                L::cache_keys(a) +
                (static_cast<size_t>(head) * L::cache_capacity(a) + block) * kHeadTiles * fp16::kHalfwords + pair_tile);
            fp16::transpose_rows(words, transposed, transposed + 16);
        }
    } else {
        const vt::HeadStripes<kHeadTiles> kv_stripes = vt::head_stripes<kKvHeads, kHeadTiles, 3, false>(L::blocks(a));
        if (L::cache_values(a) != nullptr) {
            Vector<_Float16> * lines = vector::vectors(
                L::cache_values(a) +
                (static_cast<size_t>(head) * L::cache_capacity(a) + block) * kHeadTiles * fp16::kHalfwords + pair_tile);
            row_pair_lines(words, lines, lines + 16);
        }
        Vector<_Float16> * first =
            vector::vectors(L::values(a) + kv_stripes.value_tile(head, 2 * pair, block) * fp16::kHalfwords);
        fp16::transpose_rows(words, first, first + static_cast<size_t>(kv_stripes.stripe) * fp16::kVectors);
    }
}

struct CausalArguments {
    const _Float16 * queries;
    int blocks;
    int tokens;
    int kv_head;
    _Float16 * outputs;
};

struct CausalLayout {
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kMaximumKeyBlocks> {};
    struct Probabilities : fp16::Buffer<kMaximumKeyBlocks + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    using KeyValues = HeadKeyValues<CausalArguments, &CausalArguments::kv_head, kHeadTiles>;
    static attention::KeySpans spans(const CausalArguments & a, int unit, const uint8_t * slot) {
        const int block = unit % a.blocks;
        const size_t value_tiles = static_cast<size_t>(a.blocks) * kHeadTiles;
        attention::KeySpans k;
        k.count = 1;
        k.scale = 1.0f;
        k.spans[0] = {tiles_at(slot, 0), tiles_at(slot, value_tiles), a.blocks, block + 1, 32 * (block + 1), true};
        return k;
    }
    static float * statistics(const CausalArguments &, int) { return nullptr; }
    static const _Float16 * queries(const CausalArguments & a) { return a.queries; }
    static int blocks(const CausalArguments & a) { return a.blocks; }
    static int tokens(const CausalArguments & a) { return a.tokens; }
    static int kv_head(const CausalArguments & a) { return a.kv_head; }
    static _Float16 * outputs(const CausalArguments & a) { return a.outputs; }
};

using CausalKeyValues = CausalLayout::KeyValues;

template <class L, class A>
concept KvHeadLayout = requires(const A & a) {
    { L::blocks(a) } -> std::convertible_to<int>;
    { L::kv_head(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept CausalQueryLayout = KvHeadLayout<L, A> && requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, CausalQueryLayout<A> L>
    requires attention::Shaped<L>
struct LoadCausalQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const int index = unit.index;
        const int head = 2 * L::kv_head(a) + index / L::blocks(a);
        const vt::HeadStripes<kHeadTiles> stripes = vt::head_stripes<kQueryHeads, kHeadTiles, 3, false>(L::blocks(a));
        const Vector<_Float16> * tiles =
            vector::vectors(L::queries(a) + stripes.head_block(head, index % L::blocks(a)) * kHeadTiles * fp16::kHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class L, class A>
concept CausalRowsLayout = KvHeadLayout<L, A> && requires(const A & a) {
    { L::tokens(a) } -> std::convertible_to<int>;
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, CausalRowsLayout<A> L>
    requires attention::Shaped<L>
struct WriteCausalRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in) {
        const int index = unit.index;
        const int head = 2 * L::kv_head(a) + index / L::blocks(a);
        const int first = 32 * (index % L::blocks(a));
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            fp16::untranspose_rows(in.data + 32 * half, in.data + 32 * half + 16, rows);
            for (int r = 0; r < 32 && first + r < L::tokens(a); r++) {
                vector::vectors(L::outputs(a) + static_cast<size_t>(first + r) * kQueryWidth +
                                head * kHeadDimensions)[half] = vector::reinterpret<_Float16>(rows[r]);
            }
        }
    }
};

struct CausalUnits {
    static int units(const CausalArguments & a) { return 2 * a.blocks; }
};

using CausalSchedule = schedule::Pipeline<
    CausalArguments,
    schedule::Chain<
        schedule::Stage<LoadCausalQueries<CausalArguments, CausalLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::SpanScores<CausalArguments, CausalLayout>, schedule::OnDriver<0>, schedule::Ring<6>>,
        schedule::Stage<attention::SpanSoftmax<CausalArguments, CausalLayout>, schedule::OnWorkers<1>,
                        schedule::Ring<6>>,
        schedule::Stage<attention::SpanValues<CausalArguments, CausalLayout>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteCausalRows<CausalArguments, CausalLayout>, schedule::OnWorkers<2>>>,
    CausalUnits>;

constexpr int kMlpChunkRows = 1536;

using LlmFc1 = Gemm<kLlmHidden, kLlmMlpHidden, 32, 32, 24>;
using LlmFc2 = Gemm<kLlmMlpHidden, kLlmHidden, 2, 4, 8>;
static_assert(kMlpChunkRows == 64 * LlmFc1::kChunkBlocks && kMlpChunkRows % (64 * LlmFc2::kChunkBlocks) == 0);

constexpr int kMlpGroups = kLlmMlpHidden / (32 * LlmFc1::kGroup);

struct PrefillValues {
    int tokens;
    int layer_count;
    const LayerWeights * layers;
    KvCache * cache;
    const float * x;
    const float * rope;
    float * y;
    bool all_rows;
};

template <class... Edges>
using Prefill = schedule::Placed<PrefillValues, Edges...>;

constexpr int mlp_rows_of(int tokens) {
    const int rows = row_blocks_of(tokens) * 64;
    return rows < kMlpChunkRows ? rows : kMlpChunkRows;
}

template <int kHeads>
constexpr size_t head_tile_bytes(int tokens) {
    return static_cast<size_t>(kHeads) * key_blocks_of(tokens) * kHeadTiles * fp16::kBytes;
}

struct Rows : schedule::Tensor<float> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(a.tokens) * kLlmHidden * sizeof(float);
    }
};

struct RopeRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(a.tokens) * kRopeValuesPerToken * sizeof(float);
    }
};

struct RowScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(row_blocks_of(a.tokens) * 64 + 64) * sizeof(float);
    }
};

struct QueryTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) { return head_tile_bytes<kQueryHeads>(a.tokens); }
};

struct KeyTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) { return head_tile_bytes<kKvHeads>(a.tokens); }
};

struct ValueTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) { return head_tile_bytes<kKvHeads>(a.tokens); }
};

struct AttentionRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(a.tokens) * kQueryWidth * sizeof(_Float16);
    }
};

struct MlpHalves : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(mlp_rows_of(a.tokens)) * kLlmMlpHidden * sizeof(_Float16);
    }
};

struct MlpMaxima : schedule::Tensor<uint16_t> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(mlp_rows_of(a.tokens)) * kMlpGroups * sizeof(uint16_t);
    }
};

struct PrefillLayout {
    static constexpr PrefillValues planned() {
        PrefillValues a{};
        a.tokens = kPlannedTokens;
        a.layer_count = kPlannedLayers;
        return a;
    }
    static constexpr schedule::Slots<CausalKeyValues> slots(const PrefillValues & a, const CausalKeyValues *) {
        return {2, static_cast<size_t>(2) * key_blocks_of(a.tokens) * kHeadTiles * fp16::kBytes};
    }
};

struct PrefillInputs {
    static runtime::Status run(runtime::Session & session, const Prefill<Writes<Rows>, Writes<RopeRows>> & a) {
        const runtime::Status status =
            runtime::copy_memory(session, a.write<Rows>(), a.x, static_cast<size_t>(a.tokens) * kLlmHidden * 4);
        if (!status) return status;
        float * rope = a.write<RopeRows>();
        for (int token = 0; token < a.tokens; token++) {
            Vector<float> * row = vector::vectors(rope + static_cast<size_t>(token) * kRopeValuesPerToken);
            const float * cosines = a.rope + static_cast<size_t>(token) * 64;
            const float * sines = a.rope + static_cast<size_t>(a.tokens + token) * 64;
            row[0] = vector::load_unaligned(cosines);
            row[1] = vector::load_unaligned(cosines + 32);
            row[2] = vector::load_unaligned(sines);
            row[3] = vector::load_unaligned(sines + 32);
        }
        return {};
    }
};

struct PrefillOutputs {
    static runtime::Status run(runtime::Session & session, const Prefill<Reads<Rows>> & a) {
        const float * rows = a.read<Rows>();
        return runtime::copy_memory(session, a.y,
                                    a.all_rows ? rows : rows + static_cast<size_t>(a.tokens - 1) * kLlmHidden,
                                    static_cast<size_t>(a.all_rows ? a.tokens : 1) * kLlmHidden * 4);
    }
};

struct Layers {
    static constexpr int count(const PrefillValues & a) { return a.layer_count; }
};

struct LayerValues : PrefillValues {
    LayerWeights layer;
    _Float16 * cache_keys;
    _Float16 * cache_values;
    int cache_capacity;
};

template <class... Edges>
using Layer = schedule::Placed<LayerValues, Edges...>;

struct LayerOf {
    static LayerValues of(const PrefillValues & a, int index) {
        const bool cached = index < a.cache->layers;
        return {a, a.layers[index], cached ? a.cache->keys[index].get() : nullptr,
                cached ? a.cache->values[index].get() : nullptr, a.cache->capacity};
    }
};

using QkvMultiply = NormMultiply<kLlmHidden, RmsNorm, QkvArguments>;

struct QkvOf {
    static QkvMultiply of(const Layer<Reads<Rows>, Reads<RopeRows>, Writes<RowScales>, Writes<QueryTiles>,
                                      Writes<KeyTiles>, Writes<ValueTiles>> & a) {
        const LayerValues & values = a;
        float * row_scales = a.write<RowScales>();
        const QkvArguments qkv{row_scales,
                               values.tokens,
                               values.layer.part<uint8_t>(layer_part::kQkvWeights),
                               values.layer.part<float>(layer_part::kQkvScales),
                               a.read<RopeRows>(),
                               a.write<QueryTiles>(),
                               a.write<KeyTiles>(),
                               a.write<ValueTiles>(),
                               values.cache_keys,
                               values.cache_values,
                               values.cache_capacity,
                               key_blocks_of(values.tokens)};
        return {{a.read<Rows>(), nullptr, values.tokens,
                 RmsNorm{values.layer.part<float>(layer_part::kInputNormGamma), 1e-5f}, 0, 0, row_scales},
                qkv,
                row_blocks_of(values.tokens)};
    }
};

struct CausalValues {
    CausalArguments causal;
    HeadTiles<kHeadTiles> tiles;
};

struct CausalOf {
    static CausalValues of(
        const Layer<Reads<QueryTiles>, Reads<KeyTiles>, Reads<ValueTiles>, Writes<AttentionRows>> & a) {
        const LayerValues & values = a;
        const int blocks = key_blocks_of(values.tokens);
        return {{a.read<QueryTiles>(), blocks, values.tokens, 0, a.write<AttentionRows>()},
                {a.read<KeyTiles>(), a.read<ValueTiles>(), vt::head_stripes<kKvHeads, kHeadTiles, 3, false>(blocks)}};
    }
};

struct CausalFeed {
    static schedule::StreamFeed<CausalKeyValues> of(const CausalValues & a) { return {a.tiles, kKvHeads}; }
};

struct KvHeads {
    static constexpr int count(const CausalValues &) { return kKvHeads; }
};

struct CausalHead {
    static CausalArguments of(const CausalValues & a, int kv_head) {
        CausalArguments b = a.causal;
        b.kv_head = kv_head;
        return b;
    }
};

struct OutputOf {
    static vt::ProjectionArguments of(const Layer<Reads<AttentionRows>, Writes<RowScales>, Updates<Rows>> & a) {
        const LayerValues & values = a;
        return {a.read<AttentionRows>(),
                nullptr,
                values.tokens,
                values.layer.part<_Float16>(layer_part::kOutputInverseScale),
                a.write<RowScales>(),
                values.layer.part<uint8_t>(layer_part::kOutputWeights),
                values.layer.part<float>(layer_part::kOutputScales),
                nullptr,
                a.write<Rows>()};
    }
};

struct MlpChunks {
    static constexpr int count(const PrefillValues & a) { return (a.tokens + kMlpChunkRows - 1) / kMlpChunkRows; }
};

struct MlpChunkRows {
    int first;
    int rows;
};

constexpr MlpChunkRows mlp_chunk_rows(int tokens, int chunk) {
    const int first = chunk * kMlpChunkRows;
    return {first, tokens - first < kMlpChunkRows ? tokens - first : kMlpChunkRows};
}

using Fc1Multiply = NormMultiply<kLlmHidden, RmsNorm, GemmArguments>;

struct Fc1Of {
    static Fc1Multiply of(const Layer<Reads<Rows>, Writes<RowScales>, Writes<MlpHalves>, Writes<MlpMaxima>> & a,
                          int chunk) {
        const LayerValues & values = a;
        const MlpChunkRows rows = mlp_chunk_rows(values.tokens, chunk);
        float * row_scales = a.write<RowScales>() + rows.first;
        GemmArguments fc1{};
        fc1.row_scales = row_scales;
        fc1.rows = rows.rows;
        fc1.stream = values.layer.part<uint8_t>(layer_part::kFc1Weights);
        fc1.column_scales = values.layer.part<float>(layer_part::kFc1Scales);
        fc1.handover = {a.write<MlpHalves>(), a.write<MlpMaxima>(), kLlmMlpHidden / 32, kMlpGroups,
                        mlp_rows_of(values.tokens)};
        fc1.relu_smoothing = values.layer.part<float>(layer_part::kFc2InverseScale);
        return {{a.read<Rows>() + static_cast<size_t>(rows.first) * kLlmHidden, nullptr, rows.rows,
                 RmsNorm{values.layer.part<float>(layer_part::kPostAttentionNormGamma), 1e-5f}, 0, 0, row_scales},
                fc1,
                row_blocks_of(rows.rows)};
    }
};

using Fc2Multiply = HandoverMultiply<GemmArguments>;

struct Fc2Of {
    static Fc2Multiply of(const Layer<Reads<MlpHalves>, Reads<MlpMaxima>, Writes<RowScales>, Updates<Rows>> & a,
                          int chunk) {
        const LayerValues & values = a;
        const MlpChunkRows rows = mlp_chunk_rows(values.tokens, chunk);
        float * row_scales = a.write<RowScales>() + rows.first;
        GemmArguments fc2{};
        fc2.row_scales = row_scales;
        fc2.rows = rows.rows;
        fc2.stream = values.layer.part<uint8_t>(layer_part::kFc2Weights);
        fc2.column_scales = values.layer.part<float>(layer_part::kFc2Scales);
        fc2.out = a.write<Rows>() + static_cast<size_t>(rows.first) * kLlmHidden;
        fc2.stride = kLlmHidden;
        return {{{a.read<MlpHalves>(), a.read<MlpMaxima>(), kLlmMlpHidden / 32, kMlpGroups, mlp_rows_of(values.tokens)},
                 0,
                 0,
                 rows.rows,
                 row_scales},
                fc2,
                row_blocks_of(rows.rows)};
    }
};

using LayerEntries = schedule::Sequence<
    schedule::With<QkvOf, NormMultiplyEntries<QkvLayout, QkvMultiply, WriteQkv>>,
    schedule::With<CausalOf, schedule::Start<CausalKeyValues, CausalFeed>,
                   schedule::Repeat<KvHeads, schedule::Bound<CausalSchedule, CausalHead>>>,
    schedule::Bound<vt::ProjectionSchedule<kQueryWidth, kLlmHidden, true>, OutputOf>,
    schedule::Repeat<MlpChunks, schedule::With<Fc1Of, NormMultiplyEntries<LlmFc1, Fc1Multiply, ReluSquared>>,
                     schedule::With<Fc2Of, HandoverMultiplyEntries<LlmFc2, Fc2Multiply, Accumulate>>>>;

using PrefillGraph = schedule::Graph<
    PrefillValues, PrefillLayout,
    schedule::Sequence<schedule::Serial<PrefillInputs>, schedule::Repeat<Layers, schedule::With<LayerOf, LayerEntries>>,
                       schedule::Serial<PrefillOutputs>>>;

}

runtime::Status run_prefill(runtime::Session & session, const PrefillArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse language_model(state->in_use);
    if (!language_model.taken()) return std::unexpected(runtime::Error::kBadParameter);
    const int layers = arguments.layers;
    if (layers < 1 || layers > kMaximumLayers || arguments.tokens < 1 ||
        key_blocks_of(arguments.tokens) > kMaximumKeyBlocks || arguments.x == nullptr || arguments.rope == nullptr ||
        arguments.y == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights weights[kMaximumLayers];
    if (const runtime::Status resolved =
            layers_in_model<kLlmLayerReferences>(session, arguments.references, layers, weights);
        !resolved) {
        return resolved;
    }
    KvCache & cache = state->kv_cache;
    if (cache.layers > 0 && (layers > cache.layers || arguments.tokens > cache.capacity * 32)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    PrefillValues values{};
    values.tokens = arguments.tokens;
    values.layer_count = layers;
    values.layers = weights;
    values.cache = &cache;
    values.x = arguments.x;
    values.rope = arguments.rope;
    values.y = arguments.y;
    values.all_rows = arguments.all_rows;
    const runtime::Status status = PrefillGraph::run(use, values);
    if (!status) return status;
    if (cache.layers > 0) cache.keys_count = arguments.tokens;
    return {};
}

}
