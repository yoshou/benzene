#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/dpt_head.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/rope_blocks.h"
#include "dsp/models/romav2/state.h"
#include "dsp/primitives/attention.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace matcher_part = protocol::romav2::matcher_part;
namespace match_stat = protocol::romav2::match_stat;
namespace prediction_part = protocol::dpt_head::prediction_part;
namespace convolution = protocol::dpt_head::convolution;
namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
namespace conv = kernels::convolution_fp16;
using schedule::Reads;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;
using vision_transformer::kNarrowWidth;
using vision_transformer::RowScales;
using vision_transformer::Tokens;

constexpr float kMatcherEpsilon = 1e-6f;
constexpr int kMatchTiles = rv::kMatchWidth / 32;
constexpr int kPassBlocks = 16;
constexpr int kStatisticValues = 128;
constexpr int kCoarseScale = 4;
constexpr int kMatcherPairs = rv::kMatcherBlocks / 2;

template <class A, class S, class U>
using Rowwise = schedule::Pipeline<A, schedule::Chain<schedule::Stage<S, schedule::OnWorkers<0>>>, U>;

template <class L>
struct CountUnits {
    template <class A>
    static int units(const A & a) {
        return L::count(a);
    }
};

struct MatchValues : vision_transformer::Geometry, dpt_head::Geometry {
    LayerWeights matcher;
    const LayerWeights * blocks;
    const dpt_head::HeadWeights * head;
    _Float16 * features;
    const float * rope_table;
    const float * fourier;
    float * coarse;
    float * host_coarse;
    _Float16 * host_matched;
    runtime::StageTimer * timer;
    runtime::StageTimer * head_timer;
    int32_t * statistics;
};

template <class... Edges>
using Match = schedule::Placed<MatchValues, Edges...>;

constexpr MatchValues match_geometry(int patch_rows, int patch_columns) {
    MatchValues a{};
    static_cast<vision_transformer::Geometry &>(a) =
        vision_transformer::frame_geometry(2, patch_rows * patch_columns, patch_rows, patch_columns, 0);
    static_cast<dpt_head::Geometry &>(a) = dpt_head::image_geometry(patch_rows, patch_columns, kCoarseScale);
    return a;
}

struct MatchLayout {
    static constexpr MatchValues planned() { return match_geometry(40, 40); }
};

struct PairFeatures {
    using Element = _Float16;
    static _Float16 * address(const MatchValues & a) { return a.features; }
};

struct FourierFeatures {
    using Element = float;
    static float * address(const MatchValues & a) { return const_cast<float *>(a.fourier); }
};

struct CoarseMaps {
    using Element = float;
    static float * address(const MatchValues & a) { return a.coarse; }
};

struct MatcherRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kNarrowWidth * sizeof(_Float16);
    }
};

struct MatchedRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) {
        return static_cast<size_t>(g.tokens) * rv::kMatchWidth * sizeof(float);
    }
};

constexpr size_t match_tile_bytes(const vision_transformer::Geometry & g) {
    return static_cast<size_t>(g.padded_frame_tokens) * rv::kMatchWidth * sizeof(_Float16);
}

struct MatchQueryTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) { return match_tile_bytes(g); }
};

struct MatchKeyTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) { return match_tile_bytes(g); }
};

struct MatchValueTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) { return match_tile_bytes(g); }
};

struct MatchState : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) {
        return (static_cast<size_t>(g.padded_frame_tokens) * rv::kMatchWidth +
                static_cast<size_t>(g.padded_frame_tokens / 32) * kStatisticValues) *
               sizeof(float);
    }
};

struct MatchEmbedding : schedule::Tensor<float> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) {
        return static_cast<size_t>(g.tokens_per_frame) * rv::kMatchWidth * sizeof(float);
    }
};

struct DptTokens : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) {
        return static_cast<size_t>(g.tokens) * rv::kDinov3Hidden * sizeof(_Float16);
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const MatchValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct ProjectorOf {
    static vision_transformer::ProjectionArguments of(
        const Match<Reads<PairFeatures>, Writes<RowScales>, Writes<Tokens<kNarrowWidth>>> & a) {
        return {a.read<PairFeatures>(),
                nullptr,
                a.tokens,
                a.matcher.part<float>(matcher_part::kProjectorInverseScale),
                a.write<RowScales>(),
                a.matcher.part<uint8_t>(matcher_part::kProjectorWeights),
                a.matcher.part<float>(matcher_part::kProjectorScales),
                a.matcher.part<float>(matcher_part::kProjectorBias),
                a.write<Tokens<kNarrowWidth>>()};
    }
};

struct MatcherPairs {
    static constexpr int count(const MatchValues &) { return kMatcherPairs; }
};

template <int kHalf>
struct PairBlock {
    static RopeBlockValues of(const MatchValues & a, int pair) {
        return {{a, a.blocks[2 * pair + kHalf], a.timer, a.statistics}, a.rope_table};
    }
};

struct GlobalForm {
    static constexpr int kWidth = kNarrowWidth;
    static constexpr float kEpsilon = kMatcherEpsilon;
    using Qkv = vision_transformer::PlainQkv<kWidth, vision_transformer::GlobalRows, kEpsilon>;
    using Attention = vision_transformer::AttentionEntries<vision_transformer::GlobalAttention<kWidth>,
                                                           vision_transformer::GlobalRows, kWidth>;
    using Projection = vision_transformer::GlobalProjection<kWidth>;
};

using WithinForm = TableRopeForm<kNarrowWidth, kMatcherEpsilon>;

struct FinalNormArguments {
    const float * tokens;
    const float * gamma;
    const float * beta;
    _Float16 * rows;
    int count;
};

struct FinalNormLayout {
    static const float * tokens(const FinalNormArguments & a) { return a.tokens; }
    static const float * gamma(const FinalNormArguments & a) { return a.gamma; }
    static const float * beta(const FinalNormArguments & a) { return a.beta; }
    static _Float16 * rows(const FinalNormArguments & a) { return a.rows; }
    static int count(const FinalNormArguments & a) { return a.count; }
};

template <class L, class A>
concept NormalizedRowsLayout = requires(const A & a) {
    { L::tokens(a) } -> std::convertible_to<const float *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, NormalizedRowsLayout<A> L>
struct FinalNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const auto * x = vector::vectors(L::tokens(a) + static_cast<size_t>(unit.index) * kNarrowWidth);
        vector::prefetch_to_l2(x + kNarrowWidth / 32, kNarrowWidth * 4, kNarrowWidth * 4, 1);
        Vector<float> y[kNarrowWidth / 32];
        tile::layer_norm_row<kNarrowWidth / 32>(x, y, vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)),
                                                kMatcherEpsilon);
        auto * out = vector::vectors(L::rows(a) + static_cast<size_t>(unit.index) * kNarrowWidth);
        for (int k = 0; k < kNarrowWidth / 64; k++) out[k] = to_float16(y[2 * k], y[2 * k + 1]);
    }
};

using FinalNormSchedule =
    Rowwise<FinalNormArguments, FinalNorm<FinalNormArguments, FinalNormLayout>, CountUnits<FinalNormLayout>>;

struct FinalNormOf {
    static FinalNormArguments of(const Match<Reads<Tokens<kNarrowWidth>>, Writes<MatcherRows>> & a) {
        return {a.read<Tokens<kNarrowWidth>>(), a.matcher.part<float>(matcher_part::kNormGamma),
                a.matcher.part<float>(matcher_part::kNormBeta), a.write<MatcherRows>(), a.tokens};
    }
};

struct MatchedOf {
    static vision_transformer::ProjectionArguments of(
        const Match<Reads<MatcherRows>, Writes<RowScales>, Writes<MatchedRows>> & a) {
        return {a.read<MatcherRows>(),
                nullptr,
                a.tokens,
                a.matcher.part<float>(matcher_part::kOutputInverseScale),
                a.write<RowScales>(),
                a.matcher.part<uint8_t>(matcher_part::kOutputWeights),
                a.matcher.part<float>(matcher_part::kOutputScales),
                a.matcher.part<float>(matcher_part::kOutputBias),
                a.write<MatchedRows>()};
    }
};

enum class TileKind { kQueries, kKeys, kValues };

struct TileArguments {
    const float * rows;
    int count;
    int blocks;
    _Float16 * tiles;
};

template <TileKind kKindValue, bool kNormalizedValue>
struct TileLayout {
    static constexpr TileKind kKind = kKindValue;
    static constexpr bool kNormalized = kNormalizedValue;
    static const float * rows(const TileArguments & a) { return a.rows; }
    static int count(const TileArguments & a) { return a.count; }
    static int blocks(const TileArguments & a) { return a.blocks; }
    static _Float16 * tiles(const TileArguments & a) { return a.tiles; }
};

template <class L, class A>
concept RowTilesLayout = requires(const A & a) {
    { L::kKind } -> std::convertible_to<TileKind>;
    { L::kNormalized } -> std::convertible_to<bool>;
    { L::rows(a) } -> std::convertible_to<const float *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
    { L::tiles(a) } -> std::convertible_to<_Float16 *>;
};

struct TileRows : schedule::Staging<Vector<_Float16>, 32 * rv::kMatchWidth / 64> {};

template <class A, RowTilesLayout<A> L>
struct BlockTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Local<TileRows> scratch) {
        const int block = unit.index;
        auto * rows = reinterpret_cast<_Float16 *>(scratch.data);
        for (int r = 0; r < 32; r++) {
            const int row = 32 * block + r;
            auto * out = vector::vectors(rows + static_cast<size_t>(r) * rv::kMatchWidth);
            if (row >= L::count(a)) {
                for (int k = 0; k < rv::kMatchWidth / 64; k++) out[k] = Vector<_Float16>::zero();
                continue;
            }
            const auto * in = vector::vectors(L::rows(a) + static_cast<size_t>(row) * rv::kMatchWidth);
            Vector<float> scale = Vector<float>::splat(1.0f);
            if constexpr (L::kNormalized) {
                Vector<float> squares = Vector<float>::zero();
                for (int k = 0; k < rv::kMatchWidth / 32; k++) squares = squares + in[k] * in[k];
                scale = scale * vector::precise_reciprocal_square_root(vector::sum_to_all_lanes(squares));
            }
            for (int k = 0; k < rv::kMatchWidth / 64; k++) {
                out[k] = to_float16(in[2 * k] * scale, in[2 * k + 1] * scale);
            }
        }
        for (int chunk = 0; chunk < rv::kMatchWidth / 64; chunk++) {
            const _Float16 * chunk_rows = rows + 64 * chunk;
            if constexpr (L::kKind == TileKind::kKeys) {
                auto * tiles = vector::vectors(L::tiles(a) + (static_cast<size_t>(block) * kMatchTiles + 2 * chunk) *
                                                                 fp16::kHalfwords);
                for (int line = 0; line < 16; line++) {
                    const VectorPair<_Float16> lines = fp16::lines_of_rows(
                        vector::vectors(chunk_rows + static_cast<size_t>(2 * line) * rv::kMatchWidth)[0],
                        vector::vectors(chunk_rows + static_cast<size_t>(2 * line + 1) * rv::kMatchWidth)[0]);
                    tiles[line] = lines.low();
                    tiles[fp16::kVectors + line] = lines.high();
                }
            } else if constexpr (L::kKind == TileKind::kQueries) {
                auto * first = vector::vectors(L::tiles(a) + (static_cast<size_t>(block) * kMatchTiles + 2 * chunk) *
                                                                 fp16::kHalfwords);
                fp16::transpose_row_block(chunk_rows, rv::kMatchWidth, first, first + fp16::kVectors);
            } else {
                auto * first = vector::vectors(L::tiles(a) + (static_cast<size_t>(2 * chunk) * L::blocks(a) + block) *
                                                                 fp16::kHalfwords);
                fp16::transpose_row_block(chunk_rows, rv::kMatchWidth, first,
                                          first + static_cast<size_t>(L::blocks(a)) * fp16::kVectors);
            }
        }
    }
};

template <class L>
struct BlockUnits {
    template <class A>
    static int units(const A & a) {
        return L::blocks(a);
    }
};

template <TileKind kKind, bool kNormalized>
using TileSchedule = Rowwise<TileArguments, BlockTiles<TileArguments, TileLayout<kKind, kNormalized>>,
                             BlockUnits<TileLayout<kKind, kNormalized>>>;

struct QueryTilesOf {
    static TileArguments of(const Match<Reads<MatchedRows>, Writes<MatchQueryTiles>> & a) {
        return {a.read<MatchedRows>(), a.tokens_per_frame, a.padded_frame_tokens / 32, a.write<MatchQueryTiles>()};
    }
};

struct KeyTilesOf {
    static TileArguments of(const Match<Reads<MatchedRows>, Writes<MatchKeyTiles>> & a) {
        return {a.read<MatchedRows>() + static_cast<size_t>(a.tokens_per_frame) * rv::kMatchWidth, a.tokens_per_frame,
                a.padded_frame_tokens / 32, a.write<MatchKeyTiles>()};
    }
};

struct ValueTilesOf {
    static TileArguments of(const Match<Reads<FourierFeatures>, Writes<MatchValueTiles>> & a) {
        return {a.read<FourierFeatures>(), a.tokens_per_frame, a.padded_frame_tokens / 32, a.write<MatchValueTiles>()};
    }
};

struct MatchAttentionArguments {
    const _Float16 * queries;
    float * state;
    float * outputs;
    float score_scale;
    int query_count;
    int query_blocks;
    int key_count;
    int pass;
    int passes;
};

struct MatchTiles {
    const _Float16 * keys;
    const _Float16 * values;
    int key_blocks;
};

struct MatchKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = MatchTiles;
    static constexpr int kSlots = 2;
    static constexpr size_t kSlotBytes = static_cast<size_t>(2) * kPassBlocks * kMatchTiles * fp16::kBytes;
    static int transfers(const Source &, int) { return 2; }
    static schedule::Transfer transfer(const Source & s, int pass, int part) {
        const int first = pass * kPassBlocks;
        const int blocks = s.key_blocks - first < kPassBlocks ? s.key_blocks - first : kPassBlocks;
        if (part == 0) {
            const auto bytes = static_cast<uint32_t>(static_cast<size_t>(blocks) * kMatchTiles * fp16::kBytes);
            return {0, s.keys + static_cast<size_t>(first) * kMatchTiles * fp16::kHalfwords, bytes, 1, bytes, bytes};
        }
        return {static_cast<size_t>(kPassBlocks) * kMatchTiles * fp16::kBytes,
                s.values + static_cast<size_t>(first) * fp16::kHalfwords,
                static_cast<uint32_t>(static_cast<size_t>(blocks) * fp16::kBytes),
                static_cast<uint32_t>(kMatchTiles),
                static_cast<uint32_t>(static_cast<size_t>(kPassBlocks) * fp16::kBytes),
                static_cast<uint32_t>(static_cast<size_t>(s.key_blocks) * fp16::kBytes)};
    }
    static int segment(const MatchAttentionArguments & a, int) { return a.pass; }
};

struct MatchAttentionLayout {
    static constexpr int kDTiles = kMatchTiles;
    struct Queries : fp16::Buffer<kMatchTiles + 1> {};
    struct Scores : fp16::Buffer<kPassBlocks> {};
    struct Probabilities : fp16::Buffer<kPassBlocks + 1> {};
    struct Outputs : fp16::Buffer<kMatchTiles> {};
    using KeyValues = MatchKeyValues;
    static attention::KeyRange keys(const MatchAttentionArguments & a, int) {
        int keys = a.key_count - 32 * kPassBlocks * a.pass;
        keys = keys < 32 * kPassBlocks ? keys : 32 * kPassBlocks;
        return {(keys + 31) / 32, keys, 0, 0};
    }
    static size_t value_offset(const MatchAttentionArguments &) {
        return static_cast<size_t>(kPassBlocks) * kMatchTiles * fp16::kVectors;
    }
    static int value_stride(const MatchAttentionArguments &) { return kPassBlocks; }
    static const _Float16 * queries(const MatchAttentionArguments & a) { return a.queries; }
    static float * state(const MatchAttentionArguments & a) { return a.state; }
    static float * outputs(const MatchAttentionArguments & a) { return a.outputs; }
    static float score_scale(const MatchAttentionArguments & a) { return a.score_scale; }
    static int query_count(const MatchAttentionArguments & a) { return a.query_count; }
    static int pass(const MatchAttentionArguments & a) { return a.pass; }
    static int passes(const MatchAttentionArguments & a) { return a.passes; }
    static float * block_statistics(const MatchAttentionArguments & a, int block) {
        return a.state + static_cast<size_t>(a.query_blocks) * 32 * rv::kMatchWidth +
               static_cast<size_t>(block) * kStatisticValues;
    }
};

template <class L, class A>
concept QueryLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
    { L::score_scale(a) } -> std::convertible_to<float>;
};

template <class A, QueryLayout<A> L>
    requires attention::Shaped<L>
struct MatchQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const auto * tiles =
            vector::vectors(L::queries(a) + static_cast<size_t>(unit.index) * kMatchTiles * fp16::kHalfwords);
        for (int v = 0; v < kMatchTiles * fp16::kVectors; v++) out.data[v] = tiles[v];
        fp16::write_output_block(out.data + kMatchTiles * fp16::kVectors, Vector<float>::splat(L::score_scale(a)));
    }
};

template <class L, class A>
concept PassLayout = requires(const A & a, int block) {
    { L::passes(a) } -> std::convertible_to<int>;
    { L::block_statistics(a, block) } -> std::convertible_to<float *>;
};

template <class A, PassLayout<A> L>
    requires attention::RangeLayout<L, A>
struct MatchSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Scores> in,
                    schedule::Out<typename L::Probabilities> out) {
        const attention::KeyRange range = L::keys(a, unit.index);
        if (L::passes(a) == 1) {
            tile::attention::softmax(in.data, range.keys, out.data);
            return;
        }
        Vector<float> statistics[2];
        tile::attention::softmax(in.data, range.keys, out.data, statistics);
        float * s = L::block_statistics(a, unit.index);
        vector::store(s, statistics[0]);
        vector::store(s + 32, statistics[1]);
    }
};

struct RowScratch : schedule::Scratch<Vector<_Float16>, 32> {};

template <class L, class A>
concept RowsLayout = PassLayout<L, A> && requires(const A & a) {
    { L::query_count(a) } -> std::convertible_to<int>;
    { L::pass(a) } -> std::convertible_to<int>;
    { L::state(a) } -> std::convertible_to<float *>;
    { L::outputs(a) } -> std::convertible_to<float *>;
};

template <class A, RowsLayout<A> L>
    requires attention::Shaped<L>
struct MatchRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in,
                    schedule::Local<RowScratch> scratch) {
        const int block = unit.index;
        const int valid = L::query_count(a) - 32 * block < 32 ? L::query_count(a) - 32 * block : 32;
        const bool first_pass = L::pass(a) == 0;
        const bool last_pass = L::pass(a) + 1 == L::passes(a);
        alignas(128) float weights[2][32];
        if (L::passes(a) > 1) tile::attention::merge_weights(first_pass, L::block_statistics(a, block), weights);
        auto * rows = reinterpret_cast<_Float16 *>(scratch.data);
        for (int chunk = 0; chunk < rv::kMatchWidth / 64; chunk++) {
            fp16::untranspose_row_block(in.data + 2 * chunk * fp16::kVectors,
                                        in.data + (2 * chunk + 1) * fp16::kVectors, rows, 64);
            for (int r = 0; r < valid; r++) {
                const Vector<_Float16> row = vector::vectors(rows + 64 * r)[0];
                const size_t at = static_cast<size_t>(32 * block + r) * rv::kMatchWidth + 64 * chunk;
                if (L::passes(a) == 1) {
                    const VectorPair<float> values = to_float32(row);
                    auto * out = vector::vectors(L::outputs(a) + at);
                    out[0] = values.low();
                    out[1] = values.high();
                    continue;
                }
                const VectorPair<float> merged =
                    tile::attention::merge_row(row, weights, r, first_pass, vector::vectors(L::state(a) + at));
                if (last_pass) {
                    auto * out = vector::vectors(L::outputs(a) + at);
                    out[0] = merged.low();
                    out[1] = merged.high();
                }
            }
        }
    }
};

struct QueryBlockUnits {
    static int units(const MatchAttentionArguments & a) { return a.query_blocks; }
};

using MatchSchedule = schedule::Pipeline<
    MatchAttentionArguments,
    schedule::Chain<schedule::Stage<MatchQueries<MatchAttentionArguments, MatchAttentionLayout>, schedule::OnWorkers<0>,
                                    schedule::Ring<3>>,
                    schedule::Stage<attention::StreamedScores<MatchAttentionArguments, MatchAttentionLayout>,
                                    schedule::OnDriver<0>, schedule::Ring<4>>,
                    schedule::Stage<MatchSoftmax<MatchAttentionArguments, MatchAttentionLayout>, schedule::OnWorkers<1>,
                                    schedule::Ring<4>>,
                    schedule::Stage<attention::StreamedValues<MatchAttentionArguments, MatchAttentionLayout>,
                                    schedule::OnDriver<1>, schedule::Ring<3>>,
                    schedule::Stage<MatchRows<MatchAttentionArguments, MatchAttentionLayout>, schedule::OnWorkers<2>>>,
    QueryBlockUnits>;

struct MatchAttention {
    static MatchAttentionArguments of(
        const Match<Reads<MatchQueryTiles>, Writes<MatchState>, Writes<MatchEmbedding>> & a) {
        const int blocks = a.padded_frame_tokens / 32;
        MatchAttentionArguments b{};
        b.queries = a.read<MatchQueryTiles>();
        b.state = a.write<MatchState>();
        b.outputs = a.write<MatchEmbedding>();
        b.score_scale = 1.4426950408889634f / a.matcher.part<float>(matcher_part::kTemperature)[0];
        b.query_count = a.tokens_per_frame;
        b.query_blocks = blocks;
        b.key_count = a.tokens_per_frame;
        b.passes = (blocks + kPassBlocks - 1) / kPassBlocks;
        return b;
    }
};

struct MatchKeyValueFeed {
    static schedule::StreamFeed<MatchKeyValues> of(
        const schedule::Placed<MatchAttentionArguments, Reads<MatchKeyTiles>, Reads<MatchValueTiles>> & a) {
        return {MatchTiles{a.read<MatchKeyTiles>(), a.read<MatchValueTiles>(), (a.key_count + 31) / 32}, a.passes};
    }
};

struct MatchPasses {
    static constexpr int count(const MatchAttentionArguments & a) { return a.passes; }
};

struct MatchPass {
    static MatchAttentionArguments of(const MatchAttentionArguments & a, int pass) {
        MatchAttentionArguments b = a;
        b.pass = pass;
        return b;
    }
};

using MatchAttentionEntries = schedule::With<MatchAttention, schedule::Start<MatchKeyValues, MatchKeyValueFeed>,
                                             schedule::Repeat<MatchPasses, schedule::Bound<MatchSchedule, MatchPass>>>;

struct DptTokenArguments {
    const _Float16 * features;
    const float * matched;
    const float * embedding;
    _Float16 * tokens;
    int count;
};

struct DptTokenLayout {
    static const _Float16 * features(const DptTokenArguments & a) { return a.features; }
    static const float * matched(const DptTokenArguments & a) { return a.matched; }
    static const float * embedding(const DptTokenArguments & a) { return a.embedding; }
    static _Float16 * tokens(const DptTokenArguments & a) { return a.tokens; }
    static int count(const DptTokenArguments & a) { return a.count; }
};

template <class L, class A>
concept TokenPairLayout = requires(const A & a) {
    { L::features(a) } -> std::convertible_to<const _Float16 *>;
    { L::matched(a) } -> std::convertible_to<const float *>;
    { L::embedding(a) } -> std::convertible_to<const float *>;
    { L::tokens(a) } -> std::convertible_to<_Float16 *>;
    { L::count(a) } -> std::convertible_to<int>;
};

template <class L, class A>
    requires TokenPairLayout<L, A>
[[gnu::noinline]] void dpt_token_patch(const A & a, int patch) {
    const auto * features = vector::vectors(L::features(a) + static_cast<size_t>(patch) * rv::kFeatureWidth);
    const auto * m = vector::vectors(L::matched(a) + static_cast<size_t>(patch) * rv::kMatchWidth);
    const auto * e = vector::vectors(L::embedding(a) + static_cast<size_t>(patch) * rv::kMatchWidth);
    auto * first = vector::vectors(L::tokens(a) + static_cast<size_t>(patch) * rv::kDinov3Hidden);
    auto * second = vector::vectors(L::tokens(a) + static_cast<size_t>(L::count(a) + patch) * rv::kDinov3Hidden);
    for (int k = 0; k < rv::kDinov3Hidden / 64; k++) {
        first[k] = features[k];
        const VectorPair<float> f = to_float32(features[rv::kDinov3Hidden / 64 + k]);
        second[k] = to_float16(f.low() + m[2 * k] + e[2 * k], f.high() + m[2 * k + 1] + e[2 * k + 1]);
    }
}

template <class A, TokenPairLayout<A> L>
struct DptTokenRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { dpt_token_patch<L>(a, unit.index); }
};

using DptTokenSchedule =
    Rowwise<DptTokenArguments, DptTokenRows<DptTokenArguments, DptTokenLayout>, CountUnits<DptTokenLayout>>;

struct DptTokensOf {
    static DptTokenArguments of(
        const Match<Reads<PairFeatures>, Reads<MatchedRows>, Reads<MatchEmbedding>, Writes<DptTokens>> & a) {
        return {a.read<PairFeatures>(), a.read<MatchedRows>(), a.read<MatchEmbedding>(), a.write<DptTokens>(),
                a.tokens_per_frame};
    }
};

struct TrunkOf {
    static dpt_head::TrunkValues of(const Match<Reads<DptTokens>> & a) {
        const _Float16 * first = a.read<DptTokens>();
        const _Float16 * second = first + static_cast<size_t>(a.tokens_per_frame) * rv::kDinov3Hidden;
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        dpt_head::TrunkValues values{};
        static_cast<dpt_head::Geometry &>(values) = a;
        values.head = a.head;
        values.kept[0] = first;
        values.kept[1] = first;
        values.kept[2] = second;
        values.kept[3] = second;
        values.first_token = 0;
        values.norm_gamma = misc.part<float>(prediction_part::kNormGamma);
        values.norm_beta = misc.part<float>(prediction_part::kNormBeta);
        values.positions = nullptr;
        values.timer = a.head_timer;
        values.statistics = a.statistics + match_stat::kDptStatistics;
        return values;
    }
};

struct CoarseImageOf {
    static dpt_head::ResampleArguments of(
        const dpt_head::Trunk<Reads<dpt_head::HeadFeatures>, Writes<dpt_head::ImageFeatures>,
                              Writes<dpt_head::ColumnSources>> & a) {
        return {a.read<dpt_head::HeadFeatures>(),
                a.write<dpt_head::ImageFeatures>(),
                a.write<dpt_head::ColumnSources>(),
                nullptr,
                nullptr,
                dpt_head::PathGrid<1>::rows(a),
                dpt_head::PathGrid<1>::columns(a),
                a.height,
                a.width,
                false};
    }
};

struct CoarseArguments {
    const float * hidden_rows;
    const float * weights;
    const float * bias;
    float * coarse;
    int pixels;
};

struct CoarseLayout {
    static const float * hidden_rows(const CoarseArguments & a) { return a.hidden_rows; }
    static const float * weights(const CoarseArguments & a) { return a.weights; }
    static const float * bias(const CoarseArguments & a) { return a.bias; }
    static float * coarse(const CoarseArguments & a) { return a.coarse; }
    static int pixels(const CoarseArguments & a) { return a.pixels; }
};

template <class L, class A>
concept CoarsePixelsLayout = requires(const A & a) {
    { L::hidden_rows(a) } -> std::convertible_to<const float *>;
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::coarse(a) } -> std::convertible_to<float *>;
    { L::pixels(a) } -> std::convertible_to<int>;
};

template <class A, CoarsePixelsLayout<A> L>
struct CoarsePixels {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int first = 32 * unit.index;
        const int pixels = L::pixels(a) - first < 32 ? L::pixels(a) - first : 32;
        const auto * hidden = vector::vectors(L::hidden_rows(a) + static_cast<size_t>(first) * 32);
        alignas(128) float values[rv::kCoarseChannels][32];
        for (int o = 0; o < rv::kCoarseChannels; o++) {
            const Vector<float> weights = vector::load(L::weights(a) + 32 * o);
            Vector<float> products[32];
#pragma clang loop unroll(full)
            for (int p = 0; p < 32; p++) products[p] = hidden[p < pixels ? p : 0] * weights;
            vector::store(values[o], dpt_head::lane_sums(products) + L::bias(a)[o]);
        }
        float * out = L::coarse(a) + static_cast<size_t>(first) * rv::kCoarseChannels;
        for (int p = 0; p < pixels; p++) {
            for (int o = 0; o < rv::kCoarseChannels; o++) out[p * rv::kCoarseChannels + o] = values[o][p];
        }
    }
};

template <class L>
struct PixelBlockUnits {
    template <class A>
    static int units(const A & a) {
        return (L::pixels(a) + 31) / 32;
    }
};

using CoarseSchedule =
    Rowwise<CoarseArguments, CoarsePixels<CoarseArguments, CoarseLayout>, PixelBlockUnits<CoarseLayout>>;

struct CoarseOf {
    static CoarseArguments of(const dpt_head::Trunk<Reads<dpt_head::HiddenRows>, Writes<CoarseMaps>> & a) {
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        return {a.read<dpt_head::HiddenRows>(), misc.part<float>(prediction_part::kLastConvWeights),
                misc.part<float>(prediction_part::kLastConvBias), a.write<CoarseMaps>(), a.height * a.width};
    }
};

struct HostCoarse {
    static runtime::Status run(runtime::Session & session, const Match<Reads<CoarseMaps>> & a) {
        if (a.host_coarse == nullptr) return {};
        return runtime::copy_memory(session, a.host_coarse, a.read<CoarseMaps>(),
                                    static_cast<size_t>(a.height) * a.width * rv::kCoarseChannels * sizeof(float));
    }
};

struct HalfRowArguments {
    const float * rows;
    _Float16 * halves;
    int count;
};

struct HalfRowLayout {
    static const float * rows(const HalfRowArguments & a) { return a.rows; }
    static _Float16 * halves(const HalfRowArguments & a) { return a.halves; }
    static int count(const HalfRowArguments & a) { return a.count; }
};

template <class L, class A>
concept HalfRowsLayout = requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const float *>;
    { L::halves(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, HalfRowsLayout<A> L>
struct HalfRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const auto * in = vector::vectors(L::rows(a) + static_cast<size_t>(unit.index) * rv::kMatchWidth);
        auto * out = vector::vectors(L::halves(a) + static_cast<size_t>(unit.index) * rv::kMatchWidth);
        for (int k = 0; k < rv::kMatchWidth / 64; k++) out[k] = to_float16(in[2 * k], in[2 * k + 1]);
    }
};

using HalfRowSchedule = Rowwise<HalfRowArguments, HalfRows<HalfRowArguments, HalfRowLayout>, CountUnits<HalfRowLayout>>;

struct HostMatching {
    static bool usable(const MatchValues & a) { return a.host_matched != nullptr; }
};

struct HostMatchedOf {
    static HalfRowArguments of(const Match<Reads<MatchedRows>> & a) {
        return {a.read<MatchedRows>(), a.host_matched, a.tokens};
    }
};

using MatchEntries = schedule::Sequence<
    schedule::Serial<vision_transformer::FrameRowTables>, schedule::Serial<vision_transformer::GlobalRowTable>,
    schedule::Serial<FramePositionTable>, schedule::Serial<Lap<match_stat::kWorkspaceMicroseconds>>,
    schedule::Bound<vision_transformer::ProjectionSchedule<rv::kFeatureWidth, kNarrowWidth, false>, ProjectorOf>,
    schedule::Serial<Lap<match_stat::kProjectorMicroseconds>>,
    schedule::Repeat<MatcherPairs, schedule::With<PairBlock<0>, vision_transformer::BlockEntries<GlobalForm>>,
                     schedule::With<PairBlock<1>, vision_transformer::BlockEntries<WithinForm>>>,
    schedule::Bound<FinalNormSchedule, FinalNormOf>,
    schedule::Bound<vision_transformer::ProjectionSchedule<kNarrowWidth, rv::kMatchWidth, false>, MatchedOf>,
    schedule::Serial<Lap<match_stat::kOutputMicroseconds>>,
    schedule::Bound<TileSchedule<TileKind::kQueries, true>, QueryTilesOf>,
    schedule::Bound<TileSchedule<TileKind::kKeys, true>, KeyTilesOf>,
    schedule::Bound<TileSchedule<TileKind::kValues, false>, ValueTilesOf>, MatchAttentionEntries,
    schedule::Bound<DptTokenSchedule, DptTokensOf>, schedule::Serial<Lap<match_stat::kMatchEmbeddingMicroseconds>>,
    schedule::With<
        TrunkOf, dpt_head::TrunkEntries<rv::kDinov3Hidden>,
        dpt_head::ResampleEntries<dpt_head::kHeadFeatures, CoarseImageOf>,
        fp16_maps::ConvolutionEntries<conv::Shape<dpt_head::kHeadFeatures, 3, 3, 1, dpt_head::kHiddenFeatures, 8>,
                                      conv::ToF32Relu, dpt_head::HiddenOf>,
        schedule::Bound<CoarseSchedule, CoarseOf>>,
    schedule::Serial<Lap<match_stat::kDptMicroseconds>>, schedule::Serial<HostCoarse>,
    schedule::Either<HostMatching, schedule::Bound<HalfRowSchedule, HostMatchedOf>, schedule::Sequence<>>>;

using MatchGraph = schedule::Graph<MatchValues, MatchLayout, MatchEntries>;

}

runtime::Status run_match(runtime::Session & session, const MatchArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    runtime::StageTimer call_timer(a.statistics);
    if (a.rope_table == nullptr || a.fourier == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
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

    runtime::StageTimer timer(a.statistics);
    runtime::StageTimer head_timer(a.statistics + match_stat::kDptStatistics);
    MatchValues values = match_geometry(patch_rows, patch_columns);
    values.matcher = *matcher;
    values.blocks = blocks;
    values.head = &head;
    values.features = state->features.get();
    values.rope_table = a.rope_table;
    values.fourier = a.fourier;
    values.coarse = state->coarse.get();
    values.host_coarse = a.coarse;
    values.host_matched = a.matched;
    values.timer = &timer;
    values.head_timer = &head_timer;
    values.statistics = a.statistics;
    if (const runtime::Status status = MatchGraph::run(use, values); !status) return status;
    state->coarse_ready = true;
    call_timer.lap(match_stat::kTotalMicroseconds);
    return {};
}

}
