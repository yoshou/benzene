#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/blocks.h"
#include "dsp/models/abot_recon/state.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/segment_attention.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/constexpr_math.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

namespace block_stat = protocol::block_stat;
namespace frame_stat = protocol::abot_recon::frame_stat;
namespace tail_part = protocol::abot_recon::tail_part;
namespace vt_part = protocol::vision_transformer::block_part;
namespace vt = vision_transformer;
using protocol::abot_recon::kBlockReferences;
using protocol::abot_recon::kPatchInputs;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

constexpr int kDinov2Blocks = 24;
constexpr int kBlocks = kDinov2Blocks + kLayers;
constexpr int kPairs = kLayers / 2;
constexpr int kDinov2Special = protocol::abot_recon::kDinov2SpecialTokens;
static_assert(kDinov2Special == kRegisterTokens, "DINOv2's special tokens and the decoder's share the frame layout");
constexpr int kRopeAxes = 3;
constexpr int kKeepItemRows = 16;

struct PairAxis {
    int axis;
    int index;
    int dimensions;
};

constexpr PairAxis pair_axis(int pair) {
    if (pair < 10) return {0, pair, 20};
    if (pair < 21) return {1, pair - 10, 22};
    return {2, pair - 21, 22};
}

void fill_rope_entry(float * entry, int axis, double position) {
    for (int half = 0; half < 2; half++) {
        float * cosines = entry + 64 * half;
        float * sines = cosines + 32;
        for (int lane = 0; lane < 16; lane++) {
            const PairAxis pair = pair_axis(16 * half + lane);
            double angle = 0.0;
            if (pair.axis == axis) angle = position / pow(10000.0, 2.0 * pair.index / pair.dimensions);
            const auto c = static_cast<float>(cos(angle));
            const auto s = static_cast<float>(sin(angle));
            cosines[lane] = c;
            cosines[lane + 16] = c;
            sines[lane] = -s;
            sines[lane + 16] = s;
        }
    }
}

constexpr int kRopePositions = kRegisterTokens + 126;
using RopeTable = std::array<float, kRopePositions * 128>;

consteval RopeTable rope_table(int axis) {
    RopeTable table{};
    for (int half = 0; half < 2; half++) {
        for (int lane = 0; lane < 16; lane++) {
            const PairAxis pair = pair_axis(16 * half + lane);
            const double divisor = pair.axis == axis ? scalar::pow(10000.0, 2.0 * pair.index / pair.dimensions) : 0.0;
            for (int position = 0; position < kRopePositions; position++) {
                float * cosines = table.data() + static_cast<size_t>(position) * 128 + 64 * half;
                float * sines = cosines + 32;
                float c = 1.0f;
                float s = 0.0f;
                if (pair.axis == axis) {
                    const scalar::SineCosine rotation = scalar::sine_cosine(position / divisor);
                    c = static_cast<float>(rotation.cosine);
                    s = static_cast<float>(rotation.sine);
                }
                cosines[lane] = c;
                cosines[lane + 16] = c;
                sines[lane] = -s;
                sines[lane + 16] = s;
            }
        }
    }
    return table;
}

alignas(128) constexpr RopeTable kRowRopeTable = rope_table(1);
alignas(128) constexpr RopeTable kColumnRopeTable = rope_table(2);

struct FrameValues : vt::Geometry {
    int frames_seen;
    const LayerWeights * blocks;
    LayerWeights tail;
    const _Float16 * patches;
    const float * positions;
    const float * special_tokens;
    const float * time_rope;
    uint8_t * const * cache_keys;
    uint8_t * const * cache_values;
    _Float16 * output;
    _Float16 * host_output;
    runtime::StageTimer * timer;
    runtime::StageTimer * block_timer;
    runtime::StageTimer * dinov2_timer;
    int32_t * statistics;
    int32_t * dinov2_statistics;
};

template <class... Edges>
using Frame = schedule::Placed<FrameValues, Edges...>;

struct FrameLayout {
    static constexpr FrameValues planned() {
        constexpr int kPatchRows = 20;
        constexpr int kPatchColumns = 36;
        FrameValues a{};
        static_cast<vt::Geometry &>(a) = vt::frame_geometry(1, kRegisterTokens + kPatchRows * kPatchColumns, kPatchRows,
                                                            kPatchColumns, kDinov2Special);
        a.frames_seen = kKvCacheFrames;
        return a;
    }
};

struct RopePositions : schedule::Tensor<int16_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.frame_layout_rows) * kRopeAxes * sizeof(int16_t);
    }
};

struct GateRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.frame_layout_rows) * kHidden * sizeof(float);
    }
};

struct OutputRows {
    using Element = _Float16;
    static _Float16 * address(const FrameValues & a) { return a.output; }
};

struct RopePositionTable {
    static runtime::Status run(const Frame<Writes<RopePositions>> & a) {
        int16_t * positions = a.write<RopePositions>();
        for (int row = 0; row < a.frame_layout_rows; row++) {
            int16_t * position = positions + static_cast<size_t>(row) * kRopeAxes;
            const int patch = row - kRegisterTokens;
            position[0] = 0;
            if (row >= a.tokens) {
                position[1] = 0;
                position[2] = 0;
            } else if (patch < 0) {
                position[1] = static_cast<int16_t>(row);
                position[2] = static_cast<int16_t>(row);
            } else {
                position[1] = static_cast<int16_t>(kRegisterTokens + patch / a.patch_columns);
                position[2] = static_cast<int16_t>(kRegisterTokens + patch % a.patch_columns);
            }
        }
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const FrameValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct Dinov2Embedding {
    static vt::EmbeddingValues of(const FrameValues & a) {
        return {a, a.patches, a.positions, a.special_tokens, a.tail.part<uint8_t>(tail_part::kPatchEmbedding)};
    }
};

struct Dinov2Blocks {
    static constexpr int count(const FrameValues &) { return kDinov2Blocks; }
};

struct Dinov2Block {
    static vt::BlockValues of(const FrameValues & a, int block) {
        return {a, a.blocks[block], a.dinov2_timer, a.dinov2_statistics};
    }
};

struct Dinov2PatchNorm {
    static vt::PatchNormValues of(const FrameValues & a) {
        return {a, a.tail.part<float>(tail_part::kDinov2NormGamma), a.tail.part<float>(tail_part::kDinov2NormBeta)};
    }
};

struct RegisterTokens {
    static runtime::Status run(const Frame<Updates<vt::Tokens<kHidden>>> & a) {
        memcpy(a.write<vt::Tokens<kHidden>>(), a.tail.part<float>(tail_part::kRegisterTokens),
               static_cast<size_t>(kRegisterTokens) * kHidden * sizeof(float));
        return {};
    }
};

struct PairValues : FrameValues {
    int pair;
};

struct Pairs {
    static constexpr int count(const FrameValues &) { return kPairs; }
};

struct PairOf {
    static PairValues of(const FrameValues & a, int pair) { return {a, pair}; }
};

struct LayerValues : vt::BlockValues {
    int frames_seen;
    const float * time_rope;
    uint8_t * cache_keys;
    uint8_t * cache_values;
    bool kept;
};

template <class... Edges>
using Layer = schedule::Placed<LayerValues, Edges...>;

template <int kHalf>
struct LayerOf {
    static LayerValues of(const PairValues & a) {
        return {{a, a.blocks[kDinov2Blocks + 2 * a.pair + kHalf], a.block_timer, a.statistics},
                a.frames_seen,
                a.time_rope,
                a.cache_keys[a.pair],
                a.cache_values[a.pair],
                a.pair == kPairs - 1};
    }
};

struct FrameQkv {
    static vt::QkvArguments of(
        const Layer<Reads<vt::Tokens<kHidden>>, Reads<vt::FrameRows>, Reads<vt::FramePositions>, Writes<vt::RowScales>,
                    Writes<vt::QueryTiles<kHidden>>, Writes<vt::KeyTiles<kHidden>>, Writes<vt::ValueTiles<kHidden>>,
                    Writes<GateRows>> & a) {
        const LayerValues & values = a;
        vt::QkvArguments q = vt::block_qkv(
            values, a.read<vt::Tokens<kHidden>>(), a.read<vt::FrameRows>(), values.frame_layout_rows, kBlockEpsilon,
            values.layer.part<float>(vt_part::kQkNorm),
            vt::Rope{2, a.read<vt::FramePositions>(), {vt::kRopeTable.data()}}, a.write<vt::RowScales>(),
            a.write<vt::QueryTiles<kHidden>>(), a.write<vt::KeyTiles<kHidden>>(), a.write<vt::ValueTiles<kHidden>>());
        q.gates = a.write<GateRows>();
        return q;
    }
};

struct GlobalQkv {
    static vt::QkvArguments of(
        const Layer<Reads<vt::Tokens<kHidden>>, Reads<vt::FrameRows>, Reads<RopePositions>, Writes<vt::RowScales>,
                    Writes<vt::QueryTiles<kHidden>>, Writes<vt::KeyTiles<kHidden>>, Writes<vt::ValueTiles<kHidden>>,
                    Writes<GateRows>> & a) {
        const LayerValues & values = a;
        vt::QkvArguments q = vt::block_qkv(
            values, a.read<vt::Tokens<kHidden>>(), a.read<vt::FrameRows>(), values.frame_layout_rows, kBlockEpsilon,
            values.layer.part<float>(vt_part::kQkNorm),
            vt::Rope{
                kRopeAxes, a.read<RopePositions>(), {values.time_rope, kRowRopeTable.data(), kColumnRopeTable.data()}},
            a.write<vt::RowScales>(), a.write<vt::QueryTiles<kHidden>>(), a.write<vt::KeyTiles<kHidden>>(),
            a.write<vt::ValueTiles<kHidden>>());
        q.gates = a.write<GateRows>();
        return q;
    }
};

struct CachedFrame {
    int tokens;
    int frame_tiles;
    int frames_seen;
};

struct GlobalSegments {
    using Values = CachedFrame;
    using Block = LayerValues;
    using Weights = segment_attention::GatedBy<GateRows>;
    static constexpr int kMaximumSegments = 1;
    static constexpr int kMaximumRanges = kKvCacheFrames + 1;

    template <class Sink>
    static constexpr void segments(const CachedFrame & v, Sink & sink) {
        sink.segment(0, v.tokens);
        const int cached = v.frames_seen < kKvCacheFrames ? v.frames_seen : kKvCacheFrames;
        for (int back = cached; back >= 1; back--) {
            sink.range(1, (v.frames_seen - back) % kKvCacheFrames * v.frame_tiles * 32, v.tokens);
        }
        sink.range(0, 0, v.tokens);
    }
    static constexpr int layout_rows(const CachedFrame & v) { return 32 * v.frame_tiles; }
    static constexpr int cache_capacity(const CachedFrame & v) { return kKvCacheFrames * v.frame_tiles; }
    template <class V>
    static constexpr CachedFrame values(const V & v) {
        return {v.tokens, v.padded_frame_tokens / 32, v.frames_seen};
    }
    static const uint8_t * cache_keys(const LayerValues & b) { return b.cache_keys; }
    static const uint8_t * cache_values(const LayerValues & b) { return b.cache_values; }
};

using GatedFrameSegments = FrameSegments<segment_attention::GatedBy<GateRows>>;

struct CacheOf {
    static segment_attention::CacheArguments of(
        const Layer<Reads<vt::KeyTiles<kHidden>>, Reads<vt::ValueTiles<kHidden>>> & a) {
        const LayerValues & values = a;
        const int tiles = values.padded_frame_tokens / 32;
        return {a.read<vt::KeyTiles<kHidden>>(),
                a.read<vt::ValueTiles<kHidden>>(),
                values.cache_keys,
                values.cache_values,
                tiles,
                tiles,
                tiles,
                kKvCacheFrames,
                values.frames,
                values.frames_seen};
    }
};

struct KeepArguments {
    const float * x;
    _Float16 * output;
    int tokens;
};

struct KeepLayout {
    static const float * x(const KeepArguments & a) { return a.x; }
    static _Float16 * output(const KeepArguments & a) { return a.output; }
    static int tokens(const KeepArguments & a) { return a.tokens; }
};

template <class L, class A>
concept OutputHalfLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::output(a) } -> std::convertible_to<_Float16 *>;
    { L::tokens(a) } -> std::convertible_to<int>;
};

template <class A, OutputHalfLayout<A> L>
struct KeepRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int first = unit.index * kKeepItemRows;
        const int end = first + kKeepItemRows < L::tokens(a) ? first + kKeepItemRows : L::tokens(a);
        for (int token = first; token < end; token++) {
            const auto * x = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
            auto * out = vector::vectors(L::output(a) + static_cast<size_t>(token) * kOutputWidth);
            for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(x[2 * k], x[2 * k + 1]);
        }
    }
};

struct KeepUnits {
    static int units(const KeepArguments & a) { return (a.tokens + kKeepItemRows - 1) / kKeepItemRows; }
};

using KeepSchedule =
    schedule::Pipeline<KeepArguments,
                       schedule::Chain<schedule::Stage<KeepRows<KeepArguments, KeepLayout>, schedule::OnWorkers<0>>>,
                       KeepUnits>;

template <int kHalf>
struct KeepOf {
    static KeepArguments of(const Layer<Reads<vt::Tokens<kHidden>>, Updates<OutputRows>> & a) {
        const LayerValues & values = a;
        return {a.read<vt::Tokens<kHidden>>(), a.write<OutputRows>() + kHalf * kHidden, values.tokens};
    }
};

struct Kept {
    static bool usable(const LayerValues & a) { return a.kept; }
};

using FrameLayerEntries = schedule::Sequence<
    schedule::Serial<vt::BlockStart>, schedule::Bound<vt::QkvSchedule<4, kHidden, false>, FrameQkv>,
    schedule::Serial<vt::BlockLap<block_stat::kQkvMicroseconds>>,
    schedule::With<segment_attention::PlanOf<GatedFrameSegments>, segment_attention::Entries<GatedFrameSegments>>,
    schedule::Serial<vt::BlockLap<block_stat::kAttentionMicroseconds>>,
    schedule::Bound<vt::ProjectionSchedule<kHidden, kHidden, true>, vt::FrameProjection<kHidden>>,
    schedule::Serial<vt::BlockLap<block_stat::kOutputMicroseconds>>, BlockMlpEntries,
    schedule::Either<Kept, schedule::Bound<KeepSchedule, KeepOf<0>>, schedule::Sequence<>>>;

using GlobalLayerEntries = schedule::Sequence<
    schedule::Serial<vt::BlockStart>, schedule::Bound<vt::QkvSchedule<4, kHidden, false>, GlobalQkv>,
    schedule::Serial<vt::BlockLap<block_stat::kQkvMicroseconds>>,
    schedule::With<segment_attention::PlanOf<GlobalSegments>, segment_attention::Entries<GlobalSegments>>,
    schedule::Serial<vt::BlockLap<block_stat::kAttentionMicroseconds>>,
    schedule::Bound<vt::ProjectionSchedule<kHidden, kHidden, true>, vt::FrameProjection<kHidden>>,
    schedule::Serial<vt::BlockLap<block_stat::kOutputMicroseconds>>,
    schedule::Bound<segment_attention::CacheSchedule, CacheOf>,
    schedule::Serial<vt::BlockLap<frame_stat::kKvCacheMicroseconds>>, BlockMlpEntries,
    schedule::Either<Kept, schedule::Bound<KeepSchedule, KeepOf<1>>, schedule::Sequence<>>>;

struct OutputCopy {
    static runtime::Status run(runtime::Session & session, const Frame<Reads<OutputRows>> & a) {
        if (a.host_output == nullptr) return {};
        return runtime::copy_memory(session, a.host_output, a.read<OutputRows>(),
                                    static_cast<size_t>(a.tokens) * kOutputWidth * sizeof(_Float16));
    }
};

using FrameGraph = schedule::Graph<
    FrameValues, FrameLayout,
    schedule::Sequence<schedule::Serial<vt::FrameRowTables>, schedule::Serial<FramePositionTable>,
                       schedule::Serial<RopePositionTable>,
                       schedule::With<Dinov2Embedding, vt::EmbeddingEntries<kPatchInputs>>,
                       schedule::Repeat<Dinov2Blocks, schedule::With<Dinov2Block, vt::Dinov2BlockEntries>>,
                       schedule::With<Dinov2PatchNorm, vt::PatchNormEntries>, schedule::Serial<RegisterTokens>,
                       schedule::Serial<Lap<frame_stat::kDinov2Microseconds>>,
                       schedule::Repeat<Pairs, schedule::With<PairOf, schedule::With<LayerOf<0>, FrameLayerEntries>,
                                                              schedule::With<LayerOf<1>, GlobalLayerEntries>>>,
                       schedule::Serial<OutputCopy>>>;

}

runtime::Status begin_stream(runtime::Session & session, const StreamArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (a.patch_rows < 1 || a.patch_columns < 1 || a.patch_rows > 126 || a.patch_columns > 126) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    state->begun = false;
    state->patch_rows = a.patch_rows;
    state->patch_columns = a.patch_columns;
    state->patches = a.patch_rows * a.patch_columns;
    state->tokens = kRegisterTokens + state->patches;
    state->frame_tiles = (state->tokens + 31) / 32;
    state->frames_seen = 0;
    state->output_ready = false;
    state->camera.frames = 0;
    if (!runtime::allocate(state->output, static_cast<size_t>(state->tokens) * kOutputWidth) ||
        !runtime::allocate(state->camera.previous_tokens, static_cast<size_t>(state->patches) * kCameraWidth)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    state->begun = true;
    return {};
}

runtime::Status run_frame(runtime::Session & session, const FrameArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (!state->begun || state->frames_seen >= (1 << 24)) return std::unexpected(runtime::Error::kBadParameter);
    const runtime::Result<LayerWeights> tail = layer_in_model(session, a.tail);
    if (!tail) return std::unexpected(tail.error());
    LayerWeights blocks[kBlocks];
    for (int block = 0; block < kBlocks; block++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.blocks + block * kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        blocks[block] = *layer;
    }
    const uint32_t cache_bytes = protocol::abot_recon::kv_cache_bytes(state->frame_tiles);
    uint8_t * cache_keys[kKvCacheLayers];
    uint8_t * cache_values[kKvCacheLayers];
    for (int layer = 0; layer < kKvCacheLayers; layer++) {
        const int slot = a.kv_caches[2 * layer];
        const auto offset = static_cast<uint32_t>(a.kv_caches[2 * layer + 1]);
        if (!session.model_mapped(slot) || offset > session.model_bytes(slot) ||
            session.model_bytes(slot) - offset < cache_bytes) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        cache_keys[layer] = session.model_base(slot) + offset;
        cache_values[layer] = cache_keys[layer] + cache_bytes / 2;
    }

    FrameValues values{};
    static_cast<vt::Geometry &>(values) =
        vt::frame_geometry(1, state->tokens, state->patch_rows, state->patch_columns, kDinov2Special);
    values.frames_seen = state->frames_seen;
    if (const runtime::Status fit = segment_attention::plan_status<GatedFrameSegments>(
            segment_attention::plan_of<GatedFrameSegments>(GatedFrameSegments::values(values)));
        !fit) {
        return fit;
    }
    if (const runtime::Status fit = segment_attention::plan_status<GlobalSegments>(
            segment_attention::plan_of<GlobalSegments>(GlobalSegments::values(values)));
        !fit) {
        return fit;
    }

    state->output_ready = false;
    fill_rope_entry(state->time_rope, 0, state->frames_seen);
    runtime::StageTimer timer(a.statistics);
    runtime::StageTimer block_timer(a.statistics);
    int32_t dinov2_statistics[block_stat::kCount] = {};
    runtime::StageTimer dinov2_timer(dinov2_statistics);
    values.blocks = blocks;
    values.tail = *tail;
    values.patches = a.patches;
    values.positions = a.positions;
    values.special_tokens = a.special_tokens;
    values.time_rope = state->time_rope;
    values.cache_keys = cache_keys;
    values.cache_values = cache_values;
    values.output = state->output.get();
    values.host_output = a.output;
    values.timer = &timer;
    values.block_timer = &block_timer;
    values.dinov2_timer = &dinov2_timer;
    values.statistics = a.statistics;
    values.dinov2_statistics = dinov2_statistics;
    const runtime::Status status = FrameGraph::run(use, values);
    if (!status) return status;

    state->output_ready = true;
    state->frames_seen++;
    call_timer.lap(frame_stat::kTotalMicroseconds);
    return {};
}

}
