#include "dsp/models/vggt/vggt.h"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/camera_head.h"
#include "dsp/models/modules/dpt_head.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::vggt {
namespace {

namespace tail_part = protocol::vggt::tail_part;
namespace dpt_stat = protocol::dpt_head::stat;
namespace transformer_stat = protocol::vggt::transformer_stat;
using protocol::vggt::kKeptOutputs;
using protocol::vggt::kKeptOutputWidth;
using protocol::vggt::kPatchInputs;
using protocol::vggt::kPatchSize;
using protocol::vggt::kSpecialTokens;
using protocol::vision_transformer::BlockKind;
using schedule::Reads;
using schedule::Updates;
using vision_transformer::kHidden;
using vision_transformer::kMaximumFrames;

constexpr int kDinov2Blocks = 24;
constexpr int kAggregatorPairs = 24;
constexpr int kBlocks = kDinov2Blocks + 2 * kAggregatorPairs;
constexpr int kKeptPairs[kKeptOutputs] = {4, 11, 17, 23};
constexpr int kKeepItemRows = 16;
static_assert(kKeptOutputs == dpt_head::kKeptOutputs && kKeptOutputWidth == 2 * kHidden);

struct KeptTokens {
    bool valid;
    vision_transformer::Geometry geometry;
    runtime::GrowingArray<_Float16> rows[kKeptOutputs];
};

BlockKind block_kind(const int32_t * references) {
    return static_cast<BlockKind>(references[2]);
}

constexpr BlockKind expected_kind(int block) {
    if (block < kDinov2Blocks) return BlockKind::kDinov2;
    return (block - kDinov2Blocks) % 2 != 0 ? BlockKind::kGlobal : BlockKind::kFrame;
}

constexpr int kept_output(int pair) {
    for (int k = 0; k < kKeptOutputs; k++) {
        if (kKeptPairs[k] == pair) return k;
    }
    return -1;
}

struct AggregatorArguments : vision_transformer::Geometry {
    const LayerWeights * blocks;
    LayerWeights tail;
    const _Float16 * patches;
    const float * positions;
    const float * special_tokens;
    _Float16 * const * kept_rows;
    _Float16 * host_kept;
    runtime::StageTimer * timer;
    runtime::StageTimer * block_timer;
    int32_t * statistics;
};

template <class... Edges>
using Aggregator = schedule::Placed<AggregatorArguments, Edges...>;

struct AggregatorLayout {
    static constexpr AggregatorArguments planned() {
        AggregatorArguments a{};
        static_cast<vision_transformer::Geometry &>(a) =
            vision_transformer::frame_geometry(8, kSpecialTokens + 28 * 37, 28, 37, kSpecialTokens);
        return a;
    }
};

struct Restart {
    static runtime::Status run(const AggregatorArguments & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const AggregatorArguments & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct PatchEmbedding {
    static vision_transformer::EmbeddingValues of(const AggregatorArguments & a) {
        return {a, a.patches, a.positions, a.special_tokens, a.tail.part<uint8_t>(tail_part::kPatchEmbedding)};
    }
};

struct Dinov2Blocks {
    static constexpr int count(const AggregatorArguments &) { return kDinov2Blocks; }
};

struct Dinov2Block {
    static vision_transformer::BlockValues of(const AggregatorArguments & a, int block) {
        return {a, a.blocks[block], a.block_timer, a.statistics};
    }
};

struct Dinov2PatchNorm {
    static vision_transformer::PatchNormValues of(const AggregatorArguments & a) {
        return {a, a.tail.part<float>(tail_part::kDinov2NormGamma), a.tail.part<float>(tail_part::kDinov2NormBeta)};
    }
};

using SpecialTokenUses = Aggregator<Updates<vision_transformer::Tokens<kHidden>>>;

struct SpecialTokenLayout {
    static float * x(const SpecialTokenUses & a) { return a.write<vision_transformer::Tokens<kHidden>>(); }
    static int tokens_per_frame(const SpecialTokenUses & a) { return a.tokens_per_frame; }
    static const float * camera_tokens(const SpecialTokenUses & a) {
        return a.tail.part<float>(tail_part::kCameraTokens);
    }
    static const float * register_tokens(const SpecialTokenUses & a) {
        return a.tail.part<float>(tail_part::kRegisterTokens);
    }
};

template <class L, class A>
concept SpecialTokenRowsLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<float *>;
    { L::tokens_per_frame(a) } -> std::convertible_to<int>;
    { L::camera_tokens(a) } -> std::convertible_to<const float *>;
    { L::register_tokens(a) } -> std::convertible_to<const float *>;
};

template <class A, SpecialTokenRowsLayout<A> L>
struct SpecialTokens {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int frame = unit.index / kSpecialTokens;
        const int index = unit.index % kSpecialTokens;
        const int set = frame > 0;
        auto * x = vector::vectors(L::x(a) + static_cast<size_t>(frame * L::tokens_per_frame(a) + index) * kHidden);
        const auto * source =
            vector::vectors(index == 0 ? L::camera_tokens(a) + static_cast<size_t>(set) * kHidden
                                       : L::register_tokens(a) + (static_cast<size_t>(set) * 4 + index - 1) * kHidden);
        for (int k = 0; k < kHidden / 32; k++) x[k] = source[k];
    }
};

struct SpecialTokenUnits {
    static int units(const AggregatorArguments & a) { return a.frames * kSpecialTokens; }
};

using SpecialTokenSchedule = schedule::Pipeline<
    SpecialTokenUses,
    schedule::Chain<schedule::Stage<SpecialTokens<SpecialTokenUses, SpecialTokenLayout>, schedule::OnWorkers<0>>>,
    SpecialTokenUnits>;

struct AggregatorPairs {
    static constexpr int count(const AggregatorArguments &) { return kAggregatorPairs; }
};

struct PairBlockValues : vision_transformer::BlockValues {
    int kept;
    _Float16 * kept_rows;
};

template <int kHalf>
struct PairBlock {
    static PairBlockValues of(const AggregatorArguments & a, int pair) {
        const int kept = kept_output(pair);
        return {{a, a.blocks[kDinov2Blocks + 2 * pair + kHalf], a.block_timer, a.statistics},
                kept,
                a.kept_rows[kept >= 0 ? kept : 0]};
    }
};

struct Keeping {
    static bool usable(const PairBlockValues & a) { return a.kept >= 0; }
};

using KeepUses = schedule::Placed<PairBlockValues, Reads<vision_transformer::Tokens<kHidden>>>;

struct KeepLayout {
    static const float * x(const KeepUses & a) { return a.read<vision_transformer::Tokens<kHidden>>(); }
    static _Float16 * kept_rows(const KeepUses & a) { return a.kept_rows; }
    static int tokens(const KeepUses & a) { return a.tokens; }
};

template <class L, class A>
concept KeptRowsLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::kept_rows(a) } -> std::convertible_to<_Float16 *>;
    { L::tokens(a) } -> std::convertible_to<int>;
};

template <class A, KeptRowsLayout<A> L, int kHalf>
struct KeepRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const float * x = L::x(a);
        _Float16 * kept = L::kept_rows(a) + static_cast<size_t>(kHalf) * kHidden;
        const int first = unit.index * kKeepItemRows;
        for (int row = first; row < first + kKeepItemRows && row < L::tokens(a); row++) {
            const auto * in = vector::vectors(x + static_cast<size_t>(row) * kHidden);
            auto * out = vector::vectors(kept + static_cast<size_t>(row) * kKeptOutputWidth);
            for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(in[2 * k], in[2 * k + 1]);
        }
    }
};

struct KeepUnits {
    static int units(const PairBlockValues & a) { return (a.tokens + kKeepItemRows - 1) / kKeepItemRows; }
};

template <int kHalf>
using KeepSchedule =
    schedule::Pipeline<KeepUses,
                       schedule::Chain<schedule::Stage<KeepRows<KeepUses, KeepLayout, kHalf>, schedule::OnWorkers<0>>>,
                       KeepUnits>;

struct KeepLap {
    static runtime::Status run(const PairBlockValues & a) {
        a.timer->lap(transformer_stat::kKeptOutputsMicroseconds);
        return {};
    }
};

template <int kHalf>
using PairEntries =
    schedule::With<PairBlock<kHalf>,
                   vision_transformer::BlockEntries<
                       vision_transformer::BlockForm<kHalf == 0 ? BlockKind::kFrame : BlockKind::kGlobal>>,
                   schedule::Either<Keeping, schedule::Sequence<KeepSchedule<kHalf>, schedule::Serial<KeepLap>>,
                                    schedule::Sequence<>>>;

struct KeptCopy {
    static runtime::Status run(runtime::Session & session, const AggregatorArguments & a) {
        if (a.host_kept == nullptr) return {};
        runtime::StageTimer copy_timer(a.statistics);
        const size_t values = static_cast<size_t>(a.tokens) * kKeptOutputWidth;
        for (int k = 0; k < kKeptOutputs; k++) {
            const runtime::Status status =
                runtime::copy_memory(session, a.host_kept + k * values, a.kept_rows[k], values * sizeof(_Float16));
            if (!status) return status;
        }
        copy_timer.lap(transformer_stat::kKeptOutputsMicroseconds);
        return {};
    }
};

using AggregatorGraph = schedule::Graph<
    AggregatorArguments, AggregatorLayout,
    schedule::Sequence<
        schedule::Serial<vision_transformer::FrameRowTables>, schedule::Serial<vision_transformer::GlobalRowTable>,
        schedule::Serial<vision_transformer::RopePositionTables>,
        schedule::Serial<Lap<transformer_stat::kWorkspaceMicroseconds>>,
        schedule::With<PatchEmbedding, vision_transformer::EmbeddingEntries<kPatchInputs>>,
        schedule::Serial<Lap<transformer_stat::kEmbeddingMicroseconds>>,
        schedule::Repeat<Dinov2Blocks, schedule::With<Dinov2Block, vision_transformer::Dinov2BlockEntries>>,
        schedule::Serial<Restart>, schedule::With<Dinov2PatchNorm, vision_transformer::PatchNormEntries>,
        SpecialTokenSchedule, schedule::Serial<Lap<transformer_stat::kDinov2OutputMicroseconds>>,
        schedule::Repeat<AggregatorPairs, PairEntries<0>, PairEntries<1>>, schedule::Serial<KeptCopy>>>;

KeptTokens * valid_kept(runtime::Session & session) {
    KeptTokens * kept = session.state<KeptTokens>();
    return kept != nullptr && kept->valid ? kept : nullptr;
}

}

runtime::Status run_transformer(runtime::Session & session, const TransformerArguments & arguments) {
    runtime::StageTimer call_timer(arguments.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    KeptTokens * kept = session.state<KeptTokens>();
    if (kept == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const vision_transformer::Geometry geometry = vision_transformer::frame_geometry(
        arguments.frames, arguments.tokens_per_frame, arguments.patch_rows, arguments.patch_columns, kSpecialTokens);
    if (arguments.blocks != kBlocks || !vision_transformer::geometry_fits(geometry) ||
        !session.model_mapped(arguments.tail[0])) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights blocks[kBlocks];
    for (int block = 0; block < kBlocks; block++) {
        const int32_t * references = arguments.references + block * protocol::vggt::kBlockReferences;
        if (!session.model_mapped(references[0]) || block_kind(references) != expected_kind(block)) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        blocks[block] = LayerWeights{session.model_base(references[0]) + references[1], references + 3};
    }
    const LayerWeights tail{session.model_base(arguments.tail[0]) + arguments.tail[1], arguments.tail + 2};

    runtime::StageTimer timer(arguments.statistics);
    kept->valid = false;
    _Float16 * kept_rows[kKeptOutputs];
    for (int k = 0; k < kKeptOutputs; k++) {
        kept_rows[k] = kept->rows[k].reserve(static_cast<size_t>(geometry.tokens) * kKeptOutputWidth);
        if (kept_rows[k] == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    }
    kept->geometry = geometry;
    runtime::StageTimer block_timer(arguments.statistics);
    AggregatorArguments a{};
    static_cast<vision_transformer::Geometry &>(a) = geometry;
    a.blocks = blocks;
    a.tail = tail;
    a.patches = arguments.patches;
    a.positions = arguments.positions;
    a.special_tokens = arguments.special_tokens;
    a.kept_rows = kept_rows;
    a.host_kept = arguments.kept_outputs;
    a.timer = &timer;
    a.block_timer = &block_timer;
    a.statistics = arguments.statistics;
    const runtime::Status status = AggregatorGraph::run(use, a);
    if (!status) return status;
    kept->valid = true;
    call_timer.lap(transformer_stat::kTotalMicroseconds);
    return {};
}

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const KeptOutputs kept = kept_outputs(session);
    if (kept.outputs[0] == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    if (kept.frames < 1 || kept.frames > kMaximumFrames ||
        arguments.pose_values !=
            protocol::camera_head::kIterations * kept.frames * protocol::camera_head::kPoseValues) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    static_assert(protocol::camera_head::kHidden == kKeptOutputWidth);
    return models::camera_head::run(use,
                                    {.references = arguments.references,
                                     .half_tokens = kept.outputs[kKeptOutputs - 1],
                                     .half_token_stride = static_cast<size_t>(kept.tokens_per_frame) * kKeptOutputWidth,
                                     .groups = 1,
                                     .group_tokens = kept.frames,
                                     .pose = arguments.pose,
                                     .statistics = arguments.statistics});
}

runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    runtime::StageTimer call_timer(arguments.statistics);
    const KeptOutputs kept = kept_outputs(session);
    if (kept.outputs[0] == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    if ((arguments.channels != 2 && arguments.channels != 4) ||
        arguments.out_values !=
            kept.frames * kept.patch_rows * kPatchSize * kept.patch_columns * kPatchSize * arguments.channels ||
        arguments.position_values != dpt_head::position_table_values(kept.patch_rows, kept.patch_columns, kPatchSize)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    static_assert(kKeptOutputWidth == dpt_head::kPredictionTokenWidth);
    dpt_head::PredictionArguments a{};
    a.references = arguments.references;
    for (int k = 0; k < kKeptOutputs; k++) a.kept[k] = kept.outputs[k];
    a.frames = kept.frames;
    a.frame_tokens = kept.tokens_per_frame;
    a.first_token = kSpecialTokens;
    a.patch_rows = kept.patch_rows;
    a.patch_columns = kept.patch_columns;
    a.patch_size = kPatchSize;
    a.position_tables = arguments.position_tables;
    a.channels = arguments.channels;
    a.out = arguments.out;
    a.statistics = arguments.statistics;
    const runtime::Status status = dpt_head::run_prediction(use, a);
    if (!status) return status;
    call_timer.lap(dpt_stat::kTotalMicroseconds);
    return {};
}

KeptOutputs kept_outputs(runtime::Session & session) {
    const KeptTokens * kept = valid_kept(session);
    if (kept == nullptr) return KeptOutputs{};
    const vision_transformer::Geometry & g = kept->geometry;
    KeptOutputs outputs{};
    for (int k = 0; k < kKeptOutputs; k++) outputs.outputs[k] = kept->rows[k].get();
    outputs.frames = g.frames;
    outputs.tokens_per_frame = g.tokens_per_frame;
    outputs.patch_rows = g.patch_rows;
    outputs.patch_columns = g.patch_columns;
    return outputs;
}

}
