#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/vision_transformer/dinov2.h"
#include "dsp/models/modules/vision_transformer/half_rows.h"
#include "dsp/models/vggt/vggt.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::vggt {
namespace {

namespace tail_part = protocol::vggt::tail_part;
using protocol::vggt::kKeptOutputs;
using protocol::vggt::kKeptOutputWidth;
using protocol::vggt::kPatchInputs;
using protocol::vggt::kSpecialTokens;
using protocol::vision_transformer::BlockKind;
using schedule::Reads;
using schedule::Updates;
using vision_transformer::kHidden;

constexpr int kDinov2Blocks = 24;
constexpr int kAggregatorPairs = 24;
constexpr int kBlocks = kDinov2Blocks + 2 * kAggregatorPairs;
constexpr int kKeptPairs[kKeptOutputs] = {4, 11, 17, 23};
constexpr int kKeepItemRows = 16;
static_assert(kKeptOutputWidth == 2 * kHidden);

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

struct Dinov2Of {
    static vision_transformer::Dinov2Values of(const AggregatorArguments & a) {
        return {a,
                a.blocks,
                a.patches,
                a.positions,
                a.special_tokens,
                a.tail.part<uint8_t>(tail_part::kPatchEmbedding),
                a.tail.part<float>(tail_part::kDinov2NormGamma),
                a.tail.part<float>(tail_part::kDinov2NormBeta)};
    }
};

using SpecialTokenUses = Aggregator<Updates<vision_transformer::Tokens<kHidden>>>;

struct SpecialTokens {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const AggregatorArguments & a) { return a.frames * kSpecialTokens; }

    static void run(const SpecialTokenUses & a, schedule::Unit unit) {
        const int frame = unit.index / kSpecialTokens;
        const int index = unit.index % kSpecialTokens;
        const int set = frame > 0;
        auto * x = vector::vectors(a.write<vision_transformer::Tokens<kHidden>>() +
                                   static_cast<size_t>(frame * a.tokens_per_frame + index) * kHidden);
        const float * camera = a.tail.part<float>(tail_part::kCameraTokens);
        const float * registers = a.tail.part<float>(tail_part::kRegisterTokens);
        const auto * source =
            vector::vectors(index == 0 ? camera + static_cast<size_t>(set) * kHidden
                                       : registers + (static_cast<size_t>(set) * 4 + index - 1) * kHidden);
        for (int k = 0; k < kHidden / 32; k++) x[k] = source[k];
    }
};

using SpecialTokenSchedule = schedule::WorkerPipeline<SpecialTokenUses, SpecialTokens>;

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
        return {{a, a.blocks[kDinov2Blocks + 2 * pair + kHalf]}, kept, a.kept_rows[kept >= 0 ? kept : 0]};
    }
};

struct Keeping {
    static bool usable(const PairBlockValues & a) { return a.kept >= 0; }
};

template <int kHalf>
struct KeepOf {
    static vision_transformer::HalfRowsValues of(const PairBlockValues & a) {
        return {a.tokens, kKeptOutputWidth, a.kept_rows + static_cast<size_t>(kHalf) * kHidden};
    }
};

template <int kHalf>
using PairEntries =
    schedule::With<PairBlock<kHalf>,
                   vision_transformer::BlockEntries<
                       vision_transformer::BlockForm<kHalf == 0 ? BlockKind::kFrame : BlockKind::kGlobal>>,
                   schedule::Either<Keeping,
                                    schedule::Bound<vision_transformer::HalfRowsSchedule<kHidden, kKeepItemRows>,
                                                    KeepOf<kHalf>, vision_transformer::Tokens<kHidden>>,
                                    schedule::Sequence<>>>;

struct KeptCopy {
    static runtime::Status run(runtime::Session & session, const AggregatorArguments & a) {
        if (a.host_kept == nullptr) return {};
        const size_t values = static_cast<size_t>(a.tokens) * kKeptOutputWidth;
        for (int k = 0; k < kKeptOutputs; k++) {
            const runtime::Status status =
                runtime::copy_memory(session, a.host_kept + k * values, a.kept_rows[k], values * sizeof(_Float16));
            if (!status) return status;
        }
        return {};
    }
};

using AggregatorGraph = schedule::Graph<
    AggregatorArguments, AggregatorLayout,
    schedule::Sequence<
        schedule::Serial<vision_transformer::FrameRowTables>, schedule::Serial<vision_transformer::GlobalRowTable>,
        schedule::Serial<vision_transformer::RopePositionTables>,
        schedule::With<Dinov2Of,
                       vision_transformer::Dinov2Entries<kPatchInputs, vision_transformer::FrameRows, kDinov2Blocks>>,
        schedule::Bound<SpecialTokenSchedule, schedule::Value<AggregatorArguments>,
                        vision_transformer::Tokens<kHidden>>,
        schedule::Repeat<AggregatorPairs, PairEntries<0>, PairEntries<1>>, schedule::Serial<KeptCopy>>>;

KeptTokens * valid_kept(runtime::Session & session) {
    KeptTokens * kept = session.state<KeptTokens>();
    return kept != nullptr && kept->valid ? kept : nullptr;
}

}

runtime::Status run_transformer(runtime::Session & session, const TransformerArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    KeptTokens * kept = session.state<KeptTokens>();
    if (kept == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const vision_transformer::Geometry geometry = vision_transformer::frame_geometry(
        arguments.frames, arguments.tokens_per_frame, arguments.patch_rows, arguments.patch_columns, kSpecialTokens);
    if (arguments.blocks != kBlocks || !vision_transformer::geometry_fits(geometry) || arguments.references == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> tail = layer_in_model(session, arguments.tail);
    if (!tail) return std::unexpected(tail.error());
    LayerWeights blocks[kBlocks];
    for (int block = 0; block < kBlocks; block++) {
        const int32_t * references = arguments.references + block * protocol::vggt::kBlockReferences;
        const runtime::Result<uint8_t *> blob = mapped_region_in_model(session, references, 1);
        if (!blob || block_kind(references) != expected_kind(block)) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        blocks[block] = LayerWeights{*blob, references + 3};
    }

    kept->valid = false;
    _Float16 * kept_rows[kKeptOutputs];
    for (int k = 0; k < kKeptOutputs; k++) {
        kept_rows[k] = kept->rows[k].reserve(static_cast<size_t>(geometry.tokens) * kKeptOutputWidth);
        if (kept_rows[k] == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    }
    kept->geometry = geometry;
    AggregatorArguments a{};
    static_cast<vision_transformer::Geometry &>(a) = geometry;
    a.blocks = blocks;
    a.tail = *tail;
    a.patches = arguments.patches;
    a.positions = arguments.positions;
    a.special_tokens = arguments.special_tokens;
    a.kept_rows = kept_rows;
    a.host_kept = arguments.kept_outputs;
    const runtime::Status status = AggregatorGraph::run(use, a);
    if (!status) return status;
    kept->valid = true;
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
