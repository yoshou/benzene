#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/rope_blocks.h"
#include "dsp/models/romav2/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace tail_part = protocol::romav2::dinov3_tail_part;
namespace feature_stat = protocol::romav2::feature_stat;
using schedule::Reads;
using schedule::Updates;
using vector::Vector;
using vision_transformer::kHidden;
using vision_transformer::Tokens;

constexpr int kKeptBlocks[2] = {11, 17};
constexpr float kEpsilon = 1e-5f;

template <class A, class S, class U>
using Rowwise = schedule::Pipeline<A, schedule::Chain<schedule::Stage<S, schedule::OnWorkers<0>>>, U>;

constexpr vision_transformer::Geometry feature_geometry(int patch_rows, int patch_columns) {
    return vision_transformer::frame_geometry(1, rv::kSpecialTokens + patch_rows * patch_columns, patch_rows,
                                              patch_columns, rv::kSpecialTokens);
}

struct FeatureValues : vision_transformer::Geometry {
    const LayerWeights * blocks;
    LayerWeights tail;
    const _Float16 * patches;
    const float * rope_table;
    _Float16 * features;
    _Float16 * host_features;
    runtime::StageTimer * timer;
    int32_t * statistics;
};

struct FeatureLayout {
    static constexpr FeatureValues planned() {
        FeatureValues a{};
        static_cast<vision_transformer::Geometry &>(a) = feature_geometry(40, 40);
        return a;
    }
};

struct SlotFeatures {
    using Element = _Float16;
    static _Float16 * address(const FeatureValues & a) { return a.features; }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const FeatureValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct PatchEmbedding {
    static vision_transformer::EmbeddingValues of(const FeatureValues & a) {
        return {a, a.patches, nullptr, a.tail.part<float>(tail_part::kSpecialTokens),
                a.tail.part<uint8_t>(tail_part::kPatchEmbedding)};
    }
};

struct FeatureBlocks {
    static constexpr int count(const FeatureValues &) { return rv::kDinov3Blocks; }
};

struct FeatureBlockValues : RopeBlockValues {
    int column;
    const float * gamma;
    const float * beta;
};

constexpr int kept_column(int block) {
    for (int k = 0; k < 2; k++) {
        if (kKeptBlocks[k] == block) return k * kHidden;
    }
    return -1;
}

struct FeatureBlock {
    static FeatureBlockValues of(const FeatureValues & a, int block) {
        return {{{a, a.blocks[block], a.timer, a.statistics}, a.rope_table},
                kept_column(block),
                a.tail.part<float>(tail_part::kNormGamma),
                a.tail.part<float>(tail_part::kNormBeta)};
    }
};

struct Keeping {
    static bool usable(const FeatureBlockValues & a) { return a.column >= 0; }
};

struct KeepArguments {
    const float * tokens;
    const float * gamma;
    const float * beta;
    _Float16 * features;
    int column;
    int patches;
};

struct KeepLayout {
    static const float * tokens(const KeepArguments & a) { return a.tokens; }
    static const float * gamma(const KeepArguments & a) { return a.gamma; }
    static const float * beta(const KeepArguments & a) { return a.beta; }
    static _Float16 * features(const KeepArguments & a) { return a.features; }
    static int column(const KeepArguments & a) { return a.column; }
    static int patches(const KeepArguments & a) { return a.patches; }
};

template <class L, class A>
concept PatchFeaturesLayout = requires(const A & a) {
    { L::tokens(a) } -> std::convertible_to<const float *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::features(a) } -> std::convertible_to<_Float16 *>;
    { L::column(a) } -> std::convertible_to<int>;
};

template <class A, PatchFeaturesLayout<A> L>
struct KeepPatches {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int patch = unit.index;
        const auto * x = vector::vectors(L::tokens(a) + static_cast<size_t>(rv::kSpecialTokens + patch) * kHidden);
        vector::prefetch_to_l2(x + kHidden / 32, kHidden * 4, kHidden * 4, 1);
        Vector<float> normalized[kHidden / 32];
        tile::layer_norm_row<kHidden / 32>(x, normalized, vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)),
                                           kEpsilon);
        auto * out = vector::vectors(L::features(a) + static_cast<size_t>(patch) * rv::kFeatureWidth + L::column(a));
        for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(normalized[2 * k], normalized[2 * k + 1]);
    }
};

template <class L>
struct PatchUnits {
    template <class A>
    static int units(const A & a) {
        return L::patches(a);
    }
};

using KeepSchedule = Rowwise<KeepArguments, KeepPatches<KeepArguments, KeepLayout>, PatchUnits<KeepLayout>>;

struct KeepOf {
    static KeepArguments of(
        const schedule::Placed<FeatureBlockValues, Reads<Tokens<kHidden>>, Updates<SlotFeatures>> & a) {
        return {a.read<Tokens<kHidden>>(), a.gamma,  a.beta,
                a.write<SlotFeatures>(),   a.column, a.patch_rows * a.patch_columns};
    }
};

struct KeepLap {
    static runtime::Status run(const FeatureBlockValues & a) {
        a.timer->lap(feature_stat::kFeaturesMicroseconds);
        return {};
    }
};

struct HostFeatures {
    static runtime::Status run(runtime::Session & session,
                               const schedule::Placed<FeatureValues, Reads<SlotFeatures>> & a) {
        if (a.host_features == nullptr) return {};
        return runtime::copy_memory(
            session, a.host_features, a.read<SlotFeatures>(),
            static_cast<size_t>(a.patch_rows) * a.patch_columns * rv::kFeatureWidth * sizeof(_Float16));
    }
};

using FeatureEntries = schedule::Sequence<
    schedule::Serial<vision_transformer::FrameRowTables>, schedule::Serial<FramePositionTable>,
    schedule::Serial<Lap<feature_stat::kWorkspaceMicroseconds>>,
    schedule::With<PatchEmbedding, vision_transformer::EmbeddingEntries<rv::kPatchInputs>>,
    schedule::Serial<Lap<feature_stat::kEmbeddingMicroseconds>>,
    schedule::Repeat<FeatureBlocks,
                     schedule::With<FeatureBlock, vision_transformer::BlockEntries<TableRopeForm<kHidden, kEpsilon>>,
                                    schedule::Either<Keeping,
                                                     schedule::Sequence<schedule::Bound<KeepSchedule, KeepOf>,
                                                                        schedule::Serial<KeepLap>>,
                                                     schedule::Sequence<>>>>,
    schedule::Serial<HostFeatures>>;

using FeatureGraph = schedule::Graph<FeatureValues, FeatureLayout, FeatureEntries>;

runtime::Status prepare_slots(State * state, int patch_rows, int patch_columns) {
    if (state->features && state->patch_rows == patch_rows && state->patch_columns == patch_columns) return {};
    state->features.reset();
    state->coarse.reset();
    state->patch_rows = 0;
    state->patch_columns = 0;
    state->coarse_ready = false;
    for (bool & filled : state->filled) filled = false;
    const size_t patches = static_cast<size_t>(patch_rows) * patch_columns;
    const bool allocated = runtime::allocate(state->features, rv::kImageSlots * patches * rv::kFeatureWidth) &&
                           runtime::allocate(state->coarse, 16 * patches * rv::kCoarseChannels);
    if (!allocated) return std::unexpected(runtime::Error::kNoMemory);
    state->patch_rows = patch_rows;
    state->patch_columns = patch_columns;
    return {};
}

}

runtime::Status run_features(runtime::Session & session, const FeatureArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    runtime::StageTimer call_timer(a.statistics);
    if (a.slot < 0 || a.slot >= rv::kImageSlots || a.patch_rows < 1 || a.patch_columns < 1 ||
        a.patch_rows > rv::kMaximumPatchSide || a.patch_columns > rv::kMaximumPatchSide || a.patches == nullptr ||
        a.rope_table == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);

    LayerWeights blocks[rv::kDinov3Blocks];
    for (int block = 0; block < rv::kDinov3Blocks; block++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, a.references + block * rv::kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        blocks[block] = *layer;
    }
    const runtime::Result<LayerWeights> tail =
        layer_in_model(session, a.references + rv::kDinov3Blocks * rv::kBlockReferences);
    if (!tail) return std::unexpected(tail.error());

    runtime::StageTimer timer(a.statistics);
    if (const runtime::Status prepared = prepare_slots(state, a.patch_rows, a.patch_columns); !prepared) {
        return prepared;
    }
    state->filled[a.slot] = false;
    state->coarse_ready = false;
    const int patches = a.patch_rows * a.patch_columns;
    FeatureValues values{};
    static_cast<vision_transformer::Geometry &>(values) = feature_geometry(a.patch_rows, a.patch_columns);
    values.blocks = blocks;
    values.tail = *tail;
    values.patches = a.patches;
    values.rope_table = a.rope_table;
    values.features = state->features.get() + static_cast<size_t>(a.slot) * patches * rv::kFeatureWidth;
    values.host_features = a.features;
    values.timer = &timer;
    values.statistics = a.statistics;
    if (const runtime::Status status = FeatureGraph::run(use, values); !status) return status;
    state->filled[a.slot] = true;
    call_timer.lap(feature_stat::kTotalMicroseconds);
    return {};
}

}
