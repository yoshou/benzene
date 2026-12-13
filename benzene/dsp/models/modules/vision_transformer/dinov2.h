#pragma once

#include <concepts>

#include "dsp/models/modules/vision_transformer/block.h"
#include "dsp/models/modules/vision_transformer/embedding.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

struct PatchNormValues : Geometry {
    const float * gamma;
    const float * beta;
};

struct PatchNormArguments {
    float * x;
    const float * gamma;
    const float * beta;
    int tokens_per_frame;
    int special_tokens;
    int tokens;
};

struct PatchNormLayout {
    static float * x(const PatchNormArguments & a) { return a.x; }
    static const float * gamma(const PatchNormArguments & a) { return a.gamma; }
    static const float * beta(const PatchNormArguments & a) { return a.beta; }
    static int tokens_per_frame(const PatchNormArguments & a) { return a.tokens_per_frame; }
    static int special_tokens(const PatchNormArguments & a) { return a.special_tokens; }
};

template <class L, class A>
concept PatchTokenNormLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<float *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::tokens_per_frame(a) } -> std::convertible_to<int>;
    { L::special_tokens(a) } -> std::convertible_to<int>;
};

template <class A, PatchTokenNormLayout<A> L>
struct PatchNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int token = unit.index;
        if (token % L::tokens_per_frame(a) < L::special_tokens(a)) return;
        auto * x = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
        tile::layer_norm_row<kHidden / 32>(x, x, vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)), 1e-6f);
    }
};

struct PatchNormUnits {
    static int units(const PatchNormArguments & a) { return a.tokens; }
};

using PatchNormSchedule =
    schedule::WorkerPipeline<PatchNormArguments, PatchNorm<PatchNormArguments, PatchNormLayout>, PatchNormUnits>;

struct PatchNormOf {
    static PatchNormArguments of(const schedule::Placed<PatchNormValues, schedule::Updates<Tokens<kHidden>>> & a) {
        return {a.write<Tokens<kHidden>>(), a.gamma, a.beta, a.tokens_per_frame, a.special_tokens, a.tokens};
    }
};

using PatchNormEntries = schedule::Bound<PatchNormSchedule, PatchNormOf>;

struct Dinov2Values : Geometry {
    const LayerWeights * blocks;
    const _Float16 * patches;
    const float * positions;
    const float * special_token_values;
    const uint8_t * patch_embedding;
    const float * norm_gamma;
    const float * norm_beta;
};

struct Dinov2EmbeddingOf {
    static EmbeddingValues of(const Dinov2Values & a) {
        return {a, a.patches, a.positions, a.special_token_values, a.patch_embedding};
    }
};

template <int kBlocks = 24>
struct Dinov2BlockCount {
    static constexpr int count(const Geometry &) { return kBlocks; }
};

struct Dinov2BlockOf {
    static BlockValues of(const Dinov2Values & a, int block) { return {a, a.blocks[block]}; }
};

struct Dinov2PatchNormOf {
    static PatchNormValues of(const Dinov2Values & a) { return {a, a.norm_gamma, a.norm_beta}; }
};

template <int kInputs, class Rows = FrameRows, int kBlocks = 24>
using Dinov2Entries = schedule::Sequence<
    schedule::With<Dinov2EmbeddingOf, EmbeddingEntries<kInputs>>,
    schedule::Repeat<Dinov2BlockCount<kBlocks>, schedule::With<Dinov2BlockOf, BlockEntries<Dinov2BlockForm<Rows>>>>,
    schedule::With<Dinov2PatchNormOf, PatchNormEntries>>;

}
