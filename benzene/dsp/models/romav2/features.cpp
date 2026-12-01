#include <cstddef>
#include <cstdint>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/models/shared/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace tail_part = protocol::romav2::dinov3_tail_part;
namespace feature_stat = protocol::romav2::feature_stat;
namespace block_stat = protocol::block_stat;
using hvx::Vector;
using vision_transformer::kHidden;

constexpr int kFeatureBlocks[2] = {11, 17};  // their outputs, normalized: columns 0 .. 1023 and 1024 .. 2047
constexpr float kEpsilon = 1e-5f;            // DINOv3's LayerNorms

struct KeepJob {
    const float * x;
    const float * gamma;
    const float * beta;
    _Float16 * features;  // the slot's
    int column;
};

// The final norm of patch token `patch` (token kSpecialTokens + patch of x) into its features' columns.
void keep_patch(void * context, int patch, int) {
    const auto * job = static_cast<const KeepJob *>(context);
    const auto * x = hvx::vectors(job->x + static_cast<size_t>(rv::kSpecialTokens + patch) * kHidden);
    hvx::prefetch_to_l2(x + kHidden / 32, kHidden * 4, kHidden * 4, 1);
    Vector<float> normalized[kHidden / 32];
    kernels::layer_norm::normalize_row<kHidden / 32>(x, normalized, hvx::vectors(job->gamma), hvx::vectors(job->beta),
                                                     kEpsilon);
    auto * out = hvx::vectors(job->features + static_cast<size_t>(patch) * rv::kFeatureWidth + job->column);
    for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(normalized[2 * k], normalized[2 * k + 1]);
}

}  // namespace

runtime::Status prepare_slots(State * state, int patch_rows, int patch_columns) {
    if (state->features && state->patch_rows == patch_rows && state->patch_columns == patch_columns) return {};
    state->features.reset();
    state->patch_rows = 0;
    state->patch_columns = 0;
    state->coarse_ready = false;
    for (bool & filled : state->filled) filled = false;
    const size_t patches = static_cast<size_t>(patch_rows) * patch_columns;
    state->features = runtime::allocate_array<_Float16>(rv::kImageSlots * patches * rv::kFeatureWidth);
    if (!state->features) return std::unexpected(runtime::Error::kNoMemory);
    state->patch_rows = patch_rows;
    state->patch_columns = patch_columns;
    return {};
}

runtime::Status set_positions(State * state, const vision_transformer::Workspace & w) {
    const int rows = w.frame_layout_rows;
    if (state->position_capacity < rows) {
        state->positions = runtime::allocate_array<int16_t>(static_cast<size_t>(rows) * 2);
        if (!state->positions) {
            state->position_capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        state->position_capacity = rows;
    }
    int16_t * positions = state->positions.get();
    for (int row = 0; row < rows; row++) {
        const int token = w.frame_rows[row];
        const int patch = token < 0 ? -1 : token % w.tokens_per_frame - w.special_tokens;
        positions[2 * row] = static_cast<int16_t>(patch < 0 ? 0 : 1 + patch / w.patch_columns);
        positions[2 * row + 1] = static_cast<int16_t>(patch < 0 ? 0 : 1 + w.patch_rows + patch % w.patch_columns);
    }
    return {};
}

runtime::Status run_features(runtime::Session & session, const FeatureArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    if (a.slot < 0 || a.slot >= rv::kImageSlots || a.patch_rows < 1 || a.patch_columns < 1 ||
        a.patch_rows > rv::kMaximumPatchSide || a.patch_columns > rv::kMaximumPatchSide || a.patches == nullptr ||
        a.rope_table == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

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

    runtime::StageTimer workspace_timer(a.statistics);
    const int patches = a.patch_rows * a.patch_columns;
    const int tokens = rv::kSpecialTokens + patches;
    vision_transformer::Workspace & w = state->dinov3;
    runtime::Status status = vision_transformer::allocate_workspace(&w, tokens, (tokens + 31) / 32 * 32);
    if (!status) return status;
    status = vision_transformer::set_geometry(&w, 1, tokens, a.patch_rows, a.patch_columns, rv::kSpecialTokens);
    if (!status) return status;
    status = prepare_slots(state, a.patch_rows, a.patch_columns);
    if (!status) return status;
    state->filled[a.slot] = false;
    state->coarse_ready = false;
    status = set_positions(state, w);
    if (!status) return status;
    workspace_timer.lap(feature_stat::kWorkspaceMicroseconds);

    {
        runtime::StageTimer embedding_timer(a.statistics);
        status = vision_transformer::embed(session, &w, tail->part<uint8_t>(tail_part::kPatchEmbedding), a.patches,
                                           rv::kPatchInputs, nullptr, tail->part<float>(tail_part::kSpecialTokens));
        if (!status) return status;
        embedding_timer.lap(feature_stat::kEmbeddingMicroseconds);
    }

    const vision_transformer::Rope rope{2, state->positions.get(), a.rope_table, 1 + a.patch_rows + a.patch_columns};
    _Float16 * features = state->features.get() + static_cast<size_t>(a.slot) * patches * rv::kFeatureWidth;
    for (int block = 0; block < rv::kDinov3Blocks; block++) {
        runtime::StageTimer timer(a.statistics);
        status = vision_transformer::qkv(session, blocks[block], &w, w.frame_rows.get(), w.frame_layout_rows, nullptr,
                                         rope, kEpsilon);
        if (!status) return status;
        timer.lap(block_stat::kQkvMicroseconds);
        status = vision_transformer::attend(session, &w, w.frame_layout_rows, w.padded_frame_tokens / 32,
                                            w.tokens_per_frame);
        if (!status) return status;
        timer.lap(block_stat::kAttentionMicroseconds);
        status = vision_transformer::project(session, blocks[block], &w, w.token_frame_rows.get());
        if (!status) return status;
        timer.lap(block_stat::kOutputMicroseconds);
        status = vision_transformer::run_mlp(session, &w, vision_transformer::mlp_weights(blocks[block]), kEpsilon,
                                             a.statistics);
        if (!status) return status;

        for (int k = 0; k < 2; k++) {
            if (kFeatureBlocks[k] != block) continue;
            runtime::StageTimer keep_timer(a.statistics);
            KeepJob job{w.x.get(), tail->part<float>(tail_part::kNormGamma), tail->part<float>(tail_part::kNormBeta),
                        features, k * kHidden};
            status = runtime::parallel_for(session, runtime::kHvxThreads, patches, keep_patch, &job);
            if (!status) return status;
            keep_timer.lap(feature_stat::kFeaturesMicroseconds);
        }
    }
    state->filled[a.slot] = true;

    if (a.features != nullptr) {
        status = runtime::copy_memory(session, a.features, features,
                                      static_cast<size_t>(patches) * rv::kFeatureWidth * sizeof(_Float16));
        if (!status) return status;
    }
    call_timer.lap(feature_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::romav2
