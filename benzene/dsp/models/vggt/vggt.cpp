#include "dsp/models/vggt/vggt.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/models/shared/camera_head.h"
#include "dsp/models/shared/dpt_head.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/models/shared/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::vggt {
namespace {

namespace tail_part = protocol::vggt::tail_part;
namespace dpt_stat = protocol::dpt_head::stat;
namespace transformer_stat = protocol::vggt::transformer_stat;
using hvx::Vector;
using protocol::vggt::kPatchSize;
using protocol::vggt::kSpecialTokens;
using protocol::vision_transformer::BlockKind;
using vision_transformer::kHidden;
using vision_transformer::kMaximumFrames;

constexpr int kKeptPairs[protocol::vggt::kKeptOutputs] = {4, 11, 17, 23};
constexpr int kKeepItemRows = 16;
static_assert(protocol::vggt::kKeptOutputs == dpt_head::kKeptOutputs);

// One call at a time: the calls share the session's state (the heads read the transformer's kept outputs).
struct CallGuard {
    std::atomic<int> in_use;
};

struct Workspace {
    vision_transformer::Workspace blocks;
    runtime::HeapArray<_Float16> kept[protocol::vggt::kKeptOutputs];
    int kept_capacity;
};

struct TransformerGeometry {
    int frames;
    int tokens_per_frame;
    int patch_rows;
    int patch_columns;
};

runtime::Status allocate_transformer_workspace(Workspace * w, int tokens, int rows) {
    const runtime::Status blocks = vision_transformer::allocate_workspace(&w->blocks, tokens, rows);
    if (!blocks || w->kept_capacity >= tokens) return blocks;

    for (runtime::HeapArray<_Float16> & kept : w->kept) kept.reset();  // (freed before the larger ones are allocated)
    bool allocated = true;
    for (runtime::HeapArray<_Float16> & kept : w->kept) {
        kept = runtime::allocate_array<_Float16>(static_cast<size_t>(tokens) * 2 * kHidden);
        allocated = allocated && kept;
    }
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }

    w->kept_capacity = tokens;
    return {};
}

BlockKind block_kind(const int32_t * references, int block) {
    return static_cast<BlockKind>(references[block * protocol::vggt::kBlockReferences + 2]);
}

struct SpecialTokenJob {
    const vision_transformer::Workspace * workspace;
    const float * camera_tokens;
    const float * register_tokens;
};

void replace_special_token(void * context, int token, int) {
    const auto * job = static_cast<const SpecialTokenJob *>(context);
    const vision_transformer::Workspace * w = job->workspace;
    const int frame = token / w->tokens_per_frame;
    const int index = token % w->tokens_per_frame;
    if (index >= kSpecialTokens) return;

    const int set = frame > 0;
    auto * x = hvx::vectors(w->x.get() + static_cast<size_t>(token) * kHidden);
    const auto * source =
        hvx::vectors(index == 0 ? job->camera_tokens + static_cast<size_t>(set) * kHidden
                                : job->register_tokens + (static_cast<size_t>(set) * 4 + index - 1) * kHidden);
    for (int k = 0; k < kHidden / 32; k++) x[k] = source[k];
}

struct KeepJob {
    Workspace * workspace;
    int k;
    int half;
};

void keep_rows(void * context, int item, int) {
    const auto * job = static_cast<const KeepJob *>(context);
    const vision_transformer::Workspace * w = &job->workspace->blocks;
    const int first = item * kKeepItemRows;

    for (int row = first; row < first + kKeepItemRows && row < w->tokens; row++) {
        const auto * x = hvx::vectors(w->x.get() + static_cast<size_t>(row) * kHidden);
        auto * out = hvx::vectors(job->workspace->kept[job->k].get() + static_cast<size_t>(row) * 2 * kHidden +
                                  static_cast<size_t>(job->half) * kHidden);
        for (int k = 0; k < kHidden / 64; k++) out[k] = to_float16(x[2 * k], x[2 * k + 1]);
    }
}

const _Float16 * kept_output(runtime::Session & session, int k, TransformerGeometry * geometry) {
    const Workspace * workspace = session.state<Workspace>();
    if (workspace == nullptr || k < 0 || k >= protocol::vggt::kKeptOutputs || !workspace->kept[k] ||
        workspace->blocks.frames == 0) {
        return nullptr;
    }
    geometry->frames = workspace->blocks.frames;
    geometry->tokens_per_frame = workspace->blocks.tokens_per_frame;
    geometry->patch_rows = workspace->blocks.patch_rows;
    geometry->patch_columns = workspace->blocks.patch_columns;
    return workspace->kept[k].get();
}

}  // namespace

runtime::Status run_transformer(runtime::Session & session, const TransformerArguments & arguments) {
    runtime::StageTimer call_timer(arguments.statistics);
    for (int block = 0; block < arguments.blocks; block++) {
        const int slot = arguments.references[block * protocol::vggt::kBlockReferences];
        if (!session.model_mapped(slot)) return std::unexpected(runtime::Error::kBadParameter);
    }
    if (!session.model_mapped(arguments.tail[0])) return std::unexpected(runtime::Error::kBadParameter);

    const int tokens = arguments.frames * arguments.tokens_per_frame;
    const int frame_layout_rows = arguments.frames * ((arguments.tokens_per_frame + 31) / 32 * 32);
    const int global_layout_rows = (tokens + 31) / 32 * 32;
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    runtime::StageTimer workspace_timer(arguments.statistics);
    Workspace * kept = session.state<Workspace>();
    if (kept == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    Workspace & workspace = *kept;
    runtime::Status status = allocate_transformer_workspace(
        &workspace, tokens, frame_layout_rows > global_layout_rows ? frame_layout_rows : global_layout_rows);
    if (!status) return status;
    status = vision_transformer::set_geometry(&workspace.blocks, arguments.frames, arguments.tokens_per_frame,
                                              arguments.patch_rows, arguments.patch_columns, kSpecialTokens);
    if (!status) return status;
    vision_transformer::Workspace * w = &workspace.blocks;
    workspace_timer.lap(transformer_stat::kWorkspaceMicroseconds);

    const LayerWeights tail_weights{session.model_base(arguments.tail[0]) + arguments.tail[1], arguments.tail + 2};
    {
        runtime::StageTimer embedding_timer(arguments.statistics);
        status = vision_transformer::embed(session, w, tail_weights.part<uint8_t>(tail_part::kPatchEmbedding),
                                           arguments.patches, protocol::vggt::kPatchInputs, arguments.positions,
                                           arguments.special_tokens);
        embedding_timer.lap(transformer_stat::kEmbeddingMicroseconds);
        if (!status) return status;
    }

    int aggregator_blocks = 0;
    for (int block = 0; block < arguments.blocks; block++) {
        const int32_t * block_references = arguments.references + block * protocol::vggt::kBlockReferences;
        const BlockKind kind = block_kind(arguments.references, block);
        if (kind != BlockKind::kDinov2 && block > 0 &&
            block_kind(arguments.references, block - 1) == BlockKind::kDinov2) {
            runtime::StageTimer output_timer(arguments.statistics);
            status = vision_transformer::normalize_patch_tokens(session, w,
                                                                tail_weights.part<float>(tail_part::kDinov2NormGamma),
                                                                tail_weights.part<float>(tail_part::kDinov2NormBeta));
            if (!status) return status;
            SpecialTokenJob special_job{w, tail_weights.part<float>(tail_part::kCameraTokens),
                                        tail_weights.part<float>(tail_part::kRegisterTokens)};
            status = runtime::parallel_for(session, runtime::kHvxThreads, tokens, replace_special_token, &special_job);
            if (!status) return status;
            output_timer.lap(transformer_stat::kDinov2OutputMicroseconds);
        }

        const LayerWeights layer{session.model_base(block_references[0]) + block_references[1], block_references + 3};
        status = vision_transformer::run_block(session, layer, kind, w, arguments.statistics);
        if (!status) return status;
        if (kind != BlockKind::kDinov2) {
            const int pair = aggregator_blocks / 2;
            for (int k = 0; k < protocol::vggt::kKeptOutputs; k++) {
                if (kKeptPairs[k] == pair) {
                    runtime::StageTimer keep_timer(arguments.statistics);
                    KeepJob keep_job{&workspace, k, kind == BlockKind::kGlobal};
                    status = runtime::parallel_for(session, runtime::kHvxThreads,
                                                   (tokens + kKeepItemRows - 1) / kKeepItemRows, keep_rows, &keep_job);
                    if (!status) return status;
                    keep_timer.lap(transformer_stat::kKeptOutputsMicroseconds);
                }
            }
            aggregator_blocks++;
        }
    }

    if (arguments.kept_outputs != nullptr) {
        runtime::StageTimer copy_timer(arguments.statistics);
        for (int k = 0; k < protocol::vggt::kKeptOutputs; k++) {
            status =
                runtime::copy_memory(session, arguments.kept_outputs + static_cast<size_t>(k) * tokens * 2 * kHidden,
                                     workspace.kept[k].get(), static_cast<size_t>(tokens) * 2 * kHidden * 2);
            if (!status) return status;
        }
        copy_timer.lap(transformer_stat::kKeptOutputsMicroseconds);
    }
    call_timer.lap(transformer_stat::kTotalMicroseconds);
    return {};
}

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & arguments) {
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    TransformerGeometry geometry;
    const _Float16 * kept = kept_output(session, 3, &geometry);
    if (kept == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    if (geometry.frames < 1 || geometry.frames > kMaximumFrames ||
        arguments.pose_values !=
            protocol::camera_head::kIterations * geometry.frames * protocol::camera_head::kPoseValues) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const runtime::HeapArray<float> tokens =
        runtime::allocate_array<float>(static_cast<size_t>(geometry.frames) * protocol::camera_head::kHidden);
    if (!tokens) return std::unexpected(runtime::Error::kNoMemory);
    for (int frame = 0; frame < geometry.frames; frame++) {
        for (int i = 0; i < protocol::camera_head::kHidden; i++) {
            tokens[static_cast<size_t>(frame) * protocol::camera_head::kHidden + i] = static_cast<float>(
                kept[static_cast<size_t>(frame) * geometry.tokens_per_frame * protocol::camera_head::kHidden + i]);
        }
    }
    return models::camera_head::run(session, {.references = arguments.references,
                                              .tokens = tokens.get(),
                                              .groups = 1,
                                              .group_tokens = geometry.frames,
                                              .pose = arguments.pose,
                                              .statistics = arguments.statistics});
}

runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & arguments) {
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    runtime::StageTimer call_timer(arguments.statistics);
    const KeptOutputs kept = kept_outputs(session);
    if (kept.outputs[0] == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    if ((arguments.channels != 2 && arguments.channels != 4) ||
        arguments.out_values !=
            kept.frames * kept.patch_rows * kPatchSize * kept.patch_columns * kPatchSize * arguments.channels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    dpt_head::HeadWeights head{};
    if (const runtime::Status loaded = dpt_head::load_head(session, arguments.references, &head); !loaded) {
        return loaded;
    }
    if (arguments.position_values != dpt_head::position_table_values(kept.patch_rows, kept.patch_columns, kPatchSize)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    runtime::StageTimer workspace_timer(arguments.statistics);
    const runtime::Result<dpt_head::Workspace *> workspace = dpt_head::session_workspace(
        session, kept.patch_rows, kept.patch_columns, kPatchSize, arguments.position_tables);
    if (!workspace) return std::unexpected(workspace.error());
    dpt_head::Workspace * w = *workspace;
    workspace_timer.lap(dpt_stat::kWorkspaceMicroseconds);

    for (int frame = 0; frame < kept.frames; frame++) {
        const runtime::Status ran = dpt_head::run_prediction(
            session, head, w, kept.outputs, frame * kept.tokens_per_frame + kSpecialTokens, arguments.channels,
            arguments.out + static_cast<size_t>(frame) * w->height * w->width * arguments.channels,
            arguments.statistics);
        if (!ran) return ran;
    }
    call_timer.lap(dpt_stat::kTotalMicroseconds);
    return {};
}

KeptOutputs kept_outputs(runtime::Session & session) {
    KeptOutputs kept{};
    TransformerGeometry geometry{};
    for (int k = 0; k < protocol::vggt::kKeptOutputs; k++) kept.outputs[k] = kept_output(session, k, &geometry);
    if (kept.outputs[0] == nullptr) return KeptOutputs{};
    kept.frames = geometry.frames;
    kept.tokens_per_frame = geometry.tokens_per_frame;
    kept.patch_rows = geometry.patch_rows;
    kept.patch_columns = geometry.patch_columns;
    return kept;
}

std::atomic<int> * call_guard(runtime::Session & session) {
    CallGuard * guard = session.state<CallGuard>();
    return guard != nullptr ? &guard->in_use : nullptr;
}

}  // namespace benzene::models::vggt
