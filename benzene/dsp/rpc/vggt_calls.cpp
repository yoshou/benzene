#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/vggt/vggt.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::same_length;
using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace protocol = benzene::protocol::vggt;
namespace vggt = benzene::models::vggt;

AEEResult benzene_vggt_transformer(remote_handle64 handle, const int32_t * references, int references_length,
                                   const int32_t * tail, int tail_length, const uint16_t * patches, int patches_length,
                                   const float * positions, int positions_length, const float * special_tokens,
                                   int special_tokens_length, uint32_t frames, uint32_t patch_rows,
                                   uint32_t patch_columns, uint16_t * kept_outputs, int kept_outputs_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length < 0 || references_length % protocol::kBlockReferences != 0 ||
        tail_length != protocol::kTailReferences || frames > 0xFFFFu || patch_rows > 0xFFFFu ||
        patch_columns > 0xFFFFu) {
        return AEE_EBADPARM;
    }
    const uint64_t patch_count = static_cast<uint64_t>(patch_rows) * patch_columns;
    const uint64_t tokens_per_frame = protocol::kSpecialTokens + patch_count;
    const uint64_t kept_values =
        protocol::kKeptOutputs * static_cast<uint64_t>(frames) * tokens_per_frame * protocol::kKeptOutputWidth;
    if (!same_length(patches_length, static_cast<uint64_t>(frames) * patch_count * protocol::kPatchInputs) ||
        !same_length(positions_length, patch_count * protocol::kHidden) ||
        special_tokens_length != protocol::kSpecialTokens * protocol::kHidden ||
        (kept_outputs_length != 0 && !same_length(kept_outputs_length, kept_values))) {
        return AEE_EBADPARM;
    }
    const vggt::TransformerArguments arguments{
        .references = references,
        .blocks = references_length / protocol::kBlockReferences,
        .tail = tail,
        .patches = reinterpret_cast<const _Float16 *>(patches),
        .positions = positions,
        .special_tokens = special_tokens,
        .frames = static_cast<int>(frames),
        .tokens_per_frame = static_cast<int>(tokens_per_frame),
        .patch_rows = static_cast<int>(patch_rows),
        .patch_columns = static_cast<int>(patch_columns),
        .kept_outputs = kept_outputs_length != 0 ? reinterpret_cast<_Float16 *>(kept_outputs) : nullptr,
    };
    return aee_code(vggt::run_transformer(*session, arguments));
}

AEEResult benzene_vggt_camera_head(remote_handle64 handle, const int32_t * references, int references_length,
                                   float * pose, int pose_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != benzene::protocol::camera_head::kReferences) {
        return AEE_EBADPARM;
    }
    const vggt::CameraHeadArguments arguments{.references = references, .pose = pose, .pose_values = pose_length};
    return aee_code(vggt::run_camera_head(*session, arguments));
}

AEEResult benzene_vggt_dpt_head(remote_handle64 handle, const int32_t * references, int references_length,
                                uint32_t channels, const float * position_tables, int position_tables_length, float * y,
                                int y_length) {
    Session * session = session_from_handle(handle);
    const bool w8a8 = references_length == benzene::protocol::dpt_head::kW8a8PredictionReferences;
    if (session == nullptr || (!w8a8 && references_length != benzene::protocol::dpt_head::kPredictionReferences)) {
        return AEE_EBADPARM;
    }
    const vggt::DptHeadArguments arguments{
        .references = references,
        .position_tables = position_tables,
        .position_values = position_tables_length,
        .channels = static_cast<int>(channels),
        .out = y,
        .out_values = y_length,
        .w8a8 = w8a8,
    };
    return aee_code(vggt::run_dpt_head(*session, arguments));
}
