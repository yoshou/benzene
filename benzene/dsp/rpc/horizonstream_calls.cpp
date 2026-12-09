#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::same_length;
using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace protocol = benzene::protocol::horizonstream;
namespace horizonstream = benzene::models::horizonstream;

AEEResult benzene_horizonstream_stream(remote_handle64 handle, uint32_t patch_rows, uint32_t patch_columns) {
    Session * session = session_from_handle(handle);
    if (session == nullptr) return AEE_EBADPARM;
    return aee_code(horizonstream::begin_stream(
        *session, {.patch_rows = static_cast<int>(patch_rows), .patch_columns = static_cast<int>(patch_columns)}));
}

AEEResult benzene_horizonstream_frames(remote_handle64 handle, const int32_t * blocks, int blocks_length,
                                       const int32_t * kda, int kda_length, const int32_t * tail, int tail_length,
                                       const int32_t * kv_caches, int kv_caches_length, const uint16_t * patches,
                                       int patches_length, const float * positions, int positions_length,
                                       const float * special_tokens, int special_tokens_length, uint32_t frames,
                                       uint32_t first_chunk, uint32_t chunk_frame, uint32_t rope_start,
                                       uint16_t * kept_outputs, int kept_outputs_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || positions_length < 0 || frames > 0x7FFFFFFFu) return AEE_EBADPARM;
    const uint64_t patch_count = static_cast<uint64_t>(positions_length) / protocol::kHidden;
    const uint64_t kept_values =
        protocol::kKeptOutputs * static_cast<uint64_t>(frames) * (1 + patch_count) * protocol::kKeptOutputWidth;
    if (blocks_length != (24 + 2 * protocol::kLayers) * protocol::kBlockReferences ||
        kda_length != protocol::kKeptOutputs * protocol::kKdaReferences || tail_length != protocol::kTailReferences ||
        kv_caches_length != protocol::kKvCacheReferences ||
        !same_length(positions_length, patch_count * protocol::kHidden) ||
        !same_length(patches_length, static_cast<uint64_t>(frames) * patch_count * protocol::kPatchInputs) ||
        special_tokens_length != protocol::kDinov2SpecialTokens * protocol::kHidden ||
        (kept_outputs_length != 0 && !same_length(kept_outputs_length, kept_values))) {
        return AEE_EBADPARM;
    }
    return aee_code(horizonstream::run_frames(
        *session, {.blocks = blocks,
                   .kda = kda,
                   .tail = tail,
                   .kv_caches = kv_caches,
                   .patches = reinterpret_cast<const _Float16 *>(patches),
                   .positions = positions,
                   .special_tokens = special_tokens,
                   .frames = static_cast<int>(frames),
                   .first_chunk = first_chunk != 0,
                   .chunk_frame = static_cast<int>(chunk_frame),
                   .rope_start = static_cast<int>(rope_start),
                   .kept_outputs = kept_outputs_length != 0 ? reinterpret_cast<_Float16 *>(kept_outputs) : nullptr}));
}

AEEResult benzene_horizonstream_camera_head(remote_handle64 handle, const int32_t * references, int references_length,
                                            float * pose, int pose_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != benzene::protocol::camera_head::kReferences) {
        return AEE_EBADPARM;
    }
    return aee_code(
        horizonstream::run_camera_head(*session, {.references = references, .pose = pose, .pose_values = pose_length}));
}

AEEResult benzene_horizonstream_dpt_head(remote_handle64 handle, const int32_t * references, int references_length,
                                         const float * position_tables, int position_tables_length, float * y,
                                         int y_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != benzene::protocol::dpt_head::kPredictionReferences) {
        return AEE_EBADPARM;
    }
    return aee_code(horizonstream::run_dpt_head(*session, {.references = references,
                                                           .position_tables = position_tables,
                                                           .position_values = position_tables_length,
                                                           .out = y,
                                                           .out_values = y_length}));
}

AEEResult benzene_horizonstream_metric_scale(remote_handle64 handle, const int32_t * references, int references_length,
                                             float * scale) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != protocol::kMetricReferences) {
        return AEE_EBADPARM;
    }
    return aee_code(horizonstream::metric_scale(*session, references, scale));
}
