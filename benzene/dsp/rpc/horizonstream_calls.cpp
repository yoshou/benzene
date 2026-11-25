#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::clear_statistics;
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
                                       uint16_t * kept_outputs, int kept_outputs_length, int32_t * statistics,
                                       int statistics_length) {
    Session * session = session_from_handle(handle);
    const int patch_count = positions_length / protocol::kHidden;
    const int kept_values =
        protocol::kKeptOutputs * static_cast<int>(frames) * (1 + patch_count) * protocol::kKeptOutputWidth;
    if (session == nullptr || blocks_length != (24 + 2 * protocol::kLayers) * protocol::kBlockReferences ||
        kda_length != protocol::kKeptOutputs * protocol::kKdaReferences || tail_length != protocol::kTailReferences ||
        kv_caches_length != protocol::kKvCacheReferences || positions_length != patch_count * protocol::kHidden ||
        patches_length != static_cast<int>(frames) * patch_count * protocol::kPatchInputs ||
        special_tokens_length != protocol::kDinov2SpecialTokens * protocol::kHidden ||
        (kept_outputs_length != 0 && kept_outputs_length != kept_values) ||
        statistics_length < protocol::frames_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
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
                   .kept_outputs = kept_outputs_length != 0 ? reinterpret_cast<_Float16 *>(kept_outputs) : nullptr,
                   .statistics = statistics}));
}

AEEResult benzene_horizonstream_camera_head(remote_handle64 handle, const int32_t * references, int references_length,
                                            float * pose, int pose_length, int32_t * statistics,
                                            int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != benzene::protocol::camera_head::kReferences ||
        statistics_length < benzene::protocol::camera_head::stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    return aee_code(horizonstream::run_camera_head(
        *session, {.references = references, .pose = pose, .pose_values = pose_length, .statistics = statistics}));
}

AEEResult benzene_horizonstream_dpt_head(remote_handle64 handle, const int32_t * references, int references_length,
                                         const float * position_tables, int position_tables_length, float * y,
                                         int y_length, int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != benzene::protocol::dpt_head::kPredictionReferences ||
        statistics_length < benzene::protocol::dpt_head::stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    return aee_code(horizonstream::run_dpt_head(*session, {.references = references,
                                                           .position_tables = position_tables,
                                                           .position_values = position_tables_length,
                                                           .out = y,
                                                           .out_values = y_length,
                                                           .statistics = statistics}));
}

AEEResult benzene_horizonstream_metric_scale(remote_handle64 handle, const int32_t * references, int references_length,
                                             float * scale, int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != protocol::kMetricReferences ||
        statistics_length < protocol::metric_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    return aee_code(horizonstream::metric_scale(*session, references, scale, statistics));
}
