#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::clear_statistics;
using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace protocol = benzene::protocol::abot_recon;
namespace abot_recon = benzene::models::abot_recon;

AEEResult benzene_abot_recon_stream(remote_handle64 handle, uint32_t patch_rows, uint32_t patch_columns) {
    Session * session = session_from_handle(handle);
    if (session == nullptr) return AEE_EBADPARM;
    return aee_code(abot_recon::begin_stream(
        *session, {.patch_rows = static_cast<int>(patch_rows), .patch_columns = static_cast<int>(patch_columns)}));
}

AEEResult benzene_abot_recon_frame(remote_handle64 handle, const int32_t * blocks, int blocks_length,
                                   const int32_t * tail, int tail_length, const int32_t * kv_caches,
                                   int kv_caches_length, const uint16_t * patches, int patches_length,
                                   const float * positions, int positions_length, const float * special_tokens,
                                   int special_tokens_length, uint16_t * output, int output_length,
                                   int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    const int patch_count = positions_length / protocol::kHidden;
    if (session == nullptr || blocks_length != (24 + protocol::kLayers) * protocol::kBlockReferences ||
        tail_length != protocol::kTailReferences || kv_caches_length != protocol::kKvCacheReferences ||
        positions_length != patch_count * protocol::kHidden || patches_length != patch_count * protocol::kPatchInputs ||
        special_tokens_length != protocol::kDinov2SpecialTokens * protocol::kHidden ||
        (output_length != 0 && output_length != (protocol::kRegisterTokens + patch_count) * protocol::kOutputWidth) ||
        statistics_length < protocol::frame_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    return aee_code(
        abot_recon::run_frame(*session, {.blocks = blocks,
                                         .tail = tail,
                                         .kv_caches = kv_caches,
                                         .patches = reinterpret_cast<const _Float16 *>(patches),
                                         .positions = positions,
                                         .special_tokens = special_tokens,
                                         .output = output_length != 0 ? reinterpret_cast<_Float16 *>(output) : nullptr,
                                         .statistics = statistics}));
}

AEEResult benzene_abot_recon_point_head(remote_handle64 handle, const int32_t * point, int point_length,
                                        const int32_t * confidence, int confidence_length, float * points,
                                        int points_length, float * confidence_map, int confidence_map_length,
                                        int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || point_length != protocol::kHeadReferences ||
        confidence_length != protocol::kHeadReferences || statistics_length < protocol::head_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    return aee_code(abot_recon::run_point_head(*session, {.point = point,
                                                          .confidence = confidence,
                                                          .points = points,
                                                          .point_values = points_length,
                                                          .confidence_out = confidence_map,
                                                          .confidence_values = confidence_map_length,
                                                          .statistics = statistics}));
}

AEEResult benzene_abot_recon_camera_head(remote_handle64 handle, const int32_t * decoder, int decoder_length,
                                         const int32_t * head, int head_length, float * pose, int pose_length,
                                         int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || decoder_length != protocol::kHeadReferences ||
        head_length != protocol::kCameraReferences || pose_length != protocol::kPoseValues ||
        statistics_length < protocol::head_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    return aee_code(abot_recon::run_camera_head(
        *session, {.decoder = decoder, .head = head, .pose = pose, .statistics = statistics}));
}
