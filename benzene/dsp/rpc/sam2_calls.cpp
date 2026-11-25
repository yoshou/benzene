#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/sam2/sam2.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::clear_statistics;
using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace protocol = benzene::protocol::sam2;
namespace sam2 = benzene::models::sam2;

AEEResult benzene_sam2_image_encoder(remote_handle64 handle, const int32_t * references, int references_length,
                                     const uint8_t * image, int image_length, float * embedding, int embedding_length,
                                     uint16_t * feat_s0, int feat_s0_length, uint16_t * feat_s1, int feat_s1_length,
                                     int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    const bool copies = embedding_length != 0;
    if (session == nullptr || references_length != protocol::kImageEncoderReferences ||
        image_length != protocol::kImageSize * protocol::kImageSize * 3 ||
        statistics_length < protocol::image_encoder_stat::kCount ||
        embedding_length != (copies ? protocol::kTokens * protocol::kHidden : 0) ||
        feat_s0_length !=
            (copies ? protocol::kHieraPatchGrid * protocol::kHieraPatchGrid * protocol::kFeatS0Channels : 0) ||
        feat_s1_length != (copies ? 128 * 128 * protocol::kFeatS1Channels : 0)) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const sam2::ImageEncoderArguments arguments{
        .references = references,
        .image = image,
        .embedding = copies ? embedding : nullptr,
        .feat_s0 = copies ? reinterpret_cast<_Float16 *>(feat_s0) : nullptr,
        .feat_s1 = copies ? reinterpret_cast<_Float16 *>(feat_s1) : nullptr,
        .statistics = statistics,
    };
    return aee_code(sam2::run_image_encoder(*session, arguments));
}

AEEResult benzene_sam2_memory_bank(remote_handle64 handle, uint32_t slots) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || slots > 4096) return AEE_EBADPARM;
    return aee_code(sam2::allocate_memory_bank(*session, static_cast<int>(slots)));
}

AEEResult benzene_sam2_memory_attention(remote_handle64 handle, const int32_t * references, int references_length,
                                        const int32_t * memory_slots, int memory_slots_length,
                                        const int32_t * memory_times, int memory_times_length, const float * pointers,
                                        int pointers_length, const int32_t * pointer_distances,
                                        int pointer_distances_length, uint32_t distance_scale, float * conditioned,
                                        int conditioned_length, int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != protocol::kMemoryAttentionReferences ||
        memory_times_length != memory_slots_length || pointers_length != pointer_distances_length * protocol::kHidden ||
        (conditioned_length != 0 && conditioned_length != protocol::kTokens * protocol::kHidden) ||
        statistics_length < protocol::memory_attention_stat::kCount || distance_scale > 65536) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const sam2::MemoryAttentionArguments arguments{
        .references = references,
        .memory_slots = memory_slots,
        .memory_times = memory_times,
        .memories = memory_slots_length,
        .pointers = pointers,
        .pointer_distances = pointer_distances,
        .pointer_count = pointer_distances_length,
        .distance_scale = static_cast<int>(distance_scale),
        .conditioned = conditioned_length != 0 ? conditioned : nullptr,
        .statistics = statistics,
    };
    return aee_code(sam2::run_memory_attention(*session, arguments));
}

AEEResult benzene_sam2_mask_decoder(remote_handle64 handle, const int32_t * references, int references_length,
                                    int32_t prompt, const float * points, int points_length, const int32_t * labels,
                                    int labels_length, const uint8_t * mask, int mask_length, uint32_t multimask,
                                    float * low_res, int low_res_length, float * ious, int ious_length,
                                    int32_t * chosen, float * object_score, float * obj_ptr, int obj_ptr_length,
                                    int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    const bool mask_prompt = prompt == static_cast<int32_t>(protocol::DecoderPrompt::kMask);
    if (session == nullptr || references_length != protocol::kMaskDecoderReferences ||
        (!mask_prompt && prompt != static_cast<int32_t>(protocol::DecoderPrompt::kPoints)) ||
        points_length != 2 * labels_length ||
        mask_length != (mask_prompt ? protocol::kImageSize * protocol::kImageSize : 0) || multimask > 1 ||
        low_res_length != protocol::kLowRes * protocol::kLowRes || ious_length != protocol::kMaskTokens ||
        obj_ptr_length != protocol::kHidden || statistics_length < protocol::mask_decoder_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const sam2::MaskDecoderArguments arguments{
        .references = references,
        .prompt = static_cast<protocol::DecoderPrompt>(prompt),
        .points = points,
        .labels = labels,
        .point_count = labels_length,
        .multimask = multimask != 0,
        .mask = mask_prompt ? mask : nullptr,
        .low_res = low_res,
        .ious = ious,
        .chosen = chosen,
        .object_score = object_score,
        .obj_ptr = obj_ptr,
        .statistics = statistics,
    };
    return aee_code(sam2::run_mask_decoder(*session, arguments));
}

AEEResult benzene_sam2_memory_encoder(remote_handle64 handle, const int32_t * references, int references_length,
                                      uint32_t slot, uint16_t * features, int features_length, int32_t * statistics,
                                      int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != protocol::kMemoryEncoderReferences || slot > 4096 ||
        (features_length != 0 && features_length != protocol::kMemoryValues) ||
        statistics_length < protocol::memory_encoder_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const sam2::MemoryEncoderArguments arguments{
        .references = references,
        .slot = static_cast<int>(slot),
        .features = features_length != 0 ? reinterpret_cast<_Float16 *>(features) : nullptr,
        .statistics = statistics,
    };
    return aee_code(sam2::run_memory_encoder(*session, arguments));
}
