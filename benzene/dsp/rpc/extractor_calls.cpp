#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/aliked/aliked.h"
#include "dsp/models/superpoint/superpoint.h"
#include "dsp/models/xfeat/xfeat.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

namespace {

using benzene::rpc::same_length;
using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;

template <benzene::runtime::Status (*kRun)(Session &, const benzene::models::ExtractorArguments &), int kReferences,
          int kDescriptorDimensions>
AEEResult extract(remote_handle64 handle, const int32_t * references, int references_length, const uint8_t * image,
                  int image_length, uint32_t height, uint32_t width, uint32_t max_keypoints, float threshold,
                  uint32_t feature_slot, float * keypoints, int keypoints_length, float * scores, int scores_length,
                  uint16_t * descriptors, int descriptors_length, uint32_t * count) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || count == nullptr || references_length != kReferences || height > 0x7FFFFFFFu ||
        width > 0x7FFFFFFFu || max_keypoints > 0x7FFFFFFFu ||
        !same_length(image_length, static_cast<uint64_t>(height) * width) ||
        !same_length(keypoints_length, static_cast<uint64_t>(2) * max_keypoints) ||
        !same_length(scores_length, max_keypoints) ||
        !same_length(descriptors_length, static_cast<uint64_t>(kDescriptorDimensions) * max_keypoints)) {
        return AEE_EBADPARM;
    }

    *count = 0;
    const benzene::models::ExtractorArguments arguments{.references = references,
                                                        .image = image,
                                                        .height = static_cast<int>(height),
                                                        .width = static_cast<int>(width),
                                                        .max_keypoints = static_cast<int>(max_keypoints),
                                                        .threshold = threshold,
                                                        .slot = static_cast<int>(feature_slot),
                                                        .keypoints = keypoints,
                                                        .scores = scores,
                                                        .descriptors = reinterpret_cast<_Float16 *>(descriptors),
                                                        .count = count};
    return aee_code(kRun(*session, arguments));
}

}

namespace protocol = benzene::protocol;
namespace models = benzene::models;

AEEResult benzene_superpoint(remote_handle64 handle, const int32_t * references, int references_length,
                             const uint8_t * image, int image_length, uint32_t height, uint32_t width,
                             uint32_t max_keypoints, float threshold, uint32_t feature_slot, float * keypoints,
                             int keypoints_length, float * scores, int scores_length, uint16_t * descriptors,
                             int descriptors_length, uint32_t * count) {
    return extract<models::superpoint::run, protocol::superpoint::kReferences,
                   protocol::superpoint::kDescriptorDimensions>(
        handle, references, references_length, image, image_length, height, width, max_keypoints, threshold,
        feature_slot, keypoints, keypoints_length, scores, scores_length, descriptors, descriptors_length, count);
}

AEEResult benzene_xfeat(remote_handle64 handle, const int32_t * references, int references_length,
                        const uint8_t * image, int image_length, uint32_t height, uint32_t width,
                        uint32_t max_keypoints, float threshold, uint32_t feature_slot, float * keypoints,
                        int keypoints_length, float * scores, int scores_length, uint16_t * descriptors,
                        int descriptors_length, uint32_t * count) {
    return extract<models::xfeat::run, protocol::xfeat::kReferences, protocol::xfeat::kDescriptorDimensions>(
        handle, references, references_length, image, image_length, height, width, max_keypoints, threshold,
        feature_slot, keypoints, keypoints_length, scores, scores_length, descriptors, descriptors_length, count);
}

AEEResult benzene_aliked(remote_handle64 handle, const int32_t * references, int references_length,
                         const uint8_t * image, int image_length, uint32_t height, uint32_t width,
                         uint32_t max_keypoints, float threshold, uint32_t feature_slot, float * keypoints,
                         int keypoints_length, float * scores, int scores_length, uint16_t * descriptors,
                         int descriptors_length, uint32_t * count) {
    return extract<models::aliked::run, protocol::aliked::kReferences, protocol::aliked::kDescriptorDimensions>(
        handle, references, references_length, image, image_length, height, width, max_keypoints, threshold,
        feature_slot, keypoints, keypoints_length, scores, scores_length, descriptors, descriptors_length, count);
}
