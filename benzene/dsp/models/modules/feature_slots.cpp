#include "dsp/models/modules/feature_slots.h"

#include <cstddef>

#include "dsp/runtime/thread_pool.h"
#include "benzene/protocol.h"

namespace benzene::models {
namespace {

struct FeatureSlots {
    Features slots[protocol::kFeatureSlots];
};

}

Features * feature_slot(runtime::Session & session, int slot) {
    if (slot < 0 || slot >= protocol::kFeatureSlots) return nullptr;
    FeatureSlots * slots = session.state<FeatureSlots>();
    return slots != nullptr ? &slots->slots[slot] : nullptr;
}

runtime::Status reserve_features(Features * features, int keypoints, int dimensions) {
    features->count = 0;
    features->dimensions = dimensions;
    const int halfwords = keypoints * dimensions;
    if (features->capacity >= keypoints && features->descriptor_capacity >= halfwords) return {};

    features->keypoints.reset();
    features->descriptors.reset();
    features->keypoints = runtime::allocate_array<float>(static_cast<size_t>(keypoints) * 2);
    features->descriptors = runtime::allocate_array<_Float16>(halfwords);
    const bool allocated = features->keypoints && features->descriptors;
    features->capacity = allocated ? keypoints : 0;
    features->descriptor_capacity = allocated ? halfwords : 0;
    if (!allocated) return std::unexpected(runtime::Error::kNoMemory);
    return {};
}

runtime::Status prepare_features(Features * features, int keypoints, int dimensions, int height, int width) {
    const runtime::Status status = reserve_features(features, keypoints, dimensions);
    if (!status) return status;
    features->height = height;
    features->width = width;
    return {};
}

runtime::Status copy_descriptors(runtime::Session & session, Features * features, _Float16 * destination,
                                 const _Float16 * source, int count, int dimensions) {
    const runtime::Status status =
        runtime::copy_memory_parallel(session, destination, source, static_cast<size_t>(count) * dimensions * 2);
    if (!status) return status;
    features->count = count;
    return {};
}

}
