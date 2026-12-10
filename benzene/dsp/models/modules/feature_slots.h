#pragma once

#include <cstdint>

#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models {

struct ExtractorArguments {
    const int32_t * references = nullptr;
    const uint8_t * image = nullptr;
    int height = 0;
    int width = 0;
    int max_keypoints = 0;
    float threshold = 0.0f;
    int slot = 0;
    float * keypoints = nullptr;
    float * scores = nullptr;
    _Float16 * descriptors = nullptr;
    uint32_t * count = nullptr;
};

struct Features {
    int count;
    int height;
    int width;
    int dimensions;
    int capacity;
    int descriptor_capacity;
    runtime::HeapArray<float> keypoints;
    runtime::HeapArray<_Float16> descriptors;
};

Features * feature_slot(runtime::Session & session, int slot);

runtime::Status reserve_features(Features * features, int keypoints, int dimensions);

runtime::Status prepare_features(Features * features, int keypoints, int dimensions, int height, int width);

runtime::Status copy_descriptors(runtime::Session & session, Features * features, _Float16 * destination,
                                 const _Float16 * source, int count, int dimensions);

}
