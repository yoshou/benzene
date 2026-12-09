#pragma once

#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models {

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

}
