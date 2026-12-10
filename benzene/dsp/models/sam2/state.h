#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {

struct FrameFeatures {
    bool valid;
    runtime::HeapArray<float> embedding;
    runtime::HeapArray<_Float16> embedding_f16;
    runtime::HeapArray<_Float16> feat_s0;
    runtime::HeapArray<_Float16> feat_s1;
};

struct MemoryBank {
    int slots;
    runtime::HeapArray<_Float16> features;
};

struct Conditioned {
    bool valid;
    runtime::HeapArray<float> embedding;
};

struct Decoded {
    bool valid;
    float object_score;
    runtime::HeapArray<float> low_res;
};

struct State {
    FrameFeatures features;
    MemoryBank memory;
    Conditioned conditioned;
    Decoded decoded;

    void reset_frame() {
        features.valid = false;
        conditioned.valid = false;
        decoded.valid = false;
    }
};

}
