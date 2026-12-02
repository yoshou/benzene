#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {

struct CallGuard {
    std::atomic<int> in_use;
};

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

FrameFeatures * frame_features(runtime::Session & session);
MemoryBank * memory_bank(runtime::Session & session);
Conditioned * conditioned_embedding(runtime::Session & session);
Decoded * decoded_mask(runtime::Session & session);

}
