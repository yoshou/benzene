#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

// The session state the SAM 2.1 calls (dsp/models/sam2/*.cpp) share; not part of the calls' interface (sam2.h).
namespace benzene::models::sam2 {

// One call at a time: the calls share the state below.
struct CallGuard {
    std::atomic<int> in_use;
};

// The current frame's features (run_image_encoder).
struct FrameFeatures {
    bool valid;
    runtime::HeapArray<float> embedding;         // [kTokens][kHidden]
    runtime::HeapArray<_Float16> embedding_f16;  // the same in fp16
    runtime::HeapArray<_Float16> feat_s0;        // [256 * 256][kFeatS0Channels]
    runtime::HeapArray<_Float16> feat_s1;        // [128 * 128][kFeatS1Channels]
};

// The memory bank: per slot a frame's memory features [kTokens][kMemoryDimensions] (fp16 holding the bf16-rounded
// values the predictor stores), then one more slot's rows for a memory attention call's object-pointer tokens.
struct MemoryBank {
    int slots;
    runtime::HeapArray<_Float16> features;
};

// The last memory attention's conditioned embedding (fp32 [kTokens][kHidden]), the mask decoder's input.
struct Conditioned {
    bool valid;
    runtime::HeapArray<float> embedding;
};

// The last mask decoder call's chosen mask logits (fp32 [kLowRes][kLowRes]) and object score, the memory encoder's
// input.
struct Decoded {
    bool valid;
    float object_score;
    runtime::HeapArray<float> low_res;
};

// The state objects (nullptr when out of memory; allocated at their first use).
FrameFeatures * frame_features(runtime::Session & session);
MemoryBank * memory_bank(runtime::Session & session);
Conditioned * conditioned_embedding(runtime::Session & session);
Decoded * decoded_mask(runtime::Session & session);

}  // namespace benzene::models::sam2
