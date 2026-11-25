#include "dsp/models/sam2/state.h"

namespace benzene::models::sam2 {

FrameFeatures * frame_features(runtime::Session & session) {
    return session.state<FrameFeatures>();
}

MemoryBank * memory_bank(runtime::Session & session) {
    return session.state<MemoryBank>();
}

Conditioned * conditioned_embedding(runtime::Session & session) {
    return session.state<Conditioned>();
}

Decoded * decoded_mask(runtime::Session & session) {
    return session.state<Decoded>();
}

}  // namespace benzene::models::sam2
