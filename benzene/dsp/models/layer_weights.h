#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models {

struct LayerWeights {
    const uint8_t * blob;
    const int32_t * offsets;

    template <typename T>
    const T * part(int which) const {
        return reinterpret_cast<const T *>(blob + offsets[which]);
    }
};

inline runtime::Result<LayerWeights> layer_in_model(const runtime::Session & session, const int32_t * reference) {
    const auto slot = static_cast<uint32_t>(reference[0]);
    if (!session.model_mapped(static_cast<int>(slot)) ||
        static_cast<uint32_t>(reference[1]) >= session.model_bytes(static_cast<int>(slot))) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    return LayerWeights{session.model_base(static_cast<int>(slot)) + reference[1], reference + 2};
}

}
