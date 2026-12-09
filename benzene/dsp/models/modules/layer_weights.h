#pragma once

#include <cstddef>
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

inline runtime::Result<uint8_t *> mapped_region_in_model(const runtime::Session & session, int slot, int32_t offset,
                                                         size_t bytes) {
    const auto uoffset = static_cast<uint32_t>(offset);
    if (!session.model_mapped(slot) || offset < 0 || uoffset > session.model_bytes(slot) ||
        bytes > session.model_bytes(slot) - uoffset) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    return session.model_base(slot) + uoffset;
}

inline runtime::Result<uint8_t *> mapped_region_in_model(const runtime::Session & session, const int32_t * pair,
                                                         size_t bytes) {
    if (pair == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    return mapped_region_in_model(session, pair[0], pair[1], bytes);
}

inline runtime::Result<LayerWeights> layer_in_model(const runtime::Session & session, const int32_t * reference) {
    const runtime::Result<uint8_t *> blob = mapped_region_in_model(session, reference, 1);
    if (!blob) return std::unexpected(blob.error());
    return LayerWeights{*blob, reference + 2};
}

inline runtime::Result<LayerWeights> parts_in_model(const runtime::Session & session, const int32_t * references,
                                                    int count, int offset_start = 1) {
    if (references == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    const int slot = references[0];
    if (!session.model_mapped(slot)) return std::unexpected(runtime::Error::kBadParameter);
    const uint32_t bytes = session.model_bytes(slot);
    for (int i = 1; i < count; i++) {
        if (references[i] < 0 || static_cast<uint32_t>(references[i]) >= bytes) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
    }
    return LayerWeights{session.model_base(slot), references + offset_start};
}

template <int kStride>
inline runtime::Status layers_in_model(const runtime::Session & session, const int32_t * references, int count,
                                       LayerWeights * out) {
    if (count > 0 && references == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    for (int i = 0; i < count; i++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, references + i * kStride);
        if (!layer) return std::unexpected(layer.error());
        out[i] = *layer;
    }
    return {};
}

}
