#pragma once

#include "dsp/models/cosmos3_edge/state.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::cosmos3_edge {

namespace layer_part = protocol::cosmos3_edge::llm_layer_part;
using protocol::cosmos3_edge::kLlmHidden;
using protocol::cosmos3_edge::kLlmLayerReferences;
using protocol::cosmos3_edge::kLlmMlpHidden;
using protocol::cosmos3_edge::kLlmQkvColumns;
using protocol::cosmos3_edge::kRopeValuesPerToken;
using vector::Vector;

constexpr int kPlannedLayers = 28;

static_assert(kQkvColumns == kLlmQkvColumns);

[[gnu::always_inline]] inline void rotate_pair(Vector<float> & v0, Vector<float> & v1, const float * angles) {
    const Vector<float> c = vector::load(angles);
    const Vector<float> s = vector::load(angles + 64);
    const Vector<float> x0 = v0;
    v0 = x0 * c - v1 * s;
    v1 = v1 * c + x0 * s;
}

}
