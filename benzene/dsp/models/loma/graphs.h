#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::loma {

constexpr int kDimensions = protocol::loma::kDescriptorDimensions;
constexpr int kMaximumSide = 4096;

constexpr size_t pixels(int height, int width, int divisor) {
    return static_cast<size_t>(height / divisor) * (width / divisor);
}

struct DetectorArguments {
    const LayerWeights * weights;
    const uint8_t * image;
    int height;
    int width;
    int zero_point;
    int count;
    float * keypoints;
    float * scores;
};

struct DescriptorArguments : vision_transformer::Geometry {
    const LayerWeights * weights;
    const uint8_t * image;
    int height;
    int width;
    const _Float16 * patches;
    const float * positions;
    const float * keypoints;
    int count;
    float * descriptors;
    _Float16 * features;
};

runtime::Status run_detector(const schedule::GraphUse & use, const DetectorArguments & arguments);
runtime::Status run_descriptor(const schedule::GraphUse & use, const DescriptorArguments & arguments);

}
