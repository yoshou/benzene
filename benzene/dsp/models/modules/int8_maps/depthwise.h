#pragma once

#include <cstdint>

#include "dsp/models/modules/int8_maps.h"
#include "dsp/primitives/depthwise_int8.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::models::int8_maps {

namespace depthwise_int8 = primitives::depthwise_int8;

struct DepthwiseValues {
    int height;
    int width;
    int offset;
    int stride;
};

using DepthwiseUses = schedule::Placed<DepthwiseValues, schedule::Reads<Input>, schedule::Writes<Output>>;

template <int kChannels>
struct DepthwiseLayout : depthwise_int8::Shape<kChannels> {
    static const uint8_t * input(const DepthwiseUses & a) { return a.read<Input>() + a.offset; }
    static int height(const DepthwiseValues & a) { return a.height; }
    static int width(const DepthwiseValues & a) { return a.width; }
    static int input_stride(const DepthwiseValues & a) { return a.stride; }
    static uint8_t * out(const DepthwiseUses & a) { return a.write<Output>(); }
};

template <int kChannels>
using DepthwiseConvolution = depthwise_int8::Convolution<DepthwiseUses, DepthwiseLayout<kChannels>>;

template <int kChannels>
struct DepthwiseBands {
    static int units(const DepthwiseUses & a) { return DepthwiseConvolution<kChannels>::bands(a); }
};

template <int kChannels>
using DepthwiseSchedule =
    schedule::WorkerPipeline<DepthwiseUses, DepthwiseConvolution<kChannels>, DepthwiseBands<kChannels>>;

}
