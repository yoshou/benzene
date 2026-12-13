#pragma once

#include <cstdint>

#include "dsp/models/modules/int8_maps.h"
#include "dsp/primitives/max_pool_int8.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::models::int8_maps {

namespace max_pool_int8 = primitives::max_pool_int8;

struct PoolValues {
    int height;
    int width;
    int channels;
    int stride;
};

using PoolUses = schedule::Placed<PoolValues, schedule::Reads<Input>, schedule::Writes<Output>>;

struct PoolLayout {
    static const uint8_t * input(const PoolUses & a) { return a.read<Input>(); }
    static int width(const PoolValues & a) { return a.width; }
    static int channels(const PoolValues & a) { return a.channels; }
    static int input_stride(const PoolValues & a) { return a.stride; }
    static uint8_t * out(const PoolUses & a) { return a.write<Output>(); }
};

struct PoolRows {
    static int units(const PoolValues & a) { return a.height / 2; }
};

using PoolSchedule = schedule::WorkerPipeline<PoolUses, max_pool_int8::Pool<PoolUses, PoolLayout>, PoolRows>;

}
