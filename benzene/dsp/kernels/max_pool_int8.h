#pragma once

#include <cstdint>

#include "dsp/primitives/max_pool_int8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::max_pool_int8 {

struct Arguments {
    const uint8_t * input;
    int height;
    int width;
    int channels;
    int input_stride;
    uint8_t * out;
};

struct Layout {
    static const uint8_t * input(const Arguments & a) { return a.input; }
    static int width(const Arguments & a) { return a.width; }
    static int channels(const Arguments & a) { return a.channels; }
    static int input_stride(const Arguments & a) { return a.input_stride; }
    static uint8_t * out(const Arguments & a) { return a.out; }
};

using Schedule = schedule::Pipeline<
    Arguments,
    schedule::Chain<schedule::Stage<primitives::max_pool_int8::Pool<Arguments, Layout>, schedule::OnWorkers<0>>>>;

inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    if (a.height < 2 || a.width < 2 || a.channels % 64 != 0 || a.input_stride < a.channels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    return Schedule::run(session, a, a.height / 2);
}

}
