#pragma once

#include <cstdint>

#include "dsp/primitives/max_pool_int8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::max_pool_int8 {

using Schedule =
    schedule::Pipeline<primitives::max_pool_int8::Arguments,
                       schedule::Chain<schedule::Stage<primitives::max_pool_int8::Pool, schedule::OnWorkers<0>>>>;

inline runtime::Status run(runtime::Session & session, const uint8_t * input, int height, int width, int channels,
                           int input_stride, uint8_t * out) {
    if (height < 2 || width < 2 || channels % 64 != 0 || input_stride < channels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const primitives::max_pool_int8::Arguments a{input, width, channels, input_stride, out};
    return Schedule::run(session, a, height / 2);
}

}
