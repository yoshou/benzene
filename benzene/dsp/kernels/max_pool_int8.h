#pragma once

#include "dsp/primitives/max_pool_int8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::max_pool_int8 {

using primitives::max_pool_int8::Arguments;

using Schedule =
    schedule::Pipeline<Arguments,
                       schedule::Chain<schedule::Stage<primitives::max_pool_int8::Pool, schedule::OnWorkers<0>>>>;

inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    if (a.height < 2 || a.width < 2 || a.channels % 64 != 0 || a.input_stride < a.channels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    return Schedule::run(session, a, a.height / 2);
}

}
