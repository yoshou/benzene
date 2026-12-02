#pragma once

#include "dsp/primitives/gated_delta_rule.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gated_delta_rule {

using primitives::gated_delta_rule::Arguments;

using Schedule = schedule::Pipeline<
    Arguments, schedule::Chain<schedule::Stage<primitives::gated_delta_rule::Recurrence, schedule::OnWorkers<0>>>>;

inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    return Schedule::run(session, a, a.heads);
}

}
