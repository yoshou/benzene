#pragma once

#include "dsp/primitives/gated_delta_rule.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// The gated delta rule (primitives/gated_delta_rule.h): a unit per head.
namespace benzene::kernels::gated_delta_rule {

using primitives::gated_delta_rule::Arguments;

using Schedule = schedule::Pipeline<
    Arguments, schedule::Chain<schedule::Stage<primitives::gated_delta_rule::Recurrence, schedule::OnWorkers<0>>>>;

// Every head's recurrence over the tokens, its state advanced in place.
inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    return Schedule::run(session, a, a.heads);
}

}  // namespace benzene::kernels::gated_delta_rule
