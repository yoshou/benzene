#pragma once

#include "dsp/primitives/gated_delta_rule.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gated_delta_rule {

struct Arguments {
    int tokens;
    int stride;
    const float * q;
    const float * k;
    const float * v;
    const float * decay;
    const float * beta;
    int heads;
    float * state;
    float * o;
};

struct Layout {
    static int tokens(const Arguments & a) { return a.tokens; }
    static int stride(const Arguments & a) { return a.stride; }
    static const float * q(const Arguments & a) { return a.q; }
    static const float * k(const Arguments & a) { return a.k; }
    static const float * v(const Arguments & a) { return a.v; }
    static const float * decay(const Arguments & a) { return a.decay; }
    static const float * beta(const Arguments & a) { return a.beta; }
    static int heads(const Arguments & a) { return a.heads; }
    static float * state(const Arguments & a) { return a.state; }
    static float * o(const Arguments & a) { return a.o; }
};

using Schedule =
    schedule::Pipeline<Arguments,
                       schedule::Chain<schedule::Stage<primitives::gated_delta_rule::Recurrence<Arguments, Layout>,
                                                       schedule::OnWorkers<0>>>>;

inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    return Schedule::run(session, a, a.heads);
}

}
