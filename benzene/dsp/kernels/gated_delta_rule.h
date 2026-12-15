#pragma once

#include "dsp/primitives/gated_delta_rule.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gated_delta_rule {

using primitives::gated_delta_rule::Recurrence;

struct Values {
    int tokens;
    float * state;
};

struct QueryRows {
    using Element = float;
};

struct KeyRows {
    using Element = float;
};

struct ValueRows {
    using Element = float;
};

struct DecayRows {
    using Element = float;
};

struct BetaRows {
    using Element = float;
};

struct OutputRows {
    using Element = float;
};

using Uses = schedule::Placed<Values, schedule::Reads<QueryRows>, schedule::Reads<KeyRows>, schedule::Reads<ValueRows>,
                              schedule::Reads<DecayRows>, schedule::Reads<BetaRows>, schedule::Writes<OutputRows>>;

template <int kStride, int kHeads>
struct Layout {
    static int tokens(const Uses & a) { return a.tokens; }
    static constexpr int stride(const Uses &) { return kStride; }
    static const float * q(const Uses & a) { return a.read<QueryRows>(); }
    static const float * k(const Uses & a) { return a.read<KeyRows>(); }
    static const float * v(const Uses & a) { return a.read<ValueRows>(); }
    static const float * decay(const Uses & a) { return a.read<DecayRows>(); }
    static const float * beta(const Uses & a) { return a.read<BetaRows>(); }
    static constexpr int heads(const Uses &) { return kHeads; }
    static float * state(const Uses & a) { return a.state; }
    static float * o(const Uses & a) { return a.write<OutputRows>(); }
};

template <int kStride, int kHeads>
using Schedule =
    schedule::WorkerPipeline<Uses, Recurrence<Uses, Layout<kStride, kHeads>>, schedule::FixedUnits<kHeads>>;

}
