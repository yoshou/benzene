#pragma once

#include "dsp/primitives/attention/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/tile/attention.h"

namespace benzene::primitives::attention {

using tile::attention::ScoreSpan;
using tile::attention::softmax;
using tile::attention::softmax_spans;

template <class A, RangeLayout<A> L>
struct Softmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Scores> scores,
                    schedule::Out<typename L::Probabilities> probabilities) {
        softmax(scores.data, L::keys(a, unit.index).keys, probabilities.data);
    }
};

template <class A, SpanLayout<A> L>
struct SpanSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Scores> scores,
                    schedule::Out<typename L::Probabilities> probabilities) {
        const KeySpans spans = L::spans(a, unit.index, nullptr);
        ScoreSpan scored[kMaximumSpans];
        int blocks = 0;
        for (int s = 0; s < spans.count; s++) {
            scored[s] = {blocks, spans.spans[s].blocks, spans.spans[s].keys, spans.spans[s].causal};
            blocks += spans.spans[s].blocks;
        }
        Vector<float> statistics[2];
        float * kept = L::statistics(a, unit.index);
        softmax_spans(scores.data, scored, spans.count, blocks, spans.scale, probabilities.data,
                      kept != nullptr ? statistics : nullptr);
        if (kept != nullptr) {
            vector::store(kept, statistics[0]);
            vector::store(kept + 32, statistics[1]);
        }
    }
};

}
