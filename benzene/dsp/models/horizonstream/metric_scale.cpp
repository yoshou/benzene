#include <cmath>
#include <cstdint>

#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {
namespace {

namespace metric_part = protocol::horizonstream::metric_part;

constexpr int kMetricHidden1 = 256;
constexpr int kMetricHidden2 = 128;

void linear(const float * weights, const float * bias, const float * x, int in, int out, bool relu, float * y) {
    for (int o = 0; o < out; o++) {
        float a = bias[o];
        const float * row = weights + static_cast<size_t>(o) * in;
        for (int i = 0; i < in; i++) a += row[i] * x[i];
        y[o] = relu && a < 0.0f ? 0.0f : a;
    }
}

struct MetricScaleValues {
    LayerWeights head;
    const float * readout_sum;
    int readout_frames;
    float * scale;
};

struct MetricScaleLayout {
    static constexpr MetricScaleValues planned() { return {}; }
};

struct Mean : schedule::Tensor<float, schedule::Memory::kVtcm> {
    static constexpr size_t kCount = kKeptWidth;
};
struct Hidden1 : schedule::Tensor<float, schedule::Memory::kVtcm> {
    static constexpr size_t kCount = kMetricHidden1;
};
struct Hidden2 : schedule::Tensor<float, schedule::Memory::kVtcm> {
    static constexpr size_t kCount = kMetricHidden2;
};

struct MetricScale {
    static runtime::Status run(
        const schedule::Placed<MetricScaleValues, schedule::Writes<Mean>, schedule::Writes<Hidden1>,
                               schedule::Writes<Hidden2>> & a) {
        float * mean = a.write<Mean>();
        for (int c = 0; c < kKeptWidth; c++) mean[c] = a.readout_sum[c] / static_cast<float>(a.readout_frames);
        float * hidden1 = a.write<Hidden1>();
        float * hidden2 = a.write<Hidden2>();
        float logit;
        linear(a.head.part<float>(metric_part::kWeights1), a.head.part<float>(metric_part::kBias1), mean, kKeptWidth,
               kMetricHidden1, true, hidden1);
        linear(a.head.part<float>(metric_part::kWeights2), a.head.part<float>(metric_part::kBias2), hidden1,
               kMetricHidden1, kMetricHidden2, true, hidden2);
        linear(a.head.part<float>(metric_part::kWeights3), a.head.part<float>(metric_part::kBias3), hidden2,
               kMetricHidden2, 1, false, &logit);
        *a.scale = expf(logit);
        return {};
    }
};

using MetricScaleGraph =
    schedule::Graph<MetricScaleValues, MetricScaleLayout, schedule::Sequence<schedule::Serial<MetricScale>>>;

}

runtime::Status metric_scale(runtime::Session & session, const int32_t * references, float * scale) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (state->readout_frames < 1 || scale == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    const runtime::Result<LayerWeights> head = layer_in_model(session, references);
    if (!head) return std::unexpected(head.error());
    return MetricScaleGraph::run(use, {*head, state->readout_sum, state->readout_frames, scale});
}

}
