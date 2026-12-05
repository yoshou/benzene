#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/camera_head.h"
#include "dsp/models/modules/dpt_head.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {
namespace {

namespace metric_part = protocol::horizonstream::metric_part;
using protocol::horizonstream::kPatchSize;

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

}

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (state->frames < 1 || a.pose_values != protocol::camera_head::kIterations * state->frames * state->window *
                                                  protocol::camera_head::kPoseValues) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    return camera_head::run(use, {.references = a.references,
                                  .tokens = state->pose.get(),
                                  .groups = state->frames,
                                  .group_tokens = state->window,
                                  .first_window_mask = state->first_chunk,
                                  .pose = a.pose,
                                  .statistics = a.statistics});
}

runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    runtime::StageTimer call_timer(a.statistics);
    const int height = state->patch_rows * kPatchSize;
    const int width = state->patch_columns * kPatchSize;
    if (state->frames < 1 || a.out_values != state->frames * height * width * 2 ||
        a.position_values != dpt_head::position_table_values(state->patch_rows, state->patch_columns, kPatchSize)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    static_assert(kKeptOutputs == dpt_head::kKeptOutputs && kKeptWidth == dpt_head::kPredictionTokenWidth);
    dpt_head::PredictionArguments prediction{};
    prediction.references = a.references;
    for (int k = 0; k < kKeptOutputs; k++) prediction.kept[k] = state->kept[k].get();
    prediction.frames = state->frames;
    prediction.frame_tokens = state->patch_tokens;
    prediction.first_token = 1;
    prediction.patch_rows = state->patch_rows;
    prediction.patch_columns = state->patch_columns;
    prediction.patch_size = kPatchSize;
    prediction.position_tables = a.position_tables;
    prediction.channels = 2;
    prediction.out = a.out;
    prediction.statistics = a.statistics;
    const runtime::Status status = dpt_head::run_prediction(use, prediction);
    if (!status) return status;
    call_timer.lap(protocol::dpt_head::stat::kTotalMicroseconds);
    return {};
}

runtime::Status metric_scale(runtime::Session & session, const int32_t * references, float * scale,
                             int32_t * statistics) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (state->readout_frames < 1) return std::unexpected(runtime::Error::kBadParameter);
    const runtime::Result<LayerWeights> head = layer_in_model(session, references);
    if (!head) return std::unexpected(head.error());
    runtime::StageTimer timer(statistics);

    float mean[kKeptWidth];
    for (int c = 0; c < kKeptWidth; c++) mean[c] = state->readout_sum[c] / static_cast<float>(state->readout_frames);
    float hidden1[kMetricHidden1];
    float hidden2[kMetricHidden2];
    float logit;
    linear(head->part<float>(metric_part::kWeights1), head->part<float>(metric_part::kBias1), mean, kKeptWidth,
           kMetricHidden1, true, hidden1);
    linear(head->part<float>(metric_part::kWeights2), head->part<float>(metric_part::kBias2), hidden1, kMetricHidden1,
           kMetricHidden2, true, hidden2);
    linear(head->part<float>(metric_part::kWeights3), head->part<float>(metric_part::kBias3), hidden2, kMetricHidden2,
           1, false, &logit);
    *scale = expf(logit);
    timer.lap(protocol::horizonstream::metric_stat::kMicroseconds);
    return {};
}

}
