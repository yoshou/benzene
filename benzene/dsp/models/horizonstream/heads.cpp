// HorizonStream's heads on the DSP, on what the last frames call kept: the camera head (camera_head) on the window
// slots' pose tokens, the depth head (dpt_head::run_prediction), and the chunk's metric scale.
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/modules/camera_head.h"
#include "dsp/models/modules/dpt_head.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {
namespace {

namespace metric_part = protocol::horizonstream::metric_part;
using protocol::horizonstream::kPatchSize;

constexpr int kMetricHidden1 = 256;
constexpr int kMetricHidden2 = 128;

// y [out] = relu?(weights [out][in] x + bias)
void linear(const float * weights, const float * bias, const float * x, int in, int out, bool relu, float * y) {
    for (int o = 0; o < out; o++) {
        float a = bias[o];
        const float * row = weights + static_cast<size_t>(o) * in;
        for (int i = 0; i < in; i++) a += row[i] * x[i];
        y[o] = relu && a < 0.0f ? 0.0f : a;
    }
}

}  // namespace

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & a) {
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    if (state->frames < 1 || a.pose_values != protocol::camera_head::kIterations * state->frames * state->window *
                                                  protocol::camera_head::kPoseValues) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    return camera_head::run(session, {.references = a.references,
                                      .tokens = state->pose.get(),
                                      .groups = state->frames,
                                      .group_tokens = state->window,
                                      .first_window_mask = state->first_chunk,
                                      .pose = a.pose,
                                      .statistics = a.statistics});
}

runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & a) {
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    runtime::StageTimer call_timer(a.statistics);
    const int height = state->patch_rows * kPatchSize;
    const int width = state->patch_columns * kPatchSize;
    if (state->frames < 1 || a.out_values != state->frames * height * width * 2 ||
        a.position_values != dpt_head::position_table_values(state->patch_rows, state->patch_columns, kPatchSize)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    dpt_head::HeadWeights head{};
    if (const runtime::Status loaded = dpt_head::load_head(session, a.references, &head); !loaded) return loaded;

    runtime::StageTimer workspace_timer(a.statistics);
    const runtime::Result<dpt_head::Workspace *> workspace =
        dpt_head::session_workspace(session, state->patch_rows, state->patch_columns, kPatchSize, a.position_tables);
    if (!workspace) return std::unexpected(workspace.error());
    workspace_timer.lap(protocol::dpt_head::stat::kWorkspaceMicroseconds);

    for (int frame = 0; frame < state->frames; frame++) {
        const _Float16 * kept[dpt_head::kKeptOutputs];
        for (int k = 0; k < kKeptOutputs; k++) {
            kept[k] = state->kept[k].get() + static_cast<size_t>(frame) * state->patch_tokens * kKeptWidth;
        }
        const runtime::Status ran =
            dpt_head::run_prediction(session, head, *workspace, kept, 1, 2,
                                     a.out + static_cast<size_t>(frame) * height * width * 2, a.statistics);
        if (!ran) return ran;
    }
    call_timer.lap(protocol::dpt_head::stat::kTotalMicroseconds);
    return {};
}

runtime::Status metric_scale(runtime::Session & session, const int32_t * references, float * scale,
                             int32_t * statistics) {
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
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

}  // namespace benzene::models::horizonstream
