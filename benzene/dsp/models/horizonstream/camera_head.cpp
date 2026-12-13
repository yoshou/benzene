#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/modules/camera_head.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {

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
                                  .pose = a.pose});
}

}
