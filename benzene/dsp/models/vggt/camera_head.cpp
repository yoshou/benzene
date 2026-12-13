#include <cstddef>

#include "dsp/models/modules/camera_head.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/models/vggt/vggt.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::vggt {

using protocol::vggt::kKeptOutputs;
using protocol::vggt::kKeptOutputWidth;
using vision_transformer::kMaximumFrames;

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const KeptOutputs kept = kept_outputs(session);
    if (kept.outputs[0] == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    if (kept.frames < 1 || kept.frames > kMaximumFrames ||
        arguments.pose_values !=
            protocol::camera_head::kIterations * kept.frames * protocol::camera_head::kPoseValues) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    static_assert(protocol::camera_head::kHidden == kKeptOutputWidth);
    return models::camera_head::run(use,
                                    {.references = arguments.references,
                                     .half_tokens = kept.outputs[kKeptOutputs - 1],
                                     .half_token_stride = static_cast<size_t>(kept.tokens_per_frame) * kKeptOutputWidth,
                                     .groups = 1,
                                     .group_tokens = kept.frames,
                                     .pose = arguments.pose});
}

}
