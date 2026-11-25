#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {

// HorizonStream over a stream of frames (protocol::horizonstream), as the checkout's inference runs it: the first chunk
// of kWindow frames (or all of a shorter stream) together, then chunks of the later frames, which depend only on the
// frames before them and run here one frame per call. The references, sizes and statistics are
// protocol::horizonstream's. The calls run one at a time (a second caller gets kBadParameter).
//
// A frame's tokens: the metric readout token, the patch tokens (DINOv2's output), then per window slot w kPoseTokens
// pose tokens. The window: the first chunk's frames (kWindow, or the frames of a shorter stream); a later frame's slot
// w is the frame kWindow - 1 - w frames back (slot kWindow - 1 the frame itself). On the DSP the patch part is padded
// to 32-row tiles (the frame's patch tiles), then the pose rows follow.

// A new stream of frames of patch_rows x patch_columns patches: the KDA states zeroed.
struct StreamArguments {
    int patch_rows = 0;
    int patch_columns = 0;
};
runtime::Status begin_stream(runtime::Session & session, const StreamArguments & arguments);

struct FramesArguments {
    const int32_t * blocks = nullptr;  // kBlockReferences per block: 24 DINOv2 blocks, then the frame / global pairs
    const int32_t * kda = nullptr;     // kKdaReferences per KDA block, the kept layers' order
    const int32_t * tail = nullptr;    // kTailReferences
    // kKvCacheReferences: per layer {slot, offset} of its KV cache (kv_cache_bytes of the frame's patch tiles)
    const int32_t * kv_caches = nullptr;
    const _Float16 * patches = nullptr;      // [frames][patch_rows * patch_columns][kPatchInputs]
    const float * positions = nullptr;       // DINOv2's position embeddings [patch_rows * patch_columns][kHidden]
    const float * special_tokens = nullptr;  // DINOv2's [kDinov2SpecialTokens][kHidden]
    int frames = 0;                          // the first chunk (all of it) or one later frame
    bool first_chunk = false;
    int chunk_frame = 0;  // the first frame's index in its chunk
    int rope_start = 0;   // the chunk's temporal RoPE start (runner.rope_frame_start)
    // fp16 [kKeptOutputs][frames][1 + patch_rows * patch_columns][kKeptOutputWidth], or nullptr: the kept outputs
    _Float16 * kept_outputs = nullptr;
    int32_t * statistics = nullptr;  // frames_stat
};
// The frames through the DINOv2 blocks and the aggregator, the stream's KV caches and KDA states advanced by them. The
// heads' inputs stay on the DSP for the head calls: per frame its kept outputs (patch tokens with the readout token)
// and its window slots' pose tokens (first of each slot, frame | global block 23), and the readout token's sum over
// the chunk so far (a frame with chunk_frame 0 starts it).
runtime::Status run_frames(runtime::Session & session, const FramesArguments & arguments);

// The camera head on the last frames call's frames (camera_head::Arguments of its window pose tokens: a group per
// frame; the first chunk's mask): pose [kIterations][frames][window][kPoseValues].
struct CameraHeadArguments {
    const int32_t * references = nullptr;  // protocol::camera_head::kReferences
    float * pose = nullptr;
    int pose_values = 0;
    int32_t * statistics = nullptr;  // protocol::camera_head::stat
};
runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & arguments);

// The depth head (dpt_head::run_prediction, 2 channels) on the last frames call's frames: out [frames][H][W][2] (depth
// before the chunk's metric scale, confidence).
struct DptHeadArguments {
    const int32_t * references = nullptr;     // protocol::dpt_head::kPredictionReferences
    const float * position_tables = nullptr;  // dpt_head::position_table_values of the patch grid (vggt.h's)
    int position_values = 0;
    float * out = nullptr;
    int out_values = 0;
    int32_t * statistics = nullptr;  // protocol::dpt_head::stat
};
runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & arguments);

// The chunk's metric scale: exp of the metric readout head on the mean of its frames' readout tokens (frame | global
// block 23), as of the frames calls since the chunk's first frame.
runtime::Status metric_scale(runtime::Session & session, const int32_t * references, float * scale,
                             int32_t * statistics);

}  // namespace benzene::models::horizonstream
