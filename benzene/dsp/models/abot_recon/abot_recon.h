#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {

// ABot-Recon over a stream of frames (protocol::abot_recon), one frame per frame call, as the checkout's streaming
// inference runs it (ABotReconNetwork.inference_stream_iter). The references, sizes and statistics are
// protocol::abot_recon's. The calls run one at a time (a second caller gets kBadParameter).
//
// A frame's tokens: the decoder's register tokens, then the patch tokens (DINOv2's output); on the DSP padded to
// 32-row tiles (the frame's tiles).

// A new stream of frames of patch_rows x patch_columns patches: no frames before its first.
struct StreamArguments {
    int patch_rows = 0;
    int patch_columns = 0;
};
runtime::Status begin_stream(runtime::Session & session, const StreamArguments & arguments);

struct FrameArguments {
    const int32_t * blocks = nullptr;  // kBlockReferences per block: 24 DINOv2 blocks, then the kLayers decoder blocks
    const int32_t * tail = nullptr;    // kTailReferences
    // kKvCacheReferences: per global block {slot, offset} of its KV cache (kv_cache_bytes of the frame's tiles)
    const int32_t * kv_caches = nullptr;
    const _Float16 * patches = nullptr;      // [patch_rows * patch_columns][kPatchInputs]
    const float * positions = nullptr;       // DINOv2's position embeddings [patch_rows * patch_columns][kHidden]
    const float * special_tokens = nullptr;  // DINOv2's [kDinov2SpecialTokens][kHidden]
    // fp16 [kRegisterTokens + patch_rows * patch_columns][kOutputWidth], or nullptr: the decoder's output
    _Float16 * output = nullptr;
    int32_t * statistics = nullptr;  // frame_stat
};
// The stream's next frame through the DINOv2 blocks and the decoder, the KV caches advanced by it. The decoder's
// output stays on the DSP for the head calls.
runtime::Status run_frame(runtime::Session & session, const FrameArguments & arguments);

// The point and confidence decoders and heads on the last frame's decoder output: points [H][W][kPointChannels]
// (x z, y z, z: the local point map, z the depth), confidence [H][W] (sigmoid of the confidence head).
struct PointHeadArguments {
    const int32_t * point = nullptr;       // kHeadReferences: the point decoder and head
    const int32_t * confidence = nullptr;  // kHeadReferences: the confidence decoder and head
    float * points = nullptr;
    int point_values = 0;
    float * confidence_out = nullptr;
    int confidence_values = 0;
    int32_t * statistics = nullptr;  // head_stat
};
runtime::Status run_point_head(runtime::Session & session, const PointHeadArguments & arguments);

// The camera decoder and the adjacent pose head on the last frame's decoder output: pose [kPoseValues], the frame's
// camera-to-camera pose relative to the frame before it ([R | t] rows; the identity for the stream's first frame). The
// pose head runs on every frame in stream order (its state carries the frames before): one call per frame call.
struct CameraHeadArguments {
    const int32_t * decoder = nullptr;  // kHeadReferences
    const int32_t * head = nullptr;     // kCameraReferences: the pose head, its refiner, its temporal part
    float * pose = nullptr;
    int32_t * statistics = nullptr;  // head_stat
};
runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & arguments);

}  // namespace benzene::models::abot_recon
