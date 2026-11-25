#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {

// The references, sizes and statistics are protocol::sam2's. The calls run one at a time (a second caller gets
// kBadParameter); they share the session's state: the image encoder's features of the current frame, the memory bank
// (memory features by slot), the last memory attention's conditioned embedding and the last decoded mask.

struct ImageEncoderArguments {
    const int32_t * references = nullptr;  // kImageEncoderReferences: the Hiera blocks, then the image encoder's blob
    const uint8_t * image = nullptr;       // [kImageSize][kImageSize][3] RGB, the predictor's resize of the frame
    // Copies of the features (optional; all or none): the image embedding fp32 [kTokens][kHidden], feat_s0 fp16
    // [256 * 256][kFeatS0Channels] and feat_s1 fp16 [128 * 128][kFeatS1Channels] (rows in raster order).
    float * embedding = nullptr;
    _Float16 * feat_s0 = nullptr;
    _Float16 * feat_s1 = nullptr;
    int32_t * statistics = nullptr;  // image_encoder_stat
};

// Hiera and the FPN neck on a frame: its features stay on the DSP for the other calls.
runtime::Status run_image_encoder(runtime::Session & session, const ImageEncoderArguments & arguments);

// The memory bank of `slots` frame memories (0: freed); its slots are undefined until the memory encoder writes them.
runtime::Status allocate_memory_bank(runtime::Session & session, int slots);

struct MemoryAttentionArguments {
    const int32_t * references = nullptr;  // kMemoryAttentionReferences
    // The spatial memories (at most kMaximumMemories): bank slots and their t_pos (0: a conditioning frame, 1 .. 6: the
    // frame t_pos - 7 before the current one), in the predictor's order.
    const int32_t * memory_slots = nullptr;
    const int32_t * memory_times = nullptr;
    int memories = 0;
    // The object pointers (at most kMaximumPointers): fp32 [pointers][kHidden] and their signed frame distances, in
    // the predictor's order; the distances are divided by distance_scale (t_diff_max).
    const float * pointers = nullptr;
    const int32_t * pointer_distances = nullptr;
    int pointer_count = 0;
    int distance_scale = 1;
    float * conditioned = nullptr;   // optional copy of the conditioned embedding fp32 [kTokens][kHidden]
    int32_t * statistics = nullptr;  // memory_attention_stat
};

// The current frame's embedding conditioned on an object's memories (kept for the mask decoder); without memories (an
// initial conditioning frame) the embedding + no_mem_embed.
runtime::Status run_memory_attention(runtime::Session & session, const MemoryAttentionArguments & arguments);

struct MaskDecoderArguments {
    const int32_t * references = nullptr;  // kMaskDecoderReferences
    protocol::sam2::DecoderPrompt prompt = protocol::sam2::DecoderPrompt::kPoints;
    // kPoints: points [point_count][2] (x, y in model coordinates) and labels (0 negative, 1 positive, 2 / 3 a box's
    // corners; none: a tracked frame); multimask: choose among the multimask outputs (else the single mask).
    const float * points = nullptr;
    const int32_t * labels = nullptr;
    int point_count = 0;
    bool multimask = false;
    const uint8_t * mask = nullptr;  // kMask: [kImageSize][kImageSize] 0 / 1
    // Outputs: the chosen mask's logits fp32 [kLowRes][kLowRes] (kNoObjectScore where the object score is not
    // positive; kMask: the mask's), the IoU estimates [kMaskTokens] (kMask: 1), the chosen mask token, the object
    // score logit (kMask: +-10) and the object pointer [kHidden].
    float * low_res = nullptr;
    float * ious = nullptr;
    int32_t * chosen = nullptr;
    float * object_score = nullptr;
    float * obj_ptr = nullptr;
    int32_t * statistics = nullptr;  // mask_decoder_stat
};

// The prompt encoder and the mask decoder on the conditioned embedding (kPoints) or the image embedding (kMask); the
// chosen mask and object score stay on the DSP for the memory encoder.
runtime::Status run_mask_decoder(runtime::Session & session, const MaskDecoderArguments & arguments);

struct MemoryEncoderArguments {
    const int32_t * references = nullptr;  // kMemoryEncoderReferences
    int slot = 0;                          // the bank slot to write
    _Float16 * features = nullptr;         // optional copy of the slot's features [kTokens][kMemoryDimensions]
    int32_t * statistics = nullptr;        // memory_encoder_stat
};

// The memory of the current frame for the last decoded mask (its logits bilinear to the image size, sigmoid * 20 - 10)
// into a bank slot: the memory features (no_obj_embed_spatial added when the object score is not positive) rounded
// to bf16 as the predictor stores them.
runtime::Status run_memory_encoder(runtime::Session & session, const MemoryEncoderArguments & arguments);

}  // namespace benzene::models::sam2
