#pragma once

#include <cstdint>

// What the host and the DSP agree on beyond benzene.idl: the layout of the references (where a call finds its weights
// in the mapped model files), the statistics a call returns, and the sizes both sides use. One namespace per model.
// A call's statistics are zeroed before the call; the DSP adds the times (microseconds) and sets the counts.
namespace benzene::protocol {

// Model files the host maps into a session: slots 0 .. kModelSlots - 1.
constexpr int kModelSlots = 16;

// Features kept on the DSP between an extractor's call and LightGlue's.
constexpr int kFeatureSlots = 2;

// A layer's weights are a blob: parts at 4096-aligned byte offsets. A reference to a blob is {model slot, the blob's
// byte offset in the slot, the parts' byte offsets in the blob in the order of the model's *_part enum}.
constexpr int blob_references(int parts) {
    return 2 + parts;
}

// The stages of a transformer block, microseconds summed over the blocks of a call.
namespace block_stat {
enum : int {
    kNorm1Microseconds = 0,
    kQkvMicroseconds,
    kAttentionMicroseconds,
    kOutputMicroseconds,  // the attention's output projection and the residual
    kNorm2Microseconds,
    kFc1Microseconds,  // with the activation
    kFc2Microseconds,  // with the residual
    kCount
};
}  // namespace block_stat

namespace cosmos3_edge {

constexpr int kLlmHidden = 2048;
constexpr int kVisionHidden = 1152;
constexpr int kRopeValuesPerToken = 128;  // 64 cosines, then 64 sines
constexpr int kPatchesPerVisionToken = 4;
constexpr int kMaximumVisionImages = 63;  // per vision encoder call

// Language model decoder layer
namespace llm_layer_part {
enum : int {
    kQkvWeights = 0,  // fused q | k | v W8A8 stream (4096 columns)
    kQkvScales,       // fp32 column scales
    kOutputWeights,   // o_proj
    kOutputScales,
    kFc1Weights,  // mlp.fc1 (9216 columns)
    kFc1Scales,
    kFc2Weights,  // mlp.fc2
    kFc2Scales,
    kInputNormGamma,          // input_layernorm.weight * inverse scale of qkv, fp32 [2048]
    kOutputInverseScale,      // 1 / scale of o_proj, fp32 [2048]
    kPostAttentionNormGamma,  // post_attention_layernorm.weight * inverse scale of fc1, fp32 [2048]
    kFc2InverseScale,         // 1 / scale of fc2, fp32 [9216]
    kCount
};
}  // namespace llm_layer_part

constexpr int kLlmLayerReferences = blob_references(llm_layer_part::kCount);

// A layer's 4-bit decode weights: gemv Q4_0 streams.
namespace llm_layer_4bit_part {
enum : int { kQkv = 0, kOutput, kFc1, kFc2, kCount };
}  // namespace llm_layer_4bit_part

constexpr int kLlmLayer4BitReferences = blob_references(llm_layer_4bit_part::kCount);

// The decode step's head: the final norm and the lm_head (int8 GEMV stream and its column scales).
namespace llm_head_reference {
enum : int {
    kNormSlot = 0,
    kNormOffset,  // gamma = norm weight * inverse scale of the lm_head
    kLmHeadSlot,
    kLmHeadOffset,
    kScalesSlot,
    kScalesOffset,
    kColumns,  // the vocabulary
    kCount
};
}  // namespace llm_head_reference

// Vision encoder layer
namespace vision_layer_part {
enum : int {
    kQkvWeights = 0,  // fused q | k | v (3456 columns)
    kQkvScales,       // fp32 column scales
    kQkvBias,         // fp32 bias
    kOutputWeights,   // out_proj
    kOutputScales,
    kOutputBias,
    kFc1Weights,  // mlp.fc1, 4304 columns zero-padded to 4320
    kFc1Scales,
    kFc1Bias,
    kFc2Weights,  // mlp.fc2, 4320 inputs (zero-padded)
    kFc2Scales,
    kFc2Bias,
    kNorm1Gamma,          // layer_norm1 weight * inverse scale of qkv, fp32 [1152]
    kNorm1Beta,           // layer_norm1 bias * inverse scale of qkv
    kOutputInverseScale,  // 1 / scale of out_proj [1152]
    kNorm2Gamma,          // layer_norm2 weight * inverse scale of fc1
    kNorm2Beta,
    kFc2InverseScale,  // 1 / scale of fc2 [4320] (0 in the padding)
    kCount
};
}  // namespace vision_layer_part

constexpr int kVisionLayerReferences = blob_references(vision_layer_part::kCount);

// Vision tail: post_layernorm and projector
namespace vision_tail_part {
enum : int {
    kPostNormGamma = 0,  // vision post_layernorm weight [1152]
    kPostNormBeta,       // vision post_layernorm bias [1152]
    kMergerNormGamma,    // merger norm weight tiled 4 times, times the inverse scale of fc1 [4608]
    kMergerNormBeta,
    kFc1Weights,  // linear_fc1 4608 -> 11520
    kFc1Scales,
    kFc1Bias,
    kFc2InverseScale,  // 1 / scale of fc2 [11520]
    kFc2Weights,       // linear_fc2 11520 -> 2048
    kFc2Scales,
    kFc2Bias,
    kCount
};
}  // namespace vision_tail_part

constexpr int kVisionTailReferences = blob_references(vision_tail_part::kCount);

// After the block stages (block_stat)
namespace llm_prefill_stat {
enum : int { kLayersMicroseconds = block_stat::kCount, kCount };
}  // namespace llm_prefill_stat

namespace llm_decode_stat {
enum : int {
    kNormAndQkvMicroseconds = 0,  // summed over the layers
    kRopeAndAppendMicroseconds,   // RoPE and the KV cache append
    kAttentionMicroseconds,
    kOutputMicroseconds,
    kNorm2AndFc1Microseconds,
    kFc2Microseconds,
    kHeadMicroseconds,  // the final norm and the lm_head
    kCount
};
}  // namespace llm_decode_stat

// After the block stages (block_stat)
namespace vision_stat {
enum : int {
    kLayersMicroseconds = block_stat::kCount,
    kTailMicroseconds,
    kWorkspaceMicroseconds,
    kGroupSetupMicroseconds,  // the image groups' layouts and inputs
    kCount
};
}  // namespace vision_stat

}  // namespace cosmos3_edge

// The transformer blocks of DINOv2 ViT-L (VGGT's aggregator and DINOv2 encoder, LoMa's DINOv2) as
// dsp/models/modules/vision_transformer runs them.
namespace vision_transformer {

namespace block_part {
enum : int {
    kQkvWeights = 0,  // fused qkv (3072 columns: q, k, v, each 16 heads x 64)
    kQkvScales,       // fp32 column scales
    kQkvBias,
    kOutputWeights,  // attn.proj; scales and bias times LayerScale ls1
    kOutputScales,
    kOutputBias,
    kFc1Weights,  // mlp.fc1 (4096 columns)
    kFc1Scales,
    kFc1Bias,
    kFc2Weights,  // mlp.fc2; scales and bias times ls2
    kFc2Scales,
    kFc2Bias,
    kNorm1Gamma,  // norm1 weight * inverse scale of qkv [1024]
    kNorm1Beta,
    kOutputInverseScale,  // 1 / scale of proj [1024]
    kNorm2Gamma,          // norm2 weight * inverse scale of fc1
    kNorm2Beta,
    kFc2InverseScale,  // 1 / scale of fc2 [4096]
    kQkNorm,           // q_norm weight, bias, k_norm weight, bias [4][64] (zeros in DINOv2 blocks)
    kCount
};
}  // namespace block_part

enum class BlockKind : int32_t { kDinov2 = 0, kFrame = 1, kGlobal = 2 };

}  // namespace vision_transformer

// The DPT head of VGGT's architecture on the transformer's kept outputs (VGGT's depth and point heads, AnySplat's
// Gaussian head) as dsp/models/modules/dpt_head runs it.
namespace dpt_head {

// The convolutions in run order, one model-file tensor each.
namespace convolution {
enum : int {
    kProject0 = 0,  // projects[k]: 1x1, 2048 -> 256 / 512 / 1024 / 1024
    kProject1,
    kProject2,
    kProject3,
    kResize0,   // resize: ConvTranspose 4x4 stride 4 (256)
    kResize1,   // ConvTranspose 2x2 stride 2 (512)
    kResize3,   // conv 3x3 stride 2
    kLayer1Rn,  // scratch.layer<k>_rn: 3x3 -> 256, no bias
    kLayer2Rn,
    kLayer3Rn,
    kLayer4Rn,
    kRefine4Unit2Conv1,  // refinenet4: resConfUnit2 conv1 / conv2, out_conv (1x1)
    kRefine4Unit2Conv2,
    kRefine4Output,
    kRefine3Unit1Conv1,  // refinenet3: resConfUnit1, resConfUnit2, out_conv
    kRefine3Unit1Conv2,
    kRefine3Unit2Conv1,
    kRefine3Unit2Conv2,
    kRefine3Output,
    kRefine2Unit1Conv1,
    kRefine2Unit1Conv2,
    kRefine2Unit2Conv1,
    kRefine2Unit2Conv2,
    kRefine2Output,
    kRefine1Unit1Conv1,
    kRefine1Unit1Conv2,
    kRefine1Unit2Conv1,
    kRefine1Unit2Conv2,
    kRefine1Output,
    kOutputConv1,  // output_conv1 (3x3 256 -> 128)
    kOutputConv2,  // output_conv2.0 (3x3 128 -> 32; AnySplat's Gaussian head: -> 128)
    kCount
};
}  // namespace convolution

// A convolution's gemm_fp16 weight stream: K = taps x channels, tap-major; a transposed convolution has its columns in
// (tap, channel) order; the bias is in the store blocks.
namespace convolution_part {
enum : int { kWeights = 0, kCount };
}  // namespace convolution_part

namespace stat {
enum : int {
    kProjectsMicroseconds = 0,  // the projects and the resizes
    kLayerRnMicroseconds,
    kRefineNetsMicroseconds,
    kOutputConvolutionsMicroseconds,
    kElementwiseMicroseconds,
    kTotalMicroseconds,
    kWorkspaceMicroseconds,  // the workspace and the position tables
    kCount
};
}  // namespace stat

// A prediction head (VGGT's depth and point heads, HorizonStream's depth head): its blob after the convolutions holds
// the norm weight / bias [2048], output_conv2.2 weight [channels][32] and bias [channels] (fp32).
namespace prediction_part {
enum : int { kNormGamma = 0, kNormBeta, kLastConvWeights, kLastConvBias, kCount };
}  // namespace prediction_part

// Per convolution {slot, offset, convolution_part parts}, then {slot, offset, prediction_part parts}.
constexpr int kPredictionReferences =
    convolution::kCount * blob_references(convolution_part::kCount) + blob_references(prediction_part::kCount);

}  // namespace dpt_head

// The camera head of VGGT's architecture (VGGT's, HorizonStream's) as dsp/models/modules/camera_head runs it: trunk
// blocks of vision_transformer::block_part with 2048 / 8192 dimensions, then its own blob.
namespace camera_head {

constexpr int kHidden = 2048;
constexpr int kPoseValues = 9;  // absT_quaR_FoV
constexpr int kIterations = 4;  // the refinement iterations
constexpr int kTrunkBlocks = 4;

namespace camera_part {
enum : int {
    kTokenNormGamma = 0,  // token_norm weight [2048]
    kTokenNormBeta,       // token_norm bias [2048]
    kPoseEmbedWeights,    // embed_pose [2048][9] (fp32)
    kPoseEmbedBias,
    kEmptyPoseTokens,    // empty_pose_tokens [9]
    kModulationWeights,  // poseLN_modulation.1 (6144 columns: shift, scale, gate)
    kModulationScales,
    kModulationBias,
    kModulationInverseScale,  // its 1 / scale [2048] (times SiLU(embedding) before the GEMM)
    kTrunkNormGamma,          // trunk_norm weight * inverse scale of pose_branch.fc1
    kTrunkNormBeta,
    kPoseBranch1Weights,  // pose_branch.fc1 (1024 columns)
    kPoseBranch1Scales,
    kPoseBranch1Bias,
    kPoseBranch2Weights,  // pose_branch.fc2 [9][1024] (fp32)
    kPoseBranch2Bias,
    kCount
};
}  // namespace camera_part

// Per trunk block {slot, offset, block_part parts}, then {slot, offset, camera_part parts}.
constexpr int kReferences =
    kTrunkBlocks * blob_references(vision_transformer::block_part::kCount) + blob_references(camera_part::kCount);

namespace stat {
enum : int { kMicroseconds = 0, kCount };
}  // namespace stat

}  // namespace camera_head

namespace vggt {

constexpr int kHidden = 1024;
constexpr int kPatchSize = 14;
constexpr int kPatchInputs = 640;       // per patch: 3 x 14 x 14 values, zero-padded
constexpr int kSpecialTokens = 5;       // per frame: the camera token (cls + pos[0]) and the 4 register tokens
constexpr int kKeptOutputs = 4;         // frame / global blocks 4, 11, 17, 23
constexpr int kKeptOutputWidth = 2048;  // a kept output: frame | global block outputs

constexpr int kBlockReferences = 3 + vision_transformer::block_part::kCount;  // slot, offset, kind, parts

// DINOv2 final norm weight / bias [1024], aggregator camera tokens [2][1024], register tokens [2][4][1024], the DINOv2
// patch embedding as an fp16 GEMM weight stream (K = kPatchInputs)
namespace tail_part {
enum : int { kDinov2NormGamma = 0, kDinov2NormBeta, kCameraTokens, kRegisterTokens, kPatchEmbedding, kCount };
}  // namespace tail_part

constexpr int kTailReferences = blob_references(tail_part::kCount);

// After the block stages (block_stat)
namespace transformer_stat {
enum : int {
    kDinov2OutputMicroseconds = block_stat::kCount,  // the final norm of the DINOv2 blocks
    kKeptOutputsMicroseconds,
    kWorkspaceMicroseconds,
    kTotalMicroseconds,
    kEmbeddingMicroseconds,  // the DINOv2 input tokens
    kCount
};
}  // namespace transformer_stat

}  // namespace vggt

// AnySplat: VGGT's transformer, camera head and depth head (namespace vggt, with AnySplat's weights), and its Gaussian
// head: the DPT head (dpt_head) whose output_conv2.0 is a 3x3 128 -> 128 convolution, with the image merger (a 7x7
// 3 -> 128 convolution of the image in [0, 1], ReLU) added to the upsampled features and a 1x1 output convolution.
namespace anysplat {

// Per pixel: the opacity logit, scale (3), rotation (4, x y z w), SH (3 x 25, channel-major), the confidence.
constexpr int kGaussianChannels = 84;
constexpr int kGaussianOutputChannels = 96;  // per pixel in the call's output: kGaussianChannels, then zeros
constexpr int kMergerKernel = 7;
// The merger as a GEMM with a tap per window row: a pixel's strip holds the 3 x 7 image values of its window row
// (channel, column) in [0, 1], zero-padded; the GEMM's K is (window row, strip value).
constexpr int kMergerStrip = 64;
constexpr int kMergerInputs = kMergerKernel * kMergerStrip;

// The Gaussian head's blob after its DPT convolutions
namespace gaussian_head_part {
enum : int {
    kNormGamma = 0,  // norm weight / bias [2048] (fp32)
    kNormBeta,
    kMergerWeights,  // input_merger.0 as the fp16 GEMM stream (K = kMergerInputs, 128 columns)
    kOutputWeights,  // output_conv2.2 as the fp16 GEMM stream (K = 128, kGaussianOutputChannels columns)
    kCount
};
}  // namespace gaussian_head_part

// Per convolution {slot, offset, dpt_head::convolution_part parts}, then {slot, offset, gaussian_head_part parts}.
constexpr int kGaussianReferences =
    dpt_head::convolution::kCount * blob_references(dpt_head::convolution_part::kCount) +
    blob_references(gaussian_head_part::kCount);

// After the DPT head's stages (dpt_head::stat)
namespace gaussian_stat {
enum : int { kMergerMicroseconds = dpt_head::stat::kCount, kCount };  // the strips and the merger GEMM
}  // namespace gaussian_stat

}  // namespace anysplat

// HorizonStream: VGGT's architecture streaming over frames. Per frame the DINOv2 blocks (vision_transformer), then
// kLayers frame / global block pairs with a headwise attention gate and 3D RoPE, whose attention reaches the frames of
// the frame's window (the kWindow - 1 frames before it and itself) through KV caches, and Kimi Delta Attention blocks
// before the global blocks of the kept layers; the camera head (camera_head) on every frame's window pose tokens, the
// depth head (dpt_head) and the metric scale of a chunk.
namespace horizonstream {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kPatchSize = 14;
constexpr int kPatchInputs = 640;        // per patch: 3 x 14 x 14 values, zero-padded
constexpr int kDinov2SpecialTokens = 5;  // DINOv2's cls + pos[0] and 4 register tokens
constexpr int kWindow = 10;              // a frame's window: the kWindow - 1 frames before it and itself
constexpr int kPoseTokens = 32;          // per frame and window slot
constexpr int kLayers = 24;              // frame / global block pairs
constexpr int kKeptOutputs = 4;          // frame / global blocks 4, 11, 17, 23 (the KDA blocks' layers)
constexpr int kKeptOutputWidth = 2048;   // a kept output: frame | global block outputs
constexpr int kMaximumFrames = kWindow;  // per frames call: the first chunk, or later frames one at a time
constexpr int kTemporalPeriod = 21;      // the temporal RoPE positions' period

// The KV caches: per frame / global layer (frame layers 0 .. kLayers - 1, then the global layers) the patch tokens'
// K tiles [kHeads][kKvCacheFrames * frame tiles][2], then V^T tiles [kHeads][2][kKvCacheFrames * frame tiles] (the
// flash attention's layouts, fp16), frame n in slot n % kKvCacheFrames, in rpcmem buffers the host maps into model
// slots; a frames call's references {slot, offset} per layer.
constexpr int kKvCacheFrames = kWindow - 1;
constexpr int kKvCacheLayers = 2 * kLayers;
constexpr int kKvCacheReferences = 2 * kKvCacheLayers;
// The bytes of a layer's cache for frames of frame_tiles key tiles (32 tokens each).
constexpr uint32_t kv_cache_bytes(int frame_tiles) {
    return static_cast<uint32_t>(kKvCacheFrames) * frame_tiles * kHeads * 2 * 2048 * 2;
}

// An aggregator block: vision_transformer::block_part, then the headwise gate gate_proj [16][1024] (times the qkv
// smoothing vector, applied to the mean of norm1's output) and its bias [16].
namespace block_part {
enum : int { kGateWeights = vision_transformer::block_part::kCount, kGateBias, kCount };
}  // namespace block_part

constexpr int kBlockReferences = blob_references(block_part::kCount);

// A Kimi Delta Attention block.
namespace kda_part {
enum : int {
    kNorm1Gamma = 0,  // norm1 weight / bias [1024]
    kNorm1Beta,
    kQkvWeights,  // q_proj | k_proj | v_proj (3072 columns, W8A8), on norm1's output times kQkvInverseScale
    kQkvScales,
    kQkvInverseScale,  // 1 / the SmoothQuant vector of the three projections [1024]
    kLowRankWeights,  // f_proj.0 | g_proj.0 | b_proj as the fp16 GEMM stream (K 1024; 64, 64, 16 columns, zeros to 160)
    kDecayWeights,    // f_proj.1 as the fp16 GEMM stream (K 64, 1024 columns)
    kOutputGateWeights,  // g_proj.1 as the fp16 GEMM stream (K 64, 1024 columns) with its bias
    kConvolutions,       // the q / k / v short convolutions [3][4][1024] (tap-major, tap 3 the current token; fp32)
    kDecayRates,         // exp(A_log) [16]
    kDecayBias,          // dt_bias [1024]
    kOutputNormGamma,    // o_norm weight [64]
    kOutputWeights,      // o_proj (W8A8); scales times LayerScale ls1
    kOutputScales,
    kOutputInverseScale,  // 1 / scale of o_proj [1024]
    kNorm2Gamma,          // norm2 weight * inverse scale of fc1
    kNorm2Beta,
    kFc1Weights,  // mlp.fc1 (4096 columns)
    kFc1Scales,
    kFc1Bias,
    kFc2Weights,  // mlp.fc2; scales and bias times ls2
    kFc2Scales,
    kFc2Bias,
    kFc2InverseScale,  // 1 / scale of fc2 [4096]
    kCount
};
}  // namespace kda_part

constexpr int kKdaReferences = blob_references(kda_part::kCount);
constexpr int kKdaLowRankColumns = 160;

// DINOv2 final norm weight / bias [1024], the metric readout token [1024], the pose tokens [2][32][1024] (0: the
// frame's own window slot, 1: the others), the DINOv2 patch embedding as an fp16 GEMM weight stream (K = kPatchInputs)
namespace tail_part {
enum : int { kDinov2NormGamma = 0, kDinov2NormBeta, kReadoutToken, kPoseTokens, kPatchEmbedding, kCount };
}  // namespace tail_part

constexpr int kTailReferences = blob_references(tail_part::kCount);

// The metric readout head: Linear 2048 -> 256, ReLU, 256 -> 128, ReLU, 128 -> 1 (weights [out][in], fp32)
namespace metric_part {
enum : int { kWeights1 = 0, kBias1, kWeights2, kBias2, kWeights3, kBias3, kCount };
}  // namespace metric_part

constexpr int kMetricReferences = blob_references(metric_part::kCount);

// A frames call's times: the block stages summed over its aggregator blocks (block_stat), then
namespace frames_stat {
enum : int {
    kDinov2Microseconds = block_stat::kCount,  // the DINOv2 input tokens, blocks and final norm
    kGateMicroseconds,                         // the headwise gates
    kKvCacheMicroseconds,                      // the new frames' K / V into the caches
    kKdaMicroseconds,                          // the KDA blocks (with their MLPs)
    kKeptOutputsMicroseconds,
    kWorkspaceMicroseconds,
    kTotalMicroseconds,
    kCount
};
}  // namespace frames_stat

namespace metric_stat {
enum : int { kMicroseconds = 0, kCount };
}  // namespace metric_stat

}  // namespace horizonstream

// ABot-Recon: Pi3's network streaming frame by frame. Per frame the DINOv2 blocks (vision_transformer), then kLayers
// decoder blocks (frame and global blocks alternating) with an elementwise attention output gate, whose global blocks'
// attention reaches the kWindow - 1 frames before the frame through KV caches, with 3D RoPE; then on the decoder's
// output the point, confidence and camera decoders, the point and confidence heads (the frame's local point map and
// its confidence) and the adjacent pose head (the frame's pose relative to the frame before it).
namespace abot_recon {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kPatchSize = 14;
constexpr int kPatchInputs = 640;        // per patch: 3 x 14 x 14 values, zero-padded
constexpr int kDinov2SpecialTokens = 5;  // DINOv2's cls + pos[0] and 4 register tokens
constexpr int kRegisterTokens = 5;       // the decoder's, before a frame's patch tokens
constexpr int kWindow = 12;              // a frame's window: the kWindow - 1 frames before it and itself
constexpr int kLayers = 36;              // decoder blocks: frame blocks (even), global blocks (odd)
constexpr int kOutputWidth = 2048;       // the decoder's output: blocks 34 | 35
constexpr int kHeadBlocks = 5;           // per head decoder
constexpr int kCameraWidth = 512;        // the camera decoder's output
constexpr int kPointChannels = 3;        // the point head's channels per pixel (then the confidence head's 1)

// The KV caches: per global block the frame tokens' K tiles [kHeads][kKvCacheFrames * frame tiles][2], then V^T tiles
// [kHeads][2][kKvCacheFrames * frame tiles] (the flash attention's layouts, fp16, K after QK norm and RoPE), stream
// frame n in slot n % kKvCacheFrames, in rpcmem buffers the host maps into model slots; a frame call's references
// {slot, offset} per global block.
constexpr int kKvCacheFrames = kWindow - 1;
constexpr int kKvCacheLayers = kLayers / 2;
constexpr int kKvCacheReferences = 2 * kKvCacheLayers;
// The bytes of a block's cache for frames of frame_tiles key tiles (32 tokens each).
constexpr uint32_t kv_cache_bytes(int frame_tiles) {
    return static_cast<uint32_t>(kKvCacheFrames) * frame_tiles * kHeads * 2 * 2048 * 2;
}

// A decoder block: vision_transformer::block_part, its qkv stream with a fourth group, the attention output gate's
// gate_proj (4096 columns: q, k, v, gate; the gate's bias 0), on norm1's output times the qkv inverse scale; a global
// block's q / k dims (and QK norm parameters) permuted for the 3D RoPE (python
// benzene.models.abot_recon.device_layout ROPE3D_LANES). A head decoder's blocks: vision_transformer::block_part.
constexpr int kBlockReferences = blob_references(vision_transformer::block_part::kCount);

// A head decoder (point, confidence, camera) besides its blocks: its input projection on the decoder's output
// (projects, 2048 -> 1024, W8A8 on the output's fp16 rows times kInputInverseScale), its output projection (linear_out
// as the fp16 GEMM stream, bias included; 1024 -> 1024, or kCameraWidth), and for the point and confidence decoders the
// head's projection (point_head / conf_head proj as the fp16 GEMM stream, bias included: 1024 -> 14 x 14 x channels,
// zero-padded to whole 32-column blocks).
namespace head_part {
enum : int {
    kInputWeights = 0,
    kInputScales,
    kInputBias,
    kInputInverseScale,  // [2048]
    kOutputWeights,
    kPredictionWeights,  // (empty for the camera decoder)
    kCount
};
}  // namespace head_part

constexpr int kHeadReferences = kHeadBlocks * kBlockReferences + blob_references(head_part::kCount);

// The adjacent pose head (fp32; weights [out][in]) in three blobs: the head's own MLPs, the rotation refiner's
// descriptor, query and attention, its temporal convolution. The refiner's attention of its query over the memory of
// the previous and the current frame's patch tokens t_j runs as per head h scores (K_h^T q_h) . t_j + q_h . key_bias_r
// and the output V_h (sum_j p_j t_j) + sum_r P_r value_bias_r, P_r the attention on role r's tokens: K = W_k W_frame,
// V = W_v W_frame [512][512] (rows: 8 heads x 64), key_bias_r = W_k (b_frame + role_r) + b_k, value_bias_r =
// W_v (b_frame + role_r) + b_v [2][512], of the in_proj's W_q / W_k / W_v, frame_proj's W_frame / b_frame and the
// roles' embeddings role_r.
namespace camera_part {
enum : int {
    kDescriptorNormGamma = 0,  // frame_descriptor: LayerNorm [512], Linear 512 -> 512, ReLU, Linear 512 -> 512, ReLU
    kDescriptorNormBeta,
    kDescriptorWeights1,
    kDescriptorBias1,
    kDescriptorWeights2,
    kDescriptorBias2,
    kPairWeights1,  // pair_mlp: Linear 2048 -> 512, ReLU, Linear 512 -> 512, ReLU
    kPairBias1,
    kPairWeights2,
    kPairBias2,
    kTranslationWeights,  // delta_t_head [3][512]
    kTranslationBias,
    kQuaternionWeights,  // delta_q_head [4][512]
    kQuaternionBias,
    kCount
};
}  // namespace camera_part

namespace refiner_part {
enum : int {
    kDescriptorNormGamma = 0,  // desc_proj: LayerNorm [2048], Linear 2048 -> 512, ReLU, Linear 512 -> 512, ReLU
    kDescriptorNormBeta,
    kDescriptorWeights1,
    kDescriptorBias1,
    kDescriptorWeights2,
    kDescriptorBias2,
    kQueryNormGamma,  // frame_query_proj: as desc_proj
    kQueryNormBeta,
    kQueryWeights1,
    kQueryBias1,
    kQueryWeights2,
    kQueryBias2,
    kAttentionQueryWeights,  // frame_attn in_proj's W_q [512][512] and b_q [512]
    kAttentionQueryBias,
    kAttentionKeys,  // K, key_bias_r, V, value_bias_r (above)
    kAttentionKeyBias,
    kAttentionValues,
    kAttentionValueBias,
    kAttentionOutputWeights,  // frame_attn out_proj [512][512]
    kAttentionOutputBias,
    kFrameNormGamma,  // frame_norm [512]
    kFrameNormBeta,
    kCount
};
}  // namespace refiner_part

namespace temporal_part {
enum : int {
    kFuseNormGamma = 0,  // fuse_proj: LayerNorm [1024], Linear 1024 -> 512, ReLU, Linear 512 -> 512, ReLU
    kFuseNormBeta,
    kFuseWeights1,
    kFuseBias1,
    kFuseWeights2,
    kFuseBias2,
    kAgeEmbedding,        // [10][512] (row a: age a, 0 the current frame)
    kConvolutionWeights,  // conv [512][10] (tap 9 the current frame), bias [512]
    kConvolutionBias,
    kGateWeights,  // gate [512][10], bias [512]
    kGateBias,
    kResidualWeights,  // out [3][512], bias [3]
    kResidualBias,
    kCount
};
}  // namespace temporal_part

// {camera_part blob}, {refiner_part blob}, {temporal_part blob}
constexpr int kCameraReferences = blob_references(camera_part::kCount) + blob_references(refiner_part::kCount) +
                                  blob_references(temporal_part::kCount);
constexpr int kRefinerTaps = 10;  // the rotation refiner's convolution taps (frames)
constexpr float kRefinerMaximumRadians = 2.0f * 3.14159265358979f / 180.0f;
constexpr int kPoseValues = 12;  // a frame's adjacent pose: [R | t] rows (3 x 4)

// DINOv2 final norm weight / bias [1024], the decoder's register tokens [kRegisterTokens][1024], the DINOv2 patch
// embedding as an fp16 GEMM weight stream (K = kPatchInputs)
namespace tail_part {
enum : int { kDinov2NormGamma = 0, kDinov2NormBeta, kRegisterTokens, kPatchEmbedding, kCount };
}  // namespace tail_part

constexpr int kTailReferences = blob_references(tail_part::kCount);

// A frame call's times: the block stages summed over its decoder blocks (block_stat), then
namespace frame_stat {
enum : int {
    kDinov2Microseconds = block_stat::kCount,  // the DINOv2 input tokens, blocks and final norm
    kKvCacheMicroseconds,                      // the frame's K / V into the caches
    kTotalMicroseconds,
    kCount
};
}  // namespace frame_stat

// A head call's times: the block stages of its decoders' blocks (block_stat), then
namespace head_stat {
enum : int {
    kProjectionsMicroseconds = block_stat::kCount,  // the decoders' input and output projections
    kPredictionMicroseconds,  // the point / confidence heads (projection, pixels) or the pose head
    kTotalMicroseconds,
    kCount
};
}  // namespace head_stat

}  // namespace abot_recon

namespace superpoint {

constexpr int kDescriptorDimensions = 256;

// The convolution weight streams in this order.
namespace convolution {
enum : int {
    kConv1a = 0,
    kConv1b,
    kConv2a,
    kConv2b,
    kConv3a,
    kConv3b,
    kConv4a,
    kConv4b,
    kDetectorAndDescriptorA,  // convPa and convDa fused (one 3x3 convolution with both outputs)
    kDetectorB,               // convPb
    kDescriptorB,             // convDb
    kCount
};
}  // namespace convolution

constexpr int kReferences = 1 + convolution::kCount;  // the model slot, the streams' offsets

namespace stat {
enum : int {
    kKeypoints = 0,
    kCandidates = 1,
    kFirstConvolutionMicroseconds = 2,  // conv1a .. conv4b: indices 2 .. 9
    kHeadsMicroseconds = 10,
    kSoftmaxMicroseconds = 11,
    kNmsMicroseconds = 12,
    kKeypointSelectionMicroseconds = 13,
    kDescriptorsMicroseconds = 14,
    kCount = 15
};
}  // namespace stat

}  // namespace superpoint

namespace xfeat {

constexpr int kDescriptorDimensions = 64;

// The tensors in this order. block1's layers are HVX tensors (layouts in dsp/models/xfeat/xfeat.cpp Block1Arguments),
// the others convolution_int8 weight streams.
namespace tensor {
enum : int {
    kBlock1Layer0 = 0,  // 1 -> 4, raw pixels (the image normalization folded in per image)
    kBlock1Layer1,      // 4 -> 8, stride 2
    kBlock1Layer2,      // 8 -> 8
    kBlock1Layer3,      // 8 -> 24, stride 2, plus the skip branch: block2's signed input
    kBlock2Layer0,
    kBlock2Layer1,
    kBlock3Layer0,
    kBlock3Layer1,
    kBlock3Layer2,
    kBlock4Layer0,
    kBlock4Layer1,
    kBlock4Layer2,
    kBlock5Layer0,
    kBlock5Layer1,
    kBlock5Layer2,
    kBlock5Layer3,
    kFusionLayer0,
    kFusionLayer1,
    kFusionLayer2,  // the descriptor map (fp32)
    kHeatmapLayer0,
    kHeatmapLayer1,
    kHeatmapLayer2,   // the reliability logit (fp32)
    kKeypointLayer0,  // over the raw 8 x 8 cells (normalization folded in per image)
    kKeypointLayer1,
    kKeypointLayer2,
    kKeypointLayer3,  // the 65 keypoint logits (fp32)
    // fp32 [4][64]: the fusion's x3, x4, x5 scales relative to its input scale, then the inverse input scale of the
    // heatmap head
    kFusionScales,
    kCount
};
}  // namespace tensor

constexpr int kReferences = 1 + tensor::kCount;  // the model slot, the tensors' offsets

namespace stat {
enum : int {
    kKeypoints = 0,
    kCandidates = 1,
    kImageMeanBits = 2,  // the normalization's fp32 mean and 1 / std as bits
    kImageInverseStdBits = 3,
    kBlock1Microseconds = 4,    // the image statistics and block1 (HVX)
    kBackboneMicroseconds = 5,  // block2 .. block5
    kFusionMicroseconds = 6,    // the fusion's sum and convolutions
    kHeadsMicroseconds = 7,
    kHeatmapMicroseconds = 8,  // softmax, depth to space, reliability
    kNmsMicroseconds = 9,
    kKeypointSelectionMicroseconds = 10,
    kDescriptorsMicroseconds = 11,
    kReliabilityMicroseconds = 12,        // part of kHeatmapMicroseconds
    kCellNormalizationMicroseconds = 13,  // part of kDescriptorsMicroseconds: the descriptor map's cells normalized
    kCount = 14
};
}  // namespace stat

}  // namespace xfeat

namespace aliked {

constexpr int kDescriptorDimensions = 128;

// The tensors in this order.
// - A convolution_int8 layer has its weight stream (K tap-major: k = tap * C + channel) and an auxiliary tensor: a
//   SELU layer's fp32 constants [convolution_int8::kSeluConstantCount][N] (column order) and, for a 3x3 layer, its
//   input's zero points [C] (uint8, the padding codes), after the constants at a 128-byte boundary.
// - An HVX layer (block1.conv1, the score head's 3x3 layers) has one tensor (layouts in dsp/models/aliked/aliked.cpp).
namespace tensor {
enum : int {
    kBlock1Conv1 = 0,  // HVX: 1 -> 16, raw pixels, int16 weights
    kBlock1Conv2,      // 16 -> 16 (input and output padded to 32 channels)
    kBlock1Conv2Aux,
    kBlock2Conv1,  // the 2x2 average of x1 -> 32
    kBlock2Conv1Aux,
    kBlock2Conv2,  // 3x3 over [block2.mid | x1.pool] (64 channels): conv2 and the downsample (centre tap)
    kBlock2Conv2Aux,
    kBlock3Conv1Offset,  // 3x3 -> 18 offsets (fp32 rows of 32)
    kBlock3Conv1OffsetAux,
    kBlock3Conv1,  // 1x1 over the deformable columns (K = 9 x 32, padded to 384)
    kBlock3Conv1Aux,
    kBlock3Conv2Offset,
    kBlock3Conv2OffsetAux,
    kBlock3Conv2,  // 1x1 over [deformable columns (9 x 64) | x2.pool (32)] (K padded to 640)
    kBlock3Conv2Aux,
    kBlock4Conv1Offset,
    kBlock4Conv1OffsetAux,
    kBlock4Conv1,  // K = 9 x 64 (padded to 640)
    kBlock4Conv1Aux,
    kBlock4Conv2Offset,
    kBlock4Conv2OffsetAux,
    kBlock4Conv2,  // K = 9 x 128 + 64 (padded to 1280)
    kBlock4Conv2Aux,
    kConv1,  // 1x1 x1 (32 channels) -> agg1 (32)
    kConv1Aux,
    kConv2,
    kConv2Aux,
    kConv3,
    kConv3Aux,
    kConv4,
    kConv4Aux,
    kScoreHead0Part1,  // 1x1 agg_k -> 8 (fp32 rows; 32 columns)
    kScoreHead0Part2,
    kScoreHead0Part3,
    kScoreHead0Part4,
    kScoreHead2,         // HVX: 3x3 8 -> 4
    kScoreHead4,         // HVX: 3x3 4 -> 4
    kScoreHead6,         // HVX: 3x3 4 -> 1, the logit
    kDescriptorOffset0,  // 1x1 over the 3x3 patches (K = 9 x 128) -> 32
    kDescriptorOffset0Aux,
    kDescriptorOffset2,   // 1x1 32 -> 32 offsets (fp32)
    kDescriptorFeatures,  // sf_conv: 1x1 over the 16 samples' codes (128) -> 128
    kDescriptorFeaturesAux,
    kDescriptorAggregation,  // 1x1 over the 16 samples' features (K = 16 x 128) -> 128 (fp32)
    kStageConstants,         // fp32 vectors of the HVX stages (dsp/models/aliked/aliked.cpp StageConstants)
    kCount
};
}  // namespace tensor

constexpr int kReferences = 1 + tensor::kCount;  // the model slot, the tensors' offsets

// The stages (2 .. 8) sum to the call; the later indices are parts of a stage.
namespace stat {
enum : int {
    kKeypoints = 0,
    kCandidates = 1,              // NMS maxima above the threshold
    kBlock1Microseconds = 2,      // block1 (conv1 on HVX, conv2), conv1 (agg1), score_head.0's part 1
    kBlock2Microseconds = 3,      // the 2x2 average, block2, conv2 (agg2), part 2
    kDeformableMicroseconds = 4,  // the 4x4 averages, blocks 3 and 4, conv3 / conv4, parts 3 / 4
    kScoreHeadMicroseconds = 5,   // the upsampling, the score rows (SELU, 3x3 layers, sigmoid)
    kNmsMicroseconds = 6,
    kKeypointSelectionMicroseconds = 7,  // the candidates, the selection and the soft-argmax
    kDescriptorsMicroseconds = 8,        // the feature map samples and SDDH
    kBlock1Conv1Microseconds = 9,        // (of block1) the HVX layer
    kBlock1Conv2Microseconds = 10,
    kConv1Microseconds = 11,
    kPart1Microseconds = 12,
    kBlock2Conv1Microseconds = 13,  // (of block2)
    kBlock2Conv2Microseconds = 14,
    kBlock3Microseconds = 15,                  // (of blocks 3, 4) the two deformable layers
    kDeformableSamplingMicroseconds = 16,      // their four samplings
    kScoreUpsamplingMicroseconds = 17,         // (of the score head)
    kDescriptorPatchesMicroseconds = 18,       // (of the descriptors) the feature map at the patches, their codes
    kDescriptorSamplesMicroseconds = 19,       // the samples' codes
    kDescriptorConvolutionsMicroseconds = 20,  // the four convolutions
    kCount = 21
};
}  // namespace stat

}  // namespace aliked

namespace lightglue {

enum class Model : int32_t {
    kSuperPoint = 0,  // 9 layers of 256 dimensions, 4 heads
    kXFeat = 1,       // LighterGlue: 6 layers of 96 dimensions, 1 head, descriptors of 64 projected in
    kAliked = 2,      // 9 layers of 256 dimensions, 4 heads, descriptors of 128 projected in
    // LoMa-B's matcher: 9 layers of 256 dimensions, 4 heads, no adaptive inference (no token confidences), keypoints
    // normalized per axis, the assignment without matchability
    kLoma = 3,
};

constexpr bool known_model(int32_t model) {
    return model >= static_cast<int32_t>(Model::kSuperPoint) && model <= static_cast<int32_t>(Model::kLoma);
}

constexpr int layers(Model model) {
    return model == Model::kXFeat ? 6 : 9;
}
constexpr bool input_projection(Model model) {
    return model == Model::kXFeat || model == Model::kAliked;
}
// The weights have token confidences (adaptive inference: depth / width confidence) and their references are set.
constexpr bool token_confidences(Model model) {
    return model != Model::kLoma;
}
constexpr int kMaximumLayers = 9;

namespace part {
enum : int { kQkv = 0, kOutput, kFfn1, kLayerNorm, kFfn2, kCount };
}  // namespace part

// The references: the model slot; per layer and block (self, cross) the part offsets; per layer its assignment head's
// final projection, matchability and (but for the last layer) token confidence; the positional encoding's Wr; for a
// model whose descriptors are projected in, the input projection.
constexpr int block_part_reference(int layer, int block, int which) {
    return 1 + (layer * 2 + block) * part::kCount + which;
}
constexpr int final_projection_reference(int layers, int layer) {
    return 1 + layers * 2 * part::kCount + layer;
}
constexpr int matchability_reference(int layers, int layer) {
    return final_projection_reference(layers, layer) + layers;
}
constexpr int token_confidence_reference(int layers, int layer) {
    return final_projection_reference(layers, layer) + 2 * layers;
}
constexpr int positional_encoding_reference(int layers) {
    return token_confidence_reference(layers, layers - 1);
}
constexpr int input_projection_reference(int layers) {
    return positional_encoding_reference(layers) + 1;
}
constexpr int references(int layers, bool input_projection) {
    return positional_encoding_reference(layers) + 1 + (input_projection ? 1 : 0);
}
constexpr int references(Model model) {
    return references(layers(model), input_projection(model));
}

namespace stat {
enum : int {
    kMatches = 0,
    kSetupMicroseconds = 1,
    kFirstLayerMicroseconds = 2,        // layers: indices 2 .. 10
    kFinalProjectionMicroseconds = 11,  // final projections + similarity
    kAssignmentMicroseconds = 12,
    kQkvGemmMicroseconds = 13,  // summed over the layers
    kAttentionMicroseconds = 14,
    kHvxPassesMicroseconds = 15,
    kLayersRun = 16,
    kFirstLayerTokens = 17,  // tokens (both images) entering each layer: indices 17 .. 25
    kOutputAndFfnMicroseconds = 26,
    kCount = 27
};
}  // namespace stat

}  // namespace lightglue

// The references: per tensor {slot, offset of its blob in the slot, its part offsets} (kReferenceStride int32 each), at
// the indices below. The detector is DaD (VGG-11 encoder, refiners with out.logit), the descriptor DeDoDe-G (VGG-19
// encoder, refiners with out.deltas, DINOv2 blocks in vision_transformer::block_part); the matcher's references are
// LightGlue's.
namespace loma {

constexpr int kReferenceStride = blob_references(vision_transformer::block_part::kCount);  // the most parts: a block
constexpr int kDetectorEncoderLayers = 6;
constexpr int kDetectorScales = 4;
constexpr int kDetectorHiddenBlocks = 3;
constexpr int kDescriptorEncoderLayers = 12;
constexpr int kDescriptorScales = 5;
constexpr int kDescriptorHiddenBlocks = 5;
constexpr int kDinov2Blocks = 24;
constexpr int kDescriptorDimensions = 256;
constexpr int kPatchSize = 14;
constexpr int kDinov2PatchInputs = 256;  // 14 x 14 gray pixels per patch, zero-padded (gemm_fp16: K % 64 == 0)
constexpr int kDinov2Hidden = 1024;

constexpr int refiner_tensors(int hidden_blocks, bool with_context) {
    return 2 + 2 * hidden_blocks + (with_context ? 1 : 0) + 1;
}
namespace refiner_part {  // relative to the refiner's first tensor
constexpr int kBlock1Conv1 = 0;
constexpr int kBlock1Conv2 = 1;
constexpr int depthwise(int block) {
    return 2 + 2 * block;
}
constexpr int pointwise(int block) {
    return 3 + 2 * block;
}
constexpr int context(int hidden_blocks) {
    return 2 + 2 * hidden_blocks;
}
constexpr int deltas(int hidden_blocks, bool with_context) {
    return 2 + 2 * hidden_blocks + (with_context ? 1 : 0);
}
}  // namespace refiner_part

constexpr int detector_encoder(int layer) {
    return layer;
}
constexpr int detector_refiner(int scale_index) {  // 0: scale 8 .. 3: scale 1; every refiner but the last has a context
    return kDetectorEncoderLayers + scale_index * refiner_tensors(kDetectorHiddenBlocks, true);
}
constexpr int detector_context_quantizer(int scale_index) {  // the context entering refiner scale_index (1 .. 3)
    return detector_refiner(kDetectorScales - 1) + refiner_tensors(kDetectorHiddenBlocks, false) + scale_index - 1;
}
constexpr int kDetectorTensors = detector_context_quantizer(kDetectorScales);

constexpr int descriptor_encoder(int layer) {
    return kDetectorTensors + layer;
}
constexpr int descriptor_refiner(int scale_index) {  // 0: scale 14 .. 4: scale 1
    return descriptor_encoder(kDescriptorEncoderLayers) + scale_index * refiner_tensors(kDescriptorHiddenBlocks, true);
}
constexpr int descriptor_context_quantizer(int scale_index) {  // 1 .. 4
    return descriptor_refiner(kDescriptorScales - 1) + refiner_tensors(kDescriptorHiddenBlocks, false) + scale_index -
           1;
}
constexpr int kDinov2OutputQuantizer = descriptor_context_quantizer(kDescriptorScales);
constexpr int dinov2_block(int block) {
    return kDinov2OutputQuantizer + 1 + block;
}
constexpr int kDinov2Tail = dinov2_block(kDinov2Blocks);
constexpr int kTensors = kDinov2Tail + 1;
constexpr int kReferences = kTensors * kReferenceStride;

namespace convolution_part {
enum : int { kWeights = 0, kCount };
}  // namespace convolution_part
namespace depthwise_part {
enum : int { kWeights = 0, kInitial, kMultipliers, kBiases, kZeroPoints, kCount };
}  // namespace depthwise_part
namespace quantizer_part {
enum : int { kReciprocalScales = 0, kOffsets, kCount };
}  // namespace quantizer_part
namespace dinov2_tail_part {
enum : int { kNormGamma = 0, kNormBeta, kClassToken, kPatchEmbedding, kCount };
}  // namespace dinov2_tail_part

namespace stat {
enum : int {
    kKeypoints = 0,
    kDetectorEncoderMicroseconds = 1,  // the VGG-11 convolutions and pools
    kDetectorBlock1Microseconds = 2,   // the refiners' parts, summed over the scales
    kDetectorHiddenMicroseconds = 3,
    kDetectorOutMicroseconds = 4,
    kDetectorContextMicroseconds = 5,  // contexts into the next scale, logits
    kSoftmaxMicroseconds = 6,          // softmax and NMS
    kSelectionMicroseconds = 7,
    kPositionMicroseconds = 8,
    kDescriptorEncoderMicroseconds = 9,  // the VGG-19 convolutions and pools
    kDinov2Microseconds = 10,
    kDescriptorBlock1Microseconds = 11,
    kDescriptorHiddenMicroseconds = 12,
    kDescriptorOutMicroseconds = 13,
    kDescriptorContextMicroseconds = 14,  // contexts, the dense description sums
    kSparseMicroseconds = 15,             // the deltas at the samples' pixels, the descriptions at the keypoints
    kTotalMicroseconds = 16,
    kDetectorDepthwiseMicroseconds = 17,  // part of kDetectorHiddenMicroseconds: the depthwise layers
    kDescriptorDepthwiseMicroseconds = 18,
    kDinov2BlockMicroseconds = 19,  // DINOv2's blocks: block_stat::kCount stages
    kCount = kDinov2BlockMicroseconds + block_stat::kCount
};
}  // namespace stat

}  // namespace loma

// SAM 2.1 Hiera-S (facebook/sam2.1-hiera-small) at 1024 x 1024: the image encoder (Hiera, the FPN neck), the memory
// attention, the prompt encoder with the mask decoder, the memory encoder. The weight streams are gemm_fp16's;
// "rows" are raster-ordered grid positions.
namespace sam2 {

constexpr int kImageSize = 1024;
constexpr int kGrid = 64;               // the image embedding's grid (stride 16)
constexpr int kTokens = kGrid * kGrid;  // 4096
constexpr int kHidden = 256;
constexpr int kMemoryDimensions = 64;          // a memory token
constexpr int kLowRes = 256;                   // the mask logits' grid (stride 4)
constexpr int kFeatS0Channels = 32;            // feat_s0 [256 * 256][32]
constexpr int kFeatS1Channels = 64;            // feat_s1 [128 * 128][64]
constexpr int kMaskTokens = 4;                 // the decoder's mask tokens: token 0 the single mask, 1 .. 3 multimask
constexpr int kMaximumPoints = 15;             // a prompt's points (a box: its two corners), the padding point added
constexpr int kMemoryFrames = 7;               // num_maskmem: t_pos 0 (conditioning frames) .. 6
constexpr int kPointerFrames = 16;             // max_obj_ptrs_in_encoder
constexpr int kMaximumConditioningFrames = 8;  // an object's prompted frames
// A memory attention call's memories: the object's conditioning frames, the previous kMemoryFrames - 1 frames; its
// object pointers: the conditioning frames' up to the current frame, the previous kPointerFrames - 1 frames'.
constexpr int kMaximumMemories = kMaximumConditioningFrames + kMemoryFrames - 1;
constexpr int kMaximumPointers = kMaximumConditioningFrames + kPointerFrames - 1;
constexpr int kPointerTokens = kHidden / kMemoryDimensions;  // tokens per object pointer
constexpr int kMemoryValues = kTokens * kMemoryDimensions;   // a memory slot's features
constexpr float kNoObjectScore = -1024.0f;                   // NO_OBJ_SCORE

// Hiera: 16 blocks in 4 stages (96, 192, 384, 768 dimensions; heads of 96 dimensions); the first block of stages 2 .. 4
// pools its queries (and its shortcut) 2 x 2 within its windows; blocks 7, 10, 13 attend globally.
constexpr int kHieraBlocks = 16;
constexpr int kHieraPatchGrid = 256;  // the patch embedding's grid (stride 4)
constexpr int kHieraPatchKernel = 7;  // the 7 x 7 stride-4 patch embedding
// The patch embedding as a GEMM with a tap per window row: a strip holds the 7 x 3 normalized pixel values of a window
// row in (column, channel) order, zero-padded; K is (window row, strip value).
constexpr int kHieraPatchStrip = 32;
constexpr int kHieraPatchInputs = kHieraPatchKernel * kHieraPatchStrip;

// A Hiera block: its LayerNorms (fp32 [dimensions]) and weight streams.
namespace hiera_block_part {
enum : int {
    kNorm1Gamma = 0,
    kNorm1Beta,
    kQkv,       // attn.qkv: q | k | v, each [heads][96]
    kShortcut,  // proj: the shortcut of a query-pooling block (empty in the others)
    kOutput,    // attn.proj
    kNorm2Gamma,
    kNorm2Beta,
    kFc1,  // mlp.layers.0 (GELU)
    kFc2,  // mlp.layers.1
    kCount
};
}  // namespace hiera_block_part

constexpr int kHieraBlockReferences = blob_references(hiera_block_part::kCount);

// The patch embedding and the FPN neck.
namespace image_encoder_part {
enum : int {
    kPixelValues = 0,  // fp16 [3][256]: per channel the normalized value of each byte (u / 255 - mean) / std
    kPatchEmbedding,   // stream: K kHieraPatchInputs, 96 columns
    kPositions,        // fp32 [256 * 256][96]: pos_embed (bicubic to the grid) + the tiled window embedding
    kLateral3,         // neck.convs.0: 768 -> 256
    kLateral2,         // neck.convs.1: 384 -> 256
    kFeatS1,           // sam_mask_decoder.conv_s1 after neck.convs.2: 192 -> 64
    kFeatS0,           // sam_mask_decoder.conv_s0 after neck.convs.3: 96 -> 32
    kCount
};
}  // namespace image_encoder_part

constexpr int kImageEncoderReferences =
    kHieraBlocks * kHieraBlockReferences + blob_references(image_encoder_part::kCount);

// After the block stages (block_stat, summed over the Hiera blocks; qkv with a pooling block's shortcut projection)
namespace image_encoder_stat {
enum : int {
    kPatchEmbeddingMicroseconds = block_stat::kCount,  // the strips and the patch embedding GEMM
    kPoolingMicroseconds,                              // the queries' and the shortcuts' max-pooling
    kNeckMicroseconds,
    kWorkspaceMicroseconds,  // the workspace and the window layouts
    kTotalMicroseconds,
    kCount
};
}  // namespace image_encoder_stat

// A memory attention layer: LayerNorms fp32 [256], weight streams.
namespace memory_layer_part {
enum : int {
    kNorm1Gamma = 0,
    kNorm1Beta,
    kSelfQkv,  // self_attn q_proj | k_proj | v_proj
    kSelfOutput,
    kNorm2Gamma,
    kNorm2Beta,
    kCrossQuery,
    kCrossKey,    // K 64
    kCrossValue,  // K 64
    kCrossOutput,
    kNorm3Gamma,
    kNorm3Beta,
    kFc1,  // linear1 (ReLU), 2048 columns
    kFc2,  // linear2
    kCount
};
}  // namespace memory_layer_part

constexpr int kMemoryLayers = 4;

// The memory attention's own tensors.
namespace memory_attention_part {
enum : int {
    kNormGamma = 0,  // the final norm, fp32 [256]
    kNormBeta,
    kRotations,               // fp32 [4096][4][2][32]: per position and group of 32 dimension pairs, cos then sin
    kEmbeddingPosition,       // fp32 [4096][256]: the image embedding's position encoding
    kMemoryPosition,          // fp32 [4096][64]: a spatial memory's position encoding
    kTemporalEncodings,       // fp32 [kMemoryFrames][64]: maskmem_tpos_enc
    kNoMemoryEmbedding,       // fp32 [256]: no_mem_embed
    kPointerPositionWeights,  // fp32 [64][256]: obj_ptr_tpos_proj
    kPointerPositionBias,     // fp32 [64]
    kCount
};
}  // namespace memory_attention_part

constexpr int kMemoryAttentionReferences =
    kMemoryLayers * blob_references(memory_layer_part::kCount) + blob_references(memory_attention_part::kCount);

// Summed over the layers
namespace memory_attention_stat {
enum : int {
    kNormsMicroseconds = 0,
    kSelfProjectionsMicroseconds,  // q / k / v and their rotations
    kSelfAttentionMicroseconds,
    kMemoryInputsMicroseconds,      // the memory tokens and their positions (once per call)
    kCrossProjectionsMicroseconds,  // q, the memory's k / v and the rotations
    kCrossAttentionMicroseconds,
    kOutputsMicroseconds,  // both output projections with the residual
    kMlpMicroseconds,
    kTotalMicroseconds,
    kMemoryTokens,  // the keys of the cross-attention
    kCount
};
}  // namespace memory_attention_stat

// A two-way transformer layer of the mask decoder (8 heads; the cross-attentions' internal width 128): the output
// tokens' projections as fp32 matrices [inputs][outputs] followed by their biases (rows of the few tokens: HVX), the
// image tokens' as weight streams (the two that read keys + key_pe fused), LayerNorms fp32 [256].
namespace decoder_layer_part {
enum : int {
    kSelfQuery = 0,  // self_attn q_proj, fp32 [256][256] + [256]
    kSelfKey,
    kSelfValue,
    kSelfOutput,
    kNorm1Gamma,
    kNorm1Beta,
    kTokenQuery,     // cross_attn_token_to_image q_proj, fp32 [256][128] + [128]
    kImageKeyQuery,  // stream: cross_attn_token_to_image k_proj | cross_attn_image_to_token q_proj (256 -> 256)
    kImageValue,     // stream: cross_attn_token_to_image v_proj (256 -> 128)
    kTokenOutput,    // cross_attn_token_to_image out_proj, fp32 [128][256] + [256]
    kNorm2Gamma,
    kNorm2Beta,
    kFc1,  // mlp.layers.0 (ReLU), fp32 [256][2048] + [2048]
    kFc2,  // mlp.layers.1, fp32 [2048][256] + [256]
    kNorm3Gamma,
    kNorm3Beta,
    kTokenKey,     // cross_attn_image_to_token k_proj, fp32 [256][128] + [128]
    kTokenValue,   // cross_attn_image_to_token v_proj, fp32 [256][128] + [128]
    kImageOutput,  // stream: cross_attn_image_to_token out_proj (128 -> 256)
    kNorm4Gamma,
    kNorm4Beta,
    kCount
};
}  // namespace decoder_layer_part

constexpr int kDecoderLayers = 2;

// The mask decoder's final attention and upscaling, and the prompt encoder.
namespace mask_decoder_part {
enum : int {
    kFinalQuery = 0,  // final_attn_token_to_image q_proj, fp32 [256][128] + [128]
    kFinalKey,        // stream (256 -> 128)
    kFinalValue,      // stream (256 -> 128)
    kFinalOutput,     // fp32 [128][256] + [256]
    kFinalNormGamma,
    kFinalNormBeta,
    kTokens,              // fp32 [6][256]: obj_score_token, iou_token, the kMaskTokens mask tokens
    kUpscaling1,          // stream: output_upscaling.0, ConvTranspose 2x2 stride 2 256 -> 64, columns (tap, channel)
    kUpscalingNormGamma,  // output_upscaling.1 (LayerNorm2d [64])
    kUpscalingNormBeta,
    kUpscaling2,        // stream: output_upscaling.3, ConvTranspose 2x2 stride 2 64 -> 32
    kDensePosition,     // fp32 [kTokens][256]: the prompt encoder's dense position encoding (get_dense_pe)
    kNoMaskEmbedding,   // fp32 [256]
    kPointEmbeddings,   // fp32 [4][256]: labels 0 .. 3
    kNotAPoint,         // fp32 [256]
    kPositionGaussian,  // fp32 [2][128]: positional_encoding_gaussian_matrix
    kMaskDownsample,    // fp32 [16] weights, [1] bias: SAM2Base.mask_downsample (conv 4x4 stride 4, 1 -> 1)
    kMaskScaling1,      // fp32 [4][2][2] weights, [4] biases: mask_downscaling.0 (conv 2x2 stride 2, 1 -> 4)
    kMaskScaling1Norm,  // fp32 gamma [4], beta [4] (LayerNorm2d)
    kMaskScaling2,      // fp32 [16][4][2][2] weights, [16] biases (conv 2x2 stride 2, 4 -> 16)
    kMaskScaling2Norm,  // fp32 gamma [16], beta [16]
    kMaskScaling3,      // fp32 [16][256] weights ([inputs][outputs]), [256] biases (conv 1x1, 16 -> 256)
    kCount
};
}  // namespace mask_decoder_part

// The heads on one output token each: per MLP layer (ReLU between) an fp32 matrix [inputs][outputs] (outputs
// zero-padded to a multiple of 32) followed by its biases.
namespace mask_head_part {
enum : int {
    kHypernetwork = 0,  // output_hypernetworks_mlps: mask token m, layer l at kHypernetwork + 3 m + l (256, 256, 32)
    kIouHead = kHypernetwork + 3 * kMaskTokens,  // iou_prediction_head layers (256, 256, 4; sigmoid)
    kScoreHead = kIouHead + 3,                   // pred_obj_score_head layers (256, 256, 1)
    kPointerProjection = kScoreHead + 3,         // obj_ptr_proj layers (256, 256, 256)
    kNoObjectPointer = kPointerProjection + 3,   // fp32 [256]
    kCount
};
}  // namespace mask_head_part

constexpr int kMaskDecoderReferences = kDecoderLayers * blob_references(decoder_layer_part::kCount) +
                                       blob_references(mask_decoder_part::kCount) +
                                       blob_references(mask_head_part::kCount);

// What the mask decoder decodes.
enum class DecoderPrompt : int32_t {
    kPoints = 0,  // points (or none) with the last memory attention's conditioned embedding
    kMask = 1,    // a mask as the output (use_mask_input_as_output_without_sam) with the image embedding
};

// The memory encoder: the mask downsampler's first three convolutions (3x3 stride 2, LayerNorm2d, GELU) as fp32
// weights [outputs][inputs][3][3] followed by their biases with LayerNorm2d gamma | beta, the rest as weight streams;
// the fuser's depthwise convolutions as fp32 [49][256] weights followed by [256] biases.
namespace memory_encoder_part {
enum : int {
    kDownsampler1 = 0,  // mask_downsampler.encoder.0 (1 -> 4)
    kDownsampler1Norm,  // .1
    kDownsampler2,      // .3 (4 -> 16)
    kDownsampler2Norm,
    kDownsampler3,  // .6 (16 -> 64)
    kDownsampler3Norm,
    kDownsampler4,  // stream: .9, 3x3 stride 2 64 -> 256 (K tap-major)
    kDownsampler4NormGamma,
    kDownsampler4NormBeta,
    kDownsamplerOutput,  // stream: .12, 1x1 256 -> 256
    kPixelProjection,    // stream: pix_feat_proj
    kFuser1Depthwise,    // fuser.layers.0.dwconv
    kFuser1NormGamma,
    kFuser1NormBeta,
    kFuser1Pointwise1,  // stream: pwconv1 (GELU), 1024 columns
    kFuser1Pointwise2,  // stream: pwconv2 with the layer scale gamma multiplied in
    kFuser2Depthwise,
    kFuser2NormGamma,
    kFuser2NormBeta,
    kFuser2Pointwise1,
    kFuser2Pointwise2,
    kOutputProjection,  // stream: out_proj (256 -> 64)
    kNoObjectSpatial,   // fp32 [64]: no_obj_embed_spatial
    kCount
};
}  // namespace memory_encoder_part

constexpr int kMemoryEncoderReferences = blob_references(memory_encoder_part::kCount);

namespace memory_encoder_stat {
enum : int {
    kMaskMicroseconds = 0,  // the chosen mask's bilinear upsampling, sigmoid, scale and bias
    kDownsamplerMicroseconds,
    kFuserMicroseconds,   // the pixel projection and the fuser's blocks
    kOutputMicroseconds,  // out_proj, no_obj_embed_spatial, the bf16 rounding into the slot
    kTotalMicroseconds,
    kCount
};
}  // namespace memory_encoder_stat

namespace mask_decoder_stat {
enum : int {
    kPromptMicroseconds = 0,  // the sparse and dense prompt embeddings, the decoder's inputs
    kTokenMicroseconds,       // the output tokens' projections, norms and MLPs
    kImageMicroseconds,       // the image tokens' projections and norms
    kAttentionMicroseconds,
    kUpscalingMicroseconds,
    kHeadsMicroseconds,  // the hypernetworks, masks, IoU and object score, the object pointer
    kTotalMicroseconds,
    kCount
};
}  // namespace mask_decoder_stat

}  // namespace sam2

// RoMa v2 (dsp/models/romav2): one pass A -> B at one resolution. romav2_features: DINOv3 ViT-L/16 on an image, its
// features (blocks 11 and 17 through the final norm) kept in an image slot; romav2_match: the multi-view ViT-B on both
// slots' features, the match embedding and the DPT head -> the coarse warp at a quarter of the resolution.
namespace romav2 {

constexpr int kPatchSize = 16;
constexpr int kPatchInputs = 768;  // per patch: 3 x 16 x 16 normalized pixels in (channel, row, column) order
constexpr int kSpecialTokens = 5;  // DINOv3's cls and 4 storage tokens
constexpr int kDinov3Blocks = 18;  // blocks 0 .. 17: the features are the outputs of 11 and 17, normalized
constexpr int kDinov3Hidden = 1024;
constexpr int kFeatureWidth = 2048;  // a patch's features: block 11 | block 17 (fp16)
constexpr int kMatcherWidth = 768;
constexpr int kMatcherBlocks = 12;  // even ones over both images' tokens, odd ones within each image (with RoPE)
constexpr int kMatchWidth = 1024;   // the matcher's outputs and the match embedding
constexpr int kImageSlots = 2;      // A, B
constexpr int kMaximumPatchSide = 80;
// A RoPE table: per entry the cosines of a head half's 32 lanes, then its sines (-sin for lanes 0 .. 15, +sin for
// 16 .. 31); entry 0 the identity (the special tokens), 1 .. rows the patch rows, rows + 1 .. rows + columns the patch
// columns. The q / k head dimensions are in the device's order (the model file's).
constexpr int kRopeValues = 64;
constexpr int rope_table_values(int patch_rows, int patch_columns) {
    return (1 + patch_rows + patch_columns) * kRopeValues;
}

constexpr int kBlockReferences = blob_references(vision_transformer::block_part::kCount);

// DINOv3's blob after its blocks
namespace dinov3_tail_part {
enum : int {
    kNormGamma = 0,   // the final norm [1024]
    kNormBeta,        //
    kSpecialTokens,   // cls, the storage tokens [5][1024]
    kPatchEmbedding,  // the fp16 GEMM stream (K kPatchInputs) with its bias
    kCount
};
}  // namespace dinov3_tail_part

// Per block {slot, offset, block_part parts}, then {slot, offset, dinov3_tail_part parts}.
constexpr int kFeatureReferences = kDinov3Blocks * kBlockReferences + blob_references(dinov3_tail_part::kCount);

namespace feature_stat {
enum : int {
    kEmbeddingMicroseconds = block_stat::kCount,
    kFeaturesMicroseconds,  // the final norms into the slot
    kWorkspaceMicroseconds,
    kTotalMicroseconds,
    kCount
};
}  // namespace feature_stat

// The matcher's blob besides its blocks
namespace matcher_part {
enum : int {
    kProjectorWeights = 0,   // projector 2048 -> 768 (W8A8)
    kProjectorScales,        //
    kProjectorBias,          //
    kProjectorInverseScale,  // 1 / its smoothing [2048]
    kNormGamma,              // the final norm (eps 1e-6) [768]
    kNormBeta,               //
    kOutputWeights,          // output_projector 768 -> 1024 (W8A8)
    kOutputScales,           //
    kOutputBias,             //
    kOutputInverseScale,     // 1 / its smoothing [768]
    kTemperature,            // the match softmax's temperature [1]
    kCount
};
}  // namespace matcher_part

// {slot, offset, matcher_part parts}, per block {slot, offset, block_part parts}, then the DPT head's
// (dpt_head::kPredictionReferences: its norm [1024], output_conv2.2 [3][32] and bias [3]).
constexpr int kMatchReferences =
    blob_references(matcher_part::kCount) + kMatcherBlocks * kBlockReferences + dpt_head::kPredictionReferences;
constexpr int kCoarseChannels = 3;  // the DPT head's output: the warp (x, y), the overlap logit

namespace match_stat {
enum : int {
    kProjectorMicroseconds = block_stat::kCount,
    kOutputMicroseconds,          // the final norm and output_projector
    kMatchEmbeddingMicroseconds,  // the normalized rows, the attention over B, the DPT's input rows
    kDptMicroseconds,             // the DPT head (dpt_head::stat from kDptStatistics on)
    kWorkspaceMicroseconds,
    kTotalMicroseconds,
    kDptStatistics,
    kCount = kDptStatistics + dpt_head::stat::kCount
};
}  // namespace match_stat

// romav2_fine: VGG19-BN's int8 convolutions on an image into an image slot's fine maps; romav2_refine: the three
// refiners on the slots' fine maps from the coarse warp -> the warp and confidence at the image's resolution.
constexpr int kImageChannels = 32;    // the first convolution's input per pixel: the R, G, B codes, then zeros
constexpr int kFineConvolutions = 8;  // conv1_1 .. conv3_4 (BatchNorm folded, ReLU in their codes)
constexpr int kFineChannels[3] = {64, 128, 256};  // the fine maps at 1, 1/2 and 1/4 (the codes before VGG's pools)
constexpr int kRefinerScales = 3;                 // 4, 2, 1
constexpr int kRefinerBlocks = 9;
constexpr int kRefinerHidden[3] = {512, 128, 32};
constexpr int kRefinerProjections[3] = {192, 48, 12};  // proj's outputs; its rows padded to 192, 64, 32 columns
constexpr int kRefinerRadius[3] = {3, 1, 0};           // the local correlation's (0: none)
constexpr int kRefinerDisplacements[3] = {79, 23, 8};  // the displacement embedding's outputs
constexpr int kHeadColumns = 32;  // the head's rows: the warp's displacement (2), the confidence's deltas (4), zeros

// An int8 convolution's blob: the kernels/convolution_int8.h weight stream with its output constants (python/benzene/
// kernels/convolution_int8.py), K tap-major over the input's channels.
namespace convolution_part {
enum : int { kWeights = 0, kCount };
}  // namespace convolution_part

// A 5 x 5 depthwise layer's blob (kernels/depthwise_int8.h)
namespace depthwise_part {
enum : int { kWeights = 0, kInitial, kMultipliers, kBiases, kZeroPoints, kCount };
}  // namespace depthwise_part

// The fine features' blob besides the convolutions: the image's padding codes (the first convolution's input zero
// points, kImageChannels bytes in a vector's first lanes).
namespace image_part {
enum : int { kPadding = 0, kCount };
}  // namespace image_part

// Per convolution {slot, offset, convolution_part parts}, then {slot, offset, image_part parts}.
constexpr int kFineReferences =
    kFineConvolutions * blob_references(convolution_part::kCount) + blob_references(image_part::kCount);

namespace fine_stat {
enum : int { kConvolutionsMicroseconds = 0, kPoolsMicroseconds, kWorkspaceMicroseconds, kTotalMicroseconds, kCount };
}  // namespace fine_stat

// A refiner's blob besides its convolutions: the displacement embedding (fp32 weights [D][2], bias [D]), the
// blocks' input quantizer (per channel R = 1 / scale and Zq = zero point + 0.5, fp32 [hidden]).
namespace refiner_part {
enum : int { kDisplacementWeights = 0, kDisplacementBias, kInputReciprocalScales, kInputOffsets, kCount };
}  // namespace refiner_part

// Per refiner (scales 4, 2, 1): {proj, then per block depthwise, pointwise, then head} as {slot, offset, parts}
// (depthwise: depthwise_part, the others convolution_part), then {slot, offset, refiner_part parts}.
constexpr int kRefinerReferences =
    2 * blob_references(convolution_part::kCount) +
    kRefinerBlocks * (blob_references(depthwise_part::kCount) + blob_references(convolution_part::kCount)) +
    blob_references(refiner_part::kCount);
constexpr int kRefineReferences = kRefinerScales * kRefinerReferences;

// Per refiner (scale index i) its stages at i * kPerScale + stage, then the call's.
namespace refine_stat {
enum : int {
    kProjectionMicroseconds = 0,  // proj of both maps
    kInputMicroseconds,           // the sampling, the correlation, the displacement embedding, their codes
    kBlocksMicroseconds,
    kDepthwiseMicroseconds,  // (part of the blocks)
    kHeadMicroseconds,       // the head's convolution
    kUpdateMicroseconds,     // the warp and confidence updates
    kResampleMicroseconds,   // the warp and confidence to the scale (the coarse warp's states at the first)
    kPerScale
};
constexpr int kWorkspaceMicroseconds = kRefinerScales * kPerScale;
constexpr int kTotalMicroseconds = kWorkspaceMicroseconds + 1;
constexpr int kCount = kTotalMicroseconds + 1;
}  // namespace refine_stat

}  // namespace romav2

}  // namespace benzene::protocol
