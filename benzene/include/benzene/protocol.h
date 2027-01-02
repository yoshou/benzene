#pragma once

#include <cstdint>

namespace benzene::protocol {

constexpr int kModelSlots = 16;

constexpr int kFeatureSlots = 2;

constexpr int blob_references(int parts) {
    return 2 + parts;
}

namespace measurement {

constexpr int kCounters = 8;
constexpr int kMaximumSelections = 32;
constexpr int kMaximumSets = 16;
constexpr uint32_t kHighestEvent = 0x3ff;

enum class Resolution : uint64_t {
    kUnresolved = 0,
    kResolved,
    kMalformed,
    kNoPath,
    kAmbiguous,
};

namespace totals_part {
enum : int { kSets = 0, kCounters, kSelections, kUnmeasuredRuns, kCount };
}

namespace selection_part {
enum : int { kResolution = 0, kUnclosed, kInvalid, kDropped, kFirstRuns, kRecords, kCount };
}

namespace record_part {
enum : int { kKey = 0, kSet, kFirst, kIntervals, kNanoseconds, kPcycles, kCount };
}

}

namespace cosmos3_edge {

constexpr int kLlmHidden = 2048;
constexpr int kLlmQkvColumns = 4096;
constexpr int kLlmMlpHidden = 9216;
constexpr int kVisionHidden = 1152;
constexpr int kRopeValuesPerToken = 128;
constexpr int kPatchesPerVisionToken = 4;
constexpr int kMaximumVisionImages = 63;

namespace llm_layer_part {
enum : int {
    kQkvWeights = 0,
    kQkvScales,
    kOutputWeights,
    kOutputScales,
    kFc1Weights,
    kFc1Scales,
    kFc2Weights,
    kFc2Scales,
    kInputNormGamma,
    kOutputInverseScale,
    kPostAttentionNormGamma,
    kFc2InverseScale,
    kCount
};
}

constexpr int kLlmLayerReferences = blob_references(llm_layer_part::kCount);

namespace llm_layer_4bit_part {
enum : int { kQkv = 0, kOutput, kFc1, kFc2, kCount };
}

constexpr int kLlmLayer4BitReferences = blob_references(llm_layer_4bit_part::kCount);

enum class Decode4BitFormat : int32_t {
    kGroup32 = 0,
    kGroup128 = 1,
};

constexpr bool known_decode_4bit_format(int32_t format) {
    return format == static_cast<int32_t>(Decode4BitFormat::kGroup32) ||
           format == static_cast<int32_t>(Decode4BitFormat::kGroup128);
}

constexpr uint64_t decode_4bit_stream_bytes(int columns, int k, Decode4BitFormat format) {
    const uint64_t scale_vectors = static_cast<uint64_t>(format == Decode4BitFormat::kGroup128 ? k / 256 : k / 64);
    return static_cast<uint64_t>(columns / 32) * (static_cast<uint64_t>(k) * 16 + scale_vectors * 128);
}

namespace llm_head_reference {
enum : int { kNormSlot = 0, kNormOffset, kLmHeadSlot, kLmHeadOffset, kScalesSlot, kScalesOffset, kColumns, kCount };
}

namespace vision_layer_part {
enum : int {
    kQkvWeights = 0,
    kQkvScales,
    kQkvBias,
    kOutputWeights,
    kOutputScales,
    kOutputBias,
    kFc1Weights,
    kFc1Scales,
    kFc1Bias,
    kFc2Weights,
    kFc2Scales,
    kFc2Bias,
    kNorm1Gamma,
    kNorm1Beta,
    kOutputInverseScale,
    kNorm2Gamma,
    kNorm2Beta,
    kFc2InverseScale,
    kCount
};
}

constexpr int kVisionLayerReferences = blob_references(vision_layer_part::kCount);

namespace vision_tail_part {
enum : int {
    kPostNormGamma = 0,
    kPostNormBeta,
    kMergerNormGamma,
    kMergerNormBeta,
    kFc1Weights,
    kFc1Scales,
    kFc1Bias,
    kFc2InverseScale,
    kFc2Weights,
    kFc2Scales,
    kFc2Bias,
    kCount
};
}

constexpr int kVisionTailReferences = blob_references(vision_tail_part::kCount);

}

namespace vision_transformer {

namespace block_part {
enum : int {
    kQkvWeights = 0,
    kQkvScales,
    kQkvBias,
    kOutputWeights,
    kOutputScales,
    kOutputBias,
    kFc1Weights,
    kFc1Scales,
    kFc1Bias,
    kFc2Weights,
    kFc2Scales,
    kFc2Bias,
    kNorm1Gamma,
    kNorm1Beta,
    kOutputInverseScale,
    kNorm2Gamma,
    kNorm2Beta,
    kFc2InverseScale,  // fp16, each channel repeated twice for paired GELU rows, once for camera quads
    kQkNorm,
    kCount
};
}

enum class BlockKind : int32_t { kDinov2 = 0, kFrame = 1, kGlobal = 2 };

}

namespace dpt_head {

namespace convolution {
enum : int {
    kProject0 = 0,
    kProject1,
    kProject2,
    kProject3,
    kResize0,
    kResize1,
    kResize3,
    kLayer1Rn,
    kLayer2Rn,
    kLayer3Rn,
    kLayer4Rn,
    kRefine4Unit2Conv1,
    kRefine4Unit2Conv2,
    kRefine4Output,
    kRefine3Unit1Conv1,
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
    kOutputConv1,
    kOutputConv2,
    kCount
};
}

namespace convolution_part {
enum : int { kWeights = 0, kCount };
}

namespace w8a8_convolution_part {
enum : int { kWeights = 0, kScales, kBias, kInverseSmooth, kCount };
}

constexpr bool is_hybrid_fp16_convolution(int index) {
    return index == convolution::kRefine4Output || index == convolution::kRefine3Output ||
           index == convolution::kRefine2Output || index == convolution::kRefine1Output ||
           index == convolution::kOutputConv2;
}

namespace prediction_part {
enum : int { kNormGamma = 0, kNormBeta, kLastConvWeights, kLastConvBias, kCount };
}

constexpr int kPredictionReferences =
    convolution::kCount * blob_references(convolution_part::kCount) + blob_references(prediction_part::kCount);

constexpr int kW8a8PredictionReferences =
    convolution::kCount * blob_references(w8a8_convolution_part::kCount) + blob_references(prediction_part::kCount);

}

namespace camera_head {

constexpr int kHidden = 2048;
constexpr int kPoseValues = 9;
constexpr int kIterations = 4;
constexpr int kTrunkBlocks = 4;

namespace camera_part {
enum : int {
    kTokenNormGamma = 0,
    kTokenNormBeta,
    kPoseEmbedWeightsT,  // [pose value][hidden]
    kPoseEmbedBias,
    kEmptyPoseTokens,
    kModulationWeights,
    kModulationScales,
    kModulationBias,
    kModulationInverseScale,
    kTrunkNormGamma,
    kTrunkNormBeta,
    kPoseBranch1Weights,
    kPoseBranch1Scales,
    kPoseBranch1Bias,
    kPoseBranch2Weights,
    kPoseBranch2Bias,
    kCount
};
}

constexpr int kReferences =
    kTrunkBlocks * blob_references(vision_transformer::block_part::kCount) + blob_references(camera_part::kCount);

}

namespace vggt {

constexpr int kHidden = 1024;
constexpr int kPatchSize = 14;
constexpr int kPatchInputs = 640;
constexpr int kSpecialTokens = 5;
constexpr int kKeptOutputs = 4;
constexpr int kKeptOutputWidth = 2048;

constexpr int kBlockReferences = 3 + vision_transformer::block_part::kCount;

namespace tail_part {
enum : int { kDinov2NormGamma = 0, kDinov2NormBeta, kCameraTokens, kRegisterTokens, kPatchEmbedding, kCount };
}

constexpr int kTailReferences = blob_references(tail_part::kCount);

}

namespace anysplat {

constexpr int kGaussianChannels = 84;
constexpr int kGaussianOutputChannels = 96;
constexpr int kMergerKernel = 7;
constexpr int kMergerStrip = 64;
constexpr int kMergerInputs = kMergerKernel * kMergerStrip;

namespace gaussian_head_part {
enum : int { kNormGamma = 0, kNormBeta, kMergerWeights, kOutputWeights, kPixelValues, kCount };
}

constexpr int kGaussianReferences =
    dpt_head::convolution::kCount * blob_references(dpt_head::convolution_part::kCount) +
    blob_references(gaussian_head_part::kCount);

}

namespace horizonstream {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kPatchSize = 14;
constexpr int kPatchInputs = 640;
constexpr int kDinov2SpecialTokens = 5;
constexpr int kWindow = 10;
constexpr int kPoseTokens = 32;
constexpr int kLayers = 24;
constexpr int kKeptOutputs = 4;
constexpr int kKeptOutputWidth = 2048;
constexpr int kMaximumFrames = kWindow;
constexpr int kTemporalPeriod = 21;

constexpr int kKvCacheFrames = kWindow - 1;
constexpr int kKvCacheLayers = 2 * kLayers;
constexpr int kKvCacheReferences = 2 * kKvCacheLayers;
constexpr uint32_t kv_cache_bytes(int frame_tiles) {
    return static_cast<uint32_t>(kKvCacheFrames) * frame_tiles * kHeads * 2 * 2048 * 2;
}

namespace block_part {
enum : int { kGateWeights = vision_transformer::block_part::kCount, kGateBias, kCount };
}

constexpr int kBlockReferences = blob_references(block_part::kCount);

namespace kda_part {
enum : int {
    kNorm1Gamma = 0,
    kNorm1Beta,
    kQkvWeights,
    kQkvScales,
    kQkvInverseScale,
    kLowRankWeights,
    kDecayWeights,
    kOutputGateWeights,
    kConvolutions,
    kDecayRates,
    kDecayBias,
    kOutputNormGamma,
    kOutputWeights,
    kOutputScales,
    kOutputInverseScale,
    kNorm2Gamma,
    kNorm2Beta,
    kFc1Weights,
    kFc1Scales,
    kFc1Bias,
    kFc2Weights,
    kFc2Scales,
    kFc2Bias,
    kFc2InverseScale,
    kCount
};
}

constexpr int kKdaReferences = blob_references(kda_part::kCount);
constexpr int kKdaLowRankColumns = 160;

namespace tail_part {
enum : int { kDinov2NormGamma = 0, kDinov2NormBeta, kReadoutToken, kPoseTokens, kPatchEmbedding, kCount };
}

constexpr int kTailReferences = blob_references(tail_part::kCount);

namespace metric_part {
enum : int { kWeights1 = 0, kBias1, kWeights2, kBias2, kWeights3, kBias3, kCount };
}

constexpr int kMetricReferences = blob_references(metric_part::kCount);

}

namespace abot_recon {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kPatchSize = 14;
constexpr int kPatchInputs = 640;
constexpr int kDinov2SpecialTokens = 5;
constexpr int kRegisterTokens = 5;
constexpr int kWindow = 12;
constexpr int kLayers = 36;
constexpr int kOutputWidth = 2048;
constexpr int kHeadBlocks = 5;
constexpr int kCameraWidth = 512;
constexpr int kPointChannels = 3;

constexpr int kKvCacheFrames = kWindow - 1;
constexpr int kKvCacheLayers = kLayers / 2;
constexpr int kKvCacheReferences = 2 * kKvCacheLayers;
constexpr uint32_t kv_cache_bytes(int frame_tiles) {
    return static_cast<uint32_t>(kKvCacheFrames) * frame_tiles * kHeads * 2 * 2048 * 2;
}

constexpr int kBlockReferences = blob_references(vision_transformer::block_part::kCount);

namespace head_part {
enum : int {
    kInputWeights = 0,
    kInputScales,
    kInputBias,
    kInputInverseScale,
    kOutputWeights,
    kPredictionWeights,
    kCount
};
}

constexpr int kHeadReferences = kHeadBlocks * kBlockReferences + blob_references(head_part::kCount);

namespace camera_part {
enum : int {
    kDescriptorNormGamma = 0,
    kDescriptorNormBeta,
    kDescriptorWeights1,
    kDescriptorBias1,
    kDescriptorWeights2,
    kDescriptorBias2,
    kPairWeights1,
    kPairBias1,
    kPairWeights2,
    kPairBias2,
    kTranslationWeights,
    kTranslationBias,
    kQuaternionWeights,
    kQuaternionBias,
    kCount
};
}

namespace refiner_part {
enum : int {
    kDescriptorNormGamma = 0,
    kDescriptorNormBeta,
    kDescriptorWeights1,
    kDescriptorBias1,
    kDescriptorWeights2,
    kDescriptorBias2,
    kQueryNormGamma,
    kQueryNormBeta,
    kQueryWeights1,
    kQueryBias1,
    kQueryWeights2,
    kQueryBias2,
    kAttentionQueryWeights,
    kAttentionQueryBias,
    kAttentionKeys,
    kAttentionKeyBias,
    kAttentionValues,
    kAttentionValueBias,
    kAttentionOutputWeights,
    kAttentionOutputBias,
    kFrameNormGamma,
    kFrameNormBeta,
    kCount
};
}

namespace temporal_part {
enum : int {
    kFuseNormGamma = 0,
    kFuseNormBeta,
    kFuseWeights1,
    kFuseBias1,
    kFuseWeights2,
    kFuseBias2,
    kAgeEmbedding,
    kConvolutionWeights,
    kConvolutionBias,
    kGateWeights,
    kGateBias,
    kResidualWeights,
    kResidualBias,
    kCount
};
}

constexpr int kCameraReferences = blob_references(camera_part::kCount) + blob_references(refiner_part::kCount) +
                                  blob_references(temporal_part::kCount);
constexpr int kRefinerTaps = 10;
constexpr float kRefinerMaximumRadians = 2.0f * 3.14159265358979f / 180.0f;
constexpr int kPoseValues = 12;

namespace tail_part {
enum : int { kDinov2NormGamma = 0, kDinov2NormBeta, kRegisterTokens, kPatchEmbedding, kCount };
}

constexpr int kTailReferences = blob_references(tail_part::kCount);

}

namespace superpoint {

constexpr int kDescriptorDimensions = 256;

namespace tensor {
enum : int {
    kConv1a = 0,
    kConv1b,
    kConv2a,
    kConv2b,
    kConv3a,
    kConv3b,
    kConv4a,
    kConv4b,
    kDetectorAndDescriptorA,
    kDetectorB,
    kDescriptorB,
    kConv1aOutput,
    kConv1bOutput,
    kConv2aOutput,
    kConv2bOutput,
    kConv3aOutput,
    kConv3bOutput,
    kConv4aOutput,
    kConv4bOutput,
    kDetectorAndDescriptorAOutput,
    kDetectorBOutput,
    kCount
};
}

constexpr int kReferences = 1 + tensor::kCount;

}

namespace xfeat {

constexpr int kDescriptorDimensions = 64;

namespace tensor {
enum : int {
    kBlock1Layer0 = 0,
    kBlock1Layer1,
    kBlock1Layer2,
    kBlock1Layer3,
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
    kFusionLayer2,
    kHeatmapLayer0,
    kHeatmapLayer1,
    kHeatmapLayer2,
    kKeypointLayer0,
    kKeypointLayer1,
    kKeypointLayer2,
    kKeypointLayer3,
    kBlock1Layer1Output,
    kBlock1Layer2Output,
    kBlock1Layer3Output,
    kBlock2Layer0Output,
    kBlock2Layer1Output,
    kBlock3Layer0Output,
    kBlock3Layer1Output,
    kBlock3Layer2Output,
    kBlock4Layer0Output,
    kBlock4Layer1Output,
    kBlock4Layer2Output,
    kBlock5Layer0Output,
    kBlock5Layer1Output,
    kBlock5Layer2Output,
    kBlock5Layer3Output,
    kFusionLayer0Output,
    kFusionLayer1Output,
    kFusionLayer2Output,
    kHeatmapLayer0Output,
    kHeatmapLayer1Output,
    kHeatmapLayer2Output,
    kKeypointLayer1Output,
    kKeypointLayer2Output,
    kKeypointLayer3Output,
    kBlock1Skip,
    kFusionScales,
    kCount
};
}

constexpr int kReferences = 1 + tensor::kCount;

}

namespace aliked {

constexpr int kDescriptorDimensions = 128;

namespace tensor {
enum : int {
    kBlock1Conv1 = 0,
    kBlock1Conv2,
    kBlock1Conv2Aux,
    kBlock2Conv1,
    kBlock2Conv1Aux,
    kBlock2Conv2,
    kBlock2Conv2Aux,
    kBlock3Conv1Offset,
    kBlock3Conv1OffsetAux,
    kBlock3Conv1,
    kBlock3Conv1Aux,
    kBlock3Conv2Offset,
    kBlock3Conv2OffsetAux,
    kBlock3Conv2,
    kBlock3Conv2Aux,
    kBlock4Conv1Offset,
    kBlock4Conv1OffsetAux,
    kBlock4Conv1,
    kBlock4Conv1Aux,
    kBlock4Conv2Offset,
    kBlock4Conv2OffsetAux,
    kBlock4Conv2,
    kBlock4Conv2Aux,
    kConv1,
    kConv1Aux,
    kConv2,
    kConv2Aux,
    kConv3,
    kConv3Aux,
    kConv4,
    kConv4Aux,
    kScoreHead0Part1,
    kScoreHead0Part2,
    kScoreHead0Part3,
    kScoreHead0Part4,
    kScoreHead2,
    kScoreHead4,
    kScoreHead6,
    kDescriptorOffset0,
    kDescriptorOffset0Aux,
    kDescriptorOffset2,
    kDescriptorFeatures,
    kDescriptorFeaturesAux,
    kDescriptorAggregation,
    kStageConstants,
    kModelConstants,
    kCount
};
}

constexpr int kReferences = 1 + tensor::kCount;

}

namespace lightglue {

enum class Model : int32_t {
    kSuperPoint = 0,
    kXFeat = 1,
    kAliked = 2,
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
constexpr bool token_confidences(Model model) {
    return model != Model::kLoma;
}
constexpr int kMaximumLayers = 9;

namespace part {
enum : int { kQkv = 0, kOutput, kFfn1, kLayerNorm, kFfn2, kCount };
}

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

}

namespace loma {

constexpr int kReferenceStride = blob_references(vision_transformer::block_part::kCount);
constexpr int kDetectorEncoderLayers = 6;
constexpr int kDetectorScales = 4;
constexpr int kDetectorHiddenBlocks = 3;
constexpr int kDescriptorEncoderLayers = 12;
constexpr int kDescriptorScales = 5;
constexpr int kDescriptorHiddenBlocks = 5;
constexpr int kDinov2Blocks = 24;
constexpr int kDescriptorDimensions = 256;
constexpr int kPatchSize = 14;
constexpr int kDinov2PatchInputs = 256;
constexpr int kDinov2Hidden = 1024;

constexpr int refiner_tensors(int hidden_blocks, bool with_context) {
    return 2 + 2 * hidden_blocks + (with_context ? 1 : 0) + 1;
}
namespace refiner_part {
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
}

constexpr int detector_encoder(int layer) {
    return layer;
}
constexpr int detector_refiner(int scale_index) {
    return kDetectorEncoderLayers + scale_index * refiner_tensors(kDetectorHiddenBlocks, true);
}
constexpr int detector_context_quantizer(int scale_index) {
    return detector_refiner(kDetectorScales - 1) + refiner_tensors(kDetectorHiddenBlocks, false) + scale_index - 1;
}
constexpr int kDetectorTensors = detector_context_quantizer(kDetectorScales);

constexpr int descriptor_encoder(int layer) {
    return kDetectorTensors + layer;
}
constexpr int descriptor_refiner(int scale_index) {
    return descriptor_encoder(kDescriptorEncoderLayers) + scale_index * refiner_tensors(kDescriptorHiddenBlocks, true);
}
constexpr int descriptor_context_quantizer(int scale_index) {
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
}
namespace depthwise_part {
enum : int { kPackedFilter = 0, kCount };
}
namespace quantizer_part {
enum : int { kReciprocalScales = 0, kOffsets, kCount };
}
namespace dinov2_tail_part {
enum : int { kNormGamma = 0, kNormBeta, kClassToken, kPatchEmbedding, kCount };
}

}

namespace sam2 {

constexpr int kImageSize = 1024;
constexpr int kGrid = 64;
constexpr int kTokens = kGrid * kGrid;
constexpr int kHidden = 256;
constexpr int kMemoryDimensions = 64;
constexpr int kLowRes = 256;
constexpr int kFeatS0Channels = 32;
constexpr int kFeatS1Channels = 64;
constexpr int kMaskTokens = 4;
constexpr int kMaximumPoints = 15;
constexpr int kMemoryFrames = 7;
constexpr int kPointerFrames = 16;
constexpr int kMaximumConditioningFrames = 8;
constexpr int kMaximumMemories = kMaximumConditioningFrames + kMemoryFrames - 1;
constexpr int kMaximumPointers = kMaximumConditioningFrames + kPointerFrames - 1;
constexpr int kPointerTokens = kHidden / kMemoryDimensions;
constexpr int kMemoryValues = kTokens * kMemoryDimensions;
constexpr float kNoObjectScore = -1024.0f;

constexpr int kHieraBlocks = 16;
constexpr int kHieraPatchGrid = 256;
constexpr int kHieraPatchKernel = 7;
constexpr int kHieraPatchStrip = 32;
constexpr int kHieraPatchInputs = kHieraPatchKernel * kHieraPatchStrip;

namespace hiera_block_part {
enum : int { kNorm1Gamma = 0, kNorm1Beta, kQkv, kShortcut, kOutput, kNorm2Gamma, kNorm2Beta, kFc1, kFc2, kCount };
}

constexpr int kHieraBlockReferences = blob_references(hiera_block_part::kCount);

namespace image_encoder_part {
enum : int { kPixelValues = 0, kPatchEmbedding, kPositions, kLateral3, kLateral2, kFeatS1, kFeatS0, kCount };
}

constexpr int kImageEncoderReferences =
    kHieraBlocks * kHieraBlockReferences + blob_references(image_encoder_part::kCount);

namespace memory_layer_part {
enum : int {
    kNorm1Gamma = 0,
    kNorm1Beta,
    kSelfQkv,
    kSelfOutput,
    kNorm2Gamma,
    kNorm2Beta,
    kCrossQuery,
    kCrossKey,
    kCrossValue,
    kCrossOutput,
    kNorm3Gamma,
    kNorm3Beta,
    kFc1,
    kFc2,
    kCount
};
}

constexpr int kMemoryLayers = 4;

namespace memory_attention_part {
enum : int {
    kNormGamma = 0,
    kNormBeta,
    kRotations,
    kEmbeddingPosition,
    kMemoryPosition,
    kTemporalEncodings,
    kNoMemoryEmbedding,
    kPointerPositionWeights,
    kPointerPositionBias,
    kCount
};
}

constexpr int kMemoryAttentionReferences =
    kMemoryLayers * blob_references(memory_layer_part::kCount) + blob_references(memory_attention_part::kCount);

namespace decoder_layer_part {
enum : int {
    kSelfQuery = 0,
    kSelfKey,
    kSelfValue,
    kSelfOutput,
    kNorm1Gamma,
    kNorm1Beta,
    kTokenQuery,
    kImageKeyQuery,
    kImageValue,
    kTokenOutput,
    kNorm2Gamma,
    kNorm2Beta,
    kFc1,
    kFc2,
    kNorm3Gamma,
    kNorm3Beta,
    kTokenKey,
    kTokenValue,
    kImageOutput,
    kNorm4Gamma,
    kNorm4Beta,
    kCount
};
}

constexpr int kDecoderLayers = 2;

namespace mask_decoder_part {
enum : int {
    kFinalQuery = 0,
    kFinalKey,
    kFinalValue,
    kFinalOutput,
    kFinalNormGamma,
    kFinalNormBeta,
    kTokens,
    kUpscaling1,
    kUpscalingNormGamma,
    kUpscalingNormBeta,
    kUpscaling2,
    kDensePosition,
    kNoMaskEmbedding,
    kPointEmbeddings,
    kNotAPoint,
    kPositionGaussian,
    kMaskDownsample,
    kMaskScaling1,
    kMaskScaling1Norm,
    kMaskScaling2,
    kMaskScaling2Norm,
    kMaskScaling3,
    kCount
};
}

namespace mask_head_part {
enum : int {
    kHypernetwork = 0,
    kIouHead = kHypernetwork + 3 * kMaskTokens,
    kScoreHead = kIouHead + 3,
    kPointerProjection = kScoreHead + 3,
    kNoObjectPointer = kPointerProjection + 3,
    kAntialiasTaps,
    kCount
};
}

constexpr int kMaskDecoderReferences = kDecoderLayers * blob_references(decoder_layer_part::kCount) +
                                       blob_references(mask_decoder_part::kCount) +
                                       blob_references(mask_head_part::kCount);

enum class DecoderPrompt : int32_t {
    kPoints = 0,
    kMask = 1,
};

namespace memory_encoder_part {
enum : int {
    kDownsampler1 = 0,
    kDownsampler1Norm,
    kDownsampler2Weights,
    kDownsampler2Bias,
    kDownsampler2Norm,
    kDownsampler3,
    kDownsampler3Norm,
    kDownsampler4,
    kDownsampler4NormGamma,
    kDownsampler4NormBeta,
    kDownsamplerOutput,
    kPixelProjection,
    kFuser1Depthwise,
    kFuser1DepthwiseParameters,
    kFuser1Pointwise1,
    kFuser1Pointwise2,
    kFuser2Depthwise,
    kFuser2DepthwiseParameters,
    kFuser2Pointwise1,
    kFuser2Pointwise2,
    kOutputProjection,
    kNoObjectSpatial,
    kCount
};
}

constexpr int kMemoryEncoderReferences = blob_references(memory_encoder_part::kCount);

}

namespace romav2 {

constexpr int kPatchSize = 16;
constexpr int kPatchInputs = 768;
constexpr int kSpecialTokens = 5;
constexpr int kDinov3Blocks = 18;
constexpr int kDinov3Hidden = 1024;
constexpr int kFeatureWidth = 2048;
constexpr int kMatcherWidth = 768;
constexpr int kMatcherBlocks = 12;
constexpr int kMatchWidth = 1024;
constexpr int kImageSlots = 2;
constexpr int kMaximumPatchSide = 80;
constexpr int kRopeValues = 64;
constexpr int rope_table_values(int patch_rows, int patch_columns) {
    return (1 + patch_rows + patch_columns) * kRopeValues;
}

constexpr int kBlockReferences = blob_references(vision_transformer::block_part::kCount);

namespace dinov3_tail_part {
enum : int { kNormGamma = 0, kNormBeta, kSpecialTokens, kPatchEmbedding, kCount };
}

constexpr int kFeatureReferences = kDinov3Blocks * kBlockReferences + blob_references(dinov3_tail_part::kCount);

namespace matcher_part {
enum : int {
    kProjectorWeights = 0,
    kProjectorScales,
    kProjectorBias,
    kProjectorInverseScale,
    kNormGamma,
    kNormBeta,
    kOutputWeights,
    kOutputScales,
    kOutputBias,
    kOutputInverseScale,
    kTemperature,
    kCount
};
}

constexpr int kMatchReferences =
    blob_references(matcher_part::kCount) + kMatcherBlocks * kBlockReferences + dpt_head::kPredictionReferences;
constexpr int kCoarseChannels = 3;

constexpr int kImageChannels = 32;
constexpr int kFineConvolutions = 8;
constexpr int kFineChannels[3] = {64, 128, 256};
constexpr int kRefinerScales = 3;
constexpr int kRefinerBlocks = 9;
constexpr int kRefinerHidden[3] = {512, 128, 32};
constexpr int kRefinerProjections[3] = {192, 48, 12};
constexpr int kRefinerRadius[3] = {3, 1, 0};
constexpr int kRefinerDisplacements[3] = {79, 23, 8};
constexpr int kHeadColumns = 32;

namespace convolution_part {
enum : int { kWeights = 0, kCount };
}

namespace depthwise_part {
enum : int { kPackedFilter = 0, kCount };
}

namespace image_part {
enum : int { kPadding = 0, kCount };
}

namespace fine_part {
enum : int { kWeights = 0, kOutput, kCount };
}

constexpr int kFineReferences =
    kFineConvolutions * blob_references(fine_part::kCount) + blob_references(image_part::kCount);

namespace refiner_part {
enum : int { kDisplacementTable = 0, kCorrelationScale, kInputReciprocalScales, kInputOffsets, kCount };
}

constexpr int kRefinerReferences =
    2 * blob_references(convolution_part::kCount) +
    kRefinerBlocks * (blob_references(depthwise_part::kCount) + blob_references(convolution_part::kCount)) +
    blob_references(refiner_part::kCount);
constexpr int kRefineReferences = kRefinerScales * kRefinerReferences;

}

namespace rtdetrv2 {

constexpr int kImageSize = 640;
constexpr int kImageChannels = 3;
constexpr int kImageBytes = kImageSize * kImageSize * kImageChannels;
constexpr int kMaxBatch = 8;

constexpr int kHidden = 256;
constexpr int kHeads = 8;
constexpr int kHeadDim = 32;
constexpr int kFfnDim = 1024;
constexpr int kLevels = 3;
constexpr int kPointsPerLevel = 4;
constexpr int kTotalPoints = kLevels * kPointsPerLevel;
constexpr int kQueries = 300;
constexpr int kClasses = 80;
constexpr int kClassesPad = 96;
constexpr int kDecoderLayers = 6;
constexpr int kAifiTokens = 400;
constexpr int kMemoryTokens = 8400;
constexpr int kMemTiles = 132;
constexpr int kMemU8ImgBytes = 8 * kMemTiles * 2048;

constexpr int kSatConvs = 85;
constexpr int kSatLinears = 12;
constexpr int kI32Linears = 7;
constexpr int kAifiLinears = 5;
constexpr int kDecCommonLinears = 5;
constexpr int kDecLayerLinears = 7;
constexpr int kTotalLinears = kAifiLinears + kDecCommonLinears + kDecoderLayers * kDecLayerLinears;

namespace sat_conv_part {
enum : int { kWeights = 0, kOutputBlocks, kAux, kPadCodes, kCount };
}

namespace sat_linear_part {
enum : int { kWeights = 0, kOutputBlocks, kAux, kCount };
}

namespace i32_linear_part {
enum : int { kStream = 0, kScalesBias, kCount };
}

namespace w8a8_linear_part {
enum : int { kStream = 0, kScalesBias, kInvSmooth, kCount };
}

namespace aifi_meta_part {
enum : int { kNorm1 = 0, kNorm2, kPosEmbed, kP5OutQ, kCount };
}

namespace dec_common_part {
enum : int { kEncNorm = 0, kEncBbox2, kQPos0, kAnchors, kValidMask, kCount };
}

namespace dec_layer_meta_part {
enum : int { kNorm1 = 0, kNorm2, kNorm3, kValDq, kBbox2, kCount };
}

constexpr int kReferences =
    kSatConvs * blob_references(sat_conv_part::kCount) + kSatLinears * blob_references(sat_linear_part::kCount) +
    kI32Linears * blob_references(i32_linear_part::kCount) + kTotalLinears * blob_references(w8a8_linear_part::kCount) +
    blob_references(aifi_meta_part::kCount) + blob_references(dec_common_part::kCount) +
    kDecoderLayers * blob_references(dec_layer_meta_part::kCount);

}

namespace cspnext {

namespace sat_conv_part {
enum : int { kWeights = 0, kOutputBlocks, kAux, kPadCodes, kCount };
}

namespace dw5x5_part {
enum : int { kWeights = 0, kParams, kPadCodes, kCount };
}

namespace add_part {
enum : int { kParams = 0, kCount };
}

namespace ca_part {
enum : int { kFcWeights = 0, kFcBias, kInQ, kOutQ, kCount };
}

}

namespace rtmdet {

constexpr int kImageSize = 640;
constexpr int kImageChannels = 3;
constexpr int kImageBytes = kImageSize * kImageSize * kImageChannels;
constexpr int kMaxBatch = 8;

constexpr int kLevels = 3;
constexpr int kNumAnchors = 8400;
constexpr int kClasses = 1;

constexpr int kSatConvs = 92;
constexpr int kDwConvs = 20;
constexpr int kResAdds = 10;
constexpr int kChannelAttns = 4;

namespace head_out_part {
enum : int { kClsWeights = 0, kClsBias, kRegWeights, kRegBias, kInQ, kCount };
}

constexpr int kReferences =
    kSatConvs * blob_references(cspnext::sat_conv_part::kCount) +
    kDwConvs * blob_references(cspnext::dw5x5_part::kCount) + kResAdds * blob_references(cspnext::add_part::kCount) +
    kChannelAttns * blob_references(cspnext::ca_part::kCount) + blob_references(head_out_part::kCount);

}

namespace rtmpose {

constexpr int kInputH = 384;
constexpr int kInputW = 288;
constexpr int kImageChannels = 3;
constexpr int kImageBytes = kInputH * kInputW * kImageChannels;
constexpr int kMaxBatch = 16;

constexpr int kFeatH = 12;
constexpr int kFeatW = 9;
constexpr int kFeatSpatial = kFeatH * kFeatW;
constexpr int kKeypoints = 133;
constexpr int kKeypointsPad = 160;
constexpr int kHidden = 256;
constexpr int kGauE = 512;
constexpr int kGauS = 128;
constexpr int kSimccX = 576;
constexpr int kSimccY = 768;
constexpr int kSimccXY = kSimccX + kSimccY;

constexpr int kSatConvs = 57;
constexpr int kDwConvs = 18;
constexpr int kResAdds = 15;
constexpr int kChannelAttns = 4;
constexpr int kHeadLinears = 4;

namespace final_conv_part {
enum : int { kWeights = 0, kScalesBias, kPadCodes, kCount };
}

namespace w8a8_linear_part {
enum : int { kStream = 0, kScalesBias, kInvSmooth, kCount };
}

namespace head_meta_part {
enum : int { kScalars = 0, kCount };
}

constexpr int kReferences =
    kSatConvs * blob_references(cspnext::sat_conv_part::kCount) +
    kDwConvs * blob_references(cspnext::dw5x5_part::kCount) + kResAdds * blob_references(cspnext::add_part::kCount) +
    kChannelAttns * blob_references(cspnext::ca_part::kCount) + blob_references(final_conv_part::kCount) +
    kHeadLinears * blob_references(w8a8_linear_part::kCount) + blob_references(head_meta_part::kCount);

}

namespace yolo11m_seg {

constexpr int kImageSize = 640;
constexpr int kImageChannels = 3;
constexpr int kImageBytes = kImageSize * kImageSize * kImageChannels;
constexpr int kMaxBatch = 8;

constexpr int kLevels = 3;
constexpr int kNumAnchors = 8400;
constexpr int kClasses = 80;
constexpr int kClassesPad = 96;
constexpr int kMasks = 32;
constexpr int kProtoSize = 160;
constexpr int kProtoBytes = kMasks * kProtoSize * kProtoSize;
constexpr int kPsaTokens = 400;
constexpr int kPsaHidden = 256;
constexpr int kPsaHeads = 4;
constexpr int kPsaKeyDim = 32;
constexpr int kPsaValDim = 64;
constexpr int kPsaFfnDim = 512;

constexpr int kSatConvs = 111;
constexpr int kFastAdds = 16;
constexpr int kPsaLinears = 4;
constexpr int kHeadI32 = 9;

namespace sat_conv_part {
enum : int { kWeights = 0, kOutputBlocks, kAux, kPadCodes, kCount };
}

namespace add_part {
enum : int { kParams = 0, kCount };
}

namespace w8a8_linear_part {
enum : int { kStream = 0, kScalesBias, kInvSmooth, kCount };
}

namespace psa_meta_part {
enum : int { kInDq = 0, kOutQ, kPeWeights, kPeBias, kCount };
}

namespace i32_conv_part {
enum : int { kStream = 0, kScalesBias, kCount };
}

namespace proto_meta_part {
enum : int { kProtoQ = 0, kCount };
}

constexpr int kReferences =
    kSatConvs * blob_references(sat_conv_part::kCount) + kFastAdds * blob_references(add_part::kCount) +
    kPsaLinears * blob_references(w8a8_linear_part::kCount) + blob_references(psa_meta_part::kCount) +
    kHeadI32 * blob_references(i32_conv_part::kCount) + blob_references(proto_meta_part::kCount);

}

}
