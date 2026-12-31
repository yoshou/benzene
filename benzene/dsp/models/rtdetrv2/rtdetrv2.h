#pragma once

#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {

struct Arguments {
    const int32_t * references;
    const uint8_t * images;
    int batch;
    float * pred_logits;
    float * pred_boxes;
};

struct LoadedModel {
    LayerWeights sat_convs[protocol::rtdetrv2::kSatConvs];
    LayerWeights mem_projs[protocol::rtdetrv2::kMemProjConvs];
    LayerWeights linears[protocol::rtdetrv2::kTotalLinears];
    LayerWeights aifi_meta;
    LayerWeights dec_common;
    LayerWeights dec_meta[protocol::rtdetrv2::kDecoderLayers];
};

// Runs Backbone (PResNet-50-vd) + HybridEncoder (AIFI + CCFF) + decoder.input_proj for `batch` images,
// writing FP16 memory [batch][8400][256] into `memory_fp16` (DDR, 128B aligned).
runtime::Status run_backbone_encoder(runtime::Session & session, const schedule::GraphUse & use,
                                     const LoadedModel & model, const uint8_t * images, int batch,
                                     _Float16 * memory_fp16);

// Runs Query Selection (enc_output/score/top-300/bbox) + 6-layer RTDETRTransformerv2 Decoder for `batch` images
// from `memory_fp16` [batch][8400][256], writing pred_logits [batch][300][80] and pred_boxes [batch][300][4].
runtime::Status run_decoder(runtime::Session & session, const schedule::GraphUse & use, const LoadedModel & model,
                            const _Float16 * memory_fp16, int batch, float * pred_logits, float * pred_boxes);

runtime::Status run(runtime::Session & session, const Arguments & a);

}  // namespace benzene::models::rtdetrv2
