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
    LayerWeights sat_linears[protocol::rtdetrv2::kSatLinears];
    LayerWeights i32_linears[protocol::rtdetrv2::kI32Linears];
    LayerWeights linears[protocol::rtdetrv2::kTotalLinears];
    LayerWeights aifi_meta;
    LayerWeights dec_common;
    LayerWeights dec_meta[protocol::rtdetrv2::kDecoderLayers];
};

runtime::Status run_backbone_encoder(runtime::Session & session, const schedule::GraphUse & use,
                                     const LoadedModel & model, const uint8_t * images, int batch, uint8_t * memory_u8);

runtime::Status run_decoder(runtime::Session & session, const schedule::GraphUse & use, const LoadedModel & model,
                            const uint8_t * memory_u8, int batch, float * pred_logits, float * pred_boxes);

runtime::Status run(runtime::Session & session, const Arguments & a);

}
