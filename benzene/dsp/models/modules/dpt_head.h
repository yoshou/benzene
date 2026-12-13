#pragma once

#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::dpt_head {

constexpr int kKeptOutputs = 4;
constexpr int kPredictionTokenWidth = 2048;

struct HeadWeights {
    LayerWeights parts[protocol::dpt_head::convolution::kCount + 1];
};

runtime::Status load_head(const runtime::Session & session, const int32_t * references, HeadWeights * head);
runtime::Status load_head_w8a8(const runtime::Session & session, const int32_t * references, HeadWeights * head);

int position_table_values(int patch_rows, int patch_columns, int patch_size);

const uint8_t * convolution_weights(const HeadWeights & head, int which);
const uint8_t * w8a8_convolution_weights(const HeadWeights & head, int which);
const float * w8a8_convolution_scales(const HeadWeights & head, int which);
const float * w8a8_convolution_bias(const HeadWeights & head, int which);
const float * w8a8_convolution_inverse_smooth(const HeadWeights & head, int which);

struct PredictionArguments {
    const int32_t * references = nullptr;
    const _Float16 * kept[kKeptOutputs] = {};
    int frames = 0;
    int frame_tokens = 0;
    int first_token = 0;
    int patch_rows = 0;
    int patch_columns = 0;
    int patch_size = 0;
    const float * position_tables = nullptr;
    int channels = 0;
    float * out = nullptr;
};

runtime::Status run_prediction(const schedule::GraphUse & use, const PredictionArguments & arguments);
runtime::Status run_prediction_w8a8(const schedule::GraphUse & use, const PredictionArguments & arguments);

}
