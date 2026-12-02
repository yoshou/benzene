#pragma once

#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::dpt_head {

constexpr int kKeptOutputs = 4;
constexpr int kFeatures = 256;
constexpr int kHeadFeatures = 128;

struct HeadWeights {
    LayerWeights parts[protocol::dpt_head::convolution::kCount + 1];
};

runtime::Status load_head(const runtime::Session & session, const int32_t * references, HeadWeights * head);

struct Workspace {
    bool positions;
    int patch_rows;
    int patch_columns;
    int height;
    int width;
    int stride2_rows;
    int stride2_columns;
    runtime::HeapArray<_Float16> normalized;
    runtime::HeapArray<_Float16> project_positions[4];
    runtime::HeapArray<_Float16> projected[4];
    runtime::HeapArray<_Float16> layer1;
    runtime::HeapArray<_Float16> layer2;
    runtime::HeapArray<_Float16> layer4;
    runtime::HeapArray<_Float16> fusion_inputs[4];
    runtime::HeapArray<_Float16> temporary;
    runtime::HeapArray<_Float16> refined;
    runtime::HeapArray<_Float16> fused;
    runtime::HeapArray<_Float16> upsampled;
    runtime::HeapArray<_Float16> fusion_output;
    runtime::HeapArray<_Float16> head_features;
    runtime::HeapArray<_Float16> image_features;
    runtime::HeapArray<float> column_positions;
    runtime::HeapArray<float> row_positions;
};

int position_table_values(int patch_rows, int patch_columns, int patch_size);

runtime::Result<Workspace *> session_workspace(runtime::Session & session, int patch_rows, int patch_columns,
                                               int patch_size, const float * position_tables);

runtime::Status run_trunk(runtime::Session & session, const HeadWeights & head, Workspace * w,
                          const _Float16 * const kept[kKeptOutputs], int first_token, const float * norm_gamma,
                          const float * norm_beta, int32_t * statistics, int token_width = 2048);

runtime::Status upsample_to_image(runtime::Session & session, Workspace * w, bool accumulate);

runtime::Status resample_head_features(runtime::Session & session, Workspace * w, int rows, int columns);

const uint8_t * convolution_weights(const HeadWeights & head, int which);

runtime::Status run_prediction(runtime::Session & session, const HeadWeights & head, Workspace * w,
                               const _Float16 * const kept[kKeptOutputs], int first_token, int channels, float * out,
                               int32_t * statistics);

}
