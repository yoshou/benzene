#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "host/dpt_head.h"
#include "host/files.h"
#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

constexpr int kVggtBlocks = 72;

struct VggtBundle {
    int frames = 0;
    int height = 0;
    int width = 0;
    MallocBuffer<uint8_t> images;
};

bool read_vggt_bundle(const char * directory, VggtBundle * bundle);

struct VggtWeights {
    std::vector<WeightRange> ranges;
    int32_t blocks[kVggtBlocks * protocol::vggt::kBlockReferences];
    int32_t tail[protocol::vggt::kTailReferences];
    int32_t camera[protocol::camera_head::kReferences];
};

bool plan_vggt_weights(const ModelTable & table, const char * model, VggtWeights * weights);

bool plan_vggt_dpt_heads(const ModelTable & table, const char * model, const DptHeadTensors * heads, int count,
                         VggtWeights * weights);

bool load_vggt_weights(const char * model, const ModelTable & table, const VggtBundle & bundle, VggtWeights * weights,
                       _Float16 ** patches, std::vector<float> * grid_positions, float * special);

bool run_vggt_transformer(const char * name, const VggtWeights & weights, const VggtBundle & bundle,
                          const _Float16 * patches, const std::vector<float> & grid_positions, const float * special,
                          _Float16 * kept, size_t kept_values);
bool run_vggt_camera_head(const VggtWeights & weights, int frames, std::vector<float> * pose);
bool run_vggt_dpt_head(const char * head, const int32_t * references, int channels, const std::vector<float> & uv,
                       float * out, size_t values,
                       int references_length = protocol::dpt_head::kPredictionReferences);

}
