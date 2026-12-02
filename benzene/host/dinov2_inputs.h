#pragma once

#include <cstdint>
#include <vector>

#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

constexpr int kDinov2Hidden = 1024;
constexpr int kDinov2PatchSize = 14;
constexpr int kDinov2PatchInputs = 640;
static_assert(kDinov2PatchInputs == protocol::vggt::kPatchInputs &&
              kDinov2PatchInputs == protocol::horizonstream::kPatchInputs &&
              kDinov2PatchInputs == protocol::abot_recon::kPatchInputs);

bool dinov2_inputs(const char * model, const ModelTable & table, const char * prefix, const uint8_t * images,
                   int frames, int height, int width, _Float16 ** patches, std::vector<float> * grid_positions,
                   float * special);
bool dinov2_inputs(const char * model, const ModelTable & table, const char * prefix, const float * images, int frames,
                   int height, int width, _Float16 ** patches, std::vector<float> * grid_positions, float * special);

}
