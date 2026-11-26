#pragma once

#include <cstdint>
#include <vector>

#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

// DINOv2 ViT-L/14's input on the DSP (VGGT's architecture: VGGT, AnySplat, HorizonStream; Pi3's: ABot-Recon).
constexpr int kDinov2Hidden = 1024;
constexpr int kDinov2PatchSize = 14;
constexpr int kDinov2PatchInputs = 640;  // per patch: 3 x 14 x 14 values, zero-padded
static_assert(kDinov2PatchInputs == protocol::vggt::kPatchInputs &&
              kDinov2PatchInputs == protocol::horizonstream::kPatchInputs &&
              kDinov2PatchInputs == protocol::abot_recon::kPatchInputs);

// DINOv2's inputs of frames [frames][3][height][width] (u8 planes, or fp32 planes of the pixels / 255; height and width
// multiples of the patch size): the patches (ImageNet-normalized pixels, (c, ky, kx) order, zero-padded) in a new
// rpcmem buffer [frames * patches][kDinov2PatchInputs]; the position embedding "<prefix>.pos_embed" (cls, then the
// 37 x 37 grid) resampled to the patch grid as DINOv2's interpolate_pos_encoding does (antialiased bicubic)
// [patches][1024]; the special tokens [5][1024]: "<prefix>.cls_token" + pos[0], the 4 "<prefix>.register_tokens".
// False and a message on failure.
bool dinov2_inputs(const char * model, const ModelTable & table, const char * prefix, const uint8_t * images,
                   int frames, int height, int width, _Float16 ** patches, std::vector<float> * grid_positions,
                   float * special);
bool dinov2_inputs(const char * model, const ModelTable & table, const char * prefix, const float * images, int frames,
                   int height, int width, _Float16 ** patches, std::vector<float> * grid_positions, float * special);

}  // namespace benzene::host
