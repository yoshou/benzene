#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/cspnext/graphs.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::rtmdet {

constexpr int kH0 = 640, kW0 = 640;
constexpr int kH1 = 320, kW1 = 320;
constexpr int kH2 = 160, kW2 = 160;
constexpr int kH3 = 80, kW3 = 80;
constexpr int kH4 = 40, kW4 = 40;
constexpr int kH5 = 20, kW5 = 20;

constexpr int kT2 = cspnext::tiles_for_hw(kH2, kW2);
constexpr int kT3 = cspnext::tiles_for_hw(kH3, kW3);
constexpr int kT4 = cspnext::tiles_for_hw(kH4, kW4);
constexpr int kT5 = cspnext::tiles_for_hw(kH5, kW5);

constexpr size_t kS2InImgBytes = 6 * kT3 * cspnext::kTileBytes;
constexpr size_t kC3ImgBytes = 6 * kT3 * cspnext::kTileBytes;
constexpr size_t kS3InImgBytes = 12 * kT4 * cspnext::kTileBytes;
constexpr size_t kC4ImgBytes = 12 * kT4 * cspnext::kTileBytes;
constexpr size_t kC5ImgBytes = 24 * kT5 * cspnext::kTileBytes;
constexpr size_t kRed0ImgBytes = 12 * kT5 * cspnext::kTileBytes;
constexpr size_t kRed1ImgBytes = 6 * kT4 * cspnext::kTileBytes;
constexpr size_t kBu0DownImgBytes = 6 * kT4 * cspnext::kTileBytes;
constexpr size_t kP3ImgBytes = 6 * kT3 * cspnext::kTileBytes;
constexpr size_t kP4ImgBytes = 12 * kT4 * cspnext::kTileBytes;
constexpr size_t kP5ImgBytes = 24 * kT5 * cspnext::kTileBytes;

constexpr cspnext::SiluMode kFastSilu = cspnext::SiluMode::kG16U7;

struct HeadOutRef {
    const float * cls_w;
    const float * cls_b;
    const float * reg_w;
    const float * reg_b;
    const float * in_q;
};

struct BackboneValues {
    int batch = 1;
    const uint8_t * images = nullptr;
    uint8_t * c3_ddr = nullptr;
    uint8_t * c4_ddr = nullptr;
    uint8_t * c5_ddr = nullptr;
    const cspnext::ConvRef * convs = nullptr;
    const cspnext::DwRef * dws = nullptr;
    const cspnext::AddRef * adds = nullptr;
    const cspnext::CaRef * cas = nullptr;
};

struct NeckHeadValues {
    int batch = 1;
    const uint8_t * c3_ddr = nullptr;
    const uint8_t * c4_ddr = nullptr;
    const uint8_t * c5_ddr = nullptr;
    float * cls_out = nullptr;
    float * reg_out = nullptr;
    const cspnext::ConvRef * convs = nullptr;
    const cspnext::DwRef * dws = nullptr;
    const cspnext::AddRef * adds = nullptr;
    const cspnext::CaRef * cas = nullptr;
    HeadOutRef head_out{};
};

runtime::Status run_backbone(const schedule::GraphUse & use, const BackboneValues & a);
runtime::Status run_neck_head(const schedule::GraphUse & use, const NeckHeadValues & a);

}
