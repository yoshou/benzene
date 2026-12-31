#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/kernels/planar_int8.h"
#include "dsp/kernels/w8a8_linear.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {

constexpr int kImgSize = protocol::rtdetrv2::kImageSize;
constexpr int kH1 = 320;
constexpr int kH2 = 160;
constexpr int kH3 = 80;
constexpr int kH4 = 40;
constexpr int kH5 = 20;

constexpr int kRq1 = 80;
constexpr int kRq2 = 40;
constexpr int kRq3 = 20;
constexpr int kRq4 = 10;
constexpr int kRq5 = 5;

constexpr int kT2 = 400;
constexpr int kT3 = 100;
constexpr int kT4 = 25;
constexpr int kT5 = 7;

constexpr size_t kP3ImgBytes = 8 * kT3 * tile::kTileBytes;
constexpr size_t kC3ImgBytes = 32 * kT4 * tile::kTileBytes;
constexpr size_t kL4ImgBytes = 8 * kT4 * tile::kTileBytes;
constexpr size_t kL5ImgBytes = 8 * kT5 * tile::kTileBytes;
constexpr size_t kD4ImgBytes = 8 * kT4 * tile::kTileBytes;
constexpr size_t kMemCbStride = static_cast<size_t>(protocol::rtdetrv2::kMemTiles) * tile::kTileBytes;
constexpr size_t kMemImgBytes = static_cast<size_t>(protocol::rtdetrv2::kMemU8ImgBytes);

inline kernels::planar_int8::ConvRef conv_ref(const LayerWeights & lw) {
    namespace p = protocol::rtdetrv2::sat_conv_part;
    return {lw.part<uint8_t>(p::kWeights), lw.part<uint8_t>(p::kOutputBlocks), lw.part<uint8_t>(p::kAux),
            lw.part<uint8_t>(p::kPadCodes)};
}

inline kernels::w8a8_linear::LinearRef linear_ref(const LayerWeights & lw, int out_dim) {
    namespace p = protocol::rtdetrv2::w8a8_linear_part;
    const float * sb = lw.part<float>(p::kScalesBias);
    return {lw.part<uint8_t>(p::kStream), sb, sb + out_dim, lw.part<float>(p::kInvSmooth)};
}

inline kernels::w8a8_linear::SatLinearRef sat_linear_ref(const LayerWeights & lw) {
    namespace p = protocol::rtdetrv2::sat_linear_part;
    return {lw.part<uint8_t>(p::kWeights), lw.part<uint8_t>(p::kOutputBlocks), lw.part<uint8_t>(p::kAux)};
}

inline kernels::w8a8_linear::I32LinearRef i32_linear_ref(const LayerWeights & lw, int out_dim) {
    namespace p = protocol::rtdetrv2::i32_linear_part;
    const float * sb = lw.part<float>(p::kScalesBias);
    return {lw.part<uint8_t>(p::kStream), sb, sb + out_dim};
}

struct EarlyValues {
    const uint8_t * images = nullptr;
    uint8_t * p3_ddr = nullptr;
    uint8_t * c3_ddr = nullptr;
    int batch = 1;
    const kernels::planar_int8::ConvRef * convs = nullptr;
};

struct AifiValues {
    const uint8_t * c3_ddr = nullptr;
    uint8_t * l4_ddr = nullptr;
    uint8_t * l5_ddr = nullptr;
    int batch = 1;
    const kernels::planar_int8::ConvRef * convs = nullptr;
    kernels::w8a8_linear::LinearRef aifi_lin[protocol::rtdetrv2::kAifiLinears]{};
    const float * aifi_norm1 = nullptr;
    const float * aifi_norm2 = nullptr;
    const _Float16 * aifi_pos = nullptr;
    const float * p5_out_q = nullptr;
};

struct PanValues {
    const uint8_t * l4_ddr = nullptr;
    const uint8_t * p3_ddr = nullptr;
    const uint8_t * l5_ddr = nullptr;
    uint8_t * memory_u8 = nullptr;
    int batch = 1;
    const kernels::planar_int8::ConvRef * convs = nullptr;
};

struct DecLayerParams {
    kernels::w8a8_linear::LinearRef self_qk{};
    kernels::w8a8_linear::LinearRef self_v{};
    kernels::w8a8_linear::LinearRef self_out{};
    kernels::w8a8_linear::SatLinearRef cross_val{};
    kernels::w8a8_linear::LinearRef cross_off_attw{};
    kernels::w8a8_linear::LinearRef cross_out{};
    kernels::w8a8_linear::SatLinearRef ffn_fc1{};
    kernels::w8a8_linear::I32LinearRef ffn_fc2{};
    kernels::w8a8_linear::LinearRef bbox0{};
    kernels::w8a8_linear::LinearRef bbox1{};
    const float * norm1 = nullptr;
    const float * norm2 = nullptr;
    const float * norm3 = nullptr;
    const float * val_dq = nullptr;
    const float * bbox2 = nullptr;
};

struct DecoderValues {
    const uint8_t * memory_u8 = nullptr;
    float * pred_logits = nullptr;
    float * pred_boxes = nullptr;
    int batch = 1;
    kernels::w8a8_linear::I32LinearRef enc_out_lin{};
    kernels::w8a8_linear::LinearRef enc_score_lin{};
    kernels::w8a8_linear::LinearRef enc_bbox0_lin{};
    kernels::w8a8_linear::LinearRef enc_bbox1_lin{};
    const float * enc_norm = nullptr;
    const float * enc_bbox2 = nullptr;
    const float * anchors = nullptr;
    const uint8_t * valid_mask = nullptr;
    const float * qpos0_wt_b = nullptr;
    kernels::w8a8_linear::LinearRef qpos1_lin{};
    kernels::w8a8_linear::LinearRef dec_score5_lin{};
    DecLayerParams layers[protocol::rtdetrv2::kDecoderLayers]{};
};

runtime::Status run_backbone_early(const schedule::GraphUse & use, const EarlyValues & a);
runtime::Status run_backbone_aifi(const schedule::GraphUse & use, const AifiValues & a);
runtime::Status run_encoder_pan(const schedule::GraphUse & use, const PanValues & a);
runtime::Status run_decoder(const schedule::GraphUse & use, const DecoderValues & a);

}
