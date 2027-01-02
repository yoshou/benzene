#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/planar_int8.h"
#include "dsp/kernels/w8a8_linear.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::yolo11m_seg {

using namespace kernels::planar_int8;
namespace w8a8 = kernels::w8a8_linear;

constexpr int kH0 = 640;
constexpr int kW0 = 640;
constexpr int kH1 = 320;
constexpr int kW1 = 320;
constexpr int kH2 = 160;
constexpr int kW2 = 160;
constexpr int kH3 = 80;
constexpr int kW3 = 80;
constexpr int kH4 = 40;
constexpr int kW4 = 40;
constexpr int kH5 = 20;
constexpr int kW5 = 20;

constexpr int kT3 = tiles_for_hw(kH3, kW3);
constexpr int kT4 = tiles_for_hw(kH4, kW4);
constexpr int kT5 = tiles_for_hw(kH5, kW5);

constexpr size_t kP3ImgBytes = 16 * kT3 * kTileBytes;
constexpr size_t kM5ImgBytes = 16 * kT4 * kTileBytes;
constexpr size_t kP4ImgBytes = 16 * kT4 * kTileBytes;
constexpr size_t kP5ImgBytes = 16 * kT5 * kTileBytes;
constexpr size_t kN4ImgBytes = 16 * kT4 * kTileBytes;
constexpr size_t kM17ImgBytes = 8 * kT4 * kTileBytes;

constexpr ActMode kBodyAct = ActMode::kG32U7;

struct PsaMetaRef {
    const float * in_dq = nullptr;
    const float * out_q = nullptr;
    const _Float16 * pe_weights = nullptr;
    const _Float16 * pe_bias = nullptr;
};

struct BackboneValues {
    int batch = 1;
    const uint8_t * images = nullptr;
    uint8_t * p3_ddr = nullptr;
    uint8_t * m5_ddr = nullptr;
    uint8_t * p4_ddr = nullptr;
    uint8_t * p5_ddr = nullptr;
    const ConvRef * convs = nullptr;
    const AddRef * adds = nullptr;
    const w8a8::LinearRef * psa_lins = nullptr;
    PsaMetaRef psa_meta{};
};

struct NeckHeadValues {
    int batch = 1;
    const uint8_t * p3_ddr = nullptr;
    const uint8_t * p4_ddr = nullptr;
    const uint8_t * p5_ddr = nullptr;
    uint8_t * n4_ddr = nullptr;
    uint8_t * m17_ddr = nullptr;
    float * reg_out = nullptr;
    uint16_t * cls_out = nullptr;
    uint16_t * mc_out = nullptr;
    uint8_t * protos_u8_out = nullptr;
    const ConvRef * convs = nullptr;
    const AddRef * adds = nullptr;
    const w8a8::I32LinearRef * head_i32 = nullptr;
};

template <class Root>
struct BatchChunkScope {
    const Root * root;
    int b0;
    int batch;
    const ConvRef * convs;
    const AddRef * adds;
};

template <class Root, int kMaxB>
struct BatchChunkCount {
    static constexpr int count(const Root & v) { return (v.batch + kMaxB - 1) / kMaxB; }
};

template <class Root, int kMaxB>
struct BatchChunkOf {
    static constexpr BatchChunkScope<Root> of(const Root & v, int idx) {
        const int b0 = idx * kMaxB;
        return {&v, b0, std::min(kMaxB, v.batch - b0), v.convs, v.adds};
    }
};

template <class Scope, int kCb, int kTilesImg, int kVtcmCbOff = 0, int kDdrTileOff = 0, int kDdrTilesImg = kTilesImg>
struct ChunkDmaOf {
    static DmaPlanesArgs of(const Scope & v) {
        const size_t img_cb_b = static_cast<size_t>(kTilesImg) * kTileBytes;
        const size_t ddr_cb_b = static_cast<size_t>(kDdrTilesImg) * kTileBytes;
        const size_t ddr_img_b = static_cast<size_t>(kCb) * ddr_cb_b;
        return {static_cast<size_t>(v.b0) * ddr_img_b,
                v.batch,
                kCb,
                img_cb_b,
                static_cast<size_t>(v.batch) * img_cb_b,
                static_cast<size_t>(kVtcmCbOff) * static_cast<size_t>(v.batch) * img_cb_b,
                ddr_cb_b,
                static_cast<size_t>(kDdrTileOff) * kTileBytes,
                ddr_img_b};
    }
};

template <class Scope, int kConvIdx, int kTilesImg, int kSrcCbOff = 0, int kDstCbOff = 0, int kSrcStrideT = kTilesImg,
          int kDstStrideT = kTilesImg, int kSrcTileOff = 0, int kDstTileOff = 0, size_t kWOff = 0, size_t kBOff = 0>
struct Conv1x1Of {
    static Conv1x1Args of(const Scope & v) {
        const size_t src_cb_b = static_cast<size_t>(v.batch * kSrcStrideT) * kTileBytes;
        const size_t dst_cb_b = static_cast<size_t>(v.batch * kDstStrideT) * kTileBytes;
        return {v.convs[kConvIdx],
                v.batch * kTilesImg,
                src_cb_b,
                dst_cb_b,
                static_cast<size_t>(kSrcCbOff) * src_cb_b,
                static_cast<size_t>(kDstCbOff) * dst_cb_b,
                static_cast<size_t>(kSrcTileOff),
                static_cast<size_t>(kDstTileOff),
                kWOff,
                kBOff};
    }
};

template <class Scope, int kConvIdx, int kTilesImg, int kOutCb, size_t kWOff = 0, size_t kBOff = 0,
          int kSrcStrideT = kTilesImg, int kDstStrideT = kTilesImg>
struct Conv1x1StoreOf {
    static Conv1x1StoreArgs of(const Scope & v) {
        const size_t src_cb_b = static_cast<size_t>(v.batch * kSrcStrideT) * kTileBytes;
        const size_t dst_cb_b = static_cast<size_t>(v.batch * kDstStrideT) * kTileBytes;
        const size_t ddr_img_b = static_cast<size_t>(kOutCb * kTilesImg) * kTileBytes;
        Conv1x1StoreArgs a{};
        a.conv = v.convs[kConvIdx];
        a.tiles = v.batch * kTilesImg;
        a.src_cb_bytes = src_cb_b;
        a.dst_cb_bytes = dst_cb_b;
        a.stream_w_off = kWOff;
        a.stream_b_off = kBOff;
        a.batch = v.batch;
        a.tiles_per_img = kTilesImg;
        a.ddr_img_off = static_cast<size_t>(v.b0) * ddr_img_b;
        a.ddr_img_bytes = ddr_img_b;
        return a;
    }
};

template <class Scope, int kConvIdx, int kInH, int kInW, int kStride, int kSrcCbOff = 0, int kDstCbOff = 0,
          int kSrcStrideT = tiles_for_hw(kInH, kInW),
          int kDstStrideT =
              tiles_for_hw((kStride == 2) ? ((kInH + 1) / 2) : kInH, (kStride == 2) ? ((kInW + 1) / 2) : kInW),
          size_t kWOff = 0, size_t kBOff = 0>
struct Conv3x3Of {
    static constexpr int kOutH = (kStride == 2) ? ((kInH + 1) / 2) : kInH;
    static Conv3x3Args of(const Scope & v) {
        const size_t src_img_b = static_cast<size_t>(kSrcStrideT) * kTileBytes;
        const size_t dst_img_b = static_cast<size_t>(kDstStrideT) * kTileBytes;
        const size_t src_cb_b = static_cast<size_t>(v.batch) * src_img_b;
        const size_t dst_cb_b = static_cast<size_t>(v.batch) * dst_img_b;
        return {v.convs[kConvIdx],
                v.batch,
                kOutH,
                0,
                kInH,
                src_cb_b,
                dst_cb_b,
                src_img_b,
                dst_img_b,
                static_cast<size_t>(kSrcCbOff) * src_cb_b,
                static_cast<size_t>(kDstCbOff) * dst_cb_b,
                0,
                kWOff,
                kBOff};
    }
};

template <class Scope, int kAddIdx, int kTilesImg, int kStrideT = kTilesImg, int kSrcCbOff = 0, int kDstCbOff = 0>
struct FastAddOf {
    static AddArgs of(const Scope & v) {
        const size_t cb_b = static_cast<size_t>(v.batch * kStrideT) * kTileBytes;
        return {v.adds[kAddIdx],
                v.batch * kTilesImg,
                cb_b,
                static_cast<size_t>(kSrcCbOff) * cb_b,
                0,
                static_cast<size_t>(kDstCbOff) * cb_b};
    }
};

template <class Scope, int kInH, int kInW, int kDstCbOff = 0>
struct Upsample2xOf {
    static constexpr int kInT = tiles_for_hw(kInH, kInW);
    static constexpr int kOutT = tiles_for_hw(2 * kInH, 2 * kInW);
    static Upsample2xArgs of(const Scope & v) {
        const size_t s_img = static_cast<size_t>(kInT) * kTileBytes;
        const size_t d_img = static_cast<size_t>(kOutT) * kTileBytes;
        return {v.batch, static_cast<size_t>(v.batch) * s_img,
                s_img,   static_cast<size_t>(v.batch) * d_img,
                d_img,   static_cast<size_t>(kDstCbOff) * static_cast<size_t>(v.batch) * d_img,
                0};
    }
};

template <class Scope, int kH, int kW, int kInCb, int kHalfCb, int kOutCb, int kBandH, int kConvBase, int kAddBase,
          class WStream, const auto & kInfo, int kStreamOff, class InT, class Cv1CatT, class C3kCatT, class TmpAT,
          class TmpBT, class OutT, ActMode kAct = kBodyAct, int kStrideT = tiles_for_hw(kH, kW), bool kRunCv1 = true,
          bool kRunCv2 = true>
struct StreamedC3k2Builder {
    static constexpr int kBotCb = kHalfCb / 2;
    static constexpr int kT = tiles_for_hw(kH, kW);

    using StepCv1 = std::conditional_t<
        kRunCv1,
        schedule::Sequence<
            schedule::Serial<DeclareTensors<Scope, Cv1CatT>>,
            schedule::Bound<StreamedConv1x1Pipe<kInCb, 2 * kHalfCb, WStream, kAct, 1, true>,
                            Conv1x1Of<Scope, kConvBase + 0, kT, 0, 0, kStrideT, kStrideT, 0, 0,
                                      kInfo.off[kStreamOff + 0].w_off, kInfo.off[kStreamOff + 0].bias_off>,
                            InT, Cv1CatT>>,
        schedule::Sequence<>>;

    using StepCv2 =
        std::conditional_t<kRunCv2,
                           schedule::Sequence<schedule::Bound<
                               StreamedConv1x1Pipe<3 * kHalfCb, kOutCb, WStream, kAct>,
                               Conv1x1Of<Scope, kConvBase + 8, kT, 0, 0, kStrideT, kStrideT, 0, 0,
                                         kInfo.off[kStreamOff + 8].w_off, kInfo.off[kStreamOff + 8].bias_off>,
                               Cv1CatT, OutT>>,
                           schedule::Sequence<>>;

    using Seq = schedule::Sequence<
        StepCv1, schedule::Serial<DeclareTensors<Scope, C3kCatT>>,
        schedule::Bound<StreamedConv1x1Pipe<kHalfCb, kBotCb, WStream, kAct, 1, true>,
                        Conv1x1Of<Scope, kConvBase + 1, kT, kHalfCb, 0, kStrideT, kStrideT, 0, 0,
                                  kInfo.off[kStreamOff + 1].w_off, kInfo.off[kStreamOff + 1].bias_off>,
                        Cv1CatT, C3kCatT>,
        schedule::Bound<StreamedConv1x1Pipe<kHalfCb, kBotCb, WStream, kAct, 1, true>,
                        Conv1x1Of<Scope, kConvBase + 2, kT, kHalfCb, kBotCb, kStrideT, kStrideT, 0, 0,
                                  kInfo.off[kStreamOff + 2].w_off, kInfo.off[kStreamOff + 2].bias_off>,
                        Cv1CatT, C3kCatT>,
        schedule::Bound<
            StreamedConv3x3SinglePipe<kH, kW, kBotCb, kBotCb, WStream, kAct, PadMode::kQuad128, false, kBandH>,
            Conv3x3Of<Scope, kConvBase + 3, kH, kW, 1, 0, 0, kStrideT, kStrideT, kInfo.off[kStreamOff + 3].w_off,
                      kInfo.off[kStreamOff + 3].bias_off>,
            C3kCatT, TmpAT>,
        schedule::Bound<
            StreamedConv3x3SinglePipe<kH, kW, kBotCb, kBotCb, WStream, kAct, PadMode::kQuad128, false, kBandH>,
            Conv3x3Of<Scope, kConvBase + 4, kH, kW, 1, 0, 0, kStrideT, kStrideT, kInfo.off[kStreamOff + 4].w_off,
                      kInfo.off[kStreamOff + 4].bias_off>,
            TmpAT, TmpBT>,
        schedule::Bound<FastAddPipe<kBotCb, true, true>, FastAddOf<Scope, kAddBase + 0, kT, kStrideT>, TmpBT, C3kCatT>,
        schedule::Bound<
            StreamedConv3x3SinglePipe<kH, kW, kBotCb, kBotCb, WStream, kAct, PadMode::kQuad128, false, kBandH>,
            Conv3x3Of<Scope, kConvBase + 5, kH, kW, 1, 0, 0, kStrideT, kStrideT, kInfo.off[kStreamOff + 5].w_off,
                      kInfo.off[kStreamOff + 5].bias_off>,
            C3kCatT, TmpAT>,
        schedule::Bound<
            StreamedConv3x3SinglePipe<kH, kW, kBotCb, kBotCb, WStream, kAct, PadMode::kQuad128, false, kBandH>,
            Conv3x3Of<Scope, kConvBase + 6, kH, kW, 1, 0, 0, kStrideT, kStrideT, kInfo.off[kStreamOff + 6].w_off,
                      kInfo.off[kStreamOff + 6].bias_off>,
            TmpAT, TmpBT>,
        schedule::Bound<FastAddPipe<kBotCb, true, true>, FastAddOf<Scope, kAddBase + 1, kT, kStrideT>, TmpBT, C3kCatT>,
        schedule::Bound<StreamedConv1x1Pipe<2 * kBotCb, kHalfCb, WStream, kAct, 1, true>,
                        Conv1x1Of<Scope, kConvBase + 7, kT, 0, 2 * kHalfCb, kStrideT, kStrideT, 0, 0,
                                  kInfo.off[kStreamOff + 7].w_off, kInfo.off[kStreamOff + 7].bias_off>,
                        C3kCatT, Cv1CatT>,
        StepCv2>;
};

runtime::Status run_backbone(const schedule::GraphUse & use, const BackboneValues & a);
runtime::Status run_neck_head(const schedule::GraphUse & use, const NeckHeadValues & a);

}
