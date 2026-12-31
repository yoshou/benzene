#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/kernels/planar_int8.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::cspnext {

namespace proto = protocol::cspnext;
namespace p8 = kernels::planar_int8;
using p8::AddRef;
using p8::CaArgs;
using p8::CaGapPipe;
using p8::CaRef;
using p8::CaScalePipe;
using p8::Conv1x1Args;
using p8::Conv1x1SiluPipe;
using p8::Conv1x1SiluUpdPipe;
using p8::Conv3x3Args;
using p8::Conv3x3Pipe;
using p8::Conv3x3SiluPipe;
using p8::Conv3x3SiluUpdPipe;
using p8::ConvRef;
using p8::ConvStreamEntry;
using p8::CopyPlanesArgs;
using p8::CopyPlanesPipe;
using p8::DeclareTensors;
using p8::DmaLoadPlanesPipe;
using p8::DmaLoadPlanesUpdPipe;
using p8::DmaPlanesArgs;
using p8::DmaRgbStripArgs;
using p8::DmaRgbStripPipe;
using p8::DmaStorePlanesPipe;
using p8::DmaStorePlanesUpdPipe;
using p8::Dw5x5Args;
using p8::Dw5x5SiluPipe;
using p8::DwRef;
using p8::FixedTensor;
using p8::kBiasBytes;
using p8::kConv3x3TU;
using p8::kTileBytes;
using p8::kVecsPerTile;
using p8::make_stream_layout;
using p8::quads_per_row;
using p8::ResAddArgs;
using p8::ResAddPipe;
using p8::ResidentConvStream;
using p8::RowStem0Args;
using p8::RowStem0Pipe;
using p8::RowStemMidArgs;
using p8::RowStemMidPipe;
using p8::SiluInplaceArgs;
using p8::SiluInplacePipe;
using p8::SiluMode;
using p8::SppMaxPoolPipe;
using p8::SppPoolArgs;
using p8::StaticLayout;
using p8::StreamedConv3x3SiluUpdPipe;
using p8::StreamLayoutInfo;
using p8::tiles_for_hw;
using p8::Upsample2xArgs;
using p8::Upsample2xPipe;

inline ConvRef conv_ref(const LayerWeights & lw) {
    return {lw.part<uint8_t>(proto::sat_conv_part::kWeights), lw.part<uint8_t>(proto::sat_conv_part::kOutputBlocks),
            lw.part<uint8_t>(proto::sat_conv_part::kAux), lw.part<uint8_t>(proto::sat_conv_part::kPadCodes)};
}

inline DwRef dw_ref(const LayerWeights & lw) {
    return {lw.part<uint8_t>(proto::dw5x5_part::kWeights), lw.part<uint8_t>(proto::dw5x5_part::kParams),
            lw.part<uint8_t>(proto::dw5x5_part::kPadCodes)};
}

inline AddRef add_ref(const LayerWeights & lw) {
    return {lw.part<uint8_t>(proto::add_part::kParams)};
}

inline CaRef ca_ref(const LayerWeights & lw) {
    return {lw.part<_Float16>(proto::ca_part::kFcWeights), lw.part<float>(proto::ca_part::kFcBias),
            lw.part<float>(proto::ca_part::kInQ), lw.part<float>(proto::ca_part::kOutQ)};
}

template <class Root, int kMaxB>
struct BatchChunkCount {
    static constexpr int count(const Root & v) { return (v.batch + kMaxB - 1) / kMaxB; }
};

template <class Root>
struct BatchChunkScope {
    const Root * root = nullptr;
    int b0 = 0;
    int batch = 1;
    const ConvRef * convs = nullptr;
    const DwRef * dws = nullptr;
    const AddRef * adds = nullptr;
    const CaRef * cas = nullptr;
};

template <class Root, int kMaxB>
struct BatchChunkOf {
    static constexpr BatchChunkScope<Root> of(const Root & v, int idx) {
        const int chunks = (v.batch + kMaxB - 1) / kMaxB;
        const int base = v.batch / chunks;
        const int extra = v.batch % chunks;
        const int b0 = idx * base + (idx < extra ? idx : extra);
        const int cur_b = base + (idx < extra ? 1 : 0);
        return {&v, b0, cur_b, v.convs, v.dws, v.adds, v.cas};
    }
};

template <class Values, int kCb, int kTilesPerImg, size_t kVtcmCbOffPlanes = 0>
struct ChunkDmaOf {
    static DmaPlanesArgs of(const Values & v) {
        const size_t img_cb_b = static_cast<size_t>(kTilesPerImg) * kTileBytes;
        const size_t vtcm_cb_b = static_cast<size_t>(v.batch) * img_cb_b;
        const size_t ddr_img_b = static_cast<size_t>(kCb) * img_cb_b;
        return {static_cast<size_t>(v.b0) * ddr_img_b, v.batch, kCb, img_cb_b, vtcm_cb_b, kVtcmCbOffPlanes * vtcm_cb_b};
    }
};

template <class Values, int kIdx, int kTilesPerImg>
struct Conv1x1Of {
    static Conv1x1Args of(const Values & v) {
        const int tot_t = v.batch * kTilesPerImg;
        const size_t cb_b = static_cast<size_t>(tot_t) * kTileBytes;
        return {v.convs[kIdx], tot_t, cb_b, cb_b, 0, 0};
    }
};

template <class Values, int kIdx, int kInH, int kInW, int kStride>
struct Conv3x3Of {
    static constexpr int kOutH = (kStride == 2) ? (kInH / 2) : kInH;
    static constexpr int kOutW = (kStride == 2) ? (kInW / 2) : kInW;
    static constexpr int kInT = tiles_for_hw(kInH, kInW);
    static constexpr int kOutT = tiles_for_hw(kOutH, kOutW);

    static Conv3x3Args of(const Values & v) {
        return {v.convs[kIdx],
                v.batch,
                kOutH,
                0,
                kInH,
                static_cast<size_t>(v.batch * kInT) * kTileBytes,
                static_cast<size_t>(v.batch * kOutT) * kTileBytes,
                static_cast<size_t>(kInT) * kTileBytes,
                static_cast<size_t>(kOutT) * kTileBytes,
                0,
                0,
                0,
                0,
                0};
    }
};

template <class Values, int kIdx, int kTilesPerImg>
struct SiluOf {
    static SiluInplaceArgs of(const Values & v) {
        const int tot_t = v.batch * kTilesPerImg;
        return {v.convs[kIdx].aux, tot_t * kVecsPerTile, static_cast<size_t>(tot_t) * kTileBytes, 0, 0};
    }
};

template <class Values, int kIdx, int kH, int kW>
struct Dw5x5Of {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static Dw5x5Args of(const Values & v) {
        return {
            v.dws[kIdx], v.batch, static_cast<size_t>(v.batch * kT) * kTileBytes, static_cast<size_t>(kT) * kTileBytes,
            0,           0};
    }
};

template <class Values, int kIdx, int kTilesPerImg>
struct ResAddOf {
    static ResAddArgs of(const Values & v) {
        const int tot_t = v.batch * kTilesPerImg;
        return {v.adds[kIdx], tot_t, static_cast<size_t>(tot_t) * kTileBytes};
    }
};

template <class Values, int kIdx, int kH, int kW>
struct CaOf {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static CaArgs of(const Values & v) {
        return {v.cas[kIdx], v.batch, static_cast<size_t>(v.batch * kT) * kTileBytes,
                static_cast<size_t>(kT) * kTileBytes};
    }
};

template <class Values, int kH, int kW>
struct SppPoolOf {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static SppPoolArgs of(const Values & v) {
        return {v.batch, static_cast<size_t>(v.batch * kT) * kTileBytes, static_cast<size_t>(kT) * kTileBytes};
    }
};

template <class Values, int kInH, int kInW, size_t kDstCbOffPlanes = 0>
struct Upsample2xOf {
    static constexpr int kInT = tiles_for_hw(kInH, kInW);
    static constexpr int kOutT = tiles_for_hw(2 * kInH, 2 * kInW);
    static Upsample2xArgs of(const Values & v) {
        const size_t dst_cb_b = static_cast<size_t>(v.batch * kOutT) * kTileBytes;
        return {v.batch,  static_cast<size_t>(v.batch * kInT) * kTileBytes, static_cast<size_t>(kInT) * kTileBytes,
                dst_cb_b, static_cast<size_t>(kOutT) * kTileBytes,          kDstCbOffPlanes * dst_cb_b};
    }
};

template <class Values, int kTilesPerImg, int kDstCbOffsetPlanes>
struct CopyPlanesOf {
    static CopyPlanesArgs of(const Values & v) {
        const int tot_t = v.batch * kTilesPerImg;
        const size_t cb_b = static_cast<size_t>(tot_t) * kTileBytes;
        return {tot_t, cb_b, cb_b, 0, static_cast<size_t>(kDstCbOffsetPlanes) * cb_b};
    }
};

template <class Values, int kIdx, int kInH, int kInW, int kStride, int kInCb, int kOutCb, class SrcBuf, class DstBuf,
          int kTU = kConv3x3TU<kInCb>, SiluMode kMode = SiluMode::kPc>
using Conv3x3SiluSeq = std::conditional_t<
    (kOutCb >= 6),
    schedule::Bound<Conv3x3SiluPipe<kInW, kStride, kInCb, kOutCb, 0, kTU, kMode>,
                    Conv3x3Of<Values, kIdx, kInH, kInW, kStride>, SrcBuf, DstBuf>,
    schedule::Sequence<
        schedule::Bound<Conv3x3Pipe<kInW, kStride, kInCb, kOutCb, 0, kTU>, Conv3x3Of<Values, kIdx, kInH, kInW, kStride>,
                        SrcBuf, DstBuf>,
        schedule::Bound<
            SiluInplacePipe<kOutCb, 0, kMode>,
            SiluOf<Values, kIdx, tiles_for_hw((kStride == 2) ? (kInH / 2) : kInH, (kStride == 2) ? (kInW / 2) : kInW)>,
            DstBuf>>>;

template <class Values, int kH, int kW, int kMidCb, int kConv1Idx, int kDwIdx, int kPwIdx, int kAddIdx, bool kAddId,
          class MainBuf, class TmpA, class TmpB, SiluMode kMode = SiluMode::kPc>
struct CspBlockBuilder {
    static constexpr int kT = tiles_for_hw(kH, kW);

    using Conv1Seq =
        Conv3x3SiluSeq<Values, kConv1Idx, kH, kW, 1, kMidCb, kMidCb, MainBuf, TmpA, kConv3x3TU<kMidCb>, kMode>;
    using DwNode = schedule::Bound<Dw5x5SiluPipe<kH, kW, kMidCb, kMode>, Dw5x5Of<Values, kDwIdx, kH, kW>, TmpA, TmpB>;
    using PwToTmpANode =
        schedule::Bound<Conv1x1SiluPipe<kMidCb, kMidCb, kMode>, Conv1x1Of<Values, kPwIdx, kT>, TmpB, TmpA>;
    using AddNode = schedule::Bound<ResAddPipe<kMidCb>, ResAddOf<Values, kAddIdx, kT>, TmpA, MainBuf>;
    using PwToMainNode =
        schedule::Bound<Conv1x1SiluPipe<kMidCb, kMidCb, kMode>, Conv1x1Of<Values, kPwIdx, kT>, TmpB, MainBuf>;

    using Seq = std::conditional_t<kAddId, schedule::Sequence<Conv1Seq, DwNode, PwToTmpANode, AddNode>,
                                   schedule::Sequence<Conv1Seq, DwNode, PwToMainNode>>;
};

template <class Values, int kH, int kW, int kMidCb, int kFirstConvIdx, int kFirstDwIdx, int kFirstAddIdx,
          int kNumBlocks, bool kAddId, class MainBuf, class TmpA, class TmpB, SiluMode kMode = SiluMode::kPc>
struct CspBlocksUnroll {
    using Head = typename CspBlockBuilder<Values, kH, kW, kMidCb, kFirstConvIdx, kFirstDwIdx, kFirstConvIdx + 1,
                                          kFirstAddIdx, kAddId, MainBuf, TmpA, TmpB, kMode>::Seq;
    using Tail = typename CspBlocksUnroll<Values, kH, kW, kMidCb, kFirstConvIdx + 2, kFirstDwIdx + 1,
                                          kFirstAddIdx + (kAddId ? 1 : 0), kNumBlocks - 1, kAddId, MainBuf, TmpA, TmpB,
                                          kMode>::Seq;
    using Seq = schedule::Sequence<Head, Tail>;
};

template <class Values, int kH, int kW, int kMidCb, int kFirstConvIdx, int kFirstDwIdx, int kFirstAddIdx, bool kAddId,
          class MainBuf, class TmpA, class TmpB, SiluMode kMode>
struct CspBlocksUnroll<Values, kH, kW, kMidCb, kFirstConvIdx, kFirstDwIdx, kFirstAddIdx, 1, kAddId, MainBuf, TmpA, TmpB,
                       kMode> {
    using Seq = typename CspBlockBuilder<Values, kH, kW, kMidCb, kFirstConvIdx, kFirstDwIdx, kFirstConvIdx + 1,
                                         kFirstAddIdx, kAddId, MainBuf, TmpA, TmpB, kMode>::Seq;
};

template <class Values, int kH, int kW, int kInCb, int kMidCb, int kOutCb, int kNumBlocks, bool kAddId, bool kHasCa,
          int kMaxB, int kBaseConv, int kBaseDw, int kBaseAdd, int kCaIdx, class InBuf, class ShortBuf, class MainBuf,
          class TmpA, class TmpB, class CatBuf, class CaTmpBuf, class OutBuf, SiluMode kMode = SiluMode::kPc>
struct CspLayerBuilder {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static constexpr int kFinalConvIdx = kBaseConv + 2 + 2 * kNumBlocks;

    using ShortNode =
        schedule::Bound<Conv1x1SiluPipe<kInCb, kMidCb, kMode>, Conv1x1Of<Values, kBaseConv + 1, kT>, InBuf, ShortBuf>;
    using MainNode =
        schedule::Bound<Conv1x1SiluPipe<kInCb, kMidCb, kMode>, Conv1x1Of<Values, kBaseConv + 0, kT>, InBuf, MainBuf>;
    using BlocksSeq = typename CspBlocksUnroll<Values, kH, kW, kMidCb, kBaseConv + 2, kBaseDw, kBaseAdd, kNumBlocks,
                                               kAddId, MainBuf, TmpA, TmpB, kMode>::Seq;

    using CaCatSeq = schedule::Sequence<
        schedule::Bound<CaGapPipe<kH, kW, 2 * kMidCb>, CaOf<Values, kCaIdx, kH, kW>, MainBuf, ShortBuf, CaTmpBuf>,
        schedule::Bound<CaScalePipe<kH, kW, 2 * kMidCb, kMaxB>, CaOf<Values, kCaIdx, kH, kW>, MainBuf, ShortBuf,
                        CaTmpBuf, CatBuf>>;

    using PlainCatSeq =
        schedule::Sequence<schedule::Serial<DeclareTensors<Values, CatBuf>>,
                           schedule::Bound<CopyPlanesPipe<kMidCb>, CopyPlanesOf<Values, kT, 0>, MainBuf, CatBuf>,
                           schedule::Bound<CopyPlanesPipe<kMidCb>, CopyPlanesOf<Values, kT, kMidCb>, ShortBuf, CatBuf>>;

    using FinalNode = schedule::Bound<Conv1x1SiluPipe<2 * kMidCb, kOutCb, kMode>, Conv1x1Of<Values, kFinalConvIdx, kT>,
                                      CatBuf, OutBuf>;

    using Seq = schedule::Sequence<ShortNode, MainNode, BlocksSeq, std::conditional_t<kHasCa, CaCatSeq, PlainCatSeq>,
                                   FinalNode>;
};

template <class Values, int kH, int kW, int kCb, int kConv1Idx, class InBuf, class MidBuf, class CatBuf, class OutBuf,
          SiluMode kMode = SiluMode::kPc>
struct SppBottleneckBuilder {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static constexpr int kMidCb = kCb / 2;

    using Seq = schedule::Sequence<
        schedule::Bound<Conv1x1SiluPipe<kCb, kMidCb, kMode>, Conv1x1Of<Values, kConv1Idx, kT>, InBuf, MidBuf>,
        schedule::Bound<SppMaxPoolPipe<kH, kW, kMidCb>, SppPoolOf<Values, kH, kW>, MidBuf, CatBuf>,
        schedule::Bound<Conv1x1SiluPipe<2 * kCb, kCb, kMode>, Conv1x1Of<Values, kConv1Idx + 1, kT>, CatBuf, OutBuf>>;
};

}
