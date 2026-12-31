#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>

#include "dsp/models/modules/cspnext/ops.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"

namespace benzene::models::cspnext {

struct AlignedDeleter {
    void operator()(uint8_t * p) const { std::free(p); }
};
using AlignedBuf = std::unique_ptr<uint8_t[], AlignedDeleter>;

inline AlignedBuf alloc_aligned(size_t bytes) {
    void * p = nullptr;
    if (posix_memalign(&p, kTileB, ((bytes + kTileB - 1) / kTileB) * kTileB) != 0) return nullptr;
    return AlignedBuf(static_cast<uint8_t *>(p));
}

// Compile-time tensor descriptor with fixed byte size for schedule::Graph layouts.
template <size_t kBytes, schedule::Memory kMem = schedule::Memory::kVtcm>
struct FixedTensor : schedule::Tensor<uint8_t, kMem> {
    static constexpr size_t bytes() { return kBytes; }
};

// Generic Graph layout where every tensor declares `static constexpr size_t bytes()`.
template <class Values>
struct StaticLayout {
    static constexpr Values planned() { return {}; }
    template <class T>
    static constexpr size_t bytes(const Values &, const T *) {
        return T::bytes();
    }
};

// Dynamic-batch argument builders for any Graph Values struct exposing:
//   int batch; ConvRef convs[...]; DwRef dws[...]; AddRef adds[...]; CaRef cas[...];
template <class Values, int kIdx, int kTilesPerImg>
struct Conv1x1Of {
    static Conv1x1Args of(const Values & v) {
        const int tot_t = v.batch * kTilesPerImg;
        const size_t cb_b = static_cast<size_t>(tot_t) * kTileB;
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
                static_cast<size_t>(v.batch * kInT) * kTileB,
                static_cast<size_t>(v.batch * kOutT) * kTileB,
                static_cast<size_t>(kInT) * kTileB,
                static_cast<size_t>(kOutT) * kTileB,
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
        return {v.convs[kIdx].aux, tot_t * kVecsPerTile, static_cast<size_t>(tot_t) * kTileB, 0, 0};
    }
};

template <class Values, int kIdx, int kH, int kW>
struct Dw5x5Of {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static Dw5x5Args of(const Values & v) {
        return {v.dws[kIdx], v.batch, static_cast<size_t>(v.batch * kT) * kTileB, static_cast<size_t>(kT) * kTileB, 0,
                0};
    }
};

template <class Values, int kIdx, int kTilesPerImg>
struct ResAddOf {
    static ResAddArgs of(const Values & v) {
        const int tot_t = v.batch * kTilesPerImg;
        return {v.adds[kIdx], tot_t, static_cast<size_t>(tot_t) * kTileB};
    }
};

template <class Values, int kIdx, int kH, int kW>
struct CaOf {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static CaArgs of(const Values & v) {
        return {v.cas[kIdx], v.batch, static_cast<size_t>(v.batch * kT) * kTileB, static_cast<size_t>(kT) * kTileB};
    }
};

template <class Values, int kH, int kW>
struct SppPoolOf {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static SppPoolArgs of(const Values & v) {
        return {v.batch, static_cast<size_t>(v.batch * kT) * kTileB, static_cast<size_t>(kT) * kTileB};
    }
};

template <class Values, int kInH, int kInW, size_t kDstCbOffPlanes = 0>
struct Upsample2xOf {
    static constexpr int kInT = tiles_for_hw(kInH, kInW);
    static constexpr int kOutT = tiles_for_hw(2 * kInH, 2 * kInW);
    static Upsample2xArgs of(const Values & v) {
        const size_t dst_cb_b = static_cast<size_t>(v.batch * kOutT) * kTileB;
        return {v.batch,
                static_cast<size_t>(v.batch * kInT) * kTileB,
                static_cast<size_t>(kInT) * kTileB,
                dst_cb_b,
                static_cast<size_t>(kOutT) * kTileB,
                kDstCbOffPlanes * dst_cb_b};
    }
};

template <class Values, int kTilesPerImg, int kDstCbOffsetPlanes>
struct CopyPlanesOf {
    static CopyPlanesArgs of(const Values & v) {
        const int tot_t = v.batch * kTilesPerImg;
        const size_t cb_b = static_cast<size_t>(tot_t) * kTileB;
        return {tot_t, cb_b, cb_b, 0, static_cast<size_t>(kDstCbOffsetPlanes) * cb_b};
    }
};

// Adaptive Conv3x3 + SiLU: 3-stage HMX+HVX overlap when HMX-bound (kOutCb >= 6), 2-stage + bulk vlut32 when HVX-bound.
template <class Values, int kIdx, int kInH, int kInW, int kStride, int kInCb, int kOutCb, class SrcBuf, class DstBuf,
          int kTU = kConv3x3TU<kInCb>, SiluMode kMode = SiluMode::kPc>
using Conv3x3SiluSeq = std::conditional_t<
    (kOutCb >= 6),
    schedule::Bound<Conv3x3SiluPipe<kInW, kStride, kInCb, kOutCb, 0, kTU, kMode>,
                    Conv3x3Of<Values, kIdx, kInH, kInW, kStride>, SrcBuf, DstBuf>,
    schedule::Sequence<
        schedule::Bound<Conv3x3Pipe<kInW, kStride, kInCb, kOutCb, 0, kTU>,
                        Conv3x3Of<Values, kIdx, kInH, kInW, kStride>, SrcBuf, DstBuf>,
        schedule::Bound<SiluInplacePipe<kOutCb, 0, kMode>,
                        SiluOf<Values, kIdx, tiles_for_hw((kStride == 2) ? (kInH / 2) : kInH,
                                                          (kStride == 2) ? (kInW / 2) : kInW)>,
                        DstBuf>>>;

// Reusable single CSPNeXtBlock step (3x3 s1+SiLU -> vrmpy 5x5 DW+SiLU -> 1x1 PW+SiLU -> optional residual SignedAdd).
template <class Values, int kH, int kW, int kMidCb, int kConv1Idx, int kDwIdx, int kPwIdx, int kAddIdx, bool kAddId,
          class MainBuf, class TmpA, class TmpB, SiluMode kMode = SiluMode::kPc>
struct CspBlockBuilder {
    static constexpr int kT = tiles_for_hw(kH, kW);

    using Conv1Seq = Conv3x3SiluSeq<Values, kConv1Idx, kH, kW, 1, kMidCb, kMidCb, MainBuf, TmpA, kConv3x3TU<kMidCb>, kMode>;
    using DwNode = schedule::Bound<Dw5x5SiluPipe<kH, kW, kMidCb, kMode>, Dw5x5Of<Values, kDwIdx, kH, kW>, TmpA, TmpB>;
    using PwToTmpANode =
        schedule::Bound<Conv1x1SiluPipe<kMidCb, kMidCb, kMode>, Conv1x1Of<Values, kPwIdx, kT>, TmpB, TmpA>;
    using AddNode = schedule::Bound<ResAddPipe<kMidCb>, ResAddOf<Values, kAddIdx, kT>, TmpA, MainBuf>;
    using PwToMainNode =
        schedule::Bound<Conv1x1SiluPipe<kMidCb, kMidCb, kMode>, Conv1x1Of<Values, kPwIdx, kT>, TmpB, MainBuf>;

    using Seq = std::conditional_t<kAddId, schedule::Sequence<Conv1Seq, DwNode, PwToTmpANode, AddNode>,
                                   schedule::Sequence<Conv1Seq, DwNode, PwToMainNode>>;
};

// Recursive unroller for N CSPNeXtBlocks inside a CSPLayer.
template <class Values, int kH, int kW, int kMidCb, int kFirstConvIdx, int kFirstDwIdx, int kFirstAddIdx,
          int kNumBlocks, bool kAddId, class MainBuf, class TmpA, class TmpB, SiluMode kMode = SiluMode::kPc>
struct CspBlocksUnroll {
    using Head = typename CspBlockBuilder<Values, kH, kW, kMidCb, kFirstConvIdx, kFirstDwIdx, kFirstConvIdx + 1,
                                          kFirstAddIdx, kAddId, MainBuf, TmpA, TmpB, kMode>::Seq;
    using Tail = typename CspBlocksUnroll<Values, kH, kW, kMidCb, kFirstConvIdx + 2, kFirstDwIdx + 1,
                                          kFirstAddIdx + (kAddId ? 1 : 0), kNumBlocks - 1, kAddId, MainBuf, TmpA,
                                          TmpB, kMode>::Seq;
    using Seq = schedule::Sequence<Head, Tail>;
};

template <class Values, int kH, int kW, int kMidCb, int kFirstConvIdx, int kFirstDwIdx, int kFirstAddIdx, bool kAddId,
          class MainBuf, class TmpA, class TmpB, SiluMode kMode>
struct CspBlocksUnroll<Values, kH, kW, kMidCb, kFirstConvIdx, kFirstDwIdx, kFirstAddIdx, 1, kAddId, MainBuf, TmpA,
                       TmpB, kMode> {
    using Seq = typename CspBlockBuilder<Values, kH, kW, kMidCb, kFirstConvIdx, kFirstDwIdx, kFirstConvIdx + 1,
                                         kFirstAddIdx, kAddId, MainBuf, TmpA, TmpB, kMode>::Seq;
};

// Reusable CSPLayer builder (dynamic runtime batch <= kMaxB).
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

    using PlainCatSeq = schedule::Sequence<
        schedule::Serial<DeclareTensors<Values, CatBuf>>,
        schedule::Bound<CopyPlanesPipe<kMidCb>, CopyPlanesOf<Values, kT, 0>, MainBuf, CatBuf>,
        schedule::Bound<CopyPlanesPipe<kMidCb>, CopyPlanesOf<Values, kT, kMidCb>, ShortBuf, CatBuf>>;

    using FinalNode =
        schedule::Bound<Conv1x1SiluPipe<2 * kMidCb, kOutCb, kMode>, Conv1x1Of<Values, kFinalConvIdx, kT>, CatBuf, OutBuf>;

    using Seq = schedule::Sequence<ShortNode, MainNode, BlocksSeq, std::conditional_t<kHasCa, CaCatSeq, PlainCatSeq>,
                                   FinalNode>;
};

// Reusable SPPBottleneck builder (conv1 -> stack-free 5x5 MaxPool x3 -> conv2).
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

}  // namespace benzene::models::cspnext
