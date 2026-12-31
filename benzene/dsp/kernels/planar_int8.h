#pragma once

#include "dsp/primitives/planar_int8/conv1x1.h"
#include "dsp/primitives/planar_int8/conv3x3.h"
#include "dsp/primitives/planar_int8/depthwise5x5.h"
#include "dsp/primitives/planar_int8/elementwise.h"
#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/primitives/planar_int8/presnet.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::planar_int8 {

namespace ops = primitives::planar_int8;
using ops::AddIn1Port;
using ops::AddIn2Port;
using ops::AddOutPort;
using ops::AddRef;
using ops::apply_silu_cb;
using ops::AuxStreamEntry;
using ops::AuxStreamLayoutInfo;
using ops::AuxStreamOff;
using ops::avgpool2x_quad;
using ops::AvgPoolArgs;
using ops::CaArgs;
using ops::CaRef;
using ops::ContiguousDmaArgs;
using ops::Conv1x1Args;
using ops::Conv3x3Args;
using ops::ConvRef;
using ops::ConvStreamEntry;
using ops::ConvStreamOff;
using ops::CopyPlanesArgs;
using ops::DdrPort;
using ops::DeclareTensors;
using ops::DmaPlanesArgs;
using ops::DmaRgbStripArgs;
using ops::DstPort;
using ops::Dw5x5Args;
using ops::DwRef;
using ops::FixedTensor;
using ops::kAddParamBytes;
using ops::kBiasBytes;
using ops::kConv3x3TU;
using ops::kDwParamsLutCbBytes;
using ops::kDwParamsPcCbBytes;
using ops::kDwWeightsCbBytes;
using ops::kPack3x3Parts;
using ops::kSatPack3x3Parts;
using ops::kSatPack3x3Ring;
using ops::kSignedAddParamBytes;
using ops::kTileBytes;
using ops::kVecsPerTile;
using ops::kWeightBytes;
using ops::kWorkers;
using ops::make_aux_stream_layout;
using ops::make_stream_layout;
using ops::pack_stem0_rgb_qg;
using ops::quads_per_row;
using ops::ResAddArgs;
using ops::ResidentAuxConvStream;
using ops::ResidentConvStream;
using ops::RowStem0Args;
using ops::RowStemMidArgs;
using ops::SatConvArgs;
using ops::SatPacked3x3Slot;
using ops::SignedAddArgs;
using ops::SiluInplaceArgs;
using ops::SiluMode;
using ops::SppPoolArgs;
using ops::SrcBPort;
using ops::SrcPort;
using ops::StaticLayout;
using ops::StreamLayoutInfo;
using ops::StridedBatchDmaArgs;
using ops::tiles_for_hw;
using ops::TmpPort;
using ops::Upsample2xArgs;
using ops::UpsampleArgs;

template <int kOutCb, int kCbStart = 0, SiluMode kMode = SiluMode::kPc>
using SiluInplacePipe =
    schedule::Pipeline<ops::SiluInplaceUses,
                       schedule::Chain<schedule::Stage<ops::SiluInplaceStage<kOutCb, kCbStart, kMode>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::OneSiluUnit>;

template <int kInCb, int kOutCb, SiluMode kMode = SiluMode::kPc>
using Conv1x1SiluPipe =
    schedule::Pipeline<ops::Conv1x1Uses,
                       schedule::Chain<schedule::Stage<ops::Conv1x1SiluHmx<ops::Conv1x1Uses, kInCb, kOutCb>,
                                                       schedule::OnDriver<0>, schedule::Ring<4>>,
                                       schedule::Stage<ops::Conv1x1SiluHvx<ops::Conv1x1Uses, kOutCb, kMode>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::ColPairUnits<kOutCb>>;

template <int kInCb, int kOutCb, SiluMode kMode = SiluMode::kPc>
using Conv1x1SiluUpdPipe =
    schedule::Pipeline<ops::Conv1x1UpdUses,
                       schedule::Chain<schedule::Stage<ops::Conv1x1SiluHmx<ops::Conv1x1UpdUses, kInCb, kOutCb>,
                                                       schedule::OnDriver<0>, schedule::Ring<4>>,
                                       schedule::Stage<ops::Conv1x1SiluHvx<ops::Conv1x1UpdUses, kOutCb, kMode>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::ColPairUnits<kOutCb>>;

template <int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>>
using Conv3x3Pipe = schedule::Pipeline<
    ops::Conv3x3Uses,
    schedule::Chain<
        schedule::Stage<ops::Pack3x3Stage<ops::Conv3x3Uses, kInW, kStride, kInCb, kTU>, schedule::OnWorkers<0>,
                        schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
        schedule::Stage<ops::Hmx3x3PlainStage<ops::Conv3x3Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>,
                        schedule::OnDriver<0>>>,
    ops::TileBatchUnits<kInW, kStride, kTU>>;

template <int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          SiluMode kMode = SiluMode::kPc>
using Conv3x3SiluPipe = schedule::Pipeline<
    ops::Conv3x3Uses,
    schedule::Chain<schedule::Stage<ops::Pack3x3Stage<ops::Conv3x3Uses, kInW, kStride, kInCb, kTU>,
                                    schedule::OnWorkers<1>, schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
                    schedule::Stage<ops::Hmx3x3Stage<ops::Conv3x3Uses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::Silu3x3Stage<ops::Conv3x3Uses, kInW, kStride, kOutCb, kCbStart, kTU, kMode>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::TileBatchUnits<kInW, kStride, kTU>>;

template <int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          SiluMode kMode = SiluMode::kPc>
using Conv3x3SiluUpdPipe = schedule::Pipeline<
    ops::Conv3x3UpdUses,
    schedule::Chain<schedule::Stage<ops::Pack3x3Stage<ops::Conv3x3UpdUses, kInW, kStride, kInCb, kTU>,
                                    schedule::OnWorkers<1>, schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
                    schedule::Stage<ops::Hmx3x3Stage<ops::Conv3x3UpdUses, kInW, kStride, kInCb, kOutCb, kCbStart, kTU>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::Silu3x3Stage<ops::Conv3x3UpdUses, kInW, kStride, kOutCb, kCbStart, kTU, kMode>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::TileBatchUnits<kInW, kStride, kTU>>;

template <int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          SiluMode kMode = SiluMode::kPc>
using StreamedConv3x3SiluUpdPipe = schedule::Pipeline<
    ops::Conv3x3UpdUses,
    schedule::Chain<schedule::Stage<ops::Pack3x3Stage<ops::Conv3x3UpdUses, kInW, kStride, kInCb, kTU>,
                                    schedule::OnWorkers<1>, schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<2>>,
                    schedule::Stage<ops::StreamedHmx3x3Stage<ops::Conv3x3UpdUses, kInW, kStride, kInCb, kOutCb, WStream,
                                                             kCbStart, kTU>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::Silu3x3Stage<ops::Conv3x3UpdUses, kInW, kStride, kOutCb, kCbStart, kTU, kMode>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::TileBatchUnits<kInW, kStride, kTU>>;

using DmaRgbStripPipe =
    schedule::Pipeline<ops::DmaRgbStripUses,
                       schedule::Chain<schedule::Stage<ops::DmaRgbStripStage, schedule::OnWorkers<0>>>,
                       ops::OneRgbDmaUnit>;

template <int kInH, int kInW, int kOutCb, int kRowsPerUnit, int kTilesPerUnit, class WStream>
using RowStem0Pipe = schedule::Pipeline<
    ops::RowStem0Uses,
    schedule::Chain<schedule::Stage<ops::RowStem0PackStage<kInH, kInW, kRowsPerUnit, kTilesPerUnit>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<2>>,
                    schedule::Stage<ops::RowStem0HmxStage<kInW, kOutCb, kRowsPerUnit, kTilesPerUnit, WStream>,
                                    schedule::OnDriver<0>>>,
    ops::RowStem0Units<kRowsPerUnit>>;

template <int kW, int kOutCb, int kRowsPerUnit, int kTilesPerUnit, class WStream>
using RowStemMidPipe = schedule::Pipeline<
    ops::RowStemMidUses,
    schedule::Chain<schedule::Stage<ops::RowStemMidPackStage<kW, kRowsPerUnit, kTilesPerUnit>, schedule::OnWorkers<0>,
                                    schedule::Split<(kRowsPerUnit == 1) ? 3 : kWorkers>, schedule::Ring<2>>,
                    schedule::Stage<ops::RowStemMidHmxStage<kW, kOutCb, kRowsPerUnit, kTilesPerUnit, WStream>,
                                    schedule::OnDriver<0>>>,
    ops::RowStemMidUnits<kRowsPerUnit>>;

template <int kH, int kW, int kCb, SiluMode kMode = SiluMode::kPc>
using Dw5x5SiluPipe =
    schedule::Pipeline<ops::Dw5x5Uses,
                       schedule::Chain<schedule::Stage<ops::Dw5x5SiluStage<kH, kW, kCb, kMode>, schedule::OnWorkers<0>,
                                                       schedule::Split<kWorkers>>>,
                       ops::OneDwUnit>;

template <int kCb>
using ResAddPipe = schedule::Pipeline<
    ops::ResAddUses,
    schedule::Chain<schedule::Stage<ops::ResAddStage<kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneResAddUnit>;

template <int kH, int kW, int kCb>
using SppMaxPoolPipe =
    schedule::Pipeline<ops::SppPoolUses,
                       schedule::Chain<schedule::Stage<ops::SppMaxPoolStage<kH, kW, kCb>, schedule::OnWorkers<0>,
                                                       schedule::Split<kWorkers>>>,
                       ops::OneSppUnit>;

template <int kH, int kW, int kCb>
using CaGapPipe = schedule::Pipeline<
    ops::CaGapUses,
    schedule::Chain<schedule::Stage<ops::CaGapStage<kH, kW, kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneCaUnit>;

template <int kH, int kW, int kCb, int kMaxB = 8>
using CaScalePipe =
    schedule::Pipeline<ops::CaScaleUses,
                       schedule::Chain<schedule::Stage<ops::CaScaleStage<kH, kW, kCb, kMaxB>, schedule::OnWorkers<0>,
                                                       schedule::Split<kWorkers>>>,
                       ops::OneCaUnit>;

template <int kInH, int kInW, int kCb>
using Upsample2xPipe =
    schedule::Pipeline<ops::Upsample2xUses,
                       schedule::Chain<schedule::Stage<ops::Upsample2xStage<kInH, kInW, kCb>, schedule::OnWorkers<0>,
                                                       schedule::Split<kWorkers>>>,
                       ops::OneUpsampleUnit>;

template <int kCb>
using CopyPlanesPipe = schedule::Pipeline<
    ops::CopyPlanesUses,
    schedule::Chain<schedule::Stage<ops::CopyPlanesStage<kCb>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneCopyUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination>
using DmaLoadPlanesPipe = schedule::Pipeline<
    ops::DmaLoadUses,
    schedule::Chain<schedule::Stage<ops::DmaPlanesStage<ops::DmaLoadUses, true, kBypass>, schedule::OnWorkers<0>>>,
    ops::OneDmaUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination>
using DmaLoadPlanesUpdPipe = schedule::Pipeline<
    ops::DmaLoadUpdUses,
    schedule::Chain<schedule::Stage<ops::DmaPlanesStage<ops::DmaLoadUpdUses, true, kBypass>, schedule::OnWorkers<0>>>,
    ops::OneDmaUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using DmaStorePlanesPipe = schedule::Pipeline<
    ops::DmaStoreUses,
    schedule::Chain<schedule::Stage<ops::DmaPlanesStage<ops::DmaStoreUses, false, kBypass>, schedule::OnWorkers<0>>>,
    ops::OneDmaUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using DmaStorePlanesUpdPipe = schedule::Pipeline<
    ops::DmaStoreUpdUses,
    schedule::Chain<schedule::Stage<ops::DmaPlanesStage<ops::DmaStoreUpdUses, false, kBypass>, schedule::OnWorkers<0>>>,
    ops::OneDmaUnit>;

template <int kKin, int kKout>
using SatConv1x1Pipe =
    schedule::Pipeline<ops::SatConvUses,
                       schedule::Chain<schedule::Stage<ops::SatConv1x1Stage<kKin, kKout>, schedule::OnDriver<0>>>,
                       ops::SatColPairUnits<kKout>>;

template <int kKin, int kKout, class WStream>
using StreamedSatConv1x1Pipe = schedule::Pipeline<
    ops::SatConvUses,
    schedule::Chain<schedule::Stage<ops::StreamedSatConv1x1Stage<kKin, kKout, WStream>, schedule::OnDriver<0>>>,
    ops::OneSatUnit>;

template <int kKin, int kKout>
using SatConv1x1SiluPipe = schedule::Pipeline<
    ops::SatConvUses,
    schedule::Chain<schedule::Stage<ops::SatConv1x1SiluHmx<kKin, kKout>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::SatConv1x1SiluHvx, schedule::OnWorkers<0>, schedule::Split<4>>>,
    ops::SatColPairUnits<kKout>>;

template <int kKin, int kKout, int kTileChunk = 25>
using SatConv1x1AddPipe = schedule::Pipeline<
    ops::SatConvUpdUses,
    schedule::Chain<
        schedule::Stage<ops::SatConv1x1AddHmx<kKin, kKout, kTileChunk>, schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<ops::SatConv1x1AddHvx<kTileChunk>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    ops::AddChunkUnits<kKout, kTileChunk>>;

template <int kKin, int kKout, int kTileChunk, class WStream>
using StreamedSatConv1x1AddPipe =
    schedule::Pipeline<ops::SatConvUpdUses,
                       schedule::Chain<schedule::Stage<ops::StreamedSatConv1x1AddHmx<kKin, kKout, kTileChunk, WStream>,
                                                       schedule::OnDriver<0>, schedule::Ring<2>>,
                                       schedule::Stage<ops::StreamedSatConv1x1AddHvx<kTileChunk>,
                                                       schedule::OnWorkers<0>, schedule::Split<4>>>,
                       ops::AddChunkUnits<kKout, kTileChunk>>;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, int kCbStart = 0>
using SatConv3x3Pipe = schedule::Pipeline<
    ops::SatConvUses,
    schedule::Chain<
        schedule::Stage<ops::SatPack3x3Stage<ops::SatConvUses, kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam,
                                             kStride, kHasPad>,
                        schedule::OnWorkers<0>, schedule::Split<kSatPack3x3Parts<kKin>>,
                        schedule::Ring<kSatPack3x3Ring<kKin>>>,
        schedule::Stage<ops::SatHmx3x3Stage<ops::SatConvUses, kKin, kKout, kCbStart>, schedule::OnDriver<0>>>,
    ops::SatTileUnits>;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, class WStream>
using StreamedSatConv3x3Pipe = schedule::Pipeline<
    ops::SatConvUses,
    schedule::Chain<schedule::Stage<ops::SatPack3x3Stage<ops::SatConvUses, kKin, kInH, kInRq, kInTCam, kOutH, kOutRq,
                                                         kOutTCam, kStride, kHasPad>,
                                    schedule::OnWorkers<0>, schedule::Split<kSatPack3x3Parts<kKin>>,
                                    schedule::Ring<kSatPack3x3Ring<kKin>>>,
                    schedule::Stage<ops::StreamedSatHmx3x3Stage<kKin, kKout, WStream>, schedule::OnDriver<0>>>,
    ops::SatTileUnits>;

template <int kKin, int kKout, int kInH, int kInRq, int kInTCam, int kOutH, int kOutRq, int kOutTCam, int kStride,
          bool kHasPad, int kCbStart>
using SatConv3x3UpdPipe = schedule::Pipeline<
    ops::SatConvUpdUses,
    schedule::Chain<
        schedule::Stage<ops::SatPack3x3Stage<ops::SatConvUpdUses, kKin, kInH, kInRq, kInTCam, kOutH, kOutRq, kOutTCam,
                                             kStride, kHasPad>,
                        schedule::OnWorkers<0>, schedule::Split<kSatPack3x3Parts<kKin>>,
                        schedule::Ring<kSatPack3x3Ring<kKin>>>,
        schedule::Stage<ops::SatHmx3x3Stage<ops::SatConvUpdUses, kKin, kKout, kCbStart>, schedule::OnDriver<0>>>,
    ops::SatTileUnits>;

using SignedAddPipe = schedule::Pipeline<
    ops::SignedAddUses,
    schedule::Chain<schedule::Stage<ops::SignedAddStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    ops::EightCbUnits>;

using AvgPoolPipe = schedule::Pipeline<
    ops::AvgPoolUses,
    schedule::Chain<schedule::Stage<ops::AvgPoolStage<ops::AvgPoolUses>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    ops::AvgPoolUnits>;

using AvgPoolUpdPipe = schedule::Pipeline<ops::AvgPoolUpdUses,
                                          schedule::Chain<schedule::Stage<ops::AvgPoolStage<ops::AvgPoolUpdUses>,
                                                                          schedule::OnWorkers<0>, schedule::Split<4>>>,
                                          ops::AvgPoolUnits>;

using UpsamplePipe =
    schedule::Pipeline<ops::UpsampleUses, schedule::Chain<schedule::Stage<ops::UpsampleStage, schedule::OnWorkers<0>>>,
                       ops::UpsampleUnits>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination>
using ContiguousLoadPipe =
    schedule::Pipeline<ops::ContiguousLoadUses,
                       schedule::Chain<schedule::Stage<ops::ContiguousDmaStage<ops::ContiguousLoadUses, true, kBypass>,
                                                       schedule::OnWorkers<0>>>,
                       ops::OneContiguousUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination>
using ContiguousLoadUpdPipe =
    schedule::Pipeline<ops::ContiguousLoadUpdUses,
                       schedule::Chain<schedule::Stage<
                           ops::ContiguousDmaStage<ops::ContiguousLoadUpdUses, true, kBypass>, schedule::OnWorkers<0>>>,
                       ops::OneContiguousUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using ContiguousStorePipe =
    schedule::Pipeline<ops::ContiguousStoreUses,
                       schedule::Chain<schedule::Stage<
                           ops::ContiguousDmaStage<ops::ContiguousStoreUses, false, kBypass>, schedule::OnWorkers<0>>>,
                       ops::OneContiguousUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using ContiguousStoreUpdPipe = schedule::Pipeline<
    ops::ContiguousStoreUpdUses,
    schedule::Chain<
        schedule::Stage<ops::ContiguousDmaStage<ops::ContiguousStoreUpdUses, false, kBypass>, schedule::OnWorkers<0>>>,
    ops::OneContiguousUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination>
using StridedLoadPipe =
    schedule::Pipeline<ops::StridedLoadUses,
                       schedule::Chain<schedule::Stage<ops::StridedBatchDmaStage<ops::StridedLoadUses, true, kBypass>,
                                                       schedule::OnWorkers<0>>>,
                       ops::OneStridedBatchUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination>
using StridedLoadUpdPipe =
    schedule::Pipeline<ops::StridedLoadUpdUses,
                       schedule::Chain<schedule::Stage<
                           ops::StridedBatchDmaStage<ops::StridedLoadUpdUses, true, kBypass>, schedule::OnWorkers<0>>>,
                       ops::OneStridedBatchUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using StridedStorePipe =
    schedule::Pipeline<ops::StridedStoreUses,
                       schedule::Chain<schedule::Stage<ops::StridedBatchDmaStage<ops::StridedStoreUses, false, kBypass>,
                                                       schedule::OnWorkers<0>>>,
                       ops::OneStridedBatchUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using StridedStoreUpdPipe = schedule::Pipeline<
    ops::StridedStoreUpdUses,
    schedule::Chain<
        schedule::Stage<ops::StridedBatchDmaStage<ops::StridedStoreUpdUses, false, kBypass>, schedule::OnWorkers<0>>>,
    ops::OneStridedBatchUnit>;

}
