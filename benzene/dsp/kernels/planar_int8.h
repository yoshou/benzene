#pragma once

#include <type_traits>

#include "dsp/primitives/planar_int8/conv1x1.h"
#include "dsp/primitives/planar_int8/conv3x3.h"
#include "dsp/primitives/planar_int8/depthwise.h"
#include "dsp/primitives/planar_int8/elementwise.h"
#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/primitives/planar_int8/pool.h"
#include "dsp/primitives/planar_int8/resize.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::planar_int8 {

namespace ops = primitives::planar_int8;
using ops::ActMode;
using ops::AddArgs;
using ops::AddRef;
using ops::apply_act_cb;
using ops::avgpool2x_quad;
using ops::AvgPoolArgs;
using ops::CaArgs;
using ops::CaRef;
using ops::ContiguousDmaArgs;
using ops::Conv1x1Args;
using ops::Conv1x1StoreArgs;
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
using ops::DwArgs;
using ops::DwRef;
using ops::FixedTensor;
using ops::GlobalAvgPoolArgs;
using ops::kAddParamBytes;
using ops::kBiasBytes;
using ops::kConv3x3TU;
using ops::kDw3x3WeightsCbBytes;
using ops::kDw5x5WeightsCbBytes;
using ops::kDw7x7WeightsCbBytes;
using ops::kDwParamsG32U7CbBytes;
using ops::kDwParamsLinearCbBytes;
using ops::kDwParamsLutCbBytes;
using ops::kDwParamsPcCbBytes;
using ops::kFastAddParamBytes;
using ops::kFastAddTwoZpParamBytes;
using ops::kMulParamBytes;
using ops::kPack2x2Parts;
using ops::kPack3x3Parts;
using ops::kSignedAddParamBytes;
using ops::kTileBytes;
using ops::kVecsPerTile;
using ops::kWeightBytes;
using ops::kWorkers;
using ops::LutInplaceArgs;
using ops::make_stream_layout;
using ops::MaxPoolArgs;
using ops::MulArgs;
using ops::MulRef;
using ops::OutFp32Port;
using ops::pack_stem0_rgb_qg;
using ops::PadMode;
using ops::quads_per_row;
using ops::ResidentConvStream;
using ops::RgbStemArgs;
using ops::RowStem0Args;
using ops::RowStemMidArgs;
using ops::SppPoolArgs;
using ops::SrcBPort;
using ops::SrcPort;
using ops::StaticLayout;
using ops::StreamLayoutInfo;
using ops::tiles_for_hw;
using ops::TmpPort;
using ops::Upsample2xArgs;

template <int kInCb, int kOutCb, ActMode kAct = ActMode::kNone, int kGroups = 1, bool kUpdate = false,
          int kPairBatch = 1>
using Conv1x1Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<ops::Conv1x1Placed<kUpdate>,
                       schedule::Chain<schedule::Stage<
                           ops::Conv1x1PlainHmx<ops::Conv1x1Placed<kUpdate>, kInCb, kOutCb, kGroups, kPairBatch>,
                           schedule::OnDriver<0>>>,
                       ops::ColPairUnits<kOutCb, kGroups, kPairBatch>>,
    schedule::Pipeline<
        ops::Conv1x1Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::Conv1x1ActHmx<ops::Conv1x1Placed<kUpdate>, kInCb, kOutCb, kGroups, kPairBatch>,
                            schedule::OnDriver<0>, schedule::Ring<4>>,
            schedule::Stage<ops::Conv1x1ActHvx<ops::Conv1x1Placed<kUpdate>, kInCb, kOutCb, kAct, kGroups, kPairBatch>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::ColPairUnits<kOutCb, kGroups, kPairBatch>>>;

template <int kInCb, int kOutCb, class WStream, ActMode kAct = ActMode::kNone, int kGroups = 1, bool kUpdate = false,
          int kPairBatch = 1>
using StreamedConv1x1Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<ops::Conv1x1Placed<kUpdate>,
                       schedule::Chain<schedule::Stage<
                           ops::StreamedConv1x1PlainHmx<ops::Conv1x1Placed<kUpdate>, kInCb, kOutCb, WStream, kGroups>,
                           schedule::OnDriver<0>>>,
                       ops::OneConv1x1Unit>,
    schedule::Pipeline<ops::Conv1x1Placed<kUpdate>,
                       schedule::Chain<schedule::Stage<ops::StreamedConv1x1ActHmx<ops::Conv1x1Placed<kUpdate>, kInCb,
                                                                                  kOutCb, WStream, kGroups, kPairBatch>,
                                                       schedule::OnDriver<0>, schedule::Ring<4>>,
                                       schedule::Stage<ops::Conv1x1ActHvx<ops::Conv1x1Placed<kUpdate>, kInCb, kOutCb,
                                                                          kAct, kGroups, kPairBatch>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::ColPairUnits<kOutCb, kGroups, kPairBatch>>>;

template <int kInCb, int kOutCb, class WStream, ActMode kAct, runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using StreamedConv1x1ActStorePipe = schedule::Pipeline<
    ops::Conv1x1ActStoreUses,
    schedule::Chain<schedule::Stage<ops::StreamedConv1x1ActHmx<ops::Conv1x1ActStoreUses, kInCb, kOutCb, WStream, 1, 1>,
                                    schedule::OnDriver<0>, schedule::Ring<4>>,
                    schedule::Stage<ops::Conv1x1ActStoreHvx<ops::Conv1x1ActStoreUses, kInCb, kOutCb, kAct, 1, 1>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<4>>,
                    schedule::Stage<ops::DmaStoreConv1x1PairStage<kInCb, kOutCb, kBypass>, schedule::OnWorkers<1>>>,
    ops::ColPairUnits<kOutCb, 1, 1>>;

template <int kInCb, int kTileChunk, class WStream, ActMode kAct,
          runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using StreamedConv1x1Chunk1CbActStorePipe = schedule::Pipeline<
    ops::Conv1x1ActStoreUses,
    schedule::Chain<schedule::Stage<ops::StreamedConv1x1Chunk1CbHmx<kInCb, kTileChunk, WStream>, schedule::OnDriver<0>,
                                    schedule::Ring<4>>,
                    schedule::Stage<ops::Conv1x1Chunk1CbActStoreHvx<kTileChunk, kAct>, schedule::OnWorkers<0>,
                                    schedule::Split<kWorkers>, schedule::Ring<4>>,
                    schedule::Stage<ops::DmaStoreConv1x1Chunk1CbStage<kTileChunk, kBypass>, schedule::OnWorkers<1>>>,
    ops::TileChunkUnits<kTileChunk>>;

template <int kInCb, int kOutCb, int kTileChunk = 25, bool kSigned = false, int kPairBatch = 1>
using Conv1x1AddPipe =
    schedule::Pipeline<ops::Conv1x1UpdUses,
                       schedule::Chain<schedule::Stage<ops::Conv1x1AddHmx<kInCb, kOutCb, kTileChunk, kPairBatch>,
                                                       schedule::OnDriver<0>, schedule::Ring<2>>,
                                       schedule::Stage<ops::Conv1x1AddHvx<kTileChunk, kSigned, kPairBatch>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::AddChunkUnits<kOutCb, kTileChunk, kPairBatch>>;

template <int kInCb, int kOutCb, int kTileChunk, class WStream, bool kSigned = false, int kPairBatch = 1>
using StreamedConv1x1AddPipe = schedule::Pipeline<
    ops::Conv1x1UpdUses,
    schedule::Chain<schedule::Stage<ops::StreamedConv1x1AddHmx<kInCb, kOutCb, kTileChunk, WStream, kPairBatch>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::StreamedConv1x1AddHvx<kTileChunk, kSigned, kPairBatch>, schedule::OnWorkers<0>,
                                    schedule::Split<kWorkers>>>,
    ops::AddChunkUnits<kOutCb, kTileChunk, kPairBatch>>;

template <int kInCb, int kOutCb, int kTileChunk, class WStream, bool kSigned = false, int kPairBatch = 1,
          runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using StreamedConv1x1AddStorePipe = schedule::Pipeline<
    ops::Conv1x1AddStoreUses,
    schedule::Chain<
        schedule::Stage<
            ops::StreamedConv1x1AddHmx<kInCb, kOutCb, kTileChunk, WStream, kPairBatch, ops::Conv1x1AddStoreUses>,
            schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<ops::StreamedConv1x1AddStoreHvx<kTileChunk, kSigned, kPairBatch>, schedule::OnWorkers<0>,
                        schedule::Split<kWorkers>, schedule::Ring<2>>,
        schedule::Stage<ops::DmaStoreAddChunkStage<kTileChunk, kPairBatch, kBypass>, schedule::OnWorkers<1>>>,
    ops::AddChunkUnits<kOutCb, kTileChunk, kPairBatch>>;

template <int kInCb, int kOutCb, int kTileChunk, class WStream, bool kTwoZp = false, int kPairBatch = 1>
using StreamedConv1x1FastAddPipe = schedule::Pipeline<
    ops::Conv1x1UpdUses,
    schedule::Chain<schedule::Stage<ops::StreamedConv1x1AddHmx<kInCb, kOutCb, kTileChunk, WStream, kPairBatch>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::StreamedConv1x1FastAddHvx<kTileChunk, kTwoZp, kPairBatch>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::AddChunkUnits<kOutCb, kTileChunk, kPairBatch>>;

template <int kInCb, int kOutCb, int kTileChunk, class WStream, bool kTwoZp = false, int kPairBatch = 1,
          runtime::DmaBypass kBypass = runtime::DmaBypass::kSource>
using StreamedConv1x1FastAddStorePipe = schedule::Pipeline<
    ops::Conv1x1AddStoreUses,
    schedule::Chain<
        schedule::Stage<
            ops::StreamedConv1x1AddHmx<kInCb, kOutCb, kTileChunk, WStream, kPairBatch, ops::Conv1x1AddStoreUses>,
            schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<ops::StreamedConv1x1FastAddStoreHvx<kTileChunk, kTwoZp, kPairBatch>, schedule::OnWorkers<0>,
                        schedule::Split<kWorkers>, schedule::Ring<2>>,
        schedule::Stage<ops::DmaStoreAddChunkStage<kTileChunk, kPairBatch, kBypass>, schedule::OnWorkers<1>>>,
    ops::AddChunkUnits<kOutCb, kTileChunk, kPairBatch>>;

template <int kInW, int kStride, int kInCb, int kOutCb, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128, int kDil = 1, int kGroups = 1,
          bool kUpdate = false, int kRing = 2>
using Conv3x3Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<ops::Conv3x3Placed<kUpdate>,
                       schedule::Chain<schedule::Stage<ops::Pack3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride,
                                                                         kInCb, kTU, kPad, kDil, kGroups>,
                                                       schedule::OnWorkers<0>, schedule::Split<kPack3x3Parts<kInCb>>,
                                                       schedule::Ring<kRing>>,
                                       schedule::Stage<ops::Hmx3x3PlainStage<ops::Conv3x3Placed<kUpdate>, kInW, kStride,
                                                                             kInCb, kOutCb, kCbStart, kTU, kGroups>,
                                                       schedule::OnDriver<0>>>,
                       ops::TileBatchUnits<kInW, kStride, kTU>>,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<
                ops::Pack3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kInCb, kTU, kPad, kDil, kGroups>,
                schedule::OnWorkers<1>, schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<kRing>>,
            schedule::Stage<
                ops::Hmx3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kInCb, kOutCb, kCbStart, kTU, kGroups>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::Act3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kOutCb, kCbStart, kTU, kAct>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::TileBatchUnits<kInW, kStride, kTU>>>;

template <int kInW, int kStride, int kInCb, int kOutCb, class WStream, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128, int kDil = 1, int kGroups = 1,
          bool kUpdate = false, int kRing = 2>
using StreamedConv3x3Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<
                ops::Pack3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kInCb, kTU, kPad, kDil, kGroups>,
                schedule::OnWorkers<0>, schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<kRing>>,
            schedule::Stage<ops::StreamedHmx3x3PlainStage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kInCb, kOutCb,
                                                          WStream, kCbStart, kTU, kGroups>,
                            schedule::OnDriver<0>>>,
        ops::TileBatchUnits<kInW, kStride, kTU>>,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<
                ops::Pack3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kInCb, kTU, kPad, kDil, kGroups>,
                schedule::OnWorkers<1>, schedule::Split<kPack3x3Parts<kInCb>>, schedule::Ring<kRing>>,
            schedule::Stage<ops::StreamedHmx3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kInCb, kOutCb, WStream,
                                                     kCbStart, kTU, kGroups>,
                            schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::Act3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, kStride, kOutCb, kCbStart, kTU, kAct>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::TileBatchUnits<kInW, kStride, kTU>>>;

template <int kInW, int kDil, int kInCb, int kOutCb, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false>
using Conv3x3DilatedPipe = Conv3x3Pipe<kInW, 1, kInCb, kOutCb, 0, kConv3x3TU<kInCb>, kAct, kPad, kDil, 1, kUpdate>;

template <int kInW, int kStride, int kInCb, int kOutCb, int kGroups, ActMode kAct = ActMode::kNone,
          PadMode kPad = PadMode::kQuad128, bool kUpdate = false>
using Conv3x3GroupedPipe =
    Conv3x3Pipe<kInW, kStride, kInCb, kOutCb, 0, kConv3x3TU<kInCb>, kAct, kPad, 1, kGroups, kUpdate>;

template <int kH, int kW, int kCb, int kKernel, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false>
using GroupedHmx2dPipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackGrouped2dStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel, kPad>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<ops::HmxGrouped2dPlainStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel>,
                            schedule::OnDriver<0>>>,
        ops::Grouped2dUnits<kCb>>,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackGrouped2dStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel, kPad>,
                            schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<ops::HmxGrouped2dActStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel>,
                            schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::ActGrouped2dStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kAct>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::Grouped2dUnits<kCb>>>;

template <int kH, int kW, int kCb, int kKernel, class WStream, ActMode kAct = ActMode::kNone,
          PadMode kPad = PadMode::kQuad128, bool kUpdate = false>
using StreamedGroupedHmx2dPipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackGrouped2dStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel, kPad>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<
                ops::StreamedHmxGrouped2dPlainStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel, WStream>,
                schedule::OnDriver<0>>>,
        ops::Grouped2dUnits<kCb>>,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackGrouped2dStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel, kPad>,
                            schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<
                ops::StreamedHmxGrouped2dActStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kKernel, WStream>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::ActGrouped2dStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kAct>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::Grouped2dUnits<kCb>>>;

template <int kH, int kW, int kInCb, int kOutCb, class WStream, ActMode kAct = ActMode::kNone,
          PadMode kPad = PadMode::kQuad128, bool kUpdate = false, int kBandH = kH, bool kZcc = (kOutCb <= 2)>
using StreamedConv3x3SinglePipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<
                ops::PackDense3x3SingleStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kInCb, kPad, kBandH, kZcc>,
                schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<(kBandH < kH) ? 2 : 1>>,
            schedule::Stage<ops::StreamedHmxDense3x3SinglePlainStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kInCb, kOutCb,
                                                                     WStream, kBandH, kZcc>,
                            schedule::OnDriver<0>>>,
        ops::BatchDense3x3SingleUnits<kH, kBandH>>,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<
                ops::PackDense3x3SingleStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kInCb, kPad, kBandH, kZcc>,
                schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<(kBandH < kH) ? 2 : 1>>,
            schedule::Stage<ops::StreamedHmxDense3x3SingleActStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kInCb, kOutCb,
                                                                   WStream, kBandH, kZcc>,
                            schedule::OnDriver<0>, schedule::Ring<(kBandH < kH) ? 2 : 1>>,
            schedule::Stage<ops::ActDense3x3SingleStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kOutCb, kAct, kBandH>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::BatchDense3x3SingleUnits<kH, kBandH>>>;

template <int kH, int kW, int kCb, class WStream, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false, int kBandH = kH>
using StreamedGrouped3x3SinglePipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackGrouped3x3SingleStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kPad, kBandH>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<
                ops::StreamedHmxGrouped3x3SinglePlainStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, WStream, kBandH>,
                schedule::OnDriver<0>>>,
        ops::Grouped3x3SingleUnits<kH, kCb, kBandH>>,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackGrouped3x3SingleStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kPad, kBandH>,
                            schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<
                ops::StreamedHmxGrouped3x3SingleActStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, WStream, kBandH>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::ActGrouped3x3SingleStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kAct, kBandH>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::Grouped3x3SingleUnits<kH, kCb, kBandH>>>;

template <int kInW, int kInCb, int kOutCb, ActMode kAct = ActMode::kNone, int kCbStart = 0, int kTU = kConv3x3TU<kInCb>,
          bool kUpdate = false, runtime::DmaBypass kBypass = runtime::DmaBypass::kBoth>
using Conv2x2S2Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::Pack2x2S2Stage<ops::Conv3x3Placed<kUpdate>, kInW, kInCb, kTU>, schedule::OnWorkers<0>,
                            schedule::Split<kPack2x2Parts<kInCb>>, schedule::Ring<2>>,
            schedule::Stage<
                ops::Hmx2x2S2PlainStage<ops::Conv3x3Placed<kUpdate>, kInW, kInCb, kOutCb, kCbStart, kTU, kBypass>,
                schedule::OnDriver<0>>>,
        ops::TileBatchUnits<kInW, 2, kTU>>,
    schedule::Pipeline<
        ops::Conv3x3Placed<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::Pack2x2S2Stage<ops::Conv3x3Placed<kUpdate>, kInW, kInCb, kTU>, schedule::OnWorkers<1>,
                            schedule::Split<kPack2x2Parts<kInCb>>, schedule::Ring<2>>,
            schedule::Stage<
                ops::Hmx2x2S2ActStage<ops::Conv3x3Placed<kUpdate>, kInW, kInCb, kOutCb, kCbStart, kTU, kBypass>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::Act3x3Stage<ops::Conv3x3Placed<kUpdate>, kInW, 2, kOutCb, kCbStart, kTU, kAct>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::TileBatchUnits<kInW, 2, kTU>>>;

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

template <int kInW, int kOutCb, ActMode kAct = ActMode::kNone, int kTU = 4, bool kUpdate = false>
using RowStem4x4S4Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::RgbStemPlaced<kUpdate>,
        schedule::Chain<schedule::Stage<ops::PackStem4x4S4Stage<ops::RgbStemPlaced<kUpdate>, kInW, kTU>,
                                        schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<2>>,
                        schedule::Stage<ops::RgbStemHmxPlainStage<ops::RgbStemPlaced<kUpdate>, kInW / 4, 2, kOutCb, kTU,
                                                                  ops::Stem4x4Slot>,
                                        schedule::OnDriver<0>>>,
        ops::RgbStemUnits<kInW / 4, kTU>>,
    schedule::Pipeline<
        ops::RgbStemPlaced<kUpdate>,
        schedule::Chain<schedule::Stage<ops::PackStem4x4S4Stage<ops::RgbStemPlaced<kUpdate>, kInW, kTU>,
                                        schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
                        schedule::Stage<ops::RgbStemHmxActStage<ops::RgbStemPlaced<kUpdate>, kInW / 4, 2, kOutCb, kTU,
                                                                ops::Stem4x4Slot>,
                                        schedule::OnDriver<0>, schedule::Ring<2>>,
                        schedule::Stage<ops::RgbStemActStage<ops::RgbStemPlaced<kUpdate>, kInW / 4, kOutCb, kTU, kAct>,
                                        schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::RgbStemUnits<kInW / 4, kTU>>>;

template <int kInH, int kInW, int kOutCb, ActMode kAct = ActMode::kNone, int kOutRowsPerUnit = 32, bool kUpdate = false>
using RowStem7x7S2Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::RgbStemPlaced<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackStem7x7S2RowStage<ops::RgbStemPlaced<kUpdate>, kInH, kInW, kOutRowsPerUnit>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<ops::HmxStem7x7RowPlainStage<ops::RgbStemPlaced<kUpdate>, kInW, kOutCb, kOutRowsPerUnit>,
                            schedule::OnDriver<0>>>,
        ops::Stem7x7RowUnits<kOutRowsPerUnit>>,
    schedule::Pipeline<
        ops::RgbStemPlaced<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackStem7x7S2RowStage<ops::RgbStemPlaced<kUpdate>, kInH, kInW, kOutRowsPerUnit>,
                            schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<ops::HmxStem7x7RowActStage<ops::RgbStemPlaced<kUpdate>, kInW, kOutCb, kOutRowsPerUnit>,
                            schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::ActStem7x7RowStage<ops::RgbStemPlaced<kUpdate>, kInW, kOutCb, kOutRowsPerUnit, kAct>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::Stem7x7RowUnits<kOutRowsPerUnit>>>;

template <int kInH, int kInW, int kOutCb, class WStream, ActMode kAct = ActMode::kNone, int kOutRowsPerUnit = 32,
          bool kUpdate = false>
using StreamedRowStem7x7S2Pipe = std::conditional_t<
    kAct == ActMode::kNone,
    schedule::Pipeline<
        ops::RgbStemPlaced<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackStem7x7S2RowStage<ops::RgbStemPlaced<kUpdate>, kInH, kInW, kOutRowsPerUnit>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<ops::StreamedHmxStem7x7RowPlainStage<ops::RgbStemPlaced<kUpdate>, kInW, kOutCb,
                                                                 kOutRowsPerUnit, WStream>,
                            schedule::OnDriver<0>>>,
        ops::Stem7x7RowUnits<kOutRowsPerUnit>>,
    schedule::Pipeline<
        ops::RgbStemPlaced<kUpdate>,
        schedule::Chain<
            schedule::Stage<ops::PackStem7x7S2RowStage<ops::RgbStemPlaced<kUpdate>, kInH, kInW, kOutRowsPerUnit>,
                            schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
            schedule::Stage<
                ops::StreamedHmxStem7x7RowActStage<ops::RgbStemPlaced<kUpdate>, kInW, kOutCb, kOutRowsPerUnit, WStream>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<ops::ActStem7x7RowStage<ops::RgbStemPlaced<kUpdate>, kInW, kOutCb, kOutRowsPerUnit, kAct>,
                            schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::Stem7x7RowUnits<kOutRowsPerUnit>>>;

template <int kInH, int kInW, int kOutCb, class WStream, class RgbStream, int kOutRowsPerUnit = 16>
using StreamedRowStem7x7S2FromStreamPipe = schedule::Pipeline<
    ops::RgbStemStreamUses,
    schedule::Chain<schedule::Stage<ops::TakeRgbStripStage<RgbStream>, schedule::OnDriver<1>, schedule::Ring<2>>,
                    schedule::Stage<ops::PackStem7x7S2StreamStage<kInH, kInW, kOutRowsPerUnit>, schedule::OnWorkers<0>,
                                    schedule::Split<kWorkers>, schedule::Ring<2>>,
                    schedule::Stage<ops::StreamedHmxStem7x7RowFromStreamPlainStage<kInW, kOutCb, kOutRowsPerUnit,
                                                                                   WStream, RgbStream>,
                                    schedule::OnDriver<0>>>,
    ops::Stem7x7RowUnits<kOutRowsPerUnit>>;

template <int kH, int kW, int kCb, int kStride = 1, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false>
using Dw3x3Pipe = schedule::Pipeline<
    ops::DwPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::Dw3x3Stage<ops::DwPlaced<kUpdate>, kH, kW, kCb, kStride, kAct, kPad>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneDwUnit>;

template <int kH, int kW, int kCb, int kStride = 1, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false>
using Dw5x5Pipe = schedule::Pipeline<
    ops::DwPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::Dw5x5Stage<ops::DwPlaced<kUpdate>, kH, kW, kCb, kStride, kAct, kPad>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneDwUnit>;

template <int kH, int kW, int kCb, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false>
using Dw7x7Pipe =
    schedule::Pipeline<ops::DwPlaced<kUpdate>,
                       schedule::Chain<schedule::Stage<ops::Dw7x7Stage<ops::DwPlaced<kUpdate>, kH, kW, kCb, kAct, kPad>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::OneDwUnit>;

template <int kH, int kW, int kCb, class WStream, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false>
using StreamedDw7x7ToeplitzHmxPipe = schedule::Pipeline<
    ops::Conv3x3Placed<kUpdate>,
    schedule::Chain<schedule::Stage<ops::TakeConvWPtrStage<ops::Conv3x3Placed<kUpdate>, WStream>, schedule::OnDriver<1>,
                                    schedule::Ring<2>>,
                    schedule::Stage<ops::PackDw7x7ToeplitzStage<ops::Conv3x3Placed<kUpdate>, kH, kW, kCb, kPad>,
                                    schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
                    schedule::Stage<ops::StreamedHmxDw7x7ToeplitzStage<ops::Conv3x3Placed<kUpdate>, kCb, WStream>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::UnpackDw7x7ToeplitzStage<ops::Conv3x3Placed<kUpdate>, kCb, kAct>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::Grouped2dUnits<kCb>>;

template <int kH, int kW, int kCb, class WStream, ActMode kAct = ActMode::kNone, PadMode kPad = PadMode::kQuad128,
          bool kUpdate = false>
using StreamedDw7x7ToeplitzPreExpPipe = schedule::Pipeline<
    ops::Dw7x7PreExpPlaced<kUpdate>,
    schedule::Chain<
        schedule::Stage<ops::PackDw7x7ToeplitzActStage<ops::Dw7x7PreExpPlaced<kUpdate>, kH, kW, kCb, kPad>,
                        schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
        schedule::Stage<ops::StreamedHmxDw7x7ToeplitzPreExpStage<ops::Dw7x7PreExpPlaced<kUpdate>, kCb, WStream>,
                        schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<ops::UnpackDw7x7ToeplitzStage<ops::Dw7x7PreExpPlaced<kUpdate>, kCb, kAct>,
                        schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::Grouped2dUnits<kCb>>;

template <int kInH, int kInW, int kCb, bool kUpdate = false>
using MaxPool2x2S2Pipe = schedule::Pipeline<
    ops::MaxPoolPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::MaxPool2x2S2Stage<ops::MaxPoolPlaced<kUpdate>, kInH, kInW, kCb>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneMaxPoolUnit>;

template <int kInH, int kInW, int kCb, PadMode kPad = PadMode::kNone, bool kUpdate = false>
using MaxPool3x3S2Pipe = schedule::Pipeline<
    ops::MaxPoolPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::MaxPool3x3S2Stage<ops::MaxPoolPlaced<kUpdate>, kInH, kInW, kCb, kPad>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneMaxPoolUnit>;

template <int kH, int kW, int kCb, bool kUpdate = false>
using MaxPool5x5S1Pipe =
    schedule::Pipeline<ops::SppPoolPlaced<kUpdate>,
                       schedule::Chain<schedule::Stage<ops::MaxPool5x5S1Stage<ops::SppPoolPlaced<kUpdate>, kH, kW, kCb>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::OneSppUnit>;

template <int kH, int kW, int kCb>
using SppMaxPoolPipe =
    schedule::Pipeline<ops::SppPoolUses,
                       schedule::Chain<schedule::Stage<ops::SppMaxPoolStage<kH, kW, kCb>, schedule::OnWorkers<0>,
                                                       schedule::Split<kWorkers>>>,
                       ops::OneSppUnit>;

template <bool kUpdate = false>
using AvgPool2x2S2Pipe =
    schedule::Pipeline<ops::AvgPoolPlaced<kUpdate>,
                       schedule::Chain<schedule::Stage<ops::AvgPoolStage<ops::AvgPoolPlaced<kUpdate>>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::AvgPoolUnits>;

template <int kH, int kW, int kCb, bool kOutFp32 = true, bool kUpdate = false>
using GlobalAvgPoolPipe = std::conditional_t<
    kOutFp32,
    schedule::Pipeline<
        ops::GlobalAvgPoolFp32Uses,
        schedule::Chain<schedule::Stage<ops::GlobalAvgPoolStage<ops::GlobalAvgPoolFp32Uses, kH, kW, kCb, true>,
                                        schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
        ops::OneGapUnit>,
    schedule::Pipeline<ops::GlobalAvgPoolU8Placed<kUpdate>,
                       schedule::Chain<schedule::Stage<
                           ops::GlobalAvgPoolStage<ops::GlobalAvgPoolU8Placed<kUpdate>, kH, kW, kCb, false>,
                           schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::OneGapUnit>>;

template <int kInH, int kInW, int kCb, bool kUpdate = false>
using Upsample2xPipe = schedule::Pipeline<
    ops::Upsample2xPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::Upsample2xStage<ops::Upsample2xPlaced<kUpdate>, kInH, kInW, kCb>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneUpsampleUnit>;

template <int kInH, int kInW, int kCb, bool kUpdate = false>
using Bilinear2xPipe = schedule::Pipeline<
    ops::Upsample2xPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::Bilinear2xStage<ops::Upsample2xPlaced<kUpdate>, kInH, kInW, kCb>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneUpsampleUnit>;

template <int kInH, int kInW, int kOutCb, bool kUpdate = false>
using DepthToSpace2xPipe = schedule::Pipeline<
    ops::Upsample2xPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::DepthToSpace2xStage<ops::Upsample2xPlaced<kUpdate>, kInH, kInW, kOutCb>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneUpsampleUnit>;

template <int kInH, int kInW, int kInCb, bool kUpdate = false>
using SpaceToDepth2xPipe = schedule::Pipeline<
    ops::Upsample2xPlaced<kUpdate>,
    schedule::Chain<schedule::Stage<ops::SpaceToDepth2xStage<ops::Upsample2xPlaced<kUpdate>, kInH, kInW, kInCb>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneUpsampleUnit>;

template <int kOutCb, int kCbStart = 0, ActMode kAct = ActMode::kG32U8>
using LutInplacePipe =
    schedule::Pipeline<ops::LutInplaceUses,
                       schedule::Chain<schedule::Stage<ops::LutInplaceStage<kOutCb, kCbStart, kAct>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::OneLutUnit>;

template <int kCb, bool kInplace = true, bool kSigned = true, bool kUpdate = kInplace>
using AddPipe = schedule::Pipeline<
    ops::AddPlaced<kInplace, kUpdate>,
    schedule::Chain<schedule::Stage<ops::AddStage<ops::AddPlaced<kInplace, kUpdate>, kCb, kInplace, kSigned>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneAddUnit>;

template <int kCb, bool kInplace = true, bool kUpdate = kInplace>
using FastAddPipe = schedule::Pipeline<
    ops::AddPlaced<kInplace, kUpdate>,
    schedule::Chain<schedule::Stage<ops::FastAddStage<ops::AddPlaced<kInplace, kUpdate>, kCb, kInplace>,
                                    schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    ops::OneAddUnit>;

template <int kCb, bool kUpdate = false>
using MulPipe = schedule::Pipeline<ops::MulPlaced<kUpdate>,
                                   schedule::Chain<schedule::Stage<ops::MulStage<ops::MulPlaced<kUpdate>, kCb>,
                                                                   schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                                   ops::OneMulUnit>;

template <int kCb, bool kUpdate = false>
using MulChannelPipe =
    schedule::Pipeline<ops::MulPlaced<kUpdate>,
                       schedule::Chain<schedule::Stage<ops::MulChannelStage<ops::MulPlaced<kUpdate>, kCb>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::OneMulUnit>;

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

template <int kCb, bool kUpdate = true>
using CopyPlanesPipe =
    schedule::Pipeline<ops::CopyPlanesPlaced<kUpdate>,
                       schedule::Chain<schedule::Stage<ops::CopyPlanesStage<ops::CopyPlanesPlaced<kUpdate>, kCb>,
                                                       schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       ops::OneCopyUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination, bool kUpdate = false>
using DmaLoadPlanesPipe = schedule::Pipeline<
    ops::DmaLoadPlaced<ops::DmaPlanesArgs, kUpdate>,
    schedule::Chain<schedule::Stage<ops::DmaPlanesStage<ops::DmaLoadPlaced<ops::DmaPlanesArgs, kUpdate>, true, kBypass>,
                                    schedule::OnWorkers<0>>>,
    ops::OneDmaUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource, bool kUpdate = false>
using DmaStorePlanesPipe = schedule::Pipeline<
    ops::DmaStorePlaced<ops::DmaPlanesArgs, kUpdate>,
    schedule::Chain<schedule::Stage<
        ops::DmaPlanesStage<ops::DmaStorePlaced<ops::DmaPlanesArgs, kUpdate>, false, kBypass>, schedule::OnWorkers<0>>>,
    ops::OneDmaUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination, bool kUpdate = false>
using ContiguousLoadPipe =
    schedule::Pipeline<ops::DmaLoadPlaced<ops::ContiguousDmaArgs, kUpdate>,
                       schedule::Chain<schedule::Stage<
                           ops::ContiguousDmaStage<ops::DmaLoadPlaced<ops::ContiguousDmaArgs, kUpdate>, true, kBypass>,
                           schedule::OnWorkers<0>>>,
                       ops::OneContiguousUnit>;

template <runtime::DmaBypass kBypass = runtime::DmaBypass::kSource, bool kUpdate = false>
using ContiguousStorePipe = schedule::Pipeline<
    ops::DmaStorePlaced<ops::ContiguousDmaArgs, kUpdate>,
    schedule::Chain<
        schedule::Stage<ops::ContiguousDmaStage<ops::DmaStorePlaced<ops::ContiguousDmaArgs, kUpdate>, false, kBypass>,
                        schedule::OnWorkers<0>>>,
    ops::OneContiguousUnit>;

}
