#pragma once

#include "dsp/primitives/w8a8_linear/layout.h"
#include "dsp/primitives/w8a8_linear/linear.h"
#include "dsp/primitives/w8a8_linear/self_attention.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::w8a8_linear {

namespace ops = primitives::w8a8_linear;
using ops::AttnKTiles;
using ops::AttnVTiles;
using ops::I32LinearRef;
using ops::InMode;
using ops::kBiasBytes;
using ops::kTileBytes;
using ops::kVecsPerTile;
using ops::kWeightBytes;
using ops::LinearArgs;
using ops::LinearRef;
using ops::ln_4_rows;
using ops::OutMode;
using ops::quant_4_f32_to_quad;
using ops::quant_4_prescaled_to_quad;
using ops::SatLinearRef;
using ops::SelfAttnArgs;
using ops::StaticI32Args;
using ops::StaticI32Out;
using ops::unpack_quad_to_4_f32;

template <int kK, int kN, InMode kIn, OutMode kOut>
using W8A8LinearPipe = schedule::Pipeline<
    ops::LinearArgs,
    schedule::Chain<schedule::Stage<ops::QuantizeLinearInput<kK, kIn>, schedule::OnWorkers<0>, schedule::Split<4>,
                                    schedule::Ring<2>>,
                    schedule::Stage<ops::MultiplyLinear<kK, kN>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::WriteLinearOutput<kN, kOut>, schedule::OnWorkers<1>, schedule::Split<4>>>,
    ops::LinearUnits>;

template <int kK, int kN, StaticI32Out kOut>
using StaticI32LinearPipe = schedule::Pipeline<
    ops::StaticI32Args,
    schedule::Chain<schedule::Stage<ops::StaticI32Hmx<kK, kN>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<ops::StaticI32Write<kN, kOut>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    ops::StaticI32Units>;

template <int kMaxBlocks, int kHeads = 8, int kHeadDim = 32>
using PackKvPipe = schedule::Pipeline<
    ops::PackKvUses<kMaxBlocks, kHeads>,
    schedule::Chain<schedule::Stage<ops::PackKvStage<kMaxBlocks, kHeads, kHeadDim>, schedule::OnWorkers<0>>>,
    ops::PairBlockUnits<kHeads>>;

template <int kMaxBlocks, int kHeads = 8, int kHeadDim = 32>
using SelfAttnCorePipe = schedule::Pipeline<
    ops::SelfAttnUses<kMaxBlocks, kHeads>,
    schedule::Chain<
        schedule::Stage<ops::AttnPackQ<kMaxBlocks, kHeads, kHeadDim>, schedule::OnWorkers<0>, schedule::Ring<2>>,
        schedule::Stage<ops::AttnScores<kMaxBlocks, kHeads>, schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<ops::AttnSoftmax<kMaxBlocks, kHeads>, schedule::OnWorkers<1>, schedule::Ring<2>>,
        schedule::Stage<ops::AttnValues<kMaxBlocks, kHeads>, schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<ops::AttnUnpackOut<kMaxBlocks, kHeads, kHeadDim>, schedule::OnWorkers<2>>>,
    ops::PairBlockUnits<kHeads>>;

}
