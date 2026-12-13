#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/abot_recon/blocks.h"
#include "dsp/models/abot_recon/state.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/segment_attention.h"
#include "dsp/models/modules/vision_transformer/half_rows.h"
#include "dsp/models/modules/vision_transformer/projection.h"
#include "dsp/models/modules/vision_transformer/qkv.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {

namespace head_part = protocol::abot_recon::head_part;
namespace conv = kernels::convolution_fp16;
namespace vt = vision_transformer;
using protocol::abot_recon::kBlockReferences;
using protocol::abot_recon::kHeadBlocks;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

constexpr int kRowItemTokens = 16;

constexpr vt::Geometry head_geometry(int patch_rows, int patch_columns) {
    return vt::frame_geometry(1, kRegisterTokens + patch_rows * patch_columns, patch_rows, patch_columns,
                              kRegisterTokens);
}

constexpr int kPlannedPatchRows = 20;
constexpr int kPlannedPatchColumns = 36;

struct HeadValues : vt::Geometry {
    const LayerWeights * blocks;
    LayerWeights head;
    const _Float16 * decoder_rows;
};

template <class... Edges>
using Head = schedule::Placed<HeadValues, Edges...>;

struct InputProjection {
    static vt::ProjectionArguments of(const Head<Writes<vt::RowScales>, Writes<vt::Tokens<kHidden>>> & a) {
        const HeadValues & values = a;
        return {values.decoder_rows,
                nullptr,
                values.tokens,
                values.head.part<_Float16>(head_part::kInputInverseScale),
                a.write<vt::RowScales>(),
                values.head.part<uint8_t>(head_part::kInputWeights),
                values.head.part<float>(head_part::kInputScales),
                values.head.part<float>(head_part::kInputBias),
                a.write<vt::Tokens<kHidden>>()};
    }
};

struct HeadBlocks {
    static constexpr int count(const HeadValues &) { return kHeadBlocks; }
};

struct HeadBlock {
    static vt::BlockValues of(const HeadValues & a, int block) { return {a, a.blocks[block]}; }
};

struct HeadQkv {
    static vt::QkvArguments of(
        const schedule::Placed<vt::BlockValues, Reads<vt::Tokens<kHidden>>, Reads<vt::FrameRows>,
                               Reads<vt::FramePositions>, Writes<vt::RowScales>, Writes<vt::QueryTiles<kHidden>>,
                               Writes<vt::KeyTiles<kHidden>>, Writes<vt::ValueTiles<kHidden>>> & a) {
        const vt::BlockValues & values = a;
        return vt::block_qkv(values, a.read<vt::Tokens<kHidden>>(), a.read<vt::FrameRows>(), values.frame_layout_rows,
                             kBlockEpsilon, nullptr, vt::Rope{2, a.read<vt::FramePositions>(), {vt::kRopeTable.data()}},
                             a.write<vt::RowScales>(), a.write<vt::QueryTiles<kHidden>>(),
                             a.write<vt::KeyTiles<kHidden>>(), a.write<vt::ValueTiles<kHidden>>());
    }
};

using HeadBlockEntries = schedule::Sequence<
    schedule::Bound<vt::QkvSchedule<3, kHidden, false>, HeadQkv>, FrameAttentionEntries<segment_attention::Unweighted>,
    schedule::Bound<vt::ProjectionSchedule<kHidden, kHidden, true>, vt::FrameProjection<kHidden>>, BlockMlpEntries>;

struct HeadRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kHidden * sizeof(_Float16);
    }
};

template <int kWidth>
struct HeadOutputRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kWidth * sizeof(_Float16);
    }
};

struct HalfOf {
    static vt::HalfRowsArguments of(const Head<Reads<vt::Tokens<kHidden>>, Writes<HeadRows>> & a) {
        return {a.read<vt::Tokens<kHidden>>(), a.write<HeadRows>(), a.tokens, kHidden};
    }
};

template <int kWidth>
struct OutputOf {
    static fp16_maps::Values<conv::ToRows<kWidth>> of(const HeadValues & a) {
        return {1, a.tokens, 1, a.tokens, a.head.part<uint8_t>(head_part::kOutputWeights)};
    }
};

template <int kWidth>
using HeadDecoderEntries = schedule::Sequence<
    schedule::Bound<vt::ProjectionSchedule<kOutputWidth, kHidden, false>, InputProjection>,
    schedule::Repeat<HeadBlocks, schedule::With<HeadBlock, HeadBlockEntries>>,
    schedule::Bound<vt::HalfRowsSchedule<kHidden, kRowItemTokens>, HalfOf>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHidden, 1, 1, 1, kWidth, 4, false, true>, conv::ToRows<kWidth>,
                                  OutputOf<kWidth>, HeadRows, HeadOutputRows<kWidth>>>;

inline runtime::Status head_layers(runtime::Session & session, const int32_t * references, LayerWeights * blocks,
                                   LayerWeights & head) {
    if (const runtime::Status resolved = layers_in_model<kBlockReferences>(session, references, kHeadBlocks, blocks);
        !resolved) {
        return resolved;
    }
    const runtime::Result<LayerWeights> parts = layer_in_model(session, references + kHeadBlocks * kBlockReferences);
    if (!parts) return std::unexpected(parts.error());
    head = *parts;
    return {};
}

template <class S>
runtime::Status segments_fit(const vt::Geometry & g) {
    return segment_attention::plan_status<S>(segment_attention::plan_of<S>(S::values(g)));
}

}
