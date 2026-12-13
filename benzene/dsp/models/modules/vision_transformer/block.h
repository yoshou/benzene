#pragma once

#include "dsp/models/modules/vision_transformer/attention.h"
#include "dsp/models/modules/vision_transformer/mlp.h"
#include "dsp/models/modules/vision_transformer/projection.h"
#include "dsp/models/modules/vision_transformer/qkv.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::vision_transformer {

using protocol::vision_transformer::BlockKind;

template <class Rows = FrameRows>
struct Dinov2BlockForm {
    static constexpr int kWidth = kHidden;
    static constexpr float kEpsilon = 1e-6f;
    using Qkv = PlainQkv<kWidth, FrameRows, kEpsilon>;
    using Attention = AttentionEntries<FrameAttention<kWidth>, Rows, kWidth>;
    using Projection = FrameProjection<kWidth>;
};

template <BlockKind kKind>
struct BlockForm;
template <>
struct BlockForm<BlockKind::kDinov2> : Dinov2BlockForm<> {};
template <>
struct BlockForm<BlockKind::kFrame> {
    static constexpr int kWidth = kHidden;
    static constexpr float kEpsilon = 1e-5f;
    using Qkv = RopeQkv<FrameRows, FramePositions, kEpsilon>;
    using Attention = AttentionEntries<FrameAttention<kWidth>, FrameRows, kWidth>;
    using Projection = FrameProjection<kWidth>;
};
template <>
struct BlockForm<BlockKind::kGlobal> {
    static constexpr int kWidth = kHidden;
    static constexpr float kEpsilon = 1e-5f;
    using Qkv = RopeQkv<GlobalRows, GlobalPositions, kEpsilon>;
    using Attention = AttentionEntries<GlobalAttention<kWidth>, GlobalRows, kWidth>;
    using Projection = GlobalProjection<kWidth>;
};

template <class Form>
using BlockEntries =
    schedule::Sequence<schedule::Bound<QkvSchedule<3, Form::kWidth, true>, typename Form::Qkv>,
                       typename Form::Attention,
                       schedule::Bound<ProjectionSchedule<Form::kWidth, Form::kWidth, true>, typename Form::Projection>,
                       MlpEntries<Form::kWidth, Form::kEpsilon, Tokens<Form::kWidth>, BlockMlpParts>>;

using Dinov2BlockEntries = BlockEntries<BlockForm<BlockKind::kDinov2>>;

}
