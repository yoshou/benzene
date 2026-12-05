#pragma once

#include <cstdint>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"

#pragma GCC visibility push(hidden)
namespace benzene::models::romav2 {

struct RopeBlockValues : vision_transformer::BlockValues {
    const float * rope_table;
};

struct FramePositionTable {
    static runtime::Status run(const schedule::Placed<vision_transformer::Geometry,
                                                      schedule::Writes<vision_transformer::FramePositions>> & a) {
        int16_t * positions = a.write<vision_transformer::FramePositions>();
        for (int row = 0; row < a.frame_layout_rows; row++) {
            const int index = row % a.padded_frame_tokens;
            const int patch = index < a.tokens_per_frame ? index - a.special_tokens : -1;
            positions[2 * row] = static_cast<int16_t>(patch < 0 ? 0 : 1 + patch / a.patch_columns);
            positions[2 * row + 1] = static_cast<int16_t>(patch < 0 ? 0 : 1 + a.patch_rows + patch % a.patch_columns);
        }
        return {};
    }
};

template <int kWidth, float kEpsilon>
struct TableRopeQkv {
    static vision_transformer::QkvArguments of(
        const schedule::Placed<
            RopeBlockValues, schedule::Reads<vision_transformer::Tokens<kWidth>>,
            schedule::Reads<vision_transformer::FrameRows>, schedule::Reads<vision_transformer::FramePositions>,
            schedule::Writes<vision_transformer::RowScales>, schedule::Writes<vision_transformer::QueryTiles<kWidth>>,
            schedule::Writes<vision_transformer::KeyTiles<kWidth>>,
            schedule::Writes<vision_transformer::ValueTiles<kWidth>>> & a) {
        const RopeBlockValues & values = a;
        return vision_transformer::block_qkv(
            values, a.template read<vision_transformer::Tokens<kWidth>>(),
            a.template read<vision_transformer::FrameRows>(), values.frame_layout_rows, kEpsilon, nullptr,
            vision_transformer::Rope{2, a.template read<vision_transformer::FramePositions>(), {values.rope_table}},
            a.template write<vision_transformer::RowScales>(),
            a.template write<vision_transformer::QueryTiles<kWidth>>(),
            a.template write<vision_transformer::KeyTiles<kWidth>>(),
            a.template write<vision_transformer::ValueTiles<kWidth>>());
    }
};

template <int kWidthValue, float kEpsilonValue>
struct TableRopeForm {
    static constexpr int kWidth = kWidthValue;
    static constexpr float kEpsilon = kEpsilonValue;
    using Qkv = TableRopeQkv<kWidth, kEpsilon>;
    using Attention = vision_transformer::AttentionEntries<vision_transformer::FrameAttention<kWidth>,
                                                           vision_transformer::FrameRows, kWidth>;
    using Projection = vision_transformer::FrameProjection<kWidth>;
};

}
#pragma GCC visibility pop
