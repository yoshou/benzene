#pragma once

#include <cstdint>

#include "dsp/models/modules/vision_transformer/block.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"

namespace benzene::models::romav2 {

struct RopeBlockValues : vision_transformer::BlockValues {
    const float * rope_table;
};

struct FramePositionTable {
    static void run(const schedule::Placed<vision_transformer::Geometry,
                                                      schedule::Writes<vision_transformer::FramePositions>> & a) {
        int16_t * positions = a.write<vision_transformer::FramePositions>();
        for (int row = 0; row < a.frame_layout_rows; row++) {
            const int index = row % a.padded_frame_tokens;
            const int patch = index < a.tokens_per_frame ? index - a.special_tokens : -1;
            positions[2 * row] = static_cast<int16_t>(patch < 0 ? 0 : 1 + patch / a.patch_columns);
            positions[2 * row + 1] = static_cast<int16_t>(patch < 0 ? 0 : 1 + a.patch_rows + patch % a.patch_columns);
        }
    }
};

template <float kEpsilon>
struct TableRopeQkv {
    static vision_transformer::QkvValues of(const RopeBlockValues & a) {
        return vision_transformer::block_qkv(a, a.frame_layout_rows, kEpsilon, nullptr,
                                             vision_transformer::Rope{2, {a.rope_table}});
    }
};

template <int kWidth, float kEpsilon>
using TableRopeQkvEntry = schedule::Bound<vision_transformer::QkvSchedule<3, kWidth, true, true>,
                                          TableRopeQkv<kEpsilon>, vision_transformer::Tokens<kWidth>,
                                          vision_transformer::FrameRows, vision_transformer::FramePositions,
                                          vision_transformer::RowScales, vision_transformer::QueryTiles<kWidth>,
                                          vision_transformer::KeyTiles<kWidth>, vision_transformer::ValueTiles<kWidth>>;

template <int kWidthValue, float kEpsilonValue>
struct TableRopeForm {
    static constexpr int kWidth = kWidthValue;
    static constexpr float kEpsilon = kEpsilonValue;
    using Qkv = TableRopeQkvEntry<kWidth, kEpsilon>;
    using Attention = vision_transformer::AttentionEntries<vision_transformer::FrameAttention<kWidth>,
                                                           vision_transformer::FrameRows, kWidth>;
    using Projection = vision_transformer::FrameProjectionEntry<kWidth>;
};

}
