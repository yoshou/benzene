#pragma once

#include <cstdint>

#include "dsp/models/abot_recon/state.h"
#include "dsp/models/modules/segment_attention.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"

#pragma GCC visibility push(hidden)
namespace benzene::models::abot_recon {

constexpr float kBlockEpsilon = 1e-6f;

template <class W>
struct FrameSegments {
    using Values = vision_transformer::Geometry;
    using Block = vision_transformer::BlockValues;
    using Weights = W;
    static constexpr int kMaximumSegments = 1;
    static constexpr int kMaximumRanges = 1;

    template <class Sink>
    static constexpr void segments(const vision_transformer::Geometry & g, Sink & sink) {
        sink.segment(0, g.tokens);
        sink.range(0, 0, g.tokens);
    }
    static constexpr int layout_rows(const vision_transformer::Geometry & g) { return g.frame_layout_rows; }
    static constexpr int cache_capacity(const vision_transformer::Geometry &) { return 0; }
    static constexpr vision_transformer::Geometry values(const vision_transformer::Geometry & g) { return g; }
    static const uint8_t * cache_keys(const vision_transformer::BlockValues &) { return nullptr; }
    static const uint8_t * cache_values(const vision_transformer::BlockValues &) { return nullptr; }
};

template <class W>
using FrameAttentionEntries =
    schedule::With<segment_attention::PlanOf<FrameSegments<W>>, segment_attention::Entries<FrameSegments<W>>>;

using BlockMlpEntries = vision_transformer::MlpEntries<kHidden, kBlockEpsilon, vision_transformer::Tokens<kHidden>,
                                                       vision_transformer::BlockMlpParts>;

struct FramePositionTable {
    static runtime::Status run(const schedule::Placed<vision_transformer::Geometry,
                                                      schedule::Writes<vision_transformer::FramePositions>> & a) {
        int16_t * positions = a.write<vision_transformer::FramePositions>();
        for (int row = 0; row < a.frame_layout_rows; row++) {
            const int token = row % a.padded_frame_tokens;
            vision_transformer::write_rope_position(positions, row, token < a.tokens_per_frame ? token : 0, a);
        }
        return {};
    }
};

}
#pragma GCC visibility pop
