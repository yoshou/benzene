#pragma once

#include <cstdint>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

// Attention over a vision_transformer::Workspace's tiles (the attention layout's Q^T / K / V^T) and a KV cache in the
// same layouts: query segments (tile-aligned layout rows) against key ranges, each range from the block's tiles or the
// cache, tile-aligned; primitives/attention.h on the runs of the ranges, in passes of a bounded number of key blocks
// merged in f32 (w->attention_state). The output rows (fp16, the layout's) into
// w->attention_output, times a factor per segment and head and an elementwise gate per row and column, if given.
namespace benzene::models::segment_attention {

struct KeyRange {
    int source;  // 0: the block's tiles, 1: the cache
    int first;   // its first key row (a tile boundary)
    int keys;
};

struct Segments {
    int count;
    const int * first;  // per segment its first layout row (a tile boundary)
    const int * rows;
    const int * range_first;  // per segment its ranges [range_first, + range_count) of `ranges`
    const int * range_count;
    const KeyRange * ranges;
    const float * scales;  // per segment and head the output's factor (nullptr: 1)
    const float * gates;   // per head and layout row its 64 factors (nullptr: none)
};

// A KV cache: per head K tiles [blocks][2], then (from `values`) V^T tiles [2][blocks] per head.
struct Cache {
    const uint8_t * keys;
    const uint8_t * values;
    int blocks;
};

// The attention of the layout_rows rows' segments.
runtime::Status attend(runtime::Session & session, vision_transformer::Workspace * w, int layout_rows,
                       const Segments & segments, const Cache & cache);

}  // namespace benzene::models::segment_attention
