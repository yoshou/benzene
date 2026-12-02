#pragma once

#include <atomic>
#include <cstdint>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {

struct State {
    std::atomic<int> in_use;
    int patch_rows;
    int patch_columns;
    bool filled[protocol::romav2::kImageSlots];
    runtime::HeapArray<_Float16> features;
    vision_transformer::Workspace dinov3;
    vision_transformer::Workspace matcher;
    runtime::HeapArray<int16_t> positions;
    int position_capacity;
    int match_patches;
    runtime::HeapArray<_Float16> matcher_rows;
    runtime::HeapArray<float> matched;
    runtime::HeapArray<_Float16> query_tiles;
    runtime::HeapArray<_Float16> key_tiles;
    runtime::HeapArray<_Float16> value_tiles;
    runtime::HeapArray<_Float16> tile_rows;
    runtime::HeapArray<float> match_state;
    runtime::HeapArray<float> embedding;
    runtime::HeapArray<_Float16> dpt_tokens;
    runtime::HeapArray<float> hidden_rows;
    bool coarse_ready;
    runtime::HeapArray<float> coarse;
    bool fine_ready[protocol::romav2::kImageSlots];
    int fine_pixels;
    runtime::HeapArray<uint8_t> fine[protocol::romav2::kImageSlots];
    runtime::HeapArray<uint8_t> fine_work;
};

size_t fine_map_offset(int pixels, int scale_index);

runtime::Status prepare_slots(State * state, int patch_rows, int patch_columns);

runtime::Status set_positions(State * state, const vision_transformer::Workspace & w);

}
