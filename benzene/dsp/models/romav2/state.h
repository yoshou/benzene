#pragma once

#include <atomic>
#include <cstdint>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {

// The session's RoMa v2 state (Session::state's key): the call guard, the image slots' features of one patch grid,
// the coarse warp, the workspaces.
struct State {
    std::atomic<int> in_use;
    int patch_rows;  // the slots' grid (0: none)
    int patch_columns;
    bool filled[protocol::romav2::kImageSlots];
    runtime::HeapArray<_Float16> features;  // per slot [patches][kFeatureWidth], slot 1 right after slot 0
    vision_transformer::Workspace dinov3;   // width 1024
    vision_transformer::Workspace matcher;  // width kNarrowWidth
    runtime::HeapArray<int16_t> positions;  // RoPE positions (row entry, column entry) per frame layout row
    int position_capacity;
    // the match's buffers for the slots' grid (allocated with them; match_patches: their patches)
    int match_patches;
    runtime::HeapArray<_Float16> matcher_rows;  // the ViT-B's final norm [2 patches][kMatcherWidth]
    runtime::HeapArray<float> matched;          // m_A, m_B [2 patches][kMatchWidth]
    runtime::HeapArray<_Float16> query_tiles;   // the match attention's Q^T [query blocks][32 tiles]
    runtime::HeapArray<_Float16> key_tiles;     // K [key blocks][32 tiles]
    runtime::HeapArray<_Float16> value_tiles;   // V^T [32 tiles][key blocks]
    runtime::HeapArray<_Float16> tile_rows;     // per HVX thread 32 rows of kMatchWidth: a block's rows into tiles
    runtime::HeapArray<float> match_state;      // running outputs [query rows][kMatchWidth], then statistics
    runtime::HeapArray<float> embedding;        // the match embedding [patches][kMatchWidth]
    runtime::HeapArray<_Float16> dpt_tokens;    // the DPT's inputs [2][patches][kDinov3Hidden]
    runtime::HeapArray<float> hidden_rows;      // output_conv2.0's outputs [16 patches][32]
    bool coarse_ready;
    runtime::HeapArray<float> coarse;  // [4 rows][4 columns][kCoarseChannels]
    // the fine maps per slot: codes at 1, 1/2, 1/4 (64, 128, 256 channels), each with the convolutions' slack after it
    bool fine_ready[protocol::romav2::kImageSlots];
    int fine_pixels;  // the image's pixels the maps were allocated for
    runtime::HeapArray<uint8_t> fine[protocol::romav2::kImageSlots];
    runtime::HeapArray<uint8_t> fine_work;  // the VGG's intermediate maps
};

// The fine maps of an image of `pixels` pixels: per slot the offsets of scales 1, 2 and 4 in state->fine[slot].
size_t fine_map_offset(int pixels, int scale_index);

// The slots' features for a patch grid (all slots emptied when the grid changes); kNoMemory when out of memory.
runtime::Status prepare_slots(State * state, int patch_rows, int patch_columns);

// The RoPE positions of w's frame layout rows: a patch token (row, column) -> (1 + row, 1 + patch_rows + column), the
// special tokens and padding (0, 0); in state->positions.
runtime::Status set_positions(State * state, const vision_transformer::Workspace & w);

}  // namespace benzene::models::romav2
