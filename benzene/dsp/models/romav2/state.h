#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/runtime/heap.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {

struct State {
    int patch_rows;
    int patch_columns;
    bool filled[protocol::romav2::kImageSlots];
    runtime::HeapArray<_Float16> features;
    bool coarse_ready;
    runtime::HeapArray<float> coarse;
    bool fine_ready[protocol::romav2::kImageSlots];
    int fine_height;
    int fine_width;
    runtime::HeapArray<uint8_t> fine[protocol::romav2::kImageSlots];
};

size_t fine_map_offset(int pixels, int scale_index);

}
