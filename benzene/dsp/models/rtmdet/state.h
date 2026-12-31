#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/rtmdet/graphs.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/status.h"
#include "dsp/tile/cnn_int8.h"

namespace benzene::models::rtmdet {

struct State {
    int capacity = 0;
    runtime::HeapArray<uint8_t> c3;
    runtime::HeapArray<uint8_t> c4;
    runtime::HeapArray<uint8_t> c5;

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const int cap = (batch < 5) ? 5 : batch;
        auto alloc = [](runtime::HeapArray<uint8_t> & buf, size_t bytes) {
            return runtime::allocate(buf, tile::cnn_int8::round_up_tile(bytes), tile::kTileBytes);
        };
        if (!alloc(c3, static_cast<size_t>(cap) * kC3ImgBytes) || !alloc(c4, static_cast<size_t>(cap) * kC4ImgBytes) ||
            !alloc(c5, static_cast<size_t>(cap) * kC5ImgBytes)) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        runtime::flush_data_cache();
        capacity = cap;
        return {};
    }
};

}
