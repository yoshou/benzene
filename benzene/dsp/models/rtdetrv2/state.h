#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/rtdetrv2/graphs.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/status.h"
#include "dsp/tile/cnn_int8.h"

namespace benzene::models::rtdetrv2 {

struct State {
    int capacity = 0;
    runtime::HeapArray<uint8_t> p3_ddr;
    runtime::HeapArray<uint8_t> c3_ddr;
    runtime::HeapArray<uint8_t> l4_ddr;
    runtime::HeapArray<uint8_t> l5_ddr;
    runtime::HeapArray<uint8_t> memory_u8;

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const int cap = (batch < 2) ? 2 : batch;
        auto alloc = [](runtime::HeapArray<uint8_t> & buf, size_t bytes) {
            return runtime::allocate(buf, tile::cnn_int8::round_up_tile(bytes), tile::kTileBytes);
        };
        if (!alloc(p3_ddr, static_cast<size_t>(cap) * kP3ImgBytes) ||
            !alloc(c3_ddr, static_cast<size_t>(cap) * kC3ImgBytes) ||
            !alloc(l4_ddr, static_cast<size_t>(cap) * kL4ImgBytes) ||
            !alloc(l5_ddr, static_cast<size_t>(cap) * kL5ImgBytes) ||
            !alloc(memory_u8, static_cast<size_t>(cap) * kMemImgBytes)) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        runtime::flush_data_cache();
        capacity = cap;
        return {};
    }
};

}
