#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/yolo11m_seg/graphs.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/status.h"
#include "benzene/protocol.h"

namespace benzene::models::yolo11m_seg {

struct LoadedModel {
    ConvRef convs[protocol::yolo11m_seg::kSatConvs];
    AddRef adds[protocol::yolo11m_seg::kFastAdds];
    w8a8::LinearRef psa_lins[protocol::yolo11m_seg::kPsaLinears];
    PsaMetaRef psa_meta;
    w8a8::I32LinearRef head_i32[protocol::yolo11m_seg::kHeadI32];
    const float * proto_q;
};

struct State {
    int capacity = 0;
    runtime::HeapArray<uint8_t> arena;
    uint8_t * p3 = nullptr;
    uint8_t * m5 = nullptr;
    uint8_t * p4 = nullptr;
    uint8_t * p5 = nullptr;
    uint8_t * n4 = nullptr;
    uint8_t * m17 = nullptr;

    bool model_cached = false;
    const uint8_t * cached_slot0_base = nullptr;
    uint32_t cached_slot0_bytes = 0;
    int32_t cached_refs[protocol::yolo11m_seg::kReferences] = {};
    LoadedModel model{};

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const auto cap = static_cast<size_t>((batch < 4) ? 4 : batch);
        // Stagger 4 KiB-multiple slices by 128 B to avoid UDMA page-stride aliasing.
        auto step = [](size_t bytes) {
            const size_t aligned = (bytes + 127) & ~size_t{127};
            return ((aligned & 4095) == 0) ? (aligned + 128) : aligned;
        };
        const size_t s_p3 = step(cap * kP3ImgBytes);
        const size_t s_m5 = step(cap * kM5ImgBytes);
        const size_t s_p4 = step(cap * kP4ImgBytes);
        const size_t s_p5 = step(cap * kP5ImgBytes);
        const size_t s_n4 = step(cap * kN4ImgBytes);
        const size_t s_m17 = step(cap * kM17ImgBytes);
        const size_t total = 128 + s_p3 + s_m5 + s_p4 + s_p5 + s_n4 + s_m17;
        if (!runtime::allocate(arena, total, 128)) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        uint8_t * cur = arena.get() + 128;
        p3 = cur;
        cur += s_p3;
        m5 = cur;
        cur += s_m5;
        p4 = cur;
        cur += s_p4;
        p5 = cur;
        cur += s_p5;
        n4 = cur;
        cur += s_n4;
        m17 = cur;
        runtime::flush_data_cache();
        capacity = static_cast<int>(cap);
        return {};
    }
};

}
