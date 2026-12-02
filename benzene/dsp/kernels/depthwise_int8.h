#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/primitives/depthwise_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

// 5x5 depthwise convolutions of uint8 NHWC maps on HVX (primitives/depthwise_int8.h): a band of output rows per lane.
namespace benzene::kernels::depthwise_int8 {

using primitives::depthwise_int8::Layer;
using primitives::depthwise_int8::Prepared;

constexpr size_t kVtcmBudget = size_t{7} << 20;  // a call's VTCM: the bands' slots and the prepared weights

template <int kC>
using Schedule = schedule::Pipeline<
    primitives::depthwise_int8::Arguments<kC>,
    schedule::Chain<schedule::Stage<primitives::depthwise_int8::Convolution<kC>, schedule::OnWorkers<0>>>>;

// The layer on the map (input_stride bytes per pixel, the first kC channels) into out [height][width][kC]: its
// weights prepared into `prepared` (the caller's) and copied into a frame's region, then a band per lane.
template <int kC>
runtime::Status run(runtime::Session & session, const Layer & layer, const uint8_t * input, int height, int width,
                    int input_stride, uint8_t * out, Prepared<kC> * prepared) {
    using primitives::depthwise_int8::Arguments;
    using primitives::depthwise_int8::band_memory;
    using primitives::depthwise_int8::prepare;
    using primitives::depthwise_int8::PreparedRegion;
    using vector::Vector;
    static_assert(kC == 32 || kC == 64 || kC % 128 == 0);
    if (kC < 128 && input_stride != kC) return std::unexpected(runtime::Error::kBadParameter);
    const size_t slot_bytes = (band_memory<kC>(width).bytes() + 3 * 128 - 1) / (3 * 128) * 128;
    constexpr size_t kPreparedBytes = (sizeof(Prepared<kC>) + 127) / 128 * 128;
    const int blocks = (height + 3) / 4;
    const int bands = blocks < schedule::kLanes ? blocks : schedule::kLanes;
    if (3 * slot_bytes * static_cast<size_t>(bands) + kPreparedBytes > kVtcmBudget) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    schedule::Frame<PreparedRegion<kC>> frame(session);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    prepare<kC>(layer, prepared);
    const auto * from = reinterpret_cast<const Vector<uint8_t> *>(prepared);
    auto * to = reinterpret_cast<Vector<uint8_t> *>(frame.template get<PreparedRegion<kC>>());
    for (size_t v = 0; v < kPreparedBytes / 128; v++) to[v] = from[v];
    const Arguments<kC> a{input, height, width, input_stride, out, slot_bytes, bands};
    return Schedule<kC>::run(frame, a, bands);
}

// The same, allocating the prepared weights' buffer for the call.
template <int kC>
runtime::Status run(runtime::Session & session, const Layer & layer, const uint8_t * input, int height, int width,
                    int input_stride, uint8_t * out) {
    const runtime::HeapObject<Prepared<kC>> prepared = runtime::allocate_object<Prepared<kC>>(128);
    if (!prepared) return std::unexpected(runtime::Error::kNoMemory);
    return run<kC>(session, layer, input, height, width, input_stride, out, prepared.get());
}

}  // namespace benzene::kernels::depthwise_int8
