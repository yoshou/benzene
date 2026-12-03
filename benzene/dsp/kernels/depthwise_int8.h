#pragma once

#include <cstddef>

#include "dsp/primitives/depthwise_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::kernels::depthwise_int8 {

using primitives::depthwise_int8::Filter;
using primitives::depthwise_int8::Layer;
using primitives::depthwise_int8::Shape;

template <Layer L>
using Schedule = schedule::Pipeline<
    primitives::depthwise_int8::RunArguments<L>,
    schedule::Chain<schedule::Stage<primitives::depthwise_int8::Convolution<L>, schedule::OnWorkers<0>>>>;

template <Layer L>
runtime::Status run(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::depthwise_int8::band_memory;
    using primitives::depthwise_int8::pack;
    using primitives::depthwise_int8::PackedFilter;
    using primitives::depthwise_int8::PackedFilterRegion;
    using primitives::depthwise_int8::RunArguments;
    using vector::Vector;
    if (L::kChannels < 128 && L::input_stride(a) != L::kChannels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const size_t slot_bytes = (band_memory<L::kChannels>(L::width(a)).bytes() + 3 * 128 - 1) / (3 * 128) * 128;
    constexpr size_t kRunBytes = size_t{7} << 20;
    constexpr size_t kPackedBytes = (sizeof(PackedFilter<L::kChannels>) + 127) / 128 * 128;
    const int blocks = (L::height(a) + 3) / 4;
    const int bands = blocks < schedule::kLanes ? blocks : schedule::kLanes;
    if (3 * slot_bytes * static_cast<size_t>(bands) + kPackedBytes > kRunBytes) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::HeapObject<PackedFilter<L::kChannels>> packed =
        runtime::allocate_object<PackedFilter<L::kChannels>>(128);
    if (!packed) return std::unexpected(runtime::Error::kNoMemory);
    schedule::Frame<PackedFilterRegion<L::kChannels>> frame(session);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    pack<L::kChannels>(L::filter(a), packed.get());
    const auto * from = reinterpret_cast<const Vector<uint8_t> *>(packed.get());
    auto * to = reinterpret_cast<Vector<uint8_t> *>(frame.template get<PackedFilterRegion<L::kChannels>>());
    for (size_t v = 0; v < kPackedBytes / 128; v++) to[v] = from[v];
    const RunArguments<L> arguments{a, slot_bytes, bands};
    return Schedule<L>::run(frame, arguments, bands);
}

}
