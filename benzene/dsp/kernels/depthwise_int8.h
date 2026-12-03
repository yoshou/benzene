#pragma once

#include <cstddef>

#include "dsp/primitives/depthwise_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::kernels::depthwise_int8 {

using primitives::depthwise_int8::Filter;
using primitives::depthwise_int8::Layout;
using primitives::depthwise_int8::Shape;

template <class L>
    requires Layout<L, typename L::Arguments>
using Schedule =
    schedule::Pipeline<typename L::Arguments,
                       schedule::Chain<schedule::Stage<
                           primitives::depthwise_int8::Convolution<typename L::Arguments, L>, schedule::OnWorkers<0>>>>;

template <class L>
    requires Layout<L, typename L::Arguments>
runtime::Status run(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::depthwise_int8::Convolution;
    using primitives::depthwise_int8::pack;
    using primitives::depthwise_int8::PackedFilter;
    using primitives::depthwise_int8::PackedFilterRegion;
    using vector::Vector;
    if (L::kChannels < 128 && L::input_stride(a) != L::kChannels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const size_t slot_bytes = Convolution<typename L::Arguments, L>::slot_bytes(a);
    constexpr size_t kRunBytes = size_t{7} << 20;
    constexpr size_t kPackedBytes = (sizeof(PackedFilter<L::kChannels>) + 127) / 128 * 128;
    const int bands = Convolution<typename L::Arguments, L>::bands(a);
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
    return Schedule<L>::run(frame, a, bands);
}

}
