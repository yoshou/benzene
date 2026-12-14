#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/runtime/dma_ring.h"
#include "dsp/scalar/round.h"

namespace benzene::schedule {

constexpr size_t kVtcmBytes = size_t{8} << 20;
constexpr size_t kRegionAlignment = 2048;
constexpr int kMaximumSlots = 4;
constexpr int kMaximumFrameStreams = 4;

template <class T, size_t kElements, size_t kZeroFrom = kElements>
struct Buffer {
    using Element = T;
    static constexpr size_t kCount = kElements;
    static constexpr size_t kZeroPaddingFrom = kZeroFrom;
};

template <size_t kBytesValue, runtime::DmaBypass kBypassValue>
struct Weights {
    static constexpr size_t kBytes = kBytesValue;
    static constexpr runtime::DmaBypass kBypass = kBypassValue;
};

template <size_t kMaximumBytes, runtime::DmaBypass kBypassValue>
struct BoundedWeights {
    static constexpr size_t kBytes = kMaximumBytes;
    static constexpr runtime::DmaBypass kBypass = kBypassValue;
};

template <size_t kMaximumBytes, runtime::DmaBypass kBypassValue>
struct ProgressiveWeights {
    static constexpr size_t kBytes = kMaximumBytes;
    static constexpr runtime::DmaBypass kBypass = kBypassValue;
};

template <class T, size_t kElements>
struct Scratch {
    using Element = T;
    static constexpr size_t kCount = kElements;
    static constexpr bool kVtcm = false;
};

template <class T, size_t kElements = 0>
struct Staging {
    using Element = T;
    static constexpr size_t kCount = kElements;
    static constexpr bool kVtcm = true;
};

template <class T, size_t kElements = 0>
struct Region {
    using Element = T;
    static constexpr size_t kCount = kElements;
};

template <runtime::DmaBypass kBypassValue>
struct Stream {
    static constexpr runtime::DmaBypass kBypass = kBypassValue;
};

template <class W>
struct Slots {
    int count;
    size_t bytes;
};

template <size_t kAlignment, auto kSizes>
struct VtcmLayout {
    static_assert(kAlignment != 0 && (kAlignment & (kAlignment - 1)) == 0, "a power of two");

    static constexpr auto kOffsets = [] {
        std::array<size_t, kSizes.size()> offsets{};
        size_t offset = 0;
        for (size_t region = 0; region < kSizes.size(); region++) {
            offsets[region] = offset;
            offset = (offset + kSizes[region] + kAlignment - 1) & ~(kAlignment - 1);
        }
        return offsets;
    }();

    static constexpr size_t kTotal = kSizes.size() == 0 ? 0 : kOffsets[kSizes.size() - 1] + kSizes[kSizes.size() - 1];
    static_assert(kTotal <= kVtcmBytes, "the regions do not fit VTCM");
};

namespace detail {

enum class Feed : uint8_t {
    kWhole,
    kBounded,
    kProgressive,
};

template <size_t kBytes, runtime::DmaBypass kBypass>
constexpr Feed feed_of(const Weights<kBytes, kBypass> *) {
    return Feed::kWhole;
}
template <size_t kBytes, runtime::DmaBypass kBypass>
constexpr Feed feed_of(const BoundedWeights<kBytes, kBypass> *) {
    return Feed::kBounded;
}
template <size_t kBytes, runtime::DmaBypass kBypass>
constexpr Feed feed_of(const ProgressiveWeights<kBytes, kBypass> *) {
    return Feed::kProgressive;
}

template <class W>
constexpr Feed kFeed = feed_of(static_cast<const W *>(nullptr));
template <class W>
constexpr bool kBounded = kFeed<W> == Feed::kBounded;
template <class W>
constexpr bool kProgressive = kFeed<W> == Feed::kProgressive;

template <class W>
constexpr bool kFedAsDeclared = [] {
    constexpr bool kHasSource = requires { &W::source; };
    constexpr bool kHasBytes = requires { &W::bytes; };
    constexpr bool kHasTransfers = requires { &W::transfers; } || requires { &W::transfer; };
    return (!kHasSource || !kProgressive<W>) && (!kHasBytes || kBounded<W>) && (!kHasTransfers || kProgressive<W>);
}();

template <class S>
struct InDdr : std::bool_constant<!S::kVtcm> {};
template <class S>
struct FixedStaging : std::bool_constant<S::kVtcm && S::kCount != 0> {};
template <class S>
struct SizedStaging : std::bool_constant<S::kVtcm && S::kCount == 0> {};

template <runtime::DmaBypass kBypass>
constexpr bool is_stream(const Stream<kBypass> *) {
    return true;
}
constexpr bool is_stream(const void *) {
    return false;
}

template <class R>
struct IsStream : std::bool_constant<is_stream(static_cast<const R *>(nullptr))> {};

template <class R>
constexpr bool kSizedInType = [] {
    if constexpr (IsStream<R>::value) {
        return requires { R::kSlots; } || requires { R::kSlotBytes; };
    } else {
        return R::kCount > 0;
    }
}();

constexpr size_t round_up(size_t bytes, size_t alignment) {
    return scalar::round_up<size_t>(bytes, alignment);
}

}
}
