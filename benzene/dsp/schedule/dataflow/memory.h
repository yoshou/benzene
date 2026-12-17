#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/dataflow/buffers.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/storage.h"

namespace benzene::schedule::detail {

template <class A, class All, class LocalList>
struct FlowMemory;

template <class A, class... Rs, class... Ss>
struct FlowMemory<A, List<Rs...>, List<Ss...>> {
    using Regions = List<Rs...>;
    using Private = List<Ss...>;
    template <class R>
    static constexpr int kIndex = index_of<R>(Regions{});
    template <class R>
    static constexpr bool kPrivate = contains<R>(Private{});

    template <class R>
    static constexpr size_t kFixed = [] {
        if constexpr (requires { typename R::Element; }) {
            static_assert(alignof(typename R::Element) <= kRegionAlignment, "unsupported alignment");
        }
        if constexpr (requires { R::kBytes; }) {
            static_assert(
                !requires { R::kCount; } && !requires { R::kDepth; } && !requires { R::kPlanes; } &&
                    !requires(const A & a) { R::stride(a); } && !requires(const A & a) { R::depth(a); },
                "conflicting storage sizes");
        }
        if constexpr (kPrivate<R>) {
            static_assert(alignof(typename R::Element) <= 128);
            static_assert(R::kCount > 0 &&
                          R::kCount <= (SIZE_MAX / runtime::kHvxThreads - 128) / sizeof(typename R::Element));
            return round_up(R::kCount * sizeof(typename R::Element), 128) * runtime::kHvxThreads;
        } else if constexpr (requires { R::kCount; }) {
            static_assert(
                !requires(const A & a) { R::depth(a); } && !requires(const A & a) { R::stride(a); } &&
                    !requires { R::kPlanes; },
                "conflicting storage sizes");
            static_assert(R::kCount && R::kCount <= kVtcmBytes / sizeof(typename R::Element) / kSlots<R>);
            return R::kCount * sizeof(typename R::Element) * kSlots<R>;
        } else if constexpr (requires { R::kBytes; }) {
            static_assert(R::kBytes > 0 && R::kBytes <= kVtcmBytes);
            return size_t{R::kBytes};
        } else {
            static_assert(requires(const A & a) { R::stride(a); }, "missing storage size");
            return size_t{0};
        }
    }();

    static constexpr bool kStatic = ((kFixed<Rs> != 0) && ...);
    static constexpr size_t kReserve = sizeof...(Rs) ? kRegionAlignment : 0;
    static constexpr std::array<size_t, sizeof...(Rs)> kSizes{kFixed<Rs>...};
    static_assert((uint64_t{0} + ... + kFixed<Rs>) <= kVtcmBytes);
    using Layout = VtcmLayout<kRegionAlignment, kSizes>;
    static constexpr size_t kBase = round_up(Layout::kTotal, kRegionAlignment) + kReserve;
    static_assert(kBase <= kVtcmBytes);

    template <class R>
    static constexpr size_t kThreadBytes = kFixed<R> / runtime::kHvxThreads;

    using InHeap = typename Filter<InDdr, Private>::Type;
    static constexpr auto kHeap = []<class... Ds>(List<Ds...>) {
        static_assert((uint64_t{0} + ... + kFixed<Ds>) <= SIZE_MAX);
        std::array<size_t, sizeof...(Ds) + 1> offsets{};
        size_t i = 0;
        ((offsets[i + 1] = offsets[i] + kFixed<Ds>, ++i), ...);
        return offsets;
    }(InHeap{});

    template <class R>
    struct Dynamic : std::bool_constant<kFixed<R> == 0> {};
    using DynamicRegions = typename Filter<Dynamic, Regions>::Type;
    using Strides = std::array<size_t, size(DynamicRegions{})>;

    template <class R>
        struct DynamicDepth : std::bool_constant < requires(const A & a) {
        R::depth(a);
    }>{};
    using RuntimeDepthRegions = typename Filter<DynamicDepth, Regions>::Type;
    struct DepthReciprocal {
        uint32_t depth;
        uint32_t reciprocal;
    };
    using Depths = std::array<DepthReciprocal, size(RuntimeDepthRegions{})>;

    struct Allocation {
        size_t bytes = kBase;
        std::array<size_t, sizeof...(Rs)> offset = Layout::kOffsets;
        Strides strides{};
        Depths depths{};

        template <class R>
        size_t required(const A & a) {
            if (!enabled<R>(a)) return 0;
            const int n = slots<R>(a);
            if (n <= 0) return SIZE_MAX;
            constexpr size_t kPlanes = [] {
                if constexpr (requires { R::kPlanes; }) return size_t{R::kPlanes};
                return size_t{1};
            }();
            static_assert(kPlanes && kPlanes <= kVtcmBytes / sizeof(typename R::Element));
            constexpr size_t kElement = kPlanes * sizeof(typename R::Element);
            const size_t elements = pitch<R>(a);
            if (!elements) return SIZE_MAX;
            if (elements > kVtcmBytes / kElement / n) return kVtcmBytes + 1;
            strides[index_of<R>(DynamicRegions{})] = elements;
            if constexpr (DynamicDepth<R>::value) {
                static_assert(!kFixed<R>);
                const uint32_t d = static_cast<uint32_t>(n);
                depths[index_of<R>(RuntimeDepthRegions{})] = {
                    d, d > 1 ? static_cast<uint32_t>((uint64_t{1} << 32) / d) : 0u};
            }
            return elements * n * kElement;
        }

        template <class R>
        void append(const A & a) {
            if constexpr (!kFixed<R>) {
                const size_t n = required<R>(a);
                if (bytes > kVtcmBytes || n == SIZE_MAX) {
                    if (n == SIZE_MAX) bytes = SIZE_MAX;
                    return;
                }
                offset[kIndex<R>] = bytes - kReserve;
                bytes += round_up(n, kRegionAlignment);
            }
        }
        explicit Allocation(const A & a) { (append<Rs>(a), ...); }
    };

    std::array<uint8_t *, sizeof...(Rs)> base{};
    uint8_t * heap = nullptr;
    Strides strides{};
    Depths depths{};

    template <class R>
    size_t stride() const {
        if constexpr (Dynamic<R>::value)
            return strides[index_of<R>(DynamicRegions{})];
        else
            return R::kCount;
    }

    template <class R>
    [[gnu::always_inline]] uint32_t slot(int unit) const {
        const uint32_t u = static_cast<uint32_t>(unit);
        if constexpr (DynamicDepth<R>::value) {
            const DepthReciprocal entry = depths[index_of<R>(RuntimeDepthRegions{})];
            if (entry.depth <= 1) return 0;
            const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(u) * entry.reciprocal) >> 32);
            const uint32_t r = u - q * entry.depth;
            return r >= entry.depth ? r - entry.depth : r;
        } else {
            return u % static_cast<uint32_t>(kSlots<R>);
        }
    }

    void assign(const A & a, uint8_t * memory, const Allocation & layout) {
        strides = layout.strides;
        depths = layout.depths;
        const auto start = reinterpret_cast<uint8_t *>(round_up(reinterpret_cast<uintptr_t>(memory), kRegionAlignment));
        (
            [&] {
                uint8_t * p = start + layout.offset[kIndex<Rs>];
                base[kIndex<Rs>] = p;
                if constexpr (requires { Rs::init(p, a); }) {
                    if (enabled<Rs>(a)) Rs::init(p, a);
                } else if constexpr (requires { Rs::kZeroPaddingFrom; }) {
                    static_assert(Rs::kZeroPaddingFrom <= Rs::kCount);
                    if constexpr (Rs::kZeroPaddingFrom < Rs::kCount) {
                        auto * data = reinterpret_cast<typename Rs::Element *>(p);
                        for (int j = 0; j < kSlots<Rs>; j++) {
                            for (size_t t = Rs::kZeroPaddingFrom; t < Rs::kCount; t++) data[j * Rs::kCount + t] = {};
                        }
                    }
                }
            }(),
            ...);
    }

    template <class R>
    uint8_t * address() const {
        if constexpr (contains<R>(InHeap{}))
            return heap + kHeap[index_of<R>(InHeap{})];
        else
            return base[kIndex<R>];
    }
};

}
