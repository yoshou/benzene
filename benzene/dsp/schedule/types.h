#pragma once

#include <array>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/vtcm_layout.h"

namespace benzene::schedule {

enum class Engine : uint8_t {
    kHmx,
    kHvx,
};

constexpr int kMaximumStages = 8;
constexpr size_t kRegionAlignment = 2048;
constexpr int kMaximumSlots = 4;
constexpr int kMaximumFrameStreams = 4;

template <class T, size_t kElements, size_t kZeroFrom = kElements>
struct Buffer {
    using Element = T;
    static constexpr size_t kCount = kElements;
    static constexpr size_t kZeroPaddingFrom = kZeroFrom;
};

struct Transfer {
    size_t offset;
    const void * source;
    uint32_t row_bytes;
    uint32_t rows;
    uint32_t destination_stride;
    uint32_t source_stride;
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

}

struct Unit {
    int index;
};

template <int kParts>
struct Part {
    static constexpr int kCount = kParts;
    int index;
};

struct Exact {};

template <class B, class Access = Exact>
struct In {
    using Resource = B;
    using Pattern = Access;
    const typename B::Element * data;
    size_t stride;
    unsigned depth;
    int first;
    int end;

    const typename B::Element * at(int i) const { return data + stride * (static_cast<unsigned>(i) % depth); }
};

template <class B>
struct In<B, Exact> {
    using Resource = B;
    const typename B::Element * data;
};

template <class B>
struct Out {
    using Resource = B;
    typename B::Element * data;
};

inline void push_transfer(runtime::DmaRing & ring, uint8_t * base, const Transfer & t) {
    if (ring.depth() >= runtime::DmaRing::kCapacity - 1) ring.pop();
    ring.push(base + t.offset, t.source, t.row_bytes, t.rows, t.destination_stride, t.source_stride);
}

struct Progressive {
    runtime::DmaRing * ring;
    uint8_t * region;
    const void * arguments;
    Transfer (*transfer)(const void * arguments, int index);
    runtime::DmaBypass bypass;
    int transfers;
    int pushed;
    int arrived;
    uint32_t first;

    void top_up() {
        if (pushed < transfers) ring->set_bypass(bypass);
#pragma clang loop vectorize(disable) unroll(disable)
        while (pushed < transfers && ring->depth() < runtime::DmaRing::kCapacity - 1) {
            push_transfer(*ring, region, transfer(arguments, pushed));
            pushed++;
        }
    }

    void wait(int index) {
        if (index < arrived) return;
#pragma clang loop vectorize(disable) unroll(disable)
        while (index >= pushed) {
            ring->pop();
            top_up();
        }
        ring->wait_through(first + static_cast<uint32_t>(index));
        arrived = index + 1;
        top_up();
    }

    bool pending() const { return pushed < transfers; }
};

template <class W>
struct Resident {
    using Resource = W;
    const uint8_t * data;
    uint32_t bytes;
    Progressive * progress;

    void wait(int index) const
        requires detail::kProgressive<W>
    {
        progress->wait(index);
    }
};

template <class W>
struct Streamed {
    using Resource = W;
    const uint8_t * data;
    int segment;
};

template <class R>
struct HeldIn {
    using Resource = R;
    const typename R::Element * data;
};

template <class R>
struct HeldOut {
    using Resource = R;
    typename R::Element * data;
};

template <class S>
struct Local {
    using Resource = S;
    typename S::Element * data;
};

template <int kPriority>
struct OnDriver {};

template <int kPriority>
struct OnWorkers {};

struct Optional {};

template <int kParts>
struct Split {};

template <int kDepth>
struct Ring {};

template <class... Primitives>
struct Fuse {};

namespace detail {

template <class... Ts>
struct List {};

template <class... Lists>
struct Concat {
    using Type = List<>;
};
template <class... Ts>
struct Concat<List<Ts...>> {
    using Type = List<Ts...>;
};
template <class... Ts, class... Us, class... Rest>
struct Concat<List<Ts...>, List<Us...>, Rest...> : Concat<List<Ts..., Us...>, Rest...> {};

template <class Kept, class Rest>
struct Deduplicate {
    using Type = Kept;
};
template <class... Kept, class T, class... Rest>
struct Deduplicate<List<Kept...>, List<T, Rest...>>
    : Deduplicate<std::conditional_t<(std::is_same_v<T, Kept> || ...), List<Kept...>, List<Kept..., T>>,
                  List<Rest...>> {};

template <template <class> class Keep, class L>
struct Filter;
template <template <class> class Keep, class... Ts>
struct Filter<Keep, List<Ts...>> : Concat<std::conditional_t<Keep<Ts>::value, List<Ts>, List<>>...> {};

template <int kIndex, class L>
struct At;
template <int kIndex, class T, class... Ts>
struct At<kIndex, List<T, Ts...>> : At<kIndex - 1, List<Ts...>> {};
template <class T, class... Ts>
struct At<0, List<T, Ts...>> {
    using Type = T;
};

template <class... Ts>
constexpr int size(List<Ts...>) {
    return static_cast<int>(sizeof...(Ts));
}

template <class T, class... Ts>
constexpr bool contains(List<Ts...>) {
    return (std::is_same_v<T, Ts> || ...);
}

template <class T, class... Ts>
constexpr int index_of(List<Ts...>) {
    int index = 0;
    bool found = false;
    ((found = found || std::is_same_v<T, Ts>, index += found ? 0 : 1), ...);
    return found ? index : -1;
}

template <class P, template <class> class Template>
constexpr bool kIs = false;
template <class R, template <class> class Template>
constexpr bool kIs<Template<R>, Template> = true;

template <class P>
constexpr bool kInput = false;
template <class B, class Access>
constexpr bool kInput<In<B, Access>> = true;

template <class Option>
constexpr int kSplit = 0;
template <int kParts>
constexpr int kSplit<Split<kParts>> = kParts;

template <class Option>
constexpr int kRing = 0;
template <int kDepth>
constexpr int kRing<Ring<kDepth>> = kDepth;

template <class Option>
constexpr bool kOnDriver = false;
template <int kPriority>
constexpr bool kOnDriver<OnDriver<kPriority>> = true;

template <class Option>
constexpr bool kOnWorkers = false;
template <int kPriority>
constexpr bool kOnWorkers<OnWorkers<kPriority>> = true;

template <class Option>
constexpr int kPriority = 0;
template <int kValue>
constexpr int kPriority<OnDriver<kValue>> = kValue;
template <int kValue>
constexpr int kPriority<OnWorkers<kValue>> = kValue;

template <class Option>
constexpr bool kOption = kOnDriver<Option> || kOnWorkers<Option> || std::is_same_v<Option, Optional> ||
                         kSplit<Option> > 0 || kRing<Option> > 0;

template <class Primitive>
struct PrimitivesOf {
    using Type = List<Primitive>;
};
template <class... Primitives>
struct PrimitivesOf<Fuse<Primitives...>> {
    using Type = List<Primitives...>;
};

template <class Primitive, int kParts>
constexpr bool kTakesParts = requires { &Primitive::template run<kParts>; };

template <class Primitive, int kParts>
constexpr auto entry() {
    if constexpr (kTakesParts<Primitive, kParts>) {
        return &Primitive::template run<kParts>;
    } else {
        return &Primitive::run;
    }
}

template <class Function>
struct Signature;
template <class... Parameters>
struct Signature<void (*)(Parameters...)> {
    using Type = List<std::remove_cvref_t<Parameters>...>;
};

template <class Primitive, int kParts>
using Parameters = typename Signature<decltype(entry<Primitive, kParts>())>::Type;

template <class Primitives, int kParts>
struct StageParameters;
template <class... Primitives, int kParts>
struct StageParameters<List<Primitives...>, kParts> : Concat<Parameters<Primitives, kParts>...> {};

template <class P>
struct BufferOf {
    using Type = List<>;
};
template <class B, class Access>
struct BufferOf<In<B, Access>> {
    using Type = List<B>;
};
template <class B>
struct BufferOf<Out<B>> {
    using Type = List<B>;
};

template <class P>
struct WeightsOf {
    using Type = List<>;
};
template <class W>
struct WeightsOf<Resident<W>> {
    using Type = List<W>;
};

template <class P>
struct StreamedOf {
    using Type = List<>;
};
template <class W>
struct StreamedOf<Streamed<W>> {
    using Type = List<W>;
};

template <class P>
struct HeldInOf {
    using Type = List<>;
};
template <class R>
struct HeldInOf<HeldIn<R>> {
    using Type = List<R>;
};

template <class P>
struct HeldOutOf {
    using Type = List<>;
};
template <class R>
struct HeldOutOf<HeldOut<R>> {
    using Type = List<R>;
};

template <class P>
struct HeldOf {
    using Type = typename Concat<typename HeldInOf<P>::Type, typename HeldOutOf<P>::Type>::Type;
};

template <class P>
struct ScratchOf {
    using Type = List<>;
};
template <class S>
struct ScratchOf<Local<S>> {
    using Type = List<S>;
};

template <template <class> class Map, class Ps>
struct Collect;
template <template <class> class Map, class... Ps>
struct Collect<Map, List<Ps...>> : Concat<typename Map<Ps>::Type...> {};

template <template <class> class Map, class... ParameterLists>
using Distinct =
    typename Deduplicate<List<>, typename Concat<typename Collect<Map, ParameterLists>::Type...>::Type>::Type;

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

template <class W>
constexpr bool kFedAsDeclared = [] {
    constexpr bool kHasSource = requires { &W::source; };
    constexpr bool kHasBytes = requires { &W::bytes; };
    constexpr bool kHasTransfers = requires { &W::transfers; } || requires { &W::transfer; };
    return (!kHasSource || !kProgressive<W>) && (!kHasBytes || kBounded<W>) && (!kHasTransfers || kProgressive<W>);
}();

template <class P, class... Uses>
constexpr int first_user(List<Uses...>) {
    int stage = 0;
    int first = -1;
    ((first = first < 0 && contains<P>(Uses{}) ? stage : first, stage++), ...);
    return first;
}

template <class P, class... Uses>
constexpr int last_user(List<Uses...>) {
    int stage = 0;
    int last = -1;
    ((last = contains<P>(Uses{}) ? stage : last, stage++), ...);
    return last;
}

template <class B, class... Uses>
constexpr bool written_only_at(int producer, List<Uses...>) {
    int stage = 0;
    bool ok = true;
    ((ok = ok && (stage == producer || !contains<Out<B>>(Uses{})), stage++), ...);
    return ok;
}

template <class P, class... Uses>
constexpr bool used_at(int target, List<Uses...>) {
    int stage = 0;
    bool used = false;
    ((used = used || (stage == target && contains<P>(Uses{})), stage++), ...);
    return used;
}

template <class B, class... Uses>
constexpr bool accessed_within(int first, int last, List<Uses...>) {
    int stage = 0;
    bool within = true;
    ((within = within && ((stage >= first && stage <= last) || !(contains<In<B>>(Uses{}) || contains<Out<B>>(Uses{}))),
      stage++),
     ...);
    return within;
}

template <class W, class... Ws>
constexpr int stream_region(List<Ws...>, int between) {
    const int fixed = ((kBounded<Ws> ? 0 : 1) + ... + 0);
    int fixed_before = 0;
    int bounded_before = 0;
    int region = -1;
    ((region = std::is_same_v<W, Ws> ? (kBounded<Ws> ? fixed + between + bounded_before : fixed_before) : region,
      kBounded<Ws> ? bounded_before++ : fixed_before++),
     ...);
    return region;
}

constexpr size_t round_up(size_t bytes, size_t alignment) {
    return scalar::round_up<size_t>(bytes, alignment);
}

}

template <class... Stages>
struct Chain {};

}
