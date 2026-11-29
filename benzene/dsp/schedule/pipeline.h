#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

#include "dsp/hmx/instructions.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/vtcm_layout.h"

// A tile kernel computes one unit (a row block, a tile) and declares the resources it needs: kEngine, and the
// parameters of its run, which the schedule provides for each unit:
//   const Arguments &   the call's arguments
//   Unit                the unit
//   Part<kParts>        the part of the unit, when the stage splits units (run is then a template on kParts)
//   In<B>, Out<B>       the unit's entry of buffer B in VTCM
//   Resident<W>         weights W in VTCM, brought in by DMA once per run
//   Local<S>            the thread's scratch S
// The schedule decides the rest: the stages and the kernels fused into each, the thread a stage runs on, its split, the
// depth of its ring to the next stage and the order in which the threads look for work. The VTCM layout and the DMA
// order follow from it.
namespace benzene::schedule {

enum class Engine : uint8_t {
    kHmx,
    kHvx,
};

constexpr int kMaximumStages = 8;
constexpr int kMaximumUnits = 128;

// Elements [kZeroFrom, kCount) stay zero in every entry.
template <class T, size_t kElements, size_t kZeroFrom = kElements>
struct Buffer {
    using Element = T;
    static constexpr size_t kCount = kElements;
    static constexpr size_t kZeroPaddingFrom = kZeroFrom;
};

// A Weights type also has source(arguments), and bytes(arguments) when a call may use less than kBytes.
template <size_t kMaximumBytes>
struct Weights {
    static constexpr size_t kBytes = kMaximumBytes;
};

template <class T, size_t kElements>
struct Scratch {
    using Element = T;
    static constexpr size_t kCount = kElements;
};

struct Unit {
    int index;
};

template <int kParts>
struct Part {
    static constexpr int kCount = kParts;
    int index;
};

template <class B>
struct In {
    using Resource = B;
    const typename B::Element * data;
};

// nullptr when the call leaves out the stage that reads it
template <class B>
struct Out {
    using Resource = B;
    typename B::Element * data;
};

template <class W>
struct Resident {
    using Resource = W;
    const uint8_t * data;
    uint32_t bytes;
};

template <class S>
struct Local {
    using Resource = S;
    typename S::Element * data;
};

// The thread a stage runs on, and its priority there: a thread looks for work in its stages of higher priority first.
template <int kPriority>
struct OnDriver {};

template <int kPriority>
struct OnWorkers {};

struct Optional {};

template <int kParts>
struct Split {};

template <int kDepth>
struct Ring {};

template <class... Kernels>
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

template <class Kernel>
struct KernelsOf {
    using Type = List<Kernel>;
};
template <class... Kernels>
struct KernelsOf<Fuse<Kernels...>> {
    using Type = List<Kernels...>;
};

template <class Kernel, int kParts>
constexpr bool kTakesParts = requires { &Kernel::template run<kParts>; };

template <class Kernel, int kParts>
constexpr auto entry() {
    if constexpr (kTakesParts<Kernel, kParts>) {
        return &Kernel::template run<kParts>;
    } else {
        return &Kernel::run;
    }
}

template <class Function>
struct Signature;
template <class... Parameters>
struct Signature<void (*)(Parameters...)> {
    using Type = List<std::remove_cvref_t<Parameters>...>;
};

template <class Kernel, int kParts>
using Parameters = typename Signature<decltype(entry<Kernel, kParts>())>::Type;

template <class Kernels, int kParts>
struct StageParameters;
template <class... Kernels, int kParts>
struct StageParameters<List<Kernels...>, kParts> : Concat<Parameters<Kernels, kParts>...> {};

template <class P>
struct BufferOf {
    using Type = List<>;
};
template <class B>
struct BufferOf<In<B>> {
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

template <class W>
constexpr bool kBounded = requires { &W::bytes; };

template <class P, class... Uses>
constexpr int first_user(List<Uses...>) {
    int stage = 0;
    int first = -1;
    ((first = first < 0 && contains<P>(Uses{}) ? stage : first, stage++), ...);
    return first;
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

// The fixed-size weights first, then the buffers, then the weights of a size known at run time, each in DMA order.
template <class W, class... Ws>
constexpr int stream_region(List<Ws...>, int buffers) {
    const int fixed = ((kBounded<Ws> ? 0 : 1) + ... + 0);
    int fixed_before = 0;
    int bounded_before = 0;
    int region = -1;
    ((region = std::is_same_v<W, Ws> ? (kBounded<Ws> ? fixed + buffers + bounded_before : fixed_before) : region,
      kBounded<Ws> ? bounded_before++ : fixed_before++),
     ...);
    return region;
}

}  // namespace detail

template <class Kernel, class... Options>
struct Stage {
    using Kernels = typename detail::KernelsOf<Kernel>::Type;

    static constexpr bool kOnDriver = (detail::kOnDriver<Options> || ...);
    static constexpr bool kOnWorkers = (detail::kOnWorkers<Options> || ...);
    static constexpr int kPriority = (detail::kPriority<Options> + ... + 0);
    static constexpr bool kOptional = (std::is_same_v<Options, Optional> || ...);
    static constexpr int kParts = (detail::kSplit<Options> + ... + 0) > 0 ? (detail::kSplit<Options> + ... + 0) : 1;
    static constexpr int kRing = (detail::kRing<Options> + ... + 0);

    static_assert((detail::kOption<Options> && ...), "an unknown stage option");
    static_assert((detail::kOnDriver<Options> + ... + 0) + (detail::kOnWorkers<Options> + ... + 0) == 1,
                  "a stage runs on the driver or on the workers");
    static_assert(((detail::kSplit<Options> > 0) + ... + 0) <= 1 && ((detail::kRing<Options> > 0) + ... + 0) <= 1);
    static_assert(kOnWorkers || kParts == 1, "only worker stages split units");
};

template <class... Stages>
struct Chain {};

struct alignas(128) Counter {
    int value;
};

// Per stage, a counter (a driver stage's units finished, a worker stage's parts claimed); per worker stage, the parts
// finished of each unit.
struct Progress {
    Counter counters[kMaximumStages];
    alignas(128) int finished[kMaximumStages][kMaximumUnits];
};

// One per session, shared by the schedules: one run at a time.
struct Resources {
    std::atomic<int> in_use{0};
    runtime::HeapObject<Progress> progress;
    runtime::HeapObject<runtime::DmaRing> driver_ring;
    runtime::GrowingArray<uint8_t> scratch;
};

[[gnu::noinline]] inline bool allocate_resources(Resources & resources) {
    static_assert(std::is_trivially_destructible_v<Progress>, "freed without a destructor call");
    if (!resources.progress) {
        resources.progress = runtime::allocate_object<Progress>(128);
        if (resources.progress) new (resources.progress.get()) Progress();
    }
    if (!resources.driver_ring) resources.driver_ring = runtime::allocate_object<runtime::DmaRing>(64);
    return resources.progress && resources.driver_ring;
}

namespace detail {

// The stages on the driver (kDriver) or on the workers, highest priority first.
template <bool kDriver, class... Stages>
consteval auto priority_order() {
    constexpr bool on_driver[] = {Stages::kOnDriver...};
    constexpr int priorities[] = {Stages::kPriority...};
    std::array<int, ((Stages::kOnDriver == kDriver ? 1 : 0) + ... + 0)> order{};
    size_t count = 0;
    for (int stage = 0; stage < static_cast<int>(sizeof...(Stages)); stage++) {
        if (on_driver[stage] != kDriver) continue;
        size_t at = count++;
        for (; at > 0 && priorities[order[at - 1]] < priorities[stage]; at--) order[at] = order[at - 1];
        order[at] = stage;
    }
    return order;
}

template <bool kDriver, class... Stages>
struct PriorityOrder {
    static constexpr auto kOrder = priority_order<kDriver, Stages...>();

    template <size_t... k>
    static std::integer_sequence<int, kOrder[k]...> sequence(std::index_sequence<k...>);

    using Type = decltype(sequence(std::make_index_sequence<kOrder.size()>{}));
};

template <class Arguments, class StageChain, class DriverOrder, class WorkerOrder>
class Pipeline;

template <class Arguments, class... Stages, int... kDriverOrder, int... kWorkerOrder>
class Pipeline<Arguments, Chain<Stages...>, std::integer_sequence<int, kDriverOrder...>,
               std::integer_sequence<int, kWorkerOrder...>> {
  public:
    static constexpr int kStages = static_cast<int>(sizeof...(Stages));

    // Runs units [0, units) through stages [0, stages): the optional stages from `stages` on are left out.
    static runtime::Status run(runtime::Session & session, const Arguments & arguments, int units,
                               int stages = kStages) {
        constexpr auto kAll = std::make_integer_sequence<int, kStages>{};
        static_assert(kStages >= 1 && kStages <= kMaximumStages);
        static_assert(rings_between_stages(kAll), "a ring between consecutive stages, none after the last");
        static_assert(optional_suffix(kAll), "the optional stages end the chain");
        static_assert(distinct_priorities(), "the stages on a thread have distinct priorities");
        static_assert(engines_match(kAll), "HMX kernels on the driver, HVX kernels on the workers");
        static_assert(resources_match(kAll), "resident weights on the driver, scratch on the workers");
        static_assert(splits_taken(kAll), "the kernels of a split stage take its parts");
        static_assert(buffers_between_stages(Buffers{}), "a buffer is written by a stage and read by the next");

        if (units < 0 || units > kMaximumUnits || stages < kAlwaysStages || stages > kStages ||
            !streams_fit(arguments, stages, Streams{})) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        if (vtcm_bytes(arguments, stages) > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
        if (units == 0) return {};

        Resources * resources = session.state<Resources>();
        if (resources == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        const runtime::ExclusiveUse use(resources->in_use);
        if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
        if (!resources->progress || !resources->driver_ring) [[unlikely]] {
            if (!allocate_resources(*resources)) return std::unexpected(runtime::Error::kNoMemory);
        }
        uint8_t * scratch = nullptr;
        if constexpr (kScratchBytes > 0) {
            scratch = resources->scratch.reserve(kScratchBytes);
            if (scratch == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        }

        reset(*resources->progress, units);
        Run state{&arguments, scratch, units, stages, &session, resources->driver_ring.get(), resources->progress.get(),
                  {}};
        for (size_t region = 0; region < kRegionBytes.size(); region++) {
            state.regions[region] = session.vtcm() + Layout::kOffsets[region];
        }
        clear_padding(state, Buffers{});

        return runtime::run_parallel_with_driver(session, runtime::kHvxThreads, worker_main, driver_main, &state);
    }

  private:
    template <int kStage>
    using StageAt = typename detail::At<kStage, detail::List<Stages...>>::Type;

    template <class S>
    using Used = typename detail::StageParameters<typename S::Kernels, S::kParts>::Type;

    using Uses = detail::List<Used<Stages>...>;
    using Buffers = detail::Distinct<detail::BufferOf, Used<Stages>...>;
    using Streams = detail::Distinct<detail::WeightsOf, Used<Stages>...>;
    using Scratches = detail::Distinct<detail::ScratchOf, Used<Stages>...>;

    static constexpr std::array<int, kStages> kRings{Stages::kRing...};
    static constexpr std::array<bool, kStages + 1> kOptional{Stages::kOptional..., false};

    static constexpr int kAlwaysStages = [] {
        int always = 0;
        while (always < kStages && !kOptional[always]) always++;
        return always;
    }();

    template <int kStage>
    static constexpr int kWorkerOrdinal = [] {
        int ordinal = 0;
        int stage = 0;
        ((ordinal += stage++ < kStage && Stages::kOnWorkers ? 1 : 0), ...);
        return ordinal;
    }();
    static constexpr int kWorkerStages = kWorkerOrdinal<kStages>;

    template <class B>
    static constexpr int kProducer = detail::first_user<Out<B>>(Uses{});
    template <class B>
    static constexpr int kDepth = kRings[kProducer<B>];
    template <class W>
    static constexpr int kFirstReader = detail::first_user<Resident<W>>(Uses{});

    static constexpr int kFixedStreams = []<class... Ws>(detail::List<Ws...>) {
        return ((detail::kBounded<Ws> ? 0 : 1) + ... + 0);
    }(Streams{});

    template <class W>
    static constexpr int kStreamRegion = detail::stream_region<W>(Streams{}, detail::size(Buffers{}));
    template <class B>
    static constexpr int kBufferRegion = kFixedStreams + detail::index_of<B>(Buffers{});

    static constexpr auto kRegionBytes = []<class... Ws, class... Bs>(detail::List<Ws...>, detail::List<Bs...>) {
        std::array<size_t, sizeof...(Ws) + sizeof...(Bs)> bytes{};
        ((bytes[kStreamRegion<Ws>] = Ws::kBytes), ...);
        ((bytes[kBufferRegion<Bs>] = static_cast<size_t>(kDepth<Bs>) * Bs::kCount * sizeof(typename Bs::Element)), ...);
        return bytes;
    }(Streams{}, Buffers{});

    using Layout = VtcmLayout<128, kRegionBytes>;

    template <class S>
    static constexpr size_t kScratchStride = (S::kCount * sizeof(typename S::Element) + 127) & ~size_t{127};

    static constexpr auto kScratchOffsets = []<class... Ss>(detail::List<Ss...>) {
        std::array<size_t, sizeof...(Ss) + 1> offsets{};
        size_t scratch = 0;
        ((offsets[scratch + 1] = offsets[scratch] + kScratchStride<Ss> * runtime::kHvxThreads, scratch++), ...);
        return offsets;
    }(Scratches{});

    template <class S>
    static constexpr size_t kScratchOffset = kScratchOffsets[detail::index_of<S>(Scratches{})];
    static constexpr size_t kScratchBytes = kScratchOffsets[detail::size(Scratches{})];

    // The streams arrive in DMA order: a kernel waits for the last one it reads.
    template <class Kernel, int kParts>
    static constexpr int kStreamsBefore = []<class... Ws>(detail::List<Ws...>) {
        int streams = 0;
        ((streams = detail::index_of<Ws>(Streams{}) + 1 > streams ? detail::index_of<Ws>(Streams{}) + 1 : streams),
         ...);
        return streams;
    }(typename detail::Collect<detail::WeightsOf, detail::Parameters<Kernel, kParts>>::Type{});

    // The regions' addresses come from a table: with them visible as one base plus offsets, the compiler schedules the
    // kernels' loads and stores worse (XFeat's gather: 13 packets a line instead of 11).
    struct Run {
        const Arguments * arguments;
        uint8_t * scratch;
        int units;
        int stages;
        runtime::Session * session;
        runtime::DmaRing * driver_ring;
        Progress * progress;
        uint8_t * regions[kRegionBytes.size()];
    };

    struct DriverState {
        int next[kStages];
        int arrived;
    };

    template <int... kStage>
    static consteval bool rings_between_stages(std::integer_sequence<int, kStage...>) {
        return ((kStage + 1 < kStages ? kRings[kStage] >= 1 : kRings[kStage] == 0) && ...);
    }

    template <int... kStage>
    static consteval bool optional_suffix(std::integer_sequence<int, kStage...>) {
        return (((kStage < kAlwaysStages) == !kOptional[kStage]) && ...);
    }

    static consteval bool distinct_priorities() {
        constexpr bool on_driver[] = {Stages::kOnDriver...};
        constexpr int priorities[] = {Stages::kPriority...};
        for (int a = 0; a < kStages; a++) {
            for (int b = a + 1; b < kStages; b++) {
                if (on_driver[a] == on_driver[b] && priorities[a] == priorities[b]) return false;
            }
        }
        return true;
    }

    template <class S, class... Kernels>
    static consteval bool engines_of(detail::List<Kernels...>) {
        return ((Kernels::kEngine == (S::kOnDriver ? Engine::kHmx : Engine::kHvx)) && ...);
    }

    template <int... kStage>
    static consteval bool engines_match(std::integer_sequence<int, kStage...>) {
        return (engines_of<StageAt<kStage>>(typename StageAt<kStage>::Kernels{}) && ...);
    }

    template <class S>
    static consteval bool resources_of() {
        if constexpr (S::kOnDriver) {
            return detail::size(typename detail::Collect<detail::ScratchOf, Used<S>>::Type{}) == 0;
        } else {
            return detail::size(typename detail::Collect<detail::WeightsOf, Used<S>>::Type{}) == 0;
        }
    }

    template <int... kStage>
    static consteval bool resources_match(std::integer_sequence<int, kStage...>) {
        return (resources_of<StageAt<kStage>>() && ...);
    }

    template <class S, class... Kernels>
    static consteval bool split_taken(detail::List<Kernels...>) {
        return S::kParts == 1 || (detail::kTakesParts<Kernels, S::kParts> && ...);
    }

    template <int... kStage>
    static consteval bool splits_taken(std::integer_sequence<int, kStage...>) {
        return (split_taken<StageAt<kStage>>(typename StageAt<kStage>::Kernels{}) && ...);
    }

    template <class... Bs>
    static consteval bool buffers_between_stages(detail::List<Bs...>) {
        return ((kProducer<Bs> >= 0 && kProducer<Bs> + 1 < kStages &&
                 detail::accessed_within<Bs>(kProducer<Bs>, kProducer<Bs> + 1, Uses{}) &&
                 detail::used_at<In<Bs>>(kProducer<Bs> + 1, Uses{})) &&
                ...);
    }

    template <class W>
    [[gnu::always_inline]] static uint32_t stream_bytes(const Arguments & arguments) {
        if constexpr (detail::kBounded<W>) {
            return W::bytes(arguments);
        } else {
            return static_cast<uint32_t>(W::kBytes);
        }
    }

    template <class... Ws>
    static bool streams_fit(const Arguments & arguments, int stages, detail::List<Ws...>) {
        return ((kFirstReader<Ws> >= stages || stream_bytes<Ws>(arguments) <= Ws::kBytes) && ...);
    }

    // The weights of a size known at run time come last: the last of them takes only what the call uses.
    static size_t vtcm_bytes(const Arguments & arguments, int stages) {
        constexpr int kLast = detail::size(Streams{}) - 1;
        if constexpr (kLast < 0) {
            return Layout::kTotal;
        } else if constexpr (!detail::kBounded<typename detail::At<kLast, Streams>::Type>) {
            return Layout::kTotal;
        } else {
            using W = typename detail::At<kLast, Streams>::Type;
            return Layout::kOffsets[kStreamRegion<W>] + (kFirstReader<W> < stages ? stream_bytes<W>(arguments) : 0);
        }
    }

    static void reset(Progress & progress, int units) {
        static_assert(std::is_standard_layout_v<Progress>);
        const size_t bytes = kWorkerStages > 0
                                 ? offsetof(Progress, finished) +
                                       static_cast<size_t>(kWorkerStages - 1) * sizeof(progress.finished[0]) +
                                       static_cast<size_t>(units) * sizeof(int)
                                 : sizeof(progress.counters);
        memset(&progress, 0, bytes);
    }

    template <class... Bs>
    static void clear_padding(const Run & run, detail::List<Bs...>) {
        (clear_padding<Bs>(run), ...);
    }

    template <class B>
    static void clear_padding(const Run & run) {
        if constexpr (B::kZeroPaddingFrom < B::kCount) {
            auto * ring = reinterpret_cast<typename B::Element *>(run.regions[kBufferRegion<B>]);
            for (int entry = 0; entry < kDepth<B>; entry++) {
                for (size_t i = B::kZeroPaddingFrom; i < B::kCount; i++) {
                    ring[entry * B::kCount + i] = B::Element::zero();
                }
            }
        }
    }

    template <int kStage>
    [[gnu::always_inline]] static std::atomic_ref<int> counter(Progress & progress) {
        return std::atomic_ref<int>(progress.counters[kStage].value);
    }

    template <int kStage>
    [[gnu::always_inline]] static int units_of(const Run & run) {
        if constexpr (kOptional[kStage]) {
            return kStage < run.stages ? run.units : 0;
        } else {
            return run.units;
        }
    }

    template <int kStage>
    [[gnu::always_inline]] static bool finished(Progress & progress, int unit) {
        if constexpr (StageAt<kStage>::kOnDriver) {
            return counter<kStage>(progress).load() > unit;
        } else {
            return std::atomic_ref<int>(progress.finished[kWorkerOrdinal<kStage>][unit]).load() ==
                   StageAt<kStage>::kParts;
        }
    }

    // u's input is in the ring from the stage before, and its entry in the ring to the stage after is free.
    template <int kStage>
    [[gnu::always_inline]] static bool ready(const Run & run, int unit) {
        if constexpr (kStage > 0) {
            if (!finished<kStage - 1>(*run.progress, unit)) return false;
        }
        if constexpr (kStage + 1 < kStages) {
            if (unit >= kRings[kStage] && (!kOptional[kStage + 1] || kStage + 1 < run.stages) &&
                !finished<kStage + 1>(*run.progress, unit - kRings[kStage])) {
                return false;
            }
        }
        return true;
    }

    template <int kStage, int... kEarlier>
    [[gnu::always_inline]] static bool passed_earlier(const DriverState & state, int unit,
                                                      std::integer_sequence<int, kEarlier...>) {
        return ((!StageAt<kEarlier>::kOnDriver || state.next[kEarlier] > unit) && ... && true);
    }

    template <class B>
    [[gnu::always_inline]] static typename B::Element * entry(const Run & run, int unit) {
        auto * ring = reinterpret_cast<typename B::Element *>(run.regions[kBufferRegion<B>]);
        return ring + static_cast<size_t>(unit % kDepth<B>) * B::kCount;
    }

    template <int kStage, class B>
    [[gnu::always_inline]] static typename B::Element * output(const Run & run, int unit) {
        if constexpr (kStage == kProducer<B> && kOptional[kStage + 1]) {
            return kStage + 1 < run.stages ? entry<B>(run, unit) : nullptr;
        } else {
            return entry<B>(run, unit);
        }
    }

    template <int kStage, class P>
    [[gnu::always_inline]] static decltype(auto) bind(const Run & run, int unit, int part, int thread) {
        if constexpr (std::is_same_v<P, Arguments>) {
            return static_cast<const Arguments &>(*run.arguments);
        } else if constexpr (std::is_same_v<P, Unit>) {
            return Unit{unit};
        } else if constexpr (std::is_same_v<P, Part<StageAt<kStage>::kParts>>) {
            return P{part};
        } else if constexpr (detail::kIs<P, In>) {
            return P{entry<typename P::Resource>(run, unit)};
        } else if constexpr (detail::kIs<P, Out>) {
            return P{output<kStage, typename P::Resource>(run, unit)};
        } else if constexpr (detail::kIs<P, Resident>) {
            using W = typename P::Resource;
            return P{run.regions[kStreamRegion<W>], stream_bytes<W>(*run.arguments)};
        } else {
            static_assert(detail::kIs<P, Local>, "a parameter the schedule does not provide");
            using S = typename P::Resource;
            uint8_t * scratch = run.scratch + kScratchOffset<S> + static_cast<size_t>(thread) * kScratchStride<S>;
            return P{reinterpret_cast<typename S::Element *>(scratch)};
        }
    }

    template <int kStage, class Kernel, class... Ps>
    [[gnu::always_inline]] static void call(const Run & run, int unit, int part, int thread, detail::List<Ps...>) {
        constexpr int kParts = StageAt<kStage>::kParts;
        if constexpr (detail::kTakesParts<Kernel, kParts>) {
            [[clang::always_inline]] Kernel::template run<kParts>(bind<kStage, Ps>(run, unit, part, thread)...);
        } else {
            [[clang::always_inline]] Kernel::run(bind<kStage, Ps>(run, unit, part, thread)...);
        }
    }

    template <int kStreams>
    [[gnu::always_inline]] static void wait_for(DriverState & state, runtime::DmaRing & ring) {
        if constexpr (kStreams > 0) {
#pragma clang loop vectorize(disable) unroll(disable)
            for (; state.arrived < kStreams; state.arrived++) ring.pop();
        }
    }

    template <int kStage, class... Kernels>
    [[gnu::always_inline]] static void drive(const Run & run, DriverState & state, int unit, detail::List<Kernels...>) {
        ((wait_for<kStreamsBefore<Kernels, 1>>(state, *run.driver_ring),
          call<kStage, Kernels>(run, unit, 0, runtime::kHvxThreads, detail::Parameters<Kernels, 1>{})),
         ...);
    }

    template <int kStage, class... Kernels>
    [[gnu::always_inline]] static void work(const Run & run, int unit, int part, int thread, detail::List<Kernels...>) {
        constexpr int kParts = StageAt<kStage>::kParts;
        (call<kStage, Kernels>(run, unit, part, thread, detail::Parameters<Kernels, kParts>{}), ...);
    }

    template <int kStage>
    [[gnu::always_inline]] static bool try_driver(const Run & run, DriverState & state) {
        const int unit = state.next[kStage];
        if (unit >= units_of<kStage>(run) ||
            !passed_earlier<kStage>(state, unit, std::make_integer_sequence<int, kStage>{}) ||
            !ready<kStage>(run, unit)) {
            return false;
        }

        drive<kStage>(run, state, unit, typename StageAt<kStage>::Kernels{});
        state.next[kStage] = unit + 1;
        counter<kStage>(*run.progress).store(unit + 1);
        return true;
    }

    // true when it tried (the thread then starts over from its first stage); `waiting` when parts are left to claim
    template <int kStage>
    [[gnu::always_inline]] static bool try_worker(const Run & run, int thread, bool & waiting) {
        constexpr int kParts = StageAt<kStage>::kParts;
        const std::atomic_ref<int> next = counter<kStage>(*run.progress);
        int part = next.load();
        if (part >= units_of<kStage>(run) * kParts) return false;

        waiting = true;
        const int unit = part / kParts;
        if (!ready<kStage>(run, unit)) return false;

        if (next.compare_exchange_strong(part, part + 1)) {
            work<kStage>(run, unit, part - unit * kParts, thread, typename StageAt<kStage>::Kernels{});
            const std::atomic_ref<int> finished_parts(run.progress->finished[kWorkerOrdinal<kStage>][unit]);
            if constexpr (kParts == 1) {
                finished_parts.store(1);
            } else {
                finished_parts.fetch_add(1);
            }
        }
        return true;
    }

    template <class W>
    [[gnu::always_inline]] static void push(const Run & run, runtime::DmaRing & ring, int & pushed) {
        if (kFirstReader<W> >= run.stages) return;

        const uint32_t bytes = stream_bytes<W>(*run.arguments);
        ring.push(run.regions[kStreamRegion<W>], W::source(*run.arguments), bytes, 1, bytes, bytes);
        pushed++;
    }

    template <class... Ws>
    [[gnu::always_inline]] static int push_streams(const Run & run, runtime::DmaRing & ring, detail::List<Ws...>) {
        int pushed = 0;
        (push<Ws>(run, ring, pushed), ...);
        return pushed;
    }

    // Element by element at constant indices: a loop or a memset could become vector stores.
    template <int... kStage>
    [[gnu::always_inline]] static void clear(DriverState & state, std::integer_sequence<int, kStage...>) {
        ((state.next[kStage] = 0), ...);
        state.arrived = 0;
    }

    // The fifth thread holds HMX and must not execute an HVX instruction.
    [[gnu::noinline]] static void driver_main(void * pointer) {
        const Run run = *static_cast<const Run *>(pointer);
        runtime::DmaRing & ring = *run.driver_ring;
        ring.initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        hmx::lock(*run.session);
        const int pushed = push_streams(run, ring, Streams{});

        DriverState state;
        clear(state, std::make_integer_sequence<int, kStages>{});
        while (((state.next[kDriverOrder] < units_of<kDriverOrder>(run)) || ... || false)) {
            static_cast<void>((try_driver<kDriverOrder>(run, state) || ... || false));
        }

#pragma clang loop vectorize(disable) unroll(disable)
        for (int stream = state.arrived; stream < pushed; stream++) ring.pop();
        hmx::unlock(*run.session);
    }

    static void worker_main(void * pointer, int thread) {
        const Run run = *static_cast<const Run *>(pointer);
        while (true) {
            bool waiting = false;
            if ((try_worker<kWorkerOrder>(run, thread, waiting) || ... || false)) continue;
            if (!waiting) return;
        }
    }
};

template <class Arguments, class StageChain>
struct PipelineOf;

template <class Arguments, class... Stages>
struct PipelineOf<Arguments, Chain<Stages...>> {
    using Type = Pipeline<Arguments, Chain<Stages...>, typename PriorityOrder<true, Stages...>::Type,
                          typename PriorityOrder<false, Stages...>::Type>;
};

}  // namespace detail

template <class Arguments, class StageChain>
using Pipeline = typename detail::PipelineOf<Arguments, StageChain>::Type;

}  // namespace benzene::schedule
