#pragma once

#include <array>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/options.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/resources.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"
#include "dsp/schedule/vtcm_layout.h"

namespace benzene::schedule {

[[gnu::noinline]] inline void drain_driver_main(void * ring) {
    static_cast<runtime::DmaRing *>(ring)->drain();
}

inline void no_work(void *, int) {}

inline void drain_on_driver(runtime::Session & session, runtime::DmaRing & ring) {
    if (ring.depth() == 0) return;
    static_cast<void>(runtime::run_parallel_with_driver(session, 1, no_work, drain_driver_main, &ring));
}

struct StreamState {
    const void * source;
    int segments;
    int pushed;
    int released;
    int slots;
    size_t slot_bytes;
    uint8_t * base;
    uint32_t ends[kMaximumSlots];
};

inline int slot_of(const StreamState & s, int segment) {
    return s.slots == 2 ? (segment & 1) : s.slots == 1 ? 0 : segment % s.slots;
}

template <class Primitive, class... Options>
struct Stage {
    using Primitives = typename detail::PrimitivesOf<Primitive>::Type;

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

namespace detail {

struct NoFrame {
    using RegionList = List<>;
    using StreamList = List<>;
    template <class R>
    static constexpr bool kHolds = false;
};

template <class S>
struct StagePrimitive;
template <class Primitive, class... Options>
struct StagePrimitive<Stage<Primitive, Options...>> {
    using Type = Primitive;
};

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

template <class Arguments, class StageChain, class DriverOrder, class WorkerOrder>
class Pipeline;

template <class Arguments, class... Stages, int... kDriverOrder, int... kWorkerOrder>
class Pipeline<Arguments, Chain<Stages...>, std::integer_sequence<int, kDriverOrder...>,
               std::integer_sequence<int, kWorkerOrder...>> {
  public:
    static constexpr int kStages = static_cast<int>(sizeof...(Stages));

    static runtime::Status run(runtime::Session & session, const Arguments & arguments, int units,
                               int stages = kStages) {
        static_assert(size(HeldRegions{}) == 0 && size(StreamedList{}) == 0, "held and streamed: a run in a Frame");
        NoFrame frame;
        return start(session, frame, arguments, units, stages);
    }

    template <class F>
        requires F::kIsFrame
    static runtime::Status run(F & frame, const Arguments & arguments, int units, int stages = kStages) {
        static_assert(holds<F>(HeldRegions{}) && holds<F>(StreamedList{}), "the frame holds the run's regions");
        if (const runtime::Status placed = frame.status(); !placed) return placed;
        return start(frame.session(), frame, arguments, units, stages);
    }

    static size_t vtcm_bytes(const Arguments & arguments, int stages = kStages) {
        if constexpr (size(SizedStagings{}) > 0) {
            return kSizedStagingOffset + runtime::kHvxThreads * sized_stride(arguments);
        } else {
            constexpr int kLast = size(Streams{}) - 1;
            if constexpr (kLast < 0) {
                return Layout::kTotal;
            } else if constexpr (!kBounded<typename At<kLast, Streams>::Type>) {
                return Layout::kTotal;
            } else {
                using W = typename At<kLast, Streams>::Type;
                return Layout::kOffsets[kStreamRegion<W>] + (kFirstReader<W> < stages ? stream_bytes<W>(arguments) : 0);
            }
        }
    }

  private:
    template <int kStage>
    using StageAt = typename At<kStage, List<Stages...>>::Type;

    template <class S>
    using Used = typename StageParameters<typename S::Primitives, S::kParts>::Type;

    using Uses = List<Used<Stages>...>;
    using Buffers = Distinct<BufferOf, Used<Stages>...>;
    using Streams = Distinct<WeightsOf, Used<Stages>...>;
    using StreamedList = Distinct<StreamedOf, Used<Stages>...>;
    using HeldRegions = Distinct<HeldOf, Used<Stages>...>;
    using HeldInRegions = Distinct<HeldInOf, Used<Stages>...>;
    using HeldOutRegions = Distinct<HeldOutOf, Used<Stages>...>;
    using AllScratches = Distinct<ScratchOf, Used<Stages>...>;
    using Scratches = typename Filter<InDdr, AllScratches>::Type;
    using FixedStagings = typename Filter<FixedStaging, AllScratches>::Type;
    using SizedStagings = typename Filter<SizedStaging, AllScratches>::Type;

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
    static constexpr bool kChained = kStages > 1;
    static constexpr bool kDriverless = kWorkerStages == kStages && size(Streams{}) == 0 && size(StreamedList{}) == 0;

    template <class B>
    static constexpr int kProducer = first_user<Out<B>>(Uses{});
    template <class B>
    static constexpr int kConsumer = last_user<In<B>>(Uses{});
    template <class B>
    static constexpr int kDepth = [] {
        int depth = 0;
        if constexpr (kProducer<B> >= 0 && kConsumer<B> > kProducer<B> && kConsumer<B> < kStages) {
            for (int stage = kProducer<B>; stage < kConsumer<B>; stage++) depth += kRings[stage];
        }
        return depth;
    }();
    template <class W>
    static constexpr int kFirstReader = first_user<Resident<W>>(Uses{});

    static constexpr int kFixedStreams = []<class... Ws>(List<Ws...>) {
        return ((kBounded<Ws> ? 0 : 1) + ... + 0);
    }(Streams{});
    static constexpr bool kAnyBounded = kFixedStreams < size(Streams{});

    template <class W>
    static constexpr int kStreamRegion = stream_region<W>(Streams{}, size(Buffers{}) + size(FixedStagings{}));
    template <class B>
    static constexpr int kBufferRegion = kFixedStreams + index_of<B>(Buffers{});
    template <class S>
    static constexpr int kStagingRegion = kFixedStreams + size(Buffers{}) + index_of<S>(FixedStagings{});

    template <class S>
    static constexpr size_t kStride = round_up(S::kCount * sizeof(typename S::Element), 128);

    static constexpr auto kRegionBytes = []<class... Ws, class... Bs, class... Ss>(List<Ws...>, List<Bs...>,
                                                                                   List<Ss...>) {
        std::array<size_t, sizeof...(Ws) + sizeof...(Bs) + sizeof...(Ss)> bytes{};
        ((bytes[kStreamRegion<Ws>] = Ws::kBytes), ...);
        ((bytes[kBufferRegion<Bs>] = static_cast<size_t>(kDepth<Bs>) * Bs::kCount * sizeof(typename Bs::Element)), ...);
        ((bytes[kStagingRegion<Ss>] = kStride<Ss> * runtime::kHvxThreads), ...);
        return bytes;
    }(Streams{}, Buffers{}, FixedStagings{});

    using Layout = VtcmLayout<128, kRegionBytes>;

    static constexpr size_t kSizedStagingOffset = round_up(Layout::kTotal, 128);

    static constexpr auto kScratchOffsets = []<class... Ss>(List<Ss...>) {
        std::array<size_t, sizeof...(Ss) + 1> offsets{};
        size_t scratch = 0;
        ((offsets[scratch + 1] = offsets[scratch] + kStride<Ss> * runtime::kHvxThreads, scratch++), ...);
        return offsets;
    }(Scratches{});

    template <class S>
    static constexpr size_t kScratchOffset = kScratchOffsets[index_of<S>(Scratches{})];
    static constexpr size_t kScratchBytes = kScratchOffsets[size(Scratches{})];

    template <class Primitive, int kParts>
    static constexpr int kLastWaited = []<class... Ws>(List<Ws...>) {
        int last = -1;
        ((last = !kProgressive<Ws> && index_of<Ws>(Streams{}) > last ? index_of<Ws>(Streams{}) : last), ...);
        return last;
    }(typename Collect<WeightsOf, Parameters<Primitive, kParts>>::Type{});

    struct Run {
        const Arguments * arguments;
        uint8_t * scratch;
        int units;
        int stages;
        runtime::Session * session;
        runtime::DmaRing * driver_ring;
        Progress * progress;
        int * finished;
        int stride;
        uint8_t * staging;
        size_t staging_stride;
        uint8_t * regions[kRegionBytes.size()];
        uint8_t * held[size(HeldRegions{}) > 0 ? size(HeldRegions{}) : 1];
        StreamState * streams[kMaximumFrameStreams];
    };

    struct DriverState {
        int next[kStages];
        uint32_t ends[size(Streams{}) > 0 ? size(Streams{}) : 1];
        bool pushed;
        uint32_t last;
        Progressive progressive;
        const uint8_t * slot_data[kMaximumFrameStreams];
        int slot_segment[kMaximumFrameStreams];
    };

    template <class F>
    static runtime::Status start(runtime::Session & session, F & frame, const Arguments & arguments, int units,
                                 int stages) {
        constexpr auto kAll = std::make_integer_sequence<int, kStages>{};
        static_assert(kStages >= 1 && kStages <= kMaximumStages);
        static_assert(rings_between_stages(kAll), "a ring between consecutive stages, none after the last");
        static_assert(optional_suffix(kAll), "the optional stages end the chain");
        static_assert(distinct_priorities(), "the stages on a thread have distinct priorities");
        static_assert(engines_match(kAll), "HMX primitives on the driver, HVX primitives on the workers");
        static_assert(resources_match(kAll), "weights and streams on the driver, scratch on the workers");
        static_assert(splits_taken(kAll), "the primitives of a split stage take its parts");
        static_assert(buffers_between_stages(Buffers{}), "a buffer is written by a stage and read by the next");
        static_assert(size(SizedStagings{}) <= 1, "one staging of a size known at run time");
        static_assert([]<class... Ws>(List<Ws...>) { return ((kProgressive<Ws> ? 1 : 0) + ... + 0); }(Streams{}) <= 1,
                      "progressive weights: one per pipeline");
        static_assert([]<class... Ws>(List<Ws...>) { return (kFedAsDeclared<Ws> && ...); }(Streams{}),
                      "weights have only the functions of their feed");
        static_assert(size(SizedStagings{}) == 0 || !kAnyBounded, "a size known at run time: weights' or a staging's");

        if (units < 0 || units > INT_MAX - 31 || ((units > (INT_MAX - runtime::kHvxThreads) / Stages::kParts) || ...) ||
            stages < kAlwaysStages || stages > kStages || !streams_fit(arguments, stages, Streams{})) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        if (vtcm_bytes(arguments, stages) > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
        if (units == 0) return {};

        Resources * resources = session_resources(session);
        if (resources == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        const runtime::ExclusiveUse use(resources->in_use);
        if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
        uint8_t * scratch = nullptr;
        if constexpr (kScratchBytes > 0) {
            scratch = resources->scratch.reserve(kScratchBytes);
            if (scratch == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        }
        const int stride = finished_stride(units);
        int * finished = nullptr;
        if constexpr (kWorkerStages > 0 && kChained) {
            if (static_cast<size_t>(stride) > SIZE_MAX / sizeof(int) / kWorkerStages) {
                return std::unexpected(runtime::Error::kNoMemory);
            }
            finished = resources->finished.reserve(static_cast<size_t>(kWorkerStages) * stride);
            if (finished == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        }

        reset(*resources->progress, finished, stride);
        Run state{&arguments,
                  scratch,
                  units,
                  stages,
                  &session,
                  resources->driver_ring.get(),
                  resources->progress.get(),
                  finished,
                  stride,
                  nullptr,
                  0,
                  {},
                  {},
                  {}};
        for (size_t region = 0; region < kRegionBytes.size(); region++) {
            state.regions[region] = session.vtcm() + Layout::kOffsets[region];
        }
        if constexpr (size(SizedStagings{}) > 0) {
            state.staging = session.vtcm() + kSizedStagingOffset;
            state.staging_stride = sized_stride(arguments);
        }
        if constexpr (size(HeldRegions{}) > 0) place_held(state, frame, HeldRegions{});
        if constexpr (size(typename F::StreamList{}) > 0) {
            for (int s = 0; s < size(typename F::StreamList{}); s++) state.streams[s] = frame.streams()[s];
        }
        if (!valid_streams<F>(state, StreamedList{})) return std::unexpected(runtime::Error::kBadParameter);
        clear_padding(state, Buffers{});

        if constexpr (kDriverless && size(typename F::StreamList{}) == 0) {
            return runtime::run_parallel(session, runtime::kHvxThreads, worker_main, &state);
        } else {
            return runtime::run_parallel_with_driver(session, runtime::kHvxThreads, worker_main, driver_main<F>,
                                                     &state);
        }
    }

    template <class F, class... Rs>
    static void place_held(Run & run, F & frame, List<Rs...>) {
        ((run.held[index_of<Rs>(HeldRegions{})] = reinterpret_cast<uint8_t *>(frame.template get<Rs>())), ...);
    }

    template <class F, class... Rs>
    static consteval bool holds(List<Rs...>) {
        return (F::template kHolds<Rs> && ...);
    }

    static size_t sized_stride(const Arguments & arguments) {
        using S = typename At<0, SizedStagings>::Type;
        return round_up(S::count(arguments) * sizeof(typename S::Element), 128);
    }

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

    template <class S, class... Primitives>
    static consteval bool engines_of(List<Primitives...>) {
        return ((Primitives::kEngine == (S::kOnDriver ? Engine::kHmx : Engine::kHvx)) && ...);
    }

    template <int... kStage>
    static consteval bool engines_match(std::integer_sequence<int, kStage...>) {
        return (engines_of<StageAt<kStage>>(typename StageAt<kStage>::Primitives{}) && ...);
    }

    template <class S>
    static consteval bool resources_of() {
        if constexpr (S::kOnDriver) {
            return size(typename Collect<ScratchOf, Used<S>>::Type{}) == 0;
        } else {
            return size(typename Collect<WeightsOf, Used<S>>::Type{}) == 0 &&
                   size(typename Collect<StreamedOf, Used<S>>::Type{}) == 0;
        }
    }

    template <int... kStage>
    static consteval bool resources_match(std::integer_sequence<int, kStage...>) {
        return (resources_of<StageAt<kStage>>() && ...);
    }

    template <class S, class... Primitives>
    static consteval bool split_taken(List<Primitives...>) {
        return S::kParts == 1 || (kTakesParts<Primitives, S::kParts> && ...);
    }

    template <int... kStage>
    static consteval bool splits_taken(std::integer_sequence<int, kStage...>) {
        return (split_taken<StageAt<kStage>>(typename StageAt<kStage>::Primitives{}) && ...);
    }

    template <class... Bs>
    static consteval bool buffers_between_stages(List<Bs...>) {
        return ((kProducer<Bs> >= 0 && kConsumer<Bs> > kProducer<Bs> && kConsumer<Bs> < kStages &&
                 accessed_within<Bs>(kProducer<Bs>, kConsumer<Bs>, Uses{}) &&
                 (kConsumer<Bs> == kProducer<Bs> + 1
                      ? used_at<In<Bs>>(kConsumer<Bs>, Uses{})
                      : written_only_at<Bs>(kProducer<Bs>, Uses{}) && !used_at<In<Bs>>(kProducer<Bs>, Uses{}) &&
                            !kOptional[kConsumer<Bs>])) &&
                ...);
    }

    template <class W>
    [[gnu::always_inline]] static uint32_t stream_bytes(const Arguments & arguments) {
        if constexpr (kBounded<W>) {
            return static_cast<uint32_t>(W::bytes(arguments));
        } else {
            return static_cast<uint32_t>(W::kBytes);
        }
    }

    template <class... Ws>
    static bool streams_fit(const Arguments & arguments, int stages, List<Ws...>) {
        return ((kFirstReader<Ws> >= stages || stream_bytes<Ws>(arguments) <= Ws::kBytes) && ...);
    }

    static void reset(Progress & progress, int * finished, int stride) {
        memset(&progress, 0, sizeof(progress));
        if constexpr (kWorkerStages > 0 && kChained) {
            memset(finished, 0, static_cast<size_t>(kWorkerStages) * stride * sizeof(int));
        }
    }

    template <class... Bs>
    static void clear_padding(const Run & run, List<Bs...>) {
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
    [[gnu::always_inline]] static std::atomic_ref<int> finished_parts(const Run & run, int unit) {
        return std::atomic_ref<int>(run.finished[kWorkerOrdinal<kStage> * run.stride + unit]);
    }

    template <int kStage>
    [[gnu::always_inline]] static bool finished(const Run & run, int unit) {
        if constexpr (StageAt<kStage>::kOnDriver) {
            return counter<kStage>(*run.progress).load() > unit;
        } else {
            return finished_parts<kStage>(run, unit).load() == StageAt<kStage>::kParts;
        }
    }

    template <int kStage>
    [[gnu::always_inline]] static bool ready(const Run & run, int unit) {
        if constexpr (kStage > 0) {
            if (!finished<kStage - 1>(run, unit)) return false;
        }
        if constexpr (kStage + 1 < kStages) {
            if (unit >= kRings[kStage] && (!kOptional[kStage + 1] || kStage + 1 < run.stages) &&
                !finished<kStage + 1>(run, unit - kRings[kStage])) {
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
        if constexpr (kStage == kProducer<B> && kOptional[kConsumer<B>]) {
            return kConsumer<B> < run.stages ? entry<B>(run, unit) : nullptr;
        } else {
            return entry<B>(run, unit);
        }
    }

    template <class F, class W>
    [[gnu::always_inline]] static StreamState & stream_state(const Run & run) {
        return *run.streams[index_of<W>(typename F::StreamList{})];
    }

    template <class F, class W>
    static bool valid_stream(const Run & run) {
        if (first_user<Streamed<W>>(Uses{}) >= run.stages) return true;
        const StreamState & s = stream_state<F, W>(run);
        if (s.source == nullptr || s.slots <= 0 || s.slot_bytes == 0) return false;
        int previous = s.released;
        for (int unit = 0; unit < run.units; unit++) {
            const int segment = W::segment(*run.arguments, unit);
            if (segment < previous || segment >= s.segments) return false;
            previous = segment;
        }
        return true;
    }

    template <class F, class... Ws>
    static bool valid_streams(const Run & run, List<Ws...>) {
        return (valid_stream<F, Ws>(run) && ...);
    }

    template <class F, int kStage, class P>
    [[gnu::always_inline]] static decltype(auto) bind(const Run & run, DriverState * state, int unit, int part,
                                                      int thread) {
        if constexpr (std::is_same_v<P, Arguments>) {
            return static_cast<const Arguments &>(*run.arguments);
        } else if constexpr (std::is_same_v<P, Unit>) {
            return Unit{unit};
        } else if constexpr (std::is_same_v<P, Part<StageAt<kStage>::kParts>>) {
            return P{part};
        } else if constexpr (kInput<P>) {
            static_assert(std::is_same_v<P, In<typename P::Resource>>, "mapped input requires Dataflow");
            return P{entry<typename P::Resource>(run, unit)};
        } else if constexpr (kIs<P, Out>) {
            return P{output<kStage, typename P::Resource>(run, unit)};
        } else if constexpr (kIs<P, Resident>) {
            using W = typename P::Resource;
            return P{run.regions[kStreamRegion<W>], stream_bytes<W>(*run.arguments),
                     kProgressive<W> ? &state->progressive : nullptr};
        } else if constexpr (kIs<P, Streamed>) {
            using W = typename P::Resource;
            constexpr int kIndex = index_of<W>(typename F::StreamList{});
            return P{state->slot_data[kIndex], state->slot_segment[kIndex]};
        } else if constexpr (kIs<P, HeldIn> || kIs<P, HeldOut>) {
            using R = typename P::Resource;
            return P{reinterpret_cast<typename R::Element *>(run.held[index_of<R>(HeldRegions{})])};
        } else {
            static_assert(kIs<P, Local>, "a parameter the schedule does not provide");
            using S = typename P::Resource;
            uint8_t * scratch;
            if constexpr (!S::kVtcm) {
                scratch = run.scratch + kScratchOffset<S> + static_cast<size_t>(thread) * kStride<S>;
            } else if constexpr (S::kCount > 0) {
                scratch = run.regions[kStagingRegion<S>] + static_cast<size_t>(thread) * kStride<S>;
            } else {
                scratch = run.staging + static_cast<size_t>(thread) * run.staging_stride;
            }
            return P{reinterpret_cast<typename S::Element *>(scratch)};
        }
    }

    template <class F, int kStage, class Primitive, class... Ps>
    [[gnu::always_inline]] static void call(const Run & run, DriverState * state, int unit, int part, int thread,
                                            List<Ps...>) {
        constexpr int kParts = StageAt<kStage>::kParts;
        if constexpr (kTakesParts<Primitive, kParts>) {
            [[clang::always_inline]] Primitive::template run<kParts>(
                bind<F, kStage, Ps>(run, state, unit, part, thread)...);
        } else {
            [[clang::always_inline]] Primitive::run(bind<F, kStage, Ps>(run, state, unit, part, thread)...);
        }
    }

    template <class W>
    [[gnu::always_inline]] static void push(const Run & run, DriverState & state) {
        if constexpr (!kProgressive<W>) {
            constexpr int kIndex = index_of<W>(Streams{});
            runtime::DmaRing & ring = *run.driver_ring;
            const uint32_t first = ring.pushed();
            if (kFirstReader<W> < run.stages) {
                ring.set_bypass(W::kBypass);
                uint8_t * region = run.regions[kStreamRegion<W>];
                const uint32_t bytes = stream_bytes<W>(*run.arguments);
                push_transfer(ring, region, Transfer{0, W::source(*run.arguments), bytes, 1, bytes, bytes});
            }
            state.ends[kIndex] = ring.pushed() - 1;
            if (ring.pushed() != first) {
                state.pushed = true;
                state.last = state.ends[kIndex];
            }
        }
    }

    template <class W>
    static Transfer transfer_of(const void * arguments, int index) {
        return W::transfer(*static_cast<const Arguments *>(arguments), index);
    }

    template <class W>
    [[gnu::always_inline]] static void start_progressive(const Run & run, DriverState & state) {
        if constexpr (kProgressive<W>) {
            Progressive & p = state.progressive;
            p.ring = run.driver_ring;
            p.region = run.regions[kStreamRegion<W>];
            p.arguments = run.arguments;
            p.transfer = transfer_of<W>;
            p.bypass = W::kBypass;
            p.transfers = kFirstReader<W> < run.stages ? W::transfers(*run.arguments) : 0;
            p.pushed = 0;
            p.arrived = 0;
            p.first = run.driver_ring->pushed();
            p.top_up();
        }
    }

    template <class... Ws>
    [[gnu::always_inline]] static void push_weights(const Run & run, DriverState & state, List<Ws...>) {
        (push<Ws>(run, state), ...);
        (start_progressive<Ws>(run, state), ...);
    }

    template <class W>
    static void refill(const Run & run, const DriverState & state, StreamState & s) {
        if (s.source == nullptr || state.progressive.pending()) return;
        runtime::DmaRing & ring = *run.driver_ring;
        const auto & source = *static_cast<const typename W::Source *>(s.source);
        ring.set_bypass(W::kBypass);
        const int ahead = contains<W>(StreamedList{}) ? s.slots : 1;
#pragma clang loop vectorize(disable) unroll(disable)
        while (s.pushed < s.segments && s.pushed - s.released < ahead) {
            const int slot = slot_of(s, s.pushed);
            uint8_t * base = s.base + static_cast<size_t>(slot) * s.slot_bytes;
            const int transfers = W::transfers(source, s.pushed);
#pragma clang loop vectorize(disable) unroll(disable)
            for (int t = 0; t < transfers; t++) push_transfer(ring, base, W::transfer(source, s.pushed, t));
            s.ends[slot] = ring.pushed() - 1;
            s.pushed++;
        }
    }

    template <class F, class... Ws>
    static void refill_all(const Run & run, const DriverState & state, List<Ws...>) {
        (refill<Ws>(run, state, stream_state<F, Ws>(run)), ...);
    }

    template <class W, int kStage>
    [[gnu::always_inline]] static int needed_segment(const Run & run, const DriverState & state) {
        if constexpr (used_at<Streamed<W>>(kStage, Uses{})) {
            const int units = units_of<kStage>(run);
            if (units == 0) return INT_MAX;
            return W::segment(*run.arguments, state.next[kStage] < units ? state.next[kStage] : units - 1);
        } else {
            return INT_MAX;
        }
    }

    template <class W, int... kStage>
    static int lowest_needed(const Run & run, const DriverState & state, std::integer_sequence<int, kStage...>) {
        int lowest = INT_MAX;
        int needed;
        ((needed = needed_segment<W, kStage>(run, state), lowest = needed < lowest ? needed : lowest), ...);
        return lowest;
    }

    template <class F, class W>
    static void release(const Run & run, const DriverState & state) {
        StreamState & s = stream_state<F, W>(run);
        const int lowest = lowest_needed<W>(run, state, std::make_integer_sequence<int, kStages>{});
        if (lowest != INT_MAX && lowest > s.released) {
            s.released = lowest;
            refill<W>(run, state, s);
        }
    }

    template <class F, class... Ws>
    static void release_all(const Run & run, const DriverState & state, List<Ws...>) {
        (release<F, Ws>(run, state), ...);
    }

    template <class F, class W>
    [[gnu::always_inline]] static bool segment_in(const Run & run, DriverState & state, int unit) {
        const StreamState & s = stream_state<F, W>(run);
        const int segment = W::segment(*run.arguments, unit);
        const int slot = slot_of(s, segment);
        if (segment >= s.pushed || !run.driver_ring->try_wait_through(s.ends[slot])) return false;
        constexpr int kIndex = index_of<W>(typename F::StreamList{});
        state.slot_data[kIndex] = s.base + static_cast<size_t>(slot) * s.slot_bytes;
        state.slot_segment[kIndex] = segment;
        return true;
    }

    template <class F, class... Ws>
    [[gnu::always_inline]] static bool segments_in(const Run & run, DriverState & state, int unit, List<Ws...>) {
        return (segment_in<F, Ws>(run, state, unit) && ... && true);
    }

    template <int kStage>
    using StageStreamed = typename Collect<StreamedOf, Used<StageAt<kStage>>>::Type;

    template <class Primitive>
    [[gnu::always_inline]] static void wait_weights(const Run & run, const DriverState & state) {
        if constexpr (kLastWaited<Primitive, 1> >= 0) {
            run.driver_ring->wait_through(state.ends[kLastWaited<Primitive, 1>]);
        }
    }

    template <class F, int kStage, class... Primitives>
    [[gnu::always_inline]] static void drive(const Run & run, DriverState & state, int unit, List<Primitives...>) {
        ((wait_weights<Primitives>(run, state),
          call<F, kStage, Primitives>(run, &state, unit, 0, runtime::kHvxThreads, Parameters<Primitives, 1>{})),
         ...);
    }

    template <class F, int kStage>
    [[gnu::always_inline]] static bool try_driver(const Run & run, DriverState & state) {
        const int unit = state.next[kStage];
        if (unit >= units_of<kStage>(run) ||
            !passed_earlier<kStage>(state, unit, std::make_integer_sequence<int, kStage>{}) ||
            !ready<kStage>(run, unit) || !segments_in<F>(run, state, unit, StageStreamed<kStage>{})) {
            return false;
        }

        drive<F, kStage>(run, state, unit, typename StageAt<kStage>::Primitives{});
        state.next[kStage] = unit + 1;
        counter<kStage>(*run.progress).store(unit + 1);
        if constexpr (size(StageStreamed<kStage>{}) > 0) release_all<F>(run, state, StageStreamed<kStage>{});
        return true;
    }

    template <int... kStage>
    [[gnu::always_inline]] static void clear(DriverState & state, std::integer_sequence<int, kStage...>) {
        ((state.next[kStage] = 0), ...);
        state.pushed = false;
        state.last = 0;
        state.progressive.transfers = 0;
        state.progressive.pushed = 0;
        state.progressive.arrived = 0;
        state.progressive.first = 0;
    }

    template <class F>
    [[gnu::noinline]] static void driver_main(void * pointer) {
        const Run run = *static_cast<const Run *>(pointer);
        runtime::DmaRing & ring = *run.driver_ring;
        run.session->lock_hmx();
        DriverState state;
        clear(state, std::make_integer_sequence<int, kStages>{});
        push_weights(run, state, Streams{});
        if constexpr (size(StreamedList{}) > 0) {
            while (state.progressive.pending()) {
                ring.pop();
                state.progressive.top_up();
            }
            release_all<F>(run, state, StreamedList{});
        }
        refill_all<F>(run, state, typename F::StreamList{});

        while (((state.next[kDriverOrder] < units_of<kDriverOrder>(run)) || ... || false)) {
            static_cast<void>((try_driver<F, kDriverOrder>(run, state) || ... || false));
        }

        Progressive & progressive = state.progressive;
        if (progressive.pushed > 0) {
            ring.wait_through(progressive.first + static_cast<uint32_t>(progressive.pushed - 1));
        }
        progressive.transfers = progressive.pushed;
        refill_all<F>(run, state, typename F::StreamList{});
        if (state.pushed) ring.wait_through(state.last);
        run.session->unlock_hmx();
    }

    template <int kStage, class... Primitives>
    [[gnu::always_inline]] static void work(const Run & run, int unit, int part, int thread, List<Primitives...>) {
        constexpr int kParts = StageAt<kStage>::kParts;
        (call<NoFrame, kStage, Primitives>(run, nullptr, unit, part, thread, Parameters<Primitives, kParts>{}), ...);
    }

    template <int kStage>
    [[gnu::always_inline]] static bool try_worker(const Run & run, int thread, bool & waiting) {
        constexpr int kParts = StageAt<kStage>::kParts;
        const std::atomic_ref<int> next = counter<kStage>(*run.progress);
        if constexpr (!kChained) {
            const int part = next.fetch_add(1);
            if (part >= units_of<kStage>(run) * kParts) return false;
            const int unit = part / kParts;
            work<kStage>(run, unit, part - unit * kParts, thread, typename StageAt<kStage>::Primitives{});
            return true;
        } else {
            int part = next.load();
            if (part >= units_of<kStage>(run) * kParts) return false;

            waiting = true;
            const int unit = part / kParts;
            if (!ready<kStage>(run, unit)) return false;

            if (next.compare_exchange_strong(part, part + 1)) {
                work<kStage>(run, unit, part - unit * kParts, thread, typename StageAt<kStage>::Primitives{});
                const std::atomic_ref<int> parts = finished_parts<kStage>(run, unit);
                if constexpr (kParts == 1) {
                    parts.store(1);
                } else {
                    parts.fetch_add(1);
                }
            }
            return true;
        }
    }

    static void worker_main(void * pointer, int thread) {
        const Run run = *static_cast<const Run *>(pointer);
        while (true) {
            bool waiting = false;
            if ((try_worker<kWorkerOrder>(run, thread, waiting) || ... || false)) continue;
            if (!waiting) return;
        }
    }

  public:
    using ArgumentsType = Arguments;
    using First = typename StagePrimitive<StageAt<0>>::Type;
    using HeldList = HeldRegions;
    using HeldInList = HeldInRegions;
    using HeldOutList = HeldOutRegions;
    using StreamedRegions = StreamedList;
    static constexpr int kOptionalStages = kStages - kAlwaysStages;
    static constexpr size_t kFixedVtcmBytes = size(SizedStagings{}) > 0 ? kSizedStagingOffset : Layout::kTotal;
    static constexpr bool kVtcmBytesFixed = [] {
        if constexpr (size(SizedStagings{}) > 0) {
            return false;
        } else if constexpr (size(Streams{}) == 0) {
            return true;
        } else {
            return !kBounded<typename At<size(Streams{}) - 1, Streams>::Type>;
        }
    }();
};

template <class P, class U>
struct Counted : P {
    [[gnu::always_inline]] static size_t vtcm_bytes(const typename P::ArgumentsType & a) {
        if constexpr (P::kOptionalStages > 0) {
            return P::vtcm_bytes(a, U::stages(a));
        } else {
            return P::vtcm_bytes(a);
        }
    }

    template <class F>
    [[gnu::always_inline]] static runtime::Status run(F & frame, const typename P::ArgumentsType & a) {
        if constexpr (P::kOptionalStages > 0) {
            return P::run(frame, a, U::units(a), U::stages(a));
        } else {
            return P::run(frame, a, U::units(a));
        }
    }
};

template <class Arguments, class StageChain, class... Units>
struct PipelineOf;

template <class Arguments, class... Stages>
struct PipelineOf<Arguments, Chain<Stages...>> {
    using Type = Pipeline<Arguments, Chain<Stages...>, typename PriorityOrder<true, Stages...>::Type,
                          typename PriorityOrder<false, Stages...>::Type>;
};

template <class Arguments, class... Stages, class U>
struct PipelineOf<Arguments, Chain<Stages...>, U> {
    using Type = Counted<typename PipelineOf<Arguments, Chain<Stages...>>::Type, U>;
};

}

template <class Arguments, class StageChain, class... Units>
using Pipeline = typename detail::PipelineOf<Arguments, StageChain, Units...>::Type;

template <int kCount>
struct FixedUnits {
    template <class A>
    static constexpr int units(const A &) {
        return kCount;
    }
};

template <class Arguments, class Primitive, class Units = Primitive>
using WorkerPipeline = Pipeline<Arguments, Chain<Stage<Primitive, OnWorkers<0>>>, Units>;

}
