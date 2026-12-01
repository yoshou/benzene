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

#include "dsp/hmx/instructions.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/vtcm_layout.h"

// A primitive computes one unit (a row block, a tile) and declares the resources it needs: kEngine, and the
// parameters of its run, which the schedule provides for each unit:
//   const Arguments &   the call's arguments
//   Unit                the unit
//   Part<kParts>        the part of the unit, when the stage splits units (run is then a template on kParts)
//   In<B>, Out<B>       the unit's entry of buffer B in VTCM
//   Resident<W>         weights W in VTCM, brought in by the driver's DMA once per run
//   Streamed<W>         the unit's segment of stream W, brought into a frame's region by the driver's DMA as the runs
//                       in the frame free its slots
//   Held<R>             region R of the frame the run is in (VTCM kept from run to run), on either engine
//   Local<S>            the thread's scratch S: in DDR (Scratch) or in VTCM (Staging)
// bound by their types, a run taking them in the order: the arguments, the unit, the part, what it reads, what it
// writes, its scratch. The schedule decides the rest: the stages and the primitives fused into each, the thread a stage
// runs on, its split, the depth of its ring to the next stage and the order in which the threads look for work. The
// VTCM layout and the DMA order follow from it. A run takes any number of units; a frame keeps its regions at the top
// of VTCM for the runs in it, below them.
namespace benzene::schedule {

enum class Engine : uint8_t {
    kHmx,
    kHvx,
};

constexpr int kMaximumStages = 8;
constexpr size_t kRegionAlignment = 2048;  // a frame's regions and slots: HMX operands (tiles) among them
constexpr int kMaximumSlots = 4;
constexpr int kMaximumFrameStreams = 4;

// Elements [kZeroFrom, kCount) stay zero in every entry.
template <class T, size_t kElements, size_t kZeroFrom = kElements>
struct Buffer {
    using Element = T;
    static constexpr size_t kCount = kElements;
    static constexpr size_t kZeroPaddingFrom = kZeroFrom;
};

// A DMA transfer: `rows` rows of row_bytes from `source` (source_stride apart) to the bytes from `offset` on of the
// weights or the segment's slot (destination_stride apart).
struct Transfer {
    size_t offset;
    const void * source;
    uint32_t row_bytes;
    uint32_t rows;
    uint32_t destination_stride;
    uint32_t source_stride;
};

// A Weights type also has source(arguments), one transfer of kBytes (bytes(arguments) when a call may use less), or
// transfers(arguments) and transfer(arguments, i) (bytes(arguments): their extent, when less than kBytes); kBypass,
// the transfers' L2 bypass (both sides by default: read-only weights); kProgressive, the primitives waiting for the
// transfers themselves (Resident::wait) instead of the schedule for all of them before a primitive's unit.
template <size_t kMaximumBytes>
struct Weights {
    static constexpr size_t kBytes = kMaximumBytes;
};

// A thread's scratch of kElements Ts, in DDR (Scratch) or in VTCM beside the run's buffers (Staging: kElements 0
// takes count(arguments) of them, at most one such staging per pipeline).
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

// VTCM a Frame keeps for the runs in it: kElements Ts (0: the frame's caller gives its bytes, Bytes<R>).
template <class T, size_t kElements = 0>
struct Region {
    using Element = T;
    static constexpr size_t kCount = kElements;
};

// Segments brought into a frame's region by the DMA of the runs' driver, segment s into slot s % slots, a slot taking
// the next segment once no run needs its segment again. A type derived from Stream has Source;
// transfers(source, segment) and transfer(source, segment, i) (offsets within the slot); segment(arguments, unit) for
// the Arguments of each run that reads it, which do not decrease from unit to unit nor from one run in the frame to the
// next; kSlots and kSlotBytes, or the frame's caller gives them (Slots<W>); kBypass and kProgressive as Weights. The
// frame's caller starts it (Frame::start) before the runs.
struct Stream {};

template <class R>
struct Bytes {
    size_t value;
};

template <class W>
struct Slots {
    int count;
    size_t bytes;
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

// A ring's free descriptors for a push (the oldest waited for when it is full).
inline void push_transfer(runtime::DmaRing & ring, uint8_t * base, const Transfer & t) {
    if (ring.depth() >= runtime::DmaRing::kCapacity - 1) ring.pop();
    ring.push(base + t.offset, t.source, t.row_bytes, t.rows, t.destination_stride, t.source_stride);
}

// Progressive weights on the way (the driver's): their transfers pushed as the ring has room, consecutive in it (the
// last of a run's pushes until all are in); a primitive waits for each transfer before reading its bytes.
struct Progressive {
    runtime::DmaRing * ring;
    uint8_t * region;
    const void * arguments;
    Transfer (*transfer)(const void * arguments, int index);
    runtime::DmaBypass bypass;
    int transfers;
    int pushed;
    int arrived;
    uint32_t first;  // transfer 0's sequence number in the ring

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
        while (index >= pushed) {  // the ring full of earlier transfers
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
    Progressive * progress;  // progressive weights

    // Progressive weights: until transfers 0 .. index are in.
    void wait(int index) const { progress->wait(index); }
};

template <class W>
struct Streamed {
    using Resource = W;
    const uint8_t * data;  // the slot of the unit's segment
    int segment;
};

template <class R>
struct Held {
    using Resource = R;
    typename R::Element * data;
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
struct StreamedOf {
    using Type = List<>;
};
template <class W>
struct StreamedOf<Streamed<W>> {
    using Type = List<W>;
};

template <class P>
struct HeldOf {
    using Type = List<>;
};
template <class R>
struct HeldOf<Held<R>> {
    using Type = List<R>;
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
template <class R>
struct IsStream : std::bool_constant<std::is_base_of_v<Stream, R>> {};

template <class W>
constexpr bool kBounded = requires { &W::bytes; };

template <class W, class A>
constexpr bool kListed = requires(const A & a) {
    W::transfers(a);
    W::transfer(a, 0);
};

template <class W>
constexpr bool kProgressive = [] {
    if constexpr (requires { W::kProgressive; }) {
        return static_cast<bool>(W::kProgressive);
    } else {
        return false;
    }
}();

template <class W>
constexpr runtime::DmaBypass kBypass = [] {
    if constexpr (requires { W::kBypass; }) {
        return W::kBypass;
    } else {
        return runtime::DmaBypass::kBoth;
    }
}();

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

// The fixed-size weights first, then `between` regions (the buffers, the fixed stagings), then the weights of a size
// known at run time, each in DMA order.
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
    return (bytes + alignment - 1) / alignment * alignment;
}

}  // namespace detail

template <class... Stages>
struct Chain {};

struct alignas(128) Counter {
    int value;
};

// Per stage, a counter (a driver stage's units finished, a worker stage's parts claimed).
struct Progress {
    Counter counters[kMaximumStages];
};

// One per session, shared by the schedules: one run at a time. Per worker stage of a run, the parts finished of each
// unit (rows of 128-byte lines). The driver's ring: its sequence numbers go on from run to run, a frame's segments on
// the way from a run into the next ones.
struct Resources {
    std::atomic<int> in_use{0};
    runtime::HeapObject<Progress> progress;
    runtime::HeapObject<runtime::DmaRing> driver_ring;
    runtime::GrowingArray<int> finished;
    runtime::GrowingArray<uint8_t> scratch;
};

// The ints of a worker stage's row of finished parts for `units` units.
constexpr int finished_stride(int units) {
    return (units + 31) / 32 * 32;
}

// The finished parts' ints allocated with the resources: few, as a run with more units grows them then.
constexpr size_t kFinishedReserved = 1024;

// On the calling thread (the ring's initialization may take vector stores).
[[gnu::noinline]] inline bool allocate_resources(Resources & resources) {
    static_assert(std::is_trivially_destructible_v<Progress>, "freed without a destructor call");
    if (!resources.progress) {
        resources.progress = runtime::allocate_object<Progress>(128);
        if (resources.progress) new (resources.progress.get()) Progress();
        if (resources.finished.reserve(kFinishedReserved) == nullptr) resources.progress.reset();
    }
    if (!resources.driver_ring) {
        resources.driver_ring = runtime::allocate_object<runtime::DmaRing>(64);
        if (resources.driver_ring) resources.driver_ring->initialize(runtime::DmaBypass::kBoth);
    }
    return resources.progress && resources.driver_ring;
}

// The session's resources, allocated at the first call; nullptr when out of memory.
inline Resources * session_resources(runtime::Session & session) {
    Resources * resources = session.state<Resources>();
    if (resources == nullptr) return nullptr;
    if (!resources->progress || !resources->driver_ring) [[unlikely]] {
        if (!allocate_resources(*resources)) return nullptr;
    }
    return resources;
}

// The driver's ring's transfers done, waited for by the driver thread: they are its DMA (only the issuing thread's
// dmpoll moves a stalled transfer on), and QuRT pauses them while that thread sleeps.
[[gnu::noinline]] inline void drain_driver_main(void * ring) {
    static_cast<runtime::DmaRing *>(ring)->drain();
}

inline void no_work(void *, int) {}

inline void drain_on_driver(runtime::Session & session, runtime::DmaRing & ring) {
    if (ring.depth() == 0) return;
    static_cast<void>(runtime::run_parallel_with_driver(session, 1, no_work, drain_driver_main, &ring));
}

// A frame's stream between its runs: the segments to bring in, those pushed (brought in or on the way) and those
// released (their slots free); per slot the sequence numbers of its segment's first and last transfers.
struct StreamState {
    const void * source;
    int segments;
    int pushed;
    int released;
    int slots;
    size_t slot_bytes;
    uint8_t * base;
    uint32_t firsts[kMaximumSlots];
    uint32_t ends[kMaximumSlots];
};

// The slot of a stream's segment: no division for one or two slots (the usual counts), as the driver finds it per unit.
inline int slot_of(const StreamState & s, int segment) {
    return s.slots == 2 ? (segment & 1) : s.slots == 1 ? 0 : segment % s.slots;
}

template <class... Regions>
class Frame;

namespace detail {

template <class F>
constexpr bool kIsFrameType = false;
template <class... Regions>
constexpr bool kIsFrameType<Frame<Regions...>> = true;

}  // namespace detail

// Regions of VTCM at the top of a session's (each at a 2 KB boundary, the first at the top) for pipeline runs in the
// frame, below them (Pipeline::run(frame, ...)): their primitives' Held<R> is the frame's region R, their Streamed<W> a
// slot of its stream W. Regions of no fixed size take their bytes from the constructor's Bytes<R> and Slots<W>. A frame
// made from another (F::With<More...>) holds the other's regions and streams too and places its own below them. A
// stream's segments come in during the runs in the frame, those of a later run's units during the runs before it: they
// stay on the way from a run into the next. A segment pushed for a run that does not come is waited for when the
// stream starts again or the frame ends, by the driver thread.
template <class... Regions>
class Frame {
  public:
    static constexpr bool kIsFrame = true;
    using RegionList = detail::List<Regions...>;
    using StreamList = typename detail::Filter<detail::IsStream, RegionList>::Type;
    static constexpr int kRegions = static_cast<int>(sizeof...(Regions));
    static constexpr int kStreams = detail::size(StreamList{});
    static_assert(detail::size(typename detail::Deduplicate<detail::List<>, RegionList>::Type{}) == kRegions,
                  "distinct regions");
    static_assert(kStreams <= kMaximumFrameStreams);

    template <class... More>
    using With = Frame<Regions..., More...>;

    template <class R>
    static constexpr bool kHolds = detail::contains<R>(RegionList{});

    template <class... Sizes>
    explicit Frame(runtime::Session & session, Sizes... sizes)
        : Frame(Placed{}, session, 0, nullptr, nullptr, sizes...) {}

    // The regions and streams of `parent` (the first of Regions), its own below them.
    template <class... Parents, class... Sizes>
    explicit Frame(Frame<Parents...> & parent, Sizes... sizes)
        : Frame(Placed{}, parent.session(), static_cast<int>(sizeof...(Parents)), parent.regions_, parent.streams_,
                sizes...) {
        static_assert(std::is_same_v<detail::List<Parents...>, typename Prefix<sizeof...(Parents)>::Type>,
                      "a frame made from another holds the other's regions first");
    }

    ~Frame() {
        bool pushed = false;
        for (int s = 0; s < kStreams; s++) {
            pushed = pushed || (streams_[s] == &own_streams_[s] && own_streams_[s].pushed > 0);
        }
        if (pushed && resources_ != nullptr) drain_on_driver(below_, *resources_->driver_ring);
    }
    Frame(const Frame &) = delete;
    Frame & operator=(const Frame &) = delete;

    runtime::Status status() const {
        if (!placed_) return std::unexpected(runtime::Error::kNoMemory);
        return {};
    }

    // The session of the runs in the frame: the VTCM below its regions.
    runtime::Session & session() { return below_; }

    template <class R>
    typename R::Element * get() const {
        static_assert(kHolds<R>);
        return reinterpret_cast<typename R::Element *>(regions_[detail::index_of<R>(RegionList{})]);
    }

    // Stream W's segments [0, segments) of `source` (kept by the caller), brought in by the next runs in the frame.
    template <class W>
    void start(const typename W::Source & source, int segments) {
        StreamState & s = stream<W>();
        if (s.pushed > 0 && resources_ != nullptr) drain_on_driver(below_, *resources_->driver_ring);
        s.source = &source;
        s.segments = segments;
        s.pushed = 0;
        s.released = 0;
    }

    template <class W>
    StreamState & stream() {
        static_assert(detail::contains<W>(StreamList{}));
        return *streams_[detail::index_of<W>(StreamList{})];
    }

    StreamState * const * streams() const { return streams_; }

  private:
    template <class...>
    friend class Frame;

    template <size_t kCount>
    struct Prefix {
        template <size_t... k>
        static detail::List<typename detail::At<static_cast<int>(k), RegionList>::Type...> make(
            std::index_sequence<k...>);
        using Type = decltype(make(std::make_index_sequence<kCount>{}));
    };

    struct Placed {};

    template <class... Sizes>
    Frame(Placed, runtime::Session & session, int inherited, uint8_t * const * parent_regions,
          StreamState * const * parent_streams, Sizes... sizes)
        : resources_(session_resources(session)),
          bytes_{region_bytes<Regions>(sizes...)...},
          top_(aligned_top(session)),
          placed_(resources_ != nullptr && own_bytes(inherited) <= static_cast<size_t>(top_ - session.vtcm())),
          below_(session.with_vtcm_bytes(placed_ ? static_cast<uint32_t>(top_ - session.vtcm() - own_bytes(inherited))
                                                 : 0)) {
        uint8_t * at = top_;
        for (int r = 0; r < kRegions; r++) {
            if (r < inherited) {
                regions_[r] = parent_regions[r];
                continue;
            }
            at -= bytes_[r];
            regions_[r] = placed_ ? at : nullptr;
        }
        int stream = 0;
        int region = 0;
        ((init_stream<Regions>(stream, region++, inherited, parent_streams, sizes...)), ...);
    }

    template <class R, class... Sizes>
    static size_t region_bytes(Sizes... sizes) {
        if constexpr (std::is_base_of_v<Stream, R>) {
            const Slots<R> slots = slots_of<R>(sizes...);
            return static_cast<size_t>(slots.count) * detail::round_up(slots.bytes, kRegionAlignment);
        } else if constexpr (R::kCount > 0) {
            return detail::round_up(R::kCount * sizeof(typename R::Element), kRegionAlignment);
        } else {
            size_t bytes = 0;
            ((given<Bytes<R>>(sizes, bytes)), ...);
            return detail::round_up(bytes, kRegionAlignment);
        }
    }

    template <class W, class... Sizes>
    static Slots<W> slots_of(Sizes... sizes) {
        if constexpr ((std::is_same_v<Sizes, Slots<W>> || ...)) {
            Slots<W> slots{0, 0};
            ((given<Slots<W>>(sizes, slots)), ...);
            return slots;
        } else if constexpr (requires {
                                 W::kSlots;
                                 W::kSlotBytes;
                             }) {
            return {W::kSlots, W::kSlotBytes};
        } else {
            return {0, 0};  // inherited, or none given: no slots
        }
    }

    template <class Wanted, class Size, class Value>
    static void given(const Size & size, Value & value) {
        if constexpr (std::is_same_v<Size, Wanted>) {
            if constexpr (std::is_same_v<Wanted, Value>) {
                value = size;
            } else {
                value = size.value;
            }
        }
    }

    template <class R, class... Sizes>
    void init_stream(int & stream, int region, int inherited, StreamState * const * parent_streams, Sizes... sizes) {
        if constexpr (std::is_base_of_v<Stream, R>) {
            if (region < inherited) {
                streams_[stream] = parent_streams[stream];
            } else {
                const Slots<R> slots = slots_of<R>(sizes...);
                own_streams_[stream] = StreamState{
                    nullptr,          0,  0, 0, slots.count, detail::round_up(slots.bytes, kRegionAlignment),
                    regions_[region], {}, {}};
                streams_[stream] = &own_streams_[stream];
            }
            stream++;
        }
    }

    static uint8_t * aligned_top(const runtime::Session & session) {
        const uintptr_t top = reinterpret_cast<uintptr_t>(session.vtcm()) + session.vtcm_bytes();
        return reinterpret_cast<uint8_t *>(top / kRegionAlignment * kRegionAlignment);
    }

    size_t own_bytes(int inherited) const {
        size_t bytes = 0;
        for (int r = inherited; r < kRegions; r++) bytes += bytes_[r];
        return bytes;
    }

    Resources * resources_;
    std::array<size_t, sizeof...(Regions)> bytes_;
    uint8_t * top_;
    bool placed_;
    runtime::Session below_;
    uint8_t * regions_[kRegions > 0 ? kRegions : 1];
    StreamState own_streams_[kStreams > 0 ? kStreams : 1];
    StreamState * streams_[kStreams > 0 ? kStreams : 1];
};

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

// A run outside any frame.
struct NoFrame {
    using RegionList = List<>;
    using StreamList = List<>;
    template <class R>
    static constexpr bool kHolds = false;
};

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
        static_assert(size(HeldRegions{}) == 0 && size(StreamedList{}) == 0, "held and streamed: a run in a Frame");
        NoFrame frame;
        return start(session, frame, arguments, units, stages);
    }

    // The same in a frame, below its regions.
    template <class F>
        requires F::kIsFrame
    static runtime::Status run(F & frame, const Arguments & arguments, int units, int stages = kStages) {
        static_assert(holds<F>(HeldRegions{}) && holds<F>(StreamedList{}), "the frame holds the run's regions");
        if (const runtime::Status placed = frame.status(); !placed) return placed;
        return start(frame.session(), frame, arguments, units, stages);
    }

    // The VTCM of a run of the arguments, below any frame.
    static size_t vtcm_bytes(const Arguments & arguments, int stages = kStages) {
        if constexpr (size(SizedStagings{}) > 0) {
            return kSizedStagingOffset + runtime::kHvxThreads * sized_stride(arguments);
        } else {
            constexpr int kLast = size(Streams{}) - 1;
            if constexpr (kLast < 0) {
                return Layout::kTotal;
            } else if constexpr (!kBounded<typename At<kLast, Streams>::Type>) {
                return Layout::kTotal;
            } else {  // the weights of a size known at run time come last: the last of them takes what the call uses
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

    template <class B>
    static constexpr int kProducer = first_user<Out<B>>(Uses{});
    template <class B>
    static constexpr int kDepth = kRings[kProducer<B>];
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

    // The last weights (in DMA order) a primitive waits for before its unit: of those it reads, the last one not
    // progressive (-1: none).
    template <class Primitive, int kParts>
    static constexpr int kLastWaited = []<class... Ws>(List<Ws...>) {
        int last = -1;
        ((last = !kProgressive<Ws> && index_of<Ws>(Streams{}) > last ? index_of<Ws>(Streams{}) : last), ...);
        return last;
    }(typename Collect<WeightsOf, Parameters<Primitive, kParts>>::Type{});

    // The regions' addresses come from a table: with them visible as one base plus offsets, the compiler schedules the
    // primitives' loads and stores worse.
    struct Run {
        const Arguments * arguments;
        uint8_t * scratch;
        int units;
        int stages;
        runtime::Session * session;
        runtime::DmaRing * driver_ring;
        Progress * progress;
        int * finished;  // [worker stage][stride]
        int stride;
        uint8_t * staging;  // the staging of a size known at run time
        size_t staging_stride;
        uint8_t * regions[kRegionBytes.size()];
        uint8_t * held[size(HeldRegions{}) > 0 ? size(HeldRegions{}) : 1];
        StreamState * streams[kMaximumFrameStreams];  // the frame's
    };

    struct DriverState {
        int next[kStages];
        uint32_t ends[size(Streams{}) > 0 ? size(Streams{}) : 1];  // per weights its last transfer's sequence number
        bool pushed;                                               // any weights not progressive
        uint32_t last;                                             // their last transfer's sequence number
        Progressive progressive;
        // per stream of the frame, the slot (and segment) of the unit segment_in found in, for the unit's primitives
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
        static_assert(size(SizedStagings{}) == 0 || !kAnyBounded, "a size known at run time: weights' or a staging's");

        if (units < 0 || stages < kAlwaysStages || stages > kStages || !streams_fit(arguments, stages, Streams{})) {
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
        if constexpr (kWorkerStages > 0) {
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
        clear_padding(state, Buffers{});

        return runtime::run_parallel_with_driver(session, runtime::kHvxThreads, worker_main, driver_main<F>, &state);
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
        return ((kProducer<Bs> >= 0 && kProducer<Bs> + 1 < kStages &&
                 accessed_within<Bs>(kProducer<Bs>, kProducer<Bs> + 1, Uses{}) &&
                 used_at<In<Bs>>(kProducer<Bs> + 1, Uses{})) &&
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
        if constexpr (kWorkerStages > 0) memset(finished, 0, static_cast<size_t>(kWorkerStages) * stride * sizeof(int));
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

    // u's input is in the ring from the stage before, and its entry in the ring to the stage after is free.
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
        if constexpr (kStage == kProducer<B> && kOptional[kStage + 1]) {
            return kStage + 1 < run.stages ? entry<B>(run, unit) : nullptr;
        } else {
            return entry<B>(run, unit);
        }
    }

    template <class F, class W>
    [[gnu::always_inline]] static StreamState & stream_state(const Run & run) {
        return *run.streams[index_of<W>(typename F::StreamList{})];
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
        } else if constexpr (kIs<P, In>) {
            return P{entry<typename P::Resource>(run, unit)};
        } else if constexpr (kIs<P, Out>) {
            return P{output<kStage, typename P::Resource>(run, unit)};
        } else if constexpr (kIs<P, Resident>) {
            using W = typename P::Resource;
            return P{run.regions[kStreamRegion<W>], stream_bytes<W>(*run.arguments),
                     kProgressive<W> ? &state->progressive : nullptr};
        } else if constexpr (kIs<P, Streamed>) {  // on the driver (resources_match): the slot segment_in found
            using W = typename P::Resource;
            constexpr int kIndex = index_of<W>(typename F::StreamList{});
            return P{state->slot_data[kIndex], state->slot_segment[kIndex]};
        } else if constexpr (kIs<P, Held>) {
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

    // ---- the driver: weights and stream segments by DMA (its ring, scalar code only), then its stages

    // Weights not progressive, all of their transfers.
    template <class W>
    [[gnu::always_inline]] static void push(const Run & run, DriverState & state) {
        if constexpr (!kProgressive<W>) {
            constexpr int kIndex = index_of<W>(Streams{});
            runtime::DmaRing & ring = *run.driver_ring;
            const uint32_t first = ring.pushed();
            if (kFirstReader<W> < run.stages) {
                ring.set_bypass(kBypass<W>);
                uint8_t * region = run.regions[kStreamRegion<W>];
                if constexpr (kListed<W, Arguments>) {
                    const int transfers = W::transfers(*run.arguments);
#pragma clang loop vectorize(disable) unroll(disable)
                    for (int t = 0; t < transfers; t++) push_transfer(ring, region, W::transfer(*run.arguments, t));
                } else {
                    const uint32_t bytes = stream_bytes<W>(*run.arguments);
                    push_transfer(ring, region, Transfer{0, W::source(*run.arguments), bytes, 1, bytes, bytes});
                }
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

    // The progressive weights: the transfers the ring takes, the others as the primitives wait for them.
    template <class W>
    [[gnu::always_inline]] static void start_progressive(const Run & run, DriverState & state) {
        if constexpr (kProgressive<W>) {
            static_assert(kListed<W, Arguments>, "progressive weights come in transfers");
            Progressive & p = state.progressive;
            p.ring = run.driver_ring;
            p.region = run.regions[kStreamRegion<W>];
            p.arguments = run.arguments;
            p.transfer = transfer_of<W>;
            p.bypass = kBypass<W>;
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

    // Segments into the stream's free slots (none while progressive weights still come: their transfers stay
    // consecutive in the ring). A run that does not read the stream pushes only the next segment, the one a later run
    // reads first, and leaves the others to the runs that read them.
    template <class W>
    static void refill(const Run & run, const DriverState & state, StreamState & s) {
        if (state.progressive.pending()) return;
        runtime::DmaRing & ring = *run.driver_ring;
        const auto & source = *static_cast<const typename W::Source *>(s.source);
        ring.set_bypass(kBypass<W>);
        const int ahead = contains<W>(StreamedList{}) ? s.slots : 1;
#pragma clang loop vectorize(disable) unroll(disable)
        while (s.pushed < s.segments && s.pushed < s.released + ahead) {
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

    // The segment of W a stage needs next (its last unit's once it is done; INT_MAX when it reads none, or is left
    // out).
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

    // The slots of the segments no stage of the run needs again, for the next ones.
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

    // The unit's segment of W is pushed and in: its slot, for the unit's primitives.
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

    // Element by element at constant indices: a loop or a memset could become vector stores.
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

    // The fifth thread holds HMX and must not execute an HVX instruction.
    template <class F>
    [[gnu::noinline]] static void driver_main(void * pointer) {
        const Run run = *static_cast<const Run *>(pointer);
        runtime::DmaRing & ring = *run.driver_ring;
        hmx::lock(*run.session);
        DriverState state;
        clear(state, std::make_integer_sequence<int, kStages>{});
        push_weights(run, state, Streams{});
        if constexpr (size(StreamedList{}) > 0) release_all<F>(run, state, StreamedList{});
        refill_all<F>(run, state, typename F::StreamList{});

        while (((state.next[kDriverOrder] < units_of<kDriverOrder>(run)) || ... || false)) {
            static_cast<void>((try_driver<F, kDriverOrder>(run, state) || ... || false));
        }

        // The run's weights in; the frame's next segments stay on the way into the next runs, which this thread drives
        // and where it waits for them (QuRT pauses its DMA while it sleeps and resumes it when it runs again).
        Progressive & progressive = state.progressive;
        if (progressive.pushed > 0) {
            ring.wait_through(progressive.first + static_cast<uint32_t>(progressive.pushed - 1));
        }
        progressive.transfers = progressive.pushed;
        refill_all<F>(run, state, typename F::StreamList{});
        if (state.pushed) ring.wait_through(state.last);
        hmx::unlock(*run.session);
    }

    // ---- the workers

    template <int kStage, class... Primitives>
    [[gnu::always_inline]] static void work(const Run & run, int unit, int part, int thread, List<Primitives...>) {
        constexpr int kParts = StageAt<kStage>::kParts;
        (call<NoFrame, kStage, Primitives>(run, nullptr, unit, part, thread, Parameters<Primitives, kParts>{}), ...);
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
