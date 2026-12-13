#pragma once

#include "dsp/schedule/dependency.h"
#include "dsp/schedule/resources.h"
#include "dsp/schedule/window.h"

namespace benzene::schedule {

namespace detail {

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
                "conflicting resource sizes");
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
                "conflicting resource sizes");
            static_assert(R::kCount && R::kCount <= kVtcmBytes / sizeof(typename R::Element) / kSlots<R>);
            return R::kCount * sizeof(typename R::Element) * kSlots<R>;
        } else if constexpr (requires { R::kBytes; }) {
            static_assert(R::kBytes > 0 && R::kBytes <= kVtcmBytes);
            return size_t{R::kBytes};
        } else {
            static_assert(requires(const A & a) { R::stride(a); }, "missing resource size");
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

    struct Allocation {
        size_t bytes = kBase;
        std::array<size_t, sizeof...(Rs)> offset = Layout::kOffsets;
        Strides strides{};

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

    template <class R>
    size_t stride() const {
        if constexpr (Dynamic<R>::value)
            return strides[index_of<R>(DynamicRegions{})];
        else
            return R::kCount;
    }

    void assign(const A & a, uint8_t * memory, const Allocation & layout) {
        strides = layout.strides;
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

template <class A, class Policy, class Nodes>
class DataflowExecutor;

template <class A, class Policy, class... Ns>
class DataflowExecutor<A, Policy, List<Ns...>> {
    using Network = Wiring<List<Ns...>>;
    using Nodes = typename Network::Nodes;
    using Buffers = typename Network::Buffers;
    using Weights = typename Network::Weights;
    using Locals = typename Network::Locals;
    using Staging = typename Filter<FixedStaging, Locals>::Type;
    static_assert(size(typename Filter<SizedStaging, Locals>::Type{}) == 0, "local staging must be fixed");
    using Memory = FlowMemory<A, ConcatLists<Weights, Buffers, Staging>, Locals>;
    template <int i>
    using NodeAt = typename At<i, Nodes>::Type;
    template <class B>
    using Stream = typename Network::template Stream<B>;

  public:
    using First = typename At<0, typename NodeAt<0>::Primitives>::Type;
    using ArgumentsType = A;
    using PlanProvider = Policy;
    using HeldList = List<>;
    using HeldInList = List<>;
    using HeldOutList = List<>;
    using StreamedRegions = List<>;
    static constexpr int kOptionalStages = 0;
    static constexpr int kNodes = sizeof...(Ns);
    static constexpr int kWeights = size(Weights{});
    static constexpr int kBuffers = size(Buffers{});
    static constexpr int kDriverNodes = (0 + ... + Ns::kOnDriver);
    static constexpr int kWorkerNodes = kNodes - kDriverNodes;
    static constexpr bool kVtcmBytesFixed = Memory::kStatic;
    static constexpr size_t kFixedVtcmBytes = Memory::kBase;
    template <class T>
    static constexpr int kNodeIndex = Network::template lookup<T>();

  private:
    struct Pass {
        int node;
        int priority;
        int boost_target;
        int boost_lead;
    };

    template <bool kDriver>
    static consteval auto passes() {
        constexpr int kLength = (0 + ... + (Ns::kOnDriver == kDriver ? 1 + size(typename Ns::BoostList{}) : 0));
        std::array<Pass, kLength> order{};
        int count = 0;
        auto insert = [&](Pass pass) {
            int i = count++;
            while (i && order[i - 1].priority < pass.priority) {
                order[i] = order[i - 1];
                --i;
            }
            order[i] = pass;
        };
        (
            [&] {
                if constexpr (Ns::kOnDriver == kDriver) {
                    constexpr int i = Network::template kIndex<Ns>;
                    insert({i, Ns::kPriority, -1, 0});
                    [&]<class... Bs>(List<Bs...>) {
                        static_assert((NodeAt<kNodeIndex<typename Bs::Target>>::kOnDriver && ...),
                                      "boost requires a driver");
                        (insert({i, Bs::kPriority, kNodeIndex<typename Bs::Target>, Bs::kLead}), ...);
                    }(typename Ns::BoostList{});
                }
            }(),
            ...);
        return order;
    }
    static constexpr auto kDriverPasses = passes<true>();
    static constexpr auto kWorkerPasses = passes<false>();
    static consteval bool distinct(const auto & order) {
        for (size_t i = 1; i < order.size(); ++i) {
            if (order[i - 1].priority == order[i].priority) return false;
        }
        return true;
    }
    static_assert(distinct(kDriverPasses) && distinct(kWorkerPasses), "duplicate priority");

    struct alignas(128) Counter {
        std::atomic<int> value{};
    };
    static constexpr size_t kCounterBytes = kNodes * sizeof(Counter);
    static_assert(Memory::kHeap.back() <= SIZE_MAX - kCounterBytes);
    struct Run {
        runtime::Session * session;
        runtime::DmaRing * driver_ring;
        const A & a;
        Memory memory{};
        Counter * counters = nullptr;
        std::array<int *, kNodes> done{};
        std::array<int, kNodes> node_units{};
    };

    static constexpr bool valid_count(int n) { return n >= 0 && n <= INT_MAX - 31; }
    static size_t working_bytes(const A & a) {
        if constexpr (requires { Policy::valid_window(a); }) {
            if (!Policy::valid_window(a)) return SIZE_MAX;
        }
        if constexpr (kVtcmBytesFixed) return kFixedVtcmBytes;
        return typename Memory::Allocation(a).bytes;
    }
    static bool valid_shape(const A & a) {
        if constexpr (requires { Policy::valid(a); }) return Policy::valid(a);
        return true;
    }

  public:
    static size_t vtcm_bytes(const A & a, size_t budget = kVtcmBytes) {
        if (!valid_shape(a)) return 0;
        const auto bytes = partition<Policy>(a, budget, working_bytes).peak;
        if (bytes == SIZE_MAX) return 0;
        return bytes > kVtcmBytes ? kVtcmBytes + 1 : bytes;
    }

    static int units(const A & a) {
        if (!valid_shape(a)) return -1;
        if constexpr (requires { a.units(); }) return a.units();
        return 1;
    }
    static runtime::Status run(runtime::Session & session, const A & a) { return run(session, a, units(a)); }
    static runtime::Status run(runtime::Session & session, const A & a, int count) {
        if (!valid_count(count) || !valid_shape(a)) return std::unexpected(runtime::Error::kBadParameter);
        if constexpr (requires { a.units(); }) {
            if (count != a.units()) return std::unexpected(runtime::Error::kBadParameter);
        }
        if (!count) return {};
        if constexpr (requires { Policy::kWindowQuantum; }) {
            const auto split = partition<Policy>(a, session.vtcm_bytes(), working_bytes);
            if (split.peak == SIZE_MAX) return std::unexpected(runtime::Error::kBadParameter);
            if (split.peak > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
            if (split.step) {
                const int extent = Policy::extent(a);
                for (int begin = 0; begin < extent;) {
                    const A window = Policy::window(a, begin, split.step);
                    int n = count;
                    if constexpr (requires { window.units(); }) n = window.units();
                    if (!valid_count(n)) return std::unexpected(runtime::Error::kBadParameter);
                    const auto status = run_window(session, window, n);
                    if (!status) return status;
                    if (extent - begin <= split.step) break;
                    begin += split.step;
                }
                return {};
            }
        }
        return run_window(session, a, count);
    }

  private:
    template <class P>
    static int count_for(const A & a, int count) {
        if constexpr (requires { P::units(a); }) return P::units(a);
        return count;
    }
    template <class P, class... Ps>
    static int count_for(const A & a, int count, List<P, Ps...>) {
        const int n = count_for<P>(a, count);
        return ((count_for<Ps>(a, count) == n) && ...) ? n : -1;
    }
    template <class E>
    static bool valid_read(const Run & run) {
        using B = typename E::Buffer;
        using M = typename E::Access;
        if constexpr (Stream<B>::kInternal) return true;
        if (!active<typename E::Condition>(run.a)) return true;
        const int n = run.node_units[Stream<B>::template kProducer<E>];
        const int m = run.node_units[Network::template kIndex<typename E::Node>];
        if (m && !enabled<B>(run.a)) return false;
        if constexpr (std::is_same_v<M, Exact>)
            return n == m;
        else {
            if constexpr (requires { M::kWidth; } && !requires { B::depth(run.a); }) {
                static_assert(kSlots<B> >= M::kWidth, "insufficient ring depth");
            }
            return M::valid(run.a, n, m, slots<B>(run.a));
        }
    }
    template <class B>
    static bool valid_buffer(const Run & run) {
        using S = Stream<B>;
        if constexpr (S::kShared) {
            if (!enabled<B>(run.a)) return false;
            if constexpr (requires { B::valid(run.a); }) return B::valid(run.a);
            return true;
        } else {
            if (slots<B>(run.a) <= 0) return false;
            if constexpr (S::kUpdate >= 0) {
                if (run.node_units[S::kUpdate] != run.node_units[S::kWriter]) return false;
            }
            if constexpr (S::kInternal)
                return slots<B>(run.a) == 1 && (!run.node_units[S::kWriter] || enabled<B>(run.a));
            return [&]<class... Es>(List<Es...>) {
                if (!(valid_read<Es>(run) && ...)) return false;
                if (!((!Es::kOriginal && active<typename Es::Condition>(run.a)) || ...))
                    return !run.node_units[S::kWriter] || (S::kUpdate < 0 && NodeAt<S::kWriter>::kOnDriver);
                return true;
            }(typename S::Consumers{});
        }
    }

    template <class D>
    static bool required(const A & a) {
        if constexpr (kGuarded<D>) return active<typename D::Condition>(a);
        return true;
    }
    template <class N>
    static bool valid_order(const Run & run) {
        return [&]<class... Ds>(List<Ds...>) {
            return ((!required<Ds>(run.a) || run.node_units[Network::template kIndex<N>] ==
                                                 run.node_units[kNodeIndex<typename TargetOf<Ds>::Type>]) &&
                    ...);
        }(typename N::Order{});
    }
    template <class W>
    static size_t weight_size(const A & a) {
        if constexpr (requires { W::bytes(a); }) return W::bytes(a);
        return W::kBytes;
    }
    template <class W>
    static bool valid_weight(const A & a) {
        if constexpr (requires { feed_of(static_cast<const W *>(nullptr)); }) {
            static_assert(!kProgressive<W> && kFedAsDeclared<W>, "unsupported weight feed");
        }
        if constexpr (!requires(runtime::DmaRing & r, uint8_t * p) { W::push(r, p, a); }) {
            static_assert(W::kBytes <= runtime::DmaDescriptor::kMaximumStride);
        }
        if (!enabled<W>(a)) return true;
        const size_t n = weight_size<W>(a);
        if (!n || n > W::kBytes) return false;
        if constexpr (requires { W::source(a); }) return W::source(a) != nullptr;
        return true;
    }
    template <class P>
    static bool valid_primitive(const A & a) {
        if constexpr (requires { P::valid(a); }) return P::valid(a);
        return true;
    }
    static runtime::Status run_window(runtime::Session & session, const A & a, int count) {
        if constexpr (requires { Policy::valid_window(a); }) {
            if (!Policy::valid_window(a)) return std::unexpected(runtime::Error::kBadParameter);
        }
        if (![]<class... Ps>(const A & a, List<Ps...>) { return (valid_primitive<Ps>(a) && ...); }(
                 a, ConcatLists<typename Ns::Primitives...>{}))
            return std::unexpected(runtime::Error::kBadParameter);
        Run run{&session, nullptr, a};
        run.node_units = {count_for(a, count, typename Ns::Primitives{})...};
        bool any = false;
        for (int n : run.node_units) {
            if (!valid_count(n)) return std::unexpected(runtime::Error::kBadParameter);
            any |= n != 0;
        }
        if (!any) return {};
        const bool valid = [&]<class... Bs, class... Ws>(List<Bs...>, List<Ws...>) {
            return (valid_buffer<Bs>(run) && ...) && (valid_weight<Ws>(a) && ...) && (valid_order<Ns>(run) && ...);
        }(Buffers{}, Weights{});
        if (!valid) return std::unexpected(runtime::Error::kBadParameter);
        const typename Memory::Allocation allocation(a);
        if (allocation.bytes == SIZE_MAX) return std::unexpected(runtime::Error::kBadParameter);
        if (allocation.bytes > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
        auto * resources = session_resources(session);
        if (!resources) return std::unexpected(runtime::Error::kNoMemory);
        const runtime::ExclusiveUse use(resources->in_use);
        if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
        run.driver_ring = resources->driver_ring.get();
        auto * storage = resources->scratch.reserve(kCounterBytes + Memory::kHeap.back(), 128);
        if (!storage) return std::unexpected(runtime::Error::kNoMemory);
        run.counters = new (storage) Counter[kNodes]{};
        run.memory.heap = storage + kCounterBytes;

        if constexpr (kWorkerNodes) {
            constexpr bool worker[] = {Ns::kOnWorkers...};
            size_t offsets[kNodes]{};
            size_t total = 0;
            for (int i = 0; i < kNodes; ++i) {
                if (!worker[i] || !Network::kDependencies.observed[i]) continue;
                offsets[i] = total;
                const size_t entries = finished_stride(run.node_units[i]);
                if (entries > SIZE_MAX / sizeof(int) - total) return std::unexpected(runtime::Error::kNoMemory);
                total += entries;
            }
            if (total) {
                auto * done = resources->finished.reserve(total);
                if (!done) return std::unexpected(runtime::Error::kNoMemory);
                memset(done, 0, total * sizeof(int));
                for (int i = 0; i < kNodes; ++i) run.done[i] = done + offsets[i];
            }
        }
        if constexpr (!Network::kDependencies.uniform()) {
            if (!can_finish(run)) return std::unexpected(runtime::Error::kBadParameter);
        }
        run.memory.assign(a, session.vtcm(), allocation);
        if constexpr (!kDriverNodes)
            return runtime::run_parallel(session, runtime::kHvxThreads, worker_main, &run);
        else
            return runtime::run_parallel_with_driver(session, kWorkerNodes ? runtime::kHvxThreads : 1, worker_main,
                                                     driver_main, &run);
    }

    template <class P>
    [[gnu::always_inline]] static decltype(auto) bind(const Run & run, int thread, int unit) {
        if constexpr (std::is_same_v<P, A>)
            return (run.a);
        else if constexpr (std::is_same_v<P, Unit>)
            return Unit{unit};
        else if constexpr (kGuarded<P>) {
            if (!active<typename P::Condition>(run.a)) return P{};
            return P{bind<typename P::Parameter>(run, thread, unit), true};
        } else {
            using R = typename P::Resource;
            auto * p = run.memory.template address<R>();
            if constexpr (kIs<P, Resident>) {
                if (!enabled<R>(run.a)) return P{};
                return P{p, static_cast<uint32_t>(weight_size<R>(run.a)), nullptr};
            } else {
                using T = typename R::Element;
                if constexpr (kIs<P, Local>) {
                    return P{reinterpret_cast<T *>(p + thread * Memory::template kThreadBytes<R>)};
                } else if constexpr (kIs<P, Shared>)
                    return P{reinterpret_cast<T *>(p)};
                else {
                    static_assert(kInput<P> || kIs<P, Update> || kIs<P, Out>);
                    if (!enabled<R>(run.a)) return P{};
                    auto * base = reinterpret_cast<T *>(p);
                    const size_t stride = run.memory.template stride<R>();
                    const unsigned depth = slots<R>(run.a);
                    if constexpr (kInput<P> && requires { typename P::Pattern; }) {
                        const auto range = P::Pattern::input(run.a, unit, run.node_units[Stream<R>::kSource]);
                        return P{base, stride, depth, range.first, range.end};
                    } else
                        return P{base + (static_cast<unsigned>(unit) % depth) * stride};
                }
            }
        }
    }

    template <class F, class... Ps>
    [[gnu::always_inline]] static void call(const Run & run, int thread, int unit, List<Ps...>) {
        if constexpr (kTakesParts<F, 1>) {
            [[clang::always_inline]] F::template run<1>(bind<Ps>(run, thread, unit)...);
        } else {
            [[clang::always_inline]] F::run(bind<Ps>(run, thread, unit)...);
        }
    }
    template <class N>
    [[gnu::always_inline]] static void execute(const Run & run, int thread, int unit) {
        [&]<class... Fs>(List<Fs...>) {
            (call<Fs>(run, thread, unit, Parameters<Fs, 1>{}), ...);
        }(typename N::Primitives{});
    }

    static constexpr auto kDriverOrdinalOf = [] {
        std::array<int, kNodes> indices{};
        int index = 0;
        int driver = 0;
        ((indices[index++] = Ns::kOnDriver ? driver++ : -1), ...);
        return indices;
    }();
    template <int kTarget, bool kDriver>
    [[gnu::always_inline]] static int driver_done_count(const Run & run, const int * next) {
        static_assert(NodeAt<kTarget>::kOnDriver);
        if constexpr (kDriver)
            return next[kDriverOrdinalOf[kTarget]];
        else
            return run.counters[kTarget].value.load(std::memory_order_acquire);
    }
    struct Progress {
        int count[kNodes]{};
    };

    template <int kTarget, bool kDriver>
    [[gnu::always_inline]] static bool done(const Run & run, const auto * next, int i) {
        if constexpr (std::is_same_v<decltype(next), const Progress *>)
            return next->count[kTarget] > i;
        else if constexpr (NodeAt<kTarget>::kOnDriver)
            return driver_done_count<kTarget, kDriver>(run, next) > i;
        else
            return std::atomic_ref<int>(run.done[kTarget][i]).load(std::memory_order_acquire) != 0;
    }
    template <int kTarget, bool kDriver>
    [[gnu::always_inline]] static bool complete(const Run & run, const auto * next, Interval range) {
        if constexpr (std::is_same_v<decltype(next), const Progress *>)
            return next->count[kTarget] >= range.end;
        else if constexpr (NodeAt<kTarget>::kOnDriver)
            return driver_done_count<kTarget, kDriver>(run, next) >= range.end;
        for (int i = range.first; i < range.end; ++i) {
            if (!done<kTarget, kDriver>(run, next, i)) return false;
        }
        return true;
    }

    template <class E, bool kDriver>
    [[gnu::always_inline]] static bool readable(const Run & run, const auto * next, int unit) {
        using S = Stream<typename E::Buffer>;
        using M = typename E::Access;
        if constexpr (S::kInternal) return true;
        if (!active<typename E::Condition>(run.a)) return true;
        constexpr int src = S::template kProducer<E>;
        if constexpr (std::is_same_v<M, Exact>)
            return done<src, kDriver>(run, next, unit);
        else if constexpr (NodeAt<src>::kOnWorkers && requires { requires M::kWidth <= 8; }) {
            const int begin = unit * M::kStep + M::kOffset;
            const unsigned count = run.node_units[src];
            return [&]<int... Js>(std::integer_sequence<int, Js...>) {
                return ((static_cast<unsigned>(begin + Js) >= count || done<src, kDriver>(run, next, begin + Js)) &&
                        ...);
            }(std::make_integer_sequence<int, M::kWidth>{});
        } else
            return complete<src, kDriver>(run, next, M::input(run.a, unit, run.node_units[src]));
    }

    template <class E, bool kDriver, int kBoost, int kLead>
    [[gnu::always_inline]] static bool released(const Run & run, const auto * next, int unit) {
        using B = typename E::Buffer;
        using M = typename E::Access;
        if constexpr (Network::template kRedundantRelease<E>) return true;
        constexpr int reader = Network::template kIndex<typename E::Node>;
        if (!active<typename E::Condition>(run.a)) return true;
        const int previous = unit - slots<B>(run.a);
        if (previous < 0) return true;
        if constexpr (std::is_same_v<M, Exact>) {
            if constexpr (reader == kBoost && kLead <= kSlots<B> && !requires { B::depth(run.a); }) return true;
            return done<reader, kDriver>(run, next, previous);
        } else if constexpr (NodeAt<reader>::kOnDriver && requires { M::kStep; }) {
            if constexpr (reader == kBoost && M::kStep == 1 && kLead <= kSlots<B> + M::kOffset &&
                          !requires { B::depth(run.a); })
                return true;
            return done<reader, kDriver>(run, next, (previous - M::kOffset) / M::kStep);
        } else {
            const auto range = M::readers(run.a, previous, run.node_units[reader]);
            if constexpr (NodeAt<reader>::kOnWorkers && !requires { M::kWidth; }) {
                constexpr int prefix = Network::template prefix<E>();
                if constexpr (prefix >= 0) {
                    if (complete<prefix, kDriver>(run, next, range)) return true;
                }
            }
            return complete<reader, kDriver>(run, next, range);
        }
    }

    template <class P, bool kDriver, int kBoost, int kLead>
    [[gnu::always_inline]] static bool writable(const Run & run, const auto * next, int unit) {
        if constexpr (kIs<P, Update>) {
            using S = Stream<typename P::Resource>;
            return done<S::kWriter, kDriver>(run, next, unit) && [&]<class... Es>(List<Es...>) {
                return ((!active<typename Es::Condition>(run.a) ||
                         done<Network::template kIndex<typename Es::Node>, kDriver>(run, next, unit)) &&
                        ...);
            }(typename S::Originals{});
        } else if constexpr (kIs<P, Out>) {
            using S = Stream<typename P::Resource>;
            if constexpr (S::kInternal)
                return true;
            else
                return [&]<class... Es>(List<Es...>) {
                    return (released<Es, kDriver, kBoost, kLead>(run, next, unit) && ...);
                }(typename S::Consumers{});
        } else
            return true;
    }
    template <class N, bool kDriver, int kBoost, int kLead>
    [[gnu::always_inline]] static bool ready_to_run(const Run & run, const auto * next, int unit) {
        return [&]<class... Ds, class... Es, class... Ps>(List<Ds...>, List<Es...>, List<Ps...>) {
            return ((!required<Ds>(run.a) || done<kNodeIndex<typename TargetOf<Ds>::Type>, kDriver>(run, next, unit)) &&
                    ...) &&
                   (readable<Es, kDriver>(run, next, unit) && ...) &&
                   (writable<Ps, kDriver, kBoost, kLead>(run, next, unit) && ...);
        }(typename N::Order{}, Inputs<N>{}, typename N::Parameters{});
    }

    static bool can_finish(const Run & run) {
        Progress cursor{};
        while (true) {
            bool advanced = false;
            bool pending = false;
            (
                [&] {
                    constexpr int i = Network::template kIndex<Ns>;
                    int & unit = cursor.count[i];
                    if (unit == run.node_units[i]) return;
                    if (ready_to_run<Ns, false, -1, 0>(run, &cursor, unit)) {
                        ++unit;
                        advanced = true;
                    } else
                        pending = true;
                }(),
                ...);
            if (!advanced) return !pending;
        }
    }

    template <class W>
    static uint32_t submit(runtime::DmaRing & ring, uint8_t * p, const A & a) {
        if constexpr (requires { W::push(ring, p, a); })
            return W::push(ring, p, a);
        else {
            static_assert(kFedAsDeclared<W> && !kProgressive<W>);
            const auto bytes = static_cast<uint32_t>(weight_size<W>(a));
            ring.set_bypass(W::kBypass);
            push_transfer(ring, p, Transfer{0, W::source(a), bytes, 1, bytes, bytes});
            return ring.pushed() - 1;
        }
    }

    template <class... Ws>
    static bool push_all_weights(runtime::DmaRing & ring, const Run & run, uint32_t * sequences, bool * ready,
                                 uint32_t & last, List<Ws...>) {
        bool any = false;
        (
            [&] {
                constexpr int i = index_of<Ws>(Weights{});
                ready[i] = !enabled<Ws>(run.a);
                if (!ready[i]) {
                    last = submit<Ws>(ring, run.memory.template address<Ws>(), run.a);
                    sequences[i] = last;
                    any = true;
                }
            }(),
            ...);
        return any;
    }

    template <class... Ws>
    [[gnu::always_inline]] static bool weights_ready(runtime::DmaRing & ring, const uint32_t * sequences, bool * ready,
                                                     List<Ws...>) {
        int last = -1;
        (
            [&] {
                constexpr int i = index_of<Ws>(Weights{});
                if (!ready[i] && i > last) last = i;
            }(),
            ...);
        if (last < 0) return true;
        if (!ring.try_wait_through(sequences[last])) return false;
        ((ready[index_of<Ws>(Weights{})] = true), ...);
        return true;
    }
    template <size_t kPassIndex>
    [[gnu::always_inline]] static bool try_driver_pass(const Run & run, runtime::DmaRing & ring,
                                                       const uint32_t * sequences, bool * ready, const int * limits,
                                                       int * next) {
        constexpr Pass kPass = kDriverPasses[kPassIndex];
        using Node = NodeAt<kPass.node>;
        constexpr int kOrdinal = kDriverOrdinalOf[kPass.node];
        const int unit = next[kOrdinal];
        if (unit >= limits[kOrdinal]) return false;
        if constexpr (kPass.boost_target >= 0) {
            if (unit - kPass.boost_lead >= driver_done_count<kPass.boost_target, true>(run, next)) return false;
        }
        if (!ready_to_run<Node, true, kPass.boost_target, kPass.boost_lead>(run, next, unit)) {
            return false;
        }
        if (!weights_ready(ring, sequences, ready, typename Node::WeightUses{})) return false;
        execute<Node>(run, runtime::kHvxThreads, unit);
        next[kOrdinal] = unit + 1;
        run.counters[kPass.node].value.store(unit + 1, std::memory_order_release);
        return true;
    }

    template <size_t... kDriverIdx>
    [[gnu::always_inline]] static bool driver_remaining(const int * limits, const int * next,
                                                        std::index_sequence<kDriverIdx...>) {
        return ((next[kDriverIdx] < limits[kDriverIdx]) || ...);
    }

    template <size_t... kPassIdx>
    [[gnu::always_inline]] static bool step_driver(const Run & run, runtime::DmaRing & ring, const uint32_t * sequences,
                                                   bool * ready, const int * limits, int * next,
                                                   std::index_sequence<kPassIdx...>) {
        return (try_driver_pass<kPassIdx>(run, ring, sequences, ready, limits, next) || ...);
    }

    [[gnu::noinline]] static void driver_main(void * pointer) {
        const Run & run = *static_cast<const Run *>(pointer);
        runtime::DmaRing & ring = *run.driver_ring;
        run.session->lock_hmx();
        ring.set_bypass(runtime::DmaBypass::kBoth);

        uint32_t sequences[kWeights > 0 ? kWeights : 1]{};
        bool ready[kWeights > 0 ? kWeights : 1]{};
        uint32_t last_sequence = 0;
        const bool any_pushed = push_all_weights(ring, run, sequences, ready, last_sequence, Weights{});

        if constexpr (requires { Policy::driver_init(run.a); }) {
            Policy::driver_init(run.a);
        }

        int limits[kDriverNodes > 0 ? kDriverNodes : 1]{};
        for (int node = 0; node < kNodes; node++) {
            if (kDriverOrdinalOf[node] >= 0) limits[kDriverOrdinalOf[node]] = run.node_units[node];
        }
        int next[kDriverNodes > 0 ? kDriverNodes : 1]{};
        constexpr auto kDriverOrdinals = std::make_index_sequence<kDriverNodes>{};
        constexpr auto kDriverPassIndices = std::make_index_sequence<kDriverPasses.size()>{};
        while (driver_remaining(limits, next, kDriverOrdinals)) {
            if (step_driver(run, ring, sequences, ready, limits, next, kDriverPassIndices)) continue;
            asm volatile("pause(#32)" ::: "memory");
        }

        if (any_pushed) ring.wait_through(last_sequence);
        run.session->unlock_hmx();
    }

    template <int kNode>
    [[gnu::noinline]] static void run_worker_node(const Run & run, int thread, int unit) {
        execute<NodeAt<kNode>>(run, thread, unit);
    }

    template <size_t kPassIndex>
    [[gnu::always_inline]] static bool try_worker_pass(const Run & run, int thread, bool & waiting) {
        constexpr Pass kPass = kWorkerPasses[kPassIndex];
        using Node = NodeAt<kPass.node>;
        const int limit = run.node_units[kPass.node];
        int unit = run.counters[kPass.node].value.load(std::memory_order_relaxed);
        if (unit >= limit) return false;
        if constexpr (kPass.boost_target >= 0) {
            if (unit - kPass.boost_lead >= driver_done_count<kPass.boost_target, false>(run, nullptr)) return false;
        }
        waiting = true;
        if (!ready_to_run<Node, false, kPass.boost_target, kPass.boost_lead>(run, static_cast<const int *>(nullptr),
                                                                             unit)) {
            return false;
        }
        if (!run.counters[kPass.node].value.compare_exchange_strong(unit, unit + 1)) return false;
        run_worker_node<kPass.node>(run, thread, unit);
        if constexpr (Network::kDependencies.observed[kPass.node])
            std::atomic_ref<int>(run.done[kPass.node][unit]).store(1, std::memory_order_release);
        return true;
    }

    template <size_t... kPassIdx>
    [[gnu::always_inline]] static bool step_worker(const Run & run, int thread, bool & waiting,
                                                   std::index_sequence<kPassIdx...>) {
        return (try_worker_pass<kPassIdx>(run, thread, waiting) || ...);
    }

    [[gnu::noinline]] static void worker_main(void * pointer, int thread) {
        const Run & run = *static_cast<const Run *>(pointer);
        constexpr auto kPassIndices = std::make_index_sequence<kWorkerPasses.size()>{};
        while (true) {
            bool waiting = false;
            if (step_worker(run, thread, waiting, kPassIndices)) continue;
            if (!waiting) return;
            asm volatile("pause(#32)" ::: "memory");
        }
    }
};

}

template <class Arguments, class Nodes, class Policy = Arguments>
class Dataflow : public detail::DataflowExecutor<Arguments, Policy, typename detail::ExpandNode<Nodes>::Type> {};

template <class A, class... Ns>
using DataflowOf = Dataflow<A, Chain<Ns...>>;

}
