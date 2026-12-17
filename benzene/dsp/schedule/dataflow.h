#pragma once

#include <array>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/dataflow/buffers.h"
#include "dsp/schedule/dataflow/memory.h"
#include "dsp/schedule/dataflow/nodes.h"
#include "dsp/schedule/dataflow/parameters.h"
#include "dsp/schedule/dataflow/patterns.h"
#include "dsp/schedule/dataflow/window.h"
#include "dsp/schedule/dataflow/wiring.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/options.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/resources.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"
#include "dsp/vector/vector.h"

namespace benzene::schedule {

namespace detail {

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
    using HeldList = List<>;
    using HeldInList = List<>;
    using HeldOutList = List<>;
    using StreamedRegions = List<>;
    static constexpr int kNodes = sizeof...(Ns);
    static constexpr int kWeights = size(Weights{});
    static constexpr int kBuffers = size(Buffers{});
    static constexpr int kDriverNodes = (0 + ... + Ns::kOnDriver);
    static constexpr int kWorkerNodes = kNodes - kDriverNodes;
    static constexpr int kDriverWorkers = [] {
        if constexpr (requires { Policy::kDriverWorkers; })
            return Policy::kDriverWorkers;
        else
            return runtime::kHvxThreads;
    }();
    static_assert(kDriverWorkers >= 1 && kDriverWorkers <= runtime::kHvxThreads);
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
        std::atomic<int> value{0};
    };
    static_assert(std::is_trivially_destructible_v<Counter>);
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

    [[gnu::always_inline]] static void zero_done(int * done, size_t total) {
        static_assert(sizeof(int) == 4);
        auto * vectors = vector::vectors(done);
        const auto zero = vector::Vector<int>::zero();
        const size_t count = total / (vector::kVectorBytes / sizeof(int));
        for (size_t i = 0; i < count; ++i) vectors[i] = zero;
    }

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
    [[gnu::always_inline]] static runtime::Status run(runtime::Session & session, const A & a) {
        return run(session, a, units(a));
    }
    template <Frame F>
    static runtime::Status run(F & frame, const A & a) {
        return run(frame.session(), a);
    }
    static runtime::Status run(runtime::Session & session, const A & a, int count) {
        if (!valid_count(count) || !valid_shape(a)) return std::unexpected(runtime::Error::kBadParameter);
        if constexpr (requires { a.units(); }) {
            if (count != a.units()) return std::unexpected(runtime::Error::kBadParameter);
        }
        if (!count) return {};
        if constexpr (requires { Policy::kWindowQuantum; }) {
            if constexpr (requires { Policy::valid_window(a); }) {
                if (!Policy::valid_window(a)) return std::unexpected(runtime::Error::kBadParameter);
            }
            const typename Memory::Allocation single_allocation(a);
            if (single_allocation.bytes == SIZE_MAX) return std::unexpected(runtime::Error::kBadParameter);
            if (single_allocation.bytes <= session.vtcm_bytes()) {
                return run_window(session, a, count, single_allocation);
            }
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
    template <class M>
    struct StaticAccess : std::false_type {};
    template <>
    struct StaticAccess<Exact> : std::true_type {};
    template <int kF, int kL, int kR>
    struct StaticAccess<Downsample<kF, kL, kR>> : std::true_type {};
    template <int kF>
    struct StaticAccess<Upsample<kF>> : std::true_type {};

    template <class N>
    static constexpr bool kNodeStaticAccess =
        []<class... Es>(List<Es...>) { return (StaticAccess<typename Es::Access>::value && ...); }(Inputs<N>{});
    static constexpr bool kStaticPatterns = (kNodeStaticAccess<Ns> && ...);

    template <class N>
    static constexpr int kNodeGuards = []<class... Ds, class... Es>(List<Ds...>, List<Es...>) {
        return (0 + ... + kGuarded<Ds>)+(0 + ... + kGuarded<Es>);
    }(typename N::Order{}, Inputs<N>{});
    static constexpr int kTotalGuards = (0 + ... + kNodeGuards<Ns>);

    static constexpr bool kPolicyCanFinishKey = requires(const A & a) { Policy::can_finish_key(a); };
    static constexpr bool kCacheableCanFinish = (kStaticPatterns || kPolicyCanFinishKey) && kTotalGuards <= 64;

    struct CanFinishKey {
        std::array<int, kNodes> units{};
        std::array<int, kBuffers> depths{};
        std::array<int, 4> policy{};
        uint64_t guards = 0;
        bool operator==(const CanFinishKey &) const = default;
    };

    struct CanFinishCache {
        bool valid = false;
        CanFinishKey key{};
    };

    static CanFinishKey make_can_finish_key(const Run & run) {
        CanFinishKey key{run.node_units, {}, {}, 0};
        if constexpr (kPolicyCanFinishKey) key.policy = Policy::can_finish_key(run.a);
        [&]<class... Bs>(List<Bs...>) {
            int idx = 0;
            ((key.depths[idx++] = slots<Bs>(run.a)), ...);
        }(Buffers{});
        int bit = 0;
        (
            [&] {
                [&]<class... Ds, class... Es>(List<Ds...>, List<Es...>) {
                    ((kGuarded<Ds> ? (key.guards |= uint64_t{required<Ds>(run.a)} << bit++) : 0), ...);
                    ((kGuarded<Es> ? (key.guards |= uint64_t{active<typename Es::Condition>(run.a)} << bit++) : 0),
                     ...);
                }(typename Ns::Order{}, Inputs<Ns>{});
            }(),
            ...);
        return key;
    }

    static bool verify_can_finish(runtime::Session & session, const Run & run) {
        if constexpr (kCacheableCanFinish) {
            const CanFinishKey key = make_can_finish_key(run);
            auto * cache = session.state<CanFinishCache>();
            if (cache != nullptr && cache->valid && cache->key == key) return true;
            if (!can_finish(run)) return false;
            if (cache != nullptr) {
                cache->key = key;
                cache->valid = true;
            }
            return true;
        }
        return can_finish(run);
    }

    static runtime::Status run_window(runtime::Session & session, const A & a, int count) {
        if constexpr (requires { Policy::valid_window(a); }) {
            if (!Policy::valid_window(a)) return std::unexpected(runtime::Error::kBadParameter);
        }
        const typename Memory::Allocation allocation(a);
        if (allocation.bytes == SIZE_MAX) return std::unexpected(runtime::Error::kBadParameter);
        if (allocation.bytes > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
        return run_window(session, a, count, allocation);
    }

    static runtime::Status run_window(runtime::Session & session, const A & a, int count,
                                      const typename Memory::Allocation & allocation) {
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
        auto * resources = session_resources(session);
        if (!resources) return std::unexpected(runtime::Error::kNoMemory);
        const runtime::ExclusiveUse use(resources->in_use);
        if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
        run.driver_ring = resources->driver_ring.get();
        auto * storage = resources->scratch.reserve(kCounterBytes + Memory::kHeap.back(), 128);
        if (!storage) return std::unexpected(runtime::Error::kNoMemory);
        run.counters = reinterpret_cast<Counter *>(storage);
        for (int i = 0; i < kNodes; ++i) std::construct_at(&run.counters[i]);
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
                zero_done(done, total);
                for (int i = 0; i < kNodes; ++i) run.done[i] = done + offsets[i];
            }
        }
        if constexpr (!Network::kDependencies.uniform()) {
            if (!verify_can_finish(session, run)) return std::unexpected(runtime::Error::kBadParameter);
        }
        run.memory.assign(a, session.vtcm(), allocation);
        if constexpr (!kDriverNodes) {
            return runtime::run_parallel(session, runtime::kHvxThreads, worker_main, &run);
        } else {
            int workers = kDriverWorkers;
            if constexpr (requires { Policy::driver_workers(a); }) workers = Policy::driver_workers(a);
            return runtime::run_parallel_with_driver(session, kWorkerNodes ? workers : 1, worker_main, driver_main,
                                                     &run);
        }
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
            using R = typename P::Storage;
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
                    if constexpr (kInput<P> && requires { typename P::Pattern; }) {
                        return P{base, stride};
                    } else
                        return P{base + run.memory.template slot<R>(unit) * stride};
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
    template <class... Fs>
    [[gnu::always_inline]] static void execute_list(const Run & run, int thread, int unit, List<Fs...>) {
        (call<Fs>(run, thread, unit, Parameters<Fs, 1>{}), ...);
    }
    template <class N>
    [[gnu::always_inline]] static void execute(const Run & run, int thread, int unit) {
        execute_list(run, thread, unit, typename N::Primitives{});
    }

    static constexpr auto kDriverOrdinalOf = [] {
        std::array<int, kNodes> indices{};
        int index = 0;
        int driver = 0;
        ((indices[index++] = Ns::kOnDriver ? driver++ : -1), ...);
        return indices;
    }();

    template <class T>
    struct OrderCondition {
        using Type = List<>;
    };
    template <class C, class P>
    struct OrderCondition<When<C, P>> {
        using Type = List<C>;
    };
    template <class E>
    struct EdgeCondition {
        using Type = std::conditional_t<std::is_void_v<typename E::Condition>, List<>, List<typename E::Condition>>;
    };
    template <class... Ds, class... Es>
    static auto node_conditions(List<Ds...>, List<Es...>)
        -> ConcatLists<typename OrderCondition<Ds>::Type..., typename EdgeCondition<Es>::Type...>;
    using DriverConditions = UniqueList<ConcatLists<decltype(node_conditions(typename Ns::Order{}, Inputs<Ns>{}))...>>;
    static constexpr bool kCacheConditions = size(DriverConditions{}) <= 64;
    using ConditionMask = std::conditional_t<size(DriverConditions{}) <= 32, uint32_t, uint64_t>;

    template <class B>
        struct DynamicDepthBuffer : std::bool_constant < requires(const A & a) {
        B::depth(a);
    }>{};
    using DynamicDepthBuffers = typename Filter<DynamicDepthBuffer, Buffers>::Type;
    static constexpr int kDynamicDepthBuffers = size(DynamicDepthBuffers{});

    struct DriverState {
        Counter * counters = nullptr;
        int next[kDriverNodes > 0 ? kDriverNodes : 1]{};
        int limits[kDriverNodes > 0 ? kDriverNodes : 1]{};
        int buffer_depths[kDynamicDepthBuffers > 0 ? kDynamicDepthBuffers : 1]{};
        ConditionMask conditions = 0;
    };

    struct Progress {
        int count[kNodes]{};
    };

    template <class C, class State>
    [[gnu::always_inline]] static bool is_active(const Run & run, State state) {
        if constexpr (std::is_void_v<C>)
            return true;
        else if constexpr (std::is_same_v<State, const DriverState *> && kCacheConditions)
            return (state->conditions & (ConditionMask{1} << index_of<C>(DriverConditions{}))) != 0;
        else
            return active<C>(run.a);
    }
    template <class D, class State>
    [[gnu::always_inline]] static bool is_required(const Run & run, State state) {
        if constexpr (kGuarded<D>) return is_active<typename D::Condition>(run, state);
        return true;
    }
    template <class B, class State>
    [[gnu::always_inline]] static int buffer_slots(const Run & run, State state) {
        if constexpr (requires { B::depth(run.a); }) {
            if constexpr (std::is_same_v<State, const DriverState *>)
                return state->buffer_depths[index_of<B>(DynamicDepthBuffers{})];
            else
                return slots<B>(run.a);
        } else {
            return kSlots<B>;
        }
    }

    template <int kTarget, bool kDriver, class State>
    [[gnu::always_inline]] static int driver_done_count(const Run & run, State state) {
        static_assert(NodeAt<kTarget>::kOnDriver);
        if constexpr (kDriver)
            return state->next[kDriverOrdinalOf[kTarget]];
        else
            return run.counters[kTarget].value.load(std::memory_order_acquire);
    }

    template <int kTarget, bool kDriver, class State>
    [[gnu::always_inline]] static bool done(const Run & run, State state, int i) {
        if constexpr (std::is_same_v<State, const Progress *>)
            return state->count[kTarget] > i;
        else if constexpr (NodeAt<kTarget>::kOnDriver)
            return driver_done_count<kTarget, kDriver>(run, state) > i;
        else
            return std::atomic_ref<int>(run.done[kTarget][i]).load(std::memory_order_acquire) != 0;
    }
    template <int kTarget, bool kDriver, class State>
    [[gnu::always_inline]] static bool complete(const Run & run, State state, Interval range) {
        if constexpr (std::is_same_v<State, const Progress *>)
            return state->count[kTarget] >= range.end;
        else if constexpr (NodeAt<kTarget>::kOnDriver)
            return driver_done_count<kTarget, kDriver>(run, state) >= range.end;
        else {
            int * const flags = run.done[kTarget];
            for (int i = range.first; i < range.end; ++i) {
                if (std::atomic_ref<int>(flags[i]).load(std::memory_order_acquire) == 0) return false;
            }
            return true;
        }
    }

    template <class E, bool kDriver, class State>
    [[gnu::always_inline]] static bool readable(const Run & run, State state, int unit) {
        using S = Stream<typename E::Buffer>;
        using M = typename E::Access;
        if constexpr (S::kInternal) return true;
        if (!is_active<typename E::Condition>(run, state)) return true;
        constexpr int src = S::template kProducer<E>;
        if constexpr (std::is_same_v<M, Exact>)
            return done<src, kDriver>(run, state, unit);
        else if constexpr (NodeAt<src>::kOnWorkers && requires { requires M::kWidth <= 8; }) {
            const int begin = unit * M::kStep + M::kOffset;
            const unsigned count = run.node_units[src];
            if constexpr (std::is_same_v<State, const Progress *>) {
                return [&]<int... Js>(std::integer_sequence<int, Js...>) {
                    return (
                        (static_cast<unsigned>(begin + Js) >= count || done<src, kDriver>(run, state, begin + Js)) &&
                        ...);
                }(std::make_integer_sequence<int, M::kWidth>{});
            } else {
                int * const flags = run.done[src];
                return [&]<int... Js>(std::integer_sequence<int, Js...>) {
                    return ((static_cast<unsigned>(begin + Js) >= count ||
                             std::atomic_ref<int>(flags[begin + Js]).load(std::memory_order_acquire) != 0) &&
                            ...);
                }(std::make_integer_sequence<int, M::kWidth>{});
            }
        } else
            return complete<src, kDriver>(run, state, M::input(run.a, unit, run.node_units[src]));
    }

    template <class E, bool kDriver, int kBoost, int kLead, class State>
    [[gnu::always_inline]] static bool released(const Run & run, State state, int unit) {
        using B = typename E::Buffer;
        using M = typename E::Access;
        if constexpr (Network::template kRedundantRelease<E>) return true;
        constexpr int reader = Network::template kIndex<typename E::Node>;
        if (!is_active<typename E::Condition>(run, state)) return true;
        const int previous = unit - buffer_slots<B>(run, state);
        if (previous < 0) return true;
        if constexpr (std::is_same_v<M, Exact>) {
            if constexpr (reader == kBoost && kLead <= kSlots<B> && !requires { B::depth(run.a); }) return true;
            return done<reader, kDriver>(run, state, previous);
        } else if constexpr (NodeAt<reader>::kOnDriver && requires { M::kStep; }) {
            if constexpr (reader == kBoost && M::kStep == 1 && kLead <= kSlots<B> + M::kOffset &&
                          !requires { B::depth(run.a); })
                return true;
            return done<reader, kDriver>(run, state, (previous - M::kOffset) / M::kStep);
        } else {
            const auto range = M::readers(run.a, previous, run.node_units[reader]);
            if constexpr (NodeAt<reader>::kOnWorkers && !requires { M::kWidth; }) {
                constexpr int prefix = Network::template prefix<E>();
                if constexpr (prefix >= 0) {
                    if (complete<prefix, kDriver>(run, state, range)) return true;
                }
            }
            return complete<reader, kDriver>(run, state, range);
        }
    }

    template <class P, bool kDriver, int kBoost, int kLead, class State>
    [[gnu::always_inline]] static bool writable(const Run & run, State state, int unit) {
        if constexpr (kIs<P, Update>) {
            using S = Stream<typename P::Storage>;
            return done<S::kWriter, kDriver>(run, state, unit) && [&]<class... Es>(List<Es...>) {
                return ((!is_active<typename Es::Condition>(run, state) ||
                         done<Network::template kIndex<typename Es::Node>, kDriver>(run, state, unit)) &&
                        ...);
            }(typename S::Originals{});
        } else if constexpr (kIs<P, Out>) {
            using S = Stream<typename P::Storage>;
            if constexpr (S::kInternal)
                return true;
            else
                return [&]<class... Es>(List<Es...>) {
                    return (released<Es, kDriver, kBoost, kLead>(run, state, unit) && ...);
                }(typename S::Consumers{});
        } else
            return true;
    }
    template <class N, bool kDriver, int kBoost, int kLead, class State>
    [[gnu::always_inline]] static bool ready_to_run(const Run & run, State state, int unit) {
        return [&]<class... Ds, class... Es, class... Ps>(List<Ds...>, List<Es...>, List<Ps...>) {
            return ((!is_required<Ds>(run, state) ||
                     done<kNodeIndex<typename TargetOf<Ds>::Type>, kDriver>(run, state, unit)) &&
                    ...) &&
                   (readable<Es, kDriver>(run, state, unit) && ...) &&
                   (writable<Ps, kDriver, kBoost, kLead>(run, state, unit) && ...);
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
    [[gnu::noinline]] static uint32_t push_all_weights(runtime::DmaRing & ring, const Run & run, uint32_t * sequences,
                                                       uint32_t & last, List<Ws...>) {
        static_assert(kWeights <= 32);
        uint32_t pending = 0;
        (
            [&] {
                constexpr int i = index_of<Ws>(Weights{});
                if (enabled<Ws>(run.a)) {
                    last = submit<Ws>(ring, run.memory.template address<Ws>(), run.a);
                    sequences[i] = last;
                    pending |= uint32_t{1} << i;
                }
            }(),
            ...);
        return pending;
    }

    [[gnu::noinline]] static uint32_t wait_weights_slow(runtime::DmaRing & ring, const uint32_t * sequences,
                                                        uint32_t pending, uint32_t need) {
        const int last = 31 - __builtin_clz(need);
        if (!ring.try_wait_through(sequences[last])) return pending;
        return pending & ~(~uint32_t{0} >> (31 - last));
    }

    template <class... Ws>
    [[gnu::always_inline]] static bool weights_ready(runtime::DmaRing & ring, const uint32_t * sequences,
                                                     uint32_t & pending, List<Ws...>) {
        if constexpr (sizeof...(Ws) == 0) return true;
        constexpr uint32_t kMask = (uint32_t{0} | ... | (uint32_t{1} << index_of<Ws>(Weights{})));
        const uint32_t need = pending & kMask;
        if (need == 0) [[likely]]
            return true;
        const uint32_t updated = wait_weights_slow(ring, sequences, pending, need);
        if (updated == pending) return false;
        pending = updated;
        return true;
    }

    template <int kNode>
    [[gnu::noinline]] static void run_driver_node(const Run & run, int unit) {
        execute<NodeAt<kNode>>(run, runtime::kHvxThreads, unit);
    }

    template <size_t kPassIndex>
    [[gnu::always_inline]] static bool try_driver_pass(const Run & run, runtime::DmaRing & ring,
                                                       const uint32_t * sequences, uint32_t & pending,
                                                       DriverState & state) {
        constexpr Pass kPass = kDriverPasses[kPassIndex];
        using Node = NodeAt<kPass.node>;
        constexpr int kOrdinal = kDriverOrdinalOf[kPass.node];
        const int unit = state.next[kOrdinal];
        if (unit >= state.limits[kOrdinal]) return false;
        if constexpr (kPass.boost_target >= 0) {
            if (unit - kPass.boost_lead >= driver_done_count<kPass.boost_target, true>(run, &state)) return false;
        }
        const DriverState & const_state = state;
        if (!ready_to_run<Node, true, kPass.boost_target, kPass.boost_lead>(run, &const_state, unit)) {
            return false;
        }
        if (!weights_ready(ring, sequences, pending, typename Node::WeightUses{})) return false;
        run_driver_node<kPass.node>(run, unit);
        state.next[kOrdinal] = unit + 1;
        state.counters[kPass.node].value.store(unit + 1, std::memory_order_release);
        return true;
    }

    template <size_t... kDriverIdx>
    [[gnu::always_inline]] static bool driver_remaining(const DriverState & state, std::index_sequence<kDriverIdx...>) {
        return ((state.next[kDriverIdx] < state.limits[kDriverIdx]) || ...);
    }

    template <size_t... kPassIdx>
    [[gnu::always_inline]] static bool step_driver(const Run & run, runtime::DmaRing & ring, const uint32_t * sequences,
                                                   uint32_t & pending, DriverState & state,
                                                   std::index_sequence<kPassIdx...>) {
        return (try_driver_pass<kPassIdx>(run, ring, sequences, pending, state) || ...);
    }

    [[gnu::noinline]] static void driver_main(void * pointer) {
        const Run & run = *static_cast<const Run *>(pointer);
        runtime::DmaRing & ring = *run.driver_ring;
        run.session->lock_hmx();
        ring.set_bypass(runtime::DmaBypass::kBoth);

        uint32_t sequences[kWeights > 0 ? kWeights : 1]{};
        uint32_t last_sequence = 0;
        uint32_t pending = push_all_weights(ring, run, sequences, last_sequence, Weights{});
        const bool any_pushed = pending != 0;

        if constexpr (requires { Policy::driver_init(run.a); }) {
            Policy::driver_init(run.a);
        }

        DriverState state{};
        state.counters = run.counters;
        for (int node = 0; node < kNodes; node++) {
            if (kDriverOrdinalOf[node] >= 0) state.limits[kDriverOrdinalOf[node]] = run.node_units[node];
        }
        if constexpr (kDynamicDepthBuffers > 0) {
            [&]<class... Bs>(List<Bs...>) {
                int idx = 0;
                ((state.buffer_depths[idx++] = slots<Bs>(run.a)), ...);
            }(DynamicDepthBuffers{});
        }
        if constexpr (kCacheConditions && size(DriverConditions{}) > 0) {
            [&]<class... Cs>(List<Cs...>) {
                int bit = 0;
                ((state.conditions |= ConditionMask{active<Cs>(run.a)} << bit++), ...);
            }(DriverConditions{});
        }
        constexpr auto kDriverOrdinals = std::make_index_sequence<kDriverNodes>{};
        constexpr auto kDriverPassIndices = std::make_index_sequence<kDriverPasses.size()>{};
        while (driver_remaining(state, kDriverOrdinals)) {
            if (step_driver(run, ring, sequences, pending, state, kDriverPassIndices)) continue;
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
        if (!run.counters[kPass.node].value.compare_exchange_strong(unit, unit + 1, std::memory_order_relaxed,
                                                                    std::memory_order_relaxed))
            return false;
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
            asm volatile("pause(#64)" ::: "memory");
        }
    }
};

}

template <class Arguments, class Nodes, class Policy = Arguments>
class Dataflow : public detail::DataflowExecutor<Arguments, Policy, typename detail::ExpandNode<Nodes>::Type> {};

template <class A, class... Ns>
using DataflowOf = Dataflow<A, Chain<Ns...>>;

}
