#pragma once

#include <array>
#include <atomic>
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
#include "dsp/schedule/pipeline.h"
#include "dsp/schedule/vtcm_layout.h"
#include "dsp/schedule/window.h"
#include "dsp/vector/vector.h"

namespace benzene::schedule {

template <class ProducerTag>
struct Exact {};

template <class ProducerTag, int kBeforeValue = 1, int kAfterValue = 1>
struct Stencil {
    static constexpr int kBefore = kBeforeValue;
    static constexpr int kAfter = kAfterValue;
};

template <class ProducerTag, int kScaleValue = 2, int kBeforeValue = 1, int kAfterValue = 1>
struct Downsample {
    static constexpr int kScale = kScaleValue;
    static constexpr int kBefore = kBeforeValue;
    static constexpr int kAfter = kAfterValue;
};

template <class ProducerTag, class Mapper>
struct Prefix {};

template <class ProducerTag, class Window>
struct WindowReady {};

template <class ConsumerTag, int kDepthValue>
struct RingFree {
    static constexpr int kDepth = kDepthValue;
};

template <class ConsumerTag, int kRingUnitsValue, int kHaloUnitsValue = 1, int kConsumerScaleValue = 1>
struct RowRingFree {
    static constexpr int kRingUnits = kRingUnitsValue;
    static constexpr int kHaloUnits = kHaloUnitsValue;
    static constexpr int kConsumerScale = kConsumerScaleValue;
};

template <class TargetTag, int kLeadValue>
struct MaxLead {
    static constexpr int kLead = kLeadValue;
};

template <class Condition, class Dependency>
struct When {};

template <class... Dependencies>
struct Needs {};

template <class... Weights>
struct UsesWeights {};

template <int kPriorityValue, class TargetTag, int kLeadValue>
struct Boost {
    static constexpr int kPriority = kPriorityValue;
    using Target = TargetTag;
    static constexpr int kLead = kLeadValue;
};

template <class... BoostEntries>
struct Boosts {};

namespace detail {

template <class W>
constexpr size_t weight_use_count(const W *);
template <class... Ws>
constexpr size_t weight_use_count(const UsesWeights<Ws...> *) {
    return sizeof...(Ws);
}

}

template <class TagType, class PrimitiveType, class Placement, class DependencyList = Needs<>,
          class WeightUseList = UsesWeights<>, class BoostListType = Boosts<>>
struct DataflowNode {
    using Tag = TagType;
    using Primitive = PrimitiveType;
    using Dependencies = DependencyList;
    using WeightUses = WeightUseList;
    using BoostList = BoostListType;
    static constexpr bool kOnDriver = detail::kOnDriver<Placement>;
    static constexpr bool kOnWorkers = detail::kOnWorkers<Placement>;
    static constexpr int kPriority = detail::kPriority<Placement>;
    static_assert(kOnDriver != kOnWorkers, "a dataflow node runs on the driver or on the workers");
    static_assert(!kOnWorkers || detail::weight_use_count(static_cast<const WeightUseList *>(nullptr)) == 0,
                  "worker dataflow nodes cannot declare weight uses");
};

template <class Port, int kPlanes, size_t kTileBytes>
struct TilePages {
    static_assert(kPlanes > 0 && kTileBytes >= vector::kVectorBytes && (kTileBytes & (kTileBytes - 1)) == 0 &&
                  kTileBytes <= kRegionAlignment);

    struct Target {
        uint8_t * data;
        size_t stride;
    };

    template <class T>
    static T * aligned(T * base) {
        return reinterpret_cast<T *>(detail::round_up(reinterpret_cast<uintptr_t>(base), kTileBytes));
    }

    template <class Plan>
    static bool active(const Plan & plan) {
        return !plan.arguments.template in_vtcm<Port>();
    }

    static void copy(Target out, const uint8_t * data, size_t stride) {
        constexpr int kVectors = kTileBytes / vector::kVectorBytes;
        for (int p = 0; p < kPlanes; p++) {
            const auto * src = vector::vectors(data + p * stride);
            auto * dst = vector::vectors(out.data + p * out.stride);
            for (int i = 0; i < kVectors; i++) dst[i] = src[i];
        }
    }
};

template <class Port, int kPlanes, size_t kTileBytes, class Window>
struct TileLoad : TilePages<Port, kPlanes, kTileBytes> {
    using Pages = TilePages<Port, kPlanes, kTileBytes>;
    using Pages::active;

    template <class A>
    static size_t bytes(const A & a) {
        return a.template in_vtcm<Port>() ? 0 : Window::capacity(a) * kPlanes * kTileBytes;
    }

    template <class Plan>
    static const uint8_t * backing(const Plan & plan) {
        return Pages::aligned(plan.arguments.template read<Port>());
    }

    template <class Plan, class Ctx>
    static const uint8_t * source(const Plan & plan, const Ctx & ctx) {
        return active(plan) ? ctx.template buffer<TileLoad>() : backing(plan);
    }

    struct Fill {
        template <class Plan>
        static int units(const Plan & plan) {
            return active(plan) ? plan.tiles : 0;
        }

        template <class Plan, class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            const int slots = plan.window.tiles;
            auto * dst = ctx.template buffer<TileLoad>() + (unit % slots) * kTileBytes;
            Pages::copy({dst, slots * kTileBytes}, backing(plan) + unit * kTileBytes, plan.tiles * kTileBytes);
        }
    };

    using Ready = When<TileLoad, WindowReady<Fill, Window>>;
    template <class Dependencies, int kPriority>
    using Node = DataflowNode<Fill, Fill, OnWorkers<kPriority>, Dependencies>;
};

template <class Port, int kPlanes, size_t kTileBytes, int kDepth>
struct TileStore : TilePages<Port, kPlanes, kTileBytes> {
    static_assert(kDepth > 0);
    using Pages = TilePages<Port, kPlanes, kTileBytes>;
    using Pages::active;
    using typename Pages::Target;

    template <class A>
    static size_t bytes(const A & a) {
        return a.template in_vtcm<Port>() ? 0 : kDepth * kPlanes * kTileBytes;
    }

    template <class Plan>
    static Target backing(const Plan & plan, int unit) {
        auto * base = Pages::aligned(plan.arguments.template write<Port>());
        return {base + unit * kTileBytes, plan.tiles * kTileBytes};
    }

    template <class Ctx>
    static uint8_t * slot(const Ctx & ctx, int unit) {
        return ctx.template buffer<TileStore>() + (unit % kDepth) * kPlanes * kTileBytes;
    }

    template <class Plan, class Ctx>
    static Target target(const Plan & plan, const Ctx & ctx, int unit) {
        if (!active(plan)) return backing(plan, unit);
        return {slot(ctx, unit), kTileBytes};
    }

    struct Spill {
        template <class Plan>
        static int units(const Plan & plan) {
            return active(plan) ? plan.tiles : 0;
        }

        template <class Plan, class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            Pages::copy(backing(plan, unit), slot(ctx, unit), kTileBytes);
        }
    };

    using Reuse = When<TileStore, RingFree<Spill, kDepth>>;
    template <class Producer, int kPriority>
    using Node = DataflowNode<Spill, Spill, OnWorkers<kPriority>, Needs<Exact<Producer>>>;
};

template <class... Nodes>
struct NodeList {};

template <class... Buffers>
struct BufferList {};

template <class... Weights>
struct WeightList {};

namespace detail {

[[gnu::always_inline]] inline void dataflow_pause() {
    asm volatile("pause(#32)" ::: "memory");
}

struct alignas(128) DataflowCounter {
    std::atomic<int> value{0};
};

struct PassEntry {
    int node;
    int priority;
    int boost_target;
    int boost_lead;
};

template <class B>
constexpr size_t boost_count(const B *);
template <class... Bs>
constexpr size_t boost_count(const Boosts<Bs...> *) {
    return sizeof...(Bs);
}

template <class Tag, class... Nodes>
constexpr int node_index_of(NodeList<Nodes...>) {
    int index = 0;
    int found = -1;
    ((found = found < 0 && std::is_same_v<Tag, typename Nodes::Tag> ? index : found, index++), ...);
    return found;
}

template <class B>
constexpr bool buffer_zero_init() {
    if constexpr (requires { B::kZeroInit; }) {
        return B::kZeroInit;
    } else {
        return false;
    }
}

template <class... Ns>
consteval bool unique_node_tags(NodeList<Ns...>) {
    constexpr size_t kCount = sizeof...(Ns);
    size_t i = 0;
    bool ok = true;
    ((ok = ok && (node_index_of<typename Ns::Tag>(NodeList<Ns...>{}) == static_cast<int>(i)), i++), ...);
    return ok && i == kCount;
}

template <class NodeListType, class... Bs>
consteval void append_boost_passes(int node_index, PassEntry * out, size_t & cursor, Boosts<Bs...>) {
    ((out[cursor++] =
          PassEntry{node_index, Bs::kPriority, node_index_of<typename Bs::Target>(NodeListType{}), Bs::kLead}),
     ...);
}

template <bool kForDriver, class... Ns>
consteval auto build_passes(NodeList<Ns...>) {
    constexpr size_t kTotalPasses =
        (((Ns::kOnDriver == kForDriver)
              ? (size_t{1} + boost_count(static_cast<const typename Ns::BoostList *>(nullptr)))
              : size_t{0}) +
         ... + size_t{0});
    std::array<PassEntry, kTotalPasses> raw{};
    size_t cursor = 0;
    int node = 0;
    (((Ns::kOnDriver == kForDriver)
          ? (raw[cursor++] = PassEntry{node, Ns::kPriority, -1, 0},
             append_boost_passes<NodeList<Ns...>>(node, raw.data(), cursor, typename Ns::BoostList{}))
          : void(),
      node++),
     ...);
    std::array<PassEntry, kTotalPasses> sorted{};
    for (size_t i = 0; i < kTotalPasses; i++) {
        size_t at = i;
        for (; at > 0 && sorted[at - 1].priority < raw[i].priority; at--) sorted[at] = sorted[at - 1];
        sorted[at] = raw[i];
    }
    return sorted;
}

}

template <class Arguments, class PlanOf, class Nodes, class Buffers, class Weights>
class Dataflow;

template <class Arguments, class PlanOf, class... Ns, class... Bs, class... Ws>
class Dataflow<Arguments, PlanOf, NodeList<Ns...>, BufferList<Bs...>, WeightList<Ws...>> {
  public:
    using ArgumentsType = Arguments;
    using PlanProvider = PlanOf;
    using HeldList = detail::List<>;
    using HeldInList = detail::List<>;
    using HeldOutList = detail::List<>;
    using StreamedRegions = detail::List<>;
    static constexpr int kOptionalStages = 0;
    static constexpr size_t kFixedVtcmBytes = 0;
    static constexpr bool kVtcmBytesFixed = false;

    static constexpr int kNodes = static_cast<int>(sizeof...(Ns));
    static constexpr int kBuffers = static_cast<int>(sizeof...(Bs));
    static constexpr int kWeights = static_cast<int>(sizeof...(Ws));
    static constexpr int kDriverNodes = ((Ns::kOnDriver ? 1 : 0) + ... + 0);
    static constexpr int kWorkerNodes = ((Ns::kOnWorkers ? 1 : 0) + ... + 0);

    static_assert(kNodes >= 1, "a dataflow has at least one node");
    static_assert(detail::unique_node_tags(NodeList<Ns...>{}), "dataflow node tags must be unique");

    using Plan = typename decltype(PlanOf::prepare(std::declval<runtime::Session &>(),
                                                   std::declval<const Arguments &>()))::value_type;

    template <class Tag>
    static constexpr int kNodeIndex = detail::node_index_of<Tag>(NodeList<Ns...>{});

    template <class B>
    static constexpr int kBufferIndex = detail::index_of<B>(detail::List<Bs...>{});

    template <class W>
    static constexpr int kWeightIndex = detail::index_of<W>(detail::List<Ws...>{});

  private:
    static size_t working_bytes(const Arguments & arguments) {
        size_t total = kRegionAlignment;
        ((total += detail::round_up(Ws::bytes(arguments), kRegionAlignment)), ...);
        ((total += detail::round_up(Bs::bytes(arguments), kRegionAlignment)), ...);
        return total;
    }

  public:
    static size_t vtcm_bytes(const Arguments & arguments, size_t budget = kVtcmBytes) {
        return partition<PlanOf>(arguments, budget, working_bytes).peak;
    }

    static int units(const Arguments &) { return 1; }

    static runtime::Status run(runtime::Session & session, const Arguments & arguments, int = 1) {
        const auto layout = partition<PlanOf>(arguments, session.vtcm_bytes(), working_bytes);
        if (layout.peak > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
        if constexpr (requires { PlanOf::kWindowQuantum; }) {
            if (layout.step) {
                for (int first = 0; first < PlanOf::extent(arguments); first += layout.step) {
                    const auto status = run_window(session, PlanOf::window(arguments, first, layout.step));
                    if (!status) return status;
                }
                return {};
            }
        }
        return run_window(session, arguments);
    }

  private:
    static runtime::Status run_window(runtime::Session & session, const Arguments & arguments) {
        Resources * resources = session_resources(session);
        if (resources == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        const runtime::ExclusiveUse use(resources->in_use);
        if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

        runtime::Result<Plan> prepared = PlanOf::prepare(session, arguments);
        if (!prepared) return std::unexpected(prepared.error());

        Run state{&session, resources->driver_ring.get(), *prepared, nullptr, {}, {}, {}, {}};

        const auto base_address = reinterpret_cast<uintptr_t>(session.vtcm());
        uint8_t * cursor = reinterpret_cast<uint8_t *>((base_address + kRegionAlignment - 1) & ~(kRegionAlignment - 1));
        place_weights(arguments, cursor, state);
        place_buffers(arguments, state.plan, cursor, state);

        collect_units(state.plan, state);

        uint8_t * counter_memory =
            resources->scratch.reserve(static_cast<size_t>(kNodes) * sizeof(detail::DataflowCounter), 128);
        if (counter_memory == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        memset(counter_memory, 0, static_cast<size_t>(kNodes) * sizeof(detail::DataflowCounter));
        state.counters = reinterpret_cast<detail::DataflowCounter *>(counter_memory);

        if constexpr (kWorkerNodes > 0) {
            size_t total_finished = 0;
            size_t offsets[kWorkerNodes]{};
            for (int w = 0; w < kWorkerNodes; w++) {
                offsets[w] = total_finished;
                const int node_units = state.node_units[kNodeOfWorker[w]];
                if (node_units > 0) total_finished += static_cast<size_t>(finished_stride(node_units));
            }
            if (total_finished > 0) {
                int * finished = resources->finished.reserve(total_finished);
                if (finished == nullptr) return std::unexpected(runtime::Error::kNoMemory);
                memset(finished, 0, total_finished * sizeof(int));
                for (int w = 0; w < kWorkerNodes; w++) state.worker_done[w] = finished + offsets[w];
            }
        }

        if constexpr (kDriverNodes == 0) {
            return runtime::run_parallel(session, runtime::kHvxThreads, worker_main, &state);
        } else {
            return runtime::run_parallel_with_driver(session, runtime::kHvxThreads, worker_main, driver_main, &state);
        }
    }

  private:
    template <int kIndex>
    using NodeAt = typename detail::At<kIndex, detail::List<Ns...>>::Type;

    static constexpr auto kDriverPasses = detail::build_passes<true>(NodeList<Ns...>{});
    static constexpr auto kWorkerPasses = detail::build_passes<false>(NodeList<Ns...>{});

    static constexpr std::array<int, kNodes> kWorkerOrdinalOf = [] {
        std::array<int, kNodes> ordinals{};
        constexpr bool kOnWorkers[] = {Ns::kOnWorkers...};
        int ordinal = 0;
        for (int i = 0; i < kNodes; i++) ordinals[i] = kOnWorkers[i] ? ordinal++ : -1;
        return ordinals;
    }();

    static constexpr std::array<int, (kWorkerNodes > 0 ? kWorkerNodes : 1)> kNodeOfWorker = [] {
        std::array<int, (kWorkerNodes > 0 ? kWorkerNodes : 1)> map{};
        constexpr bool kOnWorkers[] = {Ns::kOnWorkers...};
        int ordinal = 0;
        for (int i = 0; i < kNodes; i++) {
            if (kOnWorkers[i]) map[ordinal++] = i;
        }
        return map;
    }();

    static constexpr std::array<int, kNodes> kDriverOrdinalOf = [] {
        std::array<int, kNodes> ordinals{};
        constexpr bool kOnDriver[] = {Ns::kOnDriver...};
        int ordinal = 0;
        for (int i = 0; i < kNodes; i++) ordinals[i] = kOnDriver[i] ? ordinal++ : -1;
        return ordinals;
    }();

    struct Run {
        runtime::Session * session;
        runtime::DmaRing * driver_ring;
        Plan plan;
        detail::DataflowCounter * counters;
        int * worker_done[kWorkerNodes > 0 ? kWorkerNodes : 1];
        int node_units[kNodes];
        uint8_t * buffers[kBuffers > 0 ? kBuffers : 1];
        uint8_t * weights[kWeights > 0 ? kWeights : 1];
    };

    struct Context {
        const Run & run;
        int thread_index;

        template <class B>
        [[gnu::always_inline]] uint8_t * buffer() const {
            static_assert(kBufferIndex<B> >= 0, "unknown buffer tag");
            return run.buffers[kBufferIndex<B>];
        }

        template <class B>
        [[gnu::always_inline]] vector::Vector<uint8_t> * vectors() const {
            return vector::vectors(buffer<B>());
        }

        template <class W>
        [[gnu::always_inline]] uint8_t * weight() const {
            static_assert(kWeightIndex<W> >= 0, "unknown weight tag");
            return run.weights[kWeightIndex<W>];
        }

        [[gnu::always_inline]] int thread() const { return thread_index; }
    };

    static void place_weights(const Arguments & arguments, uint8_t *& cursor, Run & state) {
        if constexpr (kWeights > 0) {
            int index = 0;
            (([&] {
                 const size_t size = detail::round_up(Ws::bytes(arguments), kRegionAlignment);
                 state.weights[index++] = cursor;
                 cursor += size;
             }()),
             ...);
        }
    }

    static void place_buffers(const Arguments & arguments, const Plan & plan, uint8_t *& cursor, Run & state) {
        if constexpr (kBuffers > 0) {
            int index = 0;
            (([&] {
                 const size_t size = detail::round_up(Bs::bytes(arguments), kRegionAlignment);
                 uint8_t * region = cursor;
                 state.buffers[index++] = region;
                 cursor += size;
                 if (size > 0) {
                     if constexpr (requires { Bs::init(region, size, plan); }) {
                         Bs::init(region, size, plan);
                     } else if constexpr (detail::buffer_zero_init<Bs>()) {
                         memset(region, 0, size);
                     }
                 }
             }()),
             ...);
        }
    }

    static void collect_units(const Plan & plan, Run & state) {
        int index = 0;
        ((state.node_units[index++] = Ns::Primitive::units(plan)), ...);
    }

    template <int kTarget, bool kOnDriverCaller>
    [[gnu::always_inline]] static int driver_done_count(const Run & run, const int * driver_next) {
        static_assert(NodeAt<kTarget>::kOnDriver, "monotonic done count requires a driver node");
        if constexpr (kOnDriverCaller) {
            return driver_next[kDriverOrdinalOf[kTarget]];
        } else {
            return run.counters[kTarget].value.load(std::memory_order_acquire);
        }
    }

    template <int kTarget, bool kOnDriverCaller>
    [[gnu::always_inline]] static bool unit_done(const Run & run, const int * driver_next, int unit) {
        if constexpr (NodeAt<kTarget>::kOnDriver) {
            return driver_done_count<kTarget, kOnDriverCaller>(run, driver_next) > unit;
        } else {
            return std::atomic_ref<int>(run.worker_done[kWorkerOrdinalOf[kTarget]][unit])
                       .load(std::memory_order_acquire) != 0;
        }
    }

    template <int kProducer, bool kOnDriverCaller, int kOffset, int... kSteps>
    [[gnu::always_inline]] static bool stencil_ready(const Run & run, const int * driver_next, int base,
                                                     std::integer_sequence<int, kSteps...>) {
        const int limit = run.node_units[kProducer];
        return ((base + kOffset + kSteps < 0 || base + kOffset + kSteps >= limit ||
                 unit_done<kProducer, kOnDriverCaller>(run, driver_next, base + kOffset + kSteps)) &&
                ...);
    }

    template <class Dep>
    struct CheckDep;

    template <class ProducerTag>
    struct CheckDep<Exact<ProducerTag>> {
        static constexpr int kProducer = kNodeIndex<ProducerTag>;
        static_assert(kProducer >= 0, "unknown producer node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            return unit_done<kProducer, kOnDriverCaller>(run, driver_next, unit);
        }
    };

    template <class ProducerTag, int kBefore, int kAfter>
    struct CheckDep<Stencil<ProducerTag, kBefore, kAfter>> {
        static constexpr int kProducer = kNodeIndex<ProducerTag>;
        static_assert(kProducer >= 0, "unknown producer node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            return stencil_ready<kProducer, kOnDriverCaller, -kBefore>(
                run, driver_next, unit, std::make_integer_sequence<int, kBefore + kAfter + 1>{});
        }
    };

    template <class ProducerTag, int kScale, int kBefore, int kAfter>
    struct CheckDep<Downsample<ProducerTag, kScale, kBefore, kAfter>> {
        static constexpr int kProducer = kNodeIndex<ProducerTag>;
        static_assert(kProducer >= 0, "unknown producer node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            return stencil_ready<kProducer, kOnDriverCaller, -kBefore>(
                run, driver_next, kScale * unit, std::make_integer_sequence<int, kScale + kBefore + kAfter>{});
        }
    };

    template <class ProducerTag, class Mapper>
    struct CheckDep<Prefix<ProducerTag, Mapper>> {
        static constexpr int kProducer = kNodeIndex<ProducerTag>;
        static_assert(kProducer >= 0, "unknown producer node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            return driver_done_count<kProducer, kOnDriverCaller>(run, driver_next) >= Mapper::needed(run.plan, unit);
        }
    };

    template <class ProducerTag, class Window>
    struct CheckDep<WindowReady<ProducerTag, Window>> {
        static constexpr int kProducer = kNodeIndex<ProducerTag>;
        static_assert(kProducer >= 0, "unknown producer node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            const int end = Window::needed(run.plan, unit);
            for (int i = Window::first(run.plan, unit); i < end; i++) {
                if (!unit_done<kProducer, kOnDriverCaller>(run, driver_next, i)) return false;
            }
            return true;
        }
    };

    template <class ConsumerTag, int kDepth>
    struct CheckDep<RingFree<ConsumerTag, kDepth>> {
        static constexpr int kConsumer = kNodeIndex<ConsumerTag>;
        static_assert(kConsumer >= 0, "unknown consumer node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            if constexpr (!kOnDriverCaller && kBoostTarget == kConsumer && kBoostLead <= kDepth) {
                return true;
            } else {
                return unit < kDepth || unit_done<kConsumer, kOnDriverCaller>(run, driver_next, unit - kDepth);
            }
        }
    };

    template <class ConsumerTag, int kRingUnits, int kHaloUnits, int kConsumerScale>
    struct CheckDep<RowRingFree<ConsumerTag, kRingUnits, kHaloUnits, kConsumerScale>> {
        static constexpr int kConsumer = kNodeIndex<ConsumerTag>;
        static_assert(kConsumer >= 0, "unknown consumer node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            if constexpr (kBoostTarget == kConsumer && kConsumerScale == 1 && kBoostLead <= kRingUnits - kHaloUnits) {
                return true;
            } else {
                return unit < kRingUnits || unit_done<kConsumer, kOnDriverCaller>(
                                                run, driver_next, (unit - (kRingUnits - kHaloUnits)) / kConsumerScale);
            }
        }
    };

    template <class TargetTag, int kLead>
    struct CheckDep<MaxLead<TargetTag, kLead>> {
        static constexpr int kTarget = kNodeIndex<TargetTag>;
        static_assert(kTarget >= 0, "unknown target node tag");
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            return unit < driver_done_count<kTarget, kOnDriverCaller>(run, driver_next) + kLead;
        }
    };

    template <class Condition, class Dep>
    struct CheckDep<When<Condition, Dep>> {
        template <bool kOnDriverCaller, int kBoostTarget = -1, int kBoostLead = 0>
        [[gnu::always_inline]] static bool satisfied(const Run & run, const int * driver_next, int unit) {
            return !Condition::active(run.plan) ||
                   CheckDep<Dep>::template satisfied<kOnDriverCaller, kBoostTarget, kBoostLead>(run, driver_next, unit);
        }
    };

    template <bool kOnDriverCaller, int kBoostTarget, int kBoostLead, class... Deps>
    [[gnu::always_inline]] static bool all_deps_ready(const Run & run, const int * driver_next, int unit,
                                                      Needs<Deps...>) {
        return (CheckDep<Deps>::template satisfied<kOnDriverCaller, kBoostTarget, kBoostLead>(run, driver_next, unit) &&
                ...);
    }

    template <class W>
    [[gnu::always_inline]] static bool check_weight_ready(runtime::DmaRing & ring, const uint32_t * sequences,
                                                          bool * ready) {
        constexpr int kIndex = kWeightIndex<W>;
        static_assert(kIndex >= 0, "unknown weight tag");
        if (!ready[kIndex]) ready[kIndex] = ring.try_wait_through(sequences[kIndex]);
        return ready[kIndex];
    }

    template <class... UsedWs>
    [[gnu::always_inline]] static bool weights_ready(runtime::DmaRing & ring, const uint32_t * sequences, bool * ready,
                                                     UsesWeights<UsedWs...>) {
        return (check_weight_ready<UsedWs>(ring, sequences, ready) && ...);
    }

    template <class W>
    static bool weight_active(const Plan & plan) {
        if constexpr (requires { W::active(plan); }) {
            return W::active(plan);
        } else {
            return true;
        }
    }

    static bool push_all_weights(runtime::DmaRing & ring, const Run & run, uint32_t * sequences, bool * ready,
                                 uint32_t & last_sequence) {
        bool any = false;
        if constexpr (kWeights > 0) {
            int index = 0;
            (([&] {
                 if (weight_active<Ws>(run.plan)) {
                     const uint32_t seq = Ws::push(ring, run.weights[index], run.plan);
                     sequences[index] = seq;
                     ready[index] = false;
                     last_sequence = seq;
                     any = true;
                 } else {
                     sequences[index] = 0;
                     ready[index] = true;
                 }
                 index++;
             }()),
             ...);
        }
        return any;
    }

    template <size_t kPassIndex>
    [[gnu::always_inline]] static bool try_driver_pass(const Run & run, runtime::DmaRing & ring,
                                                       const uint32_t * sequences, bool * ready, const int * limits,
                                                       int * next) {
        constexpr detail::PassEntry kPass = kDriverPasses[kPassIndex];
        using Node = NodeAt<kPass.node>;
        constexpr int kOrdinal = kDriverOrdinalOf[kPass.node];
        const int unit = next[kOrdinal];
        if (unit >= limits[kOrdinal]) return false;
        if constexpr (kPass.boost_target >= 0) {
            if (unit >= driver_done_count<kPass.boost_target, true>(run, next) + kPass.boost_lead) return false;
        }
        if (!all_deps_ready<true, kPass.boost_target, kPass.boost_lead>(run, next, unit,
                                                                        typename Node::Dependencies{})) {
            return false;
        }
        if (!weights_ready(ring, sequences, ready, typename Node::WeightUses{})) return false;
        const Context ctx{run, runtime::kHvxThreads};
        Node::Primitive::run(run.plan, ctx, unit);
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
        const bool any_pushed = push_all_weights(ring, run, sequences, ready, last_sequence);

        if constexpr (requires { PlanOf::driver_init(run.plan); }) {
            PlanOf::driver_init(run.plan);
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
            detail::dataflow_pause();
        }

        if (any_pushed) ring.wait_through(last_sequence);
        run.session->unlock_hmx();
    }

    template <int kNode>
    [[gnu::noinline]] static void run_worker_node(const Run & run, int thread, int unit) {
        const Context ctx{run, thread};
        NodeAt<kNode>::Primitive::run(run.plan, ctx, unit);
    }

    template <size_t kPassIndex>
    [[gnu::always_inline]] static bool try_worker_pass(const Run & run, int thread, bool & waiting) {
        constexpr detail::PassEntry kPass = kWorkerPasses[kPassIndex];
        using Node = NodeAt<kPass.node>;
        const int limit = run.node_units[kPass.node];
        int unit = run.counters[kPass.node].value.load(std::memory_order_relaxed);
        if (unit >= limit) return false;
        if constexpr (kPass.boost_target >= 0) {
            if (unit >= driver_done_count<kPass.boost_target, false>(run, nullptr) + kPass.boost_lead) return false;
        }
        waiting = true;
        if (!all_deps_ready<false, kPass.boost_target, kPass.boost_lead>(run, nullptr, unit,
                                                                         typename Node::Dependencies{})) {
            return false;
        }
        if (!run.counters[kPass.node].value.compare_exchange_strong(unit, unit + 1)) return false;
        run_worker_node<kPass.node>(run, thread, unit);
        std::atomic_ref<int>(run.worker_done[kWorkerOrdinalOf[kPass.node]][unit]).store(1, std::memory_order_release);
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
            detail::dataflow_pause();
        }
    }
};

}
