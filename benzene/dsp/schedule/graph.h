#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/measurement.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph/nodes.h"
#include "dsp/schedule/graph/placement.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/resources.h"
#include "dsp/schedule/transfer.h"

namespace benzene::schedule {

namespace detail {

[[gnu::noinline]] inline void drain_driver_main(void * ring) {
    static_cast<runtime::DmaRing *>(ring)->drain();
}

inline void no_work(void *, int) {}

inline void drain_on_driver(runtime::Session & session, runtime::DmaRing & ring) {
    if (ring.depth() == 0) return;
    static_cast<void>(runtime::run_parallel_with_driver(session, 1, no_work, drain_driver_main, &ring));
}

class GraphUse {
  public:
    explicit GraphUse(runtime::Session & session)
        : session_(session), memory_(session.state<GraphMemory>()), taken_(take(memory_)), measured_(session, taken_) {}
    ~GraphUse() {
        if (taken_) memory_->in_use.store(0);
    }
    GraphUse(const GraphUse &) = delete;
    GraphUse & operator=(const GraphUse &) = delete;

    runtime::Status status() const {
        if (memory_ == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        if (!taken_) return std::unexpected(runtime::Error::kBadParameter);
        return {};
    }
    runtime::Session & session() const { return session_; }
    GraphMemory & memory() const { return *memory_; }
    runtime::Marks marks(runtime::GraphNames names) const { return measured_.marks(names); }

  private:
    static bool take(GraphMemory * memory) {
        int idle = 0;
        return memory != nullptr && memory->in_use.compare_exchange_strong(idle, 1);
    }

    runtime::Session & session_;
    GraphMemory * memory_;
    bool taken_;
    [[no_unique_address]] runtime::CallMeasurement measured_;
};

template <class A, class L, class S, class PlacedList, class GivenList>
class Graph : public GraphPlacement<A, L, Entry<S>, PlacedList, GivenList> {
    using Root = Entry<S>;
    using Plan = GraphPlacement<A, L, Root, PlacedList, GivenList>;
    using Plan::kClassCount;
    using Plan::kClasses;
    using Plan::kStreams;
    using typename Plan::Shape;
    using typename Plan::StreamTensors;

  public:
    static runtime::Status run(runtime::Session & session, const A & a) {
        const GraphUse use(session);
        return run(use, a);
    }

    static runtime::Status run(const GraphUse & use, const A & a) {
        if (const runtime::Status taken = use.status(); !taken) return taken;
        const runtime::Marks marks = marks_of(use);
        marks.begin(0);
        marks.begin(1);
        runtime::Session & session = use.session();
        typename Plan::Storage storage{};
        StreamStore<StreamTensors> streams{};
        const auto status = Plan::place(session, use.memory(), a, storage, streams.states);
        if (!status) {
            marks.finish(false);
            return status;
        }
        auto below = sessions_below(session, storage.total, storage.extents, std::make_index_sequence<kClassCount>{});
        marks.end(1);

        const Step step = Root::run(
            Context{{a, storage.sizes, storage.resident}, below.data(), storage.bases, &streams, marks}, 0, 2);
        if constexpr (kStreams > 0) close_streams(session, streams.states);
        marks.finish(step.has_value());
        if (!step) return std::unexpected(step.error());
        return {};
    }

  private:
    [[gnu::always_inline]] static runtime::Marks marks_of(const GraphUse & use) {
        if constexpr (runtime::kMeasurement) {
            using Names = GraphNamesOf<L, Root>;
            return use.marks(
                runtime::GraphNames{Names::kTable.text.data(), Names::kTable.nodes.data(), Names::kCount.nodes});
        } else {
            return {};
        }
    }

    template <size_t... kClass>
    static std::array<runtime::Session, kClassCount> sessions_below(const runtime::Session & session, size_t total,
                                                                    const size_t * extents,
                                                                    std::index_sequence<kClass...>) {
        return {session.with_vtcm_bytes(static_cast<uint32_t>(total - extents[kClass]))...};
    }

    template <class Ws>
    struct StreamStore;
    template <class... Ws>
    struct StreamStore<List<Ws...>> {
        StreamState states[sizeof...(Ws) > 0 ? sizeof...(Ws) : 1];
        std::tuple<typename Ws::Source...> sources;
    };

    [[gnu::noinline]] static void close_streams(runtime::Session & session, const StreamState * states) {
        bool pushed = false;
        for (int s = 0; s < kStreams; s++) pushed = pushed || states[s].fed();
        if (!pushed) return;
        Resources * resources = session_resources(session);
        if (resources != nullptr) drain_on_driver(session, *resources->driver_ring);
    }

    struct Context : Shape {
        static constexpr bool kPlanning = false;
        runtime::Session * below;
        uint8_t * const * bases;
        StreamStore<StreamTensors> * streams;
        [[no_unique_address]] runtime::Marks measured;

        using Shape::slot;
        template <class T>
        [[gnu::always_inline]] uint8_t * address() const {
            static_assert(Plan::template kIndex<T> >= 0);
            return bases[Plan::template kIndex<T>];
        }
        [[gnu::always_inline]] const runtime::Marks & marks() const { return measured; }
        template <class W>
        [[gnu::always_inline]] StreamState & stream() const {
            return streams->states[index_of<W>(StreamTensors{})];
        }
        template <class W>
        void start(runtime::Session & below, const typename W::Source & source, int segments) const {
            StreamState & s = stream<W>();
            if (s.fed()) {
                Resources * resources = session_resources(below);
                if (resources != nullptr) drain_on_driver(below, *resources->driver_ring);
            }
            auto & stored = std::get<index_of<W>(StreamTensors{})>(streams->sources);
            stored = source;
            s.start(&stored, segments);
        }
        template <class T>
        [[gnu::always_inline]] uint8_t * slot(const Reads<T> *) const {
            return address<T>();
        }
        template <class T>
        [[gnu::always_inline]] uint8_t * slot(const Writes<T> *) const {
            return address<T>();
        }
        template <class T>
        [[gnu::always_inline]] uint8_t * slot(const Updates<T> *) const {
            return address<T>();
        }
        [[gnu::always_inline]] runtime::Session & session_at(int leaf) const { return below[kClasses.of[leaf]]; }
    };
};

template <class S>
using GraphTensors = UniqueList<typename Entry<S>::Uses>;
template <class A, class S>
using PlacedTensors = typename Filter<GivenAs<A, false>::template Test, GraphTensors<S>>::Type;
template <class A, class S>
using GivenTensors = typename Filter<GivenAs<A, true>::template Test, GraphTensors<S>>::Type;

}

template <class L, class A>
concept LayoutOf = requires {
    { L::planned() } -> std::same_as<A>;
};

template <class L, class A, class S>
concept Sizing = std::same_as<typename detail::Unsized<A, L, detail::PlacedTensors<A, S>>::Type, detail::NoTensor>;

template <class A, LayoutOf<A> L, EntrySequence S>
    requires Sizing<L, A, S>
using Graph = detail::Graph<A, L, S, detail::PlacedTensors<A, S>, detail::GivenTensors<A, S>>;

using GraphUse = detail::GraphUse;

}
