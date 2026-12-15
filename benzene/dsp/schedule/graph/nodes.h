#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "dsp/runtime/measurement.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph/binding.h"
#include "dsp/schedule/graph/executor.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"

namespace benzene::schedule {

namespace detail {

template <class E>
constexpr bool kNode = false;

}

template <class E>
concept GraphEntry = detail::kNode<E>;

template <class F>
concept Runnable = requires(const decltype(detail::parameter(&F::run)) & a) {
    { F::run(a) } -> std::same_as<void>;
} || requires(runtime::Session & session, const decltype(detail::parameter(&F::run)) & a) {
    { F::run(session, a) } -> std::same_as<runtime::Status>;
};

template <Runnable F>
struct Serial {};

template <class P>
concept Bindable = requires { typename detail::BoundArguments<P>::Type; };

template <class V, class P>
concept Supplying = requires {
    { detail::returned(&V::of) } -> std::same_as<detail::BoundValues<P>>;
};

template <class P, class... Ts>
concept PortTensors =
    (detail::size(detail::BoundPorts<P>{}) == sizeof...(Ts)) && detail::kPortElements<detail::BoundPorts<P>, Ts...>;

template <Bindable P, Supplying<P> V, class... Ts>
    requires PortTensors<P, Ts...>
struct Bound {};

template <class N>
struct Value {
    [[gnu::always_inline]] static N of(const N & a) { return a; }
};

template <class W>
struct StreamFeed {
    detail::SourceValues<W> source;
    int segments;
};

template <class V, class W>
concept Feeding = requires {
    { detail::returned(&V::of) } -> std::same_as<StreamFeed<W>>;
};

template <class W>
concept StreamTensor = detail::IsStream<W>::value;

template <class W, class... Ts>
concept SourceTensors =
    (detail::size(detail::SourcePorts<W>{}) == sizeof...(Ts)) && detail::kPortElements<detail::SourcePorts<W>, Ts...>;

template <StreamTensor W, Feeding<W> V, class... Ts>
    requires SourceTensors<W, Ts...>
struct Start {};

template <class C>
concept BreakCondition = requires(const decltype(detail::parameter(&C::taken)) & a) {
    { C::taken(a) } -> std::same_as<bool>;
};

template <BreakCondition C>
struct Break {};

template <GraphEntry... Entries>
struct Sequence {};

template <class V>
concept Providing = requires {
    detail::first_parameter(&V::of);
    requires !std::is_void_v<decltype(detail::returned(&V::of))>;
} && (!requires { &V::plan; } || requires {
    { detail::returned(&V::plan) } -> std::same_as<decltype(detail::returned(&V::of))>;
    requires detail::GraphEdges<decltype(detail::first_parameter(&V::plan))>::kSizes;
});

template <Providing V, GraphEntry... Entries>
struct With {};

template <class R>
concept Counting = requires {
    { detail::returned(&R::count) } -> std::same_as<int>;
    requires detail::GraphEdges<decltype(detail::first_parameter(&R::count))>::kSizes;
};

template <Counting R, GraphEntry... Entries>
struct Repeat {};

struct InputCondition {};

template <class T>
concept ConditionResult = std::same_as<T, bool> || std::same_as<T, runtime::Result<bool>>;

template <class C>
concept ReadingInputs = requires(const decltype(detail::parameter(&C::usable)) & a) {
    { C::usable(a) } -> std::same_as<bool>;
    requires detail::size(detail::ArgumentEdges<decltype(detail::parameter(&C::usable))>{}) == 0;
};

template <class C>
concept Choosing = (requires(const decltype(detail::parameter(&C::usable)) & a) {
    { C::usable(a) } -> ConditionResult;
} || requires(runtime::Session & session, const decltype(detail::parameter(&C::usable)) & a) {
    { C::usable(session, a) } -> ConditionResult;
}) && (!std::derived_from<C, InputCondition> || ReadingInputs<C>);

template <class C, class P>
concept ChoosingFor = Bindable<P> && requires(const typename detail::BoundArguments<P>::Type & a) {
    { C::usable(a) } -> ConditionResult;
};

template <class C, class First, class Second>
    requires(GraphEntry<First> && GraphEntry<Second> && Choosing<C>) ||
            (Bindable<First> && Bindable<Second> && ChoosingFor<C, First>)
struct Either {};

namespace detail {

template <class F>
constexpr bool kNode<Serial<F>> = true;
template <class P, class V, class... Ts>
constexpr bool kNode<Bound<P, V, Ts...>> = true;
template <class W, class V, class... Ts>
constexpr bool kNode<Start<W, V, Ts...>> = true;
template <class C>
constexpr bool kNode<Break<C>> = true;
template <class... Es>
constexpr bool kNode<Sequence<Es...>> = true;
template <class V, class... Es>
constexpr bool kNode<With<V, Es...>> = true;
template <class R, class... Es>
constexpr bool kNode<Repeat<R, Es...>> = true;
template <class C, class First, class Second>
constexpr bool kNode<Either<C, First, Second>> = GraphEntry<First> && GraphEntry<Second>;

template <class S>
constexpr bool kSequence = false;
template <class... Es>
constexpr bool kSequence<Sequence<Es...>> = true;

}

template <class S>
concept EntrySequence = detail::kSequence<S>;

}

namespace benzene::schedule::detail {

enum class Flow : uint8_t {
    kNext,
    kBreak,
};
using Step = runtime::Result<Flow>;

[[gnu::always_inline]] inline Step step_of(const runtime::Status & status) {
    if (!status) return std::unexpected(status.error());
    return Flow::kNext;
}

template <class P, class Binding>
struct ExecutionEntry : Binding {
    using Execution = Executor<P>;
    using Held = typename Execution::Held;
    using Named = typename Binding::Named;
    static_assert(!directs_any(Named{}, Held{}), "the direction of a held region comes from the stages that take it");
    using Edges = ConcatLists<Named, typename Execution::Edges>;
    using Uses = ConcatLists<typename Binding::Uses, Held>;
    using Pipeline = P;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;
    static constexpr int kNodes = 1;
    static constexpr bool kFixedNeeds = P::kVtcmBytesFixed;

    template <class Visitor>
    static constexpr void visit(Visitor & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, P::kFixedVtcmBytes);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        Binding::label(names);
        names.close(node);
    }
    template <class F>
    static constexpr uint64_t live(F & flow, int leaf, uint64_t after, uint64_t) {
        return flow.leaf(leaf, after);
    }
    template <class F>
    static constexpr typename F::Uses uses(const F & flow, int leaf) {
        return flow.uses(leaf);
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        runtime::Session & session = context.session_at(leaf);
        const Step step = step_of(Execution::run(session, Binding::arguments(context, indices...), context));
        context.marks().end(node);
        return step;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C & context, size_t * bytes, I... indices) {
        if constexpr (kFixedNeeds) {
            context.template need<kLeaf>(bytes, P::kFixedVtcmBytes);
        } else {
            context.template need<kLeaf>(
                bytes, Execution::template need<kLeaf>(Binding::arguments(context, indices...), context));
        }
    }
};

template <class N>
constexpr bool kPassing<Value<N>> = true;

template <class E>
struct Entry;

template <class P, class V, class... Ts>
struct Entry<Bound<P, V, Ts...>> : ExecutionEntry<P, PortBinding<P, V, Ts...>> {};

template <class F>
struct Entry<Serial<F>> {
    using Arguments = decltype(parameter(&F::run));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = ArgumentEdges<Arguments>;
    using Held = List<>;
    using Uses = ConcatLists<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;
    static constexpr int kNodes = 1;
    static constexpr bool kFixedNeeds = true;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, 0);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        put_type<F>(names);
        names.close(node);
    }
    template <class Flowing>
    static constexpr uint64_t live(Flowing & flow, int leaf, uint64_t after, uint64_t) {
        return flow.leaf(leaf, after);
    }
    template <class Flowing>
    static constexpr typename Flowing::Uses uses(const Flowing & flow, int leaf) {
        return flow.uses(leaf);
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        const Arguments arguments = placed(context, static_cast<const Arguments *>(nullptr), indices...);
        if constexpr (requires(runtime::Session & session) { F::run(session, arguments); }) {
            runtime::Session & session = context.session_at(leaf);
            const Step step = step_of(F::run(session, arguments));
            context.marks().end(node);
            return step;
        } else {
            F::run(arguments);
            context.marks().end(node);
            return Flow::kNext;
        }
    }
    template <int kLeaf, class C, class... I>
    static void need(const C &, size_t *, I...) {}
};

template <class W, class V, class... Ts>
struct Entry<Start<W, V, Ts...>> {
    using Edges =
        ConcatLists<typename BoundEdges<typename W::Source, Ts...>::Type, typename EdgesOf<V>::Type, List<Writes<W>>>;
    using Held = List<W>;
    using Uses = ConcatLists<List<Ts...>, typename EdgesOf<V>::Tensors, Held>;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;
    static constexpr int kNodes = 1;
    static constexpr bool kFixedNeeds = true;

    template <class Visitor>
    static constexpr void visit(Visitor & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, 0);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        put_type<V>(names);
        put_tensors(names, List<Ts...>{});
        names.close(node);
    }
    template <class F>
    static constexpr uint64_t live(F & flow, int leaf, uint64_t after, uint64_t) {
        return flow.leaf(leaf, after);
    }
    template <class F>
    static constexpr typename F::Uses uses(const F & flow, int leaf) {
        return flow.uses(leaf);
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        runtime::Session & session = context.session_at(leaf);
        const StreamFeed<W> feed = call(context, &V::of, indices...);
        if (feed.segments < 0) return std::unexpected(runtime::Error::kBadParameter);
        context.template start<W>(session, ported<typename W::Source, Ts...>(context, feed.source), feed.segments);
        context.marks().end(node);
        return Flow::kNext;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C &, size_t *, I...) {}
};

template <class C>
struct Entry<Break<C>> {
    using Arguments = decltype(parameter(&C::taken));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = ArgumentEdges<Arguments>;
    using Held = List<>;
    using Uses = ConcatLists<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;
    static constexpr int kNodes = 1;
    static constexpr bool kFixedNeeds = true;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, 0);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        put_type<C>(names);
        names.close(node);
    }
    template <class F>
    static constexpr uint64_t live(F & flow, int leaf, uint64_t after, uint64_t after_repeat) {
        return flow.leaf(leaf, after | after_repeat);
    }
    template <class F>
    static constexpr typename F::Uses uses(const F & flow, int leaf) {
        return flow.uses(leaf);
    }
    template <class Context, class... I>
    [[gnu::always_inline]] static Step run(const Context & context, int, int node, I... indices) {
        context.marks().begin(node);
        const bool taken = C::taken(placed(context, static_cast<const Arguments *>(nullptr), indices...));
        context.marks().end(node);
        return taken ? Flow::kBreak : Flow::kNext;
    }
    template <int kLeaf, class Context, class... I>
    static void need(const Context &, size_t *, I...) {}
};

template <class C, class N, class Ws = typename C::Refilled>
struct Scoped {
    static constexpr bool kPlanning = C::kPlanning;
    using Refilled = Ws;
    const N & a;
    const C & outer;

    template <class T>
    [[gnu::always_inline]] uint8_t * address() const {
        return outer.template address<T>();
    }
    template <class T>
    [[gnu::always_inline]] bool in_vtcm() const {
        return outer.template in_vtcm<T>();
    }
    template <class Edge>
    [[gnu::always_inline]] uint8_t * slot(const Edge * edge) const {
        return outer.slot(edge);
    }
    template <class W>
    [[gnu::always_inline]] StreamState & stream() const {
        return outer.template stream<W>();
    }
    template <class W>
    void start(runtime::Session & session, const typename W::Source & source, int segments) const {
        outer.template start<W>(session, source, segments);
    }
    template <int kLeaf>
    [[gnu::always_inline]] size_t vtcm_budget() const {
        return outer.template vtcm_budget<kLeaf>();
    }
    [[gnu::always_inline]] runtime::Session & session_at(int leaf) const { return outer.session_at(leaf); }
    [[gnu::always_inline]] const runtime::Marks & marks() const { return outer.marks(); }
    template <int kLeaf>
    void need(size_t * bytes, size_t leaf_bytes) const {
        outer.template need<kLeaf>(bytes, leaf_bytes);
    }
    template <int kFirst, int kCount>
    void fixed(size_t * bytes) const {
        outer.template fixed<kFirst, kCount>(bytes);
    }
};

template <class... Es>
struct Entry<Sequence<Es...>> {
    using Held = ConcatLists<typename Entry<Es>::Held...>;
    using Uses = ConcatLists<typename Entry<Es>::Uses...>;
    static constexpr int kLeaves = (Entry<Es>::kLeaves + ... + 0);
    static constexpr int kLoops = (Entry<Es>::kLoops + ... + 0);
    static constexpr int kNodes = (Entry<Es>::kNodes + ... + 0);
    static constexpr bool kFixedNeeds = (Entry<Es>::kFixedNeeds && ...);
    static constexpr std::array<int, sizeof...(Es) + 1> kFirst = [] {
        std::array<int, sizeof...(Es) + 1> first{};
        size_t entry = 0;
        ((first[entry + 1] = first[entry] + Entry<Es>::kLeaves, entry++), ...);
        return first;
    }();
    static constexpr std::array<int, sizeof...(Es) + 1> kFirstNode = [] {
        std::array<int, sizeof...(Es) + 1> first{};
        size_t entry = 0;
        ((first[entry + 1] = first[entry] + Entry<Es>::kNodes, entry++), ...);
        return first;
    }();

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        size_t entry = 0;
        ((Entry<Es>::visit(visitor, leaf + kFirst[entry]), entry++), ...);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        size_t entry = 0;
        ((Entry<Es>::name(names, node + kFirstNode[entry], parent), entry++), ...);
    }
    template <class F>
    static constexpr uint64_t live(F & flow, int leaf, uint64_t after, uint64_t after_repeat) {
        return live_each(flow, leaf, after, after_repeat, std::index_sequence_for<Es...>{});
    }
    template <class F>
    static constexpr typename F::Uses uses(const F & flow, int leaf) {
        typename F::Uses sum{};
        size_t entry = 0;
        ((sum = F::sum(sum, Entry<Es>::uses(flow, leaf + kFirst[entry])), entry++), ...);
        return sum;
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        return run_each(context, leaf, node, std::index_sequence_for<Es...>{}, indices...);
    }
    template <int kLeaf, class C, class... I>
    static void need(const C & context, size_t * bytes, I... indices) {
        need_each<kLeaf>(context, bytes, std::index_sequence_for<Es...>{}, indices...);
    }

  private:
    template <class F, size_t... kEntry>
    static constexpr uint64_t live_each(F & flow, int leaf, uint64_t after, uint64_t after_repeat,
                                        std::index_sequence<kEntry...>) {
        constexpr int kLast = static_cast<int>(sizeof...(Es)) - 1;
        ((after = Entry<typename At<kLast - static_cast<int>(kEntry), List<Es...>>::Type>::live(
              flow, leaf + kFirst[kLast - kEntry], after, after_repeat)),
         ...);
        return after;
    }
    template <class W, size_t... kEntry>
    static constexpr bool used_from(size_t first, std::index_sequence<kEntry...>) {
        return ((kEntry >= first && contains<W>(typename Entry<Es>::Uses{})) || ... || false);
    }
    template <size_t kEntry, class E, size_t kAt>
    struct StartedBefore {
        using Type = List<>;
    };
    template <size_t kEntry, size_t kAt, class W, class V, class... Ts>
    struct StartedBefore<kEntry, Start<W, V, Ts...>, kAt> {
        using Type = std::conditional_t<(kAt < kEntry && used_from<W>(kEntry, std::index_sequence_for<Es...>{})),
                                        List<W>, List<>>;
    };
    template <size_t kEntry, size_t... kAt>
    static auto refilled_at(std::index_sequence<kAt...>)
        -> ConcatLists<typename StartedBefore<kEntry, Es, kAt>::Type...>;
    template <size_t kEntry>
    using RefilledAt = decltype(refilled_at<kEntry>(std::index_sequence_for<Es...>{}));

    template <class E, class Ws, class C, class... I>
    [[gnu::always_inline]] static Step run_entry(const C & context, int leaf, int node, I... indices) {
        if constexpr (size(Ws{}) == 0) {
            return Entry<E>::run(context, leaf, node, indices...);
        } else {
            using Refilled = UniqueList<ConcatLists<typename C::Refilled, Ws>>;
            return Entry<E>::run(Scoped<C, std::remove_cvref_t<decltype(context.a)>, Refilled>{context.a, context},
                                 leaf, node, indices...);
        }
    }
    template <class C, size_t... kEntry, class... I>
    [[gnu::always_inline]] static Step run_each(const C & context, int leaf, int node, std::index_sequence<kEntry...>,
                                                I... indices) {
        Step step = Flow::kNext;
        static_cast<void>(((step = run_entry<Es, RefilledAt<kEntry>>(context, leaf + kFirst[kEntry],
                                                                     node + kFirstNode[kEntry], indices...),
                            step.has_value() && *step == Flow::kNext) &&
                           ...));
        return step;
    }
    template <int kLeaf, class C, size_t... kEntry, class... I>
    static void need_each(const C & context, size_t * bytes, std::index_sequence<kEntry...>, I... indices) {
        (Entry<Es>::template need<kLeaf + kFirst[kEntry]>(context, bytes, indices...), ...);
    }
};

template <>
struct Entry<Sequence<>> {
    using Held = List<>;
    using Uses = List<>;
    static constexpr int kLeaves = 0;
    static constexpr int kLoops = 0;
    static constexpr int kNodes = 0;
    static constexpr bool kFixedNeeds = true;

    template <class V>
    static constexpr void visit(V &, int) {}
    template <class N>
    static constexpr void name(N &, int, int) {}
    template <class F>
    static constexpr uint64_t live(F &, int, uint64_t after, uint64_t) {
        return after;
    }
    template <class F>
    static constexpr typename F::Uses uses(const F &, int) {
        return {};
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C &, int, int, I...) {
        return Flow::kNext;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C &, size_t *, I...) {}
};

template <class V, class... Es>
struct Entry<With<V, Es...>> {
    using Body = Entry<Sequence<Es...>>;
    using Edges = typename EdgesOf<V>::Type;
    using Held = typename Body::Held;
    using Uses = ConcatLists<typename EdgesOf<V>::Tensors, typename Body::Uses>;
    static constexpr int kLeaves = 1 + Body::kLeaves;
    static constexpr int kLoops = Body::kLoops;
    static constexpr int kNodes = 1 + Body::kNodes;
    static constexpr bool kFixedNeeds = Body::kFixedNeeds;

    template <class Visitor>
    static constexpr void visit(Visitor & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, 0);
        Body::visit(visitor, leaf + 1);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        put_type<V>(names);
        names.close(node);
        Body::name(names, node + 1, node);
    }
    template <class F>
    static constexpr uint64_t live(F & flow, int leaf, uint64_t after, uint64_t after_repeat) {
        const uint64_t carried = flow.tensors(Edges{});
        const uint64_t under = Body::live(flow, leaf + 1, after, after_repeat);
        flow.carry(leaf + 1, leaf + Body::kLeaves, carried);
        return flow.leaf(leaf, under | carried);
    }
    template <class F>
    static constexpr typename F::Uses uses(const F & flow, int leaf) {
        return F::sum(flow.uses(leaf), Body::uses(flow, leaf + 1));
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        const auto value = call(context, &V::of, indices...);
        const Step step = Body::run(Scoped<C, decltype(value)>{value, context}, leaf + 1, node + 1);
        if (step) context.marks().end(node);
        return step;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C & context, size_t * bytes, I... indices) {
        if constexpr (kFixedNeeds && (kLoops == 0 || (!EdgesOf<V>::kSizes && !requires { &V::plan; }))) {
            context.template fixed<kLeaf + 1, Body::kLeaves>(bytes);
        } else {
            const auto value = binding<V>(context, indices...);
            Body::template need<kLeaf + 1>(Scoped<C, decltype(value)>{value, context}, bytes);
        }
    }
};

template <class R, class... Es>
struct Entry<Repeat<R, Es...>> {
    using Body = Entry<Sequence<Es...>>;
    using Held = typename Body::Held;
    using Uses = typename Body::Uses;
    static constexpr int kLeaves = Body::kLeaves;
    static constexpr int kLoops = 1 + Body::kLoops;
    static constexpr int kNodes = 1 + Body::kNodes;
    static constexpr bool kFixedNeeds = Body::kFixedNeeds;
    static_assert(kLeaves > 0, "a repeated sequence has entries");

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.loop(leaf, leaf + kLeaves - 1);
        Body::visit(visitor, leaf);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, true);
        put_type<R>(names);
        names.close(node);
        Body::name(names, node + 1, node);
    }
    template <class F>
    static constexpr uint64_t live(F & flow, int leaf, uint64_t after, uint64_t) {
        uint64_t around = after;
        while (true) {
            const uint64_t next = after | Body::live(flow, leaf, around, after);
            if (next == around) return around;
            around = next;
        }
    }
    template <class F>
    static constexpr typename F::Uses uses(const F & flow, int leaf) {
        return F::times(Body::uses(flow, leaf), F::template planned_count<R>());
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        const int count = call(context, &R::count, indices...);
        for (int i = 0; i < count; i++) {
            context.marks().iteration_begin(node, i);
            const Step step = Body::run(context, leaf, node + 1, indices..., i);
            if (!step) return step;
            context.marks().iteration_end(node);
            if (*step == Flow::kBreak) break;
        }
        context.marks().end(node);
        return Flow::kNext;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C & context, size_t * bytes, I... indices) {
        const int count = call(context, &R::count, indices...);
        for (int i = 0; i < count; i++) Body::template need<kLeaf>(context, bytes, indices..., i);
    }
};

template <class Condition, class First, class Second>
struct EitherOf {
    using Held = ConcatLists<typename First::Held, typename Second::Held>;
    using Uses = ConcatLists<typename Condition::Uses, typename First::Uses, typename Second::Uses>;
    static constexpr int kLeaves = 1 + First::kLeaves + Second::kLeaves;
    static constexpr int kLoops = First::kLoops + Second::kLoops;
    static constexpr int kNodes = 1 + First::kNodes + Second::kNodes;
    static constexpr bool kFixedNeeds = !Condition::kFromInput && First::kFixedNeeds && Second::kFixedNeeds;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, typename Condition::Edges{}, 0);
        First::visit(visitor, leaf + 1);
        Second::visit(visitor, leaf + 1 + First::kLeaves);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        Condition::label(names);
        names.close(node);
        Condition::template name_branch<First>(names, node + 1, node);
        Condition::template name_branch<Second>(names, node + 1 + First::kNodes, node);
    }
    template <class F>
    static constexpr uint64_t live(F & flow, int leaf, uint64_t after, uint64_t after_repeat) {
        const uint64_t first = First::live(flow, leaf + 1, after, after_repeat);
        const uint64_t second = Second::live(flow, leaf + 1 + First::kLeaves, after, after_repeat);
        return flow.leaf(leaf, first | second);
    }
    template <class F>
    static constexpr typename F::Uses uses(const F & flow, int leaf) {
        return F::most(First::uses(flow, leaf + 1), Second::uses(flow, leaf + 1 + First::kLeaves));
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        const runtime::Result<bool> usable = Condition::usable(context, leaf, indices...);
        if (!usable) return std::unexpected(usable.error());
        if (*usable) {
            const Step step = First::run(context, leaf + 1, node + 1, indices...);
            if (step) context.marks().end(node);
            return step;
        }
        const Step step = Second::run(context, leaf + 1 + First::kLeaves, node + 1 + First::kNodes, indices...);
        if (step) context.marks().end(node);
        return step;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C & context, size_t * bytes, I... indices) {
        if constexpr (Condition::kFromInput) {
            if (Condition::selected(context, indices...)) {
                First::template need<kLeaf + 1>(context, bytes, indices...);
            } else {
                Second::template need<kLeaf + 1 + First::kLeaves>(context, bytes, indices...);
            }
        } else {
            First::template need<kLeaf + 1>(context, bytes, indices...);
            Second::template need<kLeaf + 1 + First::kLeaves>(context, bytes, indices...);
        }
    }
};

template <class C>
struct ConditionAlone {
    static constexpr bool kFromInput = std::is_base_of_v<InputCondition, C>;
    using Arguments = decltype(parameter(&C::usable));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = ArgumentEdges<Arguments>;
    using Uses = ConcatLists<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>;

    template <class N>
    static constexpr void label(N & names) {
        put_type<C>(names);
    }
    template <class Context, class... I>
    static bool selected(const Context & context, I... indices) {
        return C::usable(placed(context, static_cast<const Arguments *>(nullptr), indices...));
    }
    template <class B, class N>
    static constexpr void name_branch(N & names, int node, int parent) {
        B::name(names, node, parent);
    }
    template <class Context, class... I>
    [[gnu::always_inline]] static runtime::Result<bool> usable(const Context & context, int leaf, I... indices) {
        const Arguments arguments = placed(context, static_cast<const Arguments *>(nullptr), indices...);
        if constexpr (requires(runtime::Session & session) { C::usable(session, arguments); }) {
            runtime::Session & session = context.session_at(leaf);
            return C::usable(session, arguments);
        } else {
            return C::usable(arguments);
        }
    }
};

template <class C, class E>
struct ConditionOn {
    static constexpr bool kFromInput = false;
    using Edges = typename E::Edges;
    using Uses = typename E::Uses;

    template <class N>
    static constexpr void label(N & names) {
        E::label(names);
    }
    template <class B, class N>
    static constexpr void name_branch(N & names, int node, int parent) {
        static_assert(B::kNodes == 1);
        names.open(node, parent, false);
        put_pipeline<typename B::Pipeline>(names);
        names.close(node);
    }
    template <class Context, class... I>
    [[gnu::always_inline]] static runtime::Result<bool> usable(const Context & context, int, I... indices) {
        return C::usable(E::arguments(context, indices...));
    }
};

template <class C, class First, class Second>
struct Entry<Either<C, First, Second>> : EitherOf<ConditionAlone<C>, Entry<First>, Entry<Second>> {};

template <class C, class First, class Second>
struct BoundArguments<Either<C, First, Second>> : BoundArguments<First> {};

template <class C, class First, class Second, class V, class... Ts>
struct Entry<Bound<Either<C, First, Second>, V, Ts...>>
    : EitherOf<ConditionOn<C, Entry<Bound<First, V, Ts...>>>, Entry<Bound<First, V, Ts...>>,
               Entry<Bound<Second, V, Ts...>>> {};

}
