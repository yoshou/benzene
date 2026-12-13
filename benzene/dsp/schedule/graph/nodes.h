#pragma once

#include <concepts>
#include <utility>

#include "dsp/runtime/status.h"
#include "dsp/schedule/graph/binding.h"
#include "dsp/schedule/graph/executor.h"

namespace benzene::schedule {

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
concept PortTensors = (detail::size(detail::BoundPorts<P>{}) == sizeof...(Ts)) &&
                      detail::kPortElements<detail::BoundPorts<P>, Ts...>;

template <Bindable P, Supplying<P> V, class... Ts>
    requires PortTensors<P, Ts...>
struct Bound {};

template <class N>
struct Value {
    [[gnu::always_inline]] static N of(const N & a) { return a; }
};

template <class W>
struct StreamFeed {
    typename W::Source source;
    int segments;
};

template <class V, class W>
concept Feeding = requires {
    { detail::returned(&V::of) } -> std::same_as<StreamFeed<W>>;
};

template <class W>
concept StreamTensor = detail::IsStream<W>::value;

template <StreamTensor W, Feeding<W> V>
struct Start {};

template <class C>
concept BreakCondition = requires(const decltype(detail::parameter(&C::taken)) & a) {
    { C::taken(a) } -> std::same_as<bool>;
};

template <BreakCondition C>
struct Break {};

namespace detail {

template <class E>
constexpr bool kNode = false;
template <class F>
constexpr bool kNode<Serial<F>> = true;
template <class P, class V, class... Ts>
constexpr bool kNode<Bound<P, V, Ts...>> = true;
template <class W, class V>
constexpr bool kNode<Start<W, V>> = true;
template <class C>
constexpr bool kNode<Break<C>> = true;

}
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
    using Edges = typename Concat<Named, typename Execution::Edges>::Type;
    using Uses = typename Concat<typename Binding::Uses, Held>::Type;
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
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>::Type;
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

template <class W, class V>
struct Entry<Start<W, V>> {
    using Edges = typename Concat<typename EdgesOf<V>::Type, List<Writes<W>>>::Type;
    using Held = List<W>;
    using Uses = typename Concat<typename EdgesOf<V>::Tensors, Held>::Type;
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
        context.template start<W>(session, feed);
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
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>::Type;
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

}
