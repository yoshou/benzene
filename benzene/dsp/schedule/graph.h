#pragma once

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/schedule/arena.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/schedule/vtcm_layout.h"

namespace benzene::schedule {

template <class T>
struct Reads {};

template <class T>
struct Writes {};

template <class T>
struct Updates {};

template <class R>
struct Sized {};

template <class T, bool kVtcm = false>
struct Tensor {
    using Element = T;
    static constexpr bool kVtcmOnly = kVtcm;
};

namespace detail {

template <class Edge>
struct EdgeTensor;
template <class T>
struct EdgeTensor<Reads<T>> {
    using Type = T;
    static constexpr bool kReads = true;
    static constexpr bool kWrites = false;
    static constexpr bool kSized = false;
};
template <class T>
struct EdgeTensor<Writes<T>> {
    using Type = T;
    static constexpr bool kReads = false;
    static constexpr bool kWrites = true;
    static constexpr bool kSized = false;
};
template <class T>
struct EdgeTensor<Updates<T>> {
    using Type = T;
    static constexpr bool kReads = true;
    static constexpr bool kWrites = true;
    static constexpr bool kSized = false;
};
template <class R>
struct EdgeTensor<Sized<R>> {
    using Type = R;
    static constexpr bool kReads = false;
    static constexpr bool kWrites = false;
    static constexpr bool kSized = true;
};

template <class T, class... Edges>
constexpr int read_edge(List<Edges...>) {
    int index = 0;
    int found = -1;
    ((found =
          found < 0 && EdgeTensor<Edges>::kReads && std::is_same_v<typename EdgeTensor<Edges>::Type, T> ? index : found,
      index++),
     ...);
    return found;
}

template <class T, class... Edges>
constexpr int write_edge(List<Edges...>) {
    int index = 0;
    int found = -1;
    ((found = found < 0 && EdgeTensor<Edges>::kWrites && std::is_same_v<typename EdgeTensor<Edges>::Type, T> ? index
                                                                                                             : found,
      index++),
     ...);
    return found;
}

}

template <class A, class... Edges>
struct Placed : A {
    uint8_t * addresses[sizeof...(Edges) > 0 ? sizeof...(Edges) : 1];

    template <class T>
        requires(detail::read_edge<T>(detail::List<Edges...>{}) >= 0)
    [[gnu::always_inline]] const typename T::Element * read() const {
        return reinterpret_cast<const typename T::Element *>(addresses[detail::read_edge<T>(detail::List<Edges...>{})]);
    }

    template <class T>
        requires(detail::write_edge<T>(detail::List<Edges...>{}) >= 0)
    [[gnu::always_inline]] typename T::Element * write() const {
        return reinterpret_cast<typename T::Element *>(addresses[detail::write_edge<T>(detail::List<Edges...>{})]);
    }

    template <class R>
        requires(detail::contains<Sized<R>>(detail::List<Edges...>{}))
    [[gnu::always_inline]] size_t bytes() const {
        return reinterpret_cast<uintptr_t>(addresses[detail::index_of<Sized<R>>(detail::List<Edges...>{})]);
    }
};

template <class... Entries>
struct Sequence {};

template <class C, class First, class Second>
struct Either {};

template <class R, class... Entries>
struct Repeat {};

template <class C>
struct Break {};

template <class F>
struct Serial {};

template <class F>
struct SerialInVtcm {};

template <class V, class... Entries>
struct With {};

template <class P, class V, class... Ts>
struct Bound {};

namespace detail {

enum class Flow : uint8_t {
    kNext,
    kBreak,
};
using Step = runtime::Result<Flow>;

[[gnu::always_inline]] inline Step step_of(const runtime::Status & status) {
    if (!status) return std::unexpected(status.error());
    return Flow::kNext;
}

template <class... Edges>
using EdgeTensors = List<typename EdgeTensor<Edges>::Type...>;

template <class P, class R>
using HeldEdge = std::conditional_t<!contains<R>(typename P::HeldOutList{}), Reads<R>,
                                    std::conditional_t<!contains<R>(typename P::HeldInList{}), Writes<R>, Updates<R>>>;

template <class P, class Rs>
struct HeldEdges;
template <class P, class... Rs>
struct HeldEdges<P, List<Rs...>> {
    using Type = List<HeldEdge<P, Rs>...>;
};

template <class... Edges, class... Rs>
constexpr bool directs_any(List<Edges...>, List<Rs...>) {
    return ((!EdgeTensor<Edges>::kSized && contains<typename EdgeTensor<Edges>::Type>(List<Rs...>{})) || ... || false);
}

template <class Arguments>
struct PlacedEdges {
    using Values = Arguments;
    using Type = List<>;
    using Tensors = List<>;
};
template <class N, class... Edges>
struct PlacedEdges<Placed<N, Edges...>> {
    using Values = N;
    using Type = List<Edges...>;
    using Tensors = EdgeTensors<Edges...>;
};

template <class R, class Arguments>
Arguments parameter(R (*)(const Arguments &));
template <class R, class Arguments>
Arguments parameter(R (*)(runtime::Session &, const Arguments &));

template <class R, class X, class... Ps>
X first_parameter(R (*)(const X &, Ps...));

template <class X>
struct GraphEdges {
    using Type = List<>;
    using Tensors = List<>;
    static constexpr bool kSizes = true;
};
template <class G, class... Edges>
struct GraphEdges<Placed<G, Edges...>> {
    using Type = List<Edges...>;
    using Tensors = EdgeTensors<Edges...>;
    static constexpr bool kSizes = (EdgeTensor<Edges>::kSized && ...);
};

template <class F>
using EdgesOf = GraphEdges<decltype(first_parameter(&F::of))>;

template <class N, bool kComputed = requires { &N::of; }>
struct ValueEdges {
    using Type = List<>;
    using Tensors = List<>;
};
template <class N>
struct ValueEdges<N, true> : EdgesOf<N> {};

template <class C, class N, class... Edges, class... I>
[[gnu::always_inline]] inline Placed<N, Edges...> placed(const C & context, const Placed<N, Edges...> *, I... indices);
template <class C, class X, class... I>
[[gnu::always_inline]] inline X placed(const C & context, const X *, I... indices);

template <class C, class R, class X, class... Ps, class... I>
[[gnu::always_inline]] inline R call(const C & context, R (*function)(const X &, Ps...), I... indices) {
    if constexpr (std::is_base_of_v<X, std::remove_cvref_t<decltype(context.a)>>) {
        return function(context.a, indices...);
    } else {
        return function(placed(context, static_cast<const X *>(nullptr)), indices...);
    }
}

template <class N, class C, class... I>
[[gnu::always_inline]] inline N values(const C & context, I... indices) {
    if constexpr (std::is_base_of_v<N, std::remove_cvref_t<decltype(context.a)>>) {
        return context.a;
    } else {
        return call(context, &N::of, indices...);
    }
}

template <class C, class N, class... Edges, class... I>
[[gnu::always_inline]] inline Placed<N, Edges...> placed(const C & context, const Placed<N, Edges...> *, I... indices) {
    return Placed<N, Edges...>{values<N>(context, indices...), {context.slot(static_cast<const Edges *>(nullptr))...}};
}

template <class C, class X, class... I>
[[gnu::always_inline]] inline X placed(const C & context, const X *, I... indices) {
    return values<X>(context, indices...);
}

template <class P>
[[gnu::always_inline]] inline size_t pipeline_bytes(const typename P::ArgumentsType & arguments) {
    if constexpr (P::kOptionalStages > 0) {
        return P::vtcm_bytes(arguments, P::stages(arguments));
    } else {
        return P::vtcm_bytes(arguments);
    }
}

template <class... Rs>
struct FrameView {
    static constexpr bool kIsFrame = true;
    using RegionList = List<Rs...>;
    using StreamList = List<>;
    template <class R>
    static constexpr bool kHolds = contains<R>(RegionList{});

    runtime::Status status() const { return {}; }
    runtime::Session & session() { return *below; }
    template <class R>
    typename R::Element * get() const {
        return reinterpret_cast<typename R::Element *>(regions[index_of<R>(RegionList{})]);
    }
    StreamState * const * streams() const { return nullptr; }

    runtime::Session * below;
    uint8_t * regions[sizeof...(Rs)];
};

template <class P, class C, class... Rs>
[[gnu::always_inline]] inline runtime::Status run_pipeline(runtime::Session & session,
                                                           const typename P::ArgumentsType & arguments,
                                                           const C & context, List<Rs...>) {
    if constexpr (sizeof...(Rs) == 0) {
        if constexpr (P::kOptionalStages > 0) {
            return P::run(session, arguments, P::units(arguments), P::stages(arguments));
        } else {
            return P::run(session, arguments, P::units(arguments));
        }
    } else {
        FrameView<Rs...> view{&session, {context.template address<Rs>()...}};
        if constexpr (P::kOptionalStages > 0) {
            return P::run(view, arguments, P::units(arguments), P::stages(arguments));
        } else {
            return P::run(view, arguments, P::units(arguments));
        }
    }
}

template <class E>
struct Entry {
    static_assert(size(typename E::StreamedRegions{}) == 0, "streamed regions: not placed by a graph yet");
    using Arguments = typename E::ArgumentsType;
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Held = typename E::HeldList;
    using Named = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
    static_assert(!directs_any(Named{}, Held{}), "the direction of a held region comes from the stages that take it");
    using Edges = typename Concat<Named, typename HeldEdges<E, Held>::Type>::Type;
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors, Held>::Type;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, E::kFixedVtcmBytes);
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
    [[gnu::always_inline]] static Arguments arguments(const C & context, I... indices) {
        return placed(context, static_cast<const Arguments *>(nullptr), indices...);
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        runtime::Session session = context.session_at(leaf);
        return step_of(run_pipeline<E>(session, arguments(context, indices...), context, Held{}));
    }
    template <class C, class... I>
    static void need(const C & context, int leaf, size_t * bytes, I... indices) {
        context.need(bytes, leaf, pipeline_bytes<E>(arguments(context, indices...)));
    }
};

template <class Edge, class T>
struct EdgeTo;
template <class Port, class T>
struct EdgeTo<Reads<Port>, T> {
    using Type = Reads<T>;
};
template <class Port, class T>
struct EdgeTo<Writes<Port>, T> {
    using Type = Writes<T>;
};
template <class Port, class T>
struct EdgeTo<Updates<Port>, T> {
    using Type = Updates<T>;
};

template <class Arguments, class... Ts>
struct BoundEdges {
    static_assert(sizeof...(Ts) == 0, "a pipeline without ports takes no tensor");
    using Values = Arguments;
    using Type = List<>;
};
template <class N, class... Edges, class... Ts>
struct BoundEdges<Placed<N, Edges...>, Ts...> {
    using Values = N;
    static_assert(sizeof...(Edges) == sizeof...(Ts), "one tensor for each port of the pipeline");
    static_assert((std::is_same_v<typename EdgeTensor<Edges>::Type::Element, typename Ts::Element> && ...),
                  "a port takes a tensor of its element");
    using Type = List<typename EdgeTo<Edges, Ts>::Type...>;
};

template <class P, class V, class... Ts>
struct Entry<Bound<P, V, Ts...>> {
    static_assert(size(typename P::StreamedRegions{}) == 0, "streamed regions: not placed by a graph yet");
    using Arguments = typename P::ArgumentsType;
    using Held = typename P::HeldList;
    using Named = typename Concat<typename BoundEdges<Arguments, Ts...>::Type, typename EdgesOf<V>::Type>::Type;
    static_assert(!directs_any(Named{}, Held{}), "the direction of a held region comes from the stages that take it");
    using Edges = typename Concat<Named, typename HeldEdges<P, Held>::Type>::Type;
    using Uses = typename Concat<List<Ts...>, typename EdgesOf<V>::Tensors, Held>::Type;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;

    template <class Visitor>
    static constexpr void visit(Visitor & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, P::kFixedVtcmBytes);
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
    [[gnu::always_inline]] static Arguments arguments(const C & context, I... indices) {
        using Values = typename BoundEdges<Arguments, Ts...>::Values;
        static_assert(std::is_same_v<decltype(call(context, &V::of, indices...)), Values>,
                      "the values the pipeline reads");
        if constexpr (std::is_same_v<Values, Arguments>) {
            return call(context, &V::of, indices...);
        } else {
            return Arguments{call(context, &V::of, indices...), {context.template address<Ts>()...}};
        }
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        runtime::Session session = context.session_at(leaf);
        return step_of(run_pipeline<P>(session, arguments(context, indices...), context, Held{}));
    }
    template <class C, class... I>
    static void need(const C & context, int leaf, size_t * bytes, I... indices) {
        context.need(bytes, leaf, pipeline_bytes<P>(arguments(context, indices...)));
    }
};

template <class F>
struct Entry<Serial<F>> {
    using Arguments = decltype(parameter(&F::run));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
    using Held = List<>;
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>::Type;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, 0);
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
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        const Arguments arguments = placed(context, static_cast<const Arguments *>(nullptr), indices...);
        if constexpr (requires(runtime::Session & session) { F::run(session, arguments); }) {
            runtime::Session session = context.session_at(leaf);
            return step_of(F::run(session, arguments));
        } else {
            return step_of(F::run(arguments));
        }
    }
    template <class C, class... I>
    static void need(const C &, int, size_t *, I...) {}
};

template <class F>
struct Entry<SerialInVtcm<F>> {
    using Arguments = decltype(parameter(&F::run));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
    using Held = List<>;
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>::Type;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, F::kFixedVtcmBytes);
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
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        runtime::Session session = context.session_at(leaf);
        return step_of(F::run(session, placed(context, static_cast<const Arguments *>(nullptr), indices...)));
    }
    template <class C, class... I>
    static void need(const C & context, int leaf, size_t * bytes, I... indices) {
        context.need(bytes, leaf, F::vtcm_bytes(placed(context, static_cast<const Arguments *>(nullptr), indices...)));
    }
};

template <class C>
struct Entry<Break<C>> {
    using Arguments = decltype(parameter(&C::taken));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
    using Held = List<>;
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>::Type;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, 0);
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
    [[gnu::always_inline]] static Step run(const Context & context, int, I... indices) {
        const bool taken = C::taken(placed(context, static_cast<const Arguments *>(nullptr), indices...));
        return taken ? Flow::kBreak : Flow::kNext;
    }
    template <class Context, class... I>
    static void need(const Context &, int, size_t *, I...) {}
};

template <class... Es>
struct Entry<Sequence<Es...>> {
    using Held = typename Concat<typename Entry<Es>::Held...>::Type;
    using Uses = typename Concat<typename Entry<Es>::Uses...>::Type;
    static constexpr int kLeaves = (Entry<Es>::kLeaves + ... + 0);
    static constexpr int kLoops = (Entry<Es>::kLoops + ... + 0);
    static constexpr std::array<int, sizeof...(Es) + 1> kFirst = [] {
        std::array<int, sizeof...(Es) + 1> first{};
        size_t entry = 0;
        ((first[entry + 1] = first[entry] + Entry<Es>::kLeaves, entry++), ...);
        return first;
    }();

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        size_t entry = 0;
        ((Entry<Es>::visit(visitor, leaf + kFirst[entry]), entry++), ...);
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
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        return run_each(context, leaf, std::index_sequence_for<Es...>{}, indices...);
    }
    template <class C, class... I>
    static void need(const C & context, int leaf, size_t * bytes, I... indices) {
        need_each(context, leaf, bytes, std::index_sequence_for<Es...>{}, indices...);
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
    template <class C, size_t... kEntry, class... I>
    [[gnu::always_inline]] static Step run_each(const C & context, int leaf, std::index_sequence<kEntry...>,
                                                I... indices) {
        Step step = Flow::kNext;
        static_cast<void>(((step = Entry<Es>::run(context, leaf + kFirst[kEntry], indices...),
                            step.has_value() && *step == Flow::kNext) &&
                           ...));
        return step;
    }
    template <class C, size_t... kEntry, class... I>
    static void need_each(const C & context, int leaf, size_t * bytes, std::index_sequence<kEntry...>, I... indices) {
        (Entry<Es>::need(context, leaf + kFirst[kEntry], bytes, indices...), ...);
    }
};

template <>
struct Entry<Sequence<>> {
    using Held = List<>;
    using Uses = List<>;
    static constexpr int kLeaves = 0;
    static constexpr int kLoops = 0;

    template <class V>
    static constexpr void visit(V &, int) {}
    template <class F>
    static constexpr uint64_t live(F &, int, uint64_t after, uint64_t) {
        return after;
    }
    template <class F>
    static constexpr typename F::Uses uses(const F &, int) {
        return {};
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C &, int, I...) {
        return Flow::kNext;
    }
    template <class C, class... I>
    static void need(const C &, int, size_t *, I...) {}
};

template <class C, class N>
struct Scoped {
    const N & a;
    const C & outer;

    template <class T>
    [[gnu::always_inline]] uint8_t * address() const {
        return outer.template address<T>();
    }
    template <class Edge>
    [[gnu::always_inline]] uint8_t * slot(const Edge * edge) const {
        return outer.slot(edge);
    }
    runtime::Session session_at(int leaf) const { return outer.session_at(leaf); }
    void need(size_t * bytes, int leaf, size_t leaf_bytes) const { outer.need(bytes, leaf, leaf_bytes); }
};

template <class V, class... Es>
struct Entry<With<V, Es...>> {
    using Body = Entry<Sequence<Es...>>;
    using Edges = typename EdgesOf<V>::Type;
    using Held = typename Body::Held;
    using Uses = typename Concat<typename EdgesOf<V>::Tensors, typename Body::Uses>::Type;
    static constexpr int kLeaves = 1 + Body::kLeaves;
    static constexpr int kLoops = Body::kLoops;

    template <class Visitor>
    static constexpr void visit(Visitor & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, 0);
        Body::visit(visitor, leaf + 1);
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
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        const auto value = call(context, &V::of, indices...);
        return Body::run(Scoped<C, decltype(value)>{value, context}, leaf + 1);
    }
    template <class C, class... I>
    static void need(const C & context, int leaf, size_t * bytes, I... indices) {
        const auto value = call(context, &V::of, indices...);
        Body::need(Scoped<C, decltype(value)>{value, context}, leaf + 1, bytes);
    }
};

template <class R, class... Es>
struct Entry<Repeat<R, Es...>> {
    using Body = Entry<Sequence<Es...>>;
    using Held = typename Body::Held;
    using Uses = typename Body::Uses;
    static constexpr int kLeaves = Body::kLeaves;
    static constexpr int kLoops = 1 + Body::kLoops;
    static_assert(kLeaves > 0, "a repeated sequence has entries");
    static_assert(GraphEdges<decltype(first_parameter(&R::count))>::kSizes, "a count reads no tensor, only sizes");

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.loop(leaf, leaf + kLeaves - 1);
        Body::visit(visitor, leaf);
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
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        const int count = call(context, &R::count, indices...);
        for (int i = 0; i < count; i++) {
            const Step step = Body::run(context, leaf, indices..., i);
            if (!step) return step;
            if (*step == Flow::kBreak) break;
        }
        return Flow::kNext;
    }
    template <class C, class... I>
    static void need(const C & context, int leaf, size_t * bytes, I... indices) {
        const int count = call(context, &R::count, indices...);
        for (int i = 0; i < count; i++) Body::need(context, leaf, bytes, indices..., i);
    }
};

template <class Condition, class First, class Second>
struct EitherOf {
    using Held = typename Concat<typename First::Held, typename Second::Held>::Type;
    using Uses = typename Concat<typename Condition::Uses, typename First::Uses, typename Second::Uses>::Type;
    static constexpr int kLeaves = 1 + First::kLeaves + Second::kLeaves;
    static constexpr int kLoops = First::kLoops + Second::kLoops;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, typename Condition::Edges{}, 0);
        First::visit(visitor, leaf + 1);
        Second::visit(visitor, leaf + 1 + First::kLeaves);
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
    [[gnu::always_inline]] static Step run(const C & context, int leaf, I... indices) {
        const runtime::Result<bool> usable = Condition::usable(context, leaf, indices...);
        if (!usable) return std::unexpected(usable.error());
        if (*usable) return First::run(context, leaf + 1, indices...);
        return Second::run(context, leaf + 1 + First::kLeaves, indices...);
    }
    template <class C, class... I>
    static void need(const C & context, int leaf, size_t * bytes, I... indices) {
        First::need(context, leaf + 1, bytes, indices...);
        Second::need(context, leaf + 1 + First::kLeaves, bytes, indices...);
    }
};

template <class C>
struct ConditionAlone {
    using Arguments = decltype(parameter(&C::usable));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>::Type;

    template <class Context, class... I>
    [[gnu::always_inline]] static runtime::Result<bool> usable(const Context & context, int leaf, I... indices) {
        const Arguments arguments = placed(context, static_cast<const Arguments *>(nullptr), indices...);
        if constexpr (requires(runtime::Session & session) { C::usable(session, arguments); }) {
            runtime::Session session = context.session_at(leaf);
            return C::usable(session, arguments);
        } else {
            return C::usable(arguments);
        }
    }
};

template <class C, class E>
struct ConditionOn {
    using Edges = typename E::Edges;
    using Uses = typename E::Uses;

    template <class Context, class... I>
    [[gnu::always_inline]] static runtime::Result<bool> usable(const Context & context, int, I... indices) {
        return C::usable(E::arguments(context, indices...));
    }
};

template <class C, class First, class Second>
struct Entry<Either<C, First, Second>> : EitherOf<ConditionAlone<C>, Entry<First>, Entry<Second>> {};

template <class C, class First, class Second, class V, class... Ts>
struct Entry<Bound<Either<C, First, Second>, V, Ts...>>
    : EitherOf<ConditionOn<C, Entry<Bound<First, V, Ts...>>>, Entry<Bound<First, V, Ts...>>,
               Entry<Bound<Second, V, Ts...>>> {};

struct GraphMemory {
    std::atomic<int> in_use{0};
    runtime::GrowingArray<uint8_t> bytes;
};

template <class A, class L, class S, class TensorList>
class Graph;

template <class A, class L, class... Es, class... Ts>
class Graph<A, L, Sequence<Es...>, List<Ts...>> {
    using Root = Entry<Sequence<Es...>>;

  public:
    static constexpr int kTensors = static_cast<int>(sizeof...(Ts));
    static constexpr int kLeaves = Root::kLeaves;
    static constexpr int kLoops = Root::kLoops;
    static constexpr size_t kAlignment = 128;
    static_assert(kTensors >= 1 && kTensors <= arena::kMaximumTensors && kLeaves >= 1);

    template <class T>
    static constexpr int kIndex = index_of<T>(List<Ts...>{});
    template <class T>
    static constexpr bool kGiven = requires(const A & a) { T::address(a); };
    template <class T>
    static constexpr bool kHeld = contains<T>(typename Root::Held{});
    template <class T>
    static constexpr bool kPinned = [] {
        if constexpr (kHeld<T>) {
            return true;
        } else if constexpr (kGiven<T>) {
            return false;
        } else {
            return T::kVtcmOnly;
        }
    }();
    template <class T>
    static constexpr bool kElastic =
        requires(const A & a, size_t room) { L::bytes(a, static_cast<const T *>(nullptr), room); };

    template <class T>
    static consteval bool counted() {
        if constexpr (requires { T::kCount; }) {
            return T::kCount > 0;
        } else {
            return false;
        }
    }

    template <class T>
    [[gnu::always_inline]] static constexpr size_t bytes(const A & a, size_t room) {
        if constexpr (kGiven<T>) {
            return 0;
        } else if constexpr (kElastic<T>) {
            return round_up(L::bytes(a, static_cast<const T *>(nullptr), room), kAlignment);
        } else if constexpr (requires { T::bytes(a); }) {
            static_assert(!counted<T>(), "a size in the type or from the arguments");
            return round_up(T::bytes(a), kAlignment);
        } else if constexpr (counted<T>()) {
            return round_up(T::kCount * sizeof(typename T::Element), kAlignment);
        } else {
            return round_up(L::bytes(a, static_cast<const T *>(nullptr)), kAlignment);
        }
    }

    struct Collected {
        std::array<uint64_t, kLeaves> reads;
        std::array<uint64_t, kLeaves> writes;
        std::array<uint64_t, kLeaves> defines;
        std::array<size_t, kLeaves> step_bytes;
        std::array<int, kLoops + 1> begins;
        std::array<int, kLoops + 1> ends;
        int loops;
    };

    struct Collector {
        Collected collected;

        template <class Edge>
        constexpr void edge(int leaf) {
            using T = typename EdgeTensor<Edge>::Type;
            static_assert(kIndex<T> >= 0);
            const uint64_t bit = uint64_t{1} << kIndex<T>;
            if (EdgeTensor<Edge>::kReads) collected.reads[leaf] |= bit;
            if (EdgeTensor<Edge>::kWrites) collected.writes[leaf] |= bit;
            if (EdgeTensor<Edge>::kWrites && !EdgeTensor<Edge>::kReads) collected.defines[leaf] |= bit;
        }
        template <class... Edges>
        constexpr void leaf(int leaf, List<Edges...>, size_t step_bytes) {
            (edge<Edges>(leaf), ...);
            collected.step_bytes[leaf] = step_bytes;
        }
        constexpr void loop(int begin, int end) {
            collected.begins[collected.loops] = begin;
            collected.ends[collected.loops] = end;
            collected.loops++;
        }
    };

    static constexpr Collected kCollected = [] {
        Collector collector{};
        Root::visit(collector, 0);
        return collector.collected;
    }();

    static constexpr uint64_t kAll = kTensors == 64 ? ~uint64_t{0} : (uint64_t{1} << kTensors) - 1;
    static constexpr uint64_t kGivenSet = ((kGiven<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kHeldSet = ((kHeld<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kPinnedSet = ((kPinned<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kElasticSet = ((kElastic<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static_assert((kGivenSet & kHeldSet) == 0, "a held region is placed by the graph");
    static_assert((kElasticSet & ~kHeldSet) == 0, "only a held region takes the room that is left");

    struct Flow {
        using Uses = std::array<int, kTensors>;
        std::array<uint64_t, kLeaves> in_use;
        uint64_t before;

        static constexpr Uses sum(Uses a, const Uses & b) {
            for (int t = 0; t < kTensors; t++) a[t] += b[t];
            return a;
        }
        static constexpr Uses most(Uses a, const Uses & b) {
            for (int t = 0; t < kTensors; t++) a[t] = a[t] > b[t] ? a[t] : b[t];
            return a;
        }
        static constexpr Uses times(Uses a, int count) {
            for (int t = 0; t < kTensors; t++) a[t] *= count;
            return a;
        }
        template <class R>
        static constexpr int planned_count() {
            if constexpr (requires { R::count(L::planned()); }) {
                return R::count(L::planned());
            } else {
                return 1;
            }
        }
        constexpr Uses uses(int leaf) const {
            Uses uses{};
            for (int t = 0; t < kTensors; t++) {
                uses[t] = arena::member(kCollected.reads[leaf] | kCollected.writes[leaf], t) ? 1 : 0;
            }
            return uses;
        }

        template <class... Edges>
        static constexpr uint64_t tensors(List<Edges...>) {
            return ((EdgeTensor<Edges>::kSized ? 0 : uint64_t{1} << kIndex<typename EdgeTensor<Edges>::Type>) | ... |
                    uint64_t{0});
        }
        constexpr uint64_t leaf(int leaf, uint64_t after) {
            const uint64_t written_anew = kCollected.defines[leaf] & ~kCollected.reads[leaf];
            const uint64_t at = (after & ~written_anew) | kCollected.reads[leaf];
            in_use[leaf] |= at | after | kCollected.writes[leaf];
            return at;
        }
        constexpr void carry(int first, int last, uint64_t carried) {
            for (int leaf = first; leaf <= last; leaf++) in_use[leaf] |= carried;
        }
    };

    static constexpr Flow kFlow = [] {
        Flow flow{};
        flow.before = Root::live(flow, 0, 0, 0);
        return flow;
    }();

    static constexpr arena::Lives<kTensors, kLeaves> kLives = [] {
        arena::Lives<kTensors, kLeaves> lives{};
        const A planned = L::planned();
        lives.bytes = {bytes<Ts>(planned, 0)...};
        lives.step_bytes = kCollected.step_bytes;
        lives.uses = Root::uses(kFlow, 0);
        for (int t = 0; t < kTensors; t++) {
            int from = -1;
            for (int leaf = 0; leaf < kLeaves; leaf++) {
                if (!arena::member(kCollected.reads[leaf] | kCollected.writes[leaf], t)) continue;
                if (from < 0) from = leaf;
            }
            for (int loop = 0; loop < kCollected.loops; loop++) {
                if (kCollected.begins[loop] <= from && from <= kCollected.ends[loop] &&
                    kCollected.begins[loop] < from) {
                    from = kCollected.begins[loop];
                    loop = -1;
                }
            }
            for (int leaf = from < 0 ? kLeaves : from; leaf < kLeaves; leaf++) {
                if (arena::member(kFlow.in_use[leaf], t)) arena::use(lives, t, leaf, leaf);
            }
        }
        return lives;
    }();

    struct Classes {
        std::array<int, kLeaves> of;
        std::array<uint64_t, kLeaves> sets;
        int count;
    };
    static constexpr Classes kClasses = [] {
        Classes classes{};
        for (int leaf = 0; leaf < kLeaves; leaf++) {
            const uint64_t set = kLives.in_use[leaf] & ~kGivenSet;
            int k = 0;
            while (k < classes.count && classes.sets[k] != set) k++;
            if (k == classes.count) classes.sets[classes.count++] = set;
            classes.of[leaf] = k;
        }
        return classes;
    }();
    static constexpr int kClassCount = kClasses.count;

    static constexpr arena::Overlaps<kTensors> kOverlaps = arena::overlaps(kLives);
    static constexpr uint64_t kOptionalSet = kAll & ~kGivenSet & ~kPinnedSet;
    static constexpr uint64_t kVtcmSet = arena::chosen(kLives, kPinnedSet, kOptionalSet, kElasticSet, kVtcmBytes);
    static constexpr arena::Tiers kTiers{kPinnedSet & ~kElasticSet, kOptionalSet & ~kVtcmSet, kElasticSet};
    static constexpr arena::Plan<kTensors> kVtcmPlan = arena::plan(kLives, kOverlaps, kAll & ~kGivenSet, kTiers);
    static constexpr arena::Plan<kTensors> kDdrPlan = arena::plan(kLives, kOverlaps, kOptionalSet, arena::Tiers{});
    static constexpr arena::Firm kFirm{arena::steps(kVtcmPlan), kOverlaps.with.data(), kPinnedSet, kElasticSet};
    static constexpr arena::Steps kDdrSteps = arena::steps(kDdrPlan);
    static constexpr std::array<size_t, kClassCount> kNoNeeds{};

    template <int kTensor>
    static constexpr size_t kShare = [] {
        size_t share = 0;
        for (int t = 0; t < kTensors; t++) {
            if (arena::member(kElasticSet & kOverlaps.with[kTensor], t)) share++;
        }
        return share;
    }();

    static runtime::Status run(runtime::Session & session, const A & a) {
        static_assert((kFlow.before & ~(kGivenSet | kHeldSet)) == 0,
                      "an entry reads the tensors that earlier entries wrote");
        static_assert(elastic_together(), "the regions that share the room left are in use over the same entries");
        static_assert(elastic_above(), "the regions that take the room left lie above the tensors they overlap");
        static_assert(arena::fits(kLives, arena::plan(kLives, kOverlaps, kPinnedSet, kTiers), kPinnedSet, kVtcmBytes),
                      "the tensors that must be in VTCM fit it at the planned sizes");

        GraphMemory * kept = session.state<GraphMemory>();
        if (kept == nullptr) return std::unexpected(runtime::Error::kNoMemory);
        const runtime::ExclusiveUse use(kept->in_use);
        if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

        const uintptr_t top =
            (reinterpret_cast<uintptr_t>(session.vtcm()) + session.vtcm_bytes()) / kRegionAlignment * kRegionAlignment;
        const size_t total = top - reinterpret_cast<uintptr_t>(session.vtcm());
        uint8_t * bases[kTensors] = {};
        size_t sizes[kTensors] = {};
        uint32_t room[kClassCount] = {};
        const Context context{a, &session, bases, sizes, room};
        (given<Ts>(a, bases), ...);

        size_t needs[kClassCount] = {};
        size_t extents[kClassCount] = {};
        Placement before{};
        bool planned = place_as_planned(a, kNoNeeds.data(), nullptr, total, before, extents);
        if (!(planned ? settle_as_planned(a, *kept, top, before, bases, sizes)
                      : place_by_fit(a, *kept, top, total, needs, nullptr, before, extents, bases, sizes))) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
        Root::need(context, 0, needs);
        Placement placement{};
        planned = planned && place_again_as_planned(a, needs, before, total, placement, extents);
        if (!(planned ? kElasticSet == 0 || settle_as_planned(a, *kept, top, placement, bases, sizes)
                      : place_by_fit(a, *kept, top, total, needs, &before, placement, extents, bases, sizes))) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
        for (int k = 0; k < kClassCount; k++) room[k] = static_cast<uint32_t>(total - extents[k]);

        const Step step = Root::run(context, 0);
        if (!step) return std::unexpected(step.error());
        return {};
    }

  private:
    struct Placement {
        std::array<size_t, kTensors> begin;
        std::array<size_t, kTensors> end;
        std::array<size_t, kTensors> room;
        uint64_t in_vtcm;
    };

    struct Arena {
        std::array<size_t, kTensors> begin;
        std::array<size_t, kTensors> end;
        size_t bytes;
    };

    struct Context {
        const A & a;
        runtime::Session * session;
        uint8_t * const * bases;
        const size_t * sizes;
        const uint32_t * room;

        template <class T>
        [[gnu::always_inline]] uint8_t * address() const {
            static_assert(kIndex<T> >= 0);
            return bases[kIndex<T>];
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
        template <class R>
        [[gnu::always_inline]] uint8_t * slot(const Sized<R> *) const {
            static_assert(kIndex<R> >= 0);
            return reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(sizes[kIndex<R>]));
        }
        runtime::Session session_at(int leaf) const { return session->with_vtcm_bytes(room[kClasses.of[leaf]]); }
        void need(size_t * bytes, int leaf, size_t leaf_bytes) const {
            if (leaf_bytes > bytes[kClasses.of[leaf]]) bytes[kClasses.of[leaf]] = leaf_bytes;
        }
    };

    static consteval bool elastic_together() {
        for (int a = 0; a < kTensors; a++) {
            for (int b = 0; b < kTensors; b++) {
                if (!arena::member(kElasticSet, a) || !arena::member(kElasticSet, b)) continue;
                if (!arena::member(kOverlaps.with[a], b)) continue;
                for (int leaf = 0; leaf < kLeaves; leaf++) {
                    if (arena::member(kLives.in_use[leaf], a) != arena::member(kLives.in_use[leaf], b)) return false;
                }
            }
        }
        return true;
    }

    template <class T>
    [[gnu::always_inline]] static void given(const A & a, uint8_t ** bases) {
        if constexpr (kGiven<T>) {
            bases[kIndex<T>] = const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(T::address(a)));
        }
    }

    static consteval bool elastic_above() {
        for (int t = 0; t < kTensors; t++) {
            if (!arena::member(kElasticSet, t) && (kVtcmPlan.below[t] & kElasticSet) != 0) return false;
        }
        return true;
    }

    template <int kTensor, size_t... kClass>
    [[gnu::always_inline]] static size_t most_need(const size_t * needs, std::index_sequence<kClass...>) {
        size_t most = 0;
        ((most = arena::member(kClasses.sets[kClass], kTensor) && needs[kClass] > most ? needs[kClass] : most), ...);
        return most;
    }

    template <int kElasticTensor>
    [[gnu::always_inline]] static void keep_free(const A & a, const size_t * needs, size_t & most, size_t & least) {
        const size_t need = most_need<kElasticTensor>(needs, std::make_index_sequence<kClassCount>{});
        if (need > most) most = need;
        least += bytes<typename At<kElasticTensor, List<Ts...>>::Type>(a, 0);
    }

    template <int kTensor, size_t... kOther>
    [[gnu::always_inline]] static size_t kept_free(const A & a, const size_t * needs, std::index_sequence<kOther...>) {
        constexpr uint64_t kAbove = kElasticSet & kOverlaps.with[kTensor];
        size_t most = most_need<kTensor>(needs, std::make_index_sequence<kClassCount>{});
        size_t least = 0;
        ((arena::member(kAbove, kOther) ? keep_free<static_cast<int>(kOther)>(a, needs, most, least) : void()), ...);
        return most + least;
    }

    template <uint64_t kBelow, size_t... kOther>
    [[gnu::always_inline]] static size_t end_below(const std::array<size_t, kTensors> & ends,
                                                   std::index_sequence<kOther...>) {
        size_t highest = 0;
        ((highest = arena::member(kBelow, kOther) && ends[kOther] > highest ? ends[kOther] : highest), ...);
        return highest;
    }

    template <int kTensor>
    [[gnu::always_inline]] static void place_elastic(const A & a, const size_t * needs, const Placement * before,
                                                     size_t total, Placement & at) {
        using T = typename At<kTensor, List<Ts...>>::Type;
        if constexpr (kElastic<T>) {
            constexpr uint64_t kBelow = kVtcmPlan.below[kTensor];
            constexpr auto kOthers = std::make_index_sequence<kTensors>{};
            const size_t taken = end_below<kBelow & ~kElasticSet>(at.end, kOthers) +
                                 most_need<kTensor>(needs, std::make_index_sequence<kClassCount>{});
            size_t each = total > taken ? (total - taken) / kShare<kTensor> / kAlignment * kAlignment : 0;
            if (before != nullptr && each > before->room[kTensor]) each = before->room[kTensor];
            at.room[kTensor] = each;
            at.begin[kTensor] = end_below<kBelow>(at.end, kOthers);
            at.end[kTensor] = at.begin[kTensor] + bytes<T>(a, each);
            at.in_vtcm |= uint64_t{1} << kTensor;
        }
    }

    template <int kTensor>
    [[gnu::always_inline]] static bool place_planned_tensor(const A & a, const size_t * needs, const Placement * before,
                                                            size_t total, Placement & at) {
        using T = typename At<kTensor, List<Ts...>>::Type;
        if constexpr (kElastic<T>) {
            place_elastic<kTensor>(a, needs, before, total, at);
            return true;
        } else {
            constexpr auto kOthers = std::make_index_sequence<kTensors>{};
            const size_t begin = end_below<kVtcmPlan.below[kTensor]>(at.end, kOthers);
            const size_t end = begin + bytes<T>(a, 0);
            const bool kept = kPinned<T> || end + kept_free<kTensor>(a, needs, kOthers) <= total;
            if constexpr (arena::member(kVtcmSet, kTensor)) {
                at.begin[kTensor] = begin;
                at.end[kTensor] = end;
                return kept;
            } else {
                return !kept;
            }
        }
    }

    template <size_t... kStep>
    [[gnu::always_inline]] static bool place_planned_each(const A & a, const size_t * needs, const Placement * before,
                                                          size_t total, Placement & at, std::index_sequence<kStep...>) {
        bool planned = true;
        ((planned = place_planned_tensor<kVtcmPlan.order[kStep]>(a, needs, before, total, at) && planned), ...);
        return planned;
    }

    template <size_t... kClass>
    [[gnu::always_inline]] static bool extents_fit(const size_t * needs, size_t total, const Placement & at,
                                                   size_t * extents, std::index_sequence<kClass...>) {
        ((extents[kClass] = end_below<kClasses.sets[kClass]>(at.end, std::make_index_sequence<kTensors>{})), ...);
        bool fit = true;
        ((fit = fit && extents[kClass] + needs[kClass] <= total), ...);
        return fit;
    }

    [[gnu::always_inline]] static bool place_as_planned(const A & a, const size_t * needs, const Placement * before,
                                                        size_t total, Placement & at, size_t * extents) {
        at.in_vtcm = kVtcmSet;
        const bool planned =
            place_planned_each(a, needs, before, total, at, std::make_index_sequence<kVtcmPlan.count>{});
        return extents_fit(needs, total, at, extents, std::make_index_sequence<kClassCount>{}) && planned;
    }

    [[gnu::always_inline]] static bool place_again_as_planned(const A & a, const size_t * needs,
                                                              const Placement & before, size_t total, Placement & at,
                                                              size_t * extents) {
        if constexpr (kElasticSet == 0) {
            bool fit = true;
            for (int k = 0; k < kClassCount; k++) fit = fit && extents[k] + needs[k] <= total;
            return fit;
        } else {
            return place_as_planned(a, needs, &before, total, at, extents);
        }
    }

    template <int kTensor>
    [[gnu::always_inline]] static void place_planned_outside(const A & a, Arena & at) {
        using T = typename At<kTensor, List<Ts...>>::Type;
        if constexpr (!arena::member(kVtcmSet, kTensor)) {
            at.begin[kTensor] =
                end_below<kDdrPlan.below[kTensor] & ~kVtcmSet>(at.end, std::make_index_sequence<kTensors>{});
            at.end[kTensor] = at.begin[kTensor] + bytes<T>(a, 0);
            if (at.end[kTensor] > at.bytes) at.bytes = at.end[kTensor];
        }
    }

    template <size_t... kStep>
    [[gnu::always_inline]] static void place_planned_outside_each(const A & a, Arena & at,
                                                                  std::index_sequence<kStep...>) {
        (place_planned_outside<kDdrPlan.order[kStep]>(a, at), ...);
    }

    template <class T>
    [[gnu::always_inline]] static void locate_planned(const Placement & placement, const Arena & outside, uintptr_t top,
                                                      uint8_t * memory, uint8_t ** bases, size_t * sizes) {
        constexpr int kTensor = kIndex<T>;
        if constexpr (kGiven<T>) {
            return;
        } else if constexpr (arena::member(kVtcmSet, kTensor)) {
            bases[kTensor] = reinterpret_cast<uint8_t *>(top - placement.end[kTensor]);
            sizes[kTensor] = placement.end[kTensor] - placement.begin[kTensor];
        } else {
            bases[kTensor] = memory + outside.begin[kTensor];
            sizes[kTensor] = outside.end[kTensor] - outside.begin[kTensor];
        }
    }

    [[gnu::always_inline]] static bool settle_as_planned(const A & a, GraphMemory & kept, uintptr_t top,
                                                         const Placement & placement, uint8_t ** bases,
                                                         size_t * sizes) {
        Arena outside{};
        place_planned_outside_each(a, outside, std::make_index_sequence<kDdrPlan.count>{});
        uint8_t * memory = nullptr;
        if (outside.bytes > 0) {
            memory = kept.bytes.reserve(outside.bytes);
            if (memory == nullptr) return false;
        }
        (locate_planned<Ts>(placement, outside, top, memory, bases, sizes), ...);
        return true;
    }

    template <size_t... kStep>
    [[gnu::always_inline]] static void place_elastic_each(const A & a, const size_t * needs, const Placement * before,
                                                          size_t total, Placement & at, std::index_sequence<kStep...>) {
        (place_elastic<kVtcmPlan.order[kStep]>(a, needs, before, total, at), ...);
    }

    [[gnu::noinline, gnu::cold]] static bool place_by_fit(const A & a, GraphMemory & kept, uintptr_t top, size_t total,
                                                          const size_t * needs, const Placement * before,
                                                          Placement & at, size_t * extents, uint8_t ** bases,
                                                          size_t * sizes) {
        const size_t tensor_bytes[kTensors] = {bytes<Ts>(a, 0)...};
        size_t tensor_needs[kTensors] = {};
        arena::spread_needs(kClasses.sets.data(), needs, kClassCount, tensor_needs);
        at = {};
        at.in_vtcm = arena::place_firm(kFirm, tensor_bytes, tensor_needs, total, at.begin.data(), at.end.data());
        place_elastic_each(a, needs, before, total, at, std::make_index_sequence<kVtcmPlan.count>{});
        if (!arena::extents_fit(kClasses.sets.data(), needs, kClassCount, at.end.data(), total, extents)) return false;
        Arena outside{};
        outside.bytes =
            arena::place_outside(kDdrSteps, at.in_vtcm, tensor_bytes, outside.begin.data(), outside.end.data());
        uint8_t * memory = nullptr;
        if (outside.bytes > 0) {
            memory = kept.bytes.reserve(outside.bytes);
            if (memory == nullptr) return false;
        }
        arena::locate(kAll & ~kGivenSet, at.in_vtcm, {at.begin.data(), at.end.data()},
                      {outside.begin.data(), outside.end.data()}, top, memory, bases, sizes);
        return true;
    }
};

template <class A, class L, class S>
struct GraphOf;
template <class A, class L, class... Es>
struct GraphOf<A, L, Sequence<Es...>> {
    using Type =
        Graph<A, L, Sequence<Es...>, typename Deduplicate<List<>, typename Entry<Sequence<Es...>>::Uses>::Type>;
};

}

template <class A, class L, class S>
using Graph = typename detail::GraphOf<A, L, S>::Type;

}
