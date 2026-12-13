#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>

#include "dsp/runtime/heap.h"
#include "dsp/runtime/measurement.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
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

enum class Memory : uint8_t {
    kChosen,
    kVtcm,
    kDdr,
};

template <class T, Memory kMemoryValue = Memory::kChosen>
struct Tensor {
    using Element = T;
    static constexpr Memory kMemory = kMemoryValue;
};

template <class Arguments, class Nodes, class Policy>
class Dataflow;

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

struct PagedPort {};

template <class A, class... Edges>
struct Placed : A {
    uint8_t * addresses[sizeof...(Edges) > 0 ? sizeof...(Edges) : 1];

    struct NoPlacement {};
    static constexpr bool kTracksPlacement =
        (std::is_base_of_v<PagedPort, typename detail::EdgeTensor<Edges>::Type> || ...);
    [[no_unique_address]] std::conditional_t<kTracksPlacement, uint64_t, NoPlacement> resident{};

    template <class T>
        requires(std::is_base_of_v<PagedPort, T> &&
                 detail::contains<T>(detail::List<typename detail::EdgeTensor<Edges>::Type...>{}))
    [[gnu::always_inline]] bool in_vtcm() const {
        constexpr int index = detail::index_of<T>(detail::List<typename detail::EdgeTensor<Edges>::Type...>{});
        return arena::member(resident, index);
    }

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

template <class V, class... Entries>
struct With {};

template <class P, class V, class... Ts>
struct Bound {};

template <class W>
struct StreamFeed {
    typename W::Source source;
    int segments;
};

template <class W, class V>
struct Start {};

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

void type_name_not_found();

template <class T>
consteval std::string_view raw_name() {
    constexpr std::string_view kMarker = "[T = ";
    const std::string_view whole = __PRETTY_FUNCTION__;
    const size_t marker = whole.find(kMarker);
    if (marker == std::string_view::npos || whole.back() != ']') type_name_not_found();
    const size_t begin = marker + kMarker.size();
    return whole.substr(begin, whole.size() - 1 - begin);
}

constexpr bool name_character(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

template <class N>
constexpr void put_text(N & names, std::string_view text) {
    for (const char c : text) names.put(c);
}

template <class N>
constexpr void put_name(N & names, std::string_view raw, bool arguments) {
    constexpr std::string_view kAnonymous = "(anonymous namespace)::";
    size_t at = 0;
    char last = 0;
    while (at < raw.size()) {
        if (raw.substr(at).starts_with(kAnonymous)) {
            at += kAnonymous.size();
            continue;
        }
        const char c = raw[at];
        if (c == '<' && !arguments) return;
        if (name_character(c) && !(c >= '0' && c <= '9')) {
            size_t end = at;
            while (end < raw.size() && name_character(raw[end])) end++;
            if (c >= 'a' && c <= 'z' && raw.substr(end).starts_with("::")) {
                at = end + 2;
                continue;
            }
            for (; at < end; at++) names.put(raw[at]);
            last = raw[end - 1];
            continue;
        }
        if (c != ' ' || last != ',') {
            names.put(c);
            last = c;
        }
        at++;
    }
}

template <class T, class N>
constexpr void put_type(N & names) {
    put_name(names, raw_name<T>(), true);
}

template <class N, class... Ts>
constexpr void put_tensors(N & names, List<Ts...>) {
    if constexpr (sizeof...(Ts) > 0) {
        names.put('(');
        bool first = true;
        ((first ? void() : names.put(','), first = false, put_type<Ts>(names)), ...);
        names.put(')');
    }
}

template <class P>
struct FirstStage;
template <class Arguments, class Primitive, class... Options, class... Stages, class DriverOrder, class WorkerOrder>
struct FirstStage<Pipeline<Arguments, Chain<Stage<Primitive, Options...>, Stages...>, DriverOrder, WorkerOrder>> {
    using Type = Primitive;
};
template <class P, class U>
struct FirstStage<Counted<P, U>> : FirstStage<P> {};
template <class Arguments, class Nodes, class Policy>
struct FirstStage<Dataflow<Arguments, Nodes, Policy>> {
    using Type = typename Dataflow<Arguments, Nodes, Policy>::First;
};

template <class P, class N>
constexpr void put_pipeline(N & names) {
    put_name(names, raw_name<typename FirstStage<P>::Type>(), false);
}

struct NameCount {
    int nodes = 0;
    int bytes = 0;

    constexpr void open(int, int, bool) { nodes++; }
    constexpr void put(char) { bytes++; }
    constexpr void close(int) {}
};

template <int kNodes, int kBytes>
struct NameTable {
    std::array<runtime::NodeName, kNodes> nodes{};
    std::array<char, kBytes> text{};
    int bytes = 0;

    constexpr void open(int node, int parent, bool repeat) { nodes[node] = {parent, bytes, 0, 1, repeat}; }
    constexpr void put(char c) { text[bytes++] = c; }
    constexpr void close(int node) { nodes[node].label_bytes = bytes - nodes[node].label; }
    constexpr bool same_label(int a, int b) const {
        if (nodes[a].label_bytes != nodes[b].label_bytes) return false;
        for (int k = 0; k < nodes[a].label_bytes; k++) {
            if (text[nodes[a].label + k] != text[nodes[b].label + k]) return false;
        }
        return true;
    }
};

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

template <class C, class A, class... Ts>
[[gnu::always_inline]] inline void track_placement(const C & context, A & a, List<Ts...>) {
    if constexpr (A::kTracksPlacement) {
        static_assert(sizeof...(Ts) <= 64);
        int index = 0;
        ((a.resident |= uint64_t{context.template in_vtcm<Ts>()} << index++), ...);
    }
}

template <class C, class N, class... Edges, class... I>
[[gnu::always_inline]] inline Placed<N, Edges...> placed(const C & context, const Placed<N, Edges...> *, I... indices) {
    Placed<N, Edges...> result{values<N>(context, indices...), {context.slot(static_cast<const Edges *>(nullptr))...}};
    track_placement(context, result, List<typename EdgeTensor<Edges>::Type...>{});
    return result;
}

template <class C, class X, class... I>
[[gnu::always_inline]] inline X placed(const C & context, const X *, I... indices) {
    return values<X>(context, indices...);
}

template <class P, int kLeaf, class C>
[[gnu::always_inline]] inline size_t pipeline_bytes(const typename P::ArgumentsType & arguments, const C & context) {
    if constexpr (P::kOptionalStages > 0) {
        return P::vtcm_bytes(arguments, P::stages(arguments));
    } else if constexpr (requires { typename P::PlanProvider; }) {
        return P::vtcm_bytes(arguments, context.template vtcm_budget<kLeaf>());
    } else {
        return P::vtcm_bytes(arguments);
    }
}

struct NoStreams {};

template <class Rs, class Ws>
struct FrameView;
template <class... Rs, class... Ws>
struct FrameView<List<Rs...>, List<Ws...>> {
    static_assert(sizeof...(Ws) <= kMaximumFrameStreams);
    static constexpr bool kIsFrame = true;
    using RegionList = List<Rs..., Ws...>;
    using StreamList = List<Ws...>;
    template <class R>
    static constexpr bool kHolds = contains<R>(RegionList{});

    runtime::Status status() const { return {}; }
    runtime::Session & session() { return *below; }
    template <class R>
    typename R::Element * get() const {
        return reinterpret_cast<typename R::Element *>(regions[index_of<R>(List<Rs...>{})]);
    }
    StreamState * const * streams() const { return states.data(); }

    runtime::Session * below;
    uint8_t * regions[sizeof...(Rs) > 0 ? sizeof...(Rs) : 1];
    [[no_unique_address]] std::conditional_t<(sizeof...(Ws) > 0), std::array<StreamState *, sizeof...(Ws)>, NoStreams>
        states;
};

template <class Streamed, class C>
using FrameStreams = typename Deduplicate<List<>, typename Concat<Streamed, typename C::Refilled>::Type>::Type;

template <class P, class C, class... Rs, class... Ws>
[[gnu::always_inline]] inline runtime::Status run_pipeline(runtime::Session & session,
                                                           const typename P::ArgumentsType & arguments,
                                                           const C & context, List<Rs...>, List<Ws...>) {
    if constexpr (sizeof...(Rs) + sizeof...(Ws) == 0 || requires { typename P::PlanProvider; }) {
        if constexpr (P::kOptionalStages > 0) {
            return P::run(session, arguments, P::units(arguments), P::stages(arguments));
        } else {
            return P::run(session, arguments, P::units(arguments));
        }
    } else {
        FrameView<List<Rs...>, List<Ws...>> view{
            &session, {context.template address<Rs>()...}, {&context.template stream<Ws>()...}};
        if constexpr (P::kOptionalStages > 0) {
            return P::run(view, arguments, P::units(arguments), P::stages(arguments));
        } else {
            return P::run(view, arguments, P::units(arguments));
        }
    }
}

template <class E>
struct Entry {
    using Arguments = typename E::ArgumentsType;
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Streamed = typename E::StreamedRegions;
    using Held = typename Concat<typename E::HeldList, Streamed>::Type;
    using Named = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
    static_assert(!directs_any(Named{}, Held{}), "the direction of a held region comes from the stages that take it");
    using Edges = typename Concat<Named, typename HeldEdges<E, Held>::Type>::Type;
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors, Held>::Type;
    static constexpr int kLeaves = 1;
    static constexpr int kLoops = 0;
    static constexpr int kNodes = 1;
    static constexpr bool kFixedNeeds = E::kVtcmBytesFixed;

    template <class V>
    static constexpr void visit(V & visitor, int leaf) {
        visitor.leaf(leaf, Edges{}, E::kFixedVtcmBytes);
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        put_pipeline<E>(names);
        put_tensors(names, typename PlacedEdges<Arguments>::Tensors{});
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
    [[gnu::always_inline]] static Arguments arguments(const C & context, I... indices) {
        return placed(context, static_cast<const Arguments *>(nullptr), indices...);
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        runtime::Session & session = context.session_at(leaf);
        const Step step = step_of(run_pipeline<E>(session, arguments(context, indices...), context,
                                                  typename E::HeldList{}, FrameStreams<Streamed, C>{}));
        context.marks().end(node);
        return step;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C & context, size_t * bytes, I... indices) {
        if constexpr (kFixedNeeds) {
            context.template need<kLeaf>(bytes, E::kFixedVtcmBytes);
        } else {
            context.template need<kLeaf>(bytes, pipeline_bytes<E, kLeaf>(arguments(context, indices...), context));
        }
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
    using Arguments = typename P::ArgumentsType;
    using Streamed = typename P::StreamedRegions;
    using Held = typename Concat<typename P::HeldList, Streamed>::Type;
    using Named = typename Concat<typename BoundEdges<Arguments, Ts...>::Type, typename EdgesOf<V>::Type>::Type;
    static_assert(!directs_any(Named{}, Held{}), "the direction of a held region comes from the stages that take it");
    using Edges = typename Concat<Named, typename HeldEdges<P, Held>::Type>::Type;
    using Uses = typename Concat<List<Ts...>, typename EdgesOf<V>::Tensors, Held>::Type;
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
    static constexpr void label(N & names) {
        put_type<V>(names);
        put_tensors(names, List<Ts...>{});
    }
    template <class N>
    static constexpr void name(N & names, int node, int parent) {
        names.open(node, parent, false);
        label(names);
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
    [[gnu::always_inline]] static Arguments arguments(const C & context, I... indices) {
        using Values = typename BoundEdges<Arguments, Ts...>::Values;
        static_assert(std::is_same_v<decltype(call(context, &V::of, indices...)), Values>,
                      "the values the pipeline reads");
        if constexpr (std::is_same_v<Values, Arguments>) {
            return call(context, &V::of, indices...);
        } else {
            Arguments result{call(context, &V::of, indices...), {context.template address<Ts>()...}};
            track_placement(context, result, List<Ts...>{});
            return result;
        }
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Step run(const C & context, int leaf, int node, I... indices) {
        context.marks().begin(node);
        runtime::Session & session = context.session_at(leaf);
        const Step step = step_of(run_pipeline<P>(session, arguments(context, indices...), context,
                                                  typename P::HeldList{}, FrameStreams<Streamed, C>{}));
        context.marks().end(node);
        return step;
    }
    template <int kLeaf, class C, class... I>
    static void need(const C & context, size_t * bytes, I... indices) {
        if constexpr (kFixedNeeds) {
            context.template need<kLeaf>(bytes, P::kFixedVtcmBytes);
        } else {
            context.template need<kLeaf>(bytes, pipeline_bytes<P, kLeaf>(arguments(context, indices...), context));
        }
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
            const Step step = step_of(F::run(arguments));
            context.marks().end(node);
            return step;
        }
    }
    template <int kLeaf, class C, class... I>
    static void need(const C &, size_t *, I...) {}
};

template <class W, class V>
struct Entry<Start<W, V>> {
    static_assert(IsStream<W>::value, "a stream starts");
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
        static_assert(std::is_same_v<decltype(call(context, &V::of, indices...)), StreamFeed<W>>,
                      "the feed of the stream");
        context.marks().begin(node);
        runtime::Session & session = context.session_at(leaf);
        context.template start<W>(session, call(context, &V::of, indices...));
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
    using Edges = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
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

template <class C, class N, class Ws = typename C::Refilled>
struct Scoped {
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
    void start(runtime::Session & session, const StreamFeed<W> & feed) const {
        outer.template start<W>(session, feed);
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
    bool covered(const size_t * bytes) const {
        return outer.template covered<kFirst, kCount>(bytes);
    }
};

template <class... Es>
struct Entry<Sequence<Es...>> {
    using Held = typename Concat<typename Entry<Es>::Held...>::Type;
    using Uses = typename Concat<typename Entry<Es>::Uses...>::Type;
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
    template <size_t kEntry, class W, class V, size_t kAt>
    struct StartedBefore<kEntry, Start<W, V>, kAt> {
        using Type = std::conditional_t<(kAt < kEntry && used_from<W>(kEntry, std::index_sequence_for<Es...>{})),
                                        List<W>, List<>>;
    };
    template <size_t kEntry, size_t... kAt>
    static auto refilled_at(std::index_sequence<kAt...>) ->
        typename Concat<typename StartedBefore<kEntry, Es, kAt>::Type...>::Type;
    template <size_t kEntry>
    using RefilledAt = decltype(refilled_at<kEntry>(std::index_sequence_for<Es...>{}));

    template <class E, class Ws, class C, class... I>
    [[gnu::always_inline]] static Step run_entry(const C & context, int leaf, int node, I... indices) {
        if constexpr (size(Ws{}) == 0) {
            return Entry<E>::run(context, leaf, node, indices...);
        } else {
            using Refilled = typename Deduplicate<List<>, typename Concat<typename C::Refilled, Ws>::Type>::Type;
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
    using Uses = typename Concat<typename EdgesOf<V>::Tensors, typename Body::Uses>::Type;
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
        if constexpr (kFixedNeeds) {
            if (context.template covered<kLeaf + 1, Body::kLeaves>(bytes)) return;
        }
        const auto value = call(context, &V::of, indices...);
        Body::template need<kLeaf + 1>(Scoped<C, decltype(value)>{value, context}, bytes);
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
    static_assert(GraphEdges<decltype(first_parameter(&R::count))>::kSizes, "a count reads no tensor, only sizes");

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
    using Held = typename Concat<typename First::Held, typename Second::Held>::Type;
    using Uses = typename Concat<typename Condition::Uses, typename First::Uses, typename Second::Uses>::Type;
    static constexpr int kLeaves = 1 + First::kLeaves + Second::kLeaves;
    static constexpr int kLoops = First::kLoops + Second::kLoops;
    static constexpr int kNodes = 1 + First::kNodes + Second::kNodes;
    static constexpr bool kFixedNeeds = First::kFixedNeeds && Second::kFixedNeeds;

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
        First::template need<kLeaf + 1>(context, bytes, indices...);
        Second::template need<kLeaf + 1 + First::kLeaves>(context, bytes, indices...);
    }
};

template <class C>
struct ConditionAlone {
    using Arguments = decltype(parameter(&C::usable));
    using Computed = ValueEdges<typename PlacedEdges<Arguments>::Values>;
    using Edges = typename Concat<typename PlacedEdges<Arguments>::Type, typename Computed::Type>::Type;
    using Uses = typename Concat<typename PlacedEdges<Arguments>::Tensors, typename Computed::Tensors>::Type;

    template <class N>
    static constexpr void label(N & names) {
        put_type<C>(names);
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

template <class C, class First, class Second, class V, class... Ts>
struct Entry<Bound<Either<C, First, Second>, V, Ts...>>
    : EitherOf<ConditionOn<C, Entry<Bound<First, V, Ts...>>>, Entry<Bound<First, V, Ts...>>,
               Entry<Bound<Second, V, Ts...>>> {};

struct GraphMemory {
    std::atomic<int> in_use{0};
    std::array<runtime::GrowingArray<uint8_t>, arena::kMaximumTensors> arenas;
    int reach = 0;
};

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

template <class L, class Root, class N>
constexpr void name_graph(N & names) {
    constexpr std::string_view kModels = "benzene::models::";
    const std::string_view graph = raw_name<L>();
    names.open(0, -1, false);
    if (graph.starts_with(kModels)) {
        const std::string_view model = graph.substr(kModels.size());
        put_text(names, model.substr(0, model.find("::")));
        put_text(names, "::");
    }
    put_name(names, graph, true);
    names.close(0);
    names.open(1, 0, false);
    put_text(names, "placement");
    names.close(1);
    Root::name(names, 2, 0);
}

template <class L, class Root>
struct GraphNamesOf {
    static constexpr NameCount kCount = [] {
        NameCount count;
        name_graph<L, Root>(count);
        return count;
    }();
    static_assert(kCount.nodes == 2 + Root::kNodes);
    static constexpr NameTable<kCount.nodes, kCount.bytes> kTable = [] {
        NameTable<kCount.nodes, kCount.bytes> table;
        name_graph<L, Root>(table);
        for (int node = 1; node < kCount.nodes; node++) {
            for (int other = 1; other < node; other++) {
                if (table.nodes[other].parent == table.nodes[node].parent && table.same_label(other, node)) {
                    table.nodes[node].occurrence++;
                }
            }
        }
        return table;
    }();
};

template <class T, class A>
concept GivenIn = requires(const A & a) { T::address(a); };

template <class A, bool kGivenValue>
struct GivenAs {
    template <class T>
    struct Test : std::bool_constant<GivenIn<T, A> == kGivenValue> {};
};

template <class A, class L, class S, class PlacedList, class GivenList>
class Graph;

template <class A, class L, class... Es, class... Ts, class... Gs>
class Graph<A, L, Sequence<Es...>, List<Ts...>, List<Gs...>> {
    using Root = Entry<Sequence<Es...>>;

  public:
    static constexpr int kTensors = static_cast<int>(sizeof...(Ts));
    static constexpr int kGivenTensors = static_cast<int>(sizeof...(Gs));
    static constexpr int kLeaves = Root::kLeaves;
    static constexpr int kLoops = Root::kLoops;
    static constexpr size_t kAlignment = 128;
    static_assert(kTensors >= 1 && kTensors <= arena::kMaximumTensors && kLeaves >= 1);

    template <class T>
    static constexpr int kIndex = index_of<T>(List<Ts..., Gs...>{});
    template <class T>
    static constexpr bool kHeld = contains<T>(typename Root::Held{});
    template <class T>
    static constexpr bool kPinned = [] {
        if constexpr (kHeld<T>) {
            return true;
        } else {
            return T::kMemory == Memory::kVtcm;
        }
    }();
    template <class T>
    static constexpr bool kInDdr = [] {
        if constexpr (kHeld<T>) {
            return false;
        } else {
            return T::kMemory == Memory::kDdr;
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

    using StreamTensors = typename Filter<IsStream, List<Ts...>>::Type;
    static constexpr int kStreams = size(StreamTensors{});
    static constexpr uint64_t kStreamSet = ((IsStream<Ts>::value ? uint64_t{1} << kIndex<Ts> : 0) | ...);

    template <class W>
    [[gnu::always_inline]] static constexpr Slots<W> slots_of(const A & a) {
        if constexpr (kSizedInType<W>) {
            return {W::kSlots, W::kSlotBytes};
        } else if constexpr (requires { W::slots(a); }) {
            return W::slots(a);
        } else {
            return L::slots(a, static_cast<const W *>(nullptr));
        }
    }

    template <class T>
    [[gnu::always_inline]] static constexpr size_t bytes(const A & a, size_t room) {
        if constexpr (kElastic<T>) {
            return round_up(L::bytes(a, static_cast<const T *>(nullptr), room), kAlignment);
        } else if constexpr (IsStream<T>::value) {
            const Slots<T> slots = slots_of<T>(a);
            return static_cast<size_t>(slots.count) * round_up(slots.bytes, kAlignment);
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
            if constexpr (!GivenIn<T, A>) {
                const uint64_t bit = uint64_t{1} << kIndex<T>;
                if (EdgeTensor<Edge>::kReads) collected.reads[leaf] |= bit;
                if (EdgeTensor<Edge>::kWrites) collected.writes[leaf] |= bit;
                if (EdgeTensor<Edge>::kWrites && !EdgeTensor<Edge>::kReads) collected.defines[leaf] |= bit;
            }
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
        Collected collected = collector.collected;
        for (uint64_t streams = kStreamSet; streams != 0; streams &= streams - 1) {
            const uint64_t stream = streams & ~(streams - 1);
            uint64_t sources = 0;
            for (int leaf = 0; leaf < kLeaves; leaf++) {
                if ((collected.writes[leaf] & stream) != 0) {
                    sources = collected.reads[leaf];
                } else if ((collected.reads[leaf] & stream) != 0) {
                    collected.reads[leaf] |= sources;
                }
            }
        }
        return collected;
    }();

    static constexpr uint64_t kAll = kTensors == 64 ? ~uint64_t{0} : (uint64_t{1} << kTensors) - 1;
    static constexpr uint64_t kHeldSet = ((kHeld<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kPinnedSet = ((kPinned<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kInDdrSet = ((kInDdr<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kElasticSet = ((kElastic<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static_assert((!kHeld<Gs> && ...), "a held region is placed by the graph");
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
            return ((EdgeTensor<Edges>::kSized || GivenIn<typename EdgeTensor<Edges>::Type, A>
                         ? 0
                         : uint64_t{1} << kIndex<typename EdgeTensor<Edges>::Type>) |
                    ... | uint64_t{0});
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
            const uint64_t set = kLives.in_use[leaf] & ~kInDdrSet;
            int k = 0;
            while (k < classes.count && classes.sets[k] != set) k++;
            if (k == classes.count) classes.sets[classes.count++] = set;
            classes.of[leaf] = k;
        }
        return classes;
    }();
    static constexpr int kClassCount = kClasses.count;

    static constexpr arena::Overlaps<kTensors> kOverlaps = arena::overlaps(kLives);
    static constexpr uint64_t kOptionalSet = kAll & ~kPinnedSet & ~kInDdrSet;
    static constexpr uint64_t kVtcmSet = arena::chosen(kLives, kPinnedSet, kOptionalSet, kElasticSet, kVtcmBytes);
    static constexpr arena::Tiers kTiers{kPinnedSet & ~kElasticSet, kOptionalSet & ~kVtcmSet, kElasticSet};
    static constexpr arena::Plan<kTensors> kVtcmPlan = arena::plan(kLives, kOverlaps, kAll & ~kInDdrSet, kTiers);
    static constexpr arena::Firm kFirm{arena::steps(kVtcmPlan), kOverlaps.with.data(), kPinnedSet, kElasticSet};
    static constexpr uint64_t kOutsideSet = (kOptionalSet | kInDdrSet) & ~kVtcmSet;
    static constexpr std::array<uint64_t, kTensors> kPlannedBelow =
        arena::top_members<kTensors>(kVtcmPlan.below.data(), kVtcmSet, kVtcmPlan.below.data());
    static constexpr std::array<uint64_t, kClassCount> kPlannedExtentTops =
        arena::top_members<kClassCount>(kClasses.sets.data(), kVtcmSet, kVtcmPlan.below.data());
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
        const GraphUse use(session);
        return run(use, a);
    }

    static runtime::Status run(const GraphUse & use, const A & a) {
        static_assert((kFlow.before & ~kHeldSet) == 0, "an entry reads the tensors that earlier entries wrote");
        static_assert(elastic_together(), "the regions that share the room left are in use over the same entries");
        static_assert(elastic_above(), "the regions that take the room left lie above the tensors they overlap");
        static_assert(arena::fits(kLives, arena::plan(kLives, kOverlaps, kPinnedSet, kTiers), kPinnedSet, kVtcmBytes),
                      "the tensors that must be in VTCM fit it at the planned sizes");

        if (const runtime::Status taken = use.status(); !taken) return taken;
        const runtime::Marks marks = marks_of(use);
        marks.begin(0);
        marks.begin(1);
        runtime::Session & session = use.session();
        GraphMemory * kept = &use.memory();
        const uintptr_t base = reinterpret_cast<uintptr_t>(session.vtcm());
        const uintptr_t top = (base + session.vtcm_bytes()) / kRegionAlignment * kRegionAlignment;
        const size_t total = top > base ? top - base : 0;
        uint8_t * bases[kTensors + kGivenTensors] = {};
        size_t sizes[kTensors + kGivenTensors] = {};
        StreamStore<StreamTensors> streams{};
        StreamStore<StreamTensors> * const opened = kStreams > 0 ? &streams : nullptr;
        (given<Gs>(a, bases), ...);
        if (!size_streams(a, streams.states, StreamTensors{})) return std::unexpected(runtime::Error::kBadParameter);
        const std::array<size_t, kTensors> tensor_bytes = {least_bytes<Ts>(a, streams.states)...};

        size_t needs[kClassCount] = {};
        size_t extents[kClassCount] = {};
        Placement before{};
        arena::Stacks stacks;
        bool planned = place_as_planned(a, tensor_bytes.data(), kNoNeeds.data(), nullptr, total, before, extents);
        if (!(planned ? settle_as_planned(*kept, top, tensor_bytes.data(), before, stacks, bases, sizes)
                      : place_by_fit(a, *kept, top, total, tensor_bytes.data(), needs, nullptr, before, stacks, extents,
                                     bases, sizes))) {
            marks.finish(false);
            return std::unexpected(runtime::Error::kNoMemory);
        }
        need_all(a, bases, sizes, opened, total, before, needs);
        Placement placement{};
        planned = planned && place_again_as_planned(a, tensor_bytes.data(), needs, before, total, placement, extents);
        if (!(planned ? settle_elastic(top, placement, bases, sizes)
                      : place_again_by_fit(a, *kept, top, total, tensor_bytes.data(), needs, before, placement, stacks,
                                           extents, bases, sizes, opened))) {
            marks.finish(false);
            return std::unexpected(runtime::Error::kNoMemory);
        }
        std::array<runtime::Session, kClassCount> below =
            sessions_below(session, total, extents, std::make_index_sequence<kClassCount>{});
        open_streams(bases, streams.states, StreamTensors{});
        marks.end(1);

        const Step step = Root::run(
            Context{a, below.data(), bases, sizes, opened, marks, total, placement.in_vtcm, placement.end.data()}, 0,
            2);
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

    template <class... Ws>
    [[gnu::always_inline]] static bool size_streams(const A & a, StreamState * states, List<Ws...>) {
        bool fit = true;
        ((fit = fit && size_stream<Ws>(a, states[index_of<Ws>(StreamTensors{})])), ...);
        return fit;
    }

    template <class W>
    [[gnu::always_inline]] static bool size_stream(const A & a, StreamState & state) {
        const Slots<W> slots = slots_of<W>(a);
        if (slots.count < 1 || slots.count > kMaximumSlots) return false;
        state = StreamState{nullptr, 0, 0, 0, slots.count, round_up(slots.bytes, kAlignment), nullptr, {}};
        return true;
    }

    template <class T>
    [[gnu::always_inline]] static size_t least_bytes(const A & a, const StreamState * states) {
        if constexpr (IsStream<T>::value) {
            const StreamState & state = states[index_of<T>(StreamTensors{})];
            return static_cast<size_t>(state.slots) * state.slot_bytes;
        } else {
            return bytes<T>(a, 0);
        }
    }

    template <class... Ws>
    [[gnu::always_inline]] static void open_streams(uint8_t * const * bases, StreamState * states, List<Ws...>) {
        ((states[index_of<Ws>(StreamTensors{})].base = bases[kIndex<Ws>]), ...);
    }

    [[gnu::noinline]] static void close_streams(runtime::Session & session, const StreamState * states) {
        bool pushed = false;
        for (int s = 0; s < kStreams; s++) pushed = pushed || states[s].pushed > 0;
        if (!pushed) return;
        Resources * resources = session_resources(session);
        if (resources != nullptr) drain_on_driver(session, *resources->driver_ring);
    }

    struct Placement {
        std::array<size_t, kTensors> begin;
        std::array<size_t, kTensors> end;
        std::array<size_t, kTensors> room;
        uint64_t in_vtcm;
    };

    struct Context {
        using Refilled = List<>;
        const A & a;
        runtime::Session * below;
        uint8_t * const * bases;
        const size_t * sizes;
        StreamStore<StreamTensors> * streams;
        [[no_unique_address]] runtime::Marks measured;
        size_t total;
        uint64_t resident;
        const size_t * ends;
        template <int kLeaf>
        [[gnu::always_inline]] size_t vtcm_budget() const {
            constexpr auto kRequired = kClasses.sets[kClasses.of[kLeaf]] & kPinnedSet & ~kElasticSet;
            if constexpr (!kRequired)
                return total;
            else
                return total - arena::highest_end(kRequired, ends);
        }

        template <class T>
        [[gnu::always_inline]] bool in_vtcm() const {
            if constexpr (kIndex<T> >= kTensors) return false;
            return arena::member(resident, kIndex<T>);
        }

        template <class T>
        [[gnu::always_inline]] uint8_t * address() const {
            static_assert(kIndex<T> >= 0);
            return bases[kIndex<T>];
        }
        [[gnu::always_inline]] const runtime::Marks & marks() const { return measured; }
        template <class W>
        [[gnu::always_inline]] StreamState & stream() const {
            return streams->states[index_of<W>(StreamTensors{})];
        }
        template <class W>
        void start(runtime::Session & below, const StreamFeed<W> & feed) const {
            StreamState & s = stream<W>();
            if (s.pushed > 0) {
                Resources * resources = session_resources(below);
                if (resources != nullptr) drain_on_driver(below, *resources->driver_ring);
            }
            auto & source = std::get<index_of<W>(StreamTensors{})>(streams->sources);
            source = feed.source;
            s.source = &source;
            s.segments = feed.segments;
            s.pushed = 0;
            s.released = 0;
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
        [[gnu::always_inline]] runtime::Session & session_at(int leaf) const { return below[kClasses.of[leaf]]; }
        template <int kLeaf>
        void need(size_t * bytes, size_t leaf_bytes) const {
            constexpr int kClass = kClasses.of[kLeaf];
            if (leaf_bytes > bytes[kClass]) bytes[kClass] = leaf_bytes;
        }
        template <int kFirst, int kCount>
        bool covered(const size_t * bytes) const {
            return covered_each<kFirst, kCount>(bytes, std::make_index_sequence<kClassCount>{});
        }
    };

    template <int kFirst, int kCount>
    static constexpr std::array<size_t, kClassCount> kMostNeeds = [] {
        std::array<size_t, kClassCount> most{};
        for (int leaf = kFirst; leaf < kFirst + kCount; leaf++) {
            const int k = kClasses.of[leaf];
            if (kCollected.step_bytes[leaf] > most[k]) most[k] = kCollected.step_bytes[leaf];
        }
        return most;
    }();

    template <int kFirst, int kCount, size_t... kClass>
    [[gnu::always_inline]] static bool covered_each(const size_t * bytes, std::index_sequence<kClass...>) {
        return ((kMostNeeds<kFirst, kCount>[kClass] == 0 || kMostNeeds<kFirst, kCount>[kClass] <= bytes[kClass]) &&
                ...);
    }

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
        bases[kIndex<T>] = const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(T::address(a)));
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
    [[gnu::always_inline]] static void keep_free(const size_t * tensor_bytes, const size_t * needs, size_t & most,
                                                 size_t & least) {
        const size_t need = most_need<kElasticTensor>(needs, std::make_index_sequence<kClassCount>{});
        if (need > most) most = need;
        least += tensor_bytes[kElasticTensor];
    }

    template <int kTensor, size_t... kOther>
    [[gnu::always_inline]] static size_t kept_free(const size_t * tensor_bytes, const size_t * needs,
                                                   std::index_sequence<kOther...>) {
        constexpr uint64_t kAbove = kElasticSet & kOverlaps.with[kTensor];
        size_t most = most_need<kTensor>(needs, std::make_index_sequence<kClassCount>{});
        size_t least = 0;
        ((arena::member(kAbove, kOther) ? keep_free<static_cast<int>(kOther)>(tensor_bytes, needs, most, least)
                                        : void()),
         ...);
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
    [[gnu::always_inline]] static bool place_planned_tensor(const A & a, const size_t * tensor_bytes,
                                                            const size_t * needs, const Placement * before,
                                                            size_t total, Placement & at) {
        using T = typename At<kTensor, List<Ts...>>::Type;
        if constexpr (kElastic<T>) {
            place_elastic<kTensor>(a, needs, before, total, at);
            return true;
        } else {
            constexpr auto kOthers = std::make_index_sequence<kTensors>{};
            const size_t begin = end_below<kPlannedBelow[kTensor]>(at.end, kOthers);
            const size_t end = begin + tensor_bytes[kTensor];
            const bool kept = kPinned<T> || end + kept_free<kTensor>(tensor_bytes, needs, kOthers) <= total;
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
    [[gnu::always_inline]] static bool place_planned_each(const A & a, const size_t * tensor_bytes,
                                                          const size_t * needs, const Placement * before, size_t total,
                                                          Placement & at, std::index_sequence<kStep...>) {
        bool planned = true;
        ((planned = place_planned_tensor<kVtcmPlan.order[kStep]>(a, tensor_bytes, needs, before, total, at) && planned),
         ...);
        return planned;
    }

    template <size_t... kClass>
    [[gnu::always_inline]] static bool extents_fit(const size_t * needs, size_t total, const Placement & at,
                                                   size_t * extents, std::index_sequence<kClass...>) {
        ((extents[kClass] = end_below<kPlannedExtentTops[kClass]>(at.end, std::make_index_sequence<kTensors>{})), ...);
        bool fit = true;
        ((fit = fit && extents[kClass] + needs[kClass] <= total), ...);
        return fit;
    }

    [[gnu::always_inline]] static bool place_as_planned(const A & a, const size_t * tensor_bytes, const size_t * needs,
                                                        const Placement * before, size_t total, Placement & at,
                                                        size_t * extents) {
        at.in_vtcm = kVtcmSet;
        const bool planned =
            place_planned_each(a, tensor_bytes, needs, before, total, at, std::make_index_sequence<kVtcmPlan.count>{});
        return extents_fit(needs, total, at, extents, std::make_index_sequence<kClassCount>{}) && planned;
    }

    [[gnu::always_inline]] static bool place_again_as_planned(const A & a, const size_t * tensor_bytes,
                                                              const size_t * needs, const Placement & before,
                                                              size_t total, Placement & at, size_t * extents) {
        if constexpr (kElasticSet == 0) {
            at.in_vtcm = before.in_vtcm;
            bool fit = true;
            for (int k = 0; k < kClassCount; k++) fit = fit && extents[k] + needs[k] <= total;
            return fit;
        } else {
            return place_as_planned(a, tensor_bytes, needs, &before, total, at, extents);
        }
    }

    template <class T>
    [[gnu::always_inline]] static void locate_planned(const Placement & placement, const size_t * tensor_bytes,
                                                      const arena::Stacks & stacks, uintptr_t top,
                                                      uint8_t * const * memory, uint8_t ** bases, size_t * sizes) {
        constexpr int kTensor = kIndex<T>;
        if constexpr (arena::member(kVtcmSet, kTensor)) {
            bases[kTensor] = reinterpret_cast<uint8_t *>(top - placement.end[kTensor]);
            sizes[kTensor] = placement.end[kTensor] - placement.begin[kTensor];
        } else {
            bases[kTensor] = memory[stacks.of[kTensor]] + stacks.offsets[kTensor];
            sizes[kTensor] = tensor_bytes[kTensor];
        }
    }

    [[gnu::always_inline]] static bool reserve_stacks(GraphMemory & kept, arena::Stacks & stacks, uint8_t ** memory) {
        std::array<size_t, arena::kMaximumTensors> capacities;
        for (int s = 0; s < kept.reach; s++) capacities[s] = kept.arenas[s].capacity();
        arena::choose_slots(capacities.data(), kept.reach, stacks);
        for (int k = 0; k < stacks.count; k++) {
            const int slot = stacks.slots[k];
            if (stacks.extents[k] == 0) {
                memory[k] = nullptr;
                continue;
            }
            if (slot < 0) return false;
            memory[k] = kept.arenas[slot].reserve(stacks.extents[k]);
            if (memory[k] == nullptr) return false;
            if (slot >= kept.reach) kept.reach = slot + 1;
        }
        return true;
    }

    [[gnu::always_inline]] static bool settle_as_planned(GraphMemory & kept, uintptr_t top, const size_t * tensor_bytes,
                                                         const Placement & placement, arena::Stacks & stacks,
                                                         uint8_t ** bases, size_t * sizes) {
        std::array<uint8_t *, arena::kMaximumTensors> memory;
        if constexpr (kOutsideSet != 0) {
            arena::stack(kOutsideSet, tensor_bytes, kOverlaps.with.data(), stacks);
            if (!reserve_stacks(kept, stacks, memory.data())) return false;
        }
        (locate_planned<Ts>(placement, tensor_bytes, stacks, top, memory.data(), bases, sizes), ...);
        return true;
    }

    template <class T>
    [[gnu::always_inline]] static void locate_elastic(const Placement & placement, uintptr_t top, uint8_t ** bases,
                                                      size_t * sizes) {
        if constexpr (kElastic<T>) {
            constexpr int kTensor = kIndex<T>;
            bases[kTensor] = reinterpret_cast<uint8_t *>(top - placement.end[kTensor]);
            sizes[kTensor] = placement.end[kTensor] - placement.begin[kTensor];
        }
    }

    [[gnu::always_inline]] static bool settle_elastic(uintptr_t top, const Placement & placement, uint8_t ** bases,
                                                      size_t * sizes) {
        (locate_elastic<Ts>(placement, top, bases, sizes), ...);
        return true;
    }

    template <size_t... kStep>
    [[gnu::always_inline]] static void place_elastic_each(const A & a, const size_t * needs, const Placement * before,
                                                          size_t total, Placement & at, std::index_sequence<kStep...>) {
        (place_elastic<kVtcmPlan.order[kStep]>(a, needs, before, total, at), ...);
    }

    [[gnu::noinline, gnu::cold]] static bool place_by_fit(const A & a, GraphMemory & kept, uintptr_t top, size_t total,
                                                          const size_t * tensor_bytes, const size_t * needs,
                                                          const Placement * before, Placement & at,
                                                          arena::Stacks & stacks, size_t * extents, uint8_t ** bases,
                                                          size_t * sizes) {
        size_t tensor_needs[kTensors] = {};
        arena::spread_needs(kClasses.sets.data(), needs, kClassCount, tensor_needs);
        at = {};
        at.in_vtcm = arena::place_firm(kFirm, tensor_bytes, tensor_needs, total, at.begin.data(), at.end.data());
        place_elastic_each(a, needs, before, total, at, std::make_index_sequence<kVtcmPlan.count>{});
        if (!arena::extents_fit(kClasses.sets.data(), needs, kClassCount, at.end.data(), total, extents)) return false;
        arena::stack(kAll & ~at.in_vtcm, tensor_bytes, kOverlaps.with.data(), stacks);
        std::array<uint8_t *, arena::kMaximumTensors> memory;
        if (!reserve_stacks(kept, stacks, memory.data())) return false;
        arena::locate(kAll, at.in_vtcm, {at.begin.data(), at.end.data()}, tensor_bytes, top, memory.data(), stacks,
                      bases, sizes);
        return true;
    }

    [[gnu::noinline]] static void need_all(const A & a, uint8_t * const * bases, const size_t * sizes,
                                           StreamStore<StreamTensors> * opened, size_t total,
                                           const Placement & placement, size_t * needs) {
        Root::template need<0>(
            Context{a, nullptr, bases, sizes, opened, {}, total, placement.in_vtcm, placement.end.data()}, needs);
    }

    [[gnu::noinline, gnu::cold]] static bool place_again_by_fit(const A & a, GraphMemory & kept, uintptr_t top,
                                                                size_t total, const size_t * tensor_bytes,
                                                                const size_t * needs, const Placement & before,
                                                                Placement & at, arena::Stacks & stacks,
                                                                size_t * extents, uint8_t ** bases, size_t * sizes,
                                                                StreamStore<StreamTensors> * opened) {
        auto fits = [&](const Placement & measured) {
            if (at.in_vtcm == measured.in_vtcm) return true;
            size_t actual[kClassCount]{};
            need_all(a, bases, sizes, opened, total, at, actual);
            if (arena::extents_fit(kClasses.sets.data(), actual, kClassCount, at.end.data(), total, extents))
                return true;
            const Placement current = at;
            at.in_vtcm = 0;
            need_all(a, bases, sizes, opened, total, at, actual);
            return place_by_fit(a, kept, top, total, tensor_bytes, actual, &current, at, stacks, extents, bases, sizes);
        };
        if (place_by_fit(a, kept, top, total, tensor_bytes, needs, nullptr, at, stacks, extents, bases, sizes)) {
            if (at.in_vtcm == before.in_vtcm) return true;
            const Placement grown = at;
            size_t grown_needs[kClassCount] = {};
            need_all(a, bases, sizes, opened, total, grown, grown_needs);
            if (place_by_fit(a, kept, top, total, tensor_bytes, grown_needs, &grown, at, stacks, extents, bases, sizes))
                return fits(grown);
        }
        return place_by_fit(a, kept, top, total, tensor_bytes, needs, &before, at, stacks, extents, bases, sizes) &&
               fits(before);
    }
};

template <class A, class L, class S>
struct GraphOf;
template <class A, class L, class... Es>
struct GraphOf<A, L, Sequence<Es...>> {
    using Tensors = typename Deduplicate<List<>, typename Entry<Sequence<Es...>>::Uses>::Type;
    using Type = Graph<A, L, Sequence<Es...>, typename Filter<GivenAs<A, false>::template Test, Tensors>::Type,
                       typename Filter<GivenAs<A, true>::template Test, Tensors>::Type>;
};

}

template <class A, class L, class S>
using Graph = typename detail::GraphOf<A, L, S>::Type;

using GraphUse = detail::GraphUse;

}
