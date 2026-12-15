#pragma once

#include <cstdint>
#include <type_traits>

#include "dsp/runtime/session.h"
#include "dsp/schedule/graph/executor.h"
#include "dsp/schedule/graph/names.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/list.h"

namespace benzene::schedule::detail {

template <class... Edges>
using EdgeTensors = List<typename EdgeTensor<Edges>::Type...>;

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

template <class R, class... Ps>
R returned(R (*)(Ps...));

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

template <class Arguments>
using ArgumentEdges = ConcatLists<typename PlacedEdges<Arguments>::Type,
                                  typename ValueEdges<typename PlacedEdges<Arguments>::Values>::Type>;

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

template <class V, class C, class... I>
[[gnu::always_inline]] inline auto binding(const C & context, I... indices) {
    if constexpr (C::kPlanning && requires { &V::plan; }) {
        static_assert(GraphEdges<decltype(first_parameter(&V::plan))>::kSizes, "plan reads only inputs and sizes");
        static_assert(
            std::is_same_v<decltype(call(context, &V::plan, indices...)), decltype(call(context, &V::of, indices...))>,
            "plan and of provide the same arguments");
        return call(context, &V::plan, indices...);
    } else {
        static_assert(!C::kPlanning || EdgesOf<V>::kSizes, "a binding that accesses tensors needs a separate plan");
        return call(context, &V::of, indices...);
    }
}

template <class N, class C, class... I>
[[gnu::always_inline]] inline N values(const C & context, I... indices) {
    if constexpr (std::is_base_of_v<N, std::remove_cvref_t<decltype(context.a)>>) {
        return context.a;
    } else {
        return binding<N>(context, indices...);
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

template <class P>
struct BoundArguments {};
template <Schedule P>
struct BoundArguments<P> {
    using Type = typename P::ArgumentsType;
};

template <class P>
using BoundValues = typename PlacedEdges<typename BoundArguments<P>::Type>::Values;
template <class P>
using BoundPorts = typename PlacedEdges<typename BoundArguments<P>::Type>::Type;

template <class W>
using SourceValues = typename PlacedEdges<typename W::Source>::Values;
template <class W>
using SourcePorts = typename PlacedEdges<typename W::Source>::Type;

template <class Ports, class... Ts>
constexpr bool kPortElements = false;
template <class... Edges, class... Ts>
constexpr bool kPortElements<List<Edges...>, Ts...> =
    (std::is_same_v<typename EdgeTensor<Edges>::Type::Element, typename Ts::Element> && ...);

template <class Arguments, class... Ts>
struct BoundEdges {
    using Type = List<>;
};
template <class N, class... Edges, class... Ts>
struct BoundEdges<Placed<N, Edges...>, Ts...> {
    using Type = List<typename EdgeTo<Edges, Ts>::Type...>;
};

template <class Arguments, class... Ts, class C>
[[gnu::always_inline]] inline Arguments ported(const C & context,
                                               const typename PlacedEdges<Arguments>::Values & values) {
    if constexpr (std::is_same_v<typename PlacedEdges<Arguments>::Values, Arguments>) {
        return values;
    } else {
        Arguments result{values, {}};
        if constexpr (!C::kPlanning) {
            int index = 0;
            ((result.addresses[index++] = context.template address<Ts>()), ...);
        }
        track_placement(context, result, List<Ts...>{});
        return result;
    }
}

template <class V>
constexpr bool kPassing = false;

template <class P, class V, class... Ts>
struct PortBinding {
    using Arguments = typename P::ArgumentsType;
    using Named = ConcatLists<typename BoundEdges<Arguments, Ts...>::Type, typename EdgesOf<V>::Type>;
    using Uses = ConcatLists<List<Ts...>, typename EdgesOf<V>::Tensors>;

    template <class N>
    static constexpr void label(N & names) {
        if constexpr (kPassing<V>) {
            put_pipeline<P>(names);
        } else {
            put_type<V>(names);
        }
        put_tensors(names, List<Ts...>{});
    }
    template <class C, class... I>
    [[gnu::always_inline]] static BoundValues<P> supplied(const C & context, I... indices) {
        if constexpr (kPassing<V>) {
            static_assert(std::is_base_of_v<BoundValues<P>, std::remove_cvref_t<decltype(context.a)>>,
                          "Value passes the values of the enclosing scope");
            return V::of(context.a);
        } else {
            return binding<V>(context, indices...);
        }
    }
    template <class C, class... I>
    [[gnu::always_inline]] static Arguments arguments(const C & context, I... indices) {
        return ported<Arguments, Ts...>(context, supplied(context, indices...));
    }
};

}
