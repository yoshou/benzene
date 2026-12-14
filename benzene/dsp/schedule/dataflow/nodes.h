#pragma once

#include "dsp/schedule/list.h"
#include "dsp/schedule/options.h"
#include "dsp/schedule/primitive.h"

namespace benzene::schedule {

template <class T>
struct Tag {};
template <class T>
struct After {};
template <class... Ts>
struct Needs {};

template <int kValue, class T, int kDistance>
struct Boost {
    static_assert(kDistance > 0, "nonpositive lead");
    using Target = T;
    static constexpr int kPriority = kValue;
    static constexpr int kLead = kDistance;
};

namespace detail {

template <class... Lists>
using ConcatLists = typename Concat<Lists...>::Type;

template <class L>
using UniqueList = typename Deduplicate<List<>, L>::Type;

template <class Option>
struct NodeOption;

template <class T>
struct NodeOption<Tag<T>> {
    using Name = List<T>;
    using Order = List<>;
    using Boosts = List<>;
};
template <class... Ts>
struct NodeOption<Needs<Ts...>> {
    using Name = List<>;
    using Order = List<Ts...>;
    using Boosts = List<>;
};
template <int kPriority, class T, int kLead>
struct NodeOption<Boost<kPriority, T, kLead>> {
    using Name = List<>;
    using Order = List<>;
    using Boosts = List<Boost<kPriority, T, kLead>>;
};

template <class... Ts>
consteval bool unique(List<Ts...> list) {
    return size(list) == size(UniqueList<List<Ts...>>{});
}

}

template <class Primitive, class Placement, class... Options>
struct Node {
    using Primitives = typename detail::PrimitivesOf<Primitive>::Type;
    using Parameters = typename detail::StageParameters<Primitives, 1>::Type;
    using Names = detail::ConcatLists<typename detail::NodeOption<Options>::Name...>;
    using Tag = typename detail::At<0, detail::ConcatLists<Names, detail::List<Primitive>>>::Type;
    using BoostList = detail::ConcatLists<typename detail::NodeOption<Options>::Boosts...>;
    using Order = detail::ConcatLists<typename detail::NodeOption<Options>::Order...>;
    using WeightUses = detail::Distinct<detail::WeightsOf, Parameters>;

    static constexpr bool kOnDriver = detail::kOnDriver<Placement>;
    static constexpr bool kOnWorkers = detail::kOnWorkers<Placement>;
    static constexpr int kPriority = detail::kPriority<Placement>;
    static_assert(kOnDriver || kOnWorkers, "invalid node placement");
    static_assert(detail::size(Names{}) <= 1 && detail::unique(detail::List<Options...>{}) && detail::unique(Order{}),
                  "duplicate node option");
    static_assert(kOnWorkers || detail::size(detail::Distinct<detail::ScratchOf, Parameters>{}) == 0,
                  "locals require workers");
    static_assert(kOnDriver || detail::size(WeightUses{}) == 0, "weights require a driver");
    static_assert(
        []<class... Ps>(detail::List<Ps...>) {
            return sizeof...(Ps) && ((Ps::kEngine == (kOnDriver ? Engine::kHmx : Engine::kHvx)) && ...);
        }(Primitives{}),
        "engine and placement disagree");
    static_assert([]<class... Ps>(detail::List<Ps...>) { return (detail::unique(detail::Parameters<Ps, 1>{}) && ...); }(
                      Primitives{}),
                  "duplicate argument");
};

namespace detail {

template <class T>
struct ExpandNode {
    using Type = List<T>;
};
template <class... Parts>
struct ExpandNode<Chain<Parts...>> : Concat<typename ExpandNode<Parts>::Type...> {};

}
}
