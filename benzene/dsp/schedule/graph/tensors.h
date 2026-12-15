#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/schedule/graph/arena.h"
#include "dsp/schedule/list.h"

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

template <bool kPresent, class Edge>
struct If {};

namespace detail {

template <class P, class... Edges>
struct PlacedIf {
    using Type = P;
};
template <class A, class... Kept, class Edge, class... Edges>
struct PlacedIf<Placed<A, Kept...>, Edge, Edges...> : PlacedIf<Placed<A, Kept..., Edge>, Edges...> {};
template <class A, class... Kept, class Edge, class... Edges>
struct PlacedIf<Placed<A, Kept...>, If<true, Edge>, Edges...> : PlacedIf<Placed<A, Kept..., Edge>, Edges...> {};
template <class A, class... Kept, class Edge, class... Edges>
struct PlacedIf<Placed<A, Kept...>, If<false, Edge>, Edges...> : PlacedIf<Placed<A, Kept...>, Edges...> {};

}

template <class A, class... Edges>
using PlacedIf = typename detail::PlacedIf<Placed<A>, Edges...>::Type;

}
