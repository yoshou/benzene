#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/schedule/arena.h"
#include "dsp/schedule/pipeline.h"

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

struct InputCondition {};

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

}
