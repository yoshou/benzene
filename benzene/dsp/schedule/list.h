#pragma once

#include <type_traits>

namespace benzene::schedule::detail {

template <class... Ts>
struct List {};

template <class... Lists>
struct Concat {
    using Type = List<>;
};
template <class... Ts>
struct Concat<List<Ts...>> {
    using Type = List<Ts...>;
};
template <class... Ts, class... Us, class... Rest>
struct Concat<List<Ts...>, List<Us...>, Rest...> : Concat<List<Ts..., Us...>, Rest...> {};

template <class Kept, class Rest>
struct Deduplicate {
    using Type = Kept;
};
template <class... Kept, class T, class... Rest>
struct Deduplicate<List<Kept...>, List<T, Rest...>>
    : Deduplicate<std::conditional_t<(std::is_same_v<T, Kept> || ...), List<Kept...>, List<Kept..., T>>,
                  List<Rest...>> {};

template <class... Lists>
using ConcatLists = typename Concat<Lists...>::Type;

template <class L>
using UniqueList = typename Deduplicate<List<>, L>::Type;

template <template <class> class Keep, class L>
struct Filter;
template <template <class> class Keep, class... Ts>
struct Filter<Keep, List<Ts...>> : Concat<std::conditional_t<Keep<Ts>::value, List<Ts>, List<>>...> {};

template <int kIndex, class L>
struct At;
template <int kIndex, class T, class... Ts>
struct At<kIndex, List<T, Ts...>> : At<kIndex - 1, List<Ts...>> {};
template <class T, class... Ts>
struct At<0, List<T, Ts...>> {
    using Type = T;
};

template <class... Ts>
constexpr int size(List<Ts...>) {
    return static_cast<int>(sizeof...(Ts));
}

template <class T, class... Ts>
constexpr bool contains(List<Ts...>) {
    return (std::is_same_v<T, Ts> || ...);
}

template <class T, class... Ts>
constexpr int index_of(List<Ts...>) {
    int index = 0;
    bool found = false;
    ((found = found || std::is_same_v<T, Ts>, index += found ? 0 : 1), ...);
    return found ? index : -1;
}

template <class... Ts>
consteval bool unique(List<Ts...> list) {
    return size(list) == size(UniqueList<List<Ts...>>{});
}

}
