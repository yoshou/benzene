#pragma once

#include <cstddef>
#include <type_traits>

#include "dsp/schedule/primitive.h"

namespace benzene::schedule {

template <class B, class Access>
struct In {
    using Storage = B;
    using Pattern = Access;
    const typename B::Element * data;
    size_t stride;
};

struct BeforeUpdate {};

template <class B>
struct In<B, BeforeUpdate> : In<B> {};

template <class B>
struct Update {
    using Storage = B;
    typename B::Element * data;
};

template <class B>
struct Shared {
    using Storage = B;
    const typename B::Element * data;
};

template <class C, class P>
struct When {
    using Condition = C;
    using Parameter = P;
    P value;
    bool active;
};

namespace detail {

template <class B>
struct BufferOf<Update<B>> : BufferOf<Out<B>> {};
template <class B>
struct BufferOf<Shared<B>> : BufferOf<Out<B>> {};
template <class C, class P>
struct BufferOf<When<C, P>> : BufferOf<P> {
    static_assert(kInput<P>, "only inputs can be guarded");
};

template <class P>
constexpr bool kGuarded = false;
template <class C, class P>
constexpr bool kGuarded<When<C, P>> = true;

template <class C>
bool active(const auto & a) {
    if constexpr (std::is_void_v<C>)
        return true;
    else
        return C::active(a);
}

}
}
