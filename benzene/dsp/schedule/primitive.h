#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"

namespace benzene::schedule {

enum class Engine : uint8_t {
    kHmx,
    kHvx,
};

struct Unit {
    int index;
};

template <int kParts>
struct Part {
    static constexpr int kCount = kParts;
    int index;
};

struct Exact {};

template <class B, class Access = Exact>
struct In {
    using Storage = B;
    using Pattern = Access;
    const typename B::Element * data;
    size_t stride;
    unsigned depth;
    int first;
    int end;

    const typename B::Element * at(int i) const { return data + stride * (static_cast<unsigned>(i) % depth); }
};

template <class B>
struct In<B, Exact> {
    using Storage = B;
    const typename B::Element * data;
};

template <class B>
struct Out {
    using Storage = B;
    typename B::Element * data;
};

template <class W>
struct Resident {
    using Storage = W;
    const uint8_t * data;
    uint32_t bytes;
    Progressive * progress;

    void wait(int index) const
        requires detail::kProgressive<W>
    {
        progress->wait(index);
    }
};

template <class W>
struct Streamed {
    using Storage = W;
    const uint8_t * data;
    int segment;
};

template <class R>
struct HeldIn {
    using Storage = R;
    const typename R::Element * data;
};

template <class R>
struct HeldOut {
    using Storage = R;
    typename R::Element * data;
};

template <class S>
struct Local {
    using Storage = S;
    typename S::Element * data;
};

template <class F>
concept Frame = F::kIsFrame && requires(F & frame) {
    typename F::RegionList;
    typename F::StreamList;
    { frame.status() } -> std::same_as<runtime::Status>;
    { frame.session() } -> std::same_as<runtime::Session &>;
    { frame.streams() } -> std::same_as<StreamState * const *>;
};

namespace detail {

template <class P, template <class> class Template>
constexpr bool kIs = false;
template <class R, template <class> class Template>
constexpr bool kIs<Template<R>, Template> = true;

template <class P>
constexpr bool kInput = false;
template <class B, class Access>
constexpr bool kInput<In<B, Access>> = true;

template <class Primitive, int kParts>
constexpr bool kTakesParts = requires { &Primitive::template run<kParts>; };

template <class Primitive, int kParts>
constexpr auto entry() {
    if constexpr (kTakesParts<Primitive, kParts>) {
        return &Primitive::template run<kParts>;
    } else {
        return &Primitive::run;
    }
}

template <class Function>
struct Signature;
template <class... Parameters>
struct Signature<void (*)(Parameters...)> {
    using Type = List<std::remove_cvref_t<Parameters>...>;
};

template <class Primitive, int kParts>
using Parameters = typename Signature<decltype(entry<Primitive, kParts>())>::Type;

template <class Primitives, int kParts>
struct StageParameters;
template <class... Primitives, int kParts>
struct StageParameters<List<Primitives...>, kParts> : Concat<Parameters<Primitives, kParts>...> {};

template <class P>
struct BufferOf {
    using Type = List<>;
};
template <class B, class Access>
struct BufferOf<In<B, Access>> {
    using Type = List<B>;
};
template <class B>
struct BufferOf<Out<B>> {
    using Type = List<B>;
};

template <class P>
struct WeightsOf {
    using Type = List<>;
};
template <class W>
struct WeightsOf<Resident<W>> {
    using Type = List<W>;
};

template <class P>
struct StreamedOf {
    using Type = List<>;
};
template <class W>
struct StreamedOf<Streamed<W>> {
    using Type = List<W>;
};

template <class P>
struct HeldInOf {
    using Type = List<>;
};
template <class R>
struct HeldInOf<HeldIn<R>> {
    using Type = List<R>;
};

template <class P>
struct HeldOutOf {
    using Type = List<>;
};
template <class R>
struct HeldOutOf<HeldOut<R>> {
    using Type = List<R>;
};

template <class P>
struct HeldOf {
    using Type = ConcatLists<typename HeldInOf<P>::Type, typename HeldOutOf<P>::Type>;
};

template <class P>
struct ScratchOf {
    using Type = List<>;
};
template <class S>
struct ScratchOf<Local<S>> {
    using Type = List<S>;
};

template <template <class> class Map, class Ps>
struct Collect;
template <template <class> class Map, class... Ps>
struct Collect<Map, List<Ps...>> : Concat<typename Map<Ps>::Type...> {};

template <template <class> class Map, class... ParameterLists>
using Distinct = UniqueList<ConcatLists<typename Collect<Map, ParameterLists>::Type...>>;

template <class P, class... Uses>
constexpr int first_user(List<Uses...>) {
    int stage = 0;
    int first = -1;
    ((first = first < 0 && contains<P>(Uses{}) ? stage : first, stage++), ...);
    return first;
}

template <class P, class... Uses>
constexpr int last_user(List<Uses...>) {
    int stage = 0;
    int last = -1;
    ((last = contains<P>(Uses{}) ? stage : last, stage++), ...);
    return last;
}

template <class B, class... Uses>
constexpr bool written_only_at(int producer, List<Uses...>) {
    int stage = 0;
    bool ok = true;
    ((ok = ok && (stage == producer || !contains<Out<B>>(Uses{})), stage++), ...);
    return ok;
}

template <class P, class... Uses>
constexpr bool used_at(int target, List<Uses...>) {
    int stage = 0;
    bool used = false;
    ((used = used || (stage == target && contains<P>(Uses{})), stage++), ...);
    return used;
}

template <class B, class... Uses>
constexpr bool accessed_within(int first, int last, List<Uses...>) {
    int stage = 0;
    bool within = true;
    ((within = within && ((stage >= first && stage <= last) || !(contains<In<B>>(Uses{}) || contains<Out<B>>(Uses{}))),
      stage++),
     ...);
    return within;
}

}
}
