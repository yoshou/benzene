#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"

namespace benzene::schedule {

template <class P>
concept Schedule = requires(runtime::Session & session, const typename P::ArgumentsType & a) {
    typename P::First;
    typename P::HeldList;
    typename P::HeldInList;
    typename P::HeldOutList;
    typename P::StreamedRegions;
    { P::kVtcmBytesFixed } -> std::convertible_to<bool>;
    { P::kFixedVtcmBytes } -> std::convertible_to<size_t>;
    { P::vtcm_bytes(a) } -> std::same_as<size_t>;
    { P::run(session, a) } -> std::same_as<runtime::Status>;
};

template <class P>
concept ElasticSchedule = Schedule<P> && requires(const typename P::ArgumentsType & a, size_t room) {
    { P::vtcm_bytes(a, room) } -> std::same_as<size_t>;
};

}

namespace benzene::schedule::detail {

template <class P, class R>
using HeldEdge = std::conditional_t<!contains<R>(typename P::HeldOutList{}), Reads<R>,
                                    std::conditional_t<!contains<R>(typename P::HeldInList{}), Writes<R>, Updates<R>>>;

template <class P, class Rs>
struct HeldEdges;
template <class P, class... Rs>
struct HeldEdges<P, List<Rs...>> {
    using Type = List<HeldEdge<P, Rs>...>;
};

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
using FrameStreams = UniqueList<ConcatLists<Streamed, typename C::Refilled>>;

template <class P>
struct Executor {
    using Arguments = typename P::ArgumentsType;
    using Streamed = typename P::StreamedRegions;
    using Held = ConcatLists<typename P::HeldList, Streamed>;
    using Edges = typename HeldEdges<P, Held>::Type;

    template <int kLeaf, class C>
    [[gnu::always_inline]] static size_t need(const Arguments & arguments, const C & context) {
        if constexpr (ElasticSchedule<P>) {
            return P::vtcm_bytes(arguments, context.template vtcm_budget<kLeaf>());
        } else {
            return P::vtcm_bytes(arguments);
        }
    }

    template <class C, class... Rs, class... Ws>
    [[gnu::always_inline]] static runtime::Status run(runtime::Session & session, const Arguments & arguments,
                                                      const C & context, List<Rs...>, List<Ws...>) {
        if constexpr (sizeof...(Rs) + sizeof...(Ws) == 0) {
            return P::run(session, arguments);
        } else {
            FrameView<List<Rs...>, List<Ws...>> view{
                &session, {context.template address<Rs>()...}, {&context.template stream<Ws>()...}};
            return P::run(view, arguments);
        }
    }

    template <class C>
    [[gnu::always_inline]] static runtime::Status run(runtime::Session & session, const Arguments & arguments,
                                                      const C & context) {
        return run(session, arguments, context, typename P::HeldList{}, FrameStreams<Streamed, C>{});
    }
};

}
