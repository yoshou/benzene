#pragma once

#include "dsp/schedule/types.h"

namespace benzene::schedule {

template <class T, size_t kCount, int kSlots>
struct RingBuffer : Buffer<T, kCount> {
    static_assert(kSlots > 0 && kCount > 0, "empty ring");
    static_assert(kSlots <= 0 || kCount <= kVtcmBytes / sizeof(T) / kSlots, "ring exceeds VTCM");
    static constexpr int kDepth = kSlots;
};

struct BeforeUpdate {};

template <class B>
struct In<B, BeforeUpdate> : In<B> {};

template <class B>
struct Update {
    using Resource = B;
    typename B::Element * data;
};

template <class B>
struct Shared {
    using Resource = B;
    const typename B::Element * data;
};

struct Interval {
    int first;
    int end;
};

template <int kFactor, int kLeft = 0, int kRight = 0>
struct Downsample {
    static_assert(kFactor > 0 && kLeft >= 0 && kRight >= 0, "invalid sampling interval");
    static_assert(int64_t{kFactor} + kLeft + kRight <= INT_MAX);
    static constexpr int kWidth = kLeft + kFactor + kRight;
    static constexpr int kOffset = -kLeft;
    static constexpr int kStep = kFactor;

    static bool valid(const auto &, int source, int count, int depth) {
        return source <= INT_MAX - kWidth && count == source / kFactor + (source % kFactor != 0) && depth >= kWidth;
    }

    static Interval input(const auto &, int i, int n) {
        const int begin = i * kFactor - kLeft;
        const int end = i * kFactor + kFactor + kRight;
        return {begin < 0 ? 0 : begin, end < n ? end : n};
    }

    static Interval readers(const auto &, int i, int n) {
        const int end = (i + kLeft) / kFactor + 1;
        return {i > kRight ? (i - kRight) / kFactor : 0, end < n ? end : n};
    }
};

template <int kLeft = 1, int kRight = 1>
using Stencil = Downsample<1, kLeft, kRight>;

template <int kFactor>
struct Upsample {
    static_assert(kFactor > 0);
    static bool valid(const auto &, int source, int count, int) {
        return source <= INT_MAX / kFactor && source == count / kFactor + (count % kFactor != 0);
    }
    static Interval input(const auto &, int i, int) { return {i / kFactor, i / kFactor + 1}; }
    static Interval readers(const auto &, int i, int n) {
        const int end = (i + 1) * kFactor;
        return {i * kFactor, end < n ? end : n};
    }
};

template <class M>
struct Window {
    static Interval input(const auto & a, int i, int) { return {M::first(a, i), M::needed(a, i)}; }

    static bool valid(const auto & a, int source, int count, int depth) {
        Interval last{};
        for (int i = 0; i != count; ++i) {
            const auto current = input(a, i, source);
            if (current.first < last.first || current.first > last.end || current.end < last.end ||
                current.end > source || current.end <= current.first || current.end - current.first > depth)
                return false;
            last = current;
        }
        return last.end == source;
    }

    static Interval readers(const auto & a, int i, int n) {
        auto boundary = [=](auto includes) {
            int lo = 0;
            int hi = n;
            while (lo != hi) {
                const int mid = lo + (hi - lo) / 2;
                if (includes(mid))
                    lo = mid + 1;
                else
                    hi = mid;
            }
            return lo;
        };
        return {boundary([&](int j) { return M::needed(a, j) <= i; }),
                boundary([&](int j) { return M::first(a, j) <= i; })};
    }
};

template <class C, class P>
struct When {
    using Condition = C;
    using Parameter = P;
    P value;
    bool active;
};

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

template <class B>
constexpr int kSlots = [] {
    if constexpr (requires { B::kDepth; }) return B::kDepth;
    return 1;
}();

template <class R>
constexpr bool enabled(const auto & a) {
    if constexpr (requires { R::active(a); }) return R::active(a);
    return true;
}

template <class B>
int slots(const auto & a) {
    if constexpr (requires { B::depth(a); }) return B::depth(a);
    return kSlots<B>;
}

template <class B>
size_t pitch(const auto & a) {
    if constexpr (requires { B::kCount; })
        return B::kCount;
    else {
        const auto count = B::stride(a);
        return count > 0 ? count : 0;
    }
}

template <class N, class P>
struct Reader {
    using Type = List<>;
};

template <class N, class B, class M>
struct Reader<N, In<B, M>> {
    using Type = List<Reader>;
    using Node = N;
    using Buffer = B;
    static constexpr bool kOriginal = std::is_same_v<M, BeforeUpdate>;
    using Access = std::conditional_t<kOriginal, Exact, M>;
    using Condition = void;
};
template <class N, class C, class P>
struct Reader<N, When<C, P>> : Reader<N, P> {
    using Type = List<Reader>;
    using Condition = C;
};

template <class N, class... Ps>
auto input_edges(List<Ps...>) -> ConcatLists<typename Reader<N, Ps>::Type...>;

template <class N>
using Inputs = UniqueList<decltype(input_edges<N>(typename N::Parameters{}))>;

template <class T>
struct TargetOf;
template <class T>
struct TargetOf<After<T>> {
    using Type = T;
};
template <class C, class T>
struct TargetOf<When<C, T>> : TargetOf<T> {
    static_assert(!kGuarded<T>);
};

template <class C>
bool active(const auto & a) {
    if constexpr (std::is_void_v<C>)
        return true;
    else
        return C::active(a);
}

template <class Nodes>
struct Wiring;

template <class... Ns>
struct Wiring<List<Ns...>> {
    using Nodes = List<Ns...>;
    using Tags = List<typename Ns::Tag...>;
    using Uses = List<typename Ns::Parameters...>;
    using Edges = ConcatLists<Inputs<Ns>...>;
    using Buffers = Distinct<BufferOf, typename Ns::Parameters...>;
    using Weights = Distinct<WeightsOf, typename Ns::Parameters...>;
    using Locals = Distinct<ScratchOf, typename Ns::Parameters...>;
    static_assert(unique(Tags{}), "duplicate node tag");
    static_assert(unique(ConcatLists<Buffers, Weights, Locals>{}), "conflicting resource roles");

    template <class N>
    static constexpr int kIndex = index_of<N>(Nodes{});

    template <class T>
    static consteval int lookup() {
        constexpr int i = index_of<T>(Tags{});
        static_assert(i >= 0, "unknown dependency target");
        return i;
    }

    template <class B>
    struct Stream {
        template <class E>
        struct Matches : std::is_same<B, typename E::Buffer> {};
        using Consumers = typename Filter<Matches, Edges>::Type;
        static constexpr int kWriter = first_user<Out<B>>(Uses{});
        static constexpr int kUpdate = first_user<Update<B>>(Uses{});
        static constexpr bool kShared = first_user<Shared<B>>(Uses{}) != -1;
        static constexpr int kSource = kUpdate < 0 ? kWriter : kUpdate;
        template <class E>
        static constexpr int kProducer = E::kOriginal ? kWriter : kSource;
        template <class E>
        struct Original : std::bool_constant<E::kOriginal> {};
        using Originals = typename Filter<Original, Consumers>::Type;
        static_assert(kUpdate >= 0 || !size(Originals{}), "original input requires update");
        static constexpr bool kInternal = used_at<In<B>>(kWriter, Uses{});

        template <class P, class... Ps>
        static consteval int occurrences(List<Ps...>) {
            return (0 + ... + std::is_same_v<P, Ps>);
        }
        static_assert(kSlots<B> > 0, "invalid depth");
        static_assert(kShared || !requires { B::kBytes; }, "kBytes is for shared buffers and weights");
        static_assert(!kShared || (kWriter < 0 && kUpdate < 0 && size(Consumers{}) == 0), "shared buffer is writable");
        static_assert(kShared || kWriter >= 0, "missing writer");
        static_assert(kShared || size(Consumers{}) != 0, "missing reader");
        static_assert((occurrences<Out<B>>(typename Ns::Parameters{}) + ... + 0) <= 1, "multiple writers");
        static_assert((occurrences<Update<B>>(typename Ns::Parameters{}) + ... + 0) <= 1, "multiple updates");

        static consteval bool internal_valid() {
            if constexpr (!kInternal)
                return true;
            else {
                using Owner = typename At<kWriter, Nodes>::Type;
                return Owner::kOnDriver && kSlots<B> == 1 && kUpdate < 0 &&
                       []<class... Es>(List<Es...>) {
                           return (std::is_same_v<Es, Reader<Owner, In<B>>> && ...);
                       }(Consumers{}) &&
                       []<class... Ps>(List<Ps...>) {
                           using Parts = List<Parameters<Ps, 1>...>;
                           return first_user<Out<B>>(Parts{}) < first_user<In<B>>(Parts{});
                       }(typename Owner::Primitives{});
            }
        }
        static_assert(internal_valid(), "invalid intermediate in fused node");
    };

    template <class E, class F>
    static consteval bool waits_for() {
        using S = Stream<typename F::Buffer>;
        return !S::kInternal && S::template kProducer<F> == kIndex<typename E::Node> &&
               std::is_same_v<typename F::Access, Exact> &&
               (std::is_void_v<typename F::Condition> || std::is_same_v<typename F::Condition, typename E::Condition>);
    }

    template <class E, class F>
    static consteval bool covers() {
        if constexpr (!std::is_same_v<typename E::Access, typename F::Access> ||
                      !std::is_void_v<typename F::Condition> || std::is_same_v<typename E::Node, typename F::Node>)
            return false;
        else
            return []<class... Ds>(List<Ds...>) { return (waits_for<E, Ds>() || ...); }(Inputs<typename F::Node>{});
    }

    template <class E>
    static constexpr bool kRedundantRelease = []<class... Fs>(List<Fs...>) {
        return (covers<E, Fs>() || ...);
    }(typename Stream<typename E::Buffer>::Consumers{});

    template <class E>
    static consteval int prefix() {
        int driver = -1;
        []<class... Fs>(List<Fs...>, int & found) {
            (
                [&] {
                    if constexpr (Fs::Node::kOnDriver && std::is_void_v<typename Fs::Condition> && waits_for<E, Fs>())
                        found = kIndex<typename Fs::Node>;
                }(),
                ...);
        }(Edges{}, driver);
        return driver;
    }

    static constexpr int kCount = sizeof...(Ns);
    template <class... Es>
    static auto patterns(List<Es...>) -> List<Exact, typename Es::Access...>;

    struct Dependencies {
        bool forward[kCount][kCount]{};
        bool observed[kCount]{};

        int mapping[kCount][kCount]{};
        bool mixed = false;

        constexpr void require(int node, int source, int pattern = 0) {
            if (forward[node][source] && mapping[node][source] != pattern) mixed = true;
            mapping[node][source] = pattern;
            forward[node][source] = true;
            observed[source] = true;
        }

        template <class B>
        constexpr void add_buffer() {
            using S = Stream<B>;
            if constexpr (S::kUpdate >= 0) {
                require(S::kUpdate, S::kWriter);
                [this]<class... Es>(List<Es...>) {
                    (require(S::kUpdate, kIndex<typename Es::Node>), ...);
                }(typename S::Originals{});
            }
            if constexpr (!S::kShared && !S::kInternal) {
                [this]<class... Es>(List<Es...>) {
                    (require(kIndex<typename Es::Node>, S::template kProducer<Es>,
                             index_of<typename Es::Access>(decltype(patterns(Edges{})){})),
                     ...);
                    ((observed[kIndex<typename Es::Node>] = true), ...);
                }(typename S::Consumers{});
            }
        }

        template <class N>
        constexpr void add_node() {
            [this]<class... Ds>(List<Ds...>) {
                (require(kIndex<N>, lookup<typename TargetOf<Ds>::Type>()), ...);
            }(typename N::Order{});
        }

        constexpr bool uniform() const {
            if (mixed) return false;
            int timeline[kCount]{};
            int parent[kCount + 1]{};
            int transform[kCount + 1]{};
            int count = 0;
            bool assigned[kCount]{};
            for (int n = 0; n < kCount; n++) {
                for (int i = 0; i < kCount; i++) {
                    if (assigned[i]) continue;
                    bool ready = true;
                    for (int j = 0; j < kCount; j++)
                        if (forward[i][j] && !assigned[j]) ready = false;
                    if (!ready) continue;
                    int time = -1;
                    for (int j = 0; j < kCount; j++) {
                        if (!forward[i][j]) continue;
                        int next = timeline[j];
                        const int map = mapping[i][j];
                        if (map) {
                            int slot = 1;
                            while (slot <= count && (parent[slot] != next || transform[slot] != map)) ++slot;
                            if (slot > count) {
                                if (time != -1) return false;
                                parent[slot] = next;
                                transform[slot] = map;
                                ++count;
                            }
                            next = slot;
                        }
                        if (time != -1 && time != next) return false;
                        time = next;
                    }
                    assigned[i] = true;
                    timeline[i] = time == -1 ? 0 : time;
                }
            }
            return true;
        }

        constexpr bool valid() const {
            auto closure = *this;
            for (int k = 0; k < kCount; k++) {
                for (int i = 0; i < kCount; i++) {
                    if (!closure.forward[i][k]) continue;
                    for (int j = 0; j < kCount; j++) closure.forward[i][j] |= closure.forward[k][j];
                }
                if (closure.forward[k][k]) return false;
            }
            return true;
        }
    };

    static constexpr auto kDependencies = []<class... Bs>(List<Bs...>) {
        Dependencies d{};
        (d.template add_buffer<Bs>(), ...);
        (d.template add_node<Ns>(), ...);
        return d;
    }(Buffers{});
    static_assert(kDependencies.valid(), "cyclic forward dependency");
};

}
}
