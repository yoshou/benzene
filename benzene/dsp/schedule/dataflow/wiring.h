#pragma once

#include <type_traits>

#include "dsp/schedule/dataflow/buffers.h"
#include "dsp/schedule/dataflow/nodes.h"
#include "dsp/schedule/dataflow/parameters.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/primitive.h"

namespace benzene::schedule::detail {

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
    static_assert(unique(ConcatLists<Buffers, Weights, Locals>{}), "conflicting storage roles");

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
