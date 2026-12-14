#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/schedule/graph/arena.h"
#include "dsp/schedule/graph/nodes.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/storage.h"

namespace benzene::schedule::detail {

template <class T, class A>
concept GivenIn = requires(const A & a) { T::address(a); };

template <class A, bool kGivenValue>
struct GivenAs {
    template <class T>
    struct Test : std::bool_constant<GivenIn<T, A> == kGivenValue> {};
};

template <class A, class L, class Root, class PlacedList, class GivenList>
struct Liveness;

template <class A, class L, class Root, class... Ts, class... Gs>
struct Liveness<A, L, Root, List<Ts...>, List<Gs...>> {
    static constexpr int kTensors = static_cast<int>(sizeof...(Ts));
    static constexpr int kGivenTensors = static_cast<int>(sizeof...(Gs));
    static constexpr int kLeaves = Root::kLeaves;
    static constexpr int kLoops = Root::kLoops;
    static_assert(kTensors >= 1 && kTensors <= arena::kMaximumTensors && kLeaves >= 1);

    template <class T>
    static constexpr int kIndex = index_of<T>(List<Ts..., Gs...>{});
    static constexpr uint64_t kStreamSet = ((IsStream<Ts>::value ? uint64_t{1} << kIndex<Ts> : 0) | ...);

    struct Collected {
        std::array<uint64_t, kLeaves> reads;
        std::array<uint64_t, kLeaves> writes;
        std::array<uint64_t, kLeaves> defines;
        std::array<size_t, kLeaves> step_bytes;
        std::array<int, kLoops + 1> begins;
        std::array<int, kLoops + 1> ends;
        int loops;
    };

    struct Collector {
        Collected collected;

        template <class Edge>
        constexpr void edge(int leaf) {
            using T = typename EdgeTensor<Edge>::Type;
            static_assert(kIndex<T> >= 0);
            if constexpr (!GivenIn<T, A>) {
                const uint64_t bit = uint64_t{1} << kIndex<T>;
                if (EdgeTensor<Edge>::kReads) collected.reads[leaf] |= bit;
                if (EdgeTensor<Edge>::kWrites) collected.writes[leaf] |= bit;
                if (EdgeTensor<Edge>::kWrites && !EdgeTensor<Edge>::kReads) collected.defines[leaf] |= bit;
            }
        }
        template <class... Edges>
        constexpr void leaf(int leaf, List<Edges...>, size_t step_bytes) {
            (edge<Edges>(leaf), ...);
            collected.step_bytes[leaf] = step_bytes;
        }
        constexpr void loop(int begin, int end) {
            collected.begins[collected.loops] = begin;
            collected.ends[collected.loops] = end;
            collected.loops++;
        }
    };

    static constexpr Collected kCollected = [] {
        Collector collector{};
        Root::visit(collector, 0);
        Collected collected = collector.collected;
        for (uint64_t streams = kStreamSet; streams != 0; streams &= streams - 1) {
            const uint64_t stream = streams & ~(streams - 1);
            uint64_t sources = 0;
            for (int leaf = 0; leaf < kLeaves; leaf++) {
                if ((collected.writes[leaf] & stream) != 0) {
                    sources = collected.reads[leaf];
                } else if ((collected.reads[leaf] & stream) != 0) {
                    collected.reads[leaf] |= sources;
                }
            }
        }
        return collected;
    }();

    struct Flow {
        using Uses = std::array<int, kTensors>;
        std::array<uint64_t, kLeaves> in_use;
        uint64_t before;

        static constexpr Uses sum(Uses a, const Uses & b) {
            for (int t = 0; t < kTensors; t++) a[t] += b[t];
            return a;
        }
        static constexpr Uses most(Uses a, const Uses & b) {
            for (int t = 0; t < kTensors; t++) a[t] = a[t] > b[t] ? a[t] : b[t];
            return a;
        }
        static constexpr Uses times(Uses a, int count) {
            for (int t = 0; t < kTensors; t++) a[t] *= count;
            return a;
        }
        template <class R>
        static constexpr int planned_count() {
            if constexpr (requires { R::count(L::planned()); }) {
                return R::count(L::planned());
            } else {
                return 1;
            }
        }
        constexpr Uses uses(int leaf) const {
            Uses uses{};
            for (int t = 0; t < kTensors; t++) {
                uses[t] = arena::member(kCollected.reads[leaf] | kCollected.writes[leaf], t) ? 1 : 0;
            }
            return uses;
        }

        template <class... Edges>
        static constexpr uint64_t tensors(List<Edges...>) {
            return ((EdgeTensor<Edges>::kSized || GivenIn<typename EdgeTensor<Edges>::Type, A>
                         ? 0
                         : uint64_t{1} << kIndex<typename EdgeTensor<Edges>::Type>) |
                    ... | uint64_t{0});
        }
        constexpr uint64_t leaf(int leaf, uint64_t after) {
            const uint64_t written_anew = kCollected.defines[leaf] & ~kCollected.reads[leaf];
            const uint64_t at = (after & ~written_anew) | kCollected.reads[leaf];
            in_use[leaf] |= at | after | kCollected.writes[leaf];
            return at;
        }
        constexpr void carry(int first, int last, uint64_t carried) {
            for (int leaf = first; leaf <= last; leaf++) in_use[leaf] |= carried;
        }
    };

    static constexpr Flow kFlow = [] {
        Flow flow{};
        flow.before = Root::live(flow, 0, 0, 0);
        return flow;
    }();

    static consteval auto analyze(const std::array<size_t, kTensors> & sizes) {
        arena::Lives<kTensors, kLeaves> lives{};
        lives.bytes = sizes;
        lives.step_bytes = kCollected.step_bytes;
        lives.uses = Root::uses(kFlow, 0);
        for (int t = 0; t < kTensors; t++) {
            int from = -1;
            for (int leaf = 0; leaf < kLeaves; leaf++) {
                if (!arena::member(kCollected.reads[leaf] | kCollected.writes[leaf], t)) continue;
                if (from < 0) from = leaf;
            }
            for (int loop = 0; loop < kCollected.loops; loop++) {
                if (kCollected.begins[loop] <= from && from <= kCollected.ends[loop] &&
                    kCollected.begins[loop] < from) {
                    from = kCollected.begins[loop];
                    loop = -1;
                }
            }
            for (int leaf = from < 0 ? kLeaves : from; leaf < kLeaves; leaf++) {
                if (arena::member(kFlow.in_use[leaf], t)) arena::use(lives, t, leaf, leaf);
            }
        }
        return lives;
    }
};

}
