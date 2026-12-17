#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph/arena.h"
#include "dsp/schedule/graph/liveness.h"
#include "dsp/schedule/list.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"

namespace benzene::schedule::detail {

struct GraphMemory {
    std::atomic<int> in_use{0};
    std::array<runtime::GrowingArray<uint8_t>, arena::kMaximumTensors> arenas;
    int reach = 0;
};

template <class T>
consteval bool counted() {
    if constexpr (requires { T::kCount; }) {
        return T::kCount > 0;
    } else {
        return false;
    }
}

template <class T, class A, class L>
concept Elastic = requires(const A & a, size_t room) { L::bytes(a, static_cast<const T *>(nullptr), room); };

template <class W, class A, class L>
concept SlottedIn = IsStream<W>::value &&
                    (kSizedInType<W> || requires(const A & a) { W::slots(a); } ||
                     requires(const A & a) { L::slots(a, static_cast<const W *>(nullptr)); });

template <class T, class A, class L>
concept MeasuredIn = !IsStream<T>::value &&
                     (counted<T>() || requires(const A & a) { T::bytes(a); } ||
                      requires(const A & a) { L::bytes(a, static_cast<const T *>(nullptr)); });

template <class T, class A, class L>
concept SizedIn = Elastic<T, A, L> || SlottedIn<T, A, L> || MeasuredIn<T, A, L>;

struct NoTensor {};

template <class A, class L, class Tensors>
struct Unsized {
    using Type = NoTensor;
};
template <class A, class L, class T, class... Ts>
struct Unsized<A, L, List<T, Ts...>> : Unsized<A, L, List<Ts...>> {};
template <class A, class L, class T, class... Ts>
    requires(!SizedIn<T, A, L>)
struct Unsized<A, L, List<T, Ts...>> {
    using Type = T;
};

template <class A, class L, class Root, class PlacedList, class GivenList>
class GraphPlacement;

template <class A, class L, class Root, class... Ts, class... Gs>
class GraphPlacement<A, L, Root, List<Ts...>, List<Gs...>> {
    using Analysis = Liveness<A, L, Root, List<Ts...>, List<Gs...>>;

  public:
    static constexpr int kTensors = Analysis::kTensors;
    static constexpr int kGivenTensors = Analysis::kGivenTensors;
    static constexpr int kLeaves = Analysis::kLeaves;
    static constexpr int kLoops = Analysis::kLoops;
    static constexpr size_t kAlignment = 128;

    template <class T>
    static constexpr int kIndex = Analysis::template kIndex<T>;
    template <class T>
    static constexpr bool kHeld = contains<T>(typename Root::Held{});
    template <class T>
    static constexpr bool kPinned = [] {
        if constexpr (kHeld<T>) {
            return true;
        } else {
            return T::kMemory == Memory::kVtcm;
        }
    }();
    template <class T>
    static constexpr bool kInDdr = [] {
        if constexpr (kHeld<T>) {
            return false;
        } else {
            return T::kMemory == Memory::kDdr;
        }
    }();
    template <class T>
    static constexpr bool kElastic = Elastic<T, A, L>;
    template <class T>
    static constexpr bool kAnchor = [] {
        if constexpr (requires { T::kAnchor; })
            return T::kAnchor;
        else
            return false;
    }();

    using StreamTensors = typename Filter<IsStream, List<Ts...>>::Type;
    static constexpr int kStreams = size(StreamTensors{});

    template <class W>
    [[gnu::always_inline]] static constexpr Slots<W> slots_of(const A & a) {
        if constexpr (kSizedInType<W>) {
            return {W::kSlots, W::kSlotBytes};
        } else if constexpr (requires { W::slots(a); }) {
            return W::slots(a);
        } else {
            return L::slots(a, static_cast<const W *>(nullptr));
        }
    }

    template <class T>
    [[gnu::always_inline]] static constexpr size_t bytes(const A & a, size_t room) {
        if constexpr (kElastic<T>) {
            return round_up(L::bytes(a, static_cast<const T *>(nullptr), room), kAlignment);
        } else if constexpr (IsStream<T>::value) {
            const Slots<T> slots = slots_of<T>(a);
            return static_cast<size_t>(slots.count) * round_up(slots.bytes, kAlignment);
        } else if constexpr (requires { T::bytes(a); }) {
            static_assert(!counted<T>(), "a size in the type or from the arguments");
            return round_up(T::bytes(a), kAlignment);
        } else if constexpr (counted<T>()) {
            return round_up(T::kCount * sizeof(typename T::Element), kAlignment);
        } else {
            return round_up(L::bytes(a, static_cast<const T *>(nullptr)), kAlignment);
        }
    }

    static constexpr uint64_t kAll = kTensors == 64 ? ~uint64_t{0} : (uint64_t{1} << kTensors) - 1;
    static constexpr uint64_t kHeldSet = ((kHeld<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kPinnedSet = ((kPinned<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kInDdrSet = ((kInDdr<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kElasticSet = ((kElastic<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static constexpr uint64_t kAnchorSet = ((kAnchor<Ts> ? uint64_t{1} << kIndex<Ts> : 0) | ...);
    static_assert((!kHeld<Gs> && ...), "a held region is placed by the graph");
    static_assert((kElasticSet & ~kHeldSet) == 0, "only a held region takes the room that is left");

    static constexpr auto kLives = [] {
        const A planned = L::planned();
        return Analysis::analyze({bytes<Ts>(planned, 0)...});
    }();

    struct Classes {
        std::array<int, kLeaves> of;
        std::array<uint64_t, kLeaves> sets;
        int count;
    };
    static constexpr Classes kClasses = [] {
        Classes classes{};
        for (int leaf = 0; leaf < kLeaves; leaf++) {
            const uint64_t set = kLives.in_use[leaf] & ~kInDdrSet;
            int k = 0;
            while (k < classes.count && classes.sets[k] != set) k++;
            if (k == classes.count) classes.sets[classes.count++] = set;
            classes.of[leaf] = k;
        }
        return classes;
    }();
    static constexpr int kClassCount = kClasses.count;

    static constexpr arena::Overlaps<kTensors> kOverlaps = arena::overlaps(kLives);
    static constexpr uint64_t kOptionalSet = kAll & ~kPinnedSet & ~kInDdrSet;
    static constexpr uint64_t kVtcmSet =
        arena::chosen(kLives, kPinnedSet, kOptionalSet, kElasticSet, kVtcmBytes, kAnchorSet);
    static constexpr arena::Tiers kTiers{kPinnedSet & ~kElasticSet, kOptionalSet & ~kVtcmSet, kElasticSet, kAnchorSet};
    static constexpr arena::Plan<kTensors> kVtcmPlan = arena::plan(kLives, kOverlaps, kAll & ~kInDdrSet, kTiers);
    static constexpr arena::Firm kFirm{arena::steps(kVtcmPlan), kOverlaps.with.data(), kPinnedSet, kElasticSet};
    static constexpr uint64_t kOutsideSet = (kOptionalSet | kInDdrSet) & ~kVtcmSet;
    static constexpr std::array<uint64_t, kTensors> kPlannedBelow =
        arena::top_members<kTensors>(kVtcmPlan.below.data(), kVtcmSet, kVtcmPlan.below.data());
    static constexpr std::array<uint64_t, kClassCount> kPlannedExtentTops =
        arena::top_members<kClassCount>(kClasses.sets.data(), kVtcmSet, kVtcmPlan.below.data());
    static constexpr std::array<size_t, kClassCount> kNoNeeds{};

    template <int kTensor>
    static constexpr size_t kShare = [] {
        size_t share = 0;
        for (int t = 0; t < kTensors; t++) {
            if (arena::member(kElasticSet & kOverlaps.with[kTensor], t)) share++;
        }
        return share;
    }();

    struct Shape {
        using Refilled = List<>;
        const A & a;
        const size_t * sizes;
        uint64_t resident;

        template <class T>
        [[gnu::always_inline]] bool in_vtcm() const {
            if constexpr (kIndex<T> >= kTensors) return false;
            return arena::member(resident, kIndex<T>);
        }

        template <class R>
        [[gnu::always_inline]] uint8_t * slot(const Sized<R> *) const {
            static_assert(kIndex<R> >= 0);
            return reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(sizes[kIndex<R>]));
        }
    };

    struct Storage {
        uint8_t * bases[kTensors + kGivenTensors];
        size_t sizes[kTensors + kGivenTensors];
        size_t extents[kClassCount];
        size_t total;
        uint64_t resident;
    };

    [[gnu::always_inline]] static runtime::Status place(runtime::Session & session, GraphMemory & kept, const A & a,
                                                        Storage & storage, StreamState * streams) {
        static_assert((Analysis::kFlow.before & Analysis::kStreamSet) == 0,
                      "a stream needs Start on every path before use");
        static_assert((Analysis::kFlow.before & ~kHeldSet) == 0,
                      "an entry reads the tensors that earlier entries wrote");
        static_assert(elastic_together(), "the regions that share the room left are in use over the same entries");
        static_assert(elastic_above(), "the regions that take the room left lie above the tensors they overlap");
        static_assert(arena::fits(kLives, arena::plan(kLives, kOverlaps, kPinnedSet, kTiers), kPinnedSet, kVtcmBytes),
                      "the tensors that must be in VTCM fit it at the planned sizes");

        const uintptr_t base = reinterpret_cast<uintptr_t>(session.vtcm());
        const uintptr_t top = (base + session.vtcm_bytes()) / kRegionAlignment * kRegionAlignment;
        auto & [bases, sizes, extents, total, resident] = storage;
        total = top > base ? top - base : 0;
        (given<Gs>(a, bases), ...);
        if (!size_streams(a, streams, StreamTensors{})) return std::unexpected(runtime::Error::kBadParameter);
        const std::array<size_t, kTensors> tensor_bytes = {least_bytes<Ts>(a, streams)...};

        size_t needs[kClassCount] = {};
        Placement before{};
        arena::Stacks stacks;
        bool planned = place_as_planned(a, tensor_bytes.data(), kNoNeeds.data(), nullptr, total, before, extents);
        if (!(planned ? settle_as_planned(kept, top, tensor_bytes.data(), before, stacks, bases, sizes)
                      : place_by_fit(a, kept, top, total, tensor_bytes.data(), needs, nullptr, before, stacks, extents,
                                     bases, sizes))) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
        need_all(a, tensor_bytes.data(), sizes, total, before, needs);
        Placement placement{};
        planned = planned && place_again_as_planned(a, tensor_bytes.data(), needs, before, total, placement, extents);
        if (!(planned ? settle_elastic(top, placement, bases, sizes)
                      : place_again_by_fit(a, kept, top, total, tensor_bytes.data(), needs, before, placement, stacks,
                                           extents, bases, sizes))) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
        resident = placement.in_vtcm;
        open_streams(bases, streams, StreamTensors{});
        return {};
    }

  private:
    template <class... Ws>
    [[gnu::always_inline]] static bool size_streams(const A & a, StreamState * states, List<Ws...>) {
        bool fit = true;
        ((fit = fit && size_stream<Ws>(a, states[index_of<Ws>(StreamTensors{})])), ...);
        return fit;
    }

    template <class W>
    [[gnu::always_inline]] static bool size_stream(const A & a, StreamState & state) {
        const Slots<W> slots = slots_of<W>(a);
        if (slots.count < 1 || slots.count > kMaximumSlots || slots.bytes > kVtcmBytes) return false;
        state = StreamState(slots.count, round_up(slots.bytes, kAlignment));
        return true;
    }

    template <class T>
    [[gnu::always_inline]] static size_t least_bytes(const A & a, const StreamState * states) {
        if constexpr (IsStream<T>::value) {
            return states[index_of<T>(StreamTensors{})].bytes();
        } else {
            return bytes<T>(a, 0);
        }
    }

    template <class... Ws>
    [[gnu::always_inline]] static void open_streams(uint8_t * const * bases, StreamState * states, List<Ws...>) {
        (states[index_of<Ws>(StreamTensors{})].place(bases[kIndex<Ws>]), ...);
    }

    struct Placement {
        std::array<size_t, kTensors> begin;
        std::array<size_t, kTensors> end;
        std::array<size_t, kTensors> room;
        uint64_t in_vtcm;
    };

    struct Planning : Shape {
        static constexpr bool kPlanning = true;
        size_t total;
        const size_t * ends;
        const size_t * minimum;

        using Shape::slot;
        template <class Edge>
        uint8_t * slot(const Edge *) const {
            return nullptr;
        }

        template <int kLeaf>
        [[gnu::always_inline]] size_t vtcm_budget() const {
            constexpr uint64_t kRequired = kClasses.sets[kClasses.of[kLeaf]] & kPinnedSet;
            size_t used = arena::highest_end(kRequired & ~kElasticSet, ends);
            for (uint64_t left = kRequired & kElasticSet; left; left &= left - 1) {
                const size_t bytes = minimum[std::countr_zero(left)];
                if (used >= total || bytes > total - used) return 0;
                used += bytes;
            }
            return total > used ? total - used : 0;
        }
        template <int kLeaf>
        void need(size_t * bytes, size_t leaf_bytes) const {
            constexpr int kClass = kClasses.of[kLeaf];
            if (leaf_bytes > bytes[kClass]) bytes[kClass] = leaf_bytes;
        }
        template <int kFirst, int kCount>
        void fixed(size_t * bytes) const {
            [&]<size_t... kOffset>(std::index_sequence<kOffset...>) {
                (need<kFirst + kOffset>(bytes, kLives.step_bytes[kFirst + kOffset]), ...);
            }(std::make_index_sequence<kCount>{});
        }
    };

    static consteval bool elastic_together() {
        for (int a = 0; a < kTensors; a++) {
            for (int b = 0; b < kTensors; b++) {
                if (!arena::member(kElasticSet, a) || !arena::member(kElasticSet, b)) continue;
                if (!arena::member(kOverlaps.with[a], b)) continue;
                for (int leaf = 0; leaf < kLeaves; leaf++) {
                    if (arena::member(kLives.in_use[leaf], a) != arena::member(kLives.in_use[leaf], b)) return false;
                }
            }
        }
        return true;
    }

    template <class T>
    [[gnu::always_inline]] static void given(const A & a, uint8_t ** bases) {
        bases[kIndex<T>] = const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(T::address(a)));
    }

    static consteval bool elastic_above() {
        for (int t = 0; t < kTensors; t++) {
            if (!arena::member(kElasticSet, t) && (kVtcmPlan.below[t] & kElasticSet) != 0) return false;
        }
        return true;
    }

    template <int kTensor, size_t... kClass>
    [[gnu::always_inline]] static size_t most_need(const size_t * needs, std::index_sequence<kClass...>) {
        size_t most = 0;
        ((most = arena::member(kClasses.sets[kClass], kTensor) && needs[kClass] > most ? needs[kClass] : most), ...);
        return most;
    }

    template <int kElasticTensor>
    [[gnu::always_inline]] static void keep_free(const size_t * tensor_bytes, const size_t * needs, size_t & most,
                                                 size_t & least) {
        const size_t need = most_need<kElasticTensor>(needs, std::make_index_sequence<kClassCount>{});
        if (need > most) most = need;
        least += tensor_bytes[kElasticTensor];
    }

    template <int kTensor, size_t... kOther>
    [[gnu::always_inline]] static size_t kept_free(const size_t * tensor_bytes, const size_t * needs,
                                                   std::index_sequence<kOther...>) {
        constexpr uint64_t kAbove = kElasticSet & kOverlaps.with[kTensor];
        size_t most = most_need<kTensor>(needs, std::make_index_sequence<kClassCount>{});
        size_t least = 0;
        ((arena::member(kAbove, kOther) ? keep_free<static_cast<int>(kOther)>(tensor_bytes, needs, most, least)
                                        : void()),
         ...);
        return most + least;
    }

    template <uint64_t kBelow, size_t... kOther>
    [[gnu::always_inline]] static size_t end_below(const std::array<size_t, kTensors> & ends,
                                                   std::index_sequence<kOther...>) {
        size_t highest = 0;
        ((highest = arena::member(kBelow, kOther) && ends[kOther] > highest ? ends[kOther] : highest), ...);
        return highest;
    }

    template <int kTensor>
    [[gnu::always_inline]] static void place_elastic(const A & a, const size_t * needs, const Placement * before,
                                                     size_t total, Placement & at) {
        using T = typename At<kTensor, List<Ts...>>::Type;
        if constexpr (kElastic<T>) {
            constexpr uint64_t kBelow = kVtcmPlan.below[kTensor];
            constexpr auto kOthers = std::make_index_sequence<kTensors>{};
            const size_t taken = end_below<kBelow & ~kElasticSet>(at.end, kOthers) +
                                 most_need<kTensor>(needs, std::make_index_sequence<kClassCount>{});
            size_t each = total > taken ? (total - taken) / kShare<kTensor> / kAlignment * kAlignment : 0;
            if (before != nullptr && each > before->room[kTensor]) each = before->room[kTensor];
            at.room[kTensor] = each;
            at.begin[kTensor] = end_below<kBelow>(at.end, kOthers);
            at.end[kTensor] = at.begin[kTensor] + bytes<T>(a, each);
            at.in_vtcm |= uint64_t{1} << kTensor;
        }
    }

    template <int kTensor>
    [[gnu::always_inline]] static bool place_planned_tensor(const A & a, const size_t * tensor_bytes,
                                                            const size_t * needs, const Placement * before,
                                                            size_t total, Placement & at) {
        using T = typename At<kTensor, List<Ts...>>::Type;
        if constexpr (kElastic<T>) {
            place_elastic<kTensor>(a, needs, before, total, at);
            return true;
        } else {
            constexpr auto kOthers = std::make_index_sequence<kTensors>{};
            const size_t begin = end_below<kPlannedBelow[kTensor]>(at.end, kOthers);
            const size_t end = begin + tensor_bytes[kTensor];
            const bool kept = kPinned<T> || end + kept_free<kTensor>(tensor_bytes, needs, kOthers) <= total;
            if constexpr (arena::member(kVtcmSet, kTensor)) {
                at.begin[kTensor] = begin;
                at.end[kTensor] = end;
                return kept;
            } else {
                return !kept;
            }
        }
    }

    template <size_t... kStep>
    [[gnu::always_inline]] static bool place_planned_each(const A & a, const size_t * tensor_bytes,
                                                          const size_t * needs, const Placement * before, size_t total,
                                                          Placement & at, std::index_sequence<kStep...>) {
        bool planned = true;
        ((planned = place_planned_tensor<kVtcmPlan.order[kStep]>(a, tensor_bytes, needs, before, total, at) && planned),
         ...);
        return planned;
    }

    template <size_t... kClass>
    [[gnu::always_inline]] static bool extents_fit(const size_t * needs, size_t total, const Placement & at,
                                                   size_t * extents, std::index_sequence<kClass...>) {
        ((extents[kClass] = end_below<kPlannedExtentTops[kClass]>(at.end, std::make_index_sequence<kTensors>{})), ...);
        bool fit = true;
        ((fit = fit && extents[kClass] + needs[kClass] <= total), ...);
        return fit;
    }

    [[gnu::always_inline]] static bool place_as_planned(const A & a, const size_t * tensor_bytes, const size_t * needs,
                                                        const Placement * before, size_t total, Placement & at,
                                                        size_t * extents) {
        at.in_vtcm = kVtcmSet;
        const bool planned =
            place_planned_each(a, tensor_bytes, needs, before, total, at, std::make_index_sequence<kVtcmPlan.count>{});
        return extents_fit(needs, total, at, extents, std::make_index_sequence<kClassCount>{}) && planned;
    }

    [[gnu::always_inline]] static bool place_again_as_planned(const A & a, const size_t * tensor_bytes,
                                                              const size_t * needs, const Placement & before,
                                                              size_t total, Placement & at, size_t * extents) {
        if constexpr (kElasticSet == 0) {
            at.in_vtcm = before.in_vtcm;
            bool fit = true;
            for (int k = 0; k < kClassCount; k++) fit = fit && extents[k] + needs[k] <= total;
            return fit;
        } else {
            return place_as_planned(a, tensor_bytes, needs, &before, total, at, extents);
        }
    }

    template <class T>
    [[gnu::always_inline]] static void locate_planned(const Placement & placement, const size_t * tensor_bytes,
                                                      const arena::Stacks & stacks, uintptr_t top,
                                                      uint8_t * const * memory, uint8_t ** bases, size_t * sizes) {
        constexpr int kTensor = kIndex<T>;
        if constexpr (arena::member(kVtcmSet, kTensor)) {
            bases[kTensor] = reinterpret_cast<uint8_t *>(top - placement.end[kTensor]);
            sizes[kTensor] = placement.end[kTensor] - placement.begin[kTensor];
        } else {
            bases[kTensor] = memory[stacks.of[kTensor]] + stacks.offsets[kTensor];
            sizes[kTensor] = tensor_bytes[kTensor];
        }
    }

    [[gnu::always_inline]] static bool reserve_stacks(GraphMemory & kept, arena::Stacks & stacks, uint8_t ** memory) {
        std::array<size_t, arena::kMaximumTensors> capacities;
        for (int s = 0; s < kept.reach; s++) capacities[s] = kept.arenas[s].capacity();
        arena::choose_slots(capacities.data(), kept.reach, stacks);
        for (int k = 0; k < stacks.count; k++) {
            const int slot = stacks.slots[k];
            if (stacks.extents[k] == 0) {
                memory[k] = nullptr;
                continue;
            }
            if (slot < 0) return false;
            memory[k] = kept.arenas[slot].reserve(stacks.extents[k]);
            if (memory[k] == nullptr) return false;
            if (slot >= kept.reach) kept.reach = slot + 1;
        }
        return true;
    }

    [[gnu::always_inline]] static bool settle_as_planned(GraphMemory & kept, uintptr_t top, const size_t * tensor_bytes,
                                                         const Placement & placement, arena::Stacks & stacks,
                                                         uint8_t ** bases, size_t * sizes) {
        std::array<uint8_t *, arena::kMaximumTensors> memory;
        if constexpr (kOutsideSet != 0) {
            arena::stack(kOutsideSet, tensor_bytes, kOverlaps.with.data(), stacks);
            if (!reserve_stacks(kept, stacks, memory.data())) return false;
        }
        (locate_planned<Ts>(placement, tensor_bytes, stacks, top, memory.data(), bases, sizes), ...);
        return true;
    }

    template <class T>
    [[gnu::always_inline]] static void locate_elastic(const Placement & placement, uintptr_t top, uint8_t ** bases,
                                                      size_t * sizes) {
        if constexpr (kElastic<T>) {
            constexpr int kTensor = kIndex<T>;
            bases[kTensor] = reinterpret_cast<uint8_t *>(top - placement.end[kTensor]);
            sizes[kTensor] = placement.end[kTensor] - placement.begin[kTensor];
        }
    }

    [[gnu::always_inline]] static bool settle_elastic(uintptr_t top, const Placement & placement, uint8_t ** bases,
                                                      size_t * sizes) {
        (locate_elastic<Ts>(placement, top, bases, sizes), ...);
        return true;
    }

    template <size_t... kStep>
    [[gnu::always_inline]] static void place_elastic_each(const A & a, const size_t * needs, const Placement * before,
                                                          size_t total, Placement & at, std::index_sequence<kStep...>) {
        (place_elastic<kVtcmPlan.order[kStep]>(a, needs, before, total, at), ...);
    }

    [[gnu::noinline, gnu::cold]] static bool place_by_fit(const A & a, GraphMemory & kept, uintptr_t top, size_t total,
                                                          const size_t * tensor_bytes, const size_t * needs,
                                                          const Placement * before, Placement & at,
                                                          arena::Stacks & stacks, size_t * extents, uint8_t ** bases,
                                                          size_t * sizes) {
        size_t tensor_needs[kTensors] = {};
        arena::spread_needs(kClasses.sets.data(), needs, kClassCount, tensor_needs);
        at = {};
        at.in_vtcm = arena::place_firm(kFirm, tensor_bytes, tensor_needs, total, at.begin.data(), at.end.data());
        place_elastic_each(a, needs, before, total, at, std::make_index_sequence<kVtcmPlan.count>{});
        if (!arena::extents_fit(kClasses.sets.data(), needs, kClassCount, at.end.data(), total, extents)) return false;
        arena::stack(kAll & ~at.in_vtcm, tensor_bytes, kOverlaps.with.data(), stacks);
        std::array<uint8_t *, arena::kMaximumTensors> memory;
        if (!reserve_stacks(kept, stacks, memory.data())) return false;
        arena::locate(kAll, at.in_vtcm, {at.begin.data(), at.end.data()}, tensor_bytes, top, memory.data(), stacks,
                      bases, sizes);
        return true;
    }

    [[gnu::noinline]] static void need_all(const A & a, const size_t * minimum, const size_t * sizes, size_t total,
                                           const Placement & placement, size_t * needs) {
        Root::template need<0>(Planning{{a, sizes, placement.in_vtcm}, total, placement.end.data(), minimum}, needs);
    }

    [[gnu::noinline, gnu::cold]] static bool place_again_by_fit(const A & a, GraphMemory & kept, uintptr_t top,
                                                                size_t total, const size_t * tensor_bytes,
                                                                const size_t * needs, const Placement & before,
                                                                Placement & at, arena::Stacks & stacks,
                                                                size_t * extents, uint8_t ** bases, size_t * sizes) {
        auto fits = [&](const Placement & measured) {
            if (at.in_vtcm == measured.in_vtcm) return true;
            size_t actual[kClassCount]{};
            need_all(a, tensor_bytes, sizes, total, at, actual);
            if (arena::extents_fit(kClasses.sets.data(), actual, kClassCount, at.end.data(), total, extents))
                return true;
            const Placement current = at;
            at.in_vtcm = 0;
            need_all(a, tensor_bytes, sizes, total, at, actual);
            return place_by_fit(a, kept, top, total, tensor_bytes, actual, &current, at, stacks, extents, bases, sizes);
        };
        if (place_by_fit(a, kept, top, total, tensor_bytes, needs, nullptr, at, stacks, extents, bases, sizes)) {
            if (at.in_vtcm == before.in_vtcm) return true;
            const Placement grown = at;
            size_t grown_needs[kClassCount] = {};
            need_all(a, tensor_bytes, sizes, total, grown, grown_needs);
            if (place_by_fit(a, kept, top, total, tensor_bytes, grown_needs, &grown, at, stacks, extents, bases, sizes))
                return fits(grown);
        }
        return place_by_fit(a, kept, top, total, tensor_bytes, needs, &before, at, stacks, extents, bases, sizes) &&
               fits(before);
    }
};

}
