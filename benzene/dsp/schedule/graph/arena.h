#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace benzene::schedule::arena {

constexpr int kMaximumTensors = 64;

template <int kTensors, int kSteps>
struct Lives {
    std::array<size_t, kTensors> bytes;
    std::array<uint64_t, kSteps> in_use;
    std::array<int, kTensors> uses;
    std::array<size_t, kSteps> step_bytes;
};

template <int kTensors>
struct Overlaps {
    std::array<uint64_t, kTensors> with;
    std::array<int, kTensors> steps;
};

template <int kTensors>
struct Plan {
    std::array<int, kTensors> order;
    std::array<uint64_t, kTensors> below;
    std::array<size_t, kTensors> offsets;
    int count;
    size_t peak;
};

struct Tiers {
    uint64_t first;
    uint64_t rest;
    uint64_t last;
    uint64_t preferred = 0;
};

constexpr bool member(uint64_t set, int tensor) {
    return (set >> tensor & 1) != 0;
}

constexpr uint64_t top_members(uint64_t set, uint64_t placed, const uint64_t * below) {
    uint64_t top = set & placed;
    for (uint64_t left = top; left != 0; left &= left - 1) top &= ~below[std::countr_zero(left)];
    return top;
}

template <size_t kSets>
constexpr std::array<uint64_t, kSets> top_members(const uint64_t * sets, uint64_t placed, const uint64_t * below) {
    std::array<uint64_t, kSets> tops{};
    for (size_t k = 0; k < kSets; k++) tops[k] = top_members(sets[k], placed, below);
    return tops;
}

constexpr int tier(const Tiers & tiers, int tensor) {
    return member(tiers.first, tensor) ? 0 : member(tiers.last, tensor) ? 3 : member(tiers.rest, tensor) ? 2 : 1;
}

template <int kTensors, int kSteps>
constexpr void use(Lives<kTensors, kSteps> & lives, int tensor, int first, int last) {
    for (int step = first; step <= last; step++) lives.in_use[step] |= uint64_t{1} << tensor;
}

template <int kTensors, int kSteps>
constexpr Overlaps<kTensors> overlaps(const Lives<kTensors, kSteps> & lives) {
    Overlaps<kTensors> overlaps{};
    for (int step = 0; step < kSteps; step++) {
        for (uint64_t here = lives.in_use[step]; here != 0; here &= here - 1) {
            const int t = std::countr_zero(here);
            overlaps.with[t] |= lives.in_use[step];
            overlaps.steps[t]++;
        }
    }
    return overlaps;
}

template <int kTensors>
struct Ranking {
    std::array<int, kTensors> tiers;
    std::array<int, kTensors> order;
    int count;
};

template <int kTensors, int kSteps>
constexpr Ranking<kTensors> ranking(const Lives<kTensors, kSteps> & lives, uint64_t members, const Tiers & tiers) {
    Ranking<kTensors> ranking{};
    for (int t = 0; t < kTensors; t++) ranking.tiers[t] = tier(tiers, t);
    uint64_t ranked = 0;
    while (true) {
        int next = -1;
        for (uint64_t left = members & ~ranked; left != 0; left &= left - 1) {
            const int t = std::countr_zero(left);
            const bool pref_t = member(tiers.preferred, t);
            const bool pref_next = next >= 0 && member(tiers.preferred, next);
            const bool sooner = next < 0 || ranking.tiers[t] < ranking.tiers[next] ||
                                (ranking.tiers[t] == ranking.tiers[next] &&
                                 (pref_t != pref_next ? pref_t : lives.bytes[t] > lives.bytes[next]));
            if (sooner) next = t;
        }
        if (next < 0) return ranking;
        ranked |= uint64_t{1} << next;
        ranking.order[ranking.count++] = next;
    }
}

template <int kTensors, int kSteps>
constexpr void place(const Lives<kTensors, kSteps> & lives, const Overlaps<kTensors> & overlaps,
                     const Ranking<kTensors> & ranking, uint64_t members, Plan<kTensors> & plan) {
    uint64_t placed = 0;
    for (int k = 0; k < ranking.count; k++) {
        const int next = ranking.order[k];
        if (!member(members, next)) continue;
        const uint64_t around = placed & overlaps.with[next];
        const int level = ranking.tiers[next];
        size_t offset = 0;
        bool moved = true;
        while (moved) {
            moved = false;
            for (uint64_t left = around; left != 0; left &= left - 1) {
                const int t = std::countr_zero(left);
                const size_t end = plan.offsets[t] + lives.bytes[t];
                const bool above = level >= 2 || ranking.tiers[t] < level;
                const bool blocks = above ? offset < end : offset < end && plan.offsets[t] < offset + lives.bytes[next];
                if (blocks) {
                    offset = end;
                    moved = true;
                }
            }
        }
        plan.offsets[next] = offset;
        placed |= uint64_t{1} << next;
        if (offset + lives.bytes[next] > plan.peak) plan.peak = offset + lives.bytes[next];
    }
}

template <int kTensors, int kSteps>
constexpr Plan<kTensors> plan(const Lives<kTensors, kSteps> & lives, const Overlaps<kTensors> & overlaps,
                              uint64_t members, const Tiers & tiers) {
    const Ranking<kTensors> ranked = ranking(lives, members, tiers);
    Plan<kTensors> plan{};
    place(lives, overlaps, ranked, members, plan);
    uint64_t ordered = 0;
    while (true) {
        int next = -1;
        for (uint64_t left = members & ~ordered; left != 0; left &= left - 1) {
            const int t = std::countr_zero(left);
            const bool sooner = next < 0 || plan.offsets[t] < plan.offsets[next] ||
                                (plan.offsets[t] == plan.offsets[next] && ranked.tiers[t] < ranked.tiers[next]);
            if (sooner) next = t;
        }
        if (next < 0) break;
        plan.below[next] = ordered & overlaps.with[next];
        ordered |= uint64_t{1} << next;
        plan.order[plan.count++] = next;
    }
    return plan;
}

template <int kTensors, int kSteps>
constexpr Plan<kTensors> plan(const Lives<kTensors, kSteps> & lives, uint64_t members, const Tiers & tiers) {
    return plan(lives, overlaps(lives), members, tiers);
}

template <int kTensors, int kSteps>
constexpr bool fits(const Lives<kTensors, kSteps> & lives, const Plan<kTensors> & plan, uint64_t members,
                    size_t total) {
    for (int step = 0; step < kSteps; step++) {
        size_t extent = 0;
        for (uint64_t here = members & lives.in_use[step]; here != 0; here &= here - 1) {
            const int t = std::countr_zero(here);
            const size_t end = plan.offsets[t] + lives.bytes[t];
            if (end > extent) extent = end;
        }
        if (extent + lives.step_bytes[step] > total) return false;
    }
    return true;
}

enum class Order : uint8_t {
    kSmallest,
    kBusiest,
};

template <int kTensors, int kSteps>
constexpr bool sooner(const Lives<kTensors, kSteps> & lives, const Overlaps<kTensors> & overlaps, Order order, int a,
                      int b) {
    if (order == Order::kSmallest) return lives.bytes[a] < lives.bytes[b];
    const int64_t left = static_cast<int64_t>(lives.uses[a]) * overlaps.steps[b];
    const int64_t right = static_cast<int64_t>(lives.uses[b]) * overlaps.steps[a];
    return left > right || (left == right && lives.bytes[a] > lives.bytes[b]);
}

template <int kTensors, int kSteps>
constexpr uint64_t traffic(const Lives<kTensors, kSteps> & lives, uint64_t members) {
    uint64_t sum = 0;
    for (uint64_t left = members; left != 0; left &= left - 1) {
        const int t = std::countr_zero(left);
        sum += static_cast<uint64_t>(lives.bytes[t]) * static_cast<uint64_t>(lives.uses[t]);
    }
    return sum;
}

template <int kTensors, int kSteps>
constexpr uint64_t chosen(const Lives<kTensors, kSteps> & lives, const Overlaps<kTensors> & overlaps, uint64_t kept,
                          uint64_t candidates, uint64_t last_members, size_t total, Order order,
                          uint64_t preferred = 0) {
    const Ranking<kTensors> ranked =
        ranking(lives, kept | candidates, Tiers{kept & ~last_members, 0, last_members, preferred});
    uint64_t set = kept;
    uint64_t tried = 0;
    while (true) {
        int next = -1;
        for (uint64_t left = candidates & ~tried; left != 0; left &= left - 1) {
            const int t = std::countr_zero(left);
            if (next < 0 || sooner(lives, overlaps, order, t, next)) next = t;
        }
        if (next < 0) break;
        tried |= uint64_t{1} << next;
        const uint64_t with = set | uint64_t{1} << next;
        Plan<kTensors> trial{};
        place(lives, overlaps, ranked, with, trial);
        if (fits(lives, trial, with, total)) set = with;
    }
    return set;
}

template <int kTensors, int kSteps>
constexpr uint64_t chosen(const Lives<kTensors, kSteps> & lives, uint64_t kept, uint64_t candidates,
                          uint64_t last_members, size_t total, uint64_t preferred = 0) {
    const Overlaps<kTensors> together = overlaps(lives);
    const uint64_t busiest = chosen(lives, together, kept, candidates, last_members, total, Order::kBusiest, preferred);
    const uint64_t smallest =
        chosen(lives, together, kept, candidates, last_members, total, Order::kSmallest, preferred);
    return traffic(lives, busiest) >= traffic(lives, smallest) ? busiest : smallest;
}

struct Steps {
    const int * order;
    const uint64_t * below;
    int count;
};

template <int kTensors>
constexpr Steps steps(const Plan<kTensors> & plan) {
    return {plan.order.data(), plan.below.data(), plan.count};
}

struct Firm {
    Steps steps;
    const uint64_t * overlaps;
    uint64_t pinned;
    uint64_t elastic;
};

struct Spans {
    const size_t * begins;
    const size_t * ends;
};

inline size_t highest_end(uint64_t set, const size_t * ends) {
    size_t highest = 0;
    for (; set != 0; set &= set - 1) {
        const size_t end = ends[std::countr_zero(set)];
        if (end > highest) highest = end;
    }
    return highest;
}

[[gnu::noinline]] inline uint64_t place_firm(const Firm & firm, const size_t * bytes, const size_t * needs,
                                             size_t total, size_t * begins, size_t * ends) {
    uint64_t placed = 0;
    for (int step = 0; step < firm.steps.count; step++) {
        const int t = firm.steps.order[step];
        if (member(firm.elastic, t)) continue;
        const size_t begin = highest_end(firm.steps.below[t], ends);
        const size_t end = begin + bytes[t];
        if (!member(firm.pinned, t)) {
            size_t need = needs[t];
            size_t least = 0;
            for (uint64_t above = firm.elastic & firm.overlaps[t]; above != 0; above &= above - 1) {
                const int elastic = std::countr_zero(above);
                if (needs[elastic] > need) need = needs[elastic];
                least += bytes[elastic];
            }
            if (end + need + least > total) continue;
        }
        begins[t] = begin;
        ends[t] = end;
        placed |= uint64_t{1} << t;
    }
    return placed;
}

[[gnu::noinline]] inline void spread_needs(const uint64_t * sets, const size_t * needs, int classes,
                                           size_t * tensor_needs) {
    for (int k = 0; k < classes; k++) {
        if (needs[k] == 0) continue;
        for (uint64_t set = sets[k]; set != 0; set &= set - 1) {
            const int t = std::countr_zero(set);
            if (needs[k] > tensor_needs[t]) tensor_needs[t] = needs[k];
        }
    }
}

[[gnu::noinline]] inline bool extents_fit(const uint64_t * sets, const size_t * needs, int classes, const size_t * ends,
                                          size_t total, size_t * extents) {
    bool fit = true;
    for (int k = 0; k < classes; k++) {
        extents[k] = highest_end(sets[k], ends);
        if (extents[k] + needs[k] > total) fit = false;
    }
    return fit;
}

struct Stacks {
    std::array<int, kMaximumTensors> of;
    std::array<size_t, kMaximumTensors> offsets;
    std::array<size_t, kMaximumTensors> ends;
    std::array<uint64_t, kMaximumTensors> sets;
    std::array<size_t, kMaximumTensors> extents;
    std::array<int, kMaximumTensors> slots;
    uint64_t stacked = 0;
    uint64_t taken = 0;
    int count = 0;
    int slotted = 0;
};

[[gnu::noinline]] inline void stack(uint64_t members, const size_t * bytes, const uint64_t * overlaps,
                                    Stacks & stacks) {
    std::array<int, kMaximumTensors> order;
    int count = 0;
    size_t cap = 0;
    for (uint64_t left = members & ~stacks.stacked; left != 0; left &= left - 1) {
        const int t = std::countr_zero(left);
        if (bytes[t] > cap) cap = bytes[t];
        int at = count++;
        for (; at > 0 && bytes[order[at - 1]] < bytes[t]; at--) order[at] = order[at - 1];
        order[at] = t;
    }
    const int reserved = stacks.count;
    for (int k = 0; k < count; k++) {
        const int t = order[k];
        int at = 0;
        size_t offset = 0;
        for (; at < stacks.count; at++) {
            offset = highest_end(stacks.sets[at] & overlaps[t], stacks.ends.data());
            if (offset + bytes[t] <= (at < reserved ? stacks.extents[at] : cap)) break;
        }
        if (at == stacks.count) {
            offset = 0;
            stacks.sets[at] = 0;
            stacks.extents[at] = 0;
            stacks.count++;
        }
        stacks.sets[at] |= uint64_t{1} << t;
        stacks.ends[t] = offset + bytes[t];
        stacks.of[t] = at;
        stacks.offsets[t] = offset;
        if (stacks.ends[t] > stacks.extents[at]) stacks.extents[at] = stacks.ends[t];
    }
    stacks.stacked |= members;
}

[[gnu::noinline]] inline void choose_slots(const size_t * capacities, int reach, Stacks & stacks) {
    std::array<int, kMaximumTensors> order;
    int count = 0;
    for (int k = stacks.slotted; k < stacks.count; k++) {
        int at = count++;
        for (; at > 0 && stacks.extents[order[at - 1]] < stacks.extents[k]; at--) order[at] = order[at - 1];
        order[at] = k;
    }
    for (int i = 0; i < count; i++) {
        const int k = order[i];
        const size_t extent = stacks.extents[k];
        int fit = -1;
        int empty = -1;
        int largest = -1;
        for (int s = 0; extent != 0 && s < kMaximumTensors; s++) {
            if (member(stacks.taken, s)) continue;
            const size_t capacity = s < reach ? capacities[s] : 0;
            if (capacity == 0) {
                if (empty < 0) empty = s;
                if (s >= reach) break;
                continue;
            }
            if (capacity >= extent && (fit < 0 || capacity < capacities[fit])) fit = s;
            if (largest < 0 || capacity > capacities[largest]) largest = s;
        }
        const int slot = fit >= 0 ? fit : empty >= 0 ? empty : largest;
        stacks.slots[k] = slot;
        if (slot >= 0) stacks.taken |= uint64_t{1} << slot;
    }
    stacks.slotted = stacks.count;
}

[[gnu::noinline]] inline void locate(uint64_t members, uint64_t in_vtcm, const Spans & inside, const size_t * bytes,
                                     uintptr_t top, uint8_t * const * memory, const Stacks & stacks, uint8_t ** bases,
                                     size_t * sizes) {
    for (; members != 0; members &= members - 1) {
        const int t = std::countr_zero(members);
        bases[t] = member(in_vtcm, t) ? reinterpret_cast<uint8_t *>(top - inside.ends[t])
                                      : memory[stacks.of[t]] + stacks.offsets[t];
        sizes[t] = member(in_vtcm, t) ? inside.ends[t] - inside.begins[t] : bytes[t];
    }
}

}
