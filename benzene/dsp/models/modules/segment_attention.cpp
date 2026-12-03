#include "dsp/models/modules/segment_attention.h"

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/attention.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::models::segment_attention {
namespace {

namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
using vector::Vector;
using vector::VectorPair;
using vision_transformer::kHeadDimensions;
using vision_transformer::kHeads;
using vision_transformer::kHidden;
using Words = fp16::Words;

constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kMaximumPasses = 16;

struct Units {
    int capacity;
    int segment_capacity;
    runtime::HeapArray<int16_t> segments;
    runtime::HeapArray<int16_t> blocks;
    runtime::HeapArray<int16_t> passes;
    int pass_first[kMaximumPasses + 1];
};

struct Arguments {
    const vision_transformer::Workspace * w;
    const Segments * segments;
    const Units * units;
    int layout_rows;
    int blocks[2];
    size_t block_bytes;
    size_t part_bytes;
    int group;
    int group_index;
    int head;
    int head_units;
    int pass;
    int pass_unit;
};

struct GroupTiles {
    const vision_transformer::Workspace * w;
    const Cache * cache;
    int group;
    int blocks;
    int cache_blocks;
    size_t block_bytes;
    size_t cache_bytes;
};

struct GroupKeyValues : schedule::Stream {
    using Source = GroupTiles;
    static constexpr runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination;
    static int transfers(const Source & s, int) { return s.group * (s.cache_blocks > 0 ? 4 : 2); }
    static schedule::Transfer transfer(const Source & s, int g, int index) {
        const int parts = s.cache_blocks > 0 ? 4 : 2;
        const int h = index / parts;
        const int head = g * s.group + h;
        const size_t part_bytes = s.block_bytes + s.cache_bytes;
        const size_t keys = static_cast<size_t>(h) * 2 * part_bytes;
        const size_t own = static_cast<size_t>(head) * s.blocks * kHeadTiles * fp16::kHalfwords;
        const size_t cached = static_cast<size_t>(head) * s.cache->blocks * kHeadTiles * fp16::kBytes;
        const auto bytes = [](size_t n) { return static_cast<uint32_t>(n); };
        switch (index % parts) {
            case 0:
                return {keys, s.w->key_tiles.get() + own, bytes(s.block_bytes),
                        1,    bytes(s.block_bytes),       bytes(s.block_bytes)};
            case 1:
                return {keys + part_bytes,    s.w->value_tiles.get() + own, bytes(s.block_bytes), 1,
                        bytes(s.block_bytes), bytes(s.block_bytes)};
            case 2:
                return {keys + s.block_bytes, s.cache->keys + cached, bytes(s.cache_bytes), 1,
                        bytes(s.cache_bytes), bytes(s.cache_bytes)};
            default:
                return {keys + part_bytes + s.block_bytes,
                        s.cache->values + cached,
                        bytes(static_cast<size_t>(s.cache_blocks) * fp16::kBytes),
                        kHeadTiles,
                        bytes(static_cast<size_t>(s.cache_blocks) * fp16::kBytes),
                        bytes(static_cast<size_t>(s.cache->blocks) * fp16::kBytes)};
        }
    }
    static int segment(const Arguments & a, int) { return a.group_index; }
};

struct UnitOf {
    int head;
    int index;
};

struct Queries : fp16::Buffer<kHeadTiles + 1> {};
struct Outputs : fp16::Buffer<kHeadTiles> {};

template <int kPassBlocks>
struct Layout {
    using Arguments = segment_attention::Arguments;
    static constexpr int kDTiles = kHeadTiles;
    using Queries = segment_attention::Queries;
    struct Scores : fp16::Buffer<kPassBlocks> {};
    struct Probabilities : fp16::Buffer<kPassBlocks + 1> {};
    using Outputs = segment_attention::Outputs;

    using KeyValues = GroupKeyValues;

    static const vision_transformer::Workspace * w(const Arguments & a) { return a.w; }
    static const Segments * segments(const Arguments & a) { return a.segments; }
    static const Units * units(const Arguments & a) { return a.units; }
    static int layout_rows(const Arguments & a) { return a.layout_rows; }
    static int pass(const Arguments & a) { return a.pass; }

    static UnitOf unit_of(const Arguments & a, int unit) {
        return {a.head + unit / a.head_units, a.pass_unit + unit % a.head_units};
    }

    static float * pass_statistics(const Arguments & a, int block) {
        return a.w->attention_state.get() + static_cast<size_t>(a.layout_rows) * kHeadDimensions +
               static_cast<size_t>(block) * 4 * 32;
    }

    static attention::KeySpans spans(const Arguments & a, int unit, const uint8_t * slot) {
        const Segments & s = *a.segments;
        const UnitOf u = unit_of(a, unit);
        const uintptr_t keys =
            reinterpret_cast<uintptr_t>(slot) + static_cast<size_t>(u.head - a.head) * 2 * a.part_bytes;
        const uintptr_t sources[2][2] = {{keys, keys + a.block_bytes},
                                         {keys + a.part_bytes, keys + a.part_bytes + a.block_bytes}};
        const int segment = a.units->segments[u.index];
        const int window = a.pass * kPassBlocks;
        attention::KeySpans k;
        k.count = 0;
        k.scale = s.scales != nullptr ? s.scales[segment * kHeads + u.head] : 1.0f;
        int first = 0;
#pragma clang loop vectorize(disable)
        for (int r = 0; r < s.range_count[segment]; r++) {
            const KeyRange & range = s.ranges[s.range_first[segment] + r];
            const int blocks = (range.keys + 31) / 32;
            const int begin = first > window ? first : window;
            const int end = first + blocks < window + kPassBlocks ? first + blocks : window + kPassBlocks;
            if (begin < end) {
                const int block = range.first / 32 + begin - first;
                const int keys = end == first + blocks ? range.keys - 32 * (begin - first) : 32 * (end - begin);
                k.spans[k.count++] = {reinterpret_cast<const Vector<_Float16> *>(sources[0][range.source]) +
                                          static_cast<size_t>(block) * kHeadTiles * 16,
                                      reinterpret_cast<const Vector<_Float16> *>(sources[1][range.source]) +
                                          static_cast<size_t>(block) * 16,
                                      a.blocks[range.source],
                                      end - begin,
                                      keys,
                                      false};
            }
            first += blocks;
        }
        return k;
    }

    static float * statistics(const Arguments & a, int unit) {
        const int index = unit_of(a, unit).index;
        return a.units->passes[a.units->segments[index]] > 1 ? pass_statistics(a, a.units->blocks[index]) : nullptr;
    }
};

template <class L, class A>
concept UnitLayout = requires(const A & a, int unit) {
    { L::w(a) } -> std::convertible_to<const vision_transformer::Workspace *>;
    { L::segments(a) } -> std::convertible_to<const Segments *>;
    { L::units(a) } -> std::convertible_to<const Units *>;
    { L::layout_rows(a) } -> std::convertible_to<int>;
    { L::unit_of(a, unit) } -> std::convertible_to<UnitOf>;
};

template <class A, UnitLayout<A> L>
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<Queries> out) {
        const UnitOf u = L::unit_of(a, unit.index);
        const size_t head_block = static_cast<size_t>(u.head) * (L::layout_rows(a) / 32) + L::units(a)->blocks[u.index];
        if (L::segments(a)->gates != nullptr) {
            vector::prefetch_to_l2(L::segments(a)->gates + head_block * 32 * kHeadDimensions, 32 * kHeadDimensions * 4,
                                   32 * kHeadDimensions * 4, 1);
        }
        const Vector<_Float16> * tiles =
            vector::vectors(L::w(a)->query_tiles.get() + head_block * kHeadTiles * fp16::kHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class L, class A>
concept PassLayout = UnitLayout<L, A> && requires(const A & a, int block) {
    { L::pass(a) } -> std::convertible_to<int>;
    { L::pass_statistics(a, block) } -> std::convertible_to<float *>;
};

template <class A, PassLayout<A> L>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<Outputs> in) {
        const Segments & s = *L::segments(a);
        const UnitOf u = L::unit_of(a, unit.index);
        const int segment = L::units(a)->segments[u.index];
        const int block = L::units(a)->blocks[u.index];
        const int passes = L::units(a)->passes[segment];
        const int end = s.first[segment] + s.rows[segment];
        Words rows[32];
        fp16::untranspose_rows(in.data, in.data + 16, rows);
        alignas(128) float weights[2][32];
        if (passes > 1) tile::attention::merge_weights(L::pass(a) == 0, L::pass_statistics(a, block), weights);
        for (int r = 0; r < 32 && 32 * block + r < end; r++) {
            const int row = 32 * block + r;
            Vector<_Float16> values = vector::reinterpret<_Float16>(rows[r]);
            if (passes > 1) {
                const VectorPair<float> merged = tile::attention::merge_row(
                    values, weights, r, L::pass(a) == 0,
                    vector::vectors(L::w(a)->attention_state.get() + static_cast<size_t>(row) * kHeadDimensions));
                if (L::pass(a) < passes - 1) continue;
                values = to_float16(merged.low(), merged.high());
            }
            const size_t at = static_cast<size_t>(row) * kHidden + u.head * kHeadDimensions;
            if (s.gates != nullptr) {
                const float * gates =
                    s.gates + (static_cast<size_t>(u.head) * L::layout_rows(a) + row) * kHeadDimensions;
                const VectorPair<float> v = to_float32(values);
                values = to_float16(v.low() * vector::load(gates), v.high() * vector::load(gates + 32));
            }
            vector::vectors(L::w(a)->attention_output.get() + at)[0] = values;
        }
    }
};

template <int kPassBlocks, int kScoreRing>
using Schedule = schedule::Pipeline<
    Arguments, schedule::Chain<schedule::Stage<LoadQueries<Arguments, Layout<kPassBlocks>>, schedule::OnWorkers<0>,
                                               schedule::Ring<3>>,
                               schedule::Stage<attention::SpanScores<Arguments, Layout<kPassBlocks>>,
                                               schedule::OnDriver<0>, schedule::Ring<kScoreRing>>,
                               schedule::Stage<attention::SpanSoftmax<Arguments, Layout<kPassBlocks>>,
                                               schedule::OnWorkers<1>, schedule::Ring<kScoreRing>>,
                               schedule::Stage<attention::SpanValues<Arguments, Layout<kPassBlocks>>,
                                               schedule::OnDriver<1>, schedule::Ring<3>>,
                               schedule::Stage<WriteRows<Arguments, Layout<kPassBlocks>>, schedule::OnWorkers<2>>>>;

constexpr size_t schedule_bytes(int pass_blocks, int ring) {
    return (3 * Queries::kCount + static_cast<size_t>(ring) * (2 * pass_blocks + 1) * 16 + 3 * Outputs::kCount) *
           sizeof(Vector<_Float16>);
}

bool plan_units(Units * units, const Segments & s, int count, int passes, int pass_blocks) {
    if (units->capacity < count) {
        units->capacity = 0;
        if (!runtime::allocate(units->segments, static_cast<size_t>(count)) ||
            !runtime::allocate(units->blocks, static_cast<size_t>(count))) {
            return false;
        }
        units->capacity = count;
    }
    if (units->segment_capacity < s.count) {
        units->segment_capacity = 0;
        if (!runtime::allocate(units->passes, static_cast<size_t>(s.count))) return false;
        units->segment_capacity = s.count;
    }
    for (int segment = 0; segment < s.count; segment++) {
        int keys = 0;
        for (int r = 0; r < s.range_count[segment]; r++) keys += (s.ranges[s.range_first[segment] + r].keys + 31) / 32;
        units->passes[segment] = static_cast<int16_t>((keys + pass_blocks - 1) / pass_blocks);
    }
    int unit = 0;
    for (int pass = 0; pass < passes; pass++) {
        units->pass_first[pass] = unit;
        for (int segment = 0; segment < s.count; segment++) {
            if (units->passes[segment] <= pass) continue;
            for (int row = s.first[segment]; row < s.first[segment] + s.rows[segment]; row += 32) {
                units->segments[unit] = static_cast<int16_t>(segment);
                units->blocks[unit++] = static_cast<int16_t>(row / 32);
            }
        }
    }
    units->pass_first[passes] = unit;
    return true;
}

template <int kPassBlocks, int kScoreRing>
runtime::Status run_heads(runtime::Session & session, Arguments a, const Units & units, int passes, int group,
                          int resident, const Cache & cache, int cache_blocks) {
    const int blocks = a.blocks[0];
    const size_t block_bytes = static_cast<size_t>(blocks) * kHeadTiles * fp16::kBytes;
    const size_t cache_bytes = static_cast<size_t>(cache_blocks) * kHeadTiles * fp16::kBytes;
    const GroupTiles tiles{a.w, &cache, group, blocks, cache_blocks, block_bytes, cache_bytes};
    schedule::Frame<GroupKeyValues> frame(
        session,
        schedule::Slots<GroupKeyValues>{resident, static_cast<size_t>(group) * 2 * (block_bytes + cache_bytes)});
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    frame.start<GroupKeyValues>(tiles, kHeads / group);

    a.blocks[1] = cache_blocks;
    a.block_bytes = block_bytes;
    a.part_bytes = block_bytes + cache_bytes;
    a.group = group;
    for (int g = 0; g < kHeads / group; g++) {
        a.head = g * group;
        a.group_index = g;
        for (int pass = 0; pass < passes; pass++) {
            const int pass_units = units.pass_first[pass + 1] - units.pass_first[pass];
            if (pass_units == 0) continue;
            a.pass = pass;
            a.pass_unit = units.pass_first[pass];
            a.head_units = pass_units;
            const runtime::Status status = Schedule<kPassBlocks, kScoreRing>::run(frame, a, group * pass_units);
            if (!status) return status;
        }
    }
    return {};
}

}

runtime::Status attend(runtime::Session & session, vision_transformer::Workspace * w, int layout_rows,
                       const Segments & s, const Cache & cache) {
    Units * units = session.state<Units>();
    if (units == nullptr) return std::unexpected(runtime::Error::kNoMemory);

    int most_keys = 0;
    int cache_blocks = 0;
    int query_blocks = 0;
    for (int segment = 0; segment < s.count; segment++) {
        int keys = 0;
        for (int r = 0; r < s.range_count[segment]; r++) {
            const KeyRange & range = s.ranges[s.range_first[segment] + r];
            keys += (range.keys + 31) / 32;
            if (range.source == 1) {
                const int end = range.first / 32 + (range.keys + 31) / 32;
                cache_blocks = end > cache_blocks ? end : cache_blocks;
            }
        }
        if (s.range_count[segment] > attention::kMaximumSpans || s.first[segment] % 32 != 0) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        most_keys = keys > most_keys ? keys : most_keys;
        query_blocks += (s.rows[segment] + 31) / 32;
    }
    if (cache_blocks > cache.blocks) return std::unexpected(runtime::Error::kBadParameter);

    constexpr int kChoices[6][2] = {{128, 6}, {128, 5}, {176, 6}, {176, 5}, {192, 5}, {224, 5}};
    const int blocks = layout_rows / 32;
    const size_t head_bytes = static_cast<size_t>(2) * (blocks + cache_blocks) * kHeadTiles * fp16::kBytes;
    const int pushes = cache_blocks > 0 ? 4 : 2;
    int chosen = -1;
    int group = 0;
    int resident = 0;
    int passes = 0;
    int64_t best = 0;
    for (int choice = 0; choice < 6; choice++) {
        const int choice_passes = (most_keys + kChoices[choice][0] - 1) / kChoices[choice][0];
        const size_t schedule = schedule_bytes(kChoices[choice][0], kChoices[choice][1]);
        for (int g = kHeads; g >= 1; g /= 2) {
            for (int r = g < kHeads ? 2 : 1; r >= 1; r--) {
                if (static_cast<size_t>(r) * g * head_bytes + schedule > session.vtcm_bytes() ||
                    r * g * pushes >= static_cast<int>(runtime::DmaRing::kCapacity)) {
                    continue;
                }
                const int64_t runs = static_cast<int64_t>(kHeads / g) * choice_passes;
                const int64_t exposed = static_cast<int64_t>(r == 1 ? kHeads : g) * head_bytes;
                const int64_t cost =
                    static_cast<int64_t>(choice_passes) * kHeads * query_blocks * 1500 + runs * 20000 + exposed / 32;
                if (chosen < 0 || cost < best || (cost == best && kChoices[choice][1] > kChoices[chosen][1])) {
                    chosen = choice;
                    group = g;
                    resident = r;
                    passes = choice_passes;
                    best = cost;
                }
            }
        }
    }
    if (chosen < 0) return std::unexpected(runtime::Error::kNoMemory);
    const int pass_blocks = kChoices[chosen][0];
    if (passes > kMaximumPasses) return std::unexpected(runtime::Error::kBadParameter);
    int count = 0;
    for (int segment = 0; segment < s.count; segment++) count += (s.rows[segment] + 31) / 32 * passes;
    if (!plan_units(units, s, count, passes, pass_blocks)) return std::unexpected(runtime::Error::kNoMemory);

    Arguments a{};
    a.w = w;
    a.segments = &s;
    a.units = units;
    a.layout_rows = layout_rows;
    a.blocks[0] = blocks;
    switch (chosen) {
        case 0:
            return run_heads<128, 6>(session, a, *units, passes, group, resident, cache, cache_blocks);
        case 1:
            return run_heads<128, 5>(session, a, *units, passes, group, resident, cache, cache_blocks);
        case 2:
            return run_heads<176, 6>(session, a, *units, passes, group, resident, cache, cache_blocks);
        case 3:
            return run_heads<176, 5>(session, a, *units, passes, group, resident, cache, cache_blocks);
        case 4:
            return run_heads<192, 5>(session, a, *units, passes, group, resident, cache, cache_blocks);
        default:
            return run_heads<224, 5>(session, a, *units, passes, group, resident, cache, cache_blocks);
    }
}

}
