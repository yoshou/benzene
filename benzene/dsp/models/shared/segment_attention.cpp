#include "dsp/models/shared/segment_attention.h"

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/attention.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::models::segment_attention {
namespace {

namespace attention = kernels::attention;
namespace fp16_tile = kernels::fp16_tile;
using hvx::Vector;
using hvx::VectorPair;
using vision_transformer::kHeadDimensions;
using vision_transformer::kHeads;
using vision_transformer::kHidden;
using Words = attention::Words;

constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr size_t kTileHalfwords = 1024;
constexpr int kMostPasses = 16;

template <size_t kVectors>
using HalfTiles = schedule::Buffer<Vector<_Float16>, kVectors>;

// The calls' units (Session::state), pass by pass: pass p's units pass_first[p] .. pass_first[p + 1] - 1, each a query
// block of a segment with more than p passes; per segment its passes.
struct Units {
    int capacity;
    int segment_capacity;
    runtime::HeapArray<int16_t> segments;
    runtime::HeapArray<int16_t> blocks;
    runtime::HeapArray<int16_t> passes;
    int pass_first[kMostPasses + 1];
};

// Unit u of a run is the pass's entry u % head_units (the units' entry pass_unit + u % head_units) of head `head` +
// u / head_units: the pass's units of a group of heads.
struct Arguments {
    const vision_transformer::Workspace * w;
    const Segments * segments;
    const Units * units;
    int layout_rows;
    int blocks[2];       // per source its blocks (the V^T tiles' stride)
    size_t block_bytes;  // a head's K (V^T) tiles of the workspace (source 0)
    size_t part_bytes;   // those and the cache's (source 1)
    int group;           // heads per segment of the stream
    int group_index;     // head / group: the segment of the run's units
    int head;
    int head_units;
    int pass;
    int pass_unit;
};

// Per group of heads (a segment of the call's stream) per head its K tiles, then its V^T tiles, each the workspace's
// (QKV wrote them: through L2) and then the cache's first cache_blocks blocks when a range reads them (V^T's then
// cache_blocks apart).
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
        const size_t own = static_cast<size_t>(head) * s.blocks * kHeadTiles * kTileHalfwords;
        const size_t cached = static_cast<size_t>(head) * s.cache->blocks * kHeadTiles * fp16_tile::kBytes;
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
                        bytes(static_cast<size_t>(s.cache_blocks) * fp16_tile::kBytes),
                        kHeadTiles,
                        bytes(static_cast<size_t>(s.cache_blocks) * fp16_tile::kBytes),
                        bytes(static_cast<size_t>(s.cache->blocks) * fp16_tile::kBytes)};
        }
    }
    static int segment(const Arguments & a, int) { return a.group_index; }
};

struct UnitOf {
    int head;
    int index;  // in the units' arrays
};

inline UnitOf unit_of(const Arguments & a, int unit) {
    return {a.head + unit / a.head_units, a.pass_unit + unit % a.head_units};
}

// Query block `block`'s statistics (attention::merge_weights), after the running outputs [layout rows][64].
inline float * pass_statistics(const Arguments & a, int block) {
    return a.w->attention_state.get() + static_cast<size_t>(a.layout_rows) * kHeadDimensions +
           static_cast<size_t>(block) * 4 * 32;
}

struct Queries : HalfTiles<static_cast<size_t>(kHeadTiles + 1) * 16> {};
struct Outputs : HalfTiles<static_cast<size_t>(kHeadTiles) * 16> {};

// Passes of kPassBlocks key blocks.
template <int kPassBlocks>
struct Layout {
    using Arguments = segment_attention::Arguments;
    static constexpr int kDTiles = kHeadTiles;
    using Queries = segment_attention::Queries;
    struct Scores : HalfTiles<static_cast<size_t>(kPassBlocks) * 16> {};
    struct Probabilities : HalfTiles<static_cast<size_t>(kPassBlocks + 1) * 16> {};
    using Outputs = segment_attention::Outputs;

    using KeyValues = GroupKeyValues;

    // The parts of the unit's segment's ranges (their key blocks in order) within the pass's kPassBlocks, in the
    // group's slot.
    static attention::KeyRuns runs(const Arguments & a, int unit, const uint8_t * slot) {
        const Segments & s = *a.segments;
        const UnitOf u = unit_of(a, unit);
        const uintptr_t keys =
            reinterpret_cast<uintptr_t>(slot) + static_cast<size_t>(u.head - a.head) * 2 * a.part_bytes;
        const uintptr_t sources[2][2] = {{keys, keys + a.block_bytes},
                                         {keys + a.part_bytes, keys + a.part_bytes + a.block_bytes}};
        const int segment = a.units->segments[u.index];
        const int window = a.pass * kPassBlocks;
        attention::KeyRuns k;
        k.count = 0;
        k.scale = s.scales != nullptr ? s.scales[segment * kHeads + u.head] : 1.0f;
        int first = 0;                 // the range's first block among the segment's keys
#pragma clang loop vectorize(disable)  // on the driver
        for (int r = 0; r < s.range_count[segment]; r++) {
            const KeyRange & range = s.ranges[s.range_first[segment] + r];
            const int blocks = (range.keys + 31) / 32;
            const int begin = first > window ? first : window;
            const int end = first + blocks < window + kPassBlocks ? first + blocks : window + kPassBlocks;
            if (begin < end) {
                const int block = range.first / 32 + begin - first;
                const int keys = end == first + blocks ? range.keys - 32 * (begin - first) : 32 * (end - begin);
                k.runs[k.count++] = {reinterpret_cast<const Vector<_Float16> *>(sources[0][range.source]) +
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

struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Arguments & a, schedule::Unit unit, schedule::Out<Queries> out) {
        const UnitOf u = unit_of(a, unit.index);
        const size_t head_block = static_cast<size_t>(u.head) * (a.layout_rows / 32) + a.units->blocks[u.index];
        if (a.segments->gates != nullptr) {  // the block's gates (WriteRows') into L2
            hvx::prefetch_to_l2(a.segments->gates + head_block * 32 * kHeadDimensions, 32 * kHeadDimensions * 4,
                                32 * kHeadDimensions * 4, 1);
        }
        const Vector<_Float16> * tiles =
            hvx::vectors(a.w->query_tiles.get() + head_block * kHeadTiles * kTileHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

// The query block's rows of its segment (padding rows left out) at the head's columns, times their gates; a segment's
// passes merged in f32 (attention::merge_weights), the last written.
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Arguments & a, schedule::Unit unit, schedule::In<Outputs> in) {
        const Segments & s = *a.segments;
        const UnitOf u = unit_of(a, unit.index);
        const int segment = a.units->segments[u.index];
        const int block = a.units->blocks[u.index];
        const int passes = a.units->passes[segment];
        const int end = s.first[segment] + s.rows[segment];
        Words rows[32];
        attention::untranspose_rows(in.data, in.data + 16, rows);
        alignas(128) float weights[2][32];
        if (passes > 1) attention::merge_weights(pass_statistics(a, block), a.pass == 0, weights);
        for (int r = 0; r < 32 && 32 * block + r < end; r++) {
            const int row = 32 * block + r;
            Vector<_Float16> values = hvx::reinterpret<_Float16>(rows[r]);
            if (passes > 1) {
                const VectorPair<float> merged = attention::merge_row(
                    hvx::vectors(a.w->attention_state.get() + static_cast<size_t>(row) * kHeadDimensions), values,
                    weights, r, a.pass == 0);
                if (a.pass < passes - 1) continue;
                values = to_float16(merged.low(), merged.high());
            }
            const size_t at = static_cast<size_t>(row) * kHidden + u.head * kHeadDimensions;
            if (s.gates != nullptr) {
                const float * gates = s.gates + (static_cast<size_t>(u.head) * a.layout_rows + row) * kHeadDimensions;
                const VectorPair<float> v = to_float32(values);
                values = to_float16(v.low() * hvx::load(gates), v.high() * hvx::load(gates + 32));
            }
            hvx::vectors(a.w->attention_output.get() + at)[0] = values;
        }
    }
};

// Rings of kScoreRing units' scores and probabilities: deep enough for every worker to run a softmax.
template <int kPassBlocks, int kScoreRing>
using Schedule = schedule::Pipeline<
    Arguments,
    schedule::Chain<
        schedule::Stage<LoadQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::RunScores<Layout<kPassBlocks>>, schedule::OnDriver<0>, schedule::Ring<kScoreRing>>,
        schedule::Stage<attention::RunSoftmax<Layout<kPassBlocks>>, schedule::OnWorkers<1>, schedule::Ring<kScoreRing>>,
        schedule::Stage<attention::RunValues<Layout<kPassBlocks>>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteRows, schedule::OnWorkers<2>>>>;

// The schedule's buffers (their rings).
constexpr size_t schedule_bytes(int pass_blocks, int ring) {
    return (3 * Queries::kCount + static_cast<size_t>(ring) * (2 * pass_blocks + 1) * 16 + 3 * Outputs::kCount) *
           sizeof(Vector<_Float16>);
}

// The units of the segments in passes of `pass_blocks` key blocks, pass by pass; false when out of memory.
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

// The heads of a call in groups of `group` heads (a segment each of the frame's stream), `resident` groups in VTCM at
// once (two: the next group's tiles arrive while one runs); per group its heads' units pass by pass, a run each.
template <int kPassBlocks, int kScoreRing>
runtime::Status run_heads(runtime::Session & session, Arguments a, const Units & units, int passes, int group,
                          int resident, const Cache & cache, int cache_blocks) {
    const int blocks = a.blocks[0];
    const size_t block_bytes = static_cast<size_t>(blocks) * kHeadTiles * fp16_tile::kBytes;
    const size_t cache_bytes = static_cast<size_t>(cache_blocks) * kHeadTiles * fp16_tile::kBytes;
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

}  // namespace

// The plan of a call: of the schedules (pass blocks, ring) and head groups whose K and V^T fit in VTCM beside the
// schedule (two groups resident when they fit, else one), the least estimated cost (as measured: about 1.5 us per unit
// and pass beyond the keys' work, 20 us per run's fill and drain, the DMA not overlapped with a run at 32 bytes per
// ns), then the deepest ring.
runtime::Status attend(runtime::Session & session, vision_transformer::Workspace * w, int layout_rows,
                       const Segments & s, const Cache & cache) {
    Units * units = session.state<Units>();
    if (units == nullptr) return std::unexpected(runtime::Error::kNoMemory);

    int most_keys = 0;
    int cache_blocks = 0;  // the cache's blocks the ranges read: its first ones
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
        if (s.range_count[segment] > attention::kMaximumRuns || s.first[segment] % 32 != 0) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        most_keys = keys > most_keys ? keys : most_keys;
        query_blocks += (s.rows[segment] + 31) / 32;
    }
    if (cache_blocks > cache.blocks) return std::unexpected(runtime::Error::kBadParameter);

    constexpr int kChoices[6][2] = {{128, 6}, {128, 5}, {176, 6}, {176, 5}, {192, 5}, {224, 5}};  // pass blocks, ring
    const int blocks = layout_rows / 32;
    const size_t head_bytes = static_cast<size_t>(2) * (blocks + cache_blocks) * kHeadTiles * fp16_tile::kBytes;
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
                const int64_t cost = static_cast<int64_t>(choice_passes) * kHeads * query_blocks * 1500 + runs * 20000 +
                                     exposed / 32;  // ns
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
    if (passes > kMostPasses) return std::unexpected(runtime::Error::kBadParameter);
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

}  // namespace benzene::models::segment_attention
