#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/primitives/attention.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/schedule/vtcm_layout.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

#pragma GCC visibility push(hidden)
namespace benzene::models::segment_attention {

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
constexpr int kChoices = 6;
constexpr int kChoicePassBlocks[kChoices] = {128, 128, 176, 176, 192, 224};
constexpr int kChoiceRings[kChoices] = {6, 5, 6, 5, 5, 5};

struct KeyRange {
    int source;
    int first;
    int keys;
};

struct Segment {
    int first;
    int rows;
    int range_first;
    int range_count;
    int passes;
};

struct UnitBlock {
    int16_t segment;
    int16_t block;
};

struct Queries : fp16::Buffer<kHeadTiles + 1> {};
struct Outputs : fp16::Buffer<kHeadTiles> {};

constexpr size_t schedule_bytes(int pass_blocks, int ring) {
    return (3 * Queries::kCount + static_cast<size_t>(ring) * (2 * pass_blocks + 1) * 16 + 3 * Outputs::kCount) *
           sizeof(Vector<_Float16>);
}

struct Shape {
    int segments;
    int ranges;
    int most_keys;
    int cache_blocks;
    int query_blocks;
    bool fits;
};

class ShapeSink {
  public:
    constexpr void segment(int first, int rows) {
        close();
        shape_.segments++;
        shape_.query_blocks += (rows + 31) / 32;
        if (first % 32 != 0) shape_.fits = false;
    }
    constexpr void range(int source, int first, int keys) {
        shape_.ranges++;
        ranges_++;
        keys_ += (keys + 31) / 32;
        if (source == 1) {
            const int end = first / 32 + (keys + 31) / 32;
            shape_.cache_blocks = end > shape_.cache_blocks ? end : shape_.cache_blocks;
        }
    }
    constexpr Shape finish() {
        close();
        return shape_;
    }

  private:
    constexpr void close() {
        if (ranges_ > attention::kMaximumSpans) shape_.fits = false;
        shape_.most_keys = keys_ > shape_.most_keys ? keys_ : shape_.most_keys;
        keys_ = 0;
        ranges_ = 0;
    }

    Shape shape_{0, 0, 0, 0, 0, true};
    int keys_ = 0;
    int ranges_ = 0;
};

class PassSink {
  public:
    constexpr PassSink(int pass_blocks, int * pass_units) : pass_blocks_(pass_blocks), pass_units_(pass_units) {}
    constexpr void segment(int, int rows) {
        close();
        rows_ = rows;
    }
    constexpr void range(int, int, int keys) { keys_ += (keys + 31) / 32; }
    constexpr void finish() { close(); }

  private:
    constexpr void close() {
        const int passes = (keys_ + pass_blocks_ - 1) / pass_blocks_;
        for (int pass = 0; pass < passes && pass < kMaximumPasses; pass++) pass_units_[pass] += (rows_ + 31) / 32;
        keys_ = 0;
        rows_ = 0;
    }

    int pass_blocks_;
    int * pass_units_;
    int keys_ = 0;
    int rows_ = 0;
};

class TableSink {
  public:
    TableSink(Segment * segments, KeyRange * ranges, int pass_blocks)
        : segments_(segments), ranges_(ranges), pass_blocks_(pass_blocks) {}
    void segment(int first, int rows) {
        close();
        segments_[count_] = {first, rows, range_count_, 0, 0};
        count_++;
    }
    void range(int source, int first, int keys) {
        ranges_[range_count_++] = {source, first, keys};
        segments_[count_ - 1].range_count++;
        keys_ += (keys + 31) / 32;
    }
    int finish() {
        close();
        return count_;
    }

  private:
    void close() {
        if (count_ > 0) segments_[count_ - 1].passes = (keys_ + pass_blocks_ - 1) / pass_blocks_;
        keys_ = 0;
    }

    Segment * segments_;
    KeyRange * ranges_;
    int pass_blocks_;
    int count_ = 0;
    int range_count_ = 0;
    int keys_ = 0;
};

struct Choice {
    int index;
    int group;
    int resident;
    int passes;
};

constexpr Choice choose(const Shape & shape, int layout_rows, size_t budget) {
    const int blocks = layout_rows / 32;
    const size_t head_bytes = static_cast<size_t>(2) * (blocks + shape.cache_blocks) * kHeadTiles * fp16::kBytes;
    const int pushes = shape.cache_blocks > 0 ? 4 : 2;
    Choice chosen{-1, 0, 0, 0};
    int64_t best = 0;
    for (int choice = 0; choice < kChoices; choice++) {
        const int passes = (shape.most_keys + kChoicePassBlocks[choice] - 1) / kChoicePassBlocks[choice];
        const size_t schedule = schedule_bytes(kChoicePassBlocks[choice], kChoiceRings[choice]);
        for (int g = kHeads; g >= 1; g /= 2) {
            for (int r = g < kHeads ? 2 : 1; r >= 1; r--) {
                if (static_cast<size_t>(r) * g * head_bytes + schedule > budget ||
                    r * g * pushes >= static_cast<int>(runtime::DmaRing::kCapacity)) {
                    continue;
                }
                const int64_t runs = static_cast<int64_t>(kHeads / g) * passes;
                const int64_t exposed = static_cast<int64_t>(r == 1 ? kHeads : g) * head_bytes;
                const int64_t cost =
                    static_cast<int64_t>(passes) * kHeads * shape.query_blocks * 1500 + runs * 20000 + exposed / 32;
                if (chosen.index < 0 || cost < best ||
                    (cost == best && kChoiceRings[choice] > kChoiceRings[chosen.index])) {
                    chosen = {choice, g, r, passes};
                    best = cost;
                }
            }
        }
    }
    return chosen;
}

struct Plan {
    Shape shape;
    Choice choice;
    int layout_rows;
    int cache_capacity;
    int pass_first[kMaximumPasses + 1];
};

template <class S>
concept Segmenting = requires(const typename S::Values & v, ShapeSink & sink, const typename S::Block & b) {
    typename S::Weights;
    S::segments(v, sink);
    { S::layout_rows(v) } -> std::convertible_to<int>;
    { S::cache_capacity(v) } -> std::convertible_to<int>;
    { S::kMaximumSegments } -> std::convertible_to<int>;
    { S::kMaximumRanges } -> std::convertible_to<int>;
    { S::values(b) } -> std::convertible_to<typename S::Values>;
    { S::cache_keys(b) } -> std::convertible_to<const uint8_t *>;
    { S::cache_values(b) } -> std::convertible_to<const uint8_t *>;
};

template <Segmenting S>
constexpr Plan plan_of(const typename S::Values & v) {
    ShapeSink shape;
    S::segments(v, shape);
    Plan plan{};
    plan.shape = shape.finish();
    plan.layout_rows = S::layout_rows(v);
    plan.cache_capacity = S::cache_capacity(v);
    plan.choice = choose(plan.shape, plan.layout_rows, schedule::kVtcmBytes);
    if (plan.choice.index < 0) return plan;
    int pass_units[kMaximumPasses] = {};
    PassSink passes(kChoicePassBlocks[plan.choice.index], pass_units);
    S::segments(v, passes);
    passes.finish();
    for (int pass = 0; pass < kMaximumPasses; pass++)
        plan.pass_first[pass + 1] = plan.pass_first[pass] + pass_units[pass];
    return plan;
}

template <Segmenting S>
constexpr runtime::Status plan_status(const Plan & plan) {
    if (!plan.shape.fits || plan.shape.cache_blocks > plan.cache_capacity ||
        plan.shape.segments > S::kMaximumSegments || plan.shape.ranges > S::kMaximumRanges) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    if (plan.choice.index < 0) return std::unexpected(runtime::Error::kNoMemory);
    if (plan.choice.passes > kMaximumPasses) return std::unexpected(runtime::Error::kBadParameter);
    return {};
}

constexpr size_t head_bytes(const Plan & plan) {
    return static_cast<size_t>(2) * (plan.layout_rows / 32 + plan.shape.cache_blocks) * kHeadTiles * fp16::kBytes;
}

template <int kSegments>
struct SegmentTable : schedule::Tensor<Segment, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kSegments;
};

template <int kRanges>
struct RangeTable : schedule::Tensor<KeyRange, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kRanges;
};

struct UnitBlocks : schedule::Tensor<UnitBlock, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vision_transformer::Geometry & g) {
        return static_cast<size_t>(vision_transformer::layout_rows(g) / 32) * kMaximumPasses * sizeof(UnitBlock);
    }
};

template <Segmenting S>
struct Planned : S::Block {
    Plan plan;
    const _Float16 * queries;
    _Float16 * outputs;
    float * state;
};

template <Segmenting S>
struct PlanOf {
    static Planned<S> of(
        const schedule::Placed<typename S::Block, schedule::Reads<vision_transformer::QueryTiles<kHidden>>,
                               schedule::Writes<vision_transformer::AttentionRows<kHidden>>,
                               schedule::Writes<vision_transformer::AttentionState>> & a) {
        const typename S::Block & b = a;
        return {b, plan_of<S>(S::values(b)), a.template read<vision_transformer::QueryTiles<kHidden>>(),
                a.template write<vision_transformer::AttentionRows<kHidden>>(),
                a.template write<vision_transformer::AttentionState>()};
    }
};

struct GroupTiles {
    const _Float16 * keys;
    const _Float16 * values;
    const uint8_t * cache_keys;
    const uint8_t * cache_values;
    int cache_capacity;
    int group;
    int blocks;
    int cache_blocks;
    size_t block_bytes;
    size_t cache_bytes;
};

struct GroupPassArguments {
    const _Float16 * queries;
    const float * gates;
    _Float16 * outputs;
    float * state;
    const Segment * segments;
    const KeyRange * ranges;
    const UnitBlock * units;
    const float * scales;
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

struct GroupKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = GroupTiles;
    static int transfers(const Source & s, int) { return s.group * (s.cache_blocks > 0 ? 4 : 2); }
    static schedule::Transfer transfer(const Source & s, int g, int index) {
        const int parts = s.cache_blocks > 0 ? 4 : 2;
        const int h = index / parts;
        const int head = g * s.group + h;
        const size_t part_bytes = s.block_bytes + s.cache_bytes;
        const size_t keys = static_cast<size_t>(h) * 2 * part_bytes;
        const size_t own = static_cast<size_t>(head) * s.blocks * kHeadTiles * fp16::kHalfwords;
        const size_t cached = static_cast<size_t>(head) * s.cache_capacity * kHeadTiles * fp16::kBytes;
        const auto bytes = [](size_t n) { return static_cast<uint32_t>(n); };
        switch (index % parts) {
            case 0:
                return {keys, s.keys + own, bytes(s.block_bytes), 1, bytes(s.block_bytes), bytes(s.block_bytes)};
            case 1:
                return {keys + part_bytes,    s.values + own,      bytes(s.block_bytes), 1,
                        bytes(s.block_bytes), bytes(s.block_bytes)};
            case 2:
                return {keys + s.block_bytes, s.cache_keys + cached, bytes(s.cache_bytes), 1,
                        bytes(s.cache_bytes), bytes(s.cache_bytes)};
            default:
                return {keys + part_bytes + s.block_bytes,
                        s.cache_values + cached,
                        bytes(static_cast<size_t>(s.cache_blocks) * fp16::kBytes),
                        kHeadTiles,
                        bytes(static_cast<size_t>(s.cache_blocks) * fp16::kBytes),
                        bytes(static_cast<size_t>(s.cache_capacity) * fp16::kBytes)};
        }
    }
    static int segment(const GroupPassArguments & a, int) { return a.group_index; }
};

template <Segmenting S, int kChoice>
struct GroupKeyValueSlots : GroupKeyValues {
    template <class A>
    static constexpr schedule::Slots<GroupKeyValueSlots> slots(const A & a) {
        const Plan plan = plan_of<S>(S::values(a));
        if (plan.choice.index != kChoice) return {1, 0};
        return {plan.choice.resident, static_cast<size_t>(plan.choice.group) * head_bytes(plan)};
    }
};

struct UnitOf {
    int head;
    int index;
};

template <int kPassBlocksValue, class W>
struct GroupPassLayout {
    static constexpr int kDTiles = kHeadTiles;
    static constexpr int kPassBlocks = kPassBlocksValue;
    using Queries = segment_attention::Queries;
    struct Scores : fp16::Buffer<kPassBlocks> {};
    struct Probabilities : fp16::Buffer<kPassBlocks + 1> {};
    using Outputs = segment_attention::Outputs;

    using KeyValues = W;

    static const _Float16 * queries(const GroupPassArguments & a) { return a.queries; }
    static const float * gates(const GroupPassArguments & a) { return a.gates; }
    static _Float16 * outputs(const GroupPassArguments & a) { return a.outputs; }
    static float * state(const GroupPassArguments & a) { return a.state; }
    static const Segment * segments(const GroupPassArguments & a) { return a.segments; }
    static const UnitBlock * units(const GroupPassArguments & a) { return a.units; }
    static int layout_rows(const GroupPassArguments & a) { return a.layout_rows; }
    static int pass(const GroupPassArguments & a) { return a.pass; }

    static UnitOf unit_of(const GroupPassArguments & a, int unit) {
        return {a.head + unit / a.head_units, a.pass_unit + unit % a.head_units};
    }

    static float * pass_statistics(const GroupPassArguments & a, int block) {
        return a.state + static_cast<size_t>(a.layout_rows) * kHeadDimensions + static_cast<size_t>(block) * 4 * 32;
    }

    static attention::KeySpans spans(const GroupPassArguments & a, int unit, const uint8_t * slot) {
        const UnitOf u = unit_of(a, unit);
        const uintptr_t keys =
            reinterpret_cast<uintptr_t>(slot) + static_cast<size_t>(u.head - a.head) * 2 * a.part_bytes;
        const uintptr_t sources[2][2] = {{keys, keys + a.block_bytes},
                                         {keys + a.part_bytes, keys + a.part_bytes + a.block_bytes}};
        const int segment = a.units[u.index].segment;
        const Segment & s = a.segments[segment];
        const int window = a.pass * kPassBlocks;
        attention::KeySpans k;
        k.count = 0;
        k.scale = a.scales != nullptr ? a.scales[segment * kHeads + u.head] : 1.0f;
        int first = 0;
#pragma clang loop vectorize(disable)
        for (int r = 0; r < s.range_count; r++) {
            const KeyRange & range = a.ranges[s.range_first + r];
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

    static float * statistics(const GroupPassArguments & a, int unit) {
        const UnitBlock & at = a.units[unit_of(a, unit).index];
        return a.segments[at.segment].passes > 1 ? pass_statistics(a, at.block) : nullptr;
    }
};

template <class L, class A>
concept UnitLayout = requires(const A & a, int unit) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
    { L::gates(a) } -> std::convertible_to<const float *>;
    { L::units(a) } -> std::convertible_to<const UnitBlock *>;
    { L::layout_rows(a) } -> std::convertible_to<int>;
    { L::unit_of(a, unit) } -> std::convertible_to<UnitOf>;
};

template <class A, UnitLayout<A> L>
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<Queries> out) {
        const UnitOf u = L::unit_of(a, unit.index);
        const size_t head_block = static_cast<size_t>(u.head) * (L::layout_rows(a) / 32) + L::units(a)[u.index].block;
        if (L::gates(a) != nullptr) {
            vector::prefetch_to_l2(L::gates(a) + head_block * 32 * kHeadDimensions, 32 * kHeadDimensions * 4,
                                   32 * kHeadDimensions * 4, 1);
        }
        const Vector<_Float16> * tiles = vector::vectors(L::queries(a) + head_block * kHeadTiles * fp16::kHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class L, class A>
concept PassLayout = UnitLayout<L, A> && requires(const A & a, int block) {
    { L::segments(a) } -> std::convertible_to<const Segment *>;
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
    { L::state(a) } -> std::convertible_to<float *>;
    { L::pass(a) } -> std::convertible_to<int>;
    { L::pass_statistics(a, block) } -> std::convertible_to<float *>;
};

template <class A, PassLayout<A> L>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<Outputs> in) {
        const UnitOf u = L::unit_of(a, unit.index);
        const UnitBlock & at = L::units(a)[u.index];
        const Segment & s = L::segments(a)[at.segment];
        const int block = at.block;
        const int passes = s.passes;
        const int end = s.first + s.rows;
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
                    vector::vectors(L::state(a) + static_cast<size_t>(row) * kHeadDimensions));
                if (L::pass(a) < passes - 1) continue;
                values = to_float16(merged.low(), merged.high());
            }
            const size_t written = static_cast<size_t>(row) * kHidden + u.head * kHeadDimensions;
            if (L::gates(a) != nullptr) {
                const float * gates =
                    L::gates(a) + (static_cast<size_t>(u.head) * L::layout_rows(a) + row) * kHeadDimensions;
                const VectorPair<float> v = to_float32(values);
                values = to_float16(v.low() * vector::load(gates), v.high() * vector::load(gates + 32));
            }
            vector::vectors(L::outputs(a) + written)[0] = values;
        }
    }
};

struct GroupPassUnits {
    static int units(const GroupPassArguments & a) { return a.group * a.head_units; }
};

template <int kPassBlocks, int kScoreRing, class W>
using GroupPassSchedule = schedule::Pipeline<
    GroupPassArguments,
    schedule::Chain<
        schedule::Stage<LoadQueries<GroupPassArguments, GroupPassLayout<kPassBlocks, W>>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::SpanScores<GroupPassArguments, GroupPassLayout<kPassBlocks, W>>,
                        schedule::OnDriver<0>, schedule::Ring<kScoreRing>>,
        schedule::Stage<attention::SpanSoftmax<GroupPassArguments, GroupPassLayout<kPassBlocks, W>>,
                        schedule::OnWorkers<1>, schedule::Ring<kScoreRing>>,
        schedule::Stage<attention::SpanValues<GroupPassArguments, GroupPassLayout<kPassBlocks, W>>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteRows<GroupPassArguments, GroupPassLayout<kPassBlocks, W>>, schedule::OnWorkers<2>>>,
    GroupPassUnits>;

struct CacheArguments {
    const _Float16 * keys;
    const _Float16 * values;
    uint8_t * cache_keys;
    uint8_t * cache_values;
    int stride;
    int frame_blocks;
    int blocks;
    int cache_frames;
    int frames;
    int frames_seen;
};

struct CacheLayout {
    static const _Float16 * keys(const CacheArguments & a) { return a.keys; }
    static const _Float16 * values(const CacheArguments & a) { return a.values; }
    static uint8_t * cache_keys(const CacheArguments & a) { return a.cache_keys; }
    static uint8_t * cache_values(const CacheArguments & a) { return a.cache_values; }
    static int stride(const CacheArguments & a) { return a.stride; }
    static int frame_blocks(const CacheArguments & a) { return a.frame_blocks; }
    static int blocks(const CacheArguments & a) { return a.blocks; }
    static int cache_frames(const CacheArguments & a) { return a.cache_frames; }
    static int frames_seen(const CacheArguments & a) { return a.frames_seen; }
};

template <class L, class A>
concept CachedTilesLayout = requires(const A & a) {
    { L::keys(a) } -> std::convertible_to<const _Float16 *>;
    { L::values(a) } -> std::convertible_to<const _Float16 *>;
    { L::cache_keys(a) } -> std::convertible_to<uint8_t *>;
    { L::cache_values(a) } -> std::convertible_to<uint8_t *>;
    { L::stride(a) } -> std::convertible_to<int>;
    { L::frame_blocks(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
    { L::cache_frames(a) } -> std::convertible_to<int>;
    { L::frames_seen(a) } -> std::convertible_to<int>;
};

template <class A, CachedTilesLayout<A> L>
struct CopyToCache {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(fp16::kBytes % 128 == 0);

    static void copy_tiles(uint8_t * destination, const _Float16 * source, int tiles) {
        const auto * from = reinterpret_cast<const uint8_t *>(source);
        const size_t vectors = static_cast<size_t>(tiles) * (fp16::kBytes / 128);
        for (size_t k = 0; k < vectors; k++) {
            vector::store_unaligned(destination + 128 * k, vector::load_unaligned<uint8_t>(from + 128 * k));
        }
    }

    static void run(const A & a, schedule::Unit unit) {
        const int f = unit.index / kHeads;
        const int head = unit.index % kHeads;
        const int blocks = L::blocks(a);
        const int capacity = L::cache_frames(a) * blocks;
        const int slot = (L::frames_seen(a) + f) % L::cache_frames(a) * blocks;
        const size_t first = static_cast<size_t>(f) * L::frame_blocks(a);
        copy_tiles(L::cache_keys(a) + (static_cast<size_t>(head) * capacity + slot) * kHeadTiles * fp16::kBytes,
                   L::keys(a) + (static_cast<size_t>(head) * L::stride(a) + first) * kHeadTiles * fp16::kHalfwords,
                   blocks * kHeadTiles);
        for (int dt = 0; dt < kHeadTiles; dt++) {
            copy_tiles(
                L::cache_values(a) + ((static_cast<size_t>(head) * kHeadTiles + dt) * capacity + slot) * fp16::kBytes,
                L::values(a) +
                    ((static_cast<size_t>(head) * kHeadTiles + dt) * L::stride(a) + first) * fp16::kHalfwords,
                blocks);
        }
    }
};

struct CacheUnits {
    static int units(const CacheArguments & a) { return a.frames * kHeads; }
};

using CacheSchedule = schedule::Pipeline<
    CacheArguments, schedule::Chain<schedule::Stage<CopyToCache<CacheArguments, CacheLayout>, schedule::OnWorkers<0>>>,
    CacheUnits>;

struct Unweighted {
    template <class N, class... Edges>
    using Uses = schedule::Placed<N, Edges...>;
    template <class P>
    static const float * scales(const P &) {
        return nullptr;
    }
    template <class P>
    static const float * gates(const P &) {
        return nullptr;
    }
};

template <class T>
struct ScaledBy {
    template <class N, class... Edges>
    using Uses = schedule::Placed<N, Edges..., schedule::Reads<T>>;
    template <class P>
    static const float * scales(const P & a) {
        return a.template read<T>();
    }
    template <class P>
    static const float * gates(const P &) {
        return nullptr;
    }
};

template <class T>
struct GatedBy {
    template <class N, class... Edges>
    using Uses = schedule::Placed<N, Edges..., schedule::Reads<T>>;
    template <class P>
    static const float * scales(const P &) {
        return nullptr;
    }
    template <class P>
    static const float * gates(const P & a) {
        return a.template read<T>();
    }
};

template <Segmenting S>
using SegmentsOf = SegmentTable<S::kMaximumSegments>;
template <Segmenting S>
using RangesOf = RangeTable<S::kMaximumRanges>;

template <Segmenting S>
struct Tables {
    static runtime::Status run(
        const schedule::Placed<Planned<S>, schedule::Writes<SegmentsOf<S>>, schedule::Writes<RangesOf<S>>,
                               schedule::Writes<UnitBlocks>> & a) {
        const Plan & plan = a.plan;
        Segment * segments = a.template write<SegmentsOf<S>>();
        TableSink sink(segments, a.template write<RangesOf<S>>(), kChoicePassBlocks[plan.choice.index]);
        S::segments(S::values(a), sink);
        const int count = sink.finish();
        UnitBlock * units = a.template write<UnitBlocks>();
        int unit = 0;
        for (int pass = 0; pass < plan.choice.passes; pass++) {
            for (int segment = 0; segment < count; segment++) {
                if (segments[segment].passes <= pass) continue;
                const int end = segments[segment].first + segments[segment].rows;
                for (int row = segments[segment].first; row < end; row += 32) {
                    units[unit++] = {static_cast<int16_t>(segment), static_cast<int16_t>(row / 32)};
                }
            }
        }
        return {};
    }
};

template <Segmenting S, class W>
struct GroupFeed {
    static schedule::StreamFeed<W> of(
        const schedule::Placed<Planned<S>, schedule::Reads<vision_transformer::KeyTiles<kHidden>>,
                               schedule::Reads<vision_transformer::ValueTiles<kHidden>>> & a) {
        const Plan & plan = a.plan;
        const int blocks = plan.layout_rows / 32;
        return {GroupTiles{a.template read<vision_transformer::KeyTiles<kHidden>>(),
                           a.template read<vision_transformer::ValueTiles<kHidden>>(), S::cache_keys(a),
                           S::cache_values(a), plan.cache_capacity, plan.choice.group, blocks, plan.shape.cache_blocks,
                           static_cast<size_t>(blocks) * kHeadTiles * fp16::kBytes,
                           static_cast<size_t>(plan.shape.cache_blocks) * kHeadTiles * fp16::kBytes},
                kHeads / plan.choice.group};
    }
};

template <Segmenting S>
struct Groups {
    static constexpr int count(const Planned<S> & a) { return kHeads / a.plan.choice.group; }
};

template <Segmenting S>
struct Passes {
    static constexpr int count(const Planned<S> & a, int) { return a.plan.choice.passes; }
};

template <Segmenting S>
using PassUses = typename S::Weights::template Uses<Planned<S>, schedule::Reads<SegmentsOf<S>>,
                                                    schedule::Reads<RangesOf<S>>, schedule::Reads<UnitBlocks>>;

template <Segmenting S>
struct GroupPass {
    static GroupPassArguments of(const PassUses<S> & a, int group, int pass) {
        const Planned<S> & values = a;
        const Plan & plan = values.plan;
        const int blocks = plan.layout_rows / 32;
        const size_t block_bytes = static_cast<size_t>(blocks) * kHeadTiles * fp16::kBytes;
        GroupPassArguments b{};
        b.queries = values.queries;
        b.gates = S::Weights::gates(a);
        b.outputs = values.outputs;
        b.state = values.state;
        b.segments = a.template read<SegmentsOf<S>>();
        b.ranges = a.template read<RangesOf<S>>();
        b.units = a.template read<UnitBlocks>();
        b.scales = S::Weights::scales(a);
        b.layout_rows = plan.layout_rows;
        b.blocks[0] = blocks;
        b.blocks[1] = plan.shape.cache_blocks;
        b.block_bytes = block_bytes;
        b.part_bytes = block_bytes + static_cast<size_t>(plan.shape.cache_blocks) * kHeadTiles * fp16::kBytes;
        b.group = plan.choice.group;
        b.group_index = group;
        b.head = group * plan.choice.group;
        b.head_units = plan.pass_first[pass + 1] - plan.pass_first[pass];
        b.pass = pass;
        b.pass_unit = plan.pass_first[pass];
        return b;
    }
};

template <Segmenting S, int kChoice>
struct Chosen {
    static bool usable(const Planned<S> & a) { return a.plan.choice.index == kChoice; }
};

template <Segmenting S, int kChoice>
using GroupEntries = schedule::Sequence<
    schedule::Start<GroupKeyValueSlots<S, kChoice>, GroupFeed<S, GroupKeyValueSlots<S, kChoice>>>,
    schedule::Repeat<
        Groups<S>,
        schedule::Repeat<Passes<S>, schedule::Bound<GroupPassSchedule<kChoicePassBlocks[kChoice], kChoiceRings[kChoice],
                                                                      GroupKeyValueSlots<S, kChoice>>,
                                                    GroupPass<S>>>>>;

template <Segmenting S, int kChoice>
struct ChoiceChain {
    using Type =
        schedule::Either<Chosen<S, kChoice>, GroupEntries<S, kChoice>, typename ChoiceChain<S, kChoice + 1>::Type>;
};
template <Segmenting S>
struct ChoiceChain<S, kChoices - 1> {
    using Type = GroupEntries<S, kChoices - 1>;
};

template <Segmenting S>
using Entries = schedule::Sequence<schedule::Serial<Tables<S>>, typename ChoiceChain<S, 0>::Type>;

}
#pragma GCC visibility pop
