#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/segment_attention/plan.h"
#include "dsp/primitives/attention/scores.h"
#include "dsp/primitives/attention/softmax.h"
#include "dsp/primitives/attention/values.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::models::segment_attention {

using vector::VectorPair;
using Words = fp16::Words;

struct GroupTiles {
    const uint8_t * cache_keys;
    const uint8_t * cache_values;
    int cache_capacity;
    int group;
    int blocks;
    int cache_blocks;
    size_t block_bytes;
    size_t cache_bytes;
};

struct GroupPassValues {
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

struct GroupKeySource {
    using Element = _Float16;
};

struct GroupValueSource {
    using Element = _Float16;
};

struct GroupKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = schedule::Placed<GroupTiles, schedule::Reads<GroupKeySource>, schedule::Reads<GroupValueSource>>;
    static int transfers(const Source & s, int) { return s.group * (s.cache_blocks > 0 ? 4 : 2); }
    static schedule::Transfer transfer(const Source & s, int g, int index) {
        const _Float16 * own_keys = s.read<GroupKeySource>();
        const _Float16 * own_values = s.read<GroupValueSource>();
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
                return {keys, own_keys + own, bytes(s.block_bytes), 1, bytes(s.block_bytes), bytes(s.block_bytes)};
            case 1:
                return {keys + part_bytes,    own_values + own,    bytes(s.block_bytes), 1,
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
    static int segment(const GroupPassValues & a, int) { return a.group_index; }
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

template <Segmenting S>
using GroupPassUses =
    typename S::Weights::template Uses<GroupPassValues, schedule::Reads<vision_transformer::QueryTiles<kHidden>>,
                                       schedule::Updates<vision_transformer::AttentionRows<kHidden>>,
                                       schedule::Updates<vision_transformer::AttentionState>,
                                       schedule::Reads<SegmentsOf<S>>, schedule::Reads<RangesOf<S>>,
                                       schedule::Reads<UnitBlocks>>;

template <int kPassBlocksValue, class W, Segmenting S>
struct GroupPassLayout {
    static constexpr int kDTiles = kHeadTiles;
    static constexpr int kPassBlocks = kPassBlocksValue;
    using Uses = GroupPassUses<S>;
    using Queries = segment_attention::Queries;
    struct Scores : fp16::Buffer<kPassBlocks> {};
    struct Probabilities : fp16::Buffer<kPassBlocks + 1> {};
    using Outputs = segment_attention::Outputs;

    using KeyValues = W;

    static const _Float16 * queries(const Uses & a) {
        return a.template read<vision_transformer::QueryTiles<kHidden>>();
    }
    static const float * gates(const Uses & a) { return S::Weights::gates(a); }
    static const float * scales(const Uses & a) { return S::Weights::scales(a); }
    static _Float16 * outputs(const Uses & a) { return a.template write<vision_transformer::AttentionRows<kHidden>>(); }
    static float * state(const Uses & a) { return a.template write<vision_transformer::AttentionState>(); }
    static const Segment * segments(const Uses & a) { return a.template read<SegmentsOf<S>>(); }
    static const KeyRange * ranges(const Uses & a) { return a.template read<RangesOf<S>>(); }
    static const UnitBlock * units(const Uses & a) { return a.template read<UnitBlocks>(); }
    static int layout_rows(const Uses & a) { return a.layout_rows; }
    static int pass(const Uses & a) { return a.pass; }

    static UnitOf unit_of(const Uses & a, int unit) {
        return {a.head + unit / a.head_units, a.pass_unit + unit % a.head_units};
    }

    static float * pass_statistics(const Uses & a, int block) {
        return state(a) + static_cast<size_t>(a.layout_rows) * kHeadDimensions + static_cast<size_t>(block) * 4 * 32;
    }

    static attention::KeySpans spans(const Uses & a, int unit, const uint8_t * slot) {
        const UnitOf u = unit_of(a, unit);
        const uintptr_t keys =
            reinterpret_cast<uintptr_t>(slot) + static_cast<size_t>(u.head - a.head) * 2 * a.part_bytes;
        const uintptr_t sources[2][2] = {{keys, keys + a.block_bytes},
                                         {keys + a.part_bytes, keys + a.part_bytes + a.block_bytes}};
        const int segment = units(a)[u.index].segment;
        const Segment & s = segments(a)[segment];
        const int window = a.pass * kPassBlocks;
        attention::KeySpans k;
        k.count = 0;
        k.scale = scales(a) != nullptr ? scales(a)[segment * kHeads + u.head] : 1.0f;
        int first = 0;
#pragma clang loop vectorize(disable)
        for (int r = 0; r < s.range_count; r++) {
            const KeyRange & range = ranges(a)[s.range_first + r];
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

    static float * statistics(const Uses & a, int unit) {
        const UnitBlock & at = units(a)[unit_of(a, unit).index];
        return segments(a)[at.segment].passes > 1 ? pass_statistics(a, at.block) : nullptr;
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
    static int units(const GroupPassValues & a) { return a.group * a.head_units; }
};

template <int kPassBlocks, int kScoreRing, class W, Segmenting S>
using GroupPassSchedule = schedule::Pipeline<
    GroupPassUses<S>,
    schedule::Chain<
        schedule::Stage<LoadQueries<GroupPassUses<S>, GroupPassLayout<kPassBlocks, W, S>>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::SpanScores<GroupPassUses<S>, GroupPassLayout<kPassBlocks, W, S>>,
                        schedule::OnDriver<0>, schedule::Ring<kScoreRing>>,
        schedule::Stage<attention::SpanSoftmax<GroupPassUses<S>, GroupPassLayout<kPassBlocks, W, S>>,
                        schedule::OnWorkers<1>, schedule::Ring<kScoreRing>>,
        schedule::Stage<attention::SpanValues<GroupPassUses<S>, GroupPassLayout<kPassBlocks, W, S>>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteRows<GroupPassUses<S>, GroupPassLayout<kPassBlocks, W, S>>, schedule::OnWorkers<2>>>,
    GroupPassUnits>;

}
