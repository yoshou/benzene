#pragma once

#include <concepts>

#include "dsp/models/modules/vision_transformer/tensors.h"
#include "dsp/primitives/attention/scores.h"
#include "dsp/primitives/attention/values.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

namespace attention = primitives::attention;
using vector::Vector;
using vector::VectorPair;
using Words = fp16::Words;

constexpr int kKeyPass = 2048;
constexpr int kPassBlocks = kKeyPass / 32;
constexpr int kLongPassBlocks = 272;

constexpr bool long_pass(int segment_blocks) {
    return segment_blocks > kPassBlocks && segment_blocks <= kLongPassBlocks;
}

struct AttentionArguments {
    const _Float16 * queries;
    _Float16 * outputs;
    float * state;
    int head;
    int blocks;
    int segment_blocks;
    int segment_tokens;
    int pass_first;
    bool single;
    bool first_pass;
};

struct HeadTiles {
    const _Float16 * keys;
    const _Float16 * values;
    HeadStripes<> stripes;
};

struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = HeadTiles;
    static int transfers(const Source & s, int) { return head_transfers(s.stripes); }
    [[gnu::always_inline]] static schedule::Transfer transfer(const Source & s, int head, int part) {
        return head_transfer(s.keys, s.values, s.stripes, head, part, 0,
                             static_cast<size_t>(s.stripes.blocks) * kHeadTiles * fp16::kBytes);
    }
    static int segment(const AttentionArguments & a, int) { return a.head; }
};

template <int kPassBlocksValue, class KeyValuesStream = HeadKeyValues>
struct AttentionLayout {
    static constexpr int kDTiles = kHeadTiles;
    static constexpr int kPass = kPassBlocksValue;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kPass> {};
    struct Probabilities : fp16::Buffer<kPass + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    static attention::KeyRange keys(const AttentionArguments & a, int unit) {
        const int first = unit / a.segment_blocks * a.segment_blocks + a.pass_first;
        int keys = a.segment_tokens - 32 * a.pass_first;
        keys = keys < 32 * kPass ? keys : 32 * kPass;
        return {(keys + 31) / 32, keys, static_cast<size_t>(first) * kHeadTiles, static_cast<size_t>(first)};
    }
    using KeyValues = KeyValuesStream;
    static size_t value_offset(const AttentionArguments & a) { return static_cast<size_t>(a.blocks) * kHeadTiles * 16; }
    static int value_stride(const AttentionArguments & a) { return a.blocks; }
    static const _Float16 * queries(const AttentionArguments & a) { return a.queries; }
    static _Float16 * outputs(const AttentionArguments & a) { return a.outputs; }
    static float * state(const AttentionArguments & a) { return a.state; }
    static int head(const AttentionArguments & a) { return a.head; }
    static int blocks(const AttentionArguments & a) { return a.blocks; }
    static int segment_blocks(const AttentionArguments & a) { return a.segment_blocks; }
    static int pass_first(const AttentionArguments & a) { return a.pass_first; }
    static bool single(const AttentionArguments & a) { return a.single; }
    static bool first_pass(const AttentionArguments & a) { return a.first_pass; }
    static float * pass_statistics(const AttentionArguments & a, int block) {
        return a.state + static_cast<size_t>(a.blocks) * 32 * kHeadDimensions + static_cast<size_t>(block) * 4 * 32;
    }
};

template <class L, class A>
concept QueryLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
    { L::head(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <class A, QueryLayout<A> L>
    requires attention::Shaped<L>
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const size_t head_block = static_cast<size_t>(L::head(a)) * L::blocks(a) + unit.index;
        const Vector<_Float16> * tiles = vector::vectors(L::queries(a) + head_block * kHeadTiles * fp16::kHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class L, class A>
concept PassLayout = requires(const A & a, int block) {
    { L::single(a) } -> std::convertible_to<bool>;
    { L::pass_statistics(a, block) } -> std::convertible_to<float *>;
};

template <class A, PassLayout<A> L>
    requires attention::RangeLayout<L, A>
struct PassSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Scores> in,
                    schedule::Out<typename L::Probabilities> out) {
        const attention::KeyRange range = L::keys(a, unit.index);
        if (L::single(a)) {
            tile::attention::softmax(in.data, range.keys, out.data);
            return;
        }
        Vector<float> statistics[2];
        tile::attention::softmax(in.data, range.keys, out.data, statistics);
        float * s = L::pass_statistics(a, unit.index);
        vector::store(s, statistics[0]);
        vector::store(s + 32, statistics[1]);
    }
};

template <class L, class A>
concept HeadRowsLayout = PassLayout<L, A> && requires(const A & a) {
    { L::kPass } -> std::convertible_to<int>;
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
    { L::state(a) } -> std::convertible_to<float *>;
    { L::head(a) } -> std::convertible_to<int>;
    { L::segment_blocks(a) } -> std::convertible_to<int>;
    { L::pass_first(a) } -> std::convertible_to<int>;
    { L::first_pass(a) } -> std::convertible_to<bool>;
};

template <class A, HeadRowsLayout<A> L, int kWidth>
    requires attention::Shaped<L>
struct WriteHeadRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in) {
        const int block = unit.index;
        Words rows[32];
        fp16::untranspose_rows(in.data, in.data + 16, rows);
        _Float16 * out = L::outputs(a) + static_cast<size_t>(32) * block * kWidth +
                         static_cast<size_t>(L::head(a)) * kHeadDimensions;
        if (L::single(a)) {
            for (int r = 0; r < 32; r++)
                vector::vectors(out + static_cast<size_t>(r) * kWidth)[0] = vector::reinterpret<_Float16>(rows[r]);
            return;
        }
        float * s = L::pass_statistics(a, block);
        const bool last = L::segment_blocks(a) - L::pass_first(a) <= L::kPass;
        alignas(128) float weights[2][32];
        tile::attention::merge_weights(L::first_pass(a), s, weights);
        for (int r = 0; r < 32; r++) {
            const VectorPair<float> merged = tile::attention::merge_row(
                vector::reinterpret<_Float16>(rows[r]), weights, r, L::first_pass(a),
                vector::vectors(L::state(a) + (static_cast<size_t>(32) * block + r) * kHeadDimensions));
            if (last)
                vector::vectors(out + static_cast<size_t>(r) * kWidth)[0] = to_float16(merged.low(), merged.high());
        }
    }
};

struct HeadBlockUnits {
    static int units(const AttentionArguments & a) { return a.blocks; }
};

template <int kPass, int kRing, int kWidth, class KeyValuesStream = HeadKeyValues>
using AttentionSchedule = schedule::Pipeline<
    AttentionArguments,
    schedule::Chain<
        schedule::Stage<LoadQueries<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::StreamedScores<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnDriver<0>, schedule::Ring<kRing>>,
        schedule::Stage<PassSoftmax<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnWorkers<1>, schedule::Ring<kRing>>,
        schedule::Stage<attention::StreamedValues<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteHeadRows<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>, kWidth>,
                        schedule::OnWorkers<2>>>,
    HeadBlockUnits>;

template <class Rows, int kSlots>
struct HeadKeyValueSlots : HeadKeyValues {
    static constexpr schedule::Slots<HeadKeyValueSlots> slots(const Geometry & g) {
        return {kSlots, static_cast<size_t>(2) * (Rows::layout_rows(g) / 32) * kHeadTiles * fp16::kBytes};
    }
};

inline AttentionArguments block_attention(const _Float16 * queries, _Float16 * outputs, float * state, int layout_rows,
                                          int segment_blocks, int segment_tokens) {
    AttentionArguments b{};
    b.queries = queries;
    b.outputs = outputs;
    b.state = state;
    b.blocks = layout_rows / 32;
    b.segment_blocks = segment_blocks;
    b.segment_tokens = segment_tokens;
    b.single = b.segment_blocks <= (long_pass(b.segment_blocks) ? kLongPassBlocks : kPassBlocks);
    return b;
}

template <int kWidth>
struct FrameAttention {
    static AttentionArguments of(
        const Block<schedule::Reads<QueryTiles<kWidth>>, schedule::Writes<AttentionRows<kWidth>>,
                    schedule::Writes<AttentionState>> & a) {
        const BlockValues & values = a;
        return block_attention(a.template read<QueryTiles<kWidth>>(), a.template write<AttentionRows<kWidth>>(),
                               a.template write<AttentionState>(), FrameRows::layout_rows(values),
                               FrameRows::segment_blocks(values), values.tokens_per_frame);
    }
};

template <int kWidth>
struct GlobalAttention {
    static AttentionArguments of(
        const Block<schedule::Reads<QueryTiles<kWidth>>, schedule::Writes<AttentionRows<kWidth>>,
                    schedule::Writes<AttentionState>> & a) {
        const BlockValues & values = a;
        return block_attention(a.template read<QueryTiles<kWidth>>(), a.template write<AttentionRows<kWidth>>(),
                               a.template write<AttentionState>(), GlobalRows::layout_rows(values),
                               GlobalRows::segment_blocks(values), values.tokens);
    }
};

template <class W, int kWidth>
struct KeyValuesFeed {
    static schedule::StreamFeed<W> of(const schedule::Placed<AttentionArguments, schedule::Reads<KeyTiles<kWidth>>,
                                                             schedule::Reads<ValueTiles<kWidth>>> & a) {
        const AttentionArguments & values = a;
        return {HeadTiles{a.template read<KeyTiles<kWidth>>(), a.template read<ValueTiles<kWidth>>(),
                          head_stripes<kWidth / kHeadDimensions>(values.blocks)},
                kWidth / kHeadDimensions};
    }
};

struct LongPasses {
    static bool usable(const AttentionArguments & a) { return long_pass(a.segment_blocks); }
};

template <int kWidth>
struct Heads {
    static constexpr int count(const AttentionArguments &) { return kWidth / kHeadDimensions; }
};

template <int kPassBlocksValue>
struct HeadPasses {
    static constexpr int count(const AttentionArguments & a, int) {
        return (a.segment_blocks + kPassBlocksValue - 1) / kPassBlocksValue;
    }
};

template <int kPassBlocksValue>
struct HeadPass {
    static AttentionArguments of(const AttentionArguments & a, int head, int pass) {
        AttentionArguments b = a;
        b.head = head;
        b.pass_first = pass * kPassBlocksValue;
        b.first_pass = pass == 0;
        return b;
    }
};

template <int kPassBlocksValue, int kRing, class W, int kWidth>
using HeadEntries =
    schedule::Repeat<Heads<kWidth>,
                     schedule::Repeat<HeadPasses<kPassBlocksValue>,
                                      schedule::Bound<AttentionSchedule<kPassBlocksValue, kRing, kWidth, W>,
                                                      HeadPass<kPassBlocksValue>>>>;

template <int kPassBlocksValue, int kRing, class W, int kWidth>
using PassEntries =
    schedule::Sequence<schedule::Start<W, KeyValuesFeed<W, kWidth>>, HeadEntries<kPassBlocksValue, kRing, W, kWidth>>;

template <class V, class Rows, int kWidth>
using AttentionEntries =
    schedule::With<V, schedule::Either<LongPasses, PassEntries<kLongPassBlocks, 5, HeadKeyValueSlots<Rows, 1>, kWidth>,
                                       PassEntries<kPassBlocks, 6, HeadKeyValueSlots<Rows, 2>, kWidth>>>;

}
