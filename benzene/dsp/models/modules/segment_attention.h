#pragma once

#include "dsp/models/modules/segment_attention/group_pass.h"
#include "dsp/models/modules/segment_attention/plan.h"
#include "dsp/schedule/graph.h"

namespace benzene::models::segment_attention {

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
