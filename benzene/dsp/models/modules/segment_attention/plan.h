#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/vision_transformer/tensors.h"
#include "dsp/primitives/attention/layout.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/vtcm_layout.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/vector.h"

namespace benzene::models::segment_attention {

namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
using vector::Vector;
using vision_transformer::kHeadDimensions;
using vision_transformer::kHeads;
using vision_transformer::kHidden;
using vision_transformer::kHeadTiles;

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

}
