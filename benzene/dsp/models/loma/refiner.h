#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/loma/graphs.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/operators/int8_maps/convolution.h"
#include "dsp/operators/int8_maps/depthwise.h"
#include "dsp/operators/int8_maps/max_pool.h"
#include "dsp/primitives/depthwise_int8.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::loma {

namespace refiner_part = protocol::loma::refiner_part;
namespace convolution_part = protocol::loma::convolution_part;
namespace depthwise_part = protocol::loma::depthwise_part;
namespace quantizer_part = protocol::loma::quantizer_part;
namespace convolution_int8 = kernels::convolution_int8;
namespace depthwise_int8 = primitives::depthwise_int8;
using convolution_int8::kSlack;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kLanes = schedule::kLanes;
constexpr int kConcatenateItemPixels = 256;

struct Size {
    int height;
    int width;
};

inline const uint8_t * convolution_weights(const LayerWeights & weights) {
    return weights.part<uint8_t>(convolution_part::kWeights);
}

struct Quantizer {
    const float * R;
    const float * Zq;
};

inline Quantizer quantizer_of(const LayerWeights & weights) {
    return {weights.part<float>(quantizer_part::kReciprocalScales), weights.part<float>(quantizer_part::kOffsets)};
}

using int8_maps::Input;
using int8_maps::Output;

struct ConvolutionValues {
    int height;
    int width;
    const uint8_t * weights;
    int zero_point;
    int offset;
    int stride;
    int columns;
};

using CodesUses = int8_maps::CodesUses<ConvolutionValues>;
using UpdatedCodesUses = int8_maps::UpdatedCodesUses<ConvolutionValues>;
using RowsUses = int8_maps::RowsUses<ConvolutionValues>;

template <class S>
struct MapLayout : int8_maps::Layout<S> {
    static Vector<uint8_t> padding(const ConvolutionValues & a, int) {
        return Vector<uint8_t>::splat(static_cast<uint8_t>(a.zero_point));
    }
    template <class U>
    static uint8_t * maps(const U & a, int column_block) {
        return a.template write<int8_maps::Output>() + a.offset + 32 * column_block;
    }
    static int map_stride(const ConvolutionValues & a) { return a.stride; }
    static int out_stride(const ConvolutionValues & a) { return a.stride; }
    static int out_columns(const ConvolutionValues & a) { return a.columns; }
};

template <int kChannels, int kTaps, int kColumns>
using LayerShape =
    convolution_int8::Shape<kChannels, kTaps, 1, kColumns, false, convolution_int8::kRowBlocks<kChannels, kTaps>>;

template <int kChannels, int kTaps, int kColumns>
using Codes = int8_maps::CodesEntry<CodesUses, MapLayout<LayerShape<kChannels, kTaps, kColumns>>>;

template <int kChannels, int kColumns>
using UpdatedCodes = int8_maps::CodesEntry<UpdatedCodesUses, MapLayout<LayerShape<kChannels, 1, kColumns>>>;

template <int kChannels, int kColumns>
using Rows = int8_maps::RowsSchedule<RowsUses, MapLayout<LayerShape<kChannels, 1, kColumns>>>;

using int8_maps::DepthwiseSchedule;
using int8_maps::DepthwiseValues;
using int8_maps::PoolSchedule;
using int8_maps::PoolValues;

struct ConcatenationValues {
    int first_channels;
    int second_channels;
    int pixels;
    int output_channels;
};

struct ConcatenationFirst {
    using Element = uint8_t;
};

struct ConcatenationSecond {
    using Element = uint8_t;
};

struct ConcatenationOutput {
    using Element = uint8_t;
};

using ConcatenationUses = schedule::Placed<ConcatenationValues, Reads<ConcatenationFirst>, Reads<ConcatenationSecond>,
                                           Writes<ConcatenationOutput>>;

inline void concatenate_pixels(const ConcatenationUses & a, int item) {
    const int end = (item + 1) * kConcatenateItemPixels < a.pixels ? (item + 1) * kConcatenateItemPixels : a.pixels;
    const int tail = a.output_channels - a.first_channels - a.second_channels;

    int p = item * kConcatenateItemPixels;
    if (a.first_channels == 64 && a.second_channels == 64 && a.output_channels == 128) {
        const Mask first_half = Mask::first_bytes(64);
        for (; p < end; p++) {
            const Vector<uint8_t> first =
                vector::load_unaligned(a.read<ConcatenationFirst>() + static_cast<size_t>(p) * 64);
            const Vector<uint8_t> second =
                vector::load_unaligned(a.read<ConcatenationSecond>() + static_cast<size_t>(p) * 64);
            store_unaligned(a.write<ConcatenationOutput>() + static_cast<size_t>(p) * 128,
                            select(first_half, first, rotate_right_bytes(second, 64)));
        }
    } else if (a.first_channels == 32 && a.second_channels == 32 && a.output_channels == 64) {
        for (; p + 1 < end; p += 2) {
            const Vector<uint8_t> first =
                vector::load_unaligned(a.read<ConcatenationFirst>() + static_cast<size_t>(p) * 32);
            const Vector<uint8_t> second =
                vector::load_unaligned(a.read<ConcatenationSecond>() + static_cast<size_t>(p) * 32);
            store_unaligned(a.write<ConcatenationOutput>() + static_cast<size_t>(p) * 64,
                            interleave_chunks<32>(second, first).low());
        }
    }

    for (; p < end; p++) {
        uint8_t * o = a.write<ConcatenationOutput>() + static_cast<size_t>(p) * a.output_channels;
        memcpy(o, a.read<ConcatenationFirst>() + static_cast<size_t>(p) * a.first_channels, a.first_channels);
        memcpy(o + a.first_channels, a.read<ConcatenationSecond>() + static_cast<size_t>(p) * a.second_channels,
               a.second_channels);
        if (tail > 0) memset(o + a.first_channels + a.second_channels, 0, tail);
    }
}

struct ConcatenationItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const ConcatenationValues & a) {
        return (a.pixels + kConcatenateItemPixels - 1) / kConcatenateItemPixels;
    }
    static void run(const ConcatenationUses & a, schedule::Unit unit) { concatenate_pixels(a, unit.index); }
};

using ConcatenationSchedule = schedule::WorkerPipeline<ConcatenationUses, ConcatenationItems>;

struct Keypoints {
    using Element = float;
    static float * address(const DetectorValues & a) { return a.keypoints; }
    static const float * address(const DescriptorValues & a) { return a.keypoints; }
};

constexpr size_t patch_count(const DescriptorValues & a) {
    return static_cast<size_t>(a.patch_rows) * a.patch_columns;
}

struct FullInput : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorValues & a) { return pixels(a.height, a.width, 1) * 128 + kSlack; }
    static constexpr size_t bytes(const DescriptorValues & a) { return pixels(a.height, a.width, 1) * 128 + kSlack; }
};

struct HiddenMap : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorValues & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
    static constexpr size_t bytes(const DescriptorValues & a) {
        const size_t full = pixels(a.height, a.width, 1) * 32;
        const size_t patches = patch_count(a) * 768;
        return (full > patches ? full : patches) + kSlack;
    }
};

struct RefinerMiddle : HiddenMap {};
struct HiddenA : HiddenMap {};
struct HiddenB : HiddenMap {};

struct RefinerX0 : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorValues & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
    static constexpr size_t bytes(const DescriptorValues & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
};

struct RefinerBoth : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorValues & a) { return pixels(a.height, a.width, 1) * 64 + kSlack; }
    static constexpr size_t bytes(const DescriptorValues & a) {
        const size_t full = pixels(a.height, a.width, 1) * 64;
        const size_t patches = patch_count(a) * 1536;
        return (full > patches ? full : patches) + kSlack;
    }
};

struct ContextRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorValues & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
    static constexpr size_t bytes(const DescriptorValues & a) {
        const size_t full = pixels(a.height, a.width, 1) * 32;
        const size_t patches = patch_count(a) * 2048;
        return (full > patches ? full : patches) + kSlack;
    }
};

template <class G, int kDivisor, int kChannels, int kStride>
struct PoolOf {
    static PoolValues of(const G & a) { return {a.height / kDivisor, a.width / kDivisor, kChannels, kStride}; }
};

struct RefinerValues {
    int height;
    int width;
    const LayerWeights * weights;
};

template <int kPart, int kOffset, int kStride>
struct PointwiseOf {
    static ConvolutionValues of(const RefinerValues & r) {
        return {r.height, r.width, convolution_weights(r.weights[kPart]), 0, kOffset, kStride, 0};
    }
};

template <int kPart, int kColumns>
struct RowsOf {
    static ConvolutionValues of(const RefinerValues & r) {
        return {r.height, r.width, convolution_weights(r.weights[kPart]), 0, 0, kColumns, kColumns};
    }
};

template <int kOffset, int kStride>
struct DepthwiseOf {
    static DepthwiseValues of(const RefinerValues & r) {
        return {r.height, r.width, kOffset, kStride};
    }
};

template <int kChannels, int kBlock>
struct LoadFilter {
    using Region = depthwise_int8::PackedFilterRegion<kChannels>;

    static void run(const schedule::Placed<RefinerValues, Writes<Region>> & r) {
        using Filter = depthwise_int8::PackedFilter<kChannels>;
        const auto & layer = r.weights[refiner_part::depthwise(kBlock)];
        memcpy(r.template write<Region>(), layer.template part<Filter>(depthwise_part::kPackedFilter), sizeof(Filter));
    }
};

template <int kInputValue, int kWidthValue, int kContextValue, int kDeltasValue>
struct RefinerShape {
    static constexpr int kInput = kInputValue;
    static constexpr int kWidth = kWidthValue;
    static constexpr int kContext = kContextValue;
    static constexpr int kDeltas = kDeltasValue;
    static constexpr bool kWide = kWidth >= 128;
    static constexpr int kBoth = 2 * kWidth;
};

template <class S, int kBlock>
struct HiddenBlock {
    static constexpr bool kIntoBoth = kBlock + 1 == S::kHiddenBlocks && S::kWide;
    static constexpr bool kFromBoth = kBlock == 0 && S::kWide;
    using Source = std::conditional_t<kBlock == 0, std::conditional_t<S::kWide, RefinerBoth, RefinerX0>,
                                      std::conditional_t<kBlock % 2 == 1, HiddenA, HiddenB>>;
    using Target = std::conditional_t<kIntoBoth, RefinerBoth, std::conditional_t<kBlock % 2 == 0, HiddenA, HiddenB>>;
    using Pointwise = std::conditional_t<kIntoBoth, UpdatedCodes<S::kWidth, S::kWidth>, Codes<S::kWidth, 1, S::kWidth>>;
    using Entries = schedule::Sequence<
        schedule::Serial<LoadFilter<S::kWidth, kBlock>>,
        schedule::Bound<DepthwiseSchedule<S::kWidth>,
                        DepthwiseOf<kFromBoth ? S::kWidth : 0, kFromBoth ? S::kBoth : S::kWidth>, Source,
                        RefinerMiddle>,
        schedule::Bound<Pointwise, PointwiseOf<refiner_part::pointwise(kBlock), 0, kIntoBoth ? S::kBoth : S::kWidth>,
                        RefinerMiddle, Target>>;
};

template <class S>
struct RefinerBlocks {
    template <int kBlock>
    using Entry = HiddenBlock<S, kBlock>;
};

template <class S>
struct ConcatenationOf {
    static ConcatenationValues of(const RefinerValues & r) {
        return {S::kWidth, S::kWidth, r.height * r.width, S::kBoth};
    }
};

template <class S, bool kNarrow = !S::kWide>
struct ConcatenationEntry {
    using Type = schedule::Sequence<>;
};
template <class S>
struct ConcatenationEntry<S, true> {
    using Type = schedule::Bound<ConcatenationSchedule, ConcatenationOf<S>,
                                 typename HiddenBlock<S, S::kHiddenBlocks - 1>::Target, RefinerX0, RefinerBoth>;
};

template <class S, bool kPresent = (S::kContext > 0)>
struct ContextRowsEntry {
    using Type = schedule::Sequence<>;
};
template <class S>
struct ContextRowsEntry<S, true> {
    using Type =
        schedule::Bound<Rows<S::kBoth, S::kContext>, RowsOf<refiner_part::context(S::kHiddenBlocks), S::kContext>,
                        RefinerBoth, ContextRows>;
};

template <class S, bool kPresent = (S::kDeltas > 0)>
struct DeltaRowsEntry {
    using Type = schedule::Sequence<>;
};
template <class S>
struct DeltaRowsEntry<S, true> {
    using Type = schedule::Bound<Rows<S::kBoth, S::kDeltas>,
                                 RowsOf<refiner_part::deltas(S::kHiddenBlocks, S::kContext > 0), S::kDeltaColumns>,
                                 RefinerBoth, typename S::Deltas>;
};

template <class S>
struct RefinerOf {
    static RefinerValues of(const typename S::Values & a) {
        const Size size = S::size(a);
        return {size.height, size.width, a.weights + S::kReferences};
    }
};

template <class S>
using Refiner = schedule::With<
    RefinerOf<S>,
    schedule::Bound<Codes<S::kInput, 1, S::kWidth>, PointwiseOf<refiner_part::kBlock1Conv1, 0, S::kWidth>,
                    typename S::Source, RefinerMiddle>,
    schedule::Bound<Codes<S::kWidth, 1, S::kWidth>,
                    PointwiseOf<refiner_part::kBlock1Conv2, S::kWide ? S::kWidth : 0, S::kWide ? S::kBoth : S::kWidth>,
                    RefinerMiddle, std::conditional_t<S::kWide, RefinerBoth, RefinerX0>>,
    int8_maps::BlockSequence<RefinerBlocks<S>::template Entry, S::kHiddenBlocks>,
    typename ConcatenationEntry<S>::Type, typename ContextRowsEntry<S>::Type, typename DeltaRowsEntry<S>::Type>;

}
