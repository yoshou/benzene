#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/primitives/depthwise_int8.h"
#include "dsp/primitives/max_pool_int8.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::models::int8_maps {

namespace convolution_int8 = kernels::convolution_int8;
namespace depthwise_int8 = primitives::depthwise_int8;
namespace max_pool_int8 = primitives::max_pool_int8;

struct Input {
    using Element = uint8_t;
};

struct Output {
    using Element = uint8_t;
};

struct PooledOutput {
    using Element = uint8_t;
};

struct RowsOutput {
    using Element = float;
};

template <class Tag = void>
struct Values {
    int height;
    int width;
    const uint8_t * weights;
};

struct BandValues {
    int height;
    int width;
    const uint8_t * weights;
    size_t input_offset;
    size_t output_offset;
    int first_row;
    int end_row;
};

struct DualBandValues : BandValues {
    size_t pooled_offset;
};

template <class W>
constexpr BandValues band_values(const W & window, const uint8_t * weights) {
    return {window.height,        window.width,           weights,
            window.input_offset,  window.output_offset,   window.first_input_row,
            window.end_input_row};
}

template <class W>
constexpr DualBandValues dual_band_values(const W & window, const uint8_t * weights) {
    return {{window.height,        window.width,            weights,
             window.input_offset,  window.unpooled_offset,  window.first_input_row,
             window.end_input_row},
            window.output_offset};
}

template <class V = Values<>>
using CodesUses = schedule::Placed<V, schedule::Reads<Input>, schedule::Writes<Output>>;

template <class V = Values<>>
using UpdatedCodesUses = schedule::Placed<V, schedule::Reads<Input>, schedule::Updates<Output>>;

template <class V = BandValues>
using BandUses = schedule::Placed<V, schedule::Reads<Input>, schedule::Updates<Output>>;

template <class V = DualBandValues>
using DualBandUses =
    schedule::Placed<V, schedule::Reads<Input>, schedule::Writes<Output>, schedule::Updates<PooledOutput>>;

template <class V = Values<>>
using RowsUses = schedule::Placed<V, schedule::Reads<Input>, schedule::Writes<RowsOutput>>;

template <class S>
struct Layout : S {
    template <class U>
    static const uint8_t * input(const U & a) {
        return a.template read<Input>();
    }
    template <class U>
    static int height(const U & a) {
        return a.height;
    }
    template <class U>
    static int width(const U & a) {
        return a.width;
    }
    template <class U>
    static vector::Vector<uint8_t> padding(const U &, int) {
        return vector::Vector<uint8_t>::zero();
    }
    template <class U>
    static const uint8_t * stream(const U & a) {
        return a.weights;
    }
    template <class U>
    static uint8_t * maps(const U & a, int column_block) {
        return a.template write<Output>() + 32 * column_block;
    }
    template <class U>
    static int map_stride(const U &) {
        return S::kColumns;
    }
    template <class U>
    static float * out(const U & a) {
        return a.template write<RowsOutput>();
    }
    template <class U>
    static int out_stride(const U &) {
        return S::kColumns;
    }
    template <class U>
    static int out_columns(const U &) {
        return S::kColumns;
    }
};

template <class S>
struct BandLayout : Layout<S> {
    template <class U>
    static const uint8_t * input(const U & a) {
        return a.template read<Input>() + a.input_offset;
    }
    template <class U>
    static uint8_t * maps(const U & a, int column_block) {
        return a.template write<Output>() + a.output_offset + 32 * column_block;
    }
    template <class U>
    static int first_input_row(const U & a) {
        return a.first_row;
    }
    template <class U>
    static int end_input_row(const U & a) {
        return a.end_row;
    }
};

template <class S>
struct DualBandLayout : BandLayout<S> {
    template <class U>
    static uint8_t * pooled_maps(const U & a, int column_block) {
        return a.template write<PooledOutput>() + a.pooled_offset + 32 * column_block;
    }
};

template <class A, class L, class R, bool kStrips = (L::kStripRows > 0), bool kSaturated = false, int kRing = 3>
struct CodesEntryOf {
    using Raster = primitives::convolution_int8::RasterTiles<L, kSaturated>;
    using Type =
        convolution_int8::Schedule<A, L, Raster, primitives::convolution_int8::WriteCodes<A, L, Raster, R>, kRing>;
};
template <class A, class L, class R, bool kSaturated, int kRing>
struct CodesEntryOf<A, L, R, true, kSaturated, kRing> {
    using Strips = primitives::convolution_int8::StripTiles<L, kSaturated>;
    using Type = schedule::Either<
        Strips,
        convolution_int8::Schedule<A, L, Strips, primitives::convolution_int8::WriteCodes<A, L, Strips, R>, kRing>,
        typename CodesEntryOf<A, L, R, false, kSaturated, kRing>::Type>;
};

template <class A, class L, class R = convolution_int8::LinearCodes<L>, bool kSaturated = false, int kRing = 3>
using CodesEntry = typename CodesEntryOf<A, L, R, (L::kStripRows > 0), kSaturated, kRing>::Type;

template <class A, class L, int kRing = 3>
using SaturatedCodesEntry = CodesEntry<A, L, convolution_int8::LinearCodes<L>, true, kRing>;

template <class A, class L, class R = convolution_int8::LinearCodes<L>, bool kSaturated = false, int kRing = 3>
using StripCodesSchedule =
    convolution_int8::Schedule<A, L, primitives::convolution_int8::StripTiles<L, kSaturated>,
                               primitives::convolution_int8::WriteCodes<
                                   A, L, primitives::convolution_int8::StripTiles<L, kSaturated>, R>,
                               kRing>;

template <class A, class L, int kRing = 3>
using SaturatedStripCodesSchedule = StripCodesSchedule<A, L, convolution_int8::LinearCodes<L>, true, kRing>;

template <class A, class L>
using RowsSchedule = convolution_int8::Schedule<
    A, L, primitives::convolution_int8::RasterTiles<L>,
    primitives::convolution_int8::WriteRows<A, L, primitives::convolution_int8::RasterTiles<L>>>;

struct PoolValues {
    int height;
    int width;
    int channels;
    int stride;
};

using PoolUses = schedule::Placed<PoolValues, schedule::Reads<Input>, schedule::Writes<Output>>;

struct PoolLayout {
    static const uint8_t * input(const PoolUses & a) { return a.read<Input>(); }
    static int width(const PoolValues & a) { return a.width; }
    static int channels(const PoolValues & a) { return a.channels; }
    static int input_stride(const PoolValues & a) { return a.stride; }
    static uint8_t * out(const PoolUses & a) { return a.write<Output>(); }
};

struct PoolRows {
    static int units(const PoolValues & a) { return a.height / 2; }
};

using PoolSchedule = schedule::WorkerPipeline<PoolUses, max_pool_int8::Pool<PoolUses, PoolLayout>, PoolRows>;

template <int kWeights = 0, int kInitial = 1, int kMultipliers = 2, int kBiases = 3, int kZeroPoints = 4>
inline depthwise_int8::Filter depthwise_filter(const LayerWeights & weights) {
    return {weights.part<int8_t>(kWeights), weights.part<int32_t>(kInitial), weights.part<float>(kMultipliers),
            weights.part<float>(kBiases), weights.part<uint8_t>(kZeroPoints)};
}

struct DepthwiseValues {
    int height;
    int width;
    int offset;
    int stride;
    depthwise_int8::Filter filter;
};

using DepthwiseUses = schedule::Placed<DepthwiseValues, schedule::Reads<Input>, schedule::Writes<Output>>;

template <int kChannels>
struct DepthwiseLayout : depthwise_int8::Shape<kChannels> {
    static const depthwise_int8::Filter & filter(const DepthwiseValues & a) { return a.filter; }
    static const uint8_t * input(const DepthwiseUses & a) { return a.read<Input>() + a.offset; }
    static int height(const DepthwiseValues & a) { return a.height; }
    static int width(const DepthwiseValues & a) { return a.width; }
    static int input_stride(const DepthwiseValues & a) { return a.stride; }
    static uint8_t * out(const DepthwiseUses & a) { return a.write<Output>(); }
};

template <int kChannels>
using DepthwiseConvolution = depthwise_int8::Convolution<DepthwiseUses, DepthwiseLayout<kChannels>>;

template <int kChannels>
struct DepthwiseBands {
    static int units(const DepthwiseUses & a) { return DepthwiseConvolution<kChannels>::bands(a); }
};

template <int kChannels>
using DepthwiseSchedule =
    schedule::WorkerPipeline<DepthwiseUses, DepthwiseConvolution<kChannels>, DepthwiseBands<kChannels>>;

template <int kChannels>
inline void pack_to_region(const depthwise_int8::Filter & filter, uint8_t * packing,
                           depthwise_int8::PackedFilter<kChannels> * region) {
    using Packed = depthwise_int8::PackedFilter<kChannels>;
    constexpr size_t kPackedBytes = (sizeof(Packed) + 127) / 128 * 128;
    auto * packed = reinterpret_cast<Packed *>(packing);
    depthwise_int8::pack<kChannels>(filter, packed);
    const auto * from = reinterpret_cast<const vector::Vector<uint8_t> *>(packed);
    auto * to = reinterpret_cast<vector::Vector<uint8_t> *>(region);
    for (size_t v = 0; v < kPackedBytes / 128; v++) to[v] = from[v];
}

template <template <int> class Block, class Sequence>
struct BlockEntriesOf;
template <template <int> class Block, int... kBlocks>
struct BlockEntriesOf<Block, std::integer_sequence<int, kBlocks...>> {
    using Type = schedule::Sequence<typename Block<kBlocks>::Entries...>;
};

template <template <int> class Block, int kBlocks>
using BlockSequence = typename BlockEntriesOf<Block, std::make_integer_sequence<int, kBlocks>>::Type;

}
