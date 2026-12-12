#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/kernels/convolution_int8.h"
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

struct RowsOutput {
    using Element = float;
};

template <class Tag = void>
struct Values {
    int height;
    int width;
    const uint8_t * weights;
};

template <class V = Values<>>
using CodesUses = schedule::Placed<V, schedule::Reads<Input>, schedule::Writes<Output>>;

template <class V = Values<>>
using UpdatedCodesUses = schedule::Placed<V, schedule::Reads<Input>, schedule::Updates<Output>>;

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

struct DepthwiseValues {
    int height;
    int width;
    int offset;
    int stride;
};

using DepthwiseUses = schedule::Placed<DepthwiseValues, schedule::Reads<Input>, schedule::Writes<Output>>;

template <int kChannels>
struct DepthwiseLayout : depthwise_int8::Shape<kChannels> {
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

template <template <int> class Block, class Sequence>
struct BlockEntriesOf;
template <template <int> class Block, int... kBlocks>
struct BlockEntriesOf<Block, std::integer_sequence<int, kBlocks...>> {
    using Type = schedule::Sequence<typename Block<kBlocks>::Entries...>;
};

template <template <int> class Block, int kBlocks>
using BlockSequence = typename BlockEntriesOf<Block, std::make_integer_sequence<int, kBlocks>>::Type;

}
