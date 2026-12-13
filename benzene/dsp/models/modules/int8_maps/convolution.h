#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::models::int8_maps {

namespace convolution_int8 = kernels::convolution_int8;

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

}
