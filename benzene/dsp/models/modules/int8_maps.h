#pragma once

#include "dsp/kernels/convolution_int8.h"
#include "dsp/schedule/graph.h"

namespace benzene::models::int8_maps {

namespace convolution_int8 = kernels::convolution_int8;

template <class A, class L, class R, bool kStrips = (L::kStripRows > 0)>
struct CodesEntryOf {
    using Raster = primitives::convolution_int8::RasterTiles<L>;
    using Type = convolution_int8::Schedule<A, L, Raster, primitives::convolution_int8::WriteCodes<A, L, Raster, R>>;
};
template <class A, class L, class R>
struct CodesEntryOf<A, L, R, true> {
    using Strips = primitives::convolution_int8::StripTiles<L>;
    using Type = schedule::Either<
        Strips, convolution_int8::Schedule<A, L, Strips, primitives::convolution_int8::WriteCodes<A, L, Strips, R>>,
        typename CodesEntryOf<A, L, R, false>::Type>;
};

template <class A, class L, class R = convolution_int8::LinearCodes<L>>
using CodesEntry = typename CodesEntryOf<A, L, R>::Type;

template <class A, class L>
using RowsSchedule = convolution_int8::Schedule<
    A, L, primitives::convolution_int8::RasterTiles<L>,
    primitives::convolution_int8::WriteRows<A, L, primitives::convolution_int8::RasterTiles<L>>>;

}
