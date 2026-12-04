#pragma once

#include <cstdint>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/kernels/depthwise_int8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/vector/vector.h"

namespace benzene::models::int8_maps {

namespace convolution_int8 = kernels::convolution_int8;
namespace depthwise_int8 = kernels::depthwise_int8;

struct ConvolutionArguments {
    const uint8_t * input;
    int height;
    int width;
    const uint8_t * weights;
    int zero_point;
    uint8_t * output;
    int output_channels;
    float * rows;
    int row_stride;
    int row_columns;
};

template <int kChannels, int kTaps, int kColumns, int kRowBlocks = convolution_int8::kRowBlocks<kChannels, kTaps>>
struct Layer : convolution_int8::Shape<kChannels, kTaps, 1, kColumns, false, kRowBlocks> {
    static const uint8_t * input(const ConvolutionArguments & a) { return a.input; }
    static int height(const ConvolutionArguments & a) { return a.height; }
    static int width(const ConvolutionArguments & a) { return a.width; }
    static vector::Vector<uint8_t> padding(const ConvolutionArguments & a, int) {
        return vector::Vector<uint8_t>::splat(static_cast<uint8_t>(a.zero_point));
    }
    static const uint8_t * stream(const ConvolutionArguments & a) { return a.weights; }
    static uint8_t * maps(const ConvolutionArguments & a, int cb) { return a.output + 32 * cb; }
    static int map_stride(const ConvolutionArguments & a) { return a.output_channels; }
    static float * out(const ConvolutionArguments & a) { return a.rows; }
    static int out_stride(const ConvolutionArguments & a) { return a.row_stride; }
    static int out_columns(const ConvolutionArguments & a) { return a.row_columns; }
};

template <class L>
runtime::Status codes(runtime::Session & session, const uint8_t * weights, const uint8_t * input, int height, int width,
                      int zero_point, uint8_t * output, int output_channels) {
    const ConvolutionArguments a{input, height, width, weights, zero_point, output, output_channels, nullptr, 0, 0};
    return convolution_int8::run_codes<L, convolution_int8::LinearCodes<L>>(session, a);
}

template <class L>
runtime::Status float_rows(runtime::Session & session, const uint8_t * weights, const uint8_t * input, int height,
                           int width, float * rows, int row_stride, int row_columns) {
    const ConvolutionArguments a{input, height, width, weights, 0, nullptr, 0, rows, row_stride, row_columns};
    return convolution_int8::run_rows<L>(session, a);
}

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

struct DepthwiseArguments {
    depthwise_int8::Filter filter;
    const uint8_t * input;
    int height;
    int width;
    int input_stride;
    uint8_t * output;
};

template <int kChannels>
struct Depthwise : depthwise_int8::Shape<kChannels> {
    static const depthwise_int8::Filter & filter(const DepthwiseArguments & a) { return a.filter; }
    static const uint8_t * input(const DepthwiseArguments & a) { return a.input; }
    static int height(const DepthwiseArguments & a) { return a.height; }
    static int width(const DepthwiseArguments & a) { return a.width; }
    static int input_stride(const DepthwiseArguments & a) { return a.input_stride; }
    static uint8_t * out(const DepthwiseArguments & a) { return a.output; }
};

template <int kChannels>
runtime::Status depthwise(runtime::Session & session, const depthwise_int8::Filter & filter, const uint8_t * input,
                          int height, int width, int input_stride, uint8_t * output) {
    const DepthwiseArguments a{filter, input, height, width, input_stride, output};
    return depthwise_int8::run<Depthwise<kChannels>>(session, a);
}

}
