#pragma once

#include <cstdint>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/vector/vector.h"

namespace benzene::models::int8_maps {

namespace convolution_int8 = kernels::convolution_int8;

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
    using Arguments = ConvolutionArguments;
    static const uint8_t * input(const Arguments & a) { return a.input; }
    static int height(const Arguments & a) { return a.height; }
    static int width(const Arguments & a) { return a.width; }
    static vector::Vector<uint8_t> padding(const Arguments & a, int) {
        return vector::Vector<uint8_t>::splat(static_cast<uint8_t>(a.zero_point));
    }
    static const uint8_t * stream(const Arguments & a) { return a.weights; }
    static uint8_t * maps(const Arguments & a, int cb) { return a.output + 32 * cb; }
    static int map_stride(const Arguments & a) { return a.output_channels; }
    static float * out(const Arguments & a) { return a.rows; }
    static int out_stride(const Arguments & a) { return a.row_stride; }
    static int out_columns(const Arguments & a) { return a.row_columns; }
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

}
