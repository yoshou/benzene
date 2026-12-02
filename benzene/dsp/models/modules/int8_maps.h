#pragma once

#include <cstdint>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/vector/vector.h"

// Maps of uint8 codes (NHWC, per channel x = s (q - z)) through the int8 convolutions (kernels/convolution_int8.h) as
// one standard layer: LoMa's DaD and DeDoDe, RoMa v2's VGG19-BN and refiners.
namespace benzene::models::int8_maps {

namespace convolution_int8 = kernels::convolution_int8;

// A convolution call (kernels/convolution_int8.h): the input map (3 x 3 padded with its zero point, or 1 x 1), the
// weight stream, the codes' map (`output_channels` apart; the stream's m and b) or the fp32 rows (`row_columns` of
// each row, `row_stride` apart; the stream's S and B).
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

// L's codes into `output` (output_channels per pixel).
template <class L>
runtime::Status codes(runtime::Session & session, const uint8_t * weights, const uint8_t * input, int height, int width,
                      int zero_point, uint8_t * output, int output_channels) {
    const ConvolutionArguments a{input, height, width, weights, zero_point, output, output_channels, nullptr, 0, 0};
    return convolution_int8::run_codes<L, convolution_int8::LinearCodes<L>>(session, a);
}

// L's fp32 rows into `rows`.
template <class L>
runtime::Status float_rows(runtime::Session & session, const uint8_t * weights, const uint8_t * input, int height,
                           int width, float * rows, int row_stride, int row_columns) {
    const ConvolutionArguments a{input, height, width, weights, 0, nullptr, 0, rows, row_stride, row_columns};
    return convolution_int8::run_rows<L>(session, a);
}

}  // namespace benzene::models::int8_maps
