#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/vector.h"
#include "dsp/kernels/convolution_int8.h"
#include "dsp/kernels/depthwise_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

// Maps of uint8 codes (NHWC, per channel x = s (q - z)) through the int8 convolutions of kernels/convolution_int8.h and
// kernels/depthwise_int8.h, their 2 x 2 max pools and concatenations, and the bilinear taps of the fp32 steps between
// them: the convolutional networks of the models (LoMa's DaD and DeDoDe, RoMa v2's fine features and refiners).
namespace benzene::models::int8_maps {

using hvx::Vector;

// After every map: convolutions write whole output groups past a map's end, and vector reads run past it.
constexpr size_t kSlack = 64 * 1024;

// Room for `bytes` and kSlack more.
template <class T>
bool allocate_with_slack(runtime::HeapArray<T> & buffer, size_t bytes) {
    return runtime::allocate(buffer, (bytes + kSlack + sizeof(T) - 1) / sizeof(T));
}

// One output index of device_model.bilinear_taps: the input indices i0, i1 and their weights l0, l1.
struct BilinearTap {
    int i0;
    int i1;
    float l0;
    float l1;
};

// The taps of `outputs` indices from `inputs` (align_corners False, one fp32 operation per statement as the models'
// device_model.bilinear_taps).
void bilinear_taps(int inputs, int outputs, BilinearTap * taps);

// ---- the int8 convolutions (kernels/convolution_int8.h): 3 x 3 padded with the input's zero point, or 1 x 1, into
// uint8 maps (`output_channels` apart, the stream's m and b) or fp32 rows (`row_columns` of each row, `row_stride`
// apart; the stream's S and B)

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

template <int kChannels, int kTaps, int kColumns, int kRowBlocks>
struct Layer : convolution_int8::Shape<kChannels, kTaps, 1, kColumns, false, kRowBlocks> {
    using Arguments = ConvolutionArguments;
    static const uint8_t * input(const Arguments & a) { return a.input; }
    static int height(const Arguments & a) { return a.height; }
    static int width(const Arguments & a) { return a.width; }
    static Vector<uint8_t> padding(const Arguments & a, int) {
        return Vector<uint8_t>::splat(static_cast<uint8_t>(a.zero_point));
    }
    static const uint8_t * stream(const Arguments & a) { return a.weights; }
    static uint8_t * maps(const Arguments & a, int cb) { return a.output + 32 * cb; }
    static int map_stride(const Arguments & a) { return a.output_channels; }
    static float * rows(const Arguments & a) { return a.rows; }
    static int row_stride(const Arguments & a) { return a.row_stride; }
    static int row_columns(const Arguments & a) { return a.row_columns; }
};

// The row blocks of a unit: its activation tiles within a quarter of VTCM's working room.
template <int kChannels, int kTaps>
constexpr int kBlocksOf = kChannels * kTaps / 32 >= 144  ? 1
                          : kChannels * kTaps / 32 >= 64 ? 2
                                                         : 4;

template <int kChannels, int kTaps, int kColumns>
using LayerOf = Layer<kChannels, kTaps, kColumns, kBlocksOf<kChannels, kTaps>>;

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

// A 5 x 5 depthwise layer (kernels/depthwise_int8.h) of kChannels channels from `input` (pixels input_stride bytes
// apart) into `output` (kChannels apart).
template <int kChannels>
runtime::Status depthwise(runtime::Session & session, const kernels::depthwise_int8::Layer & layer,
                          const uint8_t * input, int input_stride, int height, int width, uint8_t * output) {
    const runtime::HeapObject<kernels::depthwise_int8::Prepared<kChannels>> prepared =
        runtime::allocate_object<kernels::depthwise_int8::Prepared<kChannels>>(128);
    if (!prepared) return std::unexpected(runtime::Error::kNoMemory);
    return kernels::depthwise_int8::run<kChannels>(session, layer, input, height, width, input_stride, output,
                                                   prepared.get());
}

// 2 x 2 max pool of a map (channels a multiple of 64, pixels input_stride bytes apart) into a compact one.
runtime::Status max_pool(runtime::Session & session, const uint8_t * input, int height, int width, int channels,
                         int input_stride, uint8_t * output);

// [first | second | zeros] per pixel into `output` (output_channels per pixel).
runtime::Status concatenate(runtime::Session & session, const uint8_t * first, int first_channels,
                            const uint8_t * second, int second_channels, int pixels, uint8_t * output,
                            int output_channels);

}  // namespace benzene::models::int8_maps
