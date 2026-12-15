#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/kernels/convolution_w8a8.h"
#include "dsp/schedule/graph.h"
#include "dsp/vector/vector.h"

namespace benzene::models::w8a8_maps {

namespace convolution_w8a8 = kernels::convolution_w8a8;

struct Input {
    using Element = _Float16;
};

template <class T>
struct Output {
    using Element = T;
};

template <convolution_w8a8::Writer W>
struct Values {
    int height;
    int width;
    int output_height;
    int output_width;
    const uint8_t * weights;
    const float * scales;
    const float * bias;
    const float * inverse_smooth;
    const uint16_t * input_amax;
    float * row_scales;
    const float * output_inverse_smooth;
    uint16_t * output_amax;
    typename W::Arguments out = {};
    size_t input_offset = 0;
};

template <convolution_w8a8::Writer W>
using RunValues = convolution_w8a8::RunArguments<Values<W>>;

template <convolution_w8a8::Writer W>
using RunUses = schedule::Placed<RunValues<W>, schedule::Reads<Input>, schedule::Writes<Output<typename W::Output>>>;

template <class S, convolution_w8a8::Writer W>
struct Layer : S {
    static const _Float16 * input(const RunUses<W> & a) { return a.template read<Input>() + a.input_offset; }
    static const uint16_t * input_amax(const RunUses<W> & a) { return a.input_amax; }
    static const float * inverse_smooth(const RunUses<W> & a) { return a.inverse_smooth; }
    static int height(const RunUses<W> & a) { return a.height; }
    static int width(const RunUses<W> & a) { return a.width; }
    static int output_height(const RunUses<W> & a) { return a.output_height; }
    static int output_width(const RunUses<W> & a) { return a.output_width; }
    static const uint8_t * stream(const RunUses<W> & a) { return a.weights; }
    static const float * column_scales(const RunUses<W> & a) { return a.scales; }
    static const float * bias(const RunUses<W> & a) { return a.bias; }
    static float * row_scales(const RunUses<W> & a) { return a.row_scales; }
    static const float * output_inverse_smooth(const RunUses<W> & a) { return a.output_inverse_smooth; }
    static uint16_t * output_amax(const RunUses<W> & a) { return a.output_amax; }
    static typename W::Output * output(const RunUses<W> & a) { return a.template write<Output<typename W::Output>>(); }
    static const typename W::Arguments & output_arguments(const RunUses<W> & a) { return a.out; }
};

template <class S, convolution_w8a8::Writer W, int kRun>
struct ConvolutionRun {
    static RunValues<W> of(const Values<W> & a) { return convolution_w8a8::run_arguments<Layer<S, W>>(a, kRun); }
};

template <class S, convolution_w8a8::Writer W, class In, class Out, class Runs>
struct ConvolutionRunSequence;
template <class S, convolution_w8a8::Writer W, class In, class Out, int... kRun>
struct ConvolutionRunSequence<S, W, In, Out, std::integer_sequence<int, kRun...>> {
    using Type = schedule::Sequence<
        schedule::Bound<convolution_w8a8::Schedule<RunUses<W>, Layer<S, W>, W>, ConvolutionRun<S, W, kRun>, In, Out>...>;
};

template <class S, convolution_w8a8::Writer W, class Of, class In, class Out>
using ConvolutionEntries = schedule::With<
    Of, typename ConvolutionRunSequence<
            S, W, In, Out, std::make_integer_sequence<int, convolution_w8a8::kRuns<Layer<S, W>>>>::Type>;

}
