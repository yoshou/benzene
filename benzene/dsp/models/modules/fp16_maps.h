#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/schedule/graph.h"
#include "dsp/vector/vector.h"

namespace benzene::models::fp16_maps {

namespace convolution_fp16 = kernels::convolution_fp16;

struct Input {
    using Element = _Float16;
};

template <class T>
struct Output {
    using Element = T;
};

template <convolution_fp16::Writer W>
struct Values {
    int height;
    int width;
    int output_height;
    int output_width;
    const uint8_t * weights;
    typename W::Arguments out = {};
    size_t input_offset = 0;
};

template <convolution_fp16::Writer W>
using RunValues = convolution_fp16::RunArguments<Values<W>>;

template <convolution_fp16::Writer W>
using RunUses = schedule::Placed<RunValues<W>, schedule::Reads<Input>, schedule::Writes<Output<typename W::Output>>>;

template <class S, convolution_fp16::Writer W>
struct Layer : S {
    static const _Float16 * input(const RunUses<W> & a) { return a.template read<Input>() + a.input_offset; }
    static int height(const RunUses<W> & a) { return a.height; }
    static int width(const RunUses<W> & a) { return a.width; }
    static int output_height(const RunUses<W> & a) { return a.output_height; }
    static int output_width(const RunUses<W> & a) { return a.output_width; }
    static const uint8_t * stream(const RunUses<W> & a) { return a.weights; }
    [[gnu::always_inline]] static void write(const RunUses<W> & a, const convolution_fp16::Position & position,
                                             int column, vector::Vector<_Float16> row, int columns) {
        W::write(a.template write<Output<typename W::Output>>(), a.out, position, column, row, columns);
    }
};

template <class S, convolution_fp16::Writer W, int kRun>
struct ConvolutionRun {
    static RunValues<W> of(const Values<W> & a) { return convolution_fp16::run_arguments<Layer<S, W>>(a, kRun); }
};

template <class S, convolution_fp16::Writer W, class In, class Out, class Runs>
struct ConvolutionRunSequence;
template <class S, convolution_fp16::Writer W, class In, class Out, int... kRun>
struct ConvolutionRunSequence<S, W, In, Out, std::integer_sequence<int, kRun...>> {
    using Type = schedule::Sequence<
        schedule::Bound<convolution_fp16::Schedule<RunUses<W>, Layer<S, W>>, ConvolutionRun<S, W, kRun>, In, Out>...>;
};

template <class S, convolution_fp16::Writer W, class Of, class In, class Out>
using ConvolutionEntries = schedule::With<
    Of, typename ConvolutionRunSequence<
            S, W, In, Out, std::make_integer_sequence<int, convolution_fp16::kRuns<Layer<S, W>>>>::Type>;

}
