#pragma once

#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/schedule/graph.h"
#include "dsp/vector/vector.h"

namespace benzene::models::fp16_maps {

namespace convolution_fp16 = kernels::convolution_fp16;

template <convolution_fp16::Writer W>
struct ConvolutionArguments {
    const _Float16 * input;
    int height;
    int width;
    int output_height;
    int output_width;
    const uint8_t * weights;
    typename W::Arguments out;
};

template <class S, convolution_fp16::Writer W>
struct Layer : S {
    static const _Float16 * input(const ConvolutionArguments<W> & a) { return a.input; }
    static int height(const ConvolutionArguments<W> & a) { return a.height; }
    static int width(const ConvolutionArguments<W> & a) { return a.width; }
    static int output_height(const ConvolutionArguments<W> & a) { return a.output_height; }
    static int output_width(const ConvolutionArguments<W> & a) { return a.output_width; }
    static const uint8_t * stream(const ConvolutionArguments<W> & a) { return a.weights; }
    [[gnu::always_inline]] static void write(const ConvolutionArguments<W> & a,
                                             const convolution_fp16::Position & position, int column,
                                             vector::Vector<_Float16> row, int columns) {
        W::write(a.out, position, column, row, columns);
    }
};

template <class S, convolution_fp16::Writer W>
struct ConvolutionRuns {
    static constexpr int count(const ConvolutionArguments<W> &) { return convolution_fp16::kRuns<Layer<S, W>>; }
};

template <class S, convolution_fp16::Writer W>
struct ConvolutionRun {
    static convolution_fp16::RunArguments<ConvolutionArguments<W>> of(const ConvolutionArguments<W> & a, int run) {
        return convolution_fp16::run_arguments<Layer<S, W>>(a, run);
    }
};

template <class S, convolution_fp16::Writer W, class Of>
using ConvolutionEntries = schedule::With<
    Of, schedule::Repeat<
            ConvolutionRuns<S, W>,
            schedule::Bound<convolution_fp16::Schedule<ConvolutionArguments<W>, Layer<S, W>>, ConvolutionRun<S, W>>>>;

}
