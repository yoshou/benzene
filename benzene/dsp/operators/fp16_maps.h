#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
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

struct Residual {
    using Element = _Float16;
};

struct Second {
    using Element = _Float16;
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

template <class T, bool kKeeps>
using OutputEdge = std::conditional_t<kKeeps, schedule::Updates<T>, schedule::Writes<T>>;

template <convolution_fp16::Writer W, bool kKeeps>
using RunUses = schedule::PlacedIf<RunValues<W>, schedule::Reads<Input>, OutputEdge<Output<typename W::Output>, kKeeps>,
                                   schedule::If<W::kResidual, schedule::Reads<Residual>>,
                                   schedule::If<W::kSecond, schedule::Reads<Second>>>;

template <class S, convolution_fp16::Writer W, bool kKeeps>
struct Layer : S {
    using Uses = RunUses<W, kKeeps>;
    static const _Float16 * input(const Uses & a) { return a.template read<Input>() + a.input_offset; }
    static int height(const Uses & a) { return a.height; }
    static int width(const Uses & a) { return a.width; }
    static int output_height(const Uses & a) { return a.output_height; }
    static int output_width(const Uses & a) { return a.output_width; }
    static const uint8_t * stream(const Uses & a) { return a.weights; }
    static typename W::Output * output(const Uses & a) { return a.template write<Output<typename W::Output>>(); }
    static const typename W::Arguments & output_arguments(const Uses & a) { return a.out; }
    static const _Float16 * residual(const Uses & a)
        requires(W::kResidual)
    {
        return a.template read<Residual>();
    }
    static const _Float16 * second(const Uses & a)
        requires(W::kSecond)
    {
        return a.template read<Second>();
    }
    [[gnu::always_inline]] static void write(const Uses & a, const convolution_fp16::Position & position, int column,
                                             vector::Vector<_Float16> row, int columns) {
        W::template write<Layer>(a, position, column, row, columns);
    }
};

template <class S, convolution_fp16::Writer W, int kRun>
struct ConvolutionRun {
    static RunValues<W> of(const Values<W> & a) { return convolution_fp16::run_arguments<S>(a, kRun); }
};

template <class S, convolution_fp16::Writer W, class Runs, class... Tensors>
struct ConvolutionRunSequence;
template <class S, convolution_fp16::Writer W, int... kRun, class... Tensors>
struct ConvolutionRunSequence<S, W, std::integer_sequence<int, kRun...>, Tensors...> {
    using Type =
        schedule::Sequence<schedule::Bound<convolution_fp16::Schedule<RunUses<W, (kRun > 0)>, Layer<S, W, (kRun > 0)>>,
                                           ConvolutionRun<S, W, kRun>, Tensors...>...>;
};

template <class S, convolution_fp16::Writer W, class Of, class... Tensors>
using ConvolutionEntries =
    schedule::With<Of, typename ConvolutionRunSequence<
                           S, W, std::make_integer_sequence<int, convolution_fp16::kRuns<S>>, Tensors...>::Type>;

}
