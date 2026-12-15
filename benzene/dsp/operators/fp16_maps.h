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

template <bool kUsed, class Edge>
struct Port {};

template <class Uses, class... Ports>
struct UsesOf {
    using Type = Uses;
};
template <class V, class... Edges, class Edge, class... Ports>
struct UsesOf<schedule::Placed<V, Edges...>, Port<true, Edge>, Ports...>
    : UsesOf<schedule::Placed<V, Edges..., Edge>, Ports...> {};
template <class V, class... Edges, class Edge, class... Ports>
struct UsesOf<schedule::Placed<V, Edges...>, Port<false, Edge>, Ports...>
    : UsesOf<schedule::Placed<V, Edges...>, Ports...> {};

template <convolution_fp16::Writer W>
using RunUses = typename UsesOf<
    schedule::Placed<RunValues<W>, schedule::Reads<Input>, schedule::Writes<Output<typename W::Output>>>,
    Port<W::kResidual, schedule::Reads<Residual>>, Port<W::kSecond, schedule::Reads<Second>>>::Type;

template <class S, convolution_fp16::Writer W>
struct Layer : S {
    static const _Float16 * input(const RunUses<W> & a) { return a.template read<Input>() + a.input_offset; }
    static int height(const RunUses<W> & a) { return a.height; }
    static int width(const RunUses<W> & a) { return a.width; }
    static int output_height(const RunUses<W> & a) { return a.output_height; }
    static int output_width(const RunUses<W> & a) { return a.output_width; }
    static const uint8_t * stream(const RunUses<W> & a) { return a.weights; }
    static typename W::Output * output(const RunUses<W> & a) { return a.template write<Output<typename W::Output>>(); }
    static const typename W::Arguments & output_arguments(const RunUses<W> & a) { return a.out; }
    static const _Float16 * residual(const RunUses<W> & a)
        requires(W::kResidual)
    {
        return a.template read<Residual>();
    }
    static const _Float16 * second(const RunUses<W> & a)
        requires(W::kSecond)
    {
        return a.template read<Second>();
    }
    [[gnu::always_inline]] static void write(const RunUses<W> & a, const convolution_fp16::Position & position,
                                             int column, vector::Vector<_Float16> row, int columns) {
        W::template write<Layer>(a, position, column, row, columns);
    }
};

template <class S, convolution_fp16::Writer W, int kRun>
struct ConvolutionRun {
    static RunValues<W> of(const Values<W> & a) { return convolution_fp16::run_arguments<Layer<S, W>>(a, kRun); }
};

template <class S, convolution_fp16::Writer W, class Runs, class... Tensors>
struct ConvolutionRunSequence;
template <class S, convolution_fp16::Writer W, int... kRun, class... Tensors>
struct ConvolutionRunSequence<S, W, std::integer_sequence<int, kRun...>, Tensors...> {
    using Type = schedule::Sequence<schedule::Bound<convolution_fp16::Schedule<RunUses<W>, Layer<S, W>>,
                                                    ConvolutionRun<S, W, kRun>, Tensors...>...>;
};

template <class S, convolution_fp16::Writer W, class Of, class... Tensors>
using ConvolutionEntries = schedule::With<
    Of, typename ConvolutionRunSequence<S, W, std::make_integer_sequence<int, convolution_fp16::kRuns<Layer<S, W>>>,
                                        Tensors...>::Type>;

}
