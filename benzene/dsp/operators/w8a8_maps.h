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

struct InputAmax {
    using Element = uint16_t;
};

struct RowScales {
    using Element = float;
};

template <class T>
struct Output {
    using Element = T;
};

struct OutputAmax {
    using Element = uint16_t;
};

struct Residual {
    using Element = _Float16;
};

struct Second {
    using Element = _Float16;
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
    const float * output_inverse_smooth;
    typename W::Arguments out = {};
    size_t input_offset = 0;
};

template <convolution_w8a8::Writer W>
using RunValues = convolution_w8a8::RunArguments<Values<W>>;

template <class S>
constexpr bool kReadsAmax = S::kTaps != 1;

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

template <class S, convolution_w8a8::Writer W>
using RunUses =
    typename UsesOf<schedule::Placed<RunValues<W>, schedule::Reads<Input>>,
                    Port<kReadsAmax<S>, schedule::Reads<InputAmax>>, Port<true, schedule::Writes<RowScales>>,
                    Port<true, schedule::Writes<Output<typename W::Output>>>,
                    Port<W::kScaled, schedule::Writes<OutputAmax>>, Port<W::kResidual, schedule::Reads<Residual>>,
                    Port<W::kSecond, schedule::Reads<Second>>>::Type;

template <class S, convolution_w8a8::Writer W>
struct Layer : S {
    using Uses = RunUses<S, W>;
    static const _Float16 * input(const Uses & a) { return a.template read<Input>() + a.input_offset; }
    static const uint16_t * input_amax(const Uses & a) {
        if constexpr (kReadsAmax<S>) {
            return a.template read<InputAmax>();
        } else {
            return nullptr;
        }
    }
    static const float * inverse_smooth(const Uses & a) { return a.inverse_smooth; }
    static int height(const Uses & a) { return a.height; }
    static int width(const Uses & a) { return a.width; }
    static int output_height(const Uses & a) { return a.output_height; }
    static int output_width(const Uses & a) { return a.output_width; }
    static const uint8_t * stream(const Uses & a) { return a.weights; }
    static const float * column_scales(const Uses & a) { return a.scales; }
    static const float * bias(const Uses & a) { return a.bias; }
    static float * row_scales(const Uses & a) { return a.template write<RowScales>(); }
    static const float * output_inverse_smooth(const Uses & a) { return a.output_inverse_smooth; }
    static uint16_t * output_amax(const Uses & a) {
        if constexpr (W::kScaled) {
            return a.template write<OutputAmax>();
        } else {
            return nullptr;
        }
    }
    static typename W::Output * output(const Uses & a) { return a.template write<Output<typename W::Output>>(); }
    static const typename W::Arguments & output_arguments(const Uses & a) { return a.out; }
    static const _Float16 * residual(const Uses & a) {
        if constexpr (W::kResidual) {
            return a.template read<Residual>();
        } else {
            return nullptr;
        }
    }
    static const _Float16 * second(const Uses & a) {
        if constexpr (W::kSecond) {
            return a.template read<Second>();
        } else {
            return nullptr;
        }
    }
};

template <class S, convolution_w8a8::Writer W, int kRun>
struct ConvolutionRun {
    static RunValues<W> of(const Values<W> & a) { return convolution_w8a8::run_arguments<Layer<S, W>>(a, kRun); }
};

template <class S, convolution_w8a8::Writer W, class Runs, class... Tensors>
struct ConvolutionRunSequence;
template <class S, convolution_w8a8::Writer W, int... kRun, class... Tensors>
struct ConvolutionRunSequence<S, W, std::integer_sequence<int, kRun...>, Tensors...> {
    using Type = schedule::Sequence<schedule::Bound<convolution_w8a8::Schedule<RunUses<S, W>, Layer<S, W>, W>,
                                                    ConvolutionRun<S, W, kRun>, Tensors...>...>;
};

template <class S, convolution_w8a8::Writer W, class Of, class... Tensors>
using ConvolutionEntries = schedule::With<
    Of, typename ConvolutionRunSequence<S, W, std::make_integer_sequence<int, convolution_w8a8::kRuns<Layer<S, W>>>,
                                        Tensors...>::Type>;

}
