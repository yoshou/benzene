#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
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

template <class T, bool kKeeps>
using OutputEdge = std::conditional_t<kKeeps, schedule::Updates<T>, schedule::Writes<T>>;

template <class S, convolution_w8a8::Writer W, bool kKeeps>
using RunUses =
    schedule::PlacedIf<RunValues<W>, schedule::Reads<Input>, schedule::If<kReadsAmax<S>, schedule::Reads<InputAmax>>,
                       schedule::Writes<RowScales>, OutputEdge<Output<typename W::Output>, kKeeps>,
                       schedule::If<W::kScaled, OutputEdge<OutputAmax, kKeeps>>,
                       schedule::If<W::kResidual, schedule::Reads<Residual>>,
                       schedule::If<W::kSecond, schedule::Reads<Second>>>;

template <class S, convolution_w8a8::Writer W, bool kKeeps>
struct Layer : S {
    using Uses = RunUses<S, W, kKeeps>;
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
    static RunValues<W> of(const Values<W> & a) { return convolution_w8a8::run_arguments<S>(a, kRun); }
};

template <class S, convolution_w8a8::Writer W, class Runs, class... Tensors>
struct ConvolutionRunSequence;
template <class S, convolution_w8a8::Writer W, int... kRun, class... Tensors>
struct ConvolutionRunSequence<S, W, std::integer_sequence<int, kRun...>, Tensors...> {
    using Type = schedule::Sequence<
        schedule::Bound<convolution_w8a8::Schedule<RunUses<S, W, (kRun > 0)>, Layer<S, W, (kRun > 0)>, W>,
                        ConvolutionRun<S, W, kRun>, Tensors...>...>;
};

template <class S, convolution_w8a8::Writer W, class Of, class... Tensors>
using ConvolutionEntries =
    schedule::With<Of, typename ConvolutionRunSequence<
                           S, W, std::make_integer_sequence<int, convolution_w8a8::kRuns<S>>, Tensors...>::Type>;

}
