#pragma once

#include <cstddef>

#include "dsp/hvx/vector.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/gelu_table.h"

// Activations of fp16 values on HVX, vector by vector from a buffer into another: GELU by the table in VTCM
// (vector_math/gelu_table.h), ReLU.
namespace benzene::primitives::activations {

using hvx::Vector;

// The GELU table in VTCM for the primitives that apply it: a frame's region (schedule::Frame), filled by
// vector_math::place_gelu_table.
struct GeluTable : schedule::Region<_Float16, vector_math::kGeluTableEntries> {};

template <class Input, class Output>
struct Gelu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<Input> input, schedule::Out<Output> output, schedule::Held<GeluTable> table) {
        for (size_t i = 0; i < Input::kCount; i++) {
            vector_math::gelu_from_table(table.data, input.data[i], output.data + i);
        }
    }
};

template <class Input, class Output>
struct Relu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<Input> input, schedule::Out<Output> output) {
        for (size_t i = 0; i < Input::kCount; i++) output.data[i] = max(input.data[i], Vector<_Float16>::zero());
    }
};

}  // namespace benzene::primitives::activations
