#pragma once

#include <cstddef>

#include "dsp/schedule/pipeline.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/vector.h"

// Activations of fp16 values on HVX, vector by vector from a buffer into another: GELU by the table in VTCM
// (vector/gelu_table.h), ReLU.
namespace benzene::primitives::activations {

using vector::Vector;

// The GELU table in VTCM for the primitives that apply it: a frame's region (schedule::Frame), filled by
// vector::place_gelu_table.
struct GeluTable : schedule::Region<_Float16, vector::kGeluTableEntries> {};

template <class Input, class Output>
struct Gelu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<Input> input, schedule::Held<GeluTable> table, schedule::Out<Output> output) {
        for (size_t i = 0; i < Input::kCount; i++) {
            vector::gelu_from_table(table.data, input.data[i], output.data + i);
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
