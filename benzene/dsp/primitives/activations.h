#pragma once

#include <cstddef>

#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::activations {

using vector::Vector;

template <class Input, class Output>
struct Relu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<Input> input, schedule::Out<Output> output) {
        for (size_t i = 0; i < Input::kCount; i++) output.data[i] = max(input.data[i], Vector<_Float16>::zero());
    }
};

struct GeluTable : schedule::Region<_Float16, vector::kGeluTableEntries> {};

template <class Input, class Output>
struct Gelu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<Input> input, schedule::HeldIn<GeluTable> table, schedule::Out<Output> output) {
        for (size_t i = 0; i < Input::kCount; i++) {
            vector::gelu_from_table(table.data, input.data[i], output.data + i);
        }
    }
};

}
