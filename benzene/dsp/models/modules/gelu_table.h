#pragma once

#include "dsp/primitives/activations.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/vector/gelu_table.h"

namespace benzene::models {

template <class Values, vector::GeluForm kForm = vector::GeluForm::kErf,
          class Table = primitives::activations::GeluTable>
struct FillGeluTable {
    static void run(const schedule::Placed<Values, schedule::Writes<Table>> & a) {
        vector::place_gelu_table(a.template write<Table>(), kForm);
    }
};

}
