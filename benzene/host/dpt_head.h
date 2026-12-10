#pragma once

#include <cstdint>
#include <vector>

#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

struct DptHeadTensors {
    const char * prefix;
    const char * own;
    int own_parts;
    int32_t * references;
    int * references_length = nullptr;
};

bool plan_dpt_heads(const ModelTable & table, const char * model, const DptHeadTensors * heads, int count,
                    int maximum_ranges, std::vector<WeightRange> * ranges);

std::vector<float> dpt_uv_tables(int patch_rows, int patch_columns, int height, int width);

void print_dpt_head(const char * head, double call_microseconds);

}
