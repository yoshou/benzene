#pragma once

#include <cstdint>
#include <vector>

#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

bool plan_camera_head(const ModelTable & table, const char * model, const char * prefix, int maximum_ranges,
                      std::vector<WeightRange> * ranges, int32_t * references);

void print_camera_head(const int32_t * statistics, double call_microseconds);

}
