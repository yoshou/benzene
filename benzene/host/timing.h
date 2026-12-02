#pragma once

#include <cstdint>

namespace benzene::host {

double now_microseconds();

void print_block_stages(const int32_t * statistics);

}
