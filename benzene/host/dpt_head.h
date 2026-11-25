#pragma once

#include <cstdint>
#include <vector>

#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

// The DPT head of VGGT's architecture (protocol::dpt_head; VGGT's depth and point heads, AnySplat's depth and Gaussian
// heads, HorizonStream's depth head) as the host plans and calls it.

// A head: its dpt_head::convolution::kCount convolutions "<prefix>.<i>", then its own blob "<prefix>.<own>" of
// own_parts parts. Its references: per convolution {slot, offset, convolution_part parts}, then {slot, offset, own
// parts}.
struct DptHeadTensors {
    const char * prefix;
    const char * own;
    int own_parts;
    int32_t * references;
};

// The heads in one new range of `ranges` (slot: its index); false and a message when a tensor is missing.
bool plan_dpt_heads(const ModelTable & table, const char * model, const DptHeadTensors * heads, int count,
                    int maximum_ranges, std::vector<WeightRange> * ranges);

// The heads' UV position tables (dsp/models/vggt/vggt.h DptHeadArguments::position_tables).
std::vector<float> dpt_uv_tables(int patch_rows, int patch_columns, int height, int width);

// "<head> head <ms> ms (call <ms>) | <stages>" of a call's protocol::dpt_head::stat statistics.
void print_dpt_head(const char * head, const int32_t * statistics, double call_microseconds);

}  // namespace benzene::host
