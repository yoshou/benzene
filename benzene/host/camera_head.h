#pragma once

#include <cstdint>
#include <vector>

#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

// The camera head of VGGT's architecture (protocol::camera_head; VGGT, AnySplat, HorizonStream): its trunk blocks
// "<prefix>.cam.blocks.<i>" and head "<prefix>.cam.head" in one new range of `ranges` (slot: its index), their
// references protocol::camera_head::kReferences; false and a message on failure.
bool plan_camera_head(const ModelTable & table, const char * model, const char * prefix, int maximum_ranges,
                      std::vector<WeightRange> * ranges, int32_t * references);

// "camera head <ms> ms (call <ms>)" of a call's protocol::camera_head::stat statistics.
void print_camera_head(const int32_t * statistics, double call_microseconds);

}  // namespace benzene::host
