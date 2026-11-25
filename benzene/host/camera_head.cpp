#include "host/camera_head.h"

#include <cstdio>

namespace benzene::host {
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace camera_part = protocol::camera_head::camera_part;

}  // namespace

bool plan_camera_head(const ModelTable & table, const char * model, const char * prefix, int maximum_ranges,
                      std::vector<WeightRange> * ranges, int32_t * references) {
    constexpr int kTrunkBlocks = protocol::camera_head::kTrunkBlocks;
    const TensorRecord * camera[kTrunkBlocks + 1];
    for (int part = 0; part <= kTrunkBlocks; part++) {
        char name[48];
        if (part < kTrunkBlocks) {
            snprintf(name, sizeof name, "%s.cam.blocks.%d", prefix, part);
        } else {
            snprintf(name, sizeof name, "%s.cam.head", prefix);
        }
        const int parts =
            part < kTrunkBlocks ? static_cast<int>(block_part::kCount) : static_cast<int>(camera_part::kCount);
        camera[part] = find_layer(table, name, parts);
        if (camera[part] == nullptr) return false;
        if (camera[part]->offset < camera[0]->offset) {
            fprintf(stderr, "%s before %s.cam.blocks.0\n", name, prefix);
            return false;
        }
    }

    const TensorRecord & camera_head = *camera[kTrunkBlocks];
    if (!add_range(model, camera[0]->offset, camera_head.offset + camera_head.bytes - camera[0]->offset, maximum_ranges,
                   ranges)) {
        return false;
    }
    const auto slot = static_cast<int32_t>(ranges->size() - 1);
    int32_t * reference = references;
    for (int part = 0; part <= kTrunkBlocks; part++) {
        *reference++ = slot;
        *reference++ = static_cast<int32_t>(camera[part]->offset - camera[0]->offset);
        for (uint32_t i = 0; i < camera[part]->part_count; i++)
            *reference++ = static_cast<int32_t>(camera[part]->parts[i]);
    }
    return true;
}

void print_camera_head(const int32_t * statistics, double call_microseconds) {
    printf("camera head %.0f ms (call %.0f)\n", statistics[protocol::camera_head::stat::kMicroseconds] / 1e3,
           call_microseconds / 1e3);
}

}  // namespace benzene::host
