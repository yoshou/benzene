#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "host/files.h"
#include "host/model_file.h"
#include "benzene/protocol.h"

namespace benzene::host {

struct PairBundle {
    int pairs = 0;
    int sizes_per_image = 0;
    std::vector<int> sizes;
    std::vector<size_t> offsets;
    MallocBuffer<uint8_t> images;

    const int * image_sizes(int pair, int image) const {
        return sizes.data() + static_cast<size_t>(2 * pair + image) * sizes_per_image;
    }
    const uint8_t * image(int pair, int image) const { return images.get() + offsets[2 * pair + image]; }
};

bool read_pair_bundle(const char * directory, int sizes_per_image, PairBundle * bundle);

bool plan_lightglue_references(const ModelTable & table, int slot, uint64_t base, protocol::lightglue::Model model,
                               std::vector<int32_t> * references);

bool write_features(const char * directory, const char * extension, int pair, int image, int keypoints,
                    const float * positions, const float * scores, const void * descriptors, size_t descriptor_bytes);

struct LightGlueSettings {
    protocol::lightglue::Model model;
    std::vector<int32_t> references;
    float threshold;
    float depth_confidence;
    float width_confidence;
};

bool match_pair(const LightGlueSettings & settings, const int keypoints[2], int pair, int32_t * matches,
                float * match_scores, const char * directory);

}
