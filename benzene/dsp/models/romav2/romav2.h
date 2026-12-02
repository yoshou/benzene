#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::romav2 {

struct FeatureArguments {
    const int32_t * references = nullptr;
    const _Float16 * patches = nullptr;
    const float * rope_table = nullptr;
    int patch_rows = 0;
    int patch_columns = 0;
    int slot = 0;
    _Float16 * features = nullptr;
    int32_t * statistics = nullptr;
};

runtime::Status run_features(runtime::Session & session, const FeatureArguments & arguments);

struct MatchArguments {
    const int32_t * references = nullptr;
    const float * rope_table = nullptr;
    int rope_values = 0;
    const float * fourier = nullptr;
    int fourier_values = 0;
    float * coarse = nullptr;
    int coarse_values = 0;
    _Float16 * matched = nullptr;
    int matched_values = 0;
    int32_t * statistics = nullptr;
};

runtime::Status run_match(runtime::Session & session, const MatchArguments & arguments);

struct FineArguments {
    const int32_t * references = nullptr;
    const uint8_t * image = nullptr;
    int height = 0;
    int width = 0;
    int slot = 0;
    uint8_t * maps = nullptr;
    int map_bytes = 0;
    int32_t * statistics = nullptr;
};

runtime::Status run_fine(runtime::Session & session, const FineArguments & arguments);

struct RefineArguments {
    const int32_t * references = nullptr;
    float * warp = nullptr;
    float * confidence = nullptr;
    int values = 0;
    int32_t * statistics = nullptr;
};

runtime::Status run_refine(runtime::Session & session, const RefineArguments & arguments);

}
