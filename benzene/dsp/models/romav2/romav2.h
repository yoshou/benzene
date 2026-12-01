#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::romav2 {

// The references, sizes and statistics are protocol::romav2's. The calls run one at a time (a second caller gets
// kBadParameter); they share the session's state: the slots' features, the coarse warp.

struct FeatureArguments {
    const int32_t * references = nullptr;  // kFeatureReferences
    const _Float16 * patches = nullptr;    // [patch_rows * patch_columns][kPatchInputs]
    const float * rope_table = nullptr;    // rope_table_values(patch_rows, patch_columns)
    int patch_rows = 0;
    int patch_columns = 0;
    int slot = 0;                    // the image slot the features go into
    _Float16 * features = nullptr;   // a copy of them [patches][kFeatureWidth], or nullptr
    int32_t * statistics = nullptr;  // feature_stat
};

// DINOv3 on one image into image slot `slot`: the patch embedding of the patches plus the cls and storage tokens,
// blocks 0 .. kDinov3Blocks - 1 (attention over every token, RoPE of the patch tokens by the table), and the final norm
// of the patch tokens after blocks 11 and 17 as the slot's features.
runtime::Status run_features(runtime::Session & session, const FeatureArguments & arguments);

// The arrays' value counts are checked against the slots' patch grid (kBadParameter when they differ).
struct MatchArguments {
    const int32_t * references = nullptr;  // kMatchReferences
    const float * rope_table = nullptr;    // the matcher's: rope_table_values(patch rows, patch columns)
    int rope_values = 0;
    const float * fourier = nullptr;  // the Fourier embedding of the patch grid [patches][kMatchWidth]
    int fourier_values = 0;
    float * coarse = nullptr;  // a copy of the coarse warp [4 rows][4 columns][kCoarseChannels], or nullptr
    int coarse_values = 0;
    _Float16 * matched = nullptr;  // a copy of the matcher's outputs [2][patches][kMatchWidth], or nullptr
    int matched_values = 0;
    int32_t * statistics = nullptr;  // match_stat
};

// The matcher on the features of slots 0 (A) and 1 (B), of one patch grid: the multi-view ViT-B (projector, blocks,
// final norm, output_projector) -> m_A, m_B; the match embedding softmax_B(cos(m_A, m_B) / temperature) times B's
// Fourier embedding; the DPT head on A's block 11 features and its block 17 features + m_A + the match embedding ->
// the coarse warp and overlap logit at 4 times the patch grid, kept for the refiners.
runtime::Status run_match(runtime::Session & session, const MatchArguments & arguments);

struct FineArguments {
    const int32_t * references = nullptr;  // kFineReferences
    const uint8_t * image = nullptr;       // [height][width][kImageChannels] codes
    int height = 0;                        // multiples of 16 (the slots' patch grid times kPatchSize)
    int width = 0;
    int slot = 0;
    uint8_t * maps =
        nullptr;  // a copy of the slot's maps (1, 1/2, 1/4 concatenated, each [h][w][channels]), or nullptr
    int map_bytes = 0;
    int32_t * statistics = nullptr;  // fine_stat
};

// VGG19-BN's convolutions (int8 codes) on the image into the slot's fine maps (the image's size: the slots' grid).
runtime::Status run_fine(runtime::Session & session, const FineArguments & arguments);

struct RefineArguments {
    const int32_t * references = nullptr;  // kRefineReferences
    float * warp = nullptr;                // [height][width][2]
    float * confidence = nullptr;          // [height][width][4]: the overlap logit, the precision p00, p10, p11
    int values = 0;                        // height * width
    int32_t * statistics = nullptr;        // refine_stat
};

// The refiners at 1/4, 1/2 and 1 on the slots' fine maps from the last run_match's coarse warp.
runtime::Status run_refine(runtime::Session & session, const RefineArguments & arguments);

}  // namespace benzene::models::romav2
