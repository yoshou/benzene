#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace benzene::models::vision_transformer {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDimensions = 64;
constexpr int kMlpHidden = 4096;
constexpr int kNarrowWidth = 768;
constexpr int kMaximumFrames = 64;
constexpr int kMlpChunkTokens = 16384;

struct Rope {
    int axes;
    const int16_t * positions;
    const float * tables[3];
};

constexpr int kRopeTablePositions = 128;
constexpr int kRopeTableValues = 64;
alignas(128) extern const std::array<float, kRopeTablePositions * kRopeTableValues> kRopeTable;

struct Geometry {
    int frames;
    int tokens_per_frame;
    int special_tokens;
    int patch_rows;
    int patch_columns;
    int tokens;
    int padded_frame_tokens;
    int frame_layout_rows;
    int global_layout_rows;
};

constexpr Geometry frame_geometry(int frames, int tokens_per_frame, int patch_rows, int patch_columns,
                                  int special_tokens) {
    const int tokens = frames * tokens_per_frame;
    const int padded_frame_tokens = (tokens_per_frame + 31) / 32 * 32;
    return {frames,
            tokens_per_frame,
            special_tokens,
            patch_rows,
            patch_columns,
            tokens,
            padded_frame_tokens,
            frames * padded_frame_tokens,
            (tokens + 31) / 32 * 32};
}

constexpr bool geometry_fits(const Geometry & g) {
    return g.frames >= 1 && g.frames <= kMaximumFrames && g.special_tokens >= 0 &&
           g.tokens_per_frame == g.special_tokens + g.patch_rows * g.patch_columns && g.patch_rows >= 1 &&
           g.patch_columns >= 1 && g.patch_rows <= 126 && g.patch_columns <= 126;
}

constexpr int layout_rows(const Geometry & g) {
    return g.frame_layout_rows > g.global_layout_rows ? g.frame_layout_rows : g.global_layout_rows;
}

}
