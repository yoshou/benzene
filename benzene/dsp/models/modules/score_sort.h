#pragma once

#include <bit>
#include <cstdint>
#include <utility>

namespace benzene::models::score_sort {

inline uint32_t descending_float_key(float score) {
    const uint32_t bits = std::bit_cast<uint32_t>(score);
    const uint32_t mask = (bits & 0x80000000u) != 0 ? 0xFFFFFFFFu : 0x80000000u;
    return ~(bits ^ mask);
}

inline void sort_descending(float * scores, int32_t * positions, float * other_scores, int32_t * other_positions,
                            int count, float ** sorted_scores, int32_t ** sorted_positions) {
    int histograms[4][256] = {};
    for (int c = 0; c < count; c++) {
        const uint32_t key = descending_float_key(scores[c]);
        for (int digit = 0; digit < 4; digit++) histograms[digit][(key >> (8 * digit)) & 255]++;
    }

    for (int digit = 0; digit < 4 && count > 1; digit++) {
        const int shift = 8 * digit;
        int * histogram = histograms[digit];
        if (histogram[(descending_float_key(scores[0]) >> shift) & 255] == count) continue;

        int offset = 0;
        for (int d = 0; d < 256; d++) {
            const int n = histogram[d];
            histogram[d] = offset;
            offset += n;
        }

        for (int c = 0; c < count; c++) {
            const int slot = histogram[(descending_float_key(scores[c]) >> shift) & 255]++;
            other_scores[slot] = scores[c];
            other_positions[slot] = positions[c];
        }
        std::swap(scores, other_scores);
        std::swap(positions, other_positions);
    }

    *sorted_scores = scores;
    *sorted_positions = positions;
}

}
