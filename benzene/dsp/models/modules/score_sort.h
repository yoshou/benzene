#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"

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

struct SortedBand {
    const float * scores;
    const int32_t * positions;
};

struct Scores {
    using Element = float;
};

struct Positions {
    using Element = int32_t;
};

struct Counts {
    using Element = int;
};

struct OtherScores {
    using Element = float;
};

struct OtherPositions {
    using Element = int32_t;
};

struct Sorted {
    using Element = SortedBand;
};

struct SortValues {
    int capacity;
};

using SortUses =
    schedule::Placed<SortValues, schedule::Updates<Scores>, schedule::Updates<Positions>, schedule::Reads<Counts>,
                     schedule::Writes<OtherScores>, schedule::Writes<OtherPositions>, schedule::Writes<Sorted>>;

inline void sort_band(const SortUses & a, int band) {
    const size_t offset = static_cast<size_t>(band) * a.capacity;
    float * sorted_scores;
    int32_t * sorted_positions;
    sort_descending(a.write<Scores>() + offset, a.write<Positions>() + offset, a.write<OtherScores>() + offset,
                    a.write<OtherPositions>() + offset, a.read<Counts>()[band], &sorted_scores, &sorted_positions);
    a.write<Sorted>()[band] = {sorted_scores, sorted_positions};
}

template <int kBands>
struct SortBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const SortUses & a, schedule::Unit unit) { sort_band(a, unit.index); }
};

template <int kBands>
using SortSchedule = schedule::WorkerPipeline<SortUses, SortBands<kBands>, schedule::FixedUnits<kBands>>;

template <int kBands, class Emit>
inline int merge_bands(const SortedBand * sorted, const int * counts, int max_keypoints, Emit && emit) {
    const float * band_scores[kBands];
    const int32_t * band_positions[kBands];
    int band_left[kBands];
    float heads[kBands];
    for (int band = 0; band < kBands; band++) {
        band_scores[band] = sorted[band].scores;
        band_positions[band] = sorted[band].positions;
        band_left[band] = counts[band];
        heads[band] = band_left[band] > 0 ? band_scores[band][0] : 0.0f;
    }
    int count = 0;
    while (count < max_keypoints) {
        int best = -1;
        for (int band = 0; band < kBands; band++) {
            if (band_left[band] > 0 && (best < 0 || heads[band] > heads[best])) best = band;
        }
        if (best < 0) break;

        const float best_score = heads[best];
        const int32_t position = *band_positions[best]++;
        band_scores[best]++;
        if (--band_left[best] > 0) heads[best] = *band_scores[best];
        emit(count++, best_score, position);
    }
    return count;
}

}
