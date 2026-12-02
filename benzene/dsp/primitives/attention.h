#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/accumulator.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::attention {

namespace fp16 = tile::fp16;
using fp16::kVectors;
using tile::attention::multiply_keys;
using tile::attention::multiply_values;
using tile::attention::ScoreRun;
using tile::attention::softmax;
using tile::attention::softmax_runs;
using vector::Vector;

struct KeyRange {
    int blocks;
    int keys;
    size_t key_tile;
    size_t value_tile;
};

template <class L>
struct ResidentScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Resident<typename L::KeyTiles> key_tiles, schedule::Out<typename L::Scores> scores) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_keys(reinterpret_cast<const Vector<_Float16> *>(key_tiles.data) + range.key_tile * kVectors,
                      queries.data, L::kDTiles, range.blocks, scores.data);
    }
};

template <class L>
struct HeldScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Held<typename L::KeyTiles> key_tiles, schedule::Out<typename L::Scores> scores) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_keys(key_tiles.data + range.key_tile * kVectors, queries.data, L::kDTiles, range.blocks, scores.data);
    }
};

template <class L>
struct HeldValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Held<typename L::ValueTiles> value_tiles, schedule::Out<typename L::Outputs> outputs) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_values(value_tiles.data + range.value_tile * kVectors,
                        static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles,
                        range.blocks, outputs.data);
    }
};

template <class L>
struct StreamedScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Scores> scores) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_keys(reinterpret_cast<const Vector<_Float16> *>(key_values.data) + range.key_tile * kVectors,
                      queries.data, L::kDTiles, range.blocks, scores.data);
    }
};

template <class L>
struct StreamedValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Outputs> outputs) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_values(reinterpret_cast<const Vector<_Float16> *>(key_values.data) + L::value_offset(a) +
                            range.value_tile * kVectors,
                        static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles,
                        range.blocks, outputs.data);
    }
};

template <class L>
struct Softmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Scores> scores,
                    schedule::Out<typename L::Probabilities> probabilities) {
        softmax(scores.data, L::keys(a, unit.index).keys, probabilities.data);
    }
};

struct KeyRun {
    const Vector<_Float16> * key_tiles;
    const Vector<_Float16> * value_tiles;
    int stride;
    int blocks;
    int keys;
    bool causal;
};

constexpr int kMaximumRuns = 16;

struct KeyRuns {
    int count;
    float scale;
    KeyRun runs[kMaximumRuns];
};

template <class L>
struct RunScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Scores> scores) {
        const KeyRuns runs = L::runs(a, unit.index, key_values.data);
        tile::clear_fp16_accumulator();
        int first = 0;
        for (int r = 0; r < runs.count; r++) {
            multiply_keys(runs.runs[r].key_tiles, queries.data, L::kDTiles, runs.runs[r].blocks,
                          scores.data + static_cast<size_t>(first) * kVectors);
            first += runs.runs[r].blocks;
        }
    }
};

template <class L>
struct RunSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Scores> scores,
                    schedule::Out<typename L::Probabilities> probabilities) {
        const KeyRuns runs = L::runs(a, unit.index, nullptr);
        ScoreRun scored[kMaximumRuns];
        int blocks = 0;
        for (int r = 0; r < runs.count; r++) {
            scored[r] = {blocks, runs.runs[r].blocks, runs.runs[r].keys, runs.runs[r].causal};
            blocks += runs.runs[r].blocks;
        }
        Vector<float> statistics[2];
        float * kept = L::statistics(a, unit.index);
        softmax_runs(scores.data, scored, runs.count, blocks, runs.scale, probabilities.data,
                     kept != nullptr ? statistics : nullptr);
        if (kept != nullptr) {
            vector::store(kept, statistics[0]);
            vector::store(kept + 32, statistics[1]);
        }
    }
};

template <class L>
struct RunValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Outputs> outputs) {
        const KeyRuns runs = L::runs(a, unit.index, key_values.data);
        tile::clear_fp16_accumulator();
        int blocks = 0;
#pragma clang loop vectorize(disable)
        for (int r = 0; r < runs.count; r++) blocks += runs.runs[r].blocks;
        for (int d = 0; d < L::kDTiles; d++) {
            int first = 0;
            for (int r = 0; r < runs.count; r++) {
                const KeyRun & run = runs.runs[r];
                const Vector<_Float16> * values = run.value_tiles + static_cast<size_t>(d) * run.stride * kVectors;
                const int per_load = tile::tiles_per_load(run.blocks);
                for (int done = 0; done < run.blocks; done += per_load) {
                    const int count = run.blocks - done < per_load ? run.blocks - done : per_load;
                    tile::multiply_fp16(values + static_cast<size_t>(done) * kVectors,
                                        probabilities.data + static_cast<size_t>(first + done) * kVectors,
                                        static_cast<uint32_t>(count) * fp16::kBytes - 1);
                }
                first += run.blocks;
            }
            tile::load_output_block(probabilities.data + static_cast<size_t>(blocks) * kVectors);
            tile::store_fp16(outputs.data + static_cast<size_t>(d) * kVectors);
        }
    }
};

template <class L>
struct ResidentValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Resident<typename L::ValueTiles> value_tiles,
                    schedule::Out<typename L::Outputs> outputs) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_values(reinterpret_cast<const Vector<_Float16> *>(value_tiles.data) + range.value_tile * kVectors,
                        static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles,
                        range.blocks, outputs.data);
    }
};

}
