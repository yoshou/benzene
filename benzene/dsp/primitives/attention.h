#pragma once

#include <concepts>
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
using tile::attention::ScoreSpan;
using tile::attention::softmax;
using tile::attention::softmax_spans;
using vector::Vector;

struct KeyRange {
    int blocks;
    int keys;
    size_t key_tile;
    size_t value_tile;
};

struct KeySpan {
    const Vector<_Float16> * key_tiles;
    const Vector<_Float16> * value_tiles;
    int stride;
    int blocks;
    int keys;
    bool causal;
};

constexpr int kMaximumSpans = 16;

struct KeySpans {
    int count;
    float scale;
    KeySpan spans[kMaximumSpans];
};

template <class L>
concept Layout = requires {
    typename L::Arguments;
    typename L::Queries;
    typename L::Scores;
    typename L::Probabilities;
    typename L::Outputs;
    { L::kDTiles } -> std::convertible_to<int>;
};

template <class L>
concept RangeLayout = Layout<L> && requires(const typename L::Arguments & a, int unit) {
    { L::keys(a, unit) } -> std::convertible_to<KeyRange>;
    { L::value_stride(a) } -> std::convertible_to<int>;
};

template <class L>
concept StreamedLayout = RangeLayout<L> && requires(const typename L::Arguments & a) {
    typename L::KeyValues;
    { L::value_offset(a) } -> std::convertible_to<size_t>;
};

template <class L>
concept SpanLayout = Layout<L> && requires(const typename L::Arguments & a, int unit, const uint8_t * slot) {
    typename L::KeyValues;
    { L::spans(a, unit, slot) } -> std::convertible_to<KeySpans>;
    { L::statistics(a, unit) } -> std::convertible_to<float *>;
};

template <RangeLayout L>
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

template <RangeLayout L>
struct HeldScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Held<typename L::KeyTiles> key_tiles, schedule::Out<typename L::Scores> scores) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_keys(key_tiles.data + range.key_tile * kVectors, queries.data, L::kDTiles, range.blocks, scores.data);
    }
};

template <StreamedLayout L>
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

template <RangeLayout L>
struct Softmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Scores> scores,
                    schedule::Out<typename L::Probabilities> probabilities) {
        softmax(scores.data, L::keys(a, unit.index).keys, probabilities.data);
    }
};

template <RangeLayout L>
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

template <RangeLayout L>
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

template <StreamedLayout L>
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

template <SpanLayout L>
struct SpanScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Scores> scores) {
        const KeySpans spans = L::spans(a, unit.index, key_values.data);
        tile::clear_fp16_accumulator();
        int first = 0;
        for (int s = 0; s < spans.count; s++) {
            multiply_keys(spans.spans[s].key_tiles, queries.data, L::kDTiles, spans.spans[s].blocks,
                          scores.data + static_cast<size_t>(first) * kVectors);
            first += spans.spans[s].blocks;
        }
    }
};

template <SpanLayout L>
struct SpanSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Scores> scores,
                    schedule::Out<typename L::Probabilities> probabilities) {
        const KeySpans spans = L::spans(a, unit.index, nullptr);
        ScoreSpan scored[kMaximumSpans];
        int blocks = 0;
        for (int s = 0; s < spans.count; s++) {
            scored[s] = {blocks, spans.spans[s].blocks, spans.spans[s].keys, spans.spans[s].causal};
            blocks += spans.spans[s].blocks;
        }
        Vector<float> statistics[2];
        float * kept = L::statistics(a, unit.index);
        softmax_spans(scores.data, scored, spans.count, blocks, spans.scale, probabilities.data,
                      kept != nullptr ? statistics : nullptr);
        if (kept != nullptr) {
            vector::store(kept, statistics[0]);
            vector::store(kept + 32, statistics[1]);
        }
    }
};

template <SpanLayout L>
struct SpanValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Outputs> outputs) {
        const KeySpans spans = L::spans(a, unit.index, key_values.data);
        tile::clear_fp16_accumulator();
        int blocks = 0;
#pragma clang loop vectorize(disable)
        for (int s = 0; s < spans.count; s++) blocks += spans.spans[s].blocks;
        for (int d = 0; d < L::kDTiles; d++) {
            int first = 0;
            for (int s = 0; s < spans.count; s++) {
                const KeySpan & span = spans.spans[s];
                const Vector<_Float16> * values = span.value_tiles + static_cast<size_t>(d) * span.stride * kVectors;
                const int per_load = tile::tiles_per_load(span.blocks);
                for (int done = 0; done < span.blocks; done += per_load) {
                    const int count = span.blocks - done < per_load ? span.blocks - done : per_load;
                    tile::multiply_fp16(values + static_cast<size_t>(done) * kVectors,
                                        probabilities.data + static_cast<size_t>(first + done) * kVectors,
                                        static_cast<uint32_t>(count) * fp16::kBytes - 1);
                }
                first += span.blocks;
            }
            tile::load_output_block(probabilities.data + static_cast<size_t>(blocks) * kVectors);
            tile::store_fp16(outputs.data + static_cast<size_t>(d) * kVectors);
        }
    }
};

}
