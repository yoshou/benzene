#pragma once

#include "dsp/primitives/attention/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/attention.h"

namespace benzene::primitives::attention {

using tile::attention::multiply_keys;

template <class A, TileLayout<A> L>
struct ResidentScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Resident<typename L::KeyTiles> key_tiles, schedule::Out<typename L::Scores> scores) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_keys(reinterpret_cast<const Vector<_Float16> *>(key_tiles.data) + range.key_tile * kVectors,
                      queries.data, L::kDTiles, range.blocks, scores.data);
    }
};

template <class A, TileLayout<A> L>
struct HeldScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::HeldIn<typename L::KeyTiles> key_tiles, schedule::Out<typename L::Scores> scores) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_keys(key_tiles.data + range.key_tile * kVectors, queries.data, L::kDTiles, range.blocks, scores.data);
    }
};

template <class A, StreamedLayout<A> L>
struct StreamedScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Scores> scores) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_keys(reinterpret_cast<const Vector<_Float16> *>(key_values.data) + range.key_tile * kVectors,
                      queries.data, L::kDTiles, range.blocks, scores.data);
    }
};

template <class A, SpanLayout<A> L>
struct SpanScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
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

}
