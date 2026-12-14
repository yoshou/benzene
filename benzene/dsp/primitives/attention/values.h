#pragma once

#include "dsp/primitives/attention/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/attention.h"

namespace benzene::primitives::attention {

using tile::attention::multiply_values;

template <class A, TileLayout<A> L>
struct ResidentValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Probabilities> probabilities,
                    schedule::Resident<typename L::ValueTiles> value_tiles,
                    schedule::Out<typename L::Outputs> outputs) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_values(reinterpret_cast<const Vector<_Float16> *>(value_tiles.data) + range.value_tile * kVectors,
                        static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles,
                        range.blocks, outputs.data);
    }
};

template <class A, TileLayout<A> L>
struct HeldValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Probabilities> probabilities,
                    schedule::HeldIn<typename L::ValueTiles> value_tiles, schedule::Out<typename L::Outputs> outputs) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_values(value_tiles.data + range.value_tile * kVectors,
                        static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles,
                        range.blocks, outputs.data);
    }
};

template <class A, StreamedLayout<A> L>
struct StreamedValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Probabilities> probabilities,
                    schedule::Streamed<typename L::KeyValues> key_values, schedule::Out<typename L::Outputs> outputs) {
        const KeyRange range = L::keys(a, unit.index);
        tile::clear_fp16_accumulator();
        multiply_values(reinterpret_cast<const Vector<_Float16> *>(key_values.data) + L::value_offset(a) +
                            range.value_tile * kVectors,
                        static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles,
                        range.blocks, outputs.data);
    }
};

template <class A, SpanLayout<A> L>
struct SpanValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Probabilities> probabilities,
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
