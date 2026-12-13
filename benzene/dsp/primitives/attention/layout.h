#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/tile/fp16.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::attention {

namespace fp16 = tile::fp16;
using fp16::kVectors;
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
concept Shaped = requires {
    typename L::Queries;
    typename L::Scores;
    typename L::Probabilities;
    typename L::Outputs;
    { L::kDTiles } -> std::convertible_to<int>;
};

template <class L, class A>
concept RangeLayout = Shaped<L> && requires(const A & a, int unit) {
    { L::keys(a, unit) } -> std::convertible_to<KeyRange>;
    { L::value_stride(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept TileLayout = RangeLayout<L, A> && requires {
    typename L::KeyTiles;
    typename L::ValueTiles;
};

template <class L, class A>
concept StreamedLayout = RangeLayout<L, A> && requires(const A & a) {
    typename L::KeyValues;
    { L::value_offset(a) } -> std::convertible_to<size_t>;
};

template <class L, class A>
concept SpanLayout = Shaped<L> && requires(const A & a, int unit, const uint8_t * slot) {
    typename L::KeyValues;
    { L::spans(a, unit, slot) } -> std::convertible_to<KeySpans>;
    { L::statistics(a, unit) } -> std::convertible_to<float *>;
};

}
