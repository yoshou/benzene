#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/tile/int8.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::gemm_w8a8 {

using tile::int8::column_block_bytes;
using tile::int8::deep_transfer;
using tile::int8::kBytes;
using tile::int8::kSumVectors;
using tile::int8::kVectors;
using tile::int8::multiply;
using tile::int8::multiply_deep;
using tile::int8::quad_values;
using vector::Vector;

template <class L>
concept Shaped = requires {
    { L::kK } -> std::convertible_to<int>;
    { L::kN } -> std::convertible_to<int>;
};

template <class L, class A>
concept Layout = Shaped<L> && requires(const A & a) {
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
};

template <class L>
concept GroupShaped = Shaped<L> && requires {
    { L::kGroup } -> std::convertible_to<int>;
    { L::kRowBlocks } -> std::convertible_to<int>;
};

template <class L, class A>
concept GroupLayout = GroupShaped<L> && Layout<L, A> && requires(const A & a, int row, int column, Vector<float> v) {
    { L::tiles(a) } -> std::convertible_to<const uint8_t *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    L::write(a, row, column, v);
};

template <class L>
concept StreamShaped = Shaped<L> && requires {
    { L::kGroup } -> std::convertible_to<int>;
    { L::kSliceBlocks } -> std::convertible_to<int>;
    { L::kChunkBlocks } -> std::convertible_to<int>;
};

template <class L, class S>
concept StreamLayout = StreamShaped<L> && Layout<L, S>;

template <class L, class A>
concept DeepLayout = Layout<L, A> && requires {
    typename L::Tiles;
    typename L::Sums;
};

template <class L, class A>
concept OutputLayout = Layout<L, A> && requires(const A & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<float *>;
    { L::out_stride(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept RowsLayout = OutputLayout<L, A> && requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept TokensLayout = OutputLayout<L, A> && requires(const A & a, int row) {
    { L::token(a, row) } -> std::convertible_to<int>;
};

template <class L, class A>
concept GroupRunLayout = GroupLayout<L, A> && requires(const A & a) {
    { L::first_block(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <GroupShaped L>
struct GroupSums : tile::int8::SumBuffer<L::kRowBlocks * L::kGroup> {};

}
