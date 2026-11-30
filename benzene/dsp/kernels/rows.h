#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fp16_tile.h"

// fp16 rows of kChannels values (a multiple of 32) to and from f32 vectors and the lines of fp16 tiles. Rows of a
// multiple of 64 values are at 128-byte boundaries; the others at 64-byte boundaries, their last 32 values read as a
// whole vector (64 bytes past a row must be readable).
namespace benzene::kernels::rows {

using fp16_tile::kVectors;
using hvx::Mask;
using hvx::Vector;
using hvx::VectorPair;

template <int kChannels>
constexpr bool kAligned = kChannels % 64 == 0;

template <int kChannels>
[[gnu::always_inline]] inline Vector<_Float16> load_vector(const _Float16 * row, int vector) {
    if constexpr (kAligned<kChannels>) return hvx::load(row + 64 * vector);
    return hvx::load_unaligned(row + 64 * vector);
}

template <int kChannels>
[[gnu::always_inline]] inline void store_vector(_Float16 * row, int vector, Vector<_Float16> values) {
    if constexpr (kAligned<kChannels>) {
        hvx::store(row + 64 * vector, values);
    } else {
        hvx::store_unaligned(row + 64 * vector, values);
    }
}

// The first 32 values of `values` at a 64-byte boundary.
[[gnu::always_inline]] inline void store_half(_Float16 * destination, Vector<_Float16> values) {
    const auto address = reinterpret_cast<uintptr_t>(destination);
    const bool second_half = (address & 127) != 0;
    store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}),
                 second_half ? !Mask::first_bytes(64) : Mask::first_bytes(64),
                 second_half ? rotate_right_bytes(values, 64) : values);
}

template <int kChannels>
[[gnu::always_inline]] inline void load(const _Float16 * row, Vector<float> (&x)[kChannels / 32]) {
#pragma clang loop unroll(full)
    for (int v = 0; v < kChannels / 64; v++) {
        const VectorPair<float> values = to_float32(load_vector<kChannels>(row, v));
        x[2 * v] = values.low();
        x[2 * v + 1] = values.high();
    }
    if constexpr (kChannels % 64 != 0)
        x[kChannels / 32 - 1] = to_float32(hvx::load_unaligned(row + kChannels - 32)).low();
}

template <int kChannels>
[[gnu::always_inline]] inline void store(_Float16 * row, const Vector<float> (&x)[kChannels / 32]) {
#pragma clang loop unroll(full)
    for (int v = 0; v < kChannels / 64; v++) store_vector<kChannels>(row, v, to_float16(x[2 * v], x[2 * v + 1]));
    if constexpr (kChannels % 64 != 0) {
        store_half(row + kChannels - 32, to_float16(x[kChannels / 32 - 1], Vector<float>::zero()));
    }
}

template <int kCount>
[[gnu::always_inline]] inline void zero_unless(bool keep, Vector<float> (&x)[kCount]) {
    if (keep) return;
#pragma clang loop unroll(full)
    for (int i = 0; i < kCount; i++) x[i] = Vector<float>::zero();
}

// row + x rounded to fp16, stored; x becomes the stored values.
template <int kChannels>
[[gnu::always_inline]] inline void add_f16_and_store(_Float16 * row, Vector<float> (&x)[kChannels / 32]) {
    Vector<float> sum[kChannels / 32];
    load<kChannels>(row, sum);
#pragma clang loop unroll(full)
    for (int i = 0; i < kChannels / 32; i++) sum[i] = sum[i] + x[i];
    store<kChannels>(row, sum);
    load<kChannels>(row, x);
}

// Rows 2 line and 2 line + 1 into line `line` of their kChannels / 32 tiles.
template <int kChannels>
[[gnu::always_inline]] inline void store_pair_to_tiles(const Vector<float> (&even)[kChannels / 32],
                                                       const Vector<float> (&odd)[kChannels / 32],
                                                       Vector<_Float16> * tiles, int line) {
#pragma clang loop unroll(full)
    for (int v = 0; v < kChannels / 64; v++) {
        const VectorPair<_Float16> lines =
            fp16_tile::lines_of_rows(to_float16(even[2 * v], even[2 * v + 1]), to_float16(odd[2 * v], odd[2 * v + 1]));
        tiles[(2 * v) * kVectors + line] = lines.low();
        tiles[(2 * v + 1) * kVectors + line] = lines.high();
    }
    if constexpr (kChannels % 64 != 0) {
        constexpr int kLast = kChannels / 32 - 1;
        tiles[kLast * kVectors + line] = fp16_tile::lines_of_rows(to_float16(even[kLast], Vector<float>::zero()),
                                                                  to_float16(odd[kLast], Vector<float>::zero()))
                                             .low();
    }
}

// The same from fp16 rows.
template <int kChannels>
[[gnu::always_inline]] inline void pair_to_tiles(const _Float16 * even, const _Float16 * odd, Vector<_Float16> * tiles,
                                                 int line) {
#pragma clang loop unroll(full)
    for (int v = 0; v < kChannels / 64; v++) {
        const VectorPair<_Float16> lines =
            fp16_tile::lines_of_rows(load_vector<kChannels>(even, v), load_vector<kChannels>(odd, v));
        tiles[(2 * v) * kVectors + line] = lines.low();
        tiles[(2 * v + 1) * kVectors + line] = lines.high();
    }
    if constexpr (kChannels % 64 != 0) {
        tiles[(kChannels / 32 - 1) * kVectors + line] =
            fp16_tile::lines_of_rows(hvx::load_unaligned(even + kChannels - 32),
                                     hvx::load_unaligned(odd + kChannels - 32))
                .low();
    }
}

// Line `line` of the tiles as rows 2 line and 2 line + 1, f32.
template <int kChannels>
[[gnu::always_inline]] inline void tile_rows_f32(const Vector<_Float16> * tiles, int line,
                                                 Vector<float> (&even)[kChannels / 32],
                                                 Vector<float> (&odd)[kChannels / 32]) {
#pragma clang loop unroll(full)
    for (int v = 0; v < kChannels / 64; v++) {
        const VectorPair<_Float16> rows =
            fp16_tile::rows_of_lines(tiles[(2 * v) * kVectors + line], tiles[(2 * v + 1) * kVectors + line]);
        const VectorPair<float> first = to_float32(rows.low());
        const VectorPair<float> second = to_float32(rows.high());
        even[2 * v] = first.low();
        even[2 * v + 1] = first.high();
        odd[2 * v] = second.low();
        odd[2 * v + 1] = second.high();
    }
    if constexpr (kChannels % 64 != 0) {
        constexpr int kLast = kChannels / 32 - 1;
        const VectorPair<_Float16> rows =
            fp16_tile::rows_of_lines(tiles[kLast * kVectors + line], tiles[kLast * kVectors + line]);
        even[kLast] = to_float32(rows.low()).low();
        odd[kLast] = to_float32(rows.high()).low();
    }
}

// The same into fp16 rows.
template <int kChannels>
[[gnu::always_inline]] inline void tiles_to_pair(const Vector<_Float16> * tiles, int line, _Float16 * even,
                                                 _Float16 * odd) {
#pragma clang loop unroll(full)
    for (int v = 0; v < kChannels / 64; v++) {
        const VectorPair<_Float16> rows =
            fp16_tile::rows_of_lines(tiles[(2 * v) * kVectors + line], tiles[(2 * v + 1) * kVectors + line]);
        store_vector<kChannels>(even, v, rows.low());
        store_vector<kChannels>(odd, v, rows.high());
    }
    if constexpr (kChannels % 64 != 0) {
        constexpr int kLast = kChannels / 32 - 1;
        const VectorPair<_Float16> rows =
            fp16_tile::rows_of_lines(tiles[kLast * kVectors + line], tiles[kLast * kVectors + line]);
        store_half(even + kChannels - 32, rows.low());
        store_half(odd + kChannels - 32, rows.high());
    }
}

// Row `row` of tiles laid out [row block][tile_count]: the 64 values of tiles `tile`, `tile` + 1.
[[gnu::always_inline]] inline Vector<_Float16> tile_row(const Vector<_Float16> * tiles, int tile_count, int row,
                                                        int tile) {
    const Vector<_Float16> * block = tiles + static_cast<size_t>(row / 32) * tile_count * kVectors;
    const int line = (row % 32) / 2;
    const VectorPair<_Float16> pair =
        fp16_tile::rows_of_lines(block[tile * kVectors + line], block[(tile + 1) * kVectors + line]);
    return row % 2 != 0 ? pair.high() : pair.low();
}

}  // namespace benzene::kernels::rows
