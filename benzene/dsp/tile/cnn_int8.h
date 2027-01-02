#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "dsp/runtime/dma_ring.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/transpose.h"
#include "dsp/vector/vector.h"

namespace benzene::tile::cnn_int8 {

using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr size_t kTileBytes = tile::kTileBytes;
constexpr size_t kWeightTileBytes = tile::int8::kWeightBytes;
constexpr size_t kBiasBlockBytes = 256;
constexpr int kTileVectors = tile::int8::kVectors;

[[gnu::always_inline]] inline uint8_t * align_tile_pointer(uint8_t * pointer) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    return reinterpret_cast<uint8_t *>((address + kTileBytes - 1) & ~(kTileBytes - 1));
}

[[gnu::always_inline]] inline const uint8_t * align_tile_pointer(const uint8_t * pointer) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    return reinterpret_cast<const uint8_t *>((address + kTileBytes - 1) & ~(kTileBytes - 1));
}

constexpr size_t round_up_tile(size_t bytes) {
    return (bytes + kTileBytes - 1) & ~(kTileBytes - 1);
}

constexpr int row_quads_of(int width) {
    return (width + 3) / 4;
}

constexpr int plane_quads_of(int height, int width) {
    const int total = height * row_quads_of(width);
    return (total + 15) / 16 * 16;
}

constexpr int tile_count_of(int height, int width) {
    return plane_quads_of(height, width) / 16;
}

constexpr int segments_of(int width) {
    return (width + 63) / 64;
}

constexpr bool uses_half_tail(int width) {
    const int remainder = width & 63;
    return remainder > 0 && remainder <= 32;
}

constexpr bool uses_three_quarter_tail(int width) {
    const int remainder = width & 63;
    return remainder > 32 && remainder <= 48;
}

constexpr int full_segments_of(int width) {
    return uses_half_tail(width) ? (width >> 6) : segments_of(width);
}

constexpr size_t native_map_bytes(int height, int width, int channels) {
    return static_cast<size_t>(channels / 32) * static_cast<size_t>(plane_quads_of(height, width)) *
               vector::kVectorBytes +
           kTileBytes;
}

template <int kKTiles>
constexpr size_t packed_weight_column_bytes() {
    return round_up_tile(static_cast<size_t>(kKTiles) * kWeightTileBytes);
}

template <int kKTiles, int kColumnBlocks>
constexpr size_t packed_weights_only_bytes() {
    return static_cast<size_t>(kColumnBlocks) * packed_weight_column_bytes<kKTiles>();
}

template <int kKTiles>
constexpr size_t packed_column_block_bytes() {
    return packed_weight_column_bytes<kKTiles>() + kTileBytes;
}

template <int kKTiles, int kColumnBlocks>
constexpr size_t packed_weight_stream_bytes() {
    return static_cast<size_t>(kColumnBlocks) * packed_column_block_bytes<kKTiles>();
}

[[gnu::always_inline]] inline Mask byte0_mask() {
    return {Q6_Q_vcmp_eq_VbVb(Q6_V_vsplat_R(0x03020100), Q6_V_vzero())};
}

[[gnu::always_inline]] inline Vector<uint32_t> tail_word_mask(int valid_bytes) {
    const uint32_t mask = valid_bytes >= 4 ? 0xFFFFFFFFu : ((uint32_t{1} << (8 * valid_bytes)) - 1u);
    return Vector<uint32_t>::splat(mask);
}

[[gnu::always_inline]] inline Vector<uint8_t> pack_native_quad_from_hwc(Vector<uint8_t> hwc_quad) {
    return vector::interleave_halves(vector::interleave_halves(hwc_quad));
}

[[gnu::always_inline]] inline Vector<uint8_t> native_padding_vector(const uint8_t * padding_codes) {
    const Vector<uint8_t> padding = vector::load_unaligned<uint8_t>(padding_codes);
    const Vector<uint8_t> doubled = vector::interleave_chunks<32>(padding, padding).low();
    const Vector<uint8_t> quad = vector::interleave_chunks<64>(doubled, doubled).low();
    return pack_native_quad_from_hwc(quad);
}

inline void clear_zero_tiles(uint8_t * destination, int tiles) {
    auto * vectors = vector::vectors(destination);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    for (int i = 0; i < tiles * kTileVectors; i++) vectors[i] = zero;
}

template <int kChannelBlocks>
inline void fill_padding_row_tiles(uint8_t * destination, const uint8_t * padding_codes) {
    auto * vectors = vector::vectors(destination);
    for (int cb = 0; cb < kChannelBlocks; cb++) {
        const Vector<uint8_t> pad =
            padding_codes != nullptr ? native_padding_vector(padding_codes + 32 * cb) : Vector<uint8_t>::zero();
        for (int tap = 0; tap < 3; tap++) {
            Vector<uint8_t> * tile = vectors + static_cast<size_t>(tap * kChannelBlocks + cb) * kTileVectors;
            for (int q = 0; q < kTileVectors; q++) tile[q] = pad;
        }
    }
}

template <int kKTiles, int kColumnBlocks>
inline uint32_t push_packed_weights_only(runtime::DmaRing & ring, uint8_t * destination, const uint8_t * source) {
    constexpr size_t kSourceColumnBytes = static_cast<size_t>(kKTiles + 1) * kTileBytes;
    constexpr size_t kDestinationColumnBytes = packed_weight_column_bytes<kKTiles>();
    for (int cb = 0; cb < kColumnBlocks; cb++) {
        if (ring.depth() >= runtime::DmaRing::kCapacity - 1) ring.pop();
        uint8_t * column_destination = destination + static_cast<size_t>(cb) * kDestinationColumnBytes;
        const uint8_t * column_source = source + static_cast<size_t>(cb) * kSourceColumnBytes;
        ring.push(column_destination, column_source, static_cast<uint32_t>(kWeightTileBytes),
                  static_cast<uint32_t>(kKTiles), static_cast<uint32_t>(kWeightTileBytes),
                  static_cast<uint32_t>(kTileBytes));
    }
    return ring.pushed() - 1;
}

template <int kKTiles, int kColumnBlocks>
inline uint32_t push_packed_weights_with_output(runtime::DmaRing & ring, uint8_t * destination,
                                                const uint8_t * source) {
    constexpr size_t kSourceColumnBytes = static_cast<size_t>(kKTiles + 1) * kTileBytes;
    constexpr size_t kDestinationColumnBytes = packed_column_block_bytes<kKTiles>();
    constexpr size_t kOutputOffset = packed_weight_column_bytes<kKTiles>();
    for (int cb = 0; cb < kColumnBlocks; cb++) {
        if (ring.depth() >= runtime::DmaRing::kCapacity - 2) ring.pop();
        uint8_t * column_destination = destination + static_cast<size_t>(cb) * kDestinationColumnBytes;
        const uint8_t * column_source = source + static_cast<size_t>(cb) * kSourceColumnBytes;
        ring.push(column_destination, column_source, static_cast<uint32_t>(kWeightTileBytes),
                  static_cast<uint32_t>(kKTiles), static_cast<uint32_t>(kWeightTileBytes),
                  static_cast<uint32_t>(kTileBytes));
        ring.push_contiguous(column_destination + kOutputOffset,
                             column_source + static_cast<size_t>(kKTiles) * kTileBytes,
                             static_cast<uint32_t>(kTileBytes));
    }
    return ring.pushed() - 1;
}

template <int kTiles>
[[gnu::always_inline]] inline void accumulate_packed_pair_tiles(const uint8_t * activations,
                                                                const uint8_t *& weight0_cursor,
                                                                const uint8_t *& weight1_cursor) {
    static_assert(kTiles >= 1 && kTiles <= 1023);
    const uint32_t act_range = kTileBytes - 1;
    const uint32_t weight_range = kWeightTileBytes - 1;
    if constexpr (kTiles == 1) {
        asm volatile(
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[w0] = add(%[w0], #1024)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[w1] = add(%[w1], #1024)\n"
            "}\n"
            "mxswapacc\n"
            : [w0] "+r"(weight0_cursor), [w1] "+r"(weight1_cursor)
            : [a] "r"(activations), [ar] "r"(act_range), [wr] "r"(weight_range)
            : "memory");
        return;
    }
    const uint8_t * activation_cursor = activations;
    asm volatile(
        "loop0(1f, #%[n])\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], #2048)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        : [a] "+r"(activation_cursor), [w0] "+r"(weight0_cursor), [w1] "+r"(weight1_cursor)
        : [ar] "r"(act_range), [wr] "r"(weight_range), [n] "i"(kTiles)
        : "lc0", "sa0", "memory");
}

template <int kKTiles>
[[gnu::always_inline]] inline void multiply_packed_pair_saturated_tile(const uint8_t * activations,
                                                                       const uint8_t * weights0,
                                                                       const uint8_t * weights1, const uint8_t * bias0,
                                                                       const uint8_t * bias1, uint8_t * destination0,
                                                                       uint8_t * destination1) {
    static_assert(kKTiles >= 1 && kKTiles <= 1023);
    const uint32_t act_range = kTileBytes - 1;
    const uint32_t weight_range = kWeightTileBytes - 1;
    const uint32_t zero = 0;
    if constexpr (kKTiles == 1) {
        asm volatile(
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            "}\n"
            "mxswapacc\n"
            "bias = mxmem2(%[b0])\n"
            "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            "bias = mxmem2(%[b1])\n"
            "mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            :
            : [a] "r"(activations), [w0] "r"(weights0), [w1] "r"(weights1), [b0] "r"(bias0), [b1] "r"(bias1),
              [d0] "r"(destination0), [d1] "r"(destination1), [ar] "r"(act_range), [wr] "r"(weight_range), [z] "r"(zero)
            : "memory");
        return;
    }
    const uint8_t * a = activations;
    const uint8_t * w0 = weights0;
    const uint8_t * w1 = weights1;
    asm volatile(
        "loop0(1f, #%[n])\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], #2048)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "bias = mxmem2(%[b0])\n"
        "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
        "bias = mxmem2(%[b1])\n"
        "mxmem(%[d1], %[z]):after:sat.ub = acc\n"
        : [a] "+&r"(a), [w0] "+&r"(w0), [w1] "+&r"(w1)
        : [b0] "r"(bias0), [b1] "r"(bias1), [d0] "r"(destination0), [d1] "r"(destination1), [ar] "r"(act_range),
          [wr] "r"(weight_range), [z] "r"(zero), [n] "i"(kKTiles)
        : "lc0", "sa0", "memory");
}

template <int kKTiles, int kColumnBlocks>
[[gnu::always_inline]] inline void multiply_packed_saturated_tile(const uint8_t * activations, const uint8_t * weights,
                                                                  const uint8_t * bias_blocks, uint8_t * destination,
                                                                  size_t block_stride) {
    static_assert(kColumnBlocks > 0);
    constexpr size_t kColumnBytes = packed_weight_column_bytes<kKTiles>();
    constexpr int kPairs = kColumnBlocks / 2;
    if constexpr (kPairs >= 2 && kKTiles >= 2) {
        const uint32_t act_range = kTileBytes - 1;
        const uint32_t weight_range = kWeightTileBytes - 1;
        const uint32_t zero = 0;
        const uint8_t * a;
        const uint8_t * w0 = weights;
        const uint8_t * w1 = weights + kColumnBytes;
        const uint8_t * b0 = bias_blocks;
        const uint8_t * b1 = bias_blocks + kBiasBlockBytes;
        uint8_t * d0 = destination;
        uint8_t * d1 = destination + block_stride;
        asm volatile(
            "loop1(0f, #%[pairs])\n"
            "0:\n"
            "{\n"
            " %[a] = %[abase]\n"
            " loop0(1f, #%[n])\n"
            "}\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[w0] = add(%[w0], #1024)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[w1] = add(%[w1], #1024)\n"
            " %[a] = add(%[a], #2048)\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            "{\n"
            " bias = mxmem2(%[b0])\n"
            " %[w0] = %[w1]\n"
            " %[b0] = add(%[b0], #512)\n"
            "}\n"
            "{\n"
            " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            " %[w1] = add(%[w1], %[cstep])\n"
            " %[d0] = add(%[d0], %[dstep2])\n"
            "}\n"
            "{\n"
            " bias = mxmem2(%[b1])\n"
            " %[b1] = add(%[b1], #512)\n"
            "}\n"
            "{\n"
            " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            " %[d1] = add(%[d1], %[dstep2])\n"
            "}:endloop1\n"
            :
            [a] "=&r"(a), [w0] "+&r"(w0), [w1] "+&r"(w1), [b0] "+&r"(b0), [b1] "+&r"(b1), [d0] "+&r"(d0), [d1] "+&r"(d1)
            : [abase] "r"(activations), [cstep] "r"(kColumnBytes), [dstep2] "r"(2 * block_stride), [ar] "r"(act_range),
              [wr] "r"(weight_range), [z] "r"(zero), [pairs] "i"(kPairs), [n] "i"(kKTiles)
            : "lc0", "sa0", "lc1", "sa1", "memory");
    } else if constexpr (kPairs >= 1) {
        uint8_t * dst = destination;
#pragma clang loop unroll(full)
        for (int cb = 0; cb + 1 < kColumnBlocks; cb += 2) {
            multiply_packed_pair_saturated_tile<kKTiles>(activations, weights + static_cast<size_t>(cb) * kColumnBytes,
                                                         weights + static_cast<size_t>(cb + 1) * kColumnBytes,
                                                         bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes,
                                                         bias_blocks + static_cast<size_t>(cb + 1) * kBiasBlockBytes,
                                                         dst, dst + block_stride);
            dst += 2 * block_stride;
        }
    }
    if constexpr (kColumnBlocks % 2 != 0) {
        constexpr int kLast = kColumnBlocks - 1;
        constexpr int kPerLoad = tile::tiles_per_load(kKTiles);
        const uint8_t * column = weights + static_cast<size_t>(kLast) * kColumnBytes;
        for (int first = 0; first < kKTiles; first += kPerLoad) {
            const int count = kKTiles - first < kPerLoad ? kKTiles - first : kPerLoad;
            tile::multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
                                             static_cast<uint32_t>(count) * kTileBytes - 1,
                                             column + static_cast<size_t>(first) * kWeightTileBytes,
                                             static_cast<uint32_t>(count) * kWeightTileBytes - 1);
        }
        tile::load_output_block(bias_blocks + static_cast<size_t>(kLast) * kBiasBlockBytes);
        tile::store_uint8_saturated(destination + static_cast<size_t>(kLast) * block_stride);
    }
}

template <int kKTiles, int kColumnBlocks>
[[gnu::always_inline]] inline void multiply_packed_int32_tile(const uint8_t * activations, const uint8_t * weights,
                                                              uint8_t * destination_sums) {
    static_assert(kColumnBlocks > 0);
    constexpr size_t kColumnBytes = packed_column_block_bytes<kKTiles>();
    constexpr size_t kOutputOffset = packed_weight_column_bytes<kKTiles>();
#pragma clang loop unroll(full)
    for (int cb = 0; cb + 1 < kColumnBlocks; cb += 2) {
        const uint8_t * column0 = weights + static_cast<size_t>(cb) * kColumnBytes;
        const uint8_t * column1 = weights + static_cast<size_t>(cb + 1) * kColumnBytes;
        const uint8_t * weight0_cursor = column0;
        const uint8_t * weight1_cursor = column1;
        accumulate_packed_pair_tiles<kKTiles>(activations, weight0_cursor, weight1_cursor);
        tile::int8::store_int32_as_uint8_slices(destination_sums + static_cast<size_t>(cb) * 4 * kTileBytes,
                                                column0 + kOutputOffset);
        tile::int8::store_int32_as_uint8_slices(destination_sums + static_cast<size_t>(cb + 1) * 4 * kTileBytes,
                                                column1 + kOutputOffset);
    }
    if constexpr (kColumnBlocks % 2 != 0) {
        constexpr int kLast = kColumnBlocks - 1;
        constexpr int kPerLoad = tile::tiles_per_load(kKTiles);
        const uint8_t * column = weights + static_cast<size_t>(kLast) * kColumnBytes;
        for (int first = 0; first < kKTiles; first += kPerLoad) {
            const int count = kKTiles - first < kPerLoad ? kKTiles - first : kPerLoad;
            tile::multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
                                             static_cast<uint32_t>(count) * kTileBytes - 1,
                                             column + static_cast<size_t>(first) * kWeightTileBytes,
                                             static_cast<uint32_t>(count) * kWeightTileBytes - 1);
        }
        tile::int8::store_int32_as_uint8_slices(destination_sums + static_cast<size_t>(kLast) * 4 * kTileBytes,
                                                column + kOutputOffset);
    }
}

template <int kKTiles>
[[gnu::always_inline]] inline void accumulate_packed_single_pair_tiles(const uint8_t * activations0,
                                                                       const uint8_t * activations1,
                                                                       const uint8_t * weights) {
    static_assert(kKTiles >= 1 && kKTiles <= 1023);
    const uint32_t act_range = kTileBytes - 1;
    const uint32_t weight_range = kWeightTileBytes - 1;
    if constexpr (kKTiles == 1) {
        asm volatile(
            "{\n"
            " activation.ub = mxmem(%[a0], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a1], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            "}\n"
            "mxswapacc\n"
            :
            : [a0] "r"(activations0), [a1] "r"(activations1), [w] "r"(weights), [ar] "r"(act_range),
              [wr] "r"(weight_range)
            : "memory");
        return;
    }
    const uint8_t * a0 = activations0;
    const uint8_t * a1 = activations1;
    const uint8_t * w = weights;
    asm volatile(
        "loop0(1f, #%[n])\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a0], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a0] = add(%[a0], #2048)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a1] = add(%[a1], #2048)\n"
        " %[w] = add(%[w], #1024)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        : [a0] "+&r"(a0), [a1] "+&r"(a1), [w] "+&r"(w)
        : [ar] "r"(act_range), [wr] "r"(weight_range), [n] "i"(kKTiles)
        : "lc0", "sa0", "memory");
}

template <int kKTiles, int kColumnBlocks>
[[gnu::always_inline]] inline void multiply_packed_int32_tile_pair(const uint8_t * activations0,
                                                                   const uint8_t * activations1,
                                                                   const uint8_t * weights, uint8_t * destination_sums0,
                                                                   uint8_t * destination_sums1) {
    static_assert(kColumnBlocks > 0);
    constexpr size_t kColumnBytes = packed_column_block_bytes<kKTiles>();
    constexpr size_t kOutputOffset = packed_weight_column_bytes<kKTiles>();
#pragma clang loop unroll(full)
    for (int cb = 0; cb + 1 < kColumnBlocks; cb += 2) {
        const uint8_t * column0 = weights + static_cast<size_t>(cb) * kColumnBytes;
        const uint8_t * column1 = weights + static_cast<size_t>(cb + 1) * kColumnBytes;
        const uint8_t * w0 = column0;
        const uint8_t * w1 = column1;
        accumulate_packed_pair_tiles<kKTiles>(activations0, w0, w1);
        tile::int8::store_int32_as_uint8_slices(destination_sums0 + static_cast<size_t>(cb) * 4 * kTileBytes,
                                                column0 + kOutputOffset);
        tile::int8::store_int32_as_uint8_slices(destination_sums0 + static_cast<size_t>(cb + 1) * 4 * kTileBytes,
                                                column1 + kOutputOffset);
        w0 = column0;
        w1 = column1;
        accumulate_packed_pair_tiles<kKTiles>(activations1, w0, w1);
        tile::int8::store_int32_as_uint8_slices(destination_sums1 + static_cast<size_t>(cb) * 4 * kTileBytes,
                                                column0 + kOutputOffset);
        tile::int8::store_int32_as_uint8_slices(destination_sums1 + static_cast<size_t>(cb + 1) * 4 * kTileBytes,
                                                column1 + kOutputOffset);
    }
    if constexpr (kColumnBlocks % 2 != 0) {
        constexpr int kLast = kColumnBlocks - 1;
        const uint8_t * column = weights + static_cast<size_t>(kLast) * kColumnBytes;
        accumulate_packed_single_pair_tiles<kKTiles>(activations0, activations1, column);
        tile::int8::store_int32_as_uint8_slices(destination_sums0 + static_cast<size_t>(kLast) * 4 * kTileBytes,
                                                column + kOutputOffset);
        tile::int8::store_int32_as_uint8_slices(destination_sums1 + static_cast<size_t>(kLast) * 4 * kTileBytes,
                                                column + kOutputOffset);
    }
}

template <int kRowTiles, size_t kDstStep>
[[gnu::always_inline]] inline void convolve_3row_pair_segments(const uint8_t * top_row, const uint8_t * middle_row,
                                                               const uint8_t * bottom_row, size_t top_step,
                                                               size_t bottom_step, const uint8_t * weights0,
                                                               const uint8_t * weights1, const uint8_t * bias0,
                                                               const uint8_t * bias1, uint8_t * destination0,
                                                               int segments, size_t block_stride = kTileBytes) {
    static_assert(kRowTiles >= 2 && kRowTiles <= 1023);
    if (segments <= 0) return;
    constexpr size_t kRowBytes = static_cast<size_t>(kRowTiles) * kTileBytes;
    const uint32_t act_range = kTileBytes - 1;
    const uint32_t weight_range = kWeightTileBytes - 1;
    const uint32_t zero = 0;
    const uint8_t * top = top_row;
    const uint8_t * mid = middle_row;
    const uint8_t * bot = bottom_row;
    const uint8_t * w0 = weights0;
    const uint8_t * w1 = weights1;
    const uint8_t * a;
    uint8_t * d0 = destination0;
    uint8_t * d1 = reinterpret_cast<uint8_t *>(reinterpret_cast<uintptr_t>(destination0) + block_stride - kDstStep);
    asm volatile(
        "loop1(0f, %[segs])\n"
        "0:\n"
        "{\n"
        " %[a] = %[top]\n"
        " loop0(1f, #%[n1])\n"
        "}\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], #2048)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        " %[a] = %[mid]\n"
        " loop0(2f, #%[n1])\n"
        "}\n"
        "2:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], #2048)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        " %[a] = %[bot]\n"
        " loop0(3f, #%[n1])\n"
        "}\n"
        "3:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], #2048)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        " %[top] = add(%[top], %[tstep])\n"
        " %[mid] = add(%[mid], %[mstep])\n"
        "}\n"
        "{\n"
        " bias = mxmem2(%[b0])\n"
        " %[bot] = add(%[bot], %[bstep])\n"
        " %[w0] = %[w0b]\n"
        "}\n"
        "{\n"
        " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
        " %[w1] = %[w1b]\n"
        " %[d1] = add(%[d1], %[dstep])\n"
        "}\n"
        "{\n"
        " bias = mxmem2(%[b1])\n"
        " %[d0] = add(%[d0], %[dstep])\n"
        "}\n"
        "{\n"
        " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
        "}:endloop1\n"
        : [top] "+&r"(top), [mid] "+&r"(mid), [bot] "+&r"(bot), [w0] "+&r"(w0), [w1] "+&r"(w1), [d0] "+&r"(d0),
          [d1] "+&r"(d1), [a] "=&r"(a)
        : [w0b] "r"(weights0), [w1b] "r"(weights1), [b0] "r"(bias0), [b1] "r"(bias1), [tstep] "r"(top_step),
          [mstep] "r"(kRowBytes), [bstep] "r"(bottom_step), [dstep] "r"(kDstStep), [ar] "r"(act_range),
          [wr] "r"(weight_range), [z] "r"(zero), [segs] "r"(segments), [n1] "i"(kRowTiles - 1)
        : "lc0", "sa0", "lc1", "sa1", "memory");
}

template <int kRowTiles, int kColumnBlocks, size_t kDstStep>
[[gnu::always_inline]] inline void convolve_3row_segments(const uint8_t * top_row, const uint8_t * middle_row,
                                                          const uint8_t * bottom_row, size_t top_step,
                                                          size_t bottom_step, const uint8_t * weights,
                                                          const uint8_t * bias_blocks, uint8_t * destination,
                                                          int segments, size_t block_stride = kTileBytes) {
    static_assert(kColumnBlocks > 0);
    constexpr size_t kColumnBytes = packed_weight_column_bytes<3 * kRowTiles>();
#pragma clang loop unroll(full)
    for (int cb = 0; cb + 1 < kColumnBlocks; cb += 2) {
        convolve_3row_pair_segments<kRowTiles, kDstStep>(
            top_row, middle_row, bottom_row, top_step, bottom_step, weights + static_cast<size_t>(cb) * kColumnBytes,
            weights + static_cast<size_t>(cb + 1) * kColumnBytes,
            bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes,
            bias_blocks + static_cast<size_t>(cb + 1) * kBiasBlockBytes,
            destination + static_cast<size_t>(cb) * block_stride, segments, block_stride);
    }
    if constexpr (kColumnBlocks % 2 != 0) {
        constexpr int kLast = kColumnBlocks - 1;
        constexpr int kPerLoad = tile::tiles_per_load(kRowTiles);
        constexpr size_t kRowBytes = static_cast<size_t>(kRowTiles) * kTileBytes;
        const uint8_t * column = weights + static_cast<size_t>(kLast) * kColumnBytes;
        const uint8_t * bias = bias_blocks + static_cast<size_t>(kLast) * kBiasBlockBytes;
        const uint8_t * top = top_row;
        const uint8_t * mid = middle_row;
        const uint8_t * bot = bottom_row;
        uint8_t * dst = destination + static_cast<size_t>(kLast) * block_stride;
        for (int s = 0; s < segments; s++) {
            const uint8_t * rows[3] = {top, mid, bot};
            for (int r = 0; r < 3; r++) {
                const uint8_t * row_weights = column + static_cast<size_t>(r * kRowTiles) * kWeightTileBytes;
                for (int first = 0; first < kRowTiles; first += kPerLoad) {
                    const int count = kRowTiles - first < kPerLoad ? kRowTiles - first : kPerLoad;
                    tile::multiply_uint8_int8_packed(rows[r] + static_cast<size_t>(first) * kTileBytes,
                                                     static_cast<uint32_t>(count) * kTileBytes - 1,
                                                     row_weights + static_cast<size_t>(first) * kWeightTileBytes,
                                                     static_cast<uint32_t>(count) * kWeightTileBytes - 1);
                }
            }
            tile::load_output_block(bias);
            tile::store_uint8_saturated(dst);
            top += top_step;
            mid += kRowBytes;
            bot += bottom_step;
            dst += kDstStep;
        }
    }
}

template <int kColumnBlocks, size_t kDstStep, int kPairs = 1>
[[gnu::always_inline]] inline void convolve_gray_rows(const uint8_t * src, size_t row_bytes, const uint8_t * weights,
                                                      const uint8_t * bias_blocks, uint8_t * dst, size_t dst_pitch,
                                                      int segments, const uint8_t * tail_src, uint8_t * tail_dst) {
    static_assert(kColumnBlocks > 0 && kPairs >= 1);
    constexpr size_t kColumnBytes = packed_weight_column_bytes<1>();
    const uint32_t act_range = kTileBytes - 1;
    const uint32_t weight_range = kWeightTileBytes - 1;
    const uint32_t zero = 0;
    if (segments > 0) {
#pragma clang loop unroll(full)
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            const uint8_t * weight = weights + static_cast<size_t>(cb) * kColumnBytes;
            tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
            const uint8_t * s0 = src;
            uint8_t * dst_cb = dst + static_cast<size_t>(cb) * kTileBytes;
#pragma clang loop unroll(full)
            for (int p = 0; p < kPairs; p++) {
                const uint8_t * s1 = s0 + row_bytes;
                uint8_t * d0 = dst_cb + static_cast<size_t>(2 * p) * dst_pitch;
                uint8_t * d1 = d0 + dst_pitch;
                asm volatile(
                    "loop0(1f, %[segs])\n"
                    "1:\n"
                    "{\n"
                    " activation.ub = mxmem(%[s0], %[ar]):deep\n"
                    " weight.b = mxmem(%[w], %[wr])\n"
                    " %[s0] = add(%[s0], #2048)\n"
                    "}\n"
                    "{\n"
                    " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
                    " %[d0] = add(%[d0], %[dstep])\n"
                    "}\n"
                    "{\n"
                    " activation.ub = mxmem(%[s1], %[ar]):deep\n"
                    " weight.b = mxmem(%[w], %[wr])\n"
                    " %[s1] = add(%[s1], #2048)\n"
                    "}\n"
                    "{\n"
                    " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
                    " %[d1] = add(%[d1], %[dstep])\n"
                    "}:endloop0\n"
                    : [s0] "+&r"(s0), [s1] "+&r"(s1), [d0] "+&r"(d0), [d1] "+&r"(d1)
                    : [w] "r"(weight), [dstep] "r"(kDstStep), [ar] "r"(act_range), [wr] "r"(weight_range),
                      [z] "r"(zero), [segs] "r"(segments)
                    : "lc0", "sa0", "memory");
                s0 = s1;
            }
            if (tail_dst != nullptr) {
#pragma clang loop unroll(full)
                for (int p = 0; p < kPairs; p++) {
                    asm volatile(
                        "{\n"
                        " activation.ub = mxmem(%[ts], %[ar]):deep\n"
                        " weight.b = mxmem(%[w], %[wr])\n"
                        "}\n"
                        "mxmem(%[td], %[z]):after:sat.ub = acc\n"
                        :
                        : [ts] "r"(tail_src + static_cast<size_t>(p) * kTileBytes),
                          [td] "r"(tail_dst + static_cast<size_t>(p * kColumnBlocks + cb) * kTileBytes),
                          [w] "r"(weight), [ar] "r"(act_range), [wr] "r"(weight_range), [z] "r"(zero)
                        : "memory");
                }
            }
        }
    } else if (tail_dst != nullptr) {
#pragma clang loop unroll(full)
        for (int p = 0; p < kPairs; p++) {
            multiply_packed_saturated_tile<1, kColumnBlocks>(
                tail_src + static_cast<size_t>(p) * kTileBytes, weights, bias_blocks,
                tail_dst + static_cast<size_t>(p * kColumnBlocks) * kTileBytes, kTileBytes);
        }
    }
}

[[gnu::always_inline]] inline void finish_single_channel_tile(const Vector<uint8_t> words[8],
                                                              Vector<uint8_t> * __restrict destination) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const VectorPair<uint8_t> pair0 = vector::interleave_chunks<8>(words[4], words[0]);
    const VectorPair<uint8_t> pair1 = vector::interleave_chunks<8>(zero, words[1]);
    const VectorPair<uint8_t> pair2 = vector::interleave_chunks<8>(words[6], words[2]);

    const VectorPair<uint8_t> octet02 = vector::interleave_chunks<16>(pair2.low(), pair0.low());
    const VectorPair<uint8_t> octet13 = vector::interleave_chunks<16>(zero, pair1.low());
    const VectorPair<uint8_t> octet46 = vector::interleave_chunks<16>(pair2.high(), pair0.high());
    const VectorPair<uint8_t> octet57 = vector::interleave_chunks<16>(zero, pair1.high());

    const Vector<uint8_t> octets[8] = {octet02.low(), octet13.low(), octet02.high(), octet13.high(),
                                       octet46.low(), octet57.low(), octet46.high(), octet57.high()};
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        const VectorPair<uint8_t> both = vector::interleave_chunks<32>(octets[2 * i + 1], octets[2 * i]);
        destination[4 * i] = both.low();
        destination[4 * i + 1] = vector::rotate_right_bytes(both.low(), 64);
        destination[4 * i + 2] = both.high();
        destination[4 * i + 3] = vector::rotate_right_bytes(both.high(), 64);
    }
}

[[gnu::always_inline]] inline void finish_single_channel_half_tile(const Vector<uint8_t> words[8],
                                                                   Vector<uint8_t> * __restrict destination) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const VectorPair<uint8_t> pair0 = vector::interleave_chunks<8>(words[4], words[0]);
    const VectorPair<uint8_t> pair1 = vector::interleave_chunks<8>(zero, words[1]);
    const VectorPair<uint8_t> pair2 = vector::interleave_chunks<8>(words[6], words[2]);

    const VectorPair<uint8_t> octet02 = vector::interleave_chunks<16>(pair2.low(), pair0.low());
    const VectorPair<uint8_t> octet13 = vector::interleave_chunks<16>(zero, pair1.low());

    const Vector<uint8_t> octets[4] = {octet02.low(), octet13.low(), octet02.high(), octet13.high()};
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
        const VectorPair<uint8_t> both = vector::interleave_chunks<32>(octets[2 * i + 1], octets[2 * i]);
        destination[4 * i] = both.low();
        destination[4 * i + 1] = vector::rotate_right_bytes(both.low(), 64);
        destination[4 * i + 2] = both.high();
        destination[4 * i + 3] = vector::rotate_right_bytes(both.high(), 64);
    }
}

[[gnu::noinline]] inline void pack_single_channel_row_narrow(const uint8_t * image, int height, int width, int stride,
                                                             int y, Vector<uint8_t> * __restrict destination,
                                                             int full_segments,
                                                             Vector<uint8_t> * __restrict tail_destination) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    Vector<uint8_t> current[3];
    for (int dy = 0; dy < 3; dy++) {
        const int source_y = y + dy - 1;
        if (source_y >= 0 && source_y < height) {
            alignas(128) uint8_t tail[128]{};
            memcpy(tail, image + static_cast<size_t>(source_y) * stride, width);
            current[dy] = vector::load<uint8_t>(tail);
        } else {
            current[dy] = zero;
        }
    }
    const Vector<uint8_t> tap0 = vector::slide_up(current[0], zero, 1);
    const Vector<uint8_t> tap1 = current[0];
    const Vector<uint8_t> tap2 = vector::slide_down(zero, current[0], 1);
    const Vector<uint8_t> tap3 = vector::slide_up(current[1], zero, 1);
    const Vector<uint8_t> tap4 = current[1];
    const Vector<uint8_t> tap5 = vector::slide_down(zero, current[1], 1);
    const Vector<uint8_t> tap6 = vector::slide_up(current[2], zero, 1);
    const Vector<uint8_t> tap7 = current[2];
    const Vector<uint8_t> tap8 = vector::slide_down(zero, current[2], 1);

    const VectorPair<uint8_t> w0 = vector::interleave_chunks<4>(tap1, tap0);
    const VectorPair<uint8_t> w1 = vector::interleave_chunks<4>(zero, tap8);
    const VectorPair<uint8_t> w2 = vector::interleave_chunks<4>(tap5, tap4);
    const VectorPair<uint8_t> w4 = vector::interleave_chunks<4>(tap3, tap2);
    const VectorPair<uint8_t> w6 = vector::interleave_chunks<4>(tap7, tap6);

    const Vector<uint8_t> low_words[8] = {w0.low(), w1.low(), w2.low(), zero, w4.low(), zero, w6.low(), zero};
    if (0 < full_segments) {
        finish_single_channel_tile(low_words, destination);
    } else if (tail_destination != nullptr) {
        finish_single_channel_half_tile(low_words, tail_destination);
    }
    if (1 < full_segments) {
        const Vector<uint8_t> high_words[8] = {w0.high(), w1.high(), w2.high(), zero, w4.high(), zero, w6.high(), zero};
        finish_single_channel_tile(high_words, destination + kTileVectors);
    } else if (tail_destination != nullptr && 1 == full_segments) {
        const Vector<uint8_t> high_words[8] = {w0.high(), w1.high(), w2.high(), zero, w4.high(), zero, w6.high(), zero};
        finish_single_channel_half_tile(high_words, tail_destination);
    }
}

[[gnu::noinline]] inline void pack_single_channel_row(const uint8_t * image, int height, int width, int stride, int y,
                                                      Vector<uint8_t> * __restrict destination, int full_segments,
                                                      Vector<uint8_t> * __restrict tail_destination = nullptr) {
    if (width < 128) {
        pack_single_channel_row_narrow(image, height, width, stride, y, destination, full_segments, tail_destination);
        return;
    }
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const int chunks = (width + 127) / 128;
    const uint8_t * rows[3];
    for (int dy = 0; dy < 3; dy++) {
        const int source_y = y + dy - 1;
        rows[dy] = source_y >= 0 && source_y < height ? image + static_cast<size_t>(source_y) * stride : nullptr;
    }

    const auto load_chunk = [&] [[gnu::always_inline]] (const uint8_t * row, int offset) {
        const int remaining = width - offset;
        if (remaining >= 128) return vector::load_unaligned<uint8_t>(row + offset);
        return vector::slide_down(zero, vector::load_unaligned<uint8_t>(row + width - 128), 128 - remaining);
    };

    Vector<uint8_t> previous[3] = {zero, zero, zero};
    Vector<uint8_t> current[3];
    for (int dy = 0; dy < 3; dy++) {
        current[dy] = rows[dy] != nullptr ? load_chunk(rows[dy], 0) : zero;
    }

    for (int chunk = 0; chunk < chunks; chunk++) {
        const int next_x = 128 * (chunk + 1);
        Vector<uint8_t> next[3];
        for (int dy = 0; dy < 3; dy++) {
            next[dy] = rows[dy] != nullptr && next_x < width ? load_chunk(rows[dy], next_x) : zero;
        }

        const Vector<uint8_t> tap0 = vector::slide_up(current[0], previous[0], 1);
        const Vector<uint8_t> tap1 = current[0];
        const Vector<uint8_t> tap2 = vector::slide_down(next[0], current[0], 1);
        const Vector<uint8_t> tap3 = vector::slide_up(current[1], previous[1], 1);
        const Vector<uint8_t> tap4 = current[1];
        const Vector<uint8_t> tap5 = vector::slide_down(next[1], current[1], 1);
        const Vector<uint8_t> tap6 = vector::slide_up(current[2], previous[2], 1);
        const Vector<uint8_t> tap7 = current[2];
        const Vector<uint8_t> tap8 = vector::slide_down(next[2], current[2], 1);

        const VectorPair<uint8_t> w0 = vector::interleave_chunks<4>(tap1, tap0);
        const VectorPair<uint8_t> w1 = vector::interleave_chunks<4>(zero, tap8);
        const VectorPair<uint8_t> w2 = vector::interleave_chunks<4>(tap5, tap4);
        const VectorPair<uint8_t> w4 = vector::interleave_chunks<4>(tap3, tap2);
        const VectorPair<uint8_t> w6 = vector::interleave_chunks<4>(tap7, tap6);

        const Vector<uint8_t> low_words[8] = {w0.low(), w1.low(), w2.low(), zero, w4.low(), zero, w6.low(), zero};
        if (2 * chunk < full_segments) {
            finish_single_channel_tile(low_words, destination + static_cast<size_t>(2 * chunk) * kTileVectors);
        } else if (tail_destination != nullptr && 2 * chunk == full_segments) {
            finish_single_channel_half_tile(low_words, tail_destination);
        }

        if (2 * chunk + 1 < full_segments) {
            const Vector<uint8_t> high_words[8] = {w0.high(), w1.high(), w2.high(), zero,
                                                   w4.high(), zero,      w6.high(), zero};
            finish_single_channel_tile(high_words, destination + static_cast<size_t>(2 * chunk + 1) * kTileVectors);
        } else if (tail_destination != nullptr && 2 * chunk + 1 == full_segments) {
            const Vector<uint8_t> high_words[8] = {w0.high(), w1.high(), w2.high(), zero,
                                                   w4.high(), zero,      w6.high(), zero};
            finish_single_channel_half_tile(high_words, tail_destination);
        }

        for (int dy = 0; dy < 3; dy++) {
            previous[dy] = current[dy];
            current[dy] = next[dy];
        }
    }
}

[[gnu::noinline]] inline void pack_single_channel_4rows(const uint8_t * image, int height, int width, int stride,
                                                        int y0, Vector<uint8_t> * __restrict destination,
                                                        size_t row_vectors, int full_segments,
                                                        Vector<uint8_t> * __restrict tail_destination = nullptr) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const int chunks = (width + 127) / 128;
    const uint8_t * rows[6];
    for (int k = 0; k < 6; ++k) {
        const int sy = y0 + k - 1;
        rows[k] = sy >= 0 && sy < height ? image + static_cast<size_t>(sy) * stride : nullptr;
    }

    const auto load_chunk = [&] [[gnu::always_inline]] (const uint8_t * row, int offset) {
        const int remaining = width - offset;
        if (remaining >= 128) return vector::load_unaligned<uint8_t>(row + offset);
        return vector::slide_down(zero, vector::load_unaligned<uint8_t>(row + width - 128), 128 - remaining);
    };

    Vector<uint8_t> prev[6] = {zero, zero, zero, zero, zero, zero};
    Vector<uint8_t> cur[6];
    for (int k = 0; k < 6; ++k) {
        cur[k] = rows[k] != nullptr ? load_chunk(rows[k], 0) : zero;
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int next_x = 128 * (chunk + 1);
        Vector<uint8_t> nxt0 = rows[0] != nullptr && next_x < width ? load_chunk(rows[0], next_x) : zero;
        Vector<uint8_t> nxt1 = rows[1] != nullptr && next_x < width ? load_chunk(rows[1], next_x) : zero;
        Vector<uint8_t> l0 = vector::slide_up(cur[0], prev[0], 1);
        Vector<uint8_t> r0 = vector::slide_down(nxt0, cur[0], 1);
        Vector<uint8_t> l1 = vector::slide_up(cur[1], prev[1], 1);
        Vector<uint8_t> r1 = vector::slide_down(nxt1, cur[1], 1);

        for (int r = 0; r < 4; ++r) {
            const Vector<uint8_t> nxt2 =
                rows[r + 2] != nullptr && next_x < width ? load_chunk(rows[r + 2], next_x) : zero;
            const Vector<uint8_t> l2 = vector::slide_up(cur[r + 2], prev[r + 2], 1);
            const Vector<uint8_t> r2 = vector::slide_down(nxt2, cur[r + 2], 1);

            const VectorPair<uint8_t> w0 = vector::interleave_chunks<4>(cur[r], l0);
            const VectorPair<uint8_t> w1 = vector::interleave_chunks<4>(zero, r2);
            const VectorPair<uint8_t> w2 = vector::interleave_chunks<4>(r1, cur[r + 1]);
            const VectorPair<uint8_t> w4 = vector::interleave_chunks<4>(l1, r0);
            const VectorPair<uint8_t> w6 = vector::interleave_chunks<4>(cur[r + 2], l2);

            Vector<uint8_t> * const dst = destination + static_cast<size_t>(r) * row_vectors;
            Vector<uint8_t> * const tail_dst = tail_destination != nullptr ? tail_destination + 8 * r : nullptr;
            const Vector<uint8_t> low_words[8] = {w0.low(), w1.low(), w2.low(), zero, w4.low(), zero, w6.low(), zero};
            if (2 * chunk < full_segments) {
                finish_single_channel_tile(low_words, dst + static_cast<size_t>(2 * chunk) * kTileVectors);
            } else if (tail_dst != nullptr && 2 * chunk == full_segments) {
                finish_single_channel_half_tile(low_words, tail_dst);
            }

            if (2 * chunk + 1 < full_segments) {
                const Vector<uint8_t> high_words[8] = {w0.high(), w1.high(), w2.high(), zero,
                                                       w4.high(), zero,      w6.high(), zero};
                finish_single_channel_tile(high_words, dst + static_cast<size_t>(2 * chunk + 1) * kTileVectors);
            } else if (tail_dst != nullptr && 2 * chunk + 1 == full_segments) {
                const Vector<uint8_t> high_words[8] = {w0.high(), w1.high(), w2.high(), zero,
                                                       w4.high(), zero,      w6.high(), zero};
                finish_single_channel_half_tile(high_words, tail_dst);
            }

            prev[r] = cur[r];
            cur[r] = nxt0;
            nxt0 = nxt1;
            nxt1 = nxt2;
            l0 = l1;
            r0 = r1;
            l1 = l2;
            r1 = r2;
        }
        prev[4] = cur[4];
        cur[4] = nxt0;
        prev[5] = cur[5];
        cur[5] = nxt1;
    }
}

[[gnu::always_inline]] inline void shift_quads_left_right_even(const Vector<uint8_t> * center,
                                                               Vector<uint8_t> left_border,
                                                               Vector<uint8_t> right_border, Vector<uint8_t> pattern0,
                                                               Vector<uint8_t> zero, Vector<uint8_t> * out_left,
                                                               Vector<uint8_t> * out_right, int quads) {
    const int pairs = (quads - 2) >> 1;
    const int r8 = 8;
    const int r24 = 24;
    HVX_Vector va, vb, vlhi, vllo, vr, vout;
    asm volatile(
        "{\n"
        " q0 = vcmp.eq(%[pat].b, %[z].b)\n"
        " %[va] = vmem(%[c]++#1)\n"
        " %[vlhi] = valign(%[lb], %[lb], #3)\n"
        "}\n"
        "{\n"
        " %[vb] = vmem(%[c]++#1)\n"
        " %[vllo] = vlalign(%[va], %[va], #1)\n"
        " %[vr].uw = vlsr(%[va].uw, %[r8])\n"
        " loop0(1f, %[pairs])\n"
        "}\n"
        "1:\n"
        "{\n"
        " %[vr].w += vasl(%[vb].w, %[r24])\n"
        " %[vlhi] = valign(%[va], %[va], #3)\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr].new\n"
        "}\n"
        "{\n"
        " %[vllo] = vlalign(%[vb], %[vb], #1)\n"
        " %[vr].uw = vlsr(%[vb].uw, %[r8])\n"
        " %[va] = vmem(%[c]++#1)\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}\n"
        "{\n"
        " %[vr].w += vasl(%[va].w, %[r24])\n"
        " %[vlhi] = valign(%[vb], %[vb], #3)\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr].new\n"
        "}\n"
        "{\n"
        " %[vllo] = vlalign(%[va], %[va], #1)\n"
        " %[vr].uw = vlsr(%[va].uw, %[r8])\n"
        " %[vb] = vmem(%[c]++#1)\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}:endloop0\n"
        "{\n"
        " %[vr].w += vasl(%[vb].w, %[r24])\n"
        " %[vlhi] = valign(%[va], %[va], #3)\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr].new\n"
        "}\n"
        "{\n"
        " %[vllo] = vlalign(%[vb], %[vb], #1)\n"
        " %[vr].uw = vlsr(%[vb].uw, %[r8])\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}\n"
        "{\n"
        " %[vr].w += vasl(%[rb].w, %[r24])\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr].new\n"
        "}\n"
        "{\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}\n"
        : [c] "+r"(center), [ol] "+r"(out_left), [orr] "+r"(out_right), [va] "=&v"(va), [vb] "=&v"(vb),
          [vlhi] "=&v"(vlhi), [vllo] "=&v"(vllo), [vr] "=&v"(vr), [vout] "=&v"(vout)
        : [lb] "v"(left_border.bits), [rb] "v"(right_border.bits), [pat] "v"(pattern0.bits), [z] "v"(zero.bits),
          [r8] "r"(r8), [r24] "r"(r24), [pairs] "r"(pairs)
        : "q0", "lc0", "sa0", "memory");
}

[[gnu::always_inline]] inline void shift_quads_all_taps_even(const Vector<uint8_t> * source,
                                                             Vector<uint8_t> left_border, Vector<uint8_t> right_border,
                                                             Vector<uint8_t> pattern0, Vector<uint8_t> zero,
                                                             Vector<uint8_t> * out_left, Vector<uint8_t> * out_center,
                                                             Vector<uint8_t> * out_right, int quads) {
    const int pairs = (quads - 2) >> 1;
    const int r8 = 8;
    const int r24 = 24;
    HVX_Vector va, vb, vlhi, vllo, vr, vout;
    asm volatile(
        "{\n"
        " q0 = vcmp.eq(%[pat].b, %[z].b)\n"
        " %[va] = vmem(%[c]++#1)\n"
        " %[vlhi] = valign(%[lb], %[lb], #3)\n"
        "}\n"
        "{\n"
        " %[vb] = vmem(%[c]++#1)\n"
        " %[vllo] = vlalign(%[va], %[va], #1)\n"
        " %[vr].uw = vlsr(%[va].uw, %[r8])\n"
        " loop0(1f, %[pairs])\n"
        "}\n"
        "1:\n"
        "{\n"
        " %[vr].w += vasl(%[vb].w, %[r24])\n"
        " %[vlhi] = valign(%[va], %[va], #3)\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr].new\n"
        "}\n"
        "{\n"
        " %[vllo] = vlalign(%[vb], %[vb], #1)\n"
        " %[vr].uw = vlsr(%[vb].uw, %[r8])\n"
        " vmem(%[oc]++#1) = %[va]\n"
        "}\n"
        "{\n"
        " %[va] = vmem(%[c]++#1)\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}\n"
        "{\n"
        " %[vr].w += vasl(%[va].w, %[r24])\n"
        " %[vlhi] = valign(%[vb], %[vb], #3)\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr].new\n"
        "}\n"
        "{\n"
        " %[vllo] = vlalign(%[va], %[va], #1)\n"
        " %[vr].uw = vlsr(%[va].uw, %[r8])\n"
        " vmem(%[oc]++#1) = %[vb]\n"
        "}\n"
        "{\n"
        " %[vb] = vmem(%[c]++#1)\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}:endloop0\n"
        "{\n"
        " %[vr].w += vasl(%[vb].w, %[r24])\n"
        " %[vlhi] = valign(%[va], %[va], #3)\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr].new\n"
        "}\n"
        "{\n"
        " %[vllo] = vlalign(%[vb], %[vb], #1)\n"
        " %[vr].uw = vlsr(%[vb].uw, %[r8])\n"
        " vmem(%[oc]++#1) = %[va]\n"
        "}\n"
        "{\n"
        " %[vr].w += vasl(%[rb].w, %[r24])\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}\n"
        "{\n"
        " %[vout] = vmux(q0, %[vlhi], %[vllo])\n"
        " vmem(%[orr]++#1) = %[vr]\n"
        "}\n"
        "{\n"
        " vmem(%[oc]++#1) = %[vb]\n"
        "}\n"
        "{\n"
        " vmem(%[ol]++#1) = %[vout]\n"
        "}\n"
        : [c] "+r"(source), [ol] "+r"(out_left), [oc] "+r"(out_center), [orr] "+r"(out_right), [va] "=&v"(va),
          [vb] "=&v"(vb), [vlhi] "=&v"(vlhi), [vllo] "=&v"(vllo), [vr] "=&v"(vr), [vout] "=&v"(vout)
        : [lb] "v"(left_border.bits), [rb] "v"(right_border.bits), [pat] "v"(pattern0.bits), [z] "v"(zero.bits),
          [r8] "r"(r8), [r24] "r"(r24), [pairs] "r"(pairs)
        : "q0", "lc0", "sa0", "memory");
}

template <int kQuads>
[[gnu::noinline]] inline void shift_partial_quads_all_taps(const Vector<uint8_t> * source, Vector<uint8_t> left_border,
                                                           Vector<uint8_t> pad_vector, int valid_pixels,
                                                           Mask mask_byte0, Vector<uint8_t> * __restrict output_left,
                                                           Vector<uint8_t> * output_center,
                                                           Vector<uint8_t> * __restrict output_right) {
    const int valid_quads = (valid_pixels + 3) / 4;
    const int last_bytes = valid_pixels - 4 * (valid_quads - 1);
    const Vector<uint32_t> last_mask = tail_word_mask(last_bytes);
    const Vector<uint32_t> inv_mask = last_mask ^ Vector<uint32_t>::splat(0xFFFFFFFFu);
    const Vector<uint32_t> pad32 = vector::reinterpret<uint32_t>(pad_vector);

    const auto load_masked = [&] [[gnu::always_inline]] (int quad) {
        if (quad >= valid_quads) return pad_vector;
        Vector<uint8_t> value = source[quad];
        if (quad == valid_quads - 1 && last_bytes < 4) {
            const Vector<uint32_t> value32 = vector::reinterpret<uint32_t>(value);
            value = vector::reinterpret<uint8_t>((value32 & last_mask) | (pad32 & inv_mask));
        }
        return value;
    };

    Vector<uint8_t> previous = left_border;
    Vector<uint8_t> current = load_masked(0);
    for (int quad = 0; quad < kQuads; quad++) {
        const Vector<uint8_t> next = quad + 1 < kQuads ? load_masked(quad + 1) : pad_vector;
        output_left[quad] = vector::select(mask_byte0, vector::rotate_right_bytes(previous, 3),
                                           vector::rotate_right_bytes(current, 127));
        output_center[quad] = current;
        output_right[quad] = {Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(current.bits, 8), next.bits, 24)};
        previous = current;
        current = next;
    }
}

template <int kChannelBlocks>
inline void shift_row_in_place(Vector<uint8_t> * __restrict ring_row, int width, int segments) {
    constexpr size_t kSegmentVectors = static_cast<size_t>(3 * kChannelBlocks) * kTileVectors;
    constexpr size_t kCenterOffset = static_cast<size_t>(kChannelBlocks) * kTileVectors;
    constexpr size_t kRightOffset = static_cast<size_t>(2 * kChannelBlocks) * kTileVectors;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Vector<uint8_t> pattern0 = {Q6_V_vsplat_R(0x03020100)};
    const int whole = width >> 6 < segments ? width >> 6 : segments;

    for (int segment = 0; segment < whole; segment++) {
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        const Vector<uint8_t> * left_segment = segment > 0 ? segment_base - kSegmentVectors : nullptr;
        const Vector<uint8_t> * right_segment = segment + 1 < segments ? segment_base + kSegmentVectors : nullptr;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
            const Vector<uint8_t> left_border =
                left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                        : zero;
            const Vector<uint8_t> right_border =
                right_segment != nullptr ? right_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors] : zero;
            shift_quads_left_right_even(center, left_border, right_border, pattern0, zero, out_left, out_right, 16);
        }
    }
    if (whole < segments) {
        const int segment = whole;
        const int valid_pixels = width - 64 * segment;
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        const Vector<uint8_t> * left_segment = segment > 0 ? segment_base - kSegmentVectors : nullptr;
        const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
        if ((valid_pixels & 7) == 0 && valid_pixels >= 16) {
            const int valid_quads = valid_pixels >> 2;
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
                const Vector<uint8_t> left_border =
                    left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                            : zero;
                const Vector<uint8_t> last_valid = center[valid_quads - 1];
                shift_quads_left_right_even(center, left_border, zero, pattern0, zero, out_left, out_right,
                                            valid_quads);
                out_left[valid_quads] = vector::select(mask0, vector::rotate_right_bytes(last_valid, 3), zero);
                center[valid_quads] = zero;
                out_right[valid_quads] = zero;
                for (int q = valid_quads + 1; q < 16; q++) {
                    out_left[q] = zero;
                    center[q] = zero;
                    out_right[q] = zero;
                }
            }
        } else {
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
                const Vector<uint8_t> left_border =
                    left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                            : zero;
                shift_partial_quads_all_taps<16>(center, left_border, zero, valid_pixels, mask0, out_left, center,
                                                 out_right);
            }
        }
    }
}

template <int kChannelBlocks>
inline void shift_hybrid_row_in_place(Vector<uint8_t> * __restrict ring_row, const Vector<uint8_t> * tail_source,
                                      int row_in_pair, int width, int full_segments, bool half_tail, int tail_pixels,
                                      size_t tail_block_stride = kTileVectors, int tail_cap = 8) {
    constexpr size_t kSegmentVectors = static_cast<size_t>(3 * kChannelBlocks) * kTileVectors;
    constexpr size_t kCenterOffset = static_cast<size_t>(kChannelBlocks) * kTileVectors;
    constexpr size_t kRightOffset = static_cast<size_t>(2 * kChannelBlocks) * kTileVectors;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Vector<uint8_t> pattern0 = {Q6_V_vsplat_R(0x03020100)};
    const int whole = width >> 6 < full_segments ? width >> 6 : full_segments;

    for (int segment = 0; segment < whole; segment++) {
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        const Vector<uint8_t> * left_segment = segment > 0 ? segment_base - kSegmentVectors : nullptr;
        const Vector<uint8_t> * right_segment = segment + 1 < full_segments ? segment_base + kSegmentVectors : nullptr;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
            const Vector<uint8_t> left_border =
                left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                        : zero;
            Vector<uint8_t> right_border = zero;
            if (right_segment != nullptr) {
                right_border = right_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors];
            } else if (half_tail) {
                right_border = tail_source[static_cast<size_t>(cb) * tail_block_stride + 8 * row_in_pair];
                if (tail_pixels < 4) {
                    right_border = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(right_border) &
                                                                tail_word_mask(tail_pixels));
                }
            }
            shift_quads_left_right_even(center, left_border, right_border, pattern0, zero, out_left, out_right, 16);
        }
    }
    if (whole < full_segments) {
        const int segment = whole;
        const int valid_pixels = width - 64 * segment;
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        const Vector<uint8_t> * left_segment = segment > 0 ? segment_base - kSegmentVectors : nullptr;
        const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
        if ((valid_pixels & 7) == 0 && valid_pixels >= 16) {
            const int valid_quads = valid_pixels >> 2;
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
                const Vector<uint8_t> left_border =
                    left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                            : zero;
                const Vector<uint8_t> last_valid = center[valid_quads - 1];
                shift_quads_left_right_even(center, left_border, zero, pattern0, zero, out_left, out_right,
                                            valid_quads);
                out_left[valid_quads] = vector::select(mask0, vector::rotate_right_bytes(last_valid, 3), zero);
                center[valid_quads] = zero;
                out_right[valid_quads] = zero;
                for (int q = valid_quads + 1; q < 16; q++) {
                    out_left[q] = zero;
                    center[q] = zero;
                    out_right[q] = zero;
                }
            }
        } else {
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
                const Vector<uint8_t> left_border =
                    left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                            : zero;
                shift_partial_quads_all_taps<16>(center, left_border, zero, valid_pixels, mask0, out_left, center,
                                                 out_right);
            }
        }
    }
    if (half_tail) {
        Vector<uint8_t> * tail_base = ring_row + static_cast<size_t>(full_segments) * kSegmentVectors;
        const Vector<uint8_t> * left_segment =
            full_segments > 0 ? ring_row + static_cast<size_t>(full_segments - 1) * kSegmentVectors : nullptr;
        if ((tail_pixels & 7) == 0 && tail_pixels >= 16) {
            const int valid_quads = tail_pixels >> 2;
            const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> left_border =
                    left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                            : zero;
                const Vector<uint8_t> * source_quads =
                    tail_source + static_cast<size_t>(cb) * tail_block_stride + 8 * row_in_pair;
                Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * tail_cap;
                Vector<uint8_t> * out_center = out_left + static_cast<size_t>(kChannelBlocks) * tail_cap;
                Vector<uint8_t> * out_right = out_center + static_cast<size_t>(kChannelBlocks) * tail_cap;
                const Vector<uint8_t> last_valid = source_quads[valid_quads - 1];
                if (source_quads == out_center) {
                    shift_quads_left_right_even(source_quads, left_border, zero, pattern0, zero, out_left, out_right,
                                                valid_quads);
                } else {
                    shift_quads_all_taps_even(source_quads, left_border, zero, pattern0, zero, out_left, out_center,
                                              out_right, valid_quads);
                }
                if (valid_quads < tail_cap) {
                    out_left[valid_quads] = vector::select(mask0, vector::rotate_right_bytes(last_valid, 3), zero);
                    out_center[valid_quads] = zero;
                    out_right[valid_quads] = zero;
                    for (int q = valid_quads + 1; q < tail_cap; q++) {
                        out_left[q] = zero;
                        out_center[q] = zero;
                        out_right[q] = zero;
                    }
                }
            }
        } else {
            const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> left_border =
                    left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                            : zero;
                const Vector<uint8_t> * source_quads =
                    tail_source + static_cast<size_t>(cb) * tail_block_stride + 8 * row_in_pair;
                Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * tail_cap;
                Vector<uint8_t> * out_center = out_left + static_cast<size_t>(kChannelBlocks) * tail_cap;
                Vector<uint8_t> * out_right = out_center + static_cast<size_t>(kChannelBlocks) * tail_cap;
                if (tail_cap == 12) {
                    shift_partial_quads_all_taps<12>(source_quads, left_border, zero, tail_pixels, mask0, out_left,
                                                     out_center, out_right);
                } else {
                    shift_partial_quads_all_taps<8>(source_quads, left_border, zero, tail_pixels, mask0, out_left,
                                                    out_center, out_right);
                }
            }
        }
    }
}

template <int kChannelBlocks>
inline void shift_native_map_row(const Vector<uint8_t> * __restrict native_map, int row_index, int width, int stride,
                                 int plane_quads, int full_segments, bool half_tail, int tail_pixels,
                                 Vector<uint8_t> * __restrict ring_row) {
    constexpr size_t kSegmentVectors = static_cast<size_t>(3 * kChannelBlocks) * kTileVectors;
    constexpr size_t kCenterOffset = static_cast<size_t>(kChannelBlocks) * kTileVectors;
    constexpr size_t kRightOffset = static_cast<size_t>(2 * kChannelBlocks) * kTileVectors;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Vector<uint8_t> pattern0 = {Q6_V_vsplat_R(0x03020100)};
    const int tail_bytes = width & 3;
    const int row_quads = row_quads_of(width);
    const int whole = width >> 6 < full_segments ? width >> 6 : full_segments;

    for (int segment = 0; segment < whole; segment++) {
        const int quad_start = 16 * segment;
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            const Vector<uint8_t> * source_row =
                native_map + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row_index) * stride;
            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
            const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
            Vector<uint8_t> right_border = quad_start + 16 < row_quads ? source_row[quad_start + 16] : zero;
            if (tail_bytes != 0 && quad_start + 16 == row_quads - 1) {
                right_border = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(right_border) &
                                                            tail_word_mask(tail_bytes));
            }
            shift_quads_all_taps_even(source_row + quad_start, left_border, right_border, pattern0, zero, out_left,
                                      out_center, out_right, 16);
        }
    }
    if (whole < full_segments) {
        const int segment = whole;
        const int quad_start = 16 * segment;
        const int valid_pixels = width - 64 * segment;
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
        if ((valid_pixels & 7) == 0 && valid_pixels >= 16) {
            const int valid_quads = valid_pixels >> 2;
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> * source_row =
                    native_map + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row_index) * stride;
                Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
                const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
                const Vector<uint8_t> last_valid = source_row[quad_start + valid_quads - 1];
                shift_quads_all_taps_even(source_row + quad_start, left_border, zero, pattern0, zero, out_left,
                                          out_center, out_right, valid_quads);
                out_left[valid_quads] = vector::select(mask0, vector::rotate_right_bytes(last_valid, 3), zero);
                out_center[valid_quads] = zero;
                out_right[valid_quads] = zero;
                for (int q = valid_quads + 1; q < 16; q++) {
                    out_left[q] = zero;
                    out_center[q] = zero;
                    out_right[q] = zero;
                }
            }
        } else {
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> * source_row =
                    native_map + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row_index) * stride;
                Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
                const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
                shift_partial_quads_all_taps<16>(source_row + quad_start, left_border, zero, valid_pixels, mask0,
                                                 out_left, out_center, out_right);
            }
        }
    }
    if (half_tail) {
        const int quad_start = 16 * full_segments;
        Vector<uint8_t> * tail_base = ring_row + static_cast<size_t>(full_segments) * kSegmentVectors;
        const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
        if ((tail_pixels & 7) == 0 && tail_pixels >= 16) {
            const int valid_quads = tail_pixels >> 2;
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> * source_row =
                    native_map + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row_index) * stride;
                const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
                Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * 8;
                Vector<uint8_t> * out_center = out_left + kChannelBlocks * 8;
                Vector<uint8_t> * out_right = out_center + kChannelBlocks * 8;
                const Vector<uint8_t> last_valid = source_row[quad_start + valid_quads - 1];
                shift_quads_all_taps_even(source_row + quad_start, left_border, zero, pattern0, zero, out_left,
                                          out_center, out_right, valid_quads);
                if (valid_quads < 8) {
                    out_left[valid_quads] = vector::select(mask0, vector::rotate_right_bytes(last_valid, 3), zero);
                    out_center[valid_quads] = zero;
                    out_right[valid_quads] = zero;
                    for (int q = valid_quads + 1; q < 8; q++) {
                        out_left[q] = zero;
                        out_center[q] = zero;
                        out_right[q] = zero;
                    }
                }
            }
        } else {
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> * source_row =
                    native_map + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row_index) * stride;
                const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
                Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * 8;
                Vector<uint8_t> * out_center = out_left + kChannelBlocks * 8;
                Vector<uint8_t> * out_right = out_center + kChannelBlocks * 8;
                shift_partial_quads_all_taps<8>(source_row + quad_start, left_border, zero, tail_pixels, mask0,
                                                out_left, out_center, out_right);
            }
        }
    }
}

template <int kChannelBlocks>
[[gnu::noinline]] inline void pack_hwc_row_to_ring(const uint8_t * __restrict hwc_row, const uint8_t * padding_codes,
                                                   int width, int full_segments, bool half_tail, int tail_pixels,
                                                   Vector<uint8_t> * __restrict ring_row) {
    static_assert(kChannelBlocks == 1 || kChannelBlocks == 2 || kChannelBlocks % 4 == 0);
    constexpr int kChannels = 32 * kChannelBlocks;
    constexpr size_t kSegmentVectors = static_cast<size_t>(3 * kChannelBlocks) * kTileVectors;
    constexpr size_t kCenterOffset = static_cast<size_t>(kChannelBlocks) * kTileVectors;
    constexpr size_t kRightOffset = static_cast<size_t>(2 * kChannelBlocks) * kTileVectors;
    const Mask mask0 = byte0_mask();

    Vector<uint8_t> pad_native[kChannelBlocks];
    for (int cb = 0; cb < kChannelBlocks; cb++) {
        pad_native[cb] =
            padding_codes != nullptr ? native_padding_vector(padding_codes + 32 * cb) : Vector<uint8_t>::zero();
    }

    const auto load_quad_blocks = [&] [[gnu::always_inline]] (int quad_index, Vector<uint8_t> blocks[kChannelBlocks]) {
        const int x0 = 4 * quad_index;
        if (x0 + 4 <= width) {
            const uint8_t * ptr = hwc_row + static_cast<size_t>(x0) * kChannels;
            if constexpr (kChannelBlocks == 1) {
                blocks[0] = pack_native_quad_from_hwc(vector::load_unaligned<uint8_t>(ptr));
            } else if constexpr (kChannelBlocks == 2) {
                const Vector<uint8_t> v0 = vector::load_unaligned<uint8_t>(ptr);
                const Vector<uint8_t> v1 = vector::load_unaligned<uint8_t>(ptr + 128);
                const VectorPair<uint8_t> split = vector::deinterleave_chunks<32>(v1, v0);
                blocks[0] = pack_native_quad_from_hwc(split.low());
                blocks[1] = pack_native_quad_from_hwc(split.high());
            } else {
                for (int g = 0; g < kChannelBlocks / 4; g++) {
                    const Vector<uint8_t> p0 = vector::load_unaligned<uint8_t>(ptr + 128 * g);
                    const Vector<uint8_t> p1 = vector::load_unaligned<uint8_t>(ptr + kChannels + 128 * g);
                    const Vector<uint8_t> p2 = vector::load_unaligned<uint8_t>(ptr + 2 * kChannels + 128 * g);
                    const Vector<uint8_t> p3 = vector::load_unaligned<uint8_t>(ptr + 3 * kChannels + 128 * g);
                    const VectorPair<uint8_t> low = vector::deinterleave_chunks<64>(p1, p0);
                    const VectorPair<uint8_t> high = vector::deinterleave_chunks<64>(p3, p2);
                    const VectorPair<uint8_t> b01 = vector::deinterleave_chunks<32>(high.low(), low.low());
                    const VectorPair<uint8_t> b23 = vector::deinterleave_chunks<32>(high.high(), low.high());
                    blocks[4 * g] = pack_native_quad_from_hwc(b01.low());
                    blocks[4 * g + 1] = pack_native_quad_from_hwc(b01.high());
                    blocks[4 * g + 2] = pack_native_quad_from_hwc(b23.low());
                    blocks[4 * g + 3] = pack_native_quad_from_hwc(b23.high());
                }
            }
            return;
        }
        alignas(128) uint8_t scratch[4 * kChannels];
        for (int p = 0; p < 4; p++) {
            uint8_t * dst = scratch + static_cast<size_t>(p) * kChannels;
            if (x0 + p < width) {
                memcpy(dst, hwc_row + static_cast<size_t>(x0 + p) * kChannels, kChannels);
            } else if (padding_codes != nullptr) {
                memcpy(dst, padding_codes, kChannels);
            } else {
                memset(dst, 0, kChannels);
            }
        }
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            alignas(128) uint8_t quad_bytes[128];
            for (int p = 0; p < 4; p++) {
                memcpy(quad_bytes + 32 * p, scratch + static_cast<size_t>(p) * kChannels + 32 * cb, 32);
            }
            blocks[cb] = pack_native_quad_from_hwc(vector::load<uint8_t>(quad_bytes));
        }
    };

    const int total_quads = row_quads_of(width);
    Vector<uint8_t> previous[kChannelBlocks];
    Vector<uint8_t> current[kChannelBlocks];
    for (int cb = 0; cb < kChannelBlocks; cb++) previous[cb] = pad_native[cb];
    if (total_quads > 0) {
        load_quad_blocks(0, current);
    } else {
        for (int cb = 0; cb < kChannelBlocks; cb++) current[cb] = pad_native[cb];
    }

    for (int segment = 0; segment < full_segments; segment++) {
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        for (int q = 0; q < 16; q++) {
            const int quad_index = 16 * segment + q;
            Vector<uint8_t> next[kChannelBlocks];
            if (quad_index + 1 < total_quads) {
                load_quad_blocks(quad_index + 1, next);
            } else {
                for (int cb = 0; cb < kChannelBlocks; cb++) next[cb] = pad_native[cb];
            }
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> cur = current[cb];
                const Vector<uint8_t> prev = previous[cb];
                const Vector<uint8_t> nxt = next[cb];
                segment_base[static_cast<size_t>(cb) * kTileVectors + q] =
                    vector::select(mask0, vector::rotate_right_bytes(prev, 3), vector::rotate_right_bytes(cur, 127));
                segment_base[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + q] = cur;
                const Vector<uint32_t> cur32 = vector::reinterpret<uint32_t>(cur);
                const Vector<uint32_t> nxt32 = vector::reinterpret<uint32_t>(nxt);
                segment_base[kRightOffset + static_cast<size_t>(cb) * kTileVectors + q] =
                    vector::reinterpret<uint8_t>((cur32 >> 8) | (nxt32 << 24));
                previous[cb] = cur;
                current[cb] = nxt;
            }
        }
    }

    if (half_tail) {
        Vector<uint8_t> * tail_base = ring_row + static_cast<size_t>(full_segments) * kSegmentVectors;
        const int tail_quads = (tail_pixels + 3) / 4;
        for (int q = 0; q < 8; q++) {
            const int quad_index = 16 * full_segments + q;
            Vector<uint8_t> next[kChannelBlocks];
            if (q + 1 < tail_quads && quad_index + 1 < total_quads) {
                load_quad_blocks(quad_index + 1, next);
            } else {
                for (int cb = 0; cb < kChannelBlocks; cb++) next[cb] = pad_native[cb];
            }
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> cur = q < tail_quads ? current[cb] : pad_native[cb];
                const Vector<uint8_t> prev = previous[cb];
                const Vector<uint8_t> nxt = next[cb];
                tail_base[static_cast<size_t>(cb) * 8 + q] =
                    vector::select(mask0, vector::rotate_right_bytes(prev, 3), vector::rotate_right_bytes(cur, 127));
                tail_base[static_cast<size_t>(kChannelBlocks + cb) * 8 + q] = cur;
                const Vector<uint32_t> cur32 = vector::reinterpret<uint32_t>(cur);
                const Vector<uint32_t> nxt32 = vector::reinterpret<uint32_t>(nxt);
                tail_base[static_cast<size_t>(2 * kChannelBlocks + cb) * 8 + q] =
                    vector::reinterpret<uint8_t>((cur32 >> 8) | (nxt32 << 24));
                previous[cb] = cur;
                current[cb] = nxt;
            }
        }
    }
}

[[gnu::always_inline]] inline Vector<uint8_t> pool_native_quad(Vector<uint8_t> top0, Vector<uint8_t> top1,
                                                               Vector<uint8_t> bottom0, Vector<uint8_t> bottom1) {
    const Vector<uint8_t> vertical0 = max(top0, bottom0);
    const Vector<uint8_t> vertical1 = max(top1, bottom1);
    const Vector<uint8_t> horizontal0 = max(vertical0, vector::rotate_right_bytes(vertical0, 1));
    const Vector<uint8_t> horizontal1 = max(vertical1, vector::rotate_right_bytes(vertical1, 1));
    const Vector<uint8_t> packed =
        vector::pack_low_halves(vector::reinterpret<uint16_t>(horizontal1), vector::reinterpret<uint16_t>(horizontal0));
    return vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(packed)));
}

[[gnu::always_inline]] inline void pool_native_segment(const Vector<uint8_t> * __restrict top,
                                                       const Vector<uint8_t> * __restrict bottom,
                                                       Vector<uint8_t> * __restrict destination, int pooled_quads) {
    for (int k = 0; k < pooled_quads; k++) {
        destination[k] = pool_native_quad(top[2 * k], top[2 * k + 1], bottom[2 * k], bottom[2 * k + 1]);
    }
}

template <int kChannelBlocks>
[[gnu::always_inline]] inline void unpack_native_quad_to_hwc(const Vector<uint8_t> native_blocks[kChannelBlocks],
                                                             uint8_t * __restrict destination, int valid_pixels) {
    static_assert(kChannelBlocks == 1 || kChannelBlocks == 2 || kChannelBlocks % 4 == 0);
    constexpr int kChannels = 32 * kChannelBlocks;
    Vector<uint8_t> unpacked[kChannelBlocks];
#pragma clang loop unroll(full)
    for (int cb = 0; cb < kChannelBlocks; cb++) {
        unpacked[cb] = tile::int8::unpack_saturated_quad(native_blocks[cb]);
    }
    if (valid_pixels == 4) {
        if constexpr (kChannelBlocks == 1) {
            vector::store_unaligned(destination, unpacked[0]);
        } else if constexpr (kChannelBlocks == 2) {
            const VectorPair<uint8_t> both = vector::interleave_chunks<32>(unpacked[1], unpacked[0]);
            vector::store_unaligned(destination, both.low());
            vector::store_unaligned(destination + 128, both.high());
        } else {
            constexpr int kGroups = kChannelBlocks / 4;
#pragma clang loop unroll(full)
            for (int g = 0; g < kGroups; g++) {
                const VectorPair<uint8_t> p01 = vector::interleave_chunks<32>(unpacked[4 * g + 1], unpacked[4 * g]);
                const VectorPair<uint8_t> p23 = vector::interleave_chunks<32>(unpacked[4 * g + 3], unpacked[4 * g + 2]);
                const VectorPair<uint8_t> low = vector::interleave_chunks<64>(p23.low(), p01.low());
                const VectorPair<uint8_t> high = vector::interleave_chunks<64>(p23.high(), p01.high());
                vector::store_unaligned(destination + 128 * g, low.low());
                vector::store_unaligned(destination + kChannels + 128 * g, low.high());
                vector::store_unaligned(destination + 2 * kChannels + 128 * g, high.low());
                vector::store_unaligned(destination + 3 * kChannels + 128 * g, high.high());
            }
        }
        return;
    }
    alignas(128) uint8_t bytes[kChannelBlocks][128];
    for (int cb = 0; cb < kChannelBlocks; cb++) vector::store(bytes[cb], unpacked[cb]);
    for (int p = 0; p < valid_pixels; p++) {
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            memcpy(destination + static_cast<size_t>(p) * kChannels + 32 * cb, bytes[cb] + 32 * p, 32);
        }
    }
}

template <int kChannelBlocks>
[[gnu::noinline]] inline void unpack_native_segment_to_hwc(const Vector<uint8_t> * __restrict tiles,
                                                           size_t block_stride_vectors, int first_quad,
                                                           int valid_pixels, uint8_t * __restrict destination) {
    constexpr int kChannels = 32 * kChannelBlocks;
    const int quads = (valid_pixels + 3) / 4;
    for (int q = 0; q < quads; q++) {
        Vector<uint8_t> blocks[kChannelBlocks];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            blocks[cb] = tiles[static_cast<size_t>(cb) * block_stride_vectors + first_quad + q];
        }
        const int count = valid_pixels - 4 * q < 4 ? valid_pixels - 4 * q : 4;
        unpack_native_quad_to_hwc<kChannelBlocks>(blocks, destination + static_cast<size_t>(4 * q) * kChannels, count);
    }
}

[[gnu::always_inline]] inline void copy_vectors_4(Vector<uint8_t> * __restrict dst,
                                                  const Vector<uint8_t> * __restrict src) {
    const Vector<uint8_t> v0 = src[0];
    const Vector<uint8_t> v1 = src[1];
    const Vector<uint8_t> v2 = src[2];
    const Vector<uint8_t> v3 = src[3];
    dst[0] = v0;
    dst[1] = v1;
    dst[2] = v2;
    dst[3] = v3;
}

[[gnu::always_inline]] inline void copy_vectors_8(Vector<uint8_t> * __restrict dst,
                                                  const Vector<uint8_t> * __restrict src) {
    copy_vectors_4(dst, src);
    copy_vectors_4(dst + 4, src + 4);
}

[[gnu::always_inline]] inline void copy_vectors_12(Vector<uint8_t> * __restrict dst,
                                                   const Vector<uint8_t> * __restrict src) {
    copy_vectors_4(dst, src);
    copy_vectors_4(dst + 4, src + 4);
    copy_vectors_4(dst + 8, src + 8);
}

template <int kChannelBlocks, int kRingRows, bool kHasPadding = false>
inline void pack_half_tail_pair(const Vector<uint8_t> * __restrict ring_base, size_t row_vectors,
                                size_t tail_offset_vectors, int height, int pair,
                                Vector<uint8_t> * __restrict destination, const uint8_t * padding_codes = nullptr) {
    constexpr int kTapsPerRow = 3 * kChannelBlocks;
    const auto ring_index = [](int row) -> size_t {
        if constexpr ((kRingRows & (kRingRows - 1)) == 0)
            return static_cast<size_t>(row & (kRingRows - 1));
        else
            return static_cast<size_t>(static_cast<unsigned>(row) % static_cast<unsigned>(kRingRows));
    };
    const int y0 = 2 * pair;
    for (int dy = 0; dy < 3; dy++) {
        const int row_top = y0 + dy - 1;
        const int row_bottom = y0 + dy;
        const Vector<uint8_t> * top_tail = row_top >= 0 && row_top < height
                                               ? ring_base + ring_index(row_top) * row_vectors + tail_offset_vectors
                                               : nullptr;
        const Vector<uint8_t> * bottom_tail =
            row_bottom >= 0 && row_bottom < height
                ? ring_base + ring_index(row_bottom) * row_vectors + tail_offset_vectors
                : nullptr;
        Vector<uint8_t> * row_out = destination + static_cast<size_t>(dy * kTapsPerRow) * kTileVectors;
        if (top_tail != nullptr && bottom_tail != nullptr) {
            for (int tap = 0; tap < kTapsPerRow; tap++) {
                Vector<uint8_t> * tile_out = row_out + static_cast<size_t>(tap) * kTileVectors;
                copy_vectors_8(tile_out, top_tail + static_cast<size_t>(tap) * 8);
                copy_vectors_8(tile_out + 8, bottom_tail + static_cast<size_t>(tap) * 8);
            }
        } else if constexpr (!kHasPadding) {
            const Vector<uint8_t> zero = Vector<uint8_t>::zero();
            for (int tap = 0; tap < kTapsPerRow; tap++) {
                Vector<uint8_t> * tile_out = row_out + static_cast<size_t>(tap) * kTileVectors;
                if (top_tail != nullptr) {
                    copy_vectors_8(tile_out, top_tail + static_cast<size_t>(tap) * 8);
                } else {
                    for (int q = 0; q < 8; q++) tile_out[q] = zero;
                }
                if (bottom_tail != nullptr) {
                    copy_vectors_8(tile_out + 8, bottom_tail + static_cast<size_t>(tap) * 8);
                } else {
                    for (int q = 0; q < 8; q++) tile_out[8 + q] = zero;
                }
            }
        } else {
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> pad =
                    padding_codes != nullptr ? native_padding_vector(padding_codes + 32 * cb) : Vector<uint8_t>::zero();
                for (int dx = 0; dx < 3; dx++) {
                    const int tap = dx * kChannelBlocks + cb;
                    Vector<uint8_t> * tile_out = row_out + static_cast<size_t>(tap) * kTileVectors;
                    if (top_tail != nullptr) {
                        copy_vectors_8(tile_out, top_tail + static_cast<size_t>(tap) * 8);
                    } else {
                        for (int q = 0; q < 8; q++) tile_out[q] = pad;
                    }
                    if (bottom_tail != nullptr) {
                        copy_vectors_8(tile_out + 8, bottom_tail + static_cast<size_t>(tap) * 8);
                    } else {
                        for (int q = 0; q < 8; q++) tile_out[8 + q] = pad;
                    }
                }
            }
        }
    }
}

template <int kChannelBlocks, int kRingRows, bool kHasPadding = false>
inline void pack_three_quarter_tail_quad(const Vector<uint8_t> * __restrict ring_base, size_t row_vectors,
                                         size_t tail_offset_vectors, int height, int unit,
                                         Vector<uint8_t> * __restrict destination,
                                         const uint8_t * padding_codes = nullptr) {
    constexpr int kTapsPerRow = 3 * kChannelBlocks;
    constexpr int kKTiles = 9 * kChannelBlocks;
    constexpr size_t kTileGroupVectors = static_cast<size_t>(kKTiles) * kTileVectors;
    const auto ring_index = [](int row) -> size_t {
        if constexpr ((kRingRows & (kRingRows - 1)) == 0)
            return static_cast<size_t>(row & (kRingRows - 1));
        else
            return static_cast<size_t>(static_cast<unsigned>(row) % static_cast<unsigned>(kRingRows));
    };
    const int y0 = 4 * unit;
    if (y0 > 0 && y0 + 4 < height) [[likely]] {
        const Vector<uint8_t> * rows[6];
        for (int i = 0; i < 6; ++i) {
            rows[i] = ring_base + ring_index(y0 + i - 1) * row_vectors + tail_offset_vectors;
        }
        for (int dy = 0; dy < 3; ++dy) {
            const Vector<uint8_t> * r0 = rows[dy];
            const Vector<uint8_t> * r1 = rows[dy + 1];
            const Vector<uint8_t> * r2 = rows[dy + 2];
            const Vector<uint8_t> * r3 = rows[dy + 3];
            for (int tap = 0; tap < kTapsPerRow; ++tap) {
                const size_t kt_offset = static_cast<size_t>(dy * kTapsPerRow + tap) * kTileVectors;
                Vector<uint8_t> * t0 = destination + kt_offset;
                Vector<uint8_t> * t1 = t0 + kTileGroupVectors;
                Vector<uint8_t> * t2 = t1 + kTileGroupVectors;
                const size_t tap_offset = static_cast<size_t>(tap) * 12;
                copy_vectors_12(t0, r0 + tap_offset);
                copy_vectors_4(t0 + 12, r1 + tap_offset);
                copy_vectors_8(t1, r1 + tap_offset + 4);
                copy_vectors_8(t1 + 8, r2 + tap_offset);
                copy_vectors_4(t2, r2 + tap_offset + 8);
                copy_vectors_12(t2 + 4, r3 + tap_offset);
            }
        }
        return;
    }
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    Vector<uint8_t> pad_vecs[kChannelBlocks];
    if constexpr (kHasPadding) {
        for (int cb = 0; cb < kChannelBlocks; ++cb) {
            pad_vecs[cb] =
                padding_codes != nullptr ? native_padding_vector(padding_codes + 32 * cb) : Vector<uint8_t>::zero();
        }
    }
    const Vector<uint8_t> * rows[6];
    for (int i = 0; i < 6; ++i) {
        const int sy = y0 + i - 1;
        rows[i] = sy >= 0 && sy < height ? ring_base + ring_index(sy) * row_vectors + tail_offset_vectors : nullptr;
    }
    for (int dy = 0; dy < 3; ++dy) {
        const Vector<uint8_t> * r0 = rows[dy];
        const Vector<uint8_t> * r1 = rows[dy + 1];
        const Vector<uint8_t> * r2 = rows[dy + 2];
        const Vector<uint8_t> * r3 = rows[dy + 3];
        for (int tap = 0; tap < kTapsPerRow; ++tap) {
            const Vector<uint8_t> fill = kHasPadding ? pad_vecs[tap % kChannelBlocks] : zero;
            const size_t kt_offset = static_cast<size_t>(dy * kTapsPerRow + tap) * kTileVectors;
            Vector<uint8_t> * t0 = destination + kt_offset;
            Vector<uint8_t> * t1 = t0 + kTileGroupVectors;
            Vector<uint8_t> * t2 = t1 + kTileGroupVectors;
            const size_t tap_offset = static_cast<size_t>(tap) * 12;
            if (r0 != nullptr) {
                copy_vectors_12(t0, r0 + tap_offset);
            } else {
                for (int q = 0; q < 12; ++q) t0[q] = fill;
            }
            if (r1 != nullptr) {
                copy_vectors_4(t0 + 12, r1 + tap_offset);
                copy_vectors_8(t1, r1 + tap_offset + 4);
            } else {
                for (int q = 0; q < 4; ++q) t0[12 + q] = fill;
                for (int q = 0; q < 8; ++q) t1[q] = fill;
            }
            if (r2 != nullptr) {
                copy_vectors_8(t1 + 8, r2 + tap_offset);
                copy_vectors_4(t2, r2 + tap_offset + 8);
            } else {
                for (int q = 0; q < 8; ++q) t1[8 + q] = fill;
                for (int q = 0; q < 4; ++q) t2[q] = fill;
            }
            if (r3 != nullptr) {
                copy_vectors_12(t2 + 4, r3 + tap_offset);
            } else {
                for (int q = 0; q < 12; ++q) t2[4 + q] = fill;
            }
        }
    }
}

[[gnu::always_inline]] inline int divide_by_recip(int value, int divisor, uint32_t recip) {
    if (divisor <= 1) return value;
    if (recip == 0) return value / divisor;
    const uint32_t u = static_cast<uint32_t>(value);
    const uint32_t d = static_cast<uint32_t>(divisor);
    const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(u) * recip) >> 32);
    return static_cast<int>(u - q * d >= d ? q + 1 : q);
}

template <int kChannelBlocks>
[[gnu::noinline]] inline void build_raster_tile_activations(const Vector<uint8_t> * __restrict input, int height,
                                                            int width, int row_quads, int plane_quads, int row_mask,
                                                            int tile_index, Vector<uint8_t> * __restrict activations,
                                                            uint32_t row_quads_recip = 0) {
    constexpr int kKTiles = 9 * kChannelBlocks;
    const int tail_bytes = width & 3;
    const int total_quads = height * row_quads;

    int quad_offset = 0;
    int global_quad = 16 * tile_index;
    int y = divide_by_recip(global_quad, row_quads, row_quads_recip);
    int qx = global_quad - y * row_quads;

    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Vector<uint8_t> pattern0 = {Q6_V_vsplat_R(0x03020100)};
    const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
    const Vector<uint32_t> tail_mask = tail_word_mask(tail_bytes == 0 ? 4 : tail_bytes);

    while (quad_offset < 16) {
        if (global_quad >= total_quads) {
            for (int kt = 0; kt < kKTiles; kt++) {
                Vector<uint8_t> * tile_base = activations + static_cast<size_t>(kt) * kTileVectors;
                for (int u = quad_offset; u < 16; u++) tile_base[u] = zero;
            }
            return;
        }
        const int run = row_quads - qx < 16 - quad_offset ? row_quads - qx : 16 - quad_offset;
        const bool ends_at_row = qx + run == row_quads;
        for (int dy = 0; dy < 3; dy++) {
            const int row = y + dy - 1;
            if (row < 0 || row >= height) {
                for (int dx = 0; dx < 3; dx++) {
                    for (int cb = 0; cb < kChannelBlocks; cb++) {
                        Vector<uint8_t> * tile_base =
                            activations + static_cast<size_t>((3 * dy + dx) * kChannelBlocks + cb) * kTileVectors;
                        for (int i = 0; i < run; i++) tile_base[quad_offset + i] = zero;
                    }
                }
                continue;
            }
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> * source_row =
                    input + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row & row_mask) * row_quads;
                Vector<uint8_t> * out_left =
                    activations + static_cast<size_t>(3 * dy * kChannelBlocks + cb) * kTileVectors + quad_offset;
                Vector<uint8_t> * out_center = out_left + kChannelBlocks * kTileVectors;
                Vector<uint8_t> * out_right = out_center + kChannelBlocks * kTileVectors;

                if (tail_bytes == 0) {
                    const int even = run & ~1;
                    if (even >= 4) {
                        const Vector<uint8_t> left_border = qx > 0 ? source_row[qx - 1] : zero;
                        const Vector<uint8_t> right_border =
                            (even < run || !ends_at_row) ? source_row[qx + even] : zero;
                        shift_quads_all_taps_even(source_row + qx, left_border, right_border, pattern0, zero, out_left,
                                                  out_center, out_right, even);
                        if (run & 1) {
                            const int i = even;
                            const Vector<uint8_t> prev = source_row[qx + i - 1];
                            const Vector<uint8_t> curr = source_row[qx + i];
                            const Vector<uint8_t> next = ends_at_row ? zero : source_row[qx + i + 1];
                            out_left[i] = vector::select(mask0, vector::rotate_right_bytes(prev, 3),
                                                         vector::rotate_right_bytes(curr, 127));
                            out_center[i] = curr;
                            out_right[i] = {Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(curr.bits, 8), next.bits, 24)};
                        }
                        continue;
                    }
                    Vector<uint8_t> previous = qx > 0 ? source_row[qx - 1] : zero;
                    Vector<uint8_t> current = source_row[qx];
                    for (int i = 0; i < run; i++) {
                        const Vector<uint8_t> next = (i + 1 == run && ends_at_row) ? zero : source_row[qx + i + 1];
                        out_left[i] = vector::select(mask0, vector::rotate_right_bytes(previous, 3),
                                                     vector::rotate_right_bytes(current, 127));
                        out_center[i] = current;
                        out_right[i] = {Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(current.bits, 8), next.bits, 24)};
                        previous = current;
                        current = next;
                    }
                    continue;
                }
                Vector<uint8_t> previous = qx > 0 ? source_row[qx - 1] : zero;
                Vector<uint8_t> current = source_row[qx];
                if (qx == row_quads - 1) {
                    current = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(current) & tail_mask);
                }
                const int inner_end = ends_at_row ? run - 1 : run;
                for (int i = 0; i < inner_end; i++) {
                    Vector<uint8_t> next = source_row[qx + i + 1];
                    if (qx + i + 1 == row_quads - 1) {
                        next = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(next) & tail_mask);
                    }
                    out_left[i] = vector::select(mask0, vector::rotate_right_bytes(previous, 3),
                                                 vector::rotate_right_bytes(current, 127));
                    out_center[i] = current;
                    out_right[i] = {Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(current.bits, 8), next.bits, 24)};
                    previous = current;
                    current = next;
                }
                if (ends_at_row) {
                    const int i = run - 1;
                    out_left[i] = vector::select(mask0, vector::rotate_right_bytes(previous, 3),
                                                 vector::rotate_right_bytes(current, 127));
                    out_center[i] = current;
                    const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
                    out_right[i] = vector::reinterpret<uint8_t>(current32 >> 8);
                }
            }
        }
        quad_offset += run;
        global_quad += run;
        qx = 0;
        y++;
    }
}

template <int kChannelBlocks>
inline void gather_pointwise_tile_activations(const Vector<uint8_t> * __restrict input, int plane_quads, int tile_index,
                                              Vector<uint8_t> * __restrict activations) {
    const int base_quad = 16 * tile_index;
    for (int cb = 0; cb < kChannelBlocks; cb++) {
        const Vector<uint8_t> * source = input + static_cast<size_t>(cb) * plane_quads + base_quad;
        Vector<uint8_t> * destination = activations + static_cast<size_t>(cb) * kTileVectors;
#pragma clang loop unroll(full)
        for (int q = 0; q < 16; q++) destination[q] = source[q];
    }
}

template <int kChannelBlocks>
[[gnu::noinline]] inline void unpack_raster_tile_to_hwc(const Vector<uint8_t> * __restrict tile_blocks,
                                                        uint8_t * __restrict hwc_output, int height, int width,
                                                        int row_quads, int tile_index, uint32_t row_quads_recip = 0) {
    constexpr int kChannels = 32 * kChannelBlocks;
    const int total_quads = height * row_quads;
    const int base_quad = 16 * tile_index;
    const int quads = total_quads - base_quad < 16 ? total_quads - base_quad : 16;
    if (quads <= 0) return;
    int y = divide_by_recip(base_quad, row_quads, row_quads_recip);
    int qx = base_quad - y * row_quads;
    for (int q = 0; q < quads; q++) {
        const int x0 = 4 * qx;
        const int valid = width - x0 < 4 ? width - x0 : 4;
        Vector<uint8_t> blocks[kChannelBlocks];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < kChannelBlocks; cb++)
            blocks[cb] = tile_blocks[static_cast<size_t>(cb) * kTileVectors + q];
        unpack_native_quad_to_hwc<kChannelBlocks>(blocks, hwc_output + static_cast<size_t>(y * width + x0) * kChannels,
                                                  valid);
        if (++qx == row_quads) {
            qx = 0;
            y++;
        }
    }
}

template <int kOutBlocks>
[[gnu::noinline]] inline void write_fp32_tile(const Vector<uint8_t> * __restrict sums,
                                              const Vector<float> * __restrict constants, float * __restrict output,
                                              int height, int width, int row_quads, int unit,
                                              uint32_t row_quads_recip = 0) {
    constexpr int kOutChannels = 32 * kOutBlocks;
    const int total_quads = height * row_quads;
    const int base_quad = 16 * unit;
    const int quads = total_quads - base_quad < 16 ? total_quads - base_quad : 16;
    if (quads <= 0) return;
    int y = divide_by_recip(base_quad, row_quads, row_quads_recip);
    int qx = base_quad - y * row_quads;
    Vector<float> scales[kOutBlocks];
    Vector<float> biases[kOutBlocks];
#pragma clang loop unroll(full)
    for (int cb = 0; cb < kOutBlocks; cb++) {
        scales[cb] = constants[2 * cb];
        biases[cb] = constants[2 * cb + 1];
    }

    for (int q = 0; q < quads; q++) {
        const int x0 = 4 * qx;
        const int valid = width - x0 < 4 ? width - x0 : 4;
        float * pixel_rows = output + static_cast<size_t>(y * width + x0) * kOutChannels;
        for (int cb = 0; cb < kOutBlocks; cb++) {
            Vector<float> rows[4];
            tile::int8::quad_sums(sums + static_cast<size_t>(cb) * 4 * kTileVectors, q, rows);
            const Vector<float> scale = scales[cb];
            const Vector<float> bias = biases[cb];
            if (valid == 4) {
                vector::store(pixel_rows + 32 * cb, rows[0] * scale + bias);
                vector::store(pixel_rows + kOutChannels + 32 * cb, rows[1] * scale + bias);
                vector::store(pixel_rows + 2 * kOutChannels + 32 * cb, rows[2] * scale + bias);
                vector::store(pixel_rows + 3 * kOutChannels + 32 * cb, rows[3] * scale + bias);
            } else {
                if (valid > 0) vector::store(pixel_rows + 32 * cb, rows[0] * scale + bias);
                if (valid > 1) vector::store(pixel_rows + kOutChannels + 32 * cb, rows[1] * scale + bias);
                if (valid > 2) vector::store(pixel_rows + 2 * kOutChannels + 32 * cb, rows[2] * scale + bias);
            }
        }
        if (++qx == row_quads) {
            qx = 0;
            y++;
        }
    }
}

template <int kChannelBlocks>
inline void extract_native_cell(const Vector<uint8_t> * __restrict native_map, int width, int row_quads,
                                int plane_quads, int cell_index, Vector<uint8_t> * __restrict destination) {
    static_assert(kChannelBlocks % 4 == 0);
    const int y = cell_index / width;
    const int x = cell_index - y * width;
    const int quad_index = y * row_quads + (x >> 2);
    const int rotation = (x & 3) * 32;
#pragma clang loop unroll(full)
    for (int group = 0; group < kChannelBlocks / 4; group++) {
        Vector<uint8_t> slices[4];
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            const int cb = 4 * group + i;
            const Vector<uint8_t> unpacked =
                tile::int8::unpack_saturated_quad(native_map[static_cast<size_t>(cb) * plane_quads + quad_index]);
            slices[i] = vector::rotate_right_bytes(unpacked, rotation);
        }
        const Vector<uint8_t> pair01 = vector::interleave_chunks<32>(slices[1], slices[0]).low();
        const Vector<uint8_t> pair23 = vector::interleave_chunks<32>(slices[3], slices[2]).low();
        destination[group] = vector::interleave_chunks<64>(pair23, pair01).low();
    }
}

template <int kBlocks>
inline void encode_saturated_output_blocks(const Vector<float> (&m)[kBlocks], const Vector<float> (&b)[kBlocks],
                                           uint8_t * __restrict dst) {
    static_assert(kBlocks >= 1);
    Vector<uint32_t> bits[kBlocks];
    Vector<float> eff[kBlocks];
    Vector<float> eff_safe[kBlocks];
    Vector<float> inv[kBlocks];
    const Vector<float> scale_to_f16 = Vector<float>::splat(512.0f);
    const Vector<float> inv_512 = Vector<float>::splat(1.0f / 512.0f);
    const Vector<float> zero_f = Vector<float>::zero();
    const Vector<float> one_f = Vector<float>::splat(1.0f);
#pragma clang loop unroll(full)
    for (int p = 0; p < kBlocks / 2; p++) {
        const Vector<_Float16> h = to_float16(m[2 * p] * scale_to_f16, m[2 * p + 1] * scale_to_f16);
        const VectorPair<uint32_t> ubits = vector::widen(vector::reinterpret<uint16_t>(h));
        const VectorPair<float> fvals = to_float32(h);
        bits[2 * p] = ubits.low();
        bits[2 * p + 1] = ubits.high();
        eff[2 * p] = fvals.low() * inv_512;
        eff[2 * p + 1] = fvals.high() * inv_512;
    }
    if constexpr (kBlocks % 2 != 0) {
        const Vector<_Float16> h = to_float16(m[kBlocks - 1] * scale_to_f16, zero_f);
        bits[kBlocks - 1] = vector::widen(vector::reinterpret<uint16_t>(h)).low();
        eff[kBlocks - 1] = to_float32(h).low() * inv_512;
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < kBlocks; i++) {
        eff_safe[i] = vector::select(eff[i] > zero_f, eff[i], one_f);
    }
    vector::reciprocal_batch<kBlocks>(eff_safe, inv);
    const Vector<int32_t> zero_i32 = Vector<int32_t>::zero();
    const Vector<int32_t> exp_limit = Vector<int32_t>::splat(20);
    const Vector<int32_t> exp_bias = Vector<int32_t>::splat(146);
    const Vector<float> neg_half = Vector<float>::splat(-0.5f);
    const Vector<float> pos_half = Vector<float>::splat(0.5f);
    auto * out = vector::vectors(dst);
#pragma clang loop unroll(full)
    for (int i = 0; i < kBlocks; i++) {
        const Vector<int32_t> zp = truncate_to_int32(min(max(b[i], 0.0f), 255.0f));
        const Vector<float> raw_delta = (b[i] - to_float(zp)) * inv[i];
        const Vector<float> delta = vector::select(eff[i] > zero_f, min(max(raw_delta, -2e9f), 2e9f), zero_f);
        const Vector<float> half = vector::select(vector::sign_bit_set(delta), neg_half, pos_half);
        Vector<int32_t> rounded = truncate_to_int32(delta + half);
        const Vector<int32_t> exp = vector::reinterpret<int32_t>((bits[i] >> 10) & 31u);
        const Mask small = (exp > zero_i32) & (exp_limit > exp);
        const Vector<int32_t> step = truncate_to_int32(vector::reinterpret<float>((exp_bias - exp) << 23));
        rounded = rounded + vector::select(small, step, zero_i32);
        out[2 * i] = vector::reinterpret<uint8_t>((vector::reinterpret<uint32_t>(zp) << 23) | bits[i]);
        out[2 * i + 1] = vector::reinterpret<uint8_t>(rounded);
    }
}

[[gnu::always_inline]] inline void multiply_single_tile_stream(const uint8_t * activations, const uint8_t * weights,
                                                               const uint8_t * bias, uint8_t * destination, int tiles) {
    tile::load_output_block(bias);
    const int pairs = tiles >> 1;
    if (pairs > 0) {
        const uint8_t * a = activations;
        uint8_t * d = destination;
        const uint32_t act_range = kTileBytes - 1;
        const uint32_t weight_range = kWeightTileBytes - 1;
        const uint32_t zero = 0;
        asm volatile(
            "loop0(1f, %[pairs])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a] = add(%[a], #2048)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a] = add(%[a], #2048)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " mxmem(%[d], %[z]):after:sat.ub = acc\n"
            " %[d] = add(%[d], #2048)\n"
            "}\n"
            "{\n"
            " mxmem(%[d], %[z]):after:sat.ub = acc\n"
            " %[d] = add(%[d], #2048)\n"
            "}:endloop0\n"
            : [a] "+&r"(a), [d] "+&r"(d)
            : [w] "r"(weights), [ar] "r"(act_range), [wr] "r"(weight_range), [z] "r"(zero), [pairs] "r"(pairs)
            : "lc0", "sa0", "memory");
    }
    if (tiles & 1) {
        const size_t last = static_cast<size_t>(2 * pairs) * kTileBytes;
        tile::multiply_uint8_int8_packed(activations + last, kTileBytes - 1, weights, kWeightTileBytes - 1);
        tile::store_uint8_saturated(destination + last);
    }
}

template <int kRowTiles>
[[gnu::always_inline]] inline void convolve_3row_single_column_body(const uint8_t * top_row, const uint8_t * mid_row,
                                                                    const uint8_t * bot_row, size_t top_step,
                                                                    size_t bot_step, const uint8_t * weights,
                                                                    uint8_t * destination, int pairs) {
    static_assert(kRowTiles >= 1 && kRowTiles <= 1023);
    constexpr size_t kRowBytes = static_cast<size_t>(kRowTiles) * kTileBytes;
    const uint32_t act_range = kTileBytes - 1;
    const uint32_t weight_range = kWeightTileBytes - 1;
    const uint32_t zero = 0;
    const uint8_t * top = top_row;
    const uint8_t * mid = mid_row;
    const uint8_t * bot = bot_row;
    uint8_t * dst = destination;
    if constexpr (kRowTiles == 1) {
        const uint8_t * w0 = weights;
        const uint8_t * w1 = weights + kWeightTileBytes;
        const uint8_t * w2 = weights + 2 * kWeightTileBytes;
        asm volatile(
            "loop0(1f, %[pairs])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[top], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[top] = add(%[top], %[tstep])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[top], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[top] = add(%[top], %[tstep])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[mid], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[mid] = add(%[mid], #2048)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[mid], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[mid] = add(%[mid], #2048)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[bot], %[ar]):deep\n"
            " weight.b = mxmem(%[w2], %[wr])\n"
            " %[bot] = add(%[bot], %[bstep])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[bot], %[ar]):deep\n"
            " weight.b = mxmem(%[w2], %[wr])\n"
            " %[bot] = add(%[bot], %[bstep])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " mxmem(%[dst], %[z]):after:sat.ub = acc\n"
            " %[dst] = add(%[dst], #2048)\n"
            "}\n"
            "{\n"
            " mxmem(%[dst], %[z]):after:sat.ub = acc\n"
            " %[dst] = add(%[dst], #2048)\n"
            "}:endloop0\n"
            : [top] "+&r"(top), [mid] "+&r"(mid), [bot] "+&r"(bot), [dst] "+&r"(dst)
            : [w0] "r"(w0), [w1] "r"(w1), [w2] "r"(w2), [tstep] "r"(top_step), [bstep] "r"(bot_step),
              [ar] "r"(act_range), [wr] "r"(weight_range), [z] "r"(zero), [pairs] "r"(pairs)
            : "lc0", "sa0", "memory");
        return;
    }
    const uint8_t * w = weights;
    const uint8_t * a0;
    const uint8_t * a1;
    asm volatile(
        "loop1(0f, %[pairs])\n"
        "0:\n"
        "{\n"
        " %[a0] = %[top]\n"
        " %[a1] = add(%[top], %[tstep])\n"
        "}\n"
        "{\n"
        " %[top] = add(%[a1], %[tstep])\n"
        " loop0(1f, #%[rt])\n"
        "}\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a0], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a0] = add(%[a0], #2048)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a1] = add(%[a1], #2048)\n"
        " %[w] = add(%[w], #1024)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " %[a0] = %[mid]\n"
        " %[a1] = add(%[mid], %[mstep])\n"
        "}\n"
        "{\n"
        " %[mid] = add(%[a1], %[mstep])\n"
        " loop0(2f, #%[rt])\n"
        "}\n"
        "2:\n"
        "{\n"
        " activation.ub = mxmem(%[a0], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a0] = add(%[a0], #2048)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a1] = add(%[a1], #2048)\n"
        " %[w] = add(%[w], #1024)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " %[a0] = %[bot]\n"
        " %[a1] = add(%[bot], %[bstep])\n"
        "}\n"
        "{\n"
        " %[bot] = add(%[a1], %[bstep])\n"
        " loop0(3f, #%[rt])\n"
        "}\n"
        "3:\n"
        "{\n"
        " activation.ub = mxmem(%[a0], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a0] = add(%[a0], #2048)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a1] = add(%[a1], #2048)\n"
        " %[w] = add(%[w], #1024)\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " mxmem(%[dst], %[z]):after:sat.ub = acc\n"
        " %[w] = %[wb]\n"
        " %[dst] = add(%[dst], #2048)\n"
        "}\n"
        "{\n"
        " mxmem(%[dst], %[z]):after:sat.ub = acc\n"
        " %[dst] = add(%[dst], #2048)\n"
        "}:endloop1\n"
        : [top] "+&r"(top), [mid] "+&r"(mid), [bot] "+&r"(bot), [w] "+&r"(w), [dst] "+&r"(dst), [a0] "=&r"(a0),
          [a1] "=&r"(a1)
        : [wb] "r"(weights), [tstep] "r"(top_step), [mstep] "r"(kRowBytes), [bstep] "r"(bot_step), [ar] "r"(act_range),
          [wr] "r"(weight_range), [z] "r"(zero), [pairs] "r"(pairs), [rt] "i"(kRowTiles)
        : "lc0", "sa0", "lc1", "sa1", "memory");
}

template <int kRowTiles>
[[gnu::always_inline]] inline void convolve_3row_single_column_tail_pair(const uint8_t * top0, const uint8_t * mid0,
                                                                         const uint8_t * bot0, const uint8_t * top1,
                                                                         const uint8_t * mid1, const uint8_t * bot1,
                                                                         const uint8_t * weights, uint8_t * dst0,
                                                                         uint8_t * dst1) {
    accumulate_packed_single_pair_tiles<kRowTiles>(top0, top1, weights);
    accumulate_packed_single_pair_tiles<kRowTiles>(mid0, mid1,
                                                   weights + static_cast<size_t>(kRowTiles) * kWeightTileBytes);
    accumulate_packed_single_pair_tiles<kRowTiles>(bot0, bot1,
                                                   weights + static_cast<size_t>(2 * kRowTiles) * kWeightTileBytes);
    tile::store_uint8_saturated(dst0);
    tile::store_uint8_saturated(dst1);
}

template <int kRowTiles>
[[gnu::always_inline]] inline void convolve_3row_single_column_tail_single(const uint8_t * top, const uint8_t * mid,
                                                                           const uint8_t * bot, const uint8_t * weights,
                                                                           uint8_t * dst) {
    constexpr int kPerLoad = tile::tiles_per_load(kRowTiles);
    const uint8_t * rows[3] = {top, mid, bot};
#pragma clang loop unroll(full)
    for (int r = 0; r < 3; r++) {
        const uint8_t * rw = weights + static_cast<size_t>(r * kRowTiles) * kWeightTileBytes;
        for (int first = 0; first < kRowTiles; first += kPerLoad) {
            const int count = kRowTiles - first < kPerLoad ? kRowTiles - first : kPerLoad;
            tile::multiply_uint8_int8_packed(rows[r] + static_cast<size_t>(first) * kTileBytes,
                                             static_cast<uint32_t>(count) * kTileBytes - 1,
                                             rw + static_cast<size_t>(first) * kWeightTileBytes,
                                             static_cast<uint32_t>(count) * kWeightTileBytes - 1);
        }
    }
    tile::store_uint8_saturated(dst);
}

[[gnu::noinline]] inline Vector<uint8_t> load_row_chunk_small(const uint8_t * row, int offset, int width,
                                                              Vector<uint8_t> zero) {
    if (offset >= width) return zero;
    const int rem = width - offset;
    alignas(128) uint8_t buf[128]{};
    memcpy(buf, row + offset, static_cast<size_t>(rem < 128 ? rem : 128));
    return vector::load<uint8_t>(buf);
}

[[gnu::always_inline]] inline Vector<uint8_t> load_row_chunk_ge128(const uint8_t * row, int offset, int width,
                                                                   Vector<uint8_t> zero) {
    if (offset >= width) return zero;
    const int rem = width - offset;
    if (rem >= 128) return vector::load_unaligned<uint8_t>(row + offset);
    return vector::slide_down(zero, vector::load_unaligned<uint8_t>(row + width - 128), 128 - rem);
}

[[gnu::always_inline]] inline void finish_16ch_tile(VectorPair<uint8_t> w0, VectorPair<uint8_t> w1,
                                                    VectorPair<uint8_t> w2, VectorPair<uint8_t> w3,
                                                    Vector<uint8_t> * __restrict dst) {
    const auto emit_half = [&] [[gnu::always_inline]] (Vector<uint8_t> a, Vector<uint8_t> b, Vector<uint8_t> c,
                                                       Vector<uint8_t> d, Vector<uint8_t> * __restrict out) {
        const VectorPair<uint8_t> lo01 = vector::interleave_chunks<16>(b, a);
        const VectorPair<uint8_t> hi23 = vector::interleave_chunks<16>(d, c);
        const VectorPair<uint8_t> q03 = vector::interleave_chunks<32>(hi23.low(), lo01.low());
        const VectorPair<uint8_t> q47 = vector::interleave_chunks<32>(hi23.high(), lo01.high());
        out[0] = q03.low();
        out[1] = vector::rotate_right_bytes(q03.low(), 64);
        out[2] = q03.high();
        out[3] = vector::rotate_right_bytes(q03.high(), 64);
        out[4] = q47.low();
        out[5] = vector::rotate_right_bytes(q47.low(), 64);
        out[6] = q47.high();
        out[7] = vector::rotate_right_bytes(q47.high(), 64);
    };
    emit_half(w0.low(), w1.low(), w2.low(), w3.low(), dst);
    emit_half(w0.high(), w1.high(), w2.high(), w3.high(), dst + 8);
}

template <bool kGe128>
[[gnu::always_inline]] inline void load_s2_row_taps(const uint8_t * row, int x, int width, Vector<uint8_t> zero,
                                                    VectorPair<uint8_t> & words, Vector<uint8_t> & t4) {
    if (row == nullptr) {
        words = vector::make_pair(zero, zero);
        t4 = zero;
        return;
    }
    const Vector<uint8_t> cur =
        kGe128 ? load_row_chunk_ge128(row, x, width, zero) : load_row_chunk_small(row, x, width, zero);
    Vector<uint8_t> lm2;
    Vector<uint8_t> rp2;
    if constexpr (kGe128) {
        if (x == 0) {
            lm2 = vector::slide_up(cur, zero, 2);
        } else if (x + 126 <= width) {
            lm2 = vector::load_unaligned<uint8_t>(row + x - 2);
        } else {
            lm2 = vector::slide_up(cur, vector::load_unaligned<uint8_t>(row + x - 128), 2);
        }
        if (x + 130 <= width) {
            rp2 = vector::load_unaligned<uint8_t>(row + x + 2);
        } else if (x + 128 < width) {
            rp2 = vector::slide_down(load_row_chunk_ge128(row, x + 128, width, zero), cur, 2);
        } else {
            rp2 = vector::slide_down(zero, cur, 2);
        }
    } else {
        lm2 = vector::slide_up(cur, zero, 2);
        rp2 = vector::slide_down(zero, cur, 2);
    }
    const Vector<uint8_t> dm = vector::deinterleave_halves(lm2);
    const Vector<uint8_t> dc = vector::deinterleave_halves(cur);
    const VectorPair<uint8_t> t = vector::interleave_chunks<4>(dc, dm);
    words = vector::interleave_chunks<4>(t.high(), t.low());
    t4 = vector::deinterleave_halves(rp2);
}

template <bool kGe128>
[[gnu::noinline]] inline void pack_single_channel_s2_4rows_impl(const uint8_t * image, int height, int width,
                                                                int stride, int y0,
                                                                Vector<uint8_t> * __restrict destination,
                                                                size_t row_vectors) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const int chunks = (width + 127) / 128;
    const uint8_t * rows[6];
    for (int k = 0; k < 6; k++) {
        const int sy = y0 + k - 1;
        rows[k] = sy >= 0 && sy < height ? image + static_cast<size_t>(sy) * stride : nullptr;
    }
    for (int chunk = 0; chunk < chunks; chunk++) {
        const int x = 128 * chunk;
        VectorPair<uint8_t> w0;
        VectorPair<uint8_t> w1;
        Vector<uint8_t> t40;
        Vector<uint8_t> t41;
        load_s2_row_taps<kGe128>(rows[0], x, width, zero, w0, t40);
        load_s2_row_taps<kGe128>(rows[1], x, width, zero, w1, t41);
        for (int r = 0; r < 4; r++) {
            VectorPair<uint8_t> w2;
            Vector<uint8_t> t42;
            load_s2_row_taps<kGe128>(rows[r + 2], x, width, zero, w2, t42);
            const Vector<uint8_t> p401 = vector::interleave_chunks<4>(t41, t40).low();
            const Vector<uint8_t> p42z = vector::interleave_chunks<4>(zero, t42).low();
            const VectorPair<uint8_t> w3 = vector::interleave_chunks<8>(p42z, p401);
            finish_16ch_tile(
                w0, w1, w2, w3,
                destination + static_cast<size_t>(r) * row_vectors + static_cast<size_t>(chunk) * kTileVectors);
            w0 = w1;
            t40 = t41;
            w1 = w2;
            t41 = t42;
        }
    }
}

inline void pack_single_channel_s2_4rows(const uint8_t * image, int height, int width, int stride, int y0,
                                         Vector<uint8_t> * __restrict destination, size_t row_vectors) {
    if (width >= 128)
        pack_single_channel_s2_4rows_impl<true>(image, height, width, stride, y0, destination, row_vectors);
    else
        pack_single_channel_s2_4rows_impl<false>(image, height, width, stride, y0, destination, row_vectors);
}

[[gnu::noinline]] inline void patch_4ch_s2_rows_borders(Vector<uint8_t> * __restrict rows_base, size_t row_vecs,
                                                        int rows, int out_quads) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask b0 = byte0_mask();
    const Mask b3{Q6_Q_vcmp_eq_VbVb(Q6_V_vsplat_R(0x00010203), zero.bits)};
    const Mask left_zero = Mask::first_bytes(16) & b0;
    const Mask left_center = vector::and_not(Mask::first_bytes(48), Mask::first_bytes(32)) & b0;
    const Mask right_patch = vector::and_not(Mask::first_bytes(80), Mask::first_bytes(64)) & b3;
    for (int ry = 0; ry < rows; ry++) {
        Vector<uint8_t> * row = rows_base + static_cast<size_t>(ry) * row_vecs;
        Vector<uint8_t> v0 = row[0];
        v0 = vector::select(left_zero, zero, v0);
        row[0] = vector::select(left_center, vector::rotate_right_bytes(v0, 112), v0);
        const Vector<uint8_t> vl = row[out_quads - 1];
        row[out_quads - 1] = vector::select(right_patch, vector::rotate_right_bytes(vl, 16), vl);
    }
}

template <int kChannelBlocks, bool kNarrow = false>
[[gnu::noinline]] inline void pack_native_h3_s1_row(const Vector<uint8_t> * __restrict src, size_t src_block_stride,
                                                    int width, uint8_t pad_byte, Vector<uint8_t> * __restrict dst,
                                                    size_t seg_stride_vectors) {
    static_assert(!kNarrow || kChannelBlocks == 1);
    const int segments = segments_of(width);
    const int in_quads = row_quads_of(width);
    const Vector<uint8_t> pad = Vector<uint8_t>::splat(pad_byte);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Vector<uint8_t> pattern0 = {Q6_V_vsplat_R(0x03020100)};
    const Mask mask0 = {Q6_Q_vcmp_eq_VbVb(pattern0.bits, zero.bits)};
    const int whole = width >> 6;
    if constexpr (kNarrow) {
        const Mask m32 = Mask::first_bytes(32);
        const Mask m64 = Mask::first_bytes(64);
        const auto pack_quad = [&] [[gnu::always_inline]] (Vector<uint8_t> prev, Vector<uint8_t> cur,
                                                           Vector<uint8_t> nxt) {
            const Vector<uint8_t> left =
                vector::select(mask0, vector::rotate_right_bytes(prev, 3), vector::rotate_right_bytes(cur, 127));
            const Vector<uint8_t> right{Q6_Vw_vaslacc_VwVwR(Q6_Vuw_vlsr_VuwR(cur.bits, 8), nxt.bits, 24)};
            const Vector<uint8_t> lc = vector::select(m32, left, vector::rotate_right_bytes(cur, 96));
            return vector::select(m64, lc, vector::rotate_right_bytes(right, 64));
        };
        for (int seg = 0; seg < whole; seg++) {
            const int q0 = 16 * seg;
            Vector<uint8_t> * out = dst + static_cast<size_t>(seg) * seg_stride_vectors;
            Vector<uint8_t> prev = q0 > 0 ? src[q0 - 1] : pad;
            Vector<uint8_t> cur = src[q0];
            const Vector<uint8_t> right_border = q0 + 16 < in_quads ? src[q0 + 16] : pad;
            for (int q = 0; q < 15; q++) {
                const Vector<uint8_t> nxt = src[q0 + q + 1];
                out[q] = pack_quad(prev, cur, nxt);
                prev = cur;
                cur = nxt;
            }
            out[15] = pack_quad(prev, cur, right_border);
        }
        if (whole < segments) {
            const int q0 = 16 * whole;
            const int valid_q = in_quads - q0;
            Vector<uint8_t> * out = dst + static_cast<size_t>(whole) * seg_stride_vectors;
            Vector<uint8_t> prev = q0 > 0 ? src[q0 - 1] : pad;
            Vector<uint8_t> cur = src[q0];
            for (int q = 0; q < valid_q - 1; q++) {
                const Vector<uint8_t> nxt = src[q0 + q + 1];
                out[q] = pack_quad(prev, cur, nxt);
                prev = cur;
                cur = nxt;
            }
            out[valid_q - 1] = pack_quad(prev, cur, pad);
            for (int q = valid_q; q < 16; q++) out[q] = pad;
        }
        return;
    }
    const int tail_bytes = width & 3;
    const Vector<uint32_t> pad32 = vector::reinterpret<uint32_t>(pad);
    for (int seg = 0; seg < whole; seg++) {
        const int q0 = 16 * seg;
        Vector<uint8_t> * base = dst + static_cast<size_t>(seg) * seg_stride_vectors;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            const Vector<uint8_t> * row = src + static_cast<size_t>(cb) * src_block_stride;
            Vector<uint8_t> * out_left = base + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_center = out_left + static_cast<size_t>(kChannelBlocks) * kTileVectors;
            Vector<uint8_t> * out_right = out_center + static_cast<size_t>(kChannelBlocks) * kTileVectors;
            const Vector<uint8_t> left_border = q0 > 0 ? row[q0 - 1] : pad;
            Vector<uint8_t> right_border = q0 + 16 < in_quads ? row[q0 + 16] : pad;
            if (tail_bytes != 0 && q0 + 16 == in_quads - 1) {
                const Vector<uint32_t> tm = tail_word_mask(tail_bytes);
                right_border = vector::reinterpret<uint8_t>((vector::reinterpret<uint32_t>(right_border) & tm) |
                                                            (pad32 & (tm ^ Vector<uint32_t>::splat(0xFFFFFFFFu))));
            }
            shift_quads_all_taps_even(row + q0, left_border, right_border, pattern0, zero, out_left, out_center,
                                      out_right, 16);
        }
    }
    if (whole < segments) {
        const int seg = whole;
        const int q0 = 16 * seg;
        const int valid_pixels = width - 64 * seg;
        Vector<uint8_t> * base = dst + static_cast<size_t>(seg) * seg_stride_vectors;
        if ((valid_pixels & 7) == 0 && valid_pixels >= 16) {
            const int valid_quads = valid_pixels >> 2;
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> * row = src + static_cast<size_t>(cb) * src_block_stride;
                Vector<uint8_t> * out_left = base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_center = out_left + static_cast<size_t>(kChannelBlocks) * kTileVectors;
                Vector<uint8_t> * out_right = out_center + static_cast<size_t>(kChannelBlocks) * kTileVectors;
                const Vector<uint8_t> left_border = q0 > 0 ? row[q0 - 1] : pad;
                shift_quads_all_taps_even(row + q0, left_border, pad, pattern0, zero, out_left, out_center, out_right,
                                          valid_quads);
                for (int q = valid_quads; q < 16; q++) {
                    out_left[q] = pad;
                    out_center[q] = pad;
                    out_right[q] = pad;
                }
            }
        } else {
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> * row = src + static_cast<size_t>(cb) * src_block_stride;
                Vector<uint8_t> * out_left = base + static_cast<size_t>(cb) * kTileVectors;
                Vector<uint8_t> * out_center = out_left + static_cast<size_t>(kChannelBlocks) * kTileVectors;
                Vector<uint8_t> * out_right = out_center + static_cast<size_t>(kChannelBlocks) * kTileVectors;
                const Vector<uint8_t> left_border = q0 > 0 ? row[q0 - 1] : pad;
                shift_partial_quads_all_taps<16>(row + q0, left_border, pad, valid_pixels, mask0, out_left, out_center,
                                                 out_right);
            }
        }
    }
}

template <int kChannelBlocks, bool kNarrow = false>
[[gnu::noinline]] inline void pack_native_h3_s2_row(const Vector<uint8_t> * __restrict src, size_t src_block_stride,
                                                    int in_width, uint8_t pad_byte, Vector<uint8_t> * __restrict dst,
                                                    size_t seg_stride_vectors) {
    static_assert(!kNarrow || kChannelBlocks == 1);
    const int in_quads = row_quads_of(in_width);
    const int in_pairs = in_quads >> 1;
    const int out_width = in_width >> 1;
    const int out_quads = row_quads_of(out_width);
    const int segments = segments_of(out_width);
    const Vector<uint8_t> pad = Vector<uint8_t>::splat(pad_byte);
    const Mask mask0 = byte0_mask();
    const Mask m32 = kNarrow ? Mask::first_bytes(32) : mask0;
    const Mask m64 = kNarrow ? Mask::first_bytes(64) : mask0;
    const auto emit_s2_quad = [&] [[gnu::always_inline]] (Vector<uint8_t> q0, Vector<uint8_t> q1,
                                                          Vector<uint8_t> & prev_right, Vector<uint8_t> * out_left,
                                                          int q) {
        const Vector<uint8_t> ev_p{Q6_Vb_vpacke_VhVh(q1.bits, q0.bits)};
        const Vector<uint8_t> od_p{Q6_Vb_vpacko_VhVh(q1.bits, q0.bits)};
        const Vector<uint8_t> center =
            vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(ev_p)));
        const Vector<uint8_t> right =
            vector::reinterpret<uint8_t>(vector::interleave_halves(vector::reinterpret<uint16_t>(od_p)));
        const Vector<uint8_t> left =
            vector::select(mask0, vector::rotate_right_bytes(prev_right, 3), vector::rotate_right_bytes(right, 127));
        prev_right = right;
        if constexpr (kNarrow) {
            const Vector<uint8_t> lc = vector::select(m32, left, vector::rotate_right_bytes(center, 96));
            out_left[q] = vector::select(m64, lc, vector::rotate_right_bytes(right, 64));
        } else {
            out_left[q] = left;
            out_left[static_cast<size_t>(kChannelBlocks) * kTileVectors + q] = center;
            out_left[static_cast<size_t>(2 * kChannelBlocks) * kTileVectors + q] = right;
        }
    };
    for (int cb = 0; cb < kChannelBlocks; cb++) {
        const Vector<uint8_t> * row = src + static_cast<size_t>(cb) * src_block_stride;
        Vector<uint8_t> prev_right = pad;
        for (int seg = 0; seg < segments; seg++) {
            const int oq0 = 16 * seg;
            const int rem_out = out_quads - oq0;
            const int valid_q = rem_out < 16 ? rem_out : 16;
            const int rem_pairs = in_pairs - oq0;
            const int fast_q = rem_pairs < valid_q ? (rem_pairs > 0 ? rem_pairs : 0) : valid_q;
            Vector<uint8_t> * out_left =
                dst + static_cast<size_t>(seg) * seg_stride_vectors + static_cast<size_t>(cb) * kTileVectors;
            const Vector<uint8_t> * s = row + static_cast<size_t>(2 * oq0);
            for (int q = 0; q < fast_q; q++) {
                emit_s2_quad(s[2 * q], s[2 * q + 1], prev_right, out_left, q);
            }
            for (int q = fast_q; q < valid_q; q++) {
                const int oq = oq0 + q;
                const Vector<uint8_t> q0 = 2 * oq < in_quads ? row[2 * oq] : pad;
                const Vector<uint8_t> q1 = 2 * oq + 1 < in_quads ? row[2 * oq + 1] : pad;
                emit_s2_quad(q0, q1, prev_right, out_left, q);
            }
            for (int q = valid_q; q < 16; q++) {
                out_left[q] = pad;
                if constexpr (!kNarrow) {
                    out_left[static_cast<size_t>(kChannelBlocks) * kTileVectors + q] = pad;
                    out_left[static_cast<size_t>(2 * kChannelBlocks) * kTileVectors + q] = pad;
                }
            }
        }
    }
}

template <int kOutBlocks>
[[gnu::noinline]] inline void write_fp32_strip(const Vector<uint8_t> * __restrict sums,
                                               const Vector<float> * __restrict constants, float * __restrict output,
                                               int rows, int width, int row_segments) {
    constexpr int kOutChannels = 32 * kOutBlocks;
    const int row_quads = row_quads_of(width);
    Vector<float> scales[kOutBlocks];
    Vector<float> biases[kOutBlocks];
#pragma clang loop unroll(full)
    for (int cb = 0; cb < kOutBlocks; cb++) {
        scales[cb] = constants[2 * cb];
        biases[cb] = constants[2 * cb + 1];
    }
    for (int ry = 0; ry < rows; ry++) {
        float * row_out = output + static_cast<size_t>(ry) * width * kOutChannels;
        for (int q = 0; q < row_quads; q++) {
            const int x0 = 4 * q;
            const int valid = width - x0 < 4 ? width - x0 : 4;
            const Vector<uint8_t> * seg_sums =
                sums + static_cast<size_t>(ry * row_segments + (q >> 4)) * (4 * kOutBlocks * kTileVectors);
            float * px = row_out + static_cast<size_t>(x0) * kOutChannels;
#pragma clang loop unroll(full)
            for (int cb = 0; cb < kOutBlocks; cb++) {
                Vector<float> v[4];
                tile::int8::quad_sums(seg_sums + static_cast<size_t>(cb) * 4 * kTileVectors, q & 15, v);
                const Vector<float> sc = scales[cb];
                const Vector<float> bi = biases[cb];
                if (valid == 4) {
                    vector::store(px + 32 * cb, v[0] * sc + bi);
                    vector::store(px + kOutChannels + 32 * cb, v[1] * sc + bi);
                    vector::store(px + 2 * kOutChannels + 32 * cb, v[2] * sc + bi);
                    vector::store(px + 3 * kOutChannels + 32 * cb, v[3] * sc + bi);
                } else {
                    if (valid > 0) vector::store(px + 32 * cb, v[0] * sc + bi);
                    if (valid > 1) vector::store(px + kOutChannels + 32 * cb, v[1] * sc + bi);
                    if (valid > 2) vector::store(px + 2 * kOutChannels + 32 * cb, v[2] * sc + bi);
                }
            }
        }
    }
}

[[gnu::always_inline]] inline void clear_both_integer_accumulators() {
    tile::clear_integer_accumulator();
    tile::swap_accumulator();
    tile::clear_integer_accumulator();
    tile::swap_accumulator();
}

template <int kKTiles>
[[gnu::always_inline]] inline void multiply_strided_single_column_saturated(const uint8_t * act_base, size_t k_step,
                                                                            const uint8_t * w_col0,
                                                                            const uint8_t * bias0, uint8_t * dst_col0,
                                                                            int tiles) {
    const uint32_t ar = kTileBytes - 1;
    const uint32_t wr = kWeightTileBytes - 1;
    const uint32_t zero = 0;
    const uint8_t * tb = act_base;
    uint8_t * d0 = dst_col0;
    for (int t = 0; t < tiles; t++) {
        const uint8_t * a = tb;
        const uint8_t * w = w_col0;
        for (int k = 0; k < kKTiles; k++) {
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):deep\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                "}\n"
                :
                : [a] "r"(a), [w] "r"(w), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
            a += k_step;
            w += kWeightTileBytes;
        }
        asm volatile(
            "bias = mxmem2(%[b0])\n"
            "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            :
            : [b0] "r"(bias0), [d0] "r"(d0), [z] "r"(zero)
            : "memory");
        tb += kTileBytes;
        d0 += kTileBytes;
    }
}

template <int kKTiles>
[[gnu::always_inline]] inline void multiply_strided_column_pair_saturated(const uint8_t * act_base, size_t k_step,
                                                                          const uint8_t * w_col0,
                                                                          const uint8_t * w_col1, const uint8_t * bias0,
                                                                          const uint8_t * bias1, uint8_t * dst_col0,
                                                                          uint8_t * dst_col1, int tiles) {
    if constexpr (kKTiles == 1) {
        multiply_strided_single_column_saturated<1>(act_base, k_step, w_col0, bias0, dst_col0, tiles);
        multiply_strided_single_column_saturated<1>(act_base, k_step, w_col1, bias1, dst_col1, tiles);
        return;
    } else if constexpr (kKTiles == 2) {
        const uint32_t act_range = kTileBytes - 1;
        const uint32_t w_range = kWeightTileBytes - 1;
        const uint32_t zero = 0;
        const uint8_t * tb = act_base;
        uint8_t * d0 = dst_col0;
        uint8_t * d1 = dst_col1;
        const uint8_t * a1;
        const uint8_t * w0_1 = w_col0 + kWeightTileBytes;
        const uint8_t * w1_1 = w_col1 + kWeightTileBytes;
        asm volatile(
            "loop0(0f, %[tiles])\n"
            "0:\n"
            "{\n"
            " activation.ub = mxmem(%[tb], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[a1] = add(%[tb], %[kstep])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[tb], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[tb] = add(%[tb], #2048)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a1], %[ar]):deep\n"
            " weight.b = mxmem(%[w0_1], %[wr])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a1], %[ar]):deep\n"
            " weight.b = mxmem(%[w1_1], %[wr])\n"
            "}\n"
            "mxswapacc\n"
            "bias = mxmem2(%[b0])\n"
            "{\n"
            " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            " %[d0] = add(%[d0], #2048)\n"
            "}\n"
            "bias = mxmem2(%[b1])\n"
            "{\n"
            " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            " %[d1] = add(%[d1], #2048)\n"
            "}:endloop0\n"
            : [tb] "+&r"(tb), [d0] "+&r"(d0), [d1] "+&r"(d1), [a1] "=&r"(a1)
            : [w0] "r"(w_col0), [w1] "r"(w_col1), [w0_1] "r"(w0_1), [w1_1] "r"(w1_1), [b0] "r"(bias0), [b1] "r"(bias1),
              [kstep] "r"(k_step), [ar] "r"(act_range), [wr] "r"(w_range), [z] "r"(zero), [tiles] "r"(tiles)
            : "lc0", "sa0", "memory");
    } else {
        static_assert(kKTiles >= 3 && kKTiles <= 1023);
        const uint32_t act_range = kTileBytes - 1;
        const uint32_t w_range = kWeightTileBytes - 1;
        const uint32_t zero = 0;
        const uint8_t * tb = act_base;
        uint8_t * d0 = dst_col0;
        uint8_t * d1 = dst_col1;
        const uint8_t * a;
        const uint8_t * w0;
        const uint8_t * w1;
        asm volatile(
            "loop1(0f, %[tiles])\n"
            "0:\n"
            "{\n"
            " %[a] = %[tb]\n"
            " %[w0] = %[w0b]\n"
            " %[w1] = %[w1b]\n"
            " loop0(1f, #%[kt])\n"
            "}\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[w0] = add(%[w0], #1024)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[w1] = add(%[w1], #1024)\n"
            " %[a] = add(%[a], %[kstep])\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            "{\n"
            " bias = mxmem2(%[b0])\n"
            " %[tb] = add(%[tb], #2048)\n"
            "}\n"
            "{\n"
            " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            " %[d0] = add(%[d0], #2048)\n"
            "}\n"
            "bias = mxmem2(%[b1])\n"
            "{\n"
            " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            " %[d1] = add(%[d1], #2048)\n"
            "}:endloop1\n"
            : [tb] "+&r"(tb), [d0] "+&r"(d0), [d1] "+&r"(d1), [a] "=&r"(a), [w0] "=&r"(w0), [w1] "=&r"(w1)
            : [w0b] "r"(w_col0), [w1b] "r"(w_col1), [b0] "r"(bias0), [b1] "r"(bias1), [kstep] "r"(k_step),
              [ar] "r"(act_range), [wr] "r"(w_range), [z] "r"(zero), [tiles] "r"(tiles), [kt] "i"(kKTiles)
            : "lc0", "sa0", "lc1", "sa1", "memory");
    }
}

template <int kKTilesA, int kKTilesB>
[[gnu::always_inline]] inline void multiply_dual_strided_column_pair_saturated(
    const uint8_t * act_a, const uint8_t * act_b, size_t k_step, const uint8_t * w_col0, const uint8_t * w_col1,
    const uint8_t * bias0, const uint8_t * bias1, uint8_t * dst_col0, uint8_t * dst_col1, int tiles) {
    static_assert(kKTilesA >= 2 && kKTilesB >= 2 && kKTilesA + kKTilesB <= 1023);
    const uint32_t act_range = kTileBytes - 1;
    const uint32_t w_range = kWeightTileBytes - 1;
    const uint32_t zero = 0;
    const uint8_t * tba = act_a;
    const uint8_t * tbb = act_b;
    uint8_t * d0 = dst_col0;
    uint8_t * d1 = dst_col1;
    const uint8_t * a;
    const uint8_t * w0;
    const uint8_t * w1;
    asm volatile(
        "loop1(0f, %[tiles])\n"
        "0:\n"
        "{\n"
        " %[a] = %[tba]\n"
        " %[w0] = %[w0b]\n"
        " %[w1] = %[w1b]\n"
        " loop0(1f, #%[kta])\n"
        "}\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], %[kstep])\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " %[a] = %[tbb]\n"
        " loop0(2f, #%[ktb])\n"
        "}\n"
        "2:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[w1] = add(%[w1], #1024)\n"
        " %[a] = add(%[a], %[kstep])\n"
        "}\n"
        "{\n"
        " mxswapacc\n"
        "}:endloop0\n"
        "{\n"
        " bias = mxmem2(%[b0])\n"
        " %[tba] = add(%[tba], #2048)\n"
        " %[tbb] = add(%[tbb], #2048)\n"
        "}\n"
        "{\n"
        " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
        " %[d0] = add(%[d0], #2048)\n"
        "}\n"
        "bias = mxmem2(%[b1])\n"
        "{\n"
        " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
        " %[d1] = add(%[d1], #2048)\n"
        "}:endloop1\n"
        :
        [tba] "+&r"(tba), [tbb] "+&r"(tbb), [d0] "+&r"(d0), [d1] "+&r"(d1), [a] "=&r"(a), [w0] "=&r"(w0), [w1] "=&r"(w1)
        : [w0b] "r"(w_col0), [w1b] "r"(w_col1), [b0] "r"(bias0), [b1] "r"(bias1), [kstep] "r"(k_step),
          [ar] "r"(act_range), [wr] "r"(w_range), [z] "r"(zero), [tiles] "r"(tiles), [kta] "i"(kKTilesA),
          [ktb] "i"(kKTilesB)
        : "lc0", "sa0", "lc1", "sa1", "memory");
}

template <int kRowTiles>
[[gnu::always_inline]] inline void multiply_stem7x7_rows_column_pair_saturated(
    const uint8_t * slot_base, const uint8_t * w_col0, const uint8_t * w_col1, const uint8_t * bias0,
    const uint8_t * bias1, uint8_t * dst0, uint8_t * dst1, int rows) {
    static_assert(kRowTiles >= 1);
    constexpr size_t kRowBytes = static_cast<size_t>(kRowTiles) * kTileBytes;
    if constexpr (kRowTiles == 2) {
        if (rows <= 0) return;
        const uint32_t ar = kTileBytes - 1;
        const uint32_t wr = kWeightTileBytes - 1;
        const uint32_t zero = 0;
        const uint8_t * rb = slot_base;
        uint8_t * d0 = dst0;
        uint8_t * d1 = dst1;
        const uint8_t * a;
        const uint8_t * w0;
        const uint8_t * w1;
        asm volatile(
            "loop1(0f, %[rows])\n"
            "0:\n"
            "{\n"
            " %[a] = %[rb]\n"
            " %[w0] = %[w0b]\n"
            " %[w1] = %[w1b]\n"
            " loop0(1f, #7)\n"
            "}\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[w0] = add(%[w0], #1024)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[w1] = add(%[w1], #1024)\n"
            " %[a] = add(%[a], #4096)\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            "{\n"
            " bias = mxmem2(%[b0])\n"
            " %[a] = add(%[rb], #2048)\n"
            " %[w0] = %[w0b]\n"
            " %[w1] = %[w1b]\n"
            "}\n"
            "{\n"
            " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            " %[d0] = add(%[d0], #2048)\n"
            "}\n"
            "{\n"
            " bias = mxmem2(%[b1])\n"
            " loop0(2f, #7)\n"
            "}\n"
            "{\n"
            " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            " %[d1] = add(%[d1], #2048)\n"
            "}\n"
            "2:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[w0] = add(%[w0], #1024)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[w1] = add(%[w1], #1024)\n"
            " %[a] = add(%[a], #4096)\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            "{\n"
            " bias = mxmem2(%[b0])\n"
            " %[rb] = add(%[rb], #8192)\n"
            "}\n"
            "{\n"
            " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            " %[d0] = add(%[d0], #2048)\n"
            "}\n"
            "bias = mxmem2(%[b1])\n"
            "{\n"
            " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            " %[d1] = add(%[d1], #2048)\n"
            "}:endloop1\n"
            : [rb] "+&r"(rb), [d0] "+&r"(d0), [d1] "+&r"(d1), [a] "=&r"(a), [w0] "=&r"(w0), [w1] "=&r"(w1)
            : [w0b] "r"(w_col0), [w1b] "r"(w_col1), [b0] "r"(bias0), [b1] "r"(bias1), [ar] "r"(ar), [wr] "r"(wr),
              [z] "r"(zero), [rows] "r"(rows)
            : "lc0", "sa0", "lc1", "sa1", "memory");
    } else {
        for (int r = 0; r < rows; r++) {
            multiply_strided_column_pair_saturated<7>(
                slot_base + static_cast<size_t>(2 * r) * kRowBytes, kRowBytes, w_col0, w_col1, bias0, bias1,
                dst0 + static_cast<size_t>(r) * kRowBytes, dst1 + static_cast<size_t>(r) * kRowBytes, kRowTiles);
        }
    }
}

template <int kKernel, bool kSingle>
[[gnu::always_inline]] inline void accumulate_grouped_2d_dual_row(const uint8_t * a0, const uint8_t * a1,
                                                                  const uint8_t *& w, size_t dx_step) {
    const uint32_t wr = kWeightTileBytes - 1;
    if constexpr (kSingle) {
        const uint32_t ar = 0x0c7cu;
        asm volatile(
            "loop0(1f, #%[k])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a0], %[ar]):single\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a0] = add(%[a0], %[dx])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a1], %[ar]):single\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a1] = add(%[a1], %[dx])\n"
            " %[w] = add(%[w], #1024)\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [w] "+&r"(w)
            : [dx] "r"(dx_step), [ar] "r"(ar), [wr] "r"(wr), [k] "i"(kKernel)
            : "lc0", "sa0", "memory");
    } else {
        const uint32_t ar = kTileBytes - 1;
        asm volatile(
            "loop0(1f, #%[k])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a0], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a0] = add(%[a0], %[dx])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a1], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a1] = add(%[a1], %[dx])\n"
            " %[w] = add(%[w], #1024)\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [w] "+&r"(w)
            : [dx] "r"(dx_step), [ar] "r"(ar), [wr] "r"(wr), [k] "i"(kKernel)
            : "lc0", "sa0", "memory");
    }
}

template <int kKernel, bool kSingle>
[[gnu::always_inline]] inline void accumulate_grouped_2d_single_row(const uint8_t * a0, const uint8_t *& w,
                                                                    size_t dx_step) {
    const uint32_t wr = kWeightTileBytes - 1;
    if constexpr (kSingle) {
        const uint32_t ar = 0x0c7cu;
        asm volatile(
            "loop0(1f, #%[k])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a0], %[ar]):single\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a0] = add(%[a0], %[dx])\n"
            " %[w] = add(%[w], #1024)\n"
            "}:endloop0\n"
            : [a0] "+&r"(a0), [w] "+&r"(w)
            : [dx] "r"(dx_step), [ar] "r"(ar), [wr] "r"(wr), [k] "i"(kKernel)
            : "lc0", "sa0", "memory");
    } else {
        const uint32_t ar = kTileBytes - 1;
        asm volatile(
            "loop0(1f, #%[k])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a0], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a0] = add(%[a0], %[dx])\n"
            " %[w] = add(%[w], #1024)\n"
            "}:endloop0\n"
            : [a0] "+&r"(a0), [w] "+&r"(w)
            : [dx] "r"(dx_step), [ar] "r"(ar), [wr] "r"(wr), [k] "i"(kKernel)
            : "lc0", "sa0", "memory");
    }
}

template <int kKernel, bool kHalfRow, int... kDy>
[[gnu::always_inline]] inline void accumulate_grouped_2d_dual_rows(const uint8_t * const * row_bases, size_t t_off,
                                                                   size_t dx_step, const uint8_t *& w,
                                                                   std::integer_sequence<int, kDy...>) {
    (accumulate_grouped_2d_dual_row < kKernel,
     kHalfRow &&
         (((kDy - kKernel / 2) & 1) != 0) > (row_bases[kDy] + t_off, row_bases[kDy] + t_off + kTileBytes, w, dx_step),
     ...);
}

template <int kKernel, bool kHalfRow, int... kDy>
[[gnu::always_inline]] inline void accumulate_grouped_2d_single_rows(const uint8_t * const * row_bases, size_t t_off,
                                                                     size_t dx_step, const uint8_t *& w,
                                                                     std::integer_sequence<int, kDy...>) {
    (accumulate_grouped_2d_single_row < kKernel,
     kHalfRow && (((kDy - kKernel / 2) & 1) != 0) > (row_bases[kDy] + t_off, w, dx_step), ...);
}

template <int kKernel, bool kHalfRow = false>
[[gnu::always_inline]] inline void multiply_2d_grouped_dual_tile_saturated(const uint8_t * const * row_bases,
                                                                           size_t dx_step, const uint8_t * w_col,
                                                                           const uint8_t * bias, uint8_t * dst,
                                                                           int tiles) {
    static_assert(kKernel >= 2 && kKernel <= 9);
    const uint32_t zero = 0;
    tile::load_output_block(bias);
    int t = 0;
    for (; t + 1 < tiles; t += 2) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const uint8_t * w = w_col;
        accumulate_grouped_2d_dual_rows<kKernel, kHalfRow>(row_bases, t_off, dx_step, w,
                                                           std::make_integer_sequence<int, kKernel>{});
        uint8_t * d0 = dst + t_off;
        uint8_t * d1 = d0 + kTileBytes;
        asm volatile(
            "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            "mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            :
            : [d0] "r"(d0), [d1] "r"(d1), [z] "r"(zero)
            : "memory");
    }
    if (t < tiles) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const uint8_t * w = w_col;
        accumulate_grouped_2d_single_rows<kKernel, kHalfRow>(row_bases, t_off, dx_step, w,
                                                             std::make_integer_sequence<int, kKernel>{});
        uint8_t * d0 = dst + t_off;
        asm volatile("mxmem(%[d0], %[z]):after:sat.ub = acc\n" : : [d0] "r"(d0), [z] "r"(zero) : "memory");
    }
}

template <int kKernel>
[[gnu::always_inline]] inline void multiply_2d_grouped_contiguous_saturated(const uint8_t * slot_base,
                                                                            const uint8_t * w_col, const uint8_t * bias,
                                                                            uint8_t * dst, int tiles) {
    constexpr int kKT = kKernel * kKernel;
    static_assert(kKT >= 2 && kKT <= 32);
    const uint32_t ar = static_cast<uint32_t>(kKT) * kTileBytes - 1;
    const uint32_t wr = static_cast<uint32_t>(kKT) * kWeightTileBytes - 1;
    const uint32_t zero = 0;
    const size_t a_step = static_cast<size_t>(kKernel) * kTileBytes;
    const uint8_t * a = slot_base;
    uint8_t * d = dst;
    asm volatile(
        "bias = mxmem2(%[b])\n"
        "loop0(1f, %[tiles])\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a], %[ar]):deep\n"
        " weight.b = mxmem(%[w], %[wr])\n"
        " %[a] = add(%[a], %[astep])\n"
        "}\n"
        "{\n"
        " mxmem(%[d], %[z]):after:sat.ub = acc\n"
        " %[d] = add(%[d], #2048)\n"
        "}:endloop0\n"
        : [a] "+&r"(a), [d] "+&r"(d)
        : [w] "r"(w_col), [b] "r"(bias), [astep] "r"(a_step), [ar] "r"(ar), [wr] "r"(wr), [z] "r"(zero),
          [tiles] "r"(tiles)
        : "lc0", "sa0", "memory");
}

template <int kRowKT, int kQRem>
[[gnu::always_inline]] inline void accumulate_dense_3x3_row_pair(const uint8_t * a, size_t plane_bytes,
                                                                 const uint8_t *& w0, const uint8_t *& w1) {
    static_assert(kRowKT >= 1 && kQRem >= 0 && kQRem < 16);
    const uint32_t wr = kWeightTileBytes - 1;
    if constexpr (kRowKT == 1) {
        if constexpr (kQRem == 0) {
            const uint32_t ar = kTileBytes - 1;
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):deep\n"
                " weight.b = mxmem(%[w0], %[wr])\n"
                " %[w0] = add(%[w0], #1024)\n"
                "}\n"
                "mxswapacc\n"
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):deep\n"
                " weight.b = mxmem(%[w1], %[wr])\n"
                " %[w1] = add(%[w1], #1024)\n"
                "}\n"
                "mxswapacc\n"
                : [w0] "+&r"(w0), [w1] "+&r"(w1)
                : [a] "r"(a), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
        } else {
            const uint32_t ar = 0x0ffcu;
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):single\n"
                " weight.b = mxmem(%[w0], %[wr])\n"
                " %[w0] = add(%[w0], #1024)\n"
                "}\n"
                "mxswapacc\n"
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):single\n"
                " weight.b = mxmem(%[w1], %[wr])\n"
                " %[w1] = add(%[w1], #1024)\n"
                "}\n"
                "mxswapacc\n"
                : [w0] "+&r"(w0), [w1] "+&r"(w1)
                : [a] "r"(a), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
        }
    } else if constexpr (kQRem == 0) {
        const uint32_t ar = kTileBytes - 1;
        asm volatile(
            "loop0(1f, #%[kt])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[w0] = add(%[w0], #1024)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[w1] = add(%[w1], #1024)\n"
            " %[a] = add(%[a], %[pstep])\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            : [a] "+&r"(a), [w0] "+&r"(w0), [w1] "+&r"(w1)
            : [pstep] "r"(plane_bytes), [ar] "r"(ar), [wr] "r"(wr), [kt] "i"(kRowKT)
            : "lc0", "sa0", "memory");
    } else {
        const uint32_t ar = 0x0ffcu;
        asm volatile(
            "loop0(1f, #%[kt])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):single\n"
            " weight.b = mxmem(%[w0], %[wr])\n"
            " %[w0] = add(%[w0], #1024)\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):single\n"
            " weight.b = mxmem(%[w1], %[wr])\n"
            " %[w1] = add(%[w1], #1024)\n"
            " %[a] = add(%[a], %[pstep])\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            : [a] "+&r"(a), [w0] "+&r"(w0), [w1] "+&r"(w1)
            : [pstep] "r"(plane_bytes), [ar] "r"(ar), [wr] "r"(wr), [kt] "i"(kRowKT)
            : "lc0", "sa0", "memory");
    }
}

template <int kRowKT, int kQRem>
[[gnu::always_inline]] inline void accumulate_dense_3x3_row_single(const uint8_t * a, size_t plane_bytes,
                                                                   const uint8_t *& w) {
    static_assert(kRowKT >= 1 && kQRem >= 0 && kQRem < 16);
    const uint32_t wr = kWeightTileBytes - 1;
    if constexpr (kRowKT == 1) {
        if constexpr (kQRem == 0) {
            const uint32_t ar = kTileBytes - 1;
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):deep\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                " %[w] = add(%[w], #1024)\n"
                "}\n"
                : [w] "+&r"(w)
                : [a] "r"(a), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
        } else {
            const uint32_t ar = 0x0ffcu;
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a], %[ar]):single\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                " %[w] = add(%[w], #1024)\n"
                "}\n"
                : [w] "+&r"(w)
                : [a] "r"(a), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
        }
    } else if constexpr (kQRem == 0) {
        const uint32_t ar = kTileBytes - 1;
        asm volatile(
            "loop0(1f, #%[kt])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a] = add(%[a], %[pstep])\n"
            " %[w] = add(%[w], #1024)\n"
            "}:endloop0\n"
            : [a] "+&r"(a), [w] "+&r"(w)
            : [pstep] "r"(plane_bytes), [ar] "r"(ar), [wr] "r"(wr), [kt] "i"(kRowKT)
            : "lc0", "sa0", "memory");
    } else {
        const uint32_t ar = 0x0ffcu;
        asm volatile(
            "loop0(1f, #%[kt])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a], %[ar]):single\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a] = add(%[a], %[pstep])\n"
            " %[w] = add(%[w], #1024)\n"
            "}:endloop0\n"
            : [a] "+&r"(a), [w] "+&r"(w)
            : [pstep] "r"(plane_bytes), [ar] "r"(ar), [wr] "r"(wr), [kt] "i"(kRowKT)
            : "lc0", "sa0", "memory");
    }
}

template <int kInCb, int kTopQRem, int kBotQRem>
[[gnu::always_inline]] inline void multiply_dense_3x3_single_column_pair_saturated(
    const uint8_t * const row_bases[3], size_t plane_bytes, const uint8_t * w_col0, const uint8_t * w_col1,
    const uint8_t * bias0, const uint8_t * bias1, uint8_t * dst0, uint8_t * dst1, int tiles) {
    constexpr int kRowKT = 3 * kInCb;
    const uint32_t zero = 0;
    for (int t = 0; t < tiles; t++) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const uint8_t * w0 = w_col0;
        const uint8_t * w1 = w_col1;
        accumulate_dense_3x3_row_pair<kRowKT, kTopQRem>(row_bases[0] + t_off, plane_bytes, w0, w1);
        accumulate_dense_3x3_row_pair<kRowKT, 0>(row_bases[1] + t_off, plane_bytes, w0, w1);
        accumulate_dense_3x3_row_pair<kRowKT, kBotQRem>(row_bases[2] + t_off, plane_bytes, w0, w1);
        uint8_t * d0 = dst0 + t_off;
        uint8_t * d1 = dst1 + t_off;
        asm volatile(
            "bias = mxmem2(%[b0])\n"
            "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            "bias = mxmem2(%[b1])\n"
            "mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            :
            : [b0] "r"(bias0), [b1] "r"(bias1), [d0] "r"(d0), [d1] "r"(d1), [z] "r"(zero)
            : "memory");
    }
}

template <int kRowKT, int kQRem>
[[gnu::always_inline]] inline void accumulate_dense_3x3_row_dual_tile(const uint8_t * a0, const uint8_t * a1,
                                                                      size_t plane_bytes, const uint8_t *& w) {
    static_assert(kRowKT >= 1 && kQRem >= 0 && kQRem < 16);
    const uint32_t wr = kWeightTileBytes - 1;
    if constexpr (kRowKT == 1) {
        if constexpr (kQRem == 0) {
            const uint32_t ar = kTileBytes - 1;
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a0], %[ar]):deep\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                "}\n"
                "mxswapacc\n"
                "{\n"
                " activation.ub = mxmem(%[a1], %[ar]):deep\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                " %[w] = add(%[w], #1024)\n"
                "}\n"
                "mxswapacc\n"
                : [w] "+&r"(w)
                : [a0] "r"(a0), [a1] "r"(a1), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
        } else {
            const uint32_t ar = 0x0ffcu;
            asm volatile(
                "{\n"
                " activation.ub = mxmem(%[a0], %[ar]):single\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                "}\n"
                "mxswapacc\n"
                "{\n"
                " activation.ub = mxmem(%[a1], %[ar]):single\n"
                " weight.b = mxmem(%[w], %[wr])\n"
                " %[w] = add(%[w], #1024)\n"
                "}\n"
                "mxswapacc\n"
                : [w] "+&r"(w)
                : [a0] "r"(a0), [a1] "r"(a1), [ar] "r"(ar), [wr] "r"(wr)
                : "memory");
        }
    } else if constexpr (kQRem == 0) {
        const uint32_t ar = kTileBytes - 1;
        asm volatile(
            "loop0(1f, #%[kt])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a0], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a0] = add(%[a0], %[pstep])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a1], %[ar]):deep\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a1] = add(%[a1], %[pstep])\n"
            " %[w] = add(%[w], #1024)\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [w] "+&r"(w)
            : [pstep] "r"(plane_bytes), [ar] "r"(ar), [wr] "r"(wr), [kt] "i"(kRowKT)
            : "lc0", "sa0", "memory");
    } else {
        const uint32_t ar = 0x0ffcu;
        asm volatile(
            "loop0(1f, #%[kt])\n"
            "1:\n"
            "{\n"
            " activation.ub = mxmem(%[a0], %[ar]):single\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a0] = add(%[a0], %[pstep])\n"
            "}\n"
            "mxswapacc\n"
            "{\n"
            " activation.ub = mxmem(%[a1], %[ar]):single\n"
            " weight.b = mxmem(%[w], %[wr])\n"
            " %[a1] = add(%[a1], %[pstep])\n"
            " %[w] = add(%[w], #1024)\n"
            "}\n"
            "{\n"
            " mxswapacc\n"
            "}:endloop0\n"
            : [a0] "+&r"(a0), [a1] "+&r"(a1), [w] "+&r"(w)
            : [pstep] "r"(plane_bytes), [ar] "r"(ar), [wr] "r"(wr), [kt] "i"(kRowKT)
            : "lc0", "sa0", "memory");
    }
}

template <int kInCb, int kTopQRem, int kBotQRem>
[[gnu::always_inline]] inline void multiply_dense_3x3_single_column_saturated(const uint8_t * const row_bases[3],
                                                                              size_t plane_bytes, const uint8_t * w_col,
                                                                              const uint8_t * bias, uint8_t * dst,
                                                                              int tiles) {
    constexpr int kRowKT = 3 * kInCb;
    const uint32_t zero = 0;
    tile::load_output_block(bias);
    for (int t = 0; t < tiles; t++) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const uint8_t * w = w_col;
        accumulate_dense_3x3_row_single<kRowKT, kTopQRem>(row_bases[0] + t_off, plane_bytes, w);
        accumulate_dense_3x3_row_single<kRowKT, 0>(row_bases[1] + t_off, plane_bytes, w);
        accumulate_dense_3x3_row_single<kRowKT, kBotQRem>(row_bases[2] + t_off, plane_bytes, w);
        uint8_t * d = dst + t_off;
        asm volatile("mxmem(%[d], %[z]):after:sat.ub = acc\n" : : [d] "r"(d), [z] "r"(zero) : "memory");
    }
}

struct Dense3x3ZccBases {
    const uint8_t * l_rows[3];
    const uint8_t * r_rows[3];
    const uint8_t * c_src_rows[3];
    const uint8_t * c_top_border;
    const uint8_t * c_bot_border;
    size_t lr_plane_bytes;
    size_t src_cb_bytes;
    size_t top_border_plane_bytes;
    size_t bot_border_plane_bytes;
    bool top_oob;
    bool bot_oob;
};

template <int kInCb, int kTopQRem, int kBotQRem, int kPadTopTiles, int kBotOobStart>
[[gnu::always_inline]] inline void multiply_dense_3x3_zcc_column_pair_saturated(
    const Dense3x3ZccBases & b, const uint8_t * w_col0, const uint8_t * w_col1, const uint8_t * bias0,
    const uint8_t * bias1, uint8_t * dst0, uint8_t * dst1, int tiles) {
    const uint32_t zero = 0;
    for (int t = 0; t < tiles; t++) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const uint8_t * w0 = w_col0;
        const uint8_t * w1 = w_col1;
        accumulate_dense_3x3_row_pair<kInCb, kTopQRem>(b.l_rows[0] + t_off, b.lr_plane_bytes, w0, w1);
        if (b.top_oob && t < kPadTopTiles) {
            accumulate_dense_3x3_row_pair<kInCb, kTopQRem>(b.c_top_border + t_off, b.top_border_plane_bytes, w0, w1);
        } else {
            accumulate_dense_3x3_row_pair<kInCb, kTopQRem>(b.c_src_rows[0] + t_off, b.src_cb_bytes, w0, w1);
        }
        accumulate_dense_3x3_row_pair<kInCb, kTopQRem>(b.r_rows[0] + t_off, b.lr_plane_bytes, w0, w1);
        accumulate_dense_3x3_row_pair<kInCb, 0>(b.l_rows[1] + t_off, b.lr_plane_bytes, w0, w1);
        accumulate_dense_3x3_row_pair<kInCb, 0>(b.c_src_rows[1] + t_off, b.src_cb_bytes, w0, w1);
        accumulate_dense_3x3_row_pair<kInCb, 0>(b.r_rows[1] + t_off, b.lr_plane_bytes, w0, w1);
        accumulate_dense_3x3_row_pair<kInCb, kBotQRem>(b.l_rows[2] + t_off, b.lr_plane_bytes, w0, w1);
        if (b.bot_oob && t >= kBotOobStart) {
            accumulate_dense_3x3_row_pair<kInCb, kBotQRem>(
                b.c_bot_border + static_cast<size_t>(t - kBotOobStart) * kTileBytes, b.bot_border_plane_bytes, w0, w1);
        } else {
            accumulate_dense_3x3_row_pair<kInCb, kBotQRem>(b.c_src_rows[2] + t_off, b.src_cb_bytes, w0, w1);
        }
        accumulate_dense_3x3_row_pair<kInCb, kBotQRem>(b.r_rows[2] + t_off, b.lr_plane_bytes, w0, w1);

        uint8_t * d0 = dst0 + t_off;
        uint8_t * d1 = dst1 + t_off;
        asm volatile(
            "bias = mxmem2(%[b0])\n"
            "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            "bias = mxmem2(%[b1])\n"
            "mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            :
            : [b0] "r"(bias0), [b1] "r"(bias1), [d0] "r"(d0), [d1] "r"(d1), [z] "r"(zero)
            : "memory");
    }
}

template <int kInCb, int kTopQRem, int kBotQRem, int kPadTopTiles, int kBotOobStart>
[[gnu::always_inline]] inline void multiply_dense_3x3_zcc_column_saturated(const Dense3x3ZccBases & b,
                                                                           const uint8_t * w_col, const uint8_t * bias,
                                                                           uint8_t * dst, int tiles) {
    const uint32_t zero = 0;
    tile::load_output_block(bias);
    for (int t = 0; t < tiles; t++) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const uint8_t * w = w_col;
        accumulate_dense_3x3_row_single<kInCb, kTopQRem>(b.l_rows[0] + t_off, b.lr_plane_bytes, w);
        if (b.top_oob && t < kPadTopTiles) {
            accumulate_dense_3x3_row_single<kInCb, kTopQRem>(b.c_top_border + t_off, b.top_border_plane_bytes, w);
        } else {
            accumulate_dense_3x3_row_single<kInCb, kTopQRem>(b.c_src_rows[0] + t_off, b.src_cb_bytes, w);
        }
        accumulate_dense_3x3_row_single<kInCb, kTopQRem>(b.r_rows[0] + t_off, b.lr_plane_bytes, w);
        accumulate_dense_3x3_row_single<kInCb, 0>(b.l_rows[1] + t_off, b.lr_plane_bytes, w);
        accumulate_dense_3x3_row_single<kInCb, 0>(b.c_src_rows[1] + t_off, b.src_cb_bytes, w);
        accumulate_dense_3x3_row_single<kInCb, 0>(b.r_rows[1] + t_off, b.lr_plane_bytes, w);
        accumulate_dense_3x3_row_single<kInCb, kBotQRem>(b.l_rows[2] + t_off, b.lr_plane_bytes, w);
        if (b.bot_oob && t >= kBotOobStart) {
            accumulate_dense_3x3_row_single<kInCb, kBotQRem>(
                b.c_bot_border + static_cast<size_t>(t - kBotOobStart) * kTileBytes, b.bot_border_plane_bytes, w);
        } else {
            accumulate_dense_3x3_row_single<kInCb, kBotQRem>(b.c_src_rows[2] + t_off, b.src_cb_bytes, w);
        }
        accumulate_dense_3x3_row_single<kInCb, kBotQRem>(b.r_rows[2] + t_off, b.lr_plane_bytes, w);
        uint8_t * d = dst + t_off;
        asm volatile("mxmem(%[d], %[z]):after:sat.ub = acc\n" : : [d] "r"(d), [z] "r"(zero) : "memory");
    }
}

template <int kTopQRem, int kBotQRem, int kPadTopTiles, int kBotOobStart>
[[gnu::always_inline]] inline void multiply_dense_3x3_zcc_dual_tile_1cb_saturated(const Dense3x3ZccBases & b,
                                                                                  const uint8_t * w_col,
                                                                                  const uint8_t * bias, uint8_t * dst,
                                                                                  int tiles) {
    const uint32_t zero = 0;
    tile::load_output_block(bias);
    int t = 0;
    for (; t + 1 < tiles; t += 2) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const size_t t1_off = t_off + kTileBytes;
        const uint8_t * w = w_col;
        const uint8_t * c0_0 = (b.top_oob && t < kPadTopTiles) ? (b.c_top_border + t_off) : (b.c_src_rows[0] + t_off);
        const uint8_t * c0_1 =
            (b.top_oob && (t + 1) < kPadTopTiles) ? (b.c_top_border + t1_off) : (b.c_src_rows[0] + t1_off);
        const uint8_t * c2_0 = (b.bot_oob && t >= kBotOobStart)
                                   ? (b.c_bot_border + static_cast<size_t>(t - kBotOobStart) * kTileBytes)
                                   : (b.c_src_rows[2] + t_off);
        const uint8_t * c2_1 = (b.bot_oob && (t + 1) >= kBotOobStart)
                                   ? (b.c_bot_border + static_cast<size_t>(t + 1 - kBotOobStart) * kTileBytes)
                                   : (b.c_src_rows[2] + t1_off);
        accumulate_dense_3x3_row_dual_tile<1, kTopQRem>(b.l_rows[0] + t_off, b.l_rows[0] + t1_off, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, kTopQRem>(c0_0, c0_1, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, kTopQRem>(b.r_rows[0] + t_off, b.r_rows[0] + t1_off, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, 0>(b.l_rows[1] + t_off, b.l_rows[1] + t1_off, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, 0>(b.c_src_rows[1] + t_off, b.c_src_rows[1] + t1_off, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, 0>(b.r_rows[1] + t_off, b.r_rows[1] + t1_off, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, kBotQRem>(b.l_rows[2] + t_off, b.l_rows[2] + t1_off, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, kBotQRem>(c2_0, c2_1, 0, w);
        accumulate_dense_3x3_row_dual_tile<1, kBotQRem>(b.r_rows[2] + t_off, b.r_rows[2] + t1_off, 0, w);

        uint8_t * d0 = dst + t_off;
        uint8_t * d1 = d0 + kTileBytes;
        asm volatile(
            "mxmem(%[d0], %[z]):after:sat.ub = acc\n"
            "mxmem(%[d1], %[z]):after:sat.ub = acc\n"
            :
            : [d0] "r"(d0), [d1] "r"(d1), [z] "r"(zero)
            : "memory");
    }
    if (t < tiles) {
        const size_t t_off = static_cast<size_t>(t) * kTileBytes;
        const uint8_t * w = w_col;
        const uint8_t * c0 = (b.top_oob && t < kPadTopTiles) ? (b.c_top_border + t_off) : (b.c_src_rows[0] + t_off);
        const uint8_t * c2 = (b.bot_oob && t >= kBotOobStart)
                                 ? (b.c_bot_border + static_cast<size_t>(t - kBotOobStart) * kTileBytes)
                                 : (b.c_src_rows[2] + t_off);
        accumulate_dense_3x3_row_single<1, kTopQRem>(b.l_rows[0] + t_off, 0, w);
        accumulate_dense_3x3_row_single<1, kTopQRem>(c0, 0, w);
        accumulate_dense_3x3_row_single<1, kTopQRem>(b.r_rows[0] + t_off, 0, w);
        accumulate_dense_3x3_row_single<1, 0>(b.l_rows[1] + t_off, 0, w);
        accumulate_dense_3x3_row_single<1, 0>(b.c_src_rows[1] + t_off, 0, w);
        accumulate_dense_3x3_row_single<1, 0>(b.r_rows[1] + t_off, 0, w);
        accumulate_dense_3x3_row_single<1, kBotQRem>(b.l_rows[2] + t_off, 0, w);
        accumulate_dense_3x3_row_single<1, kBotQRem>(c2, 0, w);
        accumulate_dense_3x3_row_single<1, kBotQRem>(b.r_rows[2] + t_off, 0, w);
        uint8_t * d0 = dst + t_off;
        asm volatile("mxmem(%[d0], %[z]):after:sat.ub = acc\n" : : [d0] "r"(d0), [z] "r"(zero) : "memory");
    }
}

[[gnu::always_inline]] inline void multiply_dw7x7_toeplitz_pair_saturated(const uint8_t * act_base,
                                                                          const uint8_t * w_base,
                                                                          const uint8_t * bias_base, uint8_t * dst_base,
                                                                          int pairs) {
    if (pairs <= 0) return;
    const uint32_t ar = 0x07feu;
    const uint32_t wr = kWeightTileBytes - 1;
    const uint32_t zero = 0;
    const uint8_t * a0_ev = act_base;
    const uint8_t * a0_od = act_base + kTileBytes;
    const uint8_t * a1_ev = act_base + 2 * kTileBytes;
    const uint8_t * a1_od = act_base + 3 * kTileBytes;
    const uint8_t * w0 = w_base;
    const uint8_t * w1 = w_base + 7 * kWeightTileBytes;
    const uint8_t * b0 = bias_base;
    const uint8_t * b1 = bias_base + kBiasBlockBytes;
    uint8_t * d0 = dst_base;
    uint8_t * d1 = dst_base + kTileBytes;
    asm volatile(
        "loop0(1f, %[pairs])\n"
        "1:\n"
        "{\n"
        " activation.ub = mxmem(%[a0e], %[ar]):single\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[a0e] = add(%[a0e], #2)\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1e], %[ar]):single\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[a1e] = add(%[a1e], #2)\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a0o], %[ar]):single\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[a0o] = add(%[a0o], #2)\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1o], %[ar]):single\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[a1o] = add(%[a1o], #2)\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a0e], %[ar]):single\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[a0e] = add(%[a0e], #126)\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1e], %[ar]):single\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[a1e] = add(%[a1e], #126)\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a0o], %[ar]):single\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[a0o] = add(%[a0o], #126)\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1o], %[ar]):single\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[a1o] = add(%[a1o], #126)\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a0e], %[ar]):single\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[a0e] = add(%[a0e], #2)\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1e], %[ar]):single\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[a1e] = add(%[a1e], #2)\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a0o], %[ar]):single\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[a0o] = add(%[a0o], #8064)\n"
        " %[w0] = add(%[w0], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1o], %[ar]):single\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[a1o] = add(%[a1o], #8064)\n"
        " %[w1] = add(%[w1], #1024)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a0e], %[ar]):single\n"
        " weight.b = mxmem(%[w0], %[wr])\n"
        " %[a0e] = add(%[a0e], #8062)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " activation.ub = mxmem(%[a1e], %[ar]):single\n"
        " weight.b = mxmem(%[w1], %[wr])\n"
        " %[a1e] = add(%[a1e], #8062)\n"
        "}\n"
        "mxswapacc\n"
        "{\n"
        " bias = mxmem2(%[b0])\n"
        " %[w0] = add(%[w0], #8192)\n"
        " %[b0] = add(%[b0], #512)\n"
        "}\n"
        "{\n"
        " mxmem(%[d0], %[z]):after:sat.ub = acc\n"
        " %[w1] = add(%[w1], #8192)\n"
        " %[d0] = add(%[d0], #4096)\n"
        "}\n"
        "{\n"
        " bias = mxmem2(%[b1])\n"
        " %[b1] = add(%[b1], #512)\n"
        "}\n"
        "{\n"
        " mxmem(%[d1], %[z]):after:sat.ub = acc\n"
        " %[d1] = add(%[d1], #4096)\n"
        "}:endloop0\n"
        : [a0e] "+&r"(a0_ev), [a0o] "+&r"(a0_od), [a1e] "+&r"(a1_ev), [a1o] "+&r"(a1_od), [w0] "+&r"(w0),
          [w1] "+&r"(w1), [b0] "+&r"(b0), [b1] "+&r"(b1), [d0] "+&r"(d0), [d1] "+&r"(d1)
        : [ar] "r"(ar), [wr] "r"(wr), [z] "r"(zero), [pairs] "r"(pairs)
        : "lc0", "sa0", "memory");
}

template <int kW>
[[gnu::always_inline]] inline Mask row_tail_valid_mask() {
    constexpr int kRem = kW & 3;
    static_assert(kRem != 0);
    constexpr uint32_t kPattern = (kRem == 1) ? 0x000000FFu : ((kRem == 2) ? 0x0000FFFFu : 0x00FFFFFFu);
    return vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(kPattern)) > Vector<uint8_t>::zero();
}

template <int kW>
[[gnu::always_inline]] inline Vector<uint8_t> load_quad_clamped(const Vector<uint8_t> * row, int xq,
                                                                Vector<uint8_t> pad) {
    constexpr int kRq = row_quads_of(kW);
    if (xq < 0 || xq >= kRq) return pad;
    const Vector<uint8_t> v = row[xq];
    if constexpr ((kW & 3) != 0) {
        if (xq == kRq - 1) return vector::select(row_tail_valid_mask<kW>(), v, pad);
    }
    return v;
}

template <int kRq>
[[gnu::always_inline]] inline void shift_row_run_exact(const Vector<uint8_t> * __restrict src_row, int xq0, int run_q,
                                                       Vector<uint8_t> pad, Vector<uint8_t> pattern0,
                                                       Vector<uint8_t> zero, Mask mask0,
                                                       Vector<uint8_t> * __restrict out_l,
                                                       Vector<uint8_t> * __restrict out_c,
                                                       Vector<uint8_t> * __restrict out_r) {
    const Vector<uint8_t> lb = (xq0 > 0) ? src_row[xq0 - 1] : pad;
    const Vector<uint8_t> rb = (xq0 + run_q < kRq) ? src_row[xq0 + run_q] : pad;
    if (run_q >= 4) {
        if ((run_q & 1) == 0) {
            shift_quads_all_taps_even(src_row + xq0, lb, rb, pattern0, zero, out_l, out_c, out_r, run_q);
            return;
        }
        const int even_q = run_q - 1;
        const Vector<uint8_t> last_v = src_row[xq0 + even_q];
        const Vector<uint8_t> prev_v = src_row[xq0 + even_q - 1];
        shift_quads_all_taps_even(src_row + xq0, lb, last_v, pattern0, zero, out_l, out_c, out_r, even_q);
        out_l[even_q] =
            vector::select(mask0, vector::rotate_right_bytes(prev_v, 3), vector::rotate_right_bytes(last_v, 127));
        out_c[even_q] = last_v;
        out_r[even_q] = vector::reinterpret<uint8_t>(
            vector::add_shifted_left(vector::reinterpret<int32_t>(vector::reinterpret<uint32_t>(last_v) >> 8),
                                     vector::reinterpret<int32_t>(rb), 24));
        return;
    }
    Vector<uint8_t> prev = lb;
    Vector<uint8_t> cur = src_row[xq0];
    for (int i = 0; i < run_q; i++) {
        const Vector<uint8_t> nxt = (i + 1 < run_q) ? src_row[xq0 + i + 1] : rb;
        out_l[i] = vector::select(mask0, vector::rotate_right_bytes(prev, 3), vector::rotate_right_bytes(cur, 127));
        out_c[i] = cur;
        out_r[i] = vector::reinterpret<uint8_t>(
            vector::add_shifted_left(vector::reinterpret<int32_t>(vector::reinterpret<uint32_t>(cur) >> 8),
                                     vector::reinterpret<int32_t>(nxt), 24));
        prev = cur;
        cur = nxt;
    }
}

template <int kRq>
[[gnu::always_inline]] inline void shift_row_run_lr_exact(const Vector<uint8_t> * __restrict src_row, int xq0,
                                                          int run_q, Vector<uint8_t> pad, Vector<uint8_t> pattern0,
                                                          Vector<uint8_t> zero, Mask mask0,
                                                          Vector<uint8_t> * __restrict out_l,
                                                          Vector<uint8_t> * __restrict out_r) {
    const Vector<uint8_t> lb = (xq0 > 0) ? src_row[xq0 - 1] : pad;
    const Vector<uint8_t> rb = (xq0 + run_q < kRq) ? src_row[xq0 + run_q] : pad;
    if (run_q >= 4) {
        if ((run_q & 1) == 0) {
            shift_quads_left_right_even(src_row + xq0, lb, rb, pattern0, zero, out_l, out_r, run_q);
            return;
        }
        const int even_q = run_q - 1;
        const Vector<uint8_t> last_v = src_row[xq0 + even_q];
        const Vector<uint8_t> prev_v = src_row[xq0 + even_q - 1];
        shift_quads_left_right_even(src_row + xq0, lb, last_v, pattern0, zero, out_l, out_r, even_q);
        out_l[even_q] =
            vector::select(mask0, vector::rotate_right_bytes(prev_v, 3), vector::rotate_right_bytes(last_v, 127));
        out_r[even_q] = vector::reinterpret<uint8_t>(
            vector::add_shifted_left(vector::reinterpret<int32_t>(vector::reinterpret<uint32_t>(last_v) >> 8),
                                     vector::reinterpret<int32_t>(rb), 24));
        return;
    }
    Vector<uint8_t> prev = lb;
    Vector<uint8_t> cur = src_row[xq0];
    for (int i = 0; i < run_q; i++) {
        const Vector<uint8_t> nxt = (i + 1 < run_q) ? src_row[xq0 + i + 1] : rb;
        out_l[i] = vector::select(mask0, vector::rotate_right_bytes(prev, 3), vector::rotate_right_bytes(cur, 127));
        out_r[i] = vector::reinterpret<uint8_t>(
            vector::add_shifted_left(vector::reinterpret<int32_t>(vector::reinterpret<uint32_t>(cur) >> 8),
                                     vector::reinterpret<int32_t>(nxt), 24));
        prev = cur;
        cur = nxt;
    }
}

}
