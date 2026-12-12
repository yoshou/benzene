#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"

namespace benzene::tile::native_int8 {

using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr size_t kTileBytes = tile::kTileBytes;
constexpr size_t kWeightTileBytes = tile::int8::kWeightBytes;
constexpr size_t kBiasBlockBytes = 256;
constexpr int kTileVectors = tile::int8::kVectors;

[[gnu::always_inline]] inline void pause_thread() {
    asm volatile("pause(#32)" ::: "memory");
}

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

constexpr int full_segments_of(int width) {
    return uses_half_tail(width) ? (width >> 6) : segments_of(width);
}

constexpr size_t native_map_bytes(int height, int width, int channels) {
    return static_cast<size_t>(channels / 32) * static_cast<size_t>(plane_quads_of(height, width)) *
               vector::kVectorBytes +
           kTileBytes;
}

inline int needed_producer_tiles(int tile_index, int height, int row_quads) {
    const int last_quad = 16 * tile_index + 15;
    int max_y = last_quad / row_quads + 1;
    if (max_y >= height) max_y = height - 1;
    const int last_needed_quad = (max_y + 1) * row_quads - 1;
    return last_needed_quad / 16 + 1;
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

inline bool is_dead_zero_weight_channel(const uint8_t * column_ddr, int k_tiles, int channel) {
    for (int t = 0; t < k_tiles; t++) {
        const auto * words = reinterpret_cast<const uint32_t *>(column_ddr + static_cast<size_t>(t) * kTileBytes);
        for (int g = 0; g < 8; g++) {
            if (words[g * 32 + channel] != 0) return false;
        }
    }
    return true;
}

inline bool column_block_fits_saturated(const uint8_t * column_ddr, int k_tiles) {
    const uint8_t * output_ddr = column_ddr + static_cast<size_t>(k_tiles) * kTileBytes;
    const auto * tail = reinterpret_cast<const float *>(output_ddr + 1024);
    const auto * words = reinterpret_cast<const uint32_t *>(output_ddr);
    for (int c = 0; c < 32; c++) {
        if (tail[4 * c] * 512.0f > 65504.0f) {
            const bool dead = tail[128 + 4 * c] <= 0.0f && static_cast<int32_t>(words[32 + c]) == 0 &&
                              is_dead_zero_weight_channel(column_ddr, k_tiles, c);
            if (!dead) return false;
        }
    }
    return true;
}

inline void build_saturated_bias_from_ddr(const uint8_t * column_ddr, int k_tiles, uint8_t * destination_256) {
    alignas(128) uint8_t block[kTileBytes];
    memcpy(block, column_ddr + static_cast<size_t>(k_tiles) * kTileBytes, kTileBytes);
    const auto * tail = reinterpret_cast<const float *>(block + 1024);
    const auto * initial_words = reinterpret_cast<const uint32_t *>(block);
    bool dead[32]{};
    for (int c = 0; c < 32; c++) {
        if (tail[4 * c] * 512.0f > 65504.0f && tail[128 + 4 * c] <= 0.0f &&
            static_cast<int32_t>(initial_words[32 + c]) == 0 && is_dead_zero_weight_channel(column_ddr, k_tiles, c)) {
            dead[c] = true;
        }
    }
    tile::int8::build_saturated_block(block);
    auto * words = reinterpret_cast<uint32_t *>(block);
    for (int c = 0; c < 32; c++) {
        if (dead[c]) {
            words[c] = 0;
            words[32 + c] = 0;
        }
    }
    memcpy(destination_256, block, kBiasBlockBytes);
}

inline Vector<float> load_output_constant(const uint8_t * stream, int k_tiles, int column_block, int offset_floats) {
    const size_t column_block_bytes = static_cast<size_t>(k_tiles + 1) * kTileBytes;
    const auto * line =
        reinterpret_cast<const float *>(stream + static_cast<size_t>(column_block) * column_block_bytes +
                                        static_cast<size_t>(k_tiles) * kTileBytes + 1024) +
        offset_floats;
    const Vector<float> * v = vector::vectors(line);
    return vector::deinterleave(vector::deinterleave(v[3], v[2]).low(), vector::deinterleave(v[1], v[0]).low()).low();
}

struct SaturatedLayerEntry {
    const uint8_t * key = nullptr;
    int k_tiles = 0;
    int column_blocks = 0;
    bool allow_fp32_fallback = false;
    int fp32_count = 0;
    uint32_t saturated_mask = 0;
    uint8_t fp32_slot[32]{};
    runtime::HeapArray<uint8_t> bias_blocks;

    bool is_saturated(int cb) const { return ((saturated_mask >> cb) & 1u) != 0; }
    const uint8_t * bias() const { return bias_blocks.get(); }
};

struct Fp32ConstantsEntry {
    const uint8_t * key = nullptr;
    int k_tiles = 0;
    int column_blocks = 0;
    runtime::HeapArray<Vector<float>> constants;
};

struct SaturatedBiasCache {
    static constexpr int kMaximumSaturatedEntries = 64;
    static constexpr int kMaximumFp32Entries = 16;

    uint64_t generation = 0;

    SaturatedLayerEntry saturated[kMaximumSaturatedEntries];
    int saturated_count = 0;
    int saturated_evict = 0;

    Fp32ConstantsEntry fp32[kMaximumFp32Entries];
    int fp32_count = 0;
    int fp32_evict = 0;

    void sync_generation(uint64_t current_generation) {
        if (generation == current_generation) return;
        generation = current_generation;
        saturated_count = 0;
        saturated_evict = 0;
        fp32_count = 0;
        fp32_evict = 0;
    }

    const SaturatedLayerEntry * get_saturated(const uint8_t * ddr_weights, int k_tiles, int column_blocks,
                                              bool allow_fp32_fallback) {
        for (int i = 0; i < saturated_count; i++) {
            const SaturatedLayerEntry & entry = saturated[i];
            if (entry.key == ddr_weights && entry.k_tiles == k_tiles && entry.column_blocks == column_blocks &&
                entry.allow_fp32_fallback == allow_fp32_fallback) {
                return &entry;
            }
        }
        int slot = saturated_count < kMaximumSaturatedEntries ? saturated_count++ : saturated_evict;
        if (saturated_count == kMaximumSaturatedEntries) {
            saturated_evict = (saturated_evict + 1) % kMaximumSaturatedEntries;
        }
        SaturatedLayerEntry & entry = saturated[slot];
        if (!runtime::allocate_bytes(entry.bias_blocks, static_cast<size_t>(column_blocks) * kBiasBlockBytes, 256)) {
            entry.key = nullptr;
            return nullptr;
        }
        entry.key = ddr_weights;
        entry.k_tiles = k_tiles;
        entry.column_blocks = column_blocks;
        entry.allow_fp32_fallback = allow_fp32_fallback;
        entry.fp32_count = 0;
        entry.saturated_mask = 0;
        const size_t source_column_bytes = static_cast<size_t>(k_tiles + 1) * kTileBytes;
        for (int cb = 0; cb < column_blocks; cb++) {
            const uint8_t * column_ddr = ddr_weights + static_cast<size_t>(cb) * source_column_bytes;
            const bool fits = !allow_fp32_fallback || column_block_fits_saturated(column_ddr, k_tiles);
            if (fits) {
                entry.saturated_mask |= uint32_t{1} << cb;
                build_saturated_bias_from_ddr(column_ddr, k_tiles,
                                              entry.bias_blocks.get() + static_cast<size_t>(cb) * kBiasBlockBytes);
            } else {
                entry.fp32_slot[cb] = static_cast<uint8_t>(entry.fp32_count++);
            }
        }
        return &entry;
    }

    const Vector<float> * get_fp32_constants(const uint8_t * ddr_weights, int k_tiles, int column_blocks) {
        for (int i = 0; i < fp32_count; i++) {
            const Fp32ConstantsEntry & entry = fp32[i];
            if (entry.key == ddr_weights && entry.k_tiles == k_tiles && entry.column_blocks == column_blocks) {
                return entry.constants.get();
            }
        }
        int slot = fp32_count < kMaximumFp32Entries ? fp32_count++ : fp32_evict;
        if (fp32_count == kMaximumFp32Entries) {
            fp32_evict = (fp32_evict + 1) % kMaximumFp32Entries;
        }
        Fp32ConstantsEntry & entry = fp32[slot];
        if (!runtime::allocate(entry.constants, static_cast<size_t>(2 * column_blocks), 128)) {
            entry.key = nullptr;
            return nullptr;
        }
        entry.key = ddr_weights;
        entry.k_tiles = k_tiles;
        entry.column_blocks = column_blocks;
        const size_t source_column_bytes = static_cast<size_t>(k_tiles + 1) * kTileBytes;
        for (int cb = 0; cb < column_blocks; cb++) {
            const auto * base =
                reinterpret_cast<const float *>(ddr_weights + static_cast<size_t>(cb) * source_column_bytes +
                                                static_cast<size_t>(k_tiles) * kTileBytes + 1024);
            entry.constants[2 * cb] = vector::load_unaligned<float>(base);
            entry.constants[2 * cb + 1] = vector::load_unaligned<float>(base + 32);
        }
        return entry.constants.get();
    }
};

template <int kKTiles>
[[gnu::always_inline]] inline void multiply_packed_pair_saturated_tile(const uint8_t * activations,
                                                                       const uint8_t * weights0,
                                                                       const uint8_t * weights1, const uint8_t * bias0,
                                                                       const uint8_t * bias1, uint8_t * destination0,
                                                                       uint8_t * destination1) {
    static_assert(kKTiles % 2 == 0);
    const uint8_t * activation_cursor = activations;
    const uint8_t * weight0_cursor = weights0;
    const uint8_t * weight1_cursor = weights1;
    for (int t = 0; t < kKTiles; t += 2) {
        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
        tile::swap_accumulator();
        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
        activation_cursor += kTileBytes;
        weight0_cursor += kWeightTileBytes;
        weight1_cursor += kWeightTileBytes;

        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
        tile::swap_accumulator();
        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
        activation_cursor += kTileBytes;
        weight0_cursor += kWeightTileBytes;
        weight1_cursor += kWeightTileBytes;
    }
    tile::load_output_block(bias0);
    tile::store_uint8_saturated(destination0);
    tile::load_output_block(bias1);
    tile::store_uint8_saturated(destination1);
}

template <int kKTiles>
[[gnu::always_inline]] inline void multiply_packed_saturated_tile(const uint8_t * activations, const uint8_t * weights,
                                                                  const uint8_t * bias_blocks, int column_blocks,
                                                                  uint8_t * destination, size_t block_stride) {
    constexpr size_t kColumnBytes = packed_weight_column_bytes<kKTiles>();
    if constexpr (kKTiles >= 2 && kKTiles % 2 == 0) {
        int cb = 0;
        for (; cb + 1 < column_blocks; cb += 2) {
            multiply_packed_pair_saturated_tile<kKTiles>(activations, weights + static_cast<size_t>(cb) * kColumnBytes,
                                                         weights + static_cast<size_t>(cb + 1) * kColumnBytes,
                                                         bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes,
                                                         bias_blocks + static_cast<size_t>(cb + 1) * kBiasBlockBytes,
                                                         destination + static_cast<size_t>(cb) * block_stride,
                                                         destination + static_cast<size_t>(cb + 1) * block_stride);
        }
        if (cb < column_blocks) {
            constexpr int kPerLoad = tile::tiles_per_load(kKTiles);
            const uint8_t * column = weights + static_cast<size_t>(cb) * kColumnBytes;
            for (int first = 0; first < kKTiles; first += kPerLoad) {
                const int count = kKTiles - first < kPerLoad ? kKTiles - first : kPerLoad;
                tile::multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
                                                 static_cast<uint32_t>(count) * kTileBytes - 1,
                                                 column + static_cast<size_t>(first) * kWeightTileBytes,
                                                 static_cast<uint32_t>(count) * kWeightTileBytes - 1);
            }
            tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
            tile::store_uint8_saturated(destination + static_cast<size_t>(cb) * block_stride);
        }
        return;
    }
    constexpr int kPerLoad = tile::tiles_per_load(kKTiles);
    for (int cb = 0; cb < column_blocks; cb++) {
        const uint8_t * column = weights + static_cast<size_t>(cb) * kColumnBytes;
        for (int first = 0; first < kKTiles; first += kPerLoad) {
            const int count = kKTiles - first < kPerLoad ? kKTiles - first : kPerLoad;
            tile::multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
                                             static_cast<uint32_t>(count) * kTileBytes - 1,
                                             column + static_cast<size_t>(first) * kWeightTileBytes,
                                             static_cast<uint32_t>(count) * kWeightTileBytes - 1);
        }
        tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
        tile::store_uint8_saturated(destination + static_cast<size_t>(cb) * block_stride);
    }
}

template <int kKTiles>
[[gnu::always_inline]] inline void multiply_packed_int32_tile(const uint8_t * activations, const uint8_t * weights,
                                                              int column_blocks, uint8_t * destination_sums) {
    constexpr size_t kColumnBytes = packed_column_block_bytes<kKTiles>();
    constexpr size_t kOutputOffset = packed_weight_column_bytes<kKTiles>();
    constexpr int kPerLoad = tile::tiles_per_load(kKTiles);
    for (int cb = 0; cb < column_blocks; cb++) {
        const uint8_t * column = weights + static_cast<size_t>(cb) * kColumnBytes;
        for (int first = 0; first < kKTiles; first += kPerLoad) {
            const int count = kKTiles - first < kPerLoad ? kKTiles - first : kPerLoad;
            tile::multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
                                             static_cast<uint32_t>(count) * kTileBytes - 1,
                                             column + static_cast<size_t>(first) * kWeightTileBytes,
                                             static_cast<uint32_t>(count) * kWeightTileBytes - 1);
        }
        tile::int8::store_int32_as_uint8_slices(destination_sums + static_cast<size_t>(cb) * 4 * kTileBytes,
                                                column + kOutputOffset);
    }
}

template <int kKTiles>
[[gnu::always_inline]] inline void multiply_packed_mixed_tile(const uint8_t * activations, const uint8_t * weights,
                                                              const SaturatedLayerEntry & entry,
                                                              const uint8_t * bias_blocks, int column_blocks,
                                                              uint8_t * saturated_destination, size_t block_stride,
                                                              uint8_t * fp32_sums) {
    constexpr size_t kColumnBytes = packed_column_block_bytes<kKTiles>();
    constexpr size_t kOutputOffset = packed_weight_column_bytes<kKTiles>();
    constexpr int kPerLoad = tile::tiles_per_load(kKTiles);
    for (int cb = 0; cb < column_blocks; cb++) {
        const uint8_t * column = weights + static_cast<size_t>(cb) * kColumnBytes;
        for (int first = 0; first < kKTiles; first += kPerLoad) {
            const int count = kKTiles - first < kPerLoad ? kKTiles - first : kPerLoad;
            tile::multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
                                             static_cast<uint32_t>(count) * kTileBytes - 1,
                                             column + static_cast<size_t>(first) * kWeightTileBytes,
                                             static_cast<uint32_t>(count) * kWeightTileBytes - 1);
        }
        if (entry.is_saturated(cb)) {
            tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
            tile::store_uint8_saturated(saturated_destination + static_cast<size_t>(cb) * block_stride);
        } else {
            tile::int8::store_int32_as_uint8_slices(
                fp32_sums + static_cast<size_t>(entry.fp32_slot[cb]) * 4 * kTileBytes, column + kOutputOffset);
        }
    }
}

template <int kRowTiles>
[[gnu::always_inline]] inline void accumulate_packed_pair_row(const uint8_t * activation_cursor,
                                                              const uint8_t *& weight0_cursor,
                                                              const uint8_t *& weight1_cursor) {
    static_assert(kRowTiles % 2 == 0);
    for (int t = 0; t < kRowTiles; t += 2) {
        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
        tile::swap_accumulator();
        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
        activation_cursor += kTileBytes;
        weight0_cursor += kWeightTileBytes;
        weight1_cursor += kWeightTileBytes;

        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
        tile::swap_accumulator();
        tile::multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
        activation_cursor += kTileBytes;
        weight0_cursor += kWeightTileBytes;
        weight1_cursor += kWeightTileBytes;
    }
}

template <int kRowTiles>
[[gnu::always_inline]] inline void multiply_packed_pair_saturated_3row(
    const uint8_t * top_row, const uint8_t * middle_row, const uint8_t * bottom_row, const uint8_t * weights0,
    const uint8_t * weights1, const uint8_t * bias0, const uint8_t * bias1, uint8_t * destination0,
    uint8_t * destination1) {
    static_assert(kRowTiles % 2 == 0);
    const uint8_t * weight0_cursor = weights0;
    const uint8_t * weight1_cursor = weights1;
    accumulate_packed_pair_row<kRowTiles>(top_row, weight0_cursor, weight1_cursor);
    accumulate_packed_pair_row<kRowTiles>(middle_row, weight0_cursor, weight1_cursor);
    accumulate_packed_pair_row<kRowTiles>(bottom_row, weight0_cursor, weight1_cursor);
    tile::load_output_block(bias0);
    tile::store_uint8_saturated(destination0);
    tile::load_output_block(bias1);
    tile::store_uint8_saturated(destination1);
}

template <int kRowTiles>
[[gnu::always_inline]] inline void multiply_packed_saturated_3row(const uint8_t * top_row, const uint8_t * middle_row,
                                                                  const uint8_t * bottom_row, const uint8_t * weights,
                                                                  const uint8_t * bias_blocks, int column_blocks,
                                                                  uint8_t * destination, size_t block_stride) {
    constexpr size_t kColumnBytes = packed_weight_column_bytes<3 * kRowTiles>();
    if constexpr (kRowTiles % 2 == 0) {
        int cb = 0;
        for (; cb + 1 < column_blocks; cb += 2) {
            multiply_packed_pair_saturated_3row<kRowTiles>(top_row, middle_row, bottom_row,
                                                           weights + static_cast<size_t>(cb) * kColumnBytes,
                                                           weights + static_cast<size_t>(cb + 1) * kColumnBytes,
                                                           bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes,
                                                           bias_blocks + static_cast<size_t>(cb + 1) * kBiasBlockBytes,
                                                           destination + static_cast<size_t>(cb) * block_stride,
                                                           destination + static_cast<size_t>(cb + 1) * block_stride);
        }
        if (cb < column_blocks) {
            const uint8_t * rows[3] = {top_row, middle_row, bottom_row};
            const uint8_t * column = weights + static_cast<size_t>(cb) * kColumnBytes;
            for (int r = 0; r < 3; r++) {
                tile::multiply_uint8_int8_packed(rows[r], static_cast<uint32_t>(kRowTiles) * kTileBytes - 1,
                                                 column + static_cast<size_t>(r * kRowTiles) * kWeightTileBytes,
                                                 static_cast<uint32_t>(kRowTiles) * kWeightTileBytes - 1);
            }
            tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
            tile::store_uint8_saturated(destination + static_cast<size_t>(cb) * block_stride);
        }
        return;
    }
    const uint8_t * rows[3] = {top_row, middle_row, bottom_row};
    for (int cb = 0; cb + 1 < column_blocks; cb += 2) {
        const uint8_t * w0 = weights + static_cast<size_t>(cb) * kColumnBytes;
        const uint8_t * w1 = weights + static_cast<size_t>(cb + 1) * kColumnBytes;
        int phase = 0;
        for (int r = 0; r < 3; r++) {
            const uint8_t * act = rows[r];
            for (int t = 0; t < kRowTiles; t++) {
                if ((phase & 1) == 0) {
                    tile::multiply_uint8_int8_packed(act, kTileBytes - 1, w0, kWeightTileBytes - 1);
                    tile::swap_accumulator();
                    tile::multiply_uint8_int8_packed(act, kTileBytes - 1, w1, kWeightTileBytes - 1);
                } else {
                    tile::multiply_uint8_int8_packed(act, kTileBytes - 1, w1, kWeightTileBytes - 1);
                    tile::swap_accumulator();
                    tile::multiply_uint8_int8_packed(act, kTileBytes - 1, w0, kWeightTileBytes - 1);
                }
                act += kTileBytes;
                w0 += kWeightTileBytes;
                w1 += kWeightTileBytes;
                phase++;
            }
        }
        if ((phase & 1) != 0) tile::swap_accumulator();
        tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
        tile::store_uint8_saturated(destination + static_cast<size_t>(cb) * block_stride);
        tile::load_output_block(bias_blocks + static_cast<size_t>(cb + 1) * kBiasBlockBytes);
        tile::store_uint8_saturated(destination + static_cast<size_t>(cb + 1) * block_stride);
    }
    if ((column_blocks & 1) != 0) {
        const int cb = column_blocks - 1;
        const uint8_t * column = weights + static_cast<size_t>(cb) * kColumnBytes;
        for (int r = 0; r < 3; r++) {
            tile::multiply_uint8_int8_packed(rows[r], static_cast<uint32_t>(kRowTiles) * kTileBytes - 1,
                                             column + static_cast<size_t>(r * kRowTiles) * kWeightTileBytes,
                                             static_cast<uint32_t>(kRowTiles) * kWeightTileBytes - 1);
        }
        tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
        tile::store_uint8_saturated(destination + static_cast<size_t>(cb) * block_stride);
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

inline void pack_single_channel_row(const uint8_t * image, int height, int width, int y,
                                    Vector<uint8_t> * __restrict destination) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const int segments = segments_of(width);
    const int chunks = (width + 127) / 128;
    const bool aligned = (width & 127) == 0 && (reinterpret_cast<uintptr_t>(image) & 127) == 0;
    const uint8_t * rows[3];
    for (int dy = 0; dy < 3; dy++) {
        const int source_y = y + dy - 1;
        rows[dy] = source_y >= 0 && source_y < height ? image + static_cast<size_t>(source_y) * width : nullptr;
    }

    const auto load_chunk = [&] [[gnu::always_inline]] (const uint8_t * row, int offset) {
        if (aligned) return vector::load<uint8_t>(row + offset);
        Vector<uint8_t> loaded = vector::load_unaligned<uint8_t>(row + offset);
        if (width - offset < 128) loaded = vector::select(Mask::first_bytes(width - offset), loaded, zero);
        return loaded;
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
        finish_single_channel_tile(low_words, destination + static_cast<size_t>(2 * chunk) * kTileVectors);

        if (2 * chunk + 1 < segments) {
            const Vector<uint8_t> high_words[8] = {w0.high(), w1.high(), w2.high(), zero,
                                                   w4.high(), zero,      w6.high(), zero};
            finish_single_channel_tile(high_words, destination + static_cast<size_t>(2 * chunk + 1) * kTileVectors);
        }

        for (int dy = 0; dy < 3; dy++) {
            previous[dy] = current[dy];
            current[dy] = next[dy];
        }
    }
}

[[gnu::always_inline]] inline void shift_full_native_tile_left_right(const Vector<uint8_t> * __restrict center,
                                                                     Vector<uint8_t> left_border,
                                                                     Vector<uint8_t> right_border, Mask mask_byte0,
                                                                     Vector<uint8_t> * __restrict output_left,
                                                                     Vector<uint8_t> * __restrict output_right) {
    Vector<uint8_t> previous = left_border;
    Vector<uint8_t> current = center[0];
#pragma clang loop unroll(full)
    for (int quad = 0; quad < 15; quad++) {
        const Vector<uint8_t> next = center[quad + 1];
        output_left[quad] = vector::select(mask_byte0, vector::rotate_right_bytes(previous, 3),
                                           vector::rotate_right_bytes(current, 127));
        const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
        const Vector<uint32_t> next32 = vector::reinterpret<uint32_t>(next);
        output_right[quad] = vector::reinterpret<uint8_t>((current32 >> 8) | (next32 << 24));
        previous = current;
        current = next;
    }
    output_left[15] =
        vector::select(mask_byte0, vector::rotate_right_bytes(previous, 3), vector::rotate_right_bytes(current, 127));
    const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
    const Vector<uint32_t> next32 = vector::reinterpret<uint32_t>(right_border);
    output_right[15] = vector::reinterpret<uint8_t>((current32 >> 8) | (next32 << 24));
}

[[gnu::always_inline]] inline void shift_full_native_tile_all_taps(const Vector<uint8_t> * __restrict source,
                                                                   Vector<uint8_t> left_border,
                                                                   Vector<uint8_t> right_border, Mask mask_byte0,
                                                                   Vector<uint8_t> * __restrict output_left,
                                                                   Vector<uint8_t> * __restrict output_center,
                                                                   Vector<uint8_t> * __restrict output_right) {
    Vector<uint8_t> previous = left_border;
    Vector<uint8_t> current = source[0];
#pragma clang loop unroll(full)
    for (int quad = 0; quad < 15; quad++) {
        const Vector<uint8_t> next = source[quad + 1];
        output_left[quad] = vector::select(mask_byte0, vector::rotate_right_bytes(previous, 3),
                                           vector::rotate_right_bytes(current, 127));
        output_center[quad] = current;
        const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
        const Vector<uint32_t> next32 = vector::reinterpret<uint32_t>(next);
        output_right[quad] = vector::reinterpret<uint8_t>((current32 >> 8) | (next32 << 24));
        previous = current;
        current = next;
    }
    output_left[15] =
        vector::select(mask_byte0, vector::rotate_right_bytes(previous, 3), vector::rotate_right_bytes(current, 127));
    output_center[15] = current;
    const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
    const Vector<uint32_t> next32 = vector::reinterpret<uint32_t>(right_border);
    output_right[15] = vector::reinterpret<uint8_t>((current32 >> 8) | (next32 << 24));
}

template <int kQuads>
inline void shift_partial_quads_all_taps(const Vector<uint8_t> * __restrict source, Vector<uint8_t> left_border,
                                         Vector<uint8_t> pad_vector, int valid_pixels, Mask mask_byte0,
                                         Vector<uint8_t> * __restrict output_left,
                                         Vector<uint8_t> * __restrict output_center,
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
        const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
        const Vector<uint32_t> next32 = vector::reinterpret<uint32_t>(next);
        output_right[quad] = vector::reinterpret<uint8_t>((current32 >> 8) | (next32 << 24));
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
    const Mask mask0 = byte0_mask();

    for (int segment = 0; segment < segments; segment++) {
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        const Vector<uint8_t> * left_segment = segment > 0 ? segment_base - kSegmentVectors : nullptr;
        const Vector<uint8_t> * right_segment = segment + 1 < segments ? segment_base + kSegmentVectors : nullptr;
        const int valid_pixels = width - 64 * segment < 64 ? width - 64 * segment : 64;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
            const Vector<uint8_t> left_border =
                left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                        : zero;
            if (valid_pixels == 64) {
                const Vector<uint8_t> right_border =
                    right_segment != nullptr ? right_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors]
                                             : zero;
                shift_full_native_tile_left_right(center, left_border, right_border, mask0, out_left, out_right);
            } else {
                shift_partial_quads_all_taps<16>(center, left_border, zero, valid_pixels, mask0, out_left, center,
                                                 out_right);
            }
        }
    }
}

template <int kChannelBlocks>
inline void shift_hybrid_row_in_place(Vector<uint8_t> * __restrict ring_row, const Vector<uint8_t> * tail_source,
                                      int row_in_pair, int width, int full_segments, bool half_tail, int tail_pixels) {
    constexpr size_t kSegmentVectors = static_cast<size_t>(3 * kChannelBlocks) * kTileVectors;
    constexpr size_t kCenterOffset = static_cast<size_t>(kChannelBlocks) * kTileVectors;
    constexpr size_t kRightOffset = static_cast<size_t>(2 * kChannelBlocks) * kTileVectors;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask mask0 = byte0_mask();

    for (int segment = 0; segment < full_segments; segment++) {
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        const Vector<uint8_t> * left_segment = segment > 0 ? segment_base - kSegmentVectors : nullptr;
        const Vector<uint8_t> * right_segment = segment + 1 < full_segments ? segment_base + kSegmentVectors : nullptr;
        const int valid_pixels = width - 64 * segment < 64 ? width - 64 * segment : 64;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
            const Vector<uint8_t> left_border =
                left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                        : zero;
            if (valid_pixels == 64) {
                Vector<uint8_t> right_border = zero;
                if (right_segment != nullptr) {
                    right_border = right_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors];
                } else if (half_tail) {
                    right_border = tail_source[static_cast<size_t>(cb) * kTileVectors + 8 * row_in_pair];
                    if (tail_pixels < 4) {
                        right_border = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(right_border) &
                                                                    tail_word_mask(tail_pixels));
                    }
                }
                shift_full_native_tile_left_right(center, left_border, right_border, mask0, out_left, out_right);
            } else {
                shift_partial_quads_all_taps<16>(center, left_border, zero, valid_pixels, mask0, out_left, center,
                                                 out_right);
            }
        }
    }
    if (half_tail) {
        Vector<uint8_t> * tail_base = ring_row + static_cast<size_t>(full_segments) * kSegmentVectors;
        const Vector<uint8_t> * left_segment =
            full_segments > 0 ? ring_row + static_cast<size_t>(full_segments - 1) * kSegmentVectors : nullptr;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            const Vector<uint8_t> left_border =
                left_segment != nullptr ? left_segment[kCenterOffset + static_cast<size_t>(cb) * kTileVectors + 15]
                                        : zero;
            const Vector<uint8_t> * source_quads =
                tail_source + static_cast<size_t>(cb) * kTileVectors + 8 * row_in_pair;
            Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * 8;
            Vector<uint8_t> * out_center = out_left + kChannelBlocks * 8;
            Vector<uint8_t> * out_right = out_center + kChannelBlocks * 8;
            shift_partial_quads_all_taps<8>(source_quads, left_border, zero, tail_pixels, mask0, out_left, out_center,
                                            out_right);
        }
    }
}

template <int kChannelBlocks>
inline void shift_native_map_row(const Vector<uint8_t> * __restrict native_map, int row_index, int width, int row_quads,
                                 int plane_quads, int full_segments, bool half_tail, int tail_pixels,
                                 Vector<uint8_t> * __restrict ring_row) {
    constexpr size_t kSegmentVectors = static_cast<size_t>(3 * kChannelBlocks) * kTileVectors;
    constexpr size_t kCenterOffset = static_cast<size_t>(kChannelBlocks) * kTileVectors;
    constexpr size_t kRightOffset = static_cast<size_t>(2 * kChannelBlocks) * kTileVectors;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask mask0 = byte0_mask();
    const int tail_bytes = width & 3;
    const Vector<uint32_t> tail_mask = tail_word_mask(tail_bytes == 0 ? 4 : tail_bytes);

    for (int segment = 0; segment < full_segments; segment++) {
        const int quad_start = 16 * segment;
        const int valid_pixels = width - 64 * segment < 64 ? width - 64 * segment : 64;
        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * kSegmentVectors;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            const Vector<uint8_t> * source_row =
                native_map + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row_index) * row_quads;
            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_center = segment_base + kCenterOffset + static_cast<size_t>(cb) * kTileVectors;
            Vector<uint8_t> * out_right = segment_base + kRightOffset + static_cast<size_t>(cb) * kTileVectors;
            const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
            if (valid_pixels == 64) {
                Vector<uint8_t> right_border = quad_start + 16 < row_quads ? source_row[quad_start + 16] : zero;
                if (tail_bytes != 0 && quad_start + 16 == row_quads - 1) {
                    right_border =
                        vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(right_border) & tail_mask);
                }
                shift_full_native_tile_all_taps(source_row + quad_start, left_border, right_border, mask0, out_left,
                                                out_center, out_right);
            } else {
                shift_partial_quads_all_taps<16>(source_row + quad_start, left_border, zero, valid_pixels, mask0,
                                                 out_left, out_center, out_right);
            }
        }
    }
    if (half_tail) {
        const int quad_start = 16 * full_segments;
        Vector<uint8_t> * tail_base = ring_row + static_cast<size_t>(full_segments) * kSegmentVectors;
        for (int cb = 0; cb < kChannelBlocks; cb++) {
            const Vector<uint8_t> * source_row =
                native_map + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row_index) * row_quads;
            const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
            Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * 8;
            Vector<uint8_t> * out_center = out_left + kChannelBlocks * 8;
            Vector<uint8_t> * out_right = out_center + kChannelBlocks * 8;
            shift_partial_quads_all_taps<8>(source_row + quad_start, left_border, zero, tail_pixels, mask0, out_left,
                                            out_center, out_right);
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

template <int kChannelBlocks, int kRingMask, bool kHasPadding = false>
inline void pack_half_tail_pair(const Vector<uint8_t> * __restrict ring_base, size_t row_vectors,
                                size_t tail_offset_vectors, int height, int pair,
                                Vector<uint8_t> * __restrict destination, const uint8_t * padding_codes = nullptr) {
    constexpr int kTapsPerRow = 3 * kChannelBlocks;
    const int y0 = 2 * pair;
    for (int dy = 0; dy < 3; dy++) {
        const int row_top = y0 + dy - 1;
        const int row_bottom = y0 + dy;
        const Vector<uint8_t> * top_tail =
            row_top >= 0 && row_top < height
                ? ring_base + static_cast<size_t>(row_top & kRingMask) * row_vectors + tail_offset_vectors
                : nullptr;
        const Vector<uint8_t> * bottom_tail =
            row_bottom >= 0 && row_bottom < height
                ? ring_base + static_cast<size_t>(row_bottom & kRingMask) * row_vectors + tail_offset_vectors
                : nullptr;
        if constexpr (!kHasPadding) {
            const Vector<uint8_t> zero = Vector<uint8_t>::zero();
            for (int tap = 0; tap < kTapsPerRow; tap++) {
                Vector<uint8_t> * tile_out = destination + static_cast<size_t>(dy * kTapsPerRow + tap) * kTileVectors;
                if (top_tail != nullptr) {
                    const Vector<uint8_t> * source = top_tail + static_cast<size_t>(tap) * 8;
#pragma clang loop unroll(full)
                    for (int q = 0; q < 8; q++) tile_out[q] = source[q];
                } else {
#pragma clang loop unroll(full)
                    for (int q = 0; q < 8; q++) tile_out[q] = zero;
                }
                if (bottom_tail != nullptr) {
                    const Vector<uint8_t> * source = bottom_tail + static_cast<size_t>(tap) * 8;
#pragma clang loop unroll(full)
                    for (int q = 0; q < 8; q++) tile_out[8 + q] = source[q];
                } else {
#pragma clang loop unroll(full)
                    for (int q = 0; q < 8; q++) tile_out[8 + q] = zero;
                }
            }
        } else {
            for (int cb = 0; cb < kChannelBlocks; cb++) {
                const Vector<uint8_t> pad =
                    padding_codes != nullptr ? native_padding_vector(padding_codes + 32 * cb) : Vector<uint8_t>::zero();
                for (int dx = 0; dx < 3; dx++) {
                    const int tap = dx * kChannelBlocks + cb;
                    Vector<uint8_t> * tile_out =
                        destination + static_cast<size_t>(dy * kTapsPerRow + tap) * kTileVectors;
                    if (top_tail != nullptr) {
                        const Vector<uint8_t> * source = top_tail + static_cast<size_t>(tap) * 8;
#pragma clang loop unroll(full)
                        for (int q = 0; q < 8; q++) tile_out[q] = source[q];
                    } else {
#pragma clang loop unroll(full)
                        for (int q = 0; q < 8; q++) tile_out[q] = pad;
                    }
                    if (bottom_tail != nullptr) {
                        const Vector<uint8_t> * source = bottom_tail + static_cast<size_t>(tap) * 8;
#pragma clang loop unroll(full)
                        for (int q = 0; q < 8; q++) tile_out[8 + q] = source[q];
                    } else {
#pragma clang loop unroll(full)
                        for (int q = 0; q < 8; q++) tile_out[8 + q] = pad;
                    }
                }
            }
        }
    }
}

template <int kChannelBlocks>
[[gnu::noinline]] inline void build_raster_tile_activations(const Vector<uint8_t> * __restrict input, int height,
                                                            int width, int row_quads, int plane_quads, int tile_index,
                                                            Vector<uint8_t> * __restrict activations) {
    constexpr int kKTiles = 9 * kChannelBlocks;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask mask0 = byte0_mask();
    const int tail_bytes = width & 3;
    const Vector<uint32_t> tail_mask = tail_word_mask(tail_bytes == 0 ? 4 : tail_bytes);
    const int total_quads = height * row_quads;

    int quad_offset = 0;
    int global_quad = 16 * tile_index;
    int y = global_quad / row_quads;
    int qx = global_quad - y * row_quads;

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
                    input + static_cast<size_t>(cb) * plane_quads + static_cast<size_t>(row) * row_quads;
                Vector<uint8_t> * out_left =
                    activations + static_cast<size_t>(3 * dy * kChannelBlocks + cb) * kTileVectors + quad_offset;
                Vector<uint8_t> * out_center = out_left + kChannelBlocks * kTileVectors;
                Vector<uint8_t> * out_right = out_center + kChannelBlocks * kTileVectors;

                Vector<uint8_t> previous = qx > 0 ? source_row[qx - 1] : zero;
                Vector<uint8_t> current = source_row[qx];
                if (tail_bytes != 0 && qx == row_quads - 1) {
                    current = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(current) & tail_mask);
                }
                const int inner_end = ends_at_row ? run - 1 : run;
                if (tail_bytes == 0) {
                    for (int i = 0; i < inner_end; i++) {
                        const Vector<uint8_t> next = source_row[qx + i + 1];
                        out_left[i] = vector::select(mask0, vector::rotate_right_bytes(previous, 3),
                                                     vector::rotate_right_bytes(current, 127));
                        out_center[i] = current;
                        const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
                        const Vector<uint32_t> next32 = vector::reinterpret<uint32_t>(next);
                        out_right[i] = vector::reinterpret<uint8_t>((current32 >> 8) | (next32 << 24));
                        previous = current;
                        current = next;
                    }
                } else {
                    for (int i = 0; i < inner_end; i++) {
                        Vector<uint8_t> next = source_row[qx + i + 1];
                        if (qx + i + 1 == row_quads - 1) {
                            next = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(next) & tail_mask);
                        }
                        out_left[i] = vector::select(mask0, vector::rotate_right_bytes(previous, 3),
                                                     vector::rotate_right_bytes(current, 127));
                        out_center[i] = current;
                        const Vector<uint32_t> current32 = vector::reinterpret<uint32_t>(current);
                        const Vector<uint32_t> next32 = vector::reinterpret<uint32_t>(next);
                        out_right[i] = vector::reinterpret<uint8_t>((current32 >> 8) | (next32 << 24));
                        previous = current;
                        current = next;
                    }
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
                                                        int row_quads, int tile_index) {
    constexpr int kChannels = 32 * kChannelBlocks;
    const int total_quads = height * row_quads;
    const int base_quad = 16 * tile_index;
    const int quads = total_quads - base_quad < 16 ? total_quads - base_quad : 16;
    for (int q = 0; q < quads; q++) {
        const int global_quad = base_quad + q;
        const int y = global_quad / row_quads;
        const int x0 = 4 * (global_quad - y * row_quads);
        const int valid = width - x0 < 4 ? width - x0 : 4;
        Vector<uint8_t> blocks[kChannelBlocks];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < kChannelBlocks; cb++)
            blocks[cb] = tile_blocks[static_cast<size_t>(cb) * kTileVectors + q];
        unpack_native_quad_to_hwc<kChannelBlocks>(blocks, hwc_output + static_cast<size_t>(y * width + x0) * kChannels,
                                                  valid);
    }
}

template <int kOutBlocks>
[[gnu::noinline]] inline void write_fp32_tile(const Vector<uint8_t> * __restrict sums,
                                              const Vector<float> * __restrict constants, float * __restrict output,
                                              int height, int width, int row_quads, int unit) {
    constexpr int kOutChannels = 32 * kOutBlocks;
    const int total_quads = height * row_quads;
    const int base_quad = 16 * unit;
    const int quads = total_quads - base_quad < 16 ? total_quads - base_quad : 16;

    for (int q = 0; q < quads; q++) {
        const int global_quad = base_quad + q;
        const int y = global_quad / row_quads;
        const int x0 = 4 * (global_quad - y * row_quads);
        const int valid = width - x0 < 4 ? width - x0 : 4;
        float * pixel_rows = output + static_cast<size_t>(y * width + x0) * kOutChannels;
        for (int cb = 0; cb < kOutBlocks; cb++) {
            Vector<float> rows[4];
            tile::int8::quad_sums(sums + static_cast<size_t>(cb) * 4 * kTileVectors, q, rows);
            const Vector<float> scale = constants[2 * cb];
            const Vector<float> bias = constants[2 * cb + 1];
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
    }
}

template <int kKTiles, int kOutBlocks>
[[gnu::noinline]] inline void convert_int32_blocks_to_native(const SaturatedLayerEntry & entry,
                                                             const uint8_t * ddr_weights, const Vector<uint8_t> * sums,
                                                             Vector<uint8_t> * destination) {
    for (int cb = 0; cb < kOutBlocks; cb++) {
        if (entry.is_saturated(cb)) continue;
        const Vector<uint8_t> * slices = sums + static_cast<size_t>(entry.fp32_slot[cb]) * 4 * kTileVectors;
        Vector<uint8_t> * out = destination + static_cast<size_t>(cb) * kTileVectors;
        const Vector<float> scale = load_output_constant(ddr_weights, kKTiles, cb, 0);
        const Vector<float> bias = load_output_constant(ddr_weights, kKTiles, cb, 128);
        for (int quad = 0; quad < 16; quad++) {
            Vector<float> rows[4];
            tile::int8::quad_sums(slices, quad, rows);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) rows[r] = rows[r] * scale + bias;
            out[quad] = tile::int8::line_of_rows(rows);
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

}
