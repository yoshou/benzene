#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "dsp/primitives/convolution_int8.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"

#pragma GCC visibility push(hidden)

namespace benzene::models::superpoint::native_cnn {

using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr size_t kTileBytes = tile::kTileBytes;
constexpr size_t kWeightTileBytes = tile::int8::kWeightBytes;
constexpr size_t kBiasBlockBytes = 256;
constexpr int kTileVectors = tile::int8::kVectors;
constexpr int kMaximumNativeHeight = 512;
constexpr int kMaximumNativeWidth = 768;

constexpr int kStemRingRows = 16;
constexpr int kStemRingMask = kStemRingRows - 1;
constexpr int kRing1a = 4;
constexpr int kRing1b = 4;
constexpr int kRing2b = 4;

constexpr int kStage3RingRows = 16;
constexpr int kStage3RingMask = kStage3RingRows - 1;
constexpr int kRing3aTail = 4;
constexpr int kRing3b = 4;

constexpr int kRing4 = 3;

constexpr int kMaximumPairs0 = kMaximumNativeHeight / 2;
constexpr int kMaximumPairs1 = kMaximumNativeHeight / 4;
constexpr int kMaximumPairs2 = kMaximumNativeHeight / 8;
constexpr int kMaximumTiles4 = ((kMaximumNativeHeight / 8) * ((kMaximumNativeWidth / 8 + 3) / 4) + 15) / 16;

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

constexpr int row_quads_of(int width) {
    return (width + 3) / 4;
}

constexpr int plane_quads_of(int height, int width) {
    const int total = height * row_quads_of(width);
    return (total + 15) / 16 * 16;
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

template <int kKTiles>
constexpr size_t packed_weight_column_bytes() {
    return ((static_cast<size_t>(kKTiles) * kWeightTileBytes) + kTileBytes - 1) & ~(kTileBytes - 1);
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

constexpr size_t stem_scratch_bytes(int width) {
    const size_t segments0 = static_cast<size_t>(segments_of(width));
    const size_t segments1 = static_cast<size_t>(segments_of(width / 2));
    size_t total = kTileBytes;
    total += packed_weights_only_bytes<1, 2>();
    total += packed_weights_only_bytes<18, 2>();
    total += packed_weights_only_bytes<18, 2>();
    total += packed_weights_only_bytes<18, 2>();
    total += kTileBytes;
    total += 6 * kTileBytes;
    total += static_cast<size_t>(kStemRingRows) * segments0 * 6 * kTileBytes;
    total += static_cast<size_t>(kStemRingRows) * segments1 * 6 * kTileBytes;
    total += static_cast<size_t>(kStemRingRows) * segments1 * 6 * kTileBytes;
    total += static_cast<size_t>(kRing1a) * 2 * segments0 * kTileBytes;
    total += static_cast<size_t>(kRing1b) * 2 * segments0 * 2 * kTileBytes;
    total += static_cast<size_t>(kRing2b) * 2 * segments1 * 2 * kTileBytes;
    return total;
}

constexpr size_t stage3_scratch_bytes(int width) {
    const int width2 = width / 4;
    const size_t full = static_cast<size_t>(full_segments_of(width2));
    const bool tail = uses_half_tail(width2);
    const size_t ring2b_row_bytes = (full * 6 + (tail ? 3 : 0)) * kTileBytes;
    const size_t ring3a_row_bytes = (full * 12 + (tail ? 6 : 0)) * kTileBytes;
    size_t total = kTileBytes;
    total += packed_weights_only_bytes<18, 4>();
    total += packed_weights_only_bytes<36, 4>();
    total += kTileBytes;
    total += 12 * kTileBytes;
    total += static_cast<size_t>(kStage3RingRows) * ring2b_row_bytes;
    total += static_cast<size_t>(kStage3RingRows) * ring3a_row_bytes;
    total += static_cast<size_t>(kRing3b) * 2 * full * 4 * kTileBytes;
    if (tail) {
        total += static_cast<size_t>(kRing3aTail) * 18 * kTileBytes;
        total += static_cast<size_t>(kRing3aTail) * 4 * kTileBytes;
        total += static_cast<size_t>(kRing3b) * 36 * kTileBytes;
        total += static_cast<size_t>(kRing3b) * 4 * kTileBytes;
    }
    return total;
}

constexpr size_t stage4_heads_scratch_bytes(int height, int width) {
    const size_t map4_bytes =
        static_cast<size_t>(4) * static_cast<size_t>(plane_quads_of(height / 8, width / 8)) * vector::kVectorBytes;
    size_t total = kTileBytes;
    total += packed_weights_only_bytes<36, 4>();
    total += packed_weights_only_bytes<36, 4>();
    total += packed_weight_stream_bytes<36, 16>();
    total += packed_weight_stream_bytes<8, 3>();
    total += 4 * kTileBytes;
    total += map4_bytes;
    total += map4_bytes;
    total += static_cast<size_t>(kRing4) * 36 * kTileBytes;
    total += static_cast<size_t>(kRing4) * 36 * kTileBytes;
    total += static_cast<size_t>(kRing4) * 36 * kTileBytes;
    total += static_cast<size_t>(kRing4) * 8 * kTileBytes;
    total += static_cast<size_t>(kRing4) * 8 * 4 * kTileBytes;
    total += static_cast<size_t>(kRing4) * 3 * 4 * kTileBytes;
    return total;
}

constexpr bool fits_native_vtcm(int height, int width, size_t vtcm_bytes) {
    if (height < 16 || width < 128 || height > kMaximumNativeHeight || width > kMaximumNativeWidth) return false;
    if (height % 8 != 0 || width % 8 != 0) return false;
    const size_t image_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) + 256;
    const size_t map2b_bytes = native_map_bytes(height / 4, width / 4, 64);
    const size_t map3b_bytes = native_map_bytes(height / 8, width / 8, 128);
    const size_t descriptor_bytes = native_map_bytes(height / 8, width / 8, 256);
    const size_t logits_bytes =
        (static_cast<size_t>(height / 8) * static_cast<size_t>(width / 8) * 96 + 128) * sizeof(float);
    const size_t stem_peak = image_bytes + map2b_bytes + stem_scratch_bytes(width);
    const size_t stage3_peak = map2b_bytes + map3b_bytes + stage3_scratch_bytes(width);
    const size_t stage4_peak =
        map3b_bytes + descriptor_bytes + logits_bytes + stage4_heads_scratch_bytes(height, width);
    const size_t limit = vtcm_bytes > 128 * 1024 ? vtcm_bytes - 128 * 1024 : 0;
    return stem_peak <= limit && stage3_peak <= limit && stage4_peak <= limit;
}

[[gnu::always_inline]] inline Mask byte0_mask() {
    return {Q6_Q_vcmp_eq_VbVb(Q6_V_vsplat_R(0x03020100), Q6_V_vzero())};
}

[[gnu::always_inline]] inline Vector<uint32_t> tail_word_mask(int valid_bytes) {
    const uint32_t mask = valid_bytes >= 4 ? 0xFFFFFFFFu : ((uint32_t{1} << (8 * valid_bytes)) - 1u);
    return Vector<uint32_t>::splat(mask);
}

[[gnu::always_inline]] inline void multiply_uint8_int8_packed(const void * activations, uint32_t activation_range,
                                                              const void * weights, uint32_t weight_range) {
    asm volatile("{\n activation.ub = mxmem(%0, %1):deep\n weight.b = mxmem(%2, %3)\n}\n" ::"r"(activations),
                 "r"(activation_range), "r"(weights), "r"(weight_range)
                 : "memory");
}

[[gnu::always_inline]] inline void swap_accumulator() {
    asm volatile("mxswapacc\n" ::: "memory");
}

template <int kKTiles, int kColumnBlocks>
inline uint32_t push_packed_weights_only(runtime::DmaRing & ring, uint8_t * destination, const uint8_t * source) {
    constexpr size_t kSourceColumnBytes = static_cast<size_t>(kKTiles + 1) * kTileBytes;
    constexpr size_t kDestinationColumnBytes = packed_weight_column_bytes<kKTiles>();
    for (int cb = 0; cb < kColumnBlocks; cb++) {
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

struct CachedBiasCache {
    const uint8_t * keys[9]{};
    alignas(256) uint8_t blocks[40][kBiasBlockBytes];
    bool head_a_saturated[16]{};
    int head_a_fp32_slot[8]{};
    int head_a_fp32_count = 0;

    template <int kSlot, int kOffset, int kKTiles, int kColumnBlocks>
    void ensure_saturated(const uint8_t * ddr_weights) {
        if (keys[kSlot] == ddr_weights) return;
        constexpr size_t kSourceColumnBytes = static_cast<size_t>(kKTiles + 1) * kTileBytes;
        for (int cb = 0; cb < kColumnBlocks; cb++) {
            build_saturated_bias_from_ddr(ddr_weights + static_cast<size_t>(cb) * kSourceColumnBytes, kKTiles,
                                          blocks[kOffset + cb]);
        }
        keys[kSlot] = ddr_weights;
    }

    void ensure_head_a(const uint8_t * ddr_weights) {
        if (keys[8] == ddr_weights) return;
        constexpr size_t kSourceColumnBytes = 37 * kTileBytes;
        int fp32_count = 0;
        for (int cb = 0; cb < 16; cb++) {
            const uint8_t * column_ddr = ddr_weights + static_cast<size_t>(cb) * kSourceColumnBytes;
            const uint8_t * output_ddr = column_ddr + 36 * kTileBytes;
            const auto * tail = reinterpret_cast<const float *>(output_ddr + 1024);
            const auto * words = reinterpret_cast<const uint32_t *>(output_ddr);
            bool fits = true;
            for (int c = 0; c < 32; c++) {
                if (tail[4 * c] * 512.0f > 65504.0f) {
                    const bool dead = tail[128 + 4 * c] <= 0.0f && static_cast<int32_t>(words[32 + c]) == 0 &&
                                      is_dead_zero_weight_channel(column_ddr, 36, c);
                    if (!dead) {
                        fits = false;
                        break;
                    }
                }
            }
            head_a_saturated[cb] = fits || cb >= 8;
            if (head_a_saturated[cb]) {
                build_saturated_bias_from_ddr(column_ddr, 36, blocks[24 + cb]);
            } else {
                head_a_fp32_slot[cb] = fp32_count++;
            }
        }
        head_a_fp32_count = fp32_count;
        keys[8] = ddr_weights;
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
        multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
        swap_accumulator();
        multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
        activation_cursor += kTileBytes;
        weight0_cursor += kWeightTileBytes;
        weight1_cursor += kWeightTileBytes;

        multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
        swap_accumulator();
        multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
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
                multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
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
            multiply_uint8_int8_packed(activations + static_cast<size_t>(first) * kTileBytes,
                                       static_cast<uint32_t>(count) * kTileBytes - 1,
                                       column + static_cast<size_t>(first) * kWeightTileBytes,
                                       static_cast<uint32_t>(count) * kWeightTileBytes - 1);
        }
        tile::load_output_block(bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes);
        tile::store_uint8_saturated(destination + static_cast<size_t>(cb) * block_stride);
    }
}

template <int kRowTiles>
[[gnu::always_inline]] inline void multiply_packed_pair_saturated_3row(
    const uint8_t * top_row, const uint8_t * middle_row, const uint8_t * bottom_row, const uint8_t * weights0,
    const uint8_t * weights1, const uint8_t * bias0, const uint8_t * bias1, uint8_t * destination0,
    uint8_t * destination1) {
    static_assert(kRowTiles % 2 == 0);
    const uint8_t * rows[3] = {top_row, middle_row, bottom_row};
    const uint8_t * weight0_cursor = weights0;
    const uint8_t * weight1_cursor = weights1;
    for (int r = 0; r < 3; r++) {
        const uint8_t * activation_cursor = rows[r];
        for (int t = 0; t < kRowTiles; t += 2) {
            multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
            swap_accumulator();
            multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
            activation_cursor += kTileBytes;
            weight0_cursor += kWeightTileBytes;
            weight1_cursor += kWeightTileBytes;

            multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight1_cursor, kWeightTileBytes - 1);
            swap_accumulator();
            multiply_uint8_int8_packed(activation_cursor, kTileBytes - 1, weight0_cursor, kWeightTileBytes - 1);
            activation_cursor += kTileBytes;
            weight0_cursor += kWeightTileBytes;
            weight1_cursor += kWeightTileBytes;
        }
    }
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
    for (int cb = 0; cb + 1 < column_blocks; cb += 2) {
        multiply_packed_pair_saturated_3row<kRowTiles>(top_row, middle_row, bottom_row,
                                                       weights + static_cast<size_t>(cb) * kColumnBytes,
                                                       weights + static_cast<size_t>(cb + 1) * kColumnBytes,
                                                       bias_blocks + static_cast<size_t>(cb) * kBiasBlockBytes,
                                                       bias_blocks + static_cast<size_t>(cb + 1) * kBiasBlockBytes,
                                                       destination + static_cast<size_t>(cb) * block_stride,
                                                       destination + static_cast<size_t>(cb + 1) * block_stride);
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
                                         int valid_pixels, Mask mask_byte0, Vector<uint8_t> * __restrict output_left,
                                         Vector<uint8_t> * __restrict output_center,
                                         Vector<uint8_t> * __restrict output_right) {
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const int valid_quads = (valid_pixels + 3) / 4;
    const int last_bytes = valid_pixels - 4 * (valid_quads - 1);
    const Vector<uint32_t> last_mask = tail_word_mask(last_bytes);

    const auto load_masked = [&] [[gnu::always_inline]] (int quad) {
        if (quad >= valid_quads) return zero;
        Vector<uint8_t> value = source[quad];
        if (quad == valid_quads - 1 && last_bytes < 4) {
            value = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(value) & last_mask);
        }
        return value;
    };

    Vector<uint8_t> previous = left_border;
    Vector<uint8_t> current = load_masked(0);
    for (int quad = 0; quad < kQuads; quad++) {
        const Vector<uint8_t> next = quad + 1 < kQuads ? load_masked(quad + 1) : zero;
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
                shift_partial_quads_all_taps<16>(center, left_border, valid_pixels, mask0, out_left, center, out_right);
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
inline void build_raster_tile_activations(const Vector<uint8_t> * __restrict input, int height, int width,
                                          int row_quads, int plane_quads, int tile_index,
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

struct alignas(128) AtomicCounter {
    std::atomic<int> value{0};
};

struct StemState {
    runtime::Session * session;
    runtime::DmaRing * driver_ring;
    const uint8_t * image;
    Vector<uint8_t> * map2b;
    const uint8_t * weights_1a_ddr;
    const uint8_t * weights_1b_ddr;
    const uint8_t * weights_2a_ddr;
    const uint8_t * weights_2b_ddr;
    int height;
    int width;
    int height1;
    int width1;
    int height2;
    int width2;
    int segments0;
    int segments1;
    int row_quads2;
    int plane_quads2;
    int pairs_0;
    int pairs_1;

    uint8_t * weights_1a;
    uint8_t * weights_1b;
    uint8_t * weights_2a;
    uint8_t * weights_2b;
    uint8_t * bias_1a;
    uint8_t * bias_1b;
    uint8_t * bias_2a;
    uint8_t * bias_2b;
    uint8_t * zero_row;
    Vector<uint8_t> * ring1a;
    Vector<uint8_t> * ring1b;
    Vector<uint8_t> * ring2a;
    Vector<uint8_t> * act1a;
    Vector<uint8_t> * sum1b;
    Vector<uint8_t> * sum2b;

    AtomicCounter next_im2col_1a;
    AtomicCounter next_shift_1a;
    AtomicCounter next_pool_1b;
    AtomicCounter next_shift_2a;
    AtomicCounter next_pool_2b;

    AtomicCounter hmx_1a_done;
    AtomicCounter hmx_1b_done;
    AtomicCounter hmx_2a_done;
    AtomicCounter hmx_2b_done;

    std::atomic<int> im2col_1a_done[kMaximumPairs0];
    std::atomic<int> shift_1a_done[kMaximumPairs0];
    std::atomic<int> pool_1b_done[kMaximumPairs0];
    std::atomic<int> shift_2a_done[kMaximumPairs1];
    std::atomic<int> pool_2b_done[kMaximumPairs1];
};

inline void stem_worker(void * pointer, int) {
    StemState & state = *static_cast<StemState *>(pointer);
    const int segments0 = state.segments0;
    const int segments1 = state.segments1;
    const int pairs_0 = state.pairs_0;
    const int pairs_1 = state.pairs_1;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const size_t ring1a_row_vectors = static_cast<size_t>(segments0) * 6 * kTileVectors;
    const size_t ring1b_row_vectors = static_cast<size_t>(segments1) * 6 * kTileVectors;
    const size_t ring2a_row_vectors = static_cast<size_t>(segments1) * 6 * kTileVectors;
    const size_t act1a_slot_vectors = static_cast<size_t>(2) * segments0 * kTileVectors;
    const size_t sum1b_row_vectors = static_cast<size_t>(segments0) * 2 * kTileVectors;
    const size_t sum2b_row_vectors = static_cast<size_t>(segments1) * 2 * kTileVectors;

    while (true) {
        bool waiting = false;

        int unit = state.next_im2col_1a.value.load(std::memory_order_relaxed);
        if (unit < pairs_0 && unit < state.hmx_1a_done.value.load(std::memory_order_acquire) + 2) {
            waiting = true;
            if (state.next_im2col_1a.value.compare_exchange_strong(unit, unit + 1)) {
                Vector<uint8_t> * slot = state.act1a + static_cast<size_t>(unit % kRing1a) * act1a_slot_vectors;
                for (int r = 0; r < 2; r++) {
                    pack_single_channel_row(state.image, state.height, state.width, 2 * unit + r,
                                            slot + static_cast<size_t>(r) * segments0 * kTileVectors);
                }
                state.im2col_1a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_shift_1a.value.load(std::memory_order_relaxed);
        if (unit < pairs_0 && unit < state.hmx_1b_done.value.load(std::memory_order_acquire) + 2) {
            waiting = true;
            if (state.hmx_1a_done.value.load(std::memory_order_acquire) > unit &&
                state.next_shift_1a.value.compare_exchange_strong(unit, unit + 1)) {
                for (int r = 0; r < 2; r++) {
                    Vector<uint8_t> * row =
                        state.ring1a + static_cast<size_t>((2 * unit + r) & kStemRingMask) * ring1a_row_vectors;
                    shift_row_in_place<2>(row, state.width, segments0);
                }
                state.shift_1a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_pool_2b.value.load(std::memory_order_relaxed);
        if (unit < pairs_1) {
            waiting = true;
            if (state.hmx_2b_done.value.load(std::memory_order_acquire) > unit &&
                state.next_pool_2b.value.compare_exchange_strong(unit, unit + 1)) {
                const Vector<uint8_t> * sums =
                    state.sum2b + static_cast<size_t>(unit % kRing2b) * 2 * sum2b_row_vectors;
                for (int s1 = 0; s1 < segments1; s1++) {
                    const int valid_in = state.width1 - 64 * s1 < 64 ? state.width1 - 64 * s1 : 64;
                    const int pooled_pixels = valid_in / 2;
                    const int pooled_quads = (pooled_pixels + 3) / 4;
                    const int tail_bytes = pooled_pixels - 4 * (pooled_quads - 1);
                    for (int cb = 0; cb < 2; cb++) {
                        const Vector<uint8_t> * top = sums + static_cast<size_t>(s1 * 2 + cb) * kTileVectors;
                        const Vector<uint8_t> * bottom = top + sum2b_row_vectors;
                        Vector<uint8_t> * destination = state.map2b + static_cast<size_t>(cb) * state.plane_quads2 +
                                                        static_cast<size_t>(unit) * state.row_quads2 + 8 * s1;
                        pool_native_segment(top, bottom, destination, pooled_quads);
                        if (tail_bytes < 4) {
                            destination[pooled_quads - 1] = vector::reinterpret<uint8_t>(
                                vector::reinterpret<uint32_t>(destination[pooled_quads - 1]) &
                                tail_word_mask(tail_bytes));
                        }
                    }
                }
                state.pool_2b_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_shift_2a.value.load(std::memory_order_relaxed);
        if (unit < pairs_1) {
            waiting = true;
            if (state.hmx_2a_done.value.load(std::memory_order_acquire) > unit &&
                state.next_shift_2a.value.compare_exchange_strong(unit, unit + 1)) {
                for (int r = 0; r < 2; r++) {
                    Vector<uint8_t> * row =
                        state.ring2a + static_cast<size_t>((2 * unit + r) & kStemRingMask) * ring2a_row_vectors;
                    shift_row_in_place<2>(row, state.width1, segments1);
                }
                state.shift_2a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_pool_1b.value.load(std::memory_order_relaxed);
        if (unit < pairs_0) {
            waiting = true;
            const bool ring_safe = unit < kStemRingRows || state.hmx_2a_done.value.load(std::memory_order_acquire) >
                                                               (unit - (kStemRingRows - 1)) / 2;
            if (ring_safe && state.hmx_1b_done.value.load(std::memory_order_acquire) > unit &&
                state.next_pool_1b.value.compare_exchange_strong(unit, unit + 1)) {
                const Vector<uint8_t> * sums =
                    state.sum1b + static_cast<size_t>(unit % kRing1b) * 2 * sum1b_row_vectors;
                Vector<uint8_t> * ring_row =
                    state.ring1b + static_cast<size_t>(unit & kStemRingMask) * ring1b_row_vectors;
                for (int s0 = 0; s0 < segments0; s0++) {
                    const int s1 = s0 >> 1;
                    const int half = (s0 & 1) * 8;
                    const int valid_in = state.width - 64 * s0 < 64 ? state.width - 64 * s0 : 64;
                    const int pooled_quads = valid_in / 8;
                    Vector<uint8_t> * center_base =
                        ring_row + static_cast<size_t>(s1) * 6 * kTileVectors + 2 * kTileVectors;
                    for (int cb = 0; cb < 2; cb++) {
                        const Vector<uint8_t> * top = sums + static_cast<size_t>(s0 * 2 + cb) * kTileVectors;
                        const Vector<uint8_t> * bottom = top + sum1b_row_vectors;
                        Vector<uint8_t> * destination = center_base + static_cast<size_t>(cb) * kTileVectors + half;
                        pool_native_segment(top, bottom, destination, pooled_quads);
                        for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                        if (s0 + 1 == segments0 && (s0 & 1) == 0) {
                            Vector<uint8_t> * upper = center_base + static_cast<size_t>(cb) * kTileVectors + 8;
                            for (int q = 0; q < 8; q++) upper[q] = zero;
                        }
                    }
                }
                shift_row_in_place<2>(ring_row, state.width1, segments1);
                state.pool_1b_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_shift_1a.value.load(std::memory_order_relaxed);
        if (unit < pairs_0) {
            waiting = true;
            if (state.hmx_1a_done.value.load(std::memory_order_acquire) > unit &&
                state.next_shift_1a.value.compare_exchange_strong(unit, unit + 1)) {
                for (int r = 0; r < 2; r++) {
                    Vector<uint8_t> * row =
                        state.ring1a + static_cast<size_t>((2 * unit + r) & kStemRingMask) * ring1a_row_vectors;
                    shift_row_in_place<2>(row, state.width, segments0);
                }
                state.shift_1a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_im2col_1a.value.load(std::memory_order_relaxed);
        if (unit < pairs_0) {
            waiting = true;
            if (state.hmx_1a_done.value.load(std::memory_order_acquire) + kRing1a > unit &&
                state.next_im2col_1a.value.compare_exchange_strong(unit, unit + 1)) {
                Vector<uint8_t> * slot = state.act1a + static_cast<size_t>(unit % kRing1a) * act1a_slot_vectors;
                for (int r = 0; r < 2; r++) {
                    pack_single_channel_row(state.image, state.height, state.width, 2 * unit + r,
                                            slot + static_cast<size_t>(r) * segments0 * kTileVectors);
                }
                state.im2col_1a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        if (!waiting) return;
        pause_thread();
    }
}

inline void stem_driver(void * pointer) {
    StemState & state = *static_cast<StemState *>(pointer);
    runtime::DmaRing & ring = *state.driver_ring;
    state.session->lock_hmx();

    ring.set_bypass(runtime::DmaBypass::kBoth);
    const uint32_t seq_1a = push_packed_weights_only<1, 2>(ring, state.weights_1a, state.weights_1a_ddr);
    const uint32_t seq_1b = push_packed_weights_only<18, 2>(ring, state.weights_1b, state.weights_1b_ddr);
    const uint32_t seq_2a = push_packed_weights_only<18, 2>(ring, state.weights_2a, state.weights_2a_ddr);
    const uint32_t seq_2b = push_packed_weights_only<18, 2>(ring, state.weights_2b, state.weights_2b_ddr);

    bool ready_1a = false;
    bool ready_1b = false;
    bool ready_2a = false;
    bool ready_2b = false;
    int next_1a = 0;
    int next_1b = 0;
    int next_2a = 0;
    int next_2b = 0;

    const int height = state.height;
    const int height1 = state.height1;
    const int segments0 = state.segments0;
    const int segments1 = state.segments1;
    const int pairs_0 = state.pairs_0;
    const int pairs_1 = state.pairs_1;
    const uint8_t * const zero_row = state.zero_row;
    uint8_t * const ring1a_base = reinterpret_cast<uint8_t *>(state.ring1a);
    const uint8_t * const ring1b_base = reinterpret_cast<const uint8_t *>(state.ring1b);
    uint8_t * const ring2a_base = reinterpret_cast<uint8_t *>(state.ring2a);
    const size_t ring1a_row_bytes = static_cast<size_t>(segments0) * 6 * kTileBytes;
    const size_t ring1b_row_bytes = static_cast<size_t>(segments1) * 6 * kTileBytes;
    const size_t ring2a_row_bytes = static_cast<size_t>(segments1) * 6 * kTileBytes;
    const size_t act1a_slot_bytes = static_cast<size_t>(2) * segments0 * kTileBytes;
    const size_t sum1b_row_bytes = static_cast<size_t>(segments0) * 2 * kTileBytes;
    const size_t sum2b_row_bytes = static_cast<size_t>(segments1) * 2 * kTileBytes;

    tile::clear_integer_accumulator();

    while (next_2b < pairs_1) {
        if (next_1a < pairs_0 && next_1a < next_1b + 3 &&
            state.im2col_1a_done[next_1a].load(std::memory_order_acquire) != 0 &&
            (next_1a < kStemRingRows / 2 || next_1b > next_1a - (kStemRingRows / 2 - 1))) {
            if (!ready_1a) ready_1a = ring.try_wait_through(seq_1a);
            if (ready_1a) {
                const uint8_t * activations = reinterpret_cast<const uint8_t *>(state.act1a) +
                                              static_cast<size_t>(next_1a % kRing1a) * act1a_slot_bytes;
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * next_1a + r;
                    uint8_t * out_row = ring1a_base + static_cast<size_t>(y & kStemRingMask) * ring1a_row_bytes;
                    const uint8_t * row_activations = activations + static_cast<size_t>(r) * segments0 * kTileBytes;
                    for (int s = 0; s < segments0; s++) {
                        multiply_packed_saturated_tile<1>(
                            row_activations + static_cast<size_t>(s) * kTileBytes, state.weights_1a, state.bias_1a, 2,
                            out_row + static_cast<size_t>(s) * 6 * kTileBytes + 2 * kTileBytes, kTileBytes);
                    }
                }
                next_1a++;
                state.hmx_1a_done.value.store(next_1a, std::memory_order_release);
                continue;
            }
        }

        if (next_2b < pairs_1 &&
            (next_2b == 0 || state.shift_2a_done[next_2b - 1].load(std::memory_order_acquire) != 0) &&
            state.shift_2a_done[next_2b].load(std::memory_order_acquire) != 0 &&
            (next_2b + 1 >= pairs_1 || state.shift_2a_done[next_2b + 1].load(std::memory_order_acquire) != 0) &&
            (next_2b < kRing2b || state.pool_2b_done[next_2b - kRing2b].load(std::memory_order_acquire) != 0)) {
            if (!ready_2b) ready_2b = ring.try_wait_through(seq_2b);
            if (ready_2b) {
                uint8_t * sum_base = reinterpret_cast<uint8_t *>(state.sum2b) +
                                     static_cast<size_t>(next_2b % kRing2b) * 2 * sum2b_row_bytes;
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * next_2b + r;
                    const uint8_t * top_base =
                        y > 0 ? ring2a_base + static_cast<size_t>((y - 1) & kStemRingMask) * ring2a_row_bytes : nullptr;
                    const uint8_t * middle_base =
                        ring2a_base + static_cast<size_t>(y & kStemRingMask) * ring2a_row_bytes;
                    const uint8_t * bottom_base =
                        y + 1 < height1 ? ring2a_base + static_cast<size_t>((y + 1) & kStemRingMask) * ring2a_row_bytes
                                        : nullptr;
                    uint8_t * row_destination = sum_base + static_cast<size_t>(r) * sum2b_row_bytes;
                    for (int s = 0; s < segments1; s++) {
                        const size_t offset = static_cast<size_t>(s) * 6 * kTileBytes;
                        multiply_packed_saturated_3row<6>(
                            top_base != nullptr ? top_base + offset : zero_row, middle_base + offset,
                            bottom_base != nullptr ? bottom_base + offset : zero_row, state.weights_2b, state.bias_2b,
                            2, row_destination + static_cast<size_t>(s) * 2 * kTileBytes, kTileBytes);
                    }
                }
                next_2b++;
                state.hmx_2b_done.value.store(next_2b, std::memory_order_release);
                continue;
            }
        }

        if (next_2a < pairs_1 && (next_2a < kStemRingRows / 2 || next_2b > next_2a - (kStemRingRows / 2 - 1))) {
            const int y0 = 2 * next_2a;
            const bool rows_ready =
                (y0 == 0 || state.pool_1b_done[y0 - 1].load(std::memory_order_acquire) != 0) &&
                state.pool_1b_done[y0].load(std::memory_order_acquire) != 0 &&
                state.pool_1b_done[y0 + 1].load(std::memory_order_acquire) != 0 &&
                (y0 + 2 >= height1 || state.pool_1b_done[y0 + 2].load(std::memory_order_acquire) != 0);
            if (rows_ready) {
                if (!ready_2a) ready_2a = ring.try_wait_through(seq_2a);
                if (ready_2a) {
                    for (int r = 0; r < 2; r++) {
                        const int y = y0 + r;
                        const uint8_t * top_base =
                            y > 0 ? ring1b_base + static_cast<size_t>((y - 1) & kStemRingMask) * ring1b_row_bytes
                                  : nullptr;
                        const uint8_t * middle_base =
                            ring1b_base + static_cast<size_t>(y & kStemRingMask) * ring1b_row_bytes;
                        const uint8_t * bottom_base =
                            y + 1 < height1
                                ? ring1b_base + static_cast<size_t>((y + 1) & kStemRingMask) * ring1b_row_bytes
                                : nullptr;
                        uint8_t * out_row = ring2a_base + static_cast<size_t>(y & kStemRingMask) * ring2a_row_bytes;
                        for (int s = 0; s < segments1; s++) {
                            const size_t offset = static_cast<size_t>(s) * 6 * kTileBytes;
                            multiply_packed_saturated_3row<6>(
                                top_base != nullptr ? top_base + offset : zero_row, middle_base + offset,
                                bottom_base != nullptr ? bottom_base + offset : zero_row, state.weights_2a,
                                state.bias_2a, 2, out_row + offset + 2 * kTileBytes, kTileBytes);
                        }
                    }
                    next_2a++;
                    state.hmx_2a_done.value.store(next_2a, std::memory_order_release);
                    continue;
                }
            }
        }

        if (next_1b < pairs_0 &&
            (next_1b == 0 || state.shift_1a_done[next_1b - 1].load(std::memory_order_acquire) != 0) &&
            state.shift_1a_done[next_1b].load(std::memory_order_acquire) != 0 &&
            (next_1b + 1 >= pairs_0 || state.shift_1a_done[next_1b + 1].load(std::memory_order_acquire) != 0) &&
            (next_1b < kRing1b || state.pool_1b_done[next_1b - kRing1b].load(std::memory_order_acquire) != 0)) {
            if (!ready_1b) ready_1b = ring.try_wait_through(seq_1b);
            if (ready_1b) {
                uint8_t * sum_base = reinterpret_cast<uint8_t *>(state.sum1b) +
                                     static_cast<size_t>(next_1b % kRing1b) * 2 * sum1b_row_bytes;
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * next_1b + r;
                    const uint8_t * top_base =
                        y > 0 ? ring1a_base + static_cast<size_t>((y - 1) & kStemRingMask) * ring1a_row_bytes : nullptr;
                    const uint8_t * middle_base =
                        ring1a_base + static_cast<size_t>(y & kStemRingMask) * ring1a_row_bytes;
                    const uint8_t * bottom_base =
                        y + 1 < height ? ring1a_base + static_cast<size_t>((y + 1) & kStemRingMask) * ring1a_row_bytes
                                       : nullptr;
                    uint8_t * row_destination = sum_base + static_cast<size_t>(r) * sum1b_row_bytes;
                    for (int s = 0; s < segments0; s++) {
                        const size_t offset = static_cast<size_t>(s) * 6 * kTileBytes;
                        multiply_packed_saturated_3row<6>(
                            top_base != nullptr ? top_base + offset : zero_row, middle_base + offset,
                            bottom_base != nullptr ? bottom_base + offset : zero_row, state.weights_1b, state.bias_1b,
                            2, row_destination + static_cast<size_t>(s) * 2 * kTileBytes, kTileBytes);
                    }
                }
                next_1b++;
                state.hmx_1b_done.value.store(next_1b, std::memory_order_release);
                continue;
            }
        }

        if (next_1a < pairs_0 && state.im2col_1a_done[next_1a].load(std::memory_order_acquire) != 0 &&
            (next_1a < kStemRingRows / 2 || next_1b > next_1a - (kStemRingRows / 2 - 1))) {
            if (!ready_1a) ready_1a = ring.try_wait_through(seq_1a);
            if (ready_1a) {
                const uint8_t * activations = reinterpret_cast<const uint8_t *>(state.act1a) +
                                              static_cast<size_t>(next_1a % kRing1a) * act1a_slot_bytes;
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * next_1a + r;
                    uint8_t * out_row = ring1a_base + static_cast<size_t>(y & kStemRingMask) * ring1a_row_bytes;
                    const uint8_t * row_activations = activations + static_cast<size_t>(r) * segments0 * kTileBytes;
                    for (int s = 0; s < segments0; s++) {
                        multiply_packed_saturated_tile<1>(
                            row_activations + static_cast<size_t>(s) * kTileBytes, state.weights_1a, state.bias_1a, 2,
                            out_row + static_cast<size_t>(s) * 6 * kTileBytes + 2 * kTileBytes, kTileBytes);
                    }
                }
                next_1a++;
                state.hmx_1a_done.value.store(next_1a, std::memory_order_release);
                continue;
            }
        }

        pause_thread();
    }

    ring.wait_through(seq_2b);
    state.session->unlock_hmx();
}

template <int kChannelBlocks>
inline void pack_half_tail_pair(const Vector<uint8_t> * ring_base, size_t row_vectors, size_t tail_offset_vectors,
                                int height, int pair, Vector<uint8_t> * __restrict destination) {
    constexpr int kTapsPerRow = 3 * kChannelBlocks;
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const int y0 = 2 * pair;
    for (int dy = 0; dy < 3; dy++) {
        const int row_top = y0 + dy - 1;
        const int row_bottom = y0 + dy;
        const Vector<uint8_t> * top_tail =
            row_top >= 0 && row_top < height
                ? ring_base + static_cast<size_t>(row_top & kStage3RingMask) * row_vectors + tail_offset_vectors
                : nullptr;
        const Vector<uint8_t> * bottom_tail =
            row_bottom >= 0 && row_bottom < height
                ? ring_base + static_cast<size_t>(row_bottom & kStage3RingMask) * row_vectors + tail_offset_vectors
                : nullptr;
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
    }
}

struct Stage3State {
    runtime::Session * session;
    runtime::DmaRing * driver_ring;
    const Vector<uint8_t> * map2b;
    Vector<uint8_t> * map3b;
    const uint8_t * weights_3a_ddr;
    const uint8_t * weights_3b_ddr;
    int height2;
    int width2;
    int row_quads2;
    int plane_quads2;
    int height3;
    int width3;
    int row_quads3;
    int plane_quads3;
    int full_segments;
    int tail_pixels;
    bool half_tail;
    int pairs;

    uint8_t * weights_3a;
    uint8_t * weights_3b;
    uint8_t * bias_3a;
    uint8_t * bias_3b;
    uint8_t * zero_row;
    Vector<uint8_t> * ring2b;
    Vector<uint8_t> * ring3a;
    Vector<uint8_t> * sum3b;
    Vector<uint8_t> * tail_act_3a;
    Vector<uint8_t> * tail_sum_3a;
    Vector<uint8_t> * tail_act_3b;
    Vector<uint8_t> * tail_sum_3b;

    AtomicCounter next_shift_2b;
    AtomicCounter next_pack_tail_3a;
    AtomicCounter next_shift_3a;
    AtomicCounter next_pack_tail_3b;
    AtomicCounter next_pool_3b;
    AtomicCounter hmx_3a_done;
    AtomicCounter hmx_3b_done;

    std::atomic<int> shift_2b_done[kMaximumPairs2];
    std::atomic<int> pack_tail_3a_done[kMaximumPairs2];
    std::atomic<int> shift_3a_done[kMaximumPairs2];
    std::atomic<int> pack_tail_3b_done[kMaximumPairs2];
    std::atomic<int> pool_3b_done[kMaximumPairs2];
};

inline void stage3_worker(void * pointer, int) {
    Stage3State & state = *static_cast<Stage3State *>(pointer);
    const int full_segments = state.full_segments;
    const bool half_tail = state.half_tail;
    const int tail_pixels = state.tail_pixels;
    const int width2 = state.width2;
    const int row_quads2 = state.row_quads2;
    const int plane_quads2 = state.plane_quads2;
    const int pairs = state.pairs;
    const int tail_bytes2 = width2 & 3;
    const Vector<uint32_t> tail_mask2 = tail_word_mask(tail_bytes2 == 0 ? 4 : tail_bytes2);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    const Mask mask0 = byte0_mask();

    const size_t ring2b_tail_offset = static_cast<size_t>(full_segments) * 6 * kTileVectors;
    const size_t ring2b_row_vectors = ring2b_tail_offset + (half_tail ? 6 * 8 : 0);
    const size_t ring3a_tail_offset = static_cast<size_t>(full_segments) * 12 * kTileVectors;
    const size_t ring3a_row_vectors = ring3a_tail_offset + (half_tail ? 12 * 8 : 0);
    const size_t sum3b_row_vectors = static_cast<size_t>(full_segments) * 4 * kTileVectors;

    while (true) {
        bool waiting = false;

        int unit = state.next_pool_3b.value.load(std::memory_order_relaxed);
        if (unit < pairs) {
            waiting = true;
            if (state.hmx_3b_done.value.load(std::memory_order_acquire) > unit &&
                state.next_pool_3b.value.compare_exchange_strong(unit, unit + 1)) {
                const Vector<uint8_t> * sums =
                    state.sum3b + static_cast<size_t>(unit % kRing3b) * 2 * sum3b_row_vectors;
                for (int s2 = 0; s2 < full_segments; s2++) {
                    const int valid_in = width2 - 64 * s2 < 64 ? width2 - 64 * s2 : 64;
                    const int pooled_pixels = valid_in / 2;
                    const int pooled_quads = (pooled_pixels + 3) / 4;
                    const int tail_bytes = pooled_pixels - 4 * (pooled_quads - 1);
                    for (int cb = 0; cb < 4; cb++) {
                        const Vector<uint8_t> * top = sums + static_cast<size_t>(s2 * 4 + cb) * kTileVectors;
                        const Vector<uint8_t> * bottom = top + sum3b_row_vectors;
                        Vector<uint8_t> * destination = state.map3b + static_cast<size_t>(cb) * state.plane_quads3 +
                                                        static_cast<size_t>(unit) * state.row_quads3 + 8 * s2;
                        pool_native_segment(top, bottom, destination, pooled_quads);
                        if (tail_bytes < 4) {
                            destination[pooled_quads - 1] = vector::reinterpret<uint8_t>(
                                vector::reinterpret<uint32_t>(destination[pooled_quads - 1]) &
                                tail_word_mask(tail_bytes));
                        }
                    }
                }
                if (half_tail) {
                    const int pooled_pixels = tail_pixels / 2;
                    const int pooled_quads = (pooled_pixels + 3) / 4;
                    const int tail_bytes = pooled_pixels - 4 * (pooled_quads - 1);
                    const Vector<uint8_t> * tail_sums =
                        state.tail_sum_3b + static_cast<size_t>(unit % kRing3b) * 4 * kTileVectors;
                    for (int cb = 0; cb < 4; cb++) {
                        const Vector<uint8_t> * top = tail_sums + static_cast<size_t>(cb) * kTileVectors;
                        const Vector<uint8_t> * bottom = top + 8;
                        Vector<uint8_t> * destination = state.map3b + static_cast<size_t>(cb) * state.plane_quads3 +
                                                        static_cast<size_t>(unit) * state.row_quads3 +
                                                        8 * full_segments;
                        pool_native_segment(top, bottom, destination, pooled_quads);
                        if (tail_bytes < 4) {
                            destination[pooled_quads - 1] = vector::reinterpret<uint8_t>(
                                vector::reinterpret<uint32_t>(destination[pooled_quads - 1]) &
                                tail_word_mask(tail_bytes));
                        }
                    }
                }
                state.pool_3b_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        if (half_tail) {
            unit = state.next_pack_tail_3b.value.load(std::memory_order_relaxed);
            if (unit < pairs) {
                waiting = true;
                if ((unit == 0 || state.shift_3a_done[unit - 1].load(std::memory_order_acquire) != 0) &&
                    state.shift_3a_done[unit].load(std::memory_order_acquire) != 0 &&
                    (unit + 1 >= pairs || state.shift_3a_done[unit + 1].load(std::memory_order_acquire) != 0) &&
                    state.hmx_3b_done.value.load(std::memory_order_acquire) + kRing3b > unit &&
                    state.next_pack_tail_3b.value.compare_exchange_strong(unit, unit + 1)) {
                    pack_half_tail_pair<4>(state.ring3a, ring3a_row_vectors, ring3a_tail_offset, state.height2, unit,
                                           state.tail_act_3b + static_cast<size_t>(unit % kRing3b) * 36 * kTileVectors);
                    state.pack_tail_3b_done[unit].store(1, std::memory_order_release);
                    continue;
                }
            }
        }

        unit = state.next_shift_3a.value.load(std::memory_order_relaxed);
        if (unit < pairs) {
            waiting = true;
            if (state.hmx_3a_done.value.load(std::memory_order_acquire) > unit &&
                state.next_shift_3a.value.compare_exchange_strong(unit, unit + 1)) {
                const Vector<uint8_t> * tail_source =
                    half_tail ? state.tail_sum_3a + static_cast<size_t>(unit % kRing3aTail) * 4 * kTileVectors
                              : nullptr;
                for (int r = 0; r < 2; r++) {
                    Vector<uint8_t> * row =
                        state.ring3a + static_cast<size_t>((2 * unit + r) & kStage3RingMask) * ring3a_row_vectors;
                    for (int segment = 0; segment < full_segments; segment++) {
                        Vector<uint8_t> * segment_base = row + static_cast<size_t>(segment) * 12 * kTileVectors;
                        const Vector<uint8_t> * left_segment = segment > 0 ? segment_base - 12 * kTileVectors : nullptr;
                        const Vector<uint8_t> * right_segment =
                            segment + 1 < full_segments ? segment_base + 12 * kTileVectors : nullptr;
                        const int valid_pixels = width2 - 64 * segment < 64 ? width2 - 64 * segment : 64;
                        for (int cb = 0; cb < 4; cb++) {
                            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                            Vector<uint8_t> * center = out_left + 4 * kTileVectors;
                            Vector<uint8_t> * out_right = center + 4 * kTileVectors;
                            const Vector<uint8_t> left_border =
                                left_segment != nullptr ? left_segment[static_cast<size_t>(4 + cb) * kTileVectors + 15]
                                                        : zero;
                            if (valid_pixels == 64) {
                                Vector<uint8_t> right_border = zero;
                                if (right_segment != nullptr) {
                                    right_border = right_segment[static_cast<size_t>(4 + cb) * kTileVectors];
                                } else if (half_tail) {
                                    right_border = tail_source[static_cast<size_t>(cb) * kTileVectors + 8 * r];
                                    if (tail_pixels < 4) {
                                        right_border = vector::reinterpret<uint8_t>(
                                            vector::reinterpret<uint32_t>(right_border) & tail_word_mask(tail_pixels));
                                    }
                                }
                                shift_full_native_tile_left_right(center, left_border, right_border, mask0, out_left,
                                                                  out_right);
                            } else {
                                shift_partial_quads_all_taps<16>(center, left_border, valid_pixels, mask0, out_left,
                                                                 center, out_right);
                            }
                        }
                    }
                    if (half_tail) {
                        Vector<uint8_t> * tail_base = row + ring3a_tail_offset;
                        const Vector<uint8_t> * left_segment =
                            full_segments > 0 ? row + static_cast<size_t>(full_segments - 1) * 12 * kTileVectors
                                              : nullptr;
                        for (int cb = 0; cb < 4; cb++) {
                            const Vector<uint8_t> left_border =
                                left_segment != nullptr ? left_segment[static_cast<size_t>(4 + cb) * kTileVectors + 15]
                                                        : zero;
                            const Vector<uint8_t> * source_quads =
                                tail_source + static_cast<size_t>(cb) * kTileVectors + 8 * r;
                            Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * 8;
                            Vector<uint8_t> * out_center = out_left + 4 * 8;
                            Vector<uint8_t> * out_right = out_center + 4 * 8;
                            shift_partial_quads_all_taps<8>(source_quads, left_border, tail_pixels, mask0, out_left,
                                                            out_center, out_right);
                        }
                    }
                }
                state.shift_3a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        if (half_tail) {
            unit = state.next_pack_tail_3a.value.load(std::memory_order_relaxed);
            if (unit < pairs) {
                waiting = true;
                if ((unit == 0 || state.shift_2b_done[unit - 1].load(std::memory_order_acquire) != 0) &&
                    state.shift_2b_done[unit].load(std::memory_order_acquire) != 0 &&
                    (unit + 1 >= pairs || state.shift_2b_done[unit + 1].load(std::memory_order_acquire) != 0) &&
                    state.hmx_3a_done.value.load(std::memory_order_acquire) + kRing3aTail > unit &&
                    state.next_pack_tail_3a.value.compare_exchange_strong(unit, unit + 1)) {
                    pack_half_tail_pair<2>(
                        state.ring2b, ring2b_row_vectors, ring2b_tail_offset, state.height2, unit,
                        state.tail_act_3a + static_cast<size_t>(unit % kRing3aTail) * 18 * kTileVectors);
                    state.pack_tail_3a_done[unit].store(1, std::memory_order_release);
                    continue;
                }
            }
        }

        unit = state.next_shift_2b.value.load(std::memory_order_relaxed);
        if (unit < pairs) {
            waiting = true;
            const bool ring_safe =
                unit < kStage3RingRows / 2 ||
                state.hmx_3a_done.value.load(std::memory_order_acquire) > unit - (kStage3RingRows / 2 - 1);
            if (ring_safe && state.next_shift_2b.value.compare_exchange_strong(unit, unit + 1)) {
                for (int r = 0; r < 2; r++) {
                    const int row_index = 2 * unit + r;
                    Vector<uint8_t> * ring_row =
                        state.ring2b + static_cast<size_t>(row_index & kStage3RingMask) * ring2b_row_vectors;
                    for (int segment = 0; segment < full_segments; segment++) {
                        const int quad_start = 16 * segment;
                        const int valid_pixels = width2 - 64 * segment < 64 ? width2 - 64 * segment : 64;
                        Vector<uint8_t> * segment_base = ring_row + static_cast<size_t>(segment) * 6 * kTileVectors;
                        for (int cb = 0; cb < 2; cb++) {
                            const Vector<uint8_t> * source_row = state.map2b + static_cast<size_t>(cb) * plane_quads2 +
                                                                 static_cast<size_t>(row_index) * row_quads2;
                            Vector<uint8_t> * out_left = segment_base + static_cast<size_t>(cb) * kTileVectors;
                            Vector<uint8_t> * out_center = out_left + 2 * kTileVectors;
                            Vector<uint8_t> * out_right = out_center + 2 * kTileVectors;
                            const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
                            if (valid_pixels == 64) {
                                Vector<uint8_t> right_border =
                                    quad_start + 16 < row_quads2 ? source_row[quad_start + 16] : zero;
                                if (tail_bytes2 != 0 && quad_start + 16 == row_quads2 - 1) {
                                    right_border = vector::reinterpret<uint8_t>(
                                        vector::reinterpret<uint32_t>(right_border) & tail_mask2);
                                }
                                shift_full_native_tile_all_taps(source_row + quad_start, left_border, right_border,
                                                                mask0, out_left, out_center, out_right);
                            } else {
                                shift_partial_quads_all_taps<16>(source_row + quad_start, left_border, valid_pixels,
                                                                 mask0, out_left, out_center, out_right);
                            }
                        }
                    }
                    if (half_tail) {
                        const int quad_start = 16 * full_segments;
                        Vector<uint8_t> * tail_base = ring_row + ring2b_tail_offset;
                        for (int cb = 0; cb < 2; cb++) {
                            const Vector<uint8_t> * source_row = state.map2b + static_cast<size_t>(cb) * plane_quads2 +
                                                                 static_cast<size_t>(row_index) * row_quads2;
                            const Vector<uint8_t> left_border = quad_start > 0 ? source_row[quad_start - 1] : zero;
                            Vector<uint8_t> * out_left = tail_base + static_cast<size_t>(cb) * 8;
                            Vector<uint8_t> * out_center = out_left + 2 * 8;
                            Vector<uint8_t> * out_right = out_center + 2 * 8;
                            shift_partial_quads_all_taps<8>(source_row + quad_start, left_border, tail_pixels, mask0,
                                                            out_left, out_center, out_right);
                        }
                    }
                }
                state.shift_2b_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        if (!waiting) return;
        pause_thread();
    }
}

inline void stage3_driver(void * pointer) {
    Stage3State & state = *static_cast<Stage3State *>(pointer);
    runtime::DmaRing & ring = *state.driver_ring;
    state.session->lock_hmx();

    ring.set_bypass(runtime::DmaBypass::kBoth);
    const uint32_t seq_3a = push_packed_weights_only<18, 4>(ring, state.weights_3a, state.weights_3a_ddr);
    const uint32_t seq_3b = push_packed_weights_only<36, 4>(ring, state.weights_3b, state.weights_3b_ddr);

    bool ready_3a = false;
    bool ready_3b = false;
    int next_3a = 0;
    int next_3b = 0;

    const int height2 = state.height2;
    const int full_segments = state.full_segments;
    const bool half_tail = state.half_tail;
    const int pairs = state.pairs;
    const uint8_t * const zero_row = state.zero_row;
    const uint8_t * const ring2b_base = reinterpret_cast<const uint8_t *>(state.ring2b);
    uint8_t * const ring3a_base = reinterpret_cast<uint8_t *>(state.ring3a);
    const size_t ring2b_row_bytes = (static_cast<size_t>(full_segments) * 6 + (half_tail ? 3 : 0)) * kTileBytes;
    const size_t ring3a_row_bytes = (static_cast<size_t>(full_segments) * 12 + (half_tail ? 6 : 0)) * kTileBytes;
    const size_t sum3b_row_bytes = static_cast<size_t>(full_segments) * 4 * kTileBytes;

    tile::clear_integer_accumulator();

    while (next_3b < pairs) {
        const bool ready_tail_3b = !half_tail || state.pack_tail_3b_done[next_3b].load(std::memory_order_acquire) != 0;
        if (next_3b < pairs && ready_tail_3b &&
            (next_3b == 0 || state.shift_3a_done[next_3b - 1].load(std::memory_order_acquire) != 0) &&
            state.shift_3a_done[next_3b].load(std::memory_order_acquire) != 0 &&
            (next_3b + 1 >= pairs || state.shift_3a_done[next_3b + 1].load(std::memory_order_acquire) != 0) &&
            (next_3b < kRing3b || state.pool_3b_done[next_3b - kRing3b].load(std::memory_order_acquire) != 0)) {
            if (!ready_3b) ready_3b = ring.try_wait_through(seq_3b);
            if (ready_3b) {
                uint8_t * sum_base = reinterpret_cast<uint8_t *>(state.sum3b) +
                                     static_cast<size_t>(next_3b % kRing3b) * 2 * sum3b_row_bytes;
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * next_3b + r;
                    const uint8_t * top_base =
                        y > 0 ? ring3a_base + static_cast<size_t>((y - 1) & kStage3RingMask) * ring3a_row_bytes
                              : nullptr;
                    const uint8_t * middle_base =
                        ring3a_base + static_cast<size_t>(y & kStage3RingMask) * ring3a_row_bytes;
                    const uint8_t * bottom_base =
                        y + 1 < height2
                            ? ring3a_base + static_cast<size_t>((y + 1) & kStage3RingMask) * ring3a_row_bytes
                            : nullptr;
                    uint8_t * row_destination = sum_base + static_cast<size_t>(r) * sum3b_row_bytes;
                    for (int s = 0; s < full_segments; s++) {
                        const size_t offset = static_cast<size_t>(s) * 12 * kTileBytes;
                        multiply_packed_saturated_3row<12>(
                            top_base != nullptr ? top_base + offset : zero_row, middle_base + offset,
                            bottom_base != nullptr ? bottom_base + offset : zero_row, state.weights_3b, state.bias_3b,
                            4, row_destination + static_cast<size_t>(s) * 4 * kTileBytes, kTileBytes);
                    }
                }
                if (half_tail) {
                    const uint8_t * tail_act = reinterpret_cast<const uint8_t *>(state.tail_act_3b) +
                                               static_cast<size_t>(next_3b % kRing3b) * 36 * kTileBytes;
                    uint8_t * tail_out = reinterpret_cast<uint8_t *>(state.tail_sum_3b) +
                                         static_cast<size_t>(next_3b % kRing3b) * 4 * kTileBytes;
                    multiply_packed_saturated_tile<36>(tail_act, state.weights_3b, state.bias_3b, 4, tail_out,
                                                       kTileBytes);
                }
                next_3b++;
                state.hmx_3b_done.value.store(next_3b, std::memory_order_release);
                continue;
            }
        }

        const bool ready_tail_3a = !half_tail || state.pack_tail_3a_done[next_3a].load(std::memory_order_acquire) != 0;
        const bool tail_sum_free = !half_tail || next_3a < kRing3aTail ||
                                   state.shift_3a_done[next_3a - kRing3aTail].load(std::memory_order_acquire) != 0;
        if (next_3a < pairs && ready_tail_3a && tail_sum_free &&
            (next_3a == 0 || state.shift_2b_done[next_3a - 1].load(std::memory_order_acquire) != 0) &&
            state.shift_2b_done[next_3a].load(std::memory_order_acquire) != 0 &&
            (next_3a + 1 >= pairs || state.shift_2b_done[next_3a + 1].load(std::memory_order_acquire) != 0) &&
            (next_3a < kStage3RingRows / 2 || next_3b > next_3a - (kStage3RingRows / 2 - 1))) {
            if (!ready_3a) ready_3a = ring.try_wait_through(seq_3a);
            if (ready_3a) {
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * next_3a + r;
                    const uint8_t * top_base =
                        y > 0 ? ring2b_base + static_cast<size_t>((y - 1) & kStage3RingMask) * ring2b_row_bytes
                              : nullptr;
                    const uint8_t * middle_base =
                        ring2b_base + static_cast<size_t>(y & kStage3RingMask) * ring2b_row_bytes;
                    const uint8_t * bottom_base =
                        y + 1 < height2
                            ? ring2b_base + static_cast<size_t>((y + 1) & kStage3RingMask) * ring2b_row_bytes
                            : nullptr;
                    uint8_t * out_row = ring3a_base + static_cast<size_t>(y & kStage3RingMask) * ring3a_row_bytes;
                    for (int s = 0; s < full_segments; s++) {
                        const size_t source_offset = static_cast<size_t>(s) * 6 * kTileBytes;
                        const size_t out_offset = static_cast<size_t>(s) * 12 * kTileBytes + 4 * kTileBytes;
                        multiply_packed_saturated_3row<6>(
                            top_base != nullptr ? top_base + source_offset : zero_row, middle_base + source_offset,
                            bottom_base != nullptr ? bottom_base + source_offset : zero_row, state.weights_3a,
                            state.bias_3a, 4, out_row + out_offset, kTileBytes);
                    }
                }
                if (half_tail) {
                    const uint8_t * tail_act = reinterpret_cast<const uint8_t *>(state.tail_act_3a) +
                                               static_cast<size_t>(next_3a % kRing3aTail) * 18 * kTileBytes;
                    uint8_t * tail_out = reinterpret_cast<uint8_t *>(state.tail_sum_3a) +
                                         static_cast<size_t>(next_3a % kRing3aTail) * 4 * kTileBytes;
                    multiply_packed_saturated_tile<18>(tail_act, state.weights_3a, state.bias_3a, 4, tail_out,
                                                       kTileBytes);
                }
                next_3a++;
                state.hmx_3a_done.value.store(next_3a, std::memory_order_release);
                continue;
            }
        }

        pause_thread();
    }

    ring.wait_through(seq_3b);
    state.session->unlock_hmx();
}

inline int needed_producer_tiles(int tile_index, int height, int row_quads) {
    const int last_quad = 16 * tile_index + 15;
    int max_y = last_quad / row_quads + 1;
    if (max_y >= height) max_y = height - 1;
    const int last_needed_quad = (max_y + 1) * row_quads - 1;
    return last_needed_quad / 16 + 1;
}

struct Stage4HeadsState {
    runtime::Session * session;
    runtime::DmaRing * driver_ring;
    const Vector<uint8_t> * map3b;
    Vector<uint8_t> * descriptor_map;
    float * logits;
    const uint8_t * weights_4a_ddr;
    const uint8_t * weights_4b_ddr;
    const uint8_t * weights_head_a_ddr;
    const uint8_t * weights_head_b_ddr;
    int height3;
    int width3;
    int row_quads3;
    int plane_quads3;
    int tiles3;

    uint8_t * weights_4a;
    uint8_t * weights_4b;
    uint8_t * weights_head_a;
    uint8_t * weights_head_b;
    uint8_t * bias_4a;
    uint8_t * bias_4b;
    uint8_t * bias_head_a;
    Vector<float> * head_b_constants;
    Vector<uint8_t> * map4a;
    Vector<uint8_t> * map4b;
    Vector<uint8_t> * act4a;
    Vector<uint8_t> * act4b;
    Vector<uint8_t> * act_head_a;
    Vector<uint8_t> * detector_activations;
    Vector<uint8_t> * head_a_sums;
    Vector<uint8_t> * head_b_sums;

    bool head_a_saturated[16];
    int head_a_fp32_slot[8];
    int head_a_fp32_count;

    AtomicCounter next_im2col_4a;
    AtomicCounter next_im2col_4b;
    AtomicCounter next_im2col_head_a;
    AtomicCounter next_head_a_fp32;
    AtomicCounter next_write_logits;

    AtomicCounter hmx_4a_done;
    AtomicCounter hmx_4b_done;
    AtomicCounter hmx_head_a_done;
    AtomicCounter hmx_head_b_done;

    std::atomic<int> im2col_4a_done[kMaximumTiles4];
    std::atomic<int> im2col_4b_done[kMaximumTiles4];
    std::atomic<int> im2col_head_a_done[kMaximumTiles4];
    std::atomic<int> head_a_fp32_done[kMaximumTiles4];
    std::atomic<int> write_logits_done[kMaximumTiles4];
};

inline Vector<float> load_head_a_constant(const uint8_t * stream, int cb, int offset_floats) {
    constexpr size_t kColumnBlockBytes = 37 * kTileBytes;
    const auto * line =
        reinterpret_cast<const float *>(stream + static_cast<size_t>(cb) * kColumnBlockBytes + 36 * kTileBytes + 1024) +
        offset_floats;
    const Vector<float> * v = vector::vectors(line);
    return vector::deinterleave(vector::deinterleave(v[3], v[2]).low(), vector::deinterleave(v[1], v[0]).low()).low();
}

[[gnu::noinline]] inline void write_logits_tile(const Vector<uint8_t> * __restrict sums,
                                                const Vector<float> * __restrict constants, float * __restrict logits,
                                                int height, int width, int row_quads, int unit) {
    const int total_quads = height * row_quads;
    const int base_quad = 16 * unit;
    const int quads = total_quads - base_quad < 16 ? total_quads - base_quad : 16;

    for (int q = 0; q < quads; q++) {
        const int global_quad = base_quad + q;
        const int y = global_quad / row_quads;
        const int x0 = 4 * (global_quad - y * row_quads);
        const int valid = width - x0 < 4 ? width - x0 : 4;
        float * pixel_rows = logits + static_cast<size_t>(y * width + x0) * 96;
        for (int cb = 0; cb < 3; cb++) {
            Vector<float> rows[4];
            tile::int8::quad_sums(sums + static_cast<size_t>(cb) * 4 * kTileVectors, q, rows);
            const Vector<float> scale = constants[2 * cb];
            const Vector<float> bias = constants[2 * cb + 1];
            if (valid == 4) {
                vector::store(pixel_rows + 32 * cb, rows[0] * scale + bias);
                vector::store(pixel_rows + 96 + 32 * cb, rows[1] * scale + bias);
                vector::store(pixel_rows + 192 + 32 * cb, rows[2] * scale + bias);
                vector::store(pixel_rows + 288 + 32 * cb, rows[3] * scale + bias);
            } else {
                if (valid > 0) vector::store(pixel_rows + 32 * cb, rows[0] * scale + bias);
                if (valid > 1) vector::store(pixel_rows + 96 + 32 * cb, rows[1] * scale + bias);
                if (valid > 2) vector::store(pixel_rows + 192 + 32 * cb, rows[2] * scale + bias);
            }
        }
    }
}

[[gnu::noinline]] inline void convert_head_a_fp32_tile(const Stage4HeadsState & state, const Vector<uint8_t> * sums,
                                                       Vector<uint8_t> * detector) {
    for (int cb = 0; cb < 8; cb++) {
        if (state.head_a_saturated[cb]) continue;
        const Vector<uint8_t> * slices = sums + static_cast<size_t>(state.head_a_fp32_slot[cb]) * 4 * kTileVectors;
        Vector<uint8_t> * out = detector + static_cast<size_t>(cb) * kTileVectors;
        const Vector<float> m = load_head_a_constant(state.weights_head_a_ddr, cb, 0);
        const Vector<float> b = load_head_a_constant(state.weights_head_a_ddr, cb, 128);
        for (int quad = 0; quad < 16; quad++) {
            Vector<float> rows[4];
            tile::int8::quad_sums(slices, quad, rows);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) rows[r] = rows[r] * m + b;
            out[quad] = tile::int8::line_of_rows(rows);
        }
    }
}

inline void stage4_heads_worker(void * pointer, int) {
    Stage4HeadsState & state = *static_cast<Stage4HeadsState *>(pointer);
    const int tiles = state.tiles3;
    const int height = state.height3;
    const int width = state.width3;
    const int row_quads = state.row_quads3;
    const int plane_quads = state.plane_quads3;
    const bool has_fp32 = state.head_a_fp32_count > 0;

    constexpr size_t kAct36Vectors = 36 * kTileVectors;
    constexpr size_t kDetActVectors = 8 * kTileVectors;
    constexpr size_t kHeadASumVectors = 8 * 4 * kTileVectors;
    constexpr size_t kHeadBSumVectors = 3 * 4 * kTileVectors;

    while (true) {
        bool waiting = false;

        int unit = state.next_write_logits.value.load(std::memory_order_relaxed);
        if (unit < tiles) {
            waiting = true;
            if (state.hmx_head_b_done.value.load(std::memory_order_acquire) > unit &&
                state.next_write_logits.value.compare_exchange_strong(unit, unit + 1)) {
                write_logits_tile(state.head_b_sums + static_cast<size_t>(unit % kRing4) * kHeadBSumVectors,
                                  state.head_b_constants, state.logits, height, width, row_quads, unit);
                state.write_logits_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        if (has_fp32) {
            unit = state.next_head_a_fp32.value.load(std::memory_order_relaxed);
            if (unit < tiles) {
                waiting = true;
                if (state.hmx_head_a_done.value.load(std::memory_order_acquire) > unit &&
                    state.next_head_a_fp32.value.compare_exchange_strong(unit, unit + 1)) {
                    convert_head_a_fp32_tile(
                        state, state.head_a_sums + static_cast<size_t>(unit % kRing4) * kHeadASumVectors,
                        state.detector_activations + static_cast<size_t>(unit % kRing4) * kDetActVectors);
                    state.head_a_fp32_done[unit].store(1, std::memory_order_release);
                    continue;
                }
            }
        }

        unit = state.next_im2col_head_a.value.load(std::memory_order_relaxed);
        if (unit < tiles) {
            waiting = true;
            if (state.hmx_4b_done.value.load(std::memory_order_acquire) >=
                    needed_producer_tiles(unit, height, row_quads) &&
                state.hmx_head_a_done.value.load(std::memory_order_acquire) + kRing4 > unit &&
                state.next_im2col_head_a.value.compare_exchange_strong(unit, unit + 1)) {
                build_raster_tile_activations<4>(state.map4b, height, width, row_quads, plane_quads, unit,
                                                 state.act_head_a + static_cast<size_t>(unit % kRing4) * kAct36Vectors);
                state.im2col_head_a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_im2col_4b.value.load(std::memory_order_relaxed);
        if (unit < tiles) {
            waiting = true;
            if (state.hmx_4a_done.value.load(std::memory_order_acquire) >=
                    needed_producer_tiles(unit, height, row_quads) &&
                state.hmx_4b_done.value.load(std::memory_order_acquire) + kRing4 > unit &&
                state.next_im2col_4b.value.compare_exchange_strong(unit, unit + 1)) {
                build_raster_tile_activations<4>(state.map4a, height, width, row_quads, plane_quads, unit,
                                                 state.act4b + static_cast<size_t>(unit % kRing4) * kAct36Vectors);
                state.im2col_4b_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        unit = state.next_im2col_4a.value.load(std::memory_order_relaxed);
        if (unit < tiles) {
            waiting = true;
            if (state.hmx_4a_done.value.load(std::memory_order_acquire) + kRing4 > unit &&
                state.next_im2col_4a.value.compare_exchange_strong(unit, unit + 1)) {
                build_raster_tile_activations<4>(state.map3b, height, width, row_quads, plane_quads, unit,
                                                 state.act4a + static_cast<size_t>(unit % kRing4) * kAct36Vectors);
                state.im2col_4a_done[unit].store(1, std::memory_order_release);
                continue;
            }
        }

        if (!waiting) return;
        pause_thread();
    }
}

inline void stage4_heads_driver(void * pointer) {
    Stage4HeadsState & state = *static_cast<Stage4HeadsState *>(pointer);
    runtime::DmaRing & ring = *state.driver_ring;
    state.session->lock_hmx();

    const bool has_fp32 = state.head_a_fp32_count > 0;
    ring.set_bypass(runtime::DmaBypass::kBoth);
    const uint32_t seq_4a = push_packed_weights_only<36, 4>(ring, state.weights_4a, state.weights_4a_ddr);
    const uint32_t seq_4b = push_packed_weights_only<36, 4>(ring, state.weights_4b, state.weights_4b_ddr);
    const uint32_t seq_head_a =
        has_fp32 ? push_packed_weights_with_output<36, 16>(ring, state.weights_head_a, state.weights_head_a_ddr)
                 : push_packed_weights_only<36, 16>(ring, state.weights_head_a, state.weights_head_a_ddr);
    const uint32_t seq_head_b =
        push_packed_weights_with_output<8, 3>(ring, state.weights_head_b, state.weights_head_b_ddr);

    bool ready_4a = false;
    bool ready_4b = false;
    bool ready_head_a = false;
    bool ready_head_b = false;
    int next_4a = 0;
    int next_4b = 0;
    int next_head_a = 0;
    int next_head_b = 0;

    const int tiles = state.tiles3;
    const size_t plane_bytes = static_cast<size_t>(state.plane_quads3) * vector::kVectorBytes;
    constexpr size_t kAct36Bytes = 36 * kTileBytes;
    constexpr size_t kDetActBytes = 8 * kTileBytes;
    constexpr size_t kHeadASumBytes = 8 * 4 * kTileBytes;
    constexpr size_t kHeadBSumBytes = 3 * 4 * kTileBytes;
    constexpr size_t kHeadAColumnBytesOnly = packed_weight_column_bytes<36>();
    constexpr size_t kHeadAColumnBytesFull = packed_column_block_bytes<36>();
    constexpr size_t kHeadAOutputOffset = packed_weight_column_bytes<36>();
    constexpr size_t kHeadBColumnBytes = packed_column_block_bytes<8>();
    constexpr size_t kHeadBOutputOffset = packed_weight_column_bytes<8>();

    tile::clear_integer_accumulator();

    while (next_head_b < tiles) {
        if (!has_fp32) {
            if (next_head_a < tiles && state.im2col_head_a_done[next_head_a].load(std::memory_order_acquire) != 0 &&
                (next_head_a < kRing4 ||
                 state.write_logits_done[next_head_a - kRing4].load(std::memory_order_acquire) != 0)) {
                if (!ready_head_b) {
                    ready_head_b = ring.try_wait_through(seq_head_b);
                    ready_head_a = ready_head_b;
                }
                if (ready_head_b) {
                    const uint8_t * activations = reinterpret_cast<const uint8_t *>(state.act_head_a) +
                                                  static_cast<size_t>(next_head_a % kRing4) * kAct36Bytes;
                    uint8_t * detector = reinterpret_cast<uint8_t *>(state.detector_activations);
                    uint8_t * descriptor_tile = reinterpret_cast<uint8_t *>(state.descriptor_map) +
                                                static_cast<size_t>(next_head_a) * kTileBytes;
                    multiply_packed_saturated_tile<36>(activations, state.weights_head_a, state.bias_head_a, 8,
                                                       detector, kTileBytes);
                    multiply_packed_saturated_tile<36>(activations, state.weights_head_a + 8 * kHeadAColumnBytesOnly,
                                                       state.bias_head_a + 8 * kBiasBlockBytes, 8, descriptor_tile,
                                                       plane_bytes);
                    uint8_t * sums = reinterpret_cast<uint8_t *>(state.head_b_sums) +
                                     static_cast<size_t>(next_head_a % kRing4) * kHeadBSumBytes;
                    for (int cb = 0; cb < 3; cb++) {
                        const uint8_t * column = state.weights_head_b + static_cast<size_t>(cb) * kHeadBColumnBytes;
                        multiply_uint8_int8_packed(detector, 8 * kTileBytes - 1, column, 8 * kWeightTileBytes - 1);
                        tile::int8::store_int32_as_uint8_slices(sums + static_cast<size_t>(cb) * 4 * kTileBytes,
                                                                column + kHeadBOutputOffset);
                    }
                    next_head_a++;
                    next_head_b++;
                    state.hmx_head_a_done.value.store(next_head_a, std::memory_order_release);
                    state.hmx_head_b_done.value.store(next_head_b, std::memory_order_release);
                    continue;
                }
            }
        } else {
            if (next_head_b < tiles && state.head_a_fp32_done[next_head_b].load(std::memory_order_acquire) != 0 &&
                (next_head_b < kRing4 ||
                 state.write_logits_done[next_head_b - kRing4].load(std::memory_order_acquire) != 0)) {
                if (!ready_head_b) ready_head_b = ring.try_wait_through(seq_head_b);
                if (ready_head_b) {
                    const uint8_t * activations = reinterpret_cast<const uint8_t *>(state.detector_activations) +
                                                  static_cast<size_t>(next_head_b % kRing4) * kDetActBytes;
                    uint8_t * sums = reinterpret_cast<uint8_t *>(state.head_b_sums) +
                                     static_cast<size_t>(next_head_b % kRing4) * kHeadBSumBytes;
                    for (int cb = 0; cb < 3; cb++) {
                        const uint8_t * column = state.weights_head_b + static_cast<size_t>(cb) * kHeadBColumnBytes;
                        multiply_uint8_int8_packed(activations, 8 * kTileBytes - 1, column, 8 * kWeightTileBytes - 1);
                        tile::int8::store_int32_as_uint8_slices(sums + static_cast<size_t>(cb) * 4 * kTileBytes,
                                                                column + kHeadBOutputOffset);
                    }
                    next_head_b++;
                    state.hmx_head_b_done.value.store(next_head_b, std::memory_order_release);
                    continue;
                }
            }

            if (next_head_a < tiles && state.im2col_head_a_done[next_head_a].load(std::memory_order_acquire) != 0 &&
                (next_head_a < kRing4 || next_head_b > next_head_a - kRing4)) {
                if (!ready_head_a) ready_head_a = ring.try_wait_through(seq_head_a);
                if (ready_head_a) {
                    const uint8_t * activations = reinterpret_cast<const uint8_t *>(state.act_head_a) +
                                                  static_cast<size_t>(next_head_a % kRing4) * kAct36Bytes;
                    uint8_t * detector = reinterpret_cast<uint8_t *>(state.detector_activations) +
                                         static_cast<size_t>(next_head_a % kRing4) * kDetActBytes;
                    uint8_t * sums = reinterpret_cast<uint8_t *>(state.head_a_sums) +
                                     static_cast<size_t>(next_head_a % kRing4) * kHeadASumBytes;
                    uint8_t * descriptor_tile = reinterpret_cast<uint8_t *>(state.descriptor_map) +
                                                static_cast<size_t>(next_head_a) * kTileBytes;

                    for (int cb = 0; cb < 8; cb++) {
                        const uint8_t * column = state.weights_head_a + static_cast<size_t>(cb) * kHeadAColumnBytesFull;
                        multiply_uint8_int8_packed(activations, 18 * kTileBytes - 1, column, 18 * kWeightTileBytes - 1);
                        multiply_uint8_int8_packed(activations + 18 * kTileBytes, 18 * kTileBytes - 1,
                                                   column + 18 * kWeightTileBytes, 18 * kWeightTileBytes - 1);
                        if (state.head_a_saturated[cb]) {
                            tile::load_output_block(state.bias_head_a + static_cast<size_t>(cb) * kBiasBlockBytes);
                            tile::store_uint8_saturated(detector + static_cast<size_t>(cb) * kTileBytes);
                        } else {
                            tile::int8::store_int32_as_uint8_slices(
                                sums + static_cast<size_t>(state.head_a_fp32_slot[cb]) * 4 * kTileBytes,
                                column + kHeadAOutputOffset);
                        }
                    }
                    for (int cb = 8; cb < 16; cb += 2) {
                        multiply_packed_pair_saturated_tile<36>(
                            activations, state.weights_head_a + static_cast<size_t>(cb) * kHeadAColumnBytesFull,
                            state.weights_head_a + static_cast<size_t>(cb + 1) * kHeadAColumnBytesFull,
                            state.bias_head_a + static_cast<size_t>(cb) * kBiasBlockBytes,
                            state.bias_head_a + static_cast<size_t>(cb + 1) * kBiasBlockBytes,
                            descriptor_tile + static_cast<size_t>(cb - 8) * plane_bytes,
                            descriptor_tile + static_cast<size_t>(cb - 7) * plane_bytes);
                    }
                    next_head_a++;
                    state.hmx_head_a_done.value.store(next_head_a, std::memory_order_release);
                    continue;
                }
            }
        }

        if (next_4b < tiles && state.im2col_4b_done[next_4b].load(std::memory_order_acquire) != 0) {
            if (!ready_4b) ready_4b = ring.try_wait_through(seq_4b);
            if (ready_4b) {
                const uint8_t * activations = reinterpret_cast<const uint8_t *>(state.act4b) +
                                              static_cast<size_t>(next_4b % kRing4) * kAct36Bytes;
                uint8_t * destination =
                    reinterpret_cast<uint8_t *>(state.map4b) + static_cast<size_t>(next_4b) * kTileBytes;
                multiply_packed_saturated_tile<36>(activations, state.weights_4b, state.bias_4b, 4, destination,
                                                   plane_bytes);
                next_4b++;
                state.hmx_4b_done.value.store(next_4b, std::memory_order_release);
                continue;
            }
        }

        if (next_4a < tiles && state.im2col_4a_done[next_4a].load(std::memory_order_acquire) != 0) {
            if (!ready_4a) ready_4a = ring.try_wait_through(seq_4a);
            if (ready_4a) {
                const uint8_t * activations = reinterpret_cast<const uint8_t *>(state.act4a) +
                                              static_cast<size_t>(next_4a % kRing4) * kAct36Bytes;
                uint8_t * destination =
                    reinterpret_cast<uint8_t *>(state.map4a) + static_cast<size_t>(next_4a) * kTileBytes;
                multiply_packed_saturated_tile<36>(activations, state.weights_4a, state.bias_4a, 4, destination,
                                                   plane_bytes);
                next_4a++;
                state.hmx_4a_done.value.store(next_4a, std::memory_order_release);
                continue;
            }
        }

        pause_thread();
    }

    ring.wait_through(seq_head_b);
    state.session->unlock_hmx();
}

struct SessionStates {
    std::atomic<int> in_use{0};
    CachedBiasCache biases;
    StemState stem;
    Stage3State stage3;
    Stage4HeadsState stage4_heads;
};

inline void clear_zero_tiles(uint8_t * destination, int tile_count) {
    auto * vectors = vector::vectors(destination);
    const Vector<uint8_t> zero = Vector<uint8_t>::zero();
    for (int i = 0; i < tile_count * kTileVectors; i++) vectors[i] = zero;
}

inline runtime::Status run_stem(runtime::Session & session, const uint8_t * image, uint8_t * map2b_raw, int height,
                                int width, const uint8_t * weights_1a, const uint8_t * weights_1b,
                                const uint8_t * weights_2a, const uint8_t * weights_2b) {
    if (stem_scratch_bytes(width) > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
    schedule::Resources * resources = schedule::session_resources(session);
    SessionStates * states = session.state<SessionStates>();
    if (resources == nullptr || states == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse guard(resources->in_use);
    const runtime::ExclusiveUse state_guard(states->in_use);
    if (!guard.taken() || !state_guard.taken()) return std::unexpected(runtime::Error::kBadParameter);

    states->biases.ensure_saturated<0, 0, 1, 2>(weights_1a);
    states->biases.ensure_saturated<1, 2, 18, 2>(weights_1b);
    states->biases.ensure_saturated<2, 4, 18, 2>(weights_2a);
    states->biases.ensure_saturated<3, 6, 18, 2>(weights_2b);

    StemState & state = states->stem;
    state.session = &session;
    state.driver_ring = resources->driver_ring.get();
    state.image = image;
    state.map2b = vector::vectors(align_tile_pointer(map2b_raw));
    state.weights_1a_ddr = weights_1a;
    state.weights_1b_ddr = weights_1b;
    state.weights_2a_ddr = weights_2a;
    state.weights_2b_ddr = weights_2b;
    state.height = height;
    state.width = width;
    state.height1 = height / 2;
    state.width1 = width / 2;
    state.height2 = height / 4;
    state.width2 = width / 4;
    state.segments0 = segments_of(width);
    state.segments1 = segments_of(width / 2);
    state.row_quads2 = row_quads_of(state.width2);
    state.plane_quads2 = plane_quads_of(state.height2, state.width2);
    state.pairs_0 = height / 2;
    state.pairs_1 = height / 4;

    uint8_t * cursor = align_tile_pointer(session.vtcm());
    const auto take = [&](size_t bytes) {
        uint8_t * at = cursor;
        cursor += bytes;
        return at;
    };
    state.weights_1a = take(packed_weights_only_bytes<1, 2>());
    state.weights_1b = take(packed_weights_only_bytes<18, 2>());
    state.weights_2a = take(packed_weights_only_bytes<18, 2>());
    state.weights_2b = take(packed_weights_only_bytes<18, 2>());
    uint8_t * bias_vtcm = take(kTileBytes);
    memcpy(bias_vtcm, states->biases.blocks[0], 8 * kBiasBlockBytes);
    state.bias_1a = bias_vtcm;
    state.bias_1b = bias_vtcm + 2 * kBiasBlockBytes;
    state.bias_2a = bias_vtcm + 4 * kBiasBlockBytes;
    state.bias_2b = bias_vtcm + 6 * kBiasBlockBytes;
    state.zero_row = take(6 * kTileBytes);
    clear_zero_tiles(state.zero_row, 6);
    state.ring1a = vector::vectors(take(static_cast<size_t>(kStemRingRows) * state.segments0 * 6 * kTileBytes));
    state.ring1b = vector::vectors(take(static_cast<size_t>(kStemRingRows) * state.segments1 * 6 * kTileBytes));
    state.ring2a = vector::vectors(take(static_cast<size_t>(kStemRingRows) * state.segments1 * 6 * kTileBytes));
    state.act1a = vector::vectors(take(static_cast<size_t>(kRing1a) * 2 * state.segments0 * kTileBytes));
    state.sum1b = vector::vectors(take(static_cast<size_t>(kRing1b) * 2 * state.segments0 * 2 * kTileBytes));
    state.sum2b = vector::vectors(take(static_cast<size_t>(kRing2b) * 2 * state.segments1 * 2 * kTileBytes));

    state.next_im2col_1a.value.store(0, std::memory_order_relaxed);
    state.next_shift_1a.value.store(0, std::memory_order_relaxed);
    state.next_pool_1b.value.store(0, std::memory_order_relaxed);
    state.next_shift_2a.value.store(0, std::memory_order_relaxed);
    state.next_pool_2b.value.store(0, std::memory_order_relaxed);
    state.hmx_1a_done.value.store(0, std::memory_order_relaxed);
    state.hmx_1b_done.value.store(0, std::memory_order_relaxed);
    state.hmx_2a_done.value.store(0, std::memory_order_relaxed);
    state.hmx_2b_done.value.store(0, std::memory_order_relaxed);

    for (int i = 0; i < state.pairs_0; i++) {
        state.im2col_1a_done[i].store(0, std::memory_order_relaxed);
        state.shift_1a_done[i].store(0, std::memory_order_relaxed);
        state.pool_1b_done[i].store(0, std::memory_order_relaxed);
    }
    for (int i = 0; i < state.pairs_1; i++) {
        state.shift_2a_done[i].store(0, std::memory_order_relaxed);
        state.pool_2b_done[i].store(0, std::memory_order_relaxed);
    }

    return runtime::run_parallel_with_driver(session, runtime::kHvxThreads, stem_worker, stem_driver, &state);
}

inline runtime::Status run_stage3(runtime::Session & session, const uint8_t * map2b_raw, uint8_t * map3b_raw,
                                  int height, int width, const uint8_t * weights_3a, const uint8_t * weights_3b) {
    if (stage3_scratch_bytes(width) > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
    schedule::Resources * resources = schedule::session_resources(session);
    SessionStates * states = session.state<SessionStates>();
    if (resources == nullptr || states == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse guard(resources->in_use);
    const runtime::ExclusiveUse state_guard(states->in_use);
    if (!guard.taken() || !state_guard.taken()) return std::unexpected(runtime::Error::kBadParameter);

    states->biases.ensure_saturated<4, 8, 18, 4>(weights_3a);
    states->biases.ensure_saturated<5, 12, 36, 4>(weights_3b);

    Stage3State & state = states->stage3;
    state.session = &session;
    state.driver_ring = resources->driver_ring.get();
    state.map2b = vector::vectors(align_tile_pointer(map2b_raw));
    state.map3b = vector::vectors(align_tile_pointer(map3b_raw));
    state.weights_3a_ddr = weights_3a;
    state.weights_3b_ddr = weights_3b;
    state.height2 = height / 4;
    state.width2 = width / 4;
    state.row_quads2 = row_quads_of(state.width2);
    state.plane_quads2 = plane_quads_of(state.height2, state.width2);
    state.height3 = height / 8;
    state.width3 = width / 8;
    state.row_quads3 = row_quads_of(state.width3);
    state.plane_quads3 = plane_quads_of(state.height3, state.width3);
    state.half_tail = uses_half_tail(state.width2);
    state.full_segments = full_segments_of(state.width2);
    state.tail_pixels = state.half_tail ? (state.width2 & 63) : 0;
    state.pairs = state.height3;

    uint8_t * cursor = align_tile_pointer(session.vtcm());
    const auto take = [&](size_t bytes) {
        uint8_t * at = cursor;
        cursor += bytes;
        return at;
    };
    const size_t full = static_cast<size_t>(state.full_segments);
    const size_t ring2b_row_bytes = (full * 6 + (state.half_tail ? 3 : 0)) * kTileBytes;
    const size_t ring3a_row_bytes = (full * 12 + (state.half_tail ? 6 : 0)) * kTileBytes;
    state.weights_3a = take(packed_weights_only_bytes<18, 4>());
    state.weights_3b = take(packed_weights_only_bytes<36, 4>());
    uint8_t * bias_vtcm = take(kTileBytes);
    memcpy(bias_vtcm, states->biases.blocks[8], 8 * kBiasBlockBytes);
    state.bias_3a = bias_vtcm;
    state.bias_3b = bias_vtcm + 4 * kBiasBlockBytes;
    state.zero_row = take(12 * kTileBytes);
    clear_zero_tiles(state.zero_row, 12);
    state.ring2b = vector::vectors(take(static_cast<size_t>(kStage3RingRows) * ring2b_row_bytes));
    state.ring3a = vector::vectors(take(static_cast<size_t>(kStage3RingRows) * ring3a_row_bytes));
    state.sum3b = vector::vectors(take(static_cast<size_t>(kRing3b) * 2 * full * 4 * kTileBytes));
    if (state.half_tail) {
        state.tail_act_3a = vector::vectors(take(static_cast<size_t>(kRing3aTail) * 18 * kTileBytes));
        state.tail_sum_3a = vector::vectors(take(static_cast<size_t>(kRing3aTail) * 4 * kTileBytes));
        state.tail_act_3b = vector::vectors(take(static_cast<size_t>(kRing3b) * 36 * kTileBytes));
        state.tail_sum_3b = vector::vectors(take(static_cast<size_t>(kRing3b) * 4 * kTileBytes));
    } else {
        state.tail_act_3a = nullptr;
        state.tail_sum_3a = nullptr;
        state.tail_act_3b = nullptr;
        state.tail_sum_3b = nullptr;
    }

    state.next_shift_2b.value.store(0, std::memory_order_relaxed);
    state.next_pack_tail_3a.value.store(0, std::memory_order_relaxed);
    state.next_shift_3a.value.store(0, std::memory_order_relaxed);
    state.next_pack_tail_3b.value.store(0, std::memory_order_relaxed);
    state.next_pool_3b.value.store(0, std::memory_order_relaxed);
    state.hmx_3a_done.value.store(0, std::memory_order_relaxed);
    state.hmx_3b_done.value.store(0, std::memory_order_relaxed);
    for (int i = 0; i < state.pairs; i++) {
        state.shift_2b_done[i].store(0, std::memory_order_relaxed);
        state.pack_tail_3a_done[i].store(0, std::memory_order_relaxed);
        state.shift_3a_done[i].store(0, std::memory_order_relaxed);
        state.pack_tail_3b_done[i].store(0, std::memory_order_relaxed);
        state.pool_3b_done[i].store(0, std::memory_order_relaxed);
    }

    return runtime::run_parallel_with_driver(session, runtime::kHvxThreads, stage3_worker, stage3_driver, &state);
}

inline runtime::Status run_stage4_heads(runtime::Session & session, const uint8_t * map3b_raw,
                                        uint8_t * descriptor_map_raw, float * logits, int height, int width,
                                        const uint8_t * weights_4a, const uint8_t * weights_4b,
                                        const uint8_t * weights_head_a, const uint8_t * weights_head_b) {
    if (stage4_heads_scratch_bytes(height, width) > session.vtcm_bytes()) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    schedule::Resources * resources = schedule::session_resources(session);
    SessionStates * states = session.state<SessionStates>();
    if (resources == nullptr || states == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse guard(resources->in_use);
    const runtime::ExclusiveUse state_guard(states->in_use);
    if (!guard.taken() || !state_guard.taken()) return std::unexpected(runtime::Error::kBadParameter);

    states->biases.ensure_saturated<6, 16, 36, 4>(weights_4a);
    states->biases.ensure_saturated<7, 20, 36, 4>(weights_4b);
    states->biases.ensure_head_a(weights_head_a);

    Stage4HeadsState & state = states->stage4_heads;
    state.session = &session;
    state.driver_ring = resources->driver_ring.get();
    state.map3b = vector::vectors(align_tile_pointer(map3b_raw));
    state.descriptor_map = vector::vectors(align_tile_pointer(descriptor_map_raw));
    state.logits = logits;
    state.weights_4a_ddr = weights_4a;
    state.weights_4b_ddr = weights_4b;
    state.weights_head_a_ddr = weights_head_a;
    state.weights_head_b_ddr = weights_head_b;
    state.height3 = height / 8;
    state.width3 = width / 8;
    state.row_quads3 = row_quads_of(state.width3);
    state.plane_quads3 = plane_quads_of(state.height3, state.width3);
    state.tiles3 = state.plane_quads3 / 16;

    for (int cb = 0; cb < 16; cb++) state.head_a_saturated[cb] = states->biases.head_a_saturated[cb];
    for (int cb = 0; cb < 8; cb++) state.head_a_fp32_slot[cb] = states->biases.head_a_fp32_slot[cb];
    state.head_a_fp32_count = states->biases.head_a_fp32_count;

    uint8_t * cursor = align_tile_pointer(session.vtcm());
    const auto take = [&](size_t bytes) {
        uint8_t * at = cursor;
        cursor += bytes;
        return at;
    };
    const size_t map4_bytes = static_cast<size_t>(4) * static_cast<size_t>(state.plane_quads3) * vector::kVectorBytes;
    state.weights_4a = take(packed_weights_only_bytes<36, 4>());
    state.weights_4b = take(packed_weights_only_bytes<36, 4>());
    state.weights_head_a = take(packed_weight_stream_bytes<36, 16>());
    state.weights_head_b = take(packed_weight_stream_bytes<8, 3>());
    uint8_t * bias_vtcm = take(4 * kTileBytes);
    memcpy(bias_vtcm, states->biases.blocks[16], 24 * kBiasBlockBytes);
    state.bias_4a = bias_vtcm;
    state.bias_4b = bias_vtcm + 4 * kBiasBlockBytes;
    state.bias_head_a = bias_vtcm + 8 * kBiasBlockBytes;
    uint8_t * head_b_constants_vtcm = bias_vtcm + 3 * kTileBytes;
    for (int cb = 0; cb < 3; cb++) {
        memcpy(head_b_constants_vtcm + static_cast<size_t>(cb) * 256,
               weights_head_b + static_cast<size_t>(cb) * 9 * kTileBytes + 8 * kTileBytes + 1024, 256);
    }
    state.head_b_constants = vector::vectors(reinterpret_cast<float *>(head_b_constants_vtcm));
    state.map4a = vector::vectors(take(map4_bytes));
    state.map4b = vector::vectors(take(map4_bytes));
    state.act4a = vector::vectors(take(static_cast<size_t>(kRing4) * 36 * kTileBytes));
    state.act4b = vector::vectors(take(static_cast<size_t>(kRing4) * 36 * kTileBytes));
    state.act_head_a = vector::vectors(take(static_cast<size_t>(kRing4) * 36 * kTileBytes));
    state.detector_activations = vector::vectors(take(static_cast<size_t>(kRing4) * 8 * kTileBytes));
    state.head_a_sums = vector::vectors(take(static_cast<size_t>(kRing4) * 8 * 4 * kTileBytes));
    state.head_b_sums = vector::vectors(take(static_cast<size_t>(kRing4) * 3 * 4 * kTileBytes));

    state.next_im2col_4a.value.store(0, std::memory_order_relaxed);
    state.next_im2col_4b.value.store(0, std::memory_order_relaxed);
    state.next_im2col_head_a.value.store(0, std::memory_order_relaxed);
    state.next_head_a_fp32.value.store(0, std::memory_order_relaxed);
    state.next_write_logits.value.store(0, std::memory_order_relaxed);
    state.hmx_4a_done.value.store(0, std::memory_order_relaxed);
    state.hmx_4b_done.value.store(0, std::memory_order_relaxed);
    state.hmx_head_a_done.value.store(0, std::memory_order_relaxed);
    state.hmx_head_b_done.value.store(0, std::memory_order_relaxed);
    for (int i = 0; i < state.tiles3; i++) {
        state.im2col_4a_done[i].store(0, std::memory_order_relaxed);
        state.im2col_4b_done[i].store(0, std::memory_order_relaxed);
        state.im2col_head_a_done[i].store(0, std::memory_order_relaxed);
        state.head_a_fp32_done[i].store(0, std::memory_order_relaxed);
        state.write_logits_done[i].store(0, std::memory_order_relaxed);
    }

    return runtime::run_parallel_with_driver(session, runtime::kHvxThreads, stage4_heads_worker, stage4_heads_driver,
                                             &state);
}

inline void extract_native_descriptor_cell(const Vector<uint8_t> * __restrict descriptor_map, int width3,
                                           int row_quads3, int plane_quads3, int cell,
                                           Vector<uint8_t> * __restrict destination) {
    const int y = cell / width3;
    const int x = cell - y * width3;
    const int quad = y * row_quads3 + (x >> 2);
    const int rotation = (x & 3) * 32;
    Vector<uint8_t> slices[8];
#pragma clang loop unroll(full)
    for (int cb = 0; cb < 8; cb++) {
        const Vector<uint8_t> unpacked =
            tile::int8::unpack_saturated_quad(descriptor_map[static_cast<size_t>(cb) * plane_quads3 + quad]);
        slices[cb] = vector::rotate_right_bytes(unpacked, rotation);
    }
    const Vector<uint8_t> pair01 = vector::interleave_chunks<32>(slices[1], slices[0]).low();
    const Vector<uint8_t> pair23 = vector::interleave_chunks<32>(slices[3], slices[2]).low();
    destination[0] = vector::interleave_chunks<64>(pair23, pair01).low();
    const Vector<uint8_t> pair45 = vector::interleave_chunks<32>(slices[5], slices[4]).low();
    const Vector<uint8_t> pair67 = vector::interleave_chunks<32>(slices[7], slices[6]).low();
    destination[1] = vector::interleave_chunks<64>(pair67, pair45).low();
}

}

#pragma GCC visibility pop
