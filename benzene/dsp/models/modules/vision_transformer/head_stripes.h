#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"

namespace benzene::models::vision_transformer {

namespace fp16 = tile::fp16;

constexpr int kHeadTiles = kHeadDimensions / 32;

template <int kDTiles = kHeadTiles>
struct HeadStripes {
    int heads;
    int blocks;
    int stripe;
    int count;
    template <bool kStriped = true>
    constexpr int first_block(int block) const {
        int first = 0;
        if constexpr (kStriped) {
            for (int step = count >> 1; step > 0; step >>= 1) {
                if (first + step * stripe <= block) first += step * stripe;
            }
        }
        return first;
    }
    template <bool kStriped = true>
    constexpr size_t head_block(int head, int block) const {
        return static_cast<size_t>(head) * stripe + block +
               static_cast<size_t>(first_block<kStriped>(block)) * (heads - 1);
    }
    template <bool kStriped = true>
    constexpr size_t value_tile(int head, int tile, int block) const {
        return static_cast<size_t>(kDTiles * head + tile) * stripe + block +
               static_cast<size_t>(first_block<kStriped>(block)) * (kDTiles * heads - 1);
    }
};

constexpr size_t kL2SetSpan = 128 * 1024;
constexpr int kL2Ways = 8;
constexpr int kQkvTensors = 3;

template <int kDTiles = kHeadTiles>
constexpr int l2_block_span() {
    return static_cast<int>((kL2SetSpan / fp16::kBytes) / (kDTiles & -kDTiles));
}

template <int kDTiles = kHeadTiles>
constexpr int heads_per_set(int heads, int stride) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    int common = 1;
    while (common < kSpan && stride % (2 * common) == 0) common *= 2;
    const int offsets = kSpan / common;
    return (heads + offsets - 1) / offsets;
}

template <int kDTiles = kHeadTiles, int kTensors = kQkvTensors>
constexpr int stripe_factor(int heads) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    for (int factor = 1; factor <= kSpan; factor *= 2) {
        if (kTensors * heads_per_set<kDTiles>(heads, factor) > kL2Ways) return factor;
    }
    return 0;
}

template <int kDTiles = kHeadTiles, int kTensors = kQkvTensors>
constexpr int query_factor(int heads) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    for (int factor = 1; factor <= kSpan; factor *= 2) {
        if (heads_per_set<kDTiles>(heads, factor) + kTensors - 1 > kL2Ways) return factor;
    }
    return 0;
}

template <int kDTiles = kHeadTiles>
constexpr int stripe_bits(int heads) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    int bits = 0;
    while ((2 << bits) <= kSpan && heads_per_set<kDTiles>(heads, 2 << bits) <= 1) bits++;
    return bits;
}

template <int kHeads, int kDTiles = kHeadTiles, int kTensors = kQkvTensors, bool kUnstripedQueries = true>
constexpr HeadStripes<kDTiles> head_stripes(int blocks) {
    constexpr int kFactor = stripe_factor<kDTiles, kTensors>(kHeads);
    constexpr int kQueryFactor = kUnstripedQueries ? query_factor<kDTiles, kTensors>(kHeads) : 0;
    constexpr int kStripeBits = stripe_bits<kDTiles>(kHeads);
    if (kFactor == 0 || blocks <= 0 || blocks % kFactor != 0 || (kQueryFactor != 0 && blocks % kQueryFactor == 0)) {
        return {kHeads, blocks, blocks, 1};
    }
    const int halvings = std::countr_zero(static_cast<unsigned>(blocks)) - kStripeBits;
    const int stripe = blocks >> halvings;
    if (static_cast<size_t>(kHeads) * stripe * kDTiles * fp16::kBytes > runtime::DmaDescriptor::kMaximumStride) {
        return {kHeads, blocks, blocks, 1};
    }
    return {kHeads, blocks, stripe, 1 << halvings};
}

struct HeadKeySource {
    using Element = _Float16;
};

struct HeadValueSource {
    using Element = _Float16;
};

template <int kDTiles = kHeadTiles>
using HeadSource =
    schedule::Placed<HeadStripes<kDTiles>, schedule::Reads<HeadKeySource>, schedule::Reads<HeadValueSource>>;

template <int kDTiles = kHeadTiles>
inline schedule::Transfer head_transfer(const HeadSource<kDTiles> & s, int head, int part, size_t key_offset,
                                        size_t value_offset) {
    const _Float16 * keys = s.template read<HeadKeySource>();
    const _Float16 * values = s.template read<HeadValueSource>();
    if (s.count == 1) {
        const uint32_t bytes = static_cast<uint32_t>(s.blocks) * kDTiles * fp16::kBytes;
        return {part == 0 ? key_offset : value_offset,
                (part == 0 ? keys : values) + static_cast<size_t>(head) * s.blocks * kDTiles * fp16::kHalfwords,
                bytes,
                1,
                bytes,
                bytes};
    }
    const uint32_t tile_row = static_cast<uint32_t>(s.stripe) * fp16::kBytes;
    const uint32_t stride = static_cast<uint32_t>(s.heads) * kDTiles * tile_row;
    const uint32_t rows = static_cast<uint32_t>(s.count);
    if (part == 0) {
        return {key_offset,
                keys + s.head_block(head, 0) * kDTiles * fp16::kHalfwords,
                kDTiles * tile_row,
                rows,
                kDTiles * tile_row,
                stride};
    }
    const int tile = part - 1;
    return {value_offset + static_cast<size_t>(tile) * s.blocks * fp16::kBytes,
            values + s.value_tile(head, tile, 0) * fp16::kHalfwords,
            tile_row,
            rows,
            tile_row,
            stride};
}

template <int kDTiles = kHeadTiles>
constexpr int head_transfers(const HeadStripes<kDTiles> & s) {
    return s.count == 1 ? 2 : 1 + kDTiles;
}

}
