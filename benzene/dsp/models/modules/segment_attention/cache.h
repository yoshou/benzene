#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/vision_transformer/head_stripes.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/vector.h"

namespace benzene::models::segment_attention {

namespace fp16 = tile::fp16;
using vision_transformer::kHeads;
using vision_transformer::kHeadTiles;

struct CacheArguments {
    const _Float16 * keys;
    const _Float16 * values;
    uint8_t * cache_keys;
    uint8_t * cache_values;
    int stride;
    int frame_blocks;
    int blocks;
    int cache_frames;
    int frames;
    int frames_seen;
};

struct CacheLayout {
    static const _Float16 * keys(const CacheArguments & a) { return a.keys; }
    static const _Float16 * values(const CacheArguments & a) { return a.values; }
    static uint8_t * cache_keys(const CacheArguments & a) { return a.cache_keys; }
    static uint8_t * cache_values(const CacheArguments & a) { return a.cache_values; }
    static int stride(const CacheArguments & a) { return a.stride; }
    static int frame_blocks(const CacheArguments & a) { return a.frame_blocks; }
    static int blocks(const CacheArguments & a) { return a.blocks; }
    static int cache_frames(const CacheArguments & a) { return a.cache_frames; }
    static int frames_seen(const CacheArguments & a) { return a.frames_seen; }
};

template <class L, class A>
concept CachedTilesLayout = requires(const A & a) {
    { L::keys(a) } -> std::convertible_to<const _Float16 *>;
    { L::values(a) } -> std::convertible_to<const _Float16 *>;
    { L::cache_keys(a) } -> std::convertible_to<uint8_t *>;
    { L::cache_values(a) } -> std::convertible_to<uint8_t *>;
    { L::stride(a) } -> std::convertible_to<int>;
    { L::frame_blocks(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
    { L::cache_frames(a) } -> std::convertible_to<int>;
    { L::frames_seen(a) } -> std::convertible_to<int>;
};

template <class A, CachedTilesLayout<A> L>
struct CopyToCache {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(fp16::kBytes % 128 == 0);

    static void copy_tiles(uint8_t * destination, const _Float16 * source, int tiles) {
        const auto * from = reinterpret_cast<const uint8_t *>(source);
        const size_t vectors = static_cast<size_t>(tiles) * (fp16::kBytes / 128);
        for (size_t k = 0; k < vectors; k++) {
            vector::store_unaligned(destination + 128 * k, vector::load_unaligned<uint8_t>(from + 128 * k));
        }
    }

    static void run(const A & a, schedule::Unit unit) {
        const int f = unit.index / kHeads;
        const int head = unit.index % kHeads;
        const int blocks = L::blocks(a);
        const int capacity = L::cache_frames(a) * blocks;
        const int slot = (L::frames_seen(a) + f) % L::cache_frames(a) * blocks;
        const size_t first = static_cast<size_t>(f) * L::frame_blocks(a);
        copy_tiles(L::cache_keys(a) + (static_cast<size_t>(head) * capacity + slot) * kHeadTiles * fp16::kBytes,
                   L::keys(a) + (static_cast<size_t>(head) * L::stride(a) + first) * kHeadTiles * fp16::kHalfwords,
                   blocks * kHeadTiles);
        for (int dt = 0; dt < kHeadTiles; dt++) {
            copy_tiles(
                L::cache_values(a) + ((static_cast<size_t>(head) * kHeadTiles + dt) * capacity + slot) * fp16::kBytes,
                L::values(a) +
                    ((static_cast<size_t>(head) * kHeadTiles + dt) * L::stride(a) + first) * fp16::kHalfwords,
                blocks);
        }
    }
};

struct CacheUnits {
    static int units(const CacheArguments & a) { return a.frames * kHeads; }
};

using CacheSchedule = schedule::WorkerPipeline<CacheArguments, CopyToCache<CacheArguments, CacheLayout>, CacheUnits>;

}
