#pragma once

#include <atomic>

#include "dsp/runtime/heap.h"

namespace benzene::models::cosmos3_edge {

constexpr int kQueryHeads = 16;
constexpr int kKvHeads = 8;
constexpr int kHeadDimensions = 128;
constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kQueryWidth = kQueryHeads * kHeadDimensions;
constexpr int kKvWidth = kKvHeads * kHeadDimensions;
constexpr int kQkvColumns = kQueryWidth + 2 * kKvWidth;
constexpr int kMaximumKvCacheBlocks = 1024;
constexpr int kMaximumKvCacheLayers = 64;

struct KvCache {
    runtime::HeapArray<_Float16> keys[kMaximumKvCacheLayers];
    runtime::HeapArray<_Float16> values[kMaximumKvCacheLayers];
    int layers;
    int capacity;
    int keys_count;
};

struct LanguageModelState {
    std::atomic<int> in_use;
    KvCache kv_cache;
};

}
