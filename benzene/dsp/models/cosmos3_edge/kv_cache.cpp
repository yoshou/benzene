#include <cstring>

#include "dsp/models/cosmos3_edge/cosmos3_edge.h"
#include "dsp/models/cosmos3_edge/state.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/tile/fp16.h"

namespace benzene::models::cosmos3_edge {

namespace fp16 = tile::fp16;

runtime::Status initialize_kv_cache(runtime::Session & session, int layers, int capacity) {
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    KvCache & cache = state->kv_cache;
    cache = KvCache{};
    if (capacity <= 0 || layers <= 0) return {};
    if (layers > kMaximumKvCacheLayers || capacity > kMaximumKvCacheBlocks * 32) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const int blocks = (capacity + 31) / 32;
    const size_t halfwords = static_cast<size_t>(kKvHeads) * blocks * kHeadTiles * fp16::kHalfwords;
    for (int layer = 0; layer < layers; layer++) {
        if (!runtime::allocate(cache.keys[layer], halfwords) || !runtime::allocate(cache.values[layer], halfwords)) {
            cache = KvCache{};
            return std::unexpected(runtime::Error::kNoMemory);
        }
        memset(cache.keys[layer].get(), 0, halfwords * 2);
        memset(cache.values[layer].get(), 0, halfwords * 2);
        cache.layers = layer + 1;
    }
    cache.capacity = blocks;
    return {};
}

runtime::Status prepare_workspaces(runtime::Session &, int) {
    return {};
}

}
