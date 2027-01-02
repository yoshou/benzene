#pragma once

#include <atomic>
#include <cstdint>
#include <pthread.h>

namespace dsp2x86 {

struct alignas(64) Fp16AccumulatorGroup8 {
    int32_t mantissa[8] = {};
    int32_t shift[8] = {};
    int32_t frame[8] = {};
    int32_t estimate[8] = {};
    int32_t started[8] = {};
};

struct HmxWorkerPool {
    static constexpr int kMaxWorkers = 31;

    struct Task {
        void (*function)(void * context, int worker_index, int worker_count) = nullptr;
        void * context = nullptr;
        int total_threads = 1;
    };

    pthread_t threads[kMaxWorkers] = {};
    int worker_count = 0;
    bool initialized = false;

    alignas(64) std::atomic<uint32_t> generation{0};
    std::atomic<bool> shutdown{false};
    Task current_task{};

    alignas(64) std::atomic<int> remaining{0};
    std::atomic<bool> caller_sleeping{false};

    alignas(64) std::atomic<int> sleepers{0};

    void ensure_initialized(int desired_workers);
    void run(int total_threads, void (*function)(void *, int, int), void * context);
    ~HmxWorkerPool();
};

struct alignas(64) Fp16WeightPair8 {
    int16_t mantissa0[8] = {};
    int16_t exponent0[8] = {};
    int16_t mantissa1[8] = {};
    int16_t exponent1[8] = {};
};

struct alignas(64) Fp16WeightGroupState {
    uint32_t group_mask = 0;
    std::atomic<uint32_t> ready_generation{0};
};

struct alignas(64) Fp16ActivationPairState {
    uint32_t even_tile_masks[32] = {};
    uint32_t odd_tile_masks[32] = {};
    uint32_t even_any_mask = 0;
    uint32_t odd_any_mask = 0;
    std::atomic<uint32_t> ready_generation{0};
};

struct Fp16UnpackedHalf {
    int16_t signed_mantissa = 0;
    int16_t exponent = 0;
};

struct alignas(64) U8S8WeightTileState {
    std::atomic<uint32_t> ready_generation{0};
};

struct HmxUnit {
    static constexpr uint32_t kMaxFp16BatchTiles = 32;
    static constexpr uint32_t kMaxInt8BatchTiles = 32;

    alignas(64) Fp16AccumulatorGroup8 fp16_accumulators[32][4];
    Fp16WeightPair8 fp16_weights[kMaxFp16BatchTiles][4][16];
    Fp16WeightGroupState fp16_weight_groups[kMaxFp16BatchTiles][4];
    alignas(64) Fp16UnpackedHalf fp16_activations[32][kMaxFp16BatchTiles][32];
    Fp16ActivationPairState fp16_activation_pairs[16];
    uint32_t fp16_batch_generation = 0;

    alignas(64) int32_t int32_accumulators[2][64][32] = {};
    alignas(64) int16_t u8s8_weight_pairs[kMaxInt8BatchTiles][16][4][16];
    U8S8WeightTileState u8s8_weight_tiles[kMaxInt8BatchTiles];
    uint32_t u8s8_batch_generation = 0;

    uint32_t bias_address = 0;
    uint32_t int32_active = 0;
    bool fp16_dirty = false;
    bool fp16_accumulators_zeroed = true;
    bool int32_dirty[2] = {false, false};
    bool int32_accumulators_zeroed[2] = {true, true};

    bool has_pending_fp16_activation = false;
    bool has_pending_fp16_weight = false;
    uint32_t pending_fp16_activation_address = 0;
    uint32_t pending_fp16_weight_address = 0;
    uint32_t pending_fp16_range = 0;

    bool has_pending_u8_activation = false;
    bool has_pending_u8_single = false;
    bool has_pending_s8_weight = false;
    uint32_t pending_u8_activation_address = 0;
    uint32_t pending_s8_weight_address = 0;
    uint32_t pending_u8_range = 0;
    uint32_t pending_s8_deep_weights = 0;

    HmxWorkerPool worker_pool;

    void clear_fp16();
    void clear_int32();
    void swap_acc();
};

}
