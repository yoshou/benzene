#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/native_int8.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::native_int8 {

namespace tile_int8 = tile::native_int8;
using vector::Vector;

enum class TileOutputKind : uint8_t {
    kNone,
    kNative,
    kHwc,
    kFp32,
};

struct TilePrepGroup {
    int source_op;
    int kernel;
    int in_blocks;
};

template <class Topology>
struct RowPrimitives {
    using Arguments = typename Topology::Arguments;
    using InputPort = typename Topology::InputPort;
    using OutputPort = typename Topology::OutputPort;

    static constexpr int kLayers = Topology::kLayers;
    static constexpr int kRingRows = Topology::kRingRows;
    static constexpr int kRingMask = Topology::kRingMask;
    static constexpr int kSumRing = Topology::kSumRing;
    static constexpr bool kSingleChannelInput = Topology::kSingleChannelInput;
    static constexpr bool kHwcInput = Topology::kHwcInput;
    static constexpr bool kHasPadding = Topology::kHasPadding;
    static constexpr bool kHwcOutput = Topology::kHwcOutput;
    static constexpr auto kOutChannels = Topology::kOutChannels;
    static constexpr auto kInChannels = Topology::kInChannels;
    static constexpr auto kPool = Topology::kPool;
    static constexpr auto kHasTap = Topology::kHasTap;
    static constexpr auto kInputScale = Topology::kInputScale;
    static constexpr auto kOutputScale = Topology::kOutputScale;
    static constexpr int kFinalScale = Topology::kFinalScale;
    static constexpr auto kInBlocks = Topology::kInBlocks;
    static constexpr auto kOutBlocks = Topology::kOutBlocks;
    static constexpr auto kKTiles = Topology::kKTiles;
    static constexpr auto kRowTiles = Topology::kRowTiles;
    static constexpr auto kAllowHybrid = Topology::kAllowHybrid;
    static constexpr int kMaxRowTiles = Topology::kMaxRowTiles;
    static constexpr auto kBiasOffset = Topology::kBiasOffset;

    struct Plan {
        Arguments arguments;
        const uint8_t * input;
        uint8_t * output;
        const uint8_t * padding_codes;
        std::array<const uint8_t *, kLayers> weights;
        std::array<const uint8_t *, kLayers> bias;
        std::array<int, kLayers> height;
        std::array<int, kLayers> width;
        std::array<int, kLayers> pairs;
        std::array<int, kLayers> segments;
        std::array<int, kLayers> full_segments;
        std::array<int, kLayers> tail_pixels;
        std::array<bool, kLayers> half_tail;
        std::array<size_t, kLayers> in_ring_row_bytes;
        std::array<size_t, kLayers> out_ring_row_bytes;
        std::array<size_t, kLayers> out_ring_row_vectors;
        int input_row_quads;
        int input_plane_quads;
        int output_height;
        int output_width;
        int output_row_quads;
        int output_plane_quads;
    };

    struct PlanOf {
        static runtime::Result<Plan> prepare(runtime::Session & session, const Arguments & arguments) {
            constexpr int kMinHeightDivisor = 2 * kInputScale[kLayers - 1];
            if (arguments.height < kMinHeightDivisor || arguments.width < 4 * kFinalScale ||
                arguments.height % kMinHeightDivisor != 0 || arguments.width % kFinalScale != 0) {
                return std::unexpected(runtime::Error::kBadParameter);
            }
            auto * cache = session.state<tile_int8::SaturatedBiasCache>();
            if (cache == nullptr) return std::unexpected(runtime::Error::kNoMemory);
            cache->sync_generation(session.model_generation());

            Plan plan{};
            plan.arguments = arguments;
            plan.input = arguments.template read<InputPort>();
            plan.output = arguments.template write<OutputPort>();
            plan.padding_codes = nullptr;
            if constexpr (kHasPadding) {
                plan.padding_codes = arguments.padding_codes;
            }
            for (int i = 0; i < kLayers; i++) {
                plan.weights[i] = arguments.weights[i];
                const auto * entry = cache->get_saturated(plan.weights[i], kKTiles[i], kOutBlocks[i], false);
                if (entry == nullptr) return std::unexpected(runtime::Error::kNoMemory);
                plan.bias[i] = entry->bias();
                plan.height[i] = arguments.height / kInputScale[i];
                plan.width[i] = arguments.width / kInputScale[i];
                plan.pairs[i] = plan.height[i] / 2;
                plan.segments[i] = tile_int8::segments_of(plan.width[i]);
                plan.half_tail[i] = kAllowHybrid[i] && tile_int8::uses_half_tail(plan.width[i]);
                plan.full_segments[i] = plan.half_tail[i] ? (plan.width[i] >> 6) : plan.segments[i];
                plan.tail_pixels[i] = plan.width[i] - 64 * plan.full_segments[i];
                plan.in_ring_row_bytes[i] =
                    kInBlocks[i] > 0 ? Topology::ring_row_bytes_exact(plan.width[i], kInBlocks[i], kAllowHybrid[i]) : 0;
            }
            for (int i = 0; i + 1 < kLayers; i++) {
                const size_t row_bytes =
                    Topology::ring_row_bytes_exact(plan.width[i + 1], kOutBlocks[i], kAllowHybrid[i + 1]);
                plan.out_ring_row_bytes[i] = row_bytes;
                plan.out_ring_row_vectors[i] = row_bytes / vector::kVectorBytes;
            }
            plan.input_row_quads = tile_int8::row_quads_of(arguments.width);
            plan.input_plane_quads = tile_int8::plane_quads_of(arguments.height, arguments.width);
            plan.output_height = arguments.height / kFinalScale;
            plan.output_width = arguments.width / kFinalScale;
            plan.output_row_quads = tile_int8::row_quads_of(plan.output_width);
            plan.output_plane_quads = tile_int8::plane_quads_of(plan.output_height, plan.output_width);
            return plan;
        }

        static void driver_init(const Plan &) { tile::clear_integer_accumulator(); }
    };

    struct BiasBuffer {
        static size_t bytes(const Arguments &) { return kBiasOffset[kLayers]; }
        static void init(uint8_t * region, size_t, const Plan & plan) {
            for (int i = 0; i < kLayers; i++) {
                memcpy(region + kBiasOffset[i], plan.bias[i],
                       static_cast<size_t>(kOutBlocks[i]) * tile_int8::kBiasBlockBytes);
            }
        }
    };

    struct ZeroRowBuffer {
        static size_t bytes(const Arguments &) { return static_cast<size_t>(kMaxRowTiles) * tile_int8::kTileBytes; }
        static void init(uint8_t * region, size_t, const Plan &) { tile_int8::clear_zero_tiles(region, kMaxRowTiles); }
    };

    struct PaddingRowBuffer {
        static size_t bytes(const Arguments &) { return static_cast<size_t>(kRowTiles[0]) * tile_int8::kTileBytes; }
        static void init(uint8_t * region, size_t, const Plan & plan) {
            tile_int8::fill_padding_row_tiles<kInBlocks[0]>(region, plan.padding_codes);
        }
    };

    struct InputBuffer {
        static size_t bytes(const Arguments & a) {
            if constexpr (kSingleChannelInput) {
                return static_cast<size_t>(kSumRing) * 2 * static_cast<size_t>(tile_int8::segments_of(a.width)) *
                       tile_int8::kTileBytes;
            } else {
                return static_cast<size_t>(kRingRows) *
                       Topology::ring_row_bytes_exact(a.width, kInBlocks[0], kAllowHybrid[0]);
            }
        }
    };

    template <int kLayer>
    struct RingOutBuffer {
        static size_t bytes(const Arguments & a) {
            const int next_width = a.width / kInputScale[kLayer + 1];
            return static_cast<size_t>(kRingRows) *
                   Topology::ring_row_bytes_exact(next_width, kOutBlocks[kLayer], kAllowHybrid[kLayer + 1]);
        }
    };

    template <int kLayer>
    struct SumBuffer {
        static size_t bytes(const Arguments & a) {
            const int width = a.width / kInputScale[kLayer];
            const size_t full = static_cast<size_t>(kAllowHybrid[kLayer] ? tile_int8::full_segments_of(width)
                                                                         : tile_int8::segments_of(width));
            return static_cast<size_t>(kSumRing) * 2 * full * static_cast<size_t>(kOutBlocks[kLayer]) *
                   tile_int8::kTileBytes;
        }
    };

    template <int kLayer>
    struct TailActBuffer {
        static size_t bytes(const Arguments & a) {
            const int width = a.width / kInputScale[kLayer];
            if (!kAllowHybrid[kLayer] || !tile_int8::uses_half_tail(width)) return 0;
            return static_cast<size_t>(kSumRing) * static_cast<size_t>(kKTiles[kLayer]) * tile_int8::kTileBytes;
        }
    };

    template <int kLayer>
    struct TailSumBuffer {
        static size_t bytes(const Arguments & a) {
            const int width = a.width / kInputScale[kLayer];
            if (!kAllowHybrid[kLayer] || !tile_int8::uses_half_tail(width)) return 0;
            return static_cast<size_t>(kSumRing) * static_cast<size_t>(kOutBlocks[kLayer]) * tile_int8::kTileBytes;
        }
    };

    template <int kLayer>
    struct LayerWeight {
        static size_t bytes(const Arguments &) {
            return tile_int8::packed_weights_only_bytes<kKTiles[kLayer], kOutBlocks[kLayer]>();
        }
        static uint32_t push(runtime::DmaRing & ring, uint8_t * destination, const Plan & plan) {
            return tile_int8::push_packed_weights_only<kKTiles[kLayer], kOutBlocks[kLayer]>(ring, destination,
                                                                                            plan.weights[kLayer]);
        }
    };

    template <int kLayer>
    struct HasHalfTailCondition {
        static bool active(const Plan & plan) { return plan.half_tail[kLayer]; }
    };

    template <int kLayer>
    struct UnpackTapHelper {
        static void emit_from_sums(const Plan & plan, const Vector<uint8_t> * sums, const Vector<uint8_t> * tail_sums,
                                   size_t sum_row_vectors, int unit) {
            if constexpr (kHasTap[kLayer]) {
                using TapPort = typename Topology::template TapPortAt<kLayer>;
                constexpr int kBlocks = kOutBlocks[kLayer];
                constexpr int kChannels = kOutChannels[kLayer];
                uint8_t * tap = plan.arguments.template write<TapPort>();
                const int width = plan.width[kLayer];
                const int full = plan.full_segments[kLayer];
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * unit + r;
                    uint8_t * row_out = tap + static_cast<size_t>(y) * width * kChannels;
                    const Vector<uint8_t> * row_sums = sums + static_cast<size_t>(r) * sum_row_vectors;
                    for (int s = 0; s < full; s++) {
                        const int valid = width - 64 * s < 64 ? width - 64 * s : 64;
                        tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                            row_sums + static_cast<size_t>(s * kBlocks) * tile_int8::kTileVectors,
                            tile_int8::kTileVectors, 0, valid, row_out + static_cast<size_t>(64 * s) * kChannels);
                    }
                    if constexpr (kAllowHybrid[kLayer]) {
                        if (plan.half_tail[kLayer]) {
                            tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                                tail_sums, tile_int8::kTileVectors, 8 * r, plan.tail_pixels[kLayer],
                                row_out + static_cast<size_t>(64 * full) * kChannels);
                        }
                    }
                }
            }
        }

        static void emit_from_ring(const Plan & plan, const Vector<uint8_t> * ring_base, size_t ring_row_vectors,
                                   const Vector<uint8_t> * tail_sums, int unit) {
            if constexpr (kHasTap[kLayer]) {
                using TapPort = typename Topology::template TapPortAt<kLayer>;
                constexpr int kBlocks = kOutBlocks[kLayer];
                constexpr int kChannels = kOutChannels[kLayer];
                constexpr size_t kSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
                constexpr size_t kCenterOff = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;
                uint8_t * tap = plan.arguments.template write<TapPort>();
                const int width = plan.width[kLayer];
                const int full = plan.full_segments[kLayer];
                for (int r = 0; r < 2; r++) {
                    const int y = 2 * unit + r;
                    uint8_t * row_out = tap + static_cast<size_t>(y) * width * kChannels;
                    const Vector<uint8_t> * ring_row =
                        ring_base + static_cast<size_t>(y & kRingMask) * ring_row_vectors;
                    for (int s = 0; s < full; s++) {
                        const int valid = width - 64 * s < 64 ? width - 64 * s : 64;
                        tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                            ring_row + static_cast<size_t>(s) * kSegVectors + kCenterOff, tile_int8::kTileVectors, 0,
                            valid, row_out + static_cast<size_t>(64 * s) * kChannels);
                    }
                    if constexpr (kAllowHybrid[kLayer]) {
                        if (plan.half_tail[kLayer]) {
                            tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                                tail_sums, tile_int8::kTileVectors, 8 * r, plan.tail_pixels[kLayer],
                                row_out + static_cast<size_t>(64 * full) * kChannels);
                        }
                    }
                }
            }
        }
    };

    struct InputPrep {
        static int units(const Plan & plan) { return plan.pairs[0]; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            if constexpr (kSingleChannelInput) {
                const int segments0 = plan.segments[0];
                const size_t slot_vectors = static_cast<size_t>(2 * segments0) * tile_int8::kTileVectors;
                Vector<uint8_t> * slot =
                    ctx.template vectors<InputBuffer>() + static_cast<size_t>(unit % kSumRing) * slot_vectors;
                for (int r = 0; r < 2; r++) {
                    tile_int8::pack_single_channel_row(
                        plan.input, plan.height[0], plan.width[0], 2 * unit + r,
                        slot + static_cast<size_t>(r * segments0) * tile_int8::kTileVectors);
                }
            } else if constexpr (kHwcInput) {
                constexpr int kBlocks = kInBlocks[0];
                const size_t row_bytes = plan.in_ring_row_bytes[0];
                uint8_t * ring_base = ctx.template buffer<InputBuffer>();
                for (int r = 0; r < 2; r++) {
                    const int row_index = 2 * unit + r;
                    auto * ring_row =
                        vector::vectors(ring_base + static_cast<size_t>(row_index & kRingMask) * row_bytes);
                    tile_int8::pack_hwc_row_to_ring<kBlocks>(
                        plan.input + static_cast<size_t>(row_index) * plan.width[0] * kInChannels[0],
                        plan.padding_codes, plan.width[0], plan.full_segments[0], plan.half_tail[0],
                        plan.tail_pixels[0], ring_row);
                }
            } else {
                constexpr int kBlocks = kInBlocks[0];
                const size_t row_bytes = plan.in_ring_row_bytes[0];
                uint8_t * ring_base = ctx.template buffer<InputBuffer>();
                const Vector<uint8_t> * native_input = vector::vectors(tile_int8::align_tile_pointer(plan.input));
                for (int r = 0; r < 2; r++) {
                    const int row_index = 2 * unit + r;
                    auto * ring_row =
                        vector::vectors(ring_base + static_cast<size_t>(row_index & kRingMask) * row_bytes);
                    tile_int8::shift_native_map_row<kBlocks>(
                        native_input, row_index, plan.width[0], plan.input_row_quads, plan.input_plane_quads,
                        plan.full_segments[0], plan.half_tail[0], plan.tail_pixels[0], ring_row);
                }
            }
        }
    };

    template <int kLayer>
    struct PackTail {
        static int units(const Plan & plan) { return plan.half_tail[kLayer] ? plan.pairs[kLayer] : 0; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            constexpr int kBlocks = kInBlocks[kLayer];
            const size_t row_vectors = plan.in_ring_row_bytes[kLayer] / vector::kVectorBytes;
            const size_t tail_offset = static_cast<size_t>(plan.full_segments[kLayer]) *
                                       static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
            const Vector<uint8_t> * ring_base = [&] {
                if constexpr (kLayer == 0) {
                    return ctx.template vectors<InputBuffer>();
                } else {
                    return ctx.template vectors<RingOutBuffer<kLayer - 1>>();
                }
            }();
            Vector<uint8_t> * destination =
                ctx.template vectors<TailActBuffer<kLayer>>() +
                static_cast<size_t>(unit % kSumRing) * static_cast<size_t>(kKTiles[kLayer]) * tile_int8::kTileVectors;
            const uint8_t * pad = (kLayer == 0 && kHasPadding) ? plan.padding_codes : nullptr;
            tile_int8::pack_half_tail_pair<kBlocks, kRingMask, kLayer == 0 && kHasPadding>(
                ring_base, row_vectors, tail_offset, plan.height[kLayer], unit, destination, pad);
        }
    };

    template <int kLayer>
    struct Conv {
        static int units(const Plan & plan) { return plan.pairs[kLayer]; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            constexpr int kBlocks = kOutBlocks[kLayer];
            constexpr bool kToSum = kPool[kLayer] || kLayer == kLayers - 1;
            const uint8_t * weights = ctx.template weight<LayerWeight<kLayer>>();
            const uint8_t * bias = ctx.template buffer<BiasBuffer>() + kBiasOffset[kLayer];
            const int height = plan.height[kLayer];
            const int full = plan.full_segments[kLayer];

            if constexpr (kLayer == 0 && kSingleChannelInput) {
                const int segments0 = plan.segments[0];
                const size_t act_slot_bytes = static_cast<size_t>(2 * segments0) * tile_int8::kTileBytes;
                const uint8_t * activations =
                    ctx.template buffer<InputBuffer>() + static_cast<size_t>(unit % kSumRing) * act_slot_bytes;
                if constexpr (kToSum) {
                    const size_t sum_row_bytes = static_cast<size_t>(segments0 * kBlocks) * tile_int8::kTileBytes;
                    uint8_t * sum_base =
                        ctx.template buffer<SumBuffer<0>>() + static_cast<size_t>(unit % kSumRing) * 2 * sum_row_bytes;
                    for (int r = 0; r < 2; r++) {
                        const uint8_t * row_act =
                            activations + static_cast<size_t>(r * segments0) * tile_int8::kTileBytes;
                        uint8_t * row_dst = sum_base + static_cast<size_t>(r) * sum_row_bytes;
                        for (int s = 0; s < segments0; s++) {
                            tile_int8::multiply_packed_saturated_tile<1>(
                                row_act + static_cast<size_t>(s) * tile_int8::kTileBytes, weights, bias, kBlocks,
                                row_dst + static_cast<size_t>(s * kBlocks) * tile_int8::kTileBytes,
                                tile_int8::kTileBytes);
                        }
                    }
                } else {
                    uint8_t * ring_out = ctx.template buffer<RingOutBuffer<0>>();
                    const size_t out_row_bytes = plan.out_ring_row_bytes[0];
                    constexpr size_t kOutSegBytes = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileBytes;
                    constexpr size_t kOutCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileBytes;
                    for (int r = 0; r < 2; r++) {
                        const int y = 2 * unit + r;
                        const uint8_t * row_act =
                            activations + static_cast<size_t>(r * segments0) * tile_int8::kTileBytes;
                        uint8_t * out_row = ring_out + static_cast<size_t>(y & kRingMask) * out_row_bytes;
                        for (int s = 0; s < segments0; s++) {
                            tile_int8::multiply_packed_saturated_tile<1>(
                                row_act + static_cast<size_t>(s) * tile_int8::kTileBytes, weights, bias, kBlocks,
                                out_row + static_cast<size_t>(s) * kOutSegBytes + kOutCenter, tile_int8::kTileBytes);
                        }
                    }
                }
                return;
            } else {
                constexpr int kInTileRow = kRowTiles[kLayer];
                const uint8_t * in_ring = [&] {
                    if constexpr (kLayer == 0) {
                        return ctx.template buffer<InputBuffer>();
                    } else {
                        return ctx.template buffer<RingOutBuffer<kLayer - 1>>();
                    }
                }();
                const uint8_t * zero_row = [&] {
                    if constexpr (kLayer == 0 && kHasPadding) {
                        return ctx.template buffer<PaddingRowBuffer>();
                    } else {
                        return ctx.template buffer<ZeroRowBuffer>();
                    }
                }();
                const size_t in_row_bytes = plan.in_ring_row_bytes[kLayer];
                constexpr size_t kInSegBytes = static_cast<size_t>(kInTileRow) * tile_int8::kTileBytes;

                if constexpr (kToSum) {
                    const size_t sum_row_bytes = static_cast<size_t>(full * kBlocks) * tile_int8::kTileBytes;
                    uint8_t * sum_base = ctx.template buffer<SumBuffer<kLayer>>() +
                                         static_cast<size_t>(unit % kSumRing) * 2 * sum_row_bytes;
                    for (int r = 0; r < 2; r++) {
                        const int y = 2 * unit + r;
                        const uint8_t * top_ptr =
                            y > 0 ? in_ring + static_cast<size_t>((y - 1) & kRingMask) * in_row_bytes : zero_row;
                        const size_t top_step = y > 0 ? kInSegBytes : 0;
                        const uint8_t * mid_ptr = in_ring + static_cast<size_t>(y & kRingMask) * in_row_bytes;
                        const uint8_t * bot_ptr =
                            y + 1 < height ? in_ring + static_cast<size_t>((y + 1) & kRingMask) * in_row_bytes
                                           : zero_row;
                        const size_t bot_step = y + 1 < height ? kInSegBytes : 0;
                        uint8_t * dst_ptr = sum_base + static_cast<size_t>(r) * sum_row_bytes;
                        for (int s = 0; s < full; s++) {
                            tile_int8::multiply_packed_saturated_3row<kInTileRow>(
                                top_ptr, mid_ptr, bot_ptr, weights, bias, kBlocks, dst_ptr, tile_int8::kTileBytes);
                            top_ptr += top_step;
                            mid_ptr += kInSegBytes;
                            bot_ptr += bot_step;
                            dst_ptr += static_cast<size_t>(kBlocks) * tile_int8::kTileBytes;
                        }
                    }
                } else {
                    uint8_t * out_ring = ctx.template buffer<RingOutBuffer<kLayer>>();
                    const size_t out_row_bytes = plan.out_ring_row_bytes[kLayer];
                    constexpr size_t kOutSegBytes = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileBytes;
                    constexpr size_t kOutCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileBytes;
                    for (int r = 0; r < 2; r++) {
                        const int y = 2 * unit + r;
                        const uint8_t * top_ptr =
                            y > 0 ? in_ring + static_cast<size_t>((y - 1) & kRingMask) * in_row_bytes : zero_row;
                        const size_t top_step = y > 0 ? kInSegBytes : 0;
                        const uint8_t * mid_ptr = in_ring + static_cast<size_t>(y & kRingMask) * in_row_bytes;
                        const uint8_t * bot_ptr =
                            y + 1 < height ? in_ring + static_cast<size_t>((y + 1) & kRingMask) * in_row_bytes
                                           : zero_row;
                        const size_t bot_step = y + 1 < height ? kInSegBytes : 0;
                        uint8_t * dst_ptr = out_ring + static_cast<size_t>(y & kRingMask) * out_row_bytes + kOutCenter;
                        for (int s = 0; s < full; s++) {
                            tile_int8::multiply_packed_saturated_3row<kInTileRow>(
                                top_ptr, mid_ptr, bot_ptr, weights, bias, kBlocks, dst_ptr, tile_int8::kTileBytes);
                            top_ptr += top_step;
                            mid_ptr += kInSegBytes;
                            bot_ptr += bot_step;
                            dst_ptr += kOutSegBytes;
                        }
                    }
                }

                if constexpr (kAllowHybrid[kLayer]) {
                    if (plan.half_tail[kLayer]) {
                        const uint8_t * tail_act = ctx.template buffer<TailActBuffer<kLayer>>() +
                                                   static_cast<size_t>(unit % kSumRing) *
                                                       static_cast<size_t>(kKTiles[kLayer]) * tile_int8::kTileBytes;
                        uint8_t * tail_out =
                            ctx.template buffer<TailSumBuffer<kLayer>>() +
                            static_cast<size_t>(unit % kSumRing) * static_cast<size_t>(kBlocks) * tile_int8::kTileBytes;
                        tile_int8::multiply_packed_saturated_tile<kKTiles[kLayer]>(tail_act, weights, bias, kBlocks,
                                                                                   tail_out, tile_int8::kTileBytes);
                    }
                }
            }
        }
    };

    template <int kLayer>
    [[gnu::noinline]] static void pool_into_hybrid_next_ring(const Plan & plan, const Vector<uint8_t> * sums,
                                                             const Vector<uint8_t> * tail_sums, size_t sum_row_vectors,
                                                             Vector<uint8_t> * ring_row) {
        constexpr int kBlocks = kOutBlocks[kLayer];
        constexpr size_t kNextSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
        constexpr size_t kNextCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const int width = plan.width[kLayer];
        const int full = plan.full_segments[kLayer];
        const bool half_tail = plan.half_tail[kLayer];
        const int tail_pixels = plan.tail_pixels[kLayer];
        const int next_width = plan.width[kLayer + 1];
        const int next_full = plan.full_segments[kLayer + 1];
        const int next_tail_pixels = plan.tail_pixels[kLayer + 1];

        alignas(128) Vector<uint8_t> tail_packed[kBlocks * tile_int8::kTileVectors];
        for (int s0 = 0; s0 < full; s0++) {
            const int s1 = s0 >> 1;
            const int half = (s0 & 1) * 8;
            const int valid_in = width - 64 * s0 < 64 ? width - 64 * s0 : 64;
            const int pooled_quads = valid_in / 8;
            if (s1 < next_full) {
                Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top =
                        sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + sum_row_vectors;
                    Vector<uint8_t> * destination =
                        center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                }
            } else {
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top =
                        sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + sum_row_vectors;
                    Vector<uint8_t> * destination = tail_packed + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                }
            }
        }
        if (half_tail) {
            const int pooled_quads = tail_pixels / 8;
            for (int cb = 0; cb < kBlocks; cb++) {
                const Vector<uint8_t> * top = tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                const Vector<uint8_t> * bottom = top + 8;
                Vector<uint8_t> * destination = tail_packed + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
            }
        }
        tile_int8::shift_hybrid_row_in_place<kBlocks>(ring_row, tail_packed, 0, next_width, next_full, true,
                                                      next_tail_pixels);
    }

    template <int kLayer>
    struct Post {
        static int units(const Plan & plan) { return plan.pairs[kLayer]; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            constexpr int kBlocks = kOutBlocks[kLayer];
            const int width = plan.width[kLayer];
            const int full = plan.full_segments[kLayer];
            const Vector<uint8_t> * tail_sums = [&]() -> const Vector<uint8_t> * {
                if constexpr (kAllowHybrid[kLayer]) {
                    return plan.half_tail[kLayer] ? ctx.template vectors<TailSumBuffer<kLayer>>() +
                                                        static_cast<size_t>(unit % kSumRing) *
                                                            static_cast<size_t>(kBlocks) * tile_int8::kTileVectors
                                                  : nullptr;
                } else {
                    return nullptr;
                }
            }();

            if constexpr (kLayer + 1 < kLayers && !kPool[kLayer]) {
                Vector<uint8_t> * ring_base = ctx.template vectors<RingOutBuffer<kLayer>>();
                const size_t ring_row_vectors = plan.out_ring_row_vectors[kLayer];
                UnpackTapHelper<kLayer>::emit_from_ring(plan, ring_base, ring_row_vectors, tail_sums, unit);
                for (int r = 0; r < 2; r++) {
                    Vector<uint8_t> * row =
                        ring_base + static_cast<size_t>((2 * unit + r) & kRingMask) * ring_row_vectors;
                    if constexpr (kAllowHybrid[kLayer]) {
                        tile_int8::shift_hybrid_row_in_place<kBlocks>(row, tail_sums, r, width, full,
                                                                      plan.half_tail[kLayer], plan.tail_pixels[kLayer]);
                    } else {
                        tile_int8::shift_row_in_place<kBlocks>(row, width, plan.segments[kLayer]);
                    }
                }
            } else if constexpr (kLayer + 1 < kLayers && kPool[kLayer]) {
                const Vector<uint8_t> zero = Vector<uint8_t>::zero();
                const size_t sum_row_vectors = static_cast<size_t>(full * kBlocks) * tile_int8::kTileVectors;
                const Vector<uint8_t> * sums = ctx.template vectors<SumBuffer<kLayer>>() +
                                               static_cast<size_t>(unit % kSumRing) * 2 * sum_row_vectors;
                UnpackTapHelper<kLayer>::emit_from_sums(plan, sums, tail_sums, sum_row_vectors, unit);

                const int next_width = plan.width[kLayer + 1];
                Vector<uint8_t> * next_ring = ctx.template vectors<RingOutBuffer<kLayer>>();
                const size_t next_row_vectors = plan.out_ring_row_vectors[kLayer];
                Vector<uint8_t> * ring_row = next_ring + static_cast<size_t>(unit & kRingMask) * next_row_vectors;
                constexpr size_t kNextSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
                constexpr size_t kNextCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;

                if constexpr (kAllowHybrid[kLayer + 1]) {
                    if (plan.half_tail[kLayer + 1]) {
                        pool_into_hybrid_next_ring<kLayer>(plan, sums, tail_sums, sum_row_vectors, ring_row);
                        return;
                    }
                }
                const int segments0 = plan.segments[kLayer];
                for (int s0 = 0; s0 < full; s0++) {
                    const int s1 = s0 >> 1;
                    const int half = (s0 & 1) * 8;
                    const int valid_in = width - 64 * s0 < 64 ? width - 64 * s0 : 64;
                    const int pooled_quads = valid_in / 8;
                    Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                    for (int cb = 0; cb < kBlocks; cb++) {
                        const Vector<uint8_t> * top =
                            sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                        const Vector<uint8_t> * bottom = top + sum_row_vectors;
                        Vector<uint8_t> * destination =
                            center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                        tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                        for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                        if (s0 + 1 == segments0 && (s0 & 1) == 0) {
                            Vector<uint8_t> * upper =
                                center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + 8;
                            for (int q = 0; q < 8; q++) upper[q] = zero;
                        }
                    }
                }
                if constexpr (kAllowHybrid[kLayer]) {
                    if (plan.half_tail[kLayer]) {
                        const int s1 = full >> 1;
                        const int half = (full & 1) * 8;
                        const int pooled_quads = plan.tail_pixels[kLayer] / 8;
                        Vector<uint8_t> * center_base =
                            ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                        for (int cb = 0; cb < kBlocks; cb++) {
                            const Vector<uint8_t> * top = tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                            const Vector<uint8_t> * bottom = top + 8;
                            Vector<uint8_t> * destination =
                                center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                            tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                            for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                            if ((full & 1) == 0) {
                                Vector<uint8_t> * upper =
                                    center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + 8;
                                for (int q = 0; q < 8; q++) upper[q] = zero;
                            }
                        }
                    }
                }
                tile_int8::shift_row_in_place<kBlocks>(ring_row, next_width, plan.segments[kLayer + 1]);
            } else if constexpr (kPool[kLayer]) {
                const size_t sum_row_vectors = static_cast<size_t>(full * kBlocks) * tile_int8::kTileVectors;
                const Vector<uint8_t> * sums = ctx.template vectors<SumBuffer<kLayer>>() +
                                               static_cast<size_t>(unit % kSumRing) * 2 * sum_row_vectors;
                UnpackTapHelper<kLayer>::emit_from_sums(plan, sums, tail_sums, sum_row_vectors, unit);

                if constexpr (!kHwcOutput) {
                    Vector<uint8_t> * output_map = vector::vectors(tile_int8::align_tile_pointer(plan.output));
                    for (int s = 0; s < full; s++) {
                        const int valid_in = width - 64 * s < 64 ? width - 64 * s : 64;
                        const int pooled_pixels = valid_in / 2;
                        const int pooled_quads = (pooled_pixels + 3) / 4;
                        const int tail_bytes = pooled_pixels - 4 * (pooled_quads - 1);
                        for (int cb = 0; cb < kBlocks; cb++) {
                            const Vector<uint8_t> * top =
                                sums + static_cast<size_t>(s * kBlocks + cb) * tile_int8::kTileVectors;
                            const Vector<uint8_t> * bottom = top + sum_row_vectors;
                            Vector<uint8_t> * destination = output_map +
                                                            static_cast<size_t>(cb) * plan.output_plane_quads +
                                                            static_cast<size_t>(unit) * plan.output_row_quads + 8 * s;
                            tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                            if (tail_bytes < 4) {
                                destination[pooled_quads - 1] = vector::reinterpret<uint8_t>(
                                    vector::reinterpret<uint32_t>(destination[pooled_quads - 1]) &
                                    tile_int8::tail_word_mask(tail_bytes));
                            }
                        }
                    }
                    if constexpr (kAllowHybrid[kLayer]) {
                        if (plan.half_tail[kLayer]) {
                            const int pooled_pixels = plan.tail_pixels[kLayer] / 2;
                            const int pooled_quads = (pooled_pixels + 3) / 4;
                            const int tail_bytes = pooled_pixels - 4 * (pooled_quads - 1);
                            for (int cb = 0; cb < kBlocks; cb++) {
                                const Vector<uint8_t> * top =
                                    tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                                const Vector<uint8_t> * bottom = top + 8;
                                Vector<uint8_t> * destination =
                                    output_map + static_cast<size_t>(cb) * plan.output_plane_quads +
                                    static_cast<size_t>(unit) * plan.output_row_quads + 8 * full;
                                tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                                if (tail_bytes < 4) {
                                    destination[pooled_quads - 1] = vector::reinterpret<uint8_t>(
                                        vector::reinterpret<uint32_t>(destination[pooled_quads - 1]) &
                                        tile_int8::tail_word_mask(tail_bytes));
                                }
                            }
                        }
                    }
                } else {
                    constexpr int kChannels = kOutChannels[kLayer];
                    uint8_t * row_out = plan.output + static_cast<size_t>(unit) * plan.output_width * kChannels;
                    alignas(128) Vector<uint8_t> pooled_seg[kBlocks * 8];
                    for (int s = 0; s < full; s++) {
                        const int valid_in = width - 64 * s < 64 ? width - 64 * s : 64;
                        const int pooled_pixels = valid_in / 2;
                        const int pooled_quads = (pooled_pixels + 3) / 4;
                        for (int cb = 0; cb < kBlocks; cb++) {
                            const Vector<uint8_t> * top =
                                sums + static_cast<size_t>(s * kBlocks + cb) * tile_int8::kTileVectors;
                            const Vector<uint8_t> * bottom = top + sum_row_vectors;
                            tile_int8::pool_native_segment(top, bottom, pooled_seg + cb * 8, pooled_quads);
                        }
                        tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                            pooled_seg, 8, 0, pooled_pixels, row_out + static_cast<size_t>(32 * s) * kChannels);
                    }
                    if constexpr (kAllowHybrid[kLayer]) {
                        if (plan.half_tail[kLayer]) {
                            const int pooled_pixels = plan.tail_pixels[kLayer] / 2;
                            const int pooled_quads = (pooled_pixels + 3) / 4;
                            for (int cb = 0; cb < kBlocks; cb++) {
                                const Vector<uint8_t> * top =
                                    tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                                const Vector<uint8_t> * bottom = top + 8;
                                tile_int8::pool_native_segment(top, bottom, pooled_seg + cb * 8, pooled_quads);
                            }
                            tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                                pooled_seg, 8, 0, pooled_pixels, row_out + static_cast<size_t>(32 * full) * kChannels);
                        }
                    }
                }
            } else {
                const size_t sum_row_vectors = static_cast<size_t>(full * kBlocks) * tile_int8::kTileVectors;
                const Vector<uint8_t> * sums = ctx.template vectors<SumBuffer<kLayer>>() +
                                               static_cast<size_t>(unit % kSumRing) * 2 * sum_row_vectors;
                UnpackTapHelper<kLayer>::emit_from_sums(plan, sums, tail_sums, sum_row_vectors, unit);

                if constexpr (!kHwcOutput) {
                    Vector<uint8_t> * output_map = vector::vectors(tile_int8::align_tile_pointer(plan.output));
                    for (int r = 0; r < 2; r++) {
                        const int y = 2 * unit + r;
                        const Vector<uint8_t> * row_sums = sums + static_cast<size_t>(r) * sum_row_vectors;
                        for (int s = 0; s < full; s++) {
                            const int valid = width - 64 * s < 64 ? width - 64 * s : 64;
                            const int quads = (valid + 3) / 4;
                            const int tail_bytes = valid - 4 * (quads - 1);
                            for (int cb = 0; cb < kBlocks; cb++) {
                                const Vector<uint8_t> * src =
                                    row_sums + static_cast<size_t>(s * kBlocks + cb) * tile_int8::kTileVectors;
                                Vector<uint8_t> * dst = output_map + static_cast<size_t>(cb) * plan.output_plane_quads +
                                                        static_cast<size_t>(y) * plan.output_row_quads + 16 * s;
                                for (int q = 0; q < quads; q++) dst[q] = src[q];
                                if (tail_bytes < 4) {
                                    dst[quads - 1] =
                                        vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(dst[quads - 1]) &
                                                                     tile_int8::tail_word_mask(tail_bytes));
                                }
                            }
                        }
                        if constexpr (kAllowHybrid[kLayer]) {
                            if (plan.half_tail[kLayer]) {
                                const int quads = (plan.tail_pixels[kLayer] + 3) / 4;
                                const int tail_bytes = plan.tail_pixels[kLayer] - 4 * (quads - 1);
                                for (int cb = 0; cb < kBlocks; cb++) {
                                    const Vector<uint8_t> * src =
                                        tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors + 8 * r;
                                    Vector<uint8_t> * dst = output_map +
                                                            static_cast<size_t>(cb) * plan.output_plane_quads +
                                                            static_cast<size_t>(y) * plan.output_row_quads + 16 * full;
                                    for (int q = 0; q < quads; q++) dst[q] = src[q];
                                    if (tail_bytes < 4) {
                                        dst[quads - 1] =
                                            vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(dst[quads - 1]) &
                                                                         tile_int8::tail_word_mask(tail_bytes));
                                    }
                                }
                            }
                        }
                    }
                } else {
                    constexpr int kChannels = kOutChannels[kLayer];
                    for (int r = 0; r < 2; r++) {
                        const int y = 2 * unit + r;
                        uint8_t * row_out = plan.output + static_cast<size_t>(y) * width * kChannels;
                        const Vector<uint8_t> * row_sums = sums + static_cast<size_t>(r) * sum_row_vectors;
                        for (int s = 0; s < full; s++) {
                            const int valid = width - 64 * s < 64 ? width - 64 * s : 64;
                            tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                                row_sums + static_cast<size_t>(s * kBlocks) * tile_int8::kTileVectors,
                                tile_int8::kTileVectors, 0, valid, row_out + static_cast<size_t>(64 * s) * kChannels);
                        }
                        if constexpr (kAllowHybrid[kLayer]) {
                            if (plan.half_tail[kLayer]) {
                                tile_int8::unpack_native_segment_to_hwc<kBlocks>(
                                    tail_sums, tile_int8::kTileVectors, 8 * r, plan.tail_pixels[kLayer],
                                    row_out + static_cast<size_t>(64 * full) * kChannels);
                            }
                        }
                    }
                }
            }
        }
    };
};

template <class Topology>
struct TilePrimitives {
    using Arguments = typename Topology::Arguments;
    using InputPort = typename Topology::InputPort;

    static constexpr int kOps = Topology::kOps;
    static constexpr int kRingDepth = Topology::kRingDepth;
    static constexpr int kSteps = Topology::kSteps;
    static constexpr auto kPrepGroups = Topology::kPrepGroups;
    static constexpr auto kSourceOp = Topology::kSourceOp;
    static constexpr auto kKernel = Topology::kKernel;
    static constexpr auto kOutChannels = Topology::kOutChannels;
    static constexpr auto kWeightIndex = Topology::kWeightIndex;
    static constexpr auto kOutputKind = Topology::kOutputKind;
    static constexpr auto kInBlocks = Topology::kInBlocks;
    static constexpr auto kOutBlocks = Topology::kOutBlocks;
    static constexpr auto kBiasOffset = Topology::kBiasOffset;
    static constexpr auto kKTiles = Topology::kKTiles;
    static constexpr auto kNeedsInternalMap = Topology::kNeedsInternalMap;
    static constexpr auto kTileDirectOutput = Topology::kTileDirectOutput;
    static constexpr auto kFusedToParent = Topology::kFusedToParent;
    static constexpr auto kNeedsFallbackPath = Topology::kNeedsFallbackPath;
    static constexpr auto kFallbackParentOf = Topology::kFallbackParentOf;
    static constexpr auto kStepOf = Topology::kStepOf;

    struct Plan {
        Arguments arguments;
        const Vector<uint8_t> * input_map;
        int height;
        int width;
        int row_quads;
        int plane_quads;
        int tiles;
        std::array<const uint8_t *, kOps> weights;
        std::array<const tile_int8::SaturatedLayerEntry *, kOps> saturated;
        std::array<const Vector<float> *, kOps> fp32_constants;
        std::array<bool, kOps> fallback_active;
    };

    struct PlanOf {
        static runtime::Result<Plan> prepare(runtime::Session & session, const Arguments & arguments) {
            if (arguments.height < 1 || arguments.width < 1) {
                return std::unexpected(runtime::Error::kBadParameter);
            }
            auto * cache = session.state<tile_int8::SaturatedBiasCache>();
            if (cache == nullptr) return std::unexpected(runtime::Error::kNoMemory);
            cache->sync_generation(session.model_generation());

            Plan plan{arguments,
                      vector::vectors(tile_int8::align_tile_pointer(arguments.template read<InputPort>())),
                      arguments.height,
                      arguments.width,
                      tile_int8::row_quads_of(arguments.width),
                      tile_int8::plane_quads_of(arguments.height, arguments.width),
                      tile_int8::tile_count_of(arguments.height, arguments.width),
                      {},
                      {},
                      {},
                      {}};

            for (int i = 0; i < kOps; i++) {
                plan.weights[i] = arguments.weights[kWeightIndex[i]];
                if (kOutputKind[i] == TileOutputKind::kFp32) {
                    plan.fp32_constants[i] = cache->get_fp32_constants(plan.weights[i], kKTiles[i], kOutBlocks[i]);
                    if (plan.fp32_constants[i] == nullptr) return std::unexpected(runtime::Error::kNoMemory);
                } else {
                    plan.saturated[i] =
                        cache->get_saturated(plan.weights[i], kKTiles[i], kOutBlocks[i], kNeedsFallbackPath[i]);
                    if (plan.saturated[i] == nullptr) return std::unexpected(runtime::Error::kNoMemory);
                    plan.fallback_active[i] = kNeedsFallbackPath[i] && plan.saturated[i]->fp32_count > 0;
                }
            }
            return plan;
        }

        static void driver_init(const Plan &) { tile::clear_integer_accumulator(); }
    };

    template <int kOp>
    struct OpWeight {
        static size_t bytes(const Arguments &) {
            if constexpr (kOutputKind[kOp] == TileOutputKind::kFp32 || kNeedsFallbackPath[kOp]) {
                return tile_int8::packed_weight_stream_bytes<kKTiles[kOp], kOutBlocks[kOp]>();
            } else {
                return tile_int8::packed_weights_only_bytes<kKTiles[kOp], kOutBlocks[kOp]>();
            }
        }
        static uint32_t push(runtime::DmaRing & ring, uint8_t * destination, const Plan & plan) {
            if constexpr (kOutputKind[kOp] == TileOutputKind::kFp32) {
                return tile_int8::push_packed_weights_with_output<kKTiles[kOp], kOutBlocks[kOp]>(ring, destination,
                                                                                                 plan.weights[kOp]);
            } else if constexpr (kNeedsFallbackPath[kOp]) {
                if (plan.fallback_active[kOp]) {
                    return tile_int8::push_packed_weights_with_output<kKTiles[kOp], kOutBlocks[kOp]>(ring, destination,
                                                                                                     plan.weights[kOp]);
                }
                return tile_int8::push_packed_weights_only<kKTiles[kOp], kOutBlocks[kOp]>(ring, destination,
                                                                                          plan.weights[kOp]);
            } else {
                return tile_int8::push_packed_weights_only<kKTiles[kOp], kOutBlocks[kOp]>(ring, destination,
                                                                                          plan.weights[kOp]);
            }
        }
    };

    struct BiasBuffer {
        static size_t bytes(const Arguments &) { return kBiasOffset[kOps]; }
        static void init(uint8_t * region, size_t, const Plan & plan) {
            for (int i = 0; i < kOps; i++) {
                if (kOutputKind[i] != TileOutputKind::kFp32) {
                    memcpy(region + kBiasOffset[i], plan.saturated[i]->bias(),
                           static_cast<size_t>(kOutBlocks[i]) * tile_int8::kBiasBlockBytes);
                } else {
                    memcpy(region + kBiasOffset[i], plan.fp32_constants[i],
                           static_cast<size_t>(kOutBlocks[i]) * tile_int8::kBiasBlockBytes);
                }
            }
        }
    };

    template <int kStep>
    struct ActRingBuffer {
        static size_t bytes(const Arguments &) {
            constexpr int kTilesPerUnit = (kPrepGroups[kStep].kernel == 3 ? 9 : 1) * kPrepGroups[kStep].in_blocks;
            return static_cast<size_t>(kRingDepth) * static_cast<size_t>(kTilesPerUnit) * tile_int8::kTileBytes;
        }
    };

    template <int kOp>
    struct MapBuffer {
        static size_t bytes(const Arguments & a) {
            return static_cast<size_t>(kOutBlocks[kOp]) *
                   static_cast<size_t>(tile_int8::plane_quads_of(a.height, a.width)) * vector::kVectorBytes;
        }
    };

    template <int kOp>
    struct TileDirectBuffer {
        static size_t bytes(const Arguments &) {
            constexpr int kSlots = kNeedsFallbackPath[kOp] ? kRingDepth : 1;
            return static_cast<size_t>(kSlots) * static_cast<size_t>(kOutBlocks[kOp]) * tile_int8::kTileBytes;
        }
    };

    template <int kOp>
    struct FallbackSumBuffer {
        static size_t bytes(const Arguments &) {
            return static_cast<size_t>(kRingDepth) * static_cast<size_t>(kOutBlocks[kOp]) * 4 * tile_int8::kTileBytes;
        }
    };

    template <int kOp>
    struct Fp32SumBuffer {
        static size_t bytes(const Arguments &) {
            return static_cast<size_t>(kRingDepth) * static_cast<size_t>(kOutBlocks[kOp]) * 4 * tile_int8::kTileBytes;
        }
    };

    template <int kOp>
    struct HwcTileBuffer {
        static size_t bytes(const Arguments &) {
            return static_cast<size_t>(kRingDepth) * static_cast<size_t>(kOutBlocks[kOp]) * tile_int8::kTileBytes;
        }
    };

    struct RasterHaloMapper {
        static int needed(const Plan & plan, int unit) {
            return tile_int8::needed_producer_tiles(unit, plan.height, plan.row_quads);
        }
    };

    template <int kOp>
    struct FallbackActive {
        static bool active(const Plan & plan) { return plan.fallback_active[kOp]; }
    };

    template <int kOp>
    struct FallbackInactive {
        static bool active(const Plan & plan) { return !plan.fallback_active[kOp]; }
    };

    template <int kStep>
    struct Prep {
        static int units(const Plan & plan) { return plan.tiles; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            constexpr int kSrc = kPrepGroups[kStep].source_op;
            constexpr int kKern = kPrepGroups[kStep].kernel;
            constexpr int kBlocks = kPrepGroups[kStep].in_blocks;
            constexpr size_t kUnitVectors =
                static_cast<size_t>((kKern == 3 ? 9 : 1) * kBlocks) * tile_int8::kTileVectors;
            const Vector<uint8_t> * source = [&]() -> const Vector<uint8_t> * {
                if constexpr (kSrc < 0) {
                    return plan.input_map;
                } else if constexpr (kNeedsInternalMap[kSrc]) {
                    return ctx.template vectors<MapBuffer<kSrc>>();
                } else {
                    using Port = typename Topology::template OutputPortAt<kSrc>;
                    return vector::vectors(tile_int8::align_tile_pointer(plan.arguments.template write<Port>()));
                }
            }();
            Vector<uint8_t> * destination =
                ctx.template vectors<ActRingBuffer<kStep>>() + static_cast<size_t>(unit % kRingDepth) * kUnitVectors;
            if constexpr (kKern == 3) {
                tile_int8::build_raster_tile_activations<kBlocks>(source, plan.height, plan.width, plan.row_quads,
                                                                  plan.plane_quads, unit, destination);
            } else {
                tile_int8::gather_pointwise_tile_activations<kBlocks>(source, plan.plane_quads, unit, destination);
            }
        }
    };

    template <int kOp, class Ctx>
    static void run_op_hmx(const Plan & plan, const Ctx & ctx, const uint8_t * activations, int unit) {
        constexpr int kK = kKTiles[kOp];
        constexpr int kBlocks = kOutBlocks[kOp];
        const uint8_t * weights = ctx.template weight<OpWeight<kOp>>();

        if constexpr (kOutputKind[kOp] == TileOutputKind::kFp32) {
            constexpr size_t kSumBytes = static_cast<size_t>(kBlocks) * 4 * tile_int8::kTileBytes;
            uint8_t * sums =
                ctx.template buffer<Fp32SumBuffer<kOp>>() + static_cast<size_t>(unit % kRingDepth) * kSumBytes;
            tile_int8::multiply_packed_int32_tile<kK>(activations, weights, kBlocks, sums);
        } else if constexpr (kOutputKind[kOp] == TileOutputKind::kNative) {
            using Port = typename Topology::template OutputPortAt<kOp>;
            const size_t plane_bytes = static_cast<size_t>(plan.plane_quads) * vector::kVectorBytes;
            uint8_t * map_base = tile_int8::align_tile_pointer(plan.arguments.template write<Port>());
            uint8_t * destination = map_base + static_cast<size_t>(unit) * tile_int8::kTileBytes;
            const uint8_t * bias = ctx.template buffer<BiasBuffer>() + kBiasOffset[kOp];
            tile_int8::multiply_packed_saturated_tile<kK>(activations, weights, bias, kBlocks, destination,
                                                          plane_bytes);
        } else if constexpr (kOutputKind[kOp] == TileOutputKind::kHwc) {
            constexpr size_t kTileGroupBytes = static_cast<size_t>(kBlocks) * tile_int8::kTileBytes;
            uint8_t * destination =
                ctx.template buffer<HwcTileBuffer<kOp>>() + static_cast<size_t>(unit % kRingDepth) * kTileGroupBytes;
            const uint8_t * bias = ctx.template buffer<BiasBuffer>() + kBiasOffset[kOp];
            tile_int8::multiply_packed_saturated_tile<kK>(activations, weights, bias, kBlocks, destination,
                                                          tile_int8::kTileBytes);
        } else if constexpr (kNeedsInternalMap[kOp]) {
            const size_t plane_bytes = static_cast<size_t>(plan.plane_quads) * vector::kVectorBytes;
            uint8_t * destination =
                ctx.template buffer<MapBuffer<kOp>>() + static_cast<size_t>(unit) * tile_int8::kTileBytes;
            const uint8_t * bias = ctx.template buffer<BiasBuffer>() + kBiasOffset[kOp];
            tile_int8::multiply_packed_saturated_tile<kK>(activations, weights, bias, kBlocks, destination,
                                                          plane_bytes);
        } else {
            static_assert(kTileDirectOutput[kOp]);
            constexpr size_t kTileGroupBytes = static_cast<size_t>(kBlocks) * tile_int8::kTileBytes;
            const uint8_t * bias = ctx.template buffer<BiasBuffer>() + kBiasOffset[kOp];
            if constexpr (kNeedsFallbackPath[kOp]) {
                if (plan.fallback_active[kOp]) {
                    uint8_t * destination = ctx.template buffer<TileDirectBuffer<kOp>>() +
                                            static_cast<size_t>(unit % kRingDepth) * kTileGroupBytes;
                    uint8_t * sums = ctx.template buffer<FallbackSumBuffer<kOp>>() +
                                     static_cast<size_t>(unit % kRingDepth) * static_cast<size_t>(kBlocks) * 4 *
                                         tile_int8::kTileBytes;
                    tile_int8::multiply_packed_mixed_tile<kK>(activations, weights, *plan.saturated[kOp], bias, kBlocks,
                                                              destination, tile_int8::kTileBytes, sums);
                    return;
                }
            }
            uint8_t * destination = ctx.template buffer<TileDirectBuffer<kOp>>();
            tile_int8::multiply_packed_saturated_tile<kK>(activations, weights, bias, kBlocks, destination,
                                                          tile_int8::kTileBytes);
        }
    }

    template <int kStep>
    struct Hmx {
        static int units(const Plan & plan) { return plan.tiles; }

        template <int kOp, class Ctx>
        static void maybe_run(const Plan & plan, const Ctx & ctx, const uint8_t * step_act, int unit) {
            if constexpr (kStepOf[kOp] == kStep) {
                if constexpr (!kFusedToParent[kOp]) {
                    run_op_hmx<kOp>(plan, ctx, step_act, unit);
                } else {
                    constexpr int kParent = kSourceOp[kOp];
                    if constexpr (kNeedsFallbackPath[kParent]) {
                        if (plan.fallback_active[kParent]) return;
                    }
                    const uint8_t * parent_tile = ctx.template buffer<TileDirectBuffer<kParent>>();
                    run_op_hmx<kOp>(plan, ctx, parent_tile, unit);
                }
            }
        }

        template <class Ctx, int... kOp>
        static void run_all(const Plan & plan, const Ctx & ctx, const uint8_t * step_act, int unit,
                            std::integer_sequence<int, kOp...>) {
            (maybe_run<kOp>(plan, ctx, step_act, unit), ...);
        }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            constexpr size_t kUnitBytes =
                static_cast<size_t>((kPrepGroups[kStep].kernel == 3 ? 9 : 1) * kPrepGroups[kStep].in_blocks) *
                tile_int8::kTileBytes;
            const uint8_t * step_act =
                ctx.template buffer<ActRingBuffer<kStep>>() + static_cast<size_t>(unit % kRingDepth) * kUnitBytes;
            run_all(plan, ctx, step_act, unit, std::make_integer_sequence<int, kOps>{});
        }
    };

    template <int kOp>
    struct ConvertFallback {
        static int units(const Plan & plan) { return plan.fallback_active[kOp] ? plan.tiles : 0; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            constexpr size_t kSumVectors = static_cast<size_t>(kOutBlocks[kOp]) * 4 * tile_int8::kTileVectors;
            constexpr size_t kTileVectorsTotal = static_cast<size_t>(kOutBlocks[kOp]) * tile_int8::kTileVectors;
            const Vector<uint8_t> * sums =
                ctx.template vectors<FallbackSumBuffer<kOp>>() + static_cast<size_t>(unit % kRingDepth) * kSumVectors;
            Vector<uint8_t> * destination = ctx.template vectors<TileDirectBuffer<kOp>>() +
                                            static_cast<size_t>(unit % kRingDepth) * kTileVectorsTotal;
            tile_int8::convert_int32_blocks_to_native<kKTiles[kOp], kOutBlocks[kOp]>(
                *plan.saturated[kOp], plan.weights[kOp], sums, destination);
        }
    };

    template <int kOp>
    struct FallbackHmx {
        static int units(const Plan & plan) { return plan.fallback_active[kFallbackParentOf[kOp]] ? plan.tiles : 0; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            constexpr int kParent = kFallbackParentOf[kOp];
            constexpr size_t kTileGroupBytes = static_cast<size_t>(kOutBlocks[kParent]) * tile_int8::kTileBytes;
            const uint8_t * activations = ctx.template buffer<TileDirectBuffer<kParent>>() +
                                          static_cast<size_t>(unit % kRingDepth) * kTileGroupBytes;
            run_op_hmx<kOp>(plan, ctx, activations, unit);
        }
    };

    template <int kOp>
    struct WriteOut {
        static int units(const Plan & plan) { return plan.tiles; }

        template <class Ctx>
        static void run(const Plan & plan, const Ctx & ctx, int unit) {
            using Port = typename Topology::template OutputPortAt<kOp>;
            if constexpr (kOutputKind[kOp] == TileOutputKind::kFp32) {
                constexpr size_t kSumVectors = static_cast<size_t>(kOutBlocks[kOp]) * 4 * tile_int8::kTileVectors;
                const Vector<uint8_t> * sums =
                    ctx.template vectors<Fp32SumBuffer<kOp>>() + static_cast<size_t>(unit % kRingDepth) * kSumVectors;
                const auto * constants =
                    reinterpret_cast<const Vector<float> *>(ctx.template buffer<BiasBuffer>() + kBiasOffset[kOp]);
                tile_int8::write_fp32_tile<kOutBlocks[kOp]>(sums, constants, plan.arguments.template write<Port>(),
                                                            plan.height, plan.width, plan.row_quads, unit);
            } else {
                constexpr size_t kTileVectorsTotal = static_cast<size_t>(kOutBlocks[kOp]) * tile_int8::kTileVectors;
                const Vector<uint8_t> * tiles = ctx.template vectors<HwcTileBuffer<kOp>>() +
                                                static_cast<size_t>(unit % kRingDepth) * kTileVectorsTotal;
                tile_int8::unpack_raster_tile_to_hwc<kOutBlocks[kOp]>(tiles, plan.arguments.template write<Port>(),
                                                                      plan.height, plan.width, plan.row_quads, unit);
            }
        }
    };
};

}
