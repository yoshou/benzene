#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

#include "dsp/kernels/native_int8.h"
#include "dsp/primitives/native_int8.h"
#include "dsp/tile/native_int8.h"
#include "dsp/vector/vector.h"

namespace benzene::models::native_cnn {

namespace tile_int8 = tile::native_int8;
using primitives::native_int8::TileOutputKind;
using primitives::native_int8::TilePrepGroup;

struct Input {
    using Element = uint8_t;
};

struct Output {
    using Element = uint8_t;
};

struct Fp32Output {
    using Element = float;
};

template <int kIndex>
struct Tap {
    using Element = uint8_t;
};

struct NoPadding {};

struct Weights {
    const uint8_t * stream;
    const uint8_t * output;
};

template <int kLayers, bool kHasPadding = false, class Tag = void>
struct RowValues {
    int height;
    int width;
    std::array<Weights, kLayers> weights;
    [[no_unique_address]] std::conditional_t<kHasPadding, const uint8_t *, NoPadding> padding_codes{};
};

template <int kLayers, class Tag = void>
struct TileValues {
    int height;
    int width;
    std::array<Weights, kLayers> weights;
    std::array<uint32_t, kLayers> fp32_masks{};
};

struct SingleChannelInput {
    static constexpr int kInChannels = 1;
    static constexpr bool kSingleChannel = true;
    static constexpr bool kHwc = false;
    static constexpr bool kHasPadding = false;
};

template <int kChannels>
struct NativeInput {
    static_assert(kChannels > 0 && kChannels % 32 == 0);
    static constexpr int kInChannels = kChannels;
    static constexpr bool kSingleChannel = false;
    static constexpr bool kHwc = false;
    static constexpr bool kHasPadding = false;
};

template <int kChannels, bool kHasPaddingValue = false>
struct HwcInput {
    static_assert(kChannels > 0 && kChannels % 32 == 0);
    static constexpr int kInChannels = kChannels;
    static constexpr bool kSingleChannel = false;
    static constexpr bool kHwc = true;
    static constexpr bool kHasPadding = kHasPaddingValue;
};

struct NativeOutput {
    static constexpr bool kHwc = false;
};

struct HwcOutput {
    static constexpr bool kHwc = true;
};

struct Pool2x2 {};

template <class TapPortType>
struct TapHwc {
    using Port = TapPortType;
};

template <int kRingRowsValue = 16, int kSumRingValue = 4, bool kHybridTailValue = false, bool kLookaheadValue = false>
struct RowConfig {
    static constexpr int kRingRows = kRingRowsValue;
    static constexpr int kSumRing = kSumRingValue;
    static constexpr bool kHybridTail = kHybridTailValue;
    static constexpr bool kLookahead = kLookaheadValue;
    static_assert(kRingRows >= 8 && (kRingRows & (kRingRows - 1)) == 0);
    static_assert(kSumRing >= 2);
};

template <class PortType>
struct ToNative {
    using Port = PortType;
};

template <class PortType>
struct ToHwc {
    using Port = PortType;
};

template <class PortType>
struct ToFp32 {
    using Port = PortType;
};

struct AllowFp32Fallback {};

namespace detail {

template <class Option>
struct TapPortOf {
    using Type = void;
};
template <class PortType>
struct TapPortOf<TapHwc<PortType>> {
    using Type = PortType;
};

template <class... Options>
struct FindTapPort {
    using Type = void;
};
template <class First, class... Rest>
struct FindTapPort<First, Rest...> {
    using Candidate = typename TapPortOf<First>::Type;
    using Type = std::conditional_t<!std::is_void_v<Candidate>, Candidate, typename FindTapPort<Rest...>::Type>;
};

template <class Option>
struct TileOutInfo {
    static constexpr TileOutputKind kKind = TileOutputKind::kNone;
    using Port = void;
};
template <class PortType>
struct TileOutInfo<ToNative<PortType>> {
    static constexpr TileOutputKind kKind = TileOutputKind::kNative;
    using Port = PortType;
};
template <class PortType>
struct TileOutInfo<ToHwc<PortType>> {
    static constexpr TileOutputKind kKind = TileOutputKind::kHwc;
    using Port = PortType;
};
template <class PortType>
struct TileOutInfo<ToFp32<PortType>> {
    static constexpr TileOutputKind kKind = TileOutputKind::kFp32;
    using Port = PortType;
};

template <class... Options>
struct FindTileOut {
    static constexpr TileOutputKind kKind = TileOutputKind::kNone;
    using Port = void;
};
template <class First, class... Rest>
struct FindTileOut<First, Rest...> {
    static constexpr bool kFound = TileOutInfo<First>::kKind != TileOutputKind::kNone;
    static constexpr TileOutputKind kKind = kFound ? TileOutInfo<First>::kKind : FindTileOut<Rest...>::kKind;
    using Port = std::conditional_t<kFound, typename TileOutInfo<First>::Port, typename FindTileOut<Rest...>::Port>;
};

}

template <int kOutChannelsValue, class... Options>
struct RowConv3x3 {
    static_assert(kOutChannelsValue > 0 && kOutChannelsValue % 32 == 0);
    static constexpr int kOutChannels = kOutChannelsValue;
    static constexpr bool kPool = (std::is_same_v<Options, Pool2x2> || ...);
    using TapPort = typename detail::FindTapPort<Options...>::Type;
    static constexpr bool kHasTap = !std::is_void_v<TapPort>;
};

template <class ArgumentsType, class InputSpec, class OutputSpec, class Config, class... Layers>
struct RowTopology {
    using Arguments = ArgumentsType;
    using InputPort = Input;
    using OutputPort = Output;

    static constexpr int kLayers = static_cast<int>(sizeof...(Layers));
    static_assert(kLayers >= 1);

    static constexpr int kRingRows = Config::kRingRows;
    static constexpr int kRingMask = kRingRows - 1;
    static constexpr int kSumRing = Config::kSumRing;
    static constexpr bool kHybridTail = Config::kHybridTail;
    static constexpr bool kLookahead = Config::kLookahead && InputSpec::kSingleChannel;
    static constexpr bool kSingleChannelInput = InputSpec::kSingleChannel;
    static constexpr bool kHwcInput = InputSpec::kHwc;
    static constexpr bool kHasPadding = InputSpec::kHasPadding;
    static constexpr bool kHwcOutput = OutputSpec::kHwc;

    template <int kLayer>
    using TapPortAt = typename std::tuple_element_t<kLayer, std::tuple<Layers...>>::TapPort;

    static constexpr std::array<int, kLayers> kOutChannels = {Layers::kOutChannels...};
    static constexpr std::array<bool, kLayers> kPool = {Layers::kPool...};
    static constexpr std::array<bool, kLayers> kHasTap = {Layers::kHasTap...};

    static constexpr std::array<int, kLayers> kInChannels = [] {
        std::array<int, kLayers> channels{};
        channels[0] = InputSpec::kInChannels;
        for (int i = 1; i < kLayers; i++) channels[i] = kOutChannels[i - 1];
        return channels;
    }();

    static constexpr std::array<int, kLayers> kInputScale = [] {
        std::array<int, kLayers> scales{};
        int scale = 1;
        for (int i = 0; i < kLayers; i++) {
            scales[i] = scale;
            if (kPool[i]) scale *= 2;
        }
        return scales;
    }();

    static constexpr std::array<int, kLayers> kOutputScale = [] {
        std::array<int, kLayers> scales{};
        for (int i = 0; i < kLayers; i++) scales[i] = kInputScale[i] * (kPool[i] ? 2 : 1);
        return scales;
    }();

    static constexpr int kFinalScale = kOutputScale[kLayers - 1];

    static constexpr int kWidthDivisor = [] {
        int divisor = kFinalScale;
        for (int i = 0; i + 1 < kLayers; i++) {
            if (kPool[i] && 8 * kInputScale[i] > divisor) divisor = 8 * kInputScale[i];
        }
        return divisor;
    }();

    static constexpr std::array<int, kLayers> kInBlocks = [] {
        std::array<int, kLayers> blocks{};
        for (int i = 0; i < kLayers; i++) blocks[i] = kInChannels[i] == 1 ? 0 : kInChannels[i] / 32;
        return blocks;
    }();

    static constexpr std::array<int, kLayers> kOutBlocks = [] {
        std::array<int, kLayers> blocks{};
        for (int i = 0; i < kLayers; i++) blocks[i] = kOutChannels[i] / 32;
        return blocks;
    }();

    static constexpr std::array<int, kLayers> kKTiles = [] {
        std::array<int, kLayers> tiles{};
        for (int i = 0; i < kLayers; i++) tiles[i] = kInChannels[i] == 1 ? 1 : 9 * kInBlocks[i];
        return tiles;
    }();

    static constexpr std::array<int, kLayers> kRowTiles = [] {
        std::array<int, kLayers> tiles{};
        for (int i = 0; i < kLayers; i++) tiles[i] = 3 * kInBlocks[i];
        return tiles;
    }();

    static constexpr std::array<bool, kLayers> kAllowHybrid = [] {
        std::array<bool, kLayers> allow{};
        for (int i = 0; i < kLayers; i++) allow[i] = kHybridTail && !(kSingleChannelInput && kInputScale[i] == 1);
        return allow;
    }();

    static constexpr int kMaxRowTiles = [] {
        int maximum = 1;
        for (int i = 0; i < kLayers; i++) {
            if (kRowTiles[i] > maximum) maximum = kRowTiles[i];
        }
        return maximum;
    }();

    static constexpr std::array<size_t, kLayers + 1> kBiasOffset = [] {
        std::array<size_t, kLayers + 1> offsets{};
        for (int i = 0; i < kLayers; i++) {
            offsets[i + 1] = offsets[i] + static_cast<size_t>(kOutBlocks[i]) * tile_int8::kBiasBlockBytes;
        }
        return offsets;
    }();

    static constexpr size_t ring_row_vectors_for(int width, int channel_blocks, bool allow_hybrid) {
        const size_t full =
            static_cast<size_t>(allow_hybrid ? tile_int8::full_segments_of(width) : tile_int8::segments_of(width));
        const bool tail = allow_hybrid && tile_int8::uses_half_tail(width);
        return full * static_cast<size_t>(3 * channel_blocks) * tile_int8::kTileVectors +
               (tail ? static_cast<size_t>(3 * channel_blocks) * 8 : 0);
    }

    static constexpr size_t ring_row_bytes_exact(int width, int channel_blocks, bool allow_hybrid) {
        return tile_int8::round_up_tile(ring_row_vectors_for(width, channel_blocks, allow_hybrid) *
                                        vector::kVectorBytes);
    }
};

template <class Arguments, class InputSpec, class OutputSpec, class Config, class... Layers>
struct RowGraph {
    using Topology = RowTopology<Arguments, InputSpec, OutputSpec, Config, Layers...>;
    using Schedule = typename kernels::native_int8::RowSchedule<Topology>::Schedule;
};

template <class TagType, int kChannelsValue, class PortType>
struct TileInput {
    static_assert(kChannelsValue > 0 && kChannelsValue % 32 == 0);
    using Tag = TagType;
    using Port = PortType;
    static constexpr int kChannels = kChannelsValue;
};

template <class TagType, class SourceTagType, int kOutChannelsValue, int kWeightIndexValue, class... Options>
struct TileConv3x3 {
    static_assert(kOutChannelsValue > 0 && kOutChannelsValue % 32 == 0);
    using Tag = TagType;
    using SourceTag = SourceTagType;
    static constexpr int kKernel = 3;
    static constexpr int kOutChannels = kOutChannelsValue;
    static constexpr int kWeightIndex = kWeightIndexValue;
    static constexpr TileOutputKind kOutputKind = detail::FindTileOut<Options...>::kKind;
    using OutputPort = typename detail::FindTileOut<Options...>::Port;
    static constexpr bool kAllowFp32Fallback = (std::is_same_v<Options, AllowFp32Fallback> || ...);
};

template <class TagType, class SourceTagType, int kOutChannelsValue, int kWeightIndexValue, class... Options>
struct TileConv1x1 {
    static_assert(kOutChannelsValue > 0 && kOutChannelsValue % 32 == 0);
    using Tag = TagType;
    using SourceTag = SourceTagType;
    static constexpr int kKernel = 1;
    static constexpr int kOutChannels = kOutChannelsValue;
    static constexpr int kWeightIndex = kWeightIndexValue;
    static constexpr TileOutputKind kOutputKind = detail::FindTileOut<Options...>::kKind;
    using OutputPort = typename detail::FindTileOut<Options...>::Port;
    static constexpr bool kAllowFp32Fallback = (std::is_same_v<Options, AllowFp32Fallback> || ...);
};

template <class ArgumentsType, int kRingDepthValue, class InputSpec, class... Ops>
struct TileTopology {
    using Arguments = ArgumentsType;
    using InputPort = typename InputSpec::Port;

    static constexpr int kOps = static_cast<int>(sizeof...(Ops));
    static constexpr int kRingDepth = kRingDepthValue;
    static_assert(kOps >= 1);
    static_assert(kRingDepth >= 2);

    template <int kOp>
    using OutputPortAt = typename std::tuple_element_t<kOp, std::tuple<Ops...>>::OutputPort;

    template <class Tag>
    static constexpr int find_tag() {
        if constexpr (std::is_same_v<Tag, typename InputSpec::Tag>) return -1;
        int index = 0;
        int found = -2;
        ((found = found == -2 && std::is_same_v<Tag, typename Ops::Tag> ? index : found, index++), ...);
        return found;
    }

    static constexpr std::array<int, kOps> kSourceOp = {find_tag<typename Ops::SourceTag>()...};
    static constexpr std::array<int, kOps> kKernel = {Ops::kKernel...};
    static constexpr std::array<int, kOps> kOutChannels = {Ops::kOutChannels...};
    static constexpr std::array<int, kOps> kWeightIndex = {Ops::kWeightIndex...};
    static constexpr std::array<TileOutputKind, kOps> kOutputKind = {Ops::kOutputKind...};
    static constexpr std::array<bool, kOps> kAllowFallback = {Ops::kAllowFp32Fallback...};

    static constexpr bool kValidTopology = [] {
        for (int i = 0; i < kOps; i++) {
            if (kSourceOp[i] < -1 || kSourceOp[i] >= i) return false;
        }
        return true;
    }();
    static_assert(kValidTopology, "tile graph ops must reference input or earlier ops");

    static constexpr std::array<int, kOps> kInChannels = [] {
        std::array<int, kOps> channels{};
        for (int i = 0; i < kOps; i++) {
            channels[i] = kSourceOp[i] < 0 ? InputSpec::kChannels : kOutChannels[kSourceOp[i]];
        }
        return channels;
    }();

    static constexpr std::array<int, kOps> kInBlocks = [] {
        std::array<int, kOps> blocks{};
        for (int i = 0; i < kOps; i++) blocks[i] = kInChannels[i] / 32;
        return blocks;
    }();

    static constexpr std::array<int, kOps> kOutBlocks = [] {
        std::array<int, kOps> blocks{};
        for (int i = 0; i < kOps; i++) blocks[i] = kOutChannels[i] / 32;
        return blocks;
    }();

    static constexpr std::array<size_t, kOps + 1> kBiasOffset = [] {
        std::array<size_t, kOps + 1> offsets{};
        for (int i = 0; i < kOps; i++) {
            offsets[i + 1] = offsets[i] + static_cast<size_t>(kOutBlocks[i]) * tile_int8::kBiasBlockBytes;
        }
        return offsets;
    }();

    static constexpr std::array<int, kOps> kKTiles = [] {
        std::array<int, kOps> tiles{};
        for (int i = 0; i < kOps; i++) tiles[i] = (kKernel[i] == 3 ? 9 : 1) * kInBlocks[i];
        return tiles;
    }();

    static constexpr std::array<bool, kOps> kHasConv3x3Consumer = [] {
        std::array<bool, kOps> has{};
        for (int i = 0; i < kOps; i++) {
            if (kSourceOp[i] >= 0 && kKernel[i] == 3) has[kSourceOp[i]] = true;
        }
        return has;
    }();

    static constexpr std::array<bool, kOps> kHasConv1x1Consumer = [] {
        std::array<bool, kOps> has{};
        for (int i = 0; i < kOps; i++) {
            if (kSourceOp[i] >= 0 && kKernel[i] == 1) has[kSourceOp[i]] = true;
        }
        return has;
    }();

    static constexpr std::array<bool, kOps> kNeedsInternalMap = [] {
        std::array<bool, kOps> needs{};
        for (int i = 0; i < kOps; i++) {
            needs[i] = kHasConv3x3Consumer[i] && kOutputKind[i] != TileOutputKind::kNative;
        }
        return needs;
    }();

    static constexpr std::array<bool, kOps> kTileDirectOutput = [] {
        std::array<bool, kOps> direct{};
        for (int i = 0; i < kOps; i++) {
            direct[i] = !kHasConv3x3Consumer[i] && kHasConv1x1Consumer[i] && kOutputKind[i] == TileOutputKind::kNone;
        }
        return direct;
    }();

    static constexpr std::array<bool, kOps> kFusedToParent = [] {
        std::array<bool, kOps> fused{};
        for (int i = 0; i < kOps; i++) {
            fused[i] = kKernel[i] == 1 && kSourceOp[i] >= 0 && kTileDirectOutput[kSourceOp[i]];
        }
        return fused;
    }();

    static constexpr std::array<bool, kOps> kNeedsFallbackPath = [] {
        std::array<bool, kOps> fb{};
        for (int i = 0; i < kOps; i++) fb[i] = kTileDirectOutput[i] && kAllowFallback[i];
        return fb;
    }();

    static constexpr std::array<int, kOps> kFallbackParentOf = [] {
        std::array<int, kOps> parent{};
        for (int i = 0; i < kOps; i++) {
            parent[i] = kFusedToParent[i] && kNeedsFallbackPath[kSourceOp[i]] ? kSourceOp[i] : -1;
        }
        return parent;
    }();

    static constexpr auto kPrepTable = [] {
        std::array<TilePrepGroup, kOps> groups{};
        int count = 0;
        for (int i = 0; i < kOps; i++) {
            if (kFusedToParent[i]) continue;
            int found = -1;
            for (int g = 0; g < count; g++) {
                if (groups[g].source_op == kSourceOp[i] && groups[g].kernel == kKernel[i]) {
                    found = g;
                    break;
                }
            }
            if (found < 0) {
                groups[count++] = TilePrepGroup{kSourceOp[i], kKernel[i], kInBlocks[i]};
            }
        }
        return std::pair{groups, count};
    }();

    static constexpr int kSteps = kPrepTable.second;
    static constexpr auto kPrepGroups = kPrepTable.first;

    static constexpr std::array<int, kOps> kStepOf = [] {
        std::array<int, kOps> step{};
        for (int i = 0; i < kOps; i++) {
            if (kFusedToParent[i]) {
                step[i] = step[kSourceOp[i]];
            } else {
                for (int g = 0; g < kSteps; g++) {
                    if (kPrepGroups[g].source_op == kSourceOp[i] && kPrepGroups[g].kernel == kKernel[i]) {
                        step[i] = g;
                        break;
                    }
                }
            }
        }
        return step;
    }();
};

template <class Arguments, int kRingDepth, class InputSpec, class... Ops>
struct TileGraph {
    using Topology = TileTopology<Arguments, kRingDepth, InputSpec, Ops...>;
    using Schedule = typename kernels::native_int8::TileSchedule<Topology>::Schedule;
};

}
