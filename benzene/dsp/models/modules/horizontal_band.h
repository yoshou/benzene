#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::models::horizontal_band {

constexpr size_t kDefaultSlack = 1024;

struct Window {
    int band;
    int height;
    int width;
    int first_row;
    int end_row;
    int first_output;
    int end_output;
    int input_row;
    int output_row;
    size_t input_offset;
    size_t output_offset;
    size_t unpooled_offset;
    int first_input_row;
    int end_input_row;
};

struct DefaultExtent {
    template <class A>
    static constexpr int height(const A & a) {
        return a.height;
    }
    template <class A>
    static constexpr int width(const A & a) {
        return a.width;
    }
};

template <class E, class A>
concept ExtentFor = requires(const A & a) {
    { E::height(a) } -> std::convertible_to<int>;
    { E::width(a) } -> std::convertible_to<int>;
};

template <class ScheduleOf, class FactoryOf, int kOutputChannelsValue, int kHaloValue = 1, int kPoolValue = 1,
          int kStrideValue = 1, class TapTensor = void, class ElementType = uint8_t, int kTopHaloValue = kHaloValue,
          int kBottomHaloValue = kHaloValue>
struct Stage {
    using Schedule = ScheduleOf;
    using Factory = FactoryOf;
    using Tap = TapTensor;
    using Element = ElementType;
    static constexpr int kOutputChannels = kOutputChannelsValue;
    static constexpr int kStride = kStrideValue;
    static constexpr int kPool = kPoolValue;
    static constexpr int kTopHalo = kTopHaloValue;
    static constexpr int kBottomHalo = kBottomHaloValue;
    static_assert(kOutputChannels > 0);
    static_assert(kStride >= 1 && kPool >= 1);
    static_assert(kTopHalo >= 0 && kBottomHalo >= 0);
    static_assert(kTopHalo + kBottomHalo >= kStride - 1, "stage stride leaves unread input rows between bands");
};

template <class ScheduleOf, class FactoryOf, class TapTensor, int kOutputChannelsValue, int kHaloValue = 1,
          int kPoolValue = 2, int kStrideValue = 1, class ElementType = uint8_t, int kTopHaloValue = kHaloValue,
          int kBottomHaloValue = kHaloValue>
using DualStage = Stage<ScheduleOf, FactoryOf, kOutputChannelsValue, kHaloValue, kPoolValue, kStrideValue, TapTensor,
                        ElementType, kTopHaloValue, kBottomHaloValue>;

template <class S>
concept StageSpec = requires {
    typename S::Schedule;
    typename S::Factory;
    typename S::Tap;
    typename S::Element;
    { S::kOutputChannels } -> std::convertible_to<int>;
    { S::kStride } -> std::convertible_to<int>;
    { S::kPool } -> std::convertible_to<int>;
    { S::kTopHalo } -> std::convertible_to<int>;
    { S::kBottomHalo } -> std::convertible_to<int>;
};

namespace detail {

template <class... Ts>
struct List {};

template <class A, class B>
struct Concat;
template <class... As, class... Bs>
struct Concat<List<As...>, List<Bs...>> {
    using Type = List<As..., Bs...>;
};

template <class... Lists>
struct Join;
template <>
struct Join<> {
    using Type = List<>;
};
template <class First, class... Rest>
struct Join<First, Rest...> {
    using Type = typename Concat<First, typename Join<Rest...>::Type>::Type;
};

template <class GraphArgs, class Ts>
struct InitStepOf;
template <class GraphArgs, class... Ts>
struct InitStepOf<GraphArgs, List<Ts...>> {
    struct Step {
        static runtime::Status run(const schedule::Placed<GraphArgs, schedule::Writes<Ts>...> &) { return {}; }
    };
};

template <class Values, class Ts>
struct CarryUsesOf;
template <class Values, class... Ts>
struct CarryUsesOf<Values, List<Ts...>> {
    using Type = schedule::Placed<Values, schedule::Updates<Ts>...>;
};

template <class RepeatCount, class Es>
struct RepeatOf;
template <class RepeatCount, class... Es>
struct RepeatOf<RepeatCount, List<Es...>> {
    using Type = schedule::Repeat<RepeatCount, Es...>;
};

inline void copy_vectors(uint8_t * destination, const uint8_t * source, size_t bytes, int part) {
    const size_t vectors = bytes / vector::kVectorBytes;
    const size_t first = vectors * static_cast<size_t>(part) / runtime::kHvxThreads;
    const size_t end = vectors * static_cast<size_t>(part + 1) / runtime::kHvxThreads;
    auto * out = vector::vectors(destination);
    const auto * in = vector::vectors(source);
    for (size_t v = first; v < end; v++) out[v] = in[v];
}

}

template <class GraphArgs, class Input, class Output, int kInputChannels, int kOutputBandRows,
          ExtentFor<GraphArgs> Extent, size_t kSlack, class Tag, StageSpec... Stages>
struct ChainWith {
    static constexpr int kStages = static_cast<int>(sizeof...(Stages));
    static constexpr int kBuffers = kStages > 1 ? kStages - 1 : 0;
    static_assert(kStages >= 1);
    static_assert(kInputChannels > 0);
    static_assert(kOutputBandRows > 0);

    template <int kStage>
    using StageAt = std::tuple_element_t<kStage, std::tuple<Stages...>>;

    static constexpr std::array<int, kStages> kOutputChannels = {Stages::kOutputChannels...};
    static constexpr std::array<int, kStages> kStride = {Stages::kStride...};
    static constexpr std::array<int, kStages> kPool = {Stages::kPool...};
    static constexpr std::array<int, kStages> kTopHalo = {Stages::kTopHalo...};
    static constexpr std::array<int, kStages> kBottomHalo = {Stages::kBottomHalo...};
    static constexpr std::array<size_t, kStages> kElementBytes = {sizeof(typename Stages::Element)...};

    static constexpr std::array<int, kStages> kInputScale = [] {
        std::array<int, kStages> scales{};
        int scale = 1;
        for (int i = 0; i < kStages; i++) {
            scales[i] = scale;
            scale *= kStride[i] * kPool[i];
        }
        return scales;
    }();
    static constexpr std::array<int, kStages> kConvolutionScale = [] {
        std::array<int, kStages> scales{};
        for (int i = 0; i < kStages; i++) scales[i] = kInputScale[i] * kStride[i];
        return scales;
    }();
    static constexpr std::array<int, kStages> kOutputScale = [] {
        std::array<int, kStages> scales{};
        for (int i = 0; i < kStages; i++) scales[i] = kConvolutionScale[i] * kPool[i];
        return scales;
    }();
    static constexpr int kFinalScale = kOutputScale[kStages - 1];

    static constexpr std::array<int, (kBuffers > 0 ? kBuffers : 1)> kCarryRows = [] {
        std::array<int, (kBuffers > 0 ? kBuffers : 1)> rows{};
        for (int i = 0; i < kBuffers; i++) {
            rows[i] = kTopHalo[i + 1] + kBottomHalo[i + 1] - (kStride[i + 1] - 1);
        }
        return rows;
    }();

    static constexpr bool kNeedsCarry = [] {
        for (int i = 0; i < kBuffers; i++) {
            if (kCarryRows[i] > 0) return true;
        }
        return false;
    }();

    static constexpr std::array<int, (kBuffers > 0 ? kBuffers : 1)> kBufferRows = [] {
        std::array<int, (kBuffers > 0 ? kBuffers : 1)> rows{};
        int first_band_span = kPool[kStages - 1] * kOutputBandRows;
        int later_band_span = first_band_span;
        for (int i = kStages - 1; i > 0; i--) {
            const int shift = kBottomHalo[i] - (kStride[i] - 1);
            const int widest = first_band_span > later_band_span ? first_band_span : later_band_span;
            rows[i - 1] = kStride[i] * widest + kCarryRows[i - 1];
            const int next_first = kStride[i] * first_band_span + shift;
            first_band_span = kPool[i - 1] * (next_first > 0 ? next_first : 0);
            later_band_span = kPool[i - 1] * kStride[i] * later_band_span;
        }
        return rows;
    }();

    struct StageRange {
        int first_output;
        int end_output;
        int first_row;
        int end_row;
    };

    struct Plan {
        std::array<StageRange, kStages> stages{};
    };

    static constexpr int band_count(int height) {
        const int final_height = height / kFinalScale;
        return (final_height + kOutputBandRows - 1) / kOutputBandRows;
    }

    static constexpr Plan plan(int height, int band) {
        Plan result{};
        const int final_height = height / kFinalScale;
        const int first_output = band * kOutputBandRows;
        const int end_output =
            first_output + kOutputBandRows < final_height ? first_output + kOutputBandRows : final_height;
        result.stages[kStages - 1] = {first_output, end_output, kPool[kStages - 1] * first_output,
                                      kPool[kStages - 1] * end_output};
        for (int i = kStages - 1; i > 0; i--) {
            const int input_height = height / kInputScale[i];
            const int first = result.stages[i].first_row;
            const int end = result.stages[i].end_row;
            const int shift = kBottomHalo[i] - (kStride[i] - 1);
            int next_first = band == 0 ? 0 : kStride[i] * first + shift;
            int next_end = end > first ? kStride[i] * end + shift : next_first;
            if (next_first < 0) next_first = 0;
            if (next_first > input_height) next_first = input_height;
            if (next_end < next_first) next_end = next_first;
            if (next_end > input_height) next_end = input_height;
            result.stages[i - 1] = {next_first, next_end, kPool[i - 1] * next_first, kPool[i - 1] * next_end};
        }
        return result;
    }

    template <int kStage>
    static constexpr size_t input_row_bytes(int width) {
        if constexpr (kStage == 0) {
            return static_cast<size_t>(width) * kInputChannels * sizeof(typename Input::Element);
        } else {
            return static_cast<size_t>(width / kInputScale[kStage]) * kOutputChannels[kStage - 1] *
                   kElementBytes[kStage - 1];
        }
    }

    template <int kStage>
    static constexpr size_t output_row_bytes(int width) {
        return static_cast<size_t>(width / kOutputScale[kStage]) * kOutputChannels[kStage] * kElementBytes[kStage];
    }

    template <int kStage>
    static constexpr size_t unpooled_row_bytes(int width) {
        return static_cast<size_t>(width / kConvolutionScale[kStage]) * kOutputChannels[kStage] * kElementBytes[kStage];
    }

    template <int kStage>
    static constexpr Window window(int height, int width, int band, const Plan & planned) {
        const StageRange & stage = planned.stages[kStage];
        const size_t input_bytes = input_row_bytes<kStage>(width);
        const size_t output_bytes = output_row_bytes<kStage>(width);
        const size_t unpooled_bytes = unpooled_row_bytes<kStage>(width);
        const int anchor = kStride[kStage] * stage.first_row;
        int input_row = 0;
        int first_input_row = 0;
        int end_input_row = 0;
        if constexpr (kStage == 0) {
            input_row = anchor;
            first_input_row = -anchor;
            end_input_row = height - anchor;
        } else {
            input_row = kTopHalo[kStage];
            first_input_row = anchor >= kTopHalo[kStage] ? -kTopHalo[kStage] : -anchor;
            end_input_row = planned.stages[kStage - 1].end_output - anchor;
        }
        int output_row = 0;
        if constexpr (kStage + 1 < kStages) {
            const int next_anchor = kStride[kStage + 1] * planned.stages[kStage + 1].first_row - kTopHalo[kStage + 1];
            output_row = stage.first_output - next_anchor;
        } else {
            output_row = stage.first_output;
        }
        return {band,
                stage.end_row - stage.first_row,
                width / kInputScale[kStage],
                stage.first_row,
                stage.end_row,
                stage.first_output,
                stage.end_output,
                input_row,
                output_row,
                static_cast<size_t>(input_row) * input_bytes,
                static_cast<size_t>(output_row) * output_bytes,
                static_cast<size_t>(stage.first_row) * unpooled_bytes,
                first_input_row,
                end_input_row};
    }

    template <int kBuffer>
    struct Buffer : schedule::Tensor<typename StageAt<kBuffer>::Element> {
        static constexpr size_t bytes(const GraphArgs & a) {
            return static_cast<size_t>(kBufferRows[kBuffer]) * output_row_bytes<kBuffer>(Extent::width(a)) + kSlack;
        }
    };

  private:
    struct Bands {
        static constexpr int count(const GraphArgs & a) { return band_count(Extent::height(a)); }
    };

    struct CarryValues {
        int height;
        int width;
        int band;
    };

    template <int kBuffer>
    using CarryBufferItem =
        std::conditional_t<(kCarryRows[kBuffer] > 0), detail::List<Buffer<kBuffer>>, detail::List<>>;

    template <int... kBuffer>
    static auto carry_buffers_of(std::integer_sequence<int, kBuffer...>) ->
        typename detail::Join<CarryBufferItem<kBuffer>...>::Type;

    using CarryBufferList = decltype(carry_buffers_of(std::make_integer_sequence<int, kBuffers>{}));
    using CarryUses = typename detail::CarryUsesOf<CarryValues, CarryBufferList>::Type;

    struct CarryOf {
        static CarryValues of(const GraphArgs & a, int band) { return {Extent::height(a), Extent::width(a), band}; }
    };

    struct Carry {
        static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
        static int units(const CarryUses & a) { return a.band == 0 ? 0 : runtime::kHvxThreads; }

        template <int kBuffer>
        static void carry_buffer(const CarryUses & a, const Plan & previous, const Plan & current, int part) {
            if constexpr (kCarryRows[kBuffer] > 0) {
                const StageRange & current_next = current.stages[kBuffer + 1];
                if (current_next.end_row <= current_next.first_row) return;
                const StageRange & previous_next = previous.stages[kBuffer + 1];
                const int row_shift = kStride[kBuffer + 1] * (current_next.first_row - previous_next.first_row);
                const size_t row_bytes = output_row_bytes<kBuffer>(a.width);
                const size_t source_offset = static_cast<size_t>(row_shift) * row_bytes;
                const size_t bytes = static_cast<size_t>(kCarryRows[kBuffer]) * row_bytes;
                auto * destination = reinterpret_cast<uint8_t *>(a.template write<Buffer<kBuffer>>());
                if (row_shift >= kCarryRows[kBuffer] && ((source_offset | bytes) & (vector::kVectorBytes - 1)) == 0) {
                    detail::copy_vectors(destination, destination + source_offset, bytes, part);
                } else if (part == 0) {
                    memmove(destination, destination + source_offset, bytes);
                }
            }
        }

        template <int... kBuffer>
        static void carry_all(const CarryUses & a, const Plan & previous, const Plan & current, int part,
                              std::integer_sequence<int, kBuffer...>) {
            (carry_buffer<kBuffer>(a, previous, current, part), ...);
        }

        static void run(const CarryUses & a, schedule::Unit unit) {
            const Plan previous = plan(a.height, a.band - 1);
            const Plan current = plan(a.height, a.band);
            carry_all(a, previous, current, unit.index, std::make_integer_sequence<int, kBuffers>{});
        }
    };

    using CarrySchedule = schedule::WorkerPipeline<CarryUses, Carry>;

    template <int kStage>
    struct StageOf {
        static auto of(const GraphArgs & a, int band) {
            const int height = Extent::height(a);
            const int width = Extent::width(a);
            return StageAt<kStage>::Factory::of(a, window<kStage>(height, width, band, plan(height, band)));
        }
    };

    template <int kStage>
    using StageInput = std::conditional_t<kStage == 0, Input, Buffer<kStage - 1>>;

    template <int kStage>
    using StageOutput = std::conditional_t<kStage == kStages - 1, Output, Buffer<kStage>>;

    template <int kStage, class Tap = typename StageAt<kStage>::Tap>
    struct StageBound {
        using Type = schedule::Bound<typename StageAt<kStage>::Schedule, StageOf<kStage>, StageInput<kStage>, Tap,
                                     StageOutput<kStage>>;
    };
    template <int kStage>
    struct StageBound<kStage, void> {
        using Type = schedule::Bound<typename StageAt<kStage>::Schedule, StageOf<kStage>, StageInput<kStage>,
                                     StageOutput<kStage>>;
    };

    template <class Tap>
    using TapItem = std::conditional_t<std::is_void_v<Tap>, detail::List<>, detail::List<Tap>>;

    template <int... kBuffer, int... kStage>
    static auto init_tensors_of(std::integer_sequence<int, kBuffer...>, std::integer_sequence<int, kStage...>) ->
        typename detail::Join<detail::List<Buffer<kBuffer>..., Output>,
                              TapItem<typename StageAt<kStage>::Tap>...>::Type;

    using InitTensors = decltype(init_tensors_of(std::make_integer_sequence<int, kBuffers>{},
                                                 std::make_integer_sequence<int, kStages>{}));
    using Init = typename detail::InitStepOf<GraphArgs, InitTensors>::Step;

    using CarryEntryList =
        std::conditional_t<kNeedsCarry, detail::List<schedule::With<CarryOf, CarrySchedule>>, detail::List<>>;

    template <int... kStage>
    static auto repeat_entries_of(std::integer_sequence<int, kStage...>) ->
        typename detail::Concat<CarryEntryList, detail::List<typename StageBound<kStage>::Type...>>::Type;

    using RepeatEntries = decltype(repeat_entries_of(std::make_integer_sequence<int, kStages>{}));

  public:
    using Entries = schedule::Sequence<schedule::Serial<Init>, typename detail::RepeatOf<Bands, RepeatEntries>::Type>;
};

template <class GraphArgs, class Input, class Output, int kInputChannels, int kOutputBandRows, StageSpec... Stages>
using Chain = ChainWith<GraphArgs, Input, Output, kInputChannels, kOutputBandRows, DefaultExtent, kDefaultSlack, void,
                        Stages...>;

}

