#pragma once

#include <type_traits>
#include <utility>

#include "dsp/primitives/native_int8.h"
#include "dsp/schedule/dataflow.h"

namespace benzene::kernels::native_int8 {

namespace detail {

template <class... Ts>
struct TypeList {};

template <class A, class B>
struct Cat;
template <class... As, class... Bs>
struct Cat<TypeList<As...>, TypeList<Bs...>> {
    using Type = TypeList<As..., Bs...>;
};

template <class... Lists>
struct Join;
template <>
struct Join<> {
    using Type = TypeList<>;
};
template <class First, class... Rest>
struct Join<First, Rest...> {
    using Type = typename Cat<First, typename Join<Rest...>::Type>::Type;
};

template <class ListType, template <class...> class Target>
struct Apply;
template <class... Ts, template <class...> class Target>
struct Apply<TypeList<Ts...>, Target> {
    using Type = Target<Ts...>;
};

}

template <class Topology>
class RowSchedule {
    using Primitives = primitives::native_int8::RowPrimitives<Topology>;
    using Arguments = typename Topology::Arguments;

    static constexpr int kLayers = Topology::kLayers;
    static constexpr int kRingRows = Topology::kRingRows;
    static constexpr int kSumRing = Topology::kSumRing;
    static constexpr bool kSingleChannelInput = Topology::kSingleChannelInput;
    static constexpr bool kHasPadding = Topology::kHasPadding;
    static constexpr bool kLookahead = Topology::kLookahead;
    static constexpr auto kPool = Topology::kPool;
    static constexpr auto kAllowHybrid = Topology::kAllowHybrid;

    struct InputPrepTag {};
    template <int kLayer>
    struct PackTailTag {};
    template <int kLayer>
    struct ConvTag {};
    template <int kLayer>
    struct PostTag {};

    using InputPrepDeps =
        std::conditional_t<kSingleChannelInput, schedule::Needs<schedule::RingFree<ConvTag<0>, kSumRing>>,
                           schedule::Needs<schedule::RowRingFree<ConvTag<0>, kRingRows / 2, 1, 1>>>;

    using InputPrepBoosts =
        std::conditional_t<kLookahead, schedule::Boosts<schedule::Boost<100, ConvTag<0>, 2>>, schedule::Boosts<>>;

    using InputPrepNode = schedule::DataflowNode<InputPrepTag, typename Primitives::InputPrep, schedule::OnWorkers<0>,
                                                 InputPrepDeps, schedule::UsesWeights<>, InputPrepBoosts>;

    template <int kLayer>
    static constexpr bool kPrevLayerPool = kLayer > 0 ? kPool[kLayer - 1] : false;

    template <int kLayer>
    using PackTailForwardDep = std::conditional_t<
        kLayer == 0, schedule::Stencil<InputPrepTag, 1, 1>,
        std::conditional_t<kPrevLayerPool<kLayer>, schedule::Downsample<PostTag<kLayer - 1>, 2, 1, 1>,
                           schedule::Stencil<PostTag<kLayer - 1>, 1, 1>>>;

    template <int kLayer>
    using PackTailNodeList = std::conditional_t<
        kAllowHybrid[kLayer],
        detail::TypeList<schedule::DataflowNode<
            PackTailTag<kLayer>, typename Primitives::template PackTail<kLayer>, schedule::OnWorkers<4 * kLayer + 1>,
            schedule::Needs<PackTailForwardDep<kLayer>, schedule::RingFree<ConvTag<kLayer>, kSumRing>>>>,
        detail::TypeList<>>;

    template <int kLayer>
    using ConvForwardDeps = std::conditional_t<
        kLayer == 0 && kSingleChannelInput, detail::TypeList<schedule::Exact<InputPrepTag>>,
        std::conditional_t<kAllowHybrid[kLayer],
                           detail::TypeList<PackTailForwardDep<kLayer>,
                                            schedule::When<typename Primitives::template HasHalfTailCondition<kLayer>,
                                                           schedule::Exact<PackTailTag<kLayer>>>>,
                           detail::TypeList<PackTailForwardDep<kLayer>>>>;

    template <int kLayer>
    using ConvBackDeps = std::conditional_t<
        kLayer + 1 < kLayers && !kPool[kLayer],
        std::conditional_t<kAllowHybrid[kLayer],
                           detail::TypeList<schedule::RowRingFree<ConvTag<kLayer + 1>, kRingRows / 2, 1, 1>,
                                            schedule::When<typename Primitives::template HasHalfTailCondition<kLayer>,
                                                           schedule::RingFree<PostTag<kLayer>, kSumRing>>>,
                           detail::TypeList<schedule::RowRingFree<ConvTag<kLayer + 1>, kRingRows / 2, 1, 1>>>,
        detail::TypeList<schedule::RingFree<PostTag<kLayer>, kSumRing>>>;

    template <int kLayer>
    using ConvBoosts = std::conditional_t<(kLayer == 0 && kLookahead && kLayers > 1),
                                          schedule::Boosts<schedule::Boost<100, ConvTag<1>, 3>>, schedule::Boosts<>>;

    template <int kLayer>
    using ConvDeps = typename detail::Apply<typename detail::Join<ConvForwardDeps<kLayer>, ConvBackDeps<kLayer>>::Type,
                                            schedule::Needs>::Type;

    template <int kLayer>
    using ConvNode = schedule::DataflowNode<
        ConvTag<kLayer>, typename Primitives::template Conv<kLayer>, schedule::OnDriver<kLayer>, ConvDeps<kLayer>,
        schedule::UsesWeights<typename Primitives::template LayerWeight<kLayer>>, ConvBoosts<kLayer>>;

    template <int kLayer>
    using PostDeps = std::conditional_t<
        (kLayer + 1 < kLayers && kPool[kLayer]),
        schedule::Needs<schedule::Exact<ConvTag<kLayer>>, schedule::RowRingFree<ConvTag<kLayer + 1>, kRingRows, 1, 2>>,
        schedule::Needs<schedule::Exact<ConvTag<kLayer>>>>;

    template <int kLayer>
    using PostBoosts = std::conditional_t<(kLayer == 0 && kLookahead && kLayers > 1 && !kPool[0]),
                                          schedule::Boosts<schedule::Boost<99, ConvTag<1>, 2>>, schedule::Boosts<>>;

    template <int kLayer>
    using PostNode = schedule::DataflowNode<PostTag<kLayer>, typename Primitives::template Post<kLayer>,
                                            schedule::OnWorkers<4 * kLayer + 2>, PostDeps<kLayer>,
                                            schedule::UsesWeights<>, PostBoosts<kLayer>>;

    template <int kLayer>
    using LayerNodes =
        typename detail::Join<PackTailNodeList<kLayer>, detail::TypeList<ConvNode<kLayer>, PostNode<kLayer>>>::Type;

    template <int kLayer>
    using LayerBuffers = typename detail::Join<
        std::conditional_t<(kLayer + 1 < kLayers),
                           detail::TypeList<typename Primitives::template RingOutBuffer<kLayer>>, detail::TypeList<>>,
        std::conditional_t<(kPool[kLayer] || kLayer == kLayers - 1),
                           detail::TypeList<typename Primitives::template SumBuffer<kLayer>>, detail::TypeList<>>,
        std::conditional_t<kAllowHybrid[kLayer],
                           detail::TypeList<typename Primitives::template TailActBuffer<kLayer>,
                                            typename Primitives::template TailSumBuffer<kLayer>>,
                           detail::TypeList<>>>::Type;

    template <int... kLayer>
    static auto build_nodes(std::integer_sequence<int, kLayer...>) ->
        typename detail::Apply<typename detail::Join<detail::TypeList<InputPrepNode>, LayerNodes<kLayer>...>::Type,
                               schedule::NodeList>::Type;

    template <int... kLayer>
    static auto build_buffers(std::integer_sequence<int, kLayer...>) -> typename detail::Apply<
        typename detail::Join<detail::TypeList<typename Primitives::BiasBuffer, typename Primitives::ZeroRowBuffer>,
                              std::conditional_t<kHasPadding, detail::TypeList<typename Primitives::PaddingRowBuffer>,
                                                 detail::TypeList<>>,
                              detail::TypeList<typename Primitives::InputBuffer>, LayerBuffers<kLayer>...>::Type,
        schedule::BufferList>::Type;

    template <int... kLayer>
    static auto build_weights(std::integer_sequence<int, kLayer...>)
        -> schedule::WeightList<typename Primitives::template LayerWeight<kLayer>...>;

    using Nodes = decltype(build_nodes(std::make_integer_sequence<int, kLayers>{}));
    using Buffers = decltype(build_buffers(std::make_integer_sequence<int, kLayers>{}));
    using Weights = decltype(build_weights(std::make_integer_sequence<int, kLayers>{}));

  public:
    using Schedule = schedule::Dataflow<Arguments, typename Primitives::PlanOf, Nodes, Buffers, Weights>;
};

template <class Topology>
class TileSchedule {
    using Primitives = primitives::native_int8::TilePrimitives<Topology>;
    using Arguments = typename Topology::Arguments;
    using TileOutputKind = primitives::native_int8::TileOutputKind;

    static constexpr int kOps = Topology::kOps;
    static constexpr int kRingDepth = Topology::kRingDepth;
    static constexpr int kSteps = Topology::kSteps;
    static constexpr auto kPrepGroups = Topology::kPrepGroups;
    static constexpr auto kOutputKind = Topology::kOutputKind;
    static constexpr auto kNeedsInternalMap = Topology::kNeedsInternalMap;
    static constexpr auto kTileDirectOutput = Topology::kTileDirectOutput;
    static constexpr auto kNeedsFallbackPath = Topology::kNeedsFallbackPath;
    static constexpr auto kFallbackParentOf = Topology::kFallbackParentOf;
    static constexpr auto kStepOf = Topology::kStepOf;

    template <int kStep>
    struct PrepTag {};
    template <int kStep>
    struct HmxTag {};
    template <int kOp>
    struct ConvertFallbackTag {};
    template <int kOp>
    struct FallbackHmxTag {};
    template <int kOp>
    struct WriteOutTag {};

    template <int kStep>
    static constexpr int kProducerStepOf =
        kPrepGroups[kStep].source_op >= 0 ? kStepOf[kPrepGroups[kStep].source_op] : 0;

    template <int kStep>
    using PrepDeps = std::conditional_t<
        (kPrepGroups[kStep].source_op < 0), schedule::Needs<schedule::RingFree<HmxTag<kStep>, kRingDepth>>,
        std::conditional_t<
            (kPrepGroups[kStep].kernel == 3),
            schedule::Needs<schedule::Prefix<HmxTag<kProducerStepOf<kStep>>, typename Primitives::RasterHaloMapper>,
                            schedule::RingFree<HmxTag<kStep>, kRingDepth>>,
            schedule::Needs<schedule::Exact<HmxTag<kProducerStepOf<kStep>>>,
                            schedule::RingFree<HmxTag<kStep>, kRingDepth>>>>;

    template <int kStep>
    using PrepNode = schedule::DataflowNode<PrepTag<kStep>, typename Primitives::template Prep<kStep>,
                                            schedule::OnWorkers<kStep>, PrepDeps<kStep>>;

    template <int kStep, int kOp>
    using StepOpWeight =
        std::conditional_t<(kStepOf[kOp] == kStep), detail::TypeList<typename Primitives::template OpWeight<kOp>>,
                           detail::TypeList<>>;

    template <int kStep, int... kOp>
    static auto step_weights(std::integer_sequence<int, kOp...>) ->
        typename detail::Apply<typename detail::Join<StepOpWeight<kStep, kOp>...>::Type, schedule::UsesWeights>::Type;

    template <int kStep, int kOp>
    using StepOpBackDep = std::conditional_t<
        (kStepOf[kOp] != kStep), detail::TypeList<>,
        std::conditional_t<
            (kOutputKind[kOp] == TileOutputKind::kFp32 || kOutputKind[kOp] == TileOutputKind::kHwc),
            std::conditional_t<
                (kFallbackParentOf[kOp] >= 0),
                detail::TypeList<schedule::When<typename Primitives::template FallbackInactive<kFallbackParentOf[kOp]>,
                                                schedule::RingFree<WriteOutTag<kOp>, kRingDepth>>,
                                 schedule::When<typename Primitives::template FallbackActive<kFallbackParentOf[kOp]>,
                                                schedule::RingFree<FallbackHmxTag<kOp>, kRingDepth>>>,
                detail::TypeList<schedule::RingFree<WriteOutTag<kOp>, kRingDepth>>>,
            detail::TypeList<>>>;

    template <int kStep, int... kOp>
    static auto step_deps(std::integer_sequence<int, kOp...>) -> typename detail::Apply<
        typename detail::Join<detail::TypeList<schedule::Exact<PrepTag<kStep>>>, StepOpBackDep<kStep, kOp>...>::Type,
        schedule::Needs>::Type;

    template <int kStep>
    using HmxNode =
        schedule::DataflowNode<HmxTag<kStep>, typename Primitives::template Hmx<kStep>, schedule::OnDriver<kStep>,
                               decltype(step_deps<kStep>(std::make_integer_sequence<int, kOps>{})),
                               decltype(step_weights<kStep>(std::make_integer_sequence<int, kOps>{}))>;

    template <int kOp>
    using ConvertNodeList = std::conditional_t<
        kNeedsFallbackPath[kOp],
        detail::TypeList<schedule::DataflowNode<
            ConvertFallbackTag<kOp>, typename Primitives::template ConvertFallback<kOp>,
            schedule::OnWorkers<kSteps + kOp>, schedule::Needs<schedule::Exact<HmxTag<kStepOf[kOp]>>>>>,
        detail::TypeList<>>;

    template <int kOp>
    using FallbackHmxBackDeps =
        std::conditional_t<(kOutputKind[kOp] == TileOutputKind::kFp32 || kOutputKind[kOp] == TileOutputKind::kHwc),
                           detail::TypeList<schedule::RingFree<WriteOutTag<kOp>, kRingDepth>>, detail::TypeList<>>;

    template <int kOp>
    using FallbackHmxNodeList = std::conditional_t<
        (kFallbackParentOf[kOp] >= 0),
        detail::TypeList<schedule::DataflowNode<
            FallbackHmxTag<kOp>, typename Primitives::template FallbackHmx<kOp>, schedule::OnDriver<kSteps + kOp>,
            typename detail::Apply<
                typename detail::Join<detail::TypeList<schedule::Exact<ConvertFallbackTag<kFallbackParentOf[kOp]>>>,
                                      FallbackHmxBackDeps<kOp>>::Type,
                schedule::Needs>::Type,
            schedule::UsesWeights<typename Primitives::template OpWeight<kOp>>>>,
        detail::TypeList<>>;

    template <int kOp>
    using WriteOutDeps = std::conditional_t<
        (kFallbackParentOf[kOp] >= 0),
        schedule::Needs<schedule::When<typename Primitives::template FallbackInactive<kFallbackParentOf[kOp]>,
                                       schedule::Exact<HmxTag<kStepOf[kOp]>>>,
                        schedule::When<typename Primitives::template FallbackActive<kFallbackParentOf[kOp]>,
                                       schedule::Exact<FallbackHmxTag<kOp>>>>,
        schedule::Needs<schedule::Exact<HmxTag<kStepOf[kOp]>>>>;

    template <int kOp>
    using WriteOutNodeList = std::conditional_t<
        (kOutputKind[kOp] == TileOutputKind::kFp32 || kOutputKind[kOp] == TileOutputKind::kHwc),
        detail::TypeList<schedule::DataflowNode<WriteOutTag<kOp>, typename Primitives::template WriteOut<kOp>,
                                                schedule::OnWorkers<2 * kSteps + kOps + kOp>, WriteOutDeps<kOp>>>,
        detail::TypeList<>>;

    template <int kOp>
    using OpBuffers = typename detail::Join<
        std::conditional_t<kNeedsInternalMap[kOp], detail::TypeList<typename Primitives::template MapBuffer<kOp>>,
                           detail::TypeList<>>,
        std::conditional_t<kTileDirectOutput[kOp],
                           detail::TypeList<typename Primitives::template TileDirectBuffer<kOp>>, detail::TypeList<>>,
        std::conditional_t<kNeedsFallbackPath[kOp],
                           detail::TypeList<typename Primitives::template FallbackSumBuffer<kOp>>, detail::TypeList<>>,
        std::conditional_t<(kOutputKind[kOp] == TileOutputKind::kFp32),
                           detail::TypeList<typename Primitives::template Fp32SumBuffer<kOp>>, detail::TypeList<>>,
        std::conditional_t<(kOutputKind[kOp] == TileOutputKind::kHwc),
                           detail::TypeList<typename Primitives::template HwcTileBuffer<kOp>>,
                           detail::TypeList<>>>::Type;

    template <int... kStep, int... kOp>
    static auto build_nodes(std::integer_sequence<int, kStep...>, std::integer_sequence<int, kOp...>) ->
        typename detail::Apply<
            typename detail::Join<detail::TypeList<PrepNode<kStep>..., HmxNode<kStep>...>, ConvertNodeList<kOp>...,
                                  FallbackHmxNodeList<kOp>..., WriteOutNodeList<kOp>...>::Type,
            schedule::NodeList>::Type;

    template <int... kStep, int... kOp>
    static auto build_buffers(std::integer_sequence<int, kStep...>, std::integer_sequence<int, kOp...>) ->
        typename detail::Apply<
            typename detail::Join<detail::TypeList<typename Primitives::BiasBuffer,
                                                   typename Primitives::template ActRingBuffer<kStep>...>,
                                  OpBuffers<kOp>...>::Type,
            schedule::BufferList>::Type;

    template <int... kOp>
    static auto build_weights(std::integer_sequence<int, kOp...>)
        -> schedule::WeightList<typename Primitives::template OpWeight<kOp>...>;

    using Nodes =
        decltype(build_nodes(std::make_integer_sequence<int, kSteps>{}, std::make_integer_sequence<int, kOps>{}));
    using Buffers =
        decltype(build_buffers(std::make_integer_sequence<int, kSteps>{}, std::make_integer_sequence<int, kOps>{}));
    using Weights = decltype(build_weights(std::make_integer_sequence<int, kOps>{}));

  public:
    using Schedule = schedule::Dataflow<Arguments, typename Primitives::PlanOf, Nodes, Buffers, Weights>;
};

}
