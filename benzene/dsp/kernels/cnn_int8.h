#pragma once

#include "dsp/primitives/cnn_int8/convolve_rows.h"
#include "dsp/primitives/cnn_int8/pool.h"
#include "dsp/primitives/cnn_int8/read_rows.h"
#include "dsp/primitives/cnn_int8/shift.h"
#include "dsp/primitives/cnn_int8/strip_ops.h"
#include "dsp/primitives/cnn_int8/tile_ops.h"
#include "dsp/primitives/cnn_int8/write_rows.h"
#include "dsp/schedule/dataflow.h"

namespace benzene::kernels::cnn_int8 {

namespace ops = primitives::cnn_int8;
using ops::Accumulate;
using ops::AccumulateStrip;
using ops::Bias;
using ops::ConvolveGray;
using ops::ConvolveGrayHybrid;
using ops::HasTail;
using ops::HwcRows;
using ops::InputPort;
using ops::Kernel;
using ops::Map;
using ops::MapLayout;
using ops::Multiply;
using ops::Multiply3RowStrip;
using ops::MultiplyStrip;
using ops::OutputLayout;
using ops::Packed;
using ops::PackMapRowH3;
using ops::PackRowH3;
using ops::PooledRows;
using ops::ReadMap;
using ops::ReadMapLayout;
using ops::ResultLayout;
using ops::RowArguments;
using ops::RowResult;
using ops::Rows;
using ops::RowsLayout;
using ops::RowValues;
using ops::Scores;
using ops::Shape;
using ops::Shift;
using ops::Store;
using ops::StoreStripMap;
using ops::Strip;
using ops::StripArguments;
using ops::StripPacked;
using ops::StripPackedRows;
using ops::StripScores;
using ops::StripValues;
using ops::StripWindow;
using ops::Tail;
using ops::Tile;
using ops::TileArguments;
using ops::TileValues;
using ops::Weights;
using ops::WriteHwc;
using ops::WriteMap;
using ops::WriteScores;
using ops::WriteStripFp32;
using ops::WriteStripHwc;

template <class A, InputPort<A> Port, RowsLayout<A> I, class... Options>
using Read = schedule::Node<ops::ReadRows<A, Port, I>, schedule::OnWorkers<0>, Options...>;

template <class A, class I, class O, int kDepth>
struct OutputOf {
    using Product = O;
    template <class Tap, class... Extra>
    using Finish = ops::Shift<A, I, O, Tap, Extra...>;
};

template <class A, class I, ops::PoolLayout<A, I> O, int kDepth>
struct OutputOf<A, I, O, kDepth> {
    using Product = ops::Accumulated<I, O, kDepth>;
    template <class Tap, class... Extra>
    using Finish = ops::Pool<A, I, O, kDepth, Tap, Extra...>;
};

template <class A, class I, ResultLayout<A> O, int kDepth>
struct OutputOf<A, I, O, kDepth> {
    using Product = ops::Accumulated<I, O, kDepth>;
    template <class Tap, class... Extra>
    using Finish = ops::WriteRows<A, I, O, kDepth, Tap, Extra...>;
};

template <class A, int kWeight, class I, class O, bool kGray = I::kGray>
struct MultiplyOf {
    using Type = ops::ConvolveRows<A, kWeight, I, O>;
};

template <class A, int kWeight, class I, class O>
struct MultiplyOf<A, kWeight, I, O, true> {
    using Type = ops::ConvolveGray<A, kWeight, I, O>;
};

template <class A, int kWeight, RowsLayout<A> I, OutputLayout<A, I> O, int kDepth>
using MultiplyRows = typename MultiplyOf<A, kWeight, I, typename OutputOf<A, I, O, kDepth>::Product>::Type;

template <class A, int kWeight, class I, class O, int kDepth, class Tap, bool kHybrid = I::kHybrid>
struct ConvolutionOf {
    using Multiply = MultiplyRows<A, kWeight, I, O, kDepth>;
    using Finish = typename OutputOf<A, I, O, kDepth>::template Finish<Tap>;
    using Type = schedule::Chain<schedule::Node<Multiply, schedule::OnDriver<kWeight>>,
                                 schedule::Node<Finish, schedule::OnWorkers<4 * kWeight + 2>>>;
};

template <class A, int kWeight, class I, class O, int kDepth, class Tap>
struct ConvolutionOf<A, kWeight, I, O, kDepth, Tap, true> {
    using Input = ops::Tail<I, O, kDepth, true>;
    using Output = ops::Tail<I, O, kDepth, false>;
    using Multiply =
        schedule::Fuse<MultiplyRows<A, kWeight, I, O, kDepth>, ops::ConvolveTail<A, kWeight, I, O, kDepth>>;
    using Finish =
        typename OutputOf<A, I, O, kDepth>::template Finish<Tap, schedule::When<ops::HasTail<I>, schedule::In<Output>>>;
    using Type = schedule::Chain<schedule::Node<ops::GatherTail<A, I, Input>, schedule::OnWorkers<4 * kWeight + 1>>,
                                 schedule::Node<Multiply, schedule::OnDriver<kWeight>>,
                                 schedule::Node<Finish, schedule::OnWorkers<4 * kWeight + 2>>>;
};

template <class A, int kWeight, RowsLayout<A> I, OutputLayout<A, I> O, int kDepth = 4>
using MultiplyNode = typename ConvolutionOf<A, kWeight, I, O, kDepth, void>::Multiply;

template <class A, int kWeight, RowsLayout<A> I, OutputLayout<A, I> O, int kDepth = 4, ops::TapPort<A> Tap = void>
    requires ops::Weighted<A, kWeight> && (kDepth > 0)
using Convolution = typename ConvolutionOf<A, kWeight, I, O, kDepth, Tap>::Type;

template <RowArguments A, int kScale, int kWidthMultiple, class... Nodes>
using RowGraph = schedule::Dataflow<A, schedule::Chain<Nodes...>, ops::RowWindow<kScale, kWidthMultiple>>;

template <TileArguments A, class... Nodes>
using TileGraph = schedule::Dataflow<A, schedule::Chain<Nodes...>, ops::TileWindow>;

template <StripArguments A, int kScale = 1, int kWorkers = 3, class... Nodes>
using StripGraph = schedule::Dataflow<A, schedule::Chain<Nodes...>, ops::StripWindow<kScale, kWorkers>>;

template <class A, ReadMapLayout<A> I>
using Load = schedule::Node<ops::Load<A, I>, schedule::OnWorkers<-1>>;

template <class A, int kPriority, MapLayout<A> I, class F, int kKernel = 3>
using Tiles = schedule::Chain<schedule::Node<ops::Gather<A, I, kKernel>, schedule::OnWorkers<kPriority>>,
                              schedule::Node<F, schedule::OnDriver<kPriority>>>;

}
