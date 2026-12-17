#include "dsp/models/superpoint/superpoint.h"

#include <cmath>
#include <concepts>
#include <cstring>

#include "dsp/kernels/cnn_int8.h"
#include "dsp/models/modules/cell_heatmap.h"
#include "dsp/models/modules/feature_slots.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/operators/int8_maps/convolution.h"
#include "dsp/primitives/convolution_int8/layout.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::superpoint {
namespace {

namespace tensor = protocol::superpoint::tensor;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
namespace convolution_int8 = primitives::convolution_int8;
namespace cnn = kernels::cnn_int8;
namespace cnn_int8 = tile::cnn_int8;

constexpr int kCompactWidth = 64;
constexpr int kBorder = 4;
constexpr int kBands = runtime::kHvxThreads;
constexpr int kLocateItemKeypoints = 32;
constexpr int kRingRows = 10;

struct GraphValues {
    LayerWeights model;
    int height;
    int width;
    int max_keypoints;
    float threshold;
    const uint8_t * image;
    Features * features;
    float * keypoints;
    float * scores;
    _Float16 * descriptors;
    uint32_t * count;
};

struct GraphLayout {
    static constexpr GraphValues planned() {
        return GraphValues{{}, 480, 640, 1024, 0.0f, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }
};

constexpr size_t pixel_count(const GraphValues & a) {
    return static_cast<size_t>(a.height) * a.width;
}

constexpr size_t cell_count(const GraphValues & a) {
    return pixel_count(a) / 64;
}

constexpr int ring_stride(int stride) {
    return stride + 32;
}

constexpr size_t band_capacity(const GraphValues & a) {
    return pixel_count(a) / kBands;
}

struct NativeImage {
    using Element = uint8_t;
    static const uint8_t * address(const GraphValues & a) { return a.image; }
};

struct NativeMap2b : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphValues & a) {
        return cnn_int8::native_map_bytes(a.height / 4, a.width / 4, 64);
    }
};

struct NativeMap3b : schedule::Tensor<uint8_t> {
    static constexpr bool kAnchor = true;
    static constexpr size_t bytes(const GraphValues & a) {
        return cnn_int8::native_map_bytes(a.height / 8, a.width / 8, 128);
    }
};

struct NativeDescriptorMap : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphValues & a) {
        return cnn_int8::native_map_bytes(a.height / 8, a.width / 8, 256);
    }
};

struct NativeLogits : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphValues & a) { return (cell_count(a) * 96 + 128) * sizeof(float); }
};

struct PixelMap : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphValues & a) {
        return static_cast<size_t>(a.height) * cell_heatmap::stride(a.width) * sizeof(float);
    }
};

struct Heatmap : PixelMap {};
struct Maxima : PixelMap {};
struct Suppressed : PixelMap {};
struct Pooled : PixelMap {};

struct CandidateScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return kBands * band_capacity(a) * sizeof(float); }
};

struct CandidateIndices : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return kBands * band_capacity(a) * sizeof(int); }
};

struct CandidateCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct CandidateRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) {
        return static_cast<size_t>(kBands) * cell_heatmap::stride(a.width) * sizeof(float);
    }
};

struct GatheredScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return pixel_count(a) * sizeof(float); }
};

struct Counts {
    int keypoints;
    int cells;
};

struct SelectedCounts : schedule::Tensor<Counts, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct Keypoints {
    using Element = float;
    static float * address(const GraphValues & a) { return a.features->keypoints.get(); }
};

struct Descriptors {
    using Element = _Float16;
    static _Float16 * address(const GraphValues & a) { return a.features->descriptors.get(); }
};

struct Corners {
    int cells[4];
    float weights[4];
};

struct KeypointCorners : schedule::Tensor<Corners, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) {
        return static_cast<size_t>(a.max_keypoints) * sizeof(Corners);
    }
};

struct CellRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return cell_count(a) * sizeof(int); }
};

struct RowCells : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphValues & a) { return cell_count(a) * sizeof(int); }
};

struct CompactRows : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphValues & a) { return (cell_count(a) + kCompactWidth) * 256; }
};

struct CellDescriptors : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphValues & a) {
        const size_t corner_cells = 4 * static_cast<size_t>(a.max_keypoints);
        const size_t cells = cell_count(a) < corner_cells ? cell_count(a) : corner_cells;
        return (cells + kCompactWidth - 1) / kCompactWidth * kCompactWidth * 256 * sizeof(float);
    }
};

using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

template <class... Edges>
using With = schedule::Placed<GraphValues, Edges...>;

struct ConvolutionTag {};
using ConvolutionValues = int8_maps::Values<ConvolutionTag>;
using RowsUses = int8_maps::RowsUses<ConvolutionValues>;

struct CompactConvolution {
    static ConvolutionValues of(const With<Reads<SelectedCounts>> & graph) {
        return {(graph.read<SelectedCounts>()->cells + kCompactWidth - 1) / kCompactWidth, kCompactWidth,
                graph.model.part<uint8_t>(tensor::kDescriptorB)};
    }
};

cnn::Weights cnn_weights(const LayerWeights & model, int stream, int output) {
    return {model.part<uint8_t>(stream), model.part<uint8_t>(output)};
}

template <int kScale, int kWidthMultiple, int kWorkers, int kHeightFactor = 2>
struct SuperpointRowWindow : primitives::cnn_int8::RowWindow<kScale, kWidthMultiple, 1, kHeightFactor> {
    static constexpr int kDriverWorkers = kWorkers;
};

struct Stage3RowWindow : primitives::cnn_int8::RowWindow<1, 2, 1, 2> {
    static constexpr int kDriverWorkers = 3;
    static int driver_workers(const auto & a) { return a.width <= 160 ? 2 : 3; }
};

template <int kWorkers>
struct SuperpointTileWindow : primitives::cnn_int8::TileWindow {
    static constexpr int kDriverWorkers = kWorkers;
};

struct WideStem4Fits : schedule::InputCondition {
    static constexpr bool usable(const GraphValues & a) { return a.width <= 640 && a.height % 8 == 0; }
};

struct WideStemFits : schedule::InputCondition {
    static constexpr bool usable(const GraphValues & a) { return a.width <= 1024; }
};

using StemValues = cnn::RowValues<4>;
using StemUses = schedule::Placed<StemValues, Reads<NativeImage>, Writes<NativeMap2b>>;
using Wide4Gray = cnn::Rows<1, 16, 1, true, false, 4>;
using Wide4Conv1a = cnn::Rows<64, 24, 1, true, false, 4>;
using Wide4Pool1 = cnn::PooledRows<64, 16, 2, true, 4, true>;
using Wide4Conv2a = cnn::Rows<64, 16, 2, true, false, 4, true>;
using Pool2 = cnn::RowResult<NativeMap2b, 64, true>;
using Wide4FirstTail = primitives::cnn_int8::Tail<Wide4Gray, Wide4Conv1a, 6, false>;
using Wide4FirstConv = cnn::ConvolveGrayHybrid<StemUses, 0, Wide4Gray, Wide4Conv1a, 6>;
using Wide4SecondConv = cnn::MultiplyNode<StemUses, 1, Wide4Conv1a, Wide4Pool1, 4>;
using WideStem4Schedule = schedule::Dataflow<
    StemUses,
    schedule::Chain<cnn::Read<StemUses, NativeImage, Wide4Gray, schedule::Boost<100, Wide4FirstConv, 3>>,
                    schedule::Node<Wide4FirstConv, schedule::OnDriver<0>, schedule::Boost<100, Wide4SecondConv, 4>>,
                    schedule::Node<cnn::Shift<StemUses, Wide4Gray, Wide4Conv1a, void,
                                              schedule::When<cnn::HasTail<Wide4Gray>, schedule::In<Wide4FirstTail>>>,
                                   schedule::OnWorkers<2>, schedule::Boost<99, Wide4SecondConv, 4>>,
                    cnn::Convolution<StemUses, 1, Wide4Conv1a, Wide4Pool1, 4>,
                    cnn::Convolution<StemUses, 2, Wide4Pool1, Wide4Conv2a, 4>,
                    cnn::Convolution<StemUses, 3, Wide4Conv2a, Pool2, 4>>,
    SuperpointRowWindow<2, 8, 3, 4>>;

using WideGray = cnn::Rows<1, 16, 1, true>;
using WideConv1a = cnn::Rows<64, 16, 1, true>;
using WidePool1 = cnn::PooledRows<64, 16, 2, true>;
using WideConv2a = cnn::Rows<64, 16, 2, true>;
using WideFirstTail = primitives::cnn_int8::Tail<WideGray, WideConv1a, 8, false>;
using WideFirstConv = cnn::ConvolveGrayHybrid<StemUses, 0, WideGray, WideConv1a, 8>;
using WideSecondConv = cnn::MultiplyNode<StemUses, 1, WideConv1a, WidePool1, 4>;
using WideStemSchedule = schedule::Dataflow<
    StemUses,
    schedule::Chain<cnn::Read<StemUses, NativeImage, WideGray, schedule::Boost<100, WideFirstConv, 6>>,
                    schedule::Node<WideFirstConv, schedule::OnDriver<0>, schedule::Boost<100, WideSecondConv, 6>>,
                    schedule::Node<cnn::Shift<StemUses, WideGray, WideConv1a, void,
                                              schedule::When<cnn::HasTail<WideGray>, schedule::In<WideFirstTail>>>,
                                   schedule::OnWorkers<2>, schedule::Boost<99, WideSecondConv, 6>>,
                    cnn::Convolution<StemUses, 1, WideConv1a, WidePool1>,
                    cnn::Convolution<StemUses, 2, WidePool1, WideConv2a>,
                    cnn::Convolution<StemUses, 3, WideConv2a, Pool2>>,
    SuperpointRowWindow<2, 8, 3>>;

using Gray = cnn::Rows<1, 8, 1, true>;
using Conv1a = cnn::Rows<64, 8, 1, true>;
using Pool1 = cnn::PooledRows<64, 8, 2, true>;
using Conv2a = cnn::Rows<64, 8, 2, true>;
using FirstTail = primitives::cnn_int8::Tail<Gray, Conv1a, 4, false>;
using FirstConv = cnn::ConvolveGrayHybrid<StemUses, 0, Gray, Conv1a, 4>;
using SecondConv = cnn::MultiplyNode<StemUses, 1, Conv1a, Pool1, 4>;
using StemSchedule = schedule::Dataflow<
    StemUses,
    schedule::Chain<cnn::Read<StemUses, NativeImage, Gray, schedule::Boost<100, FirstConv, 2>>,
                    schedule::Node<FirstConv, schedule::OnDriver<0>, schedule::Boost<100, SecondConv, 3>>,
                    schedule::Node<cnn::Shift<StemUses, Gray, Conv1a, void,
                                              schedule::When<cnn::HasTail<Gray>, schedule::In<FirstTail>>>,
                                   schedule::OnWorkers<2>, schedule::Boost<99, SecondConv, 2>>,
                    cnn::Convolution<StemUses, 1, Conv1a, Pool1>, cnn::Convolution<StemUses, 2, Pool1, Conv2a>,
                    cnn::Convolution<StemUses, 3, Conv2a, Pool2>>,
    SuperpointRowWindow<2, 8, 3>>;

struct StemBackbone {
    static StemValues of(const GraphValues & a) {
        return {a.height,
                a.width,
                {cnn_weights(a.model, tensor::kConv1a, tensor::kConv1aOutput),
                 cnn_weights(a.model, tensor::kConv1b, tensor::kConv1bOutput),
                 cnn_weights(a.model, tensor::kConv2a, tensor::kConv2aOutput),
                 cnn_weights(a.model, tensor::kConv2b, tensor::kConv2bOutput)}};
    }
};

using Stage3Values = cnn::RowValues<2>;
using Stage3Uses = schedule::Placed<Stage3Values, Reads<NativeMap2b>, Writes<NativeMap3b>>;
using Stage3Input = cnn::Rows<64, 16, 1, true>;
using Conv3a = cnn::Rows<128, 16, 1, true>;
using Pool3 = cnn::RowResult<NativeMap3b, 128, true>;
using Stage3FirstConv = cnn::MultiplyNode<Stage3Uses, 0, Stage3Input, Conv3a, 4>;
using Stage3Schedule = schedule::Dataflow<
    Stage3Uses,
    schedule::Chain<cnn::Read<Stage3Uses, NativeMap2b, Stage3Input, schedule::Boost<100, Stage3FirstConv, 3>>,
                    cnn::Convolution<Stage3Uses, 0, Stage3Input, Conv3a>,
                    cnn::Convolution<Stage3Uses, 1, Conv3a, Pool3>>,
    Stage3RowWindow>;

struct Stage3Backbone {
    static Stage3Values of(const GraphValues & a) {
        return {a.height / 4,
                a.width / 4,
                {cnn_weights(a.model, tensor::kConv3a, tensor::kConv3aOutput),
                 cnn_weights(a.model, tensor::kConv3b, tensor::kConv3bOutput)}};
    }
};

struct FusedBackboneFits : schedule::InputCondition {
    static constexpr bool usable(const GraphValues & a) {
        return a.width <= 640 && a.width % 128 == 0 && a.height % 16 == 0;
    }
};

using FusedValues = cnn::RowValues<6>;
using FusedUses = schedule::Placed<FusedValues, Reads<NativeImage>, Writes<NativeMap3b>>;
using FusedGray = cnn::Rows<1, 16, 1, false, false, 4>;
using FusedConv1a = cnn::Rows<64, 16, 1, false, false, 4>;
using FusedPool1 = cnn::PooledRows<64, 16, 2, false, 4>;
using FusedConv2a = cnn::Rows<64, 16, 2, false, false, 4>;
using FusedPool2 = cnn::PooledRows<64, 12, 4, true, 4>;
using FusedConv3a = cnn::Rows<128, 16, 4, true, false, 4>;
using FusedPool3 = cnn::RowResult<NativeMap3b, 128, true>;
using FusedFirstConv = cnn::ConvolveGray<FusedUses, 0, FusedGray, FusedConv1a>;
using FusedSecondConv = cnn::MultiplyNode<FusedUses, 1, FusedConv1a, FusedPool1, 4>;
using FusedBackboneSchedule = schedule::Dataflow<
    FusedUses,
    schedule::Chain<cnn::Read<FusedUses, NativeImage, FusedGray, schedule::Boost<100, FusedFirstConv, 3>>,
                    schedule::Node<FusedFirstConv, schedule::OnDriver<0>, schedule::Boost<100, FusedSecondConv, 3>>,
                    schedule::Node<cnn::Shift<FusedUses, FusedGray, FusedConv1a>, schedule::OnWorkers<2>,
                                   schedule::Boost<99, FusedSecondConv, 3>>,
                    cnn::Convolution<FusedUses, 1, FusedConv1a, FusedPool1, 4>,
                    cnn::Convolution<FusedUses, 2, FusedPool1, FusedConv2a, 3>,
                    cnn::Convolution<FusedUses, 3, FusedConv2a, FusedPool2, 4>,
                    cnn::Convolution<FusedUses, 4, FusedPool2, FusedConv3a, 2>,
                    cnn::Convolution<FusedUses, 5, FusedConv3a, FusedPool3, 2>>,
    SuperpointRowWindow<4, 8, 3, 4>>;

struct Backbone {
    static FusedValues of(const GraphValues & a) {
        return {a.height,
                a.width,
                {cnn_weights(a.model, tensor::kConv1a, tensor::kConv1aOutput),
                 cnn_weights(a.model, tensor::kConv1b, tensor::kConv1bOutput),
                 cnn_weights(a.model, tensor::kConv2a, tensor::kConv2aOutput),
                 cnn_weights(a.model, tensor::kConv2b, tensor::kConv2bOutput),
                 cnn_weights(a.model, tensor::kConv3a, tensor::kConv3aOutput),
                 cnn_weights(a.model, tensor::kConv3b, tensor::kConv3bOutput)}};
    }
};

struct Stage3RasterFits : schedule::InputCondition {
    static constexpr bool usable(const GraphValues & a) {
        return a.height >= 64 && a.width >= 64 && a.width <= 512 && (a.width / 4) % 8 == 0 && (a.width / 4) % 32 != 0;
    }
};

struct Stage3InputPort : schedule::PagedPort {
    using Element = uint8_t;
};
struct Stage3OutputPort {
    using Element = uint8_t;
};

using Stage3RasterValues = cnn::TileValues<2, 3, 2>;

using Stage3RasterUses = schedule::Placed<Stage3RasterValues, Reads<Stage3InputPort>, Writes<Stage3OutputPort>>;
using Stage3RasterInput = cnn::ReadMap<Stage3InputPort, 64>;
struct Conv3aMap : cnn::Map<128> {};
struct Conv3bMap : cnn::Map<128> {};

struct PoolRasterAccess {
    static uint32_t divide_row_quads(const Stage3RasterUses & a, uint32_t value) {
        const uint32_t d = static_cast<uint32_t>(a.row_quads);
        if (d <= 1) return value;
        const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(value) * a.row_quads_recip) >> 32);
        return value - q * d >= d ? q + 1 : q;
    }
    static bool valid(const Stage3RasterUses & a, int source, int count, int depth) {
        constexpr int kBatch = Stage3RasterValues::kBatch;
        return source == a.units() && count == a.height / 2 && a.height % 2 == 0 && a.row_quads % 2 == 0 &&
               depth == a.window.tiles / kBatch && (2 * a.row_quads + 30) / 16 <= a.window.tiles;
    }
    static schedule::Interval input(const Stage3RasterUses & a, int y, int) {
        constexpr int kBatch = Stage3RasterValues::kBatch;
        const int first_tile = (2 * y * a.row_quads) / 16;
        const int end_tile = ((2 * y + 2) * a.row_quads + 15) / 16;
        return {first_tile / kBatch, (end_tile + kBatch - 1) / kBatch};
    }
    static schedule::Interval readers(const Stage3RasterUses & a, int unit, int count) {
        constexpr int kBatch = Stage3RasterValues::kBatch;
        const uint32_t first_quad = static_cast<uint32_t>(unit) * (16u * kBatch);
        const int first = static_cast<int>(divide_row_quads(a, first_quad) / 2);
        const int end = static_cast<int>(divide_row_quads(a, first_quad + 16u * kBatch - 1u) / 2) + 1;
        return {first, end < count ? end : count};
    }
};

template <class A, cnn::MapLayout<A> I, primitives::cnn_int8::OutputPort<A> Port>
struct PoolRaster {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlocks = I::kBlocks;
    static bool valid(const A & a) {
        return a.template write<Port>() && a.height % 2 == 0 && a.width % 8 == 0 && I::fits(a.height / 2, a.width / 2);
    }
    static int units(const A & a) { return a.height / 2; }
    static void run(const A & a, schedule::Unit u, schedule::In<I, PoolRasterAccess> input) {
        const int y = u.index;
        const int in_row0 = (2 * y) & a.window.row_mask;
        const size_t in_plane = static_cast<size_t>(a.window.tiles) * cnn_int8::kTileVectors;
        const int out_row_quads = a.row_quads / 2;
        const size_t out_plane = static_cast<size_t>(cnn_int8::plane_quads_of(a.height / 2, a.width / 2));
        const auto * src = vector::vectors(input.data);
        auto * dst = vector::vectors(cnn_int8::align_tile_pointer(a.template write<Port>())) +
                     static_cast<size_t>(y) * out_row_quads;
        for (int cb = 0; cb < kBlocks; ++cb) {
            const auto * row0 = src + static_cast<size_t>(cb) * in_plane + static_cast<size_t>(in_row0) * a.row_quads;
            cnn_int8::pool_native_segment(row0, row0 + a.row_quads, dst + static_cast<size_t>(cb) * out_plane,
                                          out_row_quads);
        }
    }
};

using Stage3RasterConv3a =
    cnn::Multiply<Stage3RasterUses, 0, cnn::Packed<Stage3RasterUses, Stage3RasterInput>, Conv3aMap>;
using Stage3RasterSchedule = schedule::Dataflow<
    Stage3RasterUses,
    schedule::Chain<cnn::Load<Stage3RasterUses, Stage3RasterInput>,
                    schedule::Node<primitives::cnn_int8::Gather<Stage3RasterUses, Stage3RasterInput, 3>,
                                   schedule::OnWorkers<0>, schedule::Boost<100, Stage3RasterConv3a, 2>>,
                    schedule::Node<Stage3RasterConv3a, schedule::OnDriver<0>>,
                    cnn::Tiles<Stage3RasterUses, 1, Conv3aMap,
                               cnn::Multiply<Stage3RasterUses, 1, cnn::Packed<Stage3RasterUses, Conv3aMap>, Conv3bMap>>,
                    schedule::Node<PoolRaster<Stage3RasterUses, Conv3bMap, Stage3OutputPort>, schedule::OnWorkers<2>>>,
    SuperpointTileWindow<3>>;

struct Stage3RasterBackbone {
    static Stage3RasterValues of(const GraphValues & a) {
        return {a.height / 4,
                a.width / 4,
                {cnn_weights(a.model, tensor::kConv3a, tensor::kConv3aOutput),
                 cnn_weights(a.model, tensor::kConv3b, tensor::kConv3bOutput)}};
    }
};

struct Stage4InputPort : schedule::PagedPort {
    using Element = uint8_t;
};
struct Stage4DescriptorPort : schedule::PagedPort {
    using Element = uint8_t;
};
struct Stage4LogitsPort {
    using Element = float;
};

using Stage4Values = cnn::TileValues<5, 4>;
using Stage4Uses =
    schedule::Placed<Stage4Values, Reads<Stage4InputPort>, Writes<Stage4DescriptorPort>, Writes<Stage4LogitsPort>>;
using Stage4Input = cnn::ReadMap<Stage4InputPort, 128>;
struct Conv4a : cnn::Map<128> {};
struct Conv4b : cnn::Map<128> {};
using Detector = cnn::Tile<256>;
using Descriptor = cnn::WriteMap<Stage4Uses, Stage4DescriptorPort, 256>;
using Logits = cnn::Scores<Stage4Uses, 96, 4>;
using Heads = schedule::Fuse<cnn::Multiply<Stage4Uses, 2, cnn::Packed<Stage4Uses, Conv4b>, Detector>,
                             cnn::Multiply<Stage4Uses, 3, cnn::Packed<Stage4Uses, Conv4b>, Descriptor>,
                             cnn::Accumulate<Stage4Uses, 4, Detector, Logits>>;
using Stage4Conv4a = cnn::Multiply<Stage4Uses, 0, cnn::Packed<Stage4Uses, Stage4Input>, Conv4a>;
using Stage4HeadsSchedule = schedule::Dataflow<
    Stage4Uses,
    schedule::Chain<
        cnn::Load<Stage4Uses, Stage4Input>,
        schedule::Node<primitives::cnn_int8::Gather<Stage4Uses, Stage4Input, 3>, schedule::OnWorkers<0>,
                       schedule::Boost<100, Stage4Conv4a, 2>>,
        schedule::Node<Stage4Conv4a, schedule::OnDriver<0>>,
        cnn::Tiles<Stage4Uses, 1, Conv4a, cnn::Multiply<Stage4Uses, 1, cnn::Packed<Stage4Uses, Conv4a>, Conv4b>>,
        cnn::Tiles<Stage4Uses, 2, Conv4b, Heads>,
        schedule::Node<cnn::Store<Stage4Uses, Descriptor>, schedule::OnWorkers<6>>,
        schedule::Node<cnn::WriteScores<Stage4Uses, Logits, Stage4LogitsPort>, schedule::OnWorkers<7>>>,
    SuperpointTileWindow<3>>;

struct Stage4AndHeads {
    static Stage4Values of(const GraphValues & a) {
        const auto head = cnn_weights(a.model, tensor::kDetectorAndDescriptorA, tensor::kDetectorAndDescriptorAOutput);
        constexpr int kDetectorBlocks = 256 / 32;
        const cnn::Weights descriptor{head.stream + kDetectorBlocks * 37 * cnn_int8::kTileBytes,
                                      head.output + kDetectorBlocks * cnn_int8::kBiasBlockBytes};
        return {a.height / 8,
                a.width / 8,
                {cnn_weights(a.model, tensor::kConv4a, tensor::kConv4aOutput),
                 cnn_weights(a.model, tensor::kConv4b, tensor::kConv4bOutput), head, descriptor,
                 cnn_weights(a.model, tensor::kDetectorB, tensor::kDetectorBOutput)}};
    }
};

using DescriptorLayout = int8_maps::Layout<convolution_int8::Shape<256, 1, 1, 256, false, 1>>;
using DescriptorRows = schedule::Bound<int8_maps::RowsSchedule<RowsUses, DescriptorLayout>, CompactConvolution,
                                       CompactRows, CellDescriptors>;

struct HeatmapOf {
    static cell_heatmap::Values of(const GraphValues & a) { return {a.height, a.width}; }
};

enum NmsPass : int { kInitialMaxima, kSuppression, kNewMaxima };

template <NmsPass kPass>
struct NmsMaps;

template <>
struct NmsMaps<kInitialMaxima> {
    const float * scores;
    float * maxima;
    const float * source() const { return scores; }
};

template <>
struct NmsMaps<kSuppression> {
    const float * scores;
    const float * maxima;
    float * suppressed;
    float * pooled;
    const float * source() const { return maxima; }
};

template <>
struct NmsMaps<kNewMaxima> {
    const float * suppressed;
    const float * pooled;
    float * maxima;
    const float * source() const { return suppressed; }
};

[[gnu::always_inline]] inline void horizontal_pool_step(Vector<float> * __restrict out0,
                                                        Vector<float> * __restrict out1, Vector<float> a4[2],
                                                        Vector<float> a0[2], Vector<float> a1[2], Vector<float> a2[2],
                                                        Vector<float> a3[2], Vector<float> b12[2], Vector<float> b21[2],
                                                        Vector<float> b30[2], Vector<float> b3p[2]) {
    Vector<float> b13[2];
    Vector<float> b22[2];
    Vector<float> b31[2];
    *out0 = max(slide_up(b30[0], b3p[0], 16), slide_down(a1[0], a0[0], 16));
    *out1 = max(slide_up(b30[1], b3p[1], 16), slide_down(a1[1], a0[1], 16));

    for (int r = 0; r < 2; r++) b13[r] = max(a3[r], slide_down(a4[r], a3[r], 4));
    for (int r = 0; r < 2; r++) b22[r] = max(b12[r], slide_down(b13[r], b12[r], 8));
    for (int r = 0; r < 2; r++) b31[r] = max(b21[r], slide_down(b22[r], b21[r], 16));

    for (int r = 0; r < 2; r++) {
        b3p[r] = b30[r];
        b30[r] = b31[r];
        b21[r] = b22[r];
        b12[r] = b13[r];
        a0[r] = a1[r];
        a1[r] = a2[r];
        a2[r] = a3[r];
        a3[r] = a4[r];
    }
}

[[gnu::noinline]] void pool_rows_horizontally(const Vector<float> * const * rows, Vector<float> * const * out,
                                              int vectors) {
    const Vector<float> zero = Vector<float>::zero();
    const Vector<float> * __restrict row0 = rows[0];
    const Vector<float> * __restrict row1 = rows[1];
    Vector<float> * __restrict out0 = out[0];
    Vector<float> * __restrict out1 = out[1];
    Vector<float> a0[2];
    Vector<float> a1[2];
    Vector<float> a2[2];
    Vector<float> a3[2];
    Vector<float> a4[2];
    Vector<float> b12[2];
    Vector<float> b21[2];
    Vector<float> b30[2];
    Vector<float> b3p[2];

    for (int r = 0; r < 2; r++) {
        const Vector<float> * __restrict row = r != 0 ? row1 : row0;
        a0[r] = row[0];
        a1[r] = vectors > 1 ? row[1] : Vector<float>::zero();
        a2[r] = vectors > 2 ? row[2] : Vector<float>::zero();
        a3[r] = vectors > 3 ? row[3] : Vector<float>::zero();

        const Vector<float> b1m = max(zero, slide_down(a0[r], zero, 4));
        const Vector<float> b10 = max(a0[r], slide_down(a1[r], a0[r], 4));
        const Vector<float> b11 = max(a1[r], slide_down(a2[r], a1[r], 4));
        b12[r] = max(a2[r], slide_down(a3[r], a2[r], 4));
        const Vector<float> b2m = max(b1m, slide_down(b10, b1m, 8));
        const Vector<float> b20 = max(b10, slide_down(b11, b10, 8));
        b21[r] = max(b11, slide_down(b12[r], b11, 8));
        b3p[r] = max(b2m, slide_down(b20, b2m, 16));
        b30[r] = max(b20, slide_down(b21[r], b20, 16));
    }

    int v = 0;
    for (; v + 4 < vectors; v++) {
        a4[0] = row0[v + 4];
        a4[1] = row1[v + 4];
        horizontal_pool_step(out0 + v, out1 + v, a4, a0, a1, a2, a3, b12, b21, b30, b3p);
    }
    for (; v < vectors; v++) {
        a4[0] = zero;
        a4[1] = zero;
        horizontal_pool_step(out0 + v, out1 + v, a4, a0, a1, a2, a3, b12, b21, b30, b3p);
    }
}

[[gnu::always_inline]] inline void window_maxima(const Vector<float> * const * window, const Vector<float> * last_row,
                                                 int v, int two_rows, Vector<float> * first_max,
                                                 Vector<float> * second_max) {
    const Vector<float> shared = max(max(max(window[1][v], window[2][v]), max(window[3][v], window[4][v])),
                                     max(max(window[5][v], window[6][v]), max(window[7][v], window[8][v])));
    *first_max = max(shared, window[0][v]);
    *second_max = two_rows ? max(shared, last_row[v]) : *first_max;
}

template <NmsPass kPass>
void nms_band(const NmsMaps<kPass> & maps, int height, int stride, int band, float * ring) {
    const int first_y = height * band / kBands;
    const int end_y = height * (band + 1) / kBands;
    const int vectors = stride / 32;
    const int ring_row_stride = ring_stride(stride);
    const Vector<float> zero = Vector<float>::zero();
    const Vector<float> one = Vector<float>::splat(1.0f);
    const float * source = maps.source();
    auto * zero_row = vector::vectors(ring + static_cast<size_t>(kRingRows) * ring_row_stride);
    auto * spare_row = vector::vectors(ring + static_cast<size_t>(kRingRows + 1) * ring_row_stride);
    for (int v = 0; v < ring_row_stride / 32; v++) zero_row[v] = zero;
    int next = first_y - 4 > 0 ? first_y - 4 : 0;

    for (int y = first_y; y < end_y; y += 2) {
        const int needed = y + 5 < height - 1 ? y + 5 : height - 1;
        while (next <= needed) {
            const int two = next + 1 <= needed;
            const Vector<float> * in[2] = {
                vector::vectors(source + static_cast<size_t>(next) * stride),
                two != 0 ? vector::vectors(source + static_cast<size_t>(next + 1) * stride) : zero_row};
            Vector<float> * const out[2] = {
                vector::vectors(ring + static_cast<size_t>(next % kRingRows) * ring_row_stride),
                two != 0 ? vector::vectors(ring + static_cast<size_t>((next + 1) % kRingRows) * ring_row_stride)
                         : spare_row};
            pool_rows_horizontally(in, out, vectors);
            next += two != 0 ? 2 : 1;
        }

        const Vector<float> * window[10];
        for (int r = 0; r < 10; r++) {
            window[r] = y - 4 + r >= 0 && y - 4 + r < height
                            ? vector::vectors(ring + static_cast<size_t>((y - 4 + r) % kRingRows) * ring_row_stride)
                            : zero_row;
        }

        const int two = y + 1 < end_y;
        const size_t offset0 = static_cast<size_t>(y) * stride;
        const size_t offset1 = two != 0 ? offset0 + stride : offset0;
        const Vector<float> * last_row = two != 0 ? window[9] : window[0];

        if constexpr (kPass == kInitialMaxima) {
            const auto * scores0 = vector::vectors(maps.scores + offset0);
            const auto * scores1 = vector::vectors(maps.scores + offset1);
            auto * maxima0 = vector::vectors(maps.maxima + offset0);
            auto * maxima1 = vector::vectors(maps.maxima + offset1);
            for (int v = 0; v < vectors; v++) {
                Vector<float> max0;
                Vector<float> max1;
                window_maxima(window, last_row, v, two, &max0, &max1);
                maxima0[v] = select(reinterpret<int32_t>(scores0[v]) == reinterpret<int32_t>(max0), one, zero);
                maxima1[v] = select(reinterpret<int32_t>(scores1[v]) == reinterpret<int32_t>(max1), one, zero);
            }
        } else if constexpr (kPass == kSuppression) {
            const auto * scores0 = vector::vectors(maps.scores + offset0);
            const auto * scores1 = vector::vectors(maps.scores + offset1);
            auto * suppressed0 = vector::vectors(maps.suppressed + offset0);
            auto * suppressed1 = vector::vectors(maps.suppressed + offset1);
            auto * pooled0 = vector::vectors(maps.pooled + offset0);
            auto * pooled1 = vector::vectors(maps.pooled + offset1);
            for (int v = 0; v < vectors; v++) {
                Vector<float> max0;
                Vector<float> max1;
                window_maxima(window, last_row, v, two, &max0, &max1);
                pooled0[v] = max0;
                suppressed0[v] = select(vector::positive(max0), zero, scores0[v]);
                pooled1[v] = max1;
                suppressed1[v] = select(vector::positive(max1), zero, scores1[v]);
            }
        } else {
            const auto * suppressed0 = vector::vectors(maps.suppressed + offset0);
            const auto * suppressed1 = vector::vectors(maps.suppressed + offset1);
            const auto * pooled0 = vector::vectors(maps.pooled + offset0);
            const auto * pooled1 = vector::vectors(maps.pooled + offset1);
            auto * maxima0 = vector::vectors(maps.maxima + offset0);
            auto * maxima1 = vector::vectors(maps.maxima + offset1);
            for (int v = 0; v < vectors; v++) {
                Vector<float> max0;
                Vector<float> max1;
                window_maxima(window, last_row, v, two, &max0, &max1);
                const Mask new0 = and_not(reinterpret<int32_t>(suppressed0[v]) == reinterpret<int32_t>(max0),
                                          vector::positive(pooled0[v]));
                const Mask new1 = and_not(reinterpret<int32_t>(suppressed1[v]) == reinterpret<int32_t>(max1),
                                          vector::positive(pooled1[v]));
                maxima0[v] = select(new0, one, maxima0[v]);
                maxima1[v] = select(new1, one, maxima1[v]);
            }
        }
    }
}

struct NmsRing : schedule::Staging<float> {
    static size_t count(const GraphValues & a) {
        return static_cast<size_t>(kRingRows + 2) * ring_stride(cell_heatmap::stride(a.width));
    }
};

template <class L, class A>
concept NmsMapsLayout = requires(const A & a) {
    { L::kPass } -> std::convertible_to<NmsPass>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::maps(a) } -> std::same_as<NmsMaps<L::kPass>>;
};

template <class A, NmsMapsLayout<A> L>
struct NmsBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<NmsRing> ring) {
        nms_band(L::maps(a), L::height(a), cell_heatmap::stride(L::width(a)), unit.index, ring.data);
    }
};

template <class A, class L>
using NmsSchedule = schedule::WorkerPipeline<A, NmsBands<A, L>, schedule::FixedUnits<kBands>>;

using InitialMaximaUses = With<Reads<Heatmap>, Writes<Maxima>>;

struct InitialMaximaLayout {
    static constexpr NmsPass kPass = kInitialMaxima;
    static int height(const InitialMaximaUses & a) { return a.height; }
    static int width(const InitialMaximaUses & a) { return a.width; }
    static NmsMaps<kPass> maps(const InitialMaximaUses & a) { return {a.read<Heatmap>(), a.write<Maxima>()}; }
};

using SuppressionUses = With<Reads<Heatmap>, Reads<Maxima>, Writes<Suppressed>, Writes<Pooled>>;

struct SuppressionLayout {
    static constexpr NmsPass kPass = kSuppression;
    static int height(const SuppressionUses & a) { return a.height; }
    static int width(const SuppressionUses & a) { return a.width; }
    static NmsMaps<kPass> maps(const SuppressionUses & a) {
        return {a.read<Heatmap>(), a.read<Maxima>(), a.write<Suppressed>(), a.write<Pooled>()};
    }
};

using NewMaximaUses = With<Reads<Suppressed>, Reads<Pooled>, Updates<Maxima>>;

struct NewMaximaLayout {
    static constexpr NmsPass kPass = kNewMaxima;
    static int height(const NewMaximaUses & a) { return a.height; }
    static int width(const NewMaximaUses & a) { return a.width; }
    static NmsMaps<kPass> maps(const NewMaximaUses & a) {
        return {a.read<Suppressed>(), a.read<Pooled>(), a.write<Maxima>()};
    }
};

struct CandidateJob {
    const float * scores;
    const float * maxima;
    int height;
    int width;
    int capacity;
    float threshold;
    float * candidate_scores;
    int * candidate_indices;
    int * candidate_counts;
    float * rows;
};

void collect_candidates(const CandidateJob & job, int band) {
    const int first_y = job.height * band / kBands;
    const int end_y = job.height * (band + 1) / kBands;
    const int width = job.width;
    const int stride = cell_heatmap::stride(width);
    const int vectors = stride / 32;
    const int capacity = job.capacity;
    const float threshold = job.threshold;
    const Vector<float> threshold_vector = Vector<float>::splat(threshold);
    float * row = job.rows + static_cast<size_t>(band) * stride;
    float * candidate_scores = job.candidate_scores + static_cast<size_t>(band) * capacity;
    alignas(128) int32_t marked_lanes[32];
    int * candidate_indices = job.candidate_indices + static_cast<size_t>(band) * capacity;
    int count = 0;

    for (int y = first_y > kBorder ? first_y : kBorder; y < end_y && y < job.height - kBorder; y++) {
        const auto * scores = vector::vectors(job.scores + static_cast<size_t>(y) * stride);
        const auto * maxima = vector::vectors(job.maxima + static_cast<size_t>(y) * stride);
        Vector<int32_t> marks = Vector<int32_t>::zero();
        for (int v = 0; v < vectors; v++) {
            const Vector<float> x = select(vector::positive(maxima[v]), scores[v], Vector<float>::zero());
            vector::vectors(row)[v] = x;
            marks = marks | pattern_where<int32_t>(x > threshold_vector, 0x01010101);
        }
        store(marked_lanes, marks);

        int lanes[32];
        int lane_count = 0;
        for (int lane = 0; lane < 32; lane++) {
            if (marked_lanes[lane]) lanes[lane_count++] = lane;
        }

        for (int v = 0; v < vectors && lane_count; v++) {
            for (int k = 0; k < lane_count; k++) {
                const int x = 32 * v + lanes[k];
                const float value = row[x];
                if (x >= kBorder && x < width - kBorder && value > threshold && count < capacity) {
                    candidate_scores[count] = value;
                    candidate_indices[count++] = y * width + x;
                }
            }
        }
    }

    job.candidate_counts[band] = count;
}

using CandidateUses = With<Reads<Heatmap>, Reads<Maxima>, Writes<CandidateScores>, Writes<CandidateIndices>,
                           Writes<CandidateCounts>, Writes<CandidateRows>>;

struct CandidateBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const CandidateUses & a, schedule::Unit unit) {
        const CandidateJob job{a.read<Heatmap>(),
                               a.read<Maxima>(),
                               a.height,
                               a.width,
                               static_cast<int>(band_capacity(a)),
                               a.threshold,
                               a.write<CandidateScores>(),
                               a.write<CandidateIndices>(),
                               a.write<CandidateCounts>(),
                               a.write<CandidateRows>()};
        collect_candidates(job, unit.index);
    }
};

using CandidateSchedule = schedule::WorkerPipeline<CandidateUses, CandidateBands, schedule::FixedUnits<kBands>>;

[[gnu::noinline]] float kth_largest(float * values, int count, int k) {
    int low = 0;
    int high = count - 1;
    const int target = k - 1;

    while (low < high) {
        const float pivot = values[(low + high) / 2];
        int i = low;
        int j = high;
        while (i <= j) {
            while (values[i] > pivot) i++;
            while (values[j] < pivot) j--;
            if (i <= j) {
                const float swapped = values[i];
                values[i++] = values[j];
                values[j--] = swapped;
            }
        }

        if (target <= j) {
            high = j;
        } else if (target >= i) {
            low = i;
        } else {
            return values[target];
        }
    }
    return values[target];
}

struct KeypointSelection {
    static void run(const With<Reads<CandidateScores>, Reads<CandidateIndices>, Reads<CandidateCounts>,
                               Writes<GatheredScores>, Writes<SelectedCounts>, Writes<Keypoints>> & a) {
        const size_t capacity = band_capacity(a);
        const float * candidate_scores = a.read<CandidateScores>();
        const int * candidate_indices = a.read<CandidateIndices>();
        const int * candidate_counts = a.read<CandidateCounts>();
        const int max_keypoints = a.max_keypoints;
        int candidates = 0;
        for (int band = 0; band < kBands; band++) candidates += candidate_counts[band];

        float kth_score = 0.0f;
        int ties_to_take = 0;
        if (candidates > max_keypoints) {
            float * gathered = a.write<GatheredScores>();
            int offset = 0;
            for (int band = 0; band < kBands; band++) {
                memcpy(gathered + offset, candidate_scores + band * capacity, sizeof(float) * candidate_counts[band]);
                offset += candidate_counts[band];
            }
            kth_score = kth_largest(gathered, candidates, max_keypoints);

            int greater = 0;
            for (int band = 0; band < kBands; band++) {
                for (int k = 0; k < candidate_counts[band]; k++) {
                    greater += candidate_scores[band * capacity + k] > kth_score;
                }
            }
            ties_to_take = max_keypoints - greater;
        }

        float * keypoints = a.write<Keypoints>();
        int count = 0;
        for (int band = 0; band < kBands; band++) {
            for (int c = 0; c < candidate_counts[band]; c++) {
                const float score = candidate_scores[band * capacity + c];
                if (candidates > max_keypoints && !(score > kth_score || (score == kth_score && ties_to_take-- > 0))) {
                    continue;
                }

                const int index = candidate_indices[band * capacity + c];
                keypoints[2 * count] = static_cast<float>(index % a.width);
                keypoints[2 * count + 1] = static_cast<float>(index / a.width);
                a.scores[count++] = score;
            }
        }
        memcpy(a.keypoints, keypoints, static_cast<size_t>(count) * 8);
        *a.count = static_cast<uint32_t>(count);
        *a.write<SelectedCounts>() = Counts{count, 0};
    }
};

using CornerUses = With<Reads<SelectedCounts>, Reads<Keypoints>, Writes<KeypointCorners>>;

struct CornerItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CornerUses & a) {
        return (a.read<SelectedCounts>()->keypoints + kLocateItemKeypoints - 1) / kLocateItemKeypoints;
    }
    static void run(const CornerUses & a, schedule::Unit unit) {
        const int count = a.read<SelectedCounts>()->keypoints;
        const float * keypoints = a.read<Keypoints>();
        Corners * corners = a.write<KeypointCorners>();
        const int cell_rows = a.height / 8;
        const int cell_columns = a.width / 8;
        const int first = kLocateItemKeypoints * unit.index;

        for (int i = first; i < first + kLocateItemKeypoints && i < count; i++) {
            const float x = keypoints[2 * i];
            const float y = keypoints[2 * i + 1];
            const float ix = (x - 3.5f) / (cell_columns * 8 - 4.5f) * (cell_columns - 1);
            const float iy = (y - 3.5f) / (cell_rows * 8 - 4.5f) * (cell_rows - 1);

            const int x0 = static_cast<int>(floorf(ix));
            const int y0 = static_cast<int>(floorf(iy));
            const float fx = ix - x0;
            const float fy = iy - y0;
            const float weights[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};

            Corners * entry = &corners[i];
            for (int corner = 0; corner < 4; corner++) {
                const int cell_x = x0 + corner % 2;
                const int cell_y = y0 + corner / 2;
                entry->cells[corner] = cell_x >= 0 && cell_x < cell_columns && cell_y >= 0 && cell_y < cell_rows
                                           ? cell_y * cell_columns + cell_x
                                           : -1;
                entry->weights[corner] = weights[corner];
            }
        }
    }
};

using CornerSchedule = schedule::WorkerPipeline<CornerUses, CornerItems>;

struct CellCompaction {
    static void run(
        const With<Reads<KeypointCorners>, Updates<SelectedCounts>, Writes<CellRows>, Writes<RowCells>> & a) {
        Counts & counts = *a.write<SelectedCounts>();
        const Corners * corners = a.read<KeypointCorners>();
        int * cell_rows = a.write<CellRows>();
        int * row_cells = a.write<RowCells>();
        memset(cell_rows, 0xff, cell_count(a) * sizeof(int));

        int compact_cells = 0;
        for (int i = 0; i < counts.keypoints; i++) {
            for (int corner = 0; corner < 4; corner++) {
                const int cell = corners[i].cells[corner];
                if (cell >= 0 && cell_rows[cell] < 0) {
                    cell_rows[cell] = compact_cells;
                    row_cells[compact_cells++] = cell;
                }
            }
        }
        counts.cells = compact_cells;
    }
};

struct CompactRowBlocks {
    using Uses = With<Reads<SelectedCounts>, Reads<NativeDescriptorMap>, Reads<RowCells>, Writes<CompactRows>>;
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const Uses & a) {
        return (a.template read<SelectedCounts>()->cells + kCompactWidth - 1) / kCompactWidth;
    }
    static void run(const Uses & a, schedule::Unit unit) {
        const int compact_cells = a.template read<SelectedCounts>()->cells;
        const uint8_t * map = a.read<NativeDescriptorMap>();
        const int * row_cells = a.template read<RowCells>();
        uint8_t * rows = a.template write<CompactRows>();
        const int width3 = a.width / 8;
        const int row_quads3 = cnn_int8::row_quads_of(width3);
        const int plane_quads3 = cnn_int8::plane_quads_of(a.height / 8, width3);
        const auto * native_map = vector::vectors(cnn_int8::align_tile_pointer(map));
        for (int row = kCompactWidth * unit.index; row < kCompactWidth * (unit.index + 1); row++) {
            auto * destination = vector::vectors(rows + static_cast<size_t>(row) * 256);
            if (row < compact_cells) {
                cnn_int8::extract_native_cell<8>(native_map, width3, row_quads3, plane_quads3, row_cells[row],
                                                 destination);
            } else {
                destination[0] = Vector<uint8_t>::zero();
                destination[1] = Vector<uint8_t>::zero();
            }
        }
    }
};

using CompactSchedule = schedule::WorkerPipeline<CompactRowBlocks::Uses, CompactRowBlocks>;

using NormalizeUses = With<Reads<SelectedCounts>, Updates<CellDescriptors>>;

struct NormalizedCells {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const NormalizeUses & a) { return (a.read<SelectedCounts>()->cells + 7) / 8; }
    static void run(const NormalizeUses & a, schedule::Unit unit) {
        const int compact_cells = a.read<SelectedCounts>()->cells;
        const int first = 8 * unit.index;
        const int count = compact_cells - first < 8 ? compact_cells - first : 8;
        tile::l2_normalize_batch<8>(vector::vectors(a.write<CellDescriptors>() + static_cast<size_t>(first) * 256),
                                    count);
    }
};

using NormalizeSchedule = schedule::WorkerPipeline<NormalizeUses, NormalizedCells>;

using SampleUses =
    With<Reads<SelectedCounts>, Reads<KeypointCorners>, Reads<CellRows>, Reads<CellDescriptors>, Writes<Descriptors>>;

struct DescriptorPairs {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const SampleUses & a) { return (a.read<SelectedCounts>()->keypoints + 1) / 2; }
    static void run(const SampleUses & a, schedule::Unit unit) {
        const int keypoints = a.read<SelectedCounts>()->keypoints;
        const Corners * corners = a.read<KeypointCorners>();
        const int * cell_rows = a.read<CellRows>();
        const float * cell_descriptors = a.read<CellDescriptors>();
        _Float16 * descriptors = a.write<Descriptors>();
        const int item = unit.index;
        const int count = keypoints - 2 * item < 2 ? keypoints - 2 * item : 2;
        Vector<float> sums_of_corners[2 * 8];

        for (int p = 0; p < count; p++) {
            for (int k = 0; k < 8; k++) sums_of_corners[8 * p + k] = Vector<float>::zero();
            const Corners * entry = &corners[2 * item + p];
            for (int corner = 0; corner < 4; corner++) {
                if (entry->cells[corner] < 0) continue;
                const auto * cell =
                    vector::vectors(cell_descriptors + static_cast<size_t>(cell_rows[entry->cells[corner]]) * 256);
                const Vector<float> weight = Vector<float>::splat(entry->weights[corner]);
                for (int k = 0; k < 8; k++) sums_of_corners[8 * p + k] = sums_of_corners[8 * p + k] + cell[k] * weight;
            }
        }
        tile::l2_normalize_batch<8>(sums_of_corners, count);

        for (int p = 0; p < count; p++) {
            auto * out = vector::vectors(descriptors + static_cast<size_t>(2 * item + p) * 256);
            for (int k = 0; k < 4; k++) {
                out[k] = to_float16(sums_of_corners[8 * p + 2 * k], sums_of_corners[8 * p + 2 * k + 1]);
            }
        }
    }
};

using SampleSchedule = schedule::WorkerPipeline<SampleUses, DescriptorPairs>;

struct DescriptorCopy {
    static runtime::Status run(runtime::Session & session, const With<Reads<SelectedCounts>, Reads<Descriptors>> & a) {
        return copy_descriptors(session, a.features, a.descriptors, a.read<Descriptors>(),
                                a.read<SelectedCounts>()->keypoints, protocol::superpoint::kDescriptorDimensions);
    }
};

using PostprocessEntries = schedule::Sequence<
    schedule::Bound<cell_heatmap::Schedule, HeatmapOf, NativeLogits, Heatmap>,
    schedule::Bound<NmsSchedule<InitialMaximaUses, InitialMaximaLayout>, schedule::Value<GraphValues>, Heatmap, Maxima>,
    schedule::Bound<NmsSchedule<SuppressionUses, SuppressionLayout>, schedule::Value<GraphValues>, Heatmap, Maxima,
                    Suppressed, Pooled>,
    schedule::Bound<NmsSchedule<NewMaximaUses, NewMaximaLayout>, schedule::Value<GraphValues>, Suppressed, Pooled,
                    Maxima>,
    schedule::Bound<NmsSchedule<SuppressionUses, SuppressionLayout>, schedule::Value<GraphValues>, Heatmap, Maxima,
                    Suppressed, Pooled>,
    schedule::Bound<NmsSchedule<NewMaximaUses, NewMaximaLayout>, schedule::Value<GraphValues>, Suppressed, Pooled,
                    Maxima>,
    schedule::Bound<CandidateSchedule, schedule::Value<GraphValues>, Heatmap, Maxima, CandidateScores, CandidateIndices,
                    CandidateCounts, CandidateRows>,
    schedule::Serial<KeypointSelection>,
    schedule::Bound<CornerSchedule, schedule::Value<GraphValues>, SelectedCounts, Keypoints, KeypointCorners>,
    schedule::Serial<CellCompaction>,
    schedule::Bound<CompactSchedule, schedule::Value<GraphValues>, SelectedCounts, NativeDescriptorMap, RowCells,
                    CompactRows>,
    DescriptorRows, schedule::Bound<NormalizeSchedule, schedule::Value<GraphValues>, SelectedCounts, CellDescriptors>,
    schedule::Bound<SampleSchedule, schedule::Value<GraphValues>, SelectedCounts, KeypointCorners, CellRows,
                    CellDescriptors, Descriptors>,
    schedule::Serial<DescriptorCopy>>;

using StemEntry = schedule::Either<
    WideStem4Fits, schedule::Bound<WideStem4Schedule, StemBackbone, NativeImage, NativeMap2b>,
    schedule::Either<WideStemFits, schedule::Bound<WideStemSchedule, StemBackbone, NativeImage, NativeMap2b>,
                     schedule::Bound<StemSchedule, StemBackbone, NativeImage, NativeMap2b>>>;

using Stage3Entry =
    schedule::Either<Stage3RasterFits,
                     schedule::Bound<Stage3RasterSchedule, Stage3RasterBackbone, NativeMap2b, NativeMap3b>,
                     schedule::Bound<Stage3Schedule, Stage3Backbone, NativeMap2b, NativeMap3b>>;

using BackboneEntry =
    schedule::Either<FusedBackboneFits, schedule::Bound<FusedBackboneSchedule, Backbone, NativeImage, NativeMap3b>,
                     schedule::Sequence<StemEntry, Stage3Entry>>;

using SuperpointGraph =
    schedule::Graph<GraphValues, GraphLayout,
                    schedule::Sequence<BackboneEntry,
                                       schedule::Bound<Stage4HeadsSchedule, Stage4AndHeads, NativeMap3b,
                                                       NativeDescriptorMap, NativeLogits>,
                                       PostprocessEntries>>;
}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const int height = arguments.height;
    const int width = arguments.width;
    const int max_keypoints = arguments.max_keypoints;
    Features * features = feature_slot(session, arguments.slot);
    constexpr size_t kRowBytes = kCompactWidth * 256 * sizeof(float);
    constexpr size_t kMaxPixels = (SIZE_MAX - kRowBytes - schedule::kRegionAlignment) / (256 * sizeof(float) / 64);
    if (height % 8 != 0 || width % 8 != 0 || height < 16 || width < 16 || max_keypoints < 1 || features == nullptr ||
        arguments.image == nullptr || static_cast<size_t>(width) > kMaxPixels / height ||
        max_keypoints > INT_MAX / protocol::superpoint::kDescriptorDimensions) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> model =
        parts_in_model(session, arguments.references, protocol::superpoint::kReferences);
    if (!model) return std::unexpected(model.error());

    const runtime::Status status =
        prepare_features(features, max_keypoints, protocol::superpoint::kDescriptorDimensions, height, width);
    if (!status) return status;
    const GraphValues graph_values{*model,
                                   height,
                                   width,
                                   max_keypoints,
                                   arguments.threshold,
                                   arguments.image,
                                   features,
                                   arguments.keypoints,
                                   arguments.scores,
                                   arguments.descriptors,
                                   arguments.count};
    runtime::wake_thread_pool(session, 3, true);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv1aOutput), 2 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv1bOutput), 2 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv2aOutput), 2 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv2bOutput), 2 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv3aOutput), 4 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv3bOutput), 4 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv4aOutput), 4 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kConv4bOutput), 4 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kDetectorAndDescriptorAOutput), 16 * cnn_int8::kBiasBlockBytes);
    vector::prefetch_bytes(model->part<uint8_t>(tensor::kDetectorBOutput), 3 * cnn_int8::kBiasBlockBytes);
    runtime::invalidate_host_input(arguments.image, pixel_count(graph_values));
    const runtime::HmxHold hmx_hold(session);
    return SuperpointGraph::run(use, graph_values);
}

}
