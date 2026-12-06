#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/blocks.h"
#include "dsp/models/abot_recon/state.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/modules/segment_attention.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

namespace block_stat = protocol::block_stat;
namespace camera_part = protocol::abot_recon::camera_part;
namespace refiner_part = protocol::abot_recon::refiner_part;
namespace temporal_part = protocol::abot_recon::temporal_part;
namespace head_part = protocol::abot_recon::head_part;
namespace head_stat = protocol::abot_recon::head_stat;
namespace conv = kernels::convolution_fp16;
namespace vt = vision_transformer;
using protocol::abot_recon::kBlockReferences;
using protocol::abot_recon::kHeadBlocks;
using protocol::abot_recon::kPatchSize;
using protocol::abot_recon::kPointChannels;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;

constexpr int kPair = 4 * kDescriptor;
constexpr int kRefinerHeads = 8;
constexpr int kRefinerHeadDimensions = kDescriptor / kRefinerHeads;
constexpr int kPixels = kPatchSize * kPatchSize;
constexpr int kRowItemTokens = 16;
constexpr int kDenseItemRows = 16;
constexpr int kScoreItemTokens = 32;

constexpr int padded_columns(int channels) {
    return (channels * kPixels + 31) / 32 * 32;
}

constexpr vt::Geometry head_geometry(int patch_rows, int patch_columns) {
    return vt::frame_geometry(1, kRegisterTokens + patch_rows * patch_columns, patch_rows, patch_columns,
                              kRegisterTokens);
}

constexpr int kPlannedPatchRows = 20;
constexpr int kPlannedPatchColumns = 36;

struct HeadValues : vt::Geometry {
    const LayerWeights * blocks;
    LayerWeights head;
    const _Float16 * decoder_rows;
    runtime::StageTimer * timer;
    runtime::StageTimer * block_timer;
    int32_t * statistics;
};

template <class... Edges>
using Head = schedule::Placed<HeadValues, Edges...>;

struct HeadStart {
    static runtime::Status run(const HeadValues & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct HeadLap {
    static runtime::Status run(const HeadValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct InputProjection {
    static vt::ProjectionArguments of(const Head<Writes<vt::RowScales>, Writes<vt::Tokens<kHidden>>> & a) {
        const HeadValues & values = a;
        return {values.decoder_rows,
                nullptr,
                values.tokens,
                values.head.part<float>(head_part::kInputInverseScale),
                a.write<vt::RowScales>(),
                values.head.part<uint8_t>(head_part::kInputWeights),
                values.head.part<float>(head_part::kInputScales),
                values.head.part<float>(head_part::kInputBias),
                a.write<vt::Tokens<kHidden>>()};
    }
};

struct HeadBlocks {
    static constexpr int count(const HeadValues &) { return kHeadBlocks; }
};

struct HeadBlock {
    static vt::BlockValues of(const HeadValues & a, int block) {
        return {a, a.blocks[block], a.block_timer, a.statistics};
    }
};

struct HeadQkv {
    static vt::QkvArguments of(
        const schedule::Placed<vt::BlockValues, Reads<vt::Tokens<kHidden>>, Reads<vt::FrameRows>,
                               Reads<vt::FramePositions>, Writes<vt::RowScales>, Writes<vt::QueryTiles<kHidden>>,
                               Writes<vt::KeyTiles<kHidden>>, Writes<vt::ValueTiles<kHidden>>> & a) {
        const vt::BlockValues & values = a;
        return vt::block_qkv(values, a.read<vt::Tokens<kHidden>>(), a.read<vt::FrameRows>(), values.frame_layout_rows,
                             kBlockEpsilon, nullptr, vt::Rope{2, a.read<vt::FramePositions>(), {vt::kRopeTable.data()}},
                             a.write<vt::RowScales>(), a.write<vt::QueryTiles<kHidden>>(),
                             a.write<vt::KeyTiles<kHidden>>(), a.write<vt::ValueTiles<kHidden>>());
    }
};

using HeadBlockEntries =
    schedule::Sequence<schedule::Serial<vt::BlockStart>, schedule::Bound<vt::QkvSchedule<3, kHidden, false>, HeadQkv>,
                       schedule::Serial<vt::BlockLap<block_stat::kQkvMicroseconds>>,
                       FrameAttentionEntries<segment_attention::Unweighted>,
                       schedule::Serial<vt::BlockLap<block_stat::kAttentionMicroseconds>>,
                       schedule::Bound<vt::ProjectionSchedule<kHidden, kHidden, true>, vt::FrameProjection<kHidden>>,
                       schedule::Serial<vt::BlockLap<block_stat::kOutputMicroseconds>>, BlockMlpEntries>;

struct HeadRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kHidden * sizeof(_Float16);
    }
};

template <int kWidth>
struct HeadOutputRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kWidth * sizeof(_Float16);
    }
};

struct HalfArguments {
    const float * x;
    _Float16 * rows;
    int tokens;
};

struct HalfLayout {
    static const float * x(const HalfArguments & a) { return a.x; }
    static _Float16 * rows(const HalfArguments & a) { return a.rows; }
    static int tokens(const HalfArguments & a) { return a.tokens; }
};

template <class L, class A>
concept HalfRowsLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<_Float16 *>;
    { L::tokens(a) } -> std::convertible_to<int>;
};

template <class A, HalfRowsLayout<A> L>
struct HalfRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int first = unit.index * kRowItemTokens;
        const int end = first + kRowItemTokens < L::tokens(a) ? first + kRowItemTokens : L::tokens(a);
        for (int token = first; token < end; token++) {
            const auto * x = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
            auto * row = vector::vectors(L::rows(a) + static_cast<size_t>(token) * kHidden);
            for (int k = 0; k < kHidden / 64; k++) row[k] = to_float16(x[2 * k], x[2 * k + 1]);
        }
    }
};

struct HalfUnits {
    static int units(const HalfArguments & a) { return (a.tokens + kRowItemTokens - 1) / kRowItemTokens; }
};

using HalfSchedule =
    schedule::Pipeline<HalfArguments,
                       schedule::Chain<schedule::Stage<HalfRows<HalfArguments, HalfLayout>, schedule::OnWorkers<0>>>,
                       HalfUnits>;

struct HalfOf {
    static HalfArguments of(const Head<Reads<vt::Tokens<kHidden>>, Writes<HeadRows>> & a) {
        const HeadValues & values = a;
        return {a.read<vt::Tokens<kHidden>>(), a.write<HeadRows>(), values.tokens};
    }
};

template <int kWidth>
struct OutputOf {
    static fp16_maps::ConvolutionArguments<conv::ToRows<kWidth>> of(
        const Head<Reads<HeadRows>, Writes<HeadOutputRows<kWidth>>> & a) {
        const HeadValues & values = a;
        return {a.template read<HeadRows>(),
                1,
                values.tokens,
                1,
                values.tokens,
                values.head.part<uint8_t>(head_part::kOutputWeights),
                {a.template write<HeadOutputRows<kWidth>>(), nullptr, nullptr}};
    }
};

template <int kWidth>
using HeadDecoderEntries =
    schedule::Sequence<schedule::Serial<HeadStart>,
                       schedule::Bound<vt::ProjectionSchedule<kOutputWidth, kHidden, false>, InputProjection>,
                       schedule::Serial<HeadLap<head_stat::kProjectionsMicroseconds>>,
                       schedule::Repeat<HeadBlocks, schedule::With<HeadBlock, HeadBlockEntries>>,
                       schedule::Serial<HeadStart>, schedule::Bound<HalfSchedule, HalfOf>,
                       fp16_maps::ConvolutionEntries<conv::Shape<kHidden, 1, 1, 1, kWidth, 4, false, true>,
                                                     conv::ToRows<kWidth>, OutputOf<kWidth>>,
                       schedule::Serial<HeadLap<head_stat::kProjectionsMicroseconds>>>;

struct PredictionValues : HeadValues {
    float * out;
};

template <int kChannels>
struct PredictionRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.patch_rows) * g.patch_columns * padded_columns(kChannels) * sizeof(float);
    }
};

template <int kChannels>
struct PredictionOf {
    static fp16_maps::ConvolutionArguments<conv::ToF32Rows<padded_columns(kChannels)>> of(
        const Head<Reads<HeadOutputRows<kHidden>>, Writes<PredictionRows<kChannels>>> & a) {
        const HeadValues & values = a;
        const int patches = values.patch_rows * values.patch_columns;
        return {a.template read<HeadOutputRows<kHidden>>() + static_cast<size_t>(kRegisterTokens) * kHidden,
                1,
                patches,
                1,
                patches,
                values.head.part<uint8_t>(head_part::kPredictionWeights),
                {a.template write<PredictionRows<kChannels>>()}};
    }
};

struct PixelArguments {
    const float * prediction;
    float * out;
    int patch_rows;
    int patch_columns;
};

struct PixelLayout {
    static const float * prediction(const PixelArguments & a) { return a.prediction; }
    static float * out(const PixelArguments & a) { return a.out; }
    static int patch_columns(const PixelArguments & a) { return a.patch_columns; }
};

template <class L, class A>
concept PixelRowsLayout = requires(const A & a) {
    { L::prediction(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<float *>;
    { L::patch_columns(a) } -> std::convertible_to<int>;
};

template <class A, PixelRowsLayout<A> L, int kChannels>
struct WritePixels {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int patch_row = unit.index;
        const int patch_columns = L::patch_columns(a);
        const int width = patch_columns * kPatchSize;
        constexpr int kColumns = padded_columns(kChannels);
        for (int j = 0; j < patch_columns; j++) {
            const float * patch = L::prediction(a) + static_cast<size_t>(patch_row * patch_columns + j) * kColumns;
            for (int ky = 0; ky < kPatchSize; ky++) {
                const size_t first = static_cast<size_t>(patch_row * kPatchSize + ky) * width + j * kPatchSize;
                for (int kx = 0; kx < kPatchSize; kx++) {
                    const int pixel = ky * kPatchSize + kx;
                    if constexpr (kChannels == kPointChannels) {
                        const float log_depth = patch[2 * kPixels + pixel];
                        const float z = expf(log_depth < 10.0f ? log_depth : 10.0f);
                        float * point = L::out(a) + (first + kx) * kPointChannels;
                        point[0] = patch[pixel] * z;
                        point[1] = patch[kPixels + pixel] * z;
                        point[2] = z;
                    } else {
                        L::out(a)[first + kx] = 1.0f / (1.0f + expf(-patch[pixel]));
                    }
                }
            }
        }
    }
};

struct PixelUnits {
    static int units(const PixelArguments & a) { return a.patch_rows; }
};

template <int kChannels>
using PixelSchedule = schedule::Pipeline<
    PixelArguments,
    schedule::Chain<schedule::Stage<WritePixels<PixelArguments, PixelLayout, kChannels>, schedule::OnWorkers<0>>>,
    PixelUnits>;

template <int kChannels>
struct PixelsOf {
    static PixelArguments of(const schedule::Placed<PredictionValues, Reads<PredictionRows<kChannels>>> & a) {
        const PredictionValues & values = a;
        return {a.template read<PredictionRows<kChannels>>(), values.out, values.patch_rows, values.patch_columns};
    }
};

struct PointValues : vt::Geometry {
    const LayerWeights * blocks[2];
    LayerWeights heads[2];
    float * outputs[2];
    const _Float16 * decoder_rows;
    runtime::StageTimer * timer;
    runtime::StageTimer * block_timer;
    int32_t * statistics;
};

struct PointLayout {
    static constexpr PointValues planned() {
        PointValues a{};
        static_cast<vt::Geometry &>(a) = head_geometry(kPlannedPatchRows, kPlannedPatchColumns);
        return a;
    }
};

template <int kHead>
struct PointHeadOf {
    static PredictionValues of(const PointValues & a) {
        return {{a, a.blocks[kHead], a.heads[kHead], a.decoder_rows, a.timer, a.block_timer, a.statistics},
                a.outputs[kHead]};
    }
};

template <int kHead, int kChannels>
using PointHeadEntries = schedule::With<
    PointHeadOf<kHead>, HeadDecoderEntries<kHidden>, schedule::Serial<HeadStart>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHidden, 1, 1, 1, padded_columns(kChannels), 4, false, true>,
                                  conv::ToF32Rows<padded_columns(kChannels)>, PredictionOf<kChannels>>,
    schedule::Bound<PixelSchedule<kChannels>, PixelsOf<kChannels>>,
    schedule::Serial<HeadLap<head_stat::kPredictionMicroseconds>>>;

using PointGraph =
    schedule::Graph<PointValues, PointLayout,
                    schedule::Sequence<schedule::Serial<vt::FrameRowTables>, schedule::Serial<FramePositionTable>,
                                       PointHeadEntries<0, kPointChannels>, PointHeadEntries<1, 1>>>;

struct CameraValues : HeadValues {
    LayerWeights camera;
    LayerWeights refiner;
    LayerWeights temporal;
    CameraState * state;
    float * pose;
};

template <class... Edges>
using Camera = schedule::Placed<CameraValues, Edges...>;

struct CameraLayout {
    static constexpr CameraValues planned() {
        CameraValues a{};
        static_cast<vt::Geometry &>(a) = head_geometry(kPlannedPatchRows, kPlannedPatchColumns);
        return a;
    }
};

struct CameraTokens : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kCameraWidth * sizeof(float);
    }
};

struct NormalizedInput : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kPair;
};
struct MlpHidden : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Described : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Descriptor : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct TokenMean : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kCameraWidth;
};
struct Pose : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = protocol::abot_recon::kPoseValues;
};
struct PairFeatures : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kPair;
};
struct PoseHidden : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct DescriptorFeature : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct FramePair : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kPair;
};
struct Query : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct QueryProjection : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct KeyQueries : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kRefinerHeads) * kDescriptor;
};
struct ScoreConstants : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 2 * kRefinerHeads;
};
struct Scores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(kRefinerHeads) * 2 * g.patch_rows * g.patch_columns * sizeof(float);
    }
};
struct RoleWeights : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 2 * kRefinerHeads;
};
struct WeightedSums : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kRefinerHeads) * kDescriptor;
};
struct HeadOutputs : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Attended : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct FuseInput : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 2 * kDescriptor;
};
struct Fused : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Residual : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 3;
};

struct FloatArguments {
    const _Float16 * rows;
    float * out;
    int tokens;
};

struct FloatLayout {
    static const _Float16 * rows(const FloatArguments & a) { return a.rows; }
    static float * out(const FloatArguments & a) { return a.out; }
    static int tokens(const FloatArguments & a) { return a.tokens; }
};

template <class L, class A>
concept FloatRowsLayout = requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const _Float16 *>;
    { L::out(a) } -> std::convertible_to<float *>;
    { L::tokens(a) } -> std::convertible_to<int>;
};

template <class A, FloatRowsLayout<A> L>
struct FloatRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int first = unit.index * kRowItemTokens;
        const int end = first + kRowItemTokens < L::tokens(a) ? first + kRowItemTokens : L::tokens(a);
        for (size_t i = static_cast<size_t>(first) * kCameraWidth; i < static_cast<size_t>(end) * kCameraWidth;
             i += 64) {
            const vector::VectorPair<float> values = to_float32(vector::load(L::rows(a) + i));
            vector::store(L::out(a) + i, values.low());
            vector::store(L::out(a) + i + 32, values.high());
        }
    }
};

struct FloatUnits {
    static int units(const FloatArguments & a) { return (a.tokens + kRowItemTokens - 1) / kRowItemTokens; }
};

using FloatSchedule =
    schedule::Pipeline<FloatArguments,
                       schedule::Chain<schedule::Stage<FloatRows<FloatArguments, FloatLayout>, schedule::OnWorkers<0>>>,
                       FloatUnits>;

struct CameraTokensOf {
    static FloatArguments of(const Camera<Reads<HeadOutputRows<kCameraWidth>>, Writes<CameraTokens>> & a) {
        const CameraValues & values = a;
        return {a.read<HeadOutputRows<kCameraWidth>>(), a.write<CameraTokens>(), values.tokens};
    }
};

struct DenseArguments {
    const float * weights;
    const float * bias;
    const float * x;
    float * y;
    int in;
    int out;
    bool relu;
};

struct DenseLayout {
    static const float * weights(const DenseArguments & a) { return a.weights; }
    static const float * bias(const DenseArguments & a) { return a.bias; }
    static const float * x(const DenseArguments & a) { return a.x; }
    static float * y(const DenseArguments & a) { return a.y; }
    static int in(const DenseArguments & a) { return a.in; }
    static int out(const DenseArguments & a) { return a.out; }
    static bool relu(const DenseArguments & a) { return a.relu; }
};

template <class L, class A>
concept DenseRowsLayout = requires(const A & a) {
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::y(a) } -> std::convertible_to<float *>;
    { L::in(a) } -> std::convertible_to<int>;
    { L::out(a) } -> std::convertible_to<int>;
    { L::relu(a) } -> std::convertible_to<bool>;
};

template <class A, DenseRowsLayout<A> L>
struct DenseRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const auto * x = vector::vectors(L::x(a));
        const int vectors = L::in(a) / 32;
        const int end = (unit.index + 1) * kDenseItemRows < L::out(a) ? (unit.index + 1) * kDenseItemRows : L::out(a);
        for (int o = unit.index * kDenseItemRows; o < end; o++) {
            const auto * row = vector::vectors(L::weights(a) + static_cast<size_t>(o) * L::in(a));
            Vector<float> first = Vector<float>::zero();
            Vector<float> second = Vector<float>::zero();
            for (int k = 0; k + 1 < vectors; k += 2) {
                first = first + row[k] * x[k];
                second = second + row[k + 1] * x[k + 1];
            }
            if (vectors % 2 != 0) first = first + row[vectors - 1] * x[vectors - 1];
            const float sum = vector::horizontal_sum(first + second) + L::bias(a)[o];
            L::y(a)[o] = L::relu(a) && sum < 0.0f ? 0.0f : sum;
        }
    }
};

struct DenseUnits {
    static int units(const DenseArguments & a) { return (a.out + kDenseItemRows - 1) / kDenseItemRows; }
};

using DenseSchedule =
    schedule::Pipeline<DenseArguments,
                       schedule::Chain<schedule::Stage<DenseRows<DenseArguments, DenseLayout>, schedule::OnWorkers<0>>>,
                       DenseUnits>;

struct CameraWeights {
    static const LayerWeights & layer(const CameraValues & a) { return a.camera; }
};
struct RefinerWeights {
    static const LayerWeights & layer(const CameraValues & a) { return a.refiner; }
};
struct TemporalWeights {
    static const LayerWeights & layer(const CameraValues & a) { return a.temporal; }
};

template <class W, int kWeights, int kBias, class In, class Out, int kIn, int kOut, bool kRelu>
struct DenseOf {
    static DenseArguments of(const Camera<Reads<In>, Writes<Out>> & a) {
        const LayerWeights & layer = W::layer(a);
        return {layer.part<float>(kWeights),
                layer.part<float>(kBias),
                a.template read<In>(),
                a.template write<Out>(),
                kIn,
                kOut,
                kRelu};
    }
};

template <class W, int kFirst>
void normalize_input(const CameraValues & values, const float * x, int n, float * y) {
    const LayerWeights & layer = W::layer(values);
    tile::layer_norm_row(vector::vectors(x), vector::vectors(y), vector::vectors(layer.part<float>(kFirst)),
                         vector::vectors(layer.part<float>(kFirst + 1)), 1e-5f, n / 32);
}

template <class W, int kFirst, class In, int kIn>
struct Normalize {
    static runtime::Status run(const Camera<Reads<In>, Writes<NormalizedInput>> & a) {
        normalize_input<W, kFirst>(a, a.template read<In>(), kIn, a.template write<NormalizedInput>());
        return {};
    }
};

template <class W, int kFirst, class Out, int kIn>
using MlpRows = schedule::Sequence<
    schedule::Bound<DenseSchedule,
                    DenseOf<W, kFirst + 2, kFirst + 3, NormalizedInput, MlpHidden, kIn, kDescriptor, true>>,
    schedule::Bound<DenseSchedule, DenseOf<W, kFirst + 4, kFirst + 5, MlpHidden, Out, kDescriptor, kDescriptor, true>>>;

template <class W, int kFirst, class In, class Out, int kIn>
using NormMlpEntries =
    schedule::Sequence<schedule::Serial<Normalize<W, kFirst, In, kIn>>, MlpRows<W, kFirst, Out, kIn>>;

struct ClearDescriptor {
    static runtime::Status run(const Camera<Writes<Descriptor>> & a) {
        memset(a.write<Descriptor>(), 0, kDescriptor * sizeof(float));
        return {};
    }
};

struct RegisterValues : CameraValues {
    int token;
};

struct Registers {
    static constexpr int count(const CameraValues &) { return kRegisterTokens; }
};

struct RegisterOf {
    static RegisterValues of(const CameraValues & a, int token) { return {a, token}; }
};

struct NormalizeRegister {
    static runtime::Status run(
        const schedule::Placed<RegisterValues, Reads<CameraTokens>, Writes<NormalizedInput>> & a) {
        const RegisterValues & values = a;
        normalize_input<CameraWeights, camera_part::kDescriptorNormGamma>(
            values, a.read<CameraTokens>() + static_cast<size_t>(values.token) * kCameraWidth, kCameraWidth,
            a.write<NormalizedInput>());
        return {};
    }
};

struct AddDescribed {
    static runtime::Status run(const Camera<Reads<Described>, Updates<Descriptor>> & a) {
        const float * described = a.read<Described>();
        float * descriptor = a.write<Descriptor>();
        for (int i = 0; i < kDescriptor; i++) descriptor[i] += described[i];
        return {};
    }
};

struct AverageDescriptor {
    static runtime::Status run(const Camera<Updates<Descriptor>> & a) {
        float * descriptor = a.write<Descriptor>();
        for (int i = 0; i < kDescriptor; i++) descriptor[i] /= static_cast<float>(kRegisterTokens);
        return {};
    }
};

struct MeanArguments {
    const float * tokens;
    int patches;
    float * mean;
};

struct MeanLayout {
    static const float * tokens(const MeanArguments & a) { return a.tokens; }
    static int patches(const MeanArguments & a) { return a.patches; }
    static float * mean(const MeanArguments & a) { return a.mean; }
};

template <class L, class A>
concept ColumnMeanLayout = requires(const A & a) {
    { L::tokens(a) } -> std::convertible_to<const float *>;
    { L::patches(a) } -> std::convertible_to<int>;
    { L::mean(a) } -> std::convertible_to<float *>;
};

template <class A, ColumnMeanLayout<A> L>
struct ColumnMeans {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int patches = L::patches(a);
        Vector<float> first = Vector<float>::zero();
        Vector<float> second = Vector<float>::zero();
        const float * column = L::tokens(a) + 32 * unit.index;
        int j = 0;
        for (; j + 1 < patches; j += 2) {
            first = first + vector::load(column + static_cast<size_t>(j) * kCameraWidth);
            second = second + vector::load(column + static_cast<size_t>(j + 1) * kCameraWidth);
        }
        if (j < patches) first = first + vector::load(column + static_cast<size_t>(j) * kCameraWidth);
        vector::store(L::mean(a) + 32 * unit.index, (first + second) * (1.0f / static_cast<float>(patches)));
    }
};

struct MeanUnits {
    static int units(const MeanArguments &) { return kCameraWidth / 32; }
};

using MeanSchedule =
    schedule::Pipeline<MeanArguments,
                       schedule::Chain<schedule::Stage<ColumnMeans<MeanArguments, MeanLayout>, schedule::OnWorkers<0>>>,
                       MeanUnits>;

struct MeanOf {
    static MeanArguments of(const Camera<Reads<CameraTokens>, Writes<TokenMean>> & a) {
        const CameraValues & values = a;
        return {a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth,
                values.patch_rows * values.patch_columns, a.write<TokenMean>()};
    }
};

void pair_features(const float * a, const float * b, int n, float * out) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i];
        out[n + i] = b[i];
        out[2 * n + i] = b[i] - a[i];
        out[3 * n + i] = b[i] * a[i];
    }
}

struct Seen {
    static bool usable(const CameraValues & a) { return a.state->frames > 0; }
};

struct IdentityPose {
    static runtime::Status run(const Camera<Writes<Pose>> & a) {
        constexpr float kIdentity[protocol::abot_recon::kPoseValues] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        memcpy(a.write<Pose>(), kIdentity, sizeof(kIdentity));
        return {};
    }
};

struct DescriptorPairs {
    static runtime::Status run(const Camera<Reads<Descriptor>, Writes<PairFeatures>> & a) {
        const CameraValues & values = a;
        pair_features(values.state->previous_descriptor, a.read<Descriptor>(), kDescriptor, a.write<PairFeatures>());
        return {};
    }
};

struct MeanPairs {
    static runtime::Status run(const Camera<Reads<TokenMean>, Writes<FramePair>> & a) {
        const CameraValues & values = a;
        pair_features(values.state->previous_mean, a.read<TokenMean>(), kCameraWidth, a.write<FramePair>());
        return {};
    }
};

struct KeyQueryRows {
    static runtime::Status run(const Camera<Reads<QueryProjection>, Writes<KeyQueries>, Writes<ScoreConstants>> & a) {
        const CameraValues & values = a;
        const float * q = a.read<QueryProjection>();
        float * key_queries = a.write<KeyQueries>();
        float * constants = a.write<ScoreConstants>();
        const float * keys = values.refiner.part<float>(refiner_part::kAttentionKeys);
        const float * key_bias = values.refiner.part<float>(refiner_part::kAttentionKeyBias);
        for (int h = 0; h < kRefinerHeads; h++) {
            auto * u = vector::vectors(key_queries + h * kDescriptor);
            for (int k = 0; k < kDescriptor / 32; k++) u[k] = Vector<float>::zero();
            for (int d = 0; d < kRefinerHeadDimensions; d++) {
                const int row = h * kRefinerHeadDimensions + d;
                const auto * key_row = vector::vectors(keys + static_cast<size_t>(row) * kDescriptor);
                for (int k = 0; k < kDescriptor / 32; k++) u[k] = u[k] + key_row[k] * q[row];
            }
            for (int role = 0; role < 2; role++) {
                float c = 0.0f;
                for (int d = 0; d < kRefinerHeadDimensions; d++) {
                    const int row = h * kRefinerHeadDimensions + d;
                    c += q[row] * key_bias[role * kDescriptor + row];
                }
                constants[2 * h + role] = c;
            }
        }
        return {};
    }
};

struct ScoreArguments {
    const float * previous_tokens;
    const float * current_tokens;
    int patches;
    const float * key_queries;
    const float * constants;
    float * scores;
};

struct ScoreLayout {
    static const float * tokens(const ScoreArguments & a, int role) {
        return role == 0 ? a.previous_tokens : a.current_tokens;
    }
    static int patches(const ScoreArguments & a) { return a.patches; }
    static const float * key_queries(const ScoreArguments & a) { return a.key_queries; }
    static const float * constants(const ScoreArguments & a) { return a.constants; }
    static float * scores(const ScoreArguments & a) { return a.scores; }
};

template <class L, class A>
concept TokenScoresLayout = requires(const A & a, int role) {
    { L::tokens(a, role) } -> std::convertible_to<const float *>;
    { L::patches(a) } -> std::convertible_to<int>;
    { L::key_queries(a) } -> std::convertible_to<const float *>;
    { L::constants(a) } -> std::convertible_to<const float *>;
    { L::scores(a) } -> std::convertible_to<float *>;
};

template <class A, TokenScoresLayout<A> L>
struct TokenScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int patches = L::patches(a);
        const int tokens = 2 * patches;
        const int end = (unit.index + 1) * kScoreItemTokens < tokens ? (unit.index + 1) * kScoreItemTokens : tokens;
        for (int j = unit.index * kScoreItemTokens; j < end; j++) {
            const int role = j < patches ? 0 : 1;
            const auto * t =
                vector::vectors(L::tokens(a, role) + static_cast<size_t>(j - role * patches) * kDescriptor);
            for (int h = 0; h < kRefinerHeads; h++) {
                const auto * u = vector::vectors(L::key_queries(a) + h * kDescriptor);
                Vector<float> first = Vector<float>::zero();
                Vector<float> second = Vector<float>::zero();
                for (int k = 0; k < kDescriptor / 32; k += 2) {
                    first = first + u[k] * t[k];
                    second = second + u[k + 1] * t[k + 1];
                }
                L::scores(a)[h * tokens + j] =
                    (vector::horizontal_sum(first + second) + L::constants(a)[2 * h + role]) * 0.125f;
            }
        }
    }
};

struct ScoreUnits {
    static int units(const ScoreArguments & a) { return (2 * a.patches + kScoreItemTokens - 1) / kScoreItemTokens; }
};

using ScoreSchedule = schedule::Pipeline<
    ScoreArguments, schedule::Chain<schedule::Stage<TokenScores<ScoreArguments, ScoreLayout>, schedule::OnWorkers<0>>>,
    ScoreUnits>;

struct SumArguments {
    const float * previous_tokens;
    const float * current_tokens;
    int patches;
    const float * scores;
    float * sums;
};

struct SumLayout {
    static const float * tokens(const SumArguments & a, int role) {
        return role == 0 ? a.previous_tokens : a.current_tokens;
    }
    static int patches(const SumArguments & a) { return a.patches; }
    static const float * scores(const SumArguments & a) { return a.scores; }
    static float * sums(const SumArguments & a) { return a.sums; }
};

template <class L, class A>
concept WeightedSumsLayout = requires(const A & a, int role) {
    { L::tokens(a, role) } -> std::convertible_to<const float *>;
    { L::patches(a) } -> std::convertible_to<int>;
    { L::scores(a) } -> std::convertible_to<const float *>;
    { L::sums(a) } -> std::convertible_to<float *>;
};

template <class A, WeightedSumsLayout<A> L>
struct WeightedTokens {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int h = unit.index / (kDescriptor / 32);
        const int v = unit.index % (kDescriptor / 32);
        const int patches = L::patches(a);
        const float * p = L::scores(a) + h * 2 * patches;
        Vector<float> first = Vector<float>::zero();
        Vector<float> second = Vector<float>::zero();
        for (int role = 0; role < 2; role++) {
            const float * t = L::tokens(a, role) + 32 * v;
            const float * weights = p + role * patches;
            int j = 0;
            for (; j + 1 < patches; j += 2) {
                first = first + vector::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
                second = second + vector::load(t + static_cast<size_t>(j + 1) * kDescriptor) * weights[j + 1];
            }
            if (j < patches) first = first + vector::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
        }
        vector::store(L::sums(a) + h * kDescriptor + 32 * v, first + second);
    }
};

struct SumUnits {
    static int units(const SumArguments &) { return kRefinerHeads * (kDescriptor / 32); }
};

using SumSchedule = schedule::Pipeline<
    SumArguments, schedule::Chain<schedule::Stage<WeightedTokens<SumArguments, SumLayout>, schedule::OnWorkers<0>>>,
    SumUnits>;

struct ScoresOf {
    static ScoreArguments of(
        const Camera<Reads<CameraTokens>, Reads<KeyQueries>, Reads<ScoreConstants>, Writes<Scores>> & a) {
        const CameraValues & values = a;
        return {values.state->previous_tokens.get(),
                a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth,
                values.patch_rows * values.patch_columns,
                a.read<KeyQueries>(),
                a.read<ScoreConstants>(),
                a.write<Scores>()};
    }
};

struct SumsOf {
    static SumArguments of(const Camera<Reads<CameraTokens>, Reads<Scores>, Writes<WeightedSums>> & a) {
        const CameraValues & values = a;
        return {values.state->previous_tokens.get(),
                a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth,
                values.patch_rows * values.patch_columns, a.read<Scores>(), a.write<WeightedSums>()};
    }
};

struct ScoreSoftmax {
    static runtime::Status run(const Camera<Updates<Scores>, Writes<RoleWeights>> & a) {
        const CameraValues & values = a;
        const int patches = values.patch_rows * values.patch_columns;
        const int tokens = 2 * patches;
        float * role_weights = a.write<RoleWeights>();
        for (int h = 0; h < kRefinerHeads; h++) {
            float * p = a.write<Scores>() + static_cast<size_t>(h) * tokens;
            float maximum = p[0];
            for (int j = 1; j < tokens; j++) maximum = p[j] > maximum ? p[j] : maximum;
            double total = 0.0;
            for (int j = 0; j < tokens; j++) {
                p[j] = expf(p[j] - maximum);
                total += p[j];
            }
            const auto inverse = static_cast<float>(1.0 / total);
            double roles[2] = {0.0, 0.0};
            for (int j = 0; j < tokens; j++) {
                p[j] *= inverse;
                roles[j < patches ? 0 : 1] += p[j];
            }
            role_weights[2 * h] = static_cast<float>(roles[0]);
            role_weights[2 * h + 1] = static_cast<float>(roles[1]);
        }
        return {};
    }
};

struct HeadValueRows {
    static runtime::Status run(const Camera<Reads<WeightedSums>, Reads<RoleWeights>, Writes<HeadOutputs>> & a) {
        const CameraValues & values = a;
        const float * sums = a.read<WeightedSums>();
        const float * role_weights = a.read<RoleWeights>();
        float * heads_out = a.write<HeadOutputs>();
        const float * value_weights = values.refiner.part<float>(refiner_part::kAttentionValues);
        const float * value_bias = values.refiner.part<float>(refiner_part::kAttentionValueBias);
        for (int h = 0; h < kRefinerHeads; h++) {
            const auto * sum = vector::vectors(sums + h * kDescriptor);
            for (int d = 0; d < kRefinerHeadDimensions; d++) {
                const int row = h * kRefinerHeadDimensions + d;
                const auto * value_row = vector::vectors(value_weights + static_cast<size_t>(row) * kDescriptor);
                Vector<float> s = Vector<float>::zero();
                for (int k = 0; k < kDescriptor / 32; k++) s = s + value_row[k] * sum[k];
                heads_out[row] = vector::horizontal_sum(s) + role_weights[2 * h] * value_bias[row] +
                                 role_weights[2 * h + 1] * value_bias[kDescriptor + row];
            }
        }
        return {};
    }
};

struct FuseInputs {
    static runtime::Status run(
        const Camera<Reads<DescriptorFeature>, Reads<Query>, Reads<Attended>, Writes<FuseInput>> & a) {
        const CameraValues & values = a;
        const float * query = a.read<Query>();
        const float * attended = a.read<Attended>();
        float * fuse_input = a.write<FuseInput>();
        memcpy(fuse_input, a.read<DescriptorFeature>(), kDescriptor * sizeof(float));
        alignas(128) float residual[kDescriptor];
        for (int i = 0; i < kDescriptor; i++) residual[i] = attended[i] + query[i];
        tile::layer_norm_row(vector::vectors(residual), vector::vectors(fuse_input + kDescriptor),
                             vector::vectors(values.refiner.part<float>(refiner_part::kFrameNormGamma)),
                             vector::vectors(values.refiner.part<float>(refiner_part::kFrameNormBeta)), 1e-5f,
                             kDescriptor / 32);
        return {};
    }
};

struct TemporalResidual {
    static runtime::Status run(const Camera<Reads<Fused>, Writes<Residual>> & a) {
        const CameraValues & values = a;
        CameraState & camera = *values.state;
        const int fused_count = camera.frames;
        memcpy(camera.features[(fused_count - 1) % kRefinerTaps], a.read<Fused>(), kDescriptor * sizeof(float));
        const LayerWeights & temporal = values.temporal;
        const float * age_embedding = temporal.part<float>(temporal_part::kAgeEmbedding);
        const float * convolution = temporal.part<float>(temporal_part::kConvolutionWeights);
        const float * gate = temporal.part<float>(temporal_part::kGateWeights);
        const float * convolution_bias = temporal.part<float>(temporal_part::kConvolutionBias);
        const float * gate_bias = temporal.part<float>(temporal_part::kGateBias);
        alignas(128) float hidden[kDescriptor];
        for (int c = 0; c < kDescriptor; c++) {
            float s = convolution_bias[c];
            float g = gate_bias[c];
            for (int tap = 0; tap < kRefinerTaps; tap++) {
                const int age = kRefinerTaps - 1 - tap;
                if (age >= fused_count) continue;
                const float value = camera.features[(fused_count - 1 - age) % kRefinerTaps][c] +
                                    age_embedding[static_cast<size_t>(age) * kDescriptor + c];
                s += convolution[c * kRefinerTaps + tap] * value;
                g += gate[c * kRefinerTaps + tap] * value;
            }
            hidden[c] = s / (1.0f + expf(-g));
        }
        const float * out = temporal.part<float>(temporal_part::kResidualWeights);
        const float * out_bias = temporal.part<float>(temporal_part::kResidualBias);
        float * residual = a.write<Residual>();
        for (int i = 0; i < 3; i++) {
            float s = out_bias[i];
            for (int c = 0; c < kDescriptor; c++) s += out[i * kDescriptor + c] * hidden[c];
            residual[i] = protocol::abot_recon::kRefinerMaximumRadians * tanhf(s);
        }
        return {};
    }
};

void rotation_from_vector(const float * r, float * R) {
    constexpr float kEpsilon2 = 1e-16f;
    const float theta2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const float theta = sqrtf(theta2 > kEpsilon2 ? theta2 : kEpsilon2);
    const float theta4 = theta2 * theta2;
    const bool small = theta2 < kEpsilon2;
    const float a = small ? 1.0f - theta2 / 6.0f + theta4 / 120.0f : sinf(theta) / theta;
    const float b = small ? 0.5f - theta2 / 24.0f + theta4 / 720.0f : (1.0f - cosf(theta)) / (theta > 0 ? theta2 : 1);
    const float K[9] = {0, -r[2], r[1], r[2], 0, -r[0], -r[1], r[0], 0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float k2 = 0.0f;
            for (int m = 0; m < 3; m++) k2 += K[3 * i + m] * K[3 * m + j];
            R[3 * i + j] = (i == j ? 1.0f : 0.0f) + a * K[3 * i + j] + b * k2;
        }
    }
}

void rotation_from_quaternion(const float * q, float * R) {
    const float norm = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const float scale = 1.0f / (norm > 1e-8f ? norm : 1e-8f);
    const float i = q[0] * scale;
    const float j = q[1] * scale;
    const float k = q[2] * scale;
    const float real = q[3] * scale;
    const float squared = i * i + j * j + k * k + real * real;
    const float two_s = 2.0f / (squared > 1e-8f ? squared : 1e-8f);
    const float values[9] = {1 - two_s * (j * j + k * k), two_s * (i * j - k * real),  two_s * (i * k + j * real),
                             two_s * (i * j + k * real),  1 - two_s * (i * i + k * k), two_s * (j * k - i * real),
                             two_s * (i * k - j * real),  two_s * (j * k + i * real),  1 - two_s * (i * i + j * j)};
    memcpy(R, values, sizeof(values));
}

struct ComposePose {
    static runtime::Status run(const Camera<Reads<PoseHidden>, Reads<Residual>, Writes<Pose>> & a) {
        const CameraValues & values = a;
        const float * hidden = a.read<PoseHidden>();
        float translation[3];
        float quaternion[4];
        for (int i = 0; i < 3; i++) {
            float t = values.camera.part<float>(camera_part::kTranslationBias)[i];
            for (int c = 0; c < kDescriptor; c++) {
                t += values.camera.part<float>(camera_part::kTranslationWeights)[i * kDescriptor + c] * hidden[c];
            }
            translation[i] = t;
        }
        for (int i = 0; i < 4; i++) {
            float q = values.camera.part<float>(camera_part::kQuaternionBias)[i];
            for (int c = 0; c < kDescriptor; c++) {
                q += values.camera.part<float>(camera_part::kQuaternionWeights)[i * kDescriptor + c] * hidden[c];
            }
            quaternion[i] = q;
        }
        float raw[9];
        float correction[9];
        rotation_from_quaternion(quaternion, raw);
        rotation_from_vector(a.read<Residual>(), correction);
        float * pose = a.write<Pose>();
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float r = 0.0f;
                for (int m = 0; m < 3; m++) r += raw[3 * i + m] * correction[3 * m + j];
                pose[4 * i + j] = r;
            }
            pose[4 * i + 3] = translation[i];
        }
        return {};
    }
};

struct FinishCamera {
    static runtime::Status run(
        runtime::Session & session,
        const Camera<Reads<Pose>, Reads<Descriptor>, Reads<TokenMean>, Reads<CameraTokens>> & a) {
        const CameraValues & values = a;
        CameraState & camera = *values.state;
        camera.frames++;
        memcpy(values.pose, a.read<Pose>(), protocol::abot_recon::kPoseValues * sizeof(float));
        memcpy(camera.previous_descriptor, a.read<Descriptor>(), sizeof(camera.previous_descriptor));
        memcpy(camera.previous_mean, a.read<TokenMean>(), sizeof(camera.previous_mean));
        return runtime::copy_memory(
            session, camera.previous_tokens.get(),
            a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth,
            static_cast<size_t>(values.patch_rows) * values.patch_columns * kCameraWidth * sizeof(float));
    }
};

using RefinerEntries = schedule::Sequence<
    NormMlpEntries<RefinerWeights, refiner_part::kDescriptorNormGamma, PairFeatures, DescriptorFeature, kPair>,
    schedule::Serial<MeanPairs>, NormMlpEntries<RefinerWeights, refiner_part::kQueryNormGamma, FramePair, Query, kPair>,
    schedule::Bound<DenseSchedule,
                    DenseOf<RefinerWeights, refiner_part::kAttentionQueryWeights, refiner_part::kAttentionQueryBias,
                            Query, QueryProjection, kDescriptor, kDescriptor, false>>,
    schedule::Serial<KeyQueryRows>, schedule::Bound<ScoreSchedule, ScoresOf>, schedule::Serial<ScoreSoftmax>,
    schedule::Bound<SumSchedule, SumsOf>, schedule::Serial<HeadValueRows>,
    schedule::Bound<DenseSchedule,
                    DenseOf<RefinerWeights, refiner_part::kAttentionOutputWeights, refiner_part::kAttentionOutputBias,
                            HeadOutputs, Attended, kDescriptor, kDescriptor, false>>,
    schedule::Serial<FuseInputs>,
    NormMlpEntries<TemporalWeights, temporal_part::kFuseNormGamma, FuseInput, Fused, 2 * kDescriptor>,
    schedule::Serial<TemporalResidual>>;

using PoseEntries = schedule::Sequence<
    schedule::Serial<DescriptorPairs>,
    schedule::Bound<DenseSchedule, DenseOf<CameraWeights, camera_part::kPairWeights1, camera_part::kPairBias1,
                                           PairFeatures, MlpHidden, kPair, kDescriptor, true>>,
    schedule::Bound<DenseSchedule, DenseOf<CameraWeights, camera_part::kPairWeights2, camera_part::kPairBias2,
                                           MlpHidden, PoseHidden, kDescriptor, kDescriptor, true>>,
    RefinerEntries, schedule::Serial<ComposePose>>;

using CameraGraph = schedule::Graph<
    CameraValues, CameraLayout,
    schedule::Sequence<
        schedule::Serial<vt::FrameRowTables>, schedule::Serial<FramePositionTable>, HeadDecoderEntries<kCameraWidth>,
        schedule::Serial<HeadStart>, schedule::Bound<FloatSchedule, CameraTokensOf>, schedule::Serial<ClearDescriptor>,
        schedule::Repeat<Registers, schedule::With<RegisterOf, schedule::Serial<NormalizeRegister>,
                                                   MlpRows<CameraWeights, camera_part::kDescriptorNormGamma, Described,
                                                           kCameraWidth>,
                                                   schedule::Serial<AddDescribed>>>,
        schedule::Serial<AverageDescriptor>, schedule::Bound<MeanSchedule, MeanOf>,
        schedule::Either<Seen, PoseEntries, schedule::Serial<IdentityPose>>, schedule::Serial<FinishCamera>,
        schedule::Serial<HeadLap<head_stat::kPredictionMicroseconds>>>>;

runtime::Status head_layers(runtime::Session & session, const int32_t * references, LayerWeights * blocks,
                            LayerWeights & head) {
    for (int block = 0; block < kHeadBlocks; block++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, references + block * kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        blocks[block] = *layer;
    }
    const runtime::Result<LayerWeights> parts = layer_in_model(session, references + kHeadBlocks * kBlockReferences);
    if (!parts) return std::unexpected(parts.error());
    head = *parts;
    return {};
}

template <class S>
runtime::Status segments_fit(const vt::Geometry & g) {
    return segment_attention::plan_status<S>(segment_attention::plan_of<S>(S::values(g)));
}
}

runtime::Status run_point_head(runtime::Session & session, const PointHeadArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int pixels = state->patches * kPixels;
    if (!state->output_ready || a.point_values != pixels * kPointChannels || a.confidence_values != pixels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights blocks[2][kHeadBlocks];
    PointValues values{};
    static_cast<vt::Geometry &>(values) = head_geometry(state->patch_rows, state->patch_columns);
    if (const runtime::Status fit = segments_fit<FrameSegments<segment_attention::Unweighted>>(values); !fit) {
        return fit;
    }
    const int32_t * references[2] = {a.point, a.confidence};
    for (int head = 0; head < 2; head++) {
        const runtime::Status resolved = head_layers(session, references[head], blocks[head], values.heads[head]);
        if (!resolved) return resolved;
        values.blocks[head] = blocks[head];
    }
    runtime::StageTimer call_timer(a.statistics);
    runtime::StageTimer timer(a.statistics);
    runtime::StageTimer block_timer(a.statistics);
    values.outputs[0] = a.points;
    values.outputs[1] = a.confidence_out;
    values.decoder_rows = state->output.get();
    values.timer = &timer;
    values.block_timer = &block_timer;
    values.statistics = a.statistics;
    const runtime::Status status = PointGraph::run(use, values);
    if (!status) return status;
    call_timer.lap(head_stat::kTotalMicroseconds);
    return {};
}

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int frame = state->frames_seen - 1;
    if (!state->output_ready || state->camera.frames != frame) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> camera = layer_in_model(session, a.head);
    const runtime::Result<LayerWeights> refiner =
        layer_in_model(session, a.head + protocol::blob_references(camera_part::kCount));
    const runtime::Result<LayerWeights> temporal =
        layer_in_model(session, a.head + protocol::blob_references(camera_part::kCount) +
                                    protocol::blob_references(refiner_part::kCount));
    if (!camera || !refiner || !temporal) return std::unexpected(runtime::Error::kBadParameter);
    LayerWeights blocks[kHeadBlocks];
    CameraValues values{};
    static_cast<vt::Geometry &>(values) = head_geometry(state->patch_rows, state->patch_columns);
    if (const runtime::Status fit = segments_fit<FrameSegments<segment_attention::Unweighted>>(values); !fit) {
        return fit;
    }
    const runtime::Status resolved = head_layers(session, a.decoder, blocks, values.head);
    if (!resolved) return resolved;
    runtime::StageTimer call_timer(a.statistics);
    runtime::StageTimer timer(a.statistics);
    runtime::StageTimer block_timer(a.statistics);
    values.blocks = blocks;
    values.decoder_rows = state->output.get();
    values.timer = &timer;
    values.block_timer = &block_timer;
    values.statistics = a.statistics;
    values.camera = *camera;
    values.refiner = *refiner;
    values.temporal = *temporal;
    values.state = &state->camera;
    values.pose = a.pose;
    const runtime::Status status = CameraGraph::run(use, values);
    if (!status) return status;
    call_timer.lap(head_stat::kTotalMicroseconds);
    return {};
}
}
