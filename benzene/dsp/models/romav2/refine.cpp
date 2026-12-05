#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/primitives/depthwise_int8.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/scalar/bilinear.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace refine_stat = protocol::romav2::refine_stat;
namespace convolution_part = protocol::romav2::convolution_part;
namespace depthwise_part = protocol::romav2::depthwise_part;
namespace refiner_part = protocol::romav2::refiner_part;
namespace depthwise_int8 = primitives::depthwise_int8;
namespace convolution_int8 = kernels::convolution_int8;
using convolution_int8::kSlack;
using scalar::BilinearTap;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kScales[rv::kRefinerScales] = {4, 2, 1};
constexpr int kStateValues = 8;
constexpr float kAnchor = 512.0f;
constexpr float kRefineInit = 4.0f;
constexpr float kCholeskyEpsilon = 1e-6f;
constexpr int kTableChannels = 128;

constexpr bool grid_rows_in_vectors(int side, int window) {
    for (int row = 0; row < window; row++) {
        if ((side * row) % 32 + window > 32) return false;
    }
    return true;
}

template <int kIndex>
struct InputShape {
    static constexpr int kFine = rv::kFineChannels[2 - kIndex];
    static constexpr int kProjections = rv::kRefinerProjections[kIndex];
    static constexpr int kColumns = (kProjections + 31) / 32 * 32;
    static constexpr int kGroups = kColumns / 32;
    static constexpr int kRadius = rv::kRefinerRadius[kIndex];
    static constexpr int kSide = 2 * kRadius + 2;
    static constexpr int kWindow = 2 * kRadius + 1;
    static constexpr int kNeighbours = kRadius > 0 ? kSide * kSide : 0;
    static constexpr int kDisplacements = rv::kRefinerDisplacements[kIndex];
    static constexpr int kEmbeddingVectors = (kDisplacements + 31) / 32;
    static constexpr int kHidden = rv::kRefinerHidden[kIndex];
    static constexpr int kCodeGroups = kHidden / 32;
    static constexpr int kSampled = kProjections;
    static constexpr int kEmbedding = 2 * kProjections;
    static constexpr int kCorrelation = kEmbedding + kDisplacements;
    static_assert(kCorrelation + (kRadius > 0 ? kWindow * kWindow : 0) == kHidden);
    static_assert(kNeighbours <= 64 && kDisplacements <= kTableChannels);
    static_assert(kCodeGroups == 1 || kCodeGroups % 4 == 0);
    static_assert(kRadius == 0 || grid_rows_in_vectors(kSide, kWindow));
};

template <class A, class S, class U>
using Rowwise = schedule::Pipeline<A, schedule::Chain<schedule::Stage<S, schedule::OnWorkers<0>>>, U>;

struct Refiner {
    const uint8_t * proj;
    depthwise_int8::Filter depthwise[rv::kRefinerBlocks];
    const uint8_t * pointwise[rv::kRefinerBlocks];
    const uint8_t * head;
    LayerWeights own;
};

runtime::Status load_refiner(const runtime::Session & session, const int32_t * references, Refiner * r) {
    const int convolution_stride = protocol::blob_references(convolution_part::kCount);
    const int depthwise_stride = protocol::blob_references(depthwise_part::kCount);
    const int32_t * at = references;
    runtime::Result<LayerWeights> layer = layer_in_model(session, at);
    if (!layer) return std::unexpected(layer.error());
    r->proj = layer->part<uint8_t>(convolution_part::kWeights);
    at += convolution_stride;
    for (int block = 0; block < rv::kRefinerBlocks; block++) {
        layer = layer_in_model(session, at);
        if (!layer) return std::unexpected(layer.error());
        r->depthwise[block] = {
            layer->part<int8_t>(depthwise_part::kWeights), layer->part<int32_t>(depthwise_part::kInitial),
            layer->part<float>(depthwise_part::kMultipliers), layer->part<float>(depthwise_part::kBiases),
            layer->part<uint8_t>(depthwise_part::kZeroPoints)};
        at += depthwise_stride;
        layer = layer_in_model(session, at);
        if (!layer) return std::unexpected(layer.error());
        r->pointwise[block] = layer->part<uint8_t>(convolution_part::kWeights);
        at += convolution_stride;
    }
    layer = layer_in_model(session, at);
    if (!layer) return std::unexpected(layer.error());
    r->head = layer->part<uint8_t>(convolution_part::kWeights);
    at += convolution_stride;
    layer = layer_in_model(session, at);
    if (!layer) return std::unexpected(layer.error());
    r->own = *layer;
    return {};
}

struct RefineValues {
    int height;
    int width;
    const float * coarse;
    const uint8_t * fine[rv::kImageSlots];
    const Refiner * refiners;
    float * warp;
    float * confidence;
    runtime::StageTimer * timer;
    runtime::StageTimer * part_timer;
    int32_t * statistics;
};

template <class... Edges>
using Refine = schedule::Placed<RefineValues, Edges...>;

struct RefineLayout {
    static constexpr RefineValues planned() {
        RefineValues a{};
        a.height = 640;
        a.width = 640;
        return a;
    }
};

constexpr int scale_height(const RefineValues & a, int index) {
    return a.height / kScales[index];
}

constexpr int scale_width(const RefineValues & a, int index) {
    return a.width / kScales[index];
}

constexpr size_t scale_pixels(const RefineValues & a, int index) {
    return static_cast<size_t>(scale_height(a, index)) * scale_width(a, index);
}

struct Coarse {
    using Element = float;
    static float * address(const RefineValues & a) { return const_cast<float *>(a.coarse); }
};

template <int kSlot, int kIndex>
struct FineFeatures {
    using Element = uint8_t;
    static uint8_t * address(const RefineValues & a) {
        return const_cast<uint8_t *>(a.fine[kSlot]) + fine_map_offset(a.height * a.width, 2 - kIndex);
    }
};

template <int kIndex>
struct States : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const RefineValues & a) {
        return scale_pixels(a, kIndex) * kStateValues * sizeof(float);
    }
};

template <int kIndex, int kSlot>
struct Projected : schedule::Tensor<float> {
    static constexpr size_t bytes(const RefineValues & a) {
        return scale_pixels(a, kIndex) * InputShape<kIndex>::kColumns * sizeof(float) + kSlack;
    }
};

template <int kIndex, int kWhich>
struct HiddenCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const RefineValues & a) {
        return scale_pixels(a, kIndex) * InputShape<kIndex>::kHidden + kSlack;
    }
};

template <int kIndex>
struct HeadRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const RefineValues & a) {
        return scale_pixels(a, kIndex) * rv::kHeadColumns * sizeof(float) + kSlack;
    }
};

template <int kIndex>
struct Tables : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const RefineValues & a) {
        return (static_cast<size_t>(3) * kTableChannels + scale_height(a, kIndex) + scale_width(a, kIndex)) *
               sizeof(float);
    }
};

template <int kIndex>
struct ResampleTaps : schedule::Tensor<BilinearTap, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const RefineValues & a) {
        return static_cast<size_t>(scale_height(a, kIndex) + scale_width(a, kIndex)) * sizeof(BilinearTap);
    }
};

template <int kIndex>
struct ResampleForm : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const RefineValues &) { return sizeof(int); }
};

struct FilterPacking : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const RefineValues &) {
        return sizeof(depthwise_int8::PackedFilter<rv::kRefinerHidden[0]>);
    }
};

struct Restart {
    static runtime::Status run(const RefineValues & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const RefineValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct PartStart {
    static runtime::Status run(const RefineValues & a) {
        *a.part_timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct PartLap {
    static runtime::Status run(const RefineValues & a) {
        a.part_timer->lap(kStatistic);
        return {};
    }
};

template <int kIndex, int kStatistic>
using ScaleLap = Lap<kIndex * refine_stat::kPerScale + kStatistic>;

struct CoarseArguments {
    const float * coarse;
    float * states;
    int height;
    int width;
};

struct CoarseLayout {
    static const float * coarse(const CoarseArguments & a) { return a.coarse; }
    static float * states(const CoarseArguments & a) { return a.states; }
    static int height(const CoarseArguments & a) { return a.height; }
    static int width(const CoarseArguments & a) { return a.width; }
};

template <class L, class A>
concept CoarseStatesLayout = requires(const A & a) {
    { L::coarse(a) } -> std::convertible_to<const float *>;
    { L::states(a) } -> std::convertible_to<float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, CoarseStatesLayout<A> L>
struct CoarseRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const int width = L::width(a);
        const float * coarse = L::coarse(a);
        float * states = L::states(a);
        for (int x = 0; x < width; x++) {
            const size_t pixel = static_cast<size_t>(y) * width + x;
            const float * in = coarse + pixel * rv::kCoarseChannels;
            float * out = states + pixel * kStateValues;
            out[0] = in[0];
            out[1] = in[1];
            out[2] = in[2];
            for (int k = 3; k < kStateValues; k++) out[k] = 0.0f;
        }
    }
};

template <class L>
struct HeightUnits {
    template <class A>
    static int units(const A & a) {
        return L::height(a);
    }
};

using CoarseSchedule = Rowwise<CoarseArguments, CoarseRows<CoarseArguments, CoarseLayout>, HeightUnits<CoarseLayout>>;

struct CoarseOf {
    static CoarseArguments of(const Refine<Reads<Coarse>, Writes<States<0>>> & a) {
        return {a.read<Coarse>(), a.write<States<0>>(), a.height / kScales[0], a.width / kScales[0]};
    }
};

bool doubled_columns(const BilinearTap * taps, int inputs, int outputs) {
    if (outputs != 2 * inputs || outputs < 8 || outputs % 4 != 0) return false;
    for (int x = 4; x < outputs - 4; x++) {
        const int half = x / 2;
        const BilinearTap expected =
            x % 2 == 0 ? BilinearTap{half - 1, half, 0.25f, 0.75f} : BilinearTap{half, half + 1, 0.75f, 0.25f};
        if (taps[x].i0 != expected.i0 || taps[x].i1 != expected.i1 || taps[x].l0 != expected.l0 ||
            taps[x].l1 != expected.l1) {
            return false;
        }
    }
    return true;
}

template <int kIndex>
struct ResampleSetup {
    static runtime::Status run(const Refine<Writes<ResampleTaps<kIndex>>, Writes<ResampleForm<kIndex>>> & a) {
        const int input_width = scale_width(a, kIndex - 1);
        const int width = scale_width(a, kIndex);
        BilinearTap * taps = a.template write<ResampleTaps<kIndex>>();
        scalar::bilinear_taps(input_width, width, taps);
        scalar::bilinear_taps(scale_height(a, kIndex - 1), scale_height(a, kIndex), taps + width);
        *a.template write<ResampleForm<kIndex>>() = doubled_columns(taps, input_width, width) ? 1 : 0;
        return {};
    }
};

struct ResampleArguments {
    const float * input;
    int input_width;
    float * output;
    int height;
    int width;
    const BilinearTap * taps;
    const int * doubled;
};

struct ResampleLayout {
    static const float * input(const ResampleArguments & a) { return a.input; }
    static int input_width(const ResampleArguments & a) { return a.input_width; }
    static float * output(const ResampleArguments & a) { return a.output; }
    static int height(const ResampleArguments & a) { return a.height; }
    static int width(const ResampleArguments & a) { return a.width; }
    static const BilinearTap * columns(const ResampleArguments & a) { return a.taps; }
    static const BilinearTap * rows(const ResampleArguments & a) { return a.taps + a.width; }
    static bool doubled(const ResampleArguments & a) { return *a.doubled != 0; }
};

template <class L, class A>
concept StateResampleLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const float *>;
    { L::input_width(a) } -> std::convertible_to<int>;
    { L::output(a) } -> std::convertible_to<float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::columns(a) } -> std::convertible_to<const BilinearTap *>;
    { L::rows(a) } -> std::convertible_to<const BilinearTap *>;
    { L::doubled(a) } -> std::convertible_to<bool>;
};

void resample_pixels(const BilinearTap * columns, BilinearTap row, const float * top, const float * bottom, float * out,
                     int first, int end) {
    for (int x = first; x < end; x++) {
        const BilinearTap column = columns[x];
        for (int k = 0; k < kStateValues; k++) {
            float a = column.l0 * top[column.i0 * kStateValues + k];
            float b = column.l1 * top[column.i1 * kStateValues + k];
            const float t0 = a + b;
            a = column.l0 * bottom[column.i0 * kStateValues + k];
            b = column.l1 * bottom[column.i1 * kStateValues + k];
            const float t1 = a + b;
            a = row.l0 * t0;
            b = row.l1 * t1;
            out[x * kStateValues + k] = a + b;
        }
    }
}

alignas(128) constexpr float kDoubledFirst[32] = {
    0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f,
    0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
alignas(128) constexpr float kDoubledSecond[32] = {
    0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f,
    0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f};

[[gnu::always_inline]] inline Vector<float> spread(const float * pixels) {
    const Vector<float> four = vector::load_unaligned(pixels);
    return vector::select(Mask::first_bytes(64), four, vector::rotate_right_bytes(four, 96));
}

template <class A, StateResampleLayout<A> L>
struct ResampleRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const int width = L::width(a);
        const BilinearTap * columns = L::columns(a);
        const BilinearTap row = L::rows(a)[y];
        float * out = L::output(a) + static_cast<size_t>(y) * width * kStateValues;
        const float * top = L::input(a) + static_cast<size_t>(row.i0) * L::input_width(a) * kStateValues;
        const float * bottom = L::input(a) + static_cast<size_t>(row.i1) * L::input_width(a) * kStateValues;
        if (!L::doubled(a)) {
            resample_pixels(columns, row, top, bottom, out, 0, width);
            return;
        }
        resample_pixels(columns, row, top, bottom, out, 0, 4);
        const Vector<float> l0 = vector::load(kDoubledFirst);
        const Vector<float> l1 = vector::load(kDoubledSecond);
        const Vector<float> r0 = Vector<float>::splat(row.l0);
        const Vector<float> r1 = Vector<float>::splat(row.l1);
        for (int j = 1; j < width / 4 - 1; j++) {
            const Vector<float> t0 =
                l0 * spread(top + (2 * j - 1) * kStateValues) + l1 * spread(top + 2 * j * kStateValues);
            const Vector<float> t1 =
                l0 * spread(bottom + (2 * j - 1) * kStateValues) + l1 * spread(bottom + 2 * j * kStateValues);
            vector::store(out + 4 * j * kStateValues, r0 * t0 + r1 * t1);
        }
        resample_pixels(columns, row, top, bottom, out, width - 4, width);
    }
};

using ResampleSchedule =
    Rowwise<ResampleArguments, ResampleRows<ResampleArguments, ResampleLayout>, HeightUnits<ResampleLayout>>;

template <int kIndex>
struct ResampleOf {
    static ResampleArguments of(const Refine<Reads<States<kIndex - 1>>, Reads<ResampleTaps<kIndex>>,
                                             Reads<ResampleForm<kIndex>>, Writes<States<kIndex>>> & a) {
        return {a.template read<States<kIndex - 1>>(),
                scale_width(a, kIndex - 1),
                a.template write<States<kIndex>>(),
                scale_height(a, kIndex),
                scale_width(a, kIndex),
                a.template read<ResampleTaps<kIndex>>(),
                a.template read<ResampleForm<kIndex>>()};
    }
};

struct Input {
    using Element = uint8_t;
};

struct Output {
    using Element = uint8_t;
};

struct RowsOutput {
    using Element = float;
};

struct ConvolutionValues {
    int height;
    int width;
    const uint8_t * weights;
};

using CodesUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<Output>>;
using RowsUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<RowsOutput>>;

template <class S>
struct MapLayout : S {
    template <class U>
    static const uint8_t * input(const U & a) {
        return a.template read<Input>();
    }
    static int height(const ConvolutionValues & a) { return a.height; }
    static int width(const ConvolutionValues & a) { return a.width; }
    static Vector<uint8_t> padding(const ConvolutionValues &, int) { return Vector<uint8_t>::zero(); }
    static const uint8_t * stream(const ConvolutionValues & a) { return a.weights; }
    static uint8_t * maps(const CodesUses & a, int column_block) { return a.write<Output>() + 32 * column_block; }
    static int map_stride(const ConvolutionValues &) { return S::kColumns; }
    static float * out(const RowsUses & a) { return a.write<RowsOutput>(); }
    static int out_stride(const ConvolutionValues &) { return S::kColumns; }
    static int out_columns(const ConvolutionValues &) { return S::kColumns; }
};

template <int kChannels, int kColumns>
using LayerShape =
    convolution_int8::Shape<kChannels, 1, 1, kColumns, false, convolution_int8::kRowBlocks<kChannels, 1>>;

template <int kChannels, int kColumns>
using Codes = int8_maps::CodesEntry<CodesUses, MapLayout<LayerShape<kChannels, kColumns>>>;

template <int kChannels, int kColumns>
using Rows = int8_maps::RowsSchedule<RowsUses, MapLayout<LayerShape<kChannels, kColumns>>>;

template <int kIndex>
struct ProjectionOf {
    static ConvolutionValues of(const RefineValues & a) {
        return {scale_height(a, kIndex), scale_width(a, kIndex), a.refiners[kIndex].proj};
    }
};

template <int kIndex, int kBlock>
struct PointwiseOf {
    static ConvolutionValues of(const RefineValues & a) {
        return {scale_height(a, kIndex), scale_width(a, kIndex), a.refiners[kIndex].pointwise[kBlock]};
    }
};

template <int kIndex>
struct HeadOf {
    static ConvolutionValues of(const RefineValues & a) {
        return {scale_height(a, kIndex), scale_width(a, kIndex), a.refiners[kIndex].head};
    }
};

struct DepthwiseValues {
    int height;
    int width;
    depthwise_int8::Filter filter;
};

using DepthwiseUses = schedule::Placed<DepthwiseValues, Reads<Input>, Writes<Output>>;

template <int kChannels>
struct DepthwiseLayout : depthwise_int8::Shape<kChannels> {
    static const depthwise_int8::Filter & filter(const DepthwiseValues & a) { return a.filter; }
    static const uint8_t * input(const DepthwiseUses & a) { return a.read<Input>(); }
    static int height(const DepthwiseValues & a) { return a.height; }
    static int width(const DepthwiseValues & a) { return a.width; }
    static int input_stride(const DepthwiseValues &) { return kChannels; }
    static uint8_t * out(const DepthwiseUses & a) { return a.write<Output>(); }
};

template <int kChannels>
using DepthwiseConvolution = depthwise_int8::Convolution<DepthwiseUses, DepthwiseLayout<kChannels>>;

template <int kChannels>
struct DepthwiseBands {
    static int units(const DepthwiseUses & a) { return DepthwiseConvolution<kChannels>::bands(a); }
};

template <int kChannels>
using DepthwiseSchedule = Rowwise<DepthwiseUses, DepthwiseConvolution<kChannels>, DepthwiseBands<kChannels>>;

template <int kIndex, int kBlock>
struct DepthwiseOf {
    static DepthwiseValues of(const RefineValues & a) {
        return {scale_height(a, kIndex), scale_width(a, kIndex), a.refiners[kIndex].depthwise[kBlock]};
    }
};

template <int kIndex, int kBlock>
struct PackFilter {
    static constexpr int kChannels = InputShape<kIndex>::kHidden;
    using Packed = depthwise_int8::PackedFilter<kChannels>;
    using Region = depthwise_int8::PackedFilterRegion<kChannels>;

    static runtime::Status run(const Refine<Writes<FilterPacking>, Writes<Region>> & a) {
        constexpr size_t kPackedBytes = (sizeof(Packed) + 127) / 128 * 128;
        auto * packed = reinterpret_cast<Packed *>(a.template write<FilterPacking>());
        depthwise_int8::pack<kChannels>(a.refiners[kIndex].depthwise[kBlock], packed);
        const auto * from = reinterpret_cast<const Vector<uint8_t> *>(packed);
        auto * to = reinterpret_cast<Vector<uint8_t> *>(a.template write<Region>());
        for (size_t v = 0; v < kPackedBytes / 128; v++) to[v] = from[v];
        return {};
    }
};

template <int kIndex>
struct TablesSetup {
    static runtime::Status run(const Refine<Writes<Tables<kIndex>>> & a) {
        const LayerWeights & own = a.refiners[kIndex].own;
        const float * displacement_weights = own.part<float>(refiner_part::kDisplacementWeights);
        const float * displacement_bias = own.part<float>(refiner_part::kDisplacementBias);
        const int displacements = InputShape<kIndex>::kDisplacements;
        const int height = scale_height(a, kIndex);
        const int width = scale_width(a, kIndex);
        float * weights_x = a.template write<Tables<kIndex>>();
        float * weights_y = weights_x + kTableChannels;
        float * bias = weights_y + kTableChannels;
        for (int k = 0; k < kTableChannels; k++) {
            const bool output = k < displacements;
            weights_x[k] = output ? displacement_weights[2 * k] : 0.0f;
            weights_y[k] = output ? displacement_weights[2 * k + 1] : 0.0f;
            bias[k] = output ? displacement_bias[k] : 0.0f;
        }
        float * grid_x = bias + kTableChannels;
        float * grid_y = grid_x + width;
        for (int x = 0; x < width; x++) {
            float g = 2.0f * static_cast<float>(x) + 1.0f;
            g = g / static_cast<float>(width);
            grid_x[x] = g - 1.0f;
        }
        for (int y = 0; y < height; y++) {
            float g = 2.0f * static_cast<float>(y) + 1.0f;
            g = g / static_cast<float>(height);
            grid_y[y] = g - 1.0f;
        }
        return {};
    }
};

struct InputArguments {
    const float * states;
    const float * projected_a;
    const float * projected_b;
    int height;
    int width;
    float scale_x;
    float scale_y;
    float inverse;
    const float * tables;
    const float * reciprocal_scales;
    const float * offsets;
    uint8_t * codes;
};

template <int kIndex>
struct InputLayout : InputShape<kIndex> {
    static const float * states(const InputArguments & a) { return a.states; }
    static const float * projected_a(const InputArguments & a) { return a.projected_a; }
    static const float * projected_b(const InputArguments & a) { return a.projected_b; }
    static int height(const InputArguments & a) { return a.height; }
    static int width(const InputArguments & a) { return a.width; }
    static float scale_x(const InputArguments & a) { return a.scale_x; }
    static float scale_y(const InputArguments & a) { return a.scale_y; }
    static float inverse(const InputArguments & a) { return a.inverse; }
    static const float * tables(const InputArguments & a) { return a.tables; }
    static const float * reciprocal_scales(const InputArguments & a) { return a.reciprocal_scales; }
    static const float * offsets(const InputArguments & a) { return a.offsets; }
    static uint8_t * codes(const InputArguments & a) { return a.codes; }
};

template <class L, class A>
concept InputCodesLayout = requires(const A & a) {
    { L::states(a) } -> std::convertible_to<const float *>;
    { L::projected_a(a) } -> std::convertible_to<const float *>;
    { L::projected_b(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::scale_x(a) } -> std::convertible_to<float>;
    { L::scale_y(a) } -> std::convertible_to<float>;
    { L::inverse(a) } -> std::convertible_to<float>;
    { L::tables(a) } -> std::convertible_to<const float *>;
    { L::reciprocal_scales(a) } -> std::convertible_to<const float *>;
    { L::offsets(a) } -> std::convertible_to<const float *>;
    { L::codes(a) } -> std::convertible_to<uint8_t *>;
};

struct Warped {
    int x0;
    int y0;
    float w00;
    float w01;
    float w10;
    float w11;
    float dx;
    float dy;
};

[[gnu::always_inline]] inline int floor_to_int(float v) {
    v = fmaxf(fminf(v, 1e9f), -1e9f);
    const int t = static_cast<int>(v);
    return v < static_cast<float>(t) ? t - 1 : t;
}

template <class L, class A>
[[gnu::always_inline]] inline Warped warped(const A & a, const float * state, float grid_x, float grid_y) {
    float ix = state[0] + 1.0f;
    ix = ix * static_cast<float>(L::width(a));
    ix = ix - 1.0f;
    ix = ix / 2.0f;
    float iy = state[1] + 1.0f;
    iy = iy * static_cast<float>(L::height(a));
    iy = iy - 1.0f;
    iy = iy / 2.0f;
    Warped w;
    w.x0 = floor_to_int(ix);
    w.y0 = floor_to_int(iy);
    const float wx1 = ix - static_cast<float>(w.x0);
    const float wy1 = iy - static_cast<float>(w.y0);
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;
    w.w00 = wy0 * wx0;
    w.w01 = wy0 * wx1;
    w.w10 = wy1 * wx0;
    w.w11 = wy1 * wx1;
    const float dx = state[0] - grid_x;
    w.dx = dx * L::scale_x(a);
    const float dy = state[1] - grid_y;
    w.dy = dy * L::scale_y(a);
    return w;
}

template <int kFirst, int kEnd>
[[gnu::always_inline]] inline Mask lane_range() {
    const Mask below_end = Mask::first_bytes_up_to_128(4 * kEnd);
    if constexpr (kFirst == 0) {
        return below_end;
    } else {
        return vector::and_not(below_end, Mask::first_bytes(4 * kFirst));
    }
}

template <int kOffset, int kLength, int kGroup, class Source>
[[gnu::always_inline]] inline void place(Vector<float> & group, Source && source) {
    constexpr int s = 32 * kGroup - kOffset;
    if constexpr (s > -32 && s < kLength) {
        constexpr int first = s < 0 ? -s : 0;
        constexpr int end = kLength - s < 32 ? kLength - s : 32;
        Vector<float> window;
        if constexpr (s < 0) {
            window = vector::rotate_right_bytes(source(0), 4 * (s + 32));
        } else if constexpr (s % 32 == 0) {
            window = source(s / 32);
        } else if constexpr (32 * (s / 32 + 1) < kLength && 32 * (s / 32 + 1) < s + 32) {
            window = vector::slide_down(source(s / 32 + 1), source(s / 32), 4 * (s % 32));
        } else {
            window = vector::rotate_right_bytes(source(s / 32), 4 * (s % 32));
        }
        if constexpr (first == 0 && end == 32) {
            group = window;
        } else {
            group = vector::select(lane_range<first, end>(), window, group);
        }
    }
}

template <int kOffset, int kLength, int kBase, int kGroup>
[[gnu::always_inline]] inline void place_lanes(Vector<float> & group, Vector<float> v) {
    static_assert(kBase + kLength <= 32);
    constexpr int s = 32 * kGroup - kOffset;
    if constexpr (s > -32 && s < kLength) {
        constexpr int first = s < 0 ? -s : 0;
        constexpr int end = kLength - s < 32 ? kLength - s : 32;
        constexpr int shift = ((kBase + s) % 32 + 32) % 32;
        group =
            vector::select(lane_range<first, end>(), shift == 0 ? v : vector::rotate_right_bytes(v, 4 * shift), group);
    }
}

template <int kFirst, int kCount, int kValid, class Product>
[[gnu::always_inline]] inline Vector<float> tree_sums(Product & product) {
    if constexpr (kFirst >= kValid) {
        return Vector<float>::zero();
    } else if constexpr (kCount == 1) {
        return product.template operator()<kFirst>();
    } else {
        const Vector<float> low = tree_sums<kFirst, kCount / 2, kValid>(product);
        const Vector<float> high = tree_sums<kFirst + kCount / 2, kCount / 2, kValid>(product);
        const VectorPair<float> pair = vector::interleave_chunks<2 * kCount>(high, low);
        return pair.low() + pair.high();
    }
}

template <class L, int kGroup, class A>
[[gnu::always_inline]] inline Vector<int32_t> group_codes(Vector<float> v, const A & a) {
    Vector<float> q = v * vector::load(L::reciprocal_scales(a) + 32 * kGroup);
    q = q + vector::load(L::offsets(a) + 32 * kGroup);
    q = min(max(q, Vector<float>::zero()), 255.5f);
    return truncate_to_int32(q);
}

[[gnu::always_inline]] inline Vector<uint8_t> pack_codes(const Vector<int32_t> (&words)[4]) {
    return vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(words[3], words[2]),
                                            vector::pack_to_int16_saturating(words[1], words[0]));
}

template <class L, bool kInside, class A, class Emit>
[[gnu::always_inline]] inline void pixel_codes(const A & a, const Warped & w, const float * a_row, Emit && emit) {
    const int width = L::width(a);
    const int height = L::height(a);
    const float * projected_b = L::projected_b(a);
    const float * tables = L::tables(a);
    const auto row_of = [&](int xx, int yy) -> const Vector<float> * {
        if constexpr (!kInside) {
            if (xx < 0 || xx >= width || yy < 0 || yy >= height) return nullptr;
        }
        return vector::vectors(projected_b + (static_cast<ptrdiff_t>(yy) * width + xx) * L::kColumns);
    };
    const Vector<float> * row_a = vector::vectors(a_row);

    const Vector<float> * corners[4] = {row_of(w.x0, w.y0), row_of(w.x0 + 1, w.y0), row_of(w.x0, w.y0 + 1),
                                        row_of(w.x0 + 1, w.y0 + 1)};
    const float weights[4] = {w.w00, w.w01, w.w10, w.w11};
    const auto sampled = [&](int k) {
        Vector<float> total = Vector<float>::zero();
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            if (corners[c] != nullptr) total = total + corners[c][k] * Vector<float>::splat(weights[c]);
        }
        return total;
    };

    Vector<float> embedding[L::kEmbeddingVectors];
    {
        const Vector<float> dx = Vector<float>::splat(w.dx);
        const Vector<float> dy = Vector<float>::splat(w.dy);
#pragma clang loop unroll(full)
        for (int k = 0; k < L::kEmbeddingVectors; k++) {
            Vector<float> e = vector::load(tables + 32 * k) * dx;
            e = e + vector::load(tables + kTableChannels + 32 * k) * dy;
            embedding[k] = e + vector::load(tables + 2 * kTableChannels + 32 * k);
        }
    }

    Vector<float> grid[2];
    if constexpr (L::kRadius > 0) {
        Vector<float> a_vectors[L::kGroups];
#pragma clang loop unroll(full)
        for (int g = 0; g < L::kGroups; g++) a_vectors[g] = row_a[g];
        auto product = [&]<int K>() -> Vector<float> {
            constexpr int j = K / L::kSide - L::kRadius;
            constexpr int i = K % L::kSide - L::kRadius;
            const Vector<float> * b = row_of(w.x0 + i, w.y0 + j);
            Vector<float> p = Vector<float>::zero();
            if (b != nullptr) {
#pragma clang loop unroll(full)
                for (int g = 0; g < L::kGroups; g++) p = p + a_vectors[g] * b[g];
            }
            return p;
        };
        const Vector<float> dots[2] = {tree_sums<0, 32, L::kNeighbours>(product),
                                       tree_sums<32, 32, L::kNeighbours>(product)};
        const Vector<float> w00 = Vector<float>::splat(w.w00);
        const Vector<float> w01 = Vector<float>::splat(w.w01);
        const Vector<float> w10 = Vector<float>::splat(w.w10);
        const Vector<float> w11 = Vector<float>::splat(w.w11);
        const Vector<float> inverse = Vector<float>::splat(L::inverse(a));
        constexpr int kGridVectors = (L::kNeighbours + 31) / 32;
#pragma clang loop unroll(full)
        for (int v = 0; v < kGridVectors; v++) {
            const Vector<float> next = v + 1 < kGridVectors ? dots[v + 1] : Vector<float>::zero();
            Vector<float> c = w00 * dots[v];
            c = c + w01 * vector::slide_down(next, dots[v], 4);
            c = c + w10 * vector::slide_down(next, dots[v], 4 * L::kSide);
            c = c + w11 * vector::slide_down(next, dots[v], 4 * (L::kSide + 1));
            grid[v] = c * inverse;
        }
    }

    const auto values = [&]<int G>() {
        Vector<float> v = Vector<float>::zero();
        place<0, L::kProjections, G>(v, [&](int k) { return row_a[k]; });
        place<L::kSampled, L::kProjections, G>(v, sampled);
        place<L::kEmbedding, L::kDisplacements, G>(v, [&](int k) { return embedding[k]; });
        if constexpr (L::kRadius > 0) {
            [&]<int... R>(std::integer_sequence<int, R...>) {
                (place_lanes<L::kCorrelation + L::kWindow * R, L::kWindow, (L::kSide * R) % 32, G>(
                     v, grid[(L::kSide * R) / 32]),
                 ...);
            }(std::make_integer_sequence<int, L::kWindow>{});
        }
        return v;
    };
    [&]<int... G>(std::integer_sequence<int, G...>) {
        (emit.template operator()<G>(group_codes<L, G>(values.template operator()<G>(), a)), ...);
    }(std::make_integer_sequence<int, L::kCodeGroups>{});
}

template <class L, class A>
[[gnu::always_inline]] inline bool grid_inside(const A & a, const Warped & w) {
    constexpr int r = L::kRadius;
    return w.x0 - r >= 0 && w.x0 + r + 1 < L::width(a) && w.y0 - r >= 0 && w.y0 + r + 1 < L::height(a);
}

template <class L, class A>
    requires InputCodesLayout<L, A>
[[gnu::noinline]] void input_code_row(const A & a, int y) {
    const int width = L::width(a);
    const size_t row = static_cast<size_t>(y) * width;
    const float * a_rows = L::projected_a(a) + row * L::kColumns;
    vector::prefetch_to_l2(a_rows, 4096, 4096, (static_cast<uint32_t>(width) * L::kColumns * 4 + 4095) / 4096);
    const float * grid_x = L::tables(a) + 3 * kTableChannels;
    const float grid_y = grid_x[width + y];
    const float * states = L::states(a) + row * kStateValues;
    uint8_t * codes = L::codes(a) + row * L::kHidden;
    if constexpr (L::kCodeGroups == 1) {
        for (int x = 0; x < width; x += 4) {
            if (x + 16 < width) vector::prefetch_to_l1(states + (x + 16) * kStateValues);
            Vector<int32_t> words[4];
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; q++) {
                const Warped w = warped<L>(a, states + (x + q) * kStateValues, grid_x[x + q], grid_y);
                const auto emit = [&]<int G>(Vector<int32_t> c) { words[q] = c; };
                if (grid_inside<L>(a, w)) {
                    pixel_codes<L, true>(a, w, a_rows + (x + q) * L::kColumns, emit);
                } else {
                    pixel_codes<L, false>(a, w, a_rows + (x + q) * L::kColumns, emit);
                }
            }
            vector::store(codes + x * L::kHidden, pack_codes(words));
        }
    } else {
        for (int x = 0; x < width; x++) {
            if (x % 2 == 0 && x + 16 < width) vector::prefetch_to_l1(states + (x + 16) * kStateValues);
            const Warped w = warped<L>(a, states + x * kStateValues, grid_x[x], grid_y);
            uint8_t * out = codes + x * L::kHidden;
            Vector<int32_t> words[4];
            const auto emit = [&]<int G>(Vector<int32_t> c) {
                words[G % 4] = c;
                if constexpr (G % 4 == 3) vector::store(out + 128 * (G / 4), pack_codes(words));
            };
            if (grid_inside<L>(a, w)) {
                pixel_codes<L, true>(a, w, a_rows + x * L::kColumns, emit);
            } else {
                pixel_codes<L, false>(a, w, a_rows + x * L::kColumns, emit);
            }
        }
    }
}

template <class A, InputCodesLayout<A> L>
struct InputCodes {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { input_code_row<L>(a, unit.index); }
};

template <int kIndex>
using InputSchedule =
    Rowwise<InputArguments, InputCodes<InputArguments, InputLayout<kIndex>>, HeightUnits<InputLayout<kIndex>>>;

template <int kIndex>
struct InputOf {
    static InputArguments of(
        const Refine<Reads<States<kIndex>>, Reads<Projected<kIndex, 0>>, Reads<Projected<kIndex, 1>>,
                     Reads<Tables<kIndex>>, Writes<HiddenCodes<kIndex, 0>>> & a) {
        const LayerWeights & own = a.refiners[kIndex].own;
        return {a.template read<States<kIndex>>(),
                a.template read<Projected<kIndex, 0>>(),
                a.template read<Projected<kIndex, 1>>(),
                scale_height(a, kIndex),
                scale_width(a, kIndex),
                static_cast<float>(a.width) / kAnchor,
                static_cast<float>(a.height) / kAnchor,
                1.0f / sqrtf(static_cast<float>(InputShape<kIndex>::kProjections)),
                a.template read<Tables<kIndex>>(),
                own.part<float>(refiner_part::kInputReciprocalScales),
                own.part<float>(refiner_part::kInputOffsets),
                a.template write<HiddenCodes<kIndex, 0>>()};
    }
};

struct UpdateArguments {
    const float * head;
    float * states;
    int height;
    int width;
    float factor_x;
    float factor_y;
};

struct UpdateLayout {
    static const float * head(const UpdateArguments & a) { return a.head; }
    static float * states(const UpdateArguments & a) { return a.states; }
    static int height(const UpdateArguments & a) { return a.height; }
    static int width(const UpdateArguments & a) { return a.width; }
    static float factor_x(const UpdateArguments & a) { return a.factor_x; }
    static float factor_y(const UpdateArguments & a) { return a.factor_y; }
};

template <class L, class A>
concept StateUpdateLayout = requires(const A & a) {
    { L::head(a) } -> std::convertible_to<const float *>;
    { L::states(a) } -> std::convertible_to<float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::factor_x(a) } -> std::convertible_to<float>;
    { L::factor_y(a) } -> std::convertible_to<float>;
};

alignas(128) constexpr int32_t kStateLanes[32] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                                  0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};

[[gnu::always_inline]] inline Vector<float> softplus(Vector<float> x) {
    const Vector<float> t = vector::exponential(vector::minus_absolute(x));
    return max(x, Vector<float>::zero()) + vector::log1p_unit(t);
}

template <class A, StateUpdateLayout<A> L>
struct UpdateStates {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int width = L::width(a);
        const size_t row = static_cast<size_t>(unit.index) * width;
        const float * head = L::head(a) + row * rv::kHeadColumns;
        float * states = L::states(a) + row * kStateValues;
        vector::prefetch_to_l2(head, 4096, 4096, (static_cast<uint32_t>(width) * rv::kHeadColumns * 4 + 4095) / 4096);
        const Vector<int32_t> lane = vector::load(kStateLanes);
        const Mask warp_x = lane == Vector<int32_t>::splat(0);
        const Mask warp_y = lane == Vector<int32_t>::splat(1);
        const Mask l00_l00 = lane == Vector<int32_t>::splat(3);
        const Mask l00_l10 = lane == Vector<int32_t>::splat(4);
        const Mask squares_sum = lane == Vector<int32_t>::splat(5);
        const Mask unused = lane > Vector<int32_t>::splat(5);
        const Vector<float> factors =
            vector::select(warp_x, Vector<float>::splat(L::factor_x(a)),
                           vector::select(warp_y, Vector<float>::splat(L::factor_y(a)), Vector<float>::splat(1.0f)));
        for (int x = 0; x < width; x += 4) {
            const Vector<float> * h = vector::vectors(head + static_cast<size_t>(x) * rv::kHeadColumns);
            const VectorPair<float> h01 = vector::interleave_chunks<32>(h[1], h[0]);
            const VectorPair<float> h23 = vector::interleave_chunks<32>(h[3], h[2]);
            const Vector<float> d = vector::interleave_chunks<64>(h23.low(), h01.low()).low();
            const Vector<float> l = softplus(d) + kCholeskyEpsilon;
            const Vector<float> l_next = vector::rotate_right_bytes(l, 124);
            const Vector<float> d_next = vector::rotate_right_bytes(d, 124);
            const Vector<float> squares = l * l;
            Vector<float> delta = d * factors;
            delta = vector::select(l00_l00, squares, delta);
            delta = vector::select(l00_l10, l_next * d, delta);
            delta = vector::select(squares_sum, d_next * d_next + squares, delta);
            delta = vector::select(unused, Vector<float>::zero(), delta);
            Vector<float> & s = vector::vector_at<float>(states + static_cast<size_t>(x) * kStateValues);
            s = s + delta;
        }
    }
};

using UpdateSchedule = Rowwise<UpdateArguments, UpdateStates<UpdateArguments, UpdateLayout>, HeightUnits<UpdateLayout>>;

template <int kIndex>
struct UpdateOf {
    static UpdateArguments of(const Refine<Reads<HeadRows<kIndex>>, Updates<States<kIndex>>> & a) {
        const int height = scale_height(a, kIndex);
        const int width = scale_width(a, kIndex);
        return {a.template read<HeadRows<kIndex>>(),
                a.template write<States<kIndex>>(),
                height,
                width,
                1.0f / (kRefineInit * static_cast<float>(width)),
                1.0f / (kRefineInit * static_cast<float>(height))};
    }
};

struct OutputArguments {
    const float * states;
    float * warp;
    float * confidence;
    int height;
    int width;
};

struct OutputLayout {
    static const float * states(const OutputArguments & a) { return a.states; }
    static float * warp(const OutputArguments & a) { return a.warp; }
    static float * confidence(const OutputArguments & a) { return a.confidence; }
    static int height(const OutputArguments & a) { return a.height; }
    static int width(const OutputArguments & a) { return a.width; }
};

template <class L, class A>
concept WarpOutputLayout = requires(const A & a) {
    { L::states(a) } -> std::convertible_to<const float *>;
    { L::warp(a) } -> std::convertible_to<float *>;
    { L::confidence(a) } -> std::convertible_to<float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, WarpOutputLayout<A> L>
struct WarpRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int width = L::width(a);
        const float * states = L::states(a);
        float * warp = L::warp(a);
        float * confidence = L::confidence(a);
        for (int x = 0; x < width; x++) {
            const size_t pixel = static_cast<size_t>(unit.index) * width + x;
            const float * s = states + pixel * kStateValues;
            warp[2 * pixel] = s[0];
            warp[2 * pixel + 1] = s[1];
            for (int k = 0; k < 4; k++) confidence[4 * pixel + k] = s[2 + k];
        }
    }
};

using OutputSchedule = Rowwise<OutputArguments, WarpRows<OutputArguments, OutputLayout>, HeightUnits<OutputLayout>>;

struct OutputOf {
    static OutputArguments of(const Refine<Reads<States<rv::kRefinerScales - 1>>> & a) {
        return {a.read<States<rv::kRefinerScales - 1>>(), a.warp, a.confidence, a.height, a.width};
    }
};

template <int kIndex, int kBlock>
struct HiddenBlock {
    static constexpr int kHidden = InputShape<kIndex>::kHidden;
    using Source = HiddenCodes<kIndex, kBlock % 2 == 0 ? 0 : 2>;
    using Target = HiddenCodes<kIndex, kBlock % 2 == 0 ? 2 : 0>;
    using Entries = schedule::Sequence<
        schedule::Serial<PartStart>, schedule::Serial<PackFilter<kIndex, kBlock>>,
        schedule::Bound<DepthwiseSchedule<kHidden>, DepthwiseOf<kIndex, kBlock>, Source, HiddenCodes<kIndex, 1>>,
        schedule::Serial<PartLap<kIndex * refine_stat::kPerScale + refine_stat::kDepthwiseMicroseconds>>,
        schedule::Bound<Codes<kHidden, kHidden>, PointwiseOf<kIndex, kBlock>, HiddenCodes<kIndex, 1>, Target>>;
};

template <int kIndex, class Blocks>
struct HiddenBlocksOf;
template <int kIndex, int... kBlocks>
struct HiddenBlocksOf<kIndex, std::integer_sequence<int, kBlocks...>> {
    using Type = schedule::Sequence<typename HiddenBlock<kIndex, kBlocks>::Entries...>;
};

template <int kIndex>
using HiddenBlocks = typename HiddenBlocksOf<kIndex, std::make_integer_sequence<int, rv::kRefinerBlocks>>::Type;

template <int kIndex>
using Projection = Rows<InputShape<kIndex>::kFine, InputShape<kIndex>::kColumns>;

template <int kIndex>
using ScaleEntries = schedule::Sequence<
    schedule::Bound<Projection<kIndex>, ProjectionOf<kIndex>, FineFeatures<0, kIndex>, Projected<kIndex, 0>>,
    schedule::Bound<Projection<kIndex>, ProjectionOf<kIndex>, FineFeatures<1, kIndex>, Projected<kIndex, 1>>,
    schedule::Serial<ScaleLap<kIndex, refine_stat::kProjectionMicroseconds>>, schedule::Serial<TablesSetup<kIndex>>,
    schedule::Bound<InputSchedule<kIndex>, InputOf<kIndex>>,
    schedule::Serial<ScaleLap<kIndex, refine_stat::kInputMicroseconds>>, HiddenBlocks<kIndex>,
    schedule::Serial<ScaleLap<kIndex, refine_stat::kBlocksMicroseconds>>,
    schedule::Bound<Rows<InputShape<kIndex>::kHidden, rv::kHeadColumns>, HeadOf<kIndex>,
                    typename HiddenBlock<kIndex, rv::kRefinerBlocks - 1>::Target, HeadRows<kIndex>>,
    schedule::Serial<ScaleLap<kIndex, refine_stat::kHeadMicroseconds>>,
    schedule::Bound<UpdateSchedule, UpdateOf<kIndex>>,
    schedule::Serial<ScaleLap<kIndex, refine_stat::kUpdateMicroseconds>>>;

template <int kIndex>
using ResampleEntries =
    schedule::Sequence<schedule::Serial<ResampleSetup<kIndex>>, schedule::Bound<ResampleSchedule, ResampleOf<kIndex>>,
                       schedule::Serial<ScaleLap<kIndex, refine_stat::kResampleMicroseconds>>>;

using RefineEntries = schedule::Sequence<schedule::Serial<Lap<refine_stat::kWorkspaceMicroseconds>>,
                                         schedule::Bound<CoarseSchedule, CoarseOf>, schedule::Serial<Restart>,
                                         ScaleEntries<0>, ResampleEntries<1>, ScaleEntries<1>, ResampleEntries<2>,
                                         ScaleEntries<2>, schedule::Bound<OutputSchedule, OutputOf>>;

using RefineGraph = schedule::Graph<RefineValues, RefineLayout, RefineEntries>;

}

runtime::Status run_refine(runtime::Session & session, const RefineArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    runtime::StageTimer call_timer(a.statistics);
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int H = 16 * state->patch_rows;
    const int W = 16 * state->patch_columns;
    if (!state->coarse_ready || !state->fine_ready[0] || !state->fine_ready[1] || state->fine_pixels != H * W ||
        a.values != H * W || a.warp == nullptr || a.confidence == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    Refiner refiners[rv::kRefinerScales];
    for (int index = 0; index < rv::kRefinerScales; index++) {
        const runtime::Status loaded =
            load_refiner(session, a.references + index * rv::kRefinerReferences, &refiners[index]);
        if (!loaded) return loaded;
    }

    runtime::StageTimer timer(a.statistics);
    runtime::StageTimer part_timer(a.statistics);
    const RefineValues values{
        H,           W,           state->coarse.get(), {state->fine[0].get(), state->fine[1].get()},
        refiners,    a.warp,      a.confidence,        &timer,
        &part_timer, a.statistics};
    if (const runtime::Status status = RefineGraph::run(use, values); !status) return status;
    call_timer.lap(refine_stat::kTotalMicroseconds);
    return {};
}

}
