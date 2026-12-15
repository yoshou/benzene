#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/loma/context.h"
#include "dsp/models/loma/graphs.h"
#include "dsp/models/loma/refiner.h"
#include "dsp/models/modules/vision_transformer/dinov2.h"
#include "dsp/scalar/bilinear.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::loma {
namespace {

namespace loma = protocol::loma;
namespace tail_part = protocol::loma::dinov2_tail_part;
using vision_transformer::kHidden;

constexpr int kItemDescriptions = 32;
constexpr int kCorners = 4;
constexpr int kSources = 4;
constexpr int kGatherWidth = 64;

constexpr size_t round_rows(size_t rows) {
    return (rows + kGatherWidth - 1) / kGatherWidth * kGatherWidth;
}

struct Sample {
    int corners[kCorners];
    float weights[kCorners];
};

template <class... Edges>
using Descriptor = schedule::Placed<DescriptorValues, Edges...>;

constexpr int kDescriptorDivisors[loma::kDescriptorEncoderLayers] = {1, 1, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8};
constexpr int kDescriptorStrides[loma::kDescriptorEncoderLayers] = {64,  64,  128, 256, 256, 256,
                                                                    256, 512, 512, 512, 512, 1024};

struct DescriptorImage {
    using Element = uint8_t;
    static const uint8_t * address(const DescriptorValues & a) { return a.image; }
};

struct Descriptors {
    using Element = float;
    static float * address(const DescriptorValues & a) { return a.descriptors; }
};

struct FeatureDescriptors {
    using Element = _Float16;
    static _Float16 * address(const DescriptorValues & a) { return a.features; }
};

template <int kLayer>
struct DescriptorLayer : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return pixels(a.height, a.width, kDescriptorDivisors[kLayer]) * kDescriptorStrides[kLayer] + kSlack;
    }
};

template <int kPool>
struct DescriptorPool : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return pixels(a.height, a.width, 2 << kPool) * (64 << kPool) + kSlack;
    }
};

struct PatchCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorValues & a) { return patch_count(a) * 1024 + kSlack; }
};

template <int kScale>
struct DescriptionMap : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        if constexpr (kScale == 0) {
            return patch_count(a) * kDimensions * sizeof(float) + kSlack;
        } else {
            return pixels(a.height, a.width, 16 >> kScale) * kDimensions * sizeof(float) + kSlack;
        }
    }
};

struct DeltaRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return pixels(a.height, a.width, 4) * kDimensions * sizeof(float) + kSlack;
    }
};

struct SampleTaps : schedule::Tensor<BilinearTap, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return static_cast<size_t>(a.height + a.width + a.height / 2 + a.width / 2) * sizeof(BilinearTap);
    }
};

struct Samples : schedule::Tensor<Sample, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorValues & a) { return static_cast<size_t>(a.count) * sizeof(Sample); }
};

struct HalfPixels : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return static_cast<size_t>(a.count) * kCorners * kSources * sizeof(int);
    }
};

struct FullPixels : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return static_cast<size_t>(a.count) * kCorners * sizeof(int);
    }
};

struct Gathered : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return round_rows(static_cast<size_t>(a.count) * kCorners * kSources) * 128 + kSlack;
    }
};

struct SparseRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return round_rows(static_cast<size_t>(a.count) * kCorners * kSources) * kDimensions * sizeof(float) + kSlack;
    }
};

struct CornerRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorValues & a) {
        return round_rows(static_cast<size_t>(a.count) * kCorners) * kDimensions * sizeof(float) + kSlack;
    }
};

struct DescriptionValues {
    int previous_width;
    int width;
    int height;
};

struct DescriptionPrevious {
    using Element = float;
};

struct DescriptionDeltas {
    using Element = float;
};

struct DescriptionScaleTaps {
    using Element = BilinearTap;
};

struct DescriptionOutput {
    using Element = float;
};

using DescriptionUses = schedule::Placed<DescriptionValues, Reads<DescriptionPrevious>, Reads<DescriptionDeltas>,
                                         Reads<DescriptionScaleTaps>, Writes<DescriptionOutput>>;

void description_row(const DescriptionUses & a, int i) {
    const BilinearTap row = a.read<DescriptionScaleTaps>()[a.width + i];
    const Vector<float> b0 = Vector<float>::splat(row.l0);
    const Vector<float> b1 = Vector<float>::splat(row.l1);

    for (int j = 0; j < a.width; j++) {
        const BilinearTap column = a.read<DescriptionScaleTaps>()[j];
        const Vector<float> a0 = Vector<float>::splat(column.l0);
        const Vector<float> a1 = Vector<float>::splat(column.l1);
        const auto at = [&](int r, int c, int g) {
            return vector::load(a.read<DescriptionPrevious>() + (static_cast<size_t>(r) * a.previous_width + c) * 256 +
                                32 * g);
        };
        const size_t pixel = static_cast<size_t>(i) * a.width + j;
        const auto * d = vector::vectors(a.read<DescriptionDeltas>() + pixel * 256);
        auto * out = vector::vectors(a.write<DescriptionOutput>() + pixel * 256);

        for (int g = 0; g < 8; g++) {
            const Vector<float> t0 = a0 * at(row.i0, column.i0, g) + a1 * at(row.i0, column.i1, g);
            const Vector<float> t1 = a0 * at(row.i1, column.i0, g) + a1 * at(row.i1, column.i1, g);
            const Vector<float> up = b0 * t0 + b1 * t1;
            out[g] = up + d[g];
        }
    }
}

struct DescriptionRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const DescriptionValues & a) { return a.height; }
    static void run(const DescriptionUses & a, schedule::Unit unit) { description_row(a, unit.index); }
};

using DescriptionSchedule = schedule::WorkerPipeline<DescriptionUses, DescriptionRows>;

struct SampleTapRows {
    int columns21;
    int rows42;
    int columns42;
};

constexpr SampleTapRows sample_tap_rows(const DescriptorValues & a) {
    return {a.height, a.height + a.width, a.height + a.width + a.height / 2};
}

struct SampleValues {
    int count;
    int height;
    int width;
    int width2;
    int columns21;
};

using SampleUses = schedule::Placed<SampleValues, Reads<Keypoints>, Reads<SampleTaps>, Writes<Samples>,
                                    Writes<HalfPixels>, Writes<FullPixels>>;

void sample_keypoint(const SampleUses & a, int k) {
    const int width = a.width;
    const int height = a.height;
    const int width2 = a.width2;

    const float xn = a.read<Keypoints>()[2 * k];
    const float yn = a.read<Keypoints>()[2 * k + 1];
    float u = xn + 1.0f;
    u = u * static_cast<float>(width);
    u = u - 1.0f;
    const float ix = u / 2.0f;
    float v = yn + 1.0f;
    v = v * static_cast<float>(height);
    v = v - 1.0f;
    const float iy = v / 2.0f;

    const float x0 = floorf(ix);
    const float y0 = floorf(iy);
    const float wx1 = ix - x0;
    const float wy1 = iy - y0;
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;
    const int xi = static_cast<int>(x0);
    const int yi = static_cast<int>(y0);

    Sample & s = a.write<Samples>()[k];
    const int dys[kCorners] = {0, 0, 1, 1};
    const int dxs[kCorners] = {0, 1, 0, 1};
    const float wys[kCorners] = {wy0, wy0, wy1, wy1};
    const float wxs[kCorners] = {wx0, wx1, wx0, wx1};
    for (int c = 0; c < kCorners; c++) {
        const int y = yi + dys[c];
        const int x = xi + dxs[c];
        const bool inside = y >= 0 && y < height && x >= 0 && x < width;
        s.corners[c] = inside ? y * width + x : -1;
        s.weights[c] = wys[c] * wxs[c];
        a.write<FullPixels>()[k * kCorners + c] = inside ? y * width + x : 0;

        const BilinearTap row = a.read<SampleTaps>()[inside ? y : 0];
        const BilinearTap column = a.read<SampleTaps>()[a.columns21 + (inside ? x : 0)];
        int * sources = a.write<HalfPixels>() + (k * kCorners + c) * kSources;
        sources[0] = row.i0 * width2 + column.i0;
        sources[1] = row.i0 * width2 + column.i1;
        sources[2] = row.i1 * width2 + column.i0;
        sources[3] = row.i1 * width2 + column.i1;
    }
}

struct SampleKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const SampleValues & a) { return a.count; }
    static void run(const SampleUses & a, schedule::Unit unit) { sample_keypoint(a, unit.index); }
};

using SampleSchedule = schedule::WorkerPipeline<SampleUses, SampleKeypoints>;

struct GatherValues {
    int channels;
    int count;
};

struct GatherMap {
    using Element = uint8_t;
};

struct GatherPixels {
    using Element = int;
};

struct GatherOutput {
    using Element = uint8_t;
};

using GatherUses = schedule::Placed<GatherValues, Reads<GatherMap>, Reads<GatherPixels>, Writes<GatherOutput>>;

void gather_rows(const GatherUses & a, int item) {
    const int first = item * kGatherWidth;

    for (int r = first; r < first + kGatherWidth; r++) {
        uint8_t * out = a.write<GatherOutput>() + static_cast<size_t>(r) * a.channels;
        if (r < a.count) {
            memcpy(out, a.read<GatherMap>() + static_cast<size_t>(a.read<GatherPixels>()[r]) * a.channels, a.channels);
        } else {
            memset(out, 0, a.channels);
        }
    }
}

struct GatherItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const GatherValues & a) { return (a.count + kGatherWidth - 1) / kGatherWidth; }
    static void run(const GatherUses & a, schedule::Unit unit) { gather_rows(a, unit.index); }
};

using GatherSchedule = schedule::WorkerPipeline<GatherUses, GatherItems>;

struct CombineValues {
    int count;
    int width;
    int width4;
    SampleTapRows taps;
};

using CombineUses = schedule::Placed<CombineValues, Reads<Samples>, Reads<SampleTaps>, Reads<DescriptionMap<2>>,
                                     Reads<SparseRows>, Reads<CornerRows>, Writes<Descriptors>>;

enum class Region { kHalfDeltas, kQuarterPixels, kCornerDeltas };

void prefetch_keypoint(const CombineUses & a, int k, Region region) {
    if (k >= a.count) return;

    if (region == Region::kHalfDeltas) {
        vector::prefetch_to_l2(a.read<SparseRows>() + static_cast<size_t>(k) * kCorners * kSources * kDimensions, 4096,
                               4096, kCorners * kSources * kDimensions * 4 / 4096);
    } else if (region == Region::kCornerDeltas) {
        vector::prefetch_to_l2(a.read<CornerRows>() + static_cast<size_t>(k) * kCorners * kDimensions, 4096, 4096,
                               kCorners * kDimensions * 4 / 4096);
    } else {
        const BilinearTap * taps = a.read<SampleTaps>();
        const Sample & s = a.read<Samples>()[k];
        for (int c = 0; c < kCorners; c++) {
            if (s.corners[c] < 0) continue;

            const BilinearTap row = taps[s.corners[c] / a.width];
            const BilinearTap column = taps[a.taps.columns21 + s.corners[c] % a.width];
            const int first_row = taps[a.taps.rows42 + row.i0].i0;
            const int last_row = taps[a.taps.rows42 + row.i1].i1;
            const int first_column = taps[a.taps.columns42 + column.i0].i0;
            const int last_column = taps[a.taps.columns42 + column.i1].i1;
            vector::prefetch_to_l2(
                a.read<DescriptionMap<2>>() + (static_cast<size_t>(first_row) * a.width4 + first_column) * kDimensions,
                static_cast<uint32_t>(last_column - first_column + 1) * kDimensions * 4,
                static_cast<uint32_t>(a.width4) * kDimensions * 4, static_cast<uint32_t>(last_row - first_row + 1));
            break;
        }
    }
}

void combine_keypoint(const CombineUses & a, int k) {
    const int ahead = k + 2 * kLanes;
    prefetch_keypoint(a, ahead, Region::kHalfDeltas);

    const Sample & s = a.read<Samples>()[k];
    Vector<float> total[8];
    bool started = false;
    for (int c = 0; c < kCorners; c++) {
        if (s.corners[c] < 0) continue;

        const int y = s.corners[c] / a.width;
        const int x = s.corners[c] % a.width;
        const BilinearTap row = a.read<SampleTaps>()[y];
        const BilinearTap column = a.read<SampleTaps>()[a.taps.columns21 + x];

        Vector<float> f2[kSources][8];
        const int rs[kSources] = {row.i0, row.i0, row.i1, row.i1};
        const int cs[kSources] = {column.i0, column.i1, column.i0, column.i1};
        for (int q = 0; q < kSources; q++) {
            const BilinearTap row4 = a.read<SampleTaps>()[a.taps.rows42 + rs[q]];
            const BilinearTap column4 = a.read<SampleTaps>()[a.taps.columns42 + cs[q]];
            const Vector<float> a0 = Vector<float>::splat(column4.l0);
            const Vector<float> a1 = Vector<float>::splat(column4.l1);
            const Vector<float> b0 = Vector<float>::splat(row4.l0);
            const Vector<float> b1 = Vector<float>::splat(row4.l1);
            const auto * d2 = vector::vectors(a.read<SparseRows>() +
                                              ((static_cast<size_t>(k) * kCorners + c) * kSources + q) * kDimensions);
            const auto at = [&](int r, int cc, int g) {
                return vector::load(a.read<DescriptionMap<2>>() +
                                    (static_cast<size_t>(r) * a.width4 + cc) * kDimensions + 32 * g);
            };

            for (int g = 0; g < 8; g++) {
                const Vector<float> t0 = a0 * at(row4.i0, column4.i0, g) + a1 * at(row4.i0, column4.i1, g);
                const Vector<float> t1 = a0 * at(row4.i1, column4.i0, g) + a1 * at(row4.i1, column4.i1, g);
                const Vector<float> up = b0 * t0 + b1 * t1;
                f2[q][g] = up + d2[g];
            }
        }

        const Vector<float> a0 = Vector<float>::splat(column.l0);
        const Vector<float> a1 = Vector<float>::splat(column.l1);
        const Vector<float> b0 = Vector<float>::splat(row.l0);
        const Vector<float> b1 = Vector<float>::splat(row.l1);
        const Vector<float> weight = Vector<float>::splat(s.weights[c]);
        const auto * d1 = vector::vectors(a.read<CornerRows>() + (static_cast<size_t>(k) * kCorners + c) * kDimensions);
        for (int g = 0; g < 8; g++) {
            const Vector<float> t0 = a0 * f2[0][g] + a1 * f2[1][g];
            const Vector<float> t1 = a0 * f2[2][g] + a1 * f2[3][g];
            const Vector<float> up = b0 * t0 + b1 * t1;
            const Vector<float> f1 = up + d1[g];
            const Vector<float> term = weight * f1;
            total[g] = started ? total[g] + term : term;
        }
        if (c == 1) prefetch_keypoint(a, ahead, Region::kQuarterPixels);
        started = true;
    }

    prefetch_keypoint(a, ahead, Region::kCornerDeltas);
    float * out = a.write<Descriptors>() + static_cast<size_t>(k) * kDimensions;
    for (int g = 0; g < 8; g++) store_unaligned(out + 32 * g, started ? total[g] : Vector<float>::zero());
}

struct CombineKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CombineValues & a) { return a.count; }
    static void run(const CombineUses & a, schedule::Unit unit) { combine_keypoint(a, unit.index); }
};

using CombineSchedule = schedule::WorkerPipeline<CombineUses, CombineKeypoints>;

using HalfUses = Descriptor<Reads<Descriptors>, Writes<FeatureDescriptors>>;

void convert_descriptions(const HalfUses & a, int item) {
    const int first = item * kItemDescriptions;

    for (int k = first; k < first + kItemDescriptions && k < a.count; k++) {
        const float * in = a.read<Descriptors>() + static_cast<size_t>(k) * kDimensions;
        _Float16 * out = a.write<FeatureDescriptors>() + static_cast<size_t>(k) * kDimensions;
        for (int v = 0; v < kDimensions / 64; v++) {
            store_unaligned(out + 64 * v,
                            to_float16(vector::load_unaligned(in + 64 * v), vector::load_unaligned(in + 64 * v + 32)));
        }
    }
}

struct HalfItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const DescriptorValues & a) { return (a.count + kItemDescriptions - 1) / kItemDescriptions; }
    static void run(const HalfUses & a, schedule::Unit unit) { convert_descriptions(a, unit.index); }
};

using HalfSchedule = schedule::WorkerPipeline<HalfUses, HalfItems>;

struct CodeValues {
    const float * R;
    const float * Zq;
    int count;
};

using CodeUses = schedule::Placed<CodeValues, Reads<vision_transformer::Tokens<kHidden>>, Writes<PatchCodes>>;

struct TokenCodes {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CodeValues & a) { return a.count; }

    static void run(const CodeUses & a, schedule::Unit unit) {
        const int item = unit.index;
        const auto * x =
            vector::vectors(a.read<vision_transformer::Tokens<kHidden>>() + static_cast<size_t>(item + 1) * kHidden);
        const auto * R = vector::vectors(a.R);
        const auto * Zq = vector::vectors(a.Zq);
        const Vector<float> zero = Vector<float>::zero();
        const Vector<float> top = Vector<float>::splat(255.5f);
        auto * out = vector::vectors(a.write<PatchCodes>() + static_cast<size_t>(item) * kHidden);

        for (int v = 0; v < kHidden / 128; v++) {
            Vector<int32_t> words[4];
            for (int k = 0; k < 4; k++) {
                const int i = 4 * v + k;
                Vector<float> q = x[i] * R[i] + Zq[i];
                q = min(max(q, zero), top);
                words[k] = truncate_to_int32(q);
            }
            out[v] = pack_to_uint8_saturating(pack_to_int16_saturating(words[3], words[2]),
                                              pack_to_int16_saturating(words[1], words[0]));
        }
    }
};

using TokenCodeSchedule = schedule::WorkerPipeline<CodeUses, TokenCodes>;

struct DescriptorLayout {
    static constexpr DescriptorValues planned() {
        return {vision_transformer::frame_geometry(1, 1 + 34 * 46, 34, 46, 1),
                nullptr,
                nullptr,
                476,
                644,
                nullptr,
                nullptr,
                nullptr,
                2048,
                nullptr,
                nullptr};
    }
};

template <int kTensor, int kDivisor, int kStride>
struct DescriptorConvolution {
    static ConvolutionValues of(const DescriptorValues & a) {
        return {a.height / kDivisor, a.width / kDivisor, convolution_weights(a.weights[kTensor]), 0, 0, kStride, 0};
    }
};

template <int kLayer, int kChannels, int kColumns, class Source>
using DescriptorEncoding = schedule::Bound<
    Codes<kChannels, 9, kColumns>,
    DescriptorConvolution<loma::descriptor_encoder(kLayer), kDescriptorDivisors[kLayer], kDescriptorStrides[kLayer]>,
    Source, DescriptorLayer<kLayer>>;

using DescriptorEncoder = schedule::Sequence<
    DescriptorEncoding<0, 1, 64, DescriptorImage>, DescriptorEncoding<1, 64, 64, DescriptorLayer<0>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorValues, 1, 64, 64>, DescriptorLayer<1>, DescriptorPool<0>>,
    DescriptorEncoding<2, 64, 128, DescriptorPool<0>>, DescriptorEncoding<3, 128, 128, DescriptorLayer<2>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorValues, 2, 128, 256>, DescriptorLayer<3>, DescriptorPool<1>>,
    DescriptorEncoding<4, 128, 256, DescriptorPool<1>>, DescriptorEncoding<5, 256, 256, DescriptorLayer<4>>,
    DescriptorEncoding<6, 256, 256, DescriptorLayer<5>>, DescriptorEncoding<7, 256, 256, DescriptorLayer<6>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorValues, 4, 256, 512>, DescriptorLayer<7>, DescriptorPool<2>>,
    DescriptorEncoding<8, 256, 512, DescriptorPool<2>>, DescriptorEncoding<9, 512, 512, DescriptorLayer<8>>,
    DescriptorEncoding<10, 512, 512, DescriptorLayer<9>>, DescriptorEncoding<11, 512, 512, DescriptorLayer<10>>>;

struct DescriptorRefiner {
    using Values = DescriptorValues;
    static constexpr int kDeltaColumns = kDimensions;
    static constexpr int kHiddenBlocks = loma::kDescriptorHiddenBlocks;
};

template <int kScale, int kInput, int kWidth, int kContext, int kDeltas, class SourceTensor, class DeltasTensor>
struct DescriptorScaleOf : RefinerShape<kInput, kWidth, kContext, kDeltas>, DescriptorRefiner {
    using Source = SourceTensor;
    using Deltas = DeltasTensor;
    static constexpr int kReferences = loma::descriptor_refiner(kScale);
    static constexpr int kContextQuantizer = loma::descriptor_context_quantizer(kScale + 1);
    static Size size(const DescriptorValues & a) {
        if constexpr (kScale == 0) {
            return {a.patch_rows, a.patch_columns};
        } else {
            return {a.height / (16 >> kScale), a.width / (16 >> kScale)};
        }
    }
};

template <int kScale>
struct DescriptorScale;
template <>
struct DescriptorScale<0> : DescriptorScaleOf<0, 1024, 768, 512, 256, PatchCodes, DescriptionMap<0>> {};
template <>
struct DescriptorScale<1> : DescriptorScaleOf<1, 1024, 512, 256, 256, DescriptorLayer<11>, DeltaRows> {};
template <>
struct DescriptorScale<2> : DescriptorScaleOf<2, 512, 256, 128, 256, DescriptorLayer<7>, DeltaRows> {};
template <>
struct DescriptorScale<3> : DescriptorScaleOf<3, 256, 64, 32, 0, DescriptorLayer<3>, void> {};
template <>
struct DescriptorScale<4> : DescriptorScaleOf<4, 128, 32, 0, 0, FullInput, void> {};

struct Dinov2Of {
    static vision_transformer::Dinov2Values of(const DescriptorValues & a) {
        const LayerWeights & tail = a.weights[loma::kDinov2Tail];
        return {a,
                a.weights + loma::dinov2_block(0),
                a.patches,
                a.positions,
                tail.part<float>(tail_part::kClassToken),
                tail.part<uint8_t>(tail_part::kPatchEmbedding),
                tail.part<float>(tail_part::kNormGamma),
                tail.part<float>(tail_part::kNormBeta)};
    }
};

struct Dinov2Codes {
    static CodeValues of(const DescriptorValues & a) {
        const Quantizer q = quantizer_of(a.weights[loma::kDinov2OutputQuantizer]);
        return {q.R, q.Zq, a.patch_rows * a.patch_columns};
    }
};

using Dinov2Entries = schedule::Sequence<
    schedule::Serial<vision_transformer::FrameRowTables>,
    schedule::With<Dinov2Of, vision_transformer::Dinov2Entries<loma::kDinov2PatchInputs, vision_transformer::FrameRows,
                                                               loma::kDinov2Blocks>>,
    schedule::Bound<TokenCodeSchedule, Dinov2Codes, vision_transformer::Tokens<kHidden>, PatchCodes>>;

struct SampleTapsSetup {
    static void run(const Descriptor<Writes<SampleTaps>> & a) {
        const SampleTapRows first = sample_tap_rows(a);
        BilinearTap * taps = a.write<SampleTaps>();
        const int h2 = a.height / 2, w2 = a.width / 2, h4 = h2 / 2, w4 = w2 / 2;
        bilinear_taps(h2, a.height, taps);
        bilinear_taps(w2, a.width, taps + first.columns21);
        bilinear_taps(h4, h2, taps + first.rows42);
        bilinear_taps(w4, w2, taps + first.columns42);
    }
};

struct SampleOf {
    static SampleValues of(const DescriptorValues & a) {
        return {a.count, a.height, a.width, a.width / 2, sample_tap_rows(a).columns21};
    }
};

template <int kScale>
struct DescriptionTaps {
    static void run(const Descriptor<Writes<ScaleTaps>> & a) {
        const Size previous = DescriptorScale<kScale - 1>::size(a);
        const Size size = DescriptorScale<kScale>::size(a);
        BilinearTap * taps = a.write<ScaleTaps>();
        bilinear_taps(previous.width, size.width, taps);
        bilinear_taps(previous.height, size.height, taps + size.width);
    }
};

template <int kScale>
struct DescriptionsOf {
    static DescriptionValues of(const DescriptorValues & a) {
        const Size size = DescriptorScale<kScale>::size(a);
        return {DescriptorScale<kScale - 1>::size(a).width, size.width, size.height};
    }
};

template <int kScale>
using DescriptionUpsampling =
    schedule::Sequence<schedule::Serial<DescriptionTaps<kScale>>,
                       schedule::Bound<DescriptionSchedule, DescriptionsOf<kScale>, DescriptionMap<kScale - 1>,
                                       DeltaRows, ScaleTaps, DescriptionMap<kScale>>>;

template <int kChannels, int kPoints>
struct GatherOf {
    static GatherValues of(const DescriptorValues & a) { return {kChannels, a.count * kPoints}; }
};

template <int kScale, int kPoints>
struct SparseRowsOf {
    static ConvolutionValues of(const DescriptorValues & a) {
        const int items = (a.count * kPoints + kGatherWidth - 1) / kGatherWidth;
        const int tensor =
            loma::descriptor_refiner(kScale) + refiner_part::deltas(loma::kDescriptorHiddenBlocks, kScale < 4);
        return {items, kGatherWidth, convolution_weights(a.weights[tensor]), 0, 0, kDimensions, kDimensions};
    }
};

template <int kScale, class PixelList, int kPoints, class Target>
using SparseDeltas =
    schedule::Sequence<schedule::Bound<GatherSchedule, GatherOf<DescriptorScale<kScale>::kBoth, kPoints>, RefinerBoth,
                                       PixelList, Gathered>,
                       schedule::Bound<Rows<DescriptorScale<kScale>::kBoth, kDimensions>, SparseRowsOf<kScale, kPoints>,
                                       Gathered, Target>>;

using DescriptorScales = schedule::Sequence<
    Refiner<DescriptorScale<0>>, InPlaceContext<DescriptorScale<0>, DescriptorScale<1>>, Refiner<DescriptorScale<1>>,
    DescriptionUpsampling<1>, InPlaceContext<DescriptorScale<1>, DescriptorScale<2>>, Refiner<DescriptorScale<2>>,
    DescriptionUpsampling<2>, InPlaceContext<DescriptorScale<2>, DescriptorScale<3>>, Refiner<DescriptorScale<3>>,
    FeatureContext<DescriptorScale<3>, DescriptorScale<4>, DescriptorLayer<1>>,
    SparseDeltas<3, HalfPixels, kCorners * kSources, SparseRows>, Refiner<DescriptorScale<4>>,
    SparseDeltas<4, FullPixels, kCorners, CornerRows>>;

struct CombinePrefetch {
    static void run(const Descriptor<Reads<SparseRows>> & a) {
        vector::prefetch_to_l2(a.read<SparseRows>(), 4096, 4096, kCorners * kSources * kDimensions * 4 / 4096);
    }
};

struct CombineOf {
    static CombineValues of(const DescriptorValues & a) { return {a.count, a.width, a.width / 4, sample_tap_rows(a)}; }
};

using DescriptorGraph = schedule::Graph<
    DescriptorValues, DescriptorLayout,
    schedule::Sequence<
        DescriptorEncoder, Dinov2Entries, schedule::Serial<SampleTapsSetup>,
        schedule::Bound<SampleSchedule, SampleOf, Keypoints, SampleTaps, Samples, HalfPixels, FullPixels>,
        DescriptorScales, schedule::Serial<CombinePrefetch>,
        schedule::Bound<CombineSchedule, CombineOf, Samples, SampleTaps, DescriptionMap<2>, SparseRows, CornerRows,
                        Descriptors>,
        schedule::Bound<HalfSchedule, schedule::Value<DescriptorValues>, Descriptors, FeatureDescriptors>>>;
}

runtime::Status run_descriptor(const schedule::GraphUse & use, const DescriptorValues & arguments) {
    return DescriptorGraph::run(use, arguments);
}

}
