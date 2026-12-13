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

struct DescriptionJob {
    const float * previous;
    int previous_width;
    const float * deltas;
    int width;
    int height;
    float * descriptions;
    const BilinearTap * columns;
    const BilinearTap * rows;
};

void description_row(const DescriptionJob & a, int i) {
    const BilinearTap row = a.rows[i];
    const Vector<float> b0 = Vector<float>::splat(row.l0);
    const Vector<float> b1 = Vector<float>::splat(row.l1);

    for (int j = 0; j < a.width; j++) {
        const BilinearTap column = a.columns[j];
        const Vector<float> a0 = Vector<float>::splat(column.l0);
        const Vector<float> a1 = Vector<float>::splat(column.l1);
        const auto at = [&](int r, int c, int g) {
            return vector::load(a.previous + (static_cast<size_t>(r) * a.previous_width + c) * 256 + 32 * g);
        };
        const size_t pixel = static_cast<size_t>(i) * a.width + j;
        const auto * d = vector::vectors(a.deltas + pixel * 256);
        auto * out = vector::vectors(a.descriptions + pixel * 256);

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
    static int units(const DescriptionJob & a) { return a.height; }
    static void run(const DescriptionJob & a, schedule::Unit unit) { description_row(a, unit.index); }
};

using DescriptionSchedule = schedule::WorkerPipeline<DescriptionJob, DescriptionRows>;

struct Sample {
    int corners[kCorners];
    float weights[kCorners];
};

struct SampleJob {
    const float * keypoints;
    int count;
    int height;
    int width;
    int width2;
    const BilinearTap * rows21;
    const BilinearTap * columns21;
    Sample * samples;
    int * pixels2;
    int * pixels1;
};

void sample_keypoint(const SampleJob & a, int k) {
    const int width = a.width;
    const int height = a.height;
    const int width2 = a.width2;

    const float xn = a.keypoints[2 * k];
    const float yn = a.keypoints[2 * k + 1];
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

    Sample & s = a.samples[k];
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
        a.pixels1[k * kCorners + c] = inside ? y * width + x : 0;

        const BilinearTap row = a.rows21[inside ? y : 0];
        const BilinearTap column = a.columns21[inside ? x : 0];
        int * sources = a.pixels2 + (k * kCorners + c) * kSources;
        sources[0] = row.i0 * width2 + column.i0;
        sources[1] = row.i0 * width2 + column.i1;
        sources[2] = row.i1 * width2 + column.i0;
        sources[3] = row.i1 * width2 + column.i1;
    }
}

struct SampleKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const SampleJob & a) { return a.count; }
    static void run(const SampleJob & a, schedule::Unit unit) { sample_keypoint(a, unit.index); }
};

using SampleSchedule = schedule::WorkerPipeline<SampleJob, SampleKeypoints>;

struct GatherJob {
    const uint8_t * map;
    int channels;
    const int * pixels;
    int count;
    uint8_t * rows;
};

void gather_rows(const GatherJob & a, int item) {
    const int first = item * kGatherWidth;

    for (int r = first; r < first + kGatherWidth; r++) {
        uint8_t * out = a.rows + static_cast<size_t>(r) * a.channels;
        if (r < a.count) {
            memcpy(out, a.map + static_cast<size_t>(a.pixels[r]) * a.channels, a.channels);
        } else {
            memset(out, 0, a.channels);
        }
    }
}

struct GatherItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const GatherJob & a) { return (a.count + kGatherWidth - 1) / kGatherWidth; }
    static void run(const GatherJob & a, schedule::Unit unit) { gather_rows(a, unit.index); }
};

using GatherSchedule = schedule::WorkerPipeline<GatherJob, GatherItems>;

struct CombineJob {
    const Sample * samples;
    int count;
    int width;
    int width4;
    const BilinearTap * rows21;
    const BilinearTap * columns21;
    const BilinearTap * rows42;
    const BilinearTap * columns42;
    const float * f4;
    const float * d2;
    const float * d1;
    float * descriptors;
};

enum class Region { kHalfDeltas, kQuarterPixels, kCornerDeltas };

void prefetch_keypoint(const CombineJob & a, int k, Region region) {
    if (k >= a.count) return;

    if (region == Region::kHalfDeltas) {
        vector::prefetch_to_l2(a.d2 + static_cast<size_t>(k) * kCorners * kSources * kDimensions, 4096, 4096,
                               kCorners * kSources * kDimensions * 4 / 4096);
    } else if (region == Region::kCornerDeltas) {
        vector::prefetch_to_l2(a.d1 + static_cast<size_t>(k) * kCorners * kDimensions, 4096, 4096,
                               kCorners * kDimensions * 4 / 4096);
    } else {
        const Sample & s = a.samples[k];
        for (int c = 0; c < kCorners; c++) {
            if (s.corners[c] < 0) continue;

            const BilinearTap row = a.rows21[s.corners[c] / a.width];
            const BilinearTap column = a.columns21[s.corners[c] % a.width];
            const int first_row = a.rows42[row.i0].i0;
            const int last_row = a.rows42[row.i1].i1;
            const int first_column = a.columns42[column.i0].i0;
            const int last_column = a.columns42[column.i1].i1;
            vector::prefetch_to_l2(
                a.f4 + (static_cast<size_t>(first_row) * a.width4 + first_column) * kDimensions,
                static_cast<uint32_t>(last_column - first_column + 1) * kDimensions * 4,
                static_cast<uint32_t>(a.width4) * kDimensions * 4, static_cast<uint32_t>(last_row - first_row + 1));
            break;
        }
    }
}

void combine_keypoint(const CombineJob & a, int k) {
    const int ahead = k + 2 * kLanes;
    prefetch_keypoint(a, ahead, Region::kHalfDeltas);

    const Sample & s = a.samples[k];
    Vector<float> total[8];
    bool started = false;
    for (int c = 0; c < kCorners; c++) {
        if (s.corners[c] < 0) continue;

        const int y = s.corners[c] / a.width;
        const int x = s.corners[c] % a.width;
        const BilinearTap row = a.rows21[y];
        const BilinearTap column = a.columns21[x];

        Vector<float> f2[kSources][8];
        const int rs[kSources] = {row.i0, row.i0, row.i1, row.i1};
        const int cs[kSources] = {column.i0, column.i1, column.i0, column.i1};
        for (int q = 0; q < kSources; q++) {
            const BilinearTap row4 = a.rows42[rs[q]];
            const BilinearTap column4 = a.columns42[cs[q]];
            const Vector<float> a0 = Vector<float>::splat(column4.l0);
            const Vector<float> a1 = Vector<float>::splat(column4.l1);
            const Vector<float> b0 = Vector<float>::splat(row4.l0);
            const Vector<float> b1 = Vector<float>::splat(row4.l1);
            const auto * d2 =
                vector::vectors(a.d2 + ((static_cast<size_t>(k) * kCorners + c) * kSources + q) * kDimensions);
            const auto at = [&](int r, int cc, int g) {
                return vector::load(a.f4 + (static_cast<size_t>(r) * a.width4 + cc) * kDimensions + 32 * g);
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
        const auto * d1 = vector::vectors(a.d1 + (static_cast<size_t>(k) * kCorners + c) * kDimensions);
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
    float * out = a.descriptors + static_cast<size_t>(k) * kDimensions;
    for (int g = 0; g < 8; g++) store_unaligned(out + 32 * g, started ? total[g] : Vector<float>::zero());
}

struct CombineKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CombineJob & a) { return a.count; }
    static void run(const CombineJob & a, schedule::Unit unit) { combine_keypoint(a, unit.index); }
};

using CombineSchedule = schedule::WorkerPipeline<CombineJob, CombineKeypoints>;

struct HalfJob {
    const float * descriptions;
    _Float16 * halves;
    int count;
};

void convert_descriptions(const HalfJob & a, int item) {
    const int first = item * kItemDescriptions;

    for (int k = first; k < first + kItemDescriptions && k < a.count; k++) {
        const float * in = a.descriptions + static_cast<size_t>(k) * kDimensions;
        _Float16 * out = a.halves + static_cast<size_t>(k) * kDimensions;
        for (int v = 0; v < kDimensions / 64; v++) {
            store_unaligned(out + 64 * v,
                            to_float16(vector::load_unaligned(in + 64 * v), vector::load_unaligned(in + 64 * v + 32)));
        }
    }
}

struct HalfItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HalfJob & a) { return (a.count + kItemDescriptions - 1) / kItemDescriptions; }
    static void run(const HalfJob & a, schedule::Unit unit) { convert_descriptions(a, unit.index); }
};

using HalfSchedule = schedule::WorkerPipeline<HalfJob, HalfItems>;

struct CodeArguments {
    const float * x;
    const float * R;
    const float * Zq;
    uint8_t * codes;
    int count;
};

struct TokenCodes {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CodeArguments & a) { return a.count; }

    static void run(const CodeArguments & a, schedule::Unit unit) {
        const int item = unit.index;
        const auto * x = vector::vectors(a.x + static_cast<size_t>(item + 1) * kHidden);
        const auto * R = vector::vectors(a.R);
        const auto * Zq = vector::vectors(a.Zq);
        const Vector<float> zero = Vector<float>::zero();
        const Vector<float> top = Vector<float>::splat(255.5f);
        auto * out = vector::vectors(a.codes + static_cast<size_t>(item) * kHidden);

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

using TokenCodeSchedule = schedule::WorkerPipeline<CodeArguments, TokenCodes>;

template <class... Edges>
using Descriptor = schedule::Placed<DescriptorArguments, Edges...>;

constexpr int kDescriptorDivisors[loma::kDescriptorEncoderLayers] = {1, 1, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8};
constexpr int kDescriptorStrides[loma::kDescriptorEncoderLayers] = {64,  64,  128, 256, 256, 256,
                                                                    256, 512, 512, 512, 512, 1024};

struct DescriptorImage {
    using Element = uint8_t;
    static const uint8_t * address(const DescriptorArguments & a) { return a.image; }
};

struct Descriptors {
    using Element = float;
    static float * address(const DescriptorArguments & a) { return a.descriptors; }
};

struct FeatureDescriptors {
    using Element = _Float16;
    static _Float16 * address(const DescriptorArguments & a) { return a.features; }
};

template <int kLayer>
struct DescriptorLayer : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return pixels(a.height, a.width, kDescriptorDivisors[kLayer]) * kDescriptorStrides[kLayer] + kSlack;
    }
};

template <int kPool>
struct DescriptorPool : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return pixels(a.height, a.width, 2 << kPool) * (64 << kPool) + kSlack;
    }
};

struct PatchCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorArguments & a) { return patch_count(a) * 1024 + kSlack; }
};

template <int kScale>
struct DescriptionMap : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        if constexpr (kScale == 0) {
            return patch_count(a) * kDimensions * sizeof(float) + kSlack;
        } else {
            return pixels(a.height, a.width, 16 >> kScale) * kDimensions * sizeof(float) + kSlack;
        }
    }
};

struct DeltaRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return pixels(a.height, a.width, 4) * kDimensions * sizeof(float) + kSlack;
    }
};

struct SampleTaps : schedule::Tensor<BilinearTap, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return static_cast<size_t>(a.height + a.width + a.height / 2 + a.width / 2) * sizeof(BilinearTap);
    }
};

struct Samples : schedule::Tensor<Sample, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return static_cast<size_t>(a.count) * sizeof(Sample);
    }
};

struct HalfPixels : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return static_cast<size_t>(a.count) * kCorners * kSources * sizeof(int);
    }
};

struct FullPixels : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return static_cast<size_t>(a.count) * kCorners * sizeof(int);
    }
};

struct Gathered : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return round_rows(static_cast<size_t>(a.count) * kCorners * kSources) * 128 + kSlack;
    }
};

struct SparseRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return round_rows(static_cast<size_t>(a.count) * kCorners * kSources) * kDimensions * sizeof(float) + kSlack;
    }
};

struct CornerRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return round_rows(static_cast<size_t>(a.count) * kCorners) * kDimensions * sizeof(float) + kSlack;
    }
};

struct DescriptorLayout {
    static constexpr DescriptorArguments planned() {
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
    static ConvolutionValues of(const DescriptorArguments & a) {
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
    schedule::Bound<PoolSchedule, PoolOf<DescriptorArguments, 1, 64, 64>, DescriptorLayer<1>, DescriptorPool<0>>,
    DescriptorEncoding<2, 64, 128, DescriptorPool<0>>, DescriptorEncoding<3, 128, 128, DescriptorLayer<2>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorArguments, 2, 128, 256>, DescriptorLayer<3>, DescriptorPool<1>>,
    DescriptorEncoding<4, 128, 256, DescriptorPool<1>>, DescriptorEncoding<5, 256, 256, DescriptorLayer<4>>,
    DescriptorEncoding<6, 256, 256, DescriptorLayer<5>>, DescriptorEncoding<7, 256, 256, DescriptorLayer<6>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorArguments, 4, 256, 512>, DescriptorLayer<7>, DescriptorPool<2>>,
    DescriptorEncoding<8, 256, 512, DescriptorPool<2>>, DescriptorEncoding<9, 512, 512, DescriptorLayer<8>>,
    DescriptorEncoding<10, 512, 512, DescriptorLayer<9>>, DescriptorEncoding<11, 512, 512, DescriptorLayer<10>>>;

struct DescriptorRefiner {
    using Arguments = DescriptorArguments;
    static constexpr int kDeltaColumns = kDimensions;
    static constexpr int kHiddenBlocks = loma::kDescriptorHiddenBlocks;
};

template <int kScale, int kInput, int kWidth, int kContext, int kDeltas, class SourceTensor, class DeltasTensor>
struct DescriptorScaleOf : RefinerShape<kInput, kWidth, kContext, kDeltas>, DescriptorRefiner {
    using Source = SourceTensor;
    using Deltas = DeltasTensor;
    static constexpr int kReferences = loma::descriptor_refiner(kScale);
    static constexpr int kContextQuantizer = loma::descriptor_context_quantizer(kScale + 1);
    static Size size(const DescriptorArguments & a) {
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
    static vision_transformer::Dinov2Values of(const DescriptorArguments & a) {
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
    static CodeArguments of(const Descriptor<Reads<vision_transformer::Tokens<kHidden>>, Writes<PatchCodes>> & a) {
        const Quantizer q = quantizer_of(a.weights[loma::kDinov2OutputQuantizer]);
        return {a.read<vision_transformer::Tokens<kHidden>>(), q.R, q.Zq, a.write<PatchCodes>(),
                a.patch_rows * a.patch_columns};
    }
};

using Dinov2Entries = schedule::Sequence<
    schedule::Serial<vision_transformer::FrameRowTables>,
    schedule::With<Dinov2Of, vision_transformer::Dinov2Entries<loma::kDinov2PatchInputs, vision_transformer::FrameRows,
                                                               loma::kDinov2Blocks>>,
    schedule::Bound<TokenCodeSchedule, Dinov2Codes>>;

struct SampleTapRows {
    BilinearTap * rows21;
    BilinearTap * columns21;
    BilinearTap * rows42;
    BilinearTap * columns42;
};

SampleTapRows sample_tap_rows(const DescriptorArguments & a, const BilinearTap * taps) {
    BilinearTap * rows21 = const_cast<BilinearTap *>(taps);
    BilinearTap * columns21 = rows21 + a.height;
    BilinearTap * rows42 = columns21 + a.width;
    BilinearTap * columns42 = rows42 + a.height / 2;
    return {rows21, columns21, rows42, columns42};
}

struct SampleTapsSetup {
    static runtime::Status run(const Descriptor<Writes<SampleTaps>> & a) {
        const SampleTapRows taps = sample_tap_rows(a, a.write<SampleTaps>());
        const int h2 = a.height / 2, w2 = a.width / 2, h4 = h2 / 2, w4 = w2 / 2;
        bilinear_taps(h2, a.height, taps.rows21);
        bilinear_taps(w2, a.width, taps.columns21);
        bilinear_taps(h4, h2, taps.rows42);
        bilinear_taps(w4, w2, taps.columns42);
        return {};
    }
};

struct SampleOf {
    static SampleJob of(const Descriptor<Reads<Keypoints>, Reads<SampleTaps>, Writes<Samples>, Writes<HalfPixels>,
                                         Writes<FullPixels>> & a) {
        const SampleTapRows taps = sample_tap_rows(a, a.read<SampleTaps>());
        return {a.read<Keypoints>(),
                a.count,
                a.height,
                a.width,
                a.width / 2,
                taps.rows21,
                taps.columns21,
                a.write<Samples>(),
                a.write<HalfPixels>(),
                a.write<FullPixels>()};
    }
};

template <int kScale>
struct DescriptionTaps {
    static runtime::Status run(const Descriptor<Writes<ScaleTaps>> & a) {
        const Size previous = DescriptorScale<kScale - 1>::size(a);
        const Size size = DescriptorScale<kScale>::size(a);
        BilinearTap * taps = a.write<ScaleTaps>();
        bilinear_taps(previous.width, size.width, taps);
        bilinear_taps(previous.height, size.height, taps + size.width);
        return {};
    }
};

template <int kScale>
struct DescriptionsOf {
    static DescriptionJob of(const Descriptor<Reads<DescriptionMap<kScale - 1>>, Reads<DeltaRows>, Reads<ScaleTaps>,
                                              Writes<DescriptionMap<kScale>>> & a) {
        const Size previous = DescriptorScale<kScale - 1>::size(a);
        const Size size = DescriptorScale<kScale>::size(a);
        const BilinearTap * taps = a.template read<ScaleTaps>();
        return {a.template read<DescriptionMap<kScale - 1>>(),
                previous.width,
                a.template read<DeltaRows>(),
                size.width,
                size.height,
                a.template write<DescriptionMap<kScale>>(),
                taps,
                taps + size.width};
    }
};

template <int kScale>
using DescriptionUpsampling = schedule::Sequence<schedule::Serial<DescriptionTaps<kScale>>,
                                                 schedule::Bound<DescriptionSchedule, DescriptionsOf<kScale>>>;

template <int kChannels, class PixelList, int kPoints>
struct GatherOf {
    static GatherJob of(const Descriptor<Reads<RefinerBoth>, Reads<PixelList>, Writes<Gathered>> & a) {
        return {a.template read<RefinerBoth>(), kChannels, a.template read<PixelList>(), a.count * kPoints,
                a.template write<Gathered>()};
    }
};

template <int kScale, int kPoints>
struct SparseRowsOf {
    static ConvolutionValues of(const DescriptorArguments & a) {
        const int items = (a.count * kPoints + kGatherWidth - 1) / kGatherWidth;
        const int tensor =
            loma::descriptor_refiner(kScale) + refiner_part::deltas(loma::kDescriptorHiddenBlocks, kScale < 4);
        return {items, kGatherWidth, convolution_weights(a.weights[tensor]), 0, 0, kDimensions, kDimensions};
    }
};

template <int kScale, class PixelList, int kPoints, class Target>
using SparseDeltas =
    schedule::Sequence<schedule::Bound<GatherSchedule, GatherOf<DescriptorScale<kScale>::kBoth, PixelList, kPoints>>,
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
    static runtime::Status run(const Descriptor<Reads<SparseRows>> & a) {
        vector::prefetch_to_l2(a.read<SparseRows>(), 4096, 4096, kCorners * kSources * kDimensions * 4 / 4096);
        return {};
    }
};

struct CombineOf {
    static CombineJob of(const Descriptor<Reads<Samples>, Reads<SampleTaps>, Reads<DescriptionMap<2>>,
                                          Reads<SparseRows>, Reads<CornerRows>, Writes<Descriptors>> & a) {
        const SampleTapRows taps = sample_tap_rows(a, a.read<SampleTaps>());
        return {a.read<Samples>(),
                a.count,
                a.width,
                a.width / 4,
                taps.rows21,
                taps.columns21,
                taps.rows42,
                taps.columns42,
                a.read<DescriptionMap<2>>(),
                a.read<SparseRows>(),
                a.read<CornerRows>(),
                a.write<Descriptors>()};
    }
};

struct HalfOf {
    static HalfJob of(const Descriptor<Reads<Descriptors>, Writes<FeatureDescriptors>> & a) {
        return {a.read<Descriptors>(), a.write<FeatureDescriptors>(), a.count};
    }
};

using DescriptorGraph = schedule::Graph<
    DescriptorArguments, DescriptorLayout,
    schedule::Sequence<DescriptorEncoder, Dinov2Entries, schedule::Serial<SampleTapsSetup>,
                       schedule::Bound<SampleSchedule, SampleOf>, DescriptorScales, schedule::Serial<CombinePrefetch>,
                       schedule::Bound<CombineSchedule, CombineOf>, schedule::Bound<HalfSchedule, HalfOf>>>;

}

runtime::Status run_descriptor(const schedule::GraphUse & use, const DescriptorArguments & arguments) {
    return DescriptorGraph::run(use, arguments);
}

}
