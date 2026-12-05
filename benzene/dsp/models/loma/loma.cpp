#include "dsp/models/loma/loma.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstring>
#include <type_traits>
#include <utility>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/feature_slots.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/primitives/depthwise_int8.h"
#include "dsp/primitives/max_pool_int8.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/scalar/bilinear.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::loma {
namespace {

namespace loma = protocol::loma;
namespace stat = protocol::loma::stat;
namespace refiner_part = protocol::loma::refiner_part;
namespace convolution_part = protocol::loma::convolution_part;
namespace depthwise_part = protocol::loma::depthwise_part;
namespace quantizer_part = protocol::loma::quantizer_part;
namespace tail_part = protocol::loma::dinov2_tail_part;
namespace convolution_int8 = kernels::convolution_int8;
namespace depthwise_int8 = primitives::depthwise_int8;
namespace max_pool_int8 = primitives::max_pool_int8;
using convolution_int8::kSlack;
using scalar::bilinear_taps;
using scalar::BilinearTap;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
using vision_transformer::kHidden;

constexpr int kDimensions = loma::kDescriptorDimensions;
constexpr int kMaximumKeypoints = 8192;
constexpr int kMaximumSide = 4096;
constexpr int kMaximumContextChannels = 1024;
constexpr int kLanes = schedule::kLanes;
constexpr int kBuckets = 65536;
constexpr int kItemKeypoints = 32;
constexpr int kCopyLogitsItemPixels = 1024;
constexpr int kConcatenateItemPixels = 256;
constexpr int kItemDescriptions = 32;
constexpr int kCorners = 4;
constexpr int kSources = 4;
constexpr int kGatherWidth = 64;
constexpr float kLog2e = 1.4426950408889634f;

template <class A, class S, class U>
using Rowwise = schedule::Pipeline<A, schedule::Chain<schedule::Stage<S, schedule::OnWorkers<0>>>, U>;

struct Size {
    int height;
    int width;
};

constexpr size_t pixels(int height, int width, int divisor) {
    return static_cast<size_t>(height / divisor) * (width / divisor);
}

constexpr size_t round_rows(size_t rows) {
    return (rows + kGatherWidth - 1) / kGatherWidth * kGatherWidth;
}

struct Timing {
    runtime::StageTimer * timer;
    runtime::StageTimer * part_timer;
    int32_t * statistics;
};

struct Restart {
    static runtime::Status run(const Timing & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const Timing & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct PartStart {
    static runtime::Status run(const Timing & a) {
        *a.part_timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct PartLap {
    static runtime::Status run(const Timing & a) {
        a.part_timer->lap(kStatistic);
        return {};
    }
};

const uint8_t * convolution_weights(const LayerWeights & weights) {
    return weights.part<uint8_t>(convolution_part::kWeights);
}

depthwise_int8::Filter depthwise_filter(const LayerWeights & weights) {
    return {weights.part<int8_t>(depthwise_part::kWeights), weights.part<int32_t>(depthwise_part::kInitial),
            weights.part<float>(depthwise_part::kMultipliers), weights.part<float>(depthwise_part::kBiases),
            weights.part<uint8_t>(depthwise_part::kZeroPoints)};
}

struct Quantizer {
    const float * R;
    const float * Zq;
};

Quantizer quantizer_of(const LayerWeights & weights) {
    return {weights.part<float>(quantizer_part::kReciprocalScales), weights.part<float>(quantizer_part::kOffsets)};
}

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
    int zero_point;
    int offset;
    int stride;
    int columns;
};

using CodesUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<Output>>;
using UpdatedCodesUses = schedule::Placed<ConvolutionValues, Reads<Input>, Updates<Output>>;
using RowsUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<RowsOutput>>;

template <class S>
struct MapLayout : S {
    template <class U>
    static const uint8_t * input(const U & a) {
        return a.template read<Input>();
    }
    static int height(const ConvolutionValues & a) { return a.height; }
    static int width(const ConvolutionValues & a) { return a.width; }
    static Vector<uint8_t> padding(const ConvolutionValues & a, int) {
        return Vector<uint8_t>::splat(static_cast<uint8_t>(a.zero_point));
    }
    static const uint8_t * stream(const ConvolutionValues & a) { return a.weights; }
    template <class U>
    static uint8_t * maps(const U & a, int column_block) {
        return a.template write<Output>() + a.offset + 32 * column_block;
    }
    static int map_stride(const ConvolutionValues & a) { return a.stride; }
    static float * out(const RowsUses & a) { return a.write<RowsOutput>(); }
    static int out_stride(const ConvolutionValues & a) { return a.stride; }
    static int out_columns(const ConvolutionValues & a) { return a.columns; }
};

template <int kChannels, int kTaps, int kColumns>
using LayerShape =
    convolution_int8::Shape<kChannels, kTaps, 1, kColumns, false, convolution_int8::kRowBlocks<kChannels, kTaps>>;

template <int kChannels, int kTaps, int kColumns>
using Codes = int8_maps::CodesEntry<CodesUses, MapLayout<LayerShape<kChannels, kTaps, kColumns>>>;

template <int kChannels, int kColumns>
using UpdatedCodes = int8_maps::CodesEntry<UpdatedCodesUses, MapLayout<LayerShape<kChannels, 1, kColumns>>>;

template <int kChannels, int kColumns>
using Rows = int8_maps::RowsSchedule<RowsUses, MapLayout<LayerShape<kChannels, 1, kColumns>>>;

struct PoolValues {
    int height;
    int width;
    int channels;
    int stride;
};

using PoolUses = schedule::Placed<PoolValues, Reads<Input>, Writes<Output>>;

struct PoolLayout {
    static const uint8_t * input(const PoolUses & a) { return a.read<Input>(); }
    static int width(const PoolValues & a) { return a.width; }
    static int channels(const PoolValues & a) { return a.channels; }
    static int input_stride(const PoolValues & a) { return a.stride; }
    static uint8_t * out(const PoolUses & a) { return a.write<Output>(); }
};

struct PoolRows {
    static int units(const PoolValues & a) { return a.height / 2; }
};

using PoolSchedule = Rowwise<PoolUses, max_pool_int8::Pool<PoolUses, PoolLayout>, PoolRows>;

struct DepthwiseValues {
    int height;
    int width;
    int offset;
    int stride;
    depthwise_int8::Filter filter;
};

using DepthwiseUses = schedule::Placed<DepthwiseValues, Reads<Input>, Writes<Output>>;

template <int kChannels>
struct DepthwiseLayout : depthwise_int8::Shape<kChannels> {
    static const depthwise_int8::Filter & filter(const DepthwiseValues & a) { return a.filter; }
    static const uint8_t * input(const DepthwiseUses & a) { return a.read<Input>() + a.offset; }
    static int height(const DepthwiseValues & a) { return a.height; }
    static int width(const DepthwiseValues & a) { return a.width; }
    static int input_stride(const DepthwiseValues & a) { return a.stride; }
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

struct ContextArguments {
    const float * rows;
    int height;
    int width;
    int row_stride;
    int channels;
    const float * R;
    const float * Zq;
    const uint8_t * feature;
    int feature_channels;
    int output_height;
    int output_width;
    uint8_t * output;
    int output_channels;
    const BilinearTap * taps;
};

struct ContextLayout {
    static const float * rows(const ContextArguments & a) { return a.rows; }
    static int width(const ContextArguments & a) { return a.width; }
    static int row_stride(const ContextArguments & a) { return a.row_stride; }
    static int channels(const ContextArguments & a) { return a.channels; }
    static const float * R(const ContextArguments & a) { return a.R; }
    static const float * Zq(const ContextArguments & a) { return a.Zq; }
    static const uint8_t * feature(const ContextArguments & a) { return a.feature; }
    static int feature_channels(const ContextArguments & a) { return a.feature_channels; }
    static int output_height(const ContextArguments & a) { return a.output_height; }
    static int output_width(const ContextArguments & a) { return a.output_width; }
    static uint8_t * output(const ContextArguments & a) { return a.output; }
    static int output_channels(const ContextArguments & a) { return a.output_channels; }
    static const BilinearTap * taps(const ContextArguments & a) { return a.taps; }
};

template <class L, class A>
concept ContextCodesLayout = requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const float *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::row_stride(a) } -> std::convertible_to<int>;
    { L::channels(a) } -> std::convertible_to<int>;
    { L::R(a) } -> std::convertible_to<const float *>;
    { L::Zq(a) } -> std::convertible_to<const float *>;
    { L::feature(a) } -> std::convertible_to<const uint8_t *>;
    { L::feature_channels(a) } -> std::convertible_to<int>;
    { L::output_height(a) } -> std::convertible_to<int>;
    { L::output_width(a) } -> std::convertible_to<int>;
    { L::output(a) } -> std::convertible_to<uint8_t *>;
    { L::output_channels(a) } -> std::convertible_to<int>;
    { L::taps(a) } -> std::convertible_to<const BilinearTap *>;
};

size_t horizontal_floats(int output_width, int channels) {
    return static_cast<size_t>(output_width) * channels;
}

struct ContextJob {
    const BilinearTap * columns;
    const BilinearTap * rows;
    const Vector<float> * R;
    const Vector<float> * Zq;
};

template <class L, class A>
    requires ContextCodesLayout<L, A>
void horizontal_context_row(const A & a, const ContextJob & job, int r, float * out) {
    const int groups = L::channels(a) / 32;
    const float * row = L::rows(a) + static_cast<size_t>(r) * L::width(a) * L::row_stride(a);

    for (int j = 0; j < L::output_width(a); j++) {
        const BilinearTap column = job.columns[j];
        const Vector<float> a0 = Vector<float>::splat(column.l0);
        const Vector<float> a1 = Vector<float>::splat(column.l1);
        const float * x0 = row + static_cast<size_t>(column.i0) * L::row_stride(a);
        const float * x1 = row + static_cast<size_t>(column.i1) * L::row_stride(a);
        auto * h = vector::vectors(out + static_cast<size_t>(j) * L::channels(a));
        for (int g = 0; g < groups; g++) {
            const Vector<float> v0 = vector::load_unaligned(x0 + 32 * g);
            const Vector<float> v1 = vector::load_unaligned(x1 + 32 * g);
            h[g] = a0 * v0 + a1 * v1;
        }
    }
}

inline Vector<int32_t> context_words(Vector<float> t0, Vector<float> t1, Vector<float> b0, Vector<float> b1,
                                     Vector<float> R, Vector<float> Zq) {
    const Vector<float> v = b0 * t0 + b1 * t1;
    Vector<float> q = v * R + Zq;
    q = min(max(q, Vector<float>::zero()), 255.5f);
    return truncate_to_int32(q);
}

template <class L, class A>
    requires ContextCodesLayout<L, A>
void vertical_context_row(const A & a, const ContextJob & job, int i, const float * h0, const float * h1) {
    const BilinearTap row = job.rows[i];
    const Vector<float> b0 = Vector<float>::splat(row.l0);
    const Vector<float> b1 = Vector<float>::splat(row.l1);
    const Vector<int32_t> zero = Vector<int32_t>::zero();
    const int groups = L::channels(a) / 32;
    const int tail = L::output_channels(a) - L::feature_channels(a) - L::channels(a);
    const auto * t0 = reinterpret_cast<const Vector<float> *>(h0);
    const auto * t1 = reinterpret_cast<const Vector<float> *>(h1);
    const size_t first_pixel = static_cast<size_t>(i) * L::output_width(a);

    const bool aligned = reinterpret_cast<uintptr_t>(L::output(a)) % 128 == 0;
    if (aligned && L::feature(a) != nullptr && L::feature_channels(a) == 64 && L::channels(a) == 32 &&
        L::output_channels(a) == 128) {
        const Mask first_half = Mask::first_bytes(64);
        for (int j = 0; j < L::output_width(a); j++) {
            const Vector<int32_t> words = context_words(t0[j], t1[j], b0, b1, job.R[0], job.Zq[0]);
            const Vector<uint8_t> codes =
                pack_to_uint8_saturating(reinterpret<int16_t>(zero), pack_to_int16_saturating(zero, words));
            const size_t pixel = first_pixel + j;
            const Vector<uint8_t> feature = vector::load_unaligned(L::feature(a) + pixel * 64);
            vector::store(L::output(a) + pixel * 128, select(first_half, feature, rotate_right_bytes(codes, 64)));
        }
        return;
    }

    if (aligned && L::feature(a) == nullptr && L::channels(a) % 128 == 0 && L::feature_channels(a) % 128 == 0 &&
        tail == 0) {
        for (int j = 0; j < L::output_width(a); j++) {
            const size_t pixel = first_pixel + j;
            uint8_t * out = L::output(a) + pixel * L::output_channels(a) + L::feature_channels(a);
            const Vector<float> * u0 = t0 + static_cast<size_t>(j) * groups;
            const Vector<float> * u1 = t1 + static_cast<size_t>(j) * groups;
            for (int v = 0; v < groups / 4; v++) {
                Vector<int32_t> words[4];
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; k++) {
                    const int g = 4 * v + k;
                    words[k] = context_words(u0[g], u1[g], b0, b1, job.R[g], job.Zq[g]);
                }
                vector::store(out + 128 * v, pack_to_uint8_saturating(pack_to_int16_saturating(words[3], words[2]),
                                                                      pack_to_int16_saturating(words[1], words[0])));
            }
        }
        return;
    }

    for (int j = 0; j < L::output_width(a); j++) {
        const size_t pixel = first_pixel + j;
        uint8_t * out = L::output(a) + pixel * L::output_channels(a);
        if (L::feature(a) != nullptr) {
            memcpy(out, L::feature(a) + pixel * L::feature_channels(a), L::feature_channels(a));
        }
        alignas(128) uint8_t codes[kMaximumContextChannels];
        for (int g = 0; g < groups; g++) {
            const Vector<int32_t> words =
                context_words(t0[static_cast<size_t>(j) * groups + g], t1[static_cast<size_t>(j) * groups + g], b0, b1,
                              job.R[g], job.Zq[g]);
            const Vector<uint8_t> bytes =
                pack_to_uint8_saturating(reinterpret<int16_t>(zero), pack_to_int16_saturating(zero, words));
            store_unaligned(codes + 32 * g, bytes);
        }
        memcpy(out + L::feature_channels(a), codes, L::channels(a));
        if (tail > 0) memset(out + L::feature_channels(a) + L::channels(a), 0, tail);
    }
}

template <class L, class A>
    requires ContextCodesLayout<L, A>
void context_band(const A & a, const ContextJob & job, int band, float * horizontal) {
    const int first = L::output_height(a) * band / kLanes;
    const int end = L::output_height(a) * (band + 1) / kLanes;
    float * slots[2] = {horizontal, horizontal + horizontal_floats(L::output_width(a), L::channels(a))};
    int held[2] = {-1, -1};
    const size_t input_row_bytes = static_cast<size_t>(L::width(a)) * L::row_stride(a) * 4;
    const size_t feature_row_bytes = static_cast<size_t>(L::output_width(a)) * L::feature_channels(a);

    for (int i = first; i < end; i++) {
        const BilinearTap row = job.rows[i];
        if (i + 1 < end) {
            const BilinearTap next = job.rows[i + 1];
            vector::prefetch_to_l2(L::rows(a) + static_cast<size_t>(next.i1) * L::width(a) * L::row_stride(a), 4096,
                                   4096, static_cast<uint32_t>((input_row_bytes + 4095) / 4096));
            if (L::feature(a) != nullptr) {
                vector::prefetch_to_l2(L::feature(a) + static_cast<size_t>(i + 1) * feature_row_bytes, 4096, 4096,
                                       static_cast<uint32_t>((feature_row_bytes + 4095) / 4096));
            }
        }

        const float * h[2] = {nullptr, nullptr};
        const int needed[2] = {row.i0, row.i1};
        for (int n = 0; n < 2; n++) {
            const int s = held[0] == needed[n] ? 0 : held[1] == needed[n] ? 1 : -1;
            if (s >= 0) {
                h[n] = slots[s];
                continue;
            }

            const int victim = held[0] != needed[1 - n] ? 0 : 1;
            horizontal_context_row<L>(a, job, needed[n], slots[victim]);
            held[victim] = needed[n];
            h[n] = slots[victim];
        }

        vertical_context_row<L>(a, job, i, h[0], h[1]);
    }
}

struct ContextSlots : schedule::Staging<float> {
    static size_t count(const ContextArguments & a) {
        return 2 * horizontal_floats(a.output_width, a.channels) + 2 * static_cast<size_t>(a.channels);
    }
};

template <class A, ContextCodesLayout<A> L>
struct ContextBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<ContextSlots> slots) {
        float * horizontal = slots.data;
        auto * quantizer =
            reinterpret_cast<Vector<float> *>(horizontal + 2 * horizontal_floats(L::output_width(a), L::channels(a)));
        const int groups = L::channels(a) / 32;
        for (int g = 0; g < groups; g++) {
            quantizer[g] = vector::load_unaligned(L::R(a) + 32 * g);
            quantizer[groups + g] = vector::load_unaligned(L::Zq(a) + 32 * g);
        }
        const ContextJob job{L::taps(a), L::taps(a) + L::output_width(a), quantizer, quantizer + groups};
        context_band<L>(a, job, unit.index, horizontal);
    }
};

struct ContextLanes {
    static int units(const ContextArguments &) { return kLanes; }
};

using ContextSchedule = Rowwise<ContextArguments, ContextBands<ContextArguments, ContextLayout>, ContextLanes>;

constexpr float kEvenCoefficients[4] = {-0.03515625f, 0.26171875f, 0.87890625f, -0.10546875f};
constexpr float kOddCoefficients[4] = {-0.10546875f, 0.87890625f, 0.26171875f, -0.03515625f};

struct HorizontalJob {
    const float * previous;
    int width;
    int height;
    float * horizontal;
};

struct HorizontalLayout {
    static const float * previous(const HorizontalJob & a) { return a.previous; }
    static int width(const HorizontalJob & a) { return a.width; }
    static float * horizontal(const HorizontalJob & a) { return a.horizontal; }
};

template <class L, class A>
concept HorizontalLogitsLayout = requires(const A & a) {
    { L::previous(a) } -> std::convertible_to<const float *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::horizontal(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires HorizontalLogitsLayout<L, A>
void horizontal_row(const A & a, int r) {
    const int input_width = L::width(a) / 2;
    const float * row = L::previous(a) + static_cast<size_t>(r) * input_width;

    alignas(128) float padded[kMaximumSide / 2 + 128];
    float * x = padded + 32;
    for (int k = -2; k < input_width + 34; k++) x[k] = row[k < 0 ? 0 : k < input_width ? k : input_width - 1];

    float * out = L::horizontal(a) + static_cast<size_t>(r) * L::width(a);
    Vector<float> even_coefficients[4];
    Vector<float> odd_coefficients[4];
    for (int k = 0; k < 4; k++) {
        even_coefficients[k] = Vector<float>::splat(kEvenCoefficients[k]);
        odd_coefficients[k] = Vector<float>::splat(kOddCoefficients[k]);
    }

    for (int m = 0; m < input_width; m += 32) {
        const auto at = [&](int d) { return vector::load_unaligned(x + m + d); };
        Vector<float> even = even_coefficients[0] * at(-2);
        Vector<float> odd = odd_coefficients[0] * at(-1);
        for (int k = 1; k < 4; k++) {
            even = even + even_coefficients[k] * at(k - 2);
            odd = odd + odd_coefficients[k] * at(k - 1);
        }

        const VectorPair<float> interleaved = interleave(odd, even);
        const int count = 2 * (input_width - m < 32 ? input_width - m : 32);
        if (count == 64) {
            store_unaligned(out + 2 * m, interleaved.low());
            store_unaligned(out + 2 * m + 32, interleaved.high());
        } else {
            alignas(128) float values[64];
            store(values, interleaved.low());
            store(values + 32, interleaved.high());
            memcpy(out + 2 * m, values, static_cast<size_t>(count) * 4);
        }
    }
}

template <class A, HorizontalLogitsLayout<A> L>
struct HorizontalRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { horizontal_row<L>(a, unit.index); }
};

struct HorizontalUnits {
    static int units(const HorizontalJob & a) { return a.height / 2; }
};

using HorizontalSchedule = Rowwise<HorizontalJob, HorizontalRows<HorizontalJob, HorizontalLayout>, HorizontalUnits>;

struct VerticalJob {
    const float * horizontal;
    int width;
    int height;
    const float * deltas;
    int delta_stride;
    float * logits;
};

struct VerticalLayout {
    static const float * horizontal(const VerticalJob & a) { return a.horizontal; }
    static int width(const VerticalJob & a) { return a.width; }
    static int height(const VerticalJob & a) { return a.height; }
    static const float * deltas(const VerticalJob & a) { return a.deltas; }
    static int delta_stride(const VerticalJob & a) { return a.delta_stride; }
    static float * logits(const VerticalJob & a) { return a.logits; }
};

template <class L, class A>
concept UpsampledLogitsLayout = requires(const A & a) {
    { L::horizontal(a) } -> std::convertible_to<const float *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::deltas(a) } -> std::convertible_to<const float *>;
    { L::delta_stride(a) } -> std::convertible_to<int>;
    { L::logits(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires UpsampledLogitsLayout<L, A>
void vertical_row(const A & a, int i) {
    const int input_height = L::height(a) / 2;
    const int m = i / 2;
    const bool even = i % 2 == 0;
    const float * coefficients = even ? kEvenCoefficients : kOddCoefficients;

    const float * rows[4];
    for (int k = 0; k < 4; k++) {
        int r = m + (even ? k - 2 : k - 1);
        r = r < 0 ? 0 : r >= input_height ? input_height - 1 : r;
        rows[k] = L::horizontal(a) + static_cast<size_t>(r) * L::width(a);
    }
    Vector<float> c[4];
    for (int k = 0; k < 4; k++) c[k] = Vector<float>::splat(coefficients[k]);
    float * out = L::logits(a) + static_cast<size_t>(i) * L::width(a);
    const float * delta_row = L::deltas(a) + static_cast<size_t>(i) * L::width(a) * L::delta_stride(a);

    for (int j = 0; j < L::width(a); j += 32) {
        const auto at = [&](int k) { return vector::load_unaligned(rows[k] + j); };
        Vector<float> v = c[0] * at(0);
        for (int k = 1; k < 4; k++) v = v + c[k] * at(k);
        const int count = L::width(a) - j < 32 ? L::width(a) - j : 32;

        if (L::delta_stride(a) == 8) {
            const float * d = delta_row + static_cast<size_t>(j) * 8;
            Vector<float> quarters[4];
            for (int k = 0; k < 4; k++) {
                quarters[k] =
                    deinterleave(vector::load_unaligned(d + 64 * k + 32), vector::load_unaligned(d + 64 * k)).low();
            }
            const Vector<float> halves[2] = {deinterleave(quarters[1], quarters[0]).low(),
                                             deinterleave(quarters[3], quarters[2]).low()};
            v = v + deinterleave(halves[1], halves[0]).low();
        } else {
            alignas(128) float deltas[32] = {};
            for (int k = 0; k < count; k++) deltas[k] = delta_row[static_cast<size_t>(j + k) * L::delta_stride(a)];
            v = v + vector::load(deltas);
        }

        if (count == 32) {
            store_unaligned(out + j, v);
        } else {
            alignas(128) float values[32];
            store(values, v);
            memcpy(out + j, values, static_cast<size_t>(count) * 4);
        }
    }
}

template <class A, UpsampledLogitsLayout<A> L>
struct VerticalRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { vertical_row<L>(a, unit.index); }
};

struct VerticalUnits {
    static int units(const VerticalJob & a) { return a.height; }
};

using VerticalSchedule = Rowwise<VerticalJob, VerticalRows<VerticalJob, VerticalLayout>, VerticalUnits>;

struct CopyLogitsJob {
    const float * deltas;
    int pixels;
    int delta_stride;
    float * logits;
};

struct CopyLogitsLayout {
    static const float * deltas(const CopyLogitsJob & a) { return a.deltas; }
    static int pixels(const CopyLogitsJob & a) { return a.pixels; }
    static int delta_stride(const CopyLogitsJob & a) { return a.delta_stride; }
    static float * logits(const CopyLogitsJob & a) { return a.logits; }
};

template <class L, class A>
concept CopiedLogitsLayout = requires(const A & a) {
    { L::deltas(a) } -> std::convertible_to<const float *>;
    { L::pixels(a) } -> std::convertible_to<int>;
    { L::delta_stride(a) } -> std::convertible_to<int>;
    { L::logits(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires CopiedLogitsLayout<L, A>
void copy_logit_block(const A & a, int item) {
    const int end =
        (item + 1) * kCopyLogitsItemPixels < L::pixels(a) ? (item + 1) * kCopyLogitsItemPixels : L::pixels(a);
    for (int p = item * kCopyLogitsItemPixels; p < end; p++) {
        L::logits(a)[p] = L::deltas(a)[static_cast<size_t>(p) * L::delta_stride(a)];
    }
}

template <class A, CopiedLogitsLayout<A> L>
struct CopyLogitBlocks {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { copy_logit_block<L>(a, unit.index); }
};

struct CopyLogitsUnits {
    static int units(const CopyLogitsJob & a) { return (a.pixels + kCopyLogitsItemPixels - 1) / kCopyLogitsItemPixels; }
};

using CopyLogitsSchedule = Rowwise<CopyLogitsJob, CopyLogitBlocks<CopyLogitsJob, CopyLogitsLayout>, CopyLogitsUnits>;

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

struct DescriptionLayout {
    static const float * previous(const DescriptionJob & a) { return a.previous; }
    static int previous_width(const DescriptionJob & a) { return a.previous_width; }
    static const float * deltas(const DescriptionJob & a) { return a.deltas; }
    static int width(const DescriptionJob & a) { return a.width; }
    static float * descriptions(const DescriptionJob & a) { return a.descriptions; }
    static const BilinearTap * columns(const DescriptionJob & a) { return a.columns; }
    static const BilinearTap * rows(const DescriptionJob & a) { return a.rows; }
};

template <class L, class A>
concept UpsampledDescriptionsLayout = requires(const A & a) {
    { L::previous(a) } -> std::convertible_to<const float *>;
    { L::previous_width(a) } -> std::convertible_to<int>;
    { L::deltas(a) } -> std::convertible_to<const float *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::descriptions(a) } -> std::convertible_to<float *>;
    { L::columns(a) } -> std::convertible_to<const BilinearTap *>;
    { L::rows(a) } -> std::convertible_to<const BilinearTap *>;
};

template <class L, class A>
    requires UpsampledDescriptionsLayout<L, A>
void description_row(const A & a, int i) {
    const BilinearTap row = L::rows(a)[i];
    const Vector<float> b0 = Vector<float>::splat(row.l0);
    const Vector<float> b1 = Vector<float>::splat(row.l1);

    for (int j = 0; j < L::width(a); j++) {
        const BilinearTap column = L::columns(a)[j];
        const Vector<float> a0 = Vector<float>::splat(column.l0);
        const Vector<float> a1 = Vector<float>::splat(column.l1);
        const auto at = [&](int r, int c, int g) {
            return vector::load(L::previous(a) + (static_cast<size_t>(r) * L::previous_width(a) + c) * 256 + 32 * g);
        };
        const size_t pixel = static_cast<size_t>(i) * L::width(a) + j;
        const auto * d = vector::vectors(L::deltas(a) + pixel * 256);
        auto * out = vector::vectors(L::descriptions(a) + pixel * 256);

        for (int g = 0; g < 8; g++) {
            const Vector<float> t0 = a0 * at(row.i0, column.i0, g) + a1 * at(row.i0, column.i1, g);
            const Vector<float> t1 = a0 * at(row.i1, column.i0, g) + a1 * at(row.i1, column.i1, g);
            const Vector<float> up = b0 * t0 + b1 * t1;
            out[g] = up + d[g];
        }
    }
}

template <class A, UpsampledDescriptionsLayout<A> L>
struct DescriptionRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { description_row<L>(a, unit.index); }
};

struct DescriptionUnits {
    static int units(const DescriptionJob & a) { return a.height; }
};

using DescriptionSchedule =
    Rowwise<DescriptionJob, DescriptionRows<DescriptionJob, DescriptionLayout>, DescriptionUnits>;

struct ConcatenationJob {
    const uint8_t * first;
    int first_channels;
    const uint8_t * second;
    int second_channels;
    int pixels;
    uint8_t * output;
    int output_channels;
};

struct ConcatenationLayout {
    static const uint8_t * first(const ConcatenationJob & a) { return a.first; }
    static int first_channels(const ConcatenationJob & a) { return a.first_channels; }
    static const uint8_t * second(const ConcatenationJob & a) { return a.second; }
    static int second_channels(const ConcatenationJob & a) { return a.second_channels; }
    static int pixels(const ConcatenationJob & a) { return a.pixels; }
    static uint8_t * output(const ConcatenationJob & a) { return a.output; }
    static int output_channels(const ConcatenationJob & a) { return a.output_channels; }
};

template <class L, class A>
concept ConcatenatedPixelsLayout = requires(const A & a) {
    { L::first(a) } -> std::convertible_to<const uint8_t *>;
    { L::first_channels(a) } -> std::convertible_to<int>;
    { L::second(a) } -> std::convertible_to<const uint8_t *>;
    { L::second_channels(a) } -> std::convertible_to<int>;
    { L::pixels(a) } -> std::convertible_to<int>;
    { L::output(a) } -> std::convertible_to<uint8_t *>;
    { L::output_channels(a) } -> std::convertible_to<int>;
};

template <class L, class A>
    requires ConcatenatedPixelsLayout<L, A>
void concatenate_pixels(const A & a, int item) {
    const int end =
        (item + 1) * kConcatenateItemPixels < L::pixels(a) ? (item + 1) * kConcatenateItemPixels : L::pixels(a);
    const int tail = L::output_channels(a) - L::first_channels(a) - L::second_channels(a);

    int p = item * kConcatenateItemPixels;
    if (L::first_channels(a) == 64 && L::second_channels(a) == 64 && L::output_channels(a) == 128) {
        const Mask first_half = Mask::first_bytes(64);
        for (; p < end; p++) {
            const Vector<uint8_t> first = vector::load_unaligned(L::first(a) + static_cast<size_t>(p) * 64);
            const Vector<uint8_t> second = vector::load_unaligned(L::second(a) + static_cast<size_t>(p) * 64);
            store_unaligned(L::output(a) + static_cast<size_t>(p) * 128,
                            select(first_half, first, rotate_right_bytes(second, 64)));
        }
    } else if (L::first_channels(a) == 32 && L::second_channels(a) == 32 && L::output_channels(a) == 64) {
        for (; p + 1 < end; p += 2) {
            const Vector<uint8_t> first = vector::load_unaligned(L::first(a) + static_cast<size_t>(p) * 32);
            const Vector<uint8_t> second = vector::load_unaligned(L::second(a) + static_cast<size_t>(p) * 32);
            store_unaligned(L::output(a) + static_cast<size_t>(p) * 64, interleave_chunks<32>(second, first).low());
        }
    }

    for (; p < end; p++) {
        uint8_t * o = L::output(a) + static_cast<size_t>(p) * L::output_channels(a);
        memcpy(o, L::first(a) + static_cast<size_t>(p) * L::first_channels(a), L::first_channels(a));
        memcpy(o + L::first_channels(a), L::second(a) + static_cast<size_t>(p) * L::second_channels(a),
               L::second_channels(a));
        if (tail > 0) memset(o + L::first_channels(a) + L::second_channels(a), 0, tail);
    }
}

template <class A, ConcatenatedPixelsLayout<A> L>
struct ConcatenationItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { concatenate_pixels<L>(a, unit.index); }
};

struct ConcatenationUnits {
    static int units(const ConcatenationJob & a) {
        return (a.pixels + kConcatenateItemPixels - 1) / kConcatenateItemPixels;
    }
};

using ConcatenationSchedule =
    Rowwise<ConcatenationJob, ConcatenationItems<ConcatenationJob, ConcatenationLayout>, ConcatenationUnits>;

inline Vector<float> load_lanes(const float * values, int count, Vector<float> fill) {
    const Vector<float> v = vector::load_unaligned(values);
    return count < 32 ? select(Mask::first_bytes(4 * count), v, fill) : v;
}

struct MaximumJob {
    const float * logits;
    int height;
    int width;
    float * row_maxima;
};

struct MaximumLayout {
    static const float * logits(const MaximumJob & a) { return a.logits; }
    static int width(const MaximumJob & a) { return a.width; }
    static float * row_maxima(const MaximumJob & a) { return a.row_maxima; }
};

template <class L, class A>
concept RowMaximaLayout = requires(const A & a) {
    { L::logits(a) } -> std::convertible_to<const float *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::row_maxima(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires RowMaximaLayout<L, A>
void row_maximum(const A & a, int y) {
    const float * row = L::logits(a) + static_cast<size_t>(y) * L::width(a);
    const Vector<float> first = Vector<float>::splat(row[0]);

    Vector<float> m = first;
    for (int x = 0; x < L::width(a); x += 32) {
        m = max(m, load_lanes(row + x, L::width(a) - x < 32 ? L::width(a) - x : 32, first));
    }
    for (int shift = 16; shift >= 1; shift /= 2) m = max(m, rotate_right_bytes(m, 4 * shift));

    alignas(128) float lanes[32];
    store(lanes, m);
    L::row_maxima(a)[y] = lanes[0];
}

template <class A, RowMaximaLayout<A> L>
struct MaximumRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { row_maximum<L>(a, unit.index); }
};

struct MaximumUnits {
    static int units(const MaximumJob & a) { return a.height; }
};

using MaximumSchedule = Rowwise<MaximumJob, MaximumRows<MaximumJob, MaximumLayout>, MaximumUnits>;

struct ExponentialJob {
    const float * logits;
    int height;
    int width;
    float maximum;
    float * exponentials;
    float * row_totals;
};

struct ExponentialLayout {
    static const float * logits(const ExponentialJob & a) { return a.logits; }
    static int width(const ExponentialJob & a) { return a.width; }
    static float maximum(const ExponentialJob & a) { return a.maximum; }
    static float * exponentials(const ExponentialJob & a) { return a.exponentials; }
    static float * row_totals(const ExponentialJob & a) { return a.row_totals; }
};

template <class L, class A>
concept RowExponentialsLayout = requires(const A & a) {
    { L::logits(a) } -> std::convertible_to<const float *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::maximum(a) } -> std::convertible_to<float>;
    { L::exponentials(a) } -> std::convertible_to<float *>;
    { L::row_totals(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires RowExponentialsLayout<L, A>
void exponential_row(const A & a, int y) {
    const float * row = L::logits(a) + static_cast<size_t>(y) * L::width(a);
    float * e = L::exponentials(a) + static_cast<size_t>(y) * L::width(a);
    const Vector<float> maximum = Vector<float>::splat(L::maximum(a));
    const Vector<float> log2e = Vector<float>::splat(kLog2e);

    Vector<float> lanes = Vector<float>::zero();
    for (int x = 0; x < L::width(a); x += 32) {
        const int count = L::width(a) - x < 32 ? L::width(a) - x : 32;
        const Vector<float> d = load_lanes(row + x, count, Vector<float>::zero()) - maximum;
        Vector<float> v = vector::exp2(d * log2e);

        if (count < 32) {
            v = select(Mask::first_bytes(4 * count), v, Vector<float>::zero());
            alignas(128) float values[32];
            store(values, v);
            memcpy(e + x, values, static_cast<size_t>(count) * 4);
        } else {
            store_unaligned(e + x, v);
        }
        lanes = lanes + v;
    }
    for (int shift = 16; shift >= 1; shift /= 2) lanes = lanes + rotate_right_bytes(lanes, 4 * shift);

    alignas(128) float total[32];
    store(total, lanes);
    L::row_totals(a)[y] = total[0];
}

template <class A, RowExponentialsLayout<A> L>
struct ExponentialRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { exponential_row<L>(a, unit.index); }
};

struct ExponentialUnits {
    static int units(const ExponentialJob & a) { return a.height; }
};

using ExponentialSchedule =
    Rowwise<ExponentialJob, ExponentialRows<ExponentialJob, ExponentialLayout>, ExponentialUnits>;

struct NmsJob {
    const float * exponentials;
    int height;
    int width;
    uint32_t * candidates;
    uint64_t * row_lists;
    int * row_counts;
    uint32_t * histograms;
    uint32_t * largest;
};

struct NmsLayout {
    static const float * exponentials(const NmsJob & a) { return a.exponentials; }
    static int height(const NmsJob & a) { return a.height; }
    static int width(const NmsJob & a) { return a.width; }
    static uint32_t * candidates(const NmsJob & a) { return a.candidates; }
    static uint64_t * row_lists(const NmsJob & a) { return a.row_lists; }
    static int * row_counts(const NmsJob & a) { return a.row_counts; }
    static uint32_t * histograms(const NmsJob & a) { return a.histograms; }
    static uint32_t * largest(const NmsJob & a) { return a.largest; }
};

template <class L, class A>
concept NmsCandidatesLayout = requires(const A & a) {
    { L::exponentials(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::candidates(a) } -> std::convertible_to<uint32_t *>;
    { L::row_lists(a) } -> std::convertible_to<uint64_t *>;
    { L::row_counts(a) } -> std::convertible_to<int *>;
    { L::histograms(a) } -> std::convertible_to<uint32_t *>;
    { L::largest(a) } -> std::convertible_to<uint32_t *>;
};

template <class L, class A>
    requires NmsCandidatesLayout<L, A>
void nms_row(const A & a, int y, uint32_t * histogram, uint32_t & largest) {
    const int width = L::width(a);
    const float * rows[3];
    for (int k = 0; k < 3; k++) {
        const int r = y - 1 + k;
        rows[k] = r >= 0 && r < L::height(a) ? L::exponentials(a) + static_cast<size_t>(r) * width : nullptr;
    }
    uint32_t * candidates = L::candidates(a) + static_cast<size_t>(y) * width;
    uint64_t * list = L::row_lists(a) + static_cast<size_t>(y) * width;
    int listed = 0;

    const Vector<float> zero = Vector<float>::zero();
    const Vector<uint32_t> one = Vector<uint32_t>::splat(1);
    Vector<float> previous[3] = {zero, zero, zero};
    Vector<float> current[3];
    for (int k = 0; k < 3; k++) {
        current[k] = rows[k] != nullptr ? load_lanes(rows[k], width < 32 ? width : 32, zero) : zero;
    }
    Vector<uint32_t> zero_maxima = reinterpret<uint32_t>(zero);
    for (int x = 0; x < width; x += 32) {
        const int count = width - x < 32 ? width - x : 32;
        Vector<float> m = current[1];
        Vector<float> next[3];
        for (int k = 0; k < 3; k++) {
            next[k] = rows[k] != nullptr && x + 32 < width
                          ? load_lanes(rows[k] + x + 32, width - x - 32 < 32 ? width - x - 32 : 32, zero)
                          : zero;
            const Vector<float> left = slide_up(current[k], previous[k], 4);
            const Vector<float> right = slide_down(next[k], current[k], 4);
            m = max(m, max(current[k], max(left, right)));
        }

        const Vector<float> centre = current[1];
        Mask maximum = reinterpret<int32_t>(centre) == reinterpret<int32_t>(m);
        if (count < 32) maximum = maximum & Mask::first_bytes(4 * count);
        const Vector<uint32_t> codes = reinterpret<uint32_t>(select(maximum, centre, zero));
        if (count == 32) {
            store_unaligned(candidates + x, codes);
        } else {
            alignas(128) uint32_t values[32];
            store(values, codes);
            memcpy(candidates + x, values, static_cast<size_t>(count) * 4);
        }

        const Mask at_zero = maximum & (reinterpret<int32_t>(centre) == reinterpret<int32_t>(zero));
        zero_maxima = zero_maxima + select(at_zero, one, reinterpret<uint32_t>(zero));
        const Mask positive = and_not(maximum, reinterpret<int32_t>(centre) == reinterpret<int32_t>(zero));
        if (any_lane(positive)) {
            alignas(128) uint32_t values[32];
            store(values, reinterpret<uint32_t>(select(positive, centre, zero)));
            for (int i = 0; i < count; i++) {
                if (values[i] != 0) {
                    histogram[values[i] >> 16]++;
                    if (values[i] > largest) largest = values[i];
                    const auto index = static_cast<uint32_t>(static_cast<size_t>(y) * width + x + i);
                    list[listed++] = (static_cast<uint64_t>(values[i]) << 32) | (0xFFFFFFFFu - index);
                }
            }
        }

        for (int k = 0; k < 3; k++) {
            previous[k] = current[k];
            current[k] = next[k];
        }
    }

    L::row_counts(a)[y] = listed;
    alignas(128) uint32_t lane_counts[32];
    store(lane_counts, zero_maxima);
    uint32_t zeros = 0;
    for (int i = 0; i < 32; i++) zeros += lane_counts[i];
    histogram[0] += zeros;
}

template <class A, NmsCandidatesLayout<A> L>
struct NmsBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const int band = unit.index;
        uint32_t * histogram = L::histograms(a) + static_cast<size_t>(band) * kBuckets;
        memset(histogram, 0, kBuckets * sizeof(uint32_t));
        uint32_t & largest = L::largest(a)[32 * band];
        largest = 0;
        const int end = L::height(a) * (band + 1) / kLanes;
        for (int y = L::height(a) * band / kLanes; y < end; y++) nms_row<L>(a, y, histogram, largest);
    }
};

struct NmsLanes {
    static int units(const NmsJob &) { return kLanes; }
};

using NmsSchedule = Rowwise<NmsJob, NmsBands<NmsJob, NmsLayout>, NmsLanes>;

struct PositionJob {
    const float * logits;
    int height;
    int width;
    int count;
    const int * chosen;
    const float * values;
    float total;
    float * positions;
    float * scores;
};

struct PositionLayout {
    static const float * logits(const PositionJob & a) { return a.logits; }
    static int height(const PositionJob & a) { return a.height; }
    static int width(const PositionJob & a) { return a.width; }
    static int count(const PositionJob & a) { return a.count; }
    static const int * chosen(const PositionJob & a) { return a.chosen; }
    static const float * values(const PositionJob & a) { return a.values; }
    static float total(const PositionJob & a) { return a.total; }
    static float * positions(const PositionJob & a) { return a.positions; }
    static float * scores(const PositionJob & a) { return a.scores; }
};

template <class L, class A>
concept KeypointPositionsLayout = requires(const A & a) {
    { L::logits(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::chosen(a) } -> std::convertible_to<const int *>;
    { L::values(a) } -> std::convertible_to<const float *>;
    { L::total(a) } -> std::convertible_to<float>;
    { L::positions(a) } -> std::convertible_to<float *>;
    { L::scores(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires KeypointPositionsLayout<L, A>
void position_block(const A & a, int item) {
    const float * logits = L::logits(a);
    const int height = L::height(a);
    const int width = L::width(a);
    const int count = L::count(a);
    const int * chosen = L::chosen(a);
    const float * values = L::values(a);
    const float total = L::total(a);
    float * positions = L::positions(a);
    float * scores = L::scores(a);
    const float ux = 2.0f / static_cast<float>(width);
    const float uy = 2.0f / static_cast<float>(height);
    const int first = kItemKeypoints * item;

    alignas(128) float patch[9][32] = {};
    const int lanes = count - first < kItemKeypoints ? count - first : kItemKeypoints;
    for (int i = 0; i < lanes; i++) {
        const int p = chosen[first + i];
        const int y = p / width, x = p % width;
        for (int k = 0; k < 9; k++) {
            const int yy = y + k / 3 - 1, xx = x + k % 3 - 1;
            patch[k][i] =
                yy >= 0 && yy < height && xx >= 0 && xx < width ? logits[static_cast<size_t>(yy) * width + xx] : 0.0f;
        }
    }

    Vector<float> z[9];
    for (int k = 0; k < 9; k++) z[k] = vector::load(patch[k]) * 2.0f;
    Vector<float> m = z[0];
    for (int k = 1; k < 9; k++) m = max(m, z[k]);
    Vector<float> w[9];
    for (int k = 0; k < 9; k++) w[k] = vector::exp2((z[k] - m) * kLog2e);
    Vector<float> total_w = w[0];
    for (int k = 1; k < 9; k++) total_w = total_w + w[k];

    Vector<float> num_x = Vector<float>::zero();
    Vector<float> num_y = Vector<float>::zero();
    for (int k = 0; k < 9; k++) {
        const float dx = ux * static_cast<float>(k % 3 - 1);
        const float dy = uy * static_cast<float>(k / 3 - 1);
        const Vector<float> tx = w[k] * dx;
        const Vector<float> ty = w[k] * dy;
        num_x = k == 0 ? tx : num_x + tx;
        num_y = k == 0 ? ty : num_y + ty;
    }

    alignas(128) float sums[3][32];
    store(sums[0], total_w);
    store(sums[1], num_x);
    store(sums[2], num_y);
    for (int i = 0; i < lanes; i++) {
        const int index = first + i;
        const int p = chosen[index];
        const int y = p / width, x = p % width;

        float xn = 2.0f * static_cast<float>(x);
        xn = xn + 1.0f;
        xn = xn / static_cast<float>(width);
        xn = xn - 1.0f;
        float yn = 2.0f * static_cast<float>(y);
        yn = yn + 1.0f;
        yn = yn / static_cast<float>(height);
        yn = yn - 1.0f;

        const float offset_x = sums[1][i] / sums[0][i];
        const float offset_y = sums[2][i] / sums[0][i];
        positions[2 * index] = xn + offset_x;
        positions[2 * index + 1] = yn + offset_y;
        scores[index] = values[index] / total;
    }
}

template <class A, KeypointPositionsLayout<A> L>
struct PositionBlocks {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { position_block<L>(a, unit.index); }
};

struct PositionUnits {
    static int units(const PositionJob & a) { return (a.count + kItemKeypoints - 1) / kItemKeypoints; }
};

using PositionSchedule = Rowwise<PositionJob, PositionBlocks<PositionJob, PositionLayout>, PositionUnits>;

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

struct SampleLayout {
    static const float * keypoints(const SampleJob & a) { return a.keypoints; }
    static int height(const SampleJob & a) { return a.height; }
    static int width(const SampleJob & a) { return a.width; }
    static int width2(const SampleJob & a) { return a.width2; }
    static const BilinearTap * rows21(const SampleJob & a) { return a.rows21; }
    static const BilinearTap * columns21(const SampleJob & a) { return a.columns21; }
    static Sample * samples(const SampleJob & a) { return a.samples; }
    static int * pixels2(const SampleJob & a) { return a.pixels2; }
    static int * pixels1(const SampleJob & a) { return a.pixels1; }
};

template <class L, class A>
concept KeypointSamplesLayout = requires(const A & a) {
    { L::keypoints(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::width2(a) } -> std::convertible_to<int>;
    { L::rows21(a) } -> std::convertible_to<const BilinearTap *>;
    { L::columns21(a) } -> std::convertible_to<const BilinearTap *>;
    { L::samples(a) } -> std::convertible_to<Sample *>;
    { L::pixels2(a) } -> std::convertible_to<int *>;
    { L::pixels1(a) } -> std::convertible_to<int *>;
};

template <class L, class A>
    requires KeypointSamplesLayout<L, A>
void sample_keypoint(const A & a, int k) {
    const int width = L::width(a);
    const int height = L::height(a);
    const int width2 = L::width2(a);

    const float xn = L::keypoints(a)[2 * k];
    const float yn = L::keypoints(a)[2 * k + 1];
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

    Sample & s = L::samples(a)[k];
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
        L::pixels1(a)[k * kCorners + c] = inside ? y * width + x : 0;

        const BilinearTap row = L::rows21(a)[inside ? y : 0];
        const BilinearTap column = L::columns21(a)[inside ? x : 0];
        int * sources = L::pixels2(a) + (k * kCorners + c) * kSources;
        sources[0] = row.i0 * width2 + column.i0;
        sources[1] = row.i0 * width2 + column.i1;
        sources[2] = row.i1 * width2 + column.i0;
        sources[3] = row.i1 * width2 + column.i1;
    }
}

template <class A, KeypointSamplesLayout<A> L>
struct SampleKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { sample_keypoint<L>(a, unit.index); }
};

struct SampleUnits {
    static int units(const SampleJob & a) { return a.count; }
};

using SampleSchedule = Rowwise<SampleJob, SampleKeypoints<SampleJob, SampleLayout>, SampleUnits>;

struct GatherJob {
    const uint8_t * map;
    int channels;
    const int * pixels;
    int count;
    uint8_t * rows;
};

struct GatherLayout {
    static const uint8_t * map(const GatherJob & a) { return a.map; }
    static int channels(const GatherJob & a) { return a.channels; }
    static const int * pixels(const GatherJob & a) { return a.pixels; }
    static int count(const GatherJob & a) { return a.count; }
    static uint8_t * rows(const GatherJob & a) { return a.rows; }
};

template <class L, class A>
concept GatheredRowsLayout = requires(const A & a) {
    { L::map(a) } -> std::convertible_to<const uint8_t *>;
    { L::channels(a) } -> std::convertible_to<int>;
    { L::pixels(a) } -> std::convertible_to<const int *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::rows(a) } -> std::convertible_to<uint8_t *>;
};

template <class L, class A>
    requires GatheredRowsLayout<L, A>
void gather_rows(const A & a, int item) {
    const int first = item * kGatherWidth;

    for (int r = first; r < first + kGatherWidth; r++) {
        uint8_t * out = L::rows(a) + static_cast<size_t>(r) * L::channels(a);
        if (r < L::count(a)) {
            memcpy(out, L::map(a) + static_cast<size_t>(L::pixels(a)[r]) * L::channels(a), L::channels(a));
        } else {
            memset(out, 0, L::channels(a));
        }
    }
}

template <class A, GatheredRowsLayout<A> L>
struct GatherItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { gather_rows<L>(a, unit.index); }
};

struct GatherUnits {
    static int units(const GatherJob & a) { return (a.count + kGatherWidth - 1) / kGatherWidth; }
};

using GatherSchedule = Rowwise<GatherJob, GatherItems<GatherJob, GatherLayout>, GatherUnits>;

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

struct CombineLayout {
    static const Sample * samples(const CombineJob & a) { return a.samples; }
    static int count(const CombineJob & a) { return a.count; }
    static int width(const CombineJob & a) { return a.width; }
    static int width4(const CombineJob & a) { return a.width4; }
    static const BilinearTap * rows21(const CombineJob & a) { return a.rows21; }
    static const BilinearTap * columns21(const CombineJob & a) { return a.columns21; }
    static const BilinearTap * rows42(const CombineJob & a) { return a.rows42; }
    static const BilinearTap * columns42(const CombineJob & a) { return a.columns42; }
    static const float * f4(const CombineJob & a) { return a.f4; }
    static const float * d2(const CombineJob & a) { return a.d2; }
    static const float * d1(const CombineJob & a) { return a.d1; }
    static float * descriptors(const CombineJob & a) { return a.descriptors; }
};

template <class L, class A>
concept CombinedDescriptorsLayout = requires(const A & a) {
    { L::samples(a) } -> std::convertible_to<const Sample *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::width4(a) } -> std::convertible_to<int>;
    { L::rows21(a) } -> std::convertible_to<const BilinearTap *>;
    { L::columns21(a) } -> std::convertible_to<const BilinearTap *>;
    { L::rows42(a) } -> std::convertible_to<const BilinearTap *>;
    { L::columns42(a) } -> std::convertible_to<const BilinearTap *>;
    { L::f4(a) } -> std::convertible_to<const float *>;
    { L::d2(a) } -> std::convertible_to<const float *>;
    { L::d1(a) } -> std::convertible_to<const float *>;
    { L::descriptors(a) } -> std::convertible_to<float *>;
};

enum class Region { kHalfDeltas, kQuarterPixels, kCornerDeltas };

template <class L, class A>
    requires CombinedDescriptorsLayout<L, A>
void prefetch_keypoint(const A & a, int k, Region region) {
    if (k >= L::count(a)) return;

    if (region == Region::kHalfDeltas) {
        vector::prefetch_to_l2(L::d2(a) + static_cast<size_t>(k) * kCorners * kSources * kDimensions, 4096, 4096,
                               kCorners * kSources * kDimensions * 4 / 4096);
    } else if (region == Region::kCornerDeltas) {
        vector::prefetch_to_l2(L::d1(a) + static_cast<size_t>(k) * kCorners * kDimensions, 4096, 4096,
                               kCorners * kDimensions * 4 / 4096);
    } else {
        const Sample & s = L::samples(a)[k];
        for (int c = 0; c < kCorners; c++) {
            if (s.corners[c] < 0) continue;

            const BilinearTap row = L::rows21(a)[s.corners[c] / L::width(a)];
            const BilinearTap column = L::columns21(a)[s.corners[c] % L::width(a)];
            const int first_row = L::rows42(a)[row.i0].i0;
            const int last_row = L::rows42(a)[row.i1].i1;
            const int first_column = L::columns42(a)[column.i0].i0;
            const int last_column = L::columns42(a)[column.i1].i1;
            vector::prefetch_to_l2(
                L::f4(a) + (static_cast<size_t>(first_row) * L::width4(a) + first_column) * kDimensions,
                static_cast<uint32_t>(last_column - first_column + 1) * kDimensions * 4,
                static_cast<uint32_t>(L::width4(a)) * kDimensions * 4, static_cast<uint32_t>(last_row - first_row + 1));
            break;
        }
    }
}

template <class L, class A>
    requires CombinedDescriptorsLayout<L, A>
void combine_keypoint(const A & a, int k) {
    const int ahead = k + 2 * kLanes;
    prefetch_keypoint<L>(a, ahead, Region::kHalfDeltas);

    const Sample & s = L::samples(a)[k];
    Vector<float> total[8];
    bool started = false;
    for (int c = 0; c < kCorners; c++) {
        if (s.corners[c] < 0) continue;

        const int y = s.corners[c] / L::width(a);
        const int x = s.corners[c] % L::width(a);
        const BilinearTap row = L::rows21(a)[y];
        const BilinearTap column = L::columns21(a)[x];

        Vector<float> f2[kSources][8];
        const int rs[kSources] = {row.i0, row.i0, row.i1, row.i1};
        const int cs[kSources] = {column.i0, column.i1, column.i0, column.i1};
        for (int q = 0; q < kSources; q++) {
            const BilinearTap row4 = L::rows42(a)[rs[q]];
            const BilinearTap column4 = L::columns42(a)[cs[q]];
            const Vector<float> a0 = Vector<float>::splat(column4.l0);
            const Vector<float> a1 = Vector<float>::splat(column4.l1);
            const Vector<float> b0 = Vector<float>::splat(row4.l0);
            const Vector<float> b1 = Vector<float>::splat(row4.l1);
            const auto * d2 =
                vector::vectors(L::d2(a) + ((static_cast<size_t>(k) * kCorners + c) * kSources + q) * kDimensions);
            const auto at = [&](int r, int cc, int g) {
                return vector::load(L::f4(a) + (static_cast<size_t>(r) * L::width4(a) + cc) * kDimensions + 32 * g);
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
        const auto * d1 = vector::vectors(L::d1(a) + (static_cast<size_t>(k) * kCorners + c) * kDimensions);
        for (int g = 0; g < 8; g++) {
            const Vector<float> t0 = a0 * f2[0][g] + a1 * f2[1][g];
            const Vector<float> t1 = a0 * f2[2][g] + a1 * f2[3][g];
            const Vector<float> up = b0 * t0 + b1 * t1;
            const Vector<float> f1 = up + d1[g];
            const Vector<float> term = weight * f1;
            total[g] = started ? total[g] + term : term;
        }
        if (c == 1) prefetch_keypoint<L>(a, ahead, Region::kQuarterPixels);
        started = true;
    }

    prefetch_keypoint<L>(a, ahead, Region::kCornerDeltas);
    float * out = L::descriptors(a) + static_cast<size_t>(k) * kDimensions;
    for (int g = 0; g < 8; g++) store_unaligned(out + 32 * g, started ? total[g] : Vector<float>::zero());
}

template <class A, CombinedDescriptorsLayout<A> L>
struct CombineKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { combine_keypoint<L>(a, unit.index); }
};

struct CombineUnits {
    static int units(const CombineJob & a) { return a.count; }
};

using CombineSchedule = Rowwise<CombineJob, CombineKeypoints<CombineJob, CombineLayout>, CombineUnits>;

struct HalfJob {
    const float * descriptions;
    _Float16 * halves;
    int count;
};

struct HalfLayout {
    static const float * descriptions(const HalfJob & a) { return a.descriptions; }
    static _Float16 * halves(const HalfJob & a) { return a.halves; }
    static int count(const HalfJob & a) { return a.count; }
};

template <class L, class A>
concept HalfDescriptionsLayout = requires(const A & a) {
    { L::descriptions(a) } -> std::convertible_to<const float *>;
    { L::halves(a) } -> std::convertible_to<_Float16 *>;
    { L::count(a) } -> std::convertible_to<int>;
};

template <class L, class A>
    requires HalfDescriptionsLayout<L, A>
void convert_descriptions(const A & a, int item) {
    const int first = item * kItemDescriptions;

    for (int k = first; k < first + kItemDescriptions && k < L::count(a); k++) {
        const float * in = L::descriptions(a) + static_cast<size_t>(k) * kDimensions;
        _Float16 * out = L::halves(a) + static_cast<size_t>(k) * kDimensions;
        for (int v = 0; v < kDimensions / 64; v++) {
            store_unaligned(out + 64 * v,
                            to_float16(vector::load_unaligned(in + 64 * v), vector::load_unaligned(in + 64 * v + 32)));
        }
    }
}

template <class A, HalfDescriptionsLayout<A> L>
struct HalfItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { convert_descriptions<L>(a, unit.index); }
};

struct HalfUnits {
    static int units(const HalfJob & a) { return (a.count + kItemDescriptions - 1) / kItemDescriptions; }
};

using HalfSchedule = Rowwise<HalfJob, HalfItems<HalfJob, HalfLayout>, HalfUnits>;

struct CodeArguments {
    const float * x;
    const float * R;
    const float * Zq;
    uint8_t * codes;
    int count;
};

struct CodeLayout {
    static const float * x(const CodeArguments & a) { return a.x; }
    static const float * R(const CodeArguments & a) { return a.R; }
    static const float * Zq(const CodeArguments & a) { return a.Zq; }
    static uint8_t * codes(const CodeArguments & a) { return a.codes; }
};

template <class L, class A>
concept TokenCodesLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::R(a) } -> std::convertible_to<const float *>;
    { L::Zq(a) } -> std::convertible_to<const float *>;
    { L::codes(a) } -> std::convertible_to<uint8_t *>;
};

template <class A, TokenCodesLayout<A> L>
struct TokenCodes {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int item = unit.index;
        const auto * x = vector::vectors(L::x(a) + static_cast<size_t>(item + 1) * kHidden);
        const auto * R = vector::vectors(L::R(a));
        const auto * Zq = vector::vectors(L::Zq(a));
        const Vector<float> zero = Vector<float>::zero();
        const Vector<float> top = Vector<float>::splat(255.5f);
        auto * out = vector::vectors(L::codes(a) + static_cast<size_t>(item) * kHidden);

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

struct CodeUnits {
    static int units(const CodeArguments & a) { return a.count; }
};

using TokenCodeSchedule = Rowwise<CodeArguments, TokenCodes<CodeArguments, CodeLayout>, CodeUnits>;

struct DetectorArguments : Timing {
    const LayerWeights * weights;
    const uint8_t * image;
    int height;
    int width;
    int zero_point;
    int count;
    float * keypoints;
    float * scores;
};

struct DescriptorArguments : vision_transformer::Geometry, Timing {
    const LayerWeights * weights;
    const uint8_t * image;
    int height;
    int width;
    const _Float16 * patches;
    const float * positions;
    const float * keypoints;
    int count;
    float * descriptors;
    _Float16 * features;
    runtime::StageTimer * block_timer;
};

template <class... Edges>
using Detector = schedule::Placed<DetectorArguments, Edges...>;

template <class... Edges>
using Descriptor = schedule::Placed<DescriptorArguments, Edges...>;

constexpr int kDetectorDivisors[loma::kDetectorEncoderLayers] = {1, 2, 4, 4, 8, 8};
constexpr int kDetectorStrides[loma::kDetectorEncoderLayers] = {64, 256, 256, 512, 512, 512};
constexpr int kDescriptorDivisors[loma::kDescriptorEncoderLayers] = {1, 1, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8};
constexpr int kDescriptorStrides[loma::kDescriptorEncoderLayers] = {64,  64,  128, 256, 256, 256,
                                                                    256, 512, 512, 512, 512, 1024};

struct DetectorImage {
    using Element = uint8_t;
    static const uint8_t * address(const DetectorArguments & a) { return a.image; }
};

struct DescriptorImage {
    using Element = uint8_t;
    static const uint8_t * address(const DescriptorArguments & a) { return a.image; }
};

struct Keypoints {
    using Element = float;
    static float * address(const DetectorArguments & a) { return a.keypoints; }
    static const float * address(const DescriptorArguments & a) { return a.keypoints; }
};

struct Scores {
    using Element = float;
    static float * address(const DetectorArguments & a) { return a.scores; }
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
struct DetectorLayer : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return pixels(a.height, a.width, kDetectorDivisors[kLayer]) * kDetectorStrides[kLayer] + kSlack;
    }
};

template <int kLayer>
struct DescriptorLayer : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return pixels(a.height, a.width, kDescriptorDivisors[kLayer]) * kDescriptorStrides[kLayer] + kSlack;
    }
};

template <int kPool>
struct DetectorPool : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return pixels(a.height, a.width, 2 << kPool) * (64 << kPool) + kSlack;
    }
};

template <int kPool>
struct DescriptorPool : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return pixels(a.height, a.width, 2 << kPool) * (64 << kPool) + kSlack;
    }
};

constexpr size_t patch_count(const DescriptorArguments & a) {
    return static_cast<size_t>(a.patch_rows) * a.patch_columns;
}

struct FullInput : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) { return pixels(a.height, a.width, 1) * 128 + kSlack; }
    static constexpr size_t bytes(const DescriptorArguments & a) { return pixels(a.height, a.width, 1) * 128 + kSlack; }
};

struct PatchCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DescriptorArguments & a) { return patch_count(a) * 1024 + kSlack; }
};

struct HiddenMap : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
    static constexpr size_t bytes(const DescriptorArguments & a) {
        const size_t full = pixels(a.height, a.width, 1) * 32;
        const size_t patches = patch_count(a) * 768;
        return (full > patches ? full : patches) + kSlack;
    }
};

struct RefinerMiddle : HiddenMap {};
struct HiddenA : HiddenMap {};
struct HiddenB : HiddenMap {};

struct RefinerX0 : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
    static constexpr size_t bytes(const DescriptorArguments & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
};

struct RefinerBoth : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) { return pixels(a.height, a.width, 1) * 64 + kSlack; }
    static constexpr size_t bytes(const DescriptorArguments & a) {
        const size_t full = pixels(a.height, a.width, 1) * 64;
        const size_t patches = patch_count(a) * 1536;
        return (full > patches ? full : patches) + kSlack;
    }
};

struct ContextRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorArguments & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
    static constexpr size_t bytes(const DescriptorArguments & a) {
        const size_t full = pixels(a.height, a.width, 1) * 32;
        const size_t patches = patch_count(a) * 2048;
        return (full > patches ? full : patches) + kSlack;
    }
};

struct ScaleTaps : schedule::Tensor<BilinearTap, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return static_cast<size_t>(a.height + a.width) * sizeof(BilinearTap);
    }
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return static_cast<size_t>(a.height + a.width) * sizeof(BilinearTap);
    }
};

struct FilterPacking : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments &) { return sizeof(depthwise_int8::PackedFilter<512>); }
    static constexpr size_t bytes(const DescriptorArguments &) { return sizeof(depthwise_int8::PackedFilter<768>); }
};

struct LogitRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorArguments & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
};

template <int kScale>
    struct ScaleLogits : schedule::Tensor < float,
    kScale<3 ? schedule::Memory::kDdr : schedule::Memory::kChosen> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        if constexpr (kScale < 3) {
            return pixels(a.height, a.width, 8 >> kScale) * sizeof(float) + kSlack;
        } else {
            return (pixels(a.height, a.width, 1) + 1024) * sizeof(float);
        }
    }
};

template <int kScale>
struct HorizontalLogits : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        const int height = a.height / (8 >> kScale);
        const int width = a.width / (8 >> kScale);
        return (static_cast<size_t>(height / 2) * width + 32) * sizeof(float);
    }
};

struct Exponentials : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 256) * sizeof(float);
    }
};

struct Candidates : schedule::Tensor<uint32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 256) * sizeof(uint32_t);
    }
};

struct RowMaxima : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.height) * sizeof(float); }
};

struct RowTotals : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.height) * sizeof(float); }
};

struct RowCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.height) * sizeof(int); }
};

struct Histograms : schedule::Tensor<uint32_t, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kLanes) * kBuckets;
};

struct Largest : schedule::Tensor<uint32_t, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kLanes) * 32;
};

struct RowLists : schedule::Tensor<uint64_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 128) * sizeof(uint64_t);
    }
};

struct SelectedKeys : schedule::Tensor<uint64_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 128) * sizeof(uint64_t);
    }
};

struct Chosen : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.count) * sizeof(int); }
};

struct ChosenValues : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.count) * sizeof(float); }
};

struct SoftmaxTotals {
    float maximum;
    float total;
};

struct Softmax : schedule::Tensor<SoftmaxTotals, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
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

struct DetectorLayout {
    static constexpr DetectorArguments planned() {
        return {{nullptr, nullptr, nullptr}, nullptr, nullptr, 768, 1024, 0, 2048, nullptr, nullptr};
    }
};

struct DescriptorLayout {
    static constexpr DescriptorArguments planned() {
        return {vision_transformer::frame_geometry(1, 1 + 34 * 46, 34, 46, 1),
                {nullptr, nullptr, nullptr},
                nullptr,
                nullptr,
                476,
                644,
                nullptr,
                nullptr,
                nullptr,
                2048,
                nullptr,
                nullptr,
                nullptr};
    }
};

template <int kTensor, int kDivisor, int kStride>
struct DetectorConvolution {
    static ConvolutionValues of(const DetectorArguments & a) {
        return {a.height / kDivisor, a.width / kDivisor, convolution_weights(a.weights[kTensor]), 0, 0, kStride, 0};
    }
};

struct DetectorImageConvolution {
    static ConvolutionValues of(const DetectorArguments & a) {
        return {a.height, a.width, convolution_weights(a.weights[loma::detector_encoder(0)]), a.zero_point, 0, 64, 0};
    }
};

template <int kTensor, int kDivisor, int kStride>
struct DescriptorConvolution {
    static ConvolutionValues of(const DescriptorArguments & a) {
        return {a.height / kDivisor, a.width / kDivisor, convolution_weights(a.weights[kTensor]), 0, 0, kStride, 0};
    }
};

template <class G, int kDivisor, int kChannels, int kStride>
struct PoolOf {
    static PoolValues of(const G & a) { return {a.height / kDivisor, a.width / kDivisor, kChannels, kStride}; }
};

template <int kLayer, int kChannels, int kColumns, class Source>
using DetectorEncoding = schedule::Bound<
    Codes<kChannels, 9, kColumns>,
    DetectorConvolution<loma::detector_encoder(kLayer), kDetectorDivisors[kLayer], kDetectorStrides[kLayer]>, Source,
    DetectorLayer<kLayer>>;

template <int kLayer, int kChannels, int kColumns, class Source>
using DescriptorEncoding = schedule::Bound<
    Codes<kChannels, 9, kColumns>,
    DescriptorConvolution<loma::descriptor_encoder(kLayer), kDescriptorDivisors[kLayer], kDescriptorStrides[kLayer]>,
    Source, DescriptorLayer<kLayer>>;

using DetectorEncoder = schedule::Sequence<
    schedule::Bound<Codes<1, 9, 64>, DetectorImageConvolution, DetectorImage, DetectorLayer<0>>,
    schedule::Bound<PoolSchedule, PoolOf<DetectorArguments, 1, 64, 64>, DetectorLayer<0>, DetectorPool<0>>,
    DetectorEncoding<1, 64, 128, DetectorPool<0>>,
    schedule::Bound<PoolSchedule, PoolOf<DetectorArguments, 2, 128, 256>, DetectorLayer<1>, DetectorPool<1>>,
    DetectorEncoding<2, 128, 256, DetectorPool<1>>, DetectorEncoding<3, 256, 256, DetectorLayer<2>>,
    schedule::Bound<PoolSchedule, PoolOf<DetectorArguments, 4, 256, 512>, DetectorLayer<3>, DetectorPool<2>>,
    DetectorEncoding<4, 256, 512, DetectorPool<2>>, DetectorEncoding<5, 512, 512, DetectorLayer<4>>,
    schedule::Serial<Lap<stat::kDetectorEncoderMicroseconds>>>;

using DescriptorEncoder = schedule::Sequence<
    DescriptorEncoding<0, 1, 64, DescriptorImage>, DescriptorEncoding<1, 64, 64, DescriptorLayer<0>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorArguments, 1, 64, 64>, DescriptorLayer<1>, DescriptorPool<0>>,
    DescriptorEncoding<2, 64, 128, DescriptorPool<0>>, DescriptorEncoding<3, 128, 128, DescriptorLayer<2>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorArguments, 2, 128, 256>, DescriptorLayer<3>, DescriptorPool<1>>,
    DescriptorEncoding<4, 128, 256, DescriptorPool<1>>, DescriptorEncoding<5, 256, 256, DescriptorLayer<4>>,
    DescriptorEncoding<6, 256, 256, DescriptorLayer<5>>, DescriptorEncoding<7, 256, 256, DescriptorLayer<6>>,
    schedule::Bound<PoolSchedule, PoolOf<DescriptorArguments, 4, 256, 512>, DescriptorLayer<7>, DescriptorPool<2>>,
    DescriptorEncoding<8, 256, 512, DescriptorPool<2>>, DescriptorEncoding<9, 512, 512, DescriptorLayer<8>>,
    DescriptorEncoding<10, 512, 512, DescriptorLayer<9>>, DescriptorEncoding<11, 512, 512, DescriptorLayer<10>>,
    schedule::Serial<Lap<stat::kDescriptorEncoderMicroseconds>>>;

struct RefinerValues : Timing {
    int height;
    int width;
    const LayerWeights * weights;
};

template <int kPart, int kOffset, int kStride>
struct PointwiseOf {
    static ConvolutionValues of(const RefinerValues & r) {
        return {r.height, r.width, convolution_weights(r.weights[kPart]), 0, kOffset, kStride, 0};
    }
};

template <int kPart, int kColumns>
struct RowsOf {
    static ConvolutionValues of(const RefinerValues & r) {
        return {r.height, r.width, convolution_weights(r.weights[kPart]), 0, 0, kColumns, kColumns};
    }
};

template <int kBlock, int kOffset, int kStride>
struct DepthwiseOf {
    static DepthwiseValues of(const RefinerValues & r) {
        return {r.height, r.width, kOffset, kStride, depthwise_filter(r.weights[refiner_part::depthwise(kBlock)])};
    }
};

template <int kChannels, int kBlock>
struct PackFilter {
    using Packed = depthwise_int8::PackedFilter<kChannels>;
    using Region = depthwise_int8::PackedFilterRegion<kChannels>;

    static runtime::Status run(const schedule::Placed<RefinerValues, Writes<FilterPacking>, Writes<Region>> & r) {
        constexpr size_t kPackedBytes = (sizeof(Packed) + 127) / 128 * 128;
        auto * packed = reinterpret_cast<Packed *>(r.template write<FilterPacking>());
        depthwise_int8::pack<kChannels>(depthwise_filter(r.weights[refiner_part::depthwise(kBlock)]), packed);
        const auto * from = reinterpret_cast<const Vector<uint8_t> *>(packed);
        auto * to = reinterpret_cast<Vector<uint8_t> *>(r.template write<Region>());
        for (size_t v = 0; v < kPackedBytes / 128; v++) to[v] = from[v];
        return {};
    }
};

template <int kInputValue, int kWidthValue, int kContextValue, int kDeltasValue>
struct RefinerShape {
    static constexpr int kInput = kInputValue;
    static constexpr int kWidth = kWidthValue;
    static constexpr int kContext = kContextValue;
    static constexpr int kDeltas = kDeltasValue;
    static constexpr bool kWide = kWidth >= 128;
    static constexpr int kBoth = 2 * kWidth;
};

template <class S, int kBlock>
struct HiddenBlock {
    static constexpr bool kIntoBoth = kBlock + 1 == S::kHiddenBlocks && S::kWide;
    static constexpr bool kFromBoth = kBlock == 0 && S::kWide;
    using Source = std::conditional_t<kBlock == 0, std::conditional_t<S::kWide, RefinerBoth, RefinerX0>,
                                      std::conditional_t<kBlock % 2 == 1, HiddenA, HiddenB>>;
    using Target = std::conditional_t<kIntoBoth, RefinerBoth, std::conditional_t<kBlock % 2 == 0, HiddenA, HiddenB>>;
    using Pointwise = std::conditional_t<kIntoBoth, UpdatedCodes<S::kWidth, S::kWidth>, Codes<S::kWidth, 1, S::kWidth>>;
    using Entries = schedule::Sequence<
        schedule::Serial<PartStart>, schedule::Serial<PackFilter<S::kWidth, kBlock>>,
        schedule::Bound<DepthwiseSchedule<S::kWidth>,
                        DepthwiseOf<kBlock, kFromBoth ? S::kWidth : 0, kFromBoth ? S::kBoth : S::kWidth>, Source,
                        RefinerMiddle>,
        schedule::Serial<PartLap<S::kDepthwiseStatistic>>,
        schedule::Bound<Pointwise, PointwiseOf<refiner_part::pointwise(kBlock), 0, kIntoBoth ? S::kBoth : S::kWidth>,
                        RefinerMiddle, Target>>;
};

template <class S, class Blocks>
struct HiddenBlocksOf;
template <class S, int... kBlocks>
struct HiddenBlocksOf<S, std::integer_sequence<int, kBlocks...>> {
    using Type = schedule::Sequence<typename HiddenBlock<S, kBlocks>::Entries...>;
};

template <class S>
struct ConcatenationOf {
    using Last = typename HiddenBlock<S, S::kHiddenBlocks - 1>::Target;
    static ConcatenationJob of(
        const schedule::Placed<RefinerValues, Reads<Last>, Reads<RefinerX0>, Writes<RefinerBoth>> & r) {
        return {r.template read<Last>(),         S::kWidth, r.template read<RefinerX0>(), S::kWidth, r.height * r.width,
                r.template write<RefinerBoth>(), S::kBoth};
    }
};

template <class S, bool kNarrow = !S::kWide>
struct ConcatenationEntry {
    using Type = schedule::Sequence<>;
};
template <class S>
struct ConcatenationEntry<S, true> {
    using Type = schedule::Bound<ConcatenationSchedule, ConcatenationOf<S>>;
};

template <class S, bool kPresent = (S::kContext > 0)>
struct ContextRowsEntry {
    using Type = schedule::Sequence<>;
};
template <class S>
struct ContextRowsEntry<S, true> {
    using Type =
        schedule::Bound<Rows<S::kBoth, S::kContext>, RowsOf<refiner_part::context(S::kHiddenBlocks), S::kContext>,
                        RefinerBoth, ContextRows>;
};

template <class S, bool kPresent = (S::kDeltas > 0)>
struct DeltaRowsEntry {
    using Type = schedule::Sequence<>;
};
template <class S>
struct DeltaRowsEntry<S, true> {
    using Type = schedule::Bound<Rows<S::kBoth, S::kDeltas>,
                                 RowsOf<refiner_part::deltas(S::kHiddenBlocks, S::kContext > 0), S::kDeltaColumns>,
                                 RefinerBoth, typename S::Deltas>;
};

template <class S>
struct RefinerOf {
    static RefinerValues of(const typename S::Arguments & a) {
        const Size size = S::size(a);
        return {a, size.height, size.width, a.weights + S::kReferences};
    }
};

template <class S>
using Refiner = schedule::With<
    RefinerOf<S>,
    schedule::Bound<Codes<S::kInput, 1, S::kWidth>, PointwiseOf<refiner_part::kBlock1Conv1, 0, S::kWidth>,
                    typename S::Source, RefinerMiddle>,
    schedule::Bound<Codes<S::kWidth, 1, S::kWidth>,
                    PointwiseOf<refiner_part::kBlock1Conv2, S::kWide ? S::kWidth : 0, S::kWide ? S::kBoth : S::kWidth>,
                    RefinerMiddle, std::conditional_t<S::kWide, RefinerBoth, RefinerX0>>,
    schedule::Serial<Lap<S::kBlock1Statistic>>,
    typename HiddenBlocksOf<S, std::make_integer_sequence<int, S::kHiddenBlocks>>::Type,
    typename ConcatenationEntry<S>::Type, schedule::Serial<Lap<S::kHiddenStatistic>>,
    typename ContextRowsEntry<S>::Type, typename DeltaRowsEntry<S>::Type, schedule::Serial<Lap<S::kOutStatistic>>>;

struct DetectorRefiner {
    using Arguments = DetectorArguments;
    using Deltas = LogitRows;
    static constexpr int kDeltaColumns = 8;
    static constexpr int kHiddenBlocks = loma::kDetectorHiddenBlocks;
    static constexpr int kBlock1Statistic = stat::kDetectorBlock1Microseconds;
    static constexpr int kHiddenStatistic = stat::kDetectorHiddenMicroseconds;
    static constexpr int kOutStatistic = stat::kDetectorOutMicroseconds;
    static constexpr int kDepthwiseStatistic = stat::kDetectorDepthwiseMicroseconds;
};

template <int kScale, int kInput, int kWidth, int kContext, class SourceTensor>
struct DetectorScaleOf : RefinerShape<kInput, kWidth, kContext, 32>, DetectorRefiner {
    using Source = SourceTensor;
    static constexpr int kReferences = loma::detector_refiner(kScale);
    static constexpr int kContextQuantizer = loma::detector_context_quantizer(kScale + 1);
    static Size size(const DetectorArguments & a) { return {a.height / (8 >> kScale), a.width / (8 >> kScale)}; }
};

template <int kScale>
struct DetectorScale;
template <>
struct DetectorScale<0> : DetectorScaleOf<0, 512, 512, 256, DetectorLayer<5>> {};
template <>
struct DetectorScale<1> : DetectorScaleOf<1, 512, 256, 128, DetectorLayer<3>> {};
template <>
struct DetectorScale<2> : DetectorScaleOf<2, 256, 64, 32, DetectorLayer<1>> {};
template <>
struct DetectorScale<3> : DetectorScaleOf<3, 128, 32, 0, FullInput> {};

struct DescriptorRefiner {
    using Arguments = DescriptorArguments;
    static constexpr int kDeltaColumns = kDimensions;
    static constexpr int kHiddenBlocks = loma::kDescriptorHiddenBlocks;
    static constexpr int kBlock1Statistic = stat::kDescriptorBlock1Microseconds;
    static constexpr int kHiddenStatistic = stat::kDescriptorHiddenMicroseconds;
    static constexpr int kOutStatistic = stat::kDescriptorOutMicroseconds;
    static constexpr int kDepthwiseStatistic = stat::kDescriptorDepthwiseMicroseconds;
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

template <class S, class Next>
ContextArguments context_arguments(const typename S::Arguments & a, const float * rows, const BilinearTap * taps,
                                   const uint8_t * feature, uint8_t * output) {
    const Size size = S::size(a);
    const Size next = Next::size(a);
    const Quantizer q = quantizer_of(a.weights[S::kContextQuantizer]);
    return {rows,         size.height, size.width,
            S::kContext,  S::kContext, q.R,
            q.Zq,         feature,     feature != nullptr ? 64 : Next::kInput / 2,
            next.height,  next.width,  output,
            Next::kInput, taps};
}

template <class S, class Next>
struct ContextTaps {
    static runtime::Status run(const schedule::Placed<typename S::Arguments, Writes<ScaleTaps>> & a) {
        const Size size = S::size(a);
        const Size next = Next::size(a);
        BilinearTap * taps = a.template write<ScaleTaps>();
        bilinear_taps(size.width, next.width, taps);
        bilinear_taps(size.height, next.height, taps + next.width);
        return {};
    }
};

template <class S, class Next>
struct ContextInPlace {
    static ContextArguments of(const schedule::Placed<typename S::Arguments, Reads<ContextRows>, Reads<ScaleTaps>,
                                                      Updates<typename Next::Source>> & a) {
        return context_arguments<S, Next>(a, a.template read<ContextRows>(), a.template read<ScaleTaps>(), nullptr,
                                          a.template write<typename Next::Source>());
    }
};

template <class S, class Next, class Feature>
struct ContextWithFeature {
    static ContextArguments of(const schedule::Placed<typename S::Arguments, Reads<ContextRows>, Reads<ScaleTaps>,
                                                      Reads<Feature>, Writes<typename Next::Source>> & a) {
        return context_arguments<S, Next>(a, a.template read<ContextRows>(), a.template read<ScaleTaps>(),
                                          a.template read<Feature>(), a.template write<typename Next::Source>());
    }
};

template <class S, class Next>
using InPlaceContext = schedule::Sequence<schedule::Serial<ContextTaps<S, Next>>,
                                          schedule::Bound<ContextSchedule, ContextInPlace<S, Next>>>;

template <class S, class Next, class Feature>
using FeatureContext = schedule::Sequence<schedule::Serial<ContextTaps<S, Next>>,
                                          schedule::Bound<ContextSchedule, ContextWithFeature<S, Next, Feature>>>;

struct CopyLogitsOf {
    static CopyLogitsJob of(const Detector<Reads<LogitRows>, Writes<ScaleLogits<0>>> & a) {
        return {a.read<LogitRows>(), static_cast<int>(pixels(a.height, a.width, 8)), 8, a.write<ScaleLogits<0>>()};
    }
};

template <int kScale>
struct HorizontalLogitsOf {
    static HorizontalJob of(const Detector<Reads<ScaleLogits<kScale - 1>>, Writes<HorizontalLogits<kScale>>> & a) {
        const Size size = DetectorScale<kScale>::size(a);
        return {a.template read<ScaleLogits<kScale - 1>>(), size.width, size.height,
                a.template write<HorizontalLogits<kScale>>()};
    }
};

template <int kScale>
struct VerticalLogitsOf {
    static VerticalJob of(
        const Detector<Reads<HorizontalLogits<kScale>>, Reads<LogitRows>, Writes<ScaleLogits<kScale>>> & a) {
        const Size size = DetectorScale<kScale>::size(a);
        return {a.template read<HorizontalLogits<kScale>>(), size.width, size.height, a.template read<LogitRows>(), 8,
                a.template write<ScaleLogits<kScale>>()};
    }
};

template <int kScale>
using LogitUpsampling = schedule::Sequence<schedule::Bound<HorizontalSchedule, HorizontalLogitsOf<kScale>>,
                                           schedule::Bound<VerticalSchedule, VerticalLogitsOf<kScale>>>;

using DetectorScales =
    schedule::Sequence<Refiner<DetectorScale<0>>, schedule::Bound<CopyLogitsSchedule, CopyLogitsOf>,
                       InPlaceContext<DetectorScale<0>, DetectorScale<1>>,
                       schedule::Serial<Lap<stat::kDetectorContextMicroseconds>>, Refiner<DetectorScale<1>>,
                       LogitUpsampling<1>, InPlaceContext<DetectorScale<1>, DetectorScale<2>>,
                       schedule::Serial<Lap<stat::kDetectorContextMicroseconds>>, Refiner<DetectorScale<2>>,
                       LogitUpsampling<2>, FeatureContext<DetectorScale<2>, DetectorScale<3>, DetectorLayer<0>>,
                       schedule::Serial<Lap<stat::kDetectorContextMicroseconds>>, Refiner<DetectorScale<3>>,
                       LogitUpsampling<3>, schedule::Serial<Lap<stat::kDetectorContextMicroseconds>>>;

struct MaximumOf {
    static MaximumJob of(const Detector<Reads<ScaleLogits<3>>, Writes<RowMaxima>> & a) {
        return {a.read<ScaleLogits<3>>(), a.height, a.width, a.write<RowMaxima>()};
    }
};

struct SoftmaxMaximum {
    static runtime::Status run(const Detector<Reads<RowMaxima>, Writes<Softmax>> & a) {
        const float * row_maxima = a.read<RowMaxima>();
        float maximum = row_maxima[0];
        for (int y = 1; y < a.height; y++) maximum = row_maxima[y] > maximum ? row_maxima[y] : maximum;
        a.write<Softmax>()->maximum = maximum;
        return {};
    }
};

struct ExponentialOf {
    static ExponentialJob of(
        const Detector<Reads<ScaleLogits<3>>, Reads<Softmax>, Writes<Exponentials>, Writes<RowTotals>> & a) {
        return {a.read<ScaleLogits<3>>(), a.height, a.width, a.read<Softmax>()->maximum, a.write<Exponentials>(),
                a.write<RowTotals>()};
    }
};

struct SoftmaxTotal {
    static runtime::Status run(const Detector<Reads<RowTotals>, Updates<Softmax>> & a) {
        const float * row_totals = a.read<RowTotals>();
        double total = 0.0;
        for (int y = 0; y < a.height; y++) total += static_cast<double>(row_totals[y]);
        a.write<Softmax>()->total = static_cast<float>(total);
        return {};
    }
};

struct NmsOf {
    static NmsJob of(const Detector<Reads<Exponentials>, Writes<Candidates>, Writes<RowLists>, Writes<RowCounts>,
                                    Writes<Histograms>, Writes<Largest>> & a) {
        return {a.read<Exponentials>(),
                a.height,
                a.width,
                a.write<Candidates>(),
                a.write<RowLists>(),
                a.write<RowCounts>(),
                a.write<Histograms>(),
                a.write<Largest>()};
    }
};

struct KeypointSelection {
    static runtime::Status run(
        const Detector<Reads<Histograms>, Reads<Largest>, Reads<RowLists>, Reads<RowCounts>, Reads<Candidates>,
                       Writes<SelectedKeys>, Writes<Chosen>, Writes<ChosenValues>> & a) {
        const size_t P = pixels(a.height, a.width, 1);
        const uint32_t * histograms = a.read<Histograms>();
        const uint32_t * lane_largest = a.read<Largest>();
        const uint64_t * row_lists = a.read<RowLists>();
        const int * row_counts = a.read<RowCounts>();
        const uint32_t * candidates = a.read<Candidates>();
        uint64_t * selection = a.write<SelectedKeys>();

        int64_t above = 0;
        uint32_t largest = 0;
        for (int t = 0; t < kLanes; t++) largest = lane_largest[32 * t] > largest ? lane_largest[32 * t] : largest;
        int bucket = static_cast<int>(largest >> 16);
        for (; bucket >= 0; bucket--) {
            int64_t n = 0;
            for (int t = 0; t < kLanes; t++) n += histograms[static_cast<size_t>(t) * kBuckets + bucket];
            if (above + n >= a.count) break;
            above += n;
        }

        size_t selected = 0;
        const uint32_t floor_bits = bucket >= 0 ? static_cast<uint32_t>(bucket) << 16 : 1u;
        if (floor_bits > 0) {
            for (int y = 0; y < a.height; y++) {
                const uint64_t * list = row_lists + static_cast<size_t>(y) * a.width;
                for (int k = 0; k < row_counts[y]; k++) {
                    if (static_cast<uint32_t>(list[k] >> 32) >= floor_bits) selection[selected++] = list[k];
                }
            }
        } else {
            for (size_t p = 0; p < P; p++) {
                selection[selected++] = (static_cast<uint64_t>(candidates[p]) << 32) | (0xFFFFFFFFu - p);
            }
        }
        std::sort(selection, selection + selected, [](uint64_t x, uint64_t y) { return x > y; });

        int * chosen = a.write<Chosen>();
        float * values = a.write<ChosenValues>();
        int n = 0;
        for (; n < a.count && static_cast<size_t>(n) < selected; n++) {
            const uint64_t key = selection[n];
            const auto bits = static_cast<uint32_t>(key >> 32);
            chosen[n] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key));
            values[n] = std::bit_cast<float>(bits);
        }
        for (size_t p = 0; n < a.count && p < P; p++) {
            if (candidates[p] == 0) {
                chosen[n] = static_cast<int32_t>(p);
                values[n++] = 0.0f;
            }
        }
        return {};
    }
};

struct PositionOf {
    static PositionJob of(const Detector<Reads<ScaleLogits<3>>, Reads<Chosen>, Reads<ChosenValues>, Reads<Softmax>,
                                         Writes<Keypoints>, Writes<Scores>> & a) {
        return {a.read<ScaleLogits<3>>(),
                a.height,
                a.width,
                a.count,
                a.read<Chosen>(),
                a.read<ChosenValues>(),
                a.read<Softmax>()->total,
                a.write<Keypoints>(),
                a.write<Scores>()};
    }
};

using KeypointEntries =
    schedule::Sequence<schedule::Bound<MaximumSchedule, MaximumOf>, schedule::Serial<SoftmaxMaximum>,
                       schedule::Bound<ExponentialSchedule, ExponentialOf>, schedule::Serial<SoftmaxTotal>,
                       schedule::Bound<NmsSchedule, NmsOf>, schedule::Serial<Lap<stat::kSoftmaxMicroseconds>>,
                       schedule::Serial<KeypointSelection>, schedule::Serial<Lap<stat::kSelectionMicroseconds>>,
                       schedule::Bound<PositionSchedule, PositionOf>,
                       schedule::Serial<Lap<stat::kPositionMicroseconds>>>;

using DetectorGraph =
    schedule::Graph<DetectorArguments, DetectorLayout,
                    schedule::Sequence<schedule::Serial<Restart>, DetectorEncoder, DetectorScales, KeypointEntries>>;

struct Dinov2Embedding {
    static vision_transformer::EmbeddingValues of(const DescriptorArguments & a) {
        const LayerWeights & tail = a.weights[loma::kDinov2Tail];
        return {a, a.patches, a.positions, tail.part<float>(tail_part::kClassToken),
                tail.part<uint8_t>(tail_part::kPatchEmbedding)};
    }
};

struct Dinov2Blocks {
    static constexpr int count(const DescriptorArguments &) { return loma::kDinov2Blocks; }
};

struct Dinov2Block {
    static vision_transformer::BlockValues of(const DescriptorArguments & a, int block) {
        return {a, a.weights[loma::dinov2_block(block)], a.block_timer, a.statistics + stat::kDinov2BlockMicroseconds};
    }
};

struct Dinov2PatchNorm {
    static vision_transformer::PatchNormValues of(const DescriptorArguments & a) {
        const LayerWeights & tail = a.weights[loma::kDinov2Tail];
        return {a, tail.part<float>(tail_part::kNormGamma), tail.part<float>(tail_part::kNormBeta)};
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
    schedule::With<Dinov2Embedding, vision_transformer::EmbeddingEntries<loma::kDinov2PatchInputs>>,
    schedule::Repeat<Dinov2Blocks, schedule::With<Dinov2Block, vision_transformer::Dinov2BlockEntries>>,
    schedule::With<Dinov2PatchNorm, vision_transformer::PatchNormEntries>,
    schedule::Bound<TokenCodeSchedule, Dinov2Codes>, schedule::Serial<Lap<stat::kDinov2Microseconds>>>;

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
using SparseDeltas = schedule::Sequence<
    schedule::Bound<GatherSchedule, GatherOf<DescriptorScale<kScale>::kBoth, PixelList, kPoints>>,
    schedule::Bound<Rows<DescriptorScale<kScale>::kBoth, kDimensions>, SparseRowsOf<kScale, kPoints>, Gathered, Target>,
    schedule::Serial<Lap<stat::kSparseMicroseconds>>>;

using DescriptorScales = schedule::Sequence<
    Refiner<DescriptorScale<0>>, InPlaceContext<DescriptorScale<0>, DescriptorScale<1>>,
    schedule::Serial<Lap<stat::kDescriptorContextMicroseconds>>, Refiner<DescriptorScale<1>>, DescriptionUpsampling<1>,
    InPlaceContext<DescriptorScale<1>, DescriptorScale<2>>, schedule::Serial<Lap<stat::kDescriptorContextMicroseconds>>,
    Refiner<DescriptorScale<2>>, DescriptionUpsampling<2>, InPlaceContext<DescriptorScale<2>, DescriptorScale<3>>,
    schedule::Serial<Lap<stat::kDescriptorContextMicroseconds>>, Refiner<DescriptorScale<3>>,
    FeatureContext<DescriptorScale<3>, DescriptorScale<4>, DescriptorLayer<1>>,
    schedule::Serial<Lap<stat::kDescriptorContextMicroseconds>>,
    SparseDeltas<3, HalfPixels, kCorners * kSources, SparseRows>, Refiner<DescriptorScale<4>>,
    schedule::Serial<Lap<stat::kDescriptorContextMicroseconds>>, SparseDeltas<4, FullPixels, kCorners, CornerRows>>;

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
    schedule::Sequence<schedule::Serial<Restart>, DescriptorEncoder, Dinov2Entries, schedule::Serial<SampleTapsSetup>,
                       schedule::Bound<SampleSchedule, SampleOf>, schedule::Serial<Restart>, DescriptorScales,
                       schedule::Serial<CombinePrefetch>, schedule::Bound<CombineSchedule, CombineOf>,
                       schedule::Serial<Lap<stat::kSparseMicroseconds>>, schedule::Bound<HalfSchedule, HalfOf>>>;

bool detector_fits(const Arguments & a) {
    const int height = a.detector_height;
    const int width = a.detector_width;
    return height % 8 == 0 && width % 8 == 0 && height >= 16 && width >= 16 && height <= kMaximumSide &&
           width <= kMaximumSide && static_cast<size_t>(a.count) <= pixels(height, width, 1);
}

bool descriptor_fits(const Arguments & a) {
    const int height = a.descriptor_height;
    const int width = a.descriptor_width;
    return height % 14 == 0 && width % 14 == 0 && height >= 28 && width >= 28 && height <= kMaximumSide &&
           width <= kMaximumSide;
}

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    runtime::StageTimer timer(arguments.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    if (arguments.count < 1 || arguments.count > kMaximumKeypoints || arguments.detector_zero_point < 0 ||
        arguments.detector_zero_point > 255 || !detector_fits(arguments) || !descriptor_fits(arguments)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    Features * features = feature_slot(session, arguments.slot);
    if (features == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    const int rows = arguments.descriptor_height / loma::kPatchSize;
    const int columns = arguments.descriptor_width / loma::kPatchSize;
    const vision_transformer::Geometry geometry =
        vision_transformer::frame_geometry(1, 1 + rows * columns, rows, columns, 1);
    if (!vision_transformer::geometry_fits(geometry)) return std::unexpected(runtime::Error::kBadParameter);
    LayerWeights weights[loma::kTensors];
    for (int t = 0; t < loma::kTensors; t++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, arguments.references + t * loma::kReferenceStride);
        if (!layer) return std::unexpected(layer.error());
        weights[t] = *layer;
    }

    const size_t detector_pixels = static_cast<size_t>(arguments.detector_height) * arguments.detector_width;
    runtime::invalidate_host_input(arguments.detector_image, detector_pixels);
    runtime::StageTimer stage_timer(arguments.statistics);
    runtime::StageTimer part_timer(arguments.statistics);
    const Timing timing{&stage_timer, &part_timer, arguments.statistics};
    const DetectorArguments detector{timing,
                                     weights,
                                     arguments.detector_image,
                                     arguments.detector_height,
                                     arguments.detector_width,
                                     arguments.detector_zero_point,
                                     arguments.count,
                                     arguments.keypoints,
                                     arguments.scores};
    runtime::Status status = DetectorGraph::run(use, detector);
    if (!status) return status;

    status = reserve_features(features, arguments.count, kDimensions);
    if (!status) return status;
    features->count = 0;

    const size_t descriptor_pixels = static_cast<size_t>(arguments.descriptor_height) * arguments.descriptor_width;
    runtime::invalidate_host_input(arguments.descriptor_image, descriptor_pixels);
    runtime::StageTimer block_timer(arguments.statistics);
    const DescriptorArguments descriptor{geometry,
                                         timing,
                                         weights,
                                         arguments.descriptor_image,
                                         arguments.descriptor_height,
                                         arguments.descriptor_width,
                                         arguments.patches,
                                         arguments.positions,
                                         arguments.keypoints,
                                         arguments.count,
                                         arguments.descriptors,
                                         features->descriptors.get(),
                                         &block_timer};
    status = DescriptorGraph::run(use, descriptor);
    if (!status) return status;

    features->count = arguments.count;
    features->height = arguments.detector_height;
    features->width = arguments.detector_width;
    memcpy(features->keypoints.get(), arguments.keypoints, static_cast<size_t>(arguments.count) * 2 * 4);
    arguments.statistics[stat::kKeypoints] = arguments.count;
    timer.lap(stat::kTotalMicroseconds);
    return {};
}

}
