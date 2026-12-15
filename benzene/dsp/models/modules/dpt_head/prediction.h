#pragma once

#include <cstddef>

#include "dsp/models/modules/dpt_head/path.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"

namespace benzene::models::dpt_head {

struct PredictionValues : TrunkValues {
    int channels;
    size_t output_offset;
};

struct LastConvolutionValues {
    const float * weights;
    const float * bias;
    int channels;
    int pixels;
    size_t output_offset = 0;
};

struct LastConvolutionInput {
    using Element = float;
};

struct LastConvolutionOutput {
    using Element = float;
};

template <bool kKeeps>
using LastConvolutionUses =
    schedule::Placed<LastConvolutionValues, Reads<LastConvolutionInput>, OutputEdge<LastConvolutionOutput, kKeeps>>;

struct LastConvolutionLayout {
    template <class A>
    static const float * hidden_rows(const A & a) {
        return a.template read<LastConvolutionInput>();
    }
    static const float * weights(const LastConvolutionValues & a) { return a.weights; }
    static const float * bias(const LastConvolutionValues & a) { return a.bias; }
    template <class A>
    static float * out(const A & a) {
        return a.template write<LastConvolutionOutput>() + a.output_offset;
    }
    static int channels(const LastConvolutionValues & a) { return a.channels; }
    static int pixels(const LastConvolutionValues & a) { return a.pixels; }
};

template <class L, class A>
concept PredictionOutputLayout = requires(const A & a) {
    { L::hidden_rows(a) } -> std::convertible_to<const float *>;
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<float *>;
    { L::channels(a) } -> std::convertible_to<int>;
    { L::pixels(a) } -> std::convertible_to<int>;
};

template <int kBytes = 4, int kCount = 32>
[[gnu::always_inline]] inline Vector<float> lane_sums(Vector<float> (&v)[32]) {
    if constexpr (kCount == 1) {
        return v[0];
    } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < kCount / 2; k++) {
            const VectorPair<float> pair = vector::interleave_chunks<kBytes>(v[2 * k + 1], v[2 * k]);
            v[k] = pair.low() + pair.high();
        }
        return lane_sums<2 * kBytes, kCount / 2>(v);
    }
}

template <bool kActivate = true>
[[gnu::noinline]] inline void write_last_convolution_pixels(const Vector<float> (&hidden)[32], int pixels,
                                                            const float * weights_table, const float * bias,
                                                            int channels, float * out) {
    Vector<float> results[4];
    for (int o = 0; o < channels; o++) {
        const Vector<float> weights = vector::load(weights_table + o * 32);
        Vector<float> products[32];
#pragma clang loop unroll(full)
        for (int p = 0; p < 32; p++) products[p] = hidden[p < pixels ? p : 0] * weights;
        Vector<float> y = lane_sums(products) + bias[o];
        if constexpr (kActivate) {
            const Vector<float> log2e = Vector<float>::splat(1.4426950408889634f);
            const Vector<float> one = Vector<float>::splat(1.0f);
            const Vector<float> sign_bit = Vector<float>::splat_bits(0x80000000u);
            const Vector<float> magnitude_mask = Vector<float>::splat_bits(0x7fffffffu);
            if (o == channels - 1 || channels == 2) {
                const Vector<float> e = vector::exp2(y * log2e);
                y = o == channels - 1 ? e + one : e;
            } else {
                const Vector<float> e = vector::exp2((y & magnitude_mask) * log2e) - one;
                y = e | (y & sign_bit);
            }
        }
        results[o] = y;
    }

    if (pixels == 32 && (channels == 2 || channels == 4)) {
        const VectorPair<float> low = vector::interleave(results[1], results[0]);
        if (channels == 2) {
            vector::store_unaligned(out, low.low());
            vector::store_unaligned(out + 32, low.high());
            return;
        }
        const VectorPair<float> high = vector::interleave(results[3], results[2]);
        const VectorPair<float> first = vector::interleave_chunks<8>(high.low(), low.low());
        const VectorPair<float> second = vector::interleave_chunks<8>(high.high(), low.high());
        vector::store_unaligned(out, first.low());
        vector::store_unaligned(out + 32, first.high());
        vector::store_unaligned(out + 64, second.low());
        vector::store_unaligned(out + 96, second.high());
        return;
    }
    alignas(128) float values[4][32];
    for (int o = 0; o < channels; o++) vector::store(values[o], results[o]);
    for (int p = 0; p < pixels; p++) {
        for (int o = 0; o < channels; o++) out[p * channels + o] = values[o][p];
    }
}

template <class L, class A, bool kActivate = true>
    requires PredictionOutputLayout<L, A>
[[gnu::noinline]] void last_convolution_block(const A & a, int block) {
    const int channels = L::channels(a);
    const int first_pixel = block * 32;
    const int pixels = L::pixels(a) - first_pixel < 32 ? L::pixels(a) - first_pixel : 32;
    const Vector<float> * hidden = vector::vectors(L::hidden_rows(a) + static_cast<size_t>(first_pixel) * 32);
    vector::prefetch_to_l2(hidden + 32, 4096, 4096, 1);
    Vector<float> rows[32];
    for (int p = 0; p < pixels; p++) rows[p] = hidden[p];
    write_last_convolution_pixels<kActivate>(rows, pixels, L::weights(a), L::bias(a), channels,
                                             L::out(a) + static_cast<size_t>(first_pixel) * channels);
}

template <class A, PredictionOutputLayout<A> L, bool kActivate = true>
struct LastConvolution {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { last_convolution_block<L, A, kActivate>(a, unit.index); }
};

struct PixelBlockUnits {
    static int units(const LastConvolutionValues & a) { return (a.pixels + 31) / 32; }
};

template <bool kActivate = true, bool kKeeps = false>
using LastConvolutionSchedule =
    schedule::WorkerPipeline<LastConvolutionUses<kKeeps>,
                             LastConvolution<LastConvolutionUses<kKeeps>, LastConvolutionLayout, kActivate>,
                             PixelBlockUnits>;

struct FusedLastValues {
    int height;
    int width;
    const uint8_t * conv_weights;
    const float * last_weights;
    const float * last_bias;
    int channels;
    size_t output_offset = 0;
};

struct FusedLastInput {
    using Element = _Float16;
};

struct FusedLastOutput {
    using Element = float;
};

template <bool kKeeps>
using FusedLastUses = schedule::Placed<FusedLastValues, Reads<FusedLastInput>, OutputEdge<FusedLastOutput, kKeeps>>;

using FusedLastShape = conv::Shape<kHeadFeatures, 3, 3, 1, kHiddenFeatures, 8>;

struct FusedLastLayout : conv::Runs<FusedLastShape> {
    template <class A>
    static const _Float16 * input(const A & a) {
        return a.template read<FusedLastInput>();
    }
    static int height(const FusedLastValues & a) { return a.height; }
    static int width(const FusedLastValues & a) { return a.width; }
    static int output_height(const FusedLastValues & a) { return a.height; }
    static int output_width(const FusedLastValues & a) { return a.width; }
    static const uint8_t * stream(const FusedLastValues & a) { return a.conv_weights; }
    static int first_block(const FusedLastValues &) { return 0; }
    static int blocks(const FusedLastValues &) { return 1; }
    static void write(const FusedLastValues &, const conv::Position &, int, Vector<_Float16>, int) {}
};

template <bool kActivate, bool kKeeps>
struct FusedLastWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const FusedLastUses<kKeeps> & a, schedule::Unit unit,
                    schedule::In<primitives::convolution_fp16::Outputs<FusedLastLayout>> outputs) {
        const conv::Position origin = primitives::convolution_fp16::unit_origin<FusedLastLayout>(a, unit.index);
        const int width = a.width;
        const int height = a.height;
        const int channels = a.channels;
        const int count = width - origin.x < 32 ? width - origin.x : 32;
        if (count <= 0) return;
        float * out = a.template write<FusedLastOutput>() + a.output_offset;
        for (int row = 0; row < FusedLastShape::kRows; row++) {
            const int y = origin.y + row;
            if (y >= height) break;
            const Vector<_Float16> * left =
                outputs.data + static_cast<size_t>(row) * FusedLastLayout::kRunBlocks * tile::fp16::kVectors;
            Vector<float> hidden[32];
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) {
                const VectorPair<_Float16> pair = tile::fp16::rows_of_lines(left[line], Vector<_Float16>::zero());
                hidden[2 * line] = max(to_float32(pair.low()).low(), Vector<float>::zero());
                hidden[2 * line + 1] = max(to_float32(pair.high()).low(), Vector<float>::zero());
            }
            write_last_convolution_pixels<kActivate>(hidden, count, a.last_weights, a.last_bias, channels,
                                                     out + (static_cast<size_t>(y) * width + origin.x) * channels);
        }
    }
};

template <bool kActivate, bool kKeeps = false>
using FusedLastSchedule = schedule::Pipeline<
    FusedLastUses<kKeeps>,
    schedule::Chain<schedule::Stage<primitives::convolution_fp16::Im2col<FusedLastUses<kKeeps>, FusedLastLayout>,
                                    schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<conv::kRing>>,
                    schedule::Stage<primitives::convolution_fp16::Multiply<FusedLastUses<kKeeps>, FusedLastLayout>,
                                    schedule::OnDriver<0>, schedule::Ring<conv::kRing>>,
                    schedule::Stage<FusedLastWrite<kActivate, kKeeps>, schedule::OnWorkers<1>>>,
    conv::RunUnits<FusedLastLayout>>;

struct FusedPredictionOf {
    static FusedLastValues of(const PredictionValues & a) {
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        return {a.height,
                a.width,
                convolution_weights(*a.head, convolution::kOutputConv2),
                misc.part<float>(prediction_part::kLastConvWeights),
                misc.part<float>(prediction_part::kLastConvBias),
                a.channels,
                a.output_offset};
    }
};

struct HiddenOf {
    static fp16_maps::Values<conv::ToF32Relu> of(const TrunkValues & a) {
        return convolution_values<conv::ToF32Relu, ImageGrid, ImageGrid>(a, convolution::kOutputConv2);
    }
};

using HiddenEntries =
    fp16_maps::ConvolutionEntries<conv::Shape<kHeadFeatures, 3, 3, 1, kHiddenFeatures, 8>, conv::ToF32Relu, HiddenOf,
                                  ImageFeatures, HiddenRows>;

struct LastConvolutionOf {
    static LastConvolutionValues of(const PredictionValues & a) {
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        return {misc.part<float>(prediction_part::kLastConvWeights), misc.part<float>(prediction_part::kLastConvBias),
                a.channels, a.height * a.width, a.output_offset};
    }
};

struct FrameValues : Geometry {
    const HeadWeights * head;
    const _Float16 * kept[kKeptOutputs];
    int frames;
    int frame_tokens;
    int first_token;
    int channels;
    const float * positions;
    float * out;
};

struct PredictionOutput {
    using Element = float;
    static float * address(const FrameValues & a) { return a.out; }
};

using FusedPredictionEntry =
    schedule::Bound<FusedLastSchedule<true, true>, FusedPredictionOf, ImageFeatures, PredictionOutput>;

struct FrameLayout {
    static constexpr FrameValues planned() {
        FrameValues a{};
        static_cast<Geometry &>(a) = image_geometry(28, 37, 14);
        a.frames = 8;
        return a;
    }
};

struct Frames {
    static constexpr int count(const FrameValues & a) { return a.frames; }
};

struct Frame {
    static PredictionValues of(const FrameValues & a, int frame) {
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        PredictionValues values{};
        static_cast<Geometry &>(values) = a;
        values.head = a.head;
        for (int k = 0; k < kKeptOutputs; k++) values.first_token[k] = frame * a.frame_tokens + a.first_token;
        values.norm_gamma = misc.part<float>(prediction_part::kNormGamma);
        values.norm_beta = misc.part<float>(prediction_part::kNormBeta);
        values.positions = a.positions;
        values.channels = a.channels;
        values.output_offset = static_cast<size_t>(frame) * a.height * a.width * a.channels;
        return values;
    }
};

template <class Graph>
runtime::Status run_prediction_graph(const schedule::GraphUse & use, const PredictionArguments & a,
                                     const HeadWeights & head) {
    FrameValues values{};
    static_cast<Geometry &>(values) = image_geometry(a.patch_rows, a.patch_columns, a.patch_size);
    values.head = &head;
    for (int k = 0; k < kKeptOutputs; k++) values.kept[k] = a.kept[k];
    values.frames = a.frames;
    values.frame_tokens = a.frame_tokens;
    values.first_token = a.first_token;
    values.channels = a.channels;
    values.positions = a.position_tables;
    values.out = a.out;
    return Graph::run(use, values);
}

inline bool prediction_usable(const PredictionArguments & a) {
    bool usable = (a.channels == 2 || a.channels == 4) && a.position_tables != nullptr && a.out != nullptr &&
                  a.frames >= 1 && a.frame_tokens >= 1 && a.first_token >= 0 && a.patch_rows >= 1 &&
                  a.patch_columns >= 1 && a.patch_size >= 1;
    for (int k = 0; k < kKeptOutputs; k++) usable = usable && a.kept[k] != nullptr;
    return usable;
}

}
