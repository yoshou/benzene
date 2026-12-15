#pragma once

#include <cstddef>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/modules/dpt_head/resample.h"
#include "dsp/operators/fp16_maps.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"

namespace benzene::models::dpt_head {

namespace conv = kernels::convolution_fp16;

template <int kTaps, int kRows, bool kReluInput = false>
using Features = conv::Shape<kFeatures, kTaps, kTaps, 1, kFeatures, kRows, kReluInput, true>;

template <class W, class InputGrid, class OutputGrid>
fp16_maps::Values<W> convolution_values(const TrunkValues & a, int which, const typename W::Arguments & out = {}) {
    return {InputGrid::rows(a),
            InputGrid::columns(a),
            OutputGrid::rows(a),
            OutputGrid::columns(a),
            convolution_weights(*a.head, which),
            out};
}

struct TokenNormValues {
    size_t input_offset;
    const float * gamma;
    const float * beta;
    int count;
};

struct TokenNormInput {
    using Element = _Float16;
};

struct TokenNormOutput {
    using Element = _Float16;
};

using TokenNormUses = schedule::Placed<TokenNormValues, Reads<TokenNormInput>, Writes<TokenNormOutput>>;

template <int kWidthValue>
struct TokenNormLayout {
    static constexpr int kWidth = kWidthValue;
    static const _Float16 * tokens(const TokenNormUses & a) { return a.read<TokenNormInput>() + a.input_offset; }
    static const float * gamma(const TokenNormValues & a) { return a.gamma; }
    static const float * beta(const TokenNormValues & a) { return a.beta; }
    static _Float16 * normalized(const TokenNormUses & a) { return a.write<TokenNormOutput>(); }
};

template <class L, class A>
concept TokenRowsLayout = requires(const A & a) {
    { L::kWidth } -> std::convertible_to<int>;
    { L::tokens(a) } -> std::convertible_to<const _Float16 *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::normalized(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, TokenRowsLayout<A> L>
struct TokenNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const auto * x = vector::vectors(L::tokens(a) + static_cast<size_t>(unit.index) * L::kWidth);
        vector::prefetch_to_l2(x + L::kWidth / 64, L::kWidth * 2, L::kWidth * 2, 1);
        tile::layer_norm_f16_row<L::kWidth / 32>(
            x, vector::vectors(L::normalized(a) + static_cast<size_t>(unit.index) * L::kWidth),
            vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)), 1e-5f);
    }
};

struct TokenUnits {
    static int units(const TokenNormValues & a) { return a.count; }
};

template <int kWidth>
using TokenNormSchedule =
    schedule::WorkerPipeline<TokenNormUses, TokenNorm<TokenNormUses, TokenNormLayout<kWidth>>, TokenUnits>;

template <int kOutput, int kWidth>
struct TokenNormOf {
    static TokenNormValues of(const TrunkValues & a) {
        return {static_cast<size_t>(a.first_token[kOutput]) * kWidth, a.norm_gamma, a.norm_beta,
                a.patch_rows * a.patch_columns};
    }
};

template <int kOutput, int kWidth, class Kept>
using TokenNormEntry =
    schedule::Bound<TokenNormSchedule<kWidth>, TokenNormOf<kOutput, kWidth>, Kept, NormalizedTokens<kWidth>>;

template <int kConvolution, class InputGrid, class OutputGrid, class W>
struct RowsOf {
    static fp16_maps::Values<W> of(const TrunkValues & a) {
        return convolution_values<W, InputGrid, OutputGrid>(a, kConvolution);
    }
};

template <int kLayer, int kOutput>
using PathEntries = fp16_maps::ConvolutionEntries<
    Features<1, 4>, conv::ToRows<kFeatures>,
    RowsOf<kOutput, PathGrid<kLayer>, PathGrid<kLayer>, conv::ToRows<kFeatures>>, Upsampled<kLayer>, Path<kLayer>>;

}
