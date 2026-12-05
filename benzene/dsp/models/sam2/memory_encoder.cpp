#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "dsp/models/layer_weights.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/tile/rows.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace encoder_part = protocol::sam2::memory_encoder_part;
namespace fp16 = tile::fp16;
namespace gemm_fp16 = primitives::gemm_fp16;
namespace activations = primitives::activations;
namespace rows = tile::rows;
namespace stat = protocol::sam2::memory_encoder_stat;
using fp16::kVectors;
using protocol::sam2::kGrid;
using protocol::sam2::kHidden;
using protocol::sam2::kImageSize;
using protocol::sam2::kLowRes;
using protocol::sam2::kMemoryDimensions;
using protocol::sam2::kTokens;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

constexpr float kNorm2dEpsilon = 1e-6f;
constexpr float kSigmoidScale = 20.0f;
constexpr float kSigmoidBias = -10.0f;
constexpr int kFuserHidden = 1024;
constexpr int kDepthwiseKernel = 7;
constexpr int kGrid1 = kImageSize / 2;
constexpr int kGrid2 = kImageSize / 4;
constexpr int kGrid3 = kImageSize / 8;

struct Interpolation {
    int first;
    int second;
    float first_weight;
    float second_weight;
};

Interpolation interpolation(int destination) {
    const float scale = static_cast<float>(kLowRes) / static_cast<float>(kImageSize);
    float source = scale * (static_cast<float>(destination) + 0.5f) - 0.5f;
    source = source < 0.0f ? 0.0f : source;
    const int first = static_cast<int>(source);
    const float second_weight = source - static_cast<float>(first);
    return {first, first + (first < kLowRes - 1 ? 1 : 0), 1.0f - second_weight, second_weight};
}

struct StridedArguments {
    const float * input;
    int input_channels;
    int height;
    int width;
    const float * weights;
    const float * norm;
    int output_channels;
    float * planes;
    _Float16 * rows;
};

struct StridedLayout {
    static const float * input(const StridedArguments & a) { return a.input; }
    static int input_channels(const StridedArguments & a) { return a.input_channels; }
    static int height(const StridedArguments & a) { return a.height; }
    static int width(const StridedArguments & a) { return a.width; }
    static const float * weights(const StridedArguments & a) { return a.weights; }
    static const float * norm(const StridedArguments & a) { return a.norm; }
    static int output_channels(const StridedArguments & a) { return a.output_channels; }
    static float * planes(const StridedArguments & a) { return a.planes; }
    static _Float16 * rows(const StridedArguments & a) { return a.rows; }
};

template <class L, class A>
concept StridedRowsLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const float *>;
    { L::input_channels(a) } -> std::convertible_to<int>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::norm(a) } -> std::convertible_to<const float *>;
    { L::output_channels(a) } -> std::convertible_to<int>;
    { L::planes(a) } -> std::convertible_to<float *>;
    { L::rows(a) } -> std::convertible_to<_Float16 *>;
};

constexpr int kMaximumStridedChannels = 64;

template <class L, class A>
    requires StridedRowsLayout<L, A>
[[gnu::noinline]] void strided_group(const A & a, int index) {
    const int input_channels = L::input_channels(a);
    const int height = L::height(a);
    const int width = L::width(a);
    const float * input = L::input(a);
    const float * weights = L::weights(a);
    const float * norm = L::norm(a);
    const int groups = width / 32;
    const int y = index / groups;
    const int group = index % groups;
    const int input_width = 2 * width;
    const int input_height = 2 * height;
    const int outputs = L::output_channels(a);
    const float * biases = weights + static_cast<size_t>(outputs) * input_channels * 9;
    Vector<float> sums[kMaximumStridedChannels];
    for (int o = 0; o < outputs; o++) sums[o] = Vector<float>::splat(biases[o]);

    for (int c = 0; c < input_channels; c++) {
        for (int ky = 0; ky < 3; ky++) {
            const int row = 2 * y + ky - 1;
            if (row < 0 || row >= input_height) continue;
            const float * in = input + (static_cast<size_t>(c) * input_height + row) * input_width + 64 * group;
            const VectorPair<float> pairs = deinterleave(vector::load(in + 32), vector::load(in));
            const Vector<float> center = pairs.low();
            const Vector<float> right = pairs.high();
            const Vector<float> left = slide_up(right, Vector<float>::splat(group > 0 ? in[-1] : 0.0f), 4);
            const float * w = weights + (static_cast<size_t>(c) * 3 + ky) * 3;
            for (int o = 0; o < outputs; o++) {
                const float * wo = w + static_cast<size_t>(o) * input_channels * 9;
                sums[o] = sums[o] + left * wo[0] + center * wo[1] + right * wo[2];
            }
        }
    }

    Vector<float> mean = Vector<float>::zero();
    for (int o = 0; o < outputs; o++) mean = mean + sums[o];
    mean = mean * (1.0f / static_cast<float>(outputs));
    Vector<float> variance = Vector<float>::zero();
    for (int o = 0; o < outputs; o++) {
        sums[o] = sums[o] - mean;
        variance = variance + sums[o] * sums[o];
    }
    const Vector<float> inverse = vector::precise_reciprocal_square_root(
        variance * (1.0f / static_cast<float>(outputs)) + Vector<float>::splat(kNorm2dEpsilon));
    for (int o = 0; o < outputs; o++) {
        sums[o] = vector::gelu_erf(sums[o] * inverse * norm[o] + norm[outputs + o]);
    }

    const size_t first_pixel = static_cast<size_t>(y) * width + 32 * group;
    if (L::planes(a) != nullptr) {
        for (int o = 0; o < outputs; o++) {
            vector::store(L::planes(a) + static_cast<size_t>(o) * height * width + first_pixel, sums[o]);
        }
        return;
    }
    alignas(128) _Float16 values[kMaximumStridedChannels][64];
    for (int o = 0; o < outputs; o++) vector::store(values[o], to_float16(sums[o], Vector<float>::zero()));
    for (int p = 0; p < 32; p++) {
        _Float16 * row = L::rows(a) + (first_pixel + p) * outputs;
        for (int o = 0; o < outputs; o++) row[o] = values[o][p];
    }
}

template <class A, StridedRowsLayout<A> L>
struct ConvolveStrided {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { strided_group<L>(a, unit.index); }
};

struct StridedUnits {
    static int units(const StridedArguments & a) { return a.height * (a.width / 32); }
};

using StridedSchedule = schedule::Pipeline<
    StridedArguments,
    schedule::Chain<schedule::Stage<ConvolveStrided<StridedArguments, StridedLayout>, schedule::OnWorkers<0>>>,
    StridedUnits>;

constexpr int kHiddenTiles = kHidden / 32;
constexpr int kTapTiles = 9 * 64 / 32;
constexpr int kFuserTiles = kFuserHidden / 32;

struct EncoderArguments {
    const _Float16 * input;
    const _Float16 * residual;
    const uint8_t * weights;
    const uint8_t * weights2;
    const float * gamma;
    const float * beta;
    const _Float16 * depthwise16;
    const float * depthwise_parameters;
    _Float16 * output;
    float * x;
    const float * no_object;
};

struct EncoderLayout {
    static const _Float16 * input(const EncoderArguments & a) { return a.input; }
    static const _Float16 * residual(const EncoderArguments & a) { return a.residual; }
    static const float * gamma(const EncoderArguments & a) { return a.gamma; }
    static const float * beta(const EncoderArguments & a) { return a.beta; }
    static const _Float16 * depthwise16(const EncoderArguments & a) { return a.depthwise16; }
    static const float * depthwise_parameters(const EncoderArguments & a) { return a.depthwise_parameters; }
    static _Float16 * output(const EncoderArguments & a) { return a.output; }
    static float * x(const EncoderArguments & a) { return a.x; }
    static const float * no_object(const EncoderArguments & a) { return a.no_object; }
};

struct TokenBlockUnits {
    static int units(const EncoderArguments &) { return kTokens / 32; }
};

struct TapTiles : fp16::Buffer<kTapTiles> {};
struct DownsampledTiles : fp16::Buffer<kHiddenTiles> {};
struct NormalizedTiles : fp16::Buffer<kHiddenTiles> {};
struct OutputTiles : fp16::Buffer<kHiddenTiles> {};
struct PixelTiles : fp16::Buffer<kHiddenTiles> {};
struct ProjectedTiles : fp16::Buffer<kHiddenTiles> {};
struct FuserInputTiles : fp16::Buffer<kHiddenTiles> {};
struct FuserHiddenTiles : fp16::Buffer<kFuserTiles> {};
struct FuserActivatedTiles : fp16::Buffer<kFuserTiles> {};
struct FuserOutputTiles : fp16::Buffer<kHiddenTiles> {};
struct MemoryTiles : fp16::Buffer<kMemoryDimensions / 32> {};

template <int kK, int kN>
struct EncoderWeights : gemm_fp16::Weights<kK, kN> {
    static const uint8_t * source(const EncoderArguments & a) { return a.weights; }
};
template <int kK, int kN>
struct EncoderWeights2 : gemm_fp16::Weights<kK, kN> {
    static const uint8_t * source(const EncoderArguments & a) { return a.weights2; }
};

template <class L, class A>
concept InputLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, InputLayout<A> L>
struct GatherTaps {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<TapTiles> tiles) {
        alignas(128) static constexpr _Float16 kZeros[64] = {};
        for (int line = 0; line < 16; line++) {
            for (int tap = 0; tap < 9; tap++) {
                const _Float16 * sources[2];
                for (int p = 0; p < 2; p++) {
                    const int pixel = 32 * unit.index + 2 * line + p;
                    const int row = 2 * (pixel / kGrid) + tap / 3 - 1;
                    const int column = 2 * (pixel % kGrid) + tap % 3 - 1;
                    sources[p] = row >= 0 && row < kGrid3 && column >= 0 && column < kGrid3
                                     ? L::input(a) + (static_cast<size_t>(row) * kGrid3 + column) * 64
                                     : kZeros;
                }
                rows::pair_to_tiles<64>(sources[0], sources[1], tiles.data + 2 * tap * kVectors, line);
            }
        }
    }
};

template <class L, class A>
concept NormLayout = requires(const A & a) {
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
};

template <class A, NormLayout<A> L>
struct NormalizeGelu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::In<DownsampledTiles> in, schedule::Out<NormalizedTiles> out) {
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            rows::tile_rows_f32<kHidden>(in.data, line, x[0], x[1]);
            tile::layer_norm<2, kHiddenTiles>(x, gamma, beta, kNorm2dEpsilon);
            vector::gelu_erf_batch<kHiddenTiles>(x[0]);
            vector::gelu_erf_batch<kHiddenTiles>(x[1]);
            rows::store_pair_to_tiles<kHidden>(x[0], x[1], out.data, line);
        }
    }
};

template <class L, class A>
concept OutputLayout = requires(const A & a) {
    { L::output(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, OutputLayout<A> L, class Tiles, int kChannels>
struct WriteF16 {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<Tiles> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            rows::tiles_to_pair<kChannels>(tiles.data, line, L::output(a) + row * kChannels,
                                           L::output(a) + (row + 1) * kChannels);
        }
    }
};

using DownsamplerSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<
        schedule::Stage<GatherTaps<EncoderArguments, EncoderLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<TapTiles, EncoderWeights<kTapTiles, kHiddenTiles>, DownsampledTiles>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<NormalizeGelu<EncoderArguments, EncoderLayout>, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<NormalizedTiles, EncoderWeights2<kHiddenTiles, kHiddenTiles>, OutputTiles>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteF16<EncoderArguments, EncoderLayout, OutputTiles, kHidden>, schedule::OnWorkers<2>>>,
    TokenBlockUnits>;

template <class A, InputLayout<A> L, class Tiles>
struct GatherF16 {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<Tiles> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            rows::pair_to_tiles<kHidden>(L::input(a) + row * kHidden, L::input(a) + (row + 1) * kHidden, tiles.data,
                                         line);
        }
    }
};

template <class L, class A>
concept HiddenLayout = OutputLayout<L, A> && requires(const A & a) {
    { L::x(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
concept ResidualLayout = HiddenLayout<L, A> && requires(const A & a) {
    { L::residual(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, ResidualLayout<A> L>
struct WriteProjected {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<ProjectedTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            rows::tile_rows_f32<kHidden>(tiles.data, line, x[0], x[1]);
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                Vector<float> residual[kHiddenTiles];
                rows::load<kHidden>(L::residual(a) + row * kHidden, residual);
                for (int i = 0; i < kHiddenTiles; i++) x[p][i] = x[p][i] + residual[i];
                rows::store<kHidden>(L::output(a) + row * kHidden, x[p]);
                rows::load<kHidden>(L::output(a) + row * kHidden, x[p]);
                Vector<float> * stream = vector::vectors(L::x(a) + row * kHidden);
                for (int i = 0; i < kHiddenTiles; i++) stream[i] = x[p][i];
            }
        }
    }
};

using ProjectionSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<
        schedule::Stage<GatherF16<EncoderArguments, EncoderLayout, PixelTiles>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<PixelTiles, EncoderWeights<kHiddenTiles, kHiddenTiles>, ProjectedTiles>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WriteProjected<EncoderArguments, EncoderLayout>, schedule::OnWorkers<1>>>,
    TokenBlockUnits>;

[[gnu::always_inline]] inline void depthwise(const _Float16 * input, const Vector<_Float16> * weights,
                                             const Vector<float> * biases, int y, int x0, int group,
                                             Vector<float> (&x)[8][kHiddenTiles]) {
    alignas(128) static constexpr _Float16 kZeros[64] = {};
    HVX_Vector sums[8][2];
    const HVX_Vector zero = Q6_V_vzero();
    for (int j = 0; j < 8; j++) {
        sums[j][0] = Q6_Vqf32_vadd_VsfVsf(biases[2 * group].bits, zero);
        sums[j][1] = Q6_Vqf32_vadd_VsfVsf(biases[2 * group + 1].bits, zero);
    }
    for (int ky = 0; ky < kDepthwiseKernel; ky++) {
        const int row = y + ky - kDepthwiseKernel / 2;
        if (row < 0 || row >= kGrid) continue;
        HVX_Vector w[kDepthwiseKernel];
#pragma clang loop unroll(full)
        for (int kx = 0; kx < kDepthwiseKernel; kx++) w[kx] = weights[(ky * kDepthwiseKernel + kx) * 4 + group].bits;
        const _Float16 * row_values = input + static_cast<size_t>(row) * kGrid * kHidden + 64 * group;
#pragma clang loop unroll(full)
        for (int i = 0; i < 8 + kDepthwiseKernel - 1; i++) {
            const int column = x0 + i - kDepthwiseKernel / 2;
            const HVX_Vector in =
                vector::load(column >= 0 && column < kGrid ? row_values + static_cast<size_t>(column) * kHidden
                                                           : kZeros)
                    .bits;
#pragma clang loop unroll(full)
            for (int kx = 0; kx < kDepthwiseKernel; kx++) {
                const int j = i - kx;
                if (j < 0 || j >= 8) continue;
                const HVX_VectorPair product = Q6_Wqf32_vmpy_VhfVhf(in, w[kx]);
                sums[j][0] = Q6_Vqf32_vadd_Vqf32Vqf32(sums[j][0], Q6_V_lo_W(product));
                sums[j][1] = Q6_Vqf32_vadd_Vqf32Vqf32(sums[j][1], Q6_V_hi_W(product));
            }
        }
    }
    for (int j = 0; j < 8; j++) {
        x[j][2 * group] = Vector<float>{Q6_Vsf_equals_Vqf32(sums[j][0])};
        x[j][2 * group + 1] = Vector<float>{Q6_Vsf_equals_Vqf32(sums[j][1])};
    }
}

template <class L, class A>
concept DepthwiseLayout = InputLayout<L, A> && requires(const A & a) {
    { L::depthwise16(a) } -> std::convertible_to<const _Float16 *>;
    { L::depthwise_parameters(a) } -> std::convertible_to<const float *>;
};

template <class A, DepthwiseLayout<A> L>
struct DepthwiseNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<FuserInputTiles> tiles) {
        const int y = unit.index / 2;
        const int first = (unit.index % 2) * 32;
        const auto * weights = vector::vectors(L::depthwise16(a));
        const auto * biases = vector::vectors(L::depthwise_parameters(a));
        const auto * gamma = biases + kHiddenTiles;
        const auto * beta = gamma + kHiddenTiles;
        for (int batch = 0; batch < 4; batch++) {
            Vector<float> x[8][kHiddenTiles];
            for (int group = 0; group < kHiddenTiles / 2; group++) {
                depthwise(L::input(a), weights, biases, y, first + 8 * batch, group, x);
            }
            for (int pair = 0; pair < 4; pair++) {
                Vector<float> rows2[2][kHiddenTiles];
                for (int i = 0; i < kHiddenTiles; i++) {
                    rows2[0][i] = x[2 * pair][i];
                    rows2[1][i] = x[2 * pair + 1][i];
                }
                tile::layer_norm<2, kHiddenTiles>(rows2, gamma, beta, kNorm2dEpsilon);
                const int line = 4 * batch + pair;
                for (int group = 0; group < kHiddenTiles / 2; group++) {
                    const VectorPair<_Float16> lines =
                        fp16::lines_of_rows(to_float16_interleaved(rows2[0][2 * group], rows2[0][2 * group + 1]),
                                            to_float16_interleaved(rows2[1][2 * group], rows2[1][2 * group + 1]));
                    tiles.data[(2 * group) * kVectors + line] = lines.low();
                    tiles.data[(2 * group + 1) * kVectors + line] = lines.high();
                }
            }
        }
    }
};

void prepare_depthwise(const float * depthwise, const float * gamma, const float * beta, Vector<_Float16> * weights16,
                       Vector<float> * parameters) {
    const Vector<float> * w = vector::vectors(depthwise);
    for (int tap = 0; tap < kDepthwiseKernel * kDepthwiseKernel; tap++) {
        for (int group = 0; group < kHiddenTiles / 2; group++) {
            weights16[tap * 4 + group] =
                to_float16(w[tap * kHiddenTiles + 2 * group], w[tap * kHiddenTiles + 2 * group + 1]);
        }
    }
    const Vector<float> * sources[3] = {w + kDepthwiseKernel * kDepthwiseKernel * kHiddenTiles, vector::vectors(gamma),
                                        vector::vectors(beta)};
    for (int k = 0; k < 3; k++) {
        for (int group = 0; group < kHiddenTiles / 2; group++) {
            const VectorPair<float> halves = deinterleave(sources[k][2 * group + 1], sources[k][2 * group]);
            parameters[k * kHiddenTiles + 2 * group] = halves.low();
            parameters[k * kHiddenTiles + 2 * group + 1] = halves.high();
        }
    }
}

template <class A, HiddenLayout<A> L>
struct AccumulateFuser {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<FuserOutputTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            rows::tile_rows_f32<kHidden>(tiles.data, line, x[0], x[1]);
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                Vector<float> * stream = vector::vectors(L::x(a) + row * kHidden);
                for (int i = 0; i < kHiddenTiles; i++) {
                    x[p][i] = x[p][i] + stream[i];
                    stream[i] = x[p][i];
                }
                rows::store<kHidden>(L::output(a) + row * kHidden, x[p]);
            }
        }
    }
};

using FuserSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<
        schedule::Stage<DepthwiseNorm<EncoderArguments, EncoderLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<
            gemm_fp16::Multiply<FuserInputTiles, EncoderWeights<kHiddenTiles, kFuserTiles>, FuserHiddenTiles>,
            schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<activations::Gelu<FuserHiddenTiles, FuserActivatedTiles>, schedule::OnWorkers<1>,
                        schedule::Ring<2>>,
        schedule::Stage<
            gemm_fp16::Multiply<FuserActivatedTiles, EncoderWeights2<kFuserTiles, kHiddenTiles>, FuserOutputTiles>,
            schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<AccumulateFuser<EncoderArguments, EncoderLayout>, schedule::OnWorkers<2>>>,
    TokenBlockUnits>;

Vector<float> round_to_bfloat16(Vector<float> x) {
    const Vector<uint32_t> bits = reinterpret<uint32_t>(x);
    const Vector<uint32_t> odd = (bits >> 16) & Vector<uint32_t>::splat(1u);
    return reinterpret<float>((bits + Vector<uint32_t>::splat(0x7FFFu) + odd) & Vector<uint32_t>::splat(0xFFFF0000u));
}

template <class L, class A>
concept MemoryLayout = OutputLayout<L, A> && requires(const A & a) {
    { L::no_object(a) } -> std::convertible_to<const float *>;
};

template <class A, MemoryLayout<A> L>
struct WriteMemory {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<MemoryTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kMemoryDimensions / 32];
            rows::tile_rows_f32<kMemoryDimensions>(tiles.data, line, x[0], x[1]);
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                for (int i = 0; i < kMemoryDimensions / 32; i++) {
                    if (L::no_object(a) != nullptr) x[p][i] = x[p][i] + vector::vectors(L::no_object(a))[i];
                    x[p][i] = round_to_bfloat16(x[p][i]);
                }
                rows::store<kMemoryDimensions>(L::output(a) + row * kMemoryDimensions, x[p]);
            }
        }
    }
};

using OutputSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<schedule::Stage<GatherF16<EncoderArguments, EncoderLayout, PixelTiles>, schedule::OnWorkers<0>,
                                    schedule::Ring<3>>,
                    schedule::Stage<gemm_fp16::Multiply<
                                        PixelTiles, EncoderWeights<kHiddenTiles, kMemoryDimensions / 32>, MemoryTiles>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<WriteMemory<EncoderArguments, EncoderLayout>, schedule::OnWorkers<1>>>,
    TokenBlockUnits>;

struct Timing {
    runtime::StageTimer * timer;
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const Timing & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct EncodingArguments : Timing {
    LayerWeights encoder;
    const FrameFeatures * features;
    const Decoded * decoded;
    MemoryBank * bank;
    int slot;
    _Float16 * host_features;
};

struct EncodingLayout {
    static constexpr EncodingArguments planned() { return {}; }
};

template <class... Edges>
using Encoding = schedule::Placed<EncodingArguments, Edges...>;

struct LowResLogits {
    using Element = float;
    static const float * address(const EncodingArguments & a) { return a.decoded->low_res.get(); }
};

struct EmbeddingHalves {
    using Element = _Float16;
    static const _Float16 * address(const EncodingArguments & a) { return a.features->embedding_f16.get(); }
};

struct BankSlot {
    using Element = _Float16;
    static _Float16 * address(const EncodingArguments & a) {
        return a.bank->features.get() + static_cast<size_t>(a.slot) * kTokens * kMemoryDimensions;
    }
};

struct InterpolatedRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kLowRes) * kImageSize;
};

struct MaskPlane : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kImageSize) * kImageSize;
};

struct FirstPlanes : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(4) * kGrid1 * kGrid1;
};

struct SecondPlanes : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(16) * kGrid2 * kGrid2;
};

struct ThirdRows : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kGrid3) * kGrid3 * 64;
};

struct DownsampledRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct PixelRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

template <int kBlock>
struct FusedRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct StreamRows : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct DepthwiseWeights : schedule::Tensor<Vector<_Float16>> {
    static constexpr size_t kCount = static_cast<size_t>(kDepthwiseKernel * kDepthwiseKernel) * 4;
};

struct DepthwiseParameters : schedule::Tensor<Vector<float>> {
    static constexpr size_t kCount = static_cast<size_t>(3) * kHidden / 32;
};

struct LowResRowUnits {
    static int units(const EncodingArguments &) { return kLowRes; }
};

struct ImageRowUnits {
    static int units(const EncodingArguments &) { return kImageSize; }
};

using RowInterpolationUses = Encoding<Reads<LowResLogits>, Writes<InterpolatedRows>>;

struct RowInterpolationLayout {
    static const float * low_res_logits(const RowInterpolationUses & a) { return a.read<LowResLogits>(); }
    static float * interpolated_rows(const RowInterpolationUses & a) { return a.write<InterpolatedRows>(); }
};

template <class L, class A>
concept InterpolatedRowsLayout = requires(const A & a) {
    { L::low_res_logits(a) } -> std::convertible_to<const float *>;
    { L::interpolated_rows(a) } -> std::convertible_to<float *>;
};

template <class A, InterpolatedRowsLayout<A> L>
struct RowInterpolation {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const float * in = L::low_res_logits(a) + static_cast<size_t>(y) * kLowRes;
        float * out = L::interpolated_rows(a) + static_cast<size_t>(y) * kImageSize;
        for (int x = 0; x < kImageSize; x++) {
            const Interpolation i = interpolation(x);
            out[x] = i.first_weight * in[i.first] + i.second_weight * in[i.second];
        }
    }
};

using RowInterpolationSchedule =
    schedule::Pipeline<RowInterpolationUses,
                       schedule::Chain<schedule::Stage<RowInterpolation<RowInterpolationUses, RowInterpolationLayout>,
                                                       schedule::OnWorkers<0>>>,
                       LowResRowUnits>;

using ColumnInterpolationUses = Encoding<Reads<InterpolatedRows>, Writes<MaskPlane>>;

struct ColumnInterpolationLayout {
    static const float * interpolated_rows(const ColumnInterpolationUses & a) { return a.read<InterpolatedRows>(); }
    static float * mask_plane(const ColumnInterpolationUses & a) { return a.write<MaskPlane>(); }
};

template <class L, class A>
concept MaskPlaneLayout = requires(const A & a) {
    { L::interpolated_rows(a) } -> std::convertible_to<const float *>;
    { L::mask_plane(a) } -> std::convertible_to<float *>;
};

template <class A, MaskPlaneLayout<A> L>
struct ColumnInterpolation {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const Interpolation i = interpolation(y);
        const Vector<float> first_weight = Vector<float>::splat(i.first_weight);
        const Vector<float> second_weight = Vector<float>::splat(i.second_weight);
        const float * rows = L::interpolated_rows(a);
        const Vector<float> * first = vector::vectors(rows + static_cast<size_t>(i.first) * kImageSize);
        const Vector<float> * second = vector::vectors(rows + static_cast<size_t>(i.second) * kImageSize);
        Vector<float> * out = vector::vectors(L::mask_plane(a) + static_cast<size_t>(y) * kImageSize);
        const Vector<float> one = Vector<float>::splat(1.0f);
        for (int v = 0; v < kImageSize / 32; v++) {
            const Vector<float> logit = first_weight * first[v] + second_weight * second[v];
            const Vector<float> e = vector::exp2(vector::minus_absolute(logit) * 1.4426950408889634f);
            const Vector<float> r = vector::reciprocal(one + e);
            const Vector<float> sigmoid = select(vector::sign_bit_set(logit), e * r, r);
            out[v] = sigmoid * kSigmoidScale + kSigmoidBias;
        }
    }
};

using ColumnInterpolationSchedule = schedule::Pipeline<
    ColumnInterpolationUses,
    schedule::Chain<schedule::Stage<ColumnInterpolation<ColumnInterpolationUses, ColumnInterpolationLayout>,
                                    schedule::OnWorkers<0>>>,
    ImageRowUnits>;

struct FirstStridedOf {
    static StridedArguments of(const Encoding<Reads<MaskPlane>, Writes<FirstPlanes>> & a) {
        return {a.read<MaskPlane>(),
                1,
                kGrid1,
                kGrid1,
                a.encoder.part<float>(encoder_part::kDownsampler1),
                a.encoder.part<float>(encoder_part::kDownsampler1Norm),
                4,
                a.write<FirstPlanes>(),
                nullptr};
    }
};

struct SecondStridedOf {
    static StridedArguments of(const Encoding<Reads<FirstPlanes>, Writes<SecondPlanes>> & a) {
        return {a.read<FirstPlanes>(),
                4,
                kGrid2,
                kGrid2,
                a.encoder.part<float>(encoder_part::kDownsampler2),
                a.encoder.part<float>(encoder_part::kDownsampler2Norm),
                16,
                a.write<SecondPlanes>(),
                nullptr};
    }
};

struct ThirdStridedOf {
    static StridedArguments of(const Encoding<Reads<SecondPlanes>, Writes<ThirdRows>> & a) {
        return {a.read<SecondPlanes>(),
                16,
                kGrid3,
                kGrid3,
                a.encoder.part<float>(encoder_part::kDownsampler3),
                a.encoder.part<float>(encoder_part::kDownsampler3Norm),
                64,
                nullptr,
                a.write<ThirdRows>()};
    }
};

struct DownsamplerOf {
    static EncoderArguments of(const Encoding<Reads<ThirdRows>, Writes<DownsampledRows>> & a) {
        EncoderArguments e{};
        e.input = a.read<ThirdRows>();
        e.weights = a.encoder.part<uint8_t>(encoder_part::kDownsampler4);
        e.weights2 = a.encoder.part<uint8_t>(encoder_part::kDownsamplerOutput);
        e.gamma = a.encoder.part<float>(encoder_part::kDownsampler4NormGamma);
        e.beta = a.encoder.part<float>(encoder_part::kDownsampler4NormBeta);
        e.output = a.write<DownsampledRows>();
        return e;
    }
};

struct ProjectionOf {
    static EncoderArguments of(
        const Encoding<Reads<EmbeddingHalves>, Reads<DownsampledRows>, Writes<PixelRows>, Writes<StreamRows>> & a) {
        EncoderArguments e{};
        e.input = a.read<EmbeddingHalves>();
        e.residual = a.read<DownsampledRows>();
        e.weights = a.encoder.part<uint8_t>(encoder_part::kPixelProjection);
        e.output = a.write<PixelRows>();
        e.x = a.write<StreamRows>();
        return e;
    }
};

struct GeluPlacement {
    static runtime::Status run(const Encoding<Writes<activations::GeluTable>> & a) {
        vector::place_gelu_table(a.write<activations::GeluTable>());
        return {};
    }
};

constexpr int fuser_part(int block) {
    return block == 0 ? encoder_part::kFuser1Depthwise : encoder_part::kFuser2Depthwise;
}

template <int kBlock>
struct DepthwisePreparation {
    static runtime::Status run(const Encoding<Writes<DepthwiseWeights>, Writes<DepthwiseParameters>> & a) {
        prepare_depthwise(a.encoder.part<float>(fuser_part(kBlock)), a.encoder.part<float>(fuser_part(kBlock) + 1),
                          a.encoder.part<float>(fuser_part(kBlock) + 2), a.write<DepthwiseWeights>(),
                          a.write<DepthwiseParameters>());
        return {};
    }
};

template <int kBlock>
using FuserInput = std::conditional_t<kBlock == 0, PixelRows, FusedRows<0>>;

template <int kBlock>
struct FuserOf {
    static EncoderArguments of(
        const Encoding<Reads<FuserInput<kBlock>>, Reads<DepthwiseWeights>, Reads<DepthwiseParameters>,
                       Updates<StreamRows>, Writes<FusedRows<kBlock>>> & a) {
        EncoderArguments e{};
        e.input = a.template read<FuserInput<kBlock>>();
        e.output = a.template write<FusedRows<kBlock>>();
        e.x = a.template write<StreamRows>();
        e.depthwise16 = reinterpret_cast<const _Float16 *>(a.template read<DepthwiseWeights>());
        e.depthwise_parameters = reinterpret_cast<const float *>(a.template read<DepthwiseParameters>());
        e.weights = a.encoder.template part<uint8_t>(fuser_part(kBlock) + 3);
        e.weights2 = a.encoder.template part<uint8_t>(fuser_part(kBlock) + 4);
        return e;
    }
};

struct OutputOf {
    static EncoderArguments of(const Encoding<Reads<FusedRows<1>>, Writes<BankSlot>> & a) {
        EncoderArguments e{};
        e.input = a.read<FusedRows<1>>();
        e.weights = a.encoder.part<uint8_t>(encoder_part::kOutputProjection);
        e.output = a.write<BankSlot>();
        e.no_object = a.decoded->object_score > 0.0f ? nullptr : a.encoder.part<float>(encoder_part::kNoObjectSpatial);
        return e;
    }
};

struct HostCopy {
    static runtime::Status run(const Encoding<Reads<BankSlot>> & a) {
        if (a.host_features != nullptr) {
            memcpy(a.host_features, a.read<BankSlot>(), sizeof(_Float16) * kTokens * kMemoryDimensions);
        }
        return {};
    }
};

using EncodingGraph = schedule::Graph<
    EncodingArguments, EncodingLayout,
    schedule::Sequence<
        RowInterpolationSchedule, ColumnInterpolationSchedule, schedule::Serial<Lap<stat::kMaskMicroseconds>>,
        schedule::Bound<StridedSchedule, FirstStridedOf>, schedule::Bound<StridedSchedule, SecondStridedOf>,
        schedule::Bound<StridedSchedule, ThirdStridedOf>, schedule::Bound<DownsamplerSchedule, DownsamplerOf>,
        schedule::Serial<Lap<stat::kDownsamplerMicroseconds>>, schedule::Bound<ProjectionSchedule, ProjectionOf>,
        schedule::Serial<GeluPlacement>, schedule::Serial<DepthwisePreparation<0>>,
        schedule::Bound<FuserSchedule, FuserOf<0>>, schedule::Serial<DepthwisePreparation<1>>,
        schedule::Bound<FuserSchedule, FuserOf<1>>, schedule::Serial<Lap<stat::kFuserMicroseconds>>,
        schedule::Bound<OutputSchedule, OutputOf>, schedule::Serial<HostCopy>,
        schedule::Serial<Lap<stat::kOutputMicroseconds>>>>;

}

runtime::Status run_memory_encoder(runtime::Session & session, const MemoryEncoderArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    FrameFeatures * features = frame_features(session);
    Decoded * decoded = decoded_mask(session);
    MemoryBank * bank = memory_bank(session);
    if (features == nullptr || decoded == nullptr || bank == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (!features->valid || !decoded->valid || a.slot < 0 || a.slot >= bank->slots) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> encoder = layer_in_model(session, a.references);
    if (!encoder) return std::unexpected(encoder.error());

    runtime::StageTimer timer(a.statistics);
    const runtime::Status status =
        EncodingGraph::run(use, {{&timer}, *encoder, features, decoded, bank, a.slot, a.features});
    if (!status) return status;
    call_timer.lap(stat::kTotalMicroseconds);
    return {};
}

}
