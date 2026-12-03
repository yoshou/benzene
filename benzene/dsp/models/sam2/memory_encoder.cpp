#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/layer_weights.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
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

struct Workspace {
    runtime::HeapArray<float> rows;
    runtime::HeapArray<float> mask;
    runtime::HeapArray<float> planes1;
    runtime::HeapArray<float> planes2;
    runtime::HeapArray<_Float16> rows3;
    runtime::HeapArray<_Float16> a;
    runtime::HeapArray<_Float16> b;
    runtime::HeapArray<float> x;
    runtime::HeapArray<Vector<_Float16>> depthwise16;
    runtime::HeapArray<Vector<float>> depthwise_parameters;
};

runtime::Status allocate_workspace(Workspace * w) {
    if (w->rows) return {};
    bool allocated = runtime::allocate(w->rows, static_cast<size_t>(kLowRes) * kImageSize);
    allocated &= runtime::allocate(w->mask, static_cast<size_t>(kImageSize) * kImageSize);
    allocated &= runtime::allocate(w->planes1, static_cast<size_t>(4) * kGrid1 * kGrid1);
    allocated &= runtime::allocate(w->planes2, static_cast<size_t>(16) * kGrid2 * kGrid2);
    allocated &= runtime::allocate(w->rows3, static_cast<size_t>(kGrid3) * kGrid3 * 64);
    allocated &= runtime::allocate(w->a, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->b, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->x, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->depthwise16, static_cast<size_t>(kDepthwiseKernel * kDepthwiseKernel) * 4);
    allocated &= runtime::allocate(w->depthwise_parameters, static_cast<size_t>(3) * kHidden / 32);
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    return {};
}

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

struct UpsampleJob {
    const float * low_res;
    float * rows;
    float * mask;
};

void interpolate_rows(void * context, int y, int) {
    const auto * job = static_cast<const UpsampleJob *>(context);
    const float * in = job->low_res + static_cast<size_t>(y) * kLowRes;
    float * out = job->rows + static_cast<size_t>(y) * kImageSize;
    for (int x = 0; x < kImageSize; x++) {
        const Interpolation i = interpolation(x);
        out[x] = i.first_weight * in[i.first] + i.second_weight * in[i.second];
    }
}

void interpolate_columns(void * context, int y, int) {
    const auto * job = static_cast<const UpsampleJob *>(context);
    const Interpolation i = interpolation(y);
    const Vector<float> first_weight = Vector<float>::splat(i.first_weight);
    const Vector<float> second_weight = Vector<float>::splat(i.second_weight);
    const Vector<float> * first = vector::vectors(job->rows + static_cast<size_t>(i.first) * kImageSize);
    const Vector<float> * second = vector::vectors(job->rows + static_cast<size_t>(i.second) * kImageSize);
    Vector<float> * out = vector::vectors(job->mask + static_cast<size_t>(y) * kImageSize);
    const Vector<float> one = Vector<float>::splat(1.0f);
    for (int v = 0; v < kImageSize / 32; v++) {
        const Vector<float> logit = first_weight * first[v] + second_weight * second[v];
        const Vector<float> e = vector::exp2(vector::minus_absolute(logit) * 1.4426950408889634f);
        const Vector<float> r = vector::reciprocal(one + e);
        const Vector<float> sigmoid = select(vector::sign_bit_set(logit), e * r, r);
        out[v] = sigmoid * kSigmoidScale + kSigmoidBias;
    }
}

struct StridedJob {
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

constexpr int kMaximumStridedChannels = 64;

void convolve_strided(void * context, int item, int) {
    const auto * job = static_cast<const StridedJob *>(context);
    const int groups = job->width / 32;
    const int y = item / groups;
    const int group = item % groups;
    const int input_width = 2 * job->width;
    const int input_height = 2 * job->height;
    const int outputs = job->output_channels;
    const float * biases = job->weights + static_cast<size_t>(outputs) * job->input_channels * 9;
    Vector<float> sums[kMaximumStridedChannels];
    for (int o = 0; o < outputs; o++) sums[o] = Vector<float>::splat(biases[o]);

    for (int c = 0; c < job->input_channels; c++) {
        for (int ky = 0; ky < 3; ky++) {
            const int row = 2 * y + ky - 1;
            if (row < 0 || row >= input_height) continue;
            const float * in = job->input + (static_cast<size_t>(c) * input_height + row) * input_width + 64 * group;
            const VectorPair<float> pairs = deinterleave(vector::load(in + 32), vector::load(in));
            const Vector<float> center = pairs.low();
            const Vector<float> right = pairs.high();
            const Vector<float> left = slide_up(right, Vector<float>::splat(group > 0 ? in[-1] : 0.0f), 4);
            const float * w = job->weights + (static_cast<size_t>(c) * 3 + ky) * 3;
            for (int o = 0; o < outputs; o++) {
                const float * wo = w + static_cast<size_t>(o) * job->input_channels * 9;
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
        sums[o] = vector::gelu_erf(sums[o] * inverse * job->norm[o] + job->norm[outputs + o]);
    }

    const size_t first_pixel = static_cast<size_t>(y) * job->width + 32 * group;
    if (job->planes != nullptr) {
        for (int o = 0; o < outputs; o++) {
            vector::store(job->planes + static_cast<size_t>(o) * job->height * job->width + first_pixel, sums[o]);
        }
        return;
    }
    alignas(128) _Float16 values[kMaximumStridedChannels][64];
    for (int o = 0; o < outputs; o++) vector::store(values[o], to_float16(sums[o], Vector<float>::zero()));
    for (int p = 0; p < 32; p++) {
        _Float16 * row = job->rows + (first_pixel + p) * outputs;
        for (int o = 0; o < outputs; o++) row[o] = values[o][p];
    }
}

runtime::Status convolve(runtime::Session & session, StridedJob job) {
    return runtime::parallel_for(session, runtime::kHvxThreads, job.height * (job.width / 32), convolve_strided, &job);
}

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
        schedule::Stage<WriteF16<EncoderArguments, EncoderLayout, OutputTiles, kHidden>, schedule::OnWorkers<2>>>>;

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
        schedule::Stage<WriteProjected<EncoderArguments, EncoderLayout>, schedule::OnWorkers<1>>>>;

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
        schedule::Stage<AccumulateFuser<EncoderArguments, EncoderLayout>, schedule::OnWorkers<2>>>>;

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
                    schedule::Stage<WriteMemory<EncoderArguments, EncoderLayout>, schedule::OnWorkers<1>>>>;

}

runtime::Status run_memory_encoder(runtime::Session & session, const MemoryEncoderArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

    FrameFeatures * features = frame_features(session);
    Decoded * decoded = decoded_mask(session);
    MemoryBank * bank = memory_bank(session);
    Workspace * w = session.state<Workspace>();
    if (features == nullptr || decoded == nullptr || bank == nullptr || w == nullptr) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    if (!features->valid || !decoded->valid || a.slot < 0 || a.slot >= bank->slots) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> encoder = layer_in_model(session, a.references);
    if (!encoder) return std::unexpected(encoder.error());
    runtime::Status status = allocate_workspace(w);
    if (!status) return status;

    runtime::StageTimer timer(a.statistics);
    UpsampleJob upsample{decoded->low_res.get(), w->rows.get(), w->mask.get()};
    status = runtime::parallel_for(session, runtime::kHvxThreads, kLowRes, interpolate_rows, &upsample);
    if (status)
        status = runtime::parallel_for(session, runtime::kHvxThreads, kImageSize, interpolate_columns, &upsample);
    if (!status) return status;
    timer.lap(stat::kMaskMicroseconds);

    const auto part = [&](int which) { return encoder->part<float>(which); };
    status = convolve(session, {w->mask.get(), 1, kGrid1, kGrid1, part(encoder_part::kDownsampler1),
                                part(encoder_part::kDownsampler1Norm), 4, w->planes1.get(), nullptr});
    if (status) {
        status = convolve(session, {w->planes1.get(), 4, kGrid2, kGrid2, part(encoder_part::kDownsampler2),
                                    part(encoder_part::kDownsampler2Norm), 16, w->planes2.get(), nullptr});
    }
    if (status) {
        status = convolve(session, {w->planes2.get(), 16, kGrid3, kGrid3, part(encoder_part::kDownsampler3),
                                    part(encoder_part::kDownsampler3Norm), 64, nullptr, w->rows3.get()});
    }
    if (!status) return status;
    EncoderArguments e{};
    e.input = w->rows3.get();
    e.weights = encoder->part<uint8_t>(encoder_part::kDownsampler4);
    e.weights2 = encoder->part<uint8_t>(encoder_part::kDownsamplerOutput);
    e.gamma = part(encoder_part::kDownsampler4NormGamma);
    e.beta = part(encoder_part::kDownsampler4NormBeta);
    e.output = w->b.get();
    status = DownsamplerSchedule::run(session, e, kTokens / 32);
    if (!status) return status;
    timer.lap(stat::kDownsamplerMicroseconds);

    e.input = features->embedding_f16.get();
    e.residual = w->b.get();
    e.weights = encoder->part<uint8_t>(encoder_part::kPixelProjection);
    e.output = w->a.get();
    e.x = w->x.get();
    status = ProjectionSchedule::run(session, e, kTokens / 32);
    _Float16 * block_rows[2] = {w->a.get(), w->b.get()};
    if (status) {
        schedule::Frame<activations::GeluTable> fuser(session);
        status = fuser.status();
        if (status) vector::place_gelu_table(fuser.get<activations::GeluTable>());
        for (int block = 0; status && block < 2; block++) {
            const int first_part = block == 0 ? encoder_part::kFuser1Depthwise : encoder_part::kFuser2Depthwise;
            e.input = block_rows[block];
            e.output = block_rows[block ^ 1];
            prepare_depthwise(part(first_part), part(first_part + 1), part(first_part + 2), w->depthwise16.get(),
                              w->depthwise_parameters.get());
            e.depthwise16 = reinterpret_cast<const _Float16 *>(w->depthwise16.get());
            e.depthwise_parameters = reinterpret_cast<const float *>(w->depthwise_parameters.get());
            e.weights = encoder->part<uint8_t>(first_part + 3);
            e.weights2 = encoder->part<uint8_t>(first_part + 4);
            status = FuserSchedule::run(fuser, e, kTokens / 32);
        }
    }
    if (!status) return status;
    timer.lap(stat::kFuserMicroseconds);

    _Float16 * slot = bank->features.get() + static_cast<size_t>(a.slot) * kTokens * kMemoryDimensions;
    e.input = block_rows[0];
    e.weights = encoder->part<uint8_t>(encoder_part::kOutputProjection);
    e.output = slot;
    e.no_object = decoded->object_score > 0.0f ? nullptr : part(encoder_part::kNoObjectSpatial);
    status = OutputSchedule::run(session, e, kTokens / 32);
    if (!status) return status;
    if (a.features != nullptr) memcpy(a.features, slot, sizeof(_Float16) * kTokens * kMemoryDimensions);
    timer.lap(stat::kOutputMicroseconds);
    call_timer.lap(stat::kTotalMicroseconds);
    return {};
}

}
