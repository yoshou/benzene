#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/kernels/gelu.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/kernels/rows.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace encoder_part = protocol::sam2::memory_encoder_part;
namespace fp16_tile = kernels::fp16_tile;
namespace gelu = kernels::gelu;
namespace layer_norm = kernels::layer_norm;
namespace rows = kernels::rows;
namespace stat = protocol::sam2::memory_encoder_stat;
using fp16_tile::kVectors;
using hvx::Vector;
using hvx::VectorPair;
using protocol::sam2::kGrid;
using protocol::sam2::kHidden;
using protocol::sam2::kImageSize;
using protocol::sam2::kLowRes;
using protocol::sam2::kMemoryDimensions;
using protocol::sam2::kTokens;

constexpr float kNorm2dEpsilon = 1e-6f;
constexpr float kSigmoidScale = 20.0f;  // sigmoid_scale_for_mem_enc
constexpr float kSigmoidBias = -10.0f;  // sigmoid_bias_for_mem_enc
constexpr int kFuserHidden = 1024;
constexpr int kDepthwiseKernel = 7;
// The downsampler's grids: 1024 -> 512 -> 256 -> 128 -> 64.
constexpr int kGrid1 = kImageSize / 2;
constexpr int kGrid2 = kImageSize / 4;
constexpr int kGrid3 = kImageSize / 8;

struct Workspace {
    runtime::HeapArray<float> rows;      // the upsampling's horizontal pass [256][1024]
    runtime::HeapArray<float> mask;      // the mask for the memory [1024][1024]
    runtime::HeapArray<float> planes1;   // [4][512][512]
    runtime::HeapArray<float> planes2;   // [16][256][256]
    runtime::HeapArray<_Float16> rows3;  // [128 * 128][64]
    runtime::HeapArray<_Float16> a;      // [kTokens][256]
    runtime::HeapArray<_Float16> b;      // [kTokens][256]
    runtime::HeapArray<float> x;         // the fuser's residual stream [kTokens][256]
    runtime::HeapArray<Vector<_Float16>> gelu_table;
    runtime::HeapArray<Vector<_Float16>> depthwise16;        // [49][4]
    runtime::HeapArray<Vector<float>> depthwise_parameters;  // biases, gamma, beta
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

// ---- the mask for the memory: F.interpolate(low_res, 1024 x 1024, bilinear) as PyTorch computes it (per output
// position src = 0.25 (dst + 0.5) - 0.5, clamped at 0; the horizontal interpolation of the two source rows, then the
// vertical), then sigmoid * 20 - 10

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
    const float * low_res;  // [256][256]
    float * rows;           // [256][1024]
    float * mask;           // [1024][1024]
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
    const Vector<float> * first = hvx::vectors(job->rows + static_cast<size_t>(i.first) * kImageSize);
    const Vector<float> * second = hvx::vectors(job->rows + static_cast<size_t>(i.second) * kImageSize);
    Vector<float> * out = hvx::vectors(job->mask + static_cast<size_t>(y) * kImageSize);
    const Vector<float> one = Vector<float>::splat(1.0f);
    for (int v = 0; v < kImageSize / 32; v++) {
        const Vector<float> logit = first_weight * first[v] + second_weight * second[v];
        // sigmoid: with e = exp(-|x|) in (0, 1], 1 / (1 + e) for x >= 0, e / (1 + e) below
        const Vector<float> e = vector_math::exp2(vector_math::minus_absolute(logit) * 1.4426950408889634f);
        const Vector<float> r = vector_math::reciprocal(one + e);
        const Vector<float> sigmoid = select(vector_math::sign_bit_set(logit), e * r, r);
        out[v] = sigmoid * kSigmoidScale + kSigmoidBias;
    }
}

// ---- the mask downsampler's small convolutions (planar fp32): out[co][y][x] = b[co] + sum w[co][ci][ky][kx]
// in[ci][2 y + ky - 1][2 x + kx - 1] (zero padding), LayerNorm2d over co, GELU; 32 outputs of a row per item.

struct StridedJob {
    const float * input;  // planes [input_channels][2 height][2 width]
    int input_channels;
    int height;             // output
    int width;              // output, a multiple of 32
    const float * weights;  // [output_channels][input_channels][3][3], then the biases
    const float * norm;     // gamma, then beta [output_channels]
    int output_channels;
    float * planes;   // output planes, or nullptr
    _Float16 * rows;  // output rows [height * width][output_channels], or nullptr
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
            const VectorPair<float> pairs = deinterleave(hvx::load(in + 32), hvx::load(in));
            const Vector<float> center = pairs.low();  // column 2 x
            const Vector<float> right = pairs.high();  // 2 x + 1
            const Vector<float> left = slide_up(right, Vector<float>::splat(group > 0 ? in[-1] : 0.0f), 4);  // 2 x - 1
            const float * w = job->weights + (static_cast<size_t>(c) * 3 + ky) * 3;
            for (int o = 0; o < outputs; o++) {
                const float * wo = w + static_cast<size_t>(o) * job->input_channels * 9;
                sums[o] = sums[o] + left * wo[0] + center * wo[1] + right * wo[2];
            }
        }
    }

    // LayerNorm2d over the output channels per pixel (lane), GELU
    Vector<float> mean = Vector<float>::zero();
    for (int o = 0; o < outputs; o++) mean = mean + sums[o];
    mean = mean * (1.0f / static_cast<float>(outputs));
    Vector<float> variance = Vector<float>::zero();
    for (int o = 0; o < outputs; o++) {
        sums[o] = sums[o] - mean;
        variance = variance + sums[o] * sums[o];
    }
    const Vector<float> inverse = vector_math::precise_reciprocal_square_root(
        variance * (1.0f / static_cast<float>(outputs)) + Vector<float>::splat(kNorm2dEpsilon));
    for (int o = 0; o < outputs; o++) {
        sums[o] = vector_math::gelu_erf(sums[o] * inverse * job->norm[o] + job->norm[outputs + o]);
    }

    const size_t first_pixel = static_cast<size_t>(y) * job->width + 32 * group;
    if (job->planes != nullptr) {
        for (int o = 0; o < outputs; o++) {
            hvx::store(job->planes + static_cast<size_t>(o) * job->height * job->width + first_pixel, sums[o]);
        }
        return;
    }
    // per channel its 32 pixels as fp16 (explicit conversions: see to_f16_rows in mask_decoder.cpp), then per pixel
    // its channels
    alignas(128) _Float16 values[kMaximumStridedChannels][64];
    for (int o = 0; o < outputs; o++) hvx::store(values[o], to_float16(sums[o], Vector<float>::zero()));
    for (int p = 0; p < 32; p++) {
        _Float16 * row = job->rows + (first_pixel + p) * outputs;
        for (int o = 0; o < outputs; o++) row[o] = values[o][p];
    }
}

runtime::Status convolve(runtime::Session & session, StridedJob job) {
    return runtime::parallel_for(session, runtime::kHvxThreads, job.height * (job.width / 32), convolve_strided, &job);
}

// ---- the downsampler's last convolution (3x3 stride 2 as a GEMM over 9 taps) with LayerNorm2d and GELU, then its
// 1x1 output; the pixel projection plus that; the fuser's blocks; the output projection into the bank slot

constexpr int kHiddenTiles = kHidden / 32;
constexpr int kTapTiles = 9 * 64 / 32;
constexpr int kFuserTiles = kFuserHidden / 32;

struct EncoderArguments {
    const _Float16 * input;     // rows3 [128 * 128][64]; the pixel features; the fuser's input a
    const _Float16 * residual;  // the downsampler's output b (the projection's residual)
    const uint8_t * weights;
    const uint8_t * weights2;
    const float * gamma;
    const float * beta;
    const _Float16 * depthwise16;  // prepare_depthwise's
    const float * depthwise_parameters;
    const _Float16 * gelu_table;
    _Float16 * output;        // b; a; the next block's a; the bank slot
    float * x;                // the fuser's residual stream
    const float * no_object;  // the output: no_obj_embed_spatial, or nullptr
};

struct TapTiles : fp16_tile::Buffer<kTapTiles> {};
struct DownsampledTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct NormalizedTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct OutputTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct PixelTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct ProjectedTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct FuserInputTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct FuserHiddenTiles : fp16_tile::Buffer<kFuserTiles> {};
struct FuserActivatedTiles : fp16_tile::Buffer<kFuserTiles> {};
struct FuserOutputTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct MemoryTiles : fp16_tile::Buffer<kMemoryDimensions / 32> {};

template <int kK, int kN>
struct EncoderWeights : fp16_tile::Weights<kK, kN> {
    static const uint8_t * source(const EncoderArguments & a) { return a.weights; }
};
template <int kK, int kN>
struct EncoderWeights2 : fp16_tile::Weights<kK, kN> {
    static const uint8_t * source(const EncoderArguments & a) { return a.weights2; }
};

// Output pixel (y, x) of the 64 grid reads tap t at (2 y + t / 3 - 1, 2 x + t % 3 - 1) of the 128 grid (zeros outside).
struct GatherTaps {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::Unit unit, schedule::Out<TapTiles> tiles) {
        alignas(128) static constexpr _Float16 kZeros[64] = {};
        for (int line = 0; line < 16; line++) {
            for (int tap = 0; tap < 9; tap++) {
                const _Float16 * sources[2];
                for (int p = 0; p < 2; p++) {
                    const int pixel = 32 * unit.index + 2 * line + p;
                    const int row = 2 * (pixel / kGrid) + tap / 3 - 1;
                    const int column = 2 * (pixel % kGrid) + tap % 3 - 1;
                    sources[p] = row >= 0 && row < kGrid3 && column >= 0 && column < kGrid3
                                     ? a.input + (static_cast<size_t>(row) * kGrid3 + column) * 64
                                     : kZeros;
                }
                rows::pair_to_tiles<64>(sources[0], sources[1], tiles.data + 2 * tap * kVectors, line);
            }
        }
    }
};

// LayerNorm2d and GELU (fp32) of the downsampled tiles.
struct NormalizeGelu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::In<DownsampledTiles> in, schedule::Out<NormalizedTiles> out) {
        const auto * gamma = hvx::vectors(a.gamma);
        const auto * beta = hvx::vectors(a.beta);
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            rows::tile_rows_f32<kHidden>(in.data, line, x[0], x[1]);
            layer_norm::normalize<2, kHiddenTiles>(x, gamma, beta, kNorm2dEpsilon);
            vector_math::gelu_erf_batch<kHiddenTiles>(x[0]);
            vector_math::gelu_erf_batch<kHiddenTiles>(x[1]);
            rows::store_pair_to_tiles<kHidden>(x[0], x[1], out.data, line);
        }
    }
};

template <class Tiles, int kChannels>
struct WriteF16 {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::Unit unit, schedule::In<Tiles> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            rows::tiles_to_pair<kChannels>(tiles.data, line, a.output + row * kChannels,
                                           a.output + (row + 1) * kChannels);
        }
    }
};

using DownsamplerSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<
        schedule::Stage<GatherTaps, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<fp16_tile::Matmul<TapTiles, EncoderWeights<kTapTiles, kHiddenTiles>, DownsampledTiles>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<NormalizeGelu, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<fp16_tile::Matmul<NormalizedTiles, EncoderWeights2<kHiddenTiles, kHiddenTiles>, OutputTiles>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteF16<OutputTiles, kHidden>, schedule::OnWorkers<2>>>>;

template <class Tiles>
struct GatherF16 {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::Unit unit, schedule::Out<Tiles> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            rows::pair_to_tiles<kHidden>(a.input + row * kHidden, a.input + (row + 1) * kHidden, tiles.data, line);
        }
    }
};

// a = the projection + b (fp16), and x = a (fp32).
struct WriteProjected {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::Unit unit, schedule::In<ProjectedTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            rows::tile_rows_f32<kHidden>(tiles.data, line, x[0], x[1]);
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                Vector<float> residual[kHiddenTiles];
                rows::load<kHidden>(a.residual + row * kHidden, residual);
                for (int i = 0; i < kHiddenTiles; i++) x[p][i] = x[p][i] + residual[i];
                rows::store<kHidden>(a.output + row * kHidden, x[p]);
                rows::load<kHidden>(a.output + row * kHidden, x[p]);
                Vector<float> * stream = hvx::vectors(a.x + row * kHidden);
                for (int i = 0; i < kHiddenTiles; i++) stream[i] = x[p][i];
            }
        }
    }
};

using ProjectionSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<
        schedule::Stage<GatherF16<PixelTiles>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<fp16_tile::Matmul<PixelTiles, EncoderWeights<kHiddenTiles, kHiddenTiles>, ProjectedTiles>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WriteProjected, schedule::OnWorkers<1>>>>;

// The fuser block's depthwise 7x7 (zero padding) of 8 consecutive pixels of row y from x0, the 64 channels of
// `group`: fp16 inputs and weights, qf32 sums from the bias (per pixel the group's even channels, then its odd
// ones, as f32).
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
                hvx::load(column >= 0 && column < kGrid ? row_values + static_cast<size_t>(column) * kHidden : kZeros)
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

// The depthwise of the unit's 32 pixels (half a row), then its LayerNorm2d (the channels as even / odd halves per
// group: the parameters prepared in that order), into activation tiles.
struct DepthwiseNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::Unit unit, schedule::Out<FuserInputTiles> tiles) {
        const int y = unit.index / 2;
        const int first = (unit.index % 2) * 32;
        const auto * weights = hvx::vectors(a.depthwise16);
        const auto * biases = hvx::vectors(a.depthwise_parameters);
        const auto * gamma = biases + kHiddenTiles;
        const auto * beta = gamma + kHiddenTiles;
        for (int batch = 0; batch < 4; batch++) {
            Vector<float> x[8][kHiddenTiles];
            for (int group = 0; group < kHiddenTiles / 2; group++) {
                depthwise(a.input, weights, biases, y, first + 8 * batch, group, x);
            }
            for (int pair = 0; pair < 4; pair++) {
                Vector<float> rows2[2][kHiddenTiles];
                for (int i = 0; i < kHiddenTiles; i++) {
                    rows2[0][i] = x[2 * pair][i];
                    rows2[1][i] = x[2 * pair + 1][i];
                }
                layer_norm::normalize<2, kHiddenTiles>(rows2, gamma, beta, kNorm2dEpsilon);
                const int line = 4 * batch + pair;
                for (int group = 0; group < kHiddenTiles / 2; group++) {
                    const VectorPair<_Float16> lines =
                        fp16_tile::lines_of_rows(to_float16_interleaved(rows2[0][2 * group], rows2[0][2 * group + 1]),
                                                 to_float16_interleaved(rows2[1][2 * group], rows2[1][2 * group + 1]));
                    tiles.data[(2 * group) * kVectors + line] = lines.low();
                    tiles.data[(2 * group + 1) * kVectors + line] = lines.high();
                }
            }
        }
    }
};

// The depthwise weights as fp16 [49][256]; the biases, gamma and beta per 64-channel group as its even, then its odd
// channels (f32).
void prepare_depthwise(const float * depthwise, const float * gamma, const float * beta, Vector<_Float16> * weights16,
                       Vector<float> * parameters) {
    const Vector<float> * w = hvx::vectors(depthwise);
    for (int tap = 0; tap < kDepthwiseKernel * kDepthwiseKernel; tap++) {
        for (int group = 0; group < kHiddenTiles / 2; group++) {
            weights16[tap * 4 + group] =
                to_float16(w[tap * kHiddenTiles + 2 * group], w[tap * kHiddenTiles + 2 * group + 1]);
        }
    }
    const Vector<float> * sources[3] = {w + kDepthwiseKernel * kDepthwiseKernel * kHiddenTiles, hvx::vectors(gamma),
                                        hvx::vectors(beta)};
    for (int k = 0; k < 3; k++) {
        for (int group = 0; group < kHiddenTiles / 2; group++) {
            const VectorPair<float> halves = deinterleave(sources[k][2 * group + 1], sources[k][2 * group]);
            parameters[k * kHiddenTiles + 2 * group] = halves.low();
            parameters[k * kHiddenTiles + 2 * group + 1] = halves.high();
        }
    }
}

struct FuserGelu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::In<FuserHiddenTiles> hidden,
                    schedule::Out<FuserActivatedTiles> activated) {
        for (size_t i = 0; i < FuserHiddenTiles::kCount; i++)
            gelu::apply(a.gelu_table, hidden.data[i], activated.data + i);
    }
};

// x += pwconv2 (gamma in its weights); the next block's input a = fp16(x).
struct AccumulateFuser {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::Unit unit, schedule::In<FuserOutputTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            rows::tile_rows_f32<kHidden>(tiles.data, line, x[0], x[1]);
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                Vector<float> * stream = hvx::vectors(a.x + row * kHidden);
                for (int i = 0; i < kHiddenTiles; i++) {
                    x[p][i] = x[p][i] + stream[i];
                    stream[i] = x[p][i];
                }
                rows::store<kHidden>(a.output + row * kHidden, x[p]);
            }
        }
    }
};

using FuserSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<
        schedule::Stage<DepthwiseNorm, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<fp16_tile::Matmul<FuserInputTiles, EncoderWeights<kHiddenTiles, kFuserTiles>, FuserHiddenTiles>,
                        schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<FuserGelu, schedule::OnWorkers<1>, schedule::Ring<2>>,
        schedule::Stage<
            fp16_tile::Matmul<FuserActivatedTiles, EncoderWeights2<kFuserTiles, kHiddenTiles>, FuserOutputTiles>,
            schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<AccumulateFuser, schedule::OnWorkers<2>>>>;

// The memory features into the slot: + no_obj_embed_spatial without the object, rounded to bf16 (to nearest even),
// held in fp16 (explicit conversions: see to_f16_rows in mask_decoder.cpp).
Vector<float> round_to_bfloat16(Vector<float> x) {
    const Vector<uint32_t> bits = reinterpret<uint32_t>(x);
    const Vector<uint32_t> odd = (bits >> 16) & Vector<uint32_t>::splat(1u);
    return reinterpret<float>((bits + Vector<uint32_t>::splat(0x7FFFu) + odd) & Vector<uint32_t>::splat(0xFFFF0000u));
}

struct WriteMemory {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EncoderArguments & a, schedule::Unit unit, schedule::In<MemoryTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kMemoryDimensions / 32];
            rows::tile_rows_f32<kMemoryDimensions>(tiles.data, line, x[0], x[1]);
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                for (int i = 0; i < kMemoryDimensions / 32; i++) {
                    if (a.no_object != nullptr) x[p][i] = x[p][i] + hvx::vectors(a.no_object)[i];
                    x[p][i] = round_to_bfloat16(x[p][i]);
                }
                rows::store<kMemoryDimensions>(a.output + row * kMemoryDimensions, x[p]);
            }
        }
    }
};

using OutputSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<schedule::Stage<GatherF16<PixelTiles>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<fp16_tile::Matmul<PixelTiles, EncoderWeights<kHiddenTiles, kMemoryDimensions / 32>,
                                                      MemoryTiles>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<WriteMemory, schedule::OnWorkers<1>>>>;

}  // namespace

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
    uint8_t * table = session.vtcm() + session.vtcm_bytes() - gelu::kTableBytes;
    if (!gelu::place_table(w->gelu_table, table)) return std::unexpected(runtime::Error::kNoMemory);
    runtime::Session gelu_session =
        session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - gelu::kTableBytes));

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

    // x = pix_feat_proj(pix_feat) + the mask features (fp16), then the fuser's blocks on the fp32 residual
    e.input = features->embedding_f16.get();
    e.residual = w->b.get();
    e.weights = encoder->part<uint8_t>(encoder_part::kPixelProjection);
    e.output = w->a.get();
    e.x = w->x.get();
    status = ProjectionSchedule::run(session, e, kTokens / 32);
    _Float16 * block_rows[2] = {w->a.get(), w->b.get()};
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
        e.gelu_table = reinterpret_cast<const _Float16 *>(table);
        status = FuserSchedule::run(gelu_session, e, kTokens / 32);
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

}  // namespace benzene::models::sam2
