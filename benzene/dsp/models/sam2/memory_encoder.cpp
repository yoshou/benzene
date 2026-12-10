#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/sam2/rows.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/scalar/bilinear.h"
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
using fp16::kVectors;
using protocol::sam2::kGrid;
using protocol::sam2::kHidden;
using protocol::sam2::kImageSize;
using protocol::sam2::kLowRes;
using protocol::sam2::kMemoryDimensions;
using protocol::sam2::kTokens;
using schedule::Reads;
using schedule::Writes;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr float kNorm2dEpsilon = 1e-6f;
constexpr float kSigmoidScale = 20.0f;
constexpr int kFuserHidden = 1024;
constexpr int kDepthwiseKernel = 7;
constexpr int kGrid1 = kImageSize / 2;
constexpr int kGrid2 = kImageSize / 4;
constexpr int kGrid3 = kImageSize / 8;

constexpr int kHiddenTiles = kHidden / 32;
constexpr int kTapTiles = 9 * 64 / 32;
constexpr int kFuserTiles = kFuserHidden / 32;
constexpr int kThirdKTiles = 5;
constexpr int kThirdNTiles = 2;

template <int kCount>
[[gnu::always_inline]] inline void fast_sigmoid_mask_batch(Vector<float> * values) {
    Vector<float> t[kCount];
    Vector<float> denom[kCount];
    Vector<float> inv[kCount];
    const Vector<uint32_t> sign_mask = Vector<uint32_t>::splat(0x80000000u);
#pragma clang loop unroll(full)
    for (int k = 0; k < kCount; k++) {
        t[k] = vector::exp2_softmax(vector::minus_absolute(values[k]) * vector::math_constants::kLog2E);
        denom[k] = t[k] + 1.0f;
    }
    vector::reciprocal_batch<kCount>(denom, inv);
#pragma clang loop unroll(full)
    for (int k = 0; k < kCount; k++) {
        const Vector<float> mag = (1.0f - t[k]) * inv[k] * (0.5f * kSigmoidScale);
        values[k] = vector::reinterpret<float>(vector::reinterpret<uint32_t>(mag) |
                                               (vector::reinterpret<uint32_t>(values[k]) & sign_mask));
    }
}

struct SecondWeights : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1024;
};
struct ThirdWeights : schedule::Region<Vector<_Float16>, static_cast<size_t>(kThirdNTiles) * (kThirdKTiles + 1) * kVectors> {};

void pack_third_weights(const float * weights, Vector<_Float16> * out) {
    const float * biases = weights + static_cast<size_t>(64) * 16 * 9;
    const Vector<_Float16> zero16 = Vector<_Float16>::zero();
    const Vector<float> ones = Vector<float>::splat(1.0f);
    for (int cb = 0; cb < kThirdNTiles; cb++) {
        Vector<_Float16> * block = out + static_cast<size_t>(cb) * (kThirdKTiles + 1) * kVectors;
        for (int kt = 0; kt < kThirdKTiles; kt++) {
            Vector<_Float16> * tile = block + static_cast<size_t>(kt) * kVectors;
            for (int line = 0; line < 16; line++) {
                const int k0 = 32 * kt + 2 * line;
                if (k0 >= 144) {
                    tile[line] = zero16;
                    continue;
                }
                const int tap = k0 / 16;
                const int ci = k0 % 16;
                const float * base = weights + (static_cast<size_t>(32 * cb) * 16 + ci) * 9 + tap;
                alignas(128) float w0[32];
                alignas(128) float w1[32];
                for (int c = 0; c < 32; c++) {
                    w0[c] = base[static_cast<size_t>(c) * 144];
                    w1[c] = base[static_cast<size_t>(c) * 144 + 9];
                }
                tile[line] = to_float16_interleaved(vector::load(w0), vector::load(w1));
            }
        }
        Vector<_Float16> * store_block = block + static_cast<size_t>(kThirdKTiles) * kVectors;
        store_block[0] = to_float16_interleaved(ones, vector::load_unaligned(biases + 32 * cb));
        for (int v = 1; v < kVectors; v++) store_block[v] = zero16;
    }
}

struct ThirdArguments {
    const _Float16 * input;
    const float * norm;
    _Float16 * output;
};

struct ThirdBlockUnits {
    static int units(const ThirdArguments &) { return kGrid3 * kGrid3 / 32; }
};

struct ThirdTapTiles : fp16::Buffer<kThirdKTiles> {};
struct ThirdOutputTiles : fp16::Buffer<kThirdNTiles> {};
struct GeluBatchStaging : schedule::Staging<Vector<_Float16>, 16> {};

struct GatherThirdTaps {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const ThirdArguments & a, schedule::Unit unit, schedule::Out<ThirdTapTiles> tiles) {
        const _Float16 * input = a.input;
        const Vector<_Float16> zero = Vector<_Float16>::zero();
        const Mask first96 = Mask::first_bytes(96);
        const Mask first64 = Mask::first_bytes(64);
        const Mask first32 = Mask::first_bytes(32);
        const int first_pixel = unit.index * 32;
        for (int line = 0; line < 16; line++) {
            Vector<_Float16> v0[2];
            Vector<_Float16> v1[2];
            Vector<_Float16> v2[2];
#pragma clang loop unroll(full)
            for (int p = 0; p < 2; p++) {
                const int pixel = first_pixel + 2 * line + p;
                const int out_y = pixel / kGrid3;
                const int out_x = pixel % kGrid3;
                Vector<_Float16> r[3];
#pragma clang loop unroll(full)
                for (int ky = 0; ky < 3; ky++) {
                    const int in_row = 2 * out_y + ky - 1;
                    if (in_row < 0 || in_row >= kGrid2) {
                        r[ky] = zero;
                    } else if (out_x == 0) {
                        r[ky] = slide_up(vector::load(input + static_cast<size_t>(in_row) * kGrid2 * 16), zero, 32);
                    } else {
                        r[ky] = vector::load_unaligned(
                            input + (static_cast<size_t>(in_row) * kGrid2 + 2 * out_x - 1) * 16);
                    }
                }
                const Vector<_Float16> r1_rot = rotate_right_bytes(r[1], 32);
                const Vector<_Float16> r2_rot = rotate_right_bytes(r[2], 64);
                v0[p] = select(first96, r[0], r1_rot);
                v1[p] = select(first64, r1_rot, r2_rot);
                v2[p] = select(first32, r2_rot, zero);
            }
            const VectorPair<_Float16> p0 = fp16::lines_of_rows(v0[0], v0[1]);
            const VectorPair<_Float16> p1 = fp16::lines_of_rows(v1[0], v1[1]);
            const VectorPair<_Float16> p2 = fp16::lines_of_rows(v2[0], v2[1]);
            tiles.data[0 * kVectors + line] = p0.low();
            tiles.data[1 * kVectors + line] = p0.high();
            tiles.data[2 * kVectors + line] = p1.low();
            tiles.data[3 * kVectors + line] = p1.high();
            tiles.data[4 * kVectors + line] = p2.low();
        }
    }
};

struct ThirdMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<ThirdTapTiles> input, schedule::HeldIn<ThirdWeights> weights,
                    schedule::Out<ThirdOutputTiles> output) {
        tile::clear_fp16_accumulator();
        for (int cb = 0; cb < kThirdNTiles; cb++) {
            tile::fp16::multiply(input.data,
                                 weights.data + static_cast<size_t>(cb) * (kThirdKTiles + 1) * kVectors, kThirdKTiles,
                                 output.data + static_cast<size_t>(cb) * kVectors);
        }
    }
};

struct NormalizeGeluThird {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const ThirdArguments & a, schedule::Unit unit, schedule::In<ThirdOutputTiles> in) {
        const Vector<float> gamma[2] = {vector::load(a.norm), vector::load(a.norm + 32)};
        const Vector<float> beta[2] = {vector::load(a.norm + 64), vector::load(a.norm + 96)};
        _Float16 * out = a.output + static_cast<size_t>(unit.index) * 32 * 64;
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][2];
            rows::tile_rows_f32<64>(in.data, line, x[0], x[1]);
            tile::layer_norm<2, 2>(x, gamma, beta, kNorm2dEpsilon);
            vector::gelu_erf_batch<2>(x[0]);
            vector::gelu_erf_batch<2>(x[1]);
            vector::store(out + static_cast<size_t>(2 * line) * 64, to_float16(x[0][0], x[0][1]));
            vector::store(out + static_cast<size_t>(2 * line + 1) * 64, to_float16(x[1][0], x[1][1]));
        }
    }
};

using ThirdStridedSchedule = schedule::Pipeline<
    ThirdArguments,
    schedule::Chain<schedule::Stage<GatherThirdTaps, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<ThirdMultiply, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<NormalizeGeluThird, schedule::OnWorkers<1>>>,
    ThirdBlockUnits>;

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

template <class A, RowInputLayout<A> L>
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

using DownsamplerSchedule = schedule::Pipeline<
    EncoderArguments,
    schedule::Chain<
        schedule::Stage<GatherTaps<EncoderArguments, EncoderLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<TapTiles, EncoderWeights<kTapTiles, kHiddenTiles>, DownsampledTiles>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<NormalizeGelu<EncoderArguments, EncoderLayout>, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<NormalizedTiles, EncoderWeights2<kHiddenTiles, kHiddenTiles>, OutputTiles>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteRows<EncoderArguments, EncoderLayout, OutputTiles, kHidden>, schedule::OnWorkers<2>>>,
    TokenBlockUnits>;

template <class L, class A>
concept ResidualLayout = RowOutputLayout<L, A> && requires(const A & a) {
    { L::residual(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, ResidualLayout<A> L>
struct WriteProjected {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<ProjectedTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            const _Float16 * res0 = L::residual(a) + row * kHidden;
            const _Float16 * res1 = L::residual(a) + (row + 1) * kHidden;
            _Float16 * out0 = L::output(a) + row * kHidden;
            _Float16 * out1 = L::output(a) + (row + 1) * kHidden;
#pragma clang loop unroll(full)
            for (int v = 0; v < kHidden / 64; v++) {
                const VectorPair<_Float16> r =
                    fp16::rows_of_lines(tiles.data[(2 * v) * kVectors + line], tiles.data[(2 * v + 1) * kVectors + line]);
                const VectorPair<float> t0 = to_float32(r.low());
                const VectorPair<float> e0 = to_float32(vector::load(res0 + 64 * v));
                vector::store(out0 + 64 * v, to_float16(t0.low() + e0.low(), t0.high() + e0.high()));
                const VectorPair<float> t1 = to_float32(r.high());
                const VectorPair<float> e1 = to_float32(vector::load(res1 + 64 * v));
                vector::store(out1 + 64 * v, to_float16(t1.low() + e1.low(), t1.high() + e1.high()));
            }
        }
    }
};

using ProjectionSchedule =
    ProjectionPipeline<EncoderArguments, GatherRows<EncoderArguments, EncoderLayout, PixelTiles, kHidden>, PixelTiles,
                       EncoderWeights<kHiddenTiles, kHiddenTiles>, ProjectedTiles,
                       WriteProjected<EncoderArguments, EncoderLayout>, TokenBlockUnits>;

struct DepthwiseStaging : schedule::Staging<Vector<float>, 4 * kHiddenTiles> {};

[[gnu::always_inline]] inline void depthwise4(const _Float16 * input, const Vector<_Float16> * weights,
                                              const Vector<float> * biases, int y, int x0, int group,
                                              Vector<float> * out_staging) {
    alignas(128) static constexpr _Float16 kZeros[64] = {};
    HVX_Vector sums[4][2];
    const HVX_Vector zero = Q6_V_vzero();
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; j++) {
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
        for (int i = 0; i < 4 + kDepthwiseKernel - 1; i++) {
            const int column = x0 + i - kDepthwiseKernel / 2;
            const HVX_Vector in =
                vector::load(column >= 0 && column < kGrid ? row_values + static_cast<size_t>(column) * kHidden
                                                           : kZeros)
                    .bits;
#pragma clang loop unroll(full)
            for (int kx = 0; kx < kDepthwiseKernel; kx++) {
                const int j = i - kx;
                if (j < 0 || j >= 4) continue;
                const HVX_VectorPair product = Q6_Wqf32_vmpy_VhfVhf(in, w[kx]);
                sums[j][0] = Q6_Vqf32_vadd_Vqf32Vqf32(sums[j][0], Q6_V_lo_W(product));
                sums[j][1] = Q6_Vqf32_vadd_Vqf32Vqf32(sums[j][1], Q6_V_hi_W(product));
            }
        }
    }
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; j++) {
        out_staging[j * kHiddenTiles + 2 * group] = Vector<float>{Q6_Vsf_equals_Vqf32(sums[j][0])};
        out_staging[j * kHiddenTiles + 2 * group + 1] = Vector<float>{Q6_Vsf_equals_Vqf32(sums[j][1])};
    }
}

template <class L, class A>
concept DepthwiseLayout = RowInputLayout<L, A> && requires(const A & a) {
    { L::depthwise16(a) } -> std::convertible_to<const _Float16 *>;
    { L::depthwise_parameters(a) } -> std::convertible_to<const float *>;
};

template <class A, DepthwiseLayout<A> L>
struct DepthwiseNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Local<DepthwiseStaging> staging,
                    schedule::Out<FuserInputTiles> tiles) {
        const int y = unit.index / 2;
        const int first = (unit.index % 2) * 32;
        const auto * weights = vector::vectors(L::depthwise16(a));
        const auto * biases = vector::vectors(L::depthwise_parameters(a));
        const auto * gamma = biases + kHiddenTiles;
        const auto * beta = gamma + kHiddenTiles;
        for (int batch = 0; batch < 8; batch++) {
            for (int group = 0; group < kHiddenTiles / 2; group++) {
                depthwise4(L::input(a), weights, biases, y, first + 4 * batch, group, staging.data);
            }
            for (int pair = 0; pair < 2; pair++) {
                Vector<float> rows2[2][kHiddenTiles];
#pragma clang loop unroll(full)
                for (int i = 0; i < kHiddenTiles; i++) {
                    rows2[0][i] = staging.data[(2 * pair) * kHiddenTiles + i];
                    rows2[1][i] = staging.data[(2 * pair + 1) * kHiddenTiles + i];
                }
                tile::layer_norm<2, kHiddenTiles>(rows2, gamma, beta, kNorm2dEpsilon);
                const int line = 2 * batch + pair;
#pragma clang loop unroll(full)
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

template <class Input, class Output>
struct BatchedGelu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static_assert(Input::kCount % 8 == 0);

    static void run(schedule::In<Input> input, schedule::HeldIn<activations::GeluTable> table,
                    schedule::Out<Output> output) {
        const Vector<_Float16> zero = Vector<_Float16>::zero();
        for (size_t i = 0; i < Input::kCount; i += 8) {
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; k++) vector::gather_gelu_table(table.data, input.data[i + k], output.data + i + k);
#pragma clang loop unroll(full)
            for (int k = 0; k < 8; k++) output.data[i + k] = output.data[i + k] + max(input.data[i + k], zero);
        }
    }
};

template <class A, ResidualLayout<A> L>
struct AccumulateFuser {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<FuserOutputTiles> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            const _Float16 * res0 = L::residual(a) + row * kHidden;
            const _Float16 * res1 = L::residual(a) + (row + 1) * kHidden;
            _Float16 * out0 = L::output(a) + row * kHidden;
            _Float16 * out1 = L::output(a) + (row + 1) * kHidden;
#pragma clang loop unroll(full)
            for (int v = 0; v < kHidden / 64; v++) {
                const VectorPair<_Float16> r =
                    fp16::rows_of_lines(tiles.data[(2 * v) * kVectors + line], tiles.data[(2 * v + 1) * kVectors + line]);
                const VectorPair<float> t0 = to_float32(r.low());
                const VectorPair<float> e0 = to_float32(vector::load(res0 + 64 * v));
                vector::store(out0 + 64 * v, to_float16(t0.low() + e0.low(), t0.high() + e0.high()));
                const VectorPair<float> t1 = to_float32(r.high());
                const VectorPair<float> e1 = to_float32(vector::load(res1 + 64 * v));
                vector::store(out1 + 64 * v, to_float16(t1.low() + e1.low(), t1.high() + e1.high()));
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
concept MemoryLayout = RowOutputLayout<L, A> && requires(const A & a) {
    { L::no_object(a) } -> std::convertible_to<const float *>;
};

template <class A, MemoryLayout<A> L>
struct WriteMemory {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<MemoryTiles> tiles) {
        const Vector<float> * no_obj = L::no_object(a) != nullptr ? vector::vectors(L::no_object(a)) : nullptr;
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            const VectorPair<_Float16> r = fp16::rows_of_lines(tiles.data[line], tiles.data[kVectors + line]);
            const VectorPair<float> f0 = to_float32(r.low());
            const VectorPair<float> f1 = to_float32(r.high());
            Vector<float> a0 = f0.low();
            Vector<float> a1 = f0.high();
            Vector<float> b0 = f1.low();
            Vector<float> b1 = f1.high();
            if (no_obj != nullptr) {
                a0 = a0 + no_obj[0];
                a1 = a1 + no_obj[1];
                b0 = b0 + no_obj[0];
                b1 = b1 + no_obj[1];
            }
            vector::store(L::output(a) + row * kMemoryDimensions,
                          to_float16(round_to_bfloat16(a0), round_to_bfloat16(a1)));
            vector::store(L::output(a) + (row + 1) * kMemoryDimensions,
                          to_float16(round_to_bfloat16(b0), round_to_bfloat16(b1)));
        }
    }
};

using OutputSchedule =
    ProjectionPipeline<EncoderArguments, GatherRows<EncoderArguments, EncoderLayout, PixelTiles, kHidden>, PixelTiles,
                       EncoderWeights<kHiddenTiles, kMemoryDimensions / 32>, MemoryTiles,
                       WriteMemory<EncoderArguments, EncoderLayout>, TokenBlockUnits>;

struct EncodingArguments {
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

struct InterpolatedRows : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(kLowRes) * kImageSize;
};

struct FirstPlanes : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(4) * kGrid1 * kGrid1;
};

struct SecondRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kGrid2) * kGrid2 * 16 + 1024;
};

struct ThirdRows : schedule::Tensor<_Float16> {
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

struct DepthwiseWeights : schedule::Tensor<Vector<_Float16>> {
    static constexpr size_t kCount = static_cast<size_t>(kDepthwiseKernel * kDepthwiseKernel) * 4;
};

struct DepthwiseParameters : schedule::Tensor<Vector<float>> {
    static constexpr size_t kCount = static_cast<size_t>(3) * kHidden / 32;
};

struct PrepareSecondWeights {
    static runtime::Status run(const Encoding<Writes<SecondWeights>> & a) {
        const float * src = a.encoder.part<float>(encoder_part::kDownsampler2);
        Vector<_Float16> * dst = vector::vectors(a.write<SecondWeights>());
        for (int i = 0; i < (16 * 4 * 9) / 64; i++) {
            dst[i] = to_float16(vector::load(src + 64 * i), vector::load(src + 64 * i + 32));
        }
        return {};
    }
};

struct PrepareThirdWeights {
    static runtime::Status run(const Encoding<Writes<ThirdWeights>> & a) {
        pack_third_weights(a.encoder.part<float>(encoder_part::kDownsampler3), a.write<ThirdWeights>());
        return {};
    }
};

using RowInterpolationUses = Encoding<Reads<LowResLogits>, Writes<InterpolatedRows>>;

struct RowInterpolation {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const RowInterpolationUses & a, schedule::Unit unit) {
        const int y = unit.index;
        const float * in = a.read<LowResLogits>() + static_cast<size_t>(y) * kLowRes;
        const Vector<float> * src = vector::vectors(in);
        Vector<float> * dst = vector::vectors(a.write<InterpolatedRows>() + static_cast<size_t>(y) * kImageSize);
        Vector<float> prev = Vector<float>::splat(in[0]);
        const Vector<float> last = Vector<float>::splat(in[kLowRes - 1]);
        for (int v = 0; v < kLowRes / 32; v++) {
            const Vector<float> x0 = src[v];
            const Vector<float> next = v + 1 < kLowRes / 32 ? src[v + 1] : last;
            const Vector<float> x1 = slide_down(next, x0, 4);
            Vector<float> q[4];
            vector::interleave_four(x0 * 0.875f + x1 * 0.125f, x0 * 0.625f + x1 * 0.375f, x0 * 0.375f + x1 * 0.625f,
                                    x0 * 0.125f + x1 * 0.875f, q);
            for (int k = 0; k < 4; k++) {
                dst[4 * v + k] = slide_up(q[k], prev, 8);
                prev = q[k];
            }
        }
    }
};

using RowInterpolationSchedule =
    schedule::WorkerPipeline<RowInterpolationUses, RowInterpolation, schedule::FixedUnits<kLowRes>>;

struct FirstMaskStaging : schedule::Staging<Vector<_Float16>, 104> {};

using FirstMaskStridedUses = Encoding<Reads<InterpolatedRows>, Writes<FirstPlanes>>;

struct FirstMaskStrided {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kStripRows = 8;

    static void run(const FirstMaskStridedUses & a, schedule::Unit unit, schedule::Local<FirstMaskStaging> staging) {
        const int strip = unit.index / (kGrid1 / 64);
        const int col_group = unit.index % (kGrid1 / 64);
        const int y0 = strip * kStripRows;
        const int x0 = col_group * 64;
        const float * interp = a.read<InterpolatedRows>();
        const float * weights = a.encoder.part<float>(encoder_part::kDownsampler1);
        const float * norm = a.encoder.part<float>(encoder_part::kDownsampler1Norm);
        const float * biases = weights + 4 * 9;
        _Float16 * first_planes = a.write<FirstPlanes>();

        Vector<_Float16> * mask_rows = staging.data;
        alignas(128) float lv_buf[32] = {};
        float left_vals[2 * kStripRows + 1];
        const Vector<_Float16> zero16 = Vector<_Float16>::zero();

        for (int r = 0; r < 2 * kStripRows + 1; r++) {
            const int row = 2 * y0 - 1 + r;
            if (row < 0 || row >= kImageSize) {
                mask_rows[2 * r] = zero16;
                mask_rows[2 * r + 1] = zero16;
                continue;
            }
            const scalar::BilinearTap tap = scalar::bilinear_tap(row, kLowRes, kImageSize);
            const float * r0 = interp + static_cast<size_t>(tap.i0) * kImageSize + 2 * x0;
            const float * r1 = interp + static_cast<size_t>(tap.i1) * kImageSize + 2 * x0;
            const Vector<float> l0 = Vector<float>::splat(tap.l0);
            const Vector<float> l1 = Vector<float>::splat(tap.l1);
            Vector<float> v[4] = {l0 * vector::load(r0) + l1 * vector::load(r1),
                                  l0 * vector::load(r0 + 32) + l1 * vector::load(r1 + 32),
                                  l0 * vector::load(r0 + 64) + l1 * vector::load(r1 + 64),
                                  l0 * vector::load(r0 + 96) + l1 * vector::load(r1 + 96)};
            fast_sigmoid_mask_batch<4>(v);
            mask_rows[2 * r] = to_float16(v[0], v[1]);
            mask_rows[2 * r + 1] = to_float16(v[2], v[3]);
            if (col_group > 0) {
                lv_buf[r] = vector::extract_lane(l0 * vector::load(r0 - 32) + l1 * vector::load(r1 - 32), 31);
            }
        }
        if (col_group > 0) {
            Vector<float> lv_vec[1] = {vector::load(lv_buf)};
            fast_sigmoid_mask_batch<1>(lv_vec);
            vector::store(lv_buf, lv_vec[0]);
            for (int r = 0; r < 2 * kStripRows + 1; r++) {
                const int row = 2 * y0 - 1 + r;
                left_vals[r] = (row < 0 || row >= kImageSize) ? 0.0f : lv_buf[r];
            }
        } else {
            for (int r = 0; r < 2 * kStripRows + 1; r++) left_vals[r] = 0.0f;
        }

        for (int dy = 0; dy < kStripRows; dy++) {
            Vector<float> sums0[4];
            Vector<float> sums1[4];
#pragma clang loop unroll(full)
            for (int o = 0; o < 4; o++) {
                const Vector<float> b = Vector<float>::splat(biases[o]);
                sums0[o] = b;
                sums1[o] = b;
            }
            for (int ky = 0; ky < 3; ky++) {
                const int r = 2 * dy + ky;
                const VectorPair<float> p0 = to_float32_deinterleaved(mask_rows[2 * r]);
                const Vector<float> center0 = p0.low();
                const Vector<float> right0 = p0.high();
                const Vector<float> left0 = slide_up(right0, Vector<float>::splat(left_vals[r]), 4);

                const VectorPair<float> p1 = to_float32_deinterleaved(mask_rows[2 * r + 1]);
                const Vector<float> center1 = p1.low();
                const Vector<float> right1 = p1.high();
                const Vector<float> left1 = slide_up(right1, right0, 4);

#pragma clang loop unroll(full)
                for (int o = 0; o < 4; o++) {
                    const float * wo = weights + (static_cast<size_t>(o) * 3 + ky) * 3;
                    sums0[o] = sums0[o] + left0 * wo[0] + center0 * wo[1] + right0 * wo[2];
                    sums1[o] = sums1[o] + left1 * wo[0] + center1 * wo[1] + right1 * wo[2];
                }
            }
            tile::layer_norm_lanes(sums0, norm, norm + 4, kNorm2dEpsilon);
            tile::layer_norm_lanes(sums1, norm, norm + 4, kNorm2dEpsilon);
            vector::gelu_erf_batch<4>(sums0);
            vector::gelu_erf_batch<4>(sums1);
#pragma clang loop unroll(full)
            for (int o = 0; o < 4; o++) {
                vector::store(first_planes + (static_cast<size_t>(o) * kGrid1 + y0 + dy) * kGrid1 + x0,
                              to_float16(sums0[o], sums1[o]));
            }
        }
    }
};

using FirstMaskStridedSchedule =
    schedule::WorkerPipeline<FirstMaskStridedUses, FirstMaskStrided,
                             schedule::FixedUnits<(kGrid1 / FirstMaskStrided::kStripRows) * (kGrid1 / 64)>>;

struct SecondStaging : schedule::Staging<Vector<float>, 48> {};

[[gnu::noinline]] void second_strided_conv(const _Float16 * input, const _Float16 * weights16, const float * biases,
                                           int y, int group, Vector<float> * out_staging) {
    const HVX_Vector zero_v = Q6_V_vzero();
    for (int pass = 0; pass < 4; pass++) {
        HVX_Vector sum_lo[4];
        HVX_Vector sum_hi[4];
#pragma clang loop unroll(full)
        for (int o = 0; o < 4; o++) {
            const HVX_Vector b = Q6_Vqf32_vadd_VsfVsf(Vector<float>::splat(biases[4 * pass + o]).bits, zero_v);
            sum_lo[o] = b;
            sum_hi[o] = b;
        }
        for (int c = 0; c < 4; c++) {
            for (int ky = 0; ky < 3; ky++) {
                const int row = 2 * y + ky - 1;
                if (row < 0 || row >= kGrid1) continue;
                const _Float16 * in = input + (static_cast<size_t>(c) * kGrid1 + row) * kGrid1 + 128 * group;
                const VectorPair<_Float16> pairs = deinterleave(vector::load(in + 64), vector::load(in));
                const HVX_Vector center = pairs.low().bits;
                const HVX_Vector right = pairs.high().bits;
                const Vector<_Float16> prev = group > 0 ? vector::load(in - 64) : Vector<_Float16>::zero();
                const HVX_Vector left = slide_up(pairs.high(), prev, 2).bits;
                const _Float16 * w = weights16 + (static_cast<size_t>(c) * 3 + ky) * 3;
#pragma clang loop unroll(full)
                for (int o = 0; o < 4; o++) {
                    const _Float16 * wo = w + static_cast<size_t>(4 * pass + o) * 4 * 9;
                    const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(left, Vector<_Float16>::splat(wo[0]).bits);
                    sum_lo[o] = Q6_Vqf32_vadd_Vqf32Vqf32(sum_lo[o], Q6_V_lo_W(p0));
                    sum_hi[o] = Q6_Vqf32_vadd_Vqf32Vqf32(sum_hi[o], Q6_V_hi_W(p0));
                    const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(center, Vector<_Float16>::splat(wo[1]).bits);
                    sum_lo[o] = Q6_Vqf32_vadd_Vqf32Vqf32(sum_lo[o], Q6_V_lo_W(p1));
                    sum_hi[o] = Q6_Vqf32_vadd_Vqf32Vqf32(sum_hi[o], Q6_V_hi_W(p1));
                    const HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(right, Vector<_Float16>::splat(wo[2]).bits);
                    sum_lo[o] = Q6_Vqf32_vadd_Vqf32Vqf32(sum_lo[o], Q6_V_lo_W(p2));
                    sum_hi[o] = Q6_Vqf32_vadd_Vqf32Vqf32(sum_hi[o], Q6_V_hi_W(p2));
                }
            }
        }
#pragma clang loop unroll(full)
        for (int o = 0; o < 4; o++) {
            out_staging[4 * pass + o] = Vector<float>{Q6_Vsf_equals_Vqf32(sum_lo[o])};
            out_staging[16 + 4 * pass + o] = Vector<float>{Q6_Vsf_equals_Vqf32(sum_hi[o])};
        }
    }
}

[[gnu::noinline]] void second_strided_finish(Vector<float> * staging, const float * norm, _Float16 * dst_row) {
    for (int half = 0; half < 2; half++) {
        Vector<float> * ch = staging + 16 * half;
        Vector<float> mean = ch[0];
        for (int o = 1; o < 16; o++) mean = mean + ch[o];
        mean = mean * (1.0f / 16.0f);
        Vector<float> variance = Vector<float>::zero();
        for (int o = 0; o < 16; o++) {
            const Vector<float> d = ch[o] - mean;
            ch[o] = d;
            variance = variance + d * d;
        }
        const Vector<float> inverse =
            vector::precise_reciprocal_square_root(variance * (1.0f / 16.0f) + Vector<float>::splat(kNorm2dEpsilon));
        Vector<uint32_t> w[8];
#pragma clang loop unroll(full)
        for (int k = 0; k < 8; k++) {
            const Vector<float> c0 = vector::gelu_erf(ch[2 * k] * inverse * norm[2 * k] + norm[16 + 2 * k]);
            const Vector<float> c1 = vector::gelu_erf(ch[2 * k + 1] * inverse * norm[2 * k + 1] + norm[16 + 2 * k + 1]);
            w[k] = vector::reinterpret<uint32_t>(to_float16_interleaved(c0, c1));
        }
#pragma clang loop unroll(full)
        for (int stage = 0; stage < 3; stage++) {
            Vector<uint32_t> shuffled[8];
#pragma clang loop unroll(full)
            for (int v = 0; v < 4; v++) {
                const VectorPair<uint32_t> pair = interleave(w[v + 4], w[v]);
                shuffled[2 * v] = pair.low();
                shuffled[2 * v + 1] = pair.high();
            }
#pragma clang loop unroll(full)
            for (int v = 0; v < 8; v++) w[v] = shuffled[v];
        }
        if (half == 0) {
            auto * even_out = reinterpret_cast<Vector<uint32_t> *>(staging);
#pragma clang loop unroll(full)
            for (int v = 0; v < 8; v++) even_out[v] = w[v];
        } else {
            const auto * even_in = reinterpret_cast<const Vector<_Float16> *>(staging);
            Vector<_Float16> * dst = vector::vectors(dst_row);
#pragma clang loop unroll(full)
            for (int v = 0; v < 8; v++) {
                const VectorPair<_Float16> pair =
                    vector::interleave_chunks<32>(vector::reinterpret<_Float16>(w[v]), even_in[v]);
                dst[2 * v] = pair.low();
                dst[2 * v + 1] = pair.high();
            }
        }
    }
}

using SecondStridedUses = Encoding<Reads<FirstPlanes>, Reads<SecondWeights>, Writes<SecondRows>>;

struct SecondStrided {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const SecondStridedUses & a, schedule::Unit unit, schedule::Local<SecondStaging> staging) {
        const int groups = kGrid2 / 64;
        const int y = unit.index / groups;
        const int group = unit.index % groups;
        const float * biases = a.encoder.part<float>(encoder_part::kDownsampler2) + 16 * 4 * 9;
        const float * norm = a.encoder.part<float>(encoder_part::kDownsampler2Norm);
        second_strided_conv(a.read<FirstPlanes>(), a.read<SecondWeights>(), biases, y, group, staging.data);
        second_strided_finish(staging.data, norm,
                              a.write<SecondRows>() + (static_cast<size_t>(y) * kGrid2 + 64 * group) * 16);
    }
};

using SecondStridedSchedule =
    schedule::WorkerPipeline<SecondStridedUses, SecondStrided, schedule::FixedUnits<kGrid2 * (kGrid2 / 64)>>;

struct ThirdStridedOf {
    static ThirdArguments of(const Encoding<Reads<SecondRows>, Writes<ThirdRows>> & a) {
        return {a.read<SecondRows>(), a.encoder.part<float>(encoder_part::kDownsampler3Norm), a.write<ThirdRows>()};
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
    static EncoderArguments of(const Encoding<Reads<EmbeddingHalves>, Reads<DownsampledRows>, Writes<PixelRows>> & a) {
        EncoderArguments e{};
        e.input = a.read<EmbeddingHalves>();
        e.residual = a.read<DownsampledRows>();
        e.weights = a.encoder.part<uint8_t>(encoder_part::kPixelProjection);
        e.output = a.write<PixelRows>();
        return e;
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
                       Writes<FusedRows<kBlock>>> & a) {
        EncoderArguments e{};
        e.input = a.template read<FuserInput<kBlock>>();
        e.residual = e.input;
        e.output = a.template write<FusedRows<kBlock>>();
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
        schedule::Serial<activations::FillGeluTable<EncodingArguments>>, RowInterpolationSchedule,
        FirstMaskStridedSchedule, schedule::Serial<PrepareSecondWeights>, SecondStridedSchedule,
        schedule::Serial<PrepareThirdWeights>, schedule::Bound<ThirdStridedSchedule, ThirdStridedOf>,
        schedule::Bound<DownsamplerSchedule, DownsamplerOf>, schedule::Bound<ProjectionSchedule, ProjectionOf>,
        schedule::Serial<DepthwisePreparation<0>>, schedule::Bound<FuserSchedule, FuserOf<0>>,
        schedule::Serial<DepthwisePreparation<1>>, schedule::Bound<FuserSchedule, FuserOf<1>>,
        schedule::Bound<OutputSchedule, OutputOf>, schedule::Serial<HostCopy>>>;

}

runtime::Status run_memory_encoder(runtime::Session & session, const MemoryEncoderArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    FrameFeatures * features = &state->features;
    Decoded * decoded = &state->decoded;
    MemoryBank * bank = &state->memory;
    if (!features->valid || !decoded->valid || a.slot < 0 || a.slot >= bank->slots) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> encoder = layer_in_model(session, a.references);
    if (!encoder) return std::unexpected(encoder.error());

    return EncodingGraph::run(use, {*encoder, features, decoded, bank, a.slot, a.features});
}

}
