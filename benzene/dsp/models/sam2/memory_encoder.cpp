#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/depthwise_fp16/depthwise_fp16.h"
#include "dsp/kernels/gemm_fp16/gemm_fp16.h"
#include "dsp/kernels/layer_norm/layer_norm.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace depthwise_fp16 = kernels::depthwise_fp16;
namespace encoder_part = protocol::sam2::memory_encoder_part;
namespace gemm_fp16 = kernels::gemm_fp16;
namespace layer_norm = kernels::layer_norm;
namespace stat = protocol::sam2::memory_encoder_stat;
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
constexpr int kRowsPerItem = 16;
// The downsampler's grids: 1024 -> 512 -> 256 -> 128 -> 64.
constexpr int kGrid1 = kImageSize / 2;
constexpr int kGrid2 = kImageSize / 4;
constexpr int kGrid3 = kImageSize / 8;

struct Workspace {
    runtime::HeapArray<float> rows;       // the upsampling's horizontal pass [256][1024]
    runtime::HeapArray<float> mask;       // the mask for the memory [1024][1024]
    runtime::HeapArray<float> planes1;    // [4][512][512]
    runtime::HeapArray<float> planes2;    // [16][256][256]
    runtime::HeapArray<_Float16> rows3;   // [128 * 128][64]
    runtime::HeapArray<int> taps4;        // the 3x3 stride-2 taps of the 64 x 64 outputs on the 128 grid
    runtime::HeapArray<_Float16> a;       // [kTokens][256]
    runtime::HeapArray<_Float16> b;       // [kTokens][256]
    runtime::HeapArray<_Float16> hidden;  // [kTokens][1024]
    runtime::HeapArray<float> x;          // the fuser's residual stream [kTokens][256]
    runtime::HeapArray<_Float16> output;  // [kTokens][64]
};

runtime::Status allocate_workspace(Workspace * w) {
    if (w->rows) return {};
    bool allocated = runtime::allocate(w->rows, static_cast<size_t>(kLowRes) * kImageSize);
    allocated &= runtime::allocate(w->mask, static_cast<size_t>(kImageSize) * kImageSize);
    allocated &= runtime::allocate(w->planes1, static_cast<size_t>(4) * kGrid1 * kGrid1);
    allocated &= runtime::allocate(w->planes2, static_cast<size_t>(16) * kGrid2 * kGrid2);
    allocated &= runtime::allocate(w->rows3, static_cast<size_t>(kGrid3) * kGrid3 * 64);
    allocated &= runtime::allocate(w->taps4, static_cast<size_t>(kTokens) * 9);
    allocated &= runtime::allocate(w->a, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->b, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->hidden, static_cast<size_t>(kTokens) * kFuserHidden);
    allocated &= runtime::allocate(w->x, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->output, static_cast<size_t>(kTokens) * kMemoryDimensions);
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    for (int y = 0; y < kGrid; y++) {
        for (int x = 0; x < kGrid; x++) {
            for (int t = 0; t < 9; t++) {
                const int row = 2 * y + t / 3 - 1;
                const int column = 2 * x + t % 3 - 1;
                w->taps4[(y * kGrid + x) * 9 + t] =
                    row >= 0 && row < kGrid3 && column >= 0 && column < kGrid3 ? row * kGrid3 + column : -1;
            }
        }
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

// ---- the fuser's residual stream

struct ConvertJob {
    const _Float16 * f16;
    float * f32;
    bool to_f16;  // f32 -> f16 (else f16 -> f32)
    int values;
};

void convert_rows(void * context, int item, int) {
    const auto * job = static_cast<const ConvertJob *>(context);
    constexpr int kVectorsPerItem = 64;
    for (int v = item * kVectorsPerItem; v < (item + 1) * kVectorsPerItem && 64 * v < job->values; v++) {
        Vector<_Float16> * f16 = hvx::vectors(const_cast<_Float16 *>(job->f16)) + v;
        Vector<float> * f32 = hvx::vectors(job->f32) + 2 * v;
        if (job->to_f16) {
            *f16 = to_float16(f32[0], f32[1]);
        } else {
            const VectorPair<float> values = to_float32(*f16);
            f32[0] = values.low();
            f32[1] = values.high();
        }
    }
}

runtime::Status convert(runtime::Session & session, const _Float16 * f16, float * f32, bool to_f16, int values) {
    ConvertJob job{f16, f32, to_f16, values};
    return runtime::parallel_for(session, runtime::kHvxThreads, (values / 64 + 63) / 64, convert_rows, &job);
}

// The memory features into the slot: + no_obj_embed_spatial without the object, rounded to bf16 (to nearest even),
// held in fp16 (explicit conversions: see to_f16_rows in mask_decoder.cpp).
struct OutputJob {
    const _Float16 * output;  // [kTokens][64]
    const float * no_object;  // [64], or nullptr
    _Float16 * slot;
};

Vector<float> round_to_bfloat16(Vector<float> x) {
    const Vector<uint32_t> bits = reinterpret<uint32_t>(x);
    const Vector<uint32_t> odd = (bits >> 16) & Vector<uint32_t>::splat(1u);
    return reinterpret<float>((bits + Vector<uint32_t>::splat(0x7FFFu) + odd) & Vector<uint32_t>::splat(0xFFFF0000u));
}

void store_memory(void * context, int item, int) {
    const auto * job = static_cast<const OutputJob *>(context);
    const Vector<float> * no_object = job->no_object != nullptr ? hvx::vectors(job->no_object) : nullptr;
    for (int row = item * kRowsPerItem; row < (item + 1) * kRowsPerItem; row++) {
        VectorPair<float> values = to_float32(hvx::vectors(job->output + row * kMemoryDimensions)[0]);
        Vector<float> low = values.low();
        Vector<float> high = values.high();
        if (no_object != nullptr) {
            low = low + no_object[0];
            high = high + no_object[1];
        }
        hvx::vectors(job->slot + row * kMemoryDimensions)[0] =
            to_float16(round_to_bfloat16(low), round_to_bfloat16(high));
    }
}

gemm_fp16::Arguments f16_gemm(const uint8_t * weights, const _Float16 * input, int K, int N, _Float16 * output) {
    gemm_fp16::Arguments call;
    call.input_rows = input;
    call.row_stride = K;
    call.weights = weights;
    call.M = kTokens;
    call.K = K;
    call.N = N;
    call.f16_groups[0] = output;
    call.f16_group_width = N;
    call.f16_row_stride = N;
    call.skip_cache_flush = true;  // the DMA reads only the model file's streams
    return call;
}

runtime::Status run_fuser_block(runtime::Session & session, const LayerWeights & encoder, Workspace & w,
                                int first_part) {
    // dwconv, LayerNorm2d, pwconv1 (GELU), pwconv2 (gamma in its weights) into the fp32 residual
    const float * depthwise = encoder.part<float>(first_part);
    runtime::Status status =
        depthwise_fp16::run(session, {.input = w.a.get(),
                                      .height = kGrid,
                                      .width = kGrid,
                                      .channels = kHidden,
                                      .kernel = kDepthwiseKernel,
                                      .weights = depthwise,
                                      .biases = depthwise + kDepthwiseKernel * kDepthwiseKernel * kHidden,
                                      .output = w.b.get()});
    if (!status) return status;
    layer_norm::Arguments norm{.rows = kTokens, .channels = kHidden};
    norm.input = {.f16 = w.b.get(), .stride = kHidden};
    norm.gamma = encoder.part<float>(first_part + 1);
    norm.beta = encoder.part<float>(first_part + 2);
    norm.epsilon = kNorm2dEpsilon;
    norm.f16 = w.b.get();
    norm.f16_stride = kHidden;
    status = layer_norm::run(session, norm);
    if (!status) return status;
    gemm_fp16::Arguments pointwise1 =
        f16_gemm(encoder.part<uint8_t>(first_part + 3), w.b.get(), kHidden, kFuserHidden, w.hidden.get());
    pointwise1.activation = gemm_fp16::Activation::kGeluErf;
    status = gemm_fp16::run(session, pointwise1);
    if (!status) return status;
    gemm_fp16::Arguments pointwise2;
    pointwise2.input_rows = w.hidden.get();
    pointwise2.row_stride = kFuserHidden;
    pointwise2.weights = encoder.part<uint8_t>(first_part + 4);
    pointwise2.M = kTokens;
    pointwise2.K = kFuserHidden;
    pointwise2.N = kHidden;
    pointwise2.output_form = gemm_fp16::OutputForm::kRowsF32Accumulate;
    pointwise2.rows_f32 = w.x.get();
    pointwise2.skip_cache_flush = true;
    return gemm_fp16::run(session, pointwise2);
}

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
    gemm_fp16::Arguments downsampler4 =
        f16_gemm(encoder->part<uint8_t>(encoder_part::kDownsampler4), w->rows3.get(), 9 * 64, kHidden, w->a.get());
    downsampler4.row_stride = 64;
    downsampler4.taps = 9;
    downsampler4.input_map = w->taps4.get();
    status = gemm_fp16::run(session, downsampler4);
    if (!status) return status;
    layer_norm::Arguments norm{.rows = kTokens, .channels = kHidden};
    norm.input = {.f16 = w->a.get(), .stride = kHidden};
    norm.gamma = part(encoder_part::kDownsampler4NormGamma);
    norm.beta = part(encoder_part::kDownsampler4NormBeta);
    norm.epsilon = kNorm2dEpsilon;
    norm.gelu = true;
    norm.f16 = w->a.get();
    norm.f16_stride = kHidden;
    status = layer_norm::run(session, norm);
    if (status) {
        status = gemm_fp16::run(session, f16_gemm(encoder->part<uint8_t>(encoder_part::kDownsamplerOutput), w->a.get(),
                                                  kHidden, kHidden, w->b.get()));
    }
    if (!status) return status;
    timer.lap(stat::kDownsamplerMicroseconds);

    // x = pix_feat_proj(pix_feat) + the mask features (fp16), then the fuser's blocks on the fp32 residual
    gemm_fp16::Arguments projection = f16_gemm(encoder->part<uint8_t>(encoder_part::kPixelProjection),
                                               features->embedding_f16.get(), kHidden, kHidden, w->a.get());
    projection.residual = w->b.get();
    status = gemm_fp16::run(session, projection);
    if (status) status = convert(session, w->a.get(), w->x.get(), false, kTokens * kHidden);
    if (status) status = run_fuser_block(session, *encoder, *w, encoder_part::kFuser1Depthwise);
    if (status) status = convert(session, w->a.get(), w->x.get(), true, kTokens * kHidden);
    if (status) status = run_fuser_block(session, *encoder, *w, encoder_part::kFuser2Depthwise);
    if (status) status = convert(session, w->a.get(), w->x.get(), true, kTokens * kHidden);
    if (!status) return status;
    timer.lap(stat::kFuserMicroseconds);

    status = gemm_fp16::run(session, f16_gemm(encoder->part<uint8_t>(encoder_part::kOutputProjection), w->a.get(),
                                              kHidden, kMemoryDimensions, w->output.get()));
    if (!status) return status;
    _Float16 * slot = bank->features.get() + static_cast<size_t>(a.slot) * kTokens * kMemoryDimensions;
    OutputJob output{w->output.get(), decoded->object_score > 0.0f ? nullptr : part(encoder_part::kNoObjectSpatial),
                     slot};
    status = runtime::parallel_for(session, runtime::kHvxThreads, kTokens / kRowsPerItem, store_memory, &output);
    if (!status) return status;
    if (a.features != nullptr) memcpy(a.features, slot, sizeof(_Float16) * kTokens * kMemoryDimensions);
    timer.lap(stat::kOutputMicroseconds);
    call_timer.lap(stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::sam2
