#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/reductions.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/flash_attention/flash_attention.h"
#include "dsp/kernels/gemm_fp16/gemm_fp16.h"
#include "dsp/kernels/layer_norm/layer_norm.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace attention = kernels::flash_attention;
namespace decoder_part = protocol::sam2::mask_decoder_part;
namespace gemm_fp16 = kernels::gemm_fp16;
namespace head_part = protocol::sam2::mask_head_part;
namespace layer_norm = kernels::layer_norm;
namespace layer_part = protocol::sam2::decoder_layer_part;
namespace stat = protocol::sam2::mask_decoder_stat;
using hvx::Mask;
using hvx::Vector;
using hvx::VectorPair;
using protocol::sam2::DecoderPrompt;
using protocol::sam2::kDecoderLayers;
using protocol::sam2::kFeatS0Channels;
using protocol::sam2::kFeatS1Channels;
using protocol::sam2::kGrid;
using protocol::sam2::kHidden;
using protocol::sam2::kImageSize;
using protocol::sam2::kLowRes;
using protocol::sam2::kMaskTokens;
using protocol::sam2::kMaximumPoints;
using protocol::sam2::kNoObjectScore;
using protocol::sam2::kTokens;

constexpr int kHeads = 8;
constexpr int kInternal = 128;  // the cross-attentions' width (downsample rate 2)
constexpr int kMlpHidden = 2048;
constexpr int kOutputTokens = 2 + kMaskTokens;  // obj_score_token, iou_token, the mask tokens
constexpr int kMaximumTokens = kOutputTokens + kMaximumPoints + 1;
constexpr int kUpscaledGrid = 2 * kGrid;  // 128: output_upscaling.0
constexpr int kLowResPixels = kLowRes * kLowRes;
constexpr float kNormEpsilon = 1e-5f;    // nn.LayerNorm
constexpr float kNorm2dEpsilon = 1e-6f;  // LayerNorm2d
constexpr int kRowsPerItem = 16;
constexpr int kLayerReferences = protocol::blob_references(layer_part::kCount);
constexpr int kDecoderReferences = protocol::blob_references(decoder_part::kCount);

// F.interpolate(mask * 20 - 10, 256 x 256, bilinear, antialias) of the 0 / 1 mask: per axis 1024 -> 256 with the
// antialiasing triangle of support 4 (PyTorch's _compute_weights_aa), rows first.
struct AntialiasWeights {
    bool ready;
    int first[kLowRes];
    int taps[kLowRes];
    float weights[kLowRes][8];
};

struct Workspace {
    AntialiasWeights antialias;
    runtime::HeapArray<float> keys;              // the image tokens [kTokens][256] fp32
    runtime::HeapArray<_Float16> keys16;         // the same in fp16
    runtime::HeapArray<_Float16> keys_pe16;      // keys + key_pe in fp16
    runtime::HeapArray<_Float16> image_keys;     // token-to-image keys [kTokens][128]
    runtime::HeapArray<_Float16> image_queries;  // image-to-token queries [kTokens][128]
    runtime::HeapArray<_Float16> image_values;   // token-to-image values [kTokens][128]
    runtime::HeapArray<_Float16> image_output;   // image-to-token attention output [kTokens][128]
    runtime::HeapArray<_Float16> upscaled1;      // [128 * 128][64]
    runtime::HeapArray<_Float16> normalized1;    // [128 * 128][64]
    runtime::HeapArray<_Float16> upscaled2;      // [256 * 256][32]
    runtime::HeapArray<_Float16> upscaled;       // [256 * 256][32]: the masks' features
    runtime::HeapArray<int> scatter1;            // ConvTranspose output rows: (2 y, 2 x) of the 128 grid
    runtime::HeapArray<int> scatter2;            // of the 256 grid
    runtime::HeapArray<float> dense;             // the dense prompt embedding [kTokens][256] (a mask prompt's)
    runtime::HeapArray<float> mask_scratch;      // the mask prompt's convolutions
};

runtime::Status allocate_workspace(Workspace * w) {
    if (w->keys) return {};
    const size_t tokens = kTokens;
    bool allocated = runtime::allocate(w->keys, tokens * kHidden);
    allocated &= runtime::allocate(w->keys16, tokens * kHidden);
    allocated &= runtime::allocate(w->keys_pe16, tokens * kHidden);
    allocated &= runtime::allocate(w->image_keys, tokens * kInternal);
    allocated &= runtime::allocate(w->image_queries, tokens * kInternal);
    allocated &= runtime::allocate(w->image_values, tokens * kInternal);
    allocated &= runtime::allocate(w->image_output, tokens * kInternal);
    allocated &= runtime::allocate(w->upscaled1, static_cast<size_t>(kUpscaledGrid) * kUpscaledGrid * 64);
    allocated &= runtime::allocate(w->normalized1, static_cast<size_t>(kUpscaledGrid) * kUpscaledGrid * 64);
    allocated &= runtime::allocate(w->upscaled2, static_cast<size_t>(kLowResPixels) * kFeatS0Channels);
    allocated &= runtime::allocate(w->upscaled, static_cast<size_t>(kLowResPixels) * kFeatS0Channels);
    allocated &= runtime::allocate(w->scatter1, tokens);
    allocated &= runtime::allocate(w->scatter2, static_cast<size_t>(kUpscaledGrid) * kUpscaledGrid);
    allocated &= runtime::allocate(w->dense, tokens * kHidden);
    allocated &= runtime::allocate(w->mask_scratch, static_cast<size_t>(kLowResPixels) * 2);
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    for (int y = 0; y < kGrid; y++) {
        for (int x = 0; x < kGrid; x++) w->scatter1[y * kGrid + x] = 2 * y * kUpscaledGrid + 2 * x;
    }
    for (int y = 0; y < kUpscaledGrid; y++) {
        for (int x = 0; x < kUpscaledGrid; x++) w->scatter2[y * kUpscaledGrid + x] = 2 * y * kLowRes + 2 * x;
    }
    return {};
}

// ---- the output tokens: rows of fp32 values on HVX

// y[r] (+)= x[r] W + b for the rows: W fp32 [in][out] followed by b [out], out a multiple of 32; ReLU optional.
struct MatrixJob {
    const float * x;
    int x_stride;
    const float * matrix;
    int in;
    int out;
    float * y;
    int y_stride;
    bool accumulate;
    bool relu;
};

void multiply_rows(void * context, int item, int) {
    const auto * job = static_cast<const MatrixJob *>(context);
    const int groups = job->out / 32;
    const int row = item / groups;
    const int column = item % groups * 32;
    const float * x = job->x + static_cast<size_t>(row) * job->x_stride;
    const float * weights = job->matrix + column;
    Vector<float> sum = hvx::load(job->matrix + static_cast<size_t>(job->in) * job->out + column);
    for (int i = 0; i < job->in; i++) {
        sum = sum + Vector<float>::splat(x[i]) * hvx::load(weights + static_cast<size_t>(i) * job->out);
    }
    if (job->relu) sum = max(sum, Vector<float>::zero());
    Vector<float> & y = hvx::vector_at<float>(job->y + static_cast<size_t>(row) * job->y_stride + column);
    y = job->accumulate ? y + sum : sum;
}

runtime::Status multiply(runtime::Session & session, MatrixJob job, int rows) {
    return runtime::parallel_for(session, runtime::kHvxThreads, rows * (job.out / 32), multiply_rows, &job);
}

// A Linear on rows of 256 values into rows of `out` values.
MatrixJob linear(const float * x, int in, const float * matrix, int out, float * y, bool accumulate = false,
                 bool relu = false) {
    return {x, in, matrix, in, out, y, out, accumulate, relu};
}

void add_rows(const float * a, const float * b, float * out, int rows) {
    for (int i = 0; i < rows * kHidden; i++) out[i] = a[i] + b[i];
}

// fp32 -> fp16 (values a multiple of 64, 128-byte aligned rows). Written with explicit conversions: the toolchain's
// auto-vectorizer (Hexagon Tools 21.0.04, -mhvx-ieee-fp) lowers float -> _Float16 loops with vcvt's operands reversed,
// which swaps the 32-lane halves of every output vector.
void to_f16_rows(const float * x, _Float16 * out, int values) {
    const Vector<float> * in = hvx::vectors(x);
    Vector<_Float16> * rows = hvx::vectors(out);
    for (int v = 0; v < values / 64; v++) rows[v] = to_float16(in[2 * v], in[2 * v + 1]);
}

void to_f32_rows(const _Float16 * x, float * out, int values) {
    for (int i = 0; i < values; i++) out[i] = static_cast<float>(x[i]);
}

// The point's random-Fourier position encoding (PositionEmbeddingRandom.forward_with_coords): (x, y) + 0.5 over the
// image size, 2 c - 1, times the gaussian matrix [2][128], 2 pi, then sin | cos.
void point_encoding(float x, float y, const float * gaussian, float * out) {
    const float cx = 2.0f * ((x + 0.5f) / static_cast<float>(kImageSize)) - 1.0f;
    const float cy = 2.0f * ((y + 0.5f) / static_cast<float>(kImageSize)) - 1.0f;
    constexpr float kTwoPi = 6.283185307179586f;
    for (int j = 0; j < kHidden / 2; j++) {
        const float v = kTwoPi * (cx * gaussian[j] + cy * gaussian[kHidden / 2 + j]);
        out[j] = sinf(v);
        out[kHidden / 2 + j] = cosf(v);
    }
}

// The decoder's tokens: the output tokens, the sparse prompt (each point's encoding + its label's embedding; label -1
// the not-a-point embedding), with no point a padding point, then the prompt encoder's padding point. Returns the
// token count.
int make_tokens(const LayerWeights & decoder, const float * points, const int32_t * labels, int count, float * tokens) {
    memcpy(tokens, decoder.part<float>(decoder_part::kTokens), sizeof(float) * kOutputTokens * kHidden);
    const float * not_a_point = decoder.part<float>(decoder_part::kNotAPoint);
    const float * embeddings = decoder.part<float>(decoder_part::kPointEmbeddings);
    int token = kOutputTokens;
    for (int p = 0; p < count; p++, token++) {
        float * out = tokens + token * kHidden;
        if (labels[p] < 0) {
            memcpy(out, not_a_point, sizeof(float) * kHidden);
            continue;
        }
        point_encoding(points[2 * p], points[2 * p + 1], decoder.part<float>(decoder_part::kPositionGaussian), out);
        for (int i = 0; i < kHidden; i++) out[i] += embeddings[labels[p] * kHidden + i];
    }
    const int padding = count == 0 ? 2 : 1;
    for (int p = 0; p < padding; p++, token++) memcpy(tokens + token * kHidden, not_a_point, sizeof(float) * kHidden);
    return token;
}

// ---- the mask prompt (fp32): SAM2Base.mask_downsample and the prompt encoder's mask_downscaling

float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

// LayerNorm2d over `channels` values in place, then GELU.
void normalize_pixel(float * x, int channels, const float * gamma, const float * beta) {
    float mean = 0.0f;
    for (int c = 0; c < channels; c++) mean += x[c];
    mean /= static_cast<float>(channels);
    float variance = 0.0f;
    for (int c = 0; c < channels; c++) variance += (x[c] - mean) * (x[c] - mean);
    variance /= static_cast<float>(channels);
    const float inverse = 1.0f / sqrtf(variance + kNorm2dEpsilon);
    for (int c = 0; c < channels; c++) x[c] = gelu((x[c] - mean) * inverse * gamma[c] + beta[c]);
}

struct MaskPromptJob {
    const uint8_t * mask;  // [1024][1024]
    const LayerWeights * decoder;
    float * downsampled;  // [256 * 256]: mask_downsample
    float * scaled1;      // [128 * 128][4]
    float * scaled2;      // [64 * 64][16]
};

void downsample_mask(void * context, int y, int) {
    const auto * job = static_cast<const MaskPromptJob *>(context);
    const float * w = job->decoder->part<float>(decoder_part::kMaskDownsample);
    for (int x = 0; x < kLowRes; x++) {
        float sum = w[16];
        for (int ky = 0; ky < 4; ky++) {
            const uint8_t * row = job->mask + static_cast<size_t>(4 * y + ky) * kImageSize + 4 * x;
            for (int kx = 0; kx < 4; kx++) sum += w[ky * 4 + kx] * static_cast<float>(row[kx]);
        }
        job->downsampled[y * kLowRes + x] = sum;
    }
}

void scale_mask1(void * context, int y, int) {  // conv 2x2 stride 2, 1 -> 4, LayerNorm2d, GELU
    const auto * job = static_cast<const MaskPromptJob *>(context);
    const float * w = job->decoder->part<float>(decoder_part::kMaskScaling1);
    const float * norm = job->decoder->part<float>(decoder_part::kMaskScaling1Norm);
    for (int x = 0; x < kLowRes / 2; x++) {
        float * out = job->scaled1 + (static_cast<size_t>(y) * (kLowRes / 2) + x) * 4;
        for (int c = 0; c < 4; c++) {
            float sum = w[16 + c];
            for (int k = 0; k < 4; k++) {
                sum += w[c * 4 + k] * job->downsampled[(2 * y + k / 2) * kLowRes + 2 * x + k % 2];
            }
            out[c] = sum;
        }
        normalize_pixel(out, 4, norm, norm + 4);
    }
}

void scale_mask2(void * context, int y, int) {  // conv 2x2 stride 2, 4 -> 16, LayerNorm2d, GELU
    const auto * job = static_cast<const MaskPromptJob *>(context);
    const float * w = job->decoder->part<float>(decoder_part::kMaskScaling2);
    const float * norm = job->decoder->part<float>(decoder_part::kMaskScaling2Norm);
    constexpr int kIn = kLowRes / 2;
    for (int x = 0; x < kGrid; x++) {
        float * out = job->scaled2 + (static_cast<size_t>(y) * kGrid + x) * 16;
        for (int c = 0; c < 16; c++) {
            float sum = w[16 * 16 + c];
            for (int i = 0; i < 4; i++) {
                for (int k = 0; k < 4; k++) {
                    sum += w[(c * 4 + i) * 4 + k] *
                           job->scaled1[((static_cast<size_t>(2 * y + k / 2)) * kIn + 2 * x + k % 2) * 4 + i];
                }
            }
            out[c] = sum;
        }
        normalize_pixel(out, 16, norm, norm + 16);
    }
}

void antialias_weights(AntialiasWeights * a) {
    const float scale = static_cast<float>(kImageSize) / static_cast<float>(kLowRes);
    const float support = scale;  // the bilinear filter's support 1, times the scale
    const float inverse = 1.0f / scale;
    for (int i = 0; i < kLowRes; i++) {
        const float center = scale * (static_cast<float>(i) + 0.5f);
        int first = static_cast<int>(center - support + 0.5f);
        first = first > 0 ? first : 0;
        int end = static_cast<int>(center + support + 0.5f);
        end = end < kImageSize ? end : kImageSize;
        float total = 0.0f;
        for (int j = 0; j < end - first; j++) {
            const float t = (static_cast<float>(j + first) - center + 0.5f) * inverse;
            const float w = t > -1.0f && t < 1.0f ? 1.0f - fabsf(t) : 0.0f;
            a->weights[i][j] = w;
            total += w;
        }
        for (int j = 0; j < end - first; j++) a->weights[i][j] /= total;
        a->first[i] = first;
        a->taps[i] = end - first;
    }
    a->ready = true;
}

struct AntialiasJob {
    const uint8_t * mask;
    const AntialiasWeights * weights;
    float * rows;  // [1024][256]: the horizontal pass
    float * out;   // [256][256]
};

void antialias_rows(void * context, int y, int) {
    const auto * job = static_cast<const AntialiasJob *>(context);
    const uint8_t * row = job->mask + static_cast<size_t>(y) * kImageSize;
    for (int x = 0; x < kLowRes; x++) {
        float sum = 0.0f;
        for (int j = 0; j < job->weights->taps[x]; j++) {
            sum += job->weights->weights[x][j] * (static_cast<float>(row[job->weights->first[x] + j]) * 20.0f - 10.0f);
        }
        job->rows[static_cast<size_t>(y) * kLowRes + x] = sum;
    }
}

void antialias_columns(void * context, int y, int) {
    const auto * job = static_cast<const AntialiasJob *>(context);
    for (int x = 0; x < kLowRes; x++) {
        float sum = 0.0f;
        for (int j = 0; j < job->weights->taps[y]; j++) {
            sum +=
                job->weights->weights[y][j] * job->rows[static_cast<size_t>(job->weights->first[y] + j) * kLowRes + x];
        }
        job->out[y * kLowRes + x] = sum;
    }
}

// ---- the image tokens

// keys = image + dense (dense: a mask prompt's rows, or one vector for every row), and their fp16 copies.
struct SourceJob {
    const float * image;
    const float * dense;
    bool dense_rows;
    const float * positions;
    float * keys;
    _Float16 * keys16;
    _Float16 * keys_pe16;
};

void make_source(void * context, int item, int) {
    const auto * job = static_cast<const SourceJob *>(context);
    for (int row = item * kRowsPerItem; row < (item + 1) * kRowsPerItem; row++) {
        const size_t offset = static_cast<size_t>(row) * kHidden;
        const Vector<float> * image = hvx::vectors(job->image + offset);
        const Vector<float> * dense = hvx::vectors(job->dense + (job->dense_rows ? offset : 0));
        const Vector<float> * positions = hvx::vectors(job->positions + offset);
        Vector<float> * keys = hvx::vectors(job->keys + offset);
        Vector<_Float16> * keys16 = hvx::vectors(job->keys16 + offset);
        Vector<_Float16> * keys_pe16 = hvx::vectors(job->keys_pe16 + offset);
        for (int i = 0; i < kHidden / 64; i++) {
            const Vector<float> low = image[2 * i] + dense[2 * i];
            const Vector<float> high = image[2 * i + 1] + dense[2 * i + 1];
            keys[2 * i] = low;
            keys[2 * i + 1] = high;
            keys16[i] = to_float16(low, high);
            keys_pe16[i] = to_float16(low + positions[2 * i], high + positions[2 * i + 1]);
        }
    }
}

// The upscaled features: GELU(upscaled2 + feat_s0) (fp32 arithmetic), two pixels per vector.
struct AddGeluJob {
    const _Float16 * a;
    const _Float16 * b;
    _Float16 * out;
};

void add_gelu(void * context, int item, int) {
    const auto * job = static_cast<const AddGeluJob *>(context);
    constexpr int kVectorsPerItem = 64;
    for (int v = item * kVectorsPerItem; v < (item + 1) * kVectorsPerItem; v++) {
        const VectorPair<float> a = to_float32(hvx::vectors(job->a)[v]);
        const VectorPair<float> b = to_float32(hvx::vectors(job->b)[v]);
        hvx::vectors(job->out)[v] =
            to_float16(vector_math::gelu_erf(a.low() + b.low()), vector_math::gelu_erf(a.high() + b.high()));
    }
}

// mask[p] = upscaled[p] . hyper (32 values; fp32 accumulation), then kNoObjectScore without an object.
struct MaskJob {
    const _Float16 * upscaled;
    const float * hyper;  // [32]
    bool absent;
    float * out;
};

void make_mask(void * context, int item, int) {
    const auto * job = static_cast<const MaskJob *>(context);
    const Vector<float> hyper = hvx::load(job->hyper);
    const Mask last_lane = Mask::first_bytes(124);
    alignas(128) float values[32];
    for (int group = item * 4; group < (item + 1) * 4; group++) {  // 32 pixels: 16 vectors of 2
        if (job->absent) {
            for (int p = 0; p < 32; p++) job->out[group * 32 + p] = kNoObjectScore;
            continue;
        }
        Vector<float> sums = Vector<float>::zero();
        for (int v = 0; v < 16; v++) {
            const VectorPair<float> pixels = to_float32(hvx::vectors(job->upscaled)[group * 16 + v]);
            // pixel 2 v's sum, then 2 v + 1's, shift in at lane 31: after the 32 pixels lane p holds pixel p
            sums = select(last_lane, rotate_right_bytes(sums, 4), vector_math::sum_to_all_lanes(pixels.low() * hyper));
            sums = select(last_lane, rotate_right_bytes(sums, 4), vector_math::sum_to_all_lanes(pixels.high() * hyper));
        }
        hvx::store(values, sums);
        for (int p = 0; p < 32; p++) job->out[group * 32 + p] = values[p];
    }
}

gemm_fp16::Arguments f16_gemm(const uint8_t * weights, const _Float16 * input, int row_stride, int M, int K, int N,
                              _Float16 * output) {
    gemm_fp16::Arguments call;
    call.input_rows = input;
    call.row_stride = row_stride;
    call.weights = weights;
    call.M = M;
    call.K = K;
    call.N = N;
    call.f16_groups[0] = output;
    call.f16_group_width = N;
    call.f16_row_stride = N;
    call.skip_cache_flush = true;  // the DMA reads only the model file's streams
    return call;
}

attention::Arguments rows_attention(int queries, int keys, int dimensions, const _Float16 * q, const _Float16 * k,
                                    const _Float16 * v, _Float16 * o) {
    return {.source = attention::Source::kRows,
            .queries = queries,
            .keys = keys,
            .query_heads = kHeads,
            .kv_heads = kHeads,
            .head_dimensions = dimensions,
            .q = const_cast<_Float16 *>(q),
            .k = const_cast<_Float16 *>(k),
            .v = const_cast<_Float16 *>(v),
            .o = o};
}

// The output tokens' state through the layers (fp32 rows unless noted).
struct Tokens {
    int count;
    alignas(128) float queries[kMaximumTokens * kHidden];
    alignas(128) float pe[kMaximumTokens * kHidden];  // query_pe: the initial tokens
    alignas(128) float sum[kMaximumTokens * kHidden];
    alignas(128) float q[kMaximumTokens * kHidden];
    alignas(128) float k[kMaximumTokens * kHidden];
    alignas(128) float v[kMaximumTokens * kHidden];
    alignas(128) float attended[kMaximumTokens * kHidden];
    alignas(128) float hidden[kMaximumTokens * kMlpHidden];
    alignas(128) _Float16 q16[32 * kHidden];
    alignas(128) _Float16 k16[32 * kHidden];
    alignas(128) _Float16 v16[32 * kHidden];
    alignas(128) _Float16 o16[32 * kHidden];
};

struct DecoderRun {
    runtime::Session & session;
    Workspace & w;
    Tokens & t;
    const float * positions;  // the dense position encoding
    int32_t * statistics;
};

runtime::Status normalize_tokens(DecoderRun & run, const float * gamma, const float * beta) {
    layer_norm::Arguments norm{.rows = run.t.count, .channels = kHidden};
    norm.input = {.f32 = run.t.queries, .stride = kHidden};
    norm.gamma = gamma;
    norm.beta = beta;
    norm.epsilon = kNormEpsilon;
    norm.f32 = run.t.queries;
    norm.f32_stride = kHidden;
    return layer_norm::run(run.session, norm);
}

// The token-to-image attention of `layer`'s (or the final) query / output matrices on the image keys / values.
runtime::Status token_to_image(DecoderRun & run, const float * query, const float * output) {
    Tokens & t = run.t;
    add_rows(t.queries, t.pe, t.sum, t.count);
    runtime::Status status = multiply(run.session, linear(t.sum, kHidden, query, kInternal, t.q), t.count);
    if (!status) return status;
    to_f16_rows(t.q, t.q16, t.count * kInternal);
    status = attention::run(run.session, rows_attention(t.count, kTokens, kInternal / kHeads, t.q16,
                                                        run.w.image_keys.get(), run.w.image_values.get(), t.o16));
    if (!status) return status;
    to_f32_rows(t.o16, t.attended, t.count * kInternal);
    return multiply(run.session, linear(t.attended, kInternal, output, kHidden, t.queries, true), t.count);
}

runtime::Status run_layer(DecoderRun & run, const LayerWeights & layer, bool first) {
    Workspace & w = run.w;
    Tokens & t = run.t;
    runtime::Session & session = run.session;
    const auto matrix = [&](int part) { return layer.part<float>(part); };
    runtime::StageTimer timer(run.statistics);

    // self-attention of the output tokens: the first layer without positions and without a residual
    const float * qk_input = t.queries;
    if (!first) {
        add_rows(t.queries, t.pe, t.sum, t.count);
        qk_input = t.sum;
    }
    runtime::Status status =
        multiply(session, linear(qk_input, kHidden, matrix(layer_part::kSelfQuery), kHidden, t.q), t.count);
    if (status)
        status = multiply(session, linear(qk_input, kHidden, matrix(layer_part::kSelfKey), kHidden, t.k), t.count);
    if (status) {
        status = multiply(session, linear(t.queries, kHidden, matrix(layer_part::kSelfValue), kHidden, t.v), t.count);
    }
    if (!status) return status;
    to_f16_rows(t.q, t.q16, t.count * kHidden);
    to_f16_rows(t.k, t.k16, t.count * kHidden);
    to_f16_rows(t.v, t.v16, t.count * kHidden);
    timer.lap(stat::kTokenMicroseconds);
    status = attention::run(session, rows_attention(t.count, t.count, kHidden / kHeads, t.q16, t.k16, t.v16, t.o16));
    if (!status) return status;
    timer.lap(stat::kAttentionMicroseconds);
    to_f32_rows(t.o16, t.attended, t.count * kHidden);
    status = multiply(session, linear(t.attended, kHidden, matrix(layer_part::kSelfOutput), kHidden, t.queries, !first),
                      t.count);
    if (status) status = normalize_tokens(run, matrix(layer_part::kNorm1Gamma), matrix(layer_part::kNorm1Beta));
    if (!status) return status;
    timer.lap(stat::kTokenMicroseconds);

    // the image tokens' projections (both cross-attentions read keys + key_pe; the token-to-image values read keys)
    gemm_fp16::Arguments key_query = f16_gemm(layer.part<uint8_t>(layer_part::kImageKeyQuery), w.keys_pe16.get(),
                                              kHidden, kTokens, kHidden, 2 * kInternal, w.image_keys.get());
    key_query.f16_groups[1] = w.image_queries.get();
    key_query.f16_group_width = kInternal;
    key_query.f16_row_stride = kInternal;
    status = gemm_fp16::run(session, key_query);
    if (status) {
        status = gemm_fp16::run(session, f16_gemm(layer.part<uint8_t>(layer_part::kImageValue), w.keys16.get(), kHidden,
                                                  kTokens, kHidden, kInternal, w.image_values.get()));
    }
    if (!status) return status;
    timer.lap(stat::kImageMicroseconds);

    status = token_to_image(run, matrix(layer_part::kTokenQuery), matrix(layer_part::kTokenOutput));
    if (status) status = normalize_tokens(run, matrix(layer_part::kNorm2Gamma), matrix(layer_part::kNorm2Beta));
    if (status) {
        status = multiply(
            session, linear(t.queries, kHidden, matrix(layer_part::kFc1), kMlpHidden, t.hidden, false, true), t.count);
    }
    if (status) {
        status = multiply(session, linear(t.hidden, kMlpHidden, matrix(layer_part::kFc2), kHidden, t.queries, true),
                          t.count);
    }
    if (status) status = normalize_tokens(run, matrix(layer_part::kNorm3Gamma), matrix(layer_part::kNorm3Beta));
    if (!status) return status;
    timer.lap(stat::kTokenMicroseconds);

    // image-to-token attention: the image queries attend to the output tokens; the keys' residual and norm4
    add_rows(t.queries, t.pe, t.sum, t.count);
    status = multiply(session, linear(t.sum, kHidden, matrix(layer_part::kTokenKey), kInternal, t.k), t.count);
    if (status) {
        status =
            multiply(session, linear(t.queries, kHidden, matrix(layer_part::kTokenValue), kInternal, t.v), t.count);
    }
    if (!status) return status;
    to_f16_rows(t.k, t.k16, t.count * kInternal);
    to_f16_rows(t.v, t.v16, t.count * kInternal);
    timer.lap(stat::kTokenMicroseconds);
    status = attention::run(session, rows_attention(kTokens, t.count, kInternal / kHeads, w.image_queries.get(), t.k16,
                                                    t.v16, w.image_output.get()));
    if (!status) return status;
    timer.lap(stat::kAttentionMicroseconds);
    gemm_fp16::Arguments image_output;
    image_output.input_rows = w.image_output.get();
    image_output.row_stride = kInternal;
    image_output.weights = layer.part<uint8_t>(layer_part::kImageOutput);
    image_output.M = kTokens;
    image_output.K = kInternal;
    image_output.N = kHidden;
    image_output.output_form = gemm_fp16::OutputForm::kRowsF32Accumulate;
    image_output.rows_f32 = w.keys.get();
    image_output.skip_cache_flush = true;
    status = gemm_fp16::run(session, image_output);
    if (!status) return status;
    layer_norm::Arguments norm4{.rows = kTokens, .channels = kHidden};
    norm4.input = {.f32 = w.keys.get(), .stride = kHidden};
    norm4.gamma = matrix(layer_part::kNorm4Gamma);
    norm4.beta = matrix(layer_part::kNorm4Beta);
    norm4.epsilon = kNormEpsilon;
    norm4.f32 = w.keys.get();
    norm4.f32_stride = kHidden;
    norm4.f16 = w.keys16.get();
    norm4.f16_stride = kHidden;
    norm4.f16_with_positions = w.keys_pe16.get();
    norm4.positions = run.positions;
    norm4.positions_stride = kHidden;
    status = layer_norm::run(session, norm4);
    timer.lap(stat::kImageMicroseconds);
    return status;
}

// An MLP head on one token: layers of fp32 matrices (outputs padded to 32), ReLU between; out: the last layer's
// outputs (32 values at least).
runtime::Status run_head(runtime::Session & session, const LayerWeights & heads, int first_part, const int * widths,
                         const float * token, float * out) {
    alignas(128) float hidden[2][kHidden];
    const float * x = token;
    for (int l = 0; l < 3; l++) {
        float * y = l == 2 ? out : hidden[l % 2];
        const int out_width = (widths[l] + 31) / 32 * 32;
        const runtime::Status status =
            multiply(session, linear(x, kHidden, heads.part<float>(first_part + l), out_width, y, false, l < 2), 1);
        if (!status) return status;
        x = y;
    }
    return {};
}

}  // namespace

runtime::Status run_mask_decoder(runtime::Session & session, const MaskDecoderArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

    FrameFeatures * features = frame_features(session);
    Conditioned * conditioned = conditioned_embedding(session);
    Decoded * decoded = decoded_mask(session);
    Workspace * w = session.state<Workspace>();
    Tokens * t = session.state<Tokens>();
    if (features == nullptr || conditioned == nullptr || decoded == nullptr || w == nullptr || t == nullptr) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    const bool mask_prompt = a.prompt == DecoderPrompt::kMask;
    if (!features->valid || (mask_prompt ? a.mask == nullptr : !conditioned->valid) || a.point_count < 0 ||
        a.point_count > kMaximumPoints || (mask_prompt && a.point_count != 0)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    for (int p = 0; p < a.point_count; p++) {
        if (a.labels[p] < -1 || a.labels[p] > 3) return std::unexpected(runtime::Error::kBadParameter);
    }

    LayerWeights layers[kDecoderLayers];
    for (int l = 0; l < kDecoderLayers; l++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.references + l * kLayerReferences);
        if (!layer) return std::unexpected(layer.error());
        layers[l] = *layer;
    }
    const int32_t * own_references = a.references + kDecoderLayers * kLayerReferences;
    const runtime::Result<LayerWeights> decoder = layer_in_model(session, own_references);
    const runtime::Result<LayerWeights> heads = layer_in_model(session, own_references + kDecoderReferences);
    if (!decoder) return std::unexpected(decoder.error());
    if (!heads) return std::unexpected(heads.error());
    runtime::Status status = allocate_workspace(w);
    if (status && !decoded->low_res) {
        if (!runtime::allocate(decoded->low_res, kLowResPixels)) status = std::unexpected(runtime::Error::kNoMemory);
    }
    if (!status) return status;
    decoded->valid = false;

    runtime::StageTimer timer(a.statistics);
    t->count = make_tokens(*decoder, a.points, a.labels, a.point_count, t->queries);
    memcpy(t->pe, t->queries, sizeof(float) * t->count * kHidden);
    const float * positions = decoder->part<float>(decoder_part::kDensePosition);
    SourceJob source{mask_prompt ? features->embedding.get() : conditioned->embedding.get(),
                     decoder->part<float>(decoder_part::kNoMaskEmbedding),
                     false,
                     positions,
                     w->keys.get(),
                     w->keys16.get(),
                     w->keys_pe16.get()};
    if (mask_prompt) {
        runtime::invalidate_host_input(a.mask, static_cast<size_t>(kImageSize) * kImageSize);
        MaskPromptJob mask_job{a.mask, &*decoder, w->mask_scratch.get(), w->mask_scratch.get() + kLowResPixels,
                               w->dense.get()};
        status = runtime::parallel_for(session, runtime::kHvxThreads, kLowRes, downsample_mask, &mask_job);
        if (status) status = runtime::parallel_for(session, runtime::kHvxThreads, kLowRes / 2, scale_mask1, &mask_job);
        if (status) status = runtime::parallel_for(session, runtime::kHvxThreads, kGrid, scale_mask2, &mask_job);
        // the 1x1 16 -> 256: rows of 16 values (the scaled2 rows, read after the dense rows are written: a copy)
        if (status) {
            float * scaled2 = w->mask_scratch.get();  // (the downsampled mask is no longer needed)
            memcpy(scaled2, w->dense.get(), sizeof(float) * kTokens * 16);
            status = multiply(
                session,
                linear(scaled2, 16, decoder->part<float>(decoder_part::kMaskScaling3), kHidden, w->dense.get()),
                kTokens);
        }
        if (!status) return status;
        source.dense = w->dense.get();
        source.dense_rows = true;
    }
    status = runtime::parallel_for(session, runtime::kHvxThreads, kTokens / kRowsPerItem, make_source, &source);
    if (!status) return status;
    timer.lap(stat::kPromptMicroseconds);

    DecoderRun run{session, *w, *t, positions, a.statistics};
    for (int l = 0; l < kDecoderLayers; l++) {
        status = run_layer(run, layers[l], l == 0);
        if (!status) return status;
    }
    runtime::StageTimer final_timer(a.statistics);
    status = gemm_fp16::run(session, f16_gemm(decoder->part<uint8_t>(decoder_part::kFinalKey), w->keys_pe16.get(),
                                              kHidden, kTokens, kHidden, kInternal, w->image_keys.get()));
    if (status) {
        status = gemm_fp16::run(session, f16_gemm(decoder->part<uint8_t>(decoder_part::kFinalValue), w->keys16.get(),
                                                  kHidden, kTokens, kHidden, kInternal, w->image_values.get()));
    }
    if (!status) return status;
    final_timer.lap(stat::kImageMicroseconds);
    status = token_to_image(run, decoder->part<float>(decoder_part::kFinalQuery),
                            decoder->part<float>(decoder_part::kFinalOutput));
    if (status) {
        status = normalize_tokens(run, decoder->part<float>(decoder_part::kFinalNormGamma),
                                  decoder->part<float>(decoder_part::kFinalNormBeta));
    }
    if (!status) return status;
    final_timer.lap(stat::kTokenMicroseconds);

    // the heads: IoU estimates and object score; the chosen mask token; its object pointer
    static constexpr int kHyperWidths[3] = {kHidden, kHidden, 32};
    static constexpr int kIouWidths[3] = {kHidden, kHidden, kMaskTokens};
    static constexpr int kScoreWidths[3] = {kHidden, kHidden, 1};
    static constexpr int kPointerWidths[3] = {kHidden, kHidden, kHidden};
    alignas(128) float iou[32];
    alignas(128) float score[32];
    alignas(128) float pointer[kHidden];
    alignas(128) float hyper[32];
    status = run_head(session, *heads, head_part::kIouHead, kIouWidths, t->queries + kHidden, iou);
    if (status) status = run_head(session, *heads, head_part::kScoreHead, kScoreWidths, t->queries, score);
    if (!status) return status;
    for (int m = 0; m < kMaskTokens; m++) iou[m] = 1.0f / (1.0f + expf(-iou[m]));  // iou_prediction_use_sigmoid
    int chosen = 0;
    if (!mask_prompt && a.multimask) {  // the best of the multimask outputs (the first of equal estimates)
        chosen = 1;
        for (int m = 2; m < kMaskTokens; m++) chosen = iou[m] > iou[chosen] ? m : chosen;
    }
    status = run_head(session, *heads, head_part::kPointerProjection, kPointerWidths,
                      t->queries + (2 + chosen) * kHidden, pointer);
    if (!status) return status;

    float object_score = score[0];
    if (mask_prompt) {  // the mask as the output: its logits, the object present when any pixel is set
        bool appearing = false;
        for (size_t i = 0; i < static_cast<size_t>(kImageSize) * kImageSize && !appearing; i++) appearing = a.mask[i];
        object_score = appearing ? 10.0f : -10.0f;
        if (!w->antialias.ready) antialias_weights(&w->antialias);
        AntialiasJob job{a.mask, &w->antialias, w->dense.get(), decoded->low_res.get()};  // (dense: 1024 x 256 floats)
        status = runtime::parallel_for(session, runtime::kHvxThreads, kImageSize, antialias_rows, &job);
        if (status) status = runtime::parallel_for(session, runtime::kHvxThreads, kLowRes, antialias_columns, &job);
        if (!status) return status;
        for (int m = 0; m < kMaskTokens; m++) iou[m] = 1.0f;
    }
    final_timer.lap(stat::kHeadsMicroseconds);

    if (!mask_prompt) {  // upscaling, the chosen mask
        gemm_fp16::Arguments upscaling1 = f16_gemm(decoder->part<uint8_t>(decoder_part::kUpscaling1), w->keys16.get(),
                                                   kHidden, kTokens, kHidden, 4 * 64, w->upscaled1.get());
        for (int tap = 0; tap < 4; tap++) {
            upscaling1.f16_groups[tap] = w->upscaled1.get() + ((tap / 2) * kUpscaledGrid + tap % 2) * 64;
        }
        upscaling1.f16_group_width = 64;
        upscaling1.f16_row_stride = 64;
        upscaling1.output_map = w->scatter1.get();
        status = gemm_fp16::run(session, upscaling1);
        if (!status) return status;
        layer_norm::Arguments norm{.rows = kUpscaledGrid * kUpscaledGrid, .channels = 64};
        norm.input = {.f16 = w->upscaled1.get(), .stride = 64};
        norm.addend = {.f16 = features->feat_s1.get(), .stride = kFeatS1Channels};
        norm.gamma = decoder->part<float>(decoder_part::kUpscalingNormGamma);
        norm.beta = decoder->part<float>(decoder_part::kUpscalingNormBeta);
        norm.epsilon = kNorm2dEpsilon;
        norm.gelu = true;
        norm.f16 = w->normalized1.get();
        norm.f16_stride = 64;
        status = layer_norm::run(session, norm);
        if (!status) return status;
        gemm_fp16::Arguments upscaling2 =
            f16_gemm(decoder->part<uint8_t>(decoder_part::kUpscaling2), w->normalized1.get(), 64,
                     kUpscaledGrid * kUpscaledGrid, 64, 4 * kFeatS0Channels, w->upscaled2.get());
        for (int tap = 0; tap < 4; tap++) {
            upscaling2.f16_groups[tap] = w->upscaled2.get() + ((tap / 2) * kLowRes + tap % 2) * kFeatS0Channels;
        }
        upscaling2.f16_group_width = kFeatS0Channels;
        upscaling2.f16_row_stride = kFeatS0Channels;
        upscaling2.output_map = w->scatter2.get();
        status = gemm_fp16::run(session, upscaling2);
        if (!status) return status;
        AddGeluJob add_job{w->upscaled2.get(), features->feat_s0.get(), w->upscaled.get()};
        status = runtime::parallel_for(session, runtime::kHvxThreads, kLowResPixels * kFeatS0Channels / 64 / 64,
                                       add_gelu, &add_job);
        if (!status) return status;
        final_timer.lap(stat::kUpscalingMicroseconds);

        status = run_head(session, *heads, head_part::kHypernetwork + 3 * chosen, kHyperWidths,
                          t->queries + (2 + chosen) * kHidden, hyper);
        if (!status) return status;
        MaskJob mask_job{w->upscaled.get(), hyper, !(object_score > 0.0f), decoded->low_res.get()};
        status = runtime::parallel_for(session, runtime::kHvxThreads, kLowResPixels / 128, make_mask, &mask_job);
        if (!status) return status;
        final_timer.lap(stat::kHeadsMicroseconds);
    }

    // the object pointer: the projection with the object present (score > 0), else no_obj_ptr
    const float * no_object = heads->part<float>(head_part::kNoObjectPointer);
    const bool present = object_score > 0.0f;
    for (int i = 0; i < kHidden; i++) a.obj_ptr[i] = present ? pointer[i] : no_object[i];
    memcpy(a.ious, iou, sizeof(float) * kMaskTokens);
    *a.chosen = chosen;
    *a.object_score = object_score;
    memcpy(a.low_res, decoded->low_res.get(), sizeof(float) * kLowResPixels);
    decoded->object_score = object_score;
    decoded->valid = true;
    call_timer.lap(stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::sam2
