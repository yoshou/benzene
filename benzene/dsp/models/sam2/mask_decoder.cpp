#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/reductions.h"
#include "dsp/hvx/vector.h"
#include "dsp/hvx/transpose.h"
#include "dsp/kernels/attention.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/kernels/rows.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace attention = kernels::attention;
namespace decoder_part = protocol::sam2::mask_decoder_part;
namespace fp16_tile = kernels::fp16_tile;
namespace head_part = protocol::sam2::mask_head_part;
namespace layer_norm = kernels::layer_norm;
namespace rows = kernels::rows;
namespace layer_part = protocol::sam2::decoder_layer_part;
namespace stat = protocol::sam2::mask_decoder_stat;
using fp16_tile::kVectors;
using hvx::Mask;
using hvx::Vector;
using hvx::VectorPair;
using Words = hvx::transpose_network::Words;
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
    runtime::HeapArray<_Float16> image_queries;  // image-to-token Q^T: per head and query block 2 tiles
    runtime::HeapArray<_Float16> normalized1;    // [128 * 128][64]
    runtime::HeapArray<_Float16> upscaled;       // [256 * 256][32]: the masks' features
    runtime::HeapArray<float> dense;             // the dense prompt embedding [kTokens][256] (a mask prompt's)
    runtime::HeapArray<float> mask_scratch;      // the mask prompt's convolutions
};

runtime::Status allocate_workspace(Workspace * w) {
    if (w->keys) return {};
    const size_t tokens = kTokens;
    bool allocated = runtime::allocate(w->keys, tokens * kHidden);
    allocated &= runtime::allocate(w->keys16, tokens * kHidden);
    allocated &= runtime::allocate(w->keys_pe16, tokens * kHidden);
    allocated &= runtime::allocate(w->image_queries, static_cast<size_t>(8) * (tokens / 32) * 2 * 1024);
    allocated &= runtime::allocate(w->normalized1, static_cast<size_t>(kUpscaledGrid) * kUpscaledGrid * 64);
    allocated &= runtime::allocate(w->upscaled, static_cast<size_t>(kLowResPixels) * kFeatS0Channels + 64);
    allocated &= runtime::allocate(w->dense, tokens * kHidden);
    allocated &= runtime::allocate(w->mask_scratch, static_cast<size_t>(kLowResPixels) * 2);
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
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
    if (item + runtime::kHvxThreads < groups) {  // the first row's: the thread's likely next column strip into L2
        const int next = (item + runtime::kHvxThreads) * 32;
        hvx::prefetch_to_l2(job->matrix + next, 128, static_cast<uint32_t>(job->out) * 4,
                            static_cast<uint32_t>(job->in + 1));
    }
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

// LayerNorm2d (kernels/layer_norm.h) then GELU (vector_math::gelu_erf) of 32 pixels' channel vectors.
template <int kChannels>
void normalize_and_activate(Vector<float> (&x)[kChannels], const float * norm) {
    kernels::layer_norm::normalize_lanes(x, norm, norm + kChannels, kNorm2dEpsilon);
    for (int c = 0; c < kChannels; c++) x[c] = vector_math::gelu_erf(x[c]);
}

struct MaskPromptJob {
    const uint8_t * mask;  // [1024][1024]
    const LayerWeights * decoder;
    float * downsampled;  // [256 * 256]: mask_downsample
    float * scaled1;      // [4][128 * 128]: a plane per channel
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

// The inputs of a 2x2 stride-2 convolution's 32 output pixels from column x on: of the input rows at `row` and
// `stride` floats on, the even and the odd columns.
void taps_2x2(const float * row, size_t stride, int x, Vector<float> (&taps)[4]) {
    for (int r = 0; r < 2; r++) {
        const float * at = row + r * stride + 2 * x;
        const VectorPair<float> columns = deinterleave(hvx::load(at + 32), hvx::load(at));
        taps[2 * r] = columns.low();
        taps[2 * r + 1] = columns.high();
    }
}

void scale_mask1(void * context, int y, int) {  // conv 2x2 stride 2, 1 -> 4, LayerNorm2d, GELU
    const auto * job = static_cast<const MaskPromptJob *>(context);
    const float * w = job->decoder->part<float>(decoder_part::kMaskScaling1);
    const float * norm = job->decoder->part<float>(decoder_part::kMaskScaling1Norm);
    constexpr int kOut = kLowRes / 2;
    for (int x = 0; x < kOut; x += 32) {
        Vector<float> taps[4];
        taps_2x2(job->downsampled + static_cast<size_t>(2 * y) * kLowRes, kLowRes, x, taps);
        Vector<float> out[4];
        for (int c = 0; c < 4; c++) {
            out[c] = Vector<float>::splat(w[16 + c]);
            for (int k = 0; k < 4; k++) out[c] = out[c] + taps[k] * w[c * 4 + k];
        }
        normalize_and_activate(out, norm);
        for (int c = 0; c < 4; c++) hvx::store(job->scaled1 + (static_cast<size_t>(c) * kOut + y) * kOut + x, out[c]);
    }
}

void scale_mask2(void * context, int y, int) {  // conv 2x2 stride 2, 4 -> 16, LayerNorm2d, GELU
    const auto * job = static_cast<const MaskPromptJob *>(context);
    const float * w = job->decoder->part<float>(decoder_part::kMaskScaling2);
    const float * norm = job->decoder->part<float>(decoder_part::kMaskScaling2Norm);
    constexpr int kIn = kLowRes / 2;
    for (int x = 0; x < kGrid; x += 32) {
        Vector<float> taps[4][4];
        for (int i = 0; i < 4; i++) {
            taps_2x2(job->scaled1 + (static_cast<size_t>(i) * kIn + 2 * y) * kIn, kIn, x, taps[i]);
        }
        Vector<float> out[16];
        for (int c = 0; c < 16; c++) {
            out[c] = Vector<float>::splat(w[16 * 16 + c]);
            for (int i = 0; i < 4; i++) {
                for (int k = 0; k < 4; k++) out[c] = out[c] + taps[i][k] * w[(c * 4 + i) * 4 + k];
            }
        }
        normalize_and_activate(out, norm);

        // rows of 16: four perfect shuffles of the vectors' halves take lane q of out[c] to value c of pixel q
        for (int stage = 0; stage < 4; stage++) {
            Vector<float> shuffled[16];
            for (int v = 0; v < 8; v++) {
                const VectorPair<float> pair = interleave(out[v + 8], out[v]);
                shuffled[2 * v] = pair.low();
                shuffled[2 * v + 1] = pair.high();
            }
            for (int v = 0; v < 16; v++) out[v] = shuffled[v];
        }
        Vector<float> * rows = hvx::vectors(job->scaled2 + (static_cast<size_t>(y) * kGrid + x) * 16);
        for (int v = 0; v < 16; v++) rows[v] = out[v];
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

// mask[p] = upscaled[p] . hyper (32 values; fp32 accumulation), then kNoObjectScore without an object.
struct MaskJob {
    const _Float16 * upscaled;
    const float * hyper;  // [32]
    bool absent;
    float * out;
};

void make_mask(void * context, int item, int) {
    const auto * job = static_cast<const MaskJob *>(context);
    if (item + runtime::kHvxThreads < kLowResPixels / 128) {  // the item the thread likely takes next into L2
        hvx::prefetch_to_l2(hvx::vectors(job->upscaled) + static_cast<size_t>(item + runtime::kHvxThreads) * 64, 8192,
                            8192, 1);
    }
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

// ---- the image tokens' pipelines

// The token-to-image attention's keys and values (8 heads of 16 dimensions, a tile of 32 with zeros) per head and key
// block, then the image-to-token attention's: in VTCM above the pipelines.
constexpr int kHeadDimensions = kInternal / kHeads;
constexpr int kKeyBlocks = kTokens / 32;
constexpr size_t kImageKeyTiles = static_cast<size_t>(kHeads) * kKeyBlocks;
constexpr size_t kRegionTiles = 2 * kImageKeyTiles + 2 * kHeads;
constexpr size_t kRegionBytes = kRegionTiles * fp16_tile::kBytes;

struct ImageArguments {
    const _Float16 * keys_pe16;  // [kTokens][256]
    const _Float16 * keys16;
    const uint8_t * key_weights;    // keys_pe16 -> the token-to-image keys | (layers) the image-to-token queries
    const uint8_t * value_weights;  // keys16 -> the token-to-image values
    Vector<_Float16> * key_tiles;   // VTCM: per head [key block]
    Vector<_Float16> * value_tiles;
    _Float16 * queries;  // per head and query block: its Q^T tile and the scores' output block
};

struct ImageInputA : fp16_tile::Buffer<kHidden / 32> {};
struct ImageInputB : fp16_tile::Buffer<kHidden / 32> {};
template <int kTiles>
struct KeyQueryOutput : fp16_tile::Buffer<kTiles> {};
struct ValueOutput : fp16_tile::Buffer<kInternal / 32> {};
template <int kTiles>
struct KeyQueryWeights : fp16_tile::Weights<kHidden / 32, kTiles> {
    static const uint8_t * source(const ImageArguments & a) { return a.key_weights; }
};
struct ValueWeights : fp16_tile::Weights<kHidden / 32, kInternal / 32> {
    static const uint8_t * source(const ImageArguments & a) { return a.value_weights; }
};

struct GatherImage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const ImageArguments & a, schedule::Unit unit, schedule::Out<ImageInputA> keys_pe,
                    schedule::Out<ImageInputB> keys) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            rows::pair_to_tiles<kHidden>(a.keys_pe16 + row * kHidden, a.keys_pe16 + (row + 1) * kHidden, keys_pe.data,
                                         line);
            rows::pair_to_tiles<kHidden>(a.keys16 + row * kHidden, a.keys16 + (row + 1) * kHidden, keys.data, line);
        }
    }
};

// Of a tile with two heads' 16 columns each, head `which`'s columns as a tile of its own (the others zero).
inline void head_columns(const Vector<_Float16> * tile, int which, Vector<_Float16> * out) {
    for (int line = 0; line < 16; line++) {
        const Vector<_Float16> values = which != 0 ? rotate_right_bytes(tile[line], 64) : tile[line];
        out[line] = select(Mask::first_bytes(64), values, Vector<_Float16>::zero());
    }
}

// Of a tile's transpose (rows: two heads' 16 dimensions each), head `which`'s rows as a tile of its own.
inline void head_rows(const Vector<_Float16> * transposed, int which, Vector<_Float16> * out) {
    for (int line = 0; line < 8; line++) {
        out[line] = transposed[8 * which + line];
        out[8 + line] = Vector<_Float16>::zero();
    }
}

template <bool kQueries>
struct ArrangeImage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kKeyQueryTiles = kQueries ? 2 * kInternal / 32 : kInternal / 32;

    static void run(const ImageArguments & a, schedule::Unit unit, schedule::In<KeyQueryOutput<kKeyQueryTiles>> kq,
                    schedule::In<ValueOutput> v) {
        const int block = unit.index;
        Vector<_Float16> transposed[16];
        for (int pair = 0; pair < kHeads / 2; pair++) {
            for (int which = 0; which < 2; which++) {
                const int head = 2 * pair + which;
                head_columns(kq.data + pair * kVectors, which,
                             a.key_tiles + (static_cast<size_t>(head) * kKeyBlocks + block) * kVectors);
            }
            fp16_tile::transpose_tile(v.data + pair * kVectors, transposed);
            for (int which = 0; which < 2; which++) {
                const int head = 2 * pair + which;
                head_rows(transposed, which,
                          a.value_tiles + (static_cast<size_t>(head) * kKeyBlocks + block) * kVectors);
            }
            if constexpr (kQueries) {
                fp16_tile::transpose_tile(kq.data + (kInternal / 32 + pair) * kVectors, transposed);
                for (int which = 0; which < 2; which++) {
                    const int head = 2 * pair + which;
                    Vector<_Float16> * queries =
                        hvx::vectors(a.queries) + (static_cast<size_t>(head) * kKeyBlocks + block) * 2 * kVectors;
                    head_rows(transposed, which, queries);
                    attention::write_score_block(queries + kVectors, kHeadDimensions);
                }
            }
        }
    }
};

template <bool kQueries>
using ImageSchedule = schedule::Pipeline<
    ImageArguments,
    schedule::Chain<
        schedule::Stage<GatherImage, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<
            schedule::Fuse<fp16_tile::Matmul<ImageInputA, KeyQueryWeights<ArrangeImage<kQueries>::kKeyQueryTiles>,
                                             KeyQueryOutput<ArrangeImage<kQueries>::kKeyQueryTiles>>,
                           fp16_tile::Matmul<ImageInputB, ValueWeights, ValueOutput>>,
            schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<ArrangeImage<kQueries>, schedule::OnWorkers<1>>>>;

// ---- the output tokens' attentions: one head per unit, the queries from the tokens' fp16 rows, the keys in VTCM

struct TokenArguments {
    const _Float16 * queries;  // the tokens' rows of `width` values: per head kDimensions values
    _Float16 * outputs;
    int count;
    int keys;
    const Vector<_Float16> * key_tiles;  // per head: its key blocks
    const Vector<_Float16> * value_tiles;
    int key_blocks;
};

// Of the tokens' rows (`width` apart), the kDimensions values of `head` as 32 rows of words (zero past them).
template <int kDimensions, int kWidth>
inline void token_rows(const _Float16 * values, int count, int head, Words (&rows)[32]) {
    const Mask kept = Mask::first_bytes(2 * kDimensions);
    for (int r = 0; r < 32; r++) {
        rows[r] = r < count
                      ? hvx::reinterpret<uint32_t>(select(
                            kept, hvx::load_unaligned(values + static_cast<size_t>(r) * kWidth + kDimensions * head),
                            Vector<_Float16>::zero()))
                      : Words::zero();
    }
}

template <int kDimensions, int kWidth>
struct TokenLayout {
    using Arguments = TokenArguments;
    static constexpr int kDTiles = 1;
    struct Queries : fp16_tile::Buffer<2> {};
    struct Scores : fp16_tile::Buffer<kKeyBlocks> {};
    struct Probabilities : fp16_tile::Buffer<kKeyBlocks + 1> {};
    struct Outputs : fp16_tile::Buffer<1> {};
    static attention::KeyRange keys(const Arguments & a, int unit) {
        const size_t first = static_cast<size_t>(unit) * a.key_blocks;
        return {(a.keys + 31) / 32, a.keys, first, first};
    }
    static const Vector<_Float16> * key_tiles(const Arguments & a) { return a.key_tiles; }
    static const Vector<_Float16> * value_tiles(const Arguments & a) { return a.value_tiles; }
    static int value_stride(const Arguments & a) { return a.key_blocks; }
};

template <int kDimensions, int kWidth>
struct TokenQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const TokenArguments & a, schedule::Unit unit,
                    schedule::Out<typename TokenLayout<kDimensions, kWidth>::Queries> queries) {
        Words rows[32];
        token_rows<kDimensions, kWidth>(a.queries, a.count, unit.index, rows);
        attention::transpose_rows(rows, queries.data, nullptr);
        attention::write_score_block(queries.data + kVectors, kDimensions);
    }
};

template <int kDimensions, int kWidth>
struct TokenOutputs {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const TokenArguments & a, schedule::Unit unit,
                    schedule::In<typename TokenLayout<kDimensions, kWidth>::Outputs> outputs) {
        Words rows[32];
        attention::untranspose_rows(outputs.data, nullptr, rows);
        for (int r = 0; r < a.count; r++) {
            const auto address =
                reinterpret_cast<uintptr_t>(a.outputs + static_cast<size_t>(r) * kWidth + kDimensions * unit.index);
            const int offset = static_cast<int>(address & 127);
            const Mask bytes = Mask::first_bytes_up_to_128(offset + 2 * kDimensions) & !Mask::first_bytes(offset);
            store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}), bytes,
                         rotate_right_bytes(hvx::reinterpret<_Float16>(rows[r]), (128 - offset) & 127));
        }
    }
};

template <int kDimensions, int kWidth>
using TokenSchedule = schedule::Pipeline<
    TokenArguments,
    schedule::Chain<schedule::Stage<TokenQueries<kDimensions, kWidth>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<attention::RegionScores<TokenLayout<kDimensions, kWidth>>, schedule::OnDriver<0>,
                                    schedule::Ring<3>>,
                    schedule::Stage<attention::Softmax<TokenLayout<kDimensions, kWidth>>, schedule::OnWorkers<1>,
                                    schedule::Ring<3>>,
                    schedule::Stage<attention::RegionValues<TokenLayout<kDimensions, kWidth>>, schedule::OnDriver<1>,
                                    schedule::Ring<3>>,
                    schedule::Stage<TokenOutputs<kDimensions, kWidth>, schedule::OnWorkers<2>>>>;

// ---- the image-to-token attention (all heads per query block) with the output projection, the residual and norm4

struct ImageToTokenArguments {
    const _Float16 * queries;            // per head and query block: its Q^T tile and the scores' output block
    const Vector<_Float16> * key_tiles;  // per head: the tokens' one key block
    const Vector<_Float16> * value_tiles;
    int keys;
    const uint8_t * output_weights;
    float * keys32;  // the image tokens fp32 [kTokens][256]: += the projection, then norm4 in place
    _Float16 * keys16;
    _Float16 * keys_pe16;
    const float * positions;
    const float * gamma;
    const float * beta;
};

struct HeadQueries : fp16_tile::Buffer<kHeads * 2> {};
struct HeadScores : fp16_tile::Buffer<kHeads> {};
struct HeadProbabilities : fp16_tile::Buffer<kHeads * 2> {};
struct HeadOutputs : fp16_tile::Buffer<kHeads> {};
struct ImageOutputInput : fp16_tile::Buffer<kInternal / 32> {};
struct ImageOutputTiles : fp16_tile::Buffer<kHidden / 32> {};
struct ImageOutputWeights : fp16_tile::Weights<kInternal / 32, kHidden / 32> {
    static const uint8_t * source(const ImageToTokenArguments & a) { return a.output_weights; }
};

struct CopyHeadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const ImageToTokenArguments & a, schedule::Unit unit, schedule::Out<HeadQueries> queries) {
        for (int head = 0; head < kHeads; head++) {
            const Vector<_Float16> * source =
                hvx::vectors(a.queries) + (static_cast<size_t>(head) * kKeyBlocks + unit.index) * 2 * kVectors;
            for (int i = 0; i < 2 * kVectors; i++) queries.data[head * 2 * kVectors + i] = source[i];
        }
    }
};

struct HeadScoresOf {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const ImageToTokenArguments & a, schedule::In<HeadQueries> queries,
                    schedule::Out<HeadScores> scores) {
        hmx::clear_fp16_accumulator();
        for (int head = 0; head < kHeads; head++) {
            attention::scores(a.key_tiles + head * kVectors, queries.data + head * 2 * kVectors, 1, 1,
                              scores.data + head * kVectors);
        }
    }
};

struct HeadSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const ImageToTokenArguments & a, schedule::In<HeadScores> scores,
                    schedule::Out<HeadProbabilities> probabilities) {
        for (int head = 0; head < kHeads; head++) {
            attention::softmax(scores.data + head * kVectors, probabilities.data + head * 2 * kVectors, a.keys);
        }
    }
};

struct HeadValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const ImageToTokenArguments & a, schedule::In<HeadProbabilities> probabilities,
                    schedule::Out<HeadOutputs> outputs) {
        hmx::clear_fp16_accumulator();
        for (int head = 0; head < kHeads; head++) {
            attention::values(a.value_tiles + head * kVectors, kVectors, probabilities.data + head * 2 * kVectors, 1, 1,
                              outputs.data + head * kVectors);
        }
    }
};

// Two heads' O^T (16 dimensions each) as one 32-dimension tile, transposed into the projection's activations.
struct HeadOutputsToTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<HeadOutputs> outputs, schedule::Out<ImageOutputInput> tiles) {
        Vector<_Float16> joined[16];
        for (int pair = 0; pair < kHeads / 2; pair++) {
            for (int line = 0; line < 8; line++) {
                joined[line] = outputs.data[(2 * pair) * kVectors + line];
                joined[8 + line] = outputs.data[(2 * pair + 1) * kVectors + line];
            }
            fp16_tile::transpose_tile(joined, tiles.data + pair * kVectors);
        }
    }
};

struct AccumulateNorm4 {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const ImageToTokenArguments & a, schedule::Unit unit, schedule::In<ImageOutputTiles> tiles) {
        const auto * gamma = hvx::vectors(a.gamma);
        const auto * beta = hvx::vectors(a.beta);
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHidden / 32];
            rows::tile_rows_f32<kHidden>(tiles.data, line, x[0], x[1]);
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            for (int p = 0; p < 2; p++) {
                const Vector<float> * keys = hvx::vectors(a.keys32 + (row + p) * kHidden);
                for (int i = 0; i < kHidden / 32; i++) x[p][i] = x[p][i] + keys[i];
            }
            layer_norm::normalize<2, kHidden / 32>(x, gamma, beta, kNormEpsilon);
            for (int p = 0; p < 2; p++) {
                Vector<float> * keys = hvx::vectors(a.keys32 + (row + p) * kHidden);
                const Vector<float> * positions = hvx::vectors(a.positions + (row + p) * kHidden);
                for (int i = 0; i < kHidden / 32; i++) keys[i] = x[p][i];
                rows::store<kHidden>(a.keys16 + (row + p) * kHidden, x[p]);
                for (int i = 0; i < kHidden / 32; i++) x[p][i] = x[p][i] + positions[i];
                rows::store<kHidden>(a.keys_pe16 + (row + p) * kHidden, x[p]);
            }
        }
    }
};

using ImageToTokenSchedule = schedule::Pipeline<
    ImageToTokenArguments,
    schedule::Chain<schedule::Stage<CopyHeadQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<HeadScoresOf, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<HeadSoftmax, schedule::OnWorkers<1>, schedule::Ring<3>>,
                    schedule::Stage<HeadValues, schedule::OnDriver<1>, schedule::Ring<3>>,
                    schedule::Stage<HeadOutputsToTiles, schedule::OnWorkers<2>, schedule::Ring<3>>,
                    schedule::Stage<fp16_tile::Matmul<ImageOutputInput, ImageOutputWeights, ImageOutputTiles>,
                                    schedule::OnDriver<2>, schedule::Ring<3>>,
                    schedule::Stage<AccumulateNorm4, schedule::OnWorkers<3>>>>;

// ---- the upscaling: the transposed 2x2 convolutions as GEMMs whose 4 column groups are the 4 output pixels of a
// token; the first with the feat_s1 residual, LayerNorm2d and GELU, the second with feat_s0 and GELU

struct UpscalingArguments {
    const _Float16 * input;
    const uint8_t * weights;
    const _Float16 * features;  // feat_s1 / feat_s0
    _Float16 * output;
    const float * gamma;
    const float * beta;
};

template <int kChannels, int kRowBlocks>
struct UpscalingInput : fp16_tile::Buffer<kRowBlocks * kChannels / 32> {};
template <int kChannels, int kRowBlocks>
struct UpscalingOutput : fp16_tile::Buffer<kRowBlocks * kChannels / 32> {};
template <int kInputChannels, int kOutputChannels, int kRowBlocks>
struct UpscalingWeights : fp16_tile::Weights<kInputChannels / 32, 4 * kOutputChannels / 32> {
    static const uint8_t * source(const UpscalingArguments & a) { return a.weights; }
};

template <int kChannels, int kRowBlocks>
struct GatherUpscaling {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const UpscalingArguments & a, schedule::Unit unit,
                    schedule::Out<UpscalingInput<kChannels, kRowBlocks>> tiles) {
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            for (int line = 0; line < 16; line++) {
                rows::pair_to_tiles<kChannels>(
                    a.input + (first + 2 * line) * kChannels, a.input + (first + 2 * line + 1) * kChannels,
                    tiles.data + static_cast<size_t>(block) * (kChannels / 32) * kVectors, line);
            }
        }
    }
};

// Token r of the kGridSide grid, tap t: output pixel (2 y + t / 2, 2 x + t % 2) of the doubled grid. Taps 0, 1 (and
// 2, 3) of a token are adjacent pixels: with 32 channels, their values are one vector of the doubled grid's rows.
template <int kChannels, int kGridSide, int kRowBlocks, bool kNormalized>
struct WriteUpscaled {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kTiles = kChannels / 32;

    static size_t pixel(int token, int tap) {
        return static_cast<size_t>(2 * (token / kGridSide) + tap / 2) * (2 * kGridSide) + 2 * (token % kGridSide) +
               tap % 2;
    }

    static void run(const UpscalingArguments & a, schedule::Unit unit,
                    schedule::In<UpscalingOutput<4 * kChannels, kRowBlocks>> tiles) {
        const auto * gamma = hvx::vectors(a.gamma);
        const auto * beta = hvx::vectors(a.beta);
        for (int block = 0; block < kRowBlocks; block++) {
            const int first = (unit.index * kRowBlocks + block) * 32;
            const Vector<_Float16> * block_tiles = tiles.data + static_cast<size_t>(block) * 4 * kTiles * kVectors;
            for (int line = 0; line < 16; line++) {
                if constexpr (kChannels == 32 && !kNormalized) {
                    Vector<float> x[8];
                    size_t pixels[4];
                    for (int half = 0; half < 2; half++) {
                        const VectorPair<_Float16> pair = fp16_tile::rows_of_lines(
                            block_tiles[(2 * half) * kVectors + line], block_tiles[(2 * half + 1) * kVectors + line]);
                        for (int p = 0; p < 2; p++) {
                            const int k = 2 * half + p;
                            pixels[k] = pixel(first + 2 * line + p, 2 * half);
                            const VectorPair<float> values = to_float32(p != 0 ? pair.high() : pair.low());
                            const VectorPair<float> features =
                                to_float32(hvx::load(a.features + pixels[k] * kChannels));
                            x[2 * k] = values.low() + features.low();
                            x[2 * k + 1] = values.high() + features.high();
                        }
                    }
                    vector_math::gelu_erf_batch<8>(x);
                    for (int k = 0; k < 4; k++)
                        hvx::store(a.output + pixels[k] * kChannels, to_float16(x[2 * k], x[2 * k + 1]));
                } else {
                    for (int taps = 0; taps < 4; taps += 2) {
                        Vector<float> x[4][kTiles];
                        size_t pixels[4];
                        for (int t = 0; t < 2; t++) {
                            const int tap = taps + t;
                            rows::tile_rows_f32<kChannels>(block_tiles + static_cast<size_t>(tap) * kTiles * kVectors,
                                                           line, x[2 * t], x[2 * t + 1]);
                            for (int p = 0; p < 2; p++) {
                                const int k = 2 * t + p;
                                pixels[k] = pixel(first + 2 * line + p, tap);
                                Vector<float> feature[kTiles];
                                rows::load<kChannels>(a.features + pixels[k] * kChannels, feature);
                                for (int i = 0; i < kTiles; i++) x[k][i] = x[k][i] + feature[i];
                            }
                        }
                        if constexpr (kNormalized) {
                            for (int k = 0; k < 4; k += 2) {
                                Vector<float> pair[2][kTiles];
                                for (int i = 0; i < kTiles; i++) {
                                    pair[0][i] = x[k][i];
                                    pair[1][i] = x[k + 1][i];
                                }
                                layer_norm::normalize<2, kTiles>(pair, gamma, beta, kNorm2dEpsilon);
                                for (int i = 0; i < kTiles; i++) {
                                    x[k][i] = pair[0][i];
                                    x[k + 1][i] = pair[1][i];
                                }
                            }
                        }
                        vector_math::gelu_erf_batch<4 * kTiles>(&x[0][0]);
                        for (int k = 0; k < 4; k++) rows::store<kChannels>(a.output + pixels[k] * kChannels, x[k]);
                    }
                }
            }
        }
    }
};

template <int kInputChannels, int kOutputChannels, int kGridSide, int kRowBlocks, bool kNormalized>
using UpscalingSchedule = schedule::Pipeline<
    UpscalingArguments,
    schedule::Chain<
        schedule::Stage<GatherUpscaling<kInputChannels, kRowBlocks>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<fp16_tile::Matmul<UpscalingInput<kInputChannels, kRowBlocks>,
                                          UpscalingWeights<kInputChannels, kOutputChannels, kRowBlocks>,
                                          UpscalingOutput<4 * kOutputChannels, kRowBlocks>, kRowBlocks>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WriteUpscaled<kOutputChannels, kGridSide, kRowBlocks, kNormalized>, schedule::OnWorkers<1>>>>;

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
    runtime::Session pipelines;  // the VTCM below the key region
    runtime::Session & session;
    Workspace & w;
    Tokens & t;
    const float * positions;  // the dense position encoding
    Vector<_Float16> * region;
    int32_t * statistics;
    Vector<_Float16> * image_keys() const { return region; }
    Vector<_Float16> * image_values() const { return region + kImageKeyTiles * kVectors; }
    Vector<_Float16> * token_keys() const { return region + 2 * kImageKeyTiles * kVectors; }
    Vector<_Float16> * token_values() const { return token_keys() + kHeads * kVectors; }
};

// The output tokens' LayerNorm in place (a few rows: on this thread).
void normalize_tokens(DecoderRun & run, const float * gamma, const float * beta) {
    Tokens & t = run.t;
    for (int r = 0; r < t.count; r++) {
        Vector<float> x[1][kHidden / 32];
        Vector<float> * row = hvx::vectors(t.queries + r * kHidden);
        for (int i = 0; i < kHidden / 32; i++) x[0][i] = row[i];
        layer_norm::normalize<1, kHidden / 32>(x, hvx::vectors(gamma), hvx::vectors(beta), kNormEpsilon);
        for (int i = 0; i < kHidden / 32; i++) row[i] = x[0][i];
    }
}

// The tokens' keys and values (fp16 rows of `kWidth`, kDimensions per head) as one key block per head in VTCM.
template <int kDimensions, int kWidth>
void token_keys(const DecoderRun & run, const _Float16 * keys, const _Float16 * values, int count) {
    Words rows[32];
    for (int head = 0; head < kHeads; head++) {
        Vector<_Float16> * key = run.token_keys() + head * kVectors;
        token_rows<kDimensions, kWidth>(keys, count, head, rows);
        for (int line = 0; line < 16; line++) {
            key[line] = fp16_tile::lines_of_rows(hvx::reinterpret<_Float16>(rows[2 * line]),
                                                 hvx::reinterpret<_Float16>(rows[2 * line + 1]))
                            .low();
        }
        token_rows<kDimensions, kWidth>(values, count, head, rows);
        Vector<_Float16> tile[16];
        for (int line = 0; line < 16; line++) {
            tile[line] = fp16_tile::lines_of_rows(hvx::reinterpret<_Float16>(rows[2 * line]),
                                                  hvx::reinterpret<_Float16>(rows[2 * line + 1]))
                             .low();
        }
        fp16_tile::transpose_tile(tile, run.token_values() + head * kVectors);
    }
}

// The token-to-image attention of `layer`'s (or the final) query / output matrices on the image keys / values.
runtime::Status token_to_image(DecoderRun & run, const float * query, const float * output) {
    Tokens & t = run.t;
    add_rows(t.queries, t.pe, t.sum, t.count);
    runtime::Status status = multiply(run.session, linear(t.sum, kHidden, query, kInternal, t.q), t.count);
    if (!status) return status;
    to_f16_rows(t.q, t.q16, t.count * kInternal);
    const TokenArguments a{t.q16, t.o16, t.count, kTokens, run.image_keys(), run.image_values(), kKeyBlocks};
    status = TokenSchedule<kHeadDimensions, kInternal>::run(run.pipelines, a, kHeads);
    if (!status) return status;
    to_f32_rows(t.o16, t.attended, t.count * kInternal);
    return multiply(run.session, linear(t.attended, kInternal, output, kHidden, t.queries, true), t.count);
}

runtime::Status run_image_projections(DecoderRun & run, const uint8_t * keys, const uint8_t * values, bool queries) {
    const ImageArguments a{run.w.keys_pe16.get(), run.w.keys16.get(),       keys, values, run.image_keys(),
                           run.image_values(),    run.w.image_queries.get()};
    return queries ? ImageSchedule<true>::run(run.pipelines, a, kKeyBlocks)
                   : ImageSchedule<false>::run(run.pipelines, a, kKeyBlocks);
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
    token_keys<kHidden / kHeads, kHidden>(run, t.k16, t.v16, t.count);
    timer.lap(stat::kTokenMicroseconds);
    const TokenArguments self{t.q16, t.o16, t.count, t.count, run.token_keys(), run.token_values(), 1};
    status = TokenSchedule<kHidden / kHeads, kHidden>::run(run.pipelines, self, kHeads);
    if (!status) return status;
    timer.lap(stat::kAttentionMicroseconds);
    to_f32_rows(t.o16, t.attended, t.count * kHidden);
    status = multiply(session, linear(t.attended, kHidden, matrix(layer_part::kSelfOutput), kHidden, t.queries, !first),
                      t.count);
    if (!status) return status;
    normalize_tokens(run, matrix(layer_part::kNorm1Gamma), matrix(layer_part::kNorm1Beta));
    timer.lap(stat::kTokenMicroseconds);

    // the image tokens' projections (both cross-attentions read keys + key_pe; the token-to-image values read keys)
    status = run_image_projections(run, layer.part<uint8_t>(layer_part::kImageKeyQuery),
                                   layer.part<uint8_t>(layer_part::kImageValue), true);
    if (!status) return status;
    timer.lap(stat::kImageMicroseconds);

    status = token_to_image(run, matrix(layer_part::kTokenQuery), matrix(layer_part::kTokenOutput));
    if (!status) return status;
    normalize_tokens(run, matrix(layer_part::kNorm2Gamma), matrix(layer_part::kNorm2Beta));
    status = multiply(session, linear(t.queries, kHidden, matrix(layer_part::kFc1), kMlpHidden, t.hidden, false, true),
                      t.count);
    if (status) {
        status = multiply(session, linear(t.hidden, kMlpHidden, matrix(layer_part::kFc2), kHidden, t.queries, true),
                          t.count);
    }
    if (!status) return status;
    normalize_tokens(run, matrix(layer_part::kNorm3Gamma), matrix(layer_part::kNorm3Beta));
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
    token_keys<kHeadDimensions, kInternal>(run, t.k16, t.v16, t.count);
    timer.lap(stat::kTokenMicroseconds);
    const ImageToTokenArguments image{w.image_queries.get(),
                                      run.token_keys(),
                                      run.token_values(),
                                      t.count,
                                      layer.part<uint8_t>(layer_part::kImageOutput),
                                      w.keys.get(),
                                      w.keys16.get(),
                                      w.keys_pe16.get(),
                                      run.positions,
                                      matrix(layer_part::kNorm4Gamma),
                                      matrix(layer_part::kNorm4Beta)};
    status = ImageToTokenSchedule::run(run.pipelines, image, kKeyBlocks);
    timer.lap(stat::kAttentionMicroseconds);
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

    DecoderRun run{session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - kRegionBytes)),
                   session,
                   *w,
                   *t,
                   positions,
                   reinterpret_cast<Vector<_Float16> *>(session.vtcm() + session.vtcm_bytes() - kRegionBytes),
                   a.statistics};
    for (int l = 0; l < kDecoderLayers; l++) {
        status = run_layer(run, layers[l], l == 0);
        if (!status) return status;
    }
    runtime::StageTimer final_timer(a.statistics);
    status = run_image_projections(run, decoder->part<uint8_t>(decoder_part::kFinalKey),
                                   decoder->part<uint8_t>(decoder_part::kFinalValue), false);
    if (!status) return status;
    final_timer.lap(stat::kImageMicroseconds);
    status = token_to_image(run, decoder->part<float>(decoder_part::kFinalQuery),
                            decoder->part<float>(decoder_part::kFinalOutput));
    if (!status) return status;
    normalize_tokens(run, decoder->part<float>(decoder_part::kFinalNormGamma),
                     decoder->part<float>(decoder_part::kFinalNormBeta));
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
        UpscalingArguments up{w->keys16.get(),
                              decoder->part<uint8_t>(decoder_part::kUpscaling1),
                              features->feat_s1.get(),
                              w->normalized1.get(),
                              decoder->part<float>(decoder_part::kUpscalingNormGamma),
                              decoder->part<float>(decoder_part::kUpscalingNormBeta)};
        status = UpscalingSchedule<kHidden, 64, kGrid, 1, true>::run(session, up, kTokens / 32);
        if (!status) return status;
        up.input = w->normalized1.get();
        up.weights = decoder->part<uint8_t>(decoder_part::kUpscaling2);
        up.features = features->feat_s0.get();
        up.output = w->upscaled.get();
        status = UpscalingSchedule<64, kFeatS0Channels, kUpscaledGrid, 4, false>::run(
            session, up, kUpscaledGrid * kUpscaledGrid / 128);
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
