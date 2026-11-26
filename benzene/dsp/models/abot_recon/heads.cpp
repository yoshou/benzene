// ABot-Recon's heads on the DSP, on the last frame call's decoder output: the point and confidence decoders and heads,
// the camera decoder and the adjacent pose head.
//
// A head decoder (Pi3's TransformerDecoder): its input projection of the decoder's output, kHeadBlocks blocks (frame
// attention, 2D RoPE, no QK norm, no gate), its output projection (fp16 GEMM). The point head's projection gives per
// patch 14 x 14 pixels of (x, y, log z) (pixel shuffle), the depth z = exp(min(log z, 10)) and the point (x z, y z, z);
// the confidence head's the confidence logit.
//
// The adjacent pose head (the checkout's AdjacentPoseHead, fp32): per frame a descriptor (the mean of the frame
// descriptor MLP over the camera decoder's register tokens); for a frame after the first, the raw adjacent pose from
// the pair MLP on (previous, current, current - previous, current * previous), then the rotation refiner's residual
// rotation: its query (MLPs of the descriptors and of the frames' token means) attends over both frames' patch tokens,
// a gated depthwise convolution runs over its last kRefinerTaps fused features, and the corrected rotation is the raw
// one times exp of the residual. The attention runs on the frames' tokens t_j directly (camera_part: the frame
// projection folded into the keys and values), its single query needs no K / V rows of the 2 x patches tokens.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/reductions.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/gemm_fp16/gemm_fp16.h"
#include "dsp/kernels/gemm_w8a8/gemm_w8a8.h"
#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/state.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

namespace block_stat = protocol::block_stat;
namespace camera_part = protocol::abot_recon::camera_part;
namespace refiner_part = protocol::abot_recon::refiner_part;
namespace temporal_part = protocol::abot_recon::temporal_part;
namespace head_part = protocol::abot_recon::head_part;
namespace head_stat = protocol::abot_recon::head_stat;
namespace gemm = kernels::gemm_w8a8;
using hvx::Vector;
using protocol::abot_recon::kBlockReferences;
using protocol::abot_recon::kHeadBlocks;
using protocol::abot_recon::kPatchSize;
using protocol::abot_recon::kPointChannels;

constexpr int kDescriptor = 512;        // the pose head's hidden width
constexpr int kPair = 4 * kDescriptor;  // (previous, current, difference, product)
constexpr int kRefinerHeads = 8;
constexpr int kRefinerHeadDimensions = kDescriptor / kRefinerHeads;
constexpr int kPixels = kPatchSize * kPatchSize;

int padded_columns(int channels) {
    return (channels * kPixels + 31) / 32 * 32;
}

// --- head decoders

// The head decoder of `references` on the decoder's output: its output projection's rows in state.head_output
// [tokens][width] (fp16).
runtime::Status run_head_decoder(runtime::Session & session, State & state, const int32_t * references, int width,
                                 int32_t * statistics) {
    vision_transformer::Workspace & w = state.blocks;
    const runtime::Result<LayerWeights> head = layer_in_model(session, references + kHeadBlocks * kBlockReferences);
    if (!head) return std::unexpected(head.error());
    runtime::StageTimer timer(statistics);
    {
        gemm::Input input;
        input.form = gemm::InputForm::kRowsF16Scaled;
        input.rows_f16 = state.output.get();
        input.column_scale = head->part<float>(head_part::kInputInverseScale);
        input.row_stride = kOutputWidth;
        gemm::Output output;
        output.form = gemm::OutputForm::kRowsF32Activation;
        output.rows_f32 = w.x.get();
        output.bias = head->part<float>(head_part::kInputBias);
        const runtime::Status status =
            gemm::run(session, {.M = state.tokens,
                                .K = kOutputWidth,
                                .N = kHidden,
                                .weights = head->gemm(head_part::kInputWeights, head_part::kInputScales),
                                .input = input,
                                .output = output});
        if (!status) return status;
    }
    timer.lap(head_stat::kProjectionsMicroseconds);

    for (int block = 0; block < kHeadBlocks; block++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, references + block * kBlockReferences);
        if (!layer) return std::unexpected(layer.error());
        const runtime::Status status = run_block(session, state, *layer, {}, statistics);
        if (!status) return status;
    }

    runtime::StageTimer output_timer(statistics);
    for (int token = 0; token < state.tokens; token++) {
        const auto * x = hvx::vectors(w.x.get() + static_cast<size_t>(token) * kHidden);
        auto * row = hvx::vectors(state.head_rows.get() + static_cast<size_t>(token) * kHidden);
        for (int k = 0; k < kHidden / 64; k++) row[k] = to_float16(x[2 * k], x[2 * k + 1]);
    }
    kernels::gemm_fp16::Arguments projection;
    projection.input_rows = state.head_rows.get();
    projection.row_stride = kHidden;
    projection.weights = head->part<uint8_t>(head_part::kOutputWeights);
    projection.M = state.tokens;
    projection.K = kHidden;
    projection.N = width;
    projection.output_form = kernels::gemm_fp16::OutputForm::kRowsF16;
    projection.f16_groups[0] = state.head_output.get();
    projection.f16_group_width = width;
    projection.f16_row_stride = width;
    const runtime::Status status = kernels::gemm_fp16::run(session, projection);
    if (!status) return status;
    output_timer.lap(head_stat::kProjectionsMicroseconds);
    return {};
}

// --- the point and confidence heads

// The head's projection of the patch tokens (state.head_output's rows after the register tokens) into
// state.prediction [patches][padded_columns(channels)] (fp32 of the fp16 GEMM's values).
runtime::Status project_patches(runtime::Session & session, State & state, const int32_t * references, int channels) {
    const runtime::Result<LayerWeights> head = layer_in_model(session, references + kHeadBlocks * kBlockReferences);
    if (!head) return std::unexpected(head.error());
    kernels::gemm_fp16::Arguments projection;
    projection.input_rows = state.head_output.get() + static_cast<size_t>(kRegisterTokens) * kHidden;
    projection.row_stride = kHidden;
    projection.weights = head->part<uint8_t>(head_part::kPredictionWeights);
    projection.M = state.patches;
    projection.K = kHidden;
    projection.N = padded_columns(channels);
    projection.output_form = kernels::gemm_fp16::OutputForm::kRowsF32Activation;
    projection.rows_f32 = state.prediction.get();
    return kernels::gemm_fp16::run(session, projection);
}

struct PixelJob {
    const State * state;
    float * out;
    bool points;  // the point map (else the confidence)
};

// Patch row `patch_row`'s pixels: pixel (14 i + ky, 14 j + kx) of channel c is column c 196 + 14 ky + kx of patch
// (i, j) (the head's pixel shuffle).
void write_pixels(void * context, int patch_row, int) {
    const auto * job = static_cast<const PixelJob *>(context);
    const State & state = *job->state;
    const int width = state.patch_columns * kPatchSize;
    const int columns = padded_columns(job->points ? kPointChannels : 1);
    for (int j = 0; j < state.patch_columns; j++) {
        const float * patch =
            state.prediction.get() + static_cast<size_t>(patch_row * state.patch_columns + j) * columns;
        for (int ky = 0; ky < kPatchSize; ky++) {
            const size_t first = static_cast<size_t>(patch_row * kPatchSize + ky) * width + j * kPatchSize;
            for (int kx = 0; kx < kPatchSize; kx++) {
                const int pixel = ky * kPatchSize + kx;
                if (job->points) {
                    const float log_depth = patch[2 * kPixels + pixel];
                    const float z = expf(log_depth < 10.0f ? log_depth : 10.0f);
                    float * point = job->out + (first + kx) * kPointChannels;
                    point[0] = patch[pixel] * z;
                    point[1] = patch[kPixels + pixel] * z;
                    point[2] = z;
                } else {
                    job->out[first + kx] = 1.0f / (1.0f + expf(-patch[pixel]));
                }
            }
        }
    }
}

// --- the pose head's arithmetic (fp32)

struct LinearJob {
    const float * weights;  // [out][in], rows 128-byte aligned
    const float * bias;
    const float * x;  // [in], 128-byte aligned
    float * y;
    int in;
    int out;
    bool relu;
};

constexpr int kLinearRowsPerItem = 16;

void linear_rows(void * context, int item, int) {
    const auto * job = static_cast<const LinearJob *>(context);
    const auto * x = hvx::vectors(job->x);
    const int vectors = job->in / 32;
    const int end = (item + 1) * kLinearRowsPerItem < job->out ? (item + 1) * kLinearRowsPerItem : job->out;
    for (int o = item * kLinearRowsPerItem; o < end; o++) {
        const auto * row = hvx::vectors(job->weights + static_cast<size_t>(o) * job->in);
        Vector<float> first = Vector<float>::zero();
        Vector<float> second = Vector<float>::zero();
        for (int k = 0; k + 1 < vectors; k += 2) {
            first = first + row[k] * x[k];
            second = second + row[k + 1] * x[k + 1];
        }
        if (vectors % 2 != 0) first = first + row[vectors - 1] * x[vectors - 1];
        const float a = hvx::horizontal_sum(first + second) + job->bias[o];
        job->y[o] = job->relu && a < 0.0f ? 0.0f : a;
    }
}

// y = relu?(weights x + bias), in a multiple of 32.
runtime::Status linear(runtime::Session & session, const float * weights, const float * bias, const float * x, int in,
                       int out, bool relu, float * y) {
    LinearJob job{weights, bias, x, y, in, out, relu};
    const int items = (out + kLinearRowsPerItem - 1) / kLinearRowsPerItem;
    return runtime::parallel_for(session, items < runtime::kHvxThreads ? items : runtime::kHvxThreads, items,
                                 linear_rows, &job);
}

// LayerNorm (epsilon 1e-5) of x [n] into y.
void layer_norm(const float * x, const float * gamma, const float * beta, int n, float * y) {
    double sum = 0.0;
    double squares = 0.0;
    for (int i = 0; i < n; i++) {
        sum += x[i];
        squares += static_cast<double>(x[i]) * x[i];
    }
    const double mean = sum / n;
    const double variance = squares / n - mean * mean;
    const auto inverse = static_cast<float>(1.0 / sqrt((variance > 0.0 ? variance : 0.0) + 1e-5));
    const auto m = static_cast<float>(mean);
    for (int i = 0; i < n; i++) y[i] = (x[i] - m) * inverse * gamma[i] + beta[i];
}

// (a, b, b - a, b * a)
void pair_features(const float * a, const float * b, int n, float * out) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i];
        out[n + i] = b[i];
        out[2 * n + i] = b[i] - a[i];
        out[3 * n + i] = b[i] * a[i];
    }
}

// The MLP LayerNorm -> Linear -> ReLU -> Linear -> ReLU of x [in] into y [kDescriptor] (parts from `first`: norm
// gamma, beta, weights 1, bias 1, weights 2, bias 2).
runtime::Status norm_mlp(runtime::Session & session, const LayerWeights & head, int first, const float * x, int in,
                         float * y) {
    alignas(128) float normalized[kPair];
    alignas(128) float hidden[kDescriptor];
    layer_norm(x, head.part<float>(first), head.part<float>(first + 1), in, normalized);
    runtime::Status status = linear(session, head.part<float>(first + 2), head.part<float>(first + 3), normalized, in,
                                    kDescriptor, true, hidden);
    if (!status) return status;
    return linear(session, head.part<float>(first + 4), head.part<float>(first + 5), hidden, kDescriptor, kDescriptor,
                  true, y);
}

// --- the rotation refiner's attention

struct RefinerJob {
    const float * tokens[2];  // the previous (role 0) and the current frame's (role 1) patch tokens [patches][512]
    int patches;
    const float * key_queries;  // [heads][512]: K_h^T q_h
    const float * constants;    // [heads][2]: q_h . key_bias_r
    float * scores;             // [heads][2 patches]
    float * sums;               // [heads][512]: sum_j p_j t_j
};

constexpr int kScoreTokensPerItem = 32;

void refiner_scores(void * context, int item, int) {
    const auto * job = static_cast<const RefinerJob *>(context);
    const int tokens = 2 * job->patches;
    const int end = (item + 1) * kScoreTokensPerItem < tokens ? (item + 1) * kScoreTokensPerItem : tokens;
    for (int j = item * kScoreTokensPerItem; j < end; j++) {
        const int role = j < job->patches ? 0 : 1;
        const auto * t = hvx::vectors(job->tokens[role] + static_cast<size_t>(j - role * job->patches) * kDescriptor);
        for (int h = 0; h < kRefinerHeads; h++) {
            const auto * u = hvx::vectors(job->key_queries + h * kDescriptor);
            Vector<float> first = Vector<float>::zero();
            Vector<float> second = Vector<float>::zero();
            for (int k = 0; k < kDescriptor / 32; k += 2) {
                first = first + u[k] * t[k];
                second = second + u[k + 1] * t[k + 1];
            }
            job->scores[h * tokens + j] = (hvx::horizontal_sum(first + second) + job->constants[2 * h + role]) * 0.125f;
        }
    }
}

// sums[h][32 v ..] = sum_j p_hj t_j[32 v ..] for item (h, v)
void refiner_sums(void * context, int item, int) {
    const auto * job = static_cast<const RefinerJob *>(context);
    const int h = item / (kDescriptor / 32);
    const int v = item % (kDescriptor / 32);
    const int tokens = 2 * job->patches;
    const float * p = job->scores + h * tokens;
    Vector<float> first = Vector<float>::zero();
    Vector<float> second = Vector<float>::zero();
    for (int role = 0; role < 2; role++) {
        const float * t = job->tokens[role] + 32 * v;
        const float * weights = p + role * job->patches;
        int j = 0;
        for (; j + 1 < job->patches; j += 2) {
            first = first + hvx::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
            second = second + hvx::load(t + static_cast<size_t>(j + 1) * kDescriptor) * weights[j + 1];
        }
        if (j < job->patches) first = first + hvx::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
    }
    hvx::store(job->sums + h * kDescriptor + 32 * v, first + second);
}

// The mean of the patch tokens [patches][kCameraWidth] (f32 sums), 32 channels per item.
struct MeanJob {
    const float * tokens;
    int patches;
    float * mean;
};

void token_mean(void * context, int item, int) {
    const auto * job = static_cast<const MeanJob *>(context);
    Vector<float> first = Vector<float>::zero();
    Vector<float> second = Vector<float>::zero();
    const float * column = job->tokens + 32 * item;
    int j = 0;
    for (; j + 1 < job->patches; j += 2) {
        first = first + hvx::load(column + static_cast<size_t>(j) * kCameraWidth);
        second = second + hvx::load(column + static_cast<size_t>(j + 1) * kCameraWidth);
    }
    if (j < job->patches) first = first + hvx::load(column + static_cast<size_t>(j) * kCameraWidth);
    hvx::store(job->mean + 32 * item, (first + second) * (1.0f / static_cast<float>(job->patches)));
}

// R [3][3] of the rotation vector r (the checkout's _rotvec_to_mat).
void rotation_from_vector(const float * r, float * R) {
    constexpr float kEpsilon2 = 1e-16f;
    const float theta2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const float theta = sqrtf(theta2 > kEpsilon2 ? theta2 : kEpsilon2);
    const float theta4 = theta2 * theta2;
    const bool small = theta2 < kEpsilon2;
    const float a = small ? 1.0f - theta2 / 6.0f + theta4 / 120.0f : sinf(theta) / theta;
    const float b = small ? 0.5f - theta2 / 24.0f + theta4 / 720.0f : (1.0f - cosf(theta)) / (theta > 0 ? theta2 : 1);
    const float K[9] = {0, -r[2], r[1], r[2], 0, -r[0], -r[1], r[0], 0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float k2 = 0.0f;
            for (int m = 0; m < 3; m++) k2 += K[3 * i + m] * K[3 * m + j];
            R[3 * i + j] = (i == j ? 1.0f : 0.0f) + a * K[3 * i + j] + b * k2;
        }
    }
}

// R [3][3] of the quaternion (i, j, k, real) (the checkout's _quat_to_mat).
void rotation_from_quaternion(const float * q, float * R) {
    const float norm = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const float scale = 1.0f / (norm > 1e-8f ? norm : 1e-8f);
    const float i = q[0] * scale;
    const float j = q[1] * scale;
    const float k = q[2] * scale;
    const float real = q[3] * scale;
    const float squared = i * i + j * j + k * k + real * real;
    const float two_s = 2.0f / (squared > 1e-8f ? squared : 1e-8f);
    const float values[9] = {1 - two_s * (j * j + k * k), two_s * (i * j - k * real),  two_s * (i * k + j * real),
                             two_s * (i * j + k * real),  1 - two_s * (i * i + k * k), two_s * (j * k - i * real),
                             two_s * (i * k - j * real),  two_s * (j * k + i * real),  1 - two_s * (i * i + j * j)};
    memcpy(R, values, sizeof(values));
}

// The refiner's residual rotation vector [3] for the current frame (its fused feature into the state).
runtime::Status refiner_residual(runtime::Session & session, State & state, const LayerWeights & refiner,
                                 const LayerWeights & temporal, const float * pair, const float * current_tokens,
                                 const float * current_mean, float * residual) {
    CameraState & camera = state.camera;
    alignas(128) float descriptor_feature[kDescriptor];
    runtime::Status status =
        norm_mlp(session, refiner, refiner_part::kDescriptorNormGamma, pair, kPair, descriptor_feature);
    if (!status) return status;
    alignas(128) float frame_pair[kPair];
    pair_features(camera.previous_mean, current_mean, kCameraWidth, frame_pair);
    alignas(128) float query[kDescriptor];
    status = norm_mlp(session, refiner, refiner_part::kQueryNormGamma, frame_pair, kPair, query);
    if (!status) return status;

    // the attention of the query over the memory of both frames' tokens (the module docstring)
    alignas(128) float q[kDescriptor];
    status = linear(session, refiner.part<float>(refiner_part::kAttentionQueryWeights),
                    refiner.part<float>(refiner_part::kAttentionQueryBias), query, kDescriptor, kDescriptor, false, q);
    if (!status) return status;
    alignas(128) float key_queries[kRefinerHeads * kDescriptor];
    float constants[2 * kRefinerHeads];
    const float * keys = refiner.part<float>(refiner_part::kAttentionKeys);
    const float * key_bias = refiner.part<float>(refiner_part::kAttentionKeyBias);
    for (int h = 0; h < kRefinerHeads; h++) {
        auto * u = hvx::vectors(key_queries + h * kDescriptor);
        for (int k = 0; k < kDescriptor / 32; k++) u[k] = Vector<float>::zero();
        for (int d = 0; d < kRefinerHeadDimensions; d++) {
            const int row = h * kRefinerHeadDimensions + d;
            const auto * key_row = hvx::vectors(keys + static_cast<size_t>(row) * kDescriptor);
            for (int k = 0; k < kDescriptor / 32; k++) u[k] = u[k] + key_row[k] * q[row];
        }
        for (int role = 0; role < 2; role++) {
            float c = 0.0f;
            for (int d = 0; d < kRefinerHeadDimensions; d++) {
                const int row = h * kRefinerHeadDimensions + d;
                c += q[row] * key_bias[role * kDescriptor + row];
            }
            constants[2 * h + role] = c;
        }
    }
    const int patches = state.patches;
    const int tokens = 2 * patches;
    runtime::HeapArray<float> scores;
    if (!runtime::allocate(scores, static_cast<size_t>(kRefinerHeads) * tokens)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    alignas(128) float sums[kRefinerHeads * kDescriptor];
    RefinerJob job{{camera.previous_tokens.get(), current_tokens}, patches, key_queries, constants, scores.get(), sums};
    status = runtime::parallel_for(session, runtime::kHvxThreads,
                                   (tokens + kScoreTokensPerItem - 1) / kScoreTokensPerItem, refiner_scores, &job);
    if (!status) return status;
    float role_weights[kRefinerHeads][2];
    for (int h = 0; h < kRefinerHeads; h++) {
        float * p = scores.get() + static_cast<size_t>(h) * tokens;
        float maximum = p[0];
        for (int j = 1; j < tokens; j++) maximum = p[j] > maximum ? p[j] : maximum;
        double total = 0.0;
        for (int j = 0; j < tokens; j++) {
            p[j] = expf(p[j] - maximum);
            total += p[j];
        }
        const auto inverse = static_cast<float>(1.0 / total);
        double roles[2] = {0.0, 0.0};
        for (int j = 0; j < tokens; j++) {
            p[j] *= inverse;
            roles[j < patches ? 0 : 1] += p[j];
        }
        role_weights[h][0] = static_cast<float>(roles[0]);
        role_weights[h][1] = static_cast<float>(roles[1]);
    }
    status =
        runtime::parallel_for(session, runtime::kHvxThreads, kRefinerHeads * (kDescriptor / 32), refiner_sums, &job);
    if (!status) return status;
    alignas(128) float heads_out[kDescriptor];
    const float * values = refiner.part<float>(refiner_part::kAttentionValues);
    const float * value_bias = refiner.part<float>(refiner_part::kAttentionValueBias);
    for (int h = 0; h < kRefinerHeads; h++) {
        const auto * sum = hvx::vectors(sums + h * kDescriptor);
        for (int d = 0; d < kRefinerHeadDimensions; d++) {
            const int row = h * kRefinerHeadDimensions + d;
            const auto * value_row = hvx::vectors(values + static_cast<size_t>(row) * kDescriptor);
            Vector<float> a = Vector<float>::zero();
            for (int k = 0; k < kDescriptor / 32; k++) a = a + value_row[k] * sum[k];
            heads_out[row] = hvx::horizontal_sum(a) + role_weights[h][0] * value_bias[row] +
                             role_weights[h][1] * value_bias[kDescriptor + row];
        }
    }
    alignas(128) float attended[kDescriptor];
    status = linear(session, refiner.part<float>(refiner_part::kAttentionOutputWeights),
                    refiner.part<float>(refiner_part::kAttentionOutputBias), heads_out, kDescriptor, kDescriptor, false,
                    attended);
    if (!status) return status;
    alignas(128) float fuse_input[2 * kDescriptor];
    memcpy(fuse_input, descriptor_feature, sizeof(descriptor_feature));
    for (int i = 0; i < kDescriptor; i++) attended[i] += query[i];
    layer_norm(attended, refiner.part<float>(refiner_part::kFrameNormGamma),
               refiner.part<float>(refiner_part::kFrameNormBeta), kDescriptor, fuse_input + kDescriptor);
    // the fused features so far, this frame's included: one per frame after the stream's first (camera.frames: the
    // frames before this one)
    const int fused_count = camera.frames;
    float * fused = camera.features[(fused_count - 1) % kRefinerTaps];
    status = norm_mlp(session, temporal, temporal_part::kFuseNormGamma, fuse_input, 2 * kDescriptor, fused);
    if (!status) return status;

    // the gated depthwise convolution over the window of the last kRefinerTaps features (tap kRefinerTaps - 1: this
    // frame's; taps before the stream's first feature: zero, no age embedding)
    const float * age_embedding = temporal.part<float>(temporal_part::kAgeEmbedding);
    const float * convolution = temporal.part<float>(temporal_part::kConvolutionWeights);
    const float * gate = temporal.part<float>(temporal_part::kGateWeights);
    const float * convolution_bias = temporal.part<float>(temporal_part::kConvolutionBias);
    const float * gate_bias = temporal.part<float>(temporal_part::kGateBias);
    alignas(128) float hidden[kDescriptor];
    for (int c = 0; c < kDescriptor; c++) {
        float a = convolution_bias[c];
        float g = gate_bias[c];
        for (int tap = 0; tap < kRefinerTaps; tap++) {
            const int age = kRefinerTaps - 1 - tap;
            if (age >= fused_count) continue;
            const float value = camera.features[(fused_count - 1 - age) % kRefinerTaps][c] +
                                age_embedding[static_cast<size_t>(age) * kDescriptor + c];
            a += convolution[c * kRefinerTaps + tap] * value;
            g += gate[c * kRefinerTaps + tap] * value;
        }
        hidden[c] = a / (1.0f + expf(-g));
    }
    const float * out = temporal.part<float>(temporal_part::kResidualWeights);
    const float * out_bias = temporal.part<float>(temporal_part::kResidualBias);
    for (int i = 0; i < 3; i++) {
        float a = out_bias[i];
        for (int c = 0; c < kDescriptor; c++) a += out[i * kDescriptor + c] * hidden[c];
        residual[i] = protocol::abot_recon::kRefinerMaximumRadians * tanhf(a);
    }
    return {};
}

}  // namespace

runtime::Status run_point_head(runtime::Session & session, const PointHeadArguments & a) {
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    const int pixels = state->patches * kPixels;
    if (!state->output_ready || a.point_values != pixels * kPointChannels || a.confidence_values != pixels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    runtime::StageTimer call_timer(a.statistics);
    for (int head = 0; head < 2; head++) {
        const bool points = head == 0;
        const int32_t * references = points ? a.point : a.confidence;
        runtime::Status status = run_head_decoder(session, *state, references, kHidden, a.statistics);
        if (!status) return status;
        runtime::StageTimer timer(a.statistics);
        status = project_patches(session, *state, references, points ? kPointChannels : 1);
        if (!status) return status;
        PixelJob job{state, points ? a.points : a.confidence_out, points};
        status = runtime::parallel_for(session, runtime::kHvxThreads, state->patch_rows, write_pixels, &job);
        if (!status) return status;
        timer.lap(head_stat::kPredictionMicroseconds);
    }
    call_timer.lap(head_stat::kTotalMicroseconds);
    return {};
}

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & a) {
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    const int frame = state->frames_seen - 1;
    if (!state->output_ready || state->camera.frames != frame) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> head = layer_in_model(session, a.head);
    const runtime::Result<LayerWeights> refiner =
        layer_in_model(session, a.head + protocol::blob_references(camera_part::kCount));
    const runtime::Result<LayerWeights> temporal =
        layer_in_model(session, a.head + protocol::blob_references(camera_part::kCount) +
                                    protocol::blob_references(refiner_part::kCount));
    if (!head || !refiner || !temporal) return std::unexpected(runtime::Error::kBadParameter);
    runtime::StageTimer call_timer(a.statistics);
    runtime::Status status = run_head_decoder(session, *state, a.decoder, kCameraWidth, a.statistics);
    if (!status) return status;

    runtime::StageTimer timer(a.statistics);
    CameraState & camera = state->camera;
    const size_t token_values = static_cast<size_t>(state->tokens) * kCameraWidth;
    for (size_t i = 0; i < token_values; i += 64) {
        const hvx::VectorPair<float> values = to_float32(hvx::load(state->head_output.get() + i));
        hvx::store(state->camera_tokens.get() + i, values.low());
        hvx::store(state->camera_tokens.get() + i + 32, values.high());
    }
    const float * current_tokens = state->camera_tokens.get() + static_cast<size_t>(kRegisterTokens) * kCameraWidth;

    // the descriptor: the frame descriptor MLP's mean over the register tokens
    alignas(128) float descriptor[kDescriptor] = {};
    for (int token = 0; token < kRegisterTokens; token++) {
        alignas(128) float described[kDescriptor];
        status =
            norm_mlp(session, *head, camera_part::kDescriptorNormGamma,
                     state->camera_tokens.get() + static_cast<size_t>(token) * kCameraWidth, kCameraWidth, described);
        if (!status) return status;
        for (int i = 0; i < kDescriptor; i++) descriptor[i] += described[i];
    }
    for (int i = 0; i < kDescriptor; i++) descriptor[i] /= static_cast<float>(kRegisterTokens);
    alignas(128) float mean[kCameraWidth];
    MeanJob mean_job{current_tokens, state->patches, mean};
    status = runtime::parallel_for(session, runtime::kHvxThreads, kCameraWidth / 32, token_mean, &mean_job);
    if (!status) return status;

    float pose[protocol::abot_recon::kPoseValues] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    if (camera.frames > 0) {
        alignas(128) float pair[kPair];
        pair_features(camera.previous_descriptor, descriptor, kDescriptor, pair);
        alignas(128) float pair_hidden[kDescriptor];
        alignas(128) float hidden[kDescriptor];
        status = linear(session, head->part<float>(camera_part::kPairWeights1),
                        head->part<float>(camera_part::kPairBias1), pair, kPair, kDescriptor, true, pair_hidden);
        if (!status) return status;
        status =
            linear(session, head->part<float>(camera_part::kPairWeights2), head->part<float>(camera_part::kPairBias2),
                   pair_hidden, kDescriptor, kDescriptor, true, hidden);
        if (!status) return status;
        float translation[3];
        float quaternion[4];
        for (int i = 0; i < 3; i++) {
            float t = head->part<float>(camera_part::kTranslationBias)[i];
            for (int c = 0; c < kDescriptor; c++) {
                t += head->part<float>(camera_part::kTranslationWeights)[i * kDescriptor + c] * hidden[c];
            }
            translation[i] = t;
        }
        for (int i = 0; i < 4; i++) {
            float q = head->part<float>(camera_part::kQuaternionBias)[i];
            for (int c = 0; c < kDescriptor; c++) {
                q += head->part<float>(camera_part::kQuaternionWeights)[i * kDescriptor + c] * hidden[c];
            }
            quaternion[i] = q;
        }
        float residual[3];
        status = refiner_residual(session, *state, *refiner, *temporal, pair, current_tokens, mean, residual);
        if (!status) return status;
        float raw[9];
        float correction[9];
        rotation_from_quaternion(quaternion, raw);
        rotation_from_vector(residual, correction);
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float r = 0.0f;
                for (int m = 0; m < 3; m++) r += raw[3 * i + m] * correction[3 * m + j];
                pose[4 * i + j] = r;
            }
            pose[4 * i + 3] = translation[i];
        }
    }
    camera.frames++;
    memcpy(a.pose, pose, sizeof(pose));
    memcpy(camera.previous_descriptor, descriptor, sizeof(descriptor));
    memcpy(camera.previous_mean, mean, sizeof(mean));
    memcpy(camera.previous_tokens.get(), current_tokens,
           static_cast<size_t>(state->patches) * kCameraWidth * sizeof(float));
    timer.lap(head_stat::kPredictionMicroseconds);
    call_timer.lap(head_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::abot_recon
