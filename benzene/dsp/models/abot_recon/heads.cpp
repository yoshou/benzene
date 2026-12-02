#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/state.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

namespace block_stat = protocol::block_stat;
namespace camera_part = protocol::abot_recon::camera_part;
namespace refiner_part = protocol::abot_recon::refiner_part;
namespace temporal_part = protocol::abot_recon::temporal_part;
namespace head_part = protocol::abot_recon::head_part;
namespace head_stat = protocol::abot_recon::head_stat;
namespace conv = kernels::convolution_fp16;
using protocol::abot_recon::kBlockReferences;
using protocol::abot_recon::kHeadBlocks;
using protocol::abot_recon::kPatchSize;
using protocol::abot_recon::kPointChannels;
using vector::Vector;

constexpr int kDescriptor = 512;
constexpr int kPair = 4 * kDescriptor;
constexpr int kRefinerHeads = 8;
constexpr int kRefinerHeadDimensions = kDescriptor / kRefinerHeads;
constexpr int kPixels = kPatchSize * kPatchSize;

int padded_columns(int channels) {
    return (channels * kPixels + 31) / 32 * 32;
}

runtime::Status run_head_decoder(runtime::Session & session, State & state, const int32_t * references, int width,
                                 int32_t * statistics) {
    vision_transformer::Workspace & w = state.blocks;
    const runtime::Result<LayerWeights> head = layer_in_model(session, references + kHeadBlocks * kBlockReferences);
    if (!head) return std::unexpected(head.error());
    runtime::StageTimer timer(statistics);
    {
        static_assert(kOutputWidth == 2 * kHidden);
        const runtime::Status status = vision_transformer::linear<kOutputWidth, kHidden, false>(
            session, w.row_scales.get(), state.output.get(), state.tokens,
            head->part<float>(head_part::kInputInverseScale),
            {head->part<uint8_t>(head_part::kInputWeights), head->part<float>(head_part::kInputScales)},
            head->part<float>(head_part::kInputBias), w.x.get());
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
        const auto * x = vector::vectors(w.x.get() + static_cast<size_t>(token) * kHidden);
        auto * row = vector::vectors(state.head_rows.get() + static_cast<size_t>(token) * kHidden);
        for (int k = 0; k < kHidden / 64; k++) row[k] = to_float16(x[2 * k], x[2 * k + 1]);
    }
    const _Float16 * rows = state.head_rows.get();
    const uint8_t * weights = head->part<uint8_t>(head_part::kOutputWeights);
    const runtime::Status status =
        width == kHidden
            ? fp16_maps::convolve<conv::Shape<kHidden, 1, 1, 1, kHidden, 4, false, true>, conv::ToRows<kHidden>>(
                  session, weights, rows, 1, state.tokens, 1, state.tokens, {state.head_output.get(), nullptr, nullptr})
            : fp16_maps::convolve<conv::Shape<kHidden, 1, 1, 1, kCameraWidth, 4, false, true>,
                                  conv::ToRows<kCameraWidth>>(session, weights, rows, 1, state.tokens, 1, state.tokens,
                                                              {state.head_output.get(), nullptr, nullptr});
    if (!status) return status;
    output_timer.lap(head_stat::kProjectionsMicroseconds);
    return {};
}

runtime::Status project_patches(runtime::Session & session, State & state, const int32_t * references, int channels) {
    const runtime::Result<LayerWeights> head = layer_in_model(session, references + kHeadBlocks * kBlockReferences);
    if (!head) return std::unexpected(head.error());
    const _Float16 * rows = state.head_output.get() + static_cast<size_t>(kRegisterTokens) * kHidden;
    const uint8_t * weights = head->part<uint8_t>(head_part::kPredictionWeights);
    constexpr int kPointColumns = (kPointChannels * kPixels + 31) / 32 * 32;
    constexpr int kConfidenceColumns = (kPixels + 31) / 32 * 32;
    return channels == kPointChannels
               ? fp16_maps::convolve<conv::Shape<kHidden, 1, 1, 1, kPointColumns, 4, false, true>,
                                     conv::ToF32Rows<kPointColumns>>(session, weights, rows, 1, state.patches, 1,
                                                                     state.patches, {state.prediction.get()})
               : fp16_maps::convolve<conv::Shape<kHidden, 1, 1, 1, kConfidenceColumns, 4, false, true>,
                                     conv::ToF32Rows<kConfidenceColumns>>(session, weights, rows, 1, state.patches, 1,
                                                                          state.patches, {state.prediction.get()});
}

struct PixelJob {
    const State * state;
    float * out;
    bool points;
};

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

struct LinearJob {
    const float * weights;
    const float * bias;
    const float * x;
    float * y;
    int in;
    int out;
    bool relu;
};

constexpr int kLinearRowsPerItem = 16;

void linear_rows(void * context, int item, int) {
    const auto * job = static_cast<const LinearJob *>(context);
    const auto * x = vector::vectors(job->x);
    const int vectors = job->in / 32;
    const int end = (item + 1) * kLinearRowsPerItem < job->out ? (item + 1) * kLinearRowsPerItem : job->out;
    for (int o = item * kLinearRowsPerItem; o < end; o++) {
        const auto * row = vector::vectors(job->weights + static_cast<size_t>(o) * job->in);
        Vector<float> first = Vector<float>::zero();
        Vector<float> second = Vector<float>::zero();
        for (int k = 0; k + 1 < vectors; k += 2) {
            first = first + row[k] * x[k];
            second = second + row[k + 1] * x[k + 1];
        }
        if (vectors % 2 != 0) first = first + row[vectors - 1] * x[vectors - 1];
        const float a = vector::horizontal_sum(first + second) + job->bias[o];
        job->y[o] = job->relu && a < 0.0f ? 0.0f : a;
    }
}

runtime::Status linear(runtime::Session & session, const float * weights, const float * bias, const float * x, int in,
                       int out, bool relu, float * y) {
    LinearJob job{weights, bias, x, y, in, out, relu};
    const int items = (out + kLinearRowsPerItem - 1) / kLinearRowsPerItem;
    return runtime::parallel_for(session, items < runtime::kHvxThreads ? items : runtime::kHvxThreads, items,
                                 linear_rows, &job);
}

void layer_norm(const float * x, const float * gamma, const float * beta, int n, float * y) {
    tile::layer_norm_row(vector::vectors(x), vector::vectors(y), vector::vectors(gamma), vector::vectors(beta), 1e-5f,
                         n / 32);
}

void pair_features(const float * a, const float * b, int n, float * out) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i];
        out[n + i] = b[i];
        out[2 * n + i] = b[i] - a[i];
        out[3 * n + i] = b[i] * a[i];
    }
}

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

struct RefinerJob {
    const float * tokens[2];
    int patches;
    const float * key_queries;
    const float * constants;
    float * scores;
    float * sums;
};

constexpr int kScoreTokensPerItem = 32;

void refiner_scores(void * context, int item, int) {
    const auto * job = static_cast<const RefinerJob *>(context);
    const int tokens = 2 * job->patches;
    const int end = (item + 1) * kScoreTokensPerItem < tokens ? (item + 1) * kScoreTokensPerItem : tokens;
    for (int j = item * kScoreTokensPerItem; j < end; j++) {
        const int role = j < job->patches ? 0 : 1;
        const auto * t =
            vector::vectors(job->tokens[role] + static_cast<size_t>(j - role * job->patches) * kDescriptor);
        for (int h = 0; h < kRefinerHeads; h++) {
            const auto * u = vector::vectors(job->key_queries + h * kDescriptor);
            Vector<float> first = Vector<float>::zero();
            Vector<float> second = Vector<float>::zero();
            for (int k = 0; k < kDescriptor / 32; k += 2) {
                first = first + u[k] * t[k];
                second = second + u[k + 1] * t[k + 1];
            }
            job->scores[h * tokens + j] =
                (vector::horizontal_sum(first + second) + job->constants[2 * h + role]) * 0.125f;
        }
    }
}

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
            first = first + vector::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
            second = second + vector::load(t + static_cast<size_t>(j + 1) * kDescriptor) * weights[j + 1];
        }
        if (j < job->patches) first = first + vector::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
    }
    vector::store(job->sums + h * kDescriptor + 32 * v, first + second);
}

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
        first = first + vector::load(column + static_cast<size_t>(j) * kCameraWidth);
        second = second + vector::load(column + static_cast<size_t>(j + 1) * kCameraWidth);
    }
    if (j < job->patches) first = first + vector::load(column + static_cast<size_t>(j) * kCameraWidth);
    vector::store(job->mean + 32 * item, (first + second) * (1.0f / static_cast<float>(job->patches)));
}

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

    alignas(128) float q[kDescriptor];
    status = linear(session, refiner.part<float>(refiner_part::kAttentionQueryWeights),
                    refiner.part<float>(refiner_part::kAttentionQueryBias), query, kDescriptor, kDescriptor, false, q);
    if (!status) return status;
    alignas(128) float key_queries[kRefinerHeads * kDescriptor];
    float constants[2 * kRefinerHeads];
    const float * keys = refiner.part<float>(refiner_part::kAttentionKeys);
    const float * key_bias = refiner.part<float>(refiner_part::kAttentionKeyBias);
    for (int h = 0; h < kRefinerHeads; h++) {
        auto * u = vector::vectors(key_queries + h * kDescriptor);
        for (int k = 0; k < kDescriptor / 32; k++) u[k] = Vector<float>::zero();
        for (int d = 0; d < kRefinerHeadDimensions; d++) {
            const int row = h * kRefinerHeadDimensions + d;
            const auto * key_row = vector::vectors(keys + static_cast<size_t>(row) * kDescriptor);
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
        const auto * sum = vector::vectors(sums + h * kDescriptor);
        for (int d = 0; d < kRefinerHeadDimensions; d++) {
            const int row = h * kRefinerHeadDimensions + d;
            const auto * value_row = vector::vectors(values + static_cast<size_t>(row) * kDescriptor);
            Vector<float> a = Vector<float>::zero();
            for (int k = 0; k < kDescriptor / 32; k++) a = a + value_row[k] * sum[k];
            heads_out[row] = vector::horizontal_sum(a) + role_weights[h][0] * value_bias[row] +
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
    const int fused_count = camera.frames;
    float * fused = camera.features[(fused_count - 1) % kRefinerTaps];
    status = norm_mlp(session, temporal, temporal_part::kFuseNormGamma, fuse_input, 2 * kDescriptor, fused);
    if (!status) return status;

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

}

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
        const vector::VectorPair<float> values = to_float32(vector::load(state->head_output.get() + i));
        vector::store(state->camera_tokens.get() + i, values.low());
        vector::store(state->camera_tokens.get() + i + 32, values.high());
    }
    const float * current_tokens = state->camera_tokens.get() + static_cast<size_t>(kRegisterTokens) * kCameraWidth;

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

}
