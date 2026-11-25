#include "dsp/models/shared/camera_head.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/gemm_w8a8/gemm_w8a8.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "benzene/protocol.h"

namespace benzene::models::camera_head {
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace camera_part = protocol::camera_head::camera_part;
namespace camera_stat = protocol::camera_head::stat;
namespace gemm = kernels::gemm_w8a8;
using gemm::Activation;
using gemm::OutputForm;
using protocol::camera_head::kHidden;
using protocol::camera_head::kPoseValues;

constexpr int kMlpHidden = 8192;
constexpr int kHeads = 16;
constexpr int kHeadDimensions = 128;
constexpr int kTrunkBlocks = protocol::camera_head::kTrunkBlocks;
constexpr int kTrunkBlockReferences = protocol::blob_references(block_part::kCount);
constexpr int kBranchHidden = 1024;

struct Workspace {
    int tokens;
    int groups;
    int group_tokens;
    bool first_window_mask;
    runtime::HeapArray<float> normalized_tokens;
    runtime::HeapArray<float> x;
    runtime::HeapArray<float> hidden;
    runtime::HeapArray<float> qkv;
    runtime::HeapArray<float> attention;
    runtime::HeapArray<float> modulation;
    runtime::HeapArray<float> scratch;
    runtime::HeapArray<float> embedding;
};

void layer_norm(float * y, const float * x, int n, const float * gamma, const float * beta, float epsilon) {
    double sum = 0;
    double square = 0;
    for (int i = 0; i < n; i++) {
        sum += x[i];
        square += static_cast<double>(x[i]) * x[i];
    }

    const double mean = sum / n;
    const double variance = square / n - mean * mean;
    const auto m = static_cast<float>(mean);
    const float r = 1.0f / sqrtf(static_cast<float>(variance > 0 ? variance : 0) + epsilon);
    for (int i = 0; i < n; i++) y[i] = (x[i] - m) * r * (gamma ? gamma[i] : 1.0f) + (beta ? beta[i] : 0.0f);
}

void layer_norm_rows(float * y, const float * x, int rows, const float * gamma, const float * beta, float epsilon) {
    for (int s = 0; s < rows; s++) {
        layer_norm(y + static_cast<size_t>(s) * kHidden, x + static_cast<size_t>(s) * kHidden, kHidden, gamma, beta,
                   epsilon);
    }
}

runtime::Status run_w8a8(runtime::Session & session, OutputForm form, Activation activation, const float * x, int M,
                         int K, int N, const gemm::Weights & weights, const float * bias,
                         const float * output_column_scale, float * y) {
    gemm::Arguments call{.M = M, .K = K, .N = N, .weights = weights};
    call.input.form = gemm::InputForm::kRowsF32;
    call.input.rows_f32 = x;
    call.output.form = form;
    call.output.activation = activation;
    call.output.rows_f32 = y;
    call.output.bias = bias;
    call.output.column_scale = output_column_scale;
    return gemm::run(session, call);
}

// The keys 0 .. n - 1 of its group that query q of group g sees: all, or with the first window's mask 0 .. g for
// q <= g, else key 0 alone.
inline int visible_keys(int group_tokens, bool first_window_mask, int group, int q) {
    if (!first_window_mask) return group_tokens;
    return q <= group ? group + 1 : 1;
}

runtime::Status run_trunk_block(runtime::Session & session, const LayerWeights & layer, Workspace * w) {
    const int tokens = w->tokens;

    layer_norm_rows(w->scratch.get(), w->x.get(), tokens, layer.part<float>(block_part::kNorm1Gamma),
                    layer.part<float>(block_part::kNorm1Beta), 1e-5f);
    runtime::Status status =
        run_w8a8(session, OutputForm::kRowsF32Activation, Activation::kNone, w->scratch.get(), tokens, kHidden,
                 3 * kHidden, layer.gemm(block_part::kQkvWeights, block_part::kQkvScales),
                 layer.part<float>(block_part::kQkvBias), nullptr, w->qkv.get());
    if (!status) return status;

    const auto * inverse_output_scale = layer.part<float>(block_part::kOutputInverseScale);
    const int groups = w->groups;
    const int group_tokens = w->group_tokens;
    const bool first_window_mask = w->first_window_mask;
    const float * qkv = w->qkv.get();
    float * attention = w->attention.get();
    for (int head = 0; head < kHeads; head++) {
        for (int group = 0; group < groups; group++) {
            const int first = group * group_tokens;
            for (int q = 0; q < group_tokens; q++) {
                const int i = first + q;
                const int keys = visible_keys(group_tokens, first_window_mask, group, q);
                const float * query = qkv + static_cast<size_t>(i) * 3 * kHidden + head * kHeadDimensions;
                float probabilities[kMaximumTokens];
                float maximum = -INFINITY;
                float sum = 0.0f;

                for (int k = 0; k < keys; k++) {
                    const float * key =
                        qkv + static_cast<size_t>(first + k) * 3 * kHidden + kHidden + head * kHeadDimensions;
                    float dot = 0.0f;
                    for (int e = 0; e < kHeadDimensions; e++) dot += query[e] * key[e];
                    probabilities[k] = dot * 0.08838834764831845f;  // 1 / sqrt(128)
                    maximum = probabilities[k] > maximum ? probabilities[k] : maximum;
                }

                for (int k = 0; k < keys; k++) {
                    probabilities[k] = expf(probabilities[k] - maximum);
                    sum += probabilities[k];
                }

                float * out = attention + static_cast<size_t>(i) * kHidden + head * kHeadDimensions;
                for (int e = 0; e < kHeadDimensions; e++) {
                    float accumulator = 0.0f;
                    for (int k = 0; k < keys; k++) {
                        accumulator += probabilities[k] * qkv[static_cast<size_t>(first + k) * 3 * kHidden +
                                                              2 * kHidden + head * kHeadDimensions + e];
                    }
                    out[e] = accumulator / sum * inverse_output_scale[head * kHeadDimensions + e];
                }
            }
        }
    }

    status = run_w8a8(session, OutputForm::kRowsF32Accumulate, Activation::kNone, w->attention.get(), tokens, kHidden,
                      kHidden, layer.gemm(block_part::kOutputWeights, block_part::kOutputScales),
                      layer.part<float>(block_part::kOutputBias), nullptr, w->x.get());
    if (!status) return status;

    layer_norm_rows(w->scratch.get(), w->x.get(), tokens, layer.part<float>(block_part::kNorm2Gamma),
                    layer.part<float>(block_part::kNorm2Beta), 1e-5f);
    status = run_w8a8(session, OutputForm::kRowsF32Activation, Activation::kGeluErf, w->scratch.get(), tokens, kHidden,
                      kMlpHidden, layer.gemm(block_part::kFc1Weights, block_part::kFc1Scales),
                      layer.part<float>(block_part::kFc1Bias), layer.part<float>(block_part::kFc2InverseScale),
                      w->hidden.get());
    if (!status) return status;
    return run_w8a8(session, OutputForm::kRowsF32Accumulate, Activation::kNone, w->hidden.get(), tokens, kMlpHidden,
                    kHidden, layer.gemm(block_part::kFc2Weights, block_part::kFc2Scales),
                    layer.part<float>(block_part::kFc2Bias), nullptr, w->x.get());
}

runtime::Status run_head(runtime::Session & session, const LayerWeights blocks[kTrunkBlocks], const LayerWeights & head,
                         Workspace & w, const float * tokens, float * pose) {
    const int count = w.tokens;
    const auto * embed_weights = head.part<float>(camera_part::kPoseEmbedWeights);
    const auto * embed_bias = head.part<float>(camera_part::kPoseEmbedBias);
    const auto * modulation_inverse = head.part<float>(camera_part::kModulationInverseScale);
    const auto * branch2_weights = head.part<float>(camera_part::kPoseBranch2Weights);
    const auto * branch2_bias = head.part<float>(camera_part::kPoseBranch2Bias);
    float prediction[kMaximumTokens][kPoseValues];
    layer_norm_rows(w.normalized_tokens.get(), tokens, count, head.part<float>(camera_part::kTokenNormGamma),
                    head.part<float>(camera_part::kTokenNormBeta), 1e-5f);

    for (int iteration = 0; iteration < protocol::camera_head::kIterations; iteration++) {
        for (int s = 0; s < count; s++) {
            const float * previous = iteration == 0 ? head.part<float>(camera_part::kEmptyPoseTokens) : prediction[s];
            float * e = w.embedding.get() + static_cast<size_t>(s) * kHidden;
            for (int i = 0; i < kHidden; i++) {
                float a = embed_bias[i];
                for (int k = 0; k < kPoseValues; k++) a += embed_weights[i * kPoseValues + k] * previous[k];
                e[i] = a / (1.0f + expf(-a)) * modulation_inverse[i];
            }
        }
        runtime::Status status =
            run_w8a8(session, OutputForm::kRowsF32Activation, Activation::kNone, w.embedding.get(), count, kHidden,
                     3 * kHidden, head.gemm(camera_part::kModulationWeights, camera_part::kModulationScales),
                     head.part<float>(camera_part::kModulationBias), nullptr, w.modulation.get());
        if (!status) return status;

        for (int s = 0; s < count; s++) {  // x = gate * (LN(pt) * (1 + scale) + shift) + pt
            const float * m = w.modulation.get() + static_cast<size_t>(s) * 3 * kHidden;
            const float * pt = w.normalized_tokens.get() + static_cast<size_t>(s) * kHidden;
            float * x = w.x.get() + static_cast<size_t>(s) * kHidden;
            float * t = w.scratch.get() + static_cast<size_t>(s) * kHidden;
            layer_norm(t, pt, kHidden, nullptr, nullptr, 1e-6f);
            for (int i = 0; i < kHidden; i++)
                x[i] = m[2 * kHidden + i] * (t[i] * (1.0f + m[kHidden + i]) + m[i]) + pt[i];
        }

        for (int block = 0; block < kTrunkBlocks; block++) {
            status = run_trunk_block(session, blocks[block], &w);
            if (!status) return status;
        }

        layer_norm_rows(w.scratch.get(), w.x.get(), count, head.part<float>(camera_part::kTrunkNormGamma),
                        head.part<float>(camera_part::kTrunkNormBeta), 1e-5f);
        status =
            run_w8a8(session, OutputForm::kRowsF32Activation, Activation::kGeluErf, w.scratch.get(), count, kHidden,
                     kBranchHidden, head.gemm(camera_part::kPoseBranch1Weights, camera_part::kPoseBranch1Scales),
                     head.part<float>(camera_part::kPoseBranch1Bias), nullptr, w.hidden.get());
        if (!status) return status;

        for (int s = 0; s < count; s++) {
            const float * h = w.hidden.get() + static_cast<size_t>(s) * kBranchHidden;
            for (int k = 0; k < kPoseValues; k++) {
                float a = branch2_bias[k];
                for (int i = 0; i < kBranchHidden; i++) a += branch2_weights[k * kBranchHidden + i] * h[i];
                prediction[s][k] = iteration == 0 ? a : prediction[s][k] + a;
            }
            float * out = pose + (static_cast<size_t>(iteration) * count + s) * kPoseValues;
            for (int k = 0; k < kPoseValues; k++)
                out[k] = (k >= 7 && prediction[s][k] < 0.0f) ? 0.0f : prediction[s][k];  // FoV: relu
        }
    }
    return {};
}

}  // namespace

runtime::Status run(runtime::Session & session, const Arguments & a) {
    const int count = a.groups * a.group_tokens;
    if (a.references == nullptr || a.tokens == nullptr || a.pose == nullptr || a.groups < 1 || a.group_tokens < 1 ||
        count > kMaximumTokens) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights blocks[kTrunkBlocks];
    for (int b = 0; b < kTrunkBlocks; b++) {
        const runtime::Result<LayerWeights> block = layer_in_model(session, a.references + b * kTrunkBlockReferences);
        if (!block) return std::unexpected(block.error());
        blocks[b] = *block;
    }
    const runtime::Result<LayerWeights> head =
        layer_in_model(session, a.references + kTrunkBlocks * kTrunkBlockReferences);
    if (!head) return std::unexpected(head.error());

    runtime::StageTimer timer(a.statistics);
    Workspace w{};
    w.tokens = count;
    w.groups = a.groups;
    w.group_tokens = a.group_tokens;
    w.first_window_mask = a.first_window_mask;
    const auto rows = static_cast<size_t>(count);
    w.normalized_tokens = runtime::allocate_array<float>(rows * kHidden);
    w.x = runtime::allocate_array<float>(rows * kHidden);
    w.scratch = runtime::allocate_array<float>(rows * kHidden);
    w.attention = runtime::allocate_array<float>(rows * kHidden);
    w.embedding = runtime::allocate_array<float>(rows * kHidden);
    w.hidden = runtime::allocate_array<float>(rows * kMlpHidden);
    w.qkv = runtime::allocate_array<float>(rows * 3 * kHidden);
    w.modulation = runtime::allocate_array<float>(rows * 3 * kHidden);
    if (!w.normalized_tokens || !w.x || !w.scratch || !w.attention || !w.embedding || !w.hidden || !w.qkv ||
        !w.modulation) {
        return std::unexpected(runtime::Error::kNoMemory);
    }

    const runtime::Status ran = run_head(session, blocks, *head, w, a.tokens, a.pose);
    if (!ran) return ran;
    timer.lap(camera_stat::kMicroseconds);
    return {};
}

}  // namespace benzene::models::camera_head
