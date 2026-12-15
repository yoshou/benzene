#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/head_decoder.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

namespace camera_part = protocol::abot_recon::camera_part;
namespace refiner_part = protocol::abot_recon::refiner_part;
namespace temporal_part = protocol::abot_recon::temporal_part;
using vector::Vector;

constexpr int kPair = 4 * kDescriptor;
constexpr int kRefinerHeads = 8;
constexpr int kRefinerHeadDimensions = kDescriptor / kRefinerHeads;
constexpr int kDenseItemRows = 16;
constexpr int kScoreItemTokens = 32;

struct CameraValues : HeadValues {
    LayerWeights camera;
    LayerWeights refiner;
    LayerWeights temporal;
    CameraState * state;
    float * pose;
};

template <class... Edges>
using Camera = schedule::Placed<CameraValues, Edges...>;

struct CameraLayout {
    static constexpr CameraValues planned() {
        CameraValues a{};
        static_cast<vt::Geometry &>(a) = head_geometry(kPlannedPatchRows, kPlannedPatchColumns);
        return a;
    }
};

struct CameraTokens : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.tokens) * kCameraWidth * sizeof(float);
    }
};

struct NormalizedInput : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kPair;
};
struct MlpHidden : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Described : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Descriptor : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct TokenMean : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kCameraWidth;
};
struct Pose : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = protocol::abot_recon::kPoseValues;
};
struct PairFeatures : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kPair;
};
struct PoseHidden : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct DescriptorFeature : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct FramePair : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kPair;
};
struct Query : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct QueryProjection : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct KeyQueries : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kRefinerHeads) * kDescriptor;
};
struct ScoreConstants : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 2 * kRefinerHeads;
};
struct Scores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(kRefinerHeads) * 2 * g.patch_rows * g.patch_columns * sizeof(float);
    }
};
struct RoleWeights : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 2 * kRefinerHeads;
};
struct WeightedSums : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kRefinerHeads) * kDescriptor;
};
struct HeadOutputs : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Attended : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct FuseInput : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 2 * kDescriptor;
};
struct Fused : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kDescriptor;
};
struct Residual : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 3;
};

using FloatUses = Camera<Reads<HeadOutputRows<kCameraWidth>>, Writes<CameraTokens>>;

struct FloatRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CameraValues & a) { return (a.tokens + kRowItemTokens - 1) / kRowItemTokens; }

    static void run(const FloatUses & a, schedule::Unit unit) {
        const int first = unit.index * kRowItemTokens;
        const int end = first + kRowItemTokens < a.tokens ? first + kRowItemTokens : a.tokens;
        const _Float16 * rows = a.read<HeadOutputRows<kCameraWidth>>();
        float * out = a.write<CameraTokens>();
        for (size_t i = static_cast<size_t>(first) * kCameraWidth; i < static_cast<size_t>(end) * kCameraWidth;
             i += 64) {
            const vector::VectorPair<float> values = to_float32(vector::load(rows + i));
            vector::store(out + i, values.low());
            vector::store(out + i + 32, values.high());
        }
    }
};

using FloatSchedule = schedule::WorkerPipeline<FloatUses, FloatRows>;

struct DenseValues {
    const float * weights;
    const float * bias;
    int in;
    int out;
    bool relu;
};

struct DenseInput {
    using Element = float;
};

struct DenseOutput {
    using Element = float;
};

using DenseUses = schedule::Placed<DenseValues, Reads<DenseInput>, Writes<DenseOutput>>;

struct DenseRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const DenseValues & a) { return (a.out + kDenseItemRows - 1) / kDenseItemRows; }

    static void run(const DenseUses & a, schedule::Unit unit) {
        const auto * x = vector::vectors(a.read<DenseInput>());
        float * y = a.write<DenseOutput>();
        const int vectors = a.in / 32;
        const int end = (unit.index + 1) * kDenseItemRows < a.out ? (unit.index + 1) * kDenseItemRows : a.out;
        for (int o = unit.index * kDenseItemRows; o < end; o++) {
            const auto * row = vector::vectors(a.weights + static_cast<size_t>(o) * a.in);
            Vector<float> first = Vector<float>::zero();
            Vector<float> second = Vector<float>::zero();
            for (int k = 0; k + 1 < vectors; k += 2) {
                first = first + row[k] * x[k];
                second = second + row[k + 1] * x[k + 1];
            }
            if (vectors % 2 != 0) first = first + row[vectors - 1] * x[vectors - 1];
            const float sum = vector::horizontal_sum(first + second) + a.bias[o];
            y[o] = a.relu && sum < 0.0f ? 0.0f : sum;
        }
    }
};

using DenseSchedule = schedule::WorkerPipeline<DenseUses, DenseRows>;

struct CameraWeights {
    static const LayerWeights & layer(const CameraValues & a) { return a.camera; }
};
struct RefinerWeights {
    static const LayerWeights & layer(const CameraValues & a) { return a.refiner; }
};
struct TemporalWeights {
    static const LayerWeights & layer(const CameraValues & a) { return a.temporal; }
};

template <class W, int kWeights, int kBias, int kIn, int kOut, bool kRelu>
struct DenseOf {
    static DenseValues of(const CameraValues & a) {
        const LayerWeights & layer = W::layer(a);
        return {layer.part<float>(kWeights), layer.part<float>(kBias), kIn, kOut, kRelu};
    }
};

template <class W, int kWeights, int kBias, class In, class Out, int kIn, int kOut, bool kRelu>
using DenseEntry = schedule::Bound<DenseSchedule, DenseOf<W, kWeights, kBias, kIn, kOut, kRelu>, In, Out>;

template <class W, int kFirst>
void normalize_input(const CameraValues & values, const float * x, int n, float * y) {
    const LayerWeights & layer = W::layer(values);
    tile::layer_norm_row(vector::vectors(x), vector::vectors(y), vector::vectors(layer.part<float>(kFirst)),
                         vector::vectors(layer.part<float>(kFirst + 1)), 1e-5f, n / 32);
}

template <class W, int kFirst, class In, int kIn>
struct Normalize {
    static void run(const Camera<Reads<In>, Writes<NormalizedInput>> & a) {
        normalize_input<W, kFirst>(a, a.template read<In>(), kIn, a.template write<NormalizedInput>());
    }
};

template <class W, int kFirst, class Out, int kIn>
using MlpRows =
    schedule::Sequence<DenseEntry<W, kFirst + 2, kFirst + 3, NormalizedInput, MlpHidden, kIn, kDescriptor, true>,
                       DenseEntry<W, kFirst + 4, kFirst + 5, MlpHidden, Out, kDescriptor, kDescriptor, true>>;

template <class W, int kFirst, class In, class Out, int kIn>
using NormMlpEntries =
    schedule::Sequence<schedule::Serial<Normalize<W, kFirst, In, kIn>>, MlpRows<W, kFirst, Out, kIn>>;

struct ClearDescriptor {
    static void run(const Camera<Writes<Descriptor>> & a) {
        memset(a.write<Descriptor>(), 0, kDescriptor * sizeof(float));
    }
};

struct RegisterValues : CameraValues {
    int token;
};

struct Registers {
    static constexpr int count(const CameraValues &) { return kRegisterTokens; }
};

struct RegisterOf {
    static RegisterValues of(const CameraValues & a, int token) { return {a, token}; }
};

struct NormalizeRegister {
    static void run(
        const schedule::Placed<RegisterValues, Reads<CameraTokens>, Writes<NormalizedInput>> & a) {
        const RegisterValues & values = a;
        normalize_input<CameraWeights, camera_part::kDescriptorNormGamma>(
            values, a.read<CameraTokens>() + static_cast<size_t>(values.token) * kCameraWidth, kCameraWidth,
            a.write<NormalizedInput>());
    }
};

struct AddDescribed {
    static void run(const Camera<Reads<Described>, Updates<Descriptor>> & a) {
        const float * described = a.read<Described>();
        float * descriptor = a.write<Descriptor>();
        for (int i = 0; i < kDescriptor; i++) descriptor[i] += described[i];
    }
};

struct AverageDescriptor {
    static void run(const Camera<Updates<Descriptor>> & a) {
        float * descriptor = a.write<Descriptor>();
        for (int i = 0; i < kDescriptor; i++) descriptor[i] /= static_cast<float>(kRegisterTokens);
    }
};

using MeanUses = Camera<Reads<CameraTokens>, Writes<TokenMean>>;

struct ColumnMeans {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const MeanUses & a, schedule::Unit unit) {
        const int patches = a.patch_rows * a.patch_columns;
        Vector<float> first = Vector<float>::zero();
        Vector<float> second = Vector<float>::zero();
        const float * column =
            a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth + 32 * unit.index;
        int j = 0;
        for (; j + 1 < patches; j += 2) {
            first = first + vector::load(column + static_cast<size_t>(j) * kCameraWidth);
            second = second + vector::load(column + static_cast<size_t>(j + 1) * kCameraWidth);
        }
        if (j < patches) first = first + vector::load(column + static_cast<size_t>(j) * kCameraWidth);
        vector::store(a.write<TokenMean>() + 32 * unit.index, (first + second) * (1.0f / static_cast<float>(patches)));
    }
};

using MeanSchedule = schedule::WorkerPipeline<MeanUses, ColumnMeans, schedule::FixedUnits<kCameraWidth / 32>>;

void pair_features(const float * a, const float * b, int n, float * out) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i];
        out[n + i] = b[i];
        out[2 * n + i] = b[i] - a[i];
        out[3 * n + i] = b[i] * a[i];
    }
}

struct Seen {
    static bool usable(const CameraValues & a) { return a.state->frames > 0; }
};

struct IdentityPose {
    static void run(const Camera<Writes<Pose>> & a) {
        constexpr float kIdentity[protocol::abot_recon::kPoseValues] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        memcpy(a.write<Pose>(), kIdentity, sizeof(kIdentity));
    }
};

struct DescriptorPairs {
    static void run(const Camera<Reads<Descriptor>, Writes<PairFeatures>> & a) {
        const CameraValues & values = a;
        pair_features(values.state->previous_descriptor, a.read<Descriptor>(), kDescriptor, a.write<PairFeatures>());
    }
};

struct MeanPairs {
    static void run(const Camera<Reads<TokenMean>, Writes<FramePair>> & a) {
        const CameraValues & values = a;
        pair_features(values.state->previous_mean, a.read<TokenMean>(), kCameraWidth, a.write<FramePair>());
    }
};

struct KeyQueryRows {
    static void run(const Camera<Reads<QueryProjection>, Writes<KeyQueries>, Writes<ScoreConstants>> & a) {
        const CameraValues & values = a;
        const float * q = a.read<QueryProjection>();
        float * key_queries = a.write<KeyQueries>();
        float * constants = a.write<ScoreConstants>();
        const float * keys = values.refiner.part<float>(refiner_part::kAttentionKeys);
        const float * key_bias = values.refiner.part<float>(refiner_part::kAttentionKeyBias);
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
    }
};

using ScoreUses = Camera<Reads<CameraTokens>, Reads<KeyQueries>, Reads<ScoreConstants>, Writes<Scores>>;

struct TokenScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CameraValues & a) {
        return (2 * a.patch_rows * a.patch_columns + kScoreItemTokens - 1) / kScoreItemTokens;
    }

    static void run(const ScoreUses & a, schedule::Unit unit) {
        const int patches = a.patch_rows * a.patch_columns;
        const int tokens = 2 * patches;
        const float * role_tokens[2] = {a.state->previous_tokens.get(),
                                        a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth};
        const float * key_queries = a.read<KeyQueries>();
        const float * constants = a.read<ScoreConstants>();
        float * scores = a.write<Scores>();
        const int end = (unit.index + 1) * kScoreItemTokens < tokens ? (unit.index + 1) * kScoreItemTokens : tokens;
        for (int j = unit.index * kScoreItemTokens; j < end; j++) {
            const int role = j < patches ? 0 : 1;
            const auto * t = vector::vectors(role_tokens[role] + static_cast<size_t>(j - role * patches) * kDescriptor);
            for (int h = 0; h < kRefinerHeads; h++) {
                const auto * u = vector::vectors(key_queries + h * kDescriptor);
                Vector<float> first = Vector<float>::zero();
                Vector<float> second = Vector<float>::zero();
                for (int k = 0; k < kDescriptor / 32; k += 2) {
                    first = first + u[k] * t[k];
                    second = second + u[k + 1] * t[k + 1];
                }
                scores[h * tokens + j] =
                    (vector::horizontal_sum(first + second) + constants[2 * h + role]) * 0.125f;
            }
        }
    }
};

using ScoreSchedule = schedule::WorkerPipeline<ScoreUses, TokenScores>;

using SumUses = Camera<Reads<CameraTokens>, Reads<Scores>, Writes<WeightedSums>>;

struct WeightedTokens {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const SumUses & a, schedule::Unit unit) {
        const int h = unit.index / (kDescriptor / 32);
        const int v = unit.index % (kDescriptor / 32);
        const int patches = a.patch_rows * a.patch_columns;
        const float * role_tokens[2] = {a.state->previous_tokens.get(),
                                        a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth};
        const float * p = a.read<Scores>() + h * 2 * patches;
        Vector<float> first = Vector<float>::zero();
        Vector<float> second = Vector<float>::zero();
        for (int role = 0; role < 2; role++) {
            const float * t = role_tokens[role] + 32 * v;
            const float * weights = p + role * patches;
            int j = 0;
            for (; j + 1 < patches; j += 2) {
                first = first + vector::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
                second = second + vector::load(t + static_cast<size_t>(j + 1) * kDescriptor) * weights[j + 1];
            }
            if (j < patches) first = first + vector::load(t + static_cast<size_t>(j) * kDescriptor) * weights[j];
        }
        vector::store(a.write<WeightedSums>() + h * kDescriptor + 32 * v, first + second);
    }
};

using SumSchedule =
    schedule::WorkerPipeline<SumUses, WeightedTokens, schedule::FixedUnits<kRefinerHeads * (kDescriptor / 32)>>;

struct ScoreSoftmax {
    static void run(const Camera<Updates<Scores>, Writes<RoleWeights>> & a) {
        const CameraValues & values = a;
        const int patches = values.patch_rows * values.patch_columns;
        const int tokens = 2 * patches;
        float * role_weights = a.write<RoleWeights>();
        for (int h = 0; h < kRefinerHeads; h++) {
            float * p = a.write<Scores>() + static_cast<size_t>(h) * tokens;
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
            role_weights[2 * h] = static_cast<float>(roles[0]);
            role_weights[2 * h + 1] = static_cast<float>(roles[1]);
        }
    }
};

struct HeadValueRows {
    static void run(const Camera<Reads<WeightedSums>, Reads<RoleWeights>, Writes<HeadOutputs>> & a) {
        const CameraValues & values = a;
        const float * sums = a.read<WeightedSums>();
        const float * role_weights = a.read<RoleWeights>();
        float * heads_out = a.write<HeadOutputs>();
        const float * value_weights = values.refiner.part<float>(refiner_part::kAttentionValues);
        const float * value_bias = values.refiner.part<float>(refiner_part::kAttentionValueBias);
        for (int h = 0; h < kRefinerHeads; h++) {
            const auto * sum = vector::vectors(sums + h * kDescriptor);
            for (int d = 0; d < kRefinerHeadDimensions; d++) {
                const int row = h * kRefinerHeadDimensions + d;
                const auto * value_row = vector::vectors(value_weights + static_cast<size_t>(row) * kDescriptor);
                Vector<float> s = Vector<float>::zero();
                for (int k = 0; k < kDescriptor / 32; k++) s = s + value_row[k] * sum[k];
                heads_out[row] = vector::horizontal_sum(s) + role_weights[2 * h] * value_bias[row] +
                                 role_weights[2 * h + 1] * value_bias[kDescriptor + row];
            }
        }
    }
};

struct FuseInputs {
    static void run(
        const Camera<Reads<DescriptorFeature>, Reads<Query>, Reads<Attended>, Writes<FuseInput>> & a) {
        const CameraValues & values = a;
        const float * query = a.read<Query>();
        const float * attended = a.read<Attended>();
        float * fuse_input = a.write<FuseInput>();
        memcpy(fuse_input, a.read<DescriptorFeature>(), kDescriptor * sizeof(float));
        alignas(128) float residual[kDescriptor];
        for (int i = 0; i < kDescriptor; i++) residual[i] = attended[i] + query[i];
        tile::layer_norm_row(vector::vectors(residual), vector::vectors(fuse_input + kDescriptor),
                             vector::vectors(values.refiner.part<float>(refiner_part::kFrameNormGamma)),
                             vector::vectors(values.refiner.part<float>(refiner_part::kFrameNormBeta)), 1e-5f,
                             kDescriptor / 32);
    }
};

struct TemporalResidual {
    static void run(const Camera<Reads<Fused>, Writes<Residual>> & a) {
        const CameraValues & values = a;
        CameraState & camera = *values.state;
        const int fused_count = camera.frames;
        memcpy(camera.features[(fused_count - 1) % kRefinerTaps], a.read<Fused>(), kDescriptor * sizeof(float));
        const LayerWeights & temporal = values.temporal;
        const float * age_embedding = temporal.part<float>(temporal_part::kAgeEmbedding);
        const float * convolution = temporal.part<float>(temporal_part::kConvolutionWeights);
        const float * gate = temporal.part<float>(temporal_part::kGateWeights);
        const float * convolution_bias = temporal.part<float>(temporal_part::kConvolutionBias);
        const float * gate_bias = temporal.part<float>(temporal_part::kGateBias);
        alignas(128) float hidden[kDescriptor];
        for (int c = 0; c < kDescriptor; c++) {
            float s = convolution_bias[c];
            float g = gate_bias[c];
            for (int tap = 0; tap < kRefinerTaps; tap++) {
                const int age = kRefinerTaps - 1 - tap;
                if (age >= fused_count) continue;
                const float value = camera.features[(fused_count - 1 - age) % kRefinerTaps][c] +
                                    age_embedding[static_cast<size_t>(age) * kDescriptor + c];
                s += convolution[c * kRefinerTaps + tap] * value;
                g += gate[c * kRefinerTaps + tap] * value;
            }
            hidden[c] = s / (1.0f + expf(-g));
        }
        const float * out = temporal.part<float>(temporal_part::kResidualWeights);
        const float * out_bias = temporal.part<float>(temporal_part::kResidualBias);
        float * residual = a.write<Residual>();
        for (int i = 0; i < 3; i++) {
            float s = out_bias[i];
            for (int c = 0; c < kDescriptor; c++) s += out[i * kDescriptor + c] * hidden[c];
            residual[i] = protocol::abot_recon::kRefinerMaximumRadians * tanhf(s);
        }
    }
};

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

struct ComposePose {
    static void run(const Camera<Reads<PoseHidden>, Reads<Residual>, Writes<Pose>> & a) {
        const CameraValues & values = a;
        const float * hidden = a.read<PoseHidden>();
        float translation[3];
        float quaternion[4];
        for (int i = 0; i < 3; i++) {
            float t = values.camera.part<float>(camera_part::kTranslationBias)[i];
            for (int c = 0; c < kDescriptor; c++) {
                t += values.camera.part<float>(camera_part::kTranslationWeights)[i * kDescriptor + c] * hidden[c];
            }
            translation[i] = t;
        }
        for (int i = 0; i < 4; i++) {
            float q = values.camera.part<float>(camera_part::kQuaternionBias)[i];
            for (int c = 0; c < kDescriptor; c++) {
                q += values.camera.part<float>(camera_part::kQuaternionWeights)[i * kDescriptor + c] * hidden[c];
            }
            quaternion[i] = q;
        }
        float raw[9];
        float correction[9];
        rotation_from_quaternion(quaternion, raw);
        rotation_from_vector(a.read<Residual>(), correction);
        float * pose = a.write<Pose>();
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                float r = 0.0f;
                for (int m = 0; m < 3; m++) r += raw[3 * i + m] * correction[3 * m + j];
                pose[4 * i + j] = r;
            }
            pose[4 * i + 3] = translation[i];
        }
    }
};

struct FinishCamera {
    static runtime::Status run(
        runtime::Session & session,
        const Camera<Reads<Pose>, Reads<Descriptor>, Reads<TokenMean>, Reads<CameraTokens>> & a) {
        const CameraValues & values = a;
        CameraState & camera = *values.state;
        camera.frames++;
        memcpy(values.pose, a.read<Pose>(), protocol::abot_recon::kPoseValues * sizeof(float));
        memcpy(camera.previous_descriptor, a.read<Descriptor>(), sizeof(camera.previous_descriptor));
        memcpy(camera.previous_mean, a.read<TokenMean>(), sizeof(camera.previous_mean));
        return runtime::copy_memory(
            session, camera.previous_tokens.get(),
            a.read<CameraTokens>() + static_cast<size_t>(kRegisterTokens) * kCameraWidth,
            static_cast<size_t>(values.patch_rows) * values.patch_columns * kCameraWidth * sizeof(float));
    }
};

using RefinerEntries = schedule::Sequence<
    NormMlpEntries<RefinerWeights, refiner_part::kDescriptorNormGamma, PairFeatures, DescriptorFeature, kPair>,
    schedule::Serial<MeanPairs>, NormMlpEntries<RefinerWeights, refiner_part::kQueryNormGamma, FramePair, Query, kPair>,
    DenseEntry<RefinerWeights, refiner_part::kAttentionQueryWeights, refiner_part::kAttentionQueryBias, Query,
               QueryProjection, kDescriptor, kDescriptor, false>,
    schedule::Serial<KeyQueryRows>,
    schedule::Bound<ScoreSchedule, schedule::Value<CameraValues>, CameraTokens, KeyQueries, ScoreConstants, Scores>,
    schedule::Serial<ScoreSoftmax>,
    schedule::Bound<SumSchedule, schedule::Value<CameraValues>, CameraTokens, Scores, WeightedSums>,
    schedule::Serial<HeadValueRows>,
    DenseEntry<RefinerWeights, refiner_part::kAttentionOutputWeights, refiner_part::kAttentionOutputBias, HeadOutputs,
               Attended, kDescriptor, kDescriptor, false>,
    schedule::Serial<FuseInputs>,
    NormMlpEntries<TemporalWeights, temporal_part::kFuseNormGamma, FuseInput, Fused, 2 * kDescriptor>,
    schedule::Serial<TemporalResidual>>;

using PoseEntries = schedule::Sequence<schedule::Serial<DescriptorPairs>,
                                       DenseEntry<CameraWeights, camera_part::kPairWeights1, camera_part::kPairBias1,
                                                  PairFeatures, MlpHidden, kPair, kDescriptor, true>,
                                       DenseEntry<CameraWeights, camera_part::kPairWeights2, camera_part::kPairBias2,
                                                  MlpHidden, PoseHidden, kDescriptor, kDescriptor, true>,
                                       RefinerEntries, schedule::Serial<ComposePose>>;

using CameraGraph = schedule::Graph<
    CameraValues, CameraLayout,
    schedule::Sequence<
        schedule::Serial<vt::FrameRowTables>, schedule::Serial<vt::FramePositionTable>,
        HeadDecoderEntries<kCameraWidth>,
        schedule::Bound<FloatSchedule, schedule::Value<CameraValues>, HeadOutputRows<kCameraWidth>, CameraTokens>,
        schedule::Serial<ClearDescriptor>,
        schedule::Repeat<Registers, schedule::With<RegisterOf, schedule::Serial<NormalizeRegister>,
                                                   MlpRows<CameraWeights, camera_part::kDescriptorNormGamma, Described,
                                                           kCameraWidth>,
                                                   schedule::Serial<AddDescribed>>>,
        schedule::Serial<AverageDescriptor>,
        schedule::Bound<MeanSchedule, schedule::Value<CameraValues>, CameraTokens, TokenMean>,
        schedule::Either<Seen, PoseEntries, schedule::Serial<IdentityPose>>, schedule::Serial<FinishCamera>>>;
}

runtime::Status run_camera_head(runtime::Session & session, const CameraHeadArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int frame = state->frames_seen - 1;
    if (!state->output_ready || state->camera.frames != frame) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> camera = layer_in_model(session, a.head);
    const runtime::Result<LayerWeights> refiner =
        layer_in_model(session, a.head + protocol::blob_references(camera_part::kCount));
    const runtime::Result<LayerWeights> temporal =
        layer_in_model(session, a.head + protocol::blob_references(camera_part::kCount) +
                                    protocol::blob_references(refiner_part::kCount));
    if (!camera || !refiner || !temporal) return std::unexpected(runtime::Error::kBadParameter);
    LayerWeights blocks[kHeadBlocks];
    CameraValues values{};
    static_cast<vt::Geometry &>(values) = head_geometry(state->patch_rows, state->patch_columns);
    if (const runtime::Status fit = segments_fit<FrameSegments<segment_attention::Unweighted>>(values); !fit) {
        return fit;
    }
    const runtime::Status resolved = head_layers(session, a.decoder, blocks, values.head);
    if (!resolved) return resolved;
    values.blocks = blocks;
    values.decoder_rows = state->output.get();
    values.camera = *camera;
    values.refiner = *refiner;
    values.temporal = *temporal;
    values.state = &state->camera;
    values.pose = a.pose;
    return CameraGraph::run(use, values);
}

}
