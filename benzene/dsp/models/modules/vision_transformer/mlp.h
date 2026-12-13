#pragma once

#include <concepts>

#include "dsp/models/modules/vision_transformer/norm.h"
#include "dsp/models/modules/vision_transformer/tensors.h"
#include "dsp/primitives/activations/gelu.h"
#include "dsp/primitives/gemm_w8a8/multiply.h"
#include "dsp/primitives/gemm_w8a8/write.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

namespace activations = primitives::activations;

constexpr size_t mlp_chunk_rows(const Geometry & g) {
    const size_t tokens64 = static_cast<size_t>(g.tokens + 63) / 64 * 64;
    return tokens64 < static_cast<size_t>(kMlpChunkTokens) ? tokens64 : static_cast<size_t>(kMlpChunkTokens);
}

template <int kWidth>
struct HiddenTiles : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const Geometry & g) { return mlp_chunk_rows(g) * 4 * kWidth; }
};

struct HiddenScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) { return (mlp_chunk_rows(g) + 64) * sizeof(float); }
};

struct Fc1Arguments {
    const float * x;
    int first_token;
    int tokens;
    const float * gamma;
    const float * beta;
    float epsilon;
    float * row_scales;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    uint8_t * hidden_tiles;
    float * hidden_scales;
};

template <int kM>
struct Smoothing : schedule::Region<Vector<_Float16>, kM / 32> {};

template <int kH, int kM>
struct Fc1Layout {
    static constexpr int kHidden = kH;
    static constexpr int kK = kH;
    static constexpr int kN = kM;
    struct Tiles : int8::Buffer<kH / 32> {};
    struct Sums : int8::SumBuffer<kM / 32> {};
    static const uint8_t * stream(const Fc1Arguments & a) { return a.stream; }
    static const float * gamma(const Fc1Arguments & a) { return a.gamma; }
    static const float * beta(const Fc1Arguments & a) { return a.beta; }
    static float epsilon(const Fc1Arguments & a) { return a.epsilon; }
    static const float * x(const Fc1Arguments & a) { return a.x; }
    static float * row_scales(const Fc1Arguments & a) { return a.row_scales; }
    static int token(const Fc1Arguments & a, int row) { return row < a.tokens ? a.first_token + row : -1; }
    static int tokens(const Fc1Arguments & a) { return a.tokens; }
    static const float * column_scales(const Fc1Arguments & a) { return a.column_scales; }
    static const float * bias(const Fc1Arguments & a) { return a.bias; }
    static uint8_t * hidden_tiles(const Fc1Arguments & a) { return a.hidden_tiles; }
    static float * hidden_scales(const Fc1Arguments & a) { return a.hidden_scales; }
};

template <class L, class A>
concept MlpHiddenLayout = requires(const A & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::tokens(a) } -> std::convertible_to<int>;
    { L::hidden_tiles(a) } -> std::convertible_to<uint8_t *>;
    { L::hidden_scales(a) } -> std::convertible_to<float *>;
};

template <class A, MlpHiddenLayout<A> L>
    requires gemm_w8a8::DeepLayout<L, A>
struct Fc1Hidden {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlocks = L::kN / 32;
    static constexpr int kStep = 4;
    static constexpr int kFullSteps = kBlocks / kStep * kStep;
    static constexpr int kFullEights = kBlocks / 8 * 8;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<typename L::Sums> in,
                    schedule::HeldIn<activations::GeluTable> gelu_table,
                    schedule::HeldIn<Smoothing<L::kN>> fc2_smoothing) {
        static_assert(16 % kParts == 0);
        constexpr int kQuads = 16 / kParts;
        const int unit_index = unit.index;
        const int first_quad = kQuads * part.index;
        auto * sums = const_cast<Vector<uint8_t> *>(in.data);
        const _Float16 * table = gelu_table.data;
        const float * column_scales = L::column_scales(a);
        const float * biases = L::bias(a);
        const Vector<_Float16> * smoothing = fc2_smoothing.data;

        for (int quad = first_quad; quad < first_quad + kQuads; quad++) {
            alignas(128) float row_scales[4];
            for (int r = 0; r < 4; r++) row_scales[r] = L::row_scales(a)[64 * unit_index + 4 * quad + r];
            for (int first = 0; first < kFullSteps; first += kStep) {
                int8::gelu_lines<kStep>(sums + static_cast<size_t>(first) * int8::kSumVectors, quad, row_scales,
                                        column_scales + 32 * first, biases + 32 * first, table);
            }
            if constexpr (kFullSteps < kBlocks) {
                int8::gelu_lines<kBlocks - kFullSteps>(sums + static_cast<size_t>(kFullSteps) * int8::kSumVectors, quad,
                                                       row_scales, column_scales + 32 * kFullSteps,
                                                       biases + 32 * kFullSteps, table);
            }
        }

        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        Vector<_Float16> inverse[kQuads][2];
        for (int quad = first_quad; quad < first_quad + kQuads; quad++) {
            Vector<int16_t> maxima[2] = {Vector<int16_t>::zero(), Vector<int16_t>::zero()};
            const auto hidden = [&](int block) {
                Vector<uint8_t> * slices = sums + static_cast<size_t>(block) * int8::kSumVectors;
#pragma clang loop unroll(full)
                for (int pair = 0; pair < 2; pair++) {
                    const Vector<_Float16> y = int8::gelu_pair(slices, quad, pair, smoothing[block]);
                    reinterpret_cast<Vector<_Float16> *>(slices)[(2 + pair) * int8::kVectors + quad] = y;
                    maxima[pair] = max(maxima[pair], vector::reinterpret<int16_t>(y) & magnitude);
                }
            };
            for (int first = 0; first < kFullEights; first += 8) {
#pragma clang loop unroll(full)
                for (int block = first; block < first + 8; block++) hidden(block);
            }
            for (int block = kFullEights; block < kBlocks; block++) hidden(block);
            uint16_t bits[4];
            int8::pair_magnitude_bits(maxima, bits);
            uint32_t inverse_bits[4];
            for (int r = 0; r < 4; r++) {
                const int row = 64 * unit_index + 4 * quad + r;
                const vector::Int8Scale scale =
                    row < L::tokens(a) ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
                L::hidden_scales(a)[row] = scale.scale;
                inverse_bits[r] = scale.inverse_bits;
            }
            for (int pair = 0; pair < 2; pair++) {
                inverse[quad - first_quad][pair] =
                    int8::pair_inverse(inverse_bits[2 * pair], inverse_bits[2 * pair + 1]);
            }
        }

        write_lines<kQuads>(
            sums, inverse, first_quad,
            vector::vectors(L::hidden_tiles(a) + static_cast<size_t>(unit_index) * kBlocks * int8::kBytes));
    }

    template <int kQuads>
    [[gnu::always_inline]] static void write_lines(const Vector<uint8_t> * __restrict sums,
                                                   const Vector<_Float16> (&inverse)[kQuads][2], int first_quad,
                                                   Vector<uint8_t> * __restrict tiles) {
        for (int block = 0; block < kBlocks; block++) {
            const auto * lines =
                reinterpret_cast<const Vector<_Float16> *>(sums + static_cast<size_t>(block) * int8::kSumVectors);
#pragma clang loop unroll(full)
            for (int q = 0; q < kQuads; q++) {
                const int quad = first_quad + q;
                tiles[block * int8::kVectors + quad] = int8::hidden_line(
                    lines[2 * int8::kVectors + quad], lines[3 * int8::kVectors + quad], inverse[q][0], inverse[q][1]);
            }
        }
    }
};

struct Fc1RowUnits {
    static int units(const Fc1Arguments & a) { return row_units(a.tokens); }
};

template <int kH, int kM>
using Fc1Schedule = schedule::Pipeline<
    Fc1Arguments,
    schedule::Chain<
        schedule::Stage<NormTiles<Fc1Arguments, Fc1Layout<kH, kM>>, schedule::OnWorkers<0>, schedule::Split<4>,
                        schedule::Ring<(kM > 4096 ? 3 : 6)>>,
        schedule::Stage<gemm_w8a8::DeepMultiply<Fc1Arguments, Fc1Layout<kH, kM>>, schedule::OnDriver<0>,
                        schedule::Ring<(kM > 4096 ? 2 : 3)>>,
        schedule::Stage<Fc1Hidden<Fc1Arguments, Fc1Layout<kH, kM>>, schedule::OnWorkers<1>, schedule::Split<4>>>,
    Fc1RowUnits>;

struct Fc2Arguments {
    const uint8_t * hidden_tiles;
    const float * hidden_scales;
    int first_token;
    int tokens;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    float * x;
};

template <int kH, int kM>
struct Fc2Layout {
    static constexpr int kK = kM;
    static constexpr int kN = kH;
    struct Tiles : int8::Buffer<kM / 32> {};
    struct Sums : int8::SumBuffer<kH / 32> {};
    static const uint8_t * stream(const Fc2Arguments & a) { return a.stream; }
    static const float * row_scales(const Fc2Arguments & a) { return a.hidden_scales; }
    static const float * column_scales(const Fc2Arguments & a) { return a.column_scales; }
    static const float * bias(const Fc2Arguments & a) { return a.bias; }
    static float * out(const Fc2Arguments & a) { return a.x; }
    static int out_stride(const Fc2Arguments &) { return kH; }
    static int token(const Fc2Arguments & a, int row) { return row < a.tokens ? a.first_token + row : -1; }
    static const uint8_t * hidden_tiles(const Fc2Arguments & a) { return a.hidden_tiles; }
};

template <class L, class A>
concept HiddenTilesLayout = requires(const A & a) {
    { L::hidden_tiles(a) } -> std::convertible_to<const uint8_t *>;
};

template <class A, HiddenTilesLayout<A> L>
    requires gemm_w8a8::DeepLayout<L, A>
struct LoadHiddenTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Tiles> tiles) {
        const auto * source =
            vector::vectors(L::hidden_tiles(a) + static_cast<size_t>(unit.index) * L::Tiles::kCount * 128);
        for (size_t v = 0; v < L::Tiles::kCount; v++) tiles.data[v] = source[v];
    }
};

struct Fc2RowUnits {
    static int units(const Fc2Arguments & a) { return row_units(a.tokens); }
};

template <int kH, int kM>
using Fc2Schedule =
    schedule::Pipeline<Fc2Arguments,
                       schedule::Chain<schedule::Stage<LoadHiddenTiles<Fc2Arguments, Fc2Layout<kH, kM>>,
                                                       schedule::OnWorkers<0>, schedule::Ring<3>>,
                                       schedule::Stage<gemm_w8a8::DeepMultiply<Fc2Arguments, Fc2Layout<kH, kM>>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<gemm_w8a8::DeepWriteRows<Fc2Arguments, Fc2Layout<kH, kM>, true>,
                                                       schedule::OnWorkers<1>, schedule::Split<4>>>,
                       Fc2RowUnits>;

struct BlockMlpParts {
    static constexpr int kNorm2Gamma = block_part::kNorm2Gamma;
    static constexpr int kNorm2Beta = block_part::kNorm2Beta;
    static constexpr int kFc1Weights = block_part::kFc1Weights;
    static constexpr int kFc1Scales = block_part::kFc1Scales;
    static constexpr int kFc1Bias = block_part::kFc1Bias;
    static constexpr int kFc2Weights = block_part::kFc2Weights;
    static constexpr int kFc2Scales = block_part::kFc2Scales;
    static constexpr int kFc2Bias = block_part::kFc2Bias;
    static constexpr int kFc2InverseScale = block_part::kFc2InverseScale;
};

template <class P>
concept MlpParts = requires {
    { P::kNorm2Gamma } -> std::convertible_to<int>;
    { P::kNorm2Beta } -> std::convertible_to<int>;
    { P::kFc1Weights } -> std::convertible_to<int>;
    { P::kFc1Scales } -> std::convertible_to<int>;
    { P::kFc1Bias } -> std::convertible_to<int>;
    { P::kFc2Weights } -> std::convertible_to<int>;
    { P::kFc2Scales } -> std::convertible_to<int>;
    { P::kFc2Bias } -> std::convertible_to<int>;
    { P::kFc2InverseScale } -> std::convertible_to<int>;
};

template <int kMlpWidth, int kInverseScalePart, vector::GeluForm kGeluForm = vector::GeluForm::kErf,
          class Values = BlockValues>
struct LoadMlpTables {
    static runtime::Status run(
        const schedule::Placed<Values, schedule::Writes<activations::GeluTable>,
                               schedule::Writes<Smoothing<kMlpWidth>>> & a) {
        const Values & values = a;
        vector::place_gelu_table(a.template write<activations::GeluTable>(), kGeluForm);
        const auto * scales = vector::vectors(values.layer.template part<_Float16>(kInverseScalePart));
        auto * smoothing = a.template write<Smoothing<kMlpWidth>>();
        for (int block = 0; block < kMlpWidth / 32; block++) smoothing[block] = scales[block];
        return {};
    }
};

struct MlpChunks {
    static constexpr int count(const BlockValues & a) { return (a.tokens + kMlpChunkTokens - 1) / kMlpChunkTokens; }
};

constexpr int mlp_chunk_tokens(int tokens) {
    const int chunks = (tokens + kMlpChunkTokens - 1) / kMlpChunkTokens;
    return (tokens + 64 * chunks - 1) / (64 * chunks) * 64;
}

template <int kWidth, float kEpsilon, class X, MlpParts P>
struct MlpFc1 {
    static Fc1Arguments of(const Block<schedule::Reads<X>, schedule::Writes<RowScales>,
                                       schedule::Writes<HiddenTiles<kWidth>>, schedule::Writes<HiddenScales>> & a,
                           int chunk) {
        const BlockValues & values = a;
        const int chunk_tokens = mlp_chunk_tokens(values.tokens);
        const int first = chunk * chunk_tokens;
        const int tokens = values.tokens - first < chunk_tokens ? values.tokens - first : chunk_tokens;
        return {a.template read<X>(),
                first,
                tokens,
                values.layer.part<float>(P::kNorm2Gamma),
                values.layer.part<float>(P::kNorm2Beta),
                kEpsilon,
                a.template write<RowScales>(),
                values.layer.part<uint8_t>(P::kFc1Weights),
                values.layer.part<float>(P::kFc1Scales),
                values.layer.part<float>(P::kFc1Bias),
                a.template write<HiddenTiles<kWidth>>(),
                a.template write<HiddenScales>()};
    }
};

template <int kWidth, class X, MlpParts P>
struct MlpFc2 {
    static Fc2Arguments of(
        const Block<schedule::Reads<HiddenTiles<kWidth>>, schedule::Reads<HiddenScales>, schedule::Updates<X>> & a,
        int chunk) {
        const BlockValues & values = a;
        const int chunk_tokens = mlp_chunk_tokens(values.tokens);
        const int first = chunk * chunk_tokens;
        const int tokens = values.tokens - first < chunk_tokens ? values.tokens - first : chunk_tokens;
        return {a.template read<HiddenTiles<kWidth>>(),
                a.template read<HiddenScales>(),
                first,
                tokens,
                values.layer.part<uint8_t>(P::kFc2Weights),
                values.layer.part<float>(P::kFc2Scales),
                values.layer.part<float>(P::kFc2Bias),
                a.template write<X>()};
    }
};

template <int kWidth, float kEpsilon, class X, MlpParts P>
using MlpEntries = schedule::Sequence<
    schedule::Serial<LoadMlpTables<4 * kWidth, P::kFc2InverseScale>>,
    schedule::Repeat<MlpChunks, schedule::Bound<Fc1Schedule<kWidth, 4 * kWidth>, MlpFc1<kWidth, kEpsilon, X, P>>,
                     schedule::Bound<Fc2Schedule<kWidth, 4 * kWidth>, MlpFc2<kWidth, X, P>>>>;

}
