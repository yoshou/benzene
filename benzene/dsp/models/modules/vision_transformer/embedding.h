#pragma once

#include <concepts>

#include "dsp/models/modules/vision_transformer/tensors.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

namespace gemm_fp16 = primitives::gemm_fp16;
using vector::Vector;
using vector::VectorPair;

struct EmbeddingArguments {
    const _Float16 * patches;
    int patches_per_frame;
    int count;
    int tokens_per_frame;
    int special_tokens;
    const uint8_t * stream;
    float * x;
};

template <int kInputsValue>
struct EmbeddingLayout {
    static constexpr int kInputs = kInputsValue;
    static constexpr int kTiles = kInputs / 32;
    struct Input : fp16::Buffer<kTiles> {};
    struct Stream : gemm_fp16::Weights<kTiles, kHidden / 32> {
        static const uint8_t * source(const EmbeddingArguments & a) { return a.stream; }
    };
    static const _Float16 * patches(const EmbeddingArguments & a) { return a.patches; }
    static int patches_per_frame(const EmbeddingArguments & a) { return a.patches_per_frame; }
    static int count(const EmbeddingArguments & a) { return a.count; }
    static int tokens_per_frame(const EmbeddingArguments & a) { return a.tokens_per_frame; }
    static int special_tokens(const EmbeddingArguments & a) { return a.special_tokens; }
    static float * x(const EmbeddingArguments & a) { return a.x; }
};

struct EmbeddingOutput : fp16::Buffer<kHidden / 32> {};

template <class L, class A>
concept PatchLayout = requires(const A & a) {
    typename L::Input;
    { L::kInputs } -> std::convertible_to<int>;
    { L::patches(a) } -> std::convertible_to<const _Float16 *>;
    { L::count(a) } -> std::convertible_to<int>;
};

template <class A, PatchLayout<A> L>
struct GatherPatches {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Input> tiles) {
        const int first = 32 * unit.index;
        for (int line = 0; line < 16; line++) {
            const int even = first + 2 * line;
            const Vector<_Float16> * a_row =
                even < L::count(a) ? vector::vectors(L::patches(a) + static_cast<size_t>(even) * L::kInputs) : nullptr;
            const Vector<_Float16> * b_row =
                even + 1 < L::count(a) ? vector::vectors(L::patches(a) + static_cast<size_t>(even + 1) * L::kInputs)
                                       : nullptr;
            for (int v = 0; v < L::kInputs / 64; v++) {
                const VectorPair<_Float16> lines =
                    fp16::lines_of_rows(a_row != nullptr ? a_row[v] : Vector<_Float16>::zero(),
                                        b_row != nullptr ? b_row[v] : Vector<_Float16>::zero());
                tiles.data[(2 * v) * 16 + line] = lines.low();
                tiles.data[(2 * v + 1) * 16 + line] = lines.high();
            }
        }
    }
};

template <class L, class A>
concept PatchRowsLayout = requires(const A & a) {
    { L::count(a) } -> std::convertible_to<int>;
    { L::patches_per_frame(a) } -> std::convertible_to<int>;
    { L::tokens_per_frame(a) } -> std::convertible_to<int>;
    { L::special_tokens(a) } -> std::convertible_to<int>;
    { L::x(a) } -> std::convertible_to<float *>;
};

template <class A, PatchRowsLayout<A> L>
struct WritePatchRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<EmbeddingOutput> tiles) {
        const int first = 32 * unit.index;
        for (int line = 0; line < 16; line++) {
            for (int p = 0; p < 2; p++) {
                const int patch = first + 2 * line + p;
                if (patch >= L::count(a)) continue;
                const int token = patch / L::patches_per_frame(a) * L::tokens_per_frame(a) + L::special_tokens(a) +
                                  patch % L::patches_per_frame(a);
                Vector<float> * out = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
                for (int t = 0; t < kHidden / 64; t++) {
                    const VectorPair<_Float16> rows =
                        fp16::rows_of_lines(tiles.data[(2 * t) * 16 + line], tiles.data[(2 * t + 1) * 16 + line]);
                    const VectorPair<float> values = to_float32(p == 0 ? rows.low() : rows.high());
                    out[2 * t] = values.low();
                    out[2 * t + 1] = values.high();
                }
            }
        }
    }
};

struct PatchBlockUnits {
    static int units(const EmbeddingArguments & a) { return (a.count + 31) / 32; }
};

template <int kInputs>
using EmbeddingSchedule = schedule::Pipeline<
    EmbeddingArguments,
    schedule::Chain<
        schedule::Stage<GatherPatches<EmbeddingArguments, EmbeddingLayout<kInputs>>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<typename EmbeddingLayout<kInputs>::Input,
                                            typename EmbeddingLayout<kInputs>::Stream, EmbeddingOutput>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WritePatchRows<EmbeddingArguments, EmbeddingLayout<kInputs>>, schedule::OnWorkers<1>>>,
    PatchBlockUnits>;

struct EmbeddingValues : Geometry {
    const _Float16 * patches;
    const float * positions;
    const float * special_token_values;
    const uint8_t * weights;
};

template <class... Edges>
using Embedding = schedule::Placed<EmbeddingValues, Edges...>;

struct PatchEmbedding {
    static EmbeddingArguments of(const Embedding<schedule::Writes<Tokens<kHidden>>> & a) {
        const int patch_count = a.patch_rows * a.patch_columns;
        return {a.patches,        patch_count, a.frames * patch_count,    a.tokens_per_frame,
                a.special_tokens, a.weights,   a.write<Tokens<kHidden>>()};
    }
};

struct InputTokenArguments {
    float * x;
    const float * positions;
    const float * special_tokens;
    int tokens_per_frame;
    int special_token_count;
    int tokens;
};

struct InputTokenLayout {
    static float * x(const InputTokenArguments & a) { return a.x; }
    static const float * positions(const InputTokenArguments & a) { return a.positions; }
    static const float * special_tokens(const InputTokenArguments & a) { return a.special_tokens; }
    static int tokens_per_frame(const InputTokenArguments & a) { return a.tokens_per_frame; }
    static int special_token_count(const InputTokenArguments & a) { return a.special_token_count; }
};

template <class L, class A>
concept TokenPositionsLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<float *>;
    { L::positions(a) } -> std::convertible_to<const float *>;
    { L::special_tokens(a) } -> std::convertible_to<const float *>;
    { L::tokens_per_frame(a) } -> std::convertible_to<int>;
    { L::special_token_count(a) } -> std::convertible_to<int>;
};

template <class A, TokenPositionsLayout<A> L>
struct InputTokens {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int token = unit.index;
        const int index = token % L::tokens_per_frame(a);
        auto * x = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
        if (index < L::special_token_count(a)) {
            const auto * source = vector::vectors(L::special_tokens(a) + static_cast<size_t>(index) * kHidden);
            for (int k = 0; k < kHidden / 32; k++) x[k] = source[k];
            return;
        }
        if (L::positions(a) == nullptr) return;
        const auto * position =
            vector::vectors(L::positions(a) + static_cast<size_t>(index - L::special_token_count(a)) * kHidden);
        for (int k = 0; k < kHidden / 32; k++) x[k] = x[k] + position[k];
    }
};

struct InputTokenUnits {
    static int units(const InputTokenArguments & a) { return a.tokens; }
};

using InputTokenSchedule =
    schedule::WorkerPipeline<InputTokenArguments, InputTokens<InputTokenArguments, InputTokenLayout>, InputTokenUnits>;

struct InputTokenValues {
    static InputTokenArguments of(const Embedding<schedule::Updates<Tokens<kHidden>>> & a) {
        return {a.write<Tokens<kHidden>>(), a.positions,      a.special_token_values,
                a.tokens_per_frame,         a.special_tokens, a.tokens};
    }
};

template <int kInputs>
using EmbeddingEntries = schedule::Sequence<schedule::Bound<EmbeddingSchedule<kInputs>, PatchEmbedding>,
                                            schedule::Bound<InputTokenSchedule, InputTokenValues>>;

}
