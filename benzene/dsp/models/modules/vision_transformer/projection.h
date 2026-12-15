#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

#include "dsp/models/modules/vision_transformer/norm.h"
#include "dsp/models/modules/vision_transformer/tensors.h"
#include "dsp/primitives/gemm_w8a8/multiply.h"
#include "dsp/primitives/gemm_w8a8/write.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

struct ProjectionValues {
    int tokens;
    const _Float16 * inverse_scale;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    size_t output_offset = 0;
};

struct ProjectionInput {
    using Element = _Float16;
};

struct ProjectionRowMap {
    using Element = int;
};

struct ProjectionRowScales {
    using Element = float;
};

struct ProjectionOutput {
    using Element = float;
};

template <bool kKeeps>
using ProjectionOutputEdge =
    std::conditional_t<kKeeps, schedule::Updates<ProjectionOutput>, schedule::Writes<ProjectionOutput>>;

template <bool kMapped, bool kKeeps>
using ProjectionUses = std::conditional_t<
    kMapped,
    schedule::Placed<ProjectionValues, schedule::Reads<ProjectionInput>, schedule::Reads<ProjectionRowMap>,
                     schedule::Writes<ProjectionRowScales>, ProjectionOutputEdge<kKeeps>>,
    schedule::Placed<ProjectionValues, schedule::Reads<ProjectionInput>, schedule::Writes<ProjectionRowScales>,
                     ProjectionOutputEdge<kKeeps>>>;

template <int kK>
struct ProjectionTiles : int8::Buffer<kK / 32> {};

template <int kKValue, int kNValue, bool kMapped, bool kKeeps>
struct ProjectionLayout {
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    using Uses = ProjectionUses<kMapped, kKeeps>;
    using Tiles = ProjectionTiles<kK>;
    struct Sums : int8::SumBuffer<kN / 32> {};
    static const uint8_t * stream(const Uses & a) { return a.stream; }
    static float * row_scales(const Uses & a) { return a.template write<ProjectionRowScales>(); }
    static const float * column_scales(const Uses & a) { return a.column_scales; }
    static const float * bias(const Uses & a) { return a.bias; }
    static float * out(const Uses & a) { return a.template write<ProjectionOutput>() + a.output_offset; }
    static int out_stride(const Uses &) { return kN; }
    static int token(const Uses & a, int row) { return row < a.tokens ? row : -1; }
    static const _Float16 * rows(const Uses & a) { return a.template read<ProjectionInput>(); }
    static const int * layout_rows(const Uses & a) {
        if constexpr (kMapped) {
            return a.template read<ProjectionRowMap>();
        } else {
            return nullptr;
        }
    }
    static int tokens(const Uses & a) { return a.tokens; }
    static const _Float16 * inverse_scale(const Uses & a) { return a.inverse_scale; }
};

template <class L, class A>
concept ScaledRowsLayout = requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const _Float16 *>;
    { L::layout_rows(a) } -> std::convertible_to<const int *>;
    { L::tokens(a) } -> std::convertible_to<int>;
    { L::inverse_scale(a) } -> std::convertible_to<const _Float16 *>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
};

template <class A, ScaledRowsLayout<A> L>
    requires gemm_w8a8::DeepLayout<L, A>
struct ScaledTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<typename L::Tiles> tiles, schedule::Local<QuadScratch> scratch) {
        const auto * scale = vector::vectors(L::inverse_scale(a));
        const int unit_index = unit.index;
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        for (int quad = first_quad; quad < end_quad; quad++) {
            const int first = 64 * unit_index + 4 * quad;
            const int next = gemm_w8a8::next_quad_row(unit_index, quad, first_quad, end_quad);
            if (next < L::tokens(a)) {
                const int row = L::layout_rows(a) != nullptr ? L::layout_rows(a)[next] : next;
                vector::prefetch_to_l2(L::rows(a) + static_cast<size_t>(row) * L::kK, L::kK * 2, L::kK * 2, 4);
            }
            const Vector<_Float16> * quad_rows[4];
            int rows = 0;
            for (int r = 0; r < 4; r++) {
                Vector<_Float16> * out = scratch.data + r * (L::kK / 64);
                quad_rows[r] = out;
                if (first + r >= L::tokens(a)) continue;
                const int row = L::layout_rows(a) != nullptr ? L::layout_rows(a)[first + r] : first + r;
                const Vector<_Float16> * in = vector::vectors(L::rows(a) + static_cast<size_t>(row) * L::kK);
                for (int v = 0; v < L::kK / 64; v++) out[v] = in[v] * scale[v];
                rows = r + 1;
            }
            float quad_scales[4];
            int8::quantize_quad<L::kK>(quad_rows, rows, tiles.data + quad, quad_scales);
            for (int r = 0; r < 4; r++) {
                if (first + r < L::tokens(a)) L::row_scales(a)[first + r] = quad_scales[r];
            }
        }
    }
};

struct ProjectionRowUnits {
    static int units(const ProjectionValues & a) { return row_units(a.tokens); }
};

template <int kK, int kColumns, bool kAccumulate, bool kMapped = false, bool kKeeps = kAccumulate>
using ProjectionSchedule = schedule::Pipeline<
    ProjectionUses<kMapped, kKeeps>,
    schedule::Chain<
        schedule::Stage<ScaledTiles<ProjectionUses<kMapped, kKeeps>, ProjectionLayout<kK, kColumns, kMapped, kKeeps>>,
                        schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<3>>,
        schedule::Stage<
            gemm_w8a8::DeepMultiply<ProjectionUses<kMapped, kKeeps>, ProjectionLayout<kK, kColumns, kMapped, kKeeps>>,
            schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_w8a8::DeepWriteRows<ProjectionUses<kMapped, kKeeps>,
                                                 ProjectionLayout<kK, kColumns, kMapped, kKeeps>, kAccumulate>,
                        schedule::OnWorkers<1>, schedule::Split<4>>>,
    ProjectionRowUnits>;

struct BlockProjection {
    static ProjectionValues of(const BlockValues & a) {
        return {a.tokens, a.layer.part<_Float16>(block_part::kOutputInverseScale),
                a.layer.part<uint8_t>(block_part::kOutputWeights), a.layer.part<float>(block_part::kOutputScales),
                a.layer.part<float>(block_part::kOutputBias)};
    }
};

template <int kWidth, class RowMap = TokenFrameRows, class Output = Tokens<kWidth>>
using FrameProjectionEntry = schedule::Bound<ProjectionSchedule<kWidth, kWidth, true, true>, BlockProjection,
                                             AttentionRows<kWidth>, RowMap, RowScales, Output>;

template <int kWidth>
using GlobalProjectionEntry = schedule::Bound<ProjectionSchedule<kWidth, kWidth, true>, BlockProjection,
                                              AttentionRows<kWidth>, RowScales, Tokens<kWidth>>;

}
