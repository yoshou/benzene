#pragma once

#include "dsp/primitives/gemm_w8a8/stream.h"
#include "dsp/schedule/primitive.h"
#include "dsp/vector/prefetch.h"

namespace benzene::primitives::gemm_w8a8 {

template <class A, GroupRunLayout<A> L>
struct GroupWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<GroupSums<L>> sums) {
        const int rows = L::rows(a);
        for (int block = 0; block < L::kGroup; block++) {
            const int column = 32 * (L::first_block(a) + unit.index * L::kGroup + block);
            const Vector<float> scale = vector::load(L::column_scales(a) + column);
            const Vector<float> bias =
                L::bias(a) != nullptr ? vector::load(L::bias(a) + column) : Vector<float>::zero();
            for (int quad = 0; 4 * quad < rows; quad++) {
                Vector<float> values[4];
                quad_values(sums.data + (static_cast<size_t>(quad / 16) * L::kGroup + block) * kSumVectors, quad % 16,
                            L::row_scales(a) + 4 * quad, scale, bias, values);
                for (int r = 0; r < 4 && 4 * quad + r < rows; r++) L::write(a, 4 * quad + r, column, values[r]);
            }
        }
    }
};

template <class A, ChunkLayout<A> L, bool kAccumulate>
    requires RowsLayout<L, A>
struct StreamWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<StreamSums<L>> sums) {
        const int block = stream_row_block<L>(a, unit.index);
        const int column = 32 * stream_column_block<L>(a, unit.index);
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        if (kAccumulate) {
            const int first = 64 * block + 4 * first_quad;
            const int end = 64 * block + 4 * end_quad < L::rows(a) ? 64 * block + 4 * end_quad : L::rows(a);
            if (first < end) {
                vector::prefetch_to_l2(L::out(a) + static_cast<size_t>(first) * L::out_stride(a) + column,
                                       128 * L::kGroup, 4 * L::out_stride(a), static_cast<uint32_t>(end - first));
            }
        }
        for (int quad = first_quad; quad < end_quad; quad++) {
            const int first = 64 * block + 4 * quad;
            if (first >= L::rows(a)) break;
            const int rows = L::rows(a) - first < 4 ? L::rows(a) - first : 4;
            for (int b = 0; b < L::kGroup; b++) {
                Vector<float> v[4];
                quad_values(sums.data + static_cast<size_t>(b) * kSumVectors, quad, L::row_scales(a) + first,
                            vector::load(L::column_scales(a) + column + 32 * b),
                            L::bias(a) != nullptr ? vector::load(L::bias(a) + column + 32 * b) : Vector<float>::zero(),
                            v);
                for (int row = 0; row < rows; row++) {
                    Vector<float> * out =
                        vector::vectors(L::out(a) + static_cast<size_t>(first + row) * L::out_stride(a) + column) + b;
                    *out = kAccumulate ? *out + v[row] : v[row];
                }
            }
        }
    }
};

inline int next_quad_row(int unit, int quad, int first_quad, int end_quad) {
    return quad + 1 < end_quad ? 64 * unit + 4 * (quad + 1) : 64 * (unit + 1) + 4 * first_quad;
}

template <class A, DeepLayout<A> L, bool kAccumulate>
    requires TokensLayout<L, A>
struct DeepWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> sums) {
        write_quads(a, unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts, sums.data);
    }

    static void write_quads(const A & a, int unit, int first_quad, int end_quad,
                                   const Vector<uint8_t> * __restrict sums) {
        for (int quad = first_quad; quad < end_quad; quad++) {
            const int next = L::token(a, next_quad_row(unit, quad, first_quad, end_quad));
            if (next >= 0 && kAccumulate) {
                vector::prefetch_to_l2(L::out(a) + static_cast<size_t>(next) * L::out_stride(a), L::out_stride(a) * 4,
                                       L::out_stride(a) * 4, 4);
            }
            alignas(128) float row_scales[4];
            int tokens[4];
            for (int r = 0; r < 4; r++) {
                row_scales[r] = L::row_scales(a)[64 * unit + 4 * quad + r];
                tokens[r] = L::token(a, 64 * unit + 4 * quad + r);
            }
            if (tokens[0] < 0) continue;
            for (int cb = 0; cb < L::kN / 32; cb++) {
                Vector<float> rows[4];
                quad_values(sums + static_cast<size_t>(cb) * kSumVectors, quad, row_scales,
                            vector::load(L::column_scales(a) + 32 * cb),
                            L::bias(a) != nullptr ? vector::load(L::bias(a) + 32 * cb) : Vector<float>::zero(), rows);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    if (tokens[r] < 0) continue;
                    Vector<float> & out =
                        vector::vectors(L::out(a) + static_cast<size_t>(tokens[r]) * L::out_stride(a))[cb];
                    out = kAccumulate ? out + rows[r] : rows[r];
                }
            }
        }
    }
};

}
