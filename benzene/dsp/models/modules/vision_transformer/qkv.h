#pragma once

#include <concepts>
#include <cstdint>
#include <type_traits>

#include "dsp/models/modules/vision_transformer/norm.h"
#include "dsp/models/modules/vision_transformer/tensors.h"
#include "dsp/primitives/gemm_w8a8/multiply.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

using vector::VectorPair;
using Words = fp16::Words;

struct QkvValues {
    int layout_rows;
    const float * gamma;
    const float * beta;
    float epsilon;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    const float * qk_norm;
    Rope rope;
    int blocks;
};

struct QkvInput {
    using Element = float;
};

struct QkvRowMap {
    using Element = int;
};

struct QkvPositions {
    using Element = int16_t;
};

struct QkvRowScales {
    using Element = float;
};

struct QkvQueryTiles {
    using Element = _Float16;
};

struct QkvKeyTiles {
    using Element = _Float16;
};

struct QkvValueTiles {
    using Element = _Float16;
};

struct QkvGates {
    using Element = float;
};

template <bool kPositioned, class... Gates>
using QkvPlaced = std::conditional_t<
    kPositioned,
    schedule::Placed<QkvValues, schedule::Reads<QkvInput>, schedule::Reads<QkvRowMap>, schedule::Reads<QkvPositions>,
                     schedule::Writes<QkvRowScales>, schedule::Writes<QkvQueryTiles>, schedule::Writes<QkvKeyTiles>,
                     schedule::Writes<QkvValueTiles>, Gates...>,
    schedule::Placed<QkvValues, schedule::Reads<QkvInput>, schedule::Reads<QkvRowMap>, schedule::Writes<QkvRowScales>,
                     schedule::Writes<QkvQueryTiles>, schedule::Writes<QkvKeyTiles>, schedule::Writes<QkvValueTiles>,
                     Gates...>>;

template <bool kPositioned, bool kGated>
using QkvUses = std::conditional_t<kGated, QkvPlaced<kPositioned, schedule::Writes<QkvGates>>, QkvPlaced<kPositioned>>;

template <int kGroupsValue, int kWidth, bool kHeadStripes, bool kPositioned>
struct QkvLayout {
    static constexpr int kGroups = kGroupsValue;
    static constexpr int kHidden = kWidth;
    static constexpr int kK = kWidth;
    static constexpr int kN = kGroups * kWidth;
    using Uses = QkvUses<kPositioned, kGroups == 4>;
    struct Tiles : int8::Buffer<kHidden / 32> {};
    struct Sums : int8::SumBuffer<kGroups * kHidden / 32> {};
    static const uint8_t * stream(const Uses & a) { return a.stream; }
    static const float * gamma(const Uses & a) { return a.gamma; }
    static const float * beta(const Uses & a) { return a.beta; }
    static float epsilon(const Uses & a) { return a.epsilon; }
    static const float * x(const Uses & a) { return a.template read<QkvInput>(); }
    static float * row_scales(const Uses & a) { return a.template write<QkvRowScales>(); }
    static int token(const Uses & a, int row) { return row < a.layout_rows ? a.template read<QkvRowMap>()[row] : -1; }
    static int layout_rows(const Uses & a) { return a.layout_rows; }
    static const float * column_scales(const Uses & a) { return a.column_scales; }
    static const float * bias(const Uses & a) { return a.bias; }
    static const float * qk_norm(const Uses & a) { return a.qk_norm; }
    static const Rope & rope(const Uses & a) {
        if constexpr (kPositioned) {
            return a.rope;
        } else {
            static constexpr Rope kNone{};
            return kNone;
        }
    }
    static const int16_t * positions(const Uses & a) {
        if constexpr (kPositioned) {
            return a.template read<QkvPositions>();
        } else {
            return nullptr;
        }
    }
    static _Float16 * queries(const Uses & a) { return a.template write<QkvQueryTiles>(); }
    static _Float16 * keys(const Uses & a) { return a.template write<QkvKeyTiles>(); }
    static _Float16 * values(const Uses & a) { return a.template write<QkvValueTiles>(); }
    static float * gates(const Uses & a) {
        if constexpr (kGroups == 4) {
            return a.template write<QkvGates>();
        } else {
            return nullptr;
        }
    }
    static int blocks(const Uses & a) { return a.blocks; }
    static HeadStripes<> stripes(const Uses & a) {
        if constexpr (kHeadStripes) {
            return head_stripes<kWidth / kHeadDimensions>(a.blocks);
        } else {
            return {kWidth / kHeadDimensions, a.blocks, a.blocks, 1};
        }
    }
};

[[gnu::always_inline]] inline Vector<float> quad_sums(const Vector<float> (&s)[4]) {
    const VectorPair<float> p01 = vector::interleave(s[1], s[0]);
    const VectorPair<float> p23 = vector::interleave(s[3], s[2]);
    const VectorPair<float> p = vector::interleave_chunks<8>(p23.low() + p23.high(), p01.low() + p01.high());
    Vector<float> u = p.low() + p.high();
    u = u + rotate_right_bytes(u, 64);
    u = u + rotate_right_bytes(u, 32);
    return u + rotate_right_bytes(u, 16);
}

[[gnu::always_inline]] inline void broadcast_quad(Vector<float> v, Vector<float> (&out)[4]) {
    const VectorPair<float> rows = vector::deinterleave(v, v);
    const VectorPair<float> even = vector::deinterleave(rows.low(), rows.low());
    const VectorPair<float> odd = vector::deinterleave(rows.high(), rows.high());
    out[0] = even.low();
    out[1] = odd.low();
    out[2] = even.high();
    out[3] = odd.high();
}

[[gnu::always_inline]] inline void normalize_heads(Vector<float> (&v)[2][4], const Vector<float> (&gamma)[2],
                                                   const Vector<float> (&beta)[2]) {
    Vector<float> s[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) s[r] = v[0][r] + v[1][r];
    Vector<float> mean[4];
    broadcast_quad(quad_sums(s) * (1.0f / kHeadDimensions), mean);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        v[0][r] = v[0][r] - mean[r];
        v[1][r] = v[1][r] - mean[r];
        s[r] = v[0][r] * v[0][r] + v[1][r] * v[1][r];
    }
    Vector<float> inverse[4];
    broadcast_quad(vector::precise_reciprocal_square_root(quad_sums(s) * (1.0f / kHeadDimensions) + 1e-5f), inverse);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
#pragma clang loop unroll(full)
        for (int t = 0; t < 2; t++) v[t][r] = v[t][r] * inverse[r] * gamma[t] + beta[t];
    }
}

template <int kAxes>
[[gnu::always_inline]] inline void rope_lanes(const Rope & rope, const int16_t * positions, int row, int t,
                                              Vector<float> & cosines, Vector<float> & sines) {
    if constexpr (kAxes == 2) {
        const float * angles = rope.tables[0] + static_cast<size_t>(positions[2 * row + t]) * kRopeTableValues;
        cosines = vector::load(angles);
        sines = vector::load(angles + 32);
        return;
    }
#pragma clang loop unroll(full)
    for (int axis = 0; axis < 3; axis++) {
        const float * angles = rope.tables[axis] + (static_cast<size_t>(positions[3 * row + axis]) * 2 + t) * 64;
        cosines = axis == 0 ? vector::load(angles) : cosines * vector::load(angles);
        sines = axis == 0 ? vector::load(angles + 32) : sines + vector::load(angles + 32);
    }
}

template <class L, class A>
concept QkvOutputLayout = gemm_w8a8::DeepLayout<L, A> && requires(const A & a) {
    { L::kGroups } -> std::convertible_to<int>;
    { L::kHidden } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
    { L::stripes(a) } -> std::convertible_to<HeadStripes<>>;
    { L::layout_rows(a) } -> std::convertible_to<int>;
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::qk_norm(a) } -> std::convertible_to<const float *>;
    { L::rope(a) } -> std::convertible_to<const Rope &>;
    { L::positions(a) } -> std::convertible_to<const int16_t *>;
    { L::queries(a) } -> std::convertible_to<_Float16 *>;
    { L::keys(a) } -> std::convertible_to<_Float16 *>;
    { L::values(a) } -> std::convertible_to<_Float16 *>;
};

template <class L, class A>
concept GateLayout = requires(const A & a) {
    { L::gates(a) } -> std::convertible_to<float *>;
};

template <class A, QkvOutputLayout<A> L>
    requires(L::kGroups != 4 || GateLayout<L, A>)
struct QkvTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kWidthHeads = L::kHidden / kHeadDimensions;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> sums) {
        if (L::stripes(a).count == 1) {
            unit_tiles<false>(a, unit, part, sums);
        } else {
            striped_unit_tiles(a, unit, part, sums);
        }
    }

    template <int kParts>
    [[gnu::noinline]] static void striped_unit_tiles(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                                                     schedule::In<typename L::Sums> sums) {
        unit_tiles<true>(a, unit, part, sums);
    }

    template <bool kStriped, int kParts>
    [[gnu::always_inline]] static void unit_tiles(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                                                  schedule::In<typename L::Sums> sums) {
        const HeadStripes<> stripes = L::stripes(a);
        const int unit_index = unit.index;
        for (int half = 0; half < 2; half++) {
            const int block = 2 * unit_index + half;
            if (block >= L::blocks(a)) break;
            for (int head = part.index * kWidthHeads / kParts; head < (part.index + 1) * kWidthHeads / kParts; head++) {
                for (int group = 0; group < 3; group++) {
                    if constexpr (kStriped) {
                        striped_tiles(a, sums.data, block, half, head, group, stripes);
                    } else {
                        head_tiles(a, sums.data, block, half, head, group);
                    }
                }
                if constexpr (L::kGroups == 4) head_gates(a, sums.data, block, half, head);
            }
        }
    }

    static void head_gates(const A & a, const Vector<uint8_t> * sums, int block, int half, int head) {
        const int first_block = 3 * (L::kHidden / 32) + head * kHeadTiles;
        for (int quad = 0; quad < 8; quad++) {
#pragma clang loop unroll(full)
            for (int t = 0; t < 2; t++) {
                Vector<float> v[4];
                int8::quad_values(sums + static_cast<size_t>(first_block + t) * int8::kSumVectors, 8 * half + quad,
                                  L::row_scales(a) + 32 * block + 4 * quad,
                                  vector::load(L::column_scales(a) + 32 * (first_block + t)),
                                  vector::load(L::bias(a) + 32 * (first_block + t)), v);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    vector::vectors(L::gates(a) +
                                    (static_cast<size_t>(head) * L::layout_rows(a) + 32 * block + 4 * quad + r) *
                                        kHeadDimensions)[t] = vector::sigmoid(v[r]);
                }
            }
        }
    }

    static void head_tiles(const A & a, const Vector<uint8_t> * sums, int block, int half, int head, int group) {
        Words words[32];
        group_words(a, sums, block, half, head, group, words);
        group_tiles<false>(a, {kWidthHeads, L::blocks(a), L::blocks(a), 1}, block, head, group, words);
    }

    static void striped_tiles(const A & a, const Vector<uint8_t> * sums, int block, int half, int head, int group,
                              const HeadStripes<> & stripes) {
        Words words[32];
        group_words(a, sums, block, half, head, group, words);
        group_tiles<true>(a, stripes, block, head, group, words);
    }

    [[gnu::always_inline]] static void group_words(const A & a, const Vector<uint8_t> * sums, int block, int half,
                                                   int head, int group, Words (&words)[32]) {
        const bool norm = group < 2 && L::qk_norm(a) != nullptr;
        const int axes = group < 2 ? L::rope(a).axes : 0;
        if (norm) {
            if (axes == 2) {
                group_quads<true, 2>(a, sums, block, half, head, group, words);
            } else if (axes != 0) {
                group_quads<true, 3>(a, sums, block, half, head, group, words);
            } else {
                group_quads<true, 0>(a, sums, block, half, head, group, words);
            }
        } else if (axes == 2) {
            group_quads<false, 2>(a, sums, block, half, head, group, words);
        } else if (axes != 0) {
            group_quads<false, 3>(a, sums, block, half, head, group, words);
        } else {
            group_quads<false, 0>(a, sums, block, half, head, group, words);
        }
    }

    template <bool kNorm, int kAxes>
    [[gnu::always_inline]] static void group_quads(const A & a, const Vector<uint8_t> * sums, int block, int half,
                                                   int head, int group, Words (&words)[32]) {
        const float * row_scales = L::row_scales(a) + 32 * block;
        const int first_block = group * (L::kHidden / 32) + head * kHeadTiles;
        const Vector<float> scales[2] = {vector::load(L::column_scales(a) + 32 * first_block),
                                         vector::load(L::column_scales(a) + 32 * first_block + 32)};
        const Vector<float> biases[2] = {vector::load(L::bias(a) + 32 * first_block),
                                         vector::load(L::bias(a) + 32 * first_block + 32)};
        Vector<float> gamma[2];
        Vector<float> beta[2];
        if constexpr (kNorm) {
            for (int t = 0; t < 2; t++) {
                gamma[t] = vector::load_unaligned(L::qk_norm(a) + 128 * group + 32 * t);
                beta[t] = vector::load_unaligned(L::qk_norm(a) + 128 * group + 64 + 32 * t);
            }
        }
        for (int pair = 0; pair < 8; pair += 2) {
            Vector<float> v[2][2][4];
#pragma clang loop unroll(full)
            for (int p = 0; p < 2; p++) {
#pragma clang loop unroll(full)
                for (int t = 0; t < 2; t++) {
                    int8::quad_values(sums + static_cast<size_t>(first_block + t) * int8::kSumVectors,
                                      8 * half + pair + p, row_scales + 4 * (pair + p), scales[t], biases[t], v[p][t]);
                }
            }
            if constexpr (kNorm) {
                normalize_heads(v[0], gamma, beta);
                normalize_heads(v[1], gamma, beta);
            }
#pragma clang loop unroll(full)
            for (int p = 0; p < 2; p++) {
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    if constexpr (kAxes != 0) {
                        const int row = 32 * block + 4 * (pair + p) + r;
#pragma clang loop unroll(full)
                        for (int t = 0; t < 2; t++) {
                            Vector<float> cosines;
                            Vector<float> sines;
                            rope_lanes<kAxes>(L::rope(a), L::positions(a), row, t, cosines, sines);
                            v[p][t][r] = v[p][t][r] * cosines + rotate_right_bytes(v[p][t][r], 64) * sines;
                        }
                    }
                    words[4 * (pair + p) + r] = vector::reinterpret<uint32_t>(to_float16(v[p][0][r], v[p][1][r]));
                }
            }
        }
    }

    template <bool kStriped>
    [[gnu::always_inline]] static void group_tiles(const A & a, const HeadStripes<> & stripes, int block, int head,
                                                   int group, Words (&words)[32]) {
        const size_t head_block = static_cast<size_t>(head) * L::blocks(a) + block;
        if (group == 1) {
            const size_t key_block = kStriped ? stripes.head_block(head, block) : head_block;
            Vector<_Float16> * tiles = vector::vectors(L::keys(a) + key_block * kHeadTiles * fp16::kHalfwords);
            for (int line = 0; line < 16; line++) {
                const VectorPair<_Float16> lines = fp16::lines_of_rows(
                    vector::reinterpret<_Float16>(words[2 * line]), vector::reinterpret<_Float16>(words[2 * line + 1]));
                tiles[line] = lines.low();
                tiles[fp16::kVectors + line] = lines.high();
            }
        } else if (group == 0) {
            Vector<_Float16> * tiles = vector::vectors(L::queries(a) + head_block * kHeadTiles * fp16::kHalfwords);
            fp16::transpose_rows(words, tiles, tiles + fp16::kVectors);
        } else {
            Vector<_Float16> * first =
                vector::vectors(L::values(a) + stripes.value_tile<kStriped>(head, 0, block) * fp16::kHalfwords);
            fp16::transpose_rows(words, first, first + static_cast<size_t>(stripes.stripe) * fp16::kVectors);
        }
    }
};

struct QkvRowUnits {
    static int units(const QkvValues & a) { return row_units(a.layout_rows); }
};

template <int kGroups, int kWidth, bool kHeadStripes, bool kPositioned = false>
using QkvSchedule = schedule::Pipeline<
    QkvUses<kPositioned, kGroups == 4>,
    schedule::Chain<schedule::Stage<NormTiles<QkvUses<kPositioned, kGroups == 4>,
                                              QkvLayout<kGroups, kWidth, kHeadStripes, kPositioned>>,
                                    schedule::OnWorkers<1>, schedule::Split<4>, schedule::Ring<12>>,
                    schedule::Stage<gemm_w8a8::DeepMultiply<QkvUses<kPositioned, kGroups == 4>,
                                                            QkvLayout<kGroups, kWidth, kHeadStripes, kPositioned>>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<QkvTiles<QkvUses<kPositioned, kGroups == 4>,
                                             QkvLayout<kGroups, kWidth, kHeadStripes, kPositioned>>,
                                    schedule::OnWorkers<0>, schedule::Split<4>>>,
    QkvRowUnits>;

inline QkvValues block_qkv(const BlockValues & a, int layout_rows, float epsilon, const float * qk_norm,
                           const Rope & rope) {
    return {layout_rows,
            a.layer.part<float>(block_part::kNorm1Gamma),
            a.layer.part<float>(block_part::kNorm1Beta),
            epsilon,
            a.layer.part<uint8_t>(block_part::kQkvWeights),
            a.layer.part<float>(block_part::kQkvScales),
            a.layer.part<float>(block_part::kQkvBias),
            qk_norm,
            rope,
            layout_rows / 32};
}

template <class Rows, float kEpsilon>
struct PlainQkv {
    static QkvValues of(const BlockValues & a) { return block_qkv(a, Rows::layout_rows(a), kEpsilon, nullptr, Rope{}); }
};

template <class Rows, float kEpsilon>
struct RopeQkv {
    static QkvValues of(const BlockValues & a) {
        return block_qkv(a, Rows::layout_rows(a), kEpsilon, a.layer.part<float>(block_part::kQkNorm),
                         Rope{2, {kRopeTable.data()}});
    }
};

template <int kWidth, class Rows, float kEpsilon>
using PlainQkvEntry = schedule::Bound<QkvSchedule<3, kWidth, true>, PlainQkv<Rows, kEpsilon>, Tokens<kWidth>, Rows,
                                      RowScales, QueryTiles<kWidth>, KeyTiles<kWidth>, ValueTiles<kWidth>>;

template <class Rows, class Positions, float kEpsilon>
using RopeQkvEntry =
    schedule::Bound<QkvSchedule<3, kHidden, true, true>, RopeQkv<Rows, kEpsilon>, Tokens<kHidden>, Rows, Positions,
                    RowScales, QueryTiles<kHidden>, KeyTiles<kHidden>, ValueTiles<kHidden>>;

}
