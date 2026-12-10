#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/primitives/gemm_w8a8.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::vision_transformer {

constexpr int kHidden = 1024;
constexpr int kHeads = 16;
constexpr int kHeadDimensions = 64;
constexpr int kMlpHidden = 4096;
constexpr int kNarrowWidth = 768;
constexpr int kMaximumFrames = 64;
constexpr int kMlpChunkTokens = 16384;

struct Rope {
    int axes;
    const int16_t * positions;
    const float * tables[3];
};

constexpr int kRopeTablePositions = 128;
constexpr int kRopeTableValues = 64;
alignas(128) extern const std::array<float, kRopeTablePositions * kRopeTableValues> kRopeTable;

namespace block_part = protocol::vision_transformer::block_part;
namespace gemm_w8a8 = primitives::gemm_w8a8;
namespace int8 = tile::int8;
namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
namespace gemm_fp16 = primitives::gemm_fp16;
namespace activations = primitives::activations;
using protocol::vision_transformer::BlockKind;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
using Words = fp16::Words;

constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kKeyPass = 2048;
constexpr int kPassBlocks = kKeyPass / 32;

template <int kDTiles = kHeadTiles>
struct HeadStripes {
    int heads;
    int blocks;
    int stripe;
    int count;
    template <bool kStriped = true>
    constexpr int first_block(int block) const {
        int first = 0;
        if constexpr (kStriped) {
            for (int step = count >> 1; step > 0; step >>= 1) {
                if (first + step * stripe <= block) first += step * stripe;
            }
        }
        return first;
    }
    template <bool kStriped = true>
    constexpr size_t head_block(int head, int block) const {
        return static_cast<size_t>(head) * stripe + block +
               static_cast<size_t>(first_block<kStriped>(block)) * (heads - 1);
    }
    template <bool kStriped = true>
    constexpr size_t value_tile(int head, int tile, int block) const {
        return static_cast<size_t>(kDTiles * head + tile) * stripe + block +
               static_cast<size_t>(first_block<kStriped>(block)) * (kDTiles * heads - 1);
    }
};

constexpr size_t kL2SetSpan = 128 * 1024;
constexpr int kL2Ways = 8;
constexpr int kQkvTensors = 3;

template <int kDTiles = kHeadTiles>
constexpr int l2_block_span() {
    return static_cast<int>((kL2SetSpan / fp16::kBytes) / (kDTiles & -kDTiles));
}

template <int kDTiles = kHeadTiles>
constexpr int heads_per_set(int heads, int stride) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    int common = 1;
    while (common < kSpan && stride % (2 * common) == 0) common *= 2;
    const int offsets = kSpan / common;
    return (heads + offsets - 1) / offsets;
}

template <int kDTiles = kHeadTiles, int kTensors = kQkvTensors>
constexpr int stripe_factor(int heads) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    for (int factor = 1; factor <= kSpan; factor *= 2) {
        if (kTensors * heads_per_set<kDTiles>(heads, factor) > kL2Ways) return factor;
    }
    return 0;
}

template <int kDTiles = kHeadTiles, int kTensors = kQkvTensors>
constexpr int query_factor(int heads) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    for (int factor = 1; factor <= kSpan; factor *= 2) {
        if (heads_per_set<kDTiles>(heads, factor) + kTensors - 1 > kL2Ways) return factor;
    }
    return 0;
}

template <int kDTiles = kHeadTiles>
constexpr int stripe_bits(int heads) {
    constexpr int kSpan = l2_block_span<kDTiles>();
    int bits = 0;
    while ((2 << bits) <= kSpan && heads_per_set<kDTiles>(heads, 2 << bits) <= 1) bits++;
    return bits;
}

template <int kHeads, int kDTiles = kHeadTiles, int kTensors = kQkvTensors, bool kUnstripedQueries = true>
constexpr HeadStripes<kDTiles> head_stripes(int blocks) {
    constexpr int kFactor = stripe_factor<kDTiles, kTensors>(kHeads);
    constexpr int kQueryFactor = kUnstripedQueries ? query_factor<kDTiles, kTensors>(kHeads) : 0;
    constexpr int kStripeBits = stripe_bits<kDTiles>(kHeads);
    if (kFactor == 0 || blocks <= 0 || blocks % kFactor != 0 || (kQueryFactor != 0 && blocks % kQueryFactor == 0)) {
        return {kHeads, blocks, blocks, 1};
    }
    const int halvings = std::countr_zero(static_cast<unsigned>(blocks)) - kStripeBits;
    const int stripe = blocks >> halvings;
    if (static_cast<size_t>(kHeads) * stripe * kDTiles * fp16::kBytes > runtime::DmaDescriptor::kMaximumStride) {
        return {kHeads, blocks, blocks, 1};
    }
    return {kHeads, blocks, stripe, 1 << halvings};
}

template <int kDTiles = kHeadTiles>
inline schedule::Transfer head_transfer(const _Float16 * keys, const _Float16 * values, const HeadStripes<kDTiles> & s,
                                        int head, int part, size_t key_offset, size_t value_offset) {
    if (s.count == 1) {
        const uint32_t bytes = static_cast<uint32_t>(s.blocks) * kDTiles * fp16::kBytes;
        return {part == 0 ? key_offset : value_offset,
                (part == 0 ? keys : values) + static_cast<size_t>(head) * s.blocks * kDTiles * fp16::kHalfwords,
                bytes,
                1,
                bytes,
                bytes};
    }
    const uint32_t tile_row = static_cast<uint32_t>(s.stripe) * fp16::kBytes;
    const uint32_t stride = static_cast<uint32_t>(s.heads) * kDTiles * tile_row;
    const uint32_t rows = static_cast<uint32_t>(s.count);
    if (part == 0) {
        return {key_offset,
                keys + s.head_block(head, 0) * kDTiles * fp16::kHalfwords,
                kDTiles * tile_row,
                rows,
                kDTiles * tile_row,
                stride};
    }
    const int tile = part - 1;
    return {value_offset + static_cast<size_t>(tile) * s.blocks * fp16::kBytes,
            values + s.value_tile(head, tile, 0) * fp16::kHalfwords,
            tile_row,
            rows,
            tile_row,
            stride};
}

template <int kDTiles = kHeadTiles>
constexpr int head_transfers(const HeadStripes<kDTiles> & s) {
    return s.count == 1 ? 2 : 1 + kDTiles;
}

using QuadScratch = schedule::Scratch<Vector<_Float16>, 4 * kMlpHidden / 64>;

inline int row_units(int rows) {
    return (rows + 63) / 64;
}

template <class L>
inline constexpr size_t kQuadBytes = static_cast<size_t>(4) * L::kHidden * 4;
template <class L>
struct QuadSlots : schedule::LaneSlots<kQuadBytes<L>, schedule::kLaneSlots> {};

template <class L, class A>
concept RowNormLayout = requires(const A & a, int row) {
    { L::kHidden } -> std::convertible_to<int>;
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::token(a, row) } -> std::convertible_to<int>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::epsilon(a) } -> std::convertible_to<float>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires RowNormLayout<L, A>
[[gnu::always_inline]] inline void staged_norm_tiles(const A & a, int unit, int first_quad, int end_quad,
                                                     Vector<uint8_t> * tiles, Vector<_Float16> * scratch,
                                                     runtime::DmaRing & lane_ring,
                                                     schedule::Local<QuadSlots<L>> slots) {
    const Vector<float> * gamma = vector::vectors(L::gamma(a));
    const Vector<float> * beta = vector::vectors(L::beta(a));
    const float * x = L::x(a);
    float * row_scales = L::row_scales(a);
    schedule::Lane lane(lane_ring, slots, runtime::DmaBypass::kDestination);
    runtime::DmaRing & ring = lane.ring();
    int rows_of[QuadSlots<L>::kSlots];
    const auto push = [&](int quad) {
        auto * slot = reinterpret_cast<float *>(lane.slot(quad - first_quad));
        int rows = 0;
        for (int r = 0; r < 4; r++) {
            const int token = L::token(a, 64 * unit + 4 * quad + r);
            if (token < 0 || rows != r) continue;
            ring.push_contiguous(slot + r * L::kHidden, x + static_cast<size_t>(token) * L::kHidden, L::kHidden * 4);
            rows = r + 1;
        }
        rows_of[(quad - first_quad) % QuadSlots<L>::kSlots] = rows;
    };
    for (int quad = first_quad; quad < end_quad && quad < first_quad + QuadSlots<L>::kSlots - 1; quad++) push(quad);
    for (int quad = first_quad; quad < end_quad; quad++) {
        const int rows = rows_of[(quad - first_quad) % QuadSlots<L>::kSlots];
        for (int r = 0; r < rows; r++) ring.pop();
        if (quad + QuadSlots<L>::kSlots - 1 < end_quad) push(quad + QuadSlots<L>::kSlots - 1);
        auto * slot = reinterpret_cast<Vector<float> *>(lane.slot(quad - first_quad));
        const Vector<_Float16> * quad_rows[4];
        Vector<_Float16> * outputs[4];
        Vector<float> * inputs[4];
        for (int r = 0; r < 4; r++) {
            outputs[r] = scratch + r * (L::kHidden / 64);
            quad_rows[r] = outputs[r];
            inputs[r] = slot + static_cast<size_t>(r) * (L::kHidden / 32);
        }
        float quad_scales[4];
        if (rows > 0) {
            int8::normalize_and_quantize_quad<L::kHidden>(inputs, rows, gamma, beta, L::epsilon(a), outputs,
                                                          tiles + quad, quad_scales);
        } else {
            int8::quantize_quad<L::kHidden>(quad_rows, 0, tiles + quad, quad_scales);
        }
        for (int r = 0; r < 4; r++) row_scales[64 * unit + 4 * quad + r] = quad_scales[r];
    }
}

template <class A, RowNormLayout<A> L>
    requires gemm_w8a8::DeepLayout<L, A>
struct NormTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<typename L::Tiles> tiles, schedule::Local<QuadScratch> scratch,
                    schedule::Local<schedule::LaneRing> ring, schedule::Local<QuadSlots<L>> slots) {
        staged_norm_tiles<L>(a, unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts, tiles.data,
                             scratch.data, *ring.data, slots);
    }
};

struct QkvArguments {
    const float * x;
    const int * rows;
    int layout_rows;
    const float * gamma;
    const float * beta;
    float epsilon;
    float * row_scales;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    const float * qk_norm;
    Rope rope;
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
    float * gates;
    int blocks;
};

template <int kGroupsValue, int kWidth, bool kHeadStripes>
struct QkvLayout {
    static constexpr int kGroups = kGroupsValue;
    static constexpr int kHidden = kWidth;
    static constexpr int kK = kWidth;
    static constexpr int kN = kGroups * kWidth;
    struct Tiles : int8::Buffer<kHidden / 32> {};
    struct Sums : int8::SumBuffer<kGroups * kHidden / 32> {};
    static const uint8_t * stream(const QkvArguments & a) { return a.stream; }
    static const float * gamma(const QkvArguments & a) { return a.gamma; }
    static const float * beta(const QkvArguments & a) { return a.beta; }
    static float epsilon(const QkvArguments & a) { return a.epsilon; }
    static const float * x(const QkvArguments & a) { return a.x; }
    static float * row_scales(const QkvArguments & a) { return a.row_scales; }
    static int token(const QkvArguments & a, int row) { return row < a.layout_rows ? a.rows[row] : -1; }
    static int layout_rows(const QkvArguments & a) { return a.layout_rows; }
    static const float * column_scales(const QkvArguments & a) { return a.column_scales; }
    static const float * bias(const QkvArguments & a) { return a.bias; }
    static const float * qk_norm(const QkvArguments & a) { return a.qk_norm; }
    static const Rope & rope(const QkvArguments & a) { return a.rope; }
    static _Float16 * queries(const QkvArguments & a) { return a.queries; }
    static _Float16 * keys(const QkvArguments & a) { return a.keys; }
    static _Float16 * values(const QkvArguments & a) { return a.values; }
    static float * gates(const QkvArguments & a) { return a.gates; }
    static int blocks(const QkvArguments & a) { return a.blocks; }
    static HeadStripes<> stripes(const QkvArguments & a) {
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
[[gnu::always_inline]] inline void rope_lanes(const Rope & rope, int row, int t, Vector<float> & cosines,
                                              Vector<float> & sines) {
    if constexpr (kAxes == 2) {
        const float * angles = rope.tables[0] + static_cast<size_t>(rope.positions[2 * row + t]) * kRopeTableValues;
        cosines = vector::load(angles);
        sines = vector::load(angles + 32);
        return;
    }
#pragma clang loop unroll(full)
    for (int axis = 0; axis < 3; axis++) {
        const float * angles = rope.tables[axis] + (static_cast<size_t>(rope.positions[3 * row + axis]) * 2 + t) * 64;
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
                            rope_lanes<kAxes>(L::rope(a), row, t, cosines, sines);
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
    static int units(const QkvArguments & a) { return row_units(a.layout_rows); }
};

template <int kGroups, int kWidth, bool kHeadStripes>
using QkvSchedule = schedule::Pipeline<
    QkvArguments,
    schedule::Chain<schedule::Stage<NormTiles<QkvArguments, QkvLayout<kGroups, kWidth, kHeadStripes>>,
                                    schedule::OnWorkers<1>, schedule::Split<4>, schedule::Ring<12>>,
                    schedule::Stage<gemm_w8a8::DeepMultiply<QkvArguments, QkvLayout<kGroups, kWidth, kHeadStripes>>,
                                    schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<QkvTiles<QkvArguments, QkvLayout<kGroups, kWidth, kHeadStripes>>,
                                    schedule::OnWorkers<0>, schedule::Split<4>>>,
    QkvRowUnits>;

struct AttentionArguments {
    const _Float16 * queries;
    _Float16 * outputs;
    float * state;
    int head;
    int blocks;
    int segment_blocks;
    int segment_tokens;
    int pass_first;
    bool single;
    bool first_pass;
};

struct HeadTiles {
    const _Float16 * keys;
    const _Float16 * values;
    HeadStripes<> stripes;
};

struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = HeadTiles;
    static int transfers(const Source & s, int) { return head_transfers(s.stripes); }
    [[gnu::always_inline]] static schedule::Transfer transfer(const Source & s, int head, int part) {
        return head_transfer(s.keys, s.values, s.stripes, head, part, 0,
                             static_cast<size_t>(s.stripes.blocks) * kHeadTiles * fp16::kBytes);
    }
    static int segment(const AttentionArguments & a, int) { return a.head; }
};

template <int kPassBlocksValue, class KeyValuesStream = HeadKeyValues>
struct AttentionLayout {
    static constexpr int kDTiles = kHeadTiles;
    static constexpr int kPass = kPassBlocksValue;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kPass> {};
    struct Probabilities : fp16::Buffer<kPass + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    static attention::KeyRange keys(const AttentionArguments & a, int unit) {
        const int first = unit / a.segment_blocks * a.segment_blocks + a.pass_first;
        int keys = a.segment_tokens - 32 * a.pass_first;
        keys = keys < 32 * kPass ? keys : 32 * kPass;
        return {(keys + 31) / 32, keys, static_cast<size_t>(first) * kHeadTiles, static_cast<size_t>(first)};
    }
    using KeyValues = KeyValuesStream;
    static size_t value_offset(const AttentionArguments & a) { return static_cast<size_t>(a.blocks) * kHeadTiles * 16; }
    static int value_stride(const AttentionArguments & a) { return a.blocks; }
    static const _Float16 * queries(const AttentionArguments & a) { return a.queries; }
    static _Float16 * outputs(const AttentionArguments & a) { return a.outputs; }
    static float * state(const AttentionArguments & a) { return a.state; }
    static int head(const AttentionArguments & a) { return a.head; }
    static int blocks(const AttentionArguments & a) { return a.blocks; }
    static int segment_blocks(const AttentionArguments & a) { return a.segment_blocks; }
    static int pass_first(const AttentionArguments & a) { return a.pass_first; }
    static bool single(const AttentionArguments & a) { return a.single; }
    static bool first_pass(const AttentionArguments & a) { return a.first_pass; }
    static float * pass_statistics(const AttentionArguments & a, int block) {
        return a.state + static_cast<size_t>(a.blocks) * 32 * kHeadDimensions + static_cast<size_t>(block) * 4 * 32;
    }
};

template <class L, class A>
concept QueryLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
    { L::head(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <class A, QueryLayout<A> L>
    requires attention::Shaped<L>
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const size_t head_block = static_cast<size_t>(L::head(a)) * L::blocks(a) + unit.index;
        const Vector<_Float16> * tiles = vector::vectors(L::queries(a) + head_block * kHeadTiles * fp16::kHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class L, class A>
concept PassLayout = requires(const A & a, int block) {
    { L::single(a) } -> std::convertible_to<bool>;
    { L::pass_statistics(a, block) } -> std::convertible_to<float *>;
};

template <class A, PassLayout<A> L>
    requires attention::RangeLayout<L, A>
struct PassSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Scores> in,
                    schedule::Out<typename L::Probabilities> out) {
        const attention::KeyRange range = L::keys(a, unit.index);
        if (L::single(a)) {
            tile::attention::softmax(in.data, range.keys, out.data);
            return;
        }
        Vector<float> statistics[2];
        tile::attention::softmax(in.data, range.keys, out.data, statistics);
        float * s = L::pass_statistics(a, unit.index);
        vector::store(s, statistics[0]);
        vector::store(s + 32, statistics[1]);
    }
};

template <class L, class A>
concept HeadRowsLayout = PassLayout<L, A> && requires(const A & a) {
    { L::kPass } -> std::convertible_to<int>;
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
    { L::state(a) } -> std::convertible_to<float *>;
    { L::head(a) } -> std::convertible_to<int>;
    { L::segment_blocks(a) } -> std::convertible_to<int>;
    { L::pass_first(a) } -> std::convertible_to<int>;
    { L::first_pass(a) } -> std::convertible_to<bool>;
};

template <class A, HeadRowsLayout<A> L, int kWidth>
    requires attention::Shaped<L>
struct WriteHeadRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in) {
        const int block = unit.index;
        Words rows[32];
        fp16::untranspose_rows(in.data, in.data + 16, rows);
        _Float16 * out = L::outputs(a) + static_cast<size_t>(32) * block * kWidth +
                         static_cast<size_t>(L::head(a)) * kHeadDimensions;
        if (L::single(a)) {
            for (int r = 0; r < 32; r++)
                vector::vectors(out + static_cast<size_t>(r) * kWidth)[0] = vector::reinterpret<_Float16>(rows[r]);
            return;
        }
        float * s = L::pass_statistics(a, block);
        const bool last = L::segment_blocks(a) - L::pass_first(a) <= L::kPass;
        alignas(128) float weights[2][32];
        tile::attention::merge_weights(L::first_pass(a), s, weights);
        for (int r = 0; r < 32; r++) {
            const VectorPair<float> merged = tile::attention::merge_row(
                vector::reinterpret<_Float16>(rows[r]), weights, r, L::first_pass(a),
                vector::vectors(L::state(a) + (static_cast<size_t>(32) * block + r) * kHeadDimensions));
            if (last)
                vector::vectors(out + static_cast<size_t>(r) * kWidth)[0] = to_float16(merged.low(), merged.high());
        }
    }
};

struct HeadBlockUnits {
    static int units(const AttentionArguments & a) { return a.blocks; }
};

template <int kPass, int kRing, int kWidth, class KeyValuesStream = HeadKeyValues>
using AttentionSchedule = schedule::Pipeline<
    AttentionArguments,
    schedule::Chain<
        schedule::Stage<LoadQueries<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::StreamedScores<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnDriver<0>, schedule::Ring<kRing>>,
        schedule::Stage<PassSoftmax<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnWorkers<1>, schedule::Ring<kRing>>,
        schedule::Stage<attention::StreamedValues<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteHeadRows<AttentionArguments, AttentionLayout<kPass, KeyValuesStream>, kWidth>,
                        schedule::OnWorkers<2>>>,
    HeadBlockUnits>;

constexpr int kLongPassBlocks = 272;

struct ProjectionArguments {
    const _Float16 * rows;
    const int * layout_rows;
    int tokens;
    const float * inverse_scale;
    float * row_scales;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    float * x;
};

template <int kK>
struct ProjectionTiles : int8::Buffer<kK / 32> {};

template <int kKValue, int kNValue>
struct ProjectionLayout {
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    using Tiles = ProjectionTiles<kK>;
    struct Sums : int8::SumBuffer<kN / 32> {};
    static const uint8_t * stream(const ProjectionArguments & a) { return a.stream; }
    static float * row_scales(const ProjectionArguments & a) { return a.row_scales; }
    static const float * column_scales(const ProjectionArguments & a) { return a.column_scales; }
    static const float * bias(const ProjectionArguments & a) { return a.bias; }
    static float * out(const ProjectionArguments & a) { return a.x; }
    static int out_stride(const ProjectionArguments &) { return kN; }
    static int token(const ProjectionArguments & a, int row) { return row < a.tokens ? row : -1; }
    static const _Float16 * rows(const ProjectionArguments & a) { return a.rows; }
    static const int * layout_rows(const ProjectionArguments & a) { return a.layout_rows; }
    static int tokens(const ProjectionArguments & a) { return a.tokens; }
    static const float * inverse_scale(const ProjectionArguments & a) { return a.inverse_scale; }
};

template <class L, class A>
concept ScaledRowsLayout = requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const _Float16 *>;
    { L::layout_rows(a) } -> std::convertible_to<const int *>;
    { L::tokens(a) } -> std::convertible_to<int>;
    { L::inverse_scale(a) } -> std::convertible_to<const float *>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
};

template <class A, ScaledRowsLayout<A> L>
    requires gemm_w8a8::DeepLayout<L, A>
struct ScaledTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<typename L::Tiles> tiles, schedule::Local<QuadScratch> scratch) {
        Vector<_Float16> scale[L::kK / 64];
        for (int v = 0; v < L::kK / 64; v++) {
            scale[v] =
                to_float16(vector::load(L::inverse_scale(a) + 64 * v), vector::load(L::inverse_scale(a) + 64 * v + 32));
        }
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
    static int units(const ProjectionArguments & a) { return row_units(a.tokens); }
};

template <int kK, int kColumns, bool kAccumulate>
using ProjectionSchedule = schedule::Pipeline<
    ProjectionArguments,
    schedule::Chain<
        schedule::Stage<ScaledTiles<ProjectionArguments, ProjectionLayout<kK, kColumns>>, schedule::OnWorkers<0>,
                        schedule::Split<4>, schedule::Ring<3>>,
        schedule::Stage<gemm_w8a8::DeepMultiply<ProjectionArguments, ProjectionLayout<kK, kColumns>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_w8a8::DeepWriteRows<ProjectionArguments, ProjectionLayout<kK, kColumns>, kAccumulate>,
                        schedule::OnWorkers<1>, schedule::Split<4>>>,
    ProjectionRowUnits>;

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

struct Geometry {
    int frames;
    int tokens_per_frame;
    int special_tokens;
    int patch_rows;
    int patch_columns;
    int tokens;
    int padded_frame_tokens;
    int frame_layout_rows;
    int global_layout_rows;
};

constexpr Geometry frame_geometry(int frames, int tokens_per_frame, int patch_rows, int patch_columns,
                                  int special_tokens) {
    const int tokens = frames * tokens_per_frame;
    const int padded_frame_tokens = (tokens_per_frame + 31) / 32 * 32;
    return {frames,
            tokens_per_frame,
            special_tokens,
            patch_rows,
            patch_columns,
            tokens,
            padded_frame_tokens,
            frames * padded_frame_tokens,
            (tokens + 31) / 32 * 32};
}

constexpr bool geometry_fits(const Geometry & g) {
    return g.frames >= 1 && g.frames <= kMaximumFrames && g.special_tokens >= 0 &&
           g.tokens_per_frame == g.special_tokens + g.patch_rows * g.patch_columns && g.patch_rows >= 1 &&
           g.patch_columns >= 1 && g.patch_rows <= 126 && g.patch_columns <= 126;
}

constexpr int layout_rows(const Geometry & g) {
    return g.frame_layout_rows > g.global_layout_rows ? g.frame_layout_rows : g.global_layout_rows;
}

constexpr size_t mlp_chunk_rows(const Geometry & g) {
    const size_t tokens64 = static_cast<size_t>(g.tokens + 63) / 64 * 64;
    return tokens64 < static_cast<size_t>(kMlpChunkTokens) ? tokens64 : static_cast<size_t>(kMlpChunkTokens);
}

template <int kWidth>
constexpr size_t head_tile_bytes(const Geometry & g) {
    return static_cast<size_t>(kWidth / kHeadDimensions) * (layout_rows(g) / 32) * kHeadTiles * fp16::kBytes;
}

constexpr bool long_pass(int segment_blocks) {
    return segment_blocks > kPassBlocks && segment_blocks <= kLongPassBlocks;
}

template <int kWidth>
struct Tokens : schedule::Tensor<float> {
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(g.tokens) * kWidth * sizeof(float); }
};

template <int kWidth>
struct QueryTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) { return head_tile_bytes<kWidth>(g); }
};

template <int kWidth>
struct KeyTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) { return head_tile_bytes<kWidth>(g); }
};

template <int kWidth>
struct ValueTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) { return head_tile_bytes<kWidth>(g); }
};

struct AttentionState : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(layout_rows(g)) * (kHeadDimensions + 4) * sizeof(float);
    }
};

template <int kWidth>
struct AttentionRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(layout_rows(g)) * kWidth * sizeof(_Float16);
    }
};

struct RowScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const size_t rows64 = static_cast<size_t>(layout_rows(g) + 63) / 64 * 64;
        const size_t tokens = static_cast<size_t>(g.tokens) + 64;
        return (rows64 > tokens ? rows64 : tokens) * sizeof(float);
    }
};

template <int kWidth>
struct HiddenTiles : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const Geometry & g) { return mlp_chunk_rows(g) * 4 * kWidth; }
};

struct HiddenScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) { return (mlp_chunk_rows(g) + 64) * sizeof(float); }
};

struct FrameRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr int layout_rows(const Geometry & g) { return g.frame_layout_rows; }
    static constexpr int segment_blocks(const Geometry & g) { return g.padded_frame_tokens / 32; }
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(layout_rows(g)) * sizeof(int); }
};

struct GlobalRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr int layout_rows(const Geometry & g) { return g.global_layout_rows; }
    static constexpr int segment_blocks(const Geometry & g) { return g.global_layout_rows / 32; }
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(layout_rows(g)) * sizeof(int); }
};

struct TokenFrameRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(g.tokens) * sizeof(int); }
};

struct FramePositions : schedule::Tensor<int16_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(g.frame_layout_rows) * 2 * sizeof(int16_t);
    }
};

struct GlobalPositions : schedule::Tensor<int16_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(g.global_layout_rows) * 2 * sizeof(int16_t);
    }
};

template <class Rows, int kSlots>
struct HeadKeyValueSlots : HeadKeyValues {
    static constexpr schedule::Slots<HeadKeyValueSlots> slots(const Geometry & g) {
        return {kSlots, static_cast<size_t>(2) * (Rows::layout_rows(g) / 32) * kHeadTiles * fp16::kBytes};
    }
};

struct FrameRowTables {
    static runtime::Status run(
        const schedule::Placed<Geometry, schedule::Writes<FrameRows>, schedule::Writes<TokenFrameRows>> & a) {
        int * frame_rows = a.write<FrameRows>();
        int * token_frame_rows = a.write<TokenFrameRows>();
        for (int frame = 0; frame < a.frames; frame++) {
            for (int row = 0; row < a.padded_frame_tokens; row++) {
                frame_rows[frame * a.padded_frame_tokens + row] =
                    row < a.tokens_per_frame ? frame * a.tokens_per_frame + row : -1;
            }
            for (int token = 0; token < a.tokens_per_frame; token++) {
                token_frame_rows[frame * a.tokens_per_frame + token] = frame * a.padded_frame_tokens + token;
            }
        }
        return {};
    }
};

inline void write_rope_position(int16_t * positions, int row, int token, const Geometry & g) {
    const int patch = token - g.special_tokens;
    positions[2 * row] = static_cast<int16_t>(patch < 0 ? 0 : patch / g.patch_columns + 1);
    positions[2 * row + 1] = static_cast<int16_t>(patch < 0 ? 0 : patch % g.patch_columns + 1);
}

struct GlobalRowTable {
    static runtime::Status run(const schedule::Placed<Geometry, schedule::Writes<GlobalRows>> & a) {
        int * global_rows = a.write<GlobalRows>();
        for (int row = 0; row < a.global_layout_rows; row++) global_rows[row] = row < a.tokens ? row : -1;
        return {};
    }
};

inline void fill_frame_positions(int16_t * frame_positions, const Geometry & a) {
    for (int row = 0; row < a.frame_layout_rows; row++) {
        const int token = row % a.padded_frame_tokens;
        write_rope_position(frame_positions, row, token < a.tokens_per_frame ? token : 0, a);
    }
}

struct FramePositionTable {
    static runtime::Status run(const schedule::Placed<Geometry, schedule::Writes<FramePositions>> & a) {
        fill_frame_positions(a.write<FramePositions>(), a);
        return {};
    }
};

struct RopePositionTables {
    static runtime::Status run(
        const schedule::Placed<Geometry, schedule::Writes<FramePositions>, schedule::Writes<GlobalPositions>> & a) {
        int16_t * global_positions = a.write<GlobalPositions>();
        for (int row = 0; row < a.global_layout_rows; row++) {
            write_rope_position(global_positions, row, row < a.tokens ? row % a.tokens_per_frame : 0, a);
        }
        fill_frame_positions(a.write<FramePositions>(), a);
        return {};
    }
};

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

struct BlockValues : Geometry {
    LayerWeights layer;
};

template <class... Edges>
using Block = schedule::Placed<BlockValues, Edges...>;

inline QkvArguments block_qkv(const BlockValues & a, const float * x, const int * rows, int layout_rows, float epsilon,
                              const float * qk_norm, const Rope & rope, float * row_scales, _Float16 * queries,
                              _Float16 * keys, _Float16 * values) {
    QkvArguments q{};
    q.x = x;
    q.rows = rows;
    q.layout_rows = layout_rows;
    q.gamma = a.layer.part<float>(block_part::kNorm1Gamma);
    q.beta = a.layer.part<float>(block_part::kNorm1Beta);
    q.epsilon = epsilon;
    q.row_scales = row_scales;
    q.stream = a.layer.part<uint8_t>(block_part::kQkvWeights);
    q.column_scales = a.layer.part<float>(block_part::kQkvScales);
    q.bias = a.layer.part<float>(block_part::kQkvBias);
    q.qk_norm = qk_norm;
    q.rope = rope;
    q.queries = queries;
    q.keys = keys;
    q.values = values;
    q.gates = nullptr;
    q.blocks = layout_rows / 32;
    return q;
}

template <int kWidth, class Rows, float kEpsilon>
struct PlainQkv {
    static QkvArguments of(const Block<schedule::Reads<Tokens<kWidth>>, schedule::Reads<Rows>,
                                       schedule::Writes<RowScales>, schedule::Writes<QueryTiles<kWidth>>,
                                       schedule::Writes<KeyTiles<kWidth>>, schedule::Writes<ValueTiles<kWidth>>> & a) {
        const BlockValues & values = a;
        return block_qkv(values, a.template read<Tokens<kWidth>>(), a.template read<Rows>(), Rows::layout_rows(values),
                         kEpsilon, nullptr, Rope{}, a.template write<RowScales>(),
                         a.template write<QueryTiles<kWidth>>(), a.template write<KeyTiles<kWidth>>(),
                         a.template write<ValueTiles<kWidth>>());
    }
};

template <class Rows, class Positions, float kEpsilon>
struct RopeQkv {
    static QkvArguments of(
        const Block<schedule::Reads<Tokens<kHidden>>, schedule::Reads<Rows>, schedule::Reads<Positions>,
                    schedule::Writes<RowScales>, schedule::Writes<QueryTiles<kHidden>>,
                    schedule::Writes<KeyTiles<kHidden>>, schedule::Writes<ValueTiles<kHidden>>> & a) {
        const BlockValues & values = a;
        return block_qkv(values, a.template read<Tokens<kHidden>>(), a.template read<Rows>(), Rows::layout_rows(values),
                         kEpsilon, values.layer.part<float>(block_part::kQkNorm),
                         Rope{2, a.template read<Positions>(), {kRopeTable.data()}}, a.template write<RowScales>(),
                         a.template write<QueryTiles<kHidden>>(), a.template write<KeyTiles<kHidden>>(),
                         a.template write<ValueTiles<kHidden>>());
    }
};

inline AttentionArguments block_attention(const _Float16 * queries, _Float16 * outputs, float * state, int layout_rows,
                                          int segment_blocks, int segment_tokens) {
    AttentionArguments b{};
    b.queries = queries;
    b.outputs = outputs;
    b.state = state;
    b.blocks = layout_rows / 32;
    b.segment_blocks = segment_blocks;
    b.segment_tokens = segment_tokens;
    b.single = b.segment_blocks <= (long_pass(b.segment_blocks) ? kLongPassBlocks : kPassBlocks);
    return b;
}

template <int kWidth>
struct FrameAttention {
    static AttentionArguments of(
        const Block<schedule::Reads<QueryTiles<kWidth>>, schedule::Writes<AttentionRows<kWidth>>,
                    schedule::Writes<AttentionState>> & a) {
        const BlockValues & values = a;
        return block_attention(a.template read<QueryTiles<kWidth>>(), a.template write<AttentionRows<kWidth>>(),
                               a.template write<AttentionState>(), FrameRows::layout_rows(values),
                               FrameRows::segment_blocks(values), values.tokens_per_frame);
    }
};

template <int kWidth>
struct GlobalAttention {
    static AttentionArguments of(
        const Block<schedule::Reads<QueryTiles<kWidth>>, schedule::Writes<AttentionRows<kWidth>>,
                    schedule::Writes<AttentionState>> & a) {
        const BlockValues & values = a;
        return block_attention(a.template read<QueryTiles<kWidth>>(), a.template write<AttentionRows<kWidth>>(),
                               a.template write<AttentionState>(), GlobalRows::layout_rows(values),
                               GlobalRows::segment_blocks(values), values.tokens);
    }
};

template <class W, int kWidth>
struct KeyValuesFeed {
    static schedule::StreamFeed<W> of(const schedule::Placed<AttentionArguments, schedule::Reads<KeyTiles<kWidth>>,
                                                             schedule::Reads<ValueTiles<kWidth>>> & a) {
        const AttentionArguments & values = a;
        return {HeadTiles{a.template read<KeyTiles<kWidth>>(), a.template read<ValueTiles<kWidth>>(),
                          head_stripes<kWidth / kHeadDimensions>(values.blocks)},
                kWidth / kHeadDimensions};
    }
};

struct LongPasses {
    static bool usable(const AttentionArguments & a) { return long_pass(a.segment_blocks); }
};

template <int kWidth>
struct Heads {
    static constexpr int count(const AttentionArguments &) { return kWidth / kHeadDimensions; }
};

template <int kPassBlocksValue>
struct HeadPasses {
    static constexpr int count(const AttentionArguments & a, int) {
        return (a.segment_blocks + kPassBlocksValue - 1) / kPassBlocksValue;
    }
};

template <int kPassBlocksValue>
struct HeadPass {
    static AttentionArguments of(const AttentionArguments & a, int head, int pass) {
        AttentionArguments b = a;
        b.head = head;
        b.pass_first = pass * kPassBlocksValue;
        b.first_pass = pass == 0;
        return b;
    }
};

template <int kPassBlocksValue, int kRing, class W, int kWidth>
using HeadEntries =
    schedule::Repeat<Heads<kWidth>,
                     schedule::Repeat<HeadPasses<kPassBlocksValue>,
                                      schedule::Bound<AttentionSchedule<kPassBlocksValue, kRing, kWidth, W>,
                                                      HeadPass<kPassBlocksValue>>>>;

template <int kPassBlocksValue, int kRing, class W, int kWidth>
using PassEntries =
    schedule::Sequence<schedule::Start<W, KeyValuesFeed<W, kWidth>>, HeadEntries<kPassBlocksValue, kRing, W, kWidth>>;

template <class V, class Rows, int kWidth>
using AttentionEntries =
    schedule::With<V, schedule::Either<LongPasses, PassEntries<kLongPassBlocks, 5, HeadKeyValueSlots<Rows, 1>, kWidth>,
                                       PassEntries<kPassBlocks, 6, HeadKeyValueSlots<Rows, 2>, kWidth>>>;

inline ProjectionArguments block_projection(const BlockValues & a, const _Float16 * rows, const int * layout_rows,
                                            float * row_scales, float * x) {
    return {rows,
            layout_rows,
            a.tokens,
            a.layer.part<float>(block_part::kOutputInverseScale),
            row_scales,
            a.layer.part<uint8_t>(block_part::kOutputWeights),
            a.layer.part<float>(block_part::kOutputScales),
            a.layer.part<float>(block_part::kOutputBias),
            x};
}

template <int kWidth>
struct FrameProjection {
    static ProjectionArguments of(const Block<schedule::Reads<AttentionRows<kWidth>>, schedule::Reads<TokenFrameRows>,
                                              schedule::Writes<RowScales>, schedule::Updates<Tokens<kWidth>>> & a) {
        const BlockValues & values = a;
        return block_projection(values, a.template read<AttentionRows<kWidth>>(), a.template read<TokenFrameRows>(),
                                a.template write<RowScales>(), a.template write<Tokens<kWidth>>());
    }
};

template <int kWidth>
struct GlobalProjection {
    static ProjectionArguments of(const Block<schedule::Reads<AttentionRows<kWidth>>, schedule::Writes<RowScales>,
                                              schedule::Updates<Tokens<kWidth>>> & a) {
        const BlockValues & values = a;
        return block_projection(values, a.template read<AttentionRows<kWidth>>(), nullptr,
                                a.template write<RowScales>(), a.template write<Tokens<kWidth>>());
    }
};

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
struct MlpTables {
    static runtime::Status run(
        const schedule::Placed<Values, schedule::Writes<activations::GeluTable>,
                               schedule::Writes<Smoothing<kMlpWidth>>> & a) {
        const Values & values = a;
        vector::place_gelu_table(a.template write<activations::GeluTable>(), kGeluForm);
        Vector<_Float16> * smoothing = a.template write<Smoothing<kMlpWidth>>();
        const float * inverse_scale = values.layer.template part<float>(kInverseScalePart);
        for (int block = 0; block < kMlpWidth / 32; block++) {
            const Vector<float> scale = vector::load(inverse_scale + 32 * block);
            smoothing[block] = to_float16_interleaved(scale, scale);
        }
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

template <class Rows = FrameRows>
struct Dinov2BlockForm {
    static constexpr int kWidth = kHidden;
    static constexpr float kEpsilon = 1e-6f;
    using Qkv = PlainQkv<kWidth, FrameRows, kEpsilon>;
    using Attention = AttentionEntries<FrameAttention<kWidth>, Rows, kWidth>;
    using Projection = FrameProjection<kWidth>;
};

template <BlockKind kKind>
struct BlockForm;
template <>
struct BlockForm<BlockKind::kDinov2> : Dinov2BlockForm<> {};
template <>
struct BlockForm<BlockKind::kFrame> {
    static constexpr int kWidth = kHidden;
    static constexpr float kEpsilon = 1e-5f;
    using Qkv = RopeQkv<FrameRows, FramePositions, kEpsilon>;
    using Attention = AttentionEntries<FrameAttention<kWidth>, FrameRows, kWidth>;
    using Projection = FrameProjection<kWidth>;
};
template <>
struct BlockForm<BlockKind::kGlobal> {
    static constexpr int kWidth = kHidden;
    static constexpr float kEpsilon = 1e-5f;
    using Qkv = RopeQkv<GlobalRows, GlobalPositions, kEpsilon>;
    using Attention = AttentionEntries<GlobalAttention<kWidth>, GlobalRows, kWidth>;
    using Projection = GlobalProjection<kWidth>;
};

template <int kWidth, float kEpsilon, class X, MlpParts P>
using MlpEntries = schedule::Sequence<
    schedule::Serial<MlpTables<4 * kWidth, P::kFc2InverseScale>>,
    schedule::Repeat<MlpChunks, schedule::Bound<Fc1Schedule<kWidth, 4 * kWidth>, MlpFc1<kWidth, kEpsilon, X, P>>,
                     schedule::Bound<Fc2Schedule<kWidth, 4 * kWidth>, MlpFc2<kWidth, X, P>>>>;

template <class Form>
using BlockEntries =
    schedule::Sequence<schedule::Bound<QkvSchedule<3, Form::kWidth, true>, typename Form::Qkv>,
                       typename Form::Attention,
                       schedule::Bound<ProjectionSchedule<Form::kWidth, Form::kWidth, true>, typename Form::Projection>,
                       MlpEntries<Form::kWidth, Form::kEpsilon, Tokens<Form::kWidth>, BlockMlpParts>>;

using Dinov2BlockEntries = BlockEntries<BlockForm<BlockKind::kDinov2>>;

struct PatchNormValues : Geometry {
    const float * gamma;
    const float * beta;
};

struct PatchNormArguments {
    float * x;
    const float * gamma;
    const float * beta;
    int tokens_per_frame;
    int special_tokens;
    int tokens;
};

struct PatchNormLayout {
    static float * x(const PatchNormArguments & a) { return a.x; }
    static const float * gamma(const PatchNormArguments & a) { return a.gamma; }
    static const float * beta(const PatchNormArguments & a) { return a.beta; }
    static int tokens_per_frame(const PatchNormArguments & a) { return a.tokens_per_frame; }
    static int special_tokens(const PatchNormArguments & a) { return a.special_tokens; }
};

template <class L, class A>
concept PatchTokenNormLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<float *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::tokens_per_frame(a) } -> std::convertible_to<int>;
    { L::special_tokens(a) } -> std::convertible_to<int>;
};

template <class A, PatchTokenNormLayout<A> L>
struct PatchNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int token = unit.index;
        if (token % L::tokens_per_frame(a) < L::special_tokens(a)) return;
        auto * x = vector::vectors(L::x(a) + static_cast<size_t>(token) * kHidden);
        tile::layer_norm_row<kHidden / 32>(x, x, vector::vectors(L::gamma(a)), vector::vectors(L::beta(a)), 1e-6f);
    }
};

struct PatchNormUnits {
    static int units(const PatchNormArguments & a) { return a.tokens; }
};

using PatchNormSchedule =
    schedule::WorkerPipeline<PatchNormArguments, PatchNorm<PatchNormArguments, PatchNormLayout>, PatchNormUnits>;

struct PatchNormOf {
    static PatchNormArguments of(const schedule::Placed<PatchNormValues, schedule::Updates<Tokens<kHidden>>> & a) {
        return {a.write<Tokens<kHidden>>(), a.gamma, a.beta, a.tokens_per_frame, a.special_tokens, a.tokens};
    }
};

using PatchNormEntries = schedule::Bound<PatchNormSchedule, PatchNormOf>;

struct Dinov2Values : Geometry {
    const LayerWeights * blocks;
    const _Float16 * patches;
    const float * positions;
    const float * special_token_values;
    const uint8_t * patch_embedding;
    const float * norm_gamma;
    const float * norm_beta;
};

struct Dinov2EmbeddingOf {
    static EmbeddingValues of(const Dinov2Values & a) {
        return {a, a.patches, a.positions, a.special_token_values, a.patch_embedding};
    }
};

template <int kBlocks = 24>
struct Dinov2BlockCount {
    static constexpr int count(const Geometry &) { return kBlocks; }
};

struct Dinov2BlockOf {
    static BlockValues of(const Dinov2Values & a, int block) { return {a, a.blocks[block]}; }
};

struct Dinov2PatchNormOf {
    static PatchNormValues of(const Dinov2Values & a) { return {a, a.norm_gamma, a.norm_beta}; }
};

template <int kInputs, class Rows = FrameRows, int kBlocks = 24>
using Dinov2Entries = schedule::Sequence<
    schedule::With<Dinov2EmbeddingOf, EmbeddingEntries<kInputs>>,
    schedule::Repeat<Dinov2BlockCount<kBlocks>, schedule::With<Dinov2BlockOf, BlockEntries<Dinov2BlockForm<Rows>>>>,
    schedule::With<Dinov2PatchNormOf, PatchNormEntries>>;

template <int kWidth = kHidden>
[[gnu::always_inline]] inline void to_float16_row(const Vector<float> * in, Vector<_Float16> * out) {
    for (int v = 0; v < kWidth / 64; v++) out[v] = to_float16(in[2 * v], in[2 * v + 1]);
}

struct HalfRowsArguments {
    const float * x;
    _Float16 * out;
    int rows;
    int out_stride;
    int frame_rows = 0;
    int frame_stride = 0;
};

template <int kWidth = kHidden, int kItemRows = 16, bool kFrameStrided = false>
struct HalfRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HalfRowsArguments & a) { return (a.rows + kItemRows - 1) / kItemRows; }

    static void run(const HalfRowsArguments & a, schedule::Unit unit) {
        const int first = unit.index * kItemRows;
        const int end = first + kItemRows < a.rows ? first + kItemRows : a.rows;
        if constexpr (kFrameStrided) {
            int frame = first / a.frame_rows;
            int token = first % a.frame_rows;
            for (int row = first; row < end; row++) {
                const size_t in_row = static_cast<size_t>(frame) * a.frame_stride + token;
                to_float16_row<kWidth>(vector::vectors(a.x + in_row * kWidth),
                                       vector::vectors(a.out + static_cast<size_t>(row) * a.out_stride));
                if (++token == a.frame_rows) {
                    token = 0;
                    frame++;
                }
            }
        } else {
            for (int row = first; row < end; row++) {
                to_float16_row<kWidth>(vector::vectors(a.x + static_cast<size_t>(row) * kWidth),
                                       vector::vectors(a.out + static_cast<size_t>(row) * a.out_stride));
            }
        }
    }
};

template <int kWidth = kHidden, int kItemRows = 16, bool kFrameStrided = false>
using HalfRowsSchedule = schedule::WorkerPipeline<HalfRowsArguments, HalfRows<kWidth, kItemRows, kFrameStrided>>;

}
