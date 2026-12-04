#include "dsp/models/modules/vision_transformer.h"

#include <array>
#include <concepts>

#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/primitives/gemm_w8a8.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/constexpr_math.h"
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
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace block_stat = protocol::block_stat;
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
inline void staged_norm_tiles(const A & a, int unit, int first_quad, int end_quad, Vector<uint8_t> * tiles,
                              Vector<_Float16> * scratch, runtime::DmaRing & lane_ring,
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

template <class L, class A>
    requires RowNormLayout<L, A>
inline void norm_tiles(const A & a, int unit, int first_quad, int end_quad, Vector<uint8_t> * tiles,
                       Vector<_Float16> * scratch) {
    const Vector<float> * gamma = vector::vectors(L::gamma(a));
    const Vector<float> * beta = vector::vectors(L::beta(a));
    const float * x = L::x(a);
    float * row_scales = L::row_scales(a);
    for (int quad = first_quad; quad < end_quad; quad++) {
        const int first = 64 * unit + 4 * quad;
        const int next = L::token(a, gemm_w8a8::next_quad_row(unit, quad, first_quad, end_quad));
        if (next >= 0)
            vector::prefetch_to_l2(x + static_cast<size_t>(next) * L::kHidden, L::kHidden * 4, L::kHidden * 4, 4);
        const Vector<_Float16> * quad_rows[4];
        Vector<_Float16> * outputs[4];
        const Vector<float> * inputs[4];
        int rows = 0;
        for (int r = 0; r < 4; r++) {
            outputs[r] = scratch + r * (L::kHidden / 64);
            quad_rows[r] = outputs[r];
            const int token = L::token(a, first + r);
            inputs[r] = vector::vectors(x + static_cast<size_t>(token >= 0 ? token : 0) * L::kHidden);
            if (token >= 0 && rows == r) rows = r + 1;
        }
        if (rows > 0) tile::layer_norm_quad<L::kHidden / 32>(inputs, gamma, beta, L::epsilon(a), outputs);
        float quad_scales[4];
        int8::quantize_quad<L::kHidden>(quad_rows, rows, tiles + quad, quad_scales);
        for (int r = 0; r < 4; r++) row_scales[first + r] = quad_scales[r];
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

template <int kGroupsValue, int kWidth>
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

[[gnu::always_inline]] inline void rope_lanes(const Rope & rope, int row, int t, Vector<float> & cosines,
                                              Vector<float> & sines) {
    if (rope.axes == 2) {
        const float * angles = rope.tables[0] + static_cast<size_t>(rope.positions[2 * row + t]) * kRopeTableValues;
        cosines = vector::load(angles);
        sines = vector::load(angles + 32);
        return;
    }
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
        const int unit_index = unit.index;
        for (int half = 0; half < 2; half++) {
            const int block = 2 * unit_index + half;
            if (block >= L::blocks(a)) break;
            for (int head = part.index * kWidthHeads / kParts; head < (part.index + 1) * kWidthHeads / kParts; head++) {
                for (int group = 0; group < 3; group++) head_tiles(a, sums.data, block, half, head, group);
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
        const float * row_scales = L::row_scales(a) + 32 * block;
        const int first_block = group * (L::kHidden / 32) + head * kHeadTiles;
        const Vector<float> scales[2] = {vector::load(L::column_scales(a) + 32 * first_block),
                                         vector::load(L::column_scales(a) + 32 * first_block + 32)};
        const Vector<float> biases[2] = {vector::load(L::bias(a) + 32 * first_block),
                                         vector::load(L::bias(a) + 32 * first_block + 32)};
        const bool norm = group < 2 && L::qk_norm(a) != nullptr;
        const bool rope = group < 2 && L::rope(a).axes != 0;
        Vector<float> gamma[2];
        Vector<float> beta[2];
        if (norm) {
            for (int t = 0; t < 2; t++) {
                gamma[t] = vector::load_unaligned(L::qk_norm(a) + 128 * group + 32 * t);
                beta[t] = vector::load_unaligned(L::qk_norm(a) + 128 * group + 64 + 32 * t);
            }
        }
        Words words[32];
        for (int quad = 0; quad < 8; quad++) {
            Vector<float> v[2][4];
#pragma clang loop unroll(full)
            for (int t = 0; t < 2; t++) {
                int8::quad_values(sums + static_cast<size_t>(first_block + t) * int8::kSumVectors, 8 * half + quad,
                                  row_scales + 4 * quad, scales[t], biases[t], v[t]);
            }
            if (norm) normalize_heads(v, gamma, beta);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
                if (rope) {
                    const int row = 32 * block + 4 * quad + r;
#pragma clang loop unroll(full)
                    for (int t = 0; t < 2; t++) {
                        Vector<float> cosines;
                        Vector<float> sines;
                        rope_lanes(L::rope(a), row, t, cosines, sines);
                        v[t][r] = v[t][r] * cosines + rotate_right_bytes(v[t][r], 64) * sines;
                    }
                }
                words[4 * quad + r] = vector::reinterpret<uint32_t>(to_float16(v[0][r], v[1][r]));
            }
        }
        const size_t head_block = static_cast<size_t>(head) * L::blocks(a) + block;
        if (group == 1) {
            Vector<_Float16> * tiles = vector::vectors(L::keys(a) + head_block * kHeadTiles * fp16::kHalfwords);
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
            Vector<_Float16> * first = vector::vectors(
                L::values(a) + (static_cast<size_t>(head) * kHeadTiles * L::blocks(a) + block) * fp16::kHalfwords);
            fp16::transpose_rows(words, first, first + static_cast<size_t>(L::blocks(a)) * fp16::kVectors);
        }
    }
};

template <int kGroups, int kWidth>
using QkvSchedule = schedule::Pipeline<
    QkvArguments, schedule::Chain<schedule::Stage<NormTiles<QkvArguments, QkvLayout<kGroups, kWidth>>,
                                                  schedule::OnWorkers<1>, schedule::Split<4>, schedule::Ring<12>>,
                                  schedule::Stage<gemm_w8a8::DeepMultiply<QkvArguments, QkvLayout<kGroups, kWidth>>,
                                                  schedule::OnDriver<0>, schedule::Ring<2>>,
                                  schedule::Stage<QkvTiles<QkvArguments, QkvLayout<kGroups, kWidth>>,
                                                  schedule::OnWorkers<0>, schedule::Split<4>>>>;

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
    size_t halfwords;
};

struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = HeadTiles;
    static int transfers(const Source &, int) { return 2; }
    static schedule::Transfer transfer(const Source & s, int head, int part) {
        const uint32_t bytes = static_cast<uint32_t>(s.halfwords * sizeof(_Float16));
        return {static_cast<size_t>(part) * bytes,
                (part == 0 ? s.keys : s.values) + head * s.halfwords,
                bytes,
                1,
                bytes,
                bytes};
    }
    static int segment(const AttentionArguments & a, int) { return a.head; }
};

template <int kPassBlocksValue>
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
    using KeyValues = HeadKeyValues;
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

template <int kPass, int kRing, int kWidth>
using AttentionSchedule = schedule::Pipeline<
    AttentionArguments,
    schedule::Chain<
        schedule::Stage<LoadQueries<AttentionArguments, AttentionLayout<kPass>>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::StreamedScores<AttentionArguments, AttentionLayout<kPass>>, schedule::OnDriver<0>,
                        schedule::Ring<kRing>>,
        schedule::Stage<PassSoftmax<AttentionArguments, AttentionLayout<kPass>>, schedule::OnWorkers<1>,
                        schedule::Ring<kRing>>,
        schedule::Stage<attention::StreamedValues<AttentionArguments, AttentionLayout<kPass>>, schedule::OnDriver<1>,
                        schedule::Ring<3>>,
        schedule::Stage<WriteHeadRows<AttentionArguments, AttentionLayout<kPass>, kWidth>, schedule::OnWorkers<2>>>>;

constexpr int kLongPassBlocks = 272;

template <int kWidth>
runtime::Status attend_heads(runtime::Session & session, Workspace * w, int layout_rows, int segment_blocks,
                             int segment_tokens) {
    constexpr int kWidthHeads = kWidth / kHeadDimensions;
    const int blocks = layout_rows / 32;
    const size_t head_tiles = static_cast<size_t>(blocks) * kHeadTiles;
    const bool long_pass = segment_blocks > kPassBlocks && segment_blocks <= kLongPassBlocks;
    const HeadTiles tiles{w->key_tiles.get(), w->value_tiles.get(), head_tiles * fp16::kHalfwords};
    schedule::Frame<HeadKeyValues> frame(
        session, schedule::Slots<HeadKeyValues>{long_pass ? 1 : 2, 2 * head_tiles * fp16::kBytes});
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    frame.start<HeadKeyValues>(tiles, kWidthHeads);

    AttentionArguments a{};
    a.queries = w->query_tiles.get();
    a.outputs = w->attention_output.get();
    a.state = w->attention_state.get();
    a.blocks = blocks;
    a.segment_blocks = segment_blocks;
    a.segment_tokens = segment_tokens;
    a.single = segment_blocks <= (long_pass ? kLongPassBlocks : kPassBlocks);
    const int pass_blocks = long_pass ? kLongPassBlocks : kPassBlocks;
    for (int head = 0; head < kWidthHeads; head++) {
        a.head = head;
        for (int pass = 0; pass < segment_blocks; pass += pass_blocks) {
            a.pass_first = pass;
            a.first_pass = pass == 0;
            const runtime::Status status = long_pass
                                               ? AttentionSchedule<kLongPassBlocks, 5, kWidth>::run(frame, a, blocks)
                                               : AttentionSchedule<kPassBlocks, 6, kWidth>::run(frame, a, blocks);
            if (!status) return status;
        }
    }
    return {};
}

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

template <int kK, int kColumns, bool kAccumulate>
using ProjectionSchedule = schedule::Pipeline<
    ProjectionArguments,
    schedule::Chain<
        schedule::Stage<ScaledTiles<ProjectionArguments, ProjectionLayout<kK, kColumns>>, schedule::OnWorkers<0>,
                        schedule::Split<4>, schedule::Ring<3>>,
        schedule::Stage<gemm_w8a8::DeepMultiply<ProjectionArguments, ProjectionLayout<kK, kColumns>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_w8a8::DeepWriteRows<ProjectionArguments, ProjectionLayout<kK, kColumns>, kAccumulate>,
                        schedule::OnWorkers<1>, schedule::Split<4>>>>;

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

template <int kH, int kM>
using Fc1Schedule = schedule::Pipeline<
    Fc1Arguments, schedule::Chain<schedule::Stage<NormTiles<Fc1Arguments, Fc1Layout<kH, kM>>, schedule::OnWorkers<0>,
                                                  schedule::Split<4>, schedule::Ring<(kM > 4096 ? 3 : 6)>>,
                                  schedule::Stage<gemm_w8a8::DeepMultiply<Fc1Arguments, Fc1Layout<kH, kM>>,
                                                  schedule::OnDriver<0>, schedule::Ring<(kM > 4096 ? 2 : 3)>>,
                                  schedule::Stage<Fc1Hidden<Fc1Arguments, Fc1Layout<kH, kM>>, schedule::OnWorkers<1>,
                                                  schedule::Split<4>>>>;

struct Fc2Arguments {
    const uint8_t * hidden_tiles;
    float * hidden_scales;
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
    static float * row_scales(const Fc2Arguments & a) { return a.hidden_scales; }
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

template <int kH, int kM>
using Fc2Schedule =
    schedule::Pipeline<Fc2Arguments,
                       schedule::Chain<schedule::Stage<LoadHiddenTiles<Fc2Arguments, Fc2Layout<kH, kM>>,
                                                       schedule::OnWorkers<0>, schedule::Ring<3>>,
                                       schedule::Stage<gemm_w8a8::DeepMultiply<Fc2Arguments, Fc2Layout<kH, kM>>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<gemm_w8a8::DeepWriteRows<Fc2Arguments, Fc2Layout<kH, kM>, true>,
                                                       schedule::OnWorkers<1>, schedule::Split<4>>>>;

struct NormArguments {
    const float * x;
    const int * rows;
    int tokens;
    int layout_rows;
    const float * gamma;
    const float * beta;
    float epsilon;
    float * row_scales;
    uint8_t * tiles;
};

struct NormLayout {
    static constexpr int kHidden = vision_transformer::kHidden;
    static const float * gamma(const NormArguments & a) { return a.gamma; }
    static const float * beta(const NormArguments & a) { return a.beta; }
    static float epsilon(const NormArguments & a) { return a.epsilon; }
    static const float * x(const NormArguments & a) { return a.x; }
    static float * row_scales(const NormArguments & a) { return a.row_scales; }
    static int token(const NormArguments & a, int row) {
        if (row >= a.layout_rows) return -1;
        if (a.rows != nullptr) return a.rows[row];
        return row < a.tokens ? row : -1;
    }
    static uint8_t * tiles(const NormArguments & a) { return a.tiles; }
};

template <class L, class A>
concept NormOutputLayout = RowNormLayout<L, A> && requires(const A & a) {
    { L::tiles(a) } -> std::convertible_to<uint8_t *>;
};

template <class A, NormOutputLayout<A> L>
struct NormToMemory {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Local<QuadScratch> scratch) {
        const int unit_index = unit.index;
        norm_tiles<L>(a, unit_index, 0, 16,
                      vector::vectors(L::tiles(a) + static_cast<size_t>(unit_index) * (kHidden / 32) * int8::kBytes),
                      scratch.data);
    }
};

using NormSchedule = schedule::Pipeline<
    NormArguments, schedule::Chain<schedule::Stage<NormToMemory<NormArguments, NormLayout>, schedule::OnWorkers<0>>>>;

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

template <int kInputs>
using EmbeddingSchedule = schedule::Pipeline<
    EmbeddingArguments,
    schedule::Chain<
        schedule::Stage<GatherPatches<EmbeddingArguments, EmbeddingLayout<kInputs>>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<typename EmbeddingLayout<kInputs>::Input,
                                            typename EmbeddingLayout<kInputs>::Stream, EmbeddingOutput>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WritePatchRows<EmbeddingArguments, EmbeddingLayout<kInputs>>, schedule::OnWorkers<1>>>>;

struct PatchNormJob {
    Workspace * workspace;
    const float * gamma;
    const float * beta;
};

void normalize_patch_token(void * context, int token, int) {
    const auto * job = static_cast<const PatchNormJob *>(context);
    const Workspace * w = job->workspace;
    if (token % w->tokens_per_frame < w->special_tokens) return;
    auto * x = vector::vectors(w->x.get() + static_cast<size_t>(token) * kHidden);
    tile::layer_norm_row<kHidden / 32>(x, x, vector::vectors(job->gamma), vector::vectors(job->beta), 1e-6f);
}

struct EmbeddingJob {
    float * x;
    const float * positions;
    const float * special_tokens;
    int tokens_per_frame;
    int special_token_count;
};

void finish_input_token(void * context, int token, int) {
    const auto * job = static_cast<const EmbeddingJob *>(context);
    const int index = token % job->tokens_per_frame;
    auto * x = vector::vectors(job->x + static_cast<size_t>(token) * kHidden);
    if (index < job->special_token_count) {
        const auto * source = vector::vectors(job->special_tokens + static_cast<size_t>(index) * kHidden);
        for (int k = 0; k < kHidden / 32; k++) x[k] = source[k];
        return;
    }
    if (job->positions == nullptr) return;

    const auto * position =
        vector::vectors(job->positions + static_cast<size_t>(index - job->special_token_count) * kHidden);
    for (int k = 0; k < kHidden / 32; k++) x[k] = x[k] + position[k];
}

void set_rope_position(runtime::HeapArray<int16_t> & positions, int row, int token, int special_tokens,
                       int patch_columns) {
    const int patch = token - special_tokens;
    positions[2 * row] = static_cast<int16_t>(patch < 0 ? 0 : patch / patch_columns + 1);
    positions[2 * row + 1] = static_cast<int16_t>(patch < 0 ? 0 : patch % patch_columns + 1);
}

consteval std::array<float, kRopeTablePositions * kRopeTableValues> rope_table() {
    std::array<float, kRopeTablePositions * kRopeTableValues> table{};
    for (int i = 0; i < 16; i++) {
        const float frequency = 1.0f / static_cast<float>(scalar::pow(100.0, static_cast<float>(2 * i) / 32.0f));
        for (int position = 0; position < kRopeTablePositions; position++) {
            const float angle = static_cast<float>(position) * frequency;
            const scalar::SineCosine rotation = scalar::sine_cosine(angle);
            float * cosines = table.data() + static_cast<size_t>(position) * kRopeTableValues;
            float * sines = cosines + 32;
            cosines[i] = static_cast<float>(rotation.cosine);
            cosines[i + 16] = cosines[i];
            sines[i] = -static_cast<float>(rotation.sine);
            sines[i + 16] = static_cast<float>(rotation.sine);
        }
    }
    return table;
}

}

alignas(128) constexpr std::array<float, kRopeTablePositions * kRopeTableValues> kRopeTable = rope_table();

runtime::Status normalize(runtime::Session & session, Workspace * w, const float * gamma, const float * beta,
                          float epsilon, const int * rows, int layout_rows) {
    if (w->width != kHidden) return std::unexpected(runtime::Error::kBadParameter);
    const NormArguments a{
        w->x.get(),          rows, w->tokens, layout_rows, gamma, beta, epsilon, w->input_row_scales.get(),
        w->input_tiles.get()};
    return NormSchedule::run(session, a, row_units(layout_rows));
}

runtime::Status allocate_workspace(Workspace * w, int tokens, int rows, int width) {
    if (width != kHidden && width != kNarrowWidth) return std::unexpected(runtime::Error::kBadParameter);
    if (w->width == width && w->token_capacity >= tokens && w->row_capacity >= rows) return {};

    *w = Workspace{};
    const size_t rows64 = static_cast<size_t>(rows + 63) / 64 * 64;
    const size_t heads = static_cast<size_t>(width / kHeadDimensions);
    const size_t tile_halfwords = heads * (rows / 32) * kHeadTiles * fp16::kHalfwords;
    const size_t tokens64 = static_cast<size_t>(tokens + 63) / 64 * 64;
    const size_t chunk64 = tokens64 < static_cast<size_t>(kMlpChunkTokens) ? tokens64 : kMlpChunkTokens;

    w->x = runtime::allocate_array<float>(static_cast<size_t>(tokens) * width);
    w->input_tiles = runtime::allocate_array<uint8_t>(rows64 * width, 4096);
    w->input_row_scales = runtime::allocate_array<float>(rows64);
    w->query_tiles = runtime::allocate_array<_Float16>(tile_halfwords, 4096);
    w->key_tiles = runtime::allocate_array<_Float16>(tile_halfwords, 4096);
    w->value_tiles = runtime::allocate_array<_Float16>(tile_halfwords, 4096);
    w->attention_state = runtime::allocate_array<float>(static_cast<size_t>(rows) * (kHeadDimensions + 4));
    w->attention_output = runtime::allocate_array<_Float16>(static_cast<size_t>(rows) * width);
    w->row_scales = runtime::allocate_array<float>(rows64 > static_cast<size_t>(tokens) + 64 ? rows64 : tokens + 64);
    w->hidden_tiles = runtime::allocate_array<uint8_t>(chunk64 * 4 * width, 4096);
    w->hidden_scales = runtime::allocate_array<float>(chunk64 + 64);
    w->frame_rows = runtime::allocate_array<int>(rows);
    w->global_rows = runtime::allocate_array<int>(rows);
    w->token_frame_rows = runtime::allocate_array<int>(tokens);
    w->frame_positions = runtime::allocate_array<int16_t>(static_cast<size_t>(rows) * 2);
    w->global_positions = runtime::allocate_array<int16_t>(static_cast<size_t>(rows) * 2);

    const bool allocated = w->x && w->input_tiles && w->input_row_scales && w->query_tiles && w->key_tiles &&
                           w->value_tiles && w->attention_state && w->attention_output && w->row_scales &&
                           w->hidden_tiles && w->hidden_scales && w->frame_rows && w->global_rows &&
                           w->token_frame_rows && w->frame_positions && w->global_positions;
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }

    w->width = width;
    w->token_capacity = tokens;
    w->row_capacity = rows;
    return {};
}

runtime::Status set_geometry(Workspace * w, int frames, int tokens_per_frame, int patch_rows, int patch_columns,
                             int special_tokens) {
    if (frames < 1 || frames > kMaximumFrames || special_tokens < 0 ||
        tokens_per_frame != special_tokens + patch_rows * patch_columns || patch_rows < 1 || patch_columns < 1 ||
        patch_rows > 126 || patch_columns > 126) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    w->special_tokens = special_tokens;
    w->frames = frames;
    w->tokens_per_frame = tokens_per_frame;
    w->patch_rows = patch_rows;
    w->patch_columns = patch_columns;
    w->tokens = frames * tokens_per_frame;
    w->padded_frame_tokens = (tokens_per_frame + 31) / 32 * 32;
    w->frame_layout_rows = frames * w->padded_frame_tokens;
    w->global_layout_rows = (w->tokens + 31) / 32 * 32;

    for (int row = 0; row < w->global_layout_rows; row++) w->global_rows[row] = row < w->tokens ? row : -1;
    for (int frame = 0; frame < frames; frame++) {
        w->frame_first_tokens[frame] = frame * w->padded_frame_tokens;
        w->frame_token_counts[frame] = tokens_per_frame;
        for (int row = 0; row < w->padded_frame_tokens; row++) {
            w->frame_rows[frame * w->padded_frame_tokens + row] =
                row < tokens_per_frame ? frame * tokens_per_frame + row : -1;
        }
        for (int token = 0; token < tokens_per_frame; token++) {
            w->token_frame_rows[frame * tokens_per_frame + token] = frame * w->padded_frame_tokens + token;
        }
    }

    for (int row = 0; row < w->frame_layout_rows; row++) {
        const int token = w->frame_rows[row] < 0 ? 0 : w->frame_rows[row] % tokens_per_frame;
        set_rope_position(w->frame_positions, row, token, special_tokens, patch_columns);
    }
    for (int row = 0; row < w->global_layout_rows; row++) {
        const int token = row < w->tokens ? row % tokens_per_frame : 0;
        set_rope_position(w->global_positions, row, token, special_tokens, patch_columns);
    }
    return {};
}

runtime::Status qkv(runtime::Session & session, const LayerWeights & layer, Workspace * w, const int * rows,
                    int layout_rows, const float * qk_norm, const Rope & rope, float epsilon, float * gates) {
    QkvArguments a{};
    a.x = w->x.get();
    a.rows = rows;
    a.layout_rows = layout_rows;
    a.gamma = layer.part<float>(block_part::kNorm1Gamma);
    a.beta = layer.part<float>(block_part::kNorm1Beta);
    a.epsilon = epsilon;
    a.row_scales = w->row_scales.get();
    a.stream = layer.part<uint8_t>(block_part::kQkvWeights);
    a.column_scales = layer.part<float>(block_part::kQkvScales);
    a.bias = layer.part<float>(block_part::kQkvBias);
    a.qk_norm = qk_norm;
    a.rope = rope;
    a.queries = w->query_tiles.get();
    a.keys = w->key_tiles.get();
    a.values = w->value_tiles.get();
    a.gates = gates;
    a.blocks = layout_rows / 32;
    if (w->width == kNarrowWidth) {
        if (gates != nullptr) return std::unexpected(runtime::Error::kBadParameter);
        return QkvSchedule<3, kNarrowWidth>::run(session, a, row_units(layout_rows));
    }
    return gates != nullptr ? QkvSchedule<4, kHidden>::run(session, a, row_units(layout_rows))
                            : QkvSchedule<3, kHidden>::run(session, a, row_units(layout_rows));
}

runtime::Status attend(runtime::Session & session, Workspace * w, int layout_rows, int segment_blocks,
                       int segment_tokens) {
    return w->width == kNarrowWidth
               ? attend_heads<kNarrowWidth>(session, w, layout_rows, segment_blocks, segment_tokens)
               : attend_heads<kHidden>(session, w, layout_rows, segment_blocks, segment_tokens);
}

template <int kK, int kColumns, bool kAccumulate>
runtime::Status project_rows(runtime::Session & session, const ProjectionArguments & a) {
    return ProjectionSchedule<kK, kColumns, kAccumulate>::run(session, a, row_units(a.tokens));
}

runtime::Status project(runtime::Session & session, const LayerWeights & layer, Workspace * w, const int * token_rows) {
    const ProjectionArguments a{w->attention_output.get(),
                                token_rows,
                                w->tokens,
                                layer.part<float>(block_part::kOutputInverseScale),
                                w->row_scales.get(),
                                layer.part<uint8_t>(block_part::kOutputWeights),
                                layer.part<float>(block_part::kOutputScales),
                                layer.part<float>(block_part::kOutputBias),
                                w->x.get()};
    return w->width == kNarrowWidth ? project_rows<kNarrowWidth, kNarrowWidth, true>(session, a)
                                    : project_rows<kHidden, kHidden, true>(session, a);
}

template <int kK, int kColumns, bool kAccumulate>
runtime::Status linear(runtime::Session & session, float * row_scales, const _Float16 * rows, int tokens,
                       const float * inverse_scale, const GemmWeights & weights, const float * bias, float * out) {
    return project_rows<kK, kColumns, kAccumulate>(
        session, {rows, nullptr, tokens, inverse_scale, row_scales, weights.stream, weights.column_scales, bias, out});
}

template runtime::Status linear<kHidden, kHidden, true>(runtime::Session &, float *, const _Float16 *, int,
                                                        const float *, const GemmWeights &, const float *, float *);
template runtime::Status linear<kHidden, 3 * kHidden, false>(runtime::Session &, float *, const _Float16 *, int,
                                                             const float *, const GemmWeights &, const float *,
                                                             float *);
template runtime::Status linear<2 * kHidden, kHidden, false>(runtime::Session &, float *, const _Float16 *, int,
                                                             const float *, const GemmWeights &, const float *,
                                                             float *);
template runtime::Status linear<2 * kHidden, 2 * kHidden, true>(runtime::Session &, float *, const _Float16 *, int,
                                                                const float *, const GemmWeights &, const float *,
                                                                float *);
template runtime::Status linear<1152, 1152, true>(runtime::Session &, float *, const _Float16 *, int, const float *,
                                                  const GemmWeights &, const float *, float *);
template runtime::Status linear<2 * kHidden, kNarrowWidth, false>(runtime::Session &, float *, const _Float16 *, int,
                                                                  const float *, const GemmWeights &, const float *,
                                                                  float *);
template runtime::Status linear<kNarrowWidth, kHidden, false>(runtime::Session &, float *, const _Float16 *, int,
                                                              const float *, const GemmWeights &, const float *,
                                                              float *);

void copy_to_cache(const Workspace & w, int head, int stride, int first, int blocks, uint8_t * keys, uint8_t * values,
                   int capacity, int slot) {
    memcpy(keys + (static_cast<size_t>(head) * capacity + slot) * 2 * fp16::kBytes,
           w.key_tiles.get() + (static_cast<size_t>(head) * stride + first) * 2 * fp16::kHalfwords,
           static_cast<size_t>(blocks) * 2 * fp16::kBytes);
    for (int dt = 0; dt < 2; dt++) {
        memcpy(values + ((static_cast<size_t>(head) * 2 + dt) * capacity + slot) * fp16::kBytes,
               w.value_tiles.get() + ((static_cast<size_t>(head) * 2 + dt) * stride + first) * fp16::kHalfwords,
               static_cast<size_t>(blocks) * fp16::kBytes);
    }
}

runtime::Status run_block(runtime::Session & session, const LayerWeights & layer, BlockKind kind, Workspace * w,
                          int32_t * statistics) {
    const bool global = kind == BlockKind::kGlobal;
    const bool aggregator = kind != BlockKind::kDinov2;
    const int layout_rows = global ? w->global_layout_rows : w->frame_layout_rows;
    runtime::StageTimer timer(statistics);

    const Rope rope = aggregator
                          ? Rope{2, global ? w->global_positions.get() : w->frame_positions.get(), {kRopeTable.data()}}
                          : Rope{};
    runtime::Status status =
        qkv(session, layer, w, global ? w->global_rows.get() : w->frame_rows.get(), layout_rows,
            aggregator ? layer.part<float>(block_part::kQkNorm) : nullptr, rope, aggregator ? 1e-5f : 1e-6f);
    if (!status) return status;
    timer.lap(block_stat::kQkvMicroseconds);

    status = global ? attend(session, w, layout_rows, layout_rows / 32, w->tokens)
                    : attend(session, w, layout_rows, w->padded_frame_tokens / 32, w->tokens_per_frame);
    if (!status) return status;
    timer.lap(block_stat::kAttentionMicroseconds);

    status = project(session, layer, w, global ? nullptr : w->token_frame_rows.get());
    if (!status) return status;
    timer.lap(block_stat::kOutputMicroseconds);

    return run_mlp(session, w, mlp_weights(layer), aggregator ? 1e-5f : 1e-6f, statistics);
}

MlpWeights mlp_weights(const LayerWeights & layer) {
    return {layer.part<float>(block_part::kNorm2Gamma),
            layer.part<float>(block_part::kNorm2Beta),
            {layer.part<uint8_t>(block_part::kFc1Weights), layer.part<float>(block_part::kFc1Scales)},
            layer.part<float>(block_part::kFc1Bias),
            {layer.part<uint8_t>(block_part::kFc2Weights), layer.part<float>(block_part::kFc2Scales)},
            layer.part<float>(block_part::kFc2Bias),
            layer.part<float>(block_part::kFc2InverseScale)};
}

template <int kH, int kM>
runtime::Status mlp(runtime::Session & session, const MlpBuffers & b, const MlpWeights & mlp, float epsilon,
                    vector::GeluForm form, int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    schedule::Frame<activations::GeluTable, Smoothing<kM>> frame(session);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    vector::place_gelu_table(frame.template get<activations::GeluTable>(), form);
    Vector<_Float16> * smoothing = frame.template get<Smoothing<kM>>();
    for (int block = 0; block < kM / 32; block++) {
        const Vector<float> scale = vector::load(mlp.fc2_inverse_scale + 32 * block);
        smoothing[block] = to_float16_interleaved(scale, scale);
    }
    const int chunks = (b.tokens + kMlpChunkTokens - 1) / kMlpChunkTokens;
    const int chunk = (b.tokens + 64 * chunks - 1) / (64 * chunks) * 64;
    for (int first = 0; first < b.tokens; first += chunk) {
        const int tokens = b.tokens - first < chunk ? b.tokens - first : chunk;
        const Fc1Arguments fc1{b.x,
                               first,
                               tokens,
                               mlp.norm_gamma,
                               mlp.norm_beta,
                               epsilon,
                               b.row_scales,
                               mlp.fc1.stream,
                               mlp.fc1.column_scales,
                               mlp.fc1_bias,
                               b.hidden_tiles,
                               b.hidden_scales};
        runtime::Status status = Fc1Schedule<kH, kM>::run(frame, fc1, row_units(tokens));
        if (!status) return status;
        if (statistics != nullptr) timer.lap(block_stat::kFc1Microseconds);

        const Fc2Arguments fc2{b.hidden_tiles, b.hidden_scales,       first,        tokens,
                               mlp.fc2.stream, mlp.fc2.column_scales, mlp.fc2_bias, b.x};
        status = Fc2Schedule<kH, kM>::run(frame, fc2, row_units(tokens));
        if (!status) return status;
        if (statistics != nullptr) timer.lap(block_stat::kFc2Microseconds);
    }
    return {};
}

template runtime::Status mlp<kHidden, kMlpHidden>(runtime::Session &, const MlpBuffers &, const MlpWeights &, float,
                                                  vector::GeluForm, int32_t *);
template runtime::Status mlp<1152, 4320>(runtime::Session &, const MlpBuffers &, const MlpWeights &, float,
                                         vector::GeluForm, int32_t *);
template runtime::Status mlp<kNarrowWidth, 4 * kNarrowWidth>(runtime::Session &, const MlpBuffers &, const MlpWeights &,
                                                             float, vector::GeluForm, int32_t *);

runtime::Status run_mlp(runtime::Session & session, Workspace * w, const MlpWeights & weights, float epsilon,
                        int32_t * statistics) {
    const MlpBuffers buffers{w->x.get(), w->tokens, w->row_scales.get(), w->hidden_tiles.get(), w->hidden_scales.get()};
    if (w->width == kNarrowWidth) {
        return mlp<kNarrowWidth, 4 * kNarrowWidth>(session, buffers, weights, epsilon, vector::GeluForm::kErf,
                                                   statistics);
    }
    return mlp<kHidden, kMlpHidden>(session, buffers, weights, epsilon, vector::GeluForm::kErf, statistics);
}

runtime::Status embed(runtime::Session & session, Workspace * w, const uint8_t * embedding_weights,
                      const _Float16 * patches, int patch_inputs, const float * positions,
                      const float * special_tokens) {
    const int patch_count = w->patch_rows * w->patch_columns;
    const EmbeddingArguments embedding{
        patches,           patch_count, w->frames * patch_count, w->tokens_per_frame, w->special_tokens,
        embedding_weights, w->x.get()};
    const int units = (embedding.count + 31) / 32;
    runtime::Status status;
    if (w->width != kHidden) return std::unexpected(runtime::Error::kBadParameter);
    if (patch_inputs == 640) {
        status = EmbeddingSchedule<640>::run(session, embedding, units);
    } else if (patch_inputs == 768) {
        status = EmbeddingSchedule<768>::run(session, embedding, units);
    } else if (patch_inputs == 256) {
        status = EmbeddingSchedule<256>::run(session, embedding, units);
    } else {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    if (!status) return status;

    EmbeddingJob embedding_job{w->x.get(), positions, special_tokens, w->tokens_per_frame, w->special_tokens};
    return runtime::parallel_for(session, runtime::kHvxThreads, w->tokens, finish_input_token, &embedding_job);
}

runtime::Status normalize_patch_tokens(runtime::Session & session, Workspace * w, const float * gamma,
                                       const float * beta) {
    PatchNormJob job{w, gamma, beta};
    return runtime::parallel_for(session, runtime::kHvxThreads, w->tokens, normalize_patch_token, &job);
}

}
