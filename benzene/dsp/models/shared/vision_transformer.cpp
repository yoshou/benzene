#include "dsp/models/shared/vision_transformer.h"

#include <cmath>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/reductions.h"
#include "dsp/hvx/scalar_math.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/attention.h"
#include "dsp/kernels/fetch.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/kernels/gelu.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/kernels/w8a8.h"
#include "dsp/runtime/int8_scale_table.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::vision_transformer {
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace block_stat = protocol::block_stat;
namespace w8a8 = kernels::w8a8;
namespace attention = kernels::attention;
namespace fp16_tile = kernels::fp16_tile;
namespace gelu = kernels::gelu;
using hvx::Mask;
using hvx::Vector;
using hvx::VectorPair;
using protocol::vision_transformer::BlockKind;
using Words = attention::Words;

constexpr int kRopeTablePositions = 128;
constexpr int kRopeTableValues = 64;
constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kKeyPass = 2048;  // keys per attention pass
constexpr int kPassBlocks = kKeyPass / 32;
constexpr size_t kTileHalfwords = 1024;  // an fp16 tile

template <size_t kVectors>
using ByteTiles = schedule::Buffer<Vector<uint8_t>, kVectors>;
template <size_t kVectors>
using HalfTiles = schedule::Buffer<Vector<_Float16>, kVectors>;
using QuadScratch = schedule::Scratch<Vector<_Float16>, 4 * kMlpHidden / 64>;

// The units (64 GEMM rows each) of `rows` rows.
inline int row_units(int rows) {
    return (rows + 63) / 64;
}

// HMX: the unit's 64 rows times every column block of the weights in the deep layout (L::deep(a), VTCM), which the
// driver places there by its own DMA during the layer's first unit (a.driver): that unit multiplies each pair of
// column blocks as it arrives, the transfers kAhead blocks ahead (the workers' first stage runs meanwhile).
template <class L, int kK, int kColumns>
struct GemmMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = kColumns / 32;
    static constexpr int kAhead = runtime::DmaRing::kCapacity - 2;  // even: the deep layout's pairs stay together

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Tiles> tiles,
                    schedule::Out<typename L::Sums> sums) {
        hmx::clear_integer_accumulator();
        if (L::first_unit(a) + unit.index != 0) {
            w8a8::multiply_deep<kK>(tiles.data, L::deep(a), 0, kBlocks, sums.data);
            return;
        }
        runtime::DmaRing & ring = *a.driver;
        ring.initialize_with_scalar_stores(runtime::DmaBypass::kDestination);
        int pushed = 0;
        const auto push_to = [&](int end) {
            end = end < kBlocks ? end : kBlocks;
            if (end <= pushed) return;
            w8a8::push_deep<kK>(ring, L::stream(a), pushed, end - pushed,
                                a.deep + static_cast<size_t>(pushed) * w8a8::column_block_bytes<kK>());
            pushed = end;
        };
        push_to(kAhead);
        for (int block = 0; block < kBlocks; block += 2) {
            const int count = kBlocks - block < 2 ? kBlocks - block : 2;
            for (int i = 0; i < count; i++) ring.pop();
            push_to(block + 2 + kAhead);
            w8a8::multiply_deep<kK>(tiles.data, a.deep, block, count,
                                    sums.data + static_cast<size_t>(block) * w8a8::kSliceVectors);
        }
    }
};

// The top of the session's VTCM (`bytes` of it) for a GEMM's weights in the deep layout, and the driver's ring that
// places them (GemmMultiply).
template <int kK, int kColumns>
runtime::Status place_weights(runtime::Session & session, uint8_t ** deep, uint32_t * bytes,
                              runtime::DmaRing ** driver) {
    *bytes = static_cast<uint32_t>(static_cast<size_t>(kColumns / 32 + 1) / 2 * 2 * w8a8::column_block_bytes<kK>());
    *driver = kernels::fetch::driver_ring(session);
    if (*driver == nullptr || *bytes > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
    *deep = session.vtcm() + session.vtcm_bytes() - *bytes;
    return {};
}

// ---- LayerNorm into activation tiles: per quad of GEMM rows (L::token(a, row): the row's token of x, -1: padding,
// valid rows first in a quad) the normalized fp16 rows, quantized; the rows' scales into L::row_scales(a).

// The row of quad `quad` + 1 of the part's quads [first_quad, end_quad) of the unit: past the part's last quad, the
// part's first quad of the next unit (rows prefetched a quad ahead: a thread's next prefetch cancels a running one).
inline int next_quad_row(int unit, int quad, int first_quad, int end_quad) {
    return quad + 1 < end_quad ? 64 * unit + 4 * (quad + 1) : 64 * (unit + 1) + 4 * first_quad;
}

// Layouts whose arguments carry lanes and a pool (fetch.h, the quads' rows by DMA into a lane's slots).
template <class L>
inline constexpr bool kStagedRows = requires(typename L::Arguments a) {
    a.lanes;
    a.pool;
};
template <class L>
inline constexpr size_t kQuadBytes = static_cast<size_t>(4) * L::kHidden * 4;

// The part's quads normalized from VTCM: each quad's rows by its lane's DMA (through L2: HVX stores wrote them),
// kSlots - 1 quads ahead of the one normalized.
template <class L>
inline void staged_norm_tiles(const typename L::Arguments & a, int unit, int first_quad, int end_quad,
                              Vector<uint8_t> * tiles, Vector<_Float16> * scratch) {
    const Vector<float> * gamma = hvx::vectors(L::gamma(a));
    const Vector<float> * beta = hvx::vectors(L::beta(a));
    const float * x = L::x(a);
    const runtime::Int8Scale * scales = L::int8_scales(a);
    float * row_scales = L::row_scales(a);
    kernels::fetch::Lane lane(*a.lanes, a.pool, kQuadBytes<L>, runtime::DmaBypass::kDestination);
    runtime::DmaRing & ring = lane.ring();
    int rows_of[kernels::fetch::kSlots];  // per slot its quad's valid rows (pushed)
    const auto push = [&](int quad) {
        auto * slot = reinterpret_cast<float *>(lane.slot(quad - first_quad));
        int rows = 0;
        for (int r = 0; r < 4; r++) {
            const int token = L::token(a, 64 * unit + 4 * quad + r);
            if (token < 0 || rows != r) continue;
            ring.push_contiguous(slot + r * L::kHidden, x + static_cast<size_t>(token) * L::kHidden, L::kHidden * 4);
            rows = r + 1;
        }
        rows_of[(quad - first_quad) % kernels::fetch::kSlots] = rows;
    };
    for (int quad = first_quad; quad < end_quad && quad < first_quad + kernels::fetch::kSlots - 1; quad++) push(quad);
    for (int quad = first_quad; quad < end_quad; quad++) {
        const int rows = rows_of[(quad - first_quad) % kernels::fetch::kSlots];
        for (int r = 0; r < rows; r++) ring.pop();
        if (quad + kernels::fetch::kSlots - 1 < end_quad) push(quad + kernels::fetch::kSlots - 1);
        auto * slot = reinterpret_cast<Vector<float> *>(lane.slot(quad - first_quad));
        const Vector<_Float16> * quad_rows[4];
        Vector<_Float16> * outputs[4];
        Vector<float> * inputs[4];
        for (int r = 0; r < 4; r++) {
            outputs[r] = scratch + r * (L::kHidden / 64);
            quad_rows[r] = outputs[r];
            inputs[r] = slot + static_cast<size_t>(r) * (L::kHidden / 32);  // past `rows`: stale, unused
        }
        float quad_scales[4];
        if (rows > 0) {
            w8a8::normalize_and_quantize_quad<L::kHidden>(inputs, rows, gamma, beta, L::epsilon(a), scales, outputs,
                                                          tiles + quad, quad_scales);
        } else {
            w8a8::quantize_quad<L::kHidden>(quad_rows, 0, scales, tiles + quad, quad_scales);
        }
        for (int r = 0; r < 4; r++) row_scales[64 * unit + 4 * quad + r] = quad_scales[r];
    }
}

template <class L>
inline void norm_tiles(const typename L::Arguments & a, int unit, int first_quad, int end_quad, Vector<uint8_t> * tiles,
                       Vector<_Float16> * scratch) {
    if constexpr (kStagedRows<L>) {
        if (a.pool != nullptr) {
            staged_norm_tiles<L>(a, unit, first_quad, end_quad, tiles, scratch);
            return;
        }
    }
    const Vector<float> * gamma = hvx::vectors(L::gamma(a));
    const Vector<float> * beta = hvx::vectors(L::beta(a));
    const float * x = L::x(a);
    const runtime::Int8Scale * scales = L::int8_scales(a);
    float * row_scales = L::row_scales(a);
    for (int quad = first_quad; quad < end_quad; quad++) {
        const int first = 64 * unit + 4 * quad;
        const int next = L::token(a, next_quad_row(unit, quad, first_quad, end_quad));
        if (next >= 0)
            hvx::prefetch_to_l2(x + static_cast<size_t>(next) * L::kHidden, L::kHidden * 4, L::kHidden * 4, 4);
        const Vector<_Float16> * quad_rows[4];
        Vector<_Float16> * outputs[4];
        const Vector<float> * inputs[4];
        int rows = 0;
        for (int r = 0; r < 4; r++) {
            outputs[r] = scratch + r * (L::kHidden / 64);
            quad_rows[r] = outputs[r];
            const int token = L::token(a, first + r);
            inputs[r] = hvx::vectors(x + static_cast<size_t>(token >= 0 ? token : 0) * L::kHidden);  // padding: unused
            if (token >= 0 && rows == r) rows = r + 1;
        }
        if (rows > 0) w8a8::normalize_quad<L::kHidden>(inputs, gamma, beta, L::epsilon(a), outputs);
        float quad_scales[4];
        w8a8::quantize_quad<L::kHidden>(quad_rows, rows, scales, tiles + quad, quad_scales);
        for (int r = 0; r < 4; r++) row_scales[first + r] = quad_scales[r];
    }
}

// Split by quads.
template <class L>
struct NormTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<typename L::Tiles> tiles, schedule::Local<QuadScratch> scratch) {
        norm_tiles<L>(a, L::first_unit(a) + unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts,
                      tiles.data, scratch.data);
    }
};

// ---- GEMM values into f32 rows: x[token] (+)= v + bias for the unit's GEMM rows (L::token(a, row), -1: none),
// L::kStride apart (L::kAccumulate: added).

template <class L, int kColumns>
inline void accumulate(const typename L::Arguments & a, int unit, int first_quad, int end_quad,
                       const Vector<uint8_t> * __restrict sums) {
    for (int quad = first_quad; quad < end_quad; quad++) {
        const int next = L::token(a, next_quad_row(unit, quad, first_quad, end_quad));
        if (next >= 0 && L::kAccumulate) {
            hvx::prefetch_to_l2(L::x(a) + static_cast<size_t>(next) * L::kStride, L::kStride * 4, L::kStride * 4, 4);
        }
        alignas(128) float row_scales[4];
        int tokens[4];
        for (int r = 0; r < 4; r++) {
            row_scales[r] = L::row_scales(a)[64 * unit + 4 * quad + r];
            tokens[r] = L::token(a, 64 * unit + 4 * quad + r);
        }
        if (tokens[0] < 0) continue;
        for (int cb = 0; cb < kColumns / 32; cb++) {
            Vector<float> rows[4];
            w8a8::quad_values(sums + static_cast<size_t>(cb) * w8a8::kSliceVectors, quad, row_scales,
                              hvx::load(L::column_scales(a) + 32 * cb),
                              L::bias(a) != nullptr ? hvx::load(L::bias(a) + 32 * cb) : Vector<float>::zero(), rows);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
                if (tokens[r] < 0) continue;
                Vector<float> & out = hvx::vectors(L::x(a) + static_cast<size_t>(tokens[r]) * L::kStride)[cb];
                out = L::kAccumulate ? out + rows[r] : rows[r];
            }
        }
    }
}

// ---- QKV: norm1 into tiles, the GEMM, then per 32-row block and head the attention tiles (QK LayerNorm and 2D RoPE
// in the aggregator's blocks)

struct QkvArguments {
    uint8_t * deep;  // the weights in the deep layout (VTCM)
    const float * x;
    const int * rows;  // GEMM (layout) row -> token, -1: padding
    int layout_rows;
    const float * gamma;
    const float * beta;
    float epsilon;
    const runtime::Int8Scale * int8_scales;
    float * row_scales;  // [layout rows]
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    const float * qk_norm;  // q gamma, q beta, k gamma, k beta [4][64]; nullptr: none
    Rope rope;
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
    float * gates;  // the fourth group's sigmoids [kHeads][layout rows][64] (kGroups 4)
    int blocks;     // layout rows / 32
    int first_unit;
    runtime::DmaRing * driver;      // places the weights (GemmMultiply)
    kernels::fetch::Lanes * lanes;  // the norm rows by DMA (staged_norm_tiles)
    uint8_t * pool;
};

// kGroups groups of kHidden columns: q, k, v (and the attention output's gates).
template <int kGroupsValue>
struct QkvLayout {
    using Arguments = QkvArguments;
    static constexpr int kGroups = kGroupsValue;
    static constexpr int kHidden = vision_transformer::kHidden;
    static const uint8_t * deep(const Arguments & a) { return a.deep; }
    struct Tiles : ByteTiles<static_cast<size_t>(kHidden / 32) * w8a8::kTileVectors> {};
    struct Sums : ByteTiles<static_cast<size_t>(kGroups * kHidden / 32) * w8a8::kSliceVectors> {};
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    static int first_unit(const Arguments & a) { return a.first_unit; }
    static const float * gamma(const Arguments & a) { return a.gamma; }
    static const float * beta(const Arguments & a) { return a.beta; }
    static float epsilon(const Arguments & a) { return a.epsilon; }
    static const float * x(const Arguments & a) { return a.x; }
    static const runtime::Int8Scale * int8_scales(const Arguments & a) { return a.int8_scales; }
    static float * row_scales(const Arguments & a) { return a.row_scales; }
    static int token(const Arguments & a, int row) { return row < a.layout_rows ? a.rows[row] : -1; }
};

// The sums of 4 rows' lanes (s[r]) together: row r's sum in the lanes r mod 4.
[[gnu::always_inline]] inline Vector<float> quad_sums(const Vector<float> (&s)[4]) {
    const VectorPair<float> p01 = hvx::interleave(s[1], s[0]);
    const VectorPair<float> p23 = hvx::interleave(s[3], s[2]);
    const VectorPair<float> p = hvx::interleave_chunks<8>(p23.low() + p23.high(), p01.low() + p01.high());
    Vector<float> u = p.low() + p.high();
    u = u + rotate_right_bytes(u, 64);
    u = u + rotate_right_bytes(u, 32);
    return u + rotate_right_bytes(u, 16);
}

// The lanes r mod 4 of v into every lane of out[r].
[[gnu::always_inline]] inline void broadcast_quad(Vector<float> v, Vector<float> (&out)[4]) {
    const VectorPair<float> rows = hvx::deinterleave(v, v);  // rows 0, 2 alternating | rows 1, 3
    const VectorPair<float> even = hvx::deinterleave(rows.low(), rows.low());
    const VectorPair<float> odd = hvx::deinterleave(rows.high(), rows.high());
    out[0] = even.low();
    out[1] = odd.low();
    out[2] = even.high();
    out[3] = odd.high();
}

// LayerNorm over a head's 64 values (v[t][r]: its column block t of row r) of 4 rows in f32, as kernels/layer_norm.h:
// the mean, then the variance of the centered values.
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
    broadcast_quad(vector_math::precise_reciprocal_square_root(quad_sums(s) * (1.0f / kHeadDimensions) + 1e-5f),
                   inverse);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
#pragma clang loop unroll(full)
        for (int t = 0; t < 2; t++) v[t][r] = v[t][r] * inverse[r] * gamma[t] + beta[t];
    }
}

// The cos and sin lanes of half t of a head at layout row `row` (Rope).
[[gnu::always_inline]] inline void rope_lanes(const Rope & rope, int row, int t, Vector<float> & cosines,
                                              Vector<float> & sines) {
    if (rope.axes == 2) {
        const float * angles = rope.table + static_cast<size_t>(rope.positions[2 * row + t]) * kRopeTableValues;
        cosines = hvx::load(angles);
        sines = hvx::load(angles + 32);
        return;
    }
    for (int axis = 0; axis < 3; axis++) {
        const float * angles =
            rope.table +
            ((static_cast<size_t>(axis) * rope.table_positions + rope.positions[3 * row + axis]) * 2 + t) * 64;
        cosines = axis == 0 ? hvx::load(angles) : cosines * hvx::load(angles);
        sines = axis == 0 ? hvx::load(angles + 32) : sines + hvx::load(angles + 32);
    }
}

// Split by heads: part p of kParts the heads p kHeads / kParts ...
template <int kGroups>
struct QkvTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const QkvArguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename QkvLayout<kGroups>::Sums> sums) {
        const int unit_index = a.first_unit + unit.index;
        for (int half = 0; half < 2; half++) {
            const int block = 2 * unit_index + half;
            if (block >= a.blocks) break;
            for (int head = part.index * kHeads / kParts; head < (part.index + 1) * kHeads / kParts; head++) {
                for (int group = 0; group < 3; group++) head_tiles(a, sums.data, block, half, head, group);
                if constexpr (kGroups == 4) head_gates(a, sums.data, block, half, head);
            }
        }
    }

    // The head's 32 rows of the gates group of the block: sigmoid of the values, f32 rows of the head's 64.
    static void head_gates(const QkvArguments & a, const Vector<uint8_t> * sums, int block, int half, int head) {
        const int first_block = 3 * (kHidden / 32) + head * kHeadTiles;
        for (int quad = 0; quad < 8; quad++) {
#pragma clang loop unroll(full)
            for (int t = 0; t < 2; t++) {
                Vector<float> v[4];
                w8a8::quad_values(sums + static_cast<size_t>(first_block + t) * w8a8::kSliceVectors, 8 * half + quad,
                                  a.row_scales + 32 * block + 4 * quad,
                                  hvx::load(a.column_scales + 32 * (first_block + t)),
                                  hvx::load(a.bias + 32 * (first_block + t)), v);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    hvx::vectors(a.gates + (static_cast<size_t>(head) * a.layout_rows + 32 * block + 4 * quad + r) *
                                               kHeadDimensions)[t] = vector_math::sigmoid(v[r]);
                }
            }
        }
    }

    // The head's 32 rows of group (q, k, v) of the block as f32, normalized and rotated, in fp16 words.
    static void head_tiles(const QkvArguments & a, const Vector<uint8_t> * sums, int block, int half, int head,
                           int group) {
        const float * row_scales = a.row_scales + 32 * block;
        const int first_block = group * (kHidden / 32) + head * kHeadTiles;
        const Vector<float> scales[2] = {hvx::load(a.column_scales + 32 * first_block),
                                         hvx::load(a.column_scales + 32 * first_block + 32)};
        const Vector<float> biases[2] = {hvx::load(a.bias + 32 * first_block),
                                         hvx::load(a.bias + 32 * first_block + 32)};
        const bool norm = group < 2 && a.qk_norm != nullptr;
        const bool rope = group < 2 && a.rope.axes != 0;
        Vector<float> gamma[2];
        Vector<float> beta[2];
        if (norm) {
            for (int t = 0; t < 2; t++) {
                gamma[t] = hvx::load_unaligned(a.qk_norm + 128 * group + 32 * t);
                beta[t] = hvx::load_unaligned(a.qk_norm + 128 * group + 64 + 32 * t);
            }
        }
        Words words[32];
        for (int quad = 0; quad < 8; quad++) {
            Vector<float> v[2][4];
#pragma clang loop unroll(full)
            for (int t = 0; t < 2; t++) {
                w8a8::quad_values(sums + static_cast<size_t>(first_block + t) * w8a8::kSliceVectors, 8 * half + quad,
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
                        rope_lanes(a.rope, row, t, cosines, sines);
                        v[t][r] = v[t][r] * cosines + rotate_right_bytes(v[t][r], 64) * sines;
                    }
                }
                words[4 * quad + r] = hvx::reinterpret<uint32_t>(to_float16(v[0][r], v[1][r]));
            }
        }
        const size_t head_block = static_cast<size_t>(head) * a.blocks + block;
        if (group == 1) {
            Vector<_Float16> * tiles = hvx::vectors(a.keys + head_block * kHeadTiles * kTileHalfwords);
            for (int line = 0; line < 16; line++) {
                const VectorPair<_Float16> lines = fp16_tile::lines_of_rows(
                    hvx::reinterpret<_Float16>(words[2 * line]), hvx::reinterpret<_Float16>(words[2 * line + 1]));
                tiles[line] = lines.low();
                tiles[kTileVectors + line] = lines.high();
            }
        } else if (group == 0) {
            Vector<_Float16> * tiles = hvx::vectors(a.queries + head_block * kHeadTiles * kTileHalfwords);
            attention::transpose_rows(words, tiles, tiles + kTileVectors);
        } else {
            Vector<_Float16> * first =
                hvx::vectors(a.values + (static_cast<size_t>(head) * kHeadTiles * a.blocks + block) * kTileHalfwords);
            attention::transpose_rows(words, first, first + static_cast<size_t>(a.blocks) * kTileVectors);
        }
    }

    static constexpr int kTileVectors = 16;
};

template <int kGroups>
using QkvSchedule =
    schedule::Pipeline<QkvArguments,
                       schedule::Chain<schedule::Stage<NormTiles<QkvLayout<kGroups>>, schedule::OnWorkers<1>,
                                                       schedule::Split<4>, schedule::Ring<12>>,
                                       schedule::Stage<GemmMultiply<QkvLayout<kGroups>, kHidden, kGroups * kHidden>,
                                                       schedule::OnDriver<0>, schedule::Ring<2>>,
                                       schedule::Stage<QkvTiles<kGroups>, schedule::OnWorkers<0>, schedule::Split<4>>>>;

// ---- the attention of one head: its K / V^T tiles copied into VTCM, per query block its segment's keys in passes of
// kKeyPass keys (the passes merged by their offsets and sums)

struct AttentionArguments {
    const _Float16 * queries;  // Q^T of every head
    const Vector<_Float16> * key_region;
    const Vector<_Float16> * value_region;
    _Float16 * outputs;  // [layout rows][1024]
    float * state;       // [layout rows][64] running outputs, then [layout rows][4] statistics
    int head;
    int blocks;
    int segment_blocks;
    int segment_tokens;
    int pass_first;  // the pass's first key block within the segment
    bool single;     // one pass covers every segment
    bool first_pass;
    int first_unit;
};

template <int kPassBlocksValue>
struct AttentionLayout {
    using Arguments = AttentionArguments;
    static constexpr int kDTiles = kHeadTiles;
    static constexpr int kPass = kPassBlocksValue;
    struct Queries : HalfTiles<static_cast<size_t>(kHeadTiles + 1) * 16> {};
    struct Scores : HalfTiles<static_cast<size_t>(kPass) * 16> {};
    struct Probabilities : HalfTiles<static_cast<size_t>(kPass + 1) * 16> {};
    struct Outputs : HalfTiles<static_cast<size_t>(kHeadTiles) * 16> {};
    static attention::KeyRange keys(const Arguments & a, int unit) {
        const int block = a.first_unit + unit;
        const int first = block / a.segment_blocks * a.segment_blocks + a.pass_first;
        int keys = a.segment_tokens - 32 * a.pass_first;
        keys = keys < 32 * kPass ? keys : 32 * kPass;
        return {(keys + 31) / 32, keys, static_cast<size_t>(first) * kHeadTiles, static_cast<size_t>(first)};
    }
    static const Vector<_Float16> * key_tiles(const Arguments & a) { return a.key_region; }
    static const Vector<_Float16> * value_tiles(const Arguments & a) { return a.value_region; }
    static int value_stride(const Arguments & a) { return a.blocks; }
};

inline float * pass_statistics(const AttentionArguments & a, int block) {
    return a.state + static_cast<size_t>(a.blocks) * 32 * kHeadDimensions + static_cast<size_t>(block) * 4 * 32;
}

template <class Layout>
struct LoadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const AttentionArguments & a, schedule::Unit unit, schedule::Out<typename Layout::Queries> out) {
        const size_t head_block = static_cast<size_t>(a.head) * a.blocks + a.first_unit + unit.index;
        const Vector<_Float16> * tiles = hvx::vectors(a.queries + head_block * kHeadTiles * kTileHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class Layout>
struct PassSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const AttentionArguments & a, schedule::Unit unit, schedule::In<typename Layout::Scores> in,
                    schedule::Out<typename Layout::Probabilities> out) {
        const attention::KeyRange range = Layout::keys(a, unit.index);
        if (a.single) {
            attention::softmax(in.data, out.data, range.keys);
            return;
        }
        Vector<float> statistics[2];
        attention::softmax(in.data, out.data, range.keys, statistics);
        float * s = pass_statistics(a, a.first_unit + unit.index);
        hvx::store(s, statistics[0]);
        hvx::store(s + 32, statistics[1]);
    }
};

// The block's 32 rows of the head: one pass written as fp16 rows, passes merged in f32 (attention::merge_weights), the
// last written.
template <class Layout>
struct WriteHeadRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const AttentionArguments & a, schedule::Unit unit, schedule::In<typename Layout::Outputs> in) {
        const int block = a.first_unit + unit.index;
        Words rows[32];
        attention::untranspose_rows(in.data, in.data + 16, rows);
        _Float16 * out =
            a.outputs + static_cast<size_t>(32) * block * kHidden + static_cast<size_t>(a.head) * kHeadDimensions;
        if (a.single) {
            for (int r = 0; r < 32; r++)
                hvx::vectors(out + static_cast<size_t>(r) * kHidden)[0] = hvx::reinterpret<_Float16>(rows[r]);
            return;
        }
        float * s = pass_statistics(a, block);
        const bool last = a.segment_blocks - a.pass_first <= Layout::kPass;
        alignas(128) float weights[2][32];
        attention::merge_weights(s, a.first_pass, weights);
        for (int r = 0; r < 32; r++) {
            const VectorPair<float> merged =
                attention::merge_row(hvx::vectors(a.state + (static_cast<size_t>(32) * block + r) * kHeadDimensions),
                                     hvx::reinterpret<_Float16>(rows[r]), weights, r, a.first_pass);
            if (last) hvx::vectors(out + static_cast<size_t>(r) * kHidden)[0] = to_float16(merged.low(), merged.high());
        }
    }
};

// Passes of kPass key blocks: rings deep enough for every worker to run a softmax.
template <int kPass, int kRing>
using AttentionSchedule = schedule::Pipeline<
    AttentionArguments,
    schedule::Chain<
        schedule::Stage<LoadQueries<AttentionLayout<kPass>>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::RegionScores<AttentionLayout<kPass>>, schedule::OnDriver<0>, schedule::Ring<kRing>>,
        schedule::Stage<PassSoftmax<AttentionLayout<kPass>>, schedule::OnWorkers<1>, schedule::Ring<kRing>>,
        schedule::Stage<attention::RegionValues<AttentionLayout<kPass>>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteHeadRows<AttentionLayout<kPass>>, schedule::OnWorkers<2>>>>;

constexpr int kLongPassBlocks = 272;  // 8704 keys in one pass

// Every head: its K / V^T tiles in a region at the top of the session's VTCM, brought in by DMA (through L2, where the
// QKV pass left them); its query blocks in runs of at most kMaximumUnits units per pass. Passes of kPassBlocks key
// blocks keep a second region, where the next head's tiles arrive while the current one runs; the long pass gives
// that space to its rings (every worker in a softmax) and waits for each head's tiles.
runtime::Status attend(runtime::Session & session, Workspace * w, int layout_rows, int segment_blocks,
                       int segment_tokens) {
    const int blocks = layout_rows / 32;
    const size_t head_tiles = static_cast<size_t>(blocks) * kHeadTiles;
    const size_t half = head_tiles * fp16_tile::kBytes;
    const size_t region = 2 * half;
    const bool long_pass = segment_blocks > kPassBlocks && segment_blocks <= kLongPassBlocks;
    const int regions = long_pass ? 1 : 2;
    if (regions * region > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
    auto * top = reinterpret_cast<Vector<_Float16> *>(session.vtcm() + session.vtcm_bytes() - regions * region);
    runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - regions * region));
    runtime::DmaRing * caller = caller_ring(session);
    if (caller == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    runtime::DmaRing & ring = *caller;
    const auto keys_of = [&](int head) { return top + static_cast<size_t>(head % regions) * 2 * head_tiles * 16; };
    const auto fetch = [&](int head) {
        Vector<_Float16> * keys = keys_of(head);
        ring.push_contiguous(keys, w->key_tiles.get() + static_cast<size_t>(head) * head_tiles * kTileHalfwords,
                             static_cast<uint32_t>(half));
        ring.push_contiguous(keys + head_tiles * 16,
                             w->value_tiles.get() + static_cast<size_t>(head) * head_tiles * kTileHalfwords,
                             static_cast<uint32_t>(half));
    };

    AttentionArguments a{};
    a.queries = w->query_tiles.get();
    a.outputs = w->attention_output.get();
    a.state = w->attention_state.get();
    a.blocks = blocks;
    a.segment_blocks = segment_blocks;
    a.segment_tokens = segment_tokens;
    a.single = segment_blocks <= (long_pass ? kLongPassBlocks : kPassBlocks);
    const int pass_blocks = long_pass ? kLongPassBlocks : kPassBlocks;
    const int runs = (blocks + schedule::kMaximumUnits - 1) / schedule::kMaximumUnits;
    const int per_run = (blocks + runs - 1) / runs;
    if (regions == 2) fetch(0);
    for (int head = 0; head < kHeads; head++) {
        if (regions == 1) fetch(head);
        ring.pop();
        ring.pop();
        if (regions == 2 && head + 1 < kHeads) fetch(head + 1);
        a.head = head;
        a.key_region = keys_of(head);
        a.value_region = a.key_region + head_tiles * 16;
        for (int pass = 0; pass < segment_blocks; pass += pass_blocks) {
            a.pass_first = pass;
            a.first_pass = pass == 0;
            for (int first = 0; first < blocks; first += per_run) {
                a.first_unit = first;
                const int count = blocks - first < per_run ? blocks - first : per_run;
                const runtime::Status status = long_pass ? AttentionSchedule<kLongPassBlocks, 5>::run(below, a, count)
                                                         : AttentionSchedule<kPassBlocks, 6>::run(below, a, count);
                if (!status) {
                    ring.drain();
                    return status;
                }
            }
        }
    }
    return {};
}

// ---- the output projection: the attention's fp16 rows times the inverse smoothing, quantized; the GEMM; x += v + b

struct ProjectionArguments {
    uint8_t * deep;           // the weights in the deep layout (VTCM)
    const _Float16 * rows;    // [layout rows][1024]
    const int * layout_rows;  // token -> layout row; nullptr: the token
    int tokens;
    const float * inverse_scale;
    const runtime::Int8Scale * int8_scales;
    float * row_scales;  // [tokens]
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    float * x;
    int first_unit;
    runtime::DmaRing * driver;  // places the weights (GemmMultiply)
};

template <int kK>
struct ProjectionTiles : ByteTiles<static_cast<size_t>(kK / 32) * w8a8::kTileVectors> {};

// kK-wide fp16 rows times kColumns columns into f32 rows kColumns apart, added to them (kAccumulate) or in their place.
template <int kKValue, int kColumnsValue, bool kAccumulateValue>
struct ProjectionLayout {
    using Arguments = ProjectionArguments;
    static constexpr int kK = kKValue;
    static constexpr int kColumns = kColumnsValue;
    static constexpr int kStride = kColumnsValue;
    static constexpr bool kAccumulate = kAccumulateValue;
    static const uint8_t * deep(const Arguments & a) { return a.deep; }
    using Tiles = ProjectionTiles<kK>;
    struct Sums : ByteTiles<static_cast<size_t>(kColumns / 32) * w8a8::kSliceVectors> {};
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    static int first_unit(const Arguments & a) { return a.first_unit; }
    static float * row_scales(const Arguments & a) { return a.row_scales; }
    static const float * column_scales(const Arguments & a) { return a.column_scales; }
    static const float * bias(const Arguments & a) { return a.bias; }
    static float * x(const Arguments & a) { return a.x; }
    static int token(const Arguments & a, int row) { return row < a.tokens ? row : -1; }
};

// Split by quads.
template <int kK>
struct ScaledTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const ProjectionArguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<ProjectionTiles<kK>> tiles, schedule::Local<QuadScratch> scratch) {
        Vector<_Float16> scale[kK / 64];
        for (int v = 0; v < kK / 64; v++) {
            scale[v] = to_float16(hvx::load(a.inverse_scale + 64 * v), hvx::load(a.inverse_scale + 64 * v + 32));
        }
        const int unit_index = a.first_unit + unit.index;
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        for (int quad = first_quad; quad < end_quad; quad++) {
            const int first = 64 * unit_index + 4 * quad;
            const int next = next_quad_row(unit_index, quad, first_quad, end_quad);
            if (next < a.tokens) {
                const int row = a.layout_rows != nullptr ? a.layout_rows[next] : next;
                hvx::prefetch_to_l2(a.rows + static_cast<size_t>(row) * kK, kK * 2, kK * 2, 4);
            }
            const Vector<_Float16> * quad_rows[4];
            int rows = 0;
            for (int r = 0; r < 4; r++) {
                Vector<_Float16> * out = scratch.data + r * (kK / 64);
                quad_rows[r] = out;
                if (first + r >= a.tokens) continue;
                const int row = a.layout_rows != nullptr ? a.layout_rows[first + r] : first + r;
                const Vector<_Float16> * in = hvx::vectors(a.rows + static_cast<size_t>(row) * kK);
                for (int v = 0; v < kK / 64; v++) out[v] = in[v] * scale[v];
                rows = r + 1;
            }
            float quad_scales[4];
            w8a8::quantize_quad<kK>(quad_rows, rows, a.int8_scales, tiles.data + quad, quad_scales);
            for (int r = 0; r < 4; r++) {
                if (first + r < a.tokens) a.row_scales[first + r] = quad_scales[r];
            }
        }
    }
};

// Split by quads.
template <class L, int kColumns>
struct Accumulate {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> sums) {
        accumulate<L, kColumns>(a, L::first_unit(a) + unit.index, 16 * part.index / kParts,
                                16 * (part.index + 1) / kParts, sums.data);
    }
};

template <int kK, int kColumns, bool kAccumulate>
using ProjectionSchedule = schedule::Pipeline<
    ProjectionArguments,
    schedule::Chain<schedule::Stage<ScaledTiles<kK>, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<3>>,
                    schedule::Stage<GemmMultiply<ProjectionLayout<kK, kColumns, kAccumulate>, kK, kColumns>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Accumulate<ProjectionLayout<kK, kColumns, kAccumulate>, kColumns>,
                                    schedule::OnWorkers<1>, schedule::Split<4>>>>;

// ---- the MLP of kH -> kM -> kH: norm2, fc1, GELU (table) and fc2's inverse smoothing into fc2's activation tiles
// (DDR), per 64-row block its kM / 32 tiles, with the rows' scales; then fc2 on those tiles into x

struct Fc1Arguments {
    uint8_t * deep;  // the weights in the deep layout (VTCM)
    const float * x;
    int first_token;  // of the chunk
    int tokens;       // in the chunk
    const float * gamma;
    const float * beta;
    float epsilon;
    const runtime::Int8Scale * int8_scales;
    float * row_scales;  // [chunk tokens]
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    const _Float16 * gelu_table;         // VTCM
    const Vector<_Float16> * smoothing;  // VTCM: per column block fc2's 32 inverse scales, each twice
    uint8_t * hidden_tiles;              // per 64-row block 128 activation tiles
    float * hidden_scales;               // [chunk tokens]
    int first_unit;
    runtime::DmaRing * driver;      // places the weights (GemmMultiply)
    kernels::fetch::Lanes * lanes;  // the norm rows by DMA (staged_norm_tiles)
    uint8_t * pool;
};

template <int kH, int kM>
struct Fc1Layout {
    using Arguments = Fc1Arguments;
    static constexpr int kHidden = kH;
    static const uint8_t * deep(const Arguments & a) { return a.deep; }
    struct Tiles : ByteTiles<static_cast<size_t>(kH / 32) * w8a8::kTileVectors> {};
    struct Sums : ByteTiles<static_cast<size_t>(kM / 32) * w8a8::kSliceVectors> {};
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    static int first_unit(const Arguments & a) { return a.first_unit; }
    static const float * gamma(const Arguments & a) { return a.gamma; }
    static const float * beta(const Arguments & a) { return a.beta; }
    static float epsilon(const Arguments & a) { return a.epsilon; }
    static const float * x(const Arguments & a) { return a.x; }
    static const runtime::Int8Scale * int8_scales(const Arguments & a) { return a.int8_scales; }
    static float * row_scales(const Arguments & a) { return a.row_scales; }
    static int token(const Arguments & a, int row) { return row < a.tokens ? a.first_token + row : -1; }
};

// The hidden rows of the unit's quads (split by quads), in place in their sums' lines (w8a8::gelu_lines, kStep blocks
// at a time), then times fc2's inverse smoothing with the rows' largest magnitudes; then the quads' lines of fc2's
// activation tiles (DDR).
template <class L, int kM>
struct Fc1Hidden {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlocks = kM / 32;
    static constexpr int kStep = 4;
    static constexpr int kFullSteps = kBlocks / kStep * kStep;
    static constexpr int kFullEights = kBlocks / 8 * 8;

    template <int kParts>
    static void run(const Fc1Arguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> in) {
        static_assert(16 % kParts == 0);
        constexpr int kQuads = 16 / kParts;
        const int unit_index = a.first_unit + unit.index;
        const int first_quad = kQuads * part.index;
        auto * sums = const_cast<Vector<uint8_t> *>(in.data);
        const _Float16 * table = a.gelu_table;
        const float * column_scales = a.column_scales;
        const float * biases = a.bias;
        const Vector<_Float16> * smoothing = a.smoothing;

        for (int quad = first_quad; quad < first_quad + kQuads; quad++) {
            alignas(128) float row_scales[4];
            for (int r = 0; r < 4; r++) row_scales[r] = a.row_scales[64 * unit_index + 4 * quad + r];
            for (int first = 0; first < kFullSteps; first += kStep) {
                w8a8::gelu_lines<kStep>(sums + static_cast<size_t>(first) * w8a8::kSliceVectors, quad, row_scales,
                                        column_scales + 32 * first, biases + 32 * first, table);
            }
            if constexpr (kFullSteps < kBlocks) {
                w8a8::gelu_lines<kBlocks - kFullSteps>(sums + static_cast<size_t>(kFullSteps) * w8a8::kSliceVectors,
                                                       quad, row_scales, column_scales + 32 * kFullSteps,
                                                       biases + 32 * kFullSteps, table);
            }
        }

        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        Vector<_Float16> inverse[kQuads][2];
        for (int quad = first_quad; quad < first_quad + kQuads; quad++) {
            Vector<int16_t> maxima[2] = {Vector<int16_t>::zero(), Vector<int16_t>::zero()};
            const auto hidden = [&](int block) {
                Vector<uint8_t> * slices = sums + static_cast<size_t>(block) * w8a8::kSliceVectors;
#pragma clang loop unroll(full)
                for (int pair = 0; pair < 2; pair++) {
                    const Vector<_Float16> y = w8a8::gelu_pair(slices, quad, pair, smoothing[block]);
                    reinterpret_cast<Vector<_Float16> *>(slices)[(2 + pair) * w8a8::kTileVectors + quad] = y;
                    maxima[pair] = max(maxima[pair], hvx::reinterpret<int16_t>(y) & magnitude);
                }
            };
            for (int first = 0; first < kFullEights; first += 8) {
#pragma clang loop unroll(full)
                for (int block = first; block < first + 8; block++) hidden(block);
            }
            for (int block = kFullEights; block < kBlocks; block++) hidden(block);
            uint16_t bits[4];
            w8a8::pair_magnitude_bits(maxima, bits);
            uint32_t inverse_bits[4];
            for (int r = 0; r < 4; r++) {
                const int row = 64 * unit_index + 4 * quad + r;
                const runtime::Int8Scale scale =
                    row < a.tokens ? a.int8_scales[bits[r]] : runtime::Int8Scale{0.0f, 0, 0};
                a.hidden_scales[row] = scale.scale;
                inverse_bits[r] = scale.inverse_bits;
            }
            for (int pair = 0; pair < 2; pair++) {
                inverse[quad - first_quad][pair] =
                    w8a8::pair_inverse(inverse_bits[2 * pair], inverse_bits[2 * pair + 1]);
            }
        }

        write_lines<kQuads>(
            sums, inverse, first_quad,
            hvx::vectors(a.hidden_tiles + static_cast<size_t>(unit_index) * kBlocks * w8a8::kTileBytes));
    }

    // The quads' lines of the tiles (DDR) from their activations in the blocks' lines 2 and 3.
    template <int kQuads>
    [[gnu::always_inline]] static void write_lines(const Vector<uint8_t> * __restrict sums,
                                                   const Vector<_Float16> (&inverse)[kQuads][2], int first_quad,
                                                   Vector<uint8_t> * __restrict tiles) {
        for (int block = 0; block < kBlocks; block++) {
            const auto * lines =
                reinterpret_cast<const Vector<_Float16> *>(sums + static_cast<size_t>(block) * w8a8::kSliceVectors);
#pragma clang loop unroll(full)
            for (int q = 0; q < kQuads; q++) {
                const int quad = first_quad + q;
                tiles[block * w8a8::kTileVectors + quad] =
                    w8a8::hidden_line(lines[2 * w8a8::kTileVectors + quad], lines[3 * w8a8::kTileVectors + quad],
                                      inverse[q][0], inverse[q][1]);
            }
        }
    }
};

// The sums of a unit take kM / 32 * 8 KB: two of them in VTCM beside the weights past 4096 columns.
template <int kH, int kM>
using Fc1Schedule = schedule::Pipeline<
    Fc1Arguments,
    schedule::Chain<schedule::Stage<NormTiles<Fc1Layout<kH, kM>>, schedule::OnWorkers<0>, schedule::Split<4>,
                                    schedule::Ring<(kM > 4096 ? 3 : 6)>>,
                    schedule::Stage<GemmMultiply<Fc1Layout<kH, kM>, kH, kM>, schedule::OnDriver<0>,
                                    schedule::Ring<(kM > 4096 ? 2 : 3)>>,
                    schedule::Stage<Fc1Hidden<Fc1Layout<kH, kM>, kM>, schedule::OnWorkers<1>, schedule::Split<4>>>>;

struct Fc2Arguments {
    uint8_t * deep;  // the weights in the deep layout (VTCM)
    const uint8_t * hidden_tiles;
    float * hidden_scales;
    int first_token;
    int tokens;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    float * x;
    int first_unit;
    runtime::DmaRing * driver;  // places the weights (GemmMultiply)
};

template <int kH, int kM>
struct Fc2Layout {
    using Arguments = Fc2Arguments;
    static constexpr int kStride = kH;
    static constexpr bool kAccumulate = true;
    static const uint8_t * deep(const Arguments & a) { return a.deep; }
    struct Tiles : ByteTiles<static_cast<size_t>(kM / 32) * w8a8::kTileVectors> {};
    struct Sums : ByteTiles<static_cast<size_t>(kH / 32) * w8a8::kSliceVectors> {};
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    static int first_unit(const Arguments & a) { return a.first_unit; }
    static float * row_scales(const Arguments & a) { return a.hidden_scales; }
    static const float * column_scales(const Arguments & a) { return a.column_scales; }
    static const float * bias(const Arguments & a) { return a.bias; }
    static float * x(const Arguments & a) { return a.x; }
    static int token(const Arguments & a, int row) { return row < a.tokens ? a.first_token + row : -1; }
};

template <class L>
struct LoadHiddenTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Fc2Arguments & a, schedule::Unit unit, schedule::Out<typename L::Tiles> tiles) {
        const auto * source =
            hvx::vectors(a.hidden_tiles + static_cast<size_t>(a.first_unit + unit.index) * L::Tiles::kCount * 128);
        for (size_t v = 0; v < L::Tiles::kCount; v++) tiles.data[v] = source[v];
    }
};

template <int kH, int kM>
using Fc2Schedule = schedule::Pipeline<
    Fc2Arguments,
    schedule::Chain<schedule::Stage<LoadHiddenTiles<Fc2Layout<kH, kM>>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<GemmMultiply<Fc2Layout<kH, kM>, kM, kH>, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Accumulate<Fc2Layout<kH, kM>, kH>, schedule::OnWorkers<1>, schedule::Split<4>>>>;

// ---- normalize(): the input tiles of other GEMMs (DDR)

struct NormArguments {
    const float * x;
    const int * rows;
    int tokens;
    int layout_rows;
    const float * gamma;
    const float * beta;
    float epsilon;
    const runtime::Int8Scale * int8_scales;
    float * row_scales;
    uint8_t * tiles;
    int first_unit;
};

struct NormLayout {
    using Arguments = NormArguments;
    static constexpr int kHidden = vision_transformer::kHidden;
    static int first_unit(const Arguments & a) { return a.first_unit; }
    static const float * gamma(const Arguments & a) { return a.gamma; }
    static const float * beta(const Arguments & a) { return a.beta; }
    static float epsilon(const Arguments & a) { return a.epsilon; }
    static const float * x(const Arguments & a) { return a.x; }
    static const runtime::Int8Scale * int8_scales(const Arguments & a) { return a.int8_scales; }
    static float * row_scales(const Arguments & a) { return a.row_scales; }
    static int token(const Arguments & a, int row) {
        if (row >= a.layout_rows) return -1;
        if (a.rows != nullptr) return a.rows[row];
        return row < a.tokens ? row : -1;
    }
};

struct NormToMemory {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const NormArguments & a, schedule::Unit unit, schedule::Local<QuadScratch> scratch) {
        const int unit_index = a.first_unit + unit.index;
        norm_tiles<NormLayout>(
            a, unit_index, 0, 16,
            hvx::vectors(a.tiles + static_cast<size_t>(unit_index) * (kHidden / 32) * w8a8::kTileBytes), scratch.data);
    }
};

using NormSchedule =
    schedule::Pipeline<NormArguments, schedule::Chain<schedule::Stage<NormToMemory, schedule::OnWorkers<0>>>>;

// ---- the patch embedding: fp16 rows times an fp16 weight stream into x rows

struct EmbeddingArguments {
    const _Float16 * patches;  // [frames * patch count][inputs]
    int patches_per_frame;
    int count;  // patches
    int tokens_per_frame;
    int special_tokens;
    const uint8_t * stream;
    float * x;
    int first_unit;
};

// Patches of kInputs fp16 values.
template <int kInputs>
struct EmbeddingLayout {
    static constexpr int kTiles = kInputs / 32;
    struct Input : HalfTiles<static_cast<size_t>(kTiles) * 16> {};
    struct Stream : fp16_tile::Weights<kTiles, kHidden / 32> {
        static const uint8_t * source(const EmbeddingArguments & a) { return a.stream; }
    };
};

struct EmbeddingOutput : HalfTiles<static_cast<size_t>(kHidden / 32) * 16> {};

template <int kInputs>
struct GatherPatches {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EmbeddingArguments & a, schedule::Unit unit,
                    schedule::Out<typename EmbeddingLayout<kInputs>::Input> tiles) {
        const int first = 32 * (a.first_unit + unit.index);
        for (int line = 0; line < 16; line++) {
            const int even = first + 2 * line;
            const Vector<_Float16> * a_row =
                even < a.count ? hvx::vectors(a.patches + static_cast<size_t>(even) * kInputs) : nullptr;
            const Vector<_Float16> * b_row =
                even + 1 < a.count ? hvx::vectors(a.patches + static_cast<size_t>(even + 1) * kInputs) : nullptr;
            for (int v = 0; v < kInputs / 64; v++) {
                const VectorPair<_Float16> lines =
                    fp16_tile::lines_of_rows(a_row != nullptr ? a_row[v] : Vector<_Float16>::zero(),
                                             b_row != nullptr ? b_row[v] : Vector<_Float16>::zero());
                tiles.data[(2 * v) * 16 + line] = lines.low();
                tiles.data[(2 * v + 1) * 16 + line] = lines.high();
            }
        }
    }
};

struct WritePatchRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const EmbeddingArguments & a, schedule::Unit unit, schedule::In<EmbeddingOutput> tiles) {
        const int first = 32 * (a.first_unit + unit.index);
        for (int line = 0; line < 16; line++) {
            for (int p = 0; p < 2; p++) {
                const int patch = first + 2 * line + p;
                if (patch >= a.count) continue;
                const int token =
                    patch / a.patches_per_frame * a.tokens_per_frame + a.special_tokens + patch % a.patches_per_frame;
                Vector<float> * out = hvx::vectors(a.x + static_cast<size_t>(token) * kHidden);
                for (int t = 0; t < kHidden / 64; t++) {
                    const VectorPair<_Float16> rows =
                        fp16_tile::rows_of_lines(tiles.data[(2 * t) * 16 + line], tiles.data[(2 * t + 1) * 16 + line]);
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
    schedule::Chain<schedule::Stage<GatherPatches<kInputs>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<fp16_tile::Matmul<typename EmbeddingLayout<kInputs>::Input,
                                                      typename EmbeddingLayout<kInputs>::Stream, EmbeddingOutput>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<WritePatchRows, schedule::OnWorkers<1>>>>;

// A pipeline over `units` units in as few runs as kMaximumUnits allows, of equal size (a.first_unit).
template <class Schedule, class Arguments>
runtime::Status run_units(runtime::Session & session, Arguments a, int units) {
    const int runs = (units + schedule::kMaximumUnits - 1) / schedule::kMaximumUnits;
    const int per_run = runs > 0 ? (units + runs - 1) / runs : 0;
    for (int first = 0; first < units; first += per_run) {
        a.first_unit = first;
        if (const runtime::Status status = Schedule::run(session, a, units - first < per_run ? units - first : per_run);
            !status) {
            return status;
        }
    }
    return {};
}

struct PatchNormJob {
    Workspace * workspace;
    const float * gamma;
    const float * beta;
};

void normalize_patch_token(void * context, int token, int) {
    const auto * job = static_cast<const PatchNormJob *>(context);
    const Workspace * w = job->workspace;
    if (token % w->tokens_per_frame < w->special_tokens) return;
    auto * x = hvx::vectors(w->x.get() + static_cast<size_t>(token) * kHidden);
    kernels::layer_norm::normalize_row<kHidden / 32>(x, x, hvx::vectors(job->gamma), hvx::vectors(job->beta), 1e-6f);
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
    auto * x = hvx::vectors(job->x + static_cast<size_t>(token) * kHidden);
    if (index < job->special_token_count) {
        const auto * source = hvx::vectors(job->special_tokens + static_cast<size_t>(index) * kHidden);
        for (int k = 0; k < kHidden / 32; k++) x[k] = source[k];
        return;
    }

    const auto * position =
        hvx::vectors(job->positions + static_cast<size_t>(index - job->special_token_count) * kHidden);
    for (int k = 0; k < kHidden / 32; k++) x[k] = x[k] + position[k];
}

void set_rope_position(runtime::HeapArray<int16_t> & positions, int row, int token, int special_tokens,
                       int patch_columns) {
    const int patch = token - special_tokens;
    positions[2 * row] = static_cast<int16_t>(patch < 0 ? 0 : patch / patch_columns + 1);
    positions[2 * row + 1] = static_cast<int16_t>(patch < 0 ? 0 : patch % patch_columns + 1);
}

}  // namespace

runtime::Status normalize(runtime::Session & session, Workspace * w, const float * gamma, const float * beta,
                          float epsilon, const int * rows, int layout_rows) {
    const NormArguments a{w->x.get(),
                          rows,
                          w->tokens,
                          layout_rows,
                          gamma,
                          beta,
                          epsilon,
                          runtime::int8_scales(session),
                          w->input_row_scales.get(),
                          w->input_tiles.get(),
                          0};
    return run_units<NormSchedule>(session, a, row_units(layout_rows));
}

namespace {

struct CallerRing {
    runtime::HeapObject<runtime::DmaRing> ring;
};

}  // namespace

runtime::DmaRing * caller_ring(runtime::Session & session) {
    CallerRing * state = session.state<CallerRing>();
    if (state == nullptr) return nullptr;
    if (!state->ring) {
        state->ring = runtime::allocate_object<runtime::DmaRing>(64);
        if (!state->ring) return nullptr;
        state->ring->initialize(runtime::DmaBypass::kDestination);
    }
    return state->ring.get();
}

runtime::Status allocate_workspace(Workspace * w, int tokens, int rows) {
    if (w->token_capacity >= tokens && w->row_capacity >= rows) return {};

    *w = Workspace{};
    const size_t rows64 = static_cast<size_t>(rows + 63) / 64 * 64;
    const size_t tile_halfwords = static_cast<size_t>(kHeads) * (rows / 32) * kHeadTiles * kTileHalfwords;
    const size_t tokens64 = static_cast<size_t>(tokens + 63) / 64 * 64;
    const size_t chunk64 = tokens64 < static_cast<size_t>(kMlpChunkTokens) ? tokens64 : kMlpChunkTokens;

    w->x = runtime::allocate_array<float>(static_cast<size_t>(tokens) * kHidden);
    w->input_tiles = runtime::allocate_array<uint8_t>(rows64 * kHidden, 4096);
    w->input_row_scales = runtime::allocate_array<float>(rows64);
    w->query_tiles = runtime::allocate_array<_Float16>(tile_halfwords, 4096);
    w->key_tiles = runtime::allocate_array<_Float16>(tile_halfwords, 4096);
    w->value_tiles = runtime::allocate_array<_Float16>(tile_halfwords, 4096);
    w->attention_state = runtime::allocate_array<float>(static_cast<size_t>(rows) * (kHeadDimensions + 4));
    w->attention_output = runtime::allocate_array<_Float16>(static_cast<size_t>(rows) * kHidden);
    w->row_scales = runtime::allocate_array<float>(rows64 > static_cast<size_t>(tokens) + 64 ? rows64 : tokens + 64);
    w->hidden_tiles = runtime::allocate_array<uint8_t>(chunk64 * kMlpHidden, 4096);
    w->hidden_scales = runtime::allocate_array<float>(chunk64 + 64);
    w->frame_rows = runtime::allocate_array<int>(rows);
    w->global_rows = runtime::allocate_array<int>(rows);
    w->token_frame_rows = runtime::allocate_array<int>(tokens);
    w->frame_positions = runtime::allocate_array<int16_t>(static_cast<size_t>(rows) * 2);
    w->global_positions = runtime::allocate_array<int16_t>(static_cast<size_t>(rows) * 2);
    w->rope_table = runtime::allocate_array<float>(static_cast<size_t>(kRopeTablePositions) * kRopeTableValues);

    const bool allocated = w->x && w->input_tiles && w->input_row_scales && w->query_tiles && w->key_tiles &&
                           w->value_tiles && w->attention_state && w->attention_output && w->row_scales &&
                           w->hidden_tiles && w->hidden_scales && w->frame_rows && w->global_rows &&
                           w->token_frame_rows && w->frame_positions && w->global_positions && w->rope_table;
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }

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

    w->rope_positions = (patch_rows > patch_columns ? patch_rows : patch_columns) + 1;
    for (int position = 0; position < w->rope_positions; position++) {
        float * cosines = w->rope_table.get() + static_cast<size_t>(position) * kRopeTableValues;
        float * sines = cosines + 32;
        for (int i = 0; i < 16; i++) {
            const float frequency = 1.0f / powf(100.0f, static_cast<float>(2 * i) / 32.0f);
            const float angle = static_cast<float>(position) * frequency;
            cosines[i] = cosf(angle);
            cosines[i + 16] = cosines[i];
            sines[i] = -sinf(angle);
            sines[i + 16] = sinf(angle);
        }
    }
    return {};
}

template <int kGroups>
runtime::Status qkv_groups(runtime::Session & session, const QkvArguments & a, int layout_rows) {
    uint32_t bytes = 0;
    QkvArguments placed_arguments = a;
    const runtime::Status placed =
        place_weights<kHidden, kGroups * kHidden>(session, &placed_arguments.deep, &bytes, &placed_arguments.driver);
    if (!placed) return placed;
    const size_t pool_bytes = kernels::fetch::pool_bytes(kQuadBytes<QkvLayout<kGroups>>);
    placed_arguments.lanes = session.state<kernels::fetch::Lanes>();
    if (placed_arguments.lanes == nullptr || bytes + pool_bytes > session.vtcm_bytes()) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    placed_arguments.pool = placed_arguments.deep - pool_bytes;
    runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - bytes - pool_bytes));
    return run_units<QkvSchedule<kGroups>>(below, placed_arguments, row_units(layout_rows));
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
    a.int8_scales = runtime::int8_scales(session);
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
    return gates != nullptr ? qkv_groups<4>(session, a, layout_rows) : qkv_groups<3>(session, a, layout_rows);
}

template <int kK, int kColumns, bool kAccumulate>
runtime::Status project_rows(runtime::Session & session, ProjectionArguments a) {
    uint32_t bytes = 0;
    const runtime::Status placed = place_weights<kK, kColumns>(session, &a.deep, &bytes, &a.driver);
    if (!placed) return placed;
    runtime::Session below = session.with_vtcm_bytes(session.vtcm_bytes() - bytes);
    return run_units<ProjectionSchedule<kK, kColumns, kAccumulate>>(below, a, row_units(a.tokens));
}

runtime::Status project(runtime::Session & session, const LayerWeights & layer, Workspace * w, const int * token_rows) {
    return project_rows<kHidden, kHidden, true>(
        session,
        {nullptr, w->attention_output.get(), token_rows, w->tokens, layer.part<float>(block_part::kOutputInverseScale),
         runtime::int8_scales(session), w->row_scales.get(), layer.part<uint8_t>(block_part::kOutputWeights),
         layer.part<float>(block_part::kOutputScales), layer.part<float>(block_part::kOutputBias), w->x.get(), 0});
}

template <int kK, int kColumns, bool kAccumulate>
runtime::Status linear(runtime::Session & session, float * row_scales, const _Float16 * rows, int tokens,
                       const float * inverse_scale, const GemmWeights & weights, const float * bias, float * out) {
    return project_rows<kK, kColumns, kAccumulate>(
        session, {nullptr, rows, nullptr, tokens, inverse_scale, runtime::int8_scales(session), row_scales,
                  weights.stream, weights.column_scales, bias, out, 0});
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

void copy_to_cache(const Workspace & w, int head, int stride, int first, int blocks, uint8_t * keys, uint8_t * values,
                   int capacity, int slot) {
    constexpr size_t kTileBytes = kTileHalfwords * sizeof(_Float16);
    memcpy(keys + (static_cast<size_t>(head) * capacity + slot) * 2 * kTileBytes,
           w.key_tiles.get() + (static_cast<size_t>(head) * stride + first) * 2 * kTileHalfwords,
           static_cast<size_t>(blocks) * 2 * kTileBytes);
    for (int dt = 0; dt < 2; dt++) {
        memcpy(values + ((static_cast<size_t>(head) * 2 + dt) * capacity + slot) * kTileBytes,
               w.value_tiles.get() + ((static_cast<size_t>(head) * 2 + dt) * stride + first) * kTileHalfwords,
               static_cast<size_t>(blocks) * kTileBytes);
    }
}

runtime::Status run_block(runtime::Session & session, const LayerWeights & layer, BlockKind kind, Workspace * w,
                          int32_t * statistics) {
    const bool global = kind == BlockKind::kGlobal;
    const bool aggregator = kind != BlockKind::kDinov2;
    const int layout_rows = global ? w->global_layout_rows : w->frame_layout_rows;
    runtime::StageTimer timer(statistics);

    const Rope rope = aggregator ? Rope{2, global ? w->global_positions.get() : w->frame_positions.get(),
                                        w->rope_table.get(), w->rope_positions}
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
                    vector_math::GeluForm form, int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    const runtime::Int8Scale * int8_scales = runtime::int8_scales(session);
    // rounded up to a tile: the weights below it stay tile-aligned (HMX)
    constexpr size_t kSmoothingBytes = (static_cast<size_t>(kM / 32) * hvx::kVectorBytes + 2047) / 2048 * 2048;
    auto * table = reinterpret_cast<_Float16 *>(session.vtcm() + session.vtcm_bytes() - gelu::kTableBytes);
    if (!gelu::place_table(*b.gelu_table, table, form)) return std::unexpected(runtime::Error::kNoMemory);
    auto * smoothing = reinterpret_cast<Vector<_Float16> *>(reinterpret_cast<uint8_t *>(table) - kSmoothingBytes);
    for (int block = 0; block < kM / 32; block++) {
        const Vector<float> scale = hvx::load(mlp.fc2_inverse_scale + 32 * block);
        smoothing[block] = to_float16_interleaved(scale, scale);
    }
    runtime::Session below =
        session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - gelu::kTableBytes - kSmoothingBytes));
    const int chunks = (b.tokens + kMlpChunkTokens - 1) / kMlpChunkTokens;
    const int chunk = (b.tokens + 64 * chunks - 1) / (64 * chunks) * 64;
    for (int first = 0; first < b.tokens; first += chunk) {
        const int tokens = b.tokens - first < chunk ? b.tokens - first : chunk;
        uint8_t * fc1_weights = nullptr;
        uint32_t fc1_bytes = 0;
        runtime::DmaRing * driver = nullptr;
        runtime::Status status = place_weights<kH, kM>(below, &fc1_weights, &fc1_bytes, &driver);
        if (!status) return status;
        const size_t pool_bytes = kernels::fetch::pool_bytes(kQuadBytes<Fc1Layout<kH, kM>>);
        kernels::fetch::Lanes * lanes = session.state<kernels::fetch::Lanes>();
        if (lanes == nullptr || fc1_bytes + pool_bytes > below.vtcm_bytes()) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
        runtime::Session fc1_session =
            below.with_vtcm_bytes(static_cast<uint32_t>(below.vtcm_bytes() - fc1_bytes - pool_bytes));
        const Fc1Arguments fc1{fc1_weights,
                               b.x,
                               first,
                               tokens,
                               mlp.norm_gamma,
                               mlp.norm_beta,
                               epsilon,
                               int8_scales,
                               b.row_scales,
                               mlp.fc1.stream,
                               mlp.fc1.column_scales,
                               mlp.fc1_bias,
                               table,
                               smoothing,
                               b.hidden_tiles,
                               b.hidden_scales,
                               0,
                               driver,
                               lanes,
                               fc1_weights - pool_bytes};
        status = run_units<Fc1Schedule<kH, kM>>(fc1_session, fc1, row_units(tokens));
        if (!status) return status;
        if (statistics != nullptr) timer.lap(block_stat::kFc1Microseconds);

        uint8_t * fc2_weights = nullptr;
        uint32_t fc2_bytes = 0;
        status = place_weights<kM, kH>(below, &fc2_weights, &fc2_bytes, &driver);
        if (!status) return status;
        runtime::Session fc2_session = below.with_vtcm_bytes(below.vtcm_bytes() - fc2_bytes);
        const Fc2Arguments fc2{fc2_weights,    b.hidden_tiles,        b.hidden_scales, first, tokens,
                               mlp.fc2.stream, mlp.fc2.column_scales, mlp.fc2_bias,    b.x,   0,
                               driver};
        status = run_units<Fc2Schedule<kH, kM>>(fc2_session, fc2, row_units(tokens));
        if (!status) return status;
        if (statistics != nullptr) timer.lap(block_stat::kFc2Microseconds);
    }
    return {};
}

template runtime::Status mlp<kHidden, kMlpHidden>(runtime::Session &, const MlpBuffers &, const MlpWeights &, float,
                                                  vector_math::GeluForm, int32_t *);
template runtime::Status mlp<1152, 4320>(runtime::Session &, const MlpBuffers &, const MlpWeights &, float,
                                         vector_math::GeluForm, int32_t *);

runtime::Status run_mlp(runtime::Session & session, Workspace * w, const MlpWeights & weights, float epsilon,
                        int32_t * statistics) {
    return mlp<kHidden, kMlpHidden>(
        session,
        {w->x.get(), w->tokens, w->row_scales.get(), w->hidden_tiles.get(), w->hidden_scales.get(), &w->gelu_table},
        weights, epsilon, vector_math::GeluForm::kErf, statistics);
}

runtime::Status embed(runtime::Session & session, Workspace * w, const uint8_t * embedding_weights,
                      const _Float16 * patches, int patch_inputs, const float * positions,
                      const float * special_tokens) {
    const int patch_count = w->patch_rows * w->patch_columns;
    const EmbeddingArguments embedding{patches,
                                       patch_count,
                                       w->frames * patch_count,
                                       w->tokens_per_frame,
                                       w->special_tokens,
                                       embedding_weights,
                                       w->x.get(),
                                       0};
    const int units = (embedding.count + 31) / 32;
    runtime::Status status;
    if (patch_inputs == 640) {
        status = run_units<EmbeddingSchedule<640>>(session, embedding, units);
    } else if (patch_inputs == 256) {
        status = run_units<EmbeddingSchedule<256>>(session, embedding, units);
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

}  // namespace benzene::models::vision_transformer
