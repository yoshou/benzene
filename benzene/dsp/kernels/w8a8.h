#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hmx/instructions.h"
#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/quantization.h"
#include "dsp/hvx/reductions.h"
#include "dsp/hvx/scalar_math.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fetch.h"
#include "dsp/kernels/gelu.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/int8_scale_table.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"

// W8A8 GEMMs on HMX. Activation tiles hold int8 codes + 128 (64 rows x 32 depth positions: byte (r / 4) * 128 + k * 4
// + r % 4) with a scale per row; the weight stream (python/benzene/kernels/gemm_w8a8.py) per 32-column block K / 32
// tiles of 1 KB (byte (k / 4) * 128 + c * 4 + k % 4 holds W[c][32 kt + k]), then 4 output blocks of 256 B whose stores
// keep the slices of the int32 sum (the +128 removed by their bias), with a scale per column. The value of row r,
// column c: v = sum * row_scale[r] * column_scale[c] (+ bias), from the slices on HVX.
namespace benzene::kernels::w8a8 {

using hvx::Mask;
using hvx::Vector;
using hvx::VectorPair;

constexpr size_t kTileBytes = 2048;
constexpr int kTileVectors = static_cast<int>(kTileBytes / hvx::kVectorBytes);
constexpr size_t kWeightTileBytes = 1024;
constexpr size_t kSliceBytes = 4 * kTileBytes;  // the 4 slices of a 64 x 32 sum
constexpr int kSliceVectors = static_cast<int>(kSliceBytes / hvx::kVectorBytes);

template <int kK>
constexpr size_t column_block_bytes() {
    return static_cast<size_t>(kK / 32) * kWeightTileBytes + 1024;
}

// HMX: 64 rows (kK / 32 activation tiles) times `blocks` column blocks of the stream from `column`, each block's sums
// as its 4 slices into sums (kSliceBytes per block).
template <int kK>
[[gnu::always_inline]] inline void multiply(const Vector<uint8_t> * tiles, const uint8_t * column, int blocks,
                                            Vector<uint8_t> * sums) {
    constexpr int kKTiles = kK / 32;
    const int per_load = hmx::tiles_per_load(kKTiles);
    const auto * activations = reinterpret_cast<const uint8_t *>(tiles);
    for (int block = 0; block < blocks; block++) {
        const uint8_t * weights = column + static_cast<size_t>(block) * column_block_bytes<kK>();
        for (int first = 0; first < kKTiles; first += per_load) {
            const int count = kKTiles - first < per_load ? kKTiles - first : per_load;
            hmx::multiply_uint8_int8(activations + static_cast<size_t>(first) * kTileBytes,
                                     weights + static_cast<size_t>(first) * kWeightTileBytes,
                                     static_cast<uint32_t>(count) * kTileBytes - 1);
        }
        hmx::store_int32_as_uint8_slices(sums + static_cast<size_t>(block) * kSliceVectors,
                                         weights + static_cast<size_t>(kKTiles) * kWeightTileBytes);
    }
}

// The same from the deep layout of the stream (place_deep): a column block's 1 KB rows (its weight tiles, then its
// output blocks) 2 KB apart, column blocks 2i and 2i + 1 at the even and the odd KB of a region of two blocks.
template <int kK>
[[gnu::always_inline]] inline void multiply_deep(const Vector<uint8_t> * tiles, const uint8_t * deep, int first_block,
                                                 int blocks, Vector<uint8_t> * sums) {
    constexpr int kKTiles = kK / 32;
    const int per_load = hmx::tiles_per_load(kKTiles);
    const auto * activations = reinterpret_cast<const uint8_t *>(tiles);
    for (int block = 0; block < blocks; block++) {
        const int b = first_block + block;
        const uint8_t * weights = deep + static_cast<size_t>(b / 2) * 2 * column_block_bytes<kK>() +
                                  static_cast<size_t>(b % 2) * kWeightTileBytes;
        hmx::clear_integer_accumulator();  // the deep weights' other KB accumulates too; a store clears only its own
        for (int first = 0; first < kKTiles; first += per_load) {
            const int count = kKTiles - first < per_load ? kKTiles - first : per_load;
            hmx::multiply_uint8_int8_deep_weights(activations + static_cast<size_t>(first) * kTileBytes,
                                                  weights + static_cast<size_t>(first) * 2 * kWeightTileBytes,
                                                  static_cast<uint32_t>(count) * kTileBytes - 1);
        }
        hmx::store_int32_as_uint8_slices(sums + static_cast<size_t>(block) * kSliceVectors,
                                         weights + static_cast<size_t>(kKTiles) * 2 * kWeightTileBytes);
    }
}

// Column blocks [first, first + blocks) of a stream (DDR, read-only) into the deep layout at `deep` (VTCM) by DMA, one
// 2D transfer per block (L2 bypassed), not waited for (blocks < the ring's capacity, the ring empty).
template <int kK>
inline void push_deep(runtime::DmaRing & ring, const uint8_t * stream, int first, int blocks, uint8_t * deep) {
    constexpr uint32_t kRows = kK / 32 + 1;
    ring.set_bypass(runtime::DmaBypass::kBoth);
    for (int block = 0; block < blocks; block++) {
        ring.push(deep + static_cast<size_t>(block / 2) * 2 * column_block_bytes<kK>() +
                      static_cast<size_t>(block % 2) * kWeightTileBytes,
                  stream + static_cast<size_t>(first + block) * column_block_bytes<kK>(), kWeightTileBytes, kRows,
                  2 * kWeightTileBytes, kWeightTileBytes);
    }
    ring.set_bypass(runtime::DmaBypass::kDestination);
}

// The same for column blocks [0, blocks), waited for.
template <int kK>
inline void place_deep(runtime::DmaRing & ring, const uint8_t * stream, int blocks, uint8_t * deep) {
    constexpr int kStep = runtime::DmaRing::kCapacity - 2;  // even: the blocks' pairs stay together
    ring.drain();
    for (int first = 0; first < blocks; first += kStep) {
        push_deep<kK>(ring, stream, first, blocks - first < kStep ? blocks - first : kStep,
                      deep + static_cast<size_t>(first) * column_block_bytes<kK>());
        ring.drain();
    }
}

// The values of rows 4 quad .. 4 quad + 3 of a column block (its slices): sum * row scale * column scale + bias.
[[gnu::always_inline]] inline void quad_values(const Vector<uint8_t> * __restrict slices, int quad,
                                               const float * row_scales, Vector<float> column_scale, Vector<float> bias,
                                               Vector<float> (&rows)[4]) {
    Vector<int32_t> sums[4];
    hmx::load_int32_row_quad(slices, quad, sums);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        rows[r] = to_float(sums[r]) * column_scale * Vector<float>::splat(row_scales[r]) + bias;
    }
}

// Quantization of 4 rows of fp16 values into one line of their activation tiles: per row its largest magnitude ->
// the session's int8 scale (inverse = 127 / amax in fp16, scale = 1 / inverse), codes 128 + round(y * inverse).
// Rows past `rows` (padding) get code 128 and scale 0.
template <int kK>
[[gnu::always_inline]] inline void quantize_quad(const Vector<_Float16> * const (&quad)[4], int rows,
                                                 const runtime::Int8Scale * scales, Vector<uint8_t> * line,
                                                 float * row_scales) {
    const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
    Vector<int16_t> maxima[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        maxima[r] = Vector<int16_t>::zero();
        if (r < rows) {
            for (int v = 0; v < kK / 64; v++)
                maxima[r] = max(maxima[r], hvx::reinterpret<int16_t>(quad[r][v]) & magnitude);
        }
    }
    uint16_t bits[4];
    hvx::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
    uint16_t inverse[4];
    const Vector<_Float16> * present[4];
    for (int r = 0; r < 4; r++) {
        const runtime::Int8Scale scale = r < rows ? scales[bits[r]] : runtime::Int8Scale{0.0f, 0, 0};
        inverse[r] = scale.inverse_bits;
        row_scales[r] = scale.scale;
        present[r] = r < rows ? quad[r] : nullptr;
    }
    hvx::quantize_four_rows_f16(present, inverse, kK, reinterpret_cast<uint8_t *>(line));
}

// LayerNorm of 4 rows of kK f32 values into fp16, as kernels/layer_norm.h: the mean, the variance of the centered
// values, y = (x - mean) * rsqrt(variance + epsilon) * gamma + beta, all in vectors.
template <int kK>
[[gnu::always_inline]] inline void normalize_quad(const Vector<float> * const (&rows)[4], const Vector<float> * gamma,
                                                  const Vector<float> * beta, float epsilon,
                                                  Vector<_Float16> * const (&out)[4]) {
    constexpr int kVectors = kK / 32;
    constexpr float kInverseCount = 1.0f / static_cast<float>(kK);
    const Vector<float> * __restrict x[4] = {rows[0], rows[1], rows[2], rows[3]};
    Vector<_Float16> * __restrict y[4] = {out[0], out[1], out[2], out[3]};
    const Vector<float> * __restrict g = gamma;
    const Vector<float> * __restrict b = beta;
    Vector<float> mean[4];
    Vector<float> scale[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        mean[r] = Vector<float>::zero();
        scale[r] = Vector<float>::zero();
    }
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) mean[r] = mean[r] + x[r][i];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) mean[r] = vector_math::sum_to_all_lanes(mean[r]) * kInverseCount;
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const Vector<float> centered = x[r][i] - mean[r];
            scale[r] = scale[r] + centered * centered;
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        scale[r] = vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(scale[r]) * kInverseCount +
                                                               epsilon);
    }
    for (int i = 0; i < kVectors / 2; i++) {
        const Vector<float> g0 = g[2 * i];
        const Vector<float> g1 = g[2 * i + 1];
        const Vector<float> b0 = b[2 * i];
        const Vector<float> b1 = b[2 * i + 1];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            y[r][i] = to_float16((x[r][2 * i] - mean[r]) * scale[r] * g0 + b0,
                                 (x[r][2 * i + 1] - mean[r]) * scale[r] * g1 + b1);
        }
    }
}

// normalize_quad then quantize_quad of 4 rows (the first `rows` valid) the caller's own (VTCM): the centered values in
// place of the rows, the outputs' magnitudes taken as they are made; the same values as the two.
template <int kK>
[[gnu::always_inline]] inline void normalize_and_quantize_quad(Vector<float> * const (&rows)[4], int count,
                                                               const Vector<float> * gamma, const Vector<float> * beta,
                                                               float epsilon, const runtime::Int8Scale * scales,
                                                               Vector<_Float16> * const (&out)[4],
                                                               Vector<uint8_t> * line, float * row_scales) {
    constexpr int kVectors = kK / 32;
    constexpr float kInverseCount = 1.0f / static_cast<float>(kK);
    Vector<float> * __restrict x[4] = {rows[0], rows[1], rows[2], rows[3]};
    Vector<_Float16> * __restrict y[4] = {out[0], out[1], out[2], out[3]};
    const Vector<float> * __restrict g = gamma;
    const Vector<float> * __restrict b = beta;
    const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
    Vector<float> mean[4];
    Vector<float> scale[4];
    Vector<int16_t> maxima[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        mean[r] = Vector<float>::zero();
        scale[r] = Vector<float>::zero();
        maxima[r] = Vector<int16_t>::zero();
    }
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) mean[r] = mean[r] + x[r][i];
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) mean[r] = vector_math::sum_to_all_lanes(mean[r]) * kInverseCount;
    for (int i = 0; i < kVectors; i++) {
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const Vector<float> centered = x[r][i] - mean[r];
            x[r][i] = centered;
            scale[r] = scale[r] + centered * centered;
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        scale[r] = vector_math::precise_reciprocal_square_root(vector_math::sum_to_all_lanes(scale[r]) * kInverseCount +
                                                               epsilon);
    }
    for (int i = 0; i < kVectors / 2; i++) {
        const Vector<float> g0 = g[2 * i];
        const Vector<float> g1 = g[2 * i + 1];
        const Vector<float> b0 = b[2 * i];
        const Vector<float> b1 = b[2 * i + 1];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            const Vector<_Float16> v =
                to_float16(x[r][2 * i] * scale[r] * g0 + b0, x[r][2 * i + 1] * scale[r] * g1 + b1);
            y[r][i] = v;
            maxima[r] = max(maxima[r], hvx::reinterpret<int16_t>(v) & magnitude);
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        if (r >= count) maxima[r] = Vector<int16_t>::zero();
    }
    uint16_t bits[4];
    hvx::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
    uint16_t inverse[4];
    const Vector<_Float16> * present[4];
    for (int r = 0; r < 4; r++) {
        const runtime::Int8Scale s = r < count ? scales[bits[r]] : runtime::Int8Scale{0.0f, 0, 0};
        inverse[r] = s.inverse_bits;
        row_scales[r] = s.scale;
        present[r] = r < count ? out[r] : nullptr;
    }
    hvx::quantize_four_rows_f16(present, inverse, kK, reinterpret_cast<uint8_t *>(line));
}

// ---- an MLP's hidden activations from fc1's sums, for fc2: per quad of rows the fp16 values of rows 0, 1 and of rows
// 2, 3 interleaved, as int8_activation_line pairs them; a line of fc2's activation tiles is 128 + round(y * inverse)
// of such a pair (hidden_line), with per row the int8 scale of its largest magnitude.

// GELU (kernels/gelu.h) of x = fp16(v + bias) of a quad of kBlocks column blocks (their slices from `slices`, VTCM;
// column_scales and bias from their first column), in place: x into the quad's lines of slices 0 and 1, T(|x|)
// gathered into its lines of slices 2 and 3. The gathers come after all the loads (no load moves past a gather).
template <int kBlocks>
[[gnu::always_inline]] inline void gelu_lines(Vector<uint8_t> * slices, int quad, const float * row_scales,
                                              const float * column_scales, const float * bias, const _Float16 * table) {
    Vector<_Float16> x[kBlocks][2];
#pragma clang loop unroll(full)
    for (int b = 0; b < kBlocks; b++) {
        Vector<float> v[4];
        quad_values(slices + static_cast<size_t>(b) * kSliceVectors, quad, row_scales,
                    hvx::load(column_scales + 32 * b), hvx::load(bias + 32 * b), v);
        x[b][0] = to_float16_interleaved(v[0], v[1]);
        x[b][1] = to_float16_interleaved(v[2], v[3]);
    }
#pragma clang loop unroll(full)
    for (int b = 0; b < kBlocks; b++) {
        auto * lines = reinterpret_cast<Vector<_Float16> *>(slices + static_cast<size_t>(b) * kSliceVectors);
        lines[quad] = x[b][0];
        lines[kTileVectors + quad] = x[b][1];
        gelu::gather(table, x[b][0], lines + 2 * kTileVectors + quad);
        gelu::gather(table, x[b][1], lines + 3 * kTileVectors + quad);
    }
}

// The GELU of pair `pair` (rows 0, 1 or 2, 3) of a quad of a block after gelu_lines, times `smoothing` (fp16, each
// column's twice).
[[gnu::always_inline]] inline Vector<_Float16> gelu_pair(const Vector<uint8_t> * slices, int quad, int pair,
                                                         Vector<_Float16> smoothing) {
    const auto * lines = reinterpret_cast<const Vector<_Float16> *>(slices);
    return (lines[(2 + pair) * kTileVectors + quad] +
            max(lines[pair * kTileVectors + quad], Vector<_Float16>::zero())) *
           smoothing;
}

// The largest magnitudes (fp16 bits) of rows 0, 1 (maxima[0]'s even / odd lanes) and 2, 3 (maxima[1]'s), in lanes
// 0 .. 3.
[[gnu::always_inline]] inline Vector<int16_t> pair_magnitudes(const Vector<int16_t> (&maxima)[2]) {
    const VectorPair<int16_t> words = hvx::interleave_chunks<4>(maxima[1], maxima[0]);
    Vector<int16_t> m = max(words.low(), words.high());  // even words: rows 0, 1; odd words: rows 2, 3
    for (int bytes = 64; bytes >= 8; bytes >>= 1) m = max(m, rotate_right_bytes(m, bytes));
    return m;
}

inline void pair_magnitude_bits(const Vector<int16_t> (&maxima)[2], uint16_t (&bits)[4]) {
    alignas(128) uint16_t lanes[64];
    hvx::store(lanes, pair_magnitudes(maxima));
    for (int r = 0; r < 4; r++) bits[r] = lanes[r];
}

// The inverse scales (fp16 bits) of a pair of rows, each in its lanes.
[[gnu::always_inline]] inline Vector<_Float16> pair_inverse(uint32_t first, uint32_t second) {
    return hvx::reinterpret<_Float16>(Vector<uint32_t>::splat(first | second << 16));
}

// A line of fc2's activation tiles from a quad's two pairs and their inverse scales.
[[gnu::always_inline]] inline Vector<uint8_t> hidden_line(Vector<_Float16> rows_01, Vector<_Float16> rows_23,
                                                          Vector<_Float16> inverse_01, Vector<_Float16> inverse_23) {
    return hvx::reinterpret<uint8_t>(round_to_int8_interleaved(rows_01 * inverse_01, rows_23 * inverse_23)) ^ 0x80;
}

// ---- few rows (at most 64 kRowBlocks) against a large weight stream: the stream in runs of the column blocks that fit
// VTCM, each run's blocks and the rows' activation tiles resident (DMA); per unit a group of kGroup column blocks times
// the rows on HMX, then the f32 values of its columns. The layer L gives: Arguments; kK, kN, kGroup, kRowBlocks;
// stream(a), tiles(a) (per row block its kK / 32 activation tiles, quantize_rows), row_scales(a), rows(a),
// column_scales(a), bias(a) (nullptr: none); write(a, row, column, values) of 32 columns' values
// sum * row scale * column scale + bias.

// rows[0 .. count) (kK f32 each, `stride` apart) quantized per row (scale amax / 127) into activation tiles, per row
// block its kK / 32.
template <int kK>
inline void quantize_rows(const float * rows, int count, int stride, int row_blocks, uint8_t * tiles, float * scales) {
    for (int quad = 0; quad < 16 * row_blocks; quad++) {
        const Vector<float> * quad_rows[4];
        for (int r = 0; r < 4; r++) {
            const int row = 4 * quad + r;
            quad_rows[r] = row < count ? hvx::vectors(rows + static_cast<size_t>(row) * stride) : nullptr;
        }
        hvx::quantize_four_rows_f32(quad_rows, kK,
                                    tiles + static_cast<size_t>(quad / 16) * (kK / 32) * kTileBytes +
                                        static_cast<size_t>(quad % 16) * hvx::kVectorBytes,
                                    scales + 4 * quad);
    }
}

// A run: the layer's column blocks [first_block, first_block + blocks).
template <class L>
struct GroupRun {
    const typename L::Arguments * layer;
    int first_block;
    int blocks;
};

constexpr size_t kRunBytes = size_t{6} << 20;  // a run's resident column blocks

template <class L>
constexpr int kRunBlocks = static_cast<int>(kRunBytes / column_block_bytes<L::kK>()) / L::kGroup * L::kGroup;

template <class L>
struct RowTiles : schedule::Weights<static_cast<size_t>(L::kRowBlocks) * (L::kK / 32) * kTileBytes> {
    static const uint8_t * source(const GroupRun<L> & r) { return L::tiles(*r.layer); }
    static uint32_t bytes(const GroupRun<L> & r) {
        return static_cast<uint32_t>((L::rows(*r.layer) + 63) / 64 * (L::kK / 32) * kTileBytes);
    }
};

template <class L>
struct RunBlocks : schedule::Weights<static_cast<size_t>(kRunBlocks<L>) * column_block_bytes<L::kK>()> {
    static const uint8_t * source(const GroupRun<L> & r) {
        return L::stream(*r.layer) + static_cast<size_t>(r.first_block) * column_block_bytes<L::kK>();
    }
    static uint32_t bytes(const GroupRun<L> & r) {
        return static_cast<uint32_t>(static_cast<size_t>(r.blocks) * column_block_bytes<L::kK>());
    }
};

template <class L>
struct GroupSums : schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(L::kRowBlocks) * L::kGroup * kSliceVectors> {};

template <class L>
struct MultiplyGroup {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const GroupRun<L> & r, schedule::Unit unit, schedule::Resident<RowTiles<L>> tiles,
                    schedule::Resident<RunBlocks<L>> blocks, schedule::Out<GroupSums<L>> sums) {
        hmx::clear_integer_accumulator();
        const int row_blocks = (L::rows(*r.layer) + 63) / 64;
        const uint8_t * group = blocks.data + static_cast<size_t>(unit.index) * L::kGroup * column_block_bytes<L::kK>();
        for (int rb = 0; rb < row_blocks; rb++) {
            multiply<L::kK>(reinterpret_cast<const Vector<uint8_t> *>(tiles.data) +
                                static_cast<size_t>(rb) * (L::kK / 32) * kTileVectors,
                            group, L::kGroup, sums.data + static_cast<size_t>(rb) * L::kGroup * kSliceVectors);
        }
    }
};

template <class L>
struct WriteGroup {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const GroupRun<L> & r, schedule::Unit unit, schedule::In<GroupSums<L>> sums) {
        const typename L::Arguments & a = *r.layer;
        const int rows = L::rows(a);
        for (int block = 0; block < L::kGroup; block++) {
            const int column = 32 * (r.first_block + unit.index * L::kGroup + block);
            const Vector<float> scale = hvx::load(L::column_scales(a) + column);
            const Vector<float> bias = L::bias(a) != nullptr ? hvx::load(L::bias(a) + column) : Vector<float>::zero();
            for (int quad = 0; 4 * quad < rows; quad++) {
                Vector<float> values[4];
                quad_values(sums.data + (static_cast<size_t>(quad / 16) * L::kGroup + block) * kSliceVectors, quad % 16,
                            L::row_scales(a) + 4 * quad, scale, bias, values);
                for (int r = 0; r < 4 && 4 * quad + r < rows; r++) L::write(a, 4 * quad + r, column, values[r]);
            }
        }
    }
};

template <class L>
using GroupSchedule =
    schedule::Pipeline<GroupRun<L>,
                       schedule::Chain<schedule::Stage<MultiplyGroup<L>, schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<WriteGroup<L>, schedule::OnWorkers<0>>>>;

// The layer in runs of kRunBlocks column blocks (its activation tiles in DDR, coherent: the DMA bypasses L2).
template <class L>
runtime::Status run_groups(runtime::Session & session, const typename L::Arguments & a) {
    static_assert(L::kN % (32 * L::kGroup) == 0 && kRunBlocks<L> > 0 &&
                  kRunBlocks<L> / L::kGroup <= schedule::kMaximumUnits);
    for (int first = 0; first < L::kN / 32; first += kRunBlocks<L>) {
        const GroupRun<L> r{&a, first, L::kN / 32 - first < kRunBlocks<L> ? L::kN / 32 - first : kRunBlocks<L>};
        if (const runtime::Status status = GroupSchedule<L>::run(session, r, r.blocks / L::kGroup); !status) {
            return status;
        }
    }
    return {};
}

// ---- streamed GEMMs: the activation tiles of a chunk of row blocks resident in VTCM, the weights (deep layout)
// through VTCM in runs of column blocks with room for two runs. The driver streams the runs itself (its own ring,
// scalar code): at a run's first unit it waits for the run's blocks and starts the next run's, which arrive while the
// run multiplies; a chunk's units, run by run, go in as few pipeline runs as kMaximumUnits allows. A run's units: per
// row block of the chunk its groups of kGroup column blocks, multiplied on HMX, then written by the layout's writer.
// The layout L gives:
//   Arguments; kK; kN (a multiple of 32 kGroup); kGroup; kRunBlocks (column blocks per run, a multiple of kGroup, at
//   most 62); kChunkBlocks (the most row blocks per chunk); stream(a); Write: the writer, a split HVX kernel of
//   (const StreamRun<L> &, Unit, Part, In<StreamSums<L>>). run_streamed's layouts also give row_blocks(a) and the
//   activation tiles (per row block kK / 32): with kTilesInMemory tiles(a), in DDR (coherent through L2), else
//   load(session, a, first row block, row blocks, tiles) puts a chunk's into VTCM, a status.

// A streamed GEMM's VTCM at the top of the session's: the chunk's tiles, then the runs' slots.
template <class L>
struct StreamRegions {
    static constexpr int kBlocks = L::kN / 32;
    static constexpr int kRuns = (kBlocks + L::kRunBlocks - 1) / L::kRunBlocks;
    static constexpr size_t kSlotBytes = static_cast<size_t>(L::kRunBlocks + 1) / 2 * 2 * column_block_bytes<L::kK>();
    static constexpr size_t kChunkBytes = static_cast<size_t>(L::kChunkBlocks) * (L::kK / 32) * kTileBytes;
    static constexpr int kSlots = kRuns > 1 ? 2 : 1;
    static constexpr size_t kTopBytes = kChunkBytes + kSlots * kSlotBytes;
    static int run_blocks(int run) {
        return kBlocks - run * L::kRunBlocks < L::kRunBlocks ? kBlocks - run * L::kRunBlocks : L::kRunBlocks;
    }
    static uint8_t * top(const runtime::Session & session) { return session.vtcm() + session.vtcm_bytes() - kTopBytes; }
    static uint8_t * slot(const runtime::Session & session, int sequence) {
        return top(session) + kChunkBytes + static_cast<size_t>(sequence % kSlots) * kSlotBytes;
    }
};

template <class L>
struct StreamRun {
    const typename L::Arguments * layer;
    const Vector<uint8_t> * tiles;  // the chunk's activation tiles (VTCM)
    uint8_t * slots;                // the runs' slots (VTCM, StreamRegions)
    runtime::DmaRing * ring;        // the driver's
    int first_row_block;            // the chunk's
    int row_blocks;
    int first_sequence;  // the chunk's first run: its slot is that of sequence % kSlots
    bool fresh;          // the ring initialized at this pipeline run's first unit
    bool fetch_first;    // the chunk's first run fetched at its first unit (else in its slot or on the way)
    bool fetch_next;     // the next chunk's first run fetched with the chunk's last
    int first_unit;
};

template <class L>
struct StreamSums : schedule::Buffer<Vector<uint8_t>, static_cast<size_t>(L::kGroup) * kSliceVectors> {};

// A unit of a chunk (units run by run, per run row block by row block): its run, its row block (of the layer), its
// group's first column block, whether it is its run's first.
struct StreamUnit {
    int run;
    int row_block;
    int column_block;
    bool first_of_run;
};

template <class L>
inline StreamUnit stream_unit(const StreamRun<L> & r, int unit) {
    const int index = r.first_unit + unit;
    const int per_run = r.row_blocks * (L::kRunBlocks / L::kGroup);
    const int run = index / per_run;
    const int local = index - run * per_run;
    const int groups = StreamRegions<L>::run_blocks(run) / L::kGroup;
    return {run, r.first_row_block + local / groups, run * L::kRunBlocks + local % groups * L::kGroup, local == 0};
}

template <class L>
inline int stream_row_block(const StreamRun<L> & r, int unit) {
    return stream_unit(r, unit).row_block;
}
template <class L>
inline int stream_column_block(const StreamRun<L> & r, int unit) {
    return stream_unit(r, unit).column_block;
}

template <class L>
struct StreamMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const StreamRun<L> & r, schedule::Unit unit, schedule::Out<StreamSums<L>> sums) {
        using R = StreamRegions<L>;
        runtime::DmaRing & ring = *r.ring;
        if (unit.index == 0 && r.fresh) ring.initialize_with_scalar_stores(runtime::DmaBypass::kDestination);
        const StreamUnit u = stream_unit(r, unit.index);
        const int sequence = r.first_sequence + u.run;
        const auto slot = [&](int s) { return r.slots + static_cast<size_t>(s % R::kSlots) * R::kSlotBytes; };
        if (u.first_of_run) {
            if (u.run == 0 && r.fetch_first)
                push_deep<L::kK>(ring, L::stream(*r.layer), 0, R::run_blocks(0), slot(sequence));
            ring.drain();
            if (u.run + 1 < R::kRuns) {
                push_deep<L::kK>(ring, L::stream(*r.layer), (u.run + 1) * L::kRunBlocks, R::run_blocks(u.run + 1),
                                 slot(sequence + 1));
            } else if (r.fetch_next) {
                push_deep<L::kK>(ring, L::stream(*r.layer), 0, R::run_blocks(0), slot(sequence + 1));
            }
        }
        hmx::clear_integer_accumulator();
        multiply_deep<L::kK>(
            r.tiles + static_cast<size_t>(u.row_block - r.first_row_block) * (L::kK / 32) * kTileVectors,
            slot(sequence), u.column_block - u.run * L::kRunBlocks, L::kGroup, sums.data);
    }
};

template <class L>
using StreamSchedule =
    schedule::Pipeline<StreamRun<L>,
                       schedule::Chain<schedule::Stage<StreamMultiply<L>, schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<typename L::Write, schedule::OnWorkers<0>, schedule::Split<4>>>>;

// A chunk's units (r.row_blocks of every run) in pieces of at most kMaximumUnits; the ring initialized at the first
// piece when `fresh`.
template <class L>
runtime::Status run_chunk(runtime::Session & below, StreamRun<L> & r, bool fresh) {
    const int units = r.row_blocks * (StreamRegions<L>::kBlocks / L::kGroup);
    const int pieces = (units + schedule::kMaximumUnits - 1) / schedule::kMaximumUnits;
    const int per_piece = (units + pieces - 1) / pieces;
    for (int first = 0; first < units; first += per_piece) {
        r.first_unit = first;
        r.fresh = fresh && first == 0;
        if (const runtime::Status status =
                StreamSchedule<L>::run(below, r, units - first < per_piece ? units - first : per_piece);
            !status) {
            return status;
        }
        r.fetch_first = false;
    }
    return {};
}

// The layer chunk by chunk (each loaded, then every run of column blocks); with one run its blocks are placed once.
template <class L>
runtime::Status run_streamed(runtime::Session & session, runtime::DmaRing & ring, const typename L::Arguments & a) {
    using R = StreamRegions<L>;
    static_assert(R::kBlocks % L::kGroup == 0 && L::kRunBlocks % L::kGroup == 0 && L::kRunBlocks < 63);
    runtime::DmaRing * driver = fetch::driver_ring(session);
    if (driver == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (R::kTopBytes > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
    uint8_t * top = R::top(session);
    runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - R::kTopBytes));
    const int row_blocks = L::row_blocks(a);
    const int chunks = (row_blocks + L::kChunkBlocks - 1) / L::kChunkBlocks;
    StreamRun<L> r{
        &a, reinterpret_cast<const Vector<uint8_t> *>(top), top + R::kChunkBytes, driver, 0, 0, 0, false, true, false,
        0};
    for (int chunk = 0; chunk < chunks; chunk++) {
        r.first_row_block = chunk * L::kChunkBlocks;
        r.row_blocks =
            row_blocks - r.first_row_block < L::kChunkBlocks ? row_blocks - r.first_row_block : L::kChunkBlocks;
        if constexpr (L::kTilesInMemory) {
            ring.drain();
            ring.push_contiguous(top, L::tiles(a) + static_cast<size_t>(r.first_row_block) * (L::kK / 32) * kTileBytes,
                                 static_cast<uint32_t>(static_cast<size_t>(r.row_blocks) * (L::kK / 32) * kTileBytes));
            ring.drain();
        } else {
            if (const runtime::Status status = L::load(below, a, r.first_row_block, r.row_blocks, top); !status) {
                return status;
            }
        }
        r.first_sequence = R::kRuns > 1 ? chunk * R::kRuns : 0;
        r.fetch_first = chunk == 0;
        r.fetch_next = R::kRuns > 1 && chunk + 1 < chunks;
        if (const runtime::Status status = run_chunk(below, r, chunk == 0); !status) return status;
    }
    return {};
}

// One chunk in VTCM (StreamRegions): the activation tiles of row blocks [first_row_block, + row_blocks) in the chunk
// region, the first run's column blocks in slot 0 or on the way by the driver's ring (waited for at the first unit);
// then every run of column blocks.
template <class L>
runtime::Status run_resident(runtime::Session & session, const typename L::Arguments & a, int first_row_block,
                             int row_blocks) {
    using R = StreamRegions<L>;
    static_assert(R::kBlocks % L::kGroup == 0 && L::kRunBlocks % L::kGroup == 0 && L::kRunBlocks < 63);
    runtime::DmaRing * driver = fetch::driver_ring(session);
    if (driver == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (R::kTopBytes > session.vtcm_bytes() || row_blocks > L::kChunkBlocks) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - R::kTopBytes));
    uint8_t * top = R::top(session);
    StreamRun<L> r{&a,
                   reinterpret_cast<const Vector<uint8_t> *>(top),
                   top + R::kChunkBytes,
                   driver,
                   first_row_block,
                   row_blocks,
                   0,
                   false,
                   false,
                   false,
                   0};
    return run_chunk(below, r, false);
}

}  // namespace benzene::kernels::w8a8
