#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hmx/instructions.h"
#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/transpose.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"
#include "dsp/vector_math/softmax.h"

// softmax(Q K^T / sqrt(d)) V of one head and one block of 32 queries, in transposed form so that the queries are the
// columns of the HMX outputs, where an output block's per-column scale applies the per-query factors:
//   scores    S^T = K Q^T       K tiles (per key block its d tiles) as activations, Q^T tiles as weights, stored with
//                               scale log2(e) / sqrt(d)
//   softmax   P^T = 2^(S^T - I) on HVX, I an integer above each query's maximum, l = sum P (f32)
//   values    O^T = V^T P^T     V^T tiles (per d tile its key blocks) as activations, stored with scale 1 / l
// Q^T: a query block's d tiles followed by the scores' output block; P^T: the key blocks followed by the values' output
// block (each a weight stream column block).
namespace benzene::kernels::attention {

using fp16_tile::kVectors;
using hvx::Vector;
using hvx::VectorPair;
using Words = hvx::transpose_network::Words;

// An output block of 32 columns: column c scaled by fp16(scales[c]), no bias.
[[gnu::always_inline]] inline void write_output_block(Vector<_Float16> * block, Vector<float> scales) {
    block[0] = to_float16_interleaved(scales, Vector<float>::zero());
#pragma clang loop unroll(full)
    for (int v = 1; v < kVectors; v++) block[v] = Vector<_Float16>::zero();
}

// The scores' output block for heads of `dimensions` dimensions.
[[gnu::always_inline]] inline void write_score_block(Vector<_Float16> * block, int dimensions) {
    write_output_block(block,
                       Vector<float>::splat(1.4426950408889634f / __builtin_sqrtf(static_cast<float>(dimensions))));
}

// 32 rows of 64 halfwords (word k of row r: its halfwords 2k, 2k + 1) -> the tiles of their transpose: line j of
// `first` holds word j of every row, line j of `second` (if any) word 16 + j.
[[gnu::always_inline]] inline void transpose_rows(Words (&rows)[32], Vector<_Float16> * first,
                                                  Vector<_Float16> * second) {
    using namespace hvx::transpose_network;
    shuffle_stage<0>(rows, StagePairs{});
    shuffle_stage<1>(rows, StagePairs{});
    shuffle_stage<2>(rows, StagePairs{});
    shuffle_stage<3>(rows, StagePairs{});
    shuffle_stage<4>(rows, StagePairs{});
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) {
        first[line] = hvx::reinterpret<_Float16>(rows[line]);
        if (second != nullptr) second[line] = hvx::reinterpret<_Float16>(rows[16 + line]);
    }
}

// The inverse: transposed tiles (the second may be absent: zeros) -> 32 rows of 64 halfwords.
[[gnu::always_inline]] inline void untranspose_rows(const Vector<_Float16> * first, const Vector<_Float16> * second,
                                                    Words (&rows)[32]) {
    using namespace hvx::transpose_network;
#pragma clang loop unroll(full)
    for (int line = 0; line < 16; line++) {
        rows[line] = hvx::reinterpret<uint32_t>(first[line]);
        rows[16 + line] = second != nullptr ? hvx::reinterpret<uint32_t>(second[line]) : Words::zero();
    }
    deal_stage<4>(rows, StagePairs{});
    deal_stage<3>(rows, StagePairs{});
    deal_stage<2>(rows, StagePairs{});
    deal_stage<1>(rows, StagePairs{});
    deal_stage<0>(rows, StagePairs{});
}

// The same between memory: 32 rows of 64 halfwords, `stride` halfwords apart, and their transposed tiles. Out of line,
// the network has every vector register (inlined into a pipeline's worker loop, it spills).
[[gnu::noinline]] inline void transpose_row_block(const _Float16 * rows, size_t stride, Vector<_Float16> * first,
                                                  Vector<_Float16> * second) {
    Words words[32];
#pragma clang loop unroll(full)
    for (int r = 0; r < 32; r++) words[r] = hvx::reinterpret<uint32_t>(hvx::vectors(rows + r * stride)[0]);
    transpose_rows(words, first, second);
}

[[gnu::noinline]] inline void untranspose_row_block(const Vector<_Float16> * first, const Vector<_Float16> * second,
                                                    _Float16 * rows, size_t stride) {
    Words words[32];
    untranspose_rows(first, second, words);
#pragma clang loop unroll(full)
    for (int r = 0; r < 32; r++) hvx::vectors(rows + r * stride)[0] = hvx::reinterpret<_Float16>(words[r]);
}

// HMX: S^T tiles of `blocks` key blocks (keys: per block d_tiles tiles) against one query block.
[[gnu::always_inline]] inline void scores(const Vector<_Float16> * keys, const Vector<_Float16> * queries, int d_tiles,
                                          int blocks, Vector<_Float16> * out) {
    for (int block = 0; block < blocks; block++) {
        fp16_tile::multiply(keys + static_cast<size_t>(block) * d_tiles * kVectors, queries, d_tiles,
                            out + static_cast<size_t>(block) * kVectors);
    }
}

// HMX: O^T tiles; values: per d tile its key blocks, `stride` vectors from one d tile's to the next.
[[gnu::always_inline]] inline void values(const Vector<_Float16> * values, size_t stride,
                                          const Vector<_Float16> * probabilities, int d_tiles, int blocks,
                                          Vector<_Float16> * out) {
    for (int tile = 0; tile < d_tiles; tile++) {
        fp16_tile::multiply(values + tile * stride, probabilities, blocks, out + static_cast<size_t>(tile) * kVectors);
    }
}

// Line i of a score tile holds keys 2i (even lanes) and 2i + 1 (odd lanes) of the 32 queries; the keys from `valid`
// on become -65504, which the exponent turns into an exact 0.
[[gnu::always_inline]] inline Vector<_Float16> mask_line(Vector<_Float16> line, int i, int valid) {
    if (2 * i + 1 < valid) return line;
    const Vector<_Float16> masked = Vector<_Float16>::splat_bits(0xFBFF);
    if (2 * i >= valid) return masked;
    return hvx::reinterpret<_Float16>((hvx::reinterpret<uint32_t>(line) & Vector<uint32_t>::splat(0x0000FFFFu)) |
                                      (hvx::reinterpret<uint32_t>(masked) & Vector<uint32_t>::splat(0xFFFF0000u)));
}

// The causal mask of a score tile of the queries' own block (keys and queries at the same positions): line i's keys
// 2 i and 2 i + 1 (lanes 2 q, 2 q + 1) after query q become -65504.
[[gnu::always_inline]] inline Vector<_Float16> causal_line(Vector<_Float16> line, int i) {
    alignas(128) static constexpr int16_t kLast[64] = {// per lane the last line keeping it: floor((q - lane % 2) / 2)
                                                       0,  -1, 0,  0,  1,  0,  1,  1,  2,  1,  2,  2,  3,  2,  3,  3,
                                                       4,  3,  4,  4,  5,  4,  5,  5,  6,  5,  6,  6,  7,  6,  7,  7,
                                                       8,  7,  8,  8,  9,  8,  9,  9,  10, 9,  10, 10, 11, 10, 11, 11,
                                                       12, 11, 12, 12, 13, 12, 13, 13, 14, 13, 14, 14, 15, 14, 15, 15};
    const hvx::Mask masked = Vector<int16_t>::splat(static_cast<int16_t>(i)) > hvx::load(kLast);
    return select(masked, Vector<_Float16>::splat_bits(0xFBFF), line);
}

// A run of key blocks among a query block's scores: its first block, its blocks, its valid keys (the last block's
// beyond them masked); with `causal` its last block is the queries' own (causal_line).
struct ScoreRun {
    int first;
    int blocks;
    int keys;
    bool causal;
};

// HVX: P^T and the values' output block (P^T / l times `scale`) of one query block from its scores over the runs' key
// blocks (in order, `blocks` in all); a run's partial last block is masked into its place among the probabilities.
// With `statistics`, per query (lane) its offset I and its sum l, as softmax gives them.
inline void softmax_runs(const Vector<_Float16> * scores, Vector<_Float16> * probabilities, const ScoreRun * runs,
                         int count, int blocks, float scale, Vector<float> * statistics = nullptr) {
    const Vector<_Float16> lowest = Vector<_Float16>::splat_bits(0xFBFF);
    Vector<_Float16> maxima[4] = {lowest, lowest, lowest, lowest};
    for (int r = 0; r < count; r++) {
        const int full = runs[r].keys / 32 - (runs[r].causal ? 1 : 0);
        const int valid = runs[r].keys - 32 * full;
        for (int block = runs[r].first; block < runs[r].first + full; block++) {
            const Vector<_Float16> * tile = scores + static_cast<size_t>(block) * kVectors;
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) maxima[line % 4] = max(maxima[line % 4], tile[line]);
        }
        if (runs[r].causal) {
            const Vector<_Float16> * tile = scores + static_cast<size_t>(runs[r].first + full) * kVectors;
            Vector<_Float16> * last = probabilities + static_cast<size_t>(runs[r].first + full) * kVectors;
            for (int line = 0; line < 16; line++) {
                last[line] = causal_line(tile[line], line);
                maxima[line % 4] = max(maxima[line % 4], last[line]);
            }
        } else if (valid != 0) {
            const Vector<_Float16> * tile = scores + static_cast<size_t>(runs[r].first + full) * kVectors;
            Vector<_Float16> * last = probabilities + static_cast<size_t>(runs[r].first + full) * kVectors;
            for (int line = 0; line < 16; line++) {
                last[line] = mask_line(tile[line], line, valid);
                maxima[line % 4] = max(maxima[line % 4], last[line]);
            }
        }
    }

    // both lanes of a query: the larger of its two, rounded, plus one
    Vector<_Float16> maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    const Vector<uint32_t> words = hvx::reinterpret<uint32_t>(maximum);
    maximum = max(maximum, hvx::reinterpret<_Float16>((words >> 16) | (words << 16)));
    const Vector<int16_t> offset = round_to_int16(maximum) + Vector<int16_t>::splat(1);
    const Vector<_Float16> low_clamp = to_float16(offset - Vector<int16_t>::splat(26));
    const Vector<int16_t> exponent_bias = offset - Vector<int16_t>::splat(12);

    Vector<float> sums[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                             Vector<float>::zero()};
    for (int r = 0; r < count; r++) {
        const int full = runs[r].keys / 32 - (runs[r].causal ? 1 : 0);
        const size_t first = static_cast<size_t>(runs[r].first) * kVectors;
        vector_math::softmax_exp2(scores + first, probabilities + first, full, low_clamp, exponent_bias, sums);
        if (runs[r].causal || runs[r].keys - 32 * full != 0) {
            Vector<_Float16> * last = probabilities + first + static_cast<size_t>(full) * kVectors;
            vector_math::softmax_exp2(last, last, 1, low_clamp, exponent_bias, sums);
        }
    }
    const Vector<float> sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    write_output_block(probabilities + static_cast<size_t>(blocks) * kVectors,
                       vector_math::reciprocal(sum) * Vector<float>::splat(scale));
    if (statistics != nullptr) {
        statistics[0] = to_float((hvx::reinterpret<int32_t>(offset) << 16) >> 16);
        statistics[1] = sum;
    }
}

// HVX: P^T and the values' output block of one query block from its scores over `keys` keys (blocks of 32); with
// `statistics`, per query (lane) its offset I and its sum l (P = 2^(S - I) / l).
inline void softmax(const Vector<_Float16> * scores, Vector<_Float16> * probabilities, int keys,
                    Vector<float> * statistics = nullptr) {
    const int full = keys / 32;
    const int valid = keys - 32 * full;
    const int blocks = full + (valid != 0 ? 1 : 0);
    Vector<_Float16> * last = probabilities + static_cast<size_t>(full) * kVectors;

    const Vector<_Float16> lowest = Vector<_Float16>::splat_bits(0xFBFF);
    Vector<_Float16> maxima[4] = {lowest, lowest, lowest, lowest};
    for (int block = 0; block < full; block++) {
        const Vector<_Float16> * tile = scores + static_cast<size_t>(block) * kVectors;
#pragma clang loop unroll(full)
        for (int line = 0; line < 16; line++) maxima[line % 4] = max(maxima[line % 4], tile[line]);
    }
    if (valid != 0) {  // the partial block, masked, in its place among the probabilities
        const Vector<_Float16> * tile = scores + static_cast<size_t>(full) * kVectors;
        for (int line = 0; line < 16; line++) {
            last[line] = mask_line(tile[line], line, valid);
            maxima[line % 4] = max(maxima[line % 4], last[line]);
        }
    }

    // both lanes of a query: the larger of its two, rounded, plus one
    Vector<_Float16> maximum = max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3]));
    const Vector<uint32_t> words = hvx::reinterpret<uint32_t>(maximum);
    maximum = max(maximum, hvx::reinterpret<_Float16>((words >> 16) | (words << 16)));
    const Vector<int16_t> offset = round_to_int16(maximum) + Vector<int16_t>::splat(1);
    const Vector<_Float16> low_clamp = to_float16(offset - Vector<int16_t>::splat(26));
    const Vector<int16_t> exponent_bias = offset - Vector<int16_t>::splat(12);

    Vector<float> sums[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                             Vector<float>::zero()};
    vector_math::softmax_exp2(scores, probabilities, full, low_clamp, exponent_bias, sums);
    if (valid != 0) vector_math::softmax_exp2(last, last, 1, low_clamp, exponent_bias, sums);
    const Vector<float> sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    write_output_block(probabilities + static_cast<size_t>(blocks) * kVectors, vector_math::reciprocal(sum));
    if (statistics != nullptr) {
        statistics[0] = to_float((hvx::reinterpret<int32_t>(offset) << 16) >> 16);
        statistics[1] = sum;
    }
}

// ---- key passes of one query block: each pass's output O_p = P_p V / l_p from its own softmax (offset I_p, sum l_p),
// merged in f32 into a running output and running statistics (offset I, sum l): with M = max(I, I_p), the weights
// l 2^(I - M) and l_p 2^(I_p - M), each over their total (which becomes l, M becomes I).

// ldexpf(1, e) without its library call: infinity above the normal range, subnormals, then zero below it.
[[gnu::always_inline]] inline float power_of_two(int e) {
    if (e > 127) return __builtin_inff();
    if (e >= -126) return __builtin_bit_cast(float, static_cast<uint32_t>(e + 127) << 23);
    if (e >= -149) return __builtin_bit_cast(float, uint32_t{1} << (e + 149));
    return 0.0f;
}

// One query's merge: the running offset and sum (I, l) and a part's (I_p, l_p) into the weights of each, the running
// ones taking the merged.
[[gnu::always_inline]] inline void merge_part(float & running, float & total, float offset, float sum,
                                              float & kept_weight, float & added_weight) {
    const float maximum = offset > running ? offset : running;
    const float kept = total * power_of_two(static_cast<int>(running - maximum));
    const float added = sum * power_of_two(static_cast<int>(offset - maximum));
    total = kept + added;
    kept_weight = kept / total;
    added_weight = added / total;
    running = maximum;
}

// The weights of the running output (weights[0]) and of the pass's (weights[1]) per query from statistics s: the pass's
// offsets [32] and sums [32], then the running offsets [32] and sums [32], which take the merged ones (the first pass's
// own).
inline void merge_weights(float * s, bool first_pass, float (&weights)[2][32]) {
    for (int q = 0; q < 32; q++) {
        if (first_pass) {
            weights[0][q] = 0.0f;
            weights[1][q] = 1.0f;
            s[64 + q] = s[q];
            s[96 + q] = s[32 + q];
            continue;
        }
        merge_part(s[64 + q], s[96 + q], s[q], s[32 + q], weights[0][q], weights[1][q]);
    }
}

// Query row q's merged output (64 values) from its running output `state` (f32) and the pass's row: into `state`, and
// returned.
[[gnu::always_inline]] inline VectorPair<float> merge_row(Vector<float> * state, Vector<_Float16> row,
                                                          const float (&weights)[2][32], int q, bool first_pass) {
    const VectorPair<float> values = to_float32(row);
    Vector<float> merged[2] = {values.low(), values.high()};
    if (!first_pass) {
        const Vector<float> keep = Vector<float>::splat(weights[0][q]);
        const Vector<float> add = Vector<float>::splat(weights[1][q]);
        merged[0] = state[0] * keep + merged[0] * add;
        merged[1] = state[1] * keep + merged[1] * add;
    }
    state[0] = merged[0];
    state[1] = merged[1];
    return hvx::make_pair(merged[1], merged[0]);
}

// The unit's keys within the run's resident K and V^T streams: `blocks` key blocks, the first `keys` keys valid, from
// tile key_tile of the K stream and tile value_tile (d tile 0) of the V^T stream.
struct KeyRange {
    int blocks;
    int keys;
    size_t key_tile;
    size_t value_tile;
};

// One head and query block per unit against the run's resident K and V^T streams. The layout L of a call gives:
//   Arguments; kDTiles; Queries (kDTiles + 1 tiles), Scores (the most key blocks), Probabilities (one more), Outputs
//   (kDTiles tiles); KeyTiles, ValueTiles (Weights of the streams); keys(arguments, unit) -> KeyRange;
//   value_stride(arguments): tiles from one d tile's V^T tiles to the next.
template <class L>
struct ResidentScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Resident<typename L::KeyTiles> keys, schedule::Out<typename L::Scores> out) {
        const KeyRange range = L::keys(a, unit.index);
        hmx::clear_fp16_accumulator();
        scores(reinterpret_cast<const Vector<_Float16> *>(keys.data) + range.key_tile * kVectors, queries.data,
               L::kDTiles, range.blocks, out.data);
    }
};

// The same with the K and V^T tiles in regions of the frame the run is in (L::KeyTiles, L::ValueTiles: regions of
// Vector<_Float16>), which an earlier run in it wrote.
template <class L>
struct HeldScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Held<typename L::KeyTiles> keys, schedule::Out<typename L::Scores> out) {
        const KeyRange range = L::keys(a, unit.index);
        hmx::clear_fp16_accumulator();
        scores(keys.data + range.key_tile * kVectors, queries.data, L::kDTiles, range.blocks, out.data);
    }
};

template <class L>
struct HeldValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Held<typename L::ValueTiles> value_tiles, schedule::Out<typename L::Outputs> out) {
        const KeyRange range = L::keys(a, unit.index);
        hmx::clear_fp16_accumulator();
        values(value_tiles.data + range.value_tile * kVectors, static_cast<size_t>(L::value_stride(a)) * kVectors,
               probabilities.data, L::kDTiles, range.blocks, out.data);
    }
};

// The same with the unit's K and V^T tiles in its segment of a frame's stream (L::KeyValues): the K tiles from the
// slot's start, the V^T tiles L::value_offset(arguments) vectors on.
template <class L>
struct StreamedScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Streamed<typename L::KeyValues> tiles, schedule::Out<typename L::Scores> out) {
        const KeyRange range = L::keys(a, unit.index);
        hmx::clear_fp16_accumulator();
        scores(reinterpret_cast<const Vector<_Float16> *>(tiles.data) + range.key_tile * kVectors, queries.data,
               L::kDTiles, range.blocks, out.data);
    }
};

template <class L>
struct StreamedValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Streamed<typename L::KeyValues> tiles, schedule::Out<typename L::Outputs> out) {
        const KeyRange range = L::keys(a, unit.index);
        hmx::clear_fp16_accumulator();
        values(
            reinterpret_cast<const Vector<_Float16> *>(tiles.data) + L::value_offset(a) + range.value_tile * kVectors,
            static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles, range.blocks, out.data);
    }
};

template <class L>
struct Softmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Scores> in,
                    schedule::Out<typename L::Probabilities> out) {
        softmax(in.data, out.data, L::keys(a, unit.index).keys);
    }
};

// ---- units whose keys come in runs within the unit's segment of a frame's stream (L::KeyValues): per run its K tiles
// (per key block kDTiles tiles), its V^T tiles (per d tile its key blocks, `stride` tiles from one d tile's to the
// next) and its valid keys. The layout L gives, besides the Queries / Scores / Probabilities / Outputs buffers and
// kDTiles: runs(arguments, unit, slot) -> KeyRuns within the segment's slot (nullptr: the runs' lengths only), which
// the driver calls (scalar code only); statistics(arguments, unit): where the softmax puts the unit's offsets and sums
// (2 vectors), or nullptr.

struct KeyRun {
    const Vector<_Float16> * keys;    // the run's first key block
    const Vector<_Float16> * values;  // d tile 0 of the run's first key block
    int stride;
    int blocks;
    int keys_valid;
    bool causal;  // its last block the queries' own (ScoreRun)
};

constexpr int kMaximumRuns = 16;

struct KeyRuns {
    int count;
    float scale;  // the output's factor
    KeyRun runs[kMaximumRuns];
};

// HMX: the S^T tiles of every run's key blocks, in order.
template <class L>
struct RunScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Queries> queries,
                    schedule::Streamed<typename L::KeyValues> slot, schedule::Out<typename L::Scores> out) {
        const KeyRuns runs = L::runs(a, unit.index, slot.data);
        hmx::clear_fp16_accumulator();
        int first = 0;
        for (int r = 0; r < runs.count; r++) {
            scores(runs.runs[r].keys, queries.data, L::kDTiles, runs.runs[r].blocks,
                   out.data + static_cast<size_t>(first) * kVectors);
            first += runs.runs[r].blocks;
        }
    }
};

template <class L>
struct RunSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::In<typename L::Scores> in,
                    schedule::Out<typename L::Probabilities> out) {
        const KeyRuns runs = L::runs(a, unit.index, nullptr);
        ScoreRun scored[kMaximumRuns];
        int blocks = 0;
        for (int r = 0; r < runs.count; r++) {
            scored[r] = {blocks, runs.runs[r].blocks, runs.runs[r].keys_valid, runs.runs[r].causal};
            blocks += runs.runs[r].blocks;
        }
        Vector<float> statistics[2];
        float * kept = L::statistics(a, unit.index);
        softmax_runs(in.data, out.data, scored, runs.count, blocks, runs.scale, kept != nullptr ? statistics : nullptr);
        if (kept != nullptr) {
            hvx::store(kept, statistics[0]);
            hvx::store(kept + 32, statistics[1]);
        }
    }
};

// HMX: per d tile every run's V^T tiles times its probabilities, accumulated, then stored with the output block.
template <class L>
struct RunValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Streamed<typename L::KeyValues> slot, schedule::Out<typename L::Outputs> out) {
        const KeyRuns runs = L::runs(a, unit.index, slot.data);
        hmx::clear_fp16_accumulator();
        int blocks = 0;
#pragma clang loop vectorize(disable)  // the driver executes no HVX
        for (int r = 0; r < runs.count; r++) blocks += runs.runs[r].blocks;
        for (int tile = 0; tile < L::kDTiles; tile++) {
            int first = 0;
            for (int r = 0; r < runs.count; r++) {
                const KeyRun & run = runs.runs[r];
                const Vector<_Float16> * values = run.values + static_cast<size_t>(tile) * run.stride * kVectors;
                const int per_load = hmx::tiles_per_load(run.blocks);
                for (int done = 0; done < run.blocks; done += per_load) {
                    const int count = run.blocks - done < per_load ? run.blocks - done : per_load;
                    hmx::multiply_fp16(values + static_cast<size_t>(done) * kVectors,
                                       probabilities.data + static_cast<size_t>(first + done) * kVectors,
                                       static_cast<uint32_t>(count) * fp16_tile::kBytes - 1);
                }
                first += run.blocks;
            }
            hmx::load_output_block(probabilities.data + static_cast<size_t>(blocks) * kVectors);
            hmx::store_fp16(out.data + static_cast<size_t>(tile) * kVectors);
        }
    }
};

template <class L>
struct ResidentValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const typename L::Arguments & a, schedule::Unit unit,
                    schedule::In<typename L::Probabilities> probabilities,
                    schedule::Resident<typename L::ValueTiles> value_tiles, schedule::Out<typename L::Outputs> out) {
        const KeyRange range = L::keys(a, unit.index);
        hmx::clear_fp16_accumulator();
        values(reinterpret_cast<const Vector<_Float16> *>(value_tiles.data) + range.value_tile * kVectors,
               static_cast<size_t>(L::value_stride(a)) * kVectors, probabilities.data, L::kDTiles, range.blocks,
               out.data);
    }
};

}  // namespace benzene::kernels::attention
