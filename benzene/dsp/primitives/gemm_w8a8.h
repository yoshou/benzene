#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hmx/instructions.h"
#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tiles/int8.h"

// W8A8 GEMMs on HMX: uint8 activation tiles times the W8A8 weight stream (tiles/int8.h), the int32 sums as slices,
// their values written on HVX.
namespace benzene::primitives::gemm_w8a8 {

using hvx::Vector;
using tiles::int8::column_block_bytes;
using tiles::int8::deep_transfer;
using tiles::int8::kBytes;
using tiles::int8::kSumVectors;
using tiles::int8::kVectors;
using tiles::int8::multiply;
using tiles::int8::multiply_deep;
using tiles::int8::quad_values;

// ---- few rows (at most 64 kRowBlocks) against a large weight stream: the stream in runs of the column blocks that fit
// VTCM, each run's blocks and the rows' activation tiles resident (DMA); per unit a group of kGroup column blocks times
// the rows on HMX, then the f32 values of its columns. The layer L gives: Arguments; kK, kN, kGroup, kRowBlocks;
// stream(a), tiles(a) (per row block its kK / 32 activation tiles, tiles::int8::quantize_rows), row_scales(a), rows(a),
// column_scales(a), bias(a) (nullptr: none); write(a, row, column, values) of 32 columns' values
// sum * row scale * column scale + bias.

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
struct RowTiles : schedule::Weights<static_cast<size_t>(L::kRowBlocks) * (L::kK / 32) * kBytes> {
    static const uint8_t * source(const GroupRun<L> & r) { return L::tiles(*r.layer); }
    static uint32_t bytes(const GroupRun<L> & r) {
        return static_cast<uint32_t>((L::rows(*r.layer) + 63) / 64 * (L::kK / 32) * kBytes);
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
struct GroupSums : tiles::int8::SumBuffer<L::kRowBlocks * L::kGroup> {};

template <class L>
struct GroupMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const GroupRun<L> & r, schedule::Unit unit, schedule::Resident<RowTiles<L>> tiles,
                    schedule::Resident<RunBlocks<L>> blocks, schedule::Out<GroupSums<L>> sums) {
        hmx::clear_integer_accumulator();
        const int row_blocks = (L::rows(*r.layer) + 63) / 64;
        const uint8_t * group = blocks.data + static_cast<size_t>(unit.index) * L::kGroup * column_block_bytes<L::kK>();
        for (int rb = 0; rb < row_blocks; rb++) {
            multiply<L::kK>(reinterpret_cast<const Vector<uint8_t> *>(tiles.data) +
                                static_cast<size_t>(rb) * (L::kK / 32) * kVectors,
                            group, L::kGroup, sums.data + static_cast<size_t>(rb) * L::kGroup * kSumVectors);
        }
    }
};

template <class L>
struct GroupWrite {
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
                quad_values(sums.data + (static_cast<size_t>(quad / 16) * L::kGroup + block) * kSumVectors, quad % 16,
                            L::row_scales(a) + 4 * quad, scale, bias, values);
                for (int r = 0; r < 4 && 4 * quad + r < rows; r++) L::write(a, 4 * quad + r, column, values[r]);
            }
        }
    }
};

// ---- streamed GEMMs: per chunk of row blocks its activation tiles in a frame's region (ChunkTiles), the weights (deep
// layout) through the frame's stream of runs of column blocks (RunStream: two slots, the next run's blocks arriving
// while one multiplies; a run's segment per chunk and run, or one segment, placed once, when a run covers the
// columns). A chunk's units, run by run, go in one pipeline run; a run's units: per row block of the chunk its groups
// of kGroup column blocks, multiplied on HMX, then written by the layout's writer. The layout L gives:
//   Arguments; kK; kN (a multiple of 32 kGroup); kGroup; kRunBlocks (column blocks per run, a multiple of kGroup);
//   kChunkBlocks (the most row blocks per chunk); stream(a); Write: the writer, a split HVX primitive of
//   (const StreamRun<L> &, Unit, Part, In<StreamSums<L>>, ...).

template <class L>
constexpr int kStreamBlocks = L::kN / 32;
template <class L>
constexpr int kStreamRuns = (kStreamBlocks<L> + L::kRunBlocks - 1) / L::kRunBlocks;

template <class L>
inline int run_blocks(int run) {
    return kStreamBlocks<L> - run * L::kRunBlocks < L::kRunBlocks ? kStreamBlocks<L> - run * L::kRunBlocks
                                                                  : L::kRunBlocks;
}

template <class L>
struct ChunkTiles : schedule::Region<Vector<uint8_t>, static_cast<size_t>(L::kChunkBlocks) * (L::kK / 32) * kVectors> {
};

// A chunk of a streamed GEMM: row blocks [first_row_block, + row_blocks), its runs' segments from first_segment.
template <class L>
struct StreamRun {
    const typename L::Arguments * layer;
    int first_row_block;
    int row_blocks;
    int first_segment;
};

template <class L>
struct RunStream : schedule::Stream {
    using Source = typename L::Arguments;
    static constexpr int kSlots = kStreamRuns<L> > 1 ? 2 : 1;
    static constexpr size_t kSlotBytes = static_cast<size_t>(L::kRunBlocks + 1) / 2 * 2 * column_block_bytes<L::kK>();
    static int transfers(const Source &, int segment) { return run_blocks<L>(segment % kStreamRuns<L>); }
    static schedule::Transfer transfer(const Source & a, int segment, int block) {
        const int run = segment % kStreamRuns<L>;
        return deep_transfer<L::kK>(
            L::stream(a) + static_cast<size_t>(run) * L::kRunBlocks * column_block_bytes<L::kK>(), block);
    }
    static int segment(const StreamRun<L> & r, int unit);
};

template <class L>
struct StreamSums : tiles::int8::SumBuffer<L::kGroup> {};

// A unit of a chunk (units run by run, per run row block by row block): its run, its row block (of the layer), its
// group's first column block.
struct StreamUnit {
    int run;
    int row_block;
    int column_block;
};

template <class L>
inline StreamUnit stream_unit(const StreamRun<L> & r, int unit) {
    const int per_run = r.row_blocks * (L::kRunBlocks / L::kGroup);
    const int run = unit / per_run;
    const int local = unit - run * per_run;
    const int groups = run_blocks<L>(run) / L::kGroup;
    return {run, r.first_row_block + local / groups, run * L::kRunBlocks + local % groups * L::kGroup};
}

template <class L>
int RunStream<L>::segment(const StreamRun<L> & r, int unit) {
    return kStreamRuns<L> > 1 ? r.first_segment + stream_unit(r, unit).run : 0;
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

    static void run(const StreamRun<L> & r, schedule::Unit unit, schedule::Held<ChunkTiles<L>> tiles,
                    schedule::Streamed<RunStream<L>> blocks, schedule::Out<StreamSums<L>> sums) {
        const StreamUnit u = stream_unit(r, unit.index);
        hmx::clear_integer_accumulator();
        multiply_deep<L::kK>(
            tiles.data + static_cast<size_t>(u.row_block - r.first_row_block) * (L::kK / 32) * kVectors, blocks.data,
            u.column_block - u.run * L::kRunBlocks, L::kGroup, sums.data);
    }
};

// A writer into f32 rows (L::Arguments: out, rows, stride, row_scales, column_scales, bias, nullptr: none): x[row] += v
// (+ bias) for the rows below `rows` (`stride` apart), or y[row] = v (+ bias) without kAccumulate.
template <class L, bool kAccumulate>
struct StreamWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const StreamRun<L> & r, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<StreamSums<L>> sums) {
        const typename L::Arguments & a = *r.layer;
        const int block = stream_row_block(r, unit.index);
        const int column = 32 * stream_column_block(r, unit.index);
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        if (kAccumulate) {  // the part's rows of the group's columns
            const int first = 64 * block + 4 * first_quad;
            const int end = 64 * block + 4 * end_quad < a.rows ? 64 * block + 4 * end_quad : a.rows;
            if (first < end) {
                hvx::prefetch_to_l2(a.out + static_cast<size_t>(first) * a.stride + column, 128 * L::kGroup,
                                    4 * a.stride, static_cast<uint32_t>(end - first));
            }
        }
        for (int quad = first_quad; quad < end_quad; quad++) {
            const int first = 64 * block + 4 * quad;
            if (first >= a.rows) break;
            const int rows = a.rows - first < 4 ? a.rows - first : 4;
            for (int b = 0; b < L::kGroup; b++) {
                Vector<float> v[4];
                quad_values(sums.data + static_cast<size_t>(b) * kSumVectors, quad, a.row_scales + first,
                            hvx::load(a.column_scales + column + 32 * b),
                            a.bias != nullptr ? hvx::load(a.bias + column + 32 * b) : Vector<float>::zero(), v);
                for (int row = 0; row < rows; row++) {
                    Vector<float> * out =
                        hvx::vectors(a.out + static_cast<size_t>(first + row) * a.stride + column) + b;
                    *out = kAccumulate ? *out + v[row] : v[row];
                }
            }
        }
    }
};

// ---- resident GEMMs: per unit 64 rows (L::Tiles, their kK / 32 activation tiles) times every column block of the
// stream, resident in VTCM in the deep layout (DeepWeights), the sums (L::Sums, kSumVectors per column block) written
// into f32 rows (DeepWriteRows). The layer L gives: Arguments; Tiles; Sums; stream(a); for DeepWriteRows token(a, row)
// (-1: none), x(a), kStride, kAccumulate, row_scales(a), column_scales(a), bias(a) (nullptr: none).

// The row of quad `quad` + 1 of the part's quads [first_quad, end_quad) of the unit: past the part's last quad, the
// part's first quad of the next unit (rows prefetched a quad ahead: a thread's next prefetch cancels a running one).
inline int next_quad_row(int unit, int quad, int first_quad, int end_quad) {
    return quad + 1 < end_quad ? 64 * unit + 4 * (quad + 1) : 64 * (unit + 1) + 4 * first_quad;
}

// A GEMM's weight stream (L::stream(a)) in the deep layout (multiply_deep): resident, a transfer per column
// block, progressive.
template <class L, int kK, int kColumns>
struct DeepWeights : schedule::Weights<static_cast<size_t>(kColumns / 32 + 1) / 2 * 2 * column_block_bytes<kK>()> {
    static constexpr bool kProgressive = true;
    static int transfers(const typename L::Arguments &) { return kColumns / 32; }
    static schedule::Transfer transfer(const typename L::Arguments & a, int block) {
        return deep_transfer<kK>(L::stream(a), block);
    }
};

// HMX: the unit's 64 rows times every column block of the weights in the deep layout. The layer's first unit
// multiplies each pair of column blocks as it arrives (the workers' first stage runs meanwhile).
template <class L, int kK, int kColumns>
struct DeepMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = kColumns / 32;

    static void run(const typename L::Arguments &, schedule::Unit unit, schedule::In<typename L::Tiles> tiles,
                    schedule::Resident<DeepWeights<L, kK, kColumns>> weights, schedule::Out<typename L::Sums> sums) {
        hmx::clear_integer_accumulator();
        if (unit.index != 0) {
            multiply_deep<kK>(tiles.data, weights.data, 0, kBlocks, sums.data);
            return;
        }
        for (int block = 0; block < kBlocks; block += 2) {
            const int count = kBlocks - block < 2 ? kBlocks - block : 2;
            weights.wait(block + count - 1);
            multiply_deep<kK>(tiles.data, weights.data, block, count,
                              sums.data + static_cast<size_t>(block) * kSumVectors);
        }
    }
};

// The values of quads [first_quad, end_quad) of the unit into f32 rows: x[token] (+)= v + bias for its GEMM rows
// (L::token(a, row), -1: none), L::kStride apart (L::kAccumulate: added).
template <class L, int kColumns>
inline void write_deep_rows(const typename L::Arguments & a, int unit, int first_quad, int end_quad,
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
            quad_values(sums + static_cast<size_t>(cb) * kSumVectors, quad, row_scales,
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

// Split by quads.
template <class L, int kColumns>
struct DeepWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> sums) {
        write_deep_rows<L, kColumns>(a, unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts,
                                     sums.data);
    }
};

}  // namespace benzene::primitives::gemm_w8a8
