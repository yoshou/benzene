#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

// W8A8 GEMMs on HMX: uint8 activation tiles times the W8A8 weight stream (tile/int8.h), the int32 sums as slices,
// their values written on HVX.
namespace benzene::primitives::gemm_w8a8 {

using tile::int8::column_block_bytes;
using tile::int8::deep_transfer;
using tile::int8::kBytes;
using tile::int8::kSumVectors;
using tile::int8::kVectors;
using tile::int8::multiply;
using tile::int8::multiply_deep;
using tile::int8::quad_values;
using vector::Vector;

// ---- few rows (at most 64 kRowBlocks) against a large weight stream: the arguments' column blocks of the stream and
// the rows' activation tiles resident (DMA); per unit a group of kGroup column blocks times the rows on HMX, then the
// f32 values of its columns. The layout L gives: Arguments; kK, kN, kGroup, kRowBlocks, kRunBlocks (the most column
// blocks of one GroupArguments, a multiple of kGroup; kernels/gemm_w8a8.h adds it);
// stream(a), tiles(a) (per row block its kK / 32 activation tiles, tile::int8::quantize_rows), row_scales(a), rows(a),
// column_scales(a), bias(a) (nullptr: none); write(a, row, column, values) of 32 columns' values
// sum * row scale * column scale + bias.

// The column blocks [first_block, first_block + blocks) of the layout's arguments.
template <class L>
struct GroupArguments {
    const typename L::Arguments * arguments;
    int first_block;
    int blocks;
};

template <class L>
struct RowTiles : schedule::Weights<static_cast<size_t>(L::kRowBlocks) * (L::kK / 32) * kBytes> {
    static const uint8_t * source(const GroupArguments<L> & args) { return L::tiles(*args.arguments); }
    static uint32_t bytes(const GroupArguments<L> & args) {
        return static_cast<uint32_t>((L::rows(*args.arguments) + 63) / 64 * (L::kK / 32) * kBytes);
    }
};

// The arguments' column blocks of the weight stream.
template <class L>
struct ColumnWeights : schedule::Weights<static_cast<size_t>(L::kRunBlocks) * column_block_bytes<L::kK>()> {
    static const uint8_t * source(const GroupArguments<L> & args) {
        return L::stream(*args.arguments) + static_cast<size_t>(args.first_block) * column_block_bytes<L::kK>();
    }
    static uint32_t bytes(const GroupArguments<L> & args) {
        return static_cast<uint32_t>(static_cast<size_t>(args.blocks) * column_block_bytes<L::kK>());
    }
};

template <class L>
struct GroupSums : tile::int8::SumBuffer<L::kRowBlocks * L::kGroup> {};

template <class L>
struct GroupMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const GroupArguments<L> & args, schedule::Unit unit, schedule::Resident<RowTiles<L>> tiles,
                    schedule::Resident<ColumnWeights<L>> weights, schedule::Out<GroupSums<L>> sums) {
        tile::clear_integer_accumulator();
        const int row_blocks = (L::rows(*args.arguments) + 63) / 64;
        const uint8_t * group =
            weights.data + static_cast<size_t>(unit.index) * L::kGroup * column_block_bytes<L::kK>();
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

    static void run(const GroupArguments<L> & args, schedule::Unit unit, schedule::In<GroupSums<L>> sums) {
        const typename L::Arguments & a = *args.arguments;
        const int rows = L::rows(a);
        for (int block = 0; block < L::kGroup; block++) {
            const int column = 32 * (args.first_block + unit.index * L::kGroup + block);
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

// ---- streamed GEMMs: per chunk of row blocks its activation tiles in a frame's region (ChunkTiles), the weights (deep
// layout) through the frame's stream of runs of column blocks (RunStream: two slots, the next run's blocks arriving
// while one multiplies; a run's segment per chunk and run, or one segment, placed once, when a run covers the
// columns). A chunk's units, run by run, go in one pipeline run; a run's units: per row block of the chunk its groups
// of kGroup column blocks, multiplied on HMX, then written by the layout's writer. The layout L gives:
//   Arguments; kK; kN (a multiple of 32 kGroup); kGroup; kRunBlocks (column blocks per run, a multiple of kGroup);
//   kChunkBlocks (the most row blocks per chunk); stream(a); Write: the writer, a split HVX primitive of
//   (const StreamArguments<L> &, Unit, Part, In<StreamSums<L>>, ...).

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

// A chunk of a streamed GEMM: row blocks [first_row_block, + row_blocks) of the layout's arguments, its runs'
// segments from first_segment.
template <class L>
struct StreamArguments {
    const typename L::Arguments * arguments;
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
    static int segment(const StreamArguments<L> & args, int unit);
};

template <class L>
struct StreamSums : tile::int8::SumBuffer<L::kGroup> {};

// A unit of a chunk (units run by run, per run row block by row block): its run, its row block (of the layer), its
// group's first column block.
struct StreamUnit {
    int run;
    int row_block;
    int column_block;
};

template <class L>
inline StreamUnit stream_unit(const StreamArguments<L> & args, int unit) {
    const int per_run = args.row_blocks * (L::kRunBlocks / L::kGroup);
    const int run = unit / per_run;
    const int local = unit - run * per_run;
    const int groups = run_blocks<L>(run) / L::kGroup;
    return {run, args.first_row_block + local / groups, run * L::kRunBlocks + local % groups * L::kGroup};
}

template <class L>
int RunStream<L>::segment(const StreamArguments<L> & args, int unit) {
    return kStreamRuns<L> > 1 ? args.first_segment + stream_unit(args, unit).run : 0;
}

template <class L>
inline int stream_row_block(const StreamArguments<L> & args, int unit) {
    return stream_unit(args, unit).row_block;
}
template <class L>
inline int stream_column_block(const StreamArguments<L> & args, int unit) {
    return stream_unit(args, unit).column_block;
}

template <class L>
struct StreamMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const StreamArguments<L> & args, schedule::Unit unit, schedule::Held<ChunkTiles<L>> tiles,
                    schedule::Streamed<RunStream<L>> weights, schedule::Out<StreamSums<L>> sums) {
        const StreamUnit u = stream_unit(args, unit.index);
        tile::clear_integer_accumulator();
        multiply_deep<L::kK>(
            tiles.data + static_cast<size_t>(u.row_block - args.first_row_block) * (L::kK / 32) * kVectors,
            weights.data, u.column_block - u.run * L::kRunBlocks, L::kGroup, sums.data);
    }
};

// A writer into f32 rows, the layout giving out(a), out_stride(a) (floats from one row to the next), rows(a),
// row_scales(a), column_scales(a), bias(a) (nullptr: none): out[row] += v (+ bias) for the rows below rows(a), or
// out[row] = v (+ bias) without kAccumulate.
template <class L, bool kAccumulate>
struct StreamWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const StreamArguments<L> & args, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<StreamSums<L>> sums) {
        const typename L::Arguments & a = *args.arguments;
        const int block = stream_row_block(args, unit.index);
        const int column = 32 * stream_column_block(args, unit.index);
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        if (kAccumulate) {  // the part's rows of the group's columns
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

// ---- resident GEMMs: per unit 64 rows (L::Tiles, their kK / 32 activation tiles) times every column block of the
// stream, resident in VTCM in the deep layout (DeepWeights), the sums (L::Sums, kSumVectors per column block) written
// into f32 rows (DeepWriteRows). The layout L gives: Arguments; kK; kN; Tiles; Sums; stream(a); for DeepWriteRows
// token(a, row) (-1: none), out(a), out_stride(a), row_scales(a), column_scales(a), bias(a) (nullptr: none).

// The row of quad `quad` + 1 of the part's quads [first_quad, end_quad) of the unit: past the part's last quad, the
// part's first quad of the next unit (rows prefetched a quad ahead: a thread's next prefetch cancels a running one).
inline int next_quad_row(int unit, int quad, int first_quad, int end_quad) {
    return quad + 1 < end_quad ? 64 * unit + 4 * (quad + 1) : 64 * (unit + 1) + 4 * first_quad;
}

// A GEMM's weight stream (L::stream(a)) in the deep layout (multiply_deep): resident, a transfer per column
// block, progressive.
template <class L>
struct DeepWeights : schedule::Weights<static_cast<size_t>(L::kN / 32 + 1) / 2 * 2 * column_block_bytes<L::kK>()> {
    static constexpr bool kProgressive = true;
    static int transfers(const typename L::Arguments &) { return L::kN / 32; }
    static schedule::Transfer transfer(const typename L::Arguments & a, int block) {
        return deep_transfer<L::kK>(L::stream(a), block);
    }
};

// HMX: the unit's 64 rows times every column block of the weights in the deep layout. The call's first unit
// multiplies each pair of column blocks as it arrives (the workers' first stage runs meanwhile).
template <class L>
struct DeepMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = L::kN / 32;

    static void run(const typename L::Arguments &, schedule::Unit unit, schedule::In<typename L::Tiles> tiles,
                    schedule::Resident<DeepWeights<L>> weights, schedule::Out<typename L::Sums> sums) {
        tile::clear_integer_accumulator();
        if (unit.index != 0) {
            multiply_deep<L::kK>(tiles.data, weights.data, 0, kBlocks, sums.data);
            return;
        }
        for (int block = 0; block < kBlocks; block += 2) {
            const int count = kBlocks - block < 2 ? kBlocks - block : 2;
            weights.wait(block + count - 1);
            multiply_deep<L::kK>(tiles.data, weights.data, block, count,
                                 sums.data + static_cast<size_t>(block) * kSumVectors);
        }
    }
};

// A writer into f32 rows, split by quads: out(a)[token] += v + bias for the GEMM rows' tokens (L::token(a, row), -1:
// none), out_stride(a) floats apart, or out(a)[token] = v + bias without kAccumulate.
template <class L, bool kAccumulate>
struct DeepWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> sums) {
        write_quads(a, unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts, sums.data);
    }

    // Quads [first_quad, end_quad) of the unit (inline specified: the inliner's hint, which a function defined in its
    // class does not get).
    static inline void write_quads(const typename L::Arguments & a, int unit, int first_quad, int end_quad,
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

}  // namespace benzene::primitives::gemm_w8a8
