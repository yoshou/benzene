#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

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

template <class L>
concept Layout = requires(const typename L::Arguments & a) {
    { L::kK } -> std::convertible_to<int>;
    { L::kN } -> std::convertible_to<int>;
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
};

template <class L>
concept GroupLayout = Layout<L> && requires(const typename L::Arguments & a, int row, int column, Vector<float> v) {
    { L::kGroup } -> std::convertible_to<int>;
    { L::kRowBlocks } -> std::convertible_to<int>;
    { L::tiles(a) } -> std::convertible_to<const uint8_t *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    L::write(a, row, column, v);
};

template <class L>
concept StreamLayout = Layout<L> && requires {
    { L::kGroup } -> std::convertible_to<int>;
    { L::kSliceBlocks } -> std::convertible_to<int>;
    { L::kChunkBlocks } -> std::convertible_to<int>;
};

template <class L>
concept DeepLayout = Layout<L> && requires {
    typename L::Tiles;
    typename L::Sums;
};

template <class L>
concept OutputLayout = Layout<L> && requires(const typename L::Arguments & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<float *>;
    { L::out_stride(a) } -> std::convertible_to<int>;
};

template <class L>
concept RowsLayout = OutputLayout<L> && requires(const typename L::Arguments & a) {
    { L::rows(a) } -> std::convertible_to<int>;
};

template <class L>
concept TokensLayout = OutputLayout<L> && requires(const typename L::Arguments & a, int row) {
    { L::token(a, row) } -> std::convertible_to<int>;
};

template <GroupLayout L>
struct GroupArguments : L::Arguments {
    int first_block;
    int blocks;
};

template <GroupLayout L>
struct RowTiles : schedule::Weights<static_cast<size_t>(L::kRowBlocks) * (L::kK / 32) * kBytes> {
    static const uint8_t * source(const GroupArguments<L> & a) { return L::tiles(a); }
    static uint32_t bytes(const GroupArguments<L> & a) {
        return static_cast<uint32_t>((L::rows(a) + 63) / 64 * (L::kK / 32) * kBytes);
    }
};

template <GroupLayout L>
    requires(L::kRunBlocks > 0)
struct ColumnWeights : schedule::Weights<static_cast<size_t>(L::kRunBlocks) * column_block_bytes<L::kK>()> {
    static const uint8_t * source(const GroupArguments<L> & a) {
        return L::stream(a) + static_cast<size_t>(a.first_block) * column_block_bytes<L::kK>();
    }
    static uint32_t bytes(const GroupArguments<L> & a) {
        return static_cast<uint32_t>(static_cast<size_t>(a.blocks) * column_block_bytes<L::kK>());
    }
};

template <GroupLayout L>
struct GroupSums : tile::int8::SumBuffer<L::kRowBlocks * L::kGroup> {};

template <GroupLayout L>
    requires(L::kRunBlocks > 0)
struct GroupMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const GroupArguments<L> & a, schedule::Unit unit, schedule::Resident<RowTiles<L>> tiles,
                    schedule::Resident<ColumnWeights<L>> weights, schedule::Out<GroupSums<L>> sums) {
        tile::clear_integer_accumulator();
        const int row_blocks = (L::rows(a) + 63) / 64;
        const uint8_t * group =
            weights.data + static_cast<size_t>(unit.index) * L::kGroup * column_block_bytes<L::kK>();
        for (int rb = 0; rb < row_blocks; rb++) {
            multiply<L::kK>(reinterpret_cast<const Vector<uint8_t> *>(tiles.data) +
                                static_cast<size_t>(rb) * (L::kK / 32) * kVectors,
                            group, L::kGroup, sums.data + static_cast<size_t>(rb) * L::kGroup * kSumVectors);
        }
    }
};

template <GroupLayout L>
struct GroupWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const GroupArguments<L> & a, schedule::Unit unit, schedule::In<GroupSums<L>> sums) {
        const int rows = L::rows(a);
        for (int block = 0; block < L::kGroup; block++) {
            const int column = 32 * (a.first_block + unit.index * L::kGroup + block);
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

template <StreamLayout L>
constexpr int kStreamBlocks = L::kN / 32;
template <StreamLayout L>
constexpr int kSlices = (kStreamBlocks<L> + L::kSliceBlocks - 1) / L::kSliceBlocks;

template <StreamLayout L>
inline int slice_blocks(int slice) {
    return kStreamBlocks<L> - slice * L::kSliceBlocks < L::kSliceBlocks ? kStreamBlocks<L> - slice * L::kSliceBlocks
                                                                        : L::kSliceBlocks;
}

template <StreamLayout L>
struct ChunkTiles : schedule::Region<Vector<uint8_t>, static_cast<size_t>(L::kChunkBlocks) * (L::kK / 32) * kVectors> {
};

template <StreamLayout L>
struct StreamArguments : L::Arguments {
    int first_row_block;
    int row_blocks;
    int first_segment;
};

template <StreamLayout L>
struct SliceStream : schedule::Stream {
    using Source = typename L::Arguments;
    static constexpr int kSlots = kSlices<L> > 1 ? 2 : 1;
    static constexpr size_t kSlotBytes = static_cast<size_t>(L::kSliceBlocks + 1) / 2 * 2 * column_block_bytes<L::kK>();
    static int transfers(const Source &, int segment) { return slice_blocks<L>(segment % kSlices<L>); }
    static schedule::Transfer transfer(const Source & a, int segment, int block) {
        const int slice = segment % kSlices<L>;
        return deep_transfer<L::kK>(
            L::stream(a) + static_cast<size_t>(slice) * L::kSliceBlocks * column_block_bytes<L::kK>(), block);
    }
    static int segment(const StreamArguments<L> & a, int unit);
};

template <StreamLayout L>
struct StreamSums : tile::int8::SumBuffer<L::kGroup> {};

struct StreamUnit {
    int slice;
    int row_block;
    int column_block;
};

template <StreamLayout L>
inline StreamUnit stream_unit(const StreamArguments<L> & a, int unit) {
    const int per_slice = a.row_blocks * (L::kSliceBlocks / L::kGroup);
    const int slice = unit / per_slice;
    const int local = unit - slice * per_slice;
    const int groups = slice_blocks<L>(slice) / L::kGroup;
    return {slice, a.first_row_block + local / groups, slice * L::kSliceBlocks + local % groups * L::kGroup};
}

template <StreamLayout L>
int SliceStream<L>::segment(const StreamArguments<L> & a, int unit) {
    return kSlices<L> > 1 ? a.first_segment + stream_unit(a, unit).slice : 0;
}

template <StreamLayout L>
inline int stream_row_block(const StreamArguments<L> & a, int unit) {
    return stream_unit(a, unit).row_block;
}
template <StreamLayout L>
inline int stream_column_block(const StreamArguments<L> & a, int unit) {
    return stream_unit(a, unit).column_block;
}

template <StreamLayout L>
struct StreamMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const StreamArguments<L> & a, schedule::Unit unit, schedule::Held<ChunkTiles<L>> tiles,
                    schedule::Streamed<SliceStream<L>> weights, schedule::Out<StreamSums<L>> sums) {
        const StreamUnit u = stream_unit(a, unit.index);
        tile::clear_integer_accumulator();
        multiply_deep<L::kK>(
            tiles.data + static_cast<size_t>(u.row_block - a.first_row_block) * (L::kK / 32) * kVectors, weights.data,
            u.column_block - u.slice * L::kSliceBlocks, L::kGroup, sums.data);
    }
};

template <StreamLayout L, bool kAccumulate>
    requires RowsLayout<L>
struct StreamWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const StreamArguments<L> & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<StreamSums<L>> sums) {
        const int block = stream_row_block(a, unit.index);
        const int column = 32 * stream_column_block(a, unit.index);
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

template <DeepLayout L>
struct DeepWeights : schedule::Weights<static_cast<size_t>(L::kN / 32 + 1) / 2 * 2 * column_block_bytes<L::kK>()> {
    static constexpr bool kProgressive = true;
    static int transfers(const typename L::Arguments &) { return L::kN / 32; }
    static schedule::Transfer transfer(const typename L::Arguments & a, int block) {
        return deep_transfer<L::kK>(L::stream(a), block);
    }
};

template <DeepLayout L>
struct DeepMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = L::kN / 32;

    static void run(schedule::Unit unit, schedule::In<typename L::Tiles> tiles,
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

template <DeepLayout L, bool kAccumulate>
    requires TokensLayout<L>
struct DeepWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const typename L::Arguments & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> sums) {
        write_quads(a, unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts, sums.data);
    }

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

}
