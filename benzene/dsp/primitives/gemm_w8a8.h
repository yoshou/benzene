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
concept Shaped = requires {
    { L::kK } -> std::convertible_to<int>;
    { L::kN } -> std::convertible_to<int>;
};

template <class L, class A>
concept Layout = Shaped<L> && requires(const A & a) {
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
};

template <class L>
concept GroupShaped = Shaped<L> && requires {
    { L::kGroup } -> std::convertible_to<int>;
    { L::kRowBlocks } -> std::convertible_to<int>;
};

template <class L, class A>
concept GroupLayout = GroupShaped<L> && Layout<L, A> && requires(const A & a, int row, int column, Vector<float> v) {
    { L::tiles(a) } -> std::convertible_to<const uint8_t *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    L::write(a, row, column, v);
};

template <class L>
concept StreamShaped = Shaped<L> && requires {
    { L::kGroup } -> std::convertible_to<int>;
    { L::kSliceBlocks } -> std::convertible_to<int>;
    { L::kChunkBlocks } -> std::convertible_to<int>;
};

template <class L, class S>
concept StreamLayout = StreamShaped<L> && Layout<L, S>;

template <class L, class A>
concept DeepLayout = Layout<L, A> && requires {
    typename L::Tiles;
    typename L::Sums;
};

template <class L, class A>
concept OutputLayout = Layout<L, A> && requires(const A & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::out(a) } -> std::convertible_to<float *>;
    { L::out_stride(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept RowsLayout = OutputLayout<L, A> && requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept TokensLayout = OutputLayout<L, A> && requires(const A & a, int row) {
    { L::token(a, row) } -> std::convertible_to<int>;
};

template <class L, class A>
concept GroupRunLayout = GroupLayout<L, A> && requires(const A & a) {
    { L::first_block(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <GroupShaped L>
struct GroupSums : tile::int8::SumBuffer<L::kRowBlocks * L::kGroup> {};

template <class A, GroupRunLayout<A> L>
    requires(L::kRunBlocks > 0)
struct GroupMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct RowTiles : schedule::BoundedWeights<static_cast<size_t>(L::kRowBlocks) * (L::kK / 32) * kBytes,
                                               runtime::DmaBypass::kBoth> {
        static const uint8_t * source(const A & a) { return L::tiles(a); }
        static uint32_t bytes(const A & a) {
            return static_cast<uint32_t>((L::rows(a) + 63) / 64 * (L::kK / 32) * kBytes);
        }
    };
    struct ColumnWeights : schedule::BoundedWeights<static_cast<size_t>(L::kRunBlocks) * column_block_bytes<L::kK>(),
                                                    runtime::DmaBypass::kBoth> {
        static const uint8_t * source(const A & a) {
            return L::stream(a) + static_cast<size_t>(L::first_block(a)) * column_block_bytes<L::kK>();
        }
        static uint32_t bytes(const A & a) {
            return static_cast<uint32_t>(static_cast<size_t>(L::blocks(a)) * column_block_bytes<L::kK>());
        }
    };

    static void run(const A & a, schedule::Unit unit, schedule::Resident<RowTiles> tiles,
                    schedule::Resident<ColumnWeights> weights, schedule::Out<GroupSums<L>> sums) {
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

template <StreamShaped L>
constexpr int kStreamBlocks = L::kN / 32;
template <StreamShaped L>
constexpr int kSlices = (kStreamBlocks<L> + L::kSliceBlocks - 1) / L::kSliceBlocks;

template <StreamShaped L>
inline int slice_blocks(int slice) {
    return kStreamBlocks<L> - slice * L::kSliceBlocks < L::kSliceBlocks ? kStreamBlocks<L> - slice * L::kSliceBlocks
                                                                        : L::kSliceBlocks;
}

template <StreamShaped L>
struct ChunkTiles : schedule::Region<Vector<uint8_t>, static_cast<size_t>(L::kChunkBlocks) * (L::kK / 32) * kVectors> {
};

template <class L, class A>
concept ChunkLayout = StreamShaped<L> && requires(const A & a) {
    { L::first_row_block(a) } -> std::convertible_to<int>;
    { L::row_blocks(a) } -> std::convertible_to<int>;
    { L::first_segment(a) } -> std::convertible_to<int>;
};

template <class S, StreamLayout<S> L>
struct SliceStream : schedule::Stream<runtime::DmaBypass::kBoth> {
    using Source = S;
    static constexpr int kSlots = kSlices<L> > 1 ? 2 : 1;
    static constexpr size_t kSlotBytes = static_cast<size_t>(L::kSliceBlocks + 1) / 2 * 2 * column_block_bytes<L::kK>();
    static int transfers(const Source &, int segment) { return slice_blocks<L>(segment % kSlices<L>); }
    static schedule::Transfer transfer(const Source & a, int segment, int block) {
        const int slice = segment % kSlices<L>;
        return deep_transfer<L::kK>(
            L::stream(a) + static_cast<size_t>(slice) * L::kSliceBlocks * column_block_bytes<L::kK>(), block);
    }
    template <class A>
        requires ChunkLayout<L, A>
    static int segment(const A & a, int unit);
};

template <StreamShaped L>
struct StreamSums : tile::int8::SumBuffer<L::kGroup> {};

struct StreamUnit {
    int slice;
    int row_block;
    int column_block;
};

template <class L, class A>
    requires ChunkLayout<L, A>
inline StreamUnit stream_unit(const A & a, int unit) {
    const int per_slice = L::row_blocks(a) * (L::kSliceBlocks / L::kGroup);
    const int slice = unit / per_slice;
    const int local = unit - slice * per_slice;
    const int groups = slice_blocks<L>(slice) / L::kGroup;
    return {slice, L::first_row_block(a) + local / groups, slice * L::kSliceBlocks + local % groups * L::kGroup};
}

template <class S, StreamLayout<S> L>
template <class A>
    requires ChunkLayout<L, A>
int SliceStream<S, L>::segment(const A & a, int unit) {
    return kSlices<L> > 1 ? L::first_segment(a) + stream_unit<L>(a, unit).slice : 0;
}

template <class L, class A>
    requires ChunkLayout<L, A>
inline int stream_row_block(const A & a, int unit) {
    return stream_unit<L>(a, unit).row_block;
}
template <class L, class A>
    requires ChunkLayout<L, A>
inline int stream_column_block(const A & a, int unit) {
    return stream_unit<L>(a, unit).column_block;
}

template <class A, class S, ChunkLayout<A> L>
    requires StreamLayout<L, S>
struct StreamMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const A & a, schedule::Unit unit, schedule::HeldIn<ChunkTiles<L>> tiles,
                    schedule::Streamed<SliceStream<S, L>> weights, schedule::Out<StreamSums<L>> sums) {
        const StreamUnit u = stream_unit<L>(a, unit.index);
        tile::clear_integer_accumulator();
        multiply_deep<L::kK>(
            tiles.data + static_cast<size_t>(u.row_block - L::first_row_block(a)) * (L::kK / 32) * kVectors,
            weights.data, u.column_block - u.slice * L::kSliceBlocks, L::kGroup, sums.data);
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

template <class A, DeepLayout<A> L>
struct DeepMultiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = L::kN / 32;
    struct DeepWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(L::kN / 32 + 1) / 2 * 2 * column_block_bytes<L::kK>(),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const A &) { return L::kN / 32; }
        static schedule::Transfer transfer(const A & a, int block) { return deep_transfer<L::kK>(L::stream(a), block); }
    };

    static void run(schedule::Unit unit, schedule::In<typename L::Tiles> tiles, schedule::Resident<DeepWeights> weights,
                    schedule::Out<typename L::Sums> sums) {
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

template <class A, DeepLayout<A> L, bool kAccumulate>
    requires TokensLayout<L, A>
struct DeepWriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<typename L::Sums> sums) {
        write_quads(a, unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts, sums.data);
    }

    static inline void write_quads(const A & a, int unit, int first_quad, int end_quad,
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
