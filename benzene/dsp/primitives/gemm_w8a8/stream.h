#pragma once

#include "dsp/primitives/gemm_w8a8/layout.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/transfer.h"

namespace benzene::primitives::gemm_w8a8 {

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

}
