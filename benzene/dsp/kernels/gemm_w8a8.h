#pragma once

#include <utility>

#include "dsp/primitives/gemm_w8a8/multiply.h"
#include "dsp/primitives/gemm_w8a8/write.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemm_w8a8 {

using primitives::gemm_w8a8::StreamLayout;
using primitives::gemm_w8a8::StreamShaped;

template <class A>
struct ChunkArguments : A {
    int first_row_block;
    int row_blocks;
    int first_segment;
};

template <class S>
S chunk_source(const ChunkArguments<S> &);

template <class A>
using ChunkSource = decltype(chunk_source(std::declval<const A &>()));

template <StreamShaped L>
struct Chunks : L {
    template <class A>
    static int first_row_block(const ChunkArguments<A> & a) {
        return a.first_row_block;
    }
    template <class A>
    static int row_blocks(const ChunkArguments<A> & a) {
        return a.row_blocks;
    }
    template <class A>
    static int first_segment(const ChunkArguments<A> & a) {
        return a.first_segment;
    }
};

template <StreamShaped L>
using ChunkTiles = primitives::gemm_w8a8::ChunkTiles<Chunks<L>>;

template <class A, StreamLayout<A> L>
using SliceStream = primitives::gemm_w8a8::SliceStream<A, Chunks<L>>;

template <StreamShaped L>
constexpr int chunks(int row_blocks) {
    return (row_blocks + L::kChunkBlocks - 1) / L::kChunkBlocks;
}

template <StreamShaped L>
constexpr int stream_segments(int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    return kSlices<L> > 1 ? chunks<L>(row_blocks) * kSlices<L> : 1;
}

template <StreamShaped L>
struct ChunkUnits {
    template <class A>
    static int units(const ChunkArguments<A> & a) {
        return Chunks<L>::row_blocks(a) * (primitives::gemm_w8a8::kStreamBlocks<L> / L::kGroup);
    }
};

template <class A, StreamLayout<ChunkSource<A>> L, template <class, class> class Write>
using StreamSchedule = schedule::Pipeline<
    A,
    schedule::Chain<schedule::Stage<primitives::gemm_w8a8::StreamMultiply<A, ChunkSource<A>, Chunks<L>>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Write<A, Chunks<L>>, schedule::OnWorkers<0>, schedule::Split<4>>>,
    ChunkUnits<L>>;

template <class L, class A>
    requires StreamLayout<L, A>
ChunkArguments<A> chunk_arguments(const A & a, int chunk, int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    using primitives::gemm_w8a8::kStreamBlocks;
    static_assert(kStreamBlocks<L> % L::kGroup == 0 && L::kSliceBlocks % L::kGroup == 0);
    const int first = chunk * L::kChunkBlocks;
    return {a, first, row_blocks - first < L::kChunkBlocks ? row_blocks - first : L::kChunkBlocks, chunk * kSlices<L>};
}

}
