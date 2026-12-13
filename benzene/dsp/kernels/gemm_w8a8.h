#pragma once

#include <cstddef>

#include "dsp/primitives/gemm_w8a8/multiply.h"
#include "dsp/primitives/gemm_w8a8/write.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemm_w8a8 {

using primitives::gemm_w8a8::GroupLayout;
using primitives::gemm_w8a8::GroupShaped;
using primitives::gemm_w8a8::StreamLayout;
using primitives::gemm_w8a8::StreamShaped;

template <class A>
struct RunArguments : A {
    int first_block;
    int blocks;
};

template <GroupShaped L>
struct Runs : L {
    static constexpr int kRunBlocks = [] {
        constexpr size_t kRunBytes = size_t{6} << 20;
        return static_cast<int>(kRunBytes / primitives::gemm_w8a8::column_block_bytes<L::kK>()) / L::kGroup * L::kGroup;
    }();
    template <class A>
    static int first_block(const RunArguments<A> & a) {
        return a.first_block;
    }
    template <class A>
    static int blocks(const RunArguments<A> & a) {
        return a.blocks;
    }
};

template <GroupShaped L>
struct RunUnits {
    template <class A>
    static int units(const RunArguments<A> & a) {
        return Runs<L>::blocks(a) / L::kGroup;
    }
};

template <class A, GroupLayout<A> L>
using GroupSchedule =
    schedule::Pipeline<RunArguments<A>,
                       schedule::Chain<schedule::Stage<primitives::gemm_w8a8::GroupMultiply<RunArguments<A>, Runs<L>>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<primitives::gemm_w8a8::GroupWrite<RunArguments<A>, Runs<L>>,
                                                       schedule::OnWorkers<0>>>,
                       RunUnits<L>>;

template <GroupShaped L>
constexpr int kRuns = (L::kN / 32 + Runs<L>::kRunBlocks - 1) / Runs<L>::kRunBlocks;

template <class L, class A>
    requires GroupLayout<L, A>
RunArguments<A> run_arguments(const A & a, int run) {
    constexpr int kRunBlocks = Runs<L>::kRunBlocks;
    static_assert(L::kN % (32 * L::kGroup) == 0 && kRunBlocks > 0);
    const int first = run * kRunBlocks;
    return {a, first, L::kN / 32 - first < kRunBlocks ? L::kN / 32 - first : kRunBlocks};
}

template <class A>
struct ChunkArguments : A {
    int first_row_block;
    int row_blocks;
    int first_segment;
};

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

template <class A, StreamLayout<A> L, template <class, class> class Write>
using StreamSchedule = schedule::Pipeline<
    ChunkArguments<A>,
    schedule::Chain<schedule::Stage<primitives::gemm_w8a8::StreamMultiply<ChunkArguments<A>, A, Chunks<L>>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Write<ChunkArguments<A>, Chunks<L>>, schedule::OnWorkers<0>, schedule::Split<4>>>,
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
