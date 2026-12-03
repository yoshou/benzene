#pragma once

#include <concepts>
#include <cstddef>

#include "dsp/primitives/gemm_w8a8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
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

template <class A, GroupLayout<A> L>
using GroupSchedule =
    schedule::Pipeline<RunArguments<A>,
                       schedule::Chain<schedule::Stage<primitives::gemm_w8a8::GroupMultiply<RunArguments<A>, Runs<L>>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<primitives::gemm_w8a8::GroupWrite<RunArguments<A>, Runs<L>>,
                                                       schedule::OnWorkers<0>>>>;

template <class L, class A>
    requires GroupLayout<L, A>
runtime::Status run_groups(runtime::Session & session, const A & a) {
    constexpr int kRunBlocks = Runs<L>::kRunBlocks;
    static_assert(L::kN % (32 * L::kGroup) == 0 && kRunBlocks > 0);
    for (int first = 0; first < L::kN / 32; first += kRunBlocks) {
        const RunArguments<A> arguments{a, first, L::kN / 32 - first < kRunBlocks ? L::kN / 32 - first : kRunBlocks};
        if (const runtime::Status status = GroupSchedule<A, L>::run(session, arguments, arguments.blocks / L::kGroup);
            !status) {
            return status;
        }
    }
    return {};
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

template <class Parent, class A, StreamLayout<A> L>
struct StreamFrameOf {
    using Type = typename Parent::template With<ChunkTiles<L>, SliceStream<A, L>>;
};
template <class A, StreamLayout<A> L>
struct StreamFrameOf<runtime::Session, A, L> {
    using Type = schedule::Frame<ChunkTiles<L>, SliceStream<A, L>>;
};

template <class Parent, class A, StreamLayout<A> L>
using StreamFrame = typename StreamFrameOf<Parent, A, L>::Type;

template <StreamShaped L>
inline int stream_segments(int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    const int chunks = (row_blocks + L::kChunkBlocks - 1) / L::kChunkBlocks;
    return kSlices<L> > 1 ? chunks * kSlices<L> : 1;
}

template <class A, StreamLayout<A> L, template <class, class> class Write>
using StreamSchedule = schedule::Pipeline<
    ChunkArguments<A>,
    schedule::Chain<schedule::Stage<primitives::gemm_w8a8::StreamMultiply<ChunkArguments<A>, A, Chunks<L>>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Write<ChunkArguments<A>, Chunks<L>>, schedule::OnWorkers<0>, schedule::Split<4>>>>;

template <class L, template <class, class> class Write, class F, class A>
    requires StreamLayout<L, A>
runtime::Status run_chunk(F & frame, const A & a, int chunk, int first_row_block, int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    using primitives::gemm_w8a8::kStreamBlocks;
    static_assert(kStreamBlocks<L> % L::kGroup == 0 && L::kSliceBlocks % L::kGroup == 0);
    const ChunkArguments<A> arguments{a, first_row_block, row_blocks, chunk * kSlices<L>};
    return StreamSchedule<A, L, Write>::run(frame, arguments, row_blocks * (kStreamBlocks<L> / L::kGroup));
}

template <class L, class A, class F>
concept InputLayout = requires(F & frame, const A & a, int first_row_block, int row_blocks) {
    { L::row_blocks(a) } -> std::convertible_to<int>;
    { L::load(frame, a, first_row_block, row_blocks) } -> std::convertible_to<runtime::Status>;
};

template <class L, template <class, class> class Write, class Parent, class A>
    requires StreamLayout<L, A> && InputLayout<L, A, StreamFrame<Parent, A, L>>
runtime::Status run_streamed(Parent & parent, const A & a) {
    StreamFrame<Parent, A, L> frame(parent);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    const int row_blocks = L::row_blocks(a);
    frame.template start<SliceStream<A, L>>(a, stream_segments<L>(row_blocks));
    for (int chunk = 0, first = 0; first < row_blocks; chunk++, first += L::kChunkBlocks) {
        const int blocks = row_blocks - first < L::kChunkBlocks ? row_blocks - first : L::kChunkBlocks;
        if (const runtime::Status status = L::load(frame, a, first, blocks); !status) return status;
        if (const runtime::Status status = run_chunk<L, Write>(frame, a, chunk, first, blocks); !status) return status;
    }
    return {};
}

}
