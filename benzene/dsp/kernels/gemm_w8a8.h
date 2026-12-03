#pragma once

#include <cstddef>

#include "dsp/primitives/gemm_w8a8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemm_w8a8 {

using primitives::gemm_w8a8::GroupLayout;
using primitives::gemm_w8a8::StreamLayout;

template <GroupLayout L>
struct Runs : L {
    static constexpr int kRunBlocks = [] {
        constexpr size_t kRunBytes = size_t{6} << 20;
        return static_cast<int>(kRunBytes / primitives::gemm_w8a8::column_block_bytes<L::kK>()) / L::kGroup * L::kGroup;
    }();
};

template <GroupLayout L>
using GroupSchedule = schedule::Pipeline<
    primitives::gemm_w8a8::GroupArguments<Runs<L>>,
    schedule::Chain<
        schedule::Stage<primitives::gemm_w8a8::GroupMultiply<Runs<L>>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<primitives::gemm_w8a8::GroupWrite<Runs<L>>, schedule::OnWorkers<0>>>>;

template <GroupLayout L>
runtime::Status run_groups(runtime::Session & session, const typename L::Arguments & a) {
    constexpr int kRunBlocks = Runs<L>::kRunBlocks;
    static_assert(L::kN % (32 * L::kGroup) == 0 && kRunBlocks > 0);
    for (int first = 0; first < L::kN / 32; first += kRunBlocks) {
        const primitives::gemm_w8a8::GroupArguments<Runs<L>> arguments{
            a, first, L::kN / 32 - first < kRunBlocks ? L::kN / 32 - first : kRunBlocks};
        if (const runtime::Status status = GroupSchedule<L>::run(session, arguments, arguments.blocks / L::kGroup);
            !status) {
            return status;
        }
    }
    return {};
}

template <class Parent, StreamLayout L>
struct StreamFrameOf {
    using Type =
        typename Parent::template With<primitives::gemm_w8a8::ChunkTiles<L>, primitives::gemm_w8a8::SliceStream<L>>;
};
template <StreamLayout L>
struct StreamFrameOf<runtime::Session, L> {
    using Type = schedule::Frame<primitives::gemm_w8a8::ChunkTiles<L>, primitives::gemm_w8a8::SliceStream<L>>;
};

template <class Parent, StreamLayout L>
using StreamFrame = typename StreamFrameOf<Parent, L>::Type;

template <StreamLayout L>
inline int stream_segments(int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    const int chunks = (row_blocks + L::kChunkBlocks - 1) / L::kChunkBlocks;
    return kSlices<L> > 1 ? chunks * kSlices<L> : 1;
}

template <StreamLayout L, class Write>
using StreamSchedule = schedule::Pipeline<
    primitives::gemm_w8a8::StreamArguments<L>,
    schedule::Chain<schedule::Stage<primitives::gemm_w8a8::StreamMultiply<L>, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Write, schedule::OnWorkers<0>, schedule::Split<4>>>>;

template <StreamLayout L, class Write, class F>
runtime::Status run_chunk(F & frame, const typename L::Arguments & a, int chunk, int first_row_block, int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    using primitives::gemm_w8a8::kStreamBlocks;
    static_assert(kStreamBlocks<L> % L::kGroup == 0 && L::kSliceBlocks % L::kGroup == 0);
    const primitives::gemm_w8a8::StreamArguments<L> arguments{a, first_row_block, row_blocks, chunk * kSlices<L>};
    return StreamSchedule<L, Write>::run(frame, arguments, row_blocks * (kStreamBlocks<L> / L::kGroup));
}

template <StreamLayout L, class Write, class Parent>
runtime::Status run_streamed(Parent & parent, const typename L::Arguments & a) {
    StreamFrame<Parent, L> frame(parent);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    const int row_blocks = L::row_blocks(a);
    frame.template start<primitives::gemm_w8a8::SliceStream<L>>(a, stream_segments<L>(row_blocks));
    for (int chunk = 0, first = 0; first < row_blocks; chunk++, first += L::kChunkBlocks) {
        const int blocks = row_blocks - first < L::kChunkBlocks ? row_blocks - first : L::kChunkBlocks;
        if (const runtime::Status status = L::load(frame, a, first, blocks); !status) return status;
        if (const runtime::Status status = run_chunk<L, Write>(frame, a, chunk, first, blocks); !status) return status;
    }
    return {};
}

}
