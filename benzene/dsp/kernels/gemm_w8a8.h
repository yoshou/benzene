#pragma once

#include "dsp/primitives/gemm_w8a8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// W8A8 GEMMs on HMX (primitives/gemm_w8a8.h): few rows against a large weight stream in runs of column blocks
// (run_groups), or many rows chunk by chunk in a frame, the weights through its stream (run_streamed: the layout also
// gives row_blocks(a) and load(frame, a, first row block, row blocks), a run in the frame writing a chunk's tiles into
// ChunkTiles (per row block kK / 32 tiles), a status).
namespace benzene::kernels::gemm_w8a8 {

constexpr size_t kRunBytes = size_t{6} << 20;  // a run's resident column blocks

// L with kRunBlocks: the column blocks of a run, as many as fit kRunBytes, a multiple of kGroup.
template <class L>
struct Runs : L {
    static constexpr int kRunBlocks =
        static_cast<int>(kRunBytes / primitives::gemm_w8a8::column_block_bytes<L::kK>()) / L::kGroup * L::kGroup;
};

template <class L>
using GroupSchedule = schedule::Pipeline<
    primitives::gemm_w8a8::GroupArguments<Runs<L>>,
    schedule::Chain<
        schedule::Stage<primitives::gemm_w8a8::GroupMultiply<Runs<L>>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<primitives::gemm_w8a8::GroupWrite<Runs<L>>, schedule::OnWorkers<0>>>>;

// The layer in runs of kRunBlocks column blocks (its activation tiles in DDR, coherent: the DMA bypasses L2).
template <class L>
runtime::Status run_groups(runtime::Session & session, const typename L::Arguments & a) {
    using R = Runs<L>;
    static_assert(L::kN % (32 * L::kGroup) == 0 && R::kRunBlocks > 0);
    for (int first = 0; first < L::kN / 32; first += R::kRunBlocks) {
        const primitives::gemm_w8a8::GroupArguments<R> args{
            &a, first, L::kN / 32 - first < R::kRunBlocks ? L::kN / 32 - first : R::kRunBlocks};
        if (const runtime::Status status = GroupSchedule<L>::run(session, args, args.blocks / L::kGroup); !status) {
            return status;
        }
    }
    return {};
}

// The frame of a streamed GEMM, in a session or below another frame's regions.
template <class Parent, class L>
struct StreamFrameOf {
    using Type =
        typename Parent::template With<primitives::gemm_w8a8::ChunkTiles<L>, primitives::gemm_w8a8::RunStream<L>>;
};
template <class L>
struct StreamFrameOf<runtime::Session, L> {
    using Type = schedule::Frame<primitives::gemm_w8a8::ChunkTiles<L>, primitives::gemm_w8a8::RunStream<L>>;
};

template <class Parent, class L>
using StreamFrame = typename StreamFrameOf<Parent, L>::Type;

// The segments of a layer of `row_blocks` row blocks: per chunk its runs', or one.
template <class L>
inline int stream_segments(int row_blocks) {
    using primitives::gemm_w8a8::kStreamRuns;
    const int chunks = (row_blocks + L::kChunkBlocks - 1) / L::kChunkBlocks;
    return kStreamRuns<L> > 1 ? chunks * kStreamRuns<L> : 1;
}

template <class L>
using StreamSchedule = schedule::Pipeline<
    primitives::gemm_w8a8::StreamArguments<L>,
    schedule::Chain<schedule::Stage<primitives::gemm_w8a8::StreamMultiply<L>, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<typename L::Write, schedule::OnWorkers<0>, schedule::Split<4>>>>;

// Chunk `chunk` (row blocks [first_row_block, + row_blocks), its tiles in the frame) through every run.
template <class L, class F>
runtime::Status run_chunk(F & frame, const typename L::Arguments & a, int chunk, int first_row_block, int row_blocks) {
    using primitives::gemm_w8a8::kStreamBlocks;
    using primitives::gemm_w8a8::kStreamRuns;
    static_assert(kStreamBlocks<L> % L::kGroup == 0 && L::kRunBlocks % L::kGroup == 0);
    const primitives::gemm_w8a8::StreamArguments<L> args{&a, first_row_block, row_blocks, chunk * kStreamRuns<L>};
    return StreamSchedule<L>::run(frame, args, row_blocks * (kStreamBlocks<L> / L::kGroup));
}

// The layer chunk by chunk, each chunk's tiles loaded (L::load), then every run of column blocks.
template <class L, class Parent>
runtime::Status run_streamed(Parent & parent, const typename L::Arguments & a) {
    StreamFrame<Parent, L> frame(parent);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    const int row_blocks = L::row_blocks(a);
    frame.template start<primitives::gemm_w8a8::RunStream<L>>(a, stream_segments<L>(row_blocks));
    for (int chunk = 0, first = 0; first < row_blocks; chunk++, first += L::kChunkBlocks) {
        const int blocks = row_blocks - first < L::kChunkBlocks ? row_blocks - first : L::kChunkBlocks;
        if (const runtime::Status status = L::load(frame, a, first, blocks); !status) return status;
        if (const runtime::Status status = run_chunk<L>(frame, a, chunk, first, blocks); !status) return status;
    }
    return {};
}

}  // namespace benzene::kernels::gemm_w8a8
