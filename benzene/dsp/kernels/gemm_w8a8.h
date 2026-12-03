#pragma once

#include <concepts>
#include <cstddef>

#include "dsp/primitives/gemm_w8a8.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemm_w8a8 {

using primitives::gemm_w8a8::GroupLayout;
using primitives::gemm_w8a8::StreamLayout;
using primitives::gemm_w8a8::StreamShaped;

template <class L>
    requires GroupLayout<L, typename L::Arguments>
struct RunArguments : L::Arguments {
    int first_block;
    int blocks;
};

template <class L>
    requires GroupLayout<L, typename L::Arguments>
struct Runs : L {
    static constexpr int kRunBlocks = [] {
        constexpr size_t kRunBytes = size_t{6} << 20;
        return static_cast<int>(kRunBytes / primitives::gemm_w8a8::column_block_bytes<L::kK>()) / L::kGroup * L::kGroup;
    }();
    static int first_block(const RunArguments<L> & a) { return a.first_block; }
    static int blocks(const RunArguments<L> & a) { return a.blocks; }
};

template <class L>
    requires GroupLayout<L, typename L::Arguments>
using GroupSchedule =
    schedule::Pipeline<RunArguments<L>,
                       schedule::Chain<schedule::Stage<primitives::gemm_w8a8::GroupMultiply<RunArguments<L>, Runs<L>>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<primitives::gemm_w8a8::GroupWrite<RunArguments<L>, Runs<L>>,
                                                       schedule::OnWorkers<0>>>>;

template <class L>
    requires GroupLayout<L, typename L::Arguments>
runtime::Status run_groups(runtime::Session & session, const typename L::Arguments & a) {
    constexpr int kRunBlocks = Runs<L>::kRunBlocks;
    static_assert(L::kN % (32 * L::kGroup) == 0 && kRunBlocks > 0);
    for (int first = 0; first < L::kN / 32; first += kRunBlocks) {
        const RunArguments<L> arguments{a, first, L::kN / 32 - first < kRunBlocks ? L::kN / 32 - first : kRunBlocks};
        if (const runtime::Status status = GroupSchedule<L>::run(session, arguments, arguments.blocks / L::kGroup);
            !status) {
            return status;
        }
    }
    return {};
}

template <class L>
    requires StreamLayout<L, typename L::Arguments>
struct ChunkArguments : L::Arguments {
    int first_row_block;
    int row_blocks;
    int first_segment;
};

template <class L>
    requires StreamLayout<L, typename L::Arguments>
struct Chunks : L {
    static int first_row_block(const ChunkArguments<L> & a) { return a.first_row_block; }
    static int row_blocks(const ChunkArguments<L> & a) { return a.row_blocks; }
    static int first_segment(const ChunkArguments<L> & a) { return a.first_segment; }
};

template <class L>
    requires StreamLayout<L, typename L::Arguments>
using ChunkTiles = primitives::gemm_w8a8::ChunkTiles<Chunks<L>>;

template <class L>
    requires StreamLayout<L, typename L::Arguments>
using SliceStream = primitives::gemm_w8a8::SliceStream<typename L::Arguments, Chunks<L>>;

template <class Parent, class L>
    requires StreamLayout<L, typename L::Arguments>
struct StreamFrameOf {
    using Type = typename Parent::template With<ChunkTiles<L>, SliceStream<L>>;
};
template <class L>
    requires StreamLayout<L, typename L::Arguments>
struct StreamFrameOf<runtime::Session, L> {
    using Type = schedule::Frame<ChunkTiles<L>, SliceStream<L>>;
};

template <class Parent, class L>
    requires StreamLayout<L, typename L::Arguments>
using StreamFrame = typename StreamFrameOf<Parent, L>::Type;

template <StreamShaped L>
inline int stream_segments(int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    const int chunks = (row_blocks + L::kChunkBlocks - 1) / L::kChunkBlocks;
    return kSlices<L> > 1 ? chunks * kSlices<L> : 1;
}

template <class L, template <class, class> class Write>
    requires StreamLayout<L, typename L::Arguments>
using StreamSchedule = schedule::Pipeline<
    ChunkArguments<L>,
    schedule::Chain<
        schedule::Stage<primitives::gemm_w8a8::StreamMultiply<ChunkArguments<L>, typename L::Arguments, Chunks<L>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<Write<ChunkArguments<L>, Chunks<L>>, schedule::OnWorkers<0>, schedule::Split<4>>>>;

template <class L, template <class, class> class Write, class F>
    requires StreamLayout<L, typename L::Arguments>
runtime::Status run_chunk(F & frame, const typename L::Arguments & a, int chunk, int first_row_block, int row_blocks) {
    using primitives::gemm_w8a8::kSlices;
    using primitives::gemm_w8a8::kStreamBlocks;
    static_assert(kStreamBlocks<L> % L::kGroup == 0 && L::kSliceBlocks % L::kGroup == 0);
    const ChunkArguments<L> arguments{a, first_row_block, row_blocks, chunk * kSlices<L>};
    return StreamSchedule<L, Write>::run(frame, arguments, row_blocks * (kStreamBlocks<L> / L::kGroup));
}

template <class L, class A, class F>
concept InputLayout = requires(F & frame, const A & a, int first_row_block, int row_blocks) {
    { L::row_blocks(a) } -> std::convertible_to<int>;
    { L::load(frame, a, first_row_block, row_blocks) } -> std::convertible_to<runtime::Status>;
};

template <class L, template <class, class> class Write, class Parent>
    requires StreamLayout<L, typename L::Arguments> && InputLayout<L, typename L::Arguments, StreamFrame<Parent, L>>
runtime::Status run_streamed(Parent & parent, const typename L::Arguments & a) {
    StreamFrame<Parent, L> frame(parent);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    const int row_blocks = L::row_blocks(a);
    frame.template start<SliceStream<L>>(a, stream_segments<L>(row_blocks));
    for (int chunk = 0, first = 0; first < row_blocks; chunk++, first += L::kChunkBlocks) {
        const int blocks = row_blocks - first < L::kChunkBlocks ? row_blocks - first : L::kChunkBlocks;
        if (const runtime::Status status = L::load(frame, a, first, blocks); !status) return status;
        if (const runtime::Status status = run_chunk<L, Write>(frame, a, chunk, first, blocks); !status) return status;
    }
    return {};
}

}
