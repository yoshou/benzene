#pragma once

#include <cstddef>

#include "dsp/primitives/convolution_fp16.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::convolution_fp16 {

using primitives::convolution_fp16::Layout;
using primitives::convolution_fp16::Position;
using primitives::convolution_fp16::Shape;
using primitives::convolution_fp16::ToF32Relu;
using primitives::convolution_fp16::ToF32Rows;
using primitives::convolution_fp16::ToRows;
using primitives::convolution_fp16::ToTransposed;
using primitives::convolution_fp16::Writer;

constexpr int kRing = 3;

template <class L>
    requires Layout<L, typename L::Arguments>
struct RunArguments : L::Arguments {
    int first_block;
    int blocks;
};

template <class L>
    requires Layout<L, typename L::Arguments>
struct Runs : L {
    static constexpr int kRunBlocks = [] {
        constexpr size_t kRunBytes = size_t{7} << 20;
        const size_t room = kRunBytes - kRing * L::kActivationBytes;
        int blocks = static_cast<int>(room / (L::kColumnBlockBytes + kRing * L::kRows * tile::fp16::kBytes));
        return blocks >= L::kColumns / 32 ? L::kColumns / 32 : blocks / 2 * 2;
    }();
    static_assert(kRunBlocks > 0);
    static int first_block(const RunArguments<L> & a) { return a.first_block; }
    static int blocks(const RunArguments<L> & a) { return a.blocks; }
};

template <class L>
    requires Layout<L, typename L::Arguments>
using Schedule = schedule::Pipeline<
    RunArguments<L>, schedule::Chain<schedule::Stage<primitives::convolution_fp16::Im2col<RunArguments<L>, Runs<L>>,
                                                     schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<kRing>>,
                                     schedule::Stage<primitives::convolution_fp16::Multiply<RunArguments<L>, Runs<L>>,
                                                     schedule::OnDriver<0>, schedule::Ring<kRing>>,
                                     schedule::Stage<primitives::convolution_fp16::Write<RunArguments<L>, Runs<L>>,
                                                     schedule::OnWorkers<1>>>>;

template <class L>
    requires Layout<L, typename L::Arguments>
runtime::Status run(runtime::Session & session, const typename L::Arguments & a) {
    constexpr int kRunBlocks = Runs<L>::kRunBlocks;
    const int units = primitives::convolution_fp16::units<L>(a);
    for (int first_block = 0; first_block < L::kColumns / 32; first_block += kRunBlocks) {
        const int blocks = L::kColumns / 32 - first_block < kRunBlocks ? L::kColumns / 32 - first_block : kRunBlocks;
        const RunArguments<L> arguments{a, first_block, blocks};
        if (const runtime::Status status = Schedule<L>::run(session, arguments, units); !status) return status;
    }
    return {};
}

}
