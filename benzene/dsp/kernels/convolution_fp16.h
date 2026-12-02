#pragma once

#include <cstdint>

#include "dsp/primitives/convolution_fp16.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// fp16 convolutions as HMX GEMMs (primitives/convolution_fp16.h): the weights' column blocks in runs that fit VTCM
// (Runs), every unit per run, a pipeline run each; the output written back by the writer.
namespace benzene::kernels::convolution_fp16 {

using primitives::convolution_fp16::Pixels;
using primitives::convolution_fp16::Shape;
using primitives::convolution_fp16::ToF32Relu;
using primitives::convolution_fp16::ToF32Rows;
using primitives::convolution_fp16::ToRows;
using primitives::convolution_fp16::ToTransposed;

constexpr size_t kVtcmBudget = size_t{7} << 20;  // a run's weights and buffers
constexpr int kRing = 3;                         // the activations' and the outputs' slots

// S with kRunBlocks, the column blocks of a run: all of them, or the most that fit kVtcmBudget beside the rings'
// activation and output tiles, an even number (the writers take them in pairs).
template <class S>
struct Runs : S {
    static constexpr int kRunBlocks = [] {
        const size_t room = kVtcmBudget - kRing * S::kActivationBytes;
        int blocks = static_cast<int>(room / (S::kColumnBlockBytes + kRing * S::kRows * tile::fp16::kBytes));
        return blocks >= S::kColumns / 32 ? S::kColumns / 32 : blocks / 2 * 2;
    }();
    static_assert(kRunBlocks > 0);
};

template <class S, class Writer>
using Schedule = schedule::Pipeline<
    primitives::convolution_fp16::Arguments<Runs<S>, Writer>,
    schedule::Chain<schedule::Stage<primitives::convolution_fp16::Im2col<Runs<S>, Writer>, schedule::OnWorkers<0>,
                                    schedule::Split<4>, schedule::Ring<kRing>>,
                    schedule::Stage<primitives::convolution_fp16::Multiply<Runs<S>, Writer>, schedule::OnDriver<0>,
                                    schedule::Ring<kRing>>,
                    schedule::Stage<primitives::convolution_fp16::Write<Runs<S>, Writer>, schedule::OnWorkers<1>>>>;

// The convolution of `input` into the output grid (output_height x output_width pixels): per run of column blocks
// every strip.
template <class S, class Writer>
runtime::Status run(runtime::Session & session, const Pixels & input, int output_height, int output_width,
                    const uint8_t * stream, const typename Writer::Arguments & out) {
    if (input.stride != S::kChannels) return std::unexpected(runtime::Error::kBadParameter);
    const int segments = (output_width + 31) / 32;
    const int units = S::kFlat ? (output_height * output_width + 32 * S::kRows - 1) / (32 * S::kRows)
                               : (output_height + S::kRows - 1) / S::kRows * segments;
    using R = Runs<S>;
    for (int first_block = 0; first_block < S::kColumns / 32; first_block += R::kRunBlocks) {
        const int blocks =
            S::kColumns / 32 - first_block < R::kRunBlocks ? S::kColumns / 32 - first_block : R::kRunBlocks;
        const primitives::convolution_fp16::Arguments<R, Writer> args{input,  output_height, output_width, segments,
                                                                      stream, out,           first_block,  blocks};
        if (const runtime::Status status = Schedule<S, Writer>::run(session, args, units); !status) return status;
    }
    return {};
}

}  // namespace benzene::kernels::convolution_fp16
