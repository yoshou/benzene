#pragma once

#include <cstdint>

#include "dsp/primitives/convolution_fp16.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// fp16 convolutions as HMX GEMMs (primitives/convolution_fp16.h): per run of column blocks every unit, a pipeline run
// each; the output written back by the writer.
namespace benzene::kernels::convolution_fp16 {

using primitives::convolution_fp16::Pixels;
using primitives::convolution_fp16::Shape;
using primitives::convolution_fp16::ToF32Relu;
using primitives::convolution_fp16::ToF32Rows;
using primitives::convolution_fp16::ToRows;
using primitives::convolution_fp16::ToTransposed;

template <class S, class Writer>
using Schedule = schedule::Pipeline<
    primitives::convolution_fp16::Run<S, Writer>,
    schedule::Chain<
        schedule::Stage<primitives::convolution_fp16::Im2col<S, Writer>, schedule::OnWorkers<0>, schedule::Split<4>,
                        schedule::Ring<3>>,
        schedule::Stage<primitives::convolution_fp16::Multiply<S, Writer>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<primitives::convolution_fp16::Write<S, Writer>, schedule::OnWorkers<1>>>>;

// The convolution of `input` into the output grid (output_height x output_width pixels): per run of column blocks
// every strip.
template <class S, class Writer>
runtime::Status run(runtime::Session & session, const Pixels & input, int output_height, int output_width,
                    const uint8_t * stream, const typename Writer::Arguments & out) {
    if (input.stride != S::kChannels) return std::unexpected(runtime::Error::kBadParameter);
    const int segments = (output_width + 31) / 32;
    const int units = S::kFlat ? (output_height * output_width + 32 * S::kRows - 1) / (32 * S::kRows)
                               : (output_height + S::kRows - 1) / S::kRows * segments;
    for (int first_block = 0; first_block < S::kColumns / 32; first_block += S::kRunBlocks) {
        const int blocks =
            S::kColumns / 32 - first_block < S::kRunBlocks ? S::kColumns / 32 - first_block : S::kRunBlocks;
        const primitives::convolution_fp16::Run<S, Writer> r{input,  output_height, output_width, segments,
                                                             stream, out,           first_block,  blocks};
        if (const runtime::Status status = Schedule<S, Writer>::run(session, r, units); !status) return status;
    }
    return {};
}

}  // namespace benzene::kernels::convolution_fp16
