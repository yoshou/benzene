#pragma once

#include <cstdint>

#include "dsp/primitives/convolution_fp16.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// fp16 convolutions as HMX GEMMs (primitives/convolution_fp16.h): per run of column blocks every unit, a pipeline run
// each; the output written back by the writer W.
namespace benzene::kernels::convolution_fp16 {

using primitives::convolution_fp16::Pixels;
using primitives::convolution_fp16::Shape;
using primitives::convolution_fp16::ToF32Relu;
using primitives::convolution_fp16::ToF32Rows;
using primitives::convolution_fp16::ToRows;
using primitives::convolution_fp16::ToTransposed;

template <class S, class W>
using Schedule = schedule::Pipeline<
    primitives::convolution_fp16::Run<S, W>,
    schedule::Chain<
        schedule::Stage<primitives::convolution_fp16::BuildTiles<S, W>, schedule::OnWorkers<0>, schedule::Split<4>,
                        schedule::Ring<3>>,
        schedule::Stage<primitives::convolution_fp16::Multiply<S, W>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<primitives::convolution_fp16::WriteTiles<S, W>, schedule::OnWorkers<1>>>>;

// The convolution of `input` into the output grid (output_rows x output_columns pixels): per run of column blocks every
// strip.
template <class S, class W>
runtime::Status run(runtime::Session & session, const Pixels & input, int output_rows, int output_columns,
                    const uint8_t * stream, const typename W::Arguments & out) {
    if (input.stride != S::kChannels) return std::unexpected(runtime::Error::kBadParameter);
    const int segments = (output_columns + 31) / 32;
    const int units = S::kFlat ? (output_rows * output_columns + 32 * S::kRows - 1) / (32 * S::kRows)
                               : (output_rows + S::kRows - 1) / S::kRows * segments;
    for (int first_block = 0; first_block < S::kColumns / 32; first_block += S::kRunBlocks) {
        const int blocks =
            S::kColumns / 32 - first_block < S::kRunBlocks ? S::kColumns / 32 - first_block : S::kRunBlocks;
        const primitives::convolution_fp16::Run<S, W> r{input,  output_rows, output_columns, segments,
                                                        stream, out,         first_block,    blocks};
        if (const runtime::Status status = Schedule<S, W>::run(session, r, units); !status) return status;
    }
    return {};
}

}  // namespace benzene::kernels::convolution_fp16
