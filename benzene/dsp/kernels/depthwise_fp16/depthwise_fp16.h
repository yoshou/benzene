#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::kernels::depthwise_fp16 {

// - Input: fp16 rows [height * width][channels] (raster order, 128-byte aligned, channels a multiple of 64), zero
//   padding of kernel / 2 pixels on each side; stride 1.
// - Weights: fp32 [kernel * kernel][channels] (tap ky * kernel + kx), biases fp32 [channels].
// - Output: fp16 rows of the same size, bias + sum_t w[t][c] x[t][c] accumulated in fp32 and rounded once.
struct Arguments {
    const _Float16 * input = nullptr;
    int height = 0;
    int width = 0;
    int channels = 0;
    int kernel = 0;  // odd
    const float * weights = nullptr;
    const float * biases = nullptr;
    _Float16 * output = nullptr;
};

// The depthwise convolution above (HVX).
runtime::Status run(runtime::Session & session, const Arguments & arguments);

}  // namespace benzene::kernels::depthwise_fp16
