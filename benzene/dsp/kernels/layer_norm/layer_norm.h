#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::kernels::layer_norm {

constexpr int kMaximumChannels = 1024;

// Rows of fp32 values (128-byte aligned, stride a multiple of 32 values) or fp16 values (stride a multiple of 32
// values: rows at 64-byte boundaries, read in whole vectors up to 64 bytes past a row).
struct Rows {
    const float * f32 = nullptr;
    const _Float16 * f16 = nullptr;
    int stride = 0;
};

struct Arguments {
    int rows = 0;
    int channels = 0;  // C, a multiple of 32, at most kMaximumChannels
    // Row r's values: x = input[r] + addend_scale * addend[r] (addend optional), summed in fp32.
    Rows input{};
    Rows addend{};
    float addend_scale = 1.0f;
    float * sum = nullptr;  // optional: x as fp32 rows (sum_stride values apart; it may be input.f32)
    int sum_stride = 0;
    _Float16 * sum_f16 = nullptr;  // optional: x as fp16 rows
    int sum_f16_stride = 0;
    // y = (x - mean) / sqrt(variance + epsilon) * gamma + beta (mean and variance over the row in fp32, two passes),
    // then GELU (erf) with gelu.
    const float * gamma = nullptr;
    const float * beta = nullptr;
    float epsilon = 1e-5f;
    bool gelu = false;
    // The outputs (each optional): y as fp32 rows (may overwrite the input); y as fp16 rows into row output_map[r]
    // (no map: r; -1: no row); y + positions[r] (fp32 rows of positions_stride values) as fp16 rows.
    float * f32 = nullptr;
    int f32_stride = 0;
    _Float16 * f16 = nullptr;
    int f16_stride = 0;
    const int * output_map = nullptr;
    _Float16 * f16_with_positions = nullptr;
    const float * positions = nullptr;
    int positions_stride = 0;
};

// LayerNorm over the channels of every row (HVX, fp32 arithmetic).
runtime::Status run(runtime::Session & session, const Arguments & arguments);

}  // namespace benzene::kernels::layer_norm
