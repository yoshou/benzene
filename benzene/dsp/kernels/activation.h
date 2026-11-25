#pragma once

#include <cstdint>

namespace benzene::kernels {

// The activation of a GEMM's output stage (gemm_fp16, gemm_w8a8: each kernel names the ones its output forms take).
enum class Activation : uint8_t {
    kNone,
    kRelu,         // max(x, 0)
    kReluSquared,  // max(x, 0)^2
    kGeluTanh,     // GELU, tanh approximation
    kGeluErf,      // GELU (erf)
};

}  // namespace benzene::kernels
