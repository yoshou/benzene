#pragma once

#include <cstdint>

#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::kernels::gated_delta_rule {

constexpr int kMaximumKeyDimensions = 128;
constexpr int kMaximumValueDimensions = 128;

// The gated delta rule of Gated DeltaNet and Kimi Delta Attention, token after token, per head h with its state
// S [K][V] (fp32 throughout):
//   S <- Diag(decay_t) S                       (decay per key dimension (KDA) or one per head (GDN))
//   S <- S + k_t (beta_t (v_t - S^T k_t))^T
//   o_t = S^T q_t
// The decays are the factors exp(g_t), not their logs: the recurrence itself never exponentiates, and a decay that
// underflows to 0 clears the state as the factor would.
struct Arguments {
    int tokens = 0;
    int heads = 0;
    int key_dimensions = 0;    // K, a multiple of 32, at most kMaximumKeyDimensions
    int value_dimensions = 0;  // V, a multiple of 32, at most kMaximumValueDimensions
    // Element (token t, head h, dimension d) of q, k, decay at t * token_stride + h * key_head_stride + d, of v and o
    // at t * token_stride + h * value_head_stride + d (fp32; v and o rows 128-byte aligned).
    int token_stride = 0;
    int key_head_stride = 0;
    int value_head_stride = 0;
    const float * q = nullptr;  // as the output reads it (L2-normalized and scaled by the caller)
    const float * k = nullptr;
    const float * v = nullptr;
    // [t][h][K] at the q / k offsets, or with decay_per_head [t * heads + h]
    const float * decay = nullptr;
    bool decay_per_head = false;
    const float * beta = nullptr;  // [t * heads + h]
    float * state = nullptr;       // [h][K][V], 128-byte aligned: read at the start, the final state written back
    float * o = nullptr;
};

// The heads run in parallel on the HVX threads, each with its state in VTCM.
runtime::Status run(runtime::Session & session, const Arguments & arguments);

}  // namespace benzene::kernels::gated_delta_rule
