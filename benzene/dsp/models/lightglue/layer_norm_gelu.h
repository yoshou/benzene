#pragma once

#include "dsp/hvx/vector.h"

namespace benzene::models::lightglue {

// LayerNorm (2D, eps 1e-5) and exact GELU of kLines lines of a row block (2 kLines rows), from FFN1's output tiles to
// the same lines of FFN2's activation tiles, lines from valid_lines on as zeros; pairs: a row's tile pairs (2D / 64).
// Its own translation unit, compiled without LTO: the loops keep the schedule this file alone determines.
template <int kLines>
void layer_norm_gelu_lines(int pairs, const hvx::Vector<_Float16> * __restrict outputs,
                           hvx::Vector<_Float16> * __restrict activations, hvx::Vector<float> * __restrict statistics,
                           hvx::Vector<float> * __restrict rows, const hvx::Vector<float> * __restrict gamma_beta,
                           int valid_lines);

extern template void layer_norm_gelu_lines<4>(int, const hvx::Vector<_Float16> *, hvx::Vector<_Float16> *,
                                              hvx::Vector<float> *, hvx::Vector<float> *, const hvx::Vector<float> *,
                                              int);
extern template void layer_norm_gelu_lines<2>(int, const hvx::Vector<_Float16> *, hvx::Vector<_Float16> *,
                                              hvx::Vector<float> *, hvx::Vector<float> *, const hvx::Vector<float> *,
                                              int);
extern template void layer_norm_gelu_lines<1>(int, const hvx::Vector<_Float16> *, hvx::Vector<_Float16> *,
                                              hvx::Vector<float> *, hvx::Vector<float> *, const hvx::Vector<float> *,
                                              int);

}  // namespace benzene::models::lightglue
