#pragma once

#include "dsp/vector/vector.h"

namespace benzene::models::lightglue {

// LayerNorm (2D, eps 1e-5) and exact GELU of kLines lines of a row block (2 kLines rows), from FFN1's output tiles to
// the same lines of FFN2's activation tiles, lines from valid_lines on as zeros; pairs: a row's tile pairs (2D / 64).
// Its own translation unit, compiled without LTO: the loops keep the schedule this file alone determines.
template <int kLines>
void layer_norm_gelu_lines(int pairs, const vector::Vector<_Float16> * __restrict outputs,
                           vector::Vector<_Float16> * __restrict activations,
                           vector::Vector<float> * __restrict statistics, vector::Vector<float> * __restrict rows,
                           const vector::Vector<float> * __restrict gamma_beta, int valid_lines);

extern template void layer_norm_gelu_lines<4>(int, const vector::Vector<_Float16> *, vector::Vector<_Float16> *,
                                              vector::Vector<float> *, vector::Vector<float> *,
                                              const vector::Vector<float> *, int);
extern template void layer_norm_gelu_lines<2>(int, const vector::Vector<_Float16> *, vector::Vector<_Float16> *,
                                              vector::Vector<float> *, vector::Vector<float> *,
                                              const vector::Vector<float> *, int);
extern template void layer_norm_gelu_lines<1>(int, const vector::Vector<_Float16> *, vector::Vector<_Float16> *,
                                              vector::Vector<float> *, vector::Vector<float> *,
                                              const vector::Vector<float> *, int);

}  // namespace benzene::models::lightglue
