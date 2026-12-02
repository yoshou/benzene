#pragma once

#include "dsp/vector/vector.h"

namespace benzene::models::lightglue {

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

}
