#pragma once

// The taps of a bilinear resampling along one axis (align_corners False), as the models' device_model.bilinear_taps.
namespace benzene::vector_math {

// One output index of device_model.bilinear_taps: the input indices i0, i1 and their weights l0, l1.
struct BilinearTap {
    int i0;
    int i1;
    float l0;
    float l1;
};

// The taps of `outputs` indices from `inputs` (align_corners False, one fp32 operation per statement as the models'
// device_model.bilinear_taps).
void bilinear_taps(int inputs, int outputs, BilinearTap * taps);

}  // namespace benzene::vector_math
