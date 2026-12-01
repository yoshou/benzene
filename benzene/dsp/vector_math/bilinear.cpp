#include "dsp/vector_math/bilinear.h"

#include <cmath>

namespace benzene::vector_math {

// One fp32 operation per statement (no fused multiply-add), rounded as in device_model.bilinear_taps.
void bilinear_taps(int inputs, int outputs, BilinearTap * taps) {
    const float scale = static_cast<float>(inputs) / static_cast<float>(outputs);

    for (int i = 0; i < outputs; i++) {
        float source = static_cast<float>(i) + 0.5f;
        source = source * scale;
        source = source - 0.5f;
        if (source < 0.0f) source = 0.0f;

        const float floor_source = floorf(source);
        const int i0 = static_cast<int>(floor_source);
        const float l1 = source - floor_source;
        const float l0 = 1.0f - l1;
        taps[i] = {i0, i0 + 1 < inputs ? i0 + 1 : inputs - 1, l0, l1};
    }
}

}  // namespace benzene::vector_math
