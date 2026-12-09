#pragma once

namespace benzene::scalar {

struct BilinearTap {
    int i0;
    int i1;
    float l0;
    float l1;
};

inline BilinearTap bilinear_tap_scale(int i, int inputs, float scale) {
    float source = (static_cast<float>(i) + 0.5f) * scale - 0.5f;
    if (source < 0.0f) source = 0.0f;
    const int i0 = static_cast<int>(source);
    const float l1 = source - static_cast<float>(i0);
    return {i0, i0 + 1 < inputs ? i0 + 1 : inputs - 1, 1.0f - l1, l1};
}

inline BilinearTap bilinear_tap(int i, int inputs, int outputs) {
    return bilinear_tap_scale(i, inputs, static_cast<float>(inputs) / static_cast<float>(outputs));
}

inline BilinearTap bilinear_tap_aligned(int i, int inputs, int outputs) {
    const float scale = outputs > 1 ? static_cast<float>(inputs - 1) / static_cast<float>(outputs - 1) : 0.0f;
    const float position = scale * static_cast<float>(i);
    const int i0 = static_cast<int>(position);
    const float l1 = position - static_cast<float>(i0);
    return {i0, i0 + 1 < inputs ? i0 + 1 : i0, 1.0f - l1, l1};
}

void bilinear_taps(int inputs, int outputs, BilinearTap * taps);

}
