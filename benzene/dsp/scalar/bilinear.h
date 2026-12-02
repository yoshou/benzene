#pragma once

namespace benzene::scalar {

struct BilinearTap {
    int i0;
    int i1;
    float l0;
    float l1;
};

void bilinear_taps(int inputs, int outputs, BilinearTap * taps);

}
