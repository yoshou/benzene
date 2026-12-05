#include "dsp/models/modules/vision_transformer.h"

#include <array>

#include "dsp/scalar/constexpr_math.h"

namespace benzene::models::vision_transformer {
namespace {

consteval std::array<float, kRopeTablePositions * kRopeTableValues> rope_table() {
    std::array<float, kRopeTablePositions * kRopeTableValues> table{};
    for (int i = 0; i < 16; i++) {
        const float frequency = 1.0f / static_cast<float>(scalar::pow(100.0, static_cast<float>(2 * i) / 32.0f));
        for (int position = 0; position < kRopeTablePositions; position++) {
            const float angle = static_cast<float>(position) * frequency;
            const scalar::SineCosine rotation = scalar::sine_cosine(angle);
            float * cosines = table.data() + static_cast<size_t>(position) * kRopeTableValues;
            float * sines = cosines + 32;
            cosines[i] = static_cast<float>(rotation.cosine);
            cosines[i + 16] = cosines[i];
            sines[i] = -static_cast<float>(rotation.sine);
            sines[i + 16] = static_cast<float>(rotation.sine);
        }
    }
    return table;
}

}

alignas(128) constexpr std::array<float, kRopeTablePositions * kRopeTableValues> kRopeTable = rope_table();

}
