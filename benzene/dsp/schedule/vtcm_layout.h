#pragma once

#include <array>
#include <cstddef>

namespace benzene::schedule {

constexpr size_t kVtcmBytes = size_t{8} << 20;

// Regions back to back from the start of VTCM, each at a kAlignment-byte boundary.
template <size_t kAlignment, auto kSizes>
struct VtcmLayout {
    static_assert(kAlignment != 0 && (kAlignment & (kAlignment - 1)) == 0, "a power of two");

    static constexpr auto kOffsets = [] {
        std::array<size_t, kSizes.size()> offsets{};
        size_t offset = 0;
        for (size_t region = 0; region < kSizes.size(); region++) {
            offsets[region] = offset;
            offset = (offset + kSizes[region] + kAlignment - 1) & ~(kAlignment - 1);
        }
        return offsets;
    }();

    static constexpr size_t kTotal = kSizes.size() == 0 ? 0 : kOffsets[kSizes.size() - 1] + kSizes[kSizes.size() - 1];
    static_assert(kTotal <= kVtcmBytes, "the regions do not fit VTCM");
};

}  // namespace benzene::schedule
