#pragma once

#include <cstddef>
#include <cstdint>

namespace benzene::schedule {

struct AxisWindow {
    int extent;
    int offset = 0;
    int left = 0;
    int right = 0;

    static constexpr AxisWindow at(int extent, int first, int step, int halo) {
        const int left = first < halo ? first : halo;
        const int remaining = extent - first;
        const int tail = remaining > step ? remaining - step : 0;
        return {extent, first - left, left, tail < halo ? tail : halo};
    }

    constexpr int size(int step) const {
        const int remaining = extent - offset - left;
        return left + (remaining < step ? remaining : step) + right;
    }
};

struct Partition {
    int step;
    size_t peak;
};

template <class Policy, class A, class Bytes>
constexpr Partition partition(const A & a, size_t budget, Bytes bytes) {
    const size_t whole = bytes(a);
    if (whole == SIZE_MAX) return {0, whole};
    if constexpr (requires { Policy::kWindowQuantum; }) {
        if (whole > budget) {
            constexpr int q = Policy::kWindowQuantum;
            static_assert(q > 0);
            const int extent = Policy::extent(a);
            if (extent <= 0) return {0, SIZE_MAX};
            for (int step = (extent - 1) / q * q; step >= q; step -= q) {
                size_t peak = 0;
                for (int first = 0; first < extent;) {
                    const size_t need = bytes(Policy::window(a, first, step));
                    if (need == SIZE_MAX) return {0, need};
                    if (need > peak) peak = need;
                    if (peak > budget || extent - first <= step) break;
                    first += step;
                }
                if (peak <= budget) return {step, peak};
            }
        }
    }
    return {0, whole};
}

struct TileWindow {
    int halo;
    int row_mask;
    int tiles;

    template <int kTileUnits, int kBatch = 1>
    static constexpr TileWindow raster(int height, int stride, int radius, int depth) {
        static_assert(kTileUnits > 0 && (kTileUnits & (kTileUnits - 1)) == 0);
        static_assert(kBatch > 0 && (kBatch & (kBatch - 1)) == 0);
        if (height <= 0 || stride <= 0) return {};
        const int halo = (radius + kTileUnits - 1) / kTileUnits;
        int rows = kTileUnits * kBatch;
        while (rows / kTileUnits * stride < 2 * halo + depth) rows *= 2;
        const int live = height < rows ? height : rows;
        int tiles = (live * stride + kTileUnits - 1) / kTileUnits;
        if constexpr (kBatch > 1) {
            tiles = (tiles + kBatch - 1) / kBatch * kBatch;
        }
        return {halo, rows - 1, tiles};
    }

    constexpr int first(int unit) const { return unit < halo ? 0 : unit - halo; }

    constexpr int end(int unit, int count) const {
        const int end = unit + halo + 1;
        return end < count ? end : count;
    }

    constexpr int released_after(int unit) const { return unit < tiles ? 0 : unit - tiles + halo + 1; }
};

}
