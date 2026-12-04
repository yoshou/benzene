#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::depthwise_int8 {

using vector::Vector;
using vector::VectorPair;

struct Filter {
    static constexpr int kTaps = 25;
    const int8_t * weights;
    const int32_t * initial;
    const float * multipliers;
    const float * biases;
    const uint8_t * padding;
};

template <int kChannelsValue>
struct Shape {
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kChunks = kChannels / 32;
    static_assert(kChannels == 32 || kChannels == 64 || kChannels % 128 == 0);
};

template <class L, class A>
concept Layout = std::derived_from<L, Shape<L::kChannels>> && requires(const A & a) {
    { L::filter(a) } -> std::convertible_to<const Filter &>;
    { L::input(a) } -> std::convertible_to<const uint8_t *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::input_stride(a) } -> std::convertible_to<int>;
    { L::out(a) } -> std::convertible_to<uint8_t *>;
};

template <int kChannels>
struct PackedFilter {
    static constexpr int kChunks = kChannels / 32;
    alignas(128) int8_t weights[kChunks][4][2][5][128];
    alignas(128) int32_t initial[kChunks][32];
    alignas(128) float multipliers[kChunks][32];
    alignas(128) float biases[kChunks][32];
    alignas(128) uint8_t padding[kChunks][128];
    alignas(128) uint8_t padding_row[kChannels >= 128 ? kChannels : 128];
};

template <int kChannels>
struct PackedFilterRegion : schedule::Region<PackedFilter<kChannels>, 1> {};

template <int kChannels>
void pack(const Filter & filter, PackedFilter<kChannels> * p) {
    for (int k = 0; k < PackedFilter<kChannels>::kChunks; k++) {
        alignas(128) int8_t taps[Filter::kTaps * 32 + 128] = {};
        for (int tap = 0; tap < Filter::kTaps; tap++)
            memcpy(taps + 32 * tap, filter.weights + tap * kChannels + 32 * k, 32);
        for (int j = 0; j < 4; j++) {
            for (int group = 0; group < 2; group++) {
                for (int kx = 0; kx < 5; kx++) {
                    Vector<int8_t> rows[4];
                    for (int r = 0; r < 4; r++) {
                        const int dy = group == 0 ? r - j : r + 4 - j;
                        rows[r] = dy >= 0 && dy <= 4 ? vector::load_unaligned(taps + 32 * (5 * dy + kx))
                                                     : Vector<int8_t>::zero();
                    }
                    Vector<int8_t> words[4];
                    vector::interleave_four(rows[0], rows[1], rows[2], rows[3], words);
                    vector::store(p->weights[k][j][group][kx], words[0]);
                }
            }
        }
        for (int i = 0; i < 32; i++) {
            p->initial[k][i] = filter.initial[32 * k + i];
            p->multipliers[k][i] = filter.multipliers[32 * k + i];
            p->biases[k][i] = filter.biases[32 * k + i];
            for (int r = 0; r < 4; r++) p->padding[k][4 * i + r] = filter.padding[32 * k + i];
        }
    }
    for (int i = 0; i < (kChannels >= 128 ? kChannels : 128); i++) {
        p->padding_row[i] = filter.padding[kChannels >= 128 ? i : i % kChannels];
    }
}

template <class A, Layout<A> L>
struct Convolution {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kSpanPixels = L::kChannels >= 128 ? 1 : 128 / L::kChannels;
    static constexpr int kSpanGroups = L::kChannels >= 128 ? L::kChannels / 128 : 1;
    struct BandMemory {
        size_t group_bytes;
        size_t row_bytes;
        size_t scratch_bytes;
        size_t bytes() const { return 2 * group_bytes + 8 * row_bytes + scratch_bytes; }
    };
    struct BandSlots : schedule::Staging<uint8_t> {
        static constexpr int kSlots = 3;
        static size_t slot_bytes(const A & a) {
            return (band_memory(L::width(a)).bytes() + kSlots * 128 - 1) / (kSlots * 128) * 128;
        }
        static size_t count(const A & a) { return kSlots * slot_bytes(a); }
    };

    static void run(const A & a, schedule::Unit unit, schedule::HeldIn<PackedFilterRegion<L::kChannels>> packed,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<BandSlots> slots) {
        const int blocks = (L::height(a) + 3) / 4;
        const int band = unit.index;
        const int first = blocks * band / bands(a);
        const int end = blocks * (band + 1) / bands(a);
        if (first >= end) return;
        const PackedFilter<L::kChannels> & p = *packed.data;
        const BandMemory m = band_memory(L::width(a));
        schedule::Lane lane(*lane_ring.data, slots, a, runtime::DmaBypass::kDestination);
        runtime::DmaRing & ring = lane.ring();
        uint8_t * memory = lane.slot(0);
        Vector<uint8_t> * groups[2] = {vector::vectors(memory), vector::vectors(memory + m.group_bytes)};
        uint8_t * stagings[2] = {memory + 2 * m.group_bytes, memory + 2 * m.group_bytes + 4 * m.row_bytes};
        Vector<uint8_t> * scratch = vector::vectors(memory + 2 * m.group_bytes + 8 * m.row_bytes);

        for (int i = stage(a, ring, stagings[0], m.row_bytes, 4 * first - 2); i > 0; i--) ring.pop();
        build(a, p, stagings[0], m.row_bytes, 4 * first - 2, groups[0]);
        int queued = stage(a, ring, stagings[1], m.row_bytes, 4 * first + 2);
        int next = 1;
        for (int block = first; block < end; block++) {
            const int y0 = 4 * block;
            const int b = (block - first + 1) % 2;
            for (; queued > 0; queued--) ring.pop();
            build(a, p, stagings[next], m.row_bytes, y0 + 2, groups[b]);
            next = 1 - next;
            if (block + 1 < end) queued = stage(a, ring, stagings[next], m.row_bytes, y0 + 6);
            for (int j = 0; j < 4 && y0 + j < L::height(a); j++)
                convolve_row(a, p, groups[1 - b], groups[b], y0 + j, j, scratch);
        }
    }

    static int bands(const A & a) {
        const int blocks = (L::height(a) + 3) / 4;
        return blocks < schedule::kLanes ? blocks : schedule::kLanes;
    }

    static inline BandMemory band_memory(int width) {
        constexpr int kMaximumRowBytes = 72 << 10;
        const size_t scratch = static_cast<size_t>(L::kChunks) * ((width + 3) / 4) * vector::kVectorBytes;
        return {static_cast<size_t>(width + 8) * L::kChunks * vector::kVectorBytes,
                (static_cast<size_t>(width) * L::kChannels + vector::kVectorBytes - 1) / vector::kVectorBytes *
                    vector::kVectorBytes,
                scratch > kMaximumRowBytes ? scratch : static_cast<size_t>(kMaximumRowBytes)};
    }

    static int stage(const A & a, runtime::DmaRing & ring, uint8_t * staging, size_t row_bytes, int first_row) {
        int pushed = 0;
        for (int r = 0; r < 4; r++) {
            const int row = first_row + r;
            if (row < 0 || row >= L::height(a)) continue;
            const uint8_t * source = L::input(a) + static_cast<size_t>(row) * L::width(a) * L::input_stride(a);
            uint8_t * destination = staging + static_cast<size_t>(r) * row_bytes;
            if (L::input_stride(a) == L::kChannels) {
                ring.push_contiguous(destination, source, static_cast<uint32_t>(L::width(a)) * L::kChannels);
            } else {
                ring.push(destination, source, L::kChannels, static_cast<uint32_t>(L::width(a)), L::kChannels,
                          static_cast<uint32_t>(L::input_stride(a)));
            }
            pushed++;
        }
        return pushed;
    }

    static void build(const A & a, const PackedFilter<L::kChannels> & p, const uint8_t * staging, size_t row_bytes,
                      int first_row, Vector<uint8_t> * group) {
        const int width = L::width(a);
        const uint8_t * rows[4];
        size_t steps[4];
        for (int r = 0; r < 4; r++) {
            const int row = first_row + r;
            const bool inside = row >= 0 && row < L::height(a);
            rows[r] = inside ? staging + static_cast<size_t>(r) * row_bytes : p.padding_row;
            steps[r] = inside ? static_cast<size_t>(L::kChannels) * kSpanPixels : 0;
        }
        const int full = width / kSpanPixels;
        for (int span = 0; span < full; span++) {
#pragma clang loop unroll(full)
            for (int g = 0; g < kSpanGroups; g++) {
                Vector<uint8_t> v[4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) v[r] = vector::load_unaligned(rows[r] + span * steps[r] + 128 * g);
                vector::interleave_four(v[0], v[1], v[2], v[3],
                                        group + static_cast<size_t>(span * kSpanPixels + 2) * L::kChunks + 4 * g);
            }
        }
        if (full * kSpanPixels < width) {
            const int x = full * kSpanPixels;
            Vector<uint8_t> v[4];
            for (int r = 0; r < 4; r++) {
                alignas(128) uint8_t bytes[128];
                memcpy(bytes, p.padding_row, 128);
                if (steps[r] != 0)
                    memcpy(bytes, rows[r] + static_cast<size_t>(x) * L::kChannels,
                           static_cast<size_t>(width - x) * L::kChannels);
                v[r] = vector::load<uint8_t>(bytes);
            }
            vector::interleave_four(v[0], v[1], v[2], v[3], group + static_cast<size_t>(x + 2) * L::kChunks);
        }
        for (int k = 0; k < L::kChunks; k++) {
            const Vector<uint8_t> padding = vector::load(p.padding[k]);
            for (int x = -2; x < 0; x++) group[static_cast<size_t>(x + 2) * L::kChunks + k] = padding;
            for (int x = width; x < width + 6; x++) group[static_cast<size_t>(x + 2) * L::kChunks + k] = padding;
        }
    }

    [[gnu::always_inline]] static void four_sums(const Vector<uint8_t> * __restrict a,
                                                 const Vector<uint8_t> * __restrict b, int x, int k,
                                                 const Vector<int8_t> (&wa)[5], const Vector<int8_t> (&wb)[5],
                                                 Vector<int32_t> initial, Vector<int32_t> (&sums)[4]) {
#pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) sums[t] = initial;
#pragma clang loop unroll(full)
        for (int s = 0; s < 8; s++) {
            const size_t unit = static_cast<size_t>(x + s) * L::kChunks + k;
            const Vector<uint8_t> from_a = a[unit];
            const Vector<uint8_t> from_b = b[unit];
#pragma clang loop unroll(full)
            for (int t = 0; t < 4; t++) {
                if (s - t < 0 || s - t > 4) continue;
                sums[t] = vector::dot_product_accumulate(sums[t], from_a, wa[s - t]);
                sums[t] = vector::dot_product_accumulate(sums[t], from_b, wb[s - t]);
            }
        }
    }

    [[gnu::always_inline]] static Vector<uint8_t> four_codes(const Vector<int32_t> (&sums)[4],
                                                             Vector<float> multipliers, Vector<float> biases) {
        const Vector<float> ceiling = Vector<float>::splat(255.5f);
        Vector<int32_t> words[4];
#pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) {
            const Vector<float> y = min(max(to_float(sums[t]) * multipliers + biases, Vector<float>::zero()), ceiling);
            words[t] = truncate_to_int32(y);
        }
        return vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(words[3], words[2]),
                                                vector::pack_to_int16_saturating(words[1], words[0]));
    }

    template <class Write>
    [[gnu::always_inline]] static void spans_of(const Vector<uint8_t> * __restrict a,
                                                const Vector<uint8_t> * __restrict b, int spans, int k,
                                                const Vector<int8_t> (&wa)[5], const Vector<int8_t> (&wb)[5],
                                                Vector<int32_t> initial, Vector<float> multipliers,
                                                Vector<float> biases, Write write) {
        if (spans <= 0) return;
        Vector<int32_t> even[4];
        Vector<int32_t> odd[4];
        four_sums(a, b, 0, k, wa, wb, initial, even);
        int s = 1;
        for (; s + 1 < spans; s += 2) {
            four_sums(a, b, 4 * s, k, wa, wb, initial, odd);
            write(s - 1, four_codes(even, multipliers, biases));
            four_sums(a, b, 4 * s + 4, k, wa, wb, initial, even);
            write(s, four_codes(odd, multipliers, biases));
        }
        if (s < spans) {
            four_sums(a, b, 4 * s, k, wa, wb, initial, odd);
            write(s - 1, four_codes(even, multipliers, biases));
            write(s, four_codes(odd, multipliers, biases));
        } else {
            write(s - 1, four_codes(even, multipliers, biases));
        }
    }

    static void convolve_row(const A & a, const PackedFilter<L::kChannels> & p, const Vector<uint8_t> * group_a,
                             const Vector<uint8_t> * group_b, int y, int j, Vector<uint8_t> * scratch) {
        const int width = L::width(a);
        const int spans = (width + 3) / 4;
        uint8_t * out = L::out(a) + static_cast<size_t>(y) * width * L::kChannels;
        for (int k = 0; k < L::kChunks; k++) {
            Vector<int8_t> wa[5];
            Vector<int8_t> wb[5];
            for (int kx = 0; kx < 5; kx++) {
                wa[kx] = vector::load(p.weights[k][j][0][kx]);
                wb[kx] = vector::load(p.weights[k][j][1][kx]);
            }
            const Vector<int32_t> initial = vector::load(p.initial[k]);
            const Vector<float> multipliers = vector::load(p.multipliers[k]);
            const Vector<float> biases = vector::load(p.biases[k]);
            if constexpr (L::kChunks == 1) {
                const int full = width / 4;
                if (reinterpret_cast<uintptr_t>(out) % 128 == 0) {
                    spans_of(group_a, group_b, full, k, wa, wb, initial, multipliers, biases,
                             [out](int s, Vector<uint8_t> codes) __attribute__((always_inline)) {
                                 vector::store(out + static_cast<size_t>(4 * s) * L::kChannels, codes);
                             });
                } else {
                    spans_of(group_a, group_b, full, k, wa, wb, initial, multipliers, biases,
                             [out](int s, Vector<uint8_t> codes) __attribute__((always_inline)) {
                                 vector::store_unaligned(out + static_cast<size_t>(4 * s) * L::kChannels, codes);
                             });
                }
                if (full < spans) {
                    Vector<int32_t> sums[4];
                    four_sums(group_a, group_b, 4 * full, k, wa, wb, initial, sums);
                    alignas(128) uint8_t bytes[128];
                    vector::store(bytes, four_codes(sums, multipliers, biases));
                    memcpy(out + static_cast<size_t>(4 * full) * L::kChannels, bytes,
                           static_cast<size_t>(width - 4 * full) * L::kChannels);
                }
            } else {
                Vector<uint8_t> * chunk = scratch + static_cast<size_t>(k) * spans;
                spans_of(group_a, group_b, spans, k, wa, wb, initial, multipliers, biases,
                         [chunk](int s, Vector<uint8_t> codes) __attribute__((always_inline)) { chunk[s] = codes; });
            }
        }
        if constexpr (L::kChunks > 1) write_pixels(scratch, spans, width, out);
    }

    static void write_pixels(const Vector<uint8_t> * scratch, int spans, int width, uint8_t * out) {
        for (int s = 0; s < spans; s++) {
            const int x = 4 * s;
            if constexpr (L::kChunks == 2) {
                const VectorPair<uint8_t> pixels = vector::interleave_chunks<32>(scratch[spans + s], scratch[s]);
                const Vector<uint8_t> halves[2] = {pixels.low(), pixels.high()};
                for (int h = 0; h < 2; h++) {
                    if (x + 2 * h + 2 <= width) {
                        vector::store_unaligned(out + static_cast<size_t>(x + 2 * h) * L::kChannels, halves[h]);
                    } else if (x + 2 * h < width) {
                        alignas(128) uint8_t bytes[128];
                        vector::store(bytes, halves[h]);
                        memcpy(out + static_cast<size_t>(x + 2 * h) * L::kChannels, bytes, L::kChannels);
                    }
                }
            } else {
                for (int k = 0; k < L::kChunks; k += 4) {
                    const VectorPair<uint8_t> ab = vector::interleave_chunks<32>(
                        scratch[static_cast<size_t>(k + 1) * spans + s], scratch[static_cast<size_t>(k) * spans + s]);
                    const VectorPair<uint8_t> cd =
                        vector::interleave_chunks<32>(scratch[static_cast<size_t>(k + 3) * spans + s],
                                                      scratch[static_cast<size_t>(k + 2) * spans + s]);
                    const VectorPair<uint8_t> low = vector::interleave_chunks<64>(cd.low(), ab.low());
                    const VectorPair<uint8_t> high = vector::interleave_chunks<64>(cd.high(), ab.high());
                    const Vector<uint8_t> pixels[4] = {low.low(), low.high(), high.low(), high.high()};
                    for (int t = 0; t < 4 && x + t < width; t++) {
                        vector::store_unaligned(out + static_cast<size_t>(x + t) * L::kChannels + 32 * k, pixels[t]);
                    }
                }
            }
        }
    }
};

}
