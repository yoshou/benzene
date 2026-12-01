#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/dot_products.h"
#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fetch.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// 5x5 depthwise convolutions (padding 2) of uint8 NHWC maps on HVX: per channel c the exact sum over the taps of
// w[tap][c] (int8) times the input codes (outside the map the padding codes), plus initial[c] (int32), requantized:
// q = trunc(clamp(f32(sum) m[c] + b[c], 0, 255.5)). Output rows go in blocks of four, y0 .. y0 + 3, from the input
// rows in groups of four, A = rows y0 - 2 .. y0 + 1 and B = rows y0 + 2 .. y0 + 5, interleaved in VTCM: per pixel and
// 32 channels a vector of words, byte r of word i the code of row r and channel 32 k + i. Output row y0 + j sums per
// kernel column a vrmpy of A and one of B by the column's weights of phase j (zero at the groups' rows outside the
// row's taps), four pixels of 32 channels at a time.
namespace benzene::kernels::depthwise_int8 {

using hvx::Vector;
using hvx::VectorPair;

constexpr int kTaps = 25;
constexpr int kMaximumRowBytes = 72 << 10;       // an output row's scratch, at least
constexpr size_t kVtcmBudget = size_t{7} << 20;  // a call's VTCM: the bands' slots and the prepared weights

// A layer's parts.
struct Layer {
    const int8_t * weights;  // [kTaps][C]
    const int32_t * initial;
    const float * multipliers;
    const float * biases;
    const uint8_t * padding;  // the padding codes [C]
};

// Per 32-channel chunk: per phase j, group (A, B) and kernel column the weights as the groups' words (byte r: the
// weight of the group's row r); the initial sums, multipliers and biases; the padding codes as the groups' words. A
// row's codes outside the map, from a span's start (128 / kC pixels, or 128 channels of a pixel).
template <int kC>
struct Prepared {
    static constexpr int kChunks = kC / 32;
    alignas(128) int8_t weights[kChunks][4][2][5][128];
    alignas(128) int32_t initial[kChunks][32];
    alignas(128) float multipliers[kChunks][32];
    alignas(128) float biases[kChunks][32];
    alignas(128) uint8_t padding[kChunks][128];
    alignas(128) uint8_t padding_row[kC >= 128 ? kC : 128];
};

template <int kC>
struct Arguments {
    const uint8_t * input;
    int height;
    int width;
    int input_stride;   // bytes from one input pixel to the next (kC for kC < 128)
    uint8_t * output;   // [height][width][kC]
    size_t slot_bytes;  // of a lane's three slots (BandMemory in them)
    int bands;
};

// The layer's prepared weights in VTCM (a frame's region), and a band's VTCM (the thread's lane slots).
template <int kC>
struct PreparedRegion : schedule::Region<Prepared<kC>, 1> {};

template <int kC>
struct BandSlots : schedule::Staging<uint8_t> {
    static size_t count(const Arguments<kC> & a) { return 3 * a.slot_bytes; }
};

template <int kC>
void prepare(const Layer & layer, Prepared<kC> * p) {
    for (int k = 0; k < Prepared<kC>::kChunks; k++) {
        alignas(128) int8_t taps[kTaps * 32 + 128] = {};  // the chunk's weights [tap][32]
        for (int tap = 0; tap < kTaps; tap++) memcpy(taps + 32 * tap, layer.weights + tap * kC + 32 * k, 32);
        for (int j = 0; j < 4; j++) {
            for (int group = 0; group < 2; group++) {
                for (int kx = 0; kx < 5; kx++) {
                    Vector<int8_t> rows[4];
                    for (int r = 0; r < 4; r++) {
                        const int dy = group == 0 ? r - j : r + 4 - j;
                        rows[r] = dy >= 0 && dy <= 4 ? hvx::load_unaligned(taps + 32 * (5 * dy + kx))
                                                     : Vector<int8_t>::zero();
                    }
                    Vector<int8_t> words[4];
                    hvx::interleave_four(rows[0], rows[1], rows[2], rows[3], words);
                    hvx::store(p->weights[k][j][group][kx], words[0]);
                }
            }
        }
        for (int i = 0; i < 32; i++) {
            p->initial[k][i] = layer.initial[32 * k + i];
            p->multipliers[k][i] = layer.multipliers[32 * k + i];
            p->biases[k][i] = layer.biases[32 * k + i];
            for (int r = 0; r < 4; r++) p->padding[k][4 * i + r] = layer.padding[32 * k + i];
        }
    }
    for (int i = 0; i < (kC >= 128 ? kC : 128); i++) p->padding_row[i] = layer.padding[kC >= 128 ? i : i % kC];
}

template <int kC>
constexpr int kChunks = kC / 32;

// The column units of a group: pixels -2 .. width + 5.
inline size_t group_vectors(int width, int chunks) {
    return static_cast<size_t>(width + 8) * chunks;
}

// A band's VTCM, from its lane's slots: two groups, two stagings of four input rows (row_bytes apart), then an output
// row's chunks (by spans of four pixels) before they become pixels: kMaximumRowBytes, or a wider row's.
struct BandMemory {
    size_t group_bytes;
    size_t row_bytes;
    size_t scratch_bytes;
    size_t bytes() const { return 2 * group_bytes + 8 * row_bytes + scratch_bytes; }
};

template <int kC>
inline BandMemory band_memory(int width) {
    const size_t scratch = static_cast<size_t>(kChunks<kC>) * ((width + 3) / 4) * hvx::kVectorBytes;
    return {group_vectors(width, kChunks<kC>) * hvx::kVectorBytes,
            (static_cast<size_t>(width) * kC + hvx::kVectorBytes - 1) / hvx::kVectorBytes * hvx::kVectorBytes,
            scratch > kMaximumRowBytes ? scratch : static_cast<size_t>(kMaximumRowBytes)};
}

// Per unit a band of blocks, in order: a block's group B (rows y0 + 2 .. y0 + 5) is the next block's group A, so a
// group is built once (the band's first A besides); its input rows come into a staging by the lane's DMA (through
// L2) while the block before is convolved.
template <int kC>
struct Band {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kSpanPixels = kC >= 128 ? 1 : 128 / kC;
    static constexpr int kSpanGroups = kC >= 128 ? kC / 128 : 1;

    // Rows first_row .. + 3 of the map (those inside it) into the staging; the transfers pushed.
    static int stage(const Arguments<kC> & a, runtime::DmaRing & ring, uint8_t * staging, size_t row_bytes,
                     int first_row) {
        int pushed = 0;
        for (int r = 0; r < 4; r++) {
            const int row = first_row + r;
            if (row < 0 || row >= a.height) continue;
            const uint8_t * source = a.input + static_cast<size_t>(row) * a.width * a.input_stride;
            uint8_t * destination = staging + static_cast<size_t>(r) * row_bytes;
            if (a.input_stride == kC) {
                ring.push_contiguous(destination, source, static_cast<uint32_t>(a.width) * kC);
            } else {
                ring.push(destination, source, kC, static_cast<uint32_t>(a.width), kC,
                          static_cast<uint32_t>(a.input_stride));
            }
            pushed++;
        }
        return pushed;
    }

    // The group of rows first_row .. + 3 from the staging (a row outside the map: the padding codes).
    static void build(const Arguments<kC> & a, const Prepared<kC> & p, const uint8_t * staging, size_t row_bytes,
                      int first_row, Vector<uint8_t> * group) {
        const int width = a.width;
        const uint8_t * rows[4];
        size_t steps[4];
        for (int r = 0; r < 4; r++) {
            const int row = first_row + r;
            const bool inside = row >= 0 && row < a.height;
            rows[r] = inside ? staging + static_cast<size_t>(r) * row_bytes : p.padding_row;
            steps[r] = inside ? static_cast<size_t>(kC) * kSpanPixels : 0;
        }
        const int full = width / kSpanPixels;
        for (int span = 0; span < full; span++) {
#pragma clang loop unroll(full)
            for (int g = 0; g < kSpanGroups; g++) {
                Vector<uint8_t> v[4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) v[r] = hvx::load_unaligned(rows[r] + span * steps[r] + 128 * g);
                hvx::interleave_four(v[0], v[1], v[2], v[3],
                                     group + static_cast<size_t>(span * kSpanPixels + 2) * kChunks<kC> + 4 * g);
            }
        }
        if (full * kSpanPixels < width) {  // a short last span: its pixels, then padding codes
            const int x = full * kSpanPixels;
            Vector<uint8_t> v[4];
            for (int r = 0; r < 4; r++) {
                alignas(128) uint8_t bytes[128];
                memcpy(bytes, p.padding_row, 128);
                if (steps[r] != 0)
                    memcpy(bytes, rows[r] + static_cast<size_t>(x) * kC, static_cast<size_t>(width - x) * kC);
                v[r] = hvx::load<uint8_t>(bytes);
            }
            hvx::interleave_four(v[0], v[1], v[2], v[3], group + static_cast<size_t>(x + 2) * kChunks<kC>);
        }
        for (int k = 0; k < kChunks<kC>; k++) {
            const Vector<uint8_t> padding = hvx::load(p.padding[k]);
            for (int x = -2; x < 0; x++) group[static_cast<size_t>(x + 2) * kChunks<kC> + k] = padding;
            for (int x = width; x < width + 6; x++) group[static_cast<size_t>(x + 2) * kChunks<kC> + k] = padding;
        }
    }

    // The sums of pixels x .. x + 3 of chunk k (32 channels each).
    [[gnu::always_inline]] static void four_sums(const Vector<uint8_t> * __restrict a,
                                                 const Vector<uint8_t> * __restrict b, int x, int k,
                                                 const Vector<int8_t> (&wa)[5], const Vector<int8_t> (&wb)[5],
                                                 Vector<int32_t> initial, Vector<int32_t> (&sums)[4]) {
#pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) sums[t] = initial;
        // column unit x + s (pixel x + s - 2) for every pixel t and kernel column kx = s - t, as soon as it is loaded
#pragma clang loop unroll(full)
        for (int s = 0; s < 8; s++) {
            const size_t unit = static_cast<size_t>(x + s) * kChunks<kC> + k;
            const Vector<uint8_t> from_a = a[unit];
            const Vector<uint8_t> from_b = b[unit];
#pragma clang loop unroll(full)
            for (int t = 0; t < 4; t++) {
                if (s - t < 0 || s - t > 4) continue;
                sums[t] = hvx::dot_product_accumulate(sums[t], from_a, wa[s - t]);
                sums[t] = hvx::dot_product_accumulate(sums[t], from_b, wb[s - t]);
            }
        }
    }

    // The four pixels' codes (pixel-major, 32 channels each) of their sums.
    [[gnu::always_inline]] static Vector<uint8_t> four_codes(const Vector<int32_t> (&sums)[4],
                                                             Vector<float> multipliers, Vector<float> biases) {
        const Vector<float> ceiling = Vector<float>::splat(255.5f);
        Vector<int32_t> words[4];
#pragma clang loop unroll(full)
        for (int t = 0; t < 4; t++) {
            const Vector<float> y = min(max(to_float(sums[t]) * multipliers + biases, Vector<float>::zero()), ceiling);
            words[t] = truncate_to_int32(y);
        }
        return hvx::pack_to_uint8_saturating(hvx::pack_to_int16_saturating(words[3], words[2]),
                                             hvx::pack_to_int16_saturating(words[1], words[0]));
    }

    // Spans [0, spans) of chunk k: span s's codes into write(s, codes), its sums accumulated while the previous span's
    // codes are made.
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

    // Output row y (phase j) from groups A and B.
    static void convolve_row(const Arguments<kC> & a, const Prepared<kC> & p, const Vector<uint8_t> * group_a,
                             const Vector<uint8_t> * group_b, int y, int j, Vector<uint8_t> * scratch) {
        const int width = a.width;
        const int spans = (width + 3) / 4;
        uint8_t * out = a.output + static_cast<size_t>(y) * width * kC;
        for (int k = 0; k < kChunks<kC>; k++) {
            Vector<int8_t> wa[5];
            Vector<int8_t> wb[5];
            for (int kx = 0; kx < 5; kx++) {
                wa[kx] = hvx::load(p.weights[k][j][0][kx]);
                wb[kx] = hvx::load(p.weights[k][j][1][kx]);
            }
            const Vector<int32_t> initial = hvx::load(p.initial[k]);
            const Vector<float> multipliers = hvx::load(p.multipliers[k]);
            const Vector<float> biases = hvx::load(p.biases[k]);
            if constexpr (kChunks<kC> == 1) {
                const int full = width / 4;
                if (reinterpret_cast<uintptr_t>(out) % 128 == 0) {
                    spans_of(group_a, group_b, full, k, wa, wb, initial, multipliers, biases,
                             [out](int s, Vector<uint8_t> codes) __attribute__((always_inline)) {
                                 hvx::store(out + static_cast<size_t>(4 * s) * kC, codes);
                             });
                } else {
                    spans_of(group_a, group_b, full, k, wa, wb, initial, multipliers, biases,
                             [out](int s, Vector<uint8_t> codes) __attribute__((always_inline)) {
                                 hvx::store_unaligned(out + static_cast<size_t>(4 * s) * kC, codes);
                             });
                }
                if (full < spans) {  // the last pixels
                    Vector<int32_t> sums[4];
                    four_sums(group_a, group_b, 4 * full, k, wa, wb, initial, sums);
                    alignas(128) uint8_t bytes[128];
                    hvx::store(bytes, four_codes(sums, multipliers, biases));
                    memcpy(out + static_cast<size_t>(4 * full) * kC, bytes, static_cast<size_t>(width - 4 * full) * kC);
                }
            } else {
                Vector<uint8_t> * chunk = scratch + static_cast<size_t>(k) * spans;
                spans_of(group_a, group_b, spans, k, wa, wb, initial, multipliers, biases,
                         [chunk](int s, Vector<uint8_t> codes) __attribute__((always_inline)) { chunk[s] = codes; });
            }
        }
        if constexpr (kChunks<kC> > 1) write_pixels(scratch, spans, width, out);
    }

    static void run(const Arguments<kC> & a, schedule::Unit unit, schedule::Held<PreparedRegion<kC>> prepared,
                    schedule::Local<fetch::Ring> lane_ring, schedule::Local<BandSlots<kC>> slots) {
        const int blocks = (a.height + 3) / 4;
        const int band = unit.index;
        const int first = blocks * band / a.bands;
        const int end = blocks * (band + 1) / a.bands;
        if (first >= end) return;
        const Prepared<kC> & p = *prepared.data;
        const BandMemory m = band_memory<kC>(a.width);
        fetch::Lane lane(*lane_ring.data, slots.data, a.slot_bytes, runtime::DmaBypass::kDestination);
        runtime::DmaRing & ring = lane.ring();
        uint8_t * memory = lane.slot(0);
        Vector<uint8_t> * groups[2] = {hvx::vectors(memory), hvx::vectors(memory + m.group_bytes)};
        uint8_t * stagings[2] = {memory + 2 * m.group_bytes, memory + 2 * m.group_bytes + 4 * m.row_bytes};
        Vector<uint8_t> * scratch = hvx::vectors(memory + 2 * m.group_bytes + 8 * m.row_bytes);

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
            for (int j = 0; j < 4 && y0 + j < a.height; j++)
                convolve_row(a, p, groups[1 - b], groups[b], y0 + j, j, scratch);
        }
    }

    // The chunks of four pixels at a time (scratch [chunk][span]) as the pixels' channels.
    static void write_pixels(const Vector<uint8_t> * scratch, int spans, int width, uint8_t * out) {
        for (int s = 0; s < spans; s++) {
            const int x = 4 * s;
            if constexpr (kChunks<kC> == 2) {
                const VectorPair<uint8_t> pixels = hvx::interleave_chunks<32>(scratch[spans + s], scratch[s]);
                const Vector<uint8_t> halves[2] = {pixels.low(), pixels.high()};  // pixels x, x + 1 | x + 2, x + 3
                for (int h = 0; h < 2; h++) {
                    if (x + 2 * h + 2 <= width) {
                        hvx::store_unaligned(out + static_cast<size_t>(x + 2 * h) * kC, halves[h]);
                    } else if (x + 2 * h < width) {
                        alignas(128) uint8_t bytes[128];
                        hvx::store(bytes, halves[h]);
                        memcpy(out + static_cast<size_t>(x + 2 * h) * kC, bytes, kC);
                    }
                }
            } else {
                for (int k = 0; k < kChunks<kC>; k += 4) {
                    const VectorPair<uint8_t> ab = hvx::interleave_chunks<32>(
                        scratch[static_cast<size_t>(k + 1) * spans + s], scratch[static_cast<size_t>(k) * spans + s]);
                    const VectorPair<uint8_t> cd =
                        hvx::interleave_chunks<32>(scratch[static_cast<size_t>(k + 3) * spans + s],
                                                   scratch[static_cast<size_t>(k + 2) * spans + s]);
                    const VectorPair<uint8_t> low = hvx::interleave_chunks<64>(cd.low(), ab.low());
                    const VectorPair<uint8_t> high = hvx::interleave_chunks<64>(cd.high(), ab.high());
                    const Vector<uint8_t> pixels[4] = {low.low(), low.high(), high.low(), high.high()};
                    for (int t = 0; t < 4 && x + t < width; t++) {
                        hvx::store_unaligned(out + static_cast<size_t>(x + t) * kC + 32 * k, pixels[t]);
                    }
                }
            }
        }
    }
};

template <int kC>
using Schedule = schedule::Pipeline<Arguments<kC>, schedule::Chain<schedule::Stage<Band<kC>, schedule::OnWorkers<0>>>>;

// The layer on the map (input_stride bytes per pixel, the first kC channels) into output [height][width][kC]: its
// weights prepared into `prepared` (the caller's) and copied into a frame's region, then a band per lane.
template <int kC>
runtime::Status run(runtime::Session & session, const Layer & layer, const uint8_t * input, int height, int width,
                    int input_stride, uint8_t * output, Prepared<kC> * prepared) {
    static_assert(kC == 32 || kC == 64 || kC % 128 == 0);
    if (kC < 128 && input_stride != kC) return std::unexpected(runtime::Error::kBadParameter);
    const size_t slot_bytes = (band_memory<kC>(width).bytes() + 3 * 128 - 1) / (3 * 128) * 128;
    constexpr size_t kPreparedBytes = (sizeof(Prepared<kC>) + 127) / 128 * 128;
    const int blocks = (height + 3) / 4;
    const int bands = blocks < fetch::kLanes ? blocks : fetch::kLanes;
    if (3 * slot_bytes * static_cast<size_t>(bands) + kPreparedBytes > kVtcmBudget) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    schedule::Frame<PreparedRegion<kC>> frame(session);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    prepare<kC>(layer, prepared);
    const auto * from = reinterpret_cast<const Vector<uint8_t> *>(prepared);
    auto * to = reinterpret_cast<Vector<uint8_t> *>(frame.template get<PreparedRegion<kC>>());
    for (size_t v = 0; v < kPreparedBytes / 128; v++) to[v] = from[v];
    const Arguments<kC> a{input, height, width, input_stride, output, slot_bytes, bands};
    return Schedule<kC>::run(frame, a, bands);
}

}  // namespace benzene::kernels::depthwise_int8
