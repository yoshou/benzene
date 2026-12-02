#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/kernels/depthwise_int8.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/bilinear.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace refine_stat = protocol::romav2::refine_stat;
namespace convolution_part = protocol::romav2::convolution_part;
namespace depthwise_part = protocol::romav2::depthwise_part;
namespace refiner_part = protocol::romav2::refiner_part;
namespace convolution_int8 = kernels::convolution_int8;
namespace depthwise_int8 = kernels::depthwise_int8;
using convolution_int8::allocate_with_slack;
using convolution_int8::kSlack;
using scalar::BilinearTap;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kScales[rv::kRefinerScales] = {4, 2, 1};
constexpr int kStateValues = 8;  // per pixel: the warp (x, y), the confidence (4), two zeros
constexpr float kAnchor = 512.0f;
constexpr float kRefineInit = 4.0f;
constexpr float kCholeskyEpsilon = 1e-6f;
constexpr int kTableChannels = 128;  // the displacement embedding's outputs, padded

// Whether each of the grid's first `window` rows (`side` lanes apart) lies in one vector.
constexpr bool grid_rows_in_vectors(int side, int window) {
    for (int row = 0; row < window; row++) {
        if ((side * row) % 32 + window > 32) return false;
    }
    return true;
}

// The blocks' input of the refiner at scale index kIndex (device_cnn.DeviceCnn.refiner_input): per pixel kHidden
// channels [proj_A, proj_B at the warp, the displacement embedding, the local correlation].
template <int kIndex>
struct InputShape {
    static constexpr int kProjections = rv::kRefinerProjections[kIndex];
    static constexpr int kColumns = (kProjections + 31) / 32 * 32;  // proj's rows
    static constexpr int kGroups = kColumns / 32;                   // their vectors
    static constexpr int kRadius = rv::kRefinerRadius[kIndex];
    static constexpr int kSide = 2 * kRadius + 2;  // the integer grid around the warp
    static constexpr int kWindow = 2 * kRadius + 1;
    static constexpr int kNeighbours = kRadius > 0 ? kSide * kSide : 0;
    static constexpr int kDisplacements = rv::kRefinerDisplacements[kIndex];
    static constexpr int kEmbeddingVectors = (kDisplacements + 31) / 32;
    static constexpr int kHidden = rv::kRefinerHidden[kIndex];
    static constexpr int kCodeGroups = kHidden / 32;
    // the parts' first channels
    static constexpr int kSampled = kProjections;
    static constexpr int kEmbedding = 2 * kProjections;
    static constexpr int kCorrelation = kEmbedding + kDisplacements;
    static_assert(kCorrelation + (kRadius > 0 ? kWindow * kWindow : 0) == kHidden);
    static_assert(kNeighbours <= 64 && kDisplacements <= kTableChannels);
    static_assert(kCodeGroups == 1 || kCodeGroups % 4 == 0);
    static_assert(kRadius == 0 || grid_rows_in_vectors(kSide, kWindow));
};

struct RefineMemory {
    int pixels;
    runtime::HeapArray<float> states[2];     // [pixels][kStateValues] per scale: the current and the next
    runtime::HeapArray<float> projected[2];  // proj rows of A and B [pixels][192] at most
    runtime::HeapArray<uint8_t> codes[3];    // the blocks' maps [pixels][512] at most
    runtime::HeapArray<float> head;          // [pixels][kHeadColumns]
    runtime::HeapArray<BilinearTap> taps;    // a resampling's columns, then rows
    runtime::HeapArray<float> tables;        // fill_tables's
};

runtime::Status allocate_refine(RefineMemory * m, int pixels, int height, int width) {
    if (m->pixels == pixels && m->head) return {};
    *m = RefineMemory{};
    const size_t P = static_cast<size_t>(pixels);
    bool ok = true;
    for (auto & s : m->states) ok &= runtime::allocate(s, P * kStateValues);
    // the largest scale's maps: at 1/4 (P / 16 pixels) 192 columns, 512 channels; at 1 (P pixels) 32 and 32
    const size_t projected = P / 16 * 192 > P * 32 ? P / 16 * 192 : P * 32;
    for (auto & p : m->projected) ok &= allocate_with_slack(p, projected * sizeof(float));
    const size_t codes = P / 16 * 512 > P * 32 ? P / 16 * 512 : P * 32;
    for (auto & c : m->codes) ok &= allocate_with_slack(c, codes);
    ok &= allocate_with_slack(m->head, P * rv::kHeadColumns * sizeof(float));
    ok &= runtime::allocate(m->taps, static_cast<size_t>(height + width));
    ok &= runtime::allocate(m->tables, 3 * kTableChannels + static_cast<size_t>(height + width));
    if (!ok) {
        *m = RefineMemory{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    m->pixels = pixels;
    return {};
}

// ---- the warp and confidence to a scale (states [pixels][kStateValues]): bilinear, align_corners False
// (scalar::bilinear_taps), columns first: t = f32(f32(l0 x0) + f32(l1 x1)), then rows the same on t. At twice the
// columns the interior pixels go by vectors of four: output pixels 4 j .. 4 j + 3 take the inputs 2 j - 1, 2 j, 2 j,
// 2 j + 1 with l0 = 1/4, 3/4, 1/4, 3/4 and 2 j, 2 j + 1, 2 j + 1, 2 j + 2 with l1 = 3/4, 1/4, 3/4, 1/4.

struct ResampleJob {
    const float * input;
    int input_width;
    float * output;
    int width;
    const BilinearTap * columns;
    const BilinearTap * rows;
    bool doubled;  // the columns' taps are those of twice the size (doubled_columns)
};

bool doubled_columns(const BilinearTap * taps, int inputs, int outputs) {
    if (outputs != 2 * inputs || outputs < 8 || outputs % 4 != 0) return false;
    for (int x = 4; x < outputs - 4; x++) {
        const int half = x / 2;
        const BilinearTap expected =
            x % 2 == 0 ? BilinearTap{half - 1, half, 0.25f, 0.75f} : BilinearTap{half, half + 1, 0.75f, 0.25f};
        if (taps[x].i0 != expected.i0 || taps[x].i1 != expected.i1 || taps[x].l0 != expected.l0 ||
            taps[x].l1 != expected.l1) {
            return false;
        }
    }
    return true;
}

void resample_pixels(const ResampleJob * job, BilinearTap row, const float * top, const float * bottom, float * out,
                     int first, int end) {
    for (int x = first; x < end; x++) {
        const BilinearTap column = job->columns[x];
        for (int k = 0; k < kStateValues; k++) {
            float a = column.l0 * top[column.i0 * kStateValues + k];
            float b = column.l1 * top[column.i1 * kStateValues + k];
            const float t0 = a + b;
            a = column.l0 * bottom[column.i0 * kStateValues + k];
            b = column.l1 * bottom[column.i1 * kStateValues + k];
            const float t1 = a + b;
            a = row.l0 * t0;
            b = row.l1 * t1;
            out[x * kStateValues + k] = a + b;
        }
    }
}

alignas(128) constexpr float kDoubledFirst[32] = {
    0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f,
    0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f};
alignas(128) constexpr float kDoubledSecond[32] = {
    0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f,
    0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.75f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f, 0.25f};

// The states of input pixels p, p + 1, p + 1, p + 2 (`pixels` at p).
[[gnu::always_inline]] inline Vector<float> spread(const float * pixels) {
    const Vector<float> four = vector::load_unaligned(pixels);
    return vector::select(Mask::first_bytes(64), four, vector::rotate_right_bytes(four, 96));
}

void resample_row(void * context, int y, int) {
    const auto * job = static_cast<const ResampleJob *>(context);
    const BilinearTap row = job->rows[y];
    float * out = job->output + static_cast<size_t>(y) * job->width * kStateValues;
    const float * top = job->input + static_cast<size_t>(row.i0) * job->input_width * kStateValues;
    const float * bottom = job->input + static_cast<size_t>(row.i1) * job->input_width * kStateValues;
    if (!job->doubled) {
        resample_pixels(job, row, top, bottom, out, 0, job->width);
        return;
    }
    resample_pixels(job, row, top, bottom, out, 0, 4);
    const Vector<float> l0 = vector::load(kDoubledFirst);
    const Vector<float> l1 = vector::load(kDoubledSecond);
    const Vector<float> r0 = Vector<float>::splat(row.l0);
    const Vector<float> r1 = Vector<float>::splat(row.l1);
    for (int j = 1; j < job->width / 4 - 1; j++) {
        const Vector<float> t0 =
            l0 * spread(top + (2 * j - 1) * kStateValues) + l1 * spread(top + 2 * j * kStateValues);
        const Vector<float> t1 =
            l0 * spread(bottom + (2 * j - 1) * kStateValues) + l1 * spread(bottom + 2 * j * kStateValues);
        vector::store(out + 4 * j * kStateValues, r0 * t0 + r1 * t1);
    }
    resample_pixels(job, row, top, bottom, out, job->width - 4, job->width);
}

runtime::Status resample_states(runtime::Session & session, RefineMemory * m, const float * input, int input_height,
                                int input_width, float * output, int height, int width) {
    scalar::bilinear_taps(input_width, width, m->taps.get());
    scalar::bilinear_taps(input_height, height, m->taps.get() + width);
    ResampleJob job{input,
                    input_width,
                    output,
                    width,
                    m->taps.get(),
                    m->taps.get() + width,
                    doubled_columns(m->taps.get(), input_width, width)};
    return runtime::parallel_for(session, runtime::kHvxThreads, height, resample_row, &job);
}

// The coarse warp [pixels][kCoarseChannels] as states (a row per item).
struct CoarseRows {
    const float * coarse;
    float * states;
    int width;
};

void coarse_row(void * context, int y, int) {
    const auto * job = static_cast<const CoarseRows *>(context);
    for (int x = 0; x < job->width; x++) {
        const size_t pixel = static_cast<size_t>(y) * job->width + x;
        const float * in = job->coarse + pixel * rv::kCoarseChannels;
        float * out = job->states + pixel * kStateValues;
        out[0] = in[0];
        out[1] = in[1];
        out[2] = in[2];
        for (int k = 3; k < kStateValues; k++) out[k] = 0.0f;
    }
}

// ---- per scale: the displacement embedding's weights as channel vectors (zeros past its outputs) and the pixels'
// grid coordinates (2 x + 1) / w - 1, (2 y + 1) / h - 1 (device_cnn.DeviceCnn.grid)

struct TablesJob {
    const float * displacement_weights;  // [D][2]
    const float * displacement_bias;     // [D]
    int displacements;
    int height;
    int width;
    float * tables;  // [3][kTableChannels]: the weights of dx, of dy, the bias; then [width], [height]
};

void fill_tables(void * context, int, int) {
    const auto * job = static_cast<const TablesJob *>(context);
    float * weights_x = job->tables;
    float * weights_y = weights_x + kTableChannels;
    float * bias = weights_y + kTableChannels;
    for (int k = 0; k < kTableChannels; k++) {
        const bool output = k < job->displacements;
        weights_x[k] = output ? job->displacement_weights[2 * k] : 0.0f;
        weights_y[k] = output ? job->displacement_weights[2 * k + 1] : 0.0f;
        bias[k] = output ? job->displacement_bias[k] : 0.0f;
    }
    float * grid_x = bias + kTableChannels;
    float * grid_y = grid_x + job->width;
    for (int x = 0; x < job->width; x++) {
        float g = 2.0f * static_cast<float>(x) + 1.0f;
        g = g / static_cast<float>(job->width);
        grid_x[x] = g - 1.0f;
    }
    for (int y = 0; y < job->height; y++) {
        float g = 2.0f * static_cast<float>(y) + 1.0f;
        g = g / static_cast<float>(job->height);
        grid_y[y] = g - 1.0f;
    }
}

// ---- the blocks' input codes of a pixel (device_cnn.DeviceCnn.refiner_input), quantized q = trunc(clamp(f32(f32(v R)
// + Zq), 0, 255.5)); the parts are assembled in registers, group by group of 32 channels

struct InputJob {
    const float * states;       // [pixels][kStateValues]
    const float * projected_a;  // [pixels][columns]
    const float * projected_b;
    int height;
    int width;
    float scale_x;  // (W / 512, H / 512)
    float scale_y;
    float inverse;                    // 1 / sqrt(proj's outputs): the correlation's factor
    const float * tables;             // fill_tables's
    const float * reciprocal_scales;  // [hidden]
    const float * offsets;
    uint8_t * codes;  // [pixels][hidden]
};

// The warp's source position in B (grid_sample, align_corners False): its integer corner, the bilinear weights and
// the displacement (warp - grid) (W / 512, H / 512).
struct Warped {
    int x0;
    int y0;
    float w00;
    float w01;
    float w10;
    float w11;
    float dx;
    float dy;
};

// floorf of a source position (NaN and magnitudes past 1e9 clamped: their neighbours lie outside).
[[gnu::always_inline]] inline int floor_to_int(float v) {
    v = fmaxf(fminf(v, 1e9f), -1e9f);
    const int t = static_cast<int>(v);
    return v < static_cast<float>(t) ? t - 1 : t;
}

[[gnu::always_inline]] inline Warped warped(const InputJob & job, const float * state, float grid_x, float grid_y) {
    float ix = state[0] + 1.0f;
    ix = ix * static_cast<float>(job.width);
    ix = ix - 1.0f;
    ix = ix / 2.0f;
    float iy = state[1] + 1.0f;
    iy = iy * static_cast<float>(job.height);
    iy = iy - 1.0f;
    iy = iy / 2.0f;
    Warped w;
    w.x0 = floor_to_int(ix);
    w.y0 = floor_to_int(iy);
    const float wx1 = ix - static_cast<float>(w.x0);
    const float wy1 = iy - static_cast<float>(w.y0);
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;
    w.w00 = wy0 * wx0;
    w.w01 = wy0 * wx1;
    w.w10 = wy1 * wx0;
    w.w11 = wy1 * wx1;
    const float dx = state[0] - grid_x;
    w.dx = dx * job.scale_x;
    const float dy = state[1] - grid_y;
    w.dy = dy * job.scale_y;
    return w;
}

// Lanes [kFirst, kEnd) of a vector (0 <= kFirst < kEnd <= 32).
template <int kFirst, int kEnd>
[[gnu::always_inline]] inline Mask lane_range() {
    const Mask below_end = Mask::first_bytes_up_to_128(4 * kEnd);
    if constexpr (kFirst == 0) {
        return below_end;
    } else {
        return vector::and_not(below_end, Mask::first_bytes(4 * kFirst));
    }
}

// Into group kGroup (channels 32 kGroup ..) the part of kLength channels at channel kOffset whose vector k (its
// channels 32 k ..) is source(k).
template <int kOffset, int kLength, int kGroup, class Source>
[[gnu::always_inline]] inline void place(Vector<float> & group, Source && source) {
    constexpr int s = 32 * kGroup - kOffset;  // the part's channel at the group's lane 0
    if constexpr (s > -32 && s < kLength) {
        constexpr int first = s < 0 ? -s : 0;
        constexpr int end = kLength - s < 32 ? kLength - s : 32;
        Vector<float> window;
        if constexpr (s < 0) {
            window = vector::rotate_right_bytes(source(0), 4 * (s + 32));
        } else if constexpr (s % 32 == 0) {
            window = source(s / 32);
        } else if constexpr (32 * (s / 32 + 1) < kLength && 32 * (s / 32 + 1) < s + 32) {
            window = vector::slide_down(source(s / 32 + 1), source(s / 32), 4 * (s % 32));
        } else {
            window = vector::rotate_right_bytes(source(s / 32), 4 * (s % 32));
        }
        if constexpr (first == 0 && end == 32) {
            group = window;
        } else {
            group = vector::select(lane_range<first, end>(), window, group);
        }
    }
}

// Into group kGroup the part of kLength channels at channel kOffset held in lanes kBase .. kBase + kLength - 1 of v.
template <int kOffset, int kLength, int kBase, int kGroup>
[[gnu::always_inline]] inline void place_lanes(Vector<float> & group, Vector<float> v) {
    static_assert(kBase + kLength <= 32);
    constexpr int s = 32 * kGroup - kOffset;
    if constexpr (s > -32 && s < kLength) {
        constexpr int first = s < 0 ? -s : 0;
        constexpr int end = kLength - s < 32 ? kLength - s : 32;
        constexpr int shift = ((kBase + s) % 32 + 32) % 32;
        group =
            vector::select(lane_range<first, end>(), shift == 0 ? v : vector::rotate_right_bytes(v, 4 * shift), group);
    }
}

// The lane sums of the products kFirst .. kFirst + kCount - 1 (those from kValid on: zero), lane p the sum of product
// kFirst + p's lanes: the tree of a 32-vector lane_sums (pairs interleaved by 4 bytes, then 8, .. 64), depth first.
template <int kFirst, int kCount, int kValid, class Product>
[[gnu::always_inline]] inline Vector<float> tree_sums(Product & product) {
    if constexpr (kFirst >= kValid) {
        return Vector<float>::zero();
    } else if constexpr (kCount == 1) {
        return product.template operator()<kFirst>();
    } else {
        const Vector<float> low = tree_sums<kFirst, kCount / 2, kValid>(product);
        const Vector<float> high = tree_sums<kFirst + kCount / 2, kCount / 2, kValid>(product);
        const VectorPair<float> pair = vector::interleave_chunks<2 * kCount>(high, low);
        return pair.low() + pair.high();
    }
}

template <int kGroup>
[[gnu::always_inline]] inline Vector<int32_t> group_codes(Vector<float> v, const InputJob & job) {
    Vector<float> q = v * vector::load(job.reciprocal_scales + 32 * kGroup);
    q = q + vector::load(job.offsets + 32 * kGroup);
    q = min(max(q, Vector<float>::zero()), 255.5f);
    return truncate_to_int32(q);
}

// The bytes of four groups' codes in order.
[[gnu::always_inline]] inline Vector<uint8_t> pack_codes(const Vector<int32_t> (&words)[4]) {
    return vector::pack_to_uint8_saturating(vector::pack_to_int16_saturating(words[3], words[2]),
                                            vector::pack_to_int16_saturating(words[1], words[0]));
}

// A pixel's codes: emit.template operator()<G>(codes of group G) for G = 0 .. kCodeGroups - 1. kInside: the warp's
// integer grid (and so its corners) lies inside B.
template <int kIndex, bool kInside, class Emit>
[[gnu::always_inline]] inline void pixel_codes(const InputJob & job, const Warped & w, const float * a_row,
                                               Emit && emit) {
    using S = InputShape<kIndex>;
    const int width = job.width;
    const int height = job.height;
    const auto row_of = [&](int xx, int yy) -> const Vector<float> * {
        if constexpr (!kInside) {
            if (xx < 0 || xx >= width || yy < 0 || yy >= height) return nullptr;
        }
        return vector::vectors(job.projected_b + (static_cast<ptrdiff_t>(yy) * width + xx) * S::kColumns);
    };
    const Vector<float> * a = vector::vectors(a_row);

    // proj_B at the warp: the corners nw, ne, sw, se weighted and summed in that order (zeros outside)
    const Vector<float> * corners[4] = {row_of(w.x0, w.y0), row_of(w.x0 + 1, w.y0), row_of(w.x0, w.y0 + 1),
                                        row_of(w.x0 + 1, w.y0 + 1)};
    const float weights[4] = {w.w00, w.w01, w.w10, w.w11};
    const auto sampled = [&](int k) {
        Vector<float> total = Vector<float>::zero();
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            if (corners[c] != nullptr) total = total + corners[c][k] * Vector<float>::splat(weights[c]);
        }
        return total;
    };

    // the displacement embedding: (w_x dx + w_y dy) + bias
    Vector<float> embedding[S::kEmbeddingVectors];
    {
        const Vector<float> dx = Vector<float>::splat(w.dx);
        const Vector<float> dy = Vector<float>::splat(w.dy);
#pragma clang loop unroll(full)
        for (int k = 0; k < S::kEmbeddingVectors; k++) {
            Vector<float> e = vector::load(job.tables + 32 * k) * dx;
            e = e + vector::load(job.tables + kTableChannels + 32 * k) * dy;
            embedding[k] = e + vector::load(job.tables + 2 * kTableChannels + 32 * k);
        }
    }

    // the local correlation: per neighbour (x0 + i, y0 + j), i, j in [-r, r + 1] (lane (j + r) side + i + r of the
    // grid), the dot product of proj_A and its proj_B row (0 outside), then per window offset the bilinear sum of its
    // four neighbours, times 1 / sqrt(P)
    Vector<float> grid[2];
    if constexpr (S::kRadius > 0) {
        Vector<float> a_vectors[S::kGroups];
#pragma clang loop unroll(full)
        for (int g = 0; g < S::kGroups; g++) a_vectors[g] = a[g];
        auto product = [&]<int K>() -> Vector<float> {
            constexpr int j = K / S::kSide - S::kRadius;
            constexpr int i = K % S::kSide - S::kRadius;
            const Vector<float> * b = row_of(w.x0 + i, w.y0 + j);
            Vector<float> p = Vector<float>::zero();
            if (b != nullptr) {
#pragma clang loop unroll(full)
                for (int g = 0; g < S::kGroups; g++) p = p + a_vectors[g] * b[g];
            }
            return p;
        };
        const Vector<float> dots[2] = {tree_sums<0, 32, S::kNeighbours>(product),
                                       tree_sums<32, 32, S::kNeighbours>(product)};
        const Vector<float> w00 = Vector<float>::splat(w.w00);
        const Vector<float> w01 = Vector<float>::splat(w.w01);
        const Vector<float> w10 = Vector<float>::splat(w.w10);
        const Vector<float> w11 = Vector<float>::splat(w.w11);
        const Vector<float> inverse = Vector<float>::splat(job.inverse);
        constexpr int kGridVectors = (S::kNeighbours + 31) / 32;
#pragma clang loop unroll(full)
        for (int v = 0; v < kGridVectors; v++) {
            const Vector<float> next = v + 1 < kGridVectors ? dots[v + 1] : Vector<float>::zero();
            Vector<float> c = w00 * dots[v];
            c = c + w01 * vector::slide_down(next, dots[v], 4);                   // lane + 1
            c = c + w10 * vector::slide_down(next, dots[v], 4 * S::kSide);        // lane + side
            c = c + w11 * vector::slide_down(next, dots[v], 4 * (S::kSide + 1));  // lane + side + 1
            grid[v] = c * inverse;
        }
    }

    const auto values = [&]<int G>() {
        Vector<float> v = Vector<float>::zero();
        place<0, S::kProjections, G>(v, [&](int k) { return a[k]; });
        place<S::kSampled, S::kProjections, G>(v, sampled);
        place<S::kEmbedding, S::kDisplacements, G>(v, [&](int k) { return embedding[k]; });
        if constexpr (S::kRadius > 0) {
            [&]<int... R>(std::integer_sequence<int, R...>) {
                (place_lanes<S::kCorrelation + S::kWindow * R, S::kWindow, (S::kSide * R) % 32, G>(
                     v, grid[(S::kSide * R) / 32]),
                 ...);
            }(std::make_integer_sequence<int, S::kWindow>{});
        }
        return v;
    };
    [&]<int... G>(std::integer_sequence<int, G...>) {
        (emit.template operator()<G>(group_codes<G>(values.template operator()<G>(), job)), ...);
    }(std::make_integer_sequence<int, S::kCodeGroups>{});
}

template <int kIndex>
[[gnu::always_inline]] inline bool grid_inside(const InputJob & job, const Warped & w) {
    constexpr int r = InputShape<kIndex>::kRadius;
    return w.x0 - r >= 0 && w.x0 + r + 1 < job.width && w.y0 - r >= 0 && w.y0 + r + 1 < job.height;
}

template <int kIndex>
void input_row(void * context, int y, int) {
    using S = InputShape<kIndex>;
    const auto * job = static_cast<const InputJob *>(context);
    const int width = job->width;
    const size_t row = static_cast<size_t>(y) * width;
    const float * a_rows = job->projected_a + row * S::kColumns;
    vector::prefetch_to_l2(a_rows, 4096, 4096, (static_cast<uint32_t>(width) * S::kColumns * 4 + 4095) / 4096);
    const float * grid_x = job->tables + 3 * kTableChannels;
    const float grid_y = grid_x[width + y];
    const float * states = job->states + row * kStateValues;
    uint8_t * codes = job->codes + row * S::kHidden;
    if constexpr (S::kCodeGroups == 1) {
        for (int x = 0; x < width; x += 4) {
            if (x + 16 < width) vector::prefetch_to_l1(states + (x + 16) * kStateValues);
            Vector<int32_t> words[4];
#pragma clang loop unroll(full)
            for (int q = 0; q < 4; q++) {
                const Warped w = warped(*job, states + (x + q) * kStateValues, grid_x[x + q], grid_y);
                const auto emit = [&]<int G>(Vector<int32_t> c) { words[q] = c; };
                if (grid_inside<kIndex>(*job, w)) {
                    pixel_codes<kIndex, true>(*job, w, a_rows + (x + q) * S::kColumns, emit);
                } else {
                    pixel_codes<kIndex, false>(*job, w, a_rows + (x + q) * S::kColumns, emit);
                }
            }
            vector::store(codes + x * S::kHidden, pack_codes(words));
        }
    } else {
        for (int x = 0; x < width; x++) {
            if (x % 2 == 0 && x + 16 < width) vector::prefetch_to_l1(states + (x + 16) * kStateValues);
            const Warped w = warped(*job, states + x * kStateValues, grid_x[x], grid_y);
            uint8_t * out = codes + x * S::kHidden;
            Vector<int32_t> words[4];
            const auto emit = [&]<int G>(Vector<int32_t> c) {
                words[G % 4] = c;
                if constexpr (G % 4 == 3) vector::store(out + 128 * (G / 4), pack_codes(words));
            };
            if (grid_inside<kIndex>(*job, w)) {
                pixel_codes<kIndex, true>(*job, w, a_rows + x * S::kColumns, emit);
            } else {
                pixel_codes<kIndex, false>(*job, w, a_rows + x * S::kColumns, emit);
            }
        }
    }
}

// ---- the warp and confidence updates from the head's rows [pixels][kHeadColumns]: warp += displacement (1 / (4 w),
// 1 / (4 h)), confidence += [delta0, l00 l00, l00 l10, l10 l10 + l11 l11] (l00 = softplus(delta1) + 1e-6, l10 =
// delta2, l11 = softplus(delta3) + 1e-6), four pixels a vector (lane 8 p + k: value k of pixel p)

struct UpdateJob {
    const float * head;
    float * states;
    int width;
    float factor_x;  // 1 / (4 w), 1 / (4 h)
    float factor_y;
};

alignas(128) constexpr int32_t kStateLanes[32] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                                  0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};

// log(1 + e^x) = max(x, 0) + log(1 + e^-|x|)
[[gnu::always_inline]] inline Vector<float> softplus(Vector<float> x) {
    const Vector<float> t = vector::exponential(vector::minus_absolute(x));
    return max(x, Vector<float>::zero()) + vector::log1p_unit(t);
}

void update_row(void * context, int y, int) {
    const auto * job = static_cast<const UpdateJob *>(context);
    const size_t row = static_cast<size_t>(y) * job->width;
    const float * head = job->head + row * rv::kHeadColumns;
    float * states = job->states + row * kStateValues;
    vector::prefetch_to_l2(head, 4096, 4096, (static_cast<uint32_t>(job->width) * rv::kHeadColumns * 4 + 4095) / 4096);
    const Vector<int32_t> lane = vector::load(kStateLanes);
    const Mask warp_x = lane == Vector<int32_t>::splat(0);
    const Mask warp_y = lane == Vector<int32_t>::splat(1);
    const Mask l00_l00 = lane == Vector<int32_t>::splat(3);
    const Mask l00_l10 = lane == Vector<int32_t>::splat(4);
    const Mask squares_sum = lane == Vector<int32_t>::splat(5);
    const Mask unused = lane > Vector<int32_t>::splat(5);
    const Vector<float> factors =
        vector::select(warp_x, Vector<float>::splat(job->factor_x),
                       vector::select(warp_y, Vector<float>::splat(job->factor_y), Vector<float>::splat(1.0f)));
    for (int x = 0; x < job->width; x += 4) {
        const Vector<float> * h = vector::vectors(head + static_cast<size_t>(x) * rv::kHeadColumns);
        // the head's first 8 columns of the four pixels
        const VectorPair<float> h01 = vector::interleave_chunks<32>(h[1], h[0]);
        const VectorPair<float> h23 = vector::interleave_chunks<32>(h[3], h[2]);
        const Vector<float> d = vector::interleave_chunks<64>(h23.low(), h01.low()).low();
        const Vector<float> l = softplus(d) + kCholeskyEpsilon;           // lanes 3, 5: l00, l11
        const Vector<float> l_next = vector::rotate_right_bytes(l, 124);  // lane k: lane k - 1 (lane 4: l00)
        const Vector<float> d_next = vector::rotate_right_bytes(d, 124);  // lane 5: l10
        const Vector<float> squares = l * l;                              // lanes 3, 5: l00 l00, l11 l11
        Vector<float> delta = d * factors;                                // lanes 0, 1: the warp's; lane 2: delta0
        delta = vector::select(l00_l00, squares, delta);
        delta = vector::select(l00_l10, l_next * d, delta);
        delta = vector::select(squares_sum, d_next * d_next + squares, delta);
        delta = vector::select(unused, Vector<float>::zero(), delta);
        Vector<float> & s = vector::vector_at<float>(states + static_cast<size_t>(x) * kStateValues);
        s = s + delta;
    }
}

// ---- the outputs: warp [pixels][2], confidence [pixels][4]
struct OutputJob {
    const float * states;
    float * warp;
    float * confidence;
    int width;
};

void output_row(void * context, int y, int) {
    const auto * job = static_cast<const OutputJob *>(context);
    for (int x = 0; x < job->width; x++) {
        const size_t pixel = static_cast<size_t>(y) * job->width + x;
        const float * s = job->states + pixel * kStateValues;
        job->warp[2 * pixel] = s[0];
        job->warp[2 * pixel + 1] = s[1];
        for (int k = 0; k < 4; k++) job->confidence[4 * pixel + k] = s[2 + k];
    }
}

// ---- one refiner

struct Refiner {
    const uint8_t * proj;
    kernels::depthwise_int8::Layer depthwise[rv::kRefinerBlocks];
    const uint8_t * pointwise[rv::kRefinerBlocks];
    const uint8_t * head;
    LayerWeights own;
};

runtime::Status load_refiner(const runtime::Session & session, const int32_t * references, Refiner * r) {
    const int convolution_stride = protocol::blob_references(convolution_part::kCount);
    const int depthwise_stride = protocol::blob_references(depthwise_part::kCount);
    const int32_t * at = references;
    runtime::Result<LayerWeights> layer = layer_in_model(session, at);
    if (!layer) return std::unexpected(layer.error());
    r->proj = layer->part<uint8_t>(convolution_part::kWeights);
    at += convolution_stride;
    for (int block = 0; block < rv::kRefinerBlocks; block++) {
        layer = layer_in_model(session, at);
        if (!layer) return std::unexpected(layer.error());
        r->depthwise[block] = {
            layer->part<int8_t>(depthwise_part::kWeights), layer->part<int32_t>(depthwise_part::kInitial),
            layer->part<float>(depthwise_part::kMultipliers), layer->part<float>(depthwise_part::kBiases),
            layer->part<uint8_t>(depthwise_part::kZeroPoints)};
        at += depthwise_stride;
        layer = layer_in_model(session, at);
        if (!layer) return std::unexpected(layer.error());
        r->pointwise[block] = layer->part<uint8_t>(convolution_part::kWeights);
        at += convolution_stride;
    }
    layer = layer_in_model(session, at);
    if (!layer) return std::unexpected(layer.error());
    r->head = layer->part<uint8_t>(convolution_part::kWeights);
    at += convolution_stride;
    layer = layer_in_model(session, at);
    if (!layer) return std::unexpected(layer.error());
    r->own = *layer;
    return {};
}

// The refiner at scale index kIndex on its fine maps (kFineChannels[2 - kIndex] channels) and the states at its scale.
template <int kIndex>
runtime::Status run_convolutions(runtime::Session & session, const Refiner & r, RefineMemory * m,
                                 const uint8_t * fine_a, const uint8_t * fine_b, int H, int W, float * states,
                                 int32_t * statistics) {
    using S = InputShape<kIndex>;
    constexpr int kFine = rv::kFineChannels[2 - kIndex];
    constexpr int kColumns = S::kColumns;
    constexpr int kHidden = S::kHidden;
    const int height = H / kScales[kIndex];
    const int width = W / kScales[kIndex];
    runtime::StageTimer timer(statistics);
    runtime::Status status = convolution_int8::run_rows<kFine, 1, kColumns>(session, r.proj, fine_a, height, width,
                                                                            m->projected[0].get(), kColumns, kColumns);
    if (!status) return status;
    status = convolution_int8::run_rows<kFine, 1, kColumns>(session, r.proj, fine_b, height, width,
                                                            m->projected[1].get(), kColumns, kColumns);
    if (!status) return status;
    timer.lap(refine_stat::kProjectionMicroseconds);

    TablesJob tables{r.own.part<float>(refiner_part::kDisplacementWeights),
                     r.own.part<float>(refiner_part::kDisplacementBias),
                     S::kDisplacements,
                     height,
                     width,
                     m->tables.get()};
    status = runtime::parallel_for(session, 1, 1, fill_tables, &tables);
    if (!status) return status;
    InputJob input{states,
                   m->projected[0].get(),
                   m->projected[1].get(),
                   height,
                   width,
                   static_cast<float>(W) / kAnchor,
                   static_cast<float>(H) / kAnchor,
                   1.0f / sqrtf(static_cast<float>(S::kProjections)),
                   m->tables.get(),
                   r.own.part<float>(refiner_part::kInputReciprocalScales),
                   r.own.part<float>(refiner_part::kInputOffsets),
                   m->codes[0].get()};
    status = runtime::parallel_for(session, runtime::kHvxThreads, height, input_row<kIndex>, &input);
    if (!status) return status;
    timer.lap(refine_stat::kInputMicroseconds);

    uint8_t * x = m->codes[0].get();
    uint8_t * middle = m->codes[1].get();
    uint8_t * y = m->codes[2].get();
    for (int block = 0; block < rv::kRefinerBlocks; block++) {
        runtime::StageTimer depthwise_timer(statistics);
        status = depthwise_int8::run<kHidden>(session, r.depthwise[block], x, height, width, kHidden, middle);
        if (!status) return status;
        depthwise_timer.lap(refine_stat::kDepthwiseMicroseconds);
        status = convolution_int8::run_codes<kHidden, 1, kHidden>(session, r.pointwise[block], middle, height, width, 0,
                                                                  y, kHidden);
        if (!status) return status;
        uint8_t * swap = x;
        x = y;
        y = swap;
    }
    timer.lap(refine_stat::kBlocksMicroseconds);

    status = convolution_int8::run_rows<kHidden, 1, rv::kHeadColumns>(session, r.head, x, height, width, m->head.get(),
                                                                      rv::kHeadColumns, rv::kHeadColumns);
    if (!status) return status;
    timer.lap(refine_stat::kHeadMicroseconds);
    UpdateJob update{m->head.get(), states, width, 1.0f / (kRefineInit * static_cast<float>(width)),
                     1.0f / (kRefineInit * static_cast<float>(height))};
    status = runtime::parallel_for(session, runtime::kHvxThreads, height, update_row, &update);
    if (!status) return status;
    timer.lap(refine_stat::kUpdateMicroseconds);
    return {};
}

}  // namespace

runtime::Status run_refine(runtime::Session & session, const RefineArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    const int H = 16 * state->patch_rows;
    const int W = 16 * state->patch_columns;
    if (!state->coarse_ready || !state->fine_ready[0] || !state->fine_ready[1] || state->fine_pixels != H * W ||
        a.values != H * W || a.warp == nullptr || a.confidence == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    Refiner refiners[rv::kRefinerScales];
    for (int index = 0; index < rv::kRefinerScales; index++) {
        const runtime::Status loaded =
            load_refiner(session, a.references + index * rv::kRefinerReferences, &refiners[index]);
        if (!loaded) return loaded;
    }

    runtime::StageTimer workspace_timer(a.statistics);
    RefineMemory * m = session.state<RefineMemory>();
    if (m == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    runtime::Status status = allocate_refine(m, H * W, H, W);
    if (!status) return status;
    workspace_timer.lap(refine_stat::kWorkspaceMicroseconds);

    // the coarse warp at 1/4 as the first scale's states
    int current = 0;
    {
        CoarseRows job{state->coarse.get(), m->states[current].get(), W / 4};
        status = runtime::parallel_for(session, runtime::kHvxThreads, H / 4, coarse_row, &job);
        if (!status) return status;
    }
    for (int index = 0; index < rv::kRefinerScales; index++) {
        if (index > 0) {
            runtime::StageTimer timer(a.statistics);
            status =
                resample_states(session, m, m->states[current].get(), H / kScales[index - 1], W / kScales[index - 1],
                                m->states[1 - current].get(), H / kScales[index], W / kScales[index]);
            if (!status) return status;
            current = 1 - current;
            timer.lap(index * refine_stat::kPerScale + refine_stat::kResampleMicroseconds);
        }
        const Refiner & r = refiners[index];
        const int fine_index = 2 - index;  // scale 4 reads the maps at 1/4
        const uint8_t * fine_a = state->fine[0].get() + fine_map_offset(H * W, fine_index);
        const uint8_t * fine_b = state->fine[1].get() + fine_map_offset(H * W, fine_index);
        float * states = m->states[current].get();
        int32_t * statistics = a.statistics + index * refine_stat::kPerScale;
        switch (index) {
            case 0:
                status = run_convolutions<0>(session, r, m, fine_a, fine_b, H, W, states, statistics);
                break;
            case 1:
                status = run_convolutions<1>(session, r, m, fine_a, fine_b, H, W, states, statistics);
                break;
            default:
                status = run_convolutions<2>(session, r, m, fine_a, fine_b, H, W, states, statistics);
                break;
        }
        if (!status) return status;
    }

    OutputJob output{m->states[current].get(), a.warp, a.confidence, W};
    status = runtime::parallel_for(session, runtime::kHvxThreads, H, output_row, &output);
    if (!status) return status;
    call_timer.lap(refine_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::romav2
