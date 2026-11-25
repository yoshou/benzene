#include "dsp/kernels/layer_norm/layer_norm.h"

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/reductions.h"
#include "dsp/hvx/vector.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector_math/functions.h"

namespace benzene::kernels::layer_norm {
namespace {

using hvx::Mask;
using hvx::Vector;
using hvx::VectorPair;

constexpr int kMaximumVectors = kMaximumChannels / 32;
constexpr int kRowsPerItem = 16;
// The threads take the items in order: the item kHvxThreads on starts about when this one ends.
constexpr int kPrefetchItems = runtime::kHvxThreads;

bool f32_rows_valid(const float * rows, int stride, int channels) {
    return rows == nullptr || (reinterpret_cast<uintptr_t>(rows) % 128 == 0 && stride % 32 == 0 && stride >= channels);
}

bool f16_rows_valid(const _Float16 * rows, int stride, int channels) {
    return rows == nullptr || (reinterpret_cast<uintptr_t>(rows) % 64 == 0 && stride % 32 == 0 && stride >= channels);
}

bool rows_valid(const Rows & rows, int channels, bool optional) {
    if (rows.f32 == nullptr && rows.f16 == nullptr) return optional;
    if (rows.f32 != nullptr && rows.f16 != nullptr) return false;
    return rows.f32 != nullptr ? f32_rows_valid(rows.f32, rows.stride, channels)
                               : f16_rows_valid(rows.f16, rows.stride, channels);
}

// Rows [first, first + count) into L2: one 2D l2fetch (none for a stride past its 16-bit field).
void prefetch_rows(const Rows & rows, int first, int count, int channels) {
    const auto value_bytes = static_cast<uint32_t>(rows.f32 != nullptr ? sizeof(float) : sizeof(_Float16));
    const uint32_t stride_bytes = static_cast<uint32_t>(rows.stride) * value_bytes;
    if (stride_bytes > 0xFFFF) return;
    const void * start = rows.f32 != nullptr
                             ? static_cast<const void *>(rows.f32 + static_cast<size_t>(first) * rows.stride)
                             : static_cast<const void *>(rows.f16 + static_cast<size_t>(first) * rows.stride);
    hvx::prefetch_to_l2(start, static_cast<uint32_t>(channels) * value_bytes, stride_bytes,
                        static_cast<uint32_t>(count));
}

// x[i] = scale * vector i of the row (kAdd: x[i] += ...); an fp16 row's last vector may hold 32 values.
template <bool kAdd>
inline void load_row(const Rows & rows, int row, int vectors, Vector<float> scale, Vector<float> * x) {
    if (rows.f32 != nullptr) {
        const Vector<float> * source = hvx::vectors(rows.f32 + static_cast<size_t>(row) * rows.stride);
        for (int i = 0; i < vectors; i++) x[i] = kAdd ? x[i] + source[i] * scale : source[i];
        return;
    }
    const _Float16 * source = rows.f16 + static_cast<size_t>(row) * rows.stride;
    for (int i = 0; 2 * i < vectors; i++) {
        const VectorPair<float> pair = to_float32(hvx::load_unaligned(source + 64 * i));
        x[2 * i] = kAdd ? x[2 * i] + pair.low() * scale : pair.low();
        if (2 * i + 1 < vectors) x[2 * i + 1] = kAdd ? x[2 * i + 1] + pair.high() * scale : pair.high();
    }
}

// `vectors` fp32 vectors as an fp16 row at a 64-byte boundary (with an odd count, the last fp16 vector's second half
// is not written).
inline void store_f16_row(_Float16 * row, const Vector<float> * y, int vectors) {
    for (int i = 0; 2 * i + 1 < vectors; i++) hvx::store_unaligned(row + 64 * i, to_float16(y[2 * i], y[2 * i + 1]));
    if (vectors % 2 != 0) {
        const auto address = reinterpret_cast<uintptr_t>(row + 64 * (vectors / 2));
        const Vector<_Float16> values = to_float16(y[vectors - 1], Vector<float>::zero());
        const bool second_half = address % 128 != 0;
        store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}),
                     second_half ? !Mask::first_bytes(64) : Mask::first_bytes(64),
                     second_half ? rotate_right_bytes(values, 64) : values);
    }
}

// The 4 rows' sums of v[0 .. 3] in lanes 0 .. 3.
inline Vector<float> sums_of_four(const Vector<float> * v) {
    return hvx::collect_lane0_of_four(vector_math::sum_to_all_lanes(v[0]), vector_math::sum_to_all_lanes(v[1]),
                                      vector_math::sum_to_all_lanes(v[2]), vector_math::sum_to_all_lanes(v[3]));
}

// Rows in groups of 4: their means, then their variances (two passes) reduced together, 1 / sqrt on HVX.
void normalize_rows(void * context, int item, int) {
    const Arguments & a = *static_cast<const Arguments *>(context);
    const int vectors = a.channels / 32;
    const Vector<float> inverse_channels = Vector<float>::splat(1.0f / static_cast<float>(a.channels));
    const Vector<float> * gamma = hvx::vectors(a.gamma);
    const Vector<float> * beta = hvx::vectors(a.beta);
    const Vector<float> one = Vector<float>::splat(1.0f);
    const Vector<float> addend_scale = Vector<float>::splat(a.addend_scale);
    const bool addend = a.addend.f32 != nullptr || a.addend.f16 != nullptr;
    const int end = (item + 1) * kRowsPerItem < a.rows ? (item + 1) * kRowsPerItem : a.rows;
    Vector<float> x[4][kMaximumVectors];
    Vector<float> partial[4];
    alignas(128) float lanes[32];
    // The rows of the item kPrefetchItems on into L2: its input's now, its addend's after the first group (a thread's
    // l2fetch replaces its previous one).
    const int ahead = (item + kPrefetchItems) * kRowsPerItem;
    const int ahead_rows = ahead >= a.rows ? 0 : a.rows - ahead < kRowsPerItem ? a.rows - ahead : kRowsPerItem;
    if (ahead_rows != 0) prefetch_rows(a.input, ahead, ahead_rows, a.channels);

    for (int first = item * kRowsPerItem; first < end; first += 4) {
        if (addend && ahead_rows != 0 && first == item * kRowsPerItem + 4) {
            prefetch_rows(a.addend, ahead, ahead_rows, a.channels);
        }
        const int count = end - first < 4 ? end - first : 4;
        for (int r = 0; r < 4; r++) {
            partial[r] = Vector<float>::zero();
            if (r >= count) continue;
            const int row = first + r;
            load_row<false>(a.input, row, vectors, one, x[r]);
            if (addend) load_row<true>(a.addend, row, vectors, addend_scale, x[r]);
            if (a.sum != nullptr) {
                Vector<float> * sum = hvx::vectors(a.sum + static_cast<size_t>(row) * a.sum_stride);
                for (int i = 0; i < vectors; i++) sum[i] = x[r][i];
            }
            if (a.sum_f16 != nullptr) {
                store_f16_row(a.sum_f16 + static_cast<size_t>(row) * a.sum_f16_stride, x[r], vectors);
            }
            for (int i = 0; i < vectors; i++) partial[r] = partial[r] + x[r][i];
        }
        hvx::store(lanes, sums_of_four(partial) * inverse_channels);
        for (int r = 0; r < count; r++) {
            const Vector<float> negative_mean = Vector<float>::splat(-lanes[r]);
            partial[r] = Vector<float>::zero();
            for (int i = 0; i < vectors; i++) {
                x[r][i] = x[r][i] + negative_mean;
                partial[r] = partial[r] + x[r][i] * x[r][i];
            }
        }
        hvx::store(lanes, vector_math::precise_reciprocal_square_root(sums_of_four(partial) * inverse_channels +
                                                                      Vector<float>::splat(a.epsilon)));
        for (int r = 0; r < count; r++) {
            const int row = first + r;
            const Vector<float> inverse_std = Vector<float>::splat(lanes[r]);
            for (int i = 0; i < vectors; i++) {
                const Vector<float> y = x[r][i] * inverse_std * gamma[i] + beta[i];
                x[r][i] = a.gelu ? vector_math::gelu_erf(y) : y;
            }
            if (a.f32 != nullptr) {
                Vector<float> * out = hvx::vectors(a.f32 + static_cast<size_t>(row) * a.f32_stride);
                for (int i = 0; i < vectors; i++) out[i] = x[r][i];
            }
            const int output_row = a.output_map != nullptr ? a.output_map[row] : row;
            if (output_row < 0) continue;
            if (a.f16 != nullptr) store_f16_row(a.f16 + static_cast<size_t>(output_row) * a.f16_stride, x[r], vectors);
            if (a.f16_with_positions != nullptr) {
                const Vector<float> * positions =
                    hvx::vectors(a.positions + static_cast<size_t>(row) * a.positions_stride);
                for (int i = 0; i < vectors; i++) x[r][i] = x[r][i] + positions[i];
                store_f16_row(a.f16_with_positions + static_cast<size_t>(output_row) * a.f16_stride, x[r], vectors);
            }
        }
    }
}

bool arguments_supported(const Arguments & a) {
    if (a.rows < 1 || a.channels < 32 || a.channels % 32 != 0 || a.channels > kMaximumChannels) return false;
    if (!rows_valid(a.input, a.channels, false) || !rows_valid(a.addend, a.channels, true)) return false;
    if (a.gamma == nullptr || a.beta == nullptr || reinterpret_cast<uintptr_t>(a.gamma) % 128 != 0 ||
        reinterpret_cast<uintptr_t>(a.beta) % 128 != 0) {
        return false;
    }
    if (!f32_rows_valid(a.sum, a.sum_stride, a.channels) || !f32_rows_valid(a.f32, a.f32_stride, a.channels) ||
        !f16_rows_valid(a.sum_f16, a.sum_f16_stride, a.channels)) {
        return false;
    }
    if (a.f16_with_positions != nullptr &&
        (a.positions == nullptr || !f32_rows_valid(a.positions, a.positions_stride, a.channels))) {
        return false;
    }
    if (a.f16 == nullptr && a.f16_with_positions == nullptr && a.f32 == nullptr) return false;
    return f16_rows_valid(a.f16, a.f16_stride, a.channels) &&
           f16_rows_valid(a.f16_with_positions, a.f16_stride, a.channels);
}

}  // namespace

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    if (!arguments_supported(arguments)) return std::unexpected(runtime::Error::kBadParameter);
    Arguments job = arguments;
    return runtime::parallel_for(session, runtime::kHvxThreads, (arguments.rows + kRowsPerItem - 1) / kRowsPerItem,
                                 normalize_rows, &job);
}

}  // namespace benzene::kernels::layer_norm
