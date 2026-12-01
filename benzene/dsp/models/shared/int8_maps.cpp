#include "dsp/models/shared/int8_maps.h"

#include <cmath>
#include <cstring>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/vector.h"
#include "dsp/runtime/thread_pool.h"

namespace benzene::models::int8_maps {
namespace {

using hvx::Mask;
using hvx::VectorPair;

struct PoolJob {
    const uint8_t * input;
    int width;
    int channels;
    int input_stride;
    uint8_t * output;
};

inline Vector<uint8_t> window_maximum(const uint8_t * a, const uint8_t * b, const uint8_t * c, const uint8_t * d) {
    return max(max(hvx::load_unaligned(a), hvx::load_unaligned(b)),
               max(hvx::load_unaligned(c), hvx::load_unaligned(d)));
}

void pool_row(void * context, int y, int) {
    const auto * job = static_cast<const PoolJob *>(context);
    const int output_width = job->width / 2;
    const int channels = job->channels;
    const size_t stride = job->input_stride;
    const uint8_t * top = job->input + static_cast<size_t>(2 * y) * job->width * stride;
    const uint8_t * bottom = top + static_cast<size_t>(job->width) * stride;
    uint8_t * out = job->output + static_cast<size_t>(y) * output_width * channels;

    int x = 0;
    if (channels == 64) {
        const Mask first_half = Mask::first_bytes(64);
        for (; x + 1 < output_width; x += 2) {
            const uint8_t * a = top + static_cast<size_t>(2 * x) * stride;
            const uint8_t * c = bottom + static_cast<size_t>(2 * x) * stride;
            const Vector<uint8_t> left = window_maximum(a, a + stride, c, c + stride);
            const Vector<uint8_t> right =
                window_maximum(a + 2 * stride, a + 3 * stride, c + 2 * stride, c + 3 * stride);
            store_unaligned(out + static_cast<size_t>(x) * 64, select(first_half, left, rotate_right_bytes(right, 64)));
        }
    } else if (channels % 128 == 0) {
        for (; x < output_width; x++) {
            const uint8_t * a = top + static_cast<size_t>(2 * x) * stride;
            const uint8_t * c = bottom + static_cast<size_t>(2 * x) * stride;
            for (int k = 0; k < channels; k += 128) {
                store_unaligned(out + static_cast<size_t>(x) * channels + k,
                                window_maximum(a + k, a + stride + k, c + k, c + stride + k));
            }
        }
    }

    for (; x < output_width; x++) {
        const uint8_t * a = top + static_cast<size_t>(2 * x) * job->input_stride;
        const uint8_t * b = a + job->input_stride;
        const uint8_t * c = bottom + static_cast<size_t>(2 * x) * job->input_stride;
        const uint8_t * d = c + job->input_stride;
        uint8_t * o = out + static_cast<size_t>(x) * channels;
        for (int k = 0; k < channels; k += 64) {
            const Vector<uint8_t> m = window_maximum(a + k, b + k, c + k, d + k);
            alignas(128) uint8_t bytes[128];
            store(bytes, m);
            memcpy(o + k, bytes, 64);
        }
    }
}

constexpr int kConcatenateItemPixels = 256;

struct ConcatenationJob {
    const uint8_t * first;
    int first_channels;
    const uint8_t * second;
    int second_channels;
    int pixels;
    uint8_t * output;
    int output_channels;
};

void concatenate_pixels(void * context, int item, int) {
    const auto * job = static_cast<const ConcatenationJob *>(context);
    const int end =
        (item + 1) * kConcatenateItemPixels < job->pixels ? (item + 1) * kConcatenateItemPixels : job->pixels;
    const int tail = job->output_channels - job->first_channels - job->second_channels;

    int p = item * kConcatenateItemPixels;
    if (job->first_channels == 64 && job->second_channels == 64 && job->output_channels == 128) {
        const Mask first_half = Mask::first_bytes(64);
        for (; p < end; p++) {
            const Vector<uint8_t> first = hvx::load_unaligned(job->first + static_cast<size_t>(p) * 64);
            const Vector<uint8_t> second = hvx::load_unaligned(job->second + static_cast<size_t>(p) * 64);
            store_unaligned(job->output + static_cast<size_t>(p) * 128,
                            select(first_half, first, rotate_right_bytes(second, 64)));
        }
    } else if (job->first_channels == 32 && job->second_channels == 32 && job->output_channels == 64) {
        for (; p + 1 < end; p += 2) {
            const Vector<uint8_t> first = hvx::load_unaligned(job->first + static_cast<size_t>(p) * 32);
            const Vector<uint8_t> second = hvx::load_unaligned(job->second + static_cast<size_t>(p) * 32);
            store_unaligned(job->output + static_cast<size_t>(p) * 64, interleave_chunks<32>(second, first).low());
        }
    }

    for (; p < end; p++) {
        uint8_t * o = job->output + static_cast<size_t>(p) * job->output_channels;
        memcpy(o, job->first + static_cast<size_t>(p) * job->first_channels, job->first_channels);
        memcpy(o + job->first_channels, job->second + static_cast<size_t>(p) * job->second_channels,
               job->second_channels);
        if (tail > 0) memset(o + job->first_channels + job->second_channels, 0, tail);
    }
}

}  // namespace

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

runtime::Status max_pool(runtime::Session & session, const uint8_t * input, int height, int width, int channels,
                         int input_stride, uint8_t * output) {
    if (height < 2 || width < 2 || channels % 64 != 0 || input_stride < channels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    PoolJob job{input, width, channels, input_stride, output};
    return runtime::parallel_for(session, runtime::kHvxThreads, height / 2, pool_row, &job);
}

runtime::Status concatenate(runtime::Session & session, const uint8_t * first, int first_channels,
                            const uint8_t * second, int second_channels, int pixels, uint8_t * output,
                            int output_channels) {
    if (first_channels + second_channels > output_channels) return std::unexpected(runtime::Error::kBadParameter);
    ConcatenationJob job{first, first_channels, second, second_channels, pixels, output, output_channels};
    const int items = (pixels + kConcatenateItemPixels - 1) / kConcatenateItemPixels;
    return runtime::parallel_for(session, runtime::kHvxThreads, items, concatenate_pixels, &job);
}

}  // namespace benzene::models::int8_maps
