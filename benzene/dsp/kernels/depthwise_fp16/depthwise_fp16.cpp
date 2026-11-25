#include "dsp/kernels/depthwise_fp16/depthwise_fp16.h"

#include <cstddef>
#include <cstdint>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/runtime/thread_pool.h"

namespace benzene::kernels::depthwise_fp16 {
namespace {

using hvx::Vector;
using hvx::VectorPair;

constexpr int kMaximumChannelVectors = 16;  // 1024 channels
constexpr uint32_t kFetchBytes = 4096;      // an l2fetch's width and stride are 16-bit

// Output row y. The threads take the rows in order: the input row that row y + kHvxThreads adds to the window goes into
// L2 now.
void convolve_row(void * context, int y, int) {
    const Arguments & a = *static_cast<const Arguments *>(context);
    const int vectors = a.channels / 64;
    const int half = a.kernel / 2;
    const Vector<float> * biases = hvx::vectors(a.biases);
    Vector<float> sums[2 * kMaximumChannelVectors];
    if (const int ahead = y + runtime::kHvxThreads + half; ahead < a.height) {  // as lines of kFetchBytes
        const auto row_bytes = static_cast<uint32_t>(a.width * a.channels * sizeof(_Float16));
        hvx::prefetch_to_l2(a.input + static_cast<size_t>(ahead) * a.width * a.channels, kFetchBytes, kFetchBytes,
                            (row_bytes + kFetchBytes - 1) / kFetchBytes);
    }
    for (int x = 0; x < a.width; x++) {
        for (int v = 0; v < 2 * vectors; v++) sums[v] = biases[v];
        for (int ky = 0; ky < a.kernel; ky++) {
            const int row = y + ky - half;
            if (row < 0 || row >= a.height) continue;
            for (int kx = 0; kx < a.kernel; kx++) {
                const int column = x + kx - half;
                if (column < 0 || column >= a.width) continue;
                const Vector<_Float16> * input =
                    hvx::vectors(a.input + (static_cast<size_t>(row) * a.width + column) * a.channels);
                const Vector<float> * weights =
                    hvx::vectors(a.weights + static_cast<size_t>(ky * a.kernel + kx) * a.channels);
                for (int v = 0; v < vectors; v++) {
                    const VectorPair<float> values = to_float32(input[v]);
                    sums[2 * v] = sums[2 * v] + values.low() * weights[2 * v];
                    sums[2 * v + 1] = sums[2 * v + 1] + values.high() * weights[2 * v + 1];
                }
            }
        }
        Vector<_Float16> * output = hvx::vectors(a.output + (static_cast<size_t>(y) * a.width + x) * a.channels);
        for (int v = 0; v < vectors; v++) output[v] = to_float16(sums[2 * v], sums[2 * v + 1]);
    }
}

}  // namespace

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const Arguments & a = arguments;
    const auto aligned = [](const void * pointer) { return reinterpret_cast<uintptr_t>(pointer) % 128 == 0; };
    if (a.height < 1 || a.width < 1 || a.channels < 64 || a.channels % 64 != 0 ||
        a.channels > 64 * kMaximumChannelVectors || a.kernel < 1 || a.kernel % 2 == 0 || !aligned(a.input) ||
        !aligned(a.output) || !aligned(a.weights) || !aligned(a.biases)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    Arguments job = arguments;
    return runtime::parallel_for(session, runtime::kHvxThreads, a.height, convolve_row, &job);
}

}  // namespace benzene::kernels::depthwise_fp16
