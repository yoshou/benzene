#include "dsp/models/xfeat/xfeat.h"

#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstring>
#include <utility>

#include <hexagon_protos.h>
#include <hexagon_types.h>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/feature_slots.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/cell_heatmap.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/models/modules/score_sort.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::xfeat {
namespace {

namespace tensor = protocol::xfeat::tensor;
namespace stat = protocol::xfeat::stat;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
namespace convolution_int8 = kernels::convolution_int8;

constexpr int kVectorBytes = 128;
constexpr int kMapSlackPixels = 8;
constexpr int kLogitColumns = 96;
constexpr int kReliabilityColumns = 32;
constexpr int kMaximumSide = 4096;
constexpr int kBands = runtime::kHvxThreads;

constexpr int kHeatmapInputItemCells = 64;
constexpr int kReliabilityItemCells = 256;
constexpr int kSampleItemKeypoints = 8;

constexpr size_t padded_image_row_bytes(int width) {
    return (static_cast<size_t>(width) + kVectorBytes - 1) / kVectorBytes * kVectorBytes + kVectorBytes;
}

inline float sample_coordinate(int k, int size, int map_size) {
    const float ratio = static_cast<float>(k) / static_cast<float>(size - 1);
    const float doubled = 2.0f * ratio;
    const float grid = doubled - 1.0f;
    const float shifted = grid + 1.0f;
    const float scaled = shifted * static_cast<float>(map_size);
    const float lowered = scaled - 1.0f;
    return lowered * 0.5f;
}

struct SampleTaps {
    int nearest;
    int first;
    float first_weight;
    float second_weight;
};

SampleTaps sample_taps(int k, int size) {
    SampleTaps taps;
    taps.nearest = Q6_R_convert_sf2w_R(sample_coordinate(k, size, size));
    const float position = sample_coordinate(k, size, size / 8);
    const int truncated = static_cast<int>(position);
    taps.first = static_cast<float>(truncated) > position ? truncated - 1 : truncated;
    const float first = static_cast<float>(taps.first);
    taps.first_weight = (first + 1.0f) - position;
    taps.second_weight = position - first;
    return taps;
}

struct ImageCopyJob {
    const uint8_t * source;
    uint8_t * rows;
    size_t row_bytes;
    int height;
    int width;
};

void copy_image_band(const ImageCopyJob & job, int band) {
    if (band == 0) memset(job.rows - job.row_bytes, 0, job.row_bytes);
    if (band == kBands - 1) memset(job.rows + static_cast<size_t>(job.height) * job.row_bytes, 0, job.row_bytes);
    for (int y = job.height * band / kBands; y < job.height * (band + 1) / kBands; y++) {
        uint8_t * row = job.rows + static_cast<size_t>(y) * job.row_bytes;
        memcpy(row, job.source + static_cast<size_t>(y) * job.width, static_cast<size_t>(job.width));
        memset(row + job.width, 0, job.row_bytes - job.width);
    }
}

constexpr int kOnes = 0x01010101;

struct ImageNormalization {
    float mean;
    float inverse_std;
};

struct LayerTensor {
    const int32_t * weights;
    const float * constants;
};

LayerTensor layer_tensor(const uint8_t * tensor, int weight_words) {
    return {reinterpret_cast<const int32_t *>(tensor),
            reinterpret_cast<const float *>(tensor + scalar::round_up(4 * weight_words, kVectorBytes))};
}

inline Vector<int32_t> requantize(Vector<int32_t> acc, Vector<float> m, Vector<float> b) {
    return truncate_to_int32(to_float(acc) * m + b);
}

inline Vector<int32_t> requantize_clamped(Vector<int32_t> acc, Vector<float> m, Vector<float> b) {
    const Vector<float> v = to_float(acc) * m + b;
    return truncate_to_int32(min(max(v, -256.0f), 512.0f));
}

inline Vector<uint8_t> previous_pixels(Vector<uint8_t> current, Vector<uint8_t> previous) {
    return slide_up(current, previous, 4);
}
inline Vector<uint8_t> next_pixels(Vector<uint8_t> current, Vector<uint8_t> next) {
    return slide_down(next, current, 4);
}

struct ImageSums {
    uint64_t sums[kBands];
    uint64_t squares[kBands];
};

void sum_band(const uint8_t * rows, int row_bytes, int height, int band, ImageSums * image_sums) {
    const int first = height * band / kBands;
    const int end = height * (band + 1) / kBands;
    Vector<uint32_t> sums = Vector<uint32_t>::zero();
    Vector<uint32_t> squares = Vector<uint32_t>::zero();

    for (int y = first; y < end; y++) {
        const auto * row = vector::vectors(rows + static_cast<size_t>(y) * row_bytes);
        for (int v = 0; v < row_bytes / kVectorBytes; v++) {
            sums = dot_product_accumulate_scalar(sums, row[v], kOnes);
            squares = dot_product_accumulate(squares, row[v], row[v]);
        }
    }

    alignas(128) uint32_t sum_lanes[32];
    alignas(128) uint32_t square_lanes[32];
    store(sum_lanes, sums);
    store(square_lanes, squares);
    uint64_t sum = 0;
    uint64_t square = 0;
    for (int lane = 0; lane < 32; lane++) {
        sum += sum_lanes[lane];
        square += square_lanes[lane];
    }
    image_sums->sums[band] = sum;
    image_sums->squares[band] = square;
}

struct Layer0Constants {
    int32_t weights[4][3];
    float multipliers[4];
    float biases[4][9];
};

struct Layer0Job {
    const uint8_t * image;
    int row_bytes;
    int height;
    int width;
    uint8_t * output;
    const Layer0Constants * constants;
};

inline void window_words(const uint8_t * row, int x0, Vector<uint8_t> words[4]) {
    const Vector<uint8_t> current = vector::load(row + x0);
    const Vector<uint8_t> previous = x0 > 0 ? vector::load(row + x0 - kVectorBytes) : Vector<uint8_t>::zero();
    const Vector<uint8_t> next = vector::load(row + x0 + kVectorBytes);
    const Vector<uint8_t> left = slide_up(current, previous, 1);
    const Vector<uint8_t> right = slide_down(next, current, 1);

    const VectorPair<uint8_t> left_center = interleave(current, left);
    const VectorPair<uint8_t> right_zero = interleave(Vector<uint8_t>::zero(), right);
    const VectorPair<uint8_t> low = interleave_chunks<2>(right_zero.low(), left_center.low());
    const VectorPair<uint8_t> high = interleave_chunks<2>(right_zero.high(), left_center.high());
    words[0] = low.low();
    words[1] = low.high();
    words[2] = high.low();
    words[3] = high.high();
}

void layer0_row(const Layer0Job * job, int y) {
    const Layer0Constants * constants = job->constants;
    const int width = job->width;
    const int row_class = y == 0 ? 0 : y == job->height - 1 ? 2 : 1;

    const Mask first_lane = Mask::first_bytes(4);
    const Mask last_lane = !Mask::first_bytes(124);
    Vector<float> multipliers[4];
    Vector<float> middle[4];
    Vector<float> first[4];
    Vector<float> last[4];
    for (int n = 0; n < 4; n++) {
        multipliers[n] = Vector<float>::splat(constants->multipliers[n]);
        middle[n] = Vector<float>::splat(constants->biases[n][3 * row_class + 1]);
        first[n] = select(first_lane, Vector<float>::splat(constants->biases[n][3 * row_class]), middle[n]);
        last[n] = select(last_lane, Vector<float>::splat(constants->biases[n][3 * row_class + 2]), middle[n]);
    }

    const uint8_t * rows[3];
    for (int r = 0; r < 3; r++) rows[r] = job->image + static_cast<ptrdiff_t>(y - 1 + r) * job->row_bytes;
    auto * output = vector::vectors(job->output + static_cast<size_t>(y) * width * 4);
    for (int x0 = 0; x0 < width; x0 += 128) {
        Vector<uint8_t> windows[3][4];
        for (int r = 0; r < 3; r++) window_words(rows[r], x0, windows[r]);

        const int groups = width - x0 >= 128 ? 4 : (width - x0) / 32;
        for (int g = 0; g < groups; g++) {
            const int x = x0 + 32 * g;
            const Vector<float> * biases = x == 0 ? first : x + 32 == width ? last : middle;
            Vector<int32_t> q[4];
#pragma clang loop unroll(full)
            for (int n = 0; n < 4; n++) {
                Vector<int32_t> acc = Vector<int32_t>::zero();
#pragma clang loop unroll(full)
                for (int r = 0; r < 3; r++)
                    acc = dot_product_accumulate_scalar(acc, windows[r][g], constants->weights[n][r]);
                q[n] = requantize_clamped(acc, multipliers[n], biases[n]);
            }
            output[x / 32] = pack_to_uint8_interleaved(q[0], q[1], q[2], q[3]);
        }
    }
}

struct EightChannelConstants {
    Vector<float> multipliers[8];
    Vector<float> biases[8];
};

struct EightChannelJob {
    const uint8_t * input;
    int input_width;
    uint8_t * output;
    int output_width;
    const int32_t * weights;
    const EightChannelConstants * constants;
};

inline void store_eight_channels(const EightChannelJob * job, const Vector<int32_t> acc[8], Vector<uint8_t> * output,
                                 int pixels) {
    Vector<int32_t> q[8];
#pragma clang loop unroll(full)
    for (int n = 0; n < 8; n++) q[n] = requantize(acc[n], job->constants->multipliers[n], job->constants->biases[n]);
    const Vector<uint8_t> low = pack_to_uint8_interleaved(q[0], q[1], q[2], q[3]);
    const Vector<uint8_t> high = pack_to_uint8_interleaved(q[4], q[5], q[6], q[7]);
    const VectorPair<uint8_t> words = interleave_chunks<4>(high, low);
    output[0] = words.low();
    if (pixels > 16) output[1] = words.high();
}

void layer1_row(const EightChannelJob * job, int y) {
    const size_t input_row_words = static_cast<size_t>(job->input_width);
    const int32_t * weights = job->weights;
    const Vector<uint8_t> * rows[3];
    for (int r = 0; r < 3; r++) {
        rows[r] = vector::vectors(job->input) +
                  static_cast<ptrdiff_t>(2 * y - 1 + r) * static_cast<ptrdiff_t>(input_row_words / 32);
    }
    auto * output = vector::vectors(job->output + static_cast<size_t>(y) * job->output_width * 8);
    Vector<uint8_t> previous_odd[3] = {Vector<uint8_t>::zero(), Vector<uint8_t>::zero(), Vector<uint8_t>::zero()};

    for (int group = 0; group * 32 < job->output_width; group++) {
        Vector<uint8_t> taps[9];
#pragma clang loop unroll(full)
        for (int r = 0; r < 3; r++) {
            const VectorPair<uint8_t> pixels = deinterleave_chunks<4>(rows[r][2 * group + 1], rows[r][2 * group]);
            const Vector<uint8_t> even = pixels.low();
            const Vector<uint8_t> odd = pixels.high();
            taps[3 * r] = previous_pixels(odd, previous_odd[r]);
            taps[3 * r + 1] = even;
            taps[3 * r + 2] = odd;
            previous_odd[r] = odd;
        }

        Vector<int32_t> acc[8];
#pragma clang loop unroll(full)
        for (int n = 0; n < 8; n++) {
            acc[n] = Vector<int32_t>::zero();
#pragma clang loop unroll(full)
            for (int t = 0; t < 9; t++) acc[n] = dot_product_accumulate_scalar(acc[n], taps[t], weights[9 * n + t]);
        }
        store_eight_channels(job, acc, output + 2 * group, job->output_width - 32 * group);
    }
}

void layer2_row(const EightChannelJob * job, int y) {
    const int32_t * weights = job->weights;
    const int groups = (job->output_width + 31) / 32;
    const int last_pixels = job->output_width - 32 * (groups - 1);
    const Mask last_lanes{Q6_Q_vsetq2_R(4 * last_pixels)};
    const Vector<uint8_t> * rows[3];
    for (int r = 0; r < 3; r++) {
        rows[r] = vector::vectors(job->input) +
                  static_cast<ptrdiff_t>(y - 1 + r) * static_cast<ptrdiff_t>(job->input_width / 16);
    }
    auto * output = vector::vectors(job->output + static_cast<size_t>(y) * job->output_width * 8);

    Vector<uint8_t> previous[3][2];
    Vector<uint8_t> current[3][2];
    Vector<uint8_t> next[3][2];
#pragma clang loop unroll(full)
    for (int r = 0; r < 3; r++) {
        const VectorPair<uint8_t> words = deinterleave_chunks<4>(rows[r][1], rows[r][0]);
        previous[r][0] = Vector<uint8_t>::zero();
        previous[r][1] = Vector<uint8_t>::zero();
        current[r][0] = words.low();
        current[r][1] = words.high();
    }

    for (int group = 0; group < groups; group++) {
        if (group + 1 == groups && last_pixels < 32) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 3; r++) {
                current[r][0] = select(last_lanes, current[r][0], Vector<uint8_t>::zero());
                current[r][1] = select(last_lanes, current[r][1], Vector<uint8_t>::zero());
            }
        }

#pragma clang loop unroll(full)
        for (int r = 0; r < 3; r++) {
            if (group + 1 < groups) {
                const VectorPair<uint8_t> words =
                    deinterleave_chunks<4>(rows[r][2 * group + 3], rows[r][2 * group + 2]);
                next[r][0] = words.low();
                next[r][1] = words.high();
            } else {
                next[r][0] = Vector<uint8_t>::zero();
                next[r][1] = Vector<uint8_t>::zero();
            }
        }

        Vector<uint8_t> taps[9][2];
#pragma clang loop unroll(full)
        for (int r = 0; r < 3; r++) {
#pragma clang loop unroll(full)
            for (int c = 0; c < 2; c++) {
                taps[3 * r][c] = previous_pixels(current[r][c], previous[r][c]);
                taps[3 * r + 1][c] = current[r][c];
                taps[3 * r + 2][c] = next_pixels(current[r][c], next[r][c]);
            }
        }

        Vector<int32_t> acc[8];
#pragma clang loop unroll(full)
        for (int n = 0; n < 8; n++) {
            acc[n] = Vector<int32_t>::zero();
#pragma clang loop unroll(full)
            for (int t = 0; t < 9; t++) {
                acc[n] = dot_product_accumulate_scalar(acc[n], taps[t][0], weights[18 * n + 2 * t]);
                acc[n] = dot_product_accumulate_scalar(acc[n], taps[t][1], weights[18 * n + 2 * t + 1]);
            }
        }
        store_eight_channels(job, acc, output + 2 * group, job->output_width - 32 * group);

#pragma clang loop unroll(full)
        for (int r = 0; r < 3; r++) {
#pragma clang loop unroll(full)
            for (int c = 0; c < 2; c++) {
                previous[r][c] = current[r][c];
                current[r][c] = next[r][c];
            }
        }
    }
}

struct Layer3Constants {
    Vector<float> scales[24];
    Vector<float> biases[24];
    Vector<float> skip_multipliers[24];
    Vector<float> skip_offsets[24];
    Vector<float> inverse_scales[24];
};

struct Layer3Job {
    const uint8_t * input;
    int input_width;
    const uint8_t * image;
    int image_row_bytes;
    uint8_t * output;
    int output_width;
    const int32_t * weights;
    const Layer3Constants * constants;
};

inline void store_block2_input(const Layer3Job * job, const Vector<int32_t> acc[24], HVX_Vector block_sums,
                               Vector<uint8_t> * output, int pixels) {
    const Vector<float> sums = to_float(Vector<int32_t>{block_sums});
    const Vector<float> half_offset = Vector<float>::splat(128.5f);
    const Layer3Constants * constants = job->constants;
    Vector<int32_t> q[24];
#pragma clang loop unroll(full)
    for (int n = 0; n < 24; n++) {
        const Vector<float> x1 =
            max(to_float(acc[n]) * constants->scales[n] + constants->biases[n], Vector<float>::zero());
        const Vector<float> skip = sums * constants->skip_multipliers[n] + constants->skip_offsets[n];
        const Vector<float> t = x1 + skip;
        q[n] = truncate_to_int32(t * constants->inverse_scales[n] + half_offset);
    }

    Vector<uint8_t> words[8];
#pragma clang loop unroll(full)
    for (int g = 0; g < 6; g++)
        words[g] = pack_to_uint8_interleaved(q[4 * g], q[4 * g + 1], q[4 * g + 2], q[4 * g + 3]);
    words[6] = reinterpret<uint8_t>(Vector<uint32_t>::splat_bits(0x80808080u));
    words[7] = words[6];

    VectorPair<uint8_t> pairs[4];
#pragma clang loop unroll(full)
    for (int p = 0; p < 4; p++) pairs[p] = interleave_chunks<4>(words[2 * p + 1], words[2 * p]);

    VectorPair<uint8_t> quads[4];
#pragma clang loop unroll(full)
    for (int half = 0; half < 2; half++) {
        quads[2 * half] =
            interleave_chunks<8>(half ? pairs[1].high() : pairs[1].low(), half ? pairs[0].high() : pairs[0].low());
        quads[2 * half + 1] =
            interleave_chunks<8>(half ? pairs[3].high() : pairs[3].low(), half ? pairs[2].high() : pairs[2].low());
    }

    Vector<uint8_t> vectors[8];
#pragma clang loop unroll(full)
    for (int half = 0; half < 2; half++) {
        const VectorPair<uint8_t> first = interleave_chunks<16>(quads[2 * half + 1].low(), quads[2 * half].low());
        const VectorPair<uint8_t> second = interleave_chunks<16>(quads[2 * half + 1].high(), quads[2 * half].high());
        vectors[4 * half] = first.low();
        vectors[4 * half + 1] = first.high();
        vectors[4 * half + 2] = second.low();
        vectors[4 * half + 3] = second.high();
    }

    if (pixels >= 32) {
#pragma clang loop unroll(full)
        for (int v = 0; v < 8; v++) output[v] = vectors[v];
    } else {
        for (int v = 0; v < pixels / 4; v++) output[v] = vectors[v];
    }
}

void layer3_row(const Layer3Job * job, int y) {
    const int32_t * weights = job->weights;
    const Vector<uint8_t> * rows[3];
    for (int r = 0; r < 3; r++) {
        rows[r] = vector::vectors(job->input) +
                  static_cast<ptrdiff_t>(2 * y - 1 + r) * static_cast<ptrdiff_t>(job->input_width / 16);
    }
    const uint8_t * image_rows = job->image + static_cast<size_t>(4 * y) * job->image_row_bytes;
    auto * output = vector::vectors(job->output + static_cast<size_t>(y) * job->output_width * 32);
    Vector<uint8_t> previous_odd[3][2] = {};

    for (int group = 0; group * 32 < job->output_width; group++) {
        Vector<uint8_t> taps[9][2];
#pragma clang loop unroll(full)
        for (int r = 0; r < 3; r++) {
            const Vector<uint8_t> * words = rows[r] + 4 * group;
            const VectorPair<uint8_t> first = deinterleave_chunks<4>(words[1], words[0]);
            const VectorPair<uint8_t> second = deinterleave_chunks<4>(words[3], words[2]);
#pragma clang loop unroll(full)
            for (int c = 0; c < 2; c++) {
                const VectorPair<uint8_t> pixels =
                    deinterleave_chunks<4>(c ? second.high() : second.low(), c ? first.high() : first.low());
                const Vector<uint8_t> even = pixels.low();
                const Vector<uint8_t> odd = pixels.high();
                taps[3 * r][c] = previous_pixels(odd, previous_odd[r][c]);
                taps[3 * r + 1][c] = even;
                taps[3 * r + 2][c] = odd;
                previous_odd[r][c] = odd;
            }
        }

        Vector<int32_t> acc[24];
#pragma clang loop unroll(full)
        for (int n = 0; n < 24; n++) {
            acc[n] = Vector<int32_t>::zero();
#pragma clang loop unroll(full)
            for (int t = 0; t < 9; t++) {
                acc[n] = dot_product_accumulate_scalar(acc[n], taps[t][0], weights[18 * n + 2 * t]);
                acc[n] = dot_product_accumulate_scalar(acc[n], taps[t][1], weights[18 * n + 2 * t + 1]);
            }
        }

        Vector<int32_t> block_sums = Vector<int32_t>::zero();
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            block_sums = dot_product_accumulate_scalar(
                block_sums, vector::load(image_rows + static_cast<size_t>(r) * job->image_row_bytes + 128 * group),
                kOnes);
        }
        store_block2_input(job, acc, block_sums.bits, output + 8 * group, job->output_width - 32 * group);
    }
}

struct SpaceToDepthJob {
    const uint8_t * image;
    size_t row_bytes;
    int cell_columns;
    uint8_t * cells;
};

void space_to_depth_row(const SpaceToDepthJob * job, int cell_y) {
    const uint8_t * rows = job->image + static_cast<size_t>(8 * cell_y) * job->row_bytes;
    auto * output = vector::vectors(job->cells + static_cast<size_t>(cell_y) * job->cell_columns * 64);

    for (int chunk = 0; chunk * 16 < job->cell_columns; chunk++) {
        Vector<uint8_t> r[8];
        for (int k = 0; k < 8; k++) r[k] = vector::load(rows + k * job->row_bytes + 128 * chunk);

        VectorPair<uint8_t> pairs[4];
        for (int k = 0; k < 4; k++) pairs[k] = interleave_chunks<8>(r[2 * k + 1], r[2 * k]);

        VectorPair<uint8_t> quads[4];
        for (int half = 0; half < 2; half++) {
            quads[2 * half] =
                interleave_chunks<16>(half ? pairs[1].high() : pairs[1].low(), half ? pairs[0].high() : pairs[0].low());
            quads[2 * half + 1] =
                interleave_chunks<16>(half ? pairs[3].high() : pairs[3].low(), half ? pairs[2].high() : pairs[2].low());
        }

        const int cells = job->cell_columns - 16 * chunk < 16 ? job->cell_columns - 16 * chunk : 16;
        Vector<uint8_t> out[8];
        for (int half = 0; half < 2; half++) {
            const VectorPair<uint8_t> first = interleave_chunks<32>(quads[2 * half + 1].low(), quads[2 * half].low());
            const VectorPair<uint8_t> second =
                interleave_chunks<32>(quads[2 * half + 1].high(), quads[2 * half].high());
            out[4 * half] = first.low();
            out[4 * half + 1] = first.high();
            out[4 * half + 2] = second.low();
            out[4 * half + 3] = second.high();
        }
        for (int v = 0; v < (cells + 1) / 2; v++) output[8 * chunk + v] = out[v];
    }
}

struct FusionJob {
    const uint8_t * x3;
    const uint8_t * x4;
    const uint8_t * x5;
    uint8_t * output;
    int height;
    int width;
    Vector<float> scales[3][2];
};

struct UpsampleTap {
    int first;
    int second;
    float first_weight;
    float second_weight;
};

UpsampleTap upsample_tap(int i, int factor, int size) {
    const float source = (static_cast<float>(i) + 0.5f) / static_cast<float>(factor) - 0.5f;
    const float clamped = source < 0.0f ? 0.0f : source;
    const int first = static_cast<int>(clamped);
    const float lambda = clamped - static_cast<float>(first);
    return {first, first < size - 1 ? first + 1 : first, 1.0f - lambda, lambda};
}

inline void channels_f32(const uint8_t * pixel, Vector<float> * out) {
    const VectorPair<uint16_t> halfwords = widen(vector::load_unaligned(pixel));
    const VectorPair<uint32_t> words = widen(halfwords.low());
    out[0] = to_float(reinterpret<int32_t>(words.low()));
    out[1] = to_float(reinterpret<int32_t>(words.high()));
}

inline void bilinear_channels(const uint8_t * map, int width, const UpsampleTap & row, const UpsampleTap & column,
                              Vector<float> * out) {
    Vector<float> a[2];
    Vector<float> b[2];
    Vector<float> c[2];
    Vector<float> d[2];
    channels_f32(map + (static_cast<size_t>(row.first) * width + column.first) * 64, a);
    channels_f32(map + (static_cast<size_t>(row.first) * width + column.second) * 64, b);
    channels_f32(map + (static_cast<size_t>(row.second) * width + column.first) * 64, c);
    channels_f32(map + (static_cast<size_t>(row.second) * width + column.second) * 64, d);

    const Vector<float> w0 = Vector<float>::splat(column.first_weight);
    const Vector<float> w1 = Vector<float>::splat(column.second_weight);
    const Vector<float> h0 = Vector<float>::splat(row.first_weight);
    const Vector<float> h1 = Vector<float>::splat(row.second_weight);
    for (int k = 0; k < 2; k++) {
        const Vector<float> top = w0 * a[k] + w1 * b[k];
        const Vector<float> bottom = w0 * c[k] + w1 * d[k];
        out[k] = h0 * top + h1 * bottom;
    }
}

void fusion_row(const FusionJob * job, int y) {
    const int width = job->width;
    const UpsampleTap row4 = upsample_tap(y, 2, job->height / 2);
    const UpsampleTap row5 = upsample_tap(y, 4, job->height / 4);
    const Vector<float> half = Vector<float>::splat(0.5f);

    for (int x = 0; x < width; x += 2) {
        Vector<int32_t> q[2][2];
        for (int p = 0; p < 2; p++) {
            Vector<float> x3[2];
            Vector<float> u4[2];
            Vector<float> u5[2];
            channels_f32(job->x3 + (static_cast<size_t>(y) * width + x + p) * 64, x3);
            bilinear_channels(job->x4, width / 2, row4, upsample_tap(x + p, 2, width / 2), u4);
            bilinear_channels(job->x5, width / 4, row5, upsample_tap(x + p, 4, width / 4), u5);
            for (int k = 0; k < 2; k++) {
                const Vector<float> a = x3[k] * job->scales[0][k];
                const Vector<float> b = u4[k] * job->scales[1][k];
                const Vector<float> c = u5[k] * job->scales[2][k];
                const Vector<float> v = a + b + c + half;
                q[p][k] = truncate_to_int32(v);
            }
        }

        const Vector<int16_t> first = pack_to_int16_saturating(q[0][1], q[0][0]);
        const Vector<int16_t> second = pack_to_int16_saturating(q[1][1], q[1][0]);
        store(job->output + (static_cast<size_t>(y) * width + x) * 64, pack_to_uint8_saturating(second, first));
    }
}

struct HeatmapInputJob {
    const float * descriptor_map;
    uint8_t * output;
    int cells;
    Vector<float> inverse_scales[2];
};

void quantize_heatmap_input(const HeatmapInputJob * job, int item) {
    const Vector<float> offset = Vector<float>::splat(128.5f);
    const int first = kHeatmapInputItemCells * item;

    for (int cell = first; cell < first + kHeatmapInputItemCells && cell < job->cells; cell += 2) {
        Vector<int32_t> q[2][2];
        for (int p = 0; p < 2; p++) {
            const auto * row = vector::vectors(job->descriptor_map + static_cast<size_t>(cell + p) * 64);
            for (int k = 0; k < 2; k++) q[p][k] = truncate_to_int32(row[k] * job->inverse_scales[k] + offset);
        }
        const Vector<int16_t> first = pack_to_int16_saturating(q[0][1], q[0][0]);
        const Vector<int16_t> second = pack_to_int16_saturating(q[1][1], q[1][0]);
        store(job->output + static_cast<size_t>(cell) * 64, pack_to_uint8_saturating(second, first));
    }
}

struct ReliabilityJob {
    const float * rows;
    float * reliability;
    int cells;
};

void compute_reliability(const ReliabilityJob * job, int item) {
    const int first = kReliabilityItemCells * item;
    const int cells = job->cells - first < kReliabilityItemCells ? job->cells - first : kReliabilityItemCells;
    vector::prefetch_to_l2(job->rows + static_cast<size_t>(first) * kReliabilityColumns, 4 * kReliabilityColumns,
                           4 * kReliabilityColumns, cells);

    for (int cell = first; cell < first + cells; cell++) {
        const float z = job->rows[static_cast<size_t>(cell) * kReliabilityColumns];
        job->reliability[cell] = -z > 88.0f ? 0.0f : 1.0f / (1.0f + expf(-z));
    }
}

struct CandidateJob {
    const float * heatmap;
    int height;
    int width;
    int stride;
    float threshold;
    const float * reliability;
    const SampleTaps * column_taps;
    const SampleTaps * row_taps;
    float * row_buffers;
    float * candidate_scores;
    int32_t * candidate_positions;
    int * candidate_counts;
    int capacity;
};

void horizontal_maxima(const Vector<float> * row, Vector<float> * out, int vectors) {
    const Vector<float> zero = Vector<float>::zero();
    for (int v = 0; v < vectors; v++) {
        const Vector<float> previous = v > 0 ? row[v - 1] : zero;
        const Vector<float> current = row[v];
        const Vector<float> next = v + 1 < vectors ? row[v + 1] : zero;
        Vector<float> m = max(current, slide_up(current, previous, 4));
        m = max(m, slide_up(current, previous, 8));
        m = max(m, slide_down(next, current, 4));
        out[v] = max(m, slide_down(next, current, 8));
    }
}

float keypoint_score(const CandidateJob * job, int x, int y, const float * row_values) {
    const SampleTaps & column = job->column_taps[x];
    const SampleTaps & row = job->row_taps[y];

    const bool inside =
        column.nearest >= 0 && column.nearest < job->width && row.nearest >= 0 && row.nearest < job->height;
    const float nearest = !inside ? 0.0f
                          : row.nearest == y
                              ? row_values[column.nearest]
                              : job->heatmap[static_cast<size_t>(row.nearest) * job->stride + column.nearest];

    const int cell_width = job->width / 8;
    const int cell_height = job->height / 8;
    const auto value = [&](int cx, int cy) {
        return cx >= 0 && cx < cell_width && cy >= 0 && cy < cell_height
                   ? job->reliability[static_cast<size_t>(cy) * cell_width + cx]
                   : 0.0f;
    };
    const float nw = column.first_weight * row.first_weight;
    const float ne = column.second_weight * row.first_weight;
    const float sw = column.first_weight * row.second_weight;
    const float se = column.second_weight * row.second_weight;
    float bilinear = value(column.first, row.first) * nw;
    const float t1 = value(column.first + 1, row.first) * ne;
    bilinear = bilinear + t1;
    const float t2 = value(column.first, row.first + 1) * sw;
    bilinear = bilinear + t2;
    const float t3 = value(column.first + 1, row.first + 1) * se;
    bilinear = bilinear + t3;
    return nearest * bilinear;
}

void collect_candidates(const CandidateJob * job, int band, float * ring) {
    const int height = job->height;
    const int vectors = job->stride / 32;
    const int first_y = height * band / kBands;
    const int end_y = height * (band + 1) / kBands;
    const Vector<float> threshold = Vector<float>::splat(job->threshold);
    const Vector<uint32_t> lane_bits = vector::load(vector::kWordLaneBits.bits);
    const auto ring_row = [&](int y) { return vector::vectors(ring + static_cast<size_t>((y + 5) % 5) * job->stride); };
    const auto heatmap_row = [&](int y) {
        return vector::vectors(job->heatmap + static_cast<size_t>(y) * job->stride);
    };
    float * candidate_scores = job->candidate_scores + static_cast<size_t>(band) * job->capacity;
    int32_t * candidate_positions = job->candidate_positions + static_cast<size_t>(band) * job->capacity;
    int count = 0;

    for (int y = first_y - 2; y < first_y + 2; y++) {
        if (y >= 0 && y < height) horizontal_maxima(heatmap_row(y), ring_row(y), vectors);
    }

    alignas(128) uint32_t row_masks[kMaximumSide / 32];
    float * row_buffer = job->row_buffers + static_cast<size_t>(band) * job->stride;
    auto * row_values = vector::vectors(row_buffer);
    for (int y = first_y; y < end_y; y++) {
        if (y + 2 < height) horizontal_maxima(heatmap_row(y + 2), ring_row(y + 2), vectors);

        const Vector<float> * row = heatmap_row(y);
        Vector<uint32_t> masks = Vector<uint32_t>::zero();
        for (int v = 0; v < vectors; v++) {
            Vector<float> maximum = Vector<float>::zero();
            for (int dy = -2; dy <= 2; dy++) {
                if (y + dy >= 0 && y + dy < height) maximum = max(maximum, ring_row(y + dy)[v]);
            }
            const Mask local_maximum =
                (reinterpret<int32_t>(row[v]) == reinterpret<int32_t>(maximum)) & (row[v] > threshold);
            Vector<uint32_t> bits = select(local_maximum, lane_bits, Vector<uint32_t>::zero());
            bits = vector::or_to_all_lanes(bits);
            masks = slide_down(bits, masks, 4);
            row_values[v] = row[v];
            if (v % 32 == 31 || v == vectors - 1) {
                store(row_masks + v / 32 * 32, slide_down(Vector<uint32_t>::zero(), masks, 4 * (31 - v % 32)));
            }
        }

        for (int v = 0; v < vectors; v++) {
            for (uint32_t mask = row_masks[v]; mask != 0; mask &= mask - 1) {
                const int x = 32 * v + static_cast<int>(Q6_R_ct0_R(mask));
                const float score = (x == 0 && y == 0) ? -1.0f : keypoint_score(job, x, y, row_buffer);
                if (score > 0.0f && count < job->capacity) {
                    candidate_scores[count] = score;
                    candidate_positions[count++] = (y << 16) | x;
                }
            }
        }
    }

    job->candidate_counts[band] = count;
}

struct SortedBand {
    const float * scores;
    const int32_t * positions;
};

struct SortJob {
    float * scores;
    int32_t * positions;
    float * other_scores;
    int32_t * other_positions;
    const int * counts;
    int capacity;
    SortedBand * sorted;
};

void sort_band(const SortJob * job, int band) {
    const size_t offset = static_cast<size_t>(band) * job->capacity;
    float * sorted_scores;
    int32_t * sorted_positions;
    sort_descending(job->scores + offset, job->positions + offset, job->other_scores + offset,
                    job->other_positions + offset, job->counts[band], &sorted_scores, &sorted_positions);
    job->sorted[band] = {sorted_scores, sorted_positions};
}

void normalize_cells(float * descriptor_map, int cells, int item) {
    const int count = cells - 32 * item < 32 ? cells - 32 * item : 32;
    auto * rows = vector::vectors(descriptor_map + static_cast<size_t>(32 * item) * 64);

    Vector<float> sums = Vector<float>::zero();
    for (int c = 0; c < 32; c++) {
        const int cell = c < count ? c : 0;
        const Vector<float> sum =
            vector::sum_to_all_lanes(rows[2 * cell] * rows[2 * cell] + rows[2 * cell + 1] * rows[2 * cell + 1]);
        sums = slide_down(sum, sums, 4);
    }

    const Vector<float> reciprocal = vector::l2_normalization_scale(sums);
    alignas(128) float scales[32];
    store(scales, reciprocal);

    for (int c = 0; c < count; c++) {
        const Vector<float> scale = Vector<float>::splat(scales[c]);
        rows[2 * c] = rows[2 * c] * scale;
        rows[2 * c + 1] = rows[2 * c + 1] * scale;
    }
}

inline void cubic_coefficients(float t, float coefficients[4]) {
    constexpr float A = -0.75f;
    const auto inner = [](float x) { return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f; };
    const auto outer = [](float x) { return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A; };
    coefficients[0] = outer(t + 1.0f);
    coefficients[1] = inner(t);
    coefficients[2] = inner(1.0f - t);
    coefficients[3] = outer(1.0f - t + 1.0f);
}

struct SampleJob {
    const float * descriptor_map;
    int cell_width;
    int cell_height;
    const float * keypoints;
    int keypoint_count;
    _Float16 * descriptors;
    const SampleTaps * column_taps;
    const SampleTaps * row_taps;
};

void sample_descriptors(const SampleJob * job, int item) {
    const int first = kSampleItemKeypoints * item;

    for (int k = first; k < first + kSampleItemKeypoints && k < job->keypoint_count; k++) {
        const SampleTaps & column = job->column_taps[static_cast<int>(job->keypoints[2 * k])];
        const SampleTaps & row = job->row_taps[static_cast<int>(job->keypoints[2 * k + 1])];
        float column_weights[4];
        float row_weights[4];
        cubic_coefficients(column.second_weight, column_weights);
        cubic_coefficients(row.second_weight, row_weights);
        const int x0 = column.first - 1;
        const int y0 = row.first - 1;

        Vector<float> sample[2] = {Vector<float>::zero(), Vector<float>::zero()};
        for (int r = 0; r < 4; r++) {
            Vector<float> row_sum[2] = {Vector<float>::zero(), Vector<float>::zero()};
            for (int c = 0; c < 4; c++) {
                const int cx = x0 + c;
                const int cy = y0 + r;
                if (cx < 0 || cx >= job->cell_width || cy < 0 || cy >= job->cell_height) continue;
                const auto * cell =
                    vector::vectors(job->descriptor_map + (static_cast<size_t>(cy) * job->cell_width + cx) * 64);
                const Vector<float> weight = Vector<float>::splat(column_weights[c]);
                row_sum[0] = row_sum[0] + cell[0] * weight;
                row_sum[1] = row_sum[1] + cell[1] * weight;
            }
            const Vector<float> weight = Vector<float>::splat(row_weights[r]);
            sample[0] = sample[0] + row_sum[0] * weight;
            sample[1] = sample[1] + row_sum[1] * weight;
        }

        const Vector<float> scale =
            vector::l2_normalization_scale(vector::sum_to_all_lanes(sample[0] * sample[0] + sample[1] * sample[1]));
        const VectorPair<float> dealt = deinterleave(sample[1] * scale, sample[0] * scale);
        store_unaligned(job->descriptors + static_cast<size_t>(k) * 64,
                        to_float16_interleaved(dealt.low(), dealt.high()));
    }
}

struct GraphArguments {
    LayerWeights model;
    int height;
    int width;
    int max_keypoints;
    float threshold;
    const uint8_t * image;
    Features * features;
    float * keypoints;
    float * scores;
    _Float16 * descriptors;
    int32_t * statistics;
    runtime::StageTimer * timer;
    runtime::StageTimer * part_timer;
};

struct GraphLayout {
    static constexpr GraphArguments planned() {
        return GraphArguments{{},      480,     640,     1024,    0.0f,    nullptr, nullptr,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    }
};

constexpr size_t cell_count(const GraphArguments & a) {
    return static_cast<size_t>(a.height / 8) * (a.width / 8);
}

constexpr int heatmap_stride(int width) {
    return (width + 31) / 32 * 32;
}

constexpr size_t band_capacity(const GraphArguments & a) {
    return static_cast<size_t>(a.height) * a.width / 4 / 4;
}

struct Image : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (static_cast<size_t>(a.height) + 2) * padded_image_row_bytes(a.width);
    }
};

struct BandSums : schedule::Tensor<ImageSums, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct ImageScaling {
    Layer0Constants layer0;
    EightChannelConstants layer1;
    EightChannelConstants layer2;
    Layer3Constants layer3;
    float keypoint_multipliers[64];
    float keypoint_biases[64];
};

struct Scaling : schedule::Tensor<ImageScaling, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct Block1First : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (static_cast<size_t>(a.height) + 2) * a.width * 4;
    }
};

struct HalfMap : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (static_cast<size_t>(a.height / 2) + 2) * (a.width / 2) * 8;
    }
};

struct Block1Second : HalfMap {};
struct Block1Third : HalfMap {};

struct DescriptorMap : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (cell_count(a) + kMapSlackPixels) * 64 * sizeof(float);
    }
};

struct ReliabilityRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (cell_count(a) + kMapSlackPixels) * kReliabilityColumns * sizeof(float);
    }
};

struct Logits : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (cell_count(a) + kMapSlackPixels) * kLogitColumns * sizeof(float);
    }
};

struct Heatmap : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(a.height) * heatmap_stride(a.width) * sizeof(float);
    }
};

struct Reliability : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return (cell_count(a) + 32) * sizeof(float); }
};

struct ColumnTaps : schedule::Tensor<SampleTaps, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(a.width) * sizeof(SampleTaps);
    }
};

struct RowTaps : schedule::Tensor<SampleTaps, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(a.height) * sizeof(SampleTaps);
    }
};

struct RowValues : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return static_cast<size_t>(kBands) * heatmap_stride(a.width) * sizeof(float);
    }
};

struct BandScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * band_capacity(a) * sizeof(float); }
};

struct BandPositions : schedule::Tensor<int32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * band_capacity(a) * sizeof(int32_t); }
};

struct CandidateScores : BandScores {};
struct CandidatePositions : BandPositions {};
struct ScratchScores : BandScores {};
struct ScratchPositions : BandPositions {};

struct CandidateCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct SortedBands : schedule::Tensor<SortedBand, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct SelectedCount : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct Keypoints {
    using Element = float;
    static float * address(const GraphArguments & a) { return a.features->keypoints.get(); }
};

struct Descriptors {
    using Element = _Float16;
    static _Float16 * address(const GraphArguments & a) { return a.features->descriptors.get(); }
};

template <int kDivisor, int kChannels>
struct Map : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (static_cast<size_t>(a.height / kDivisor) * (a.width / kDivisor) + kMapSlackPixels) * kChannels + 256;
    }
};

struct Block2First : Map<4, 32> {};
struct Block2Second : Map<4, 32> {};
struct Block3First : Map<8, 64> {};
struct Block3Second : Map<8, 64> {};
struct X3 : Map<8, 64> {};
struct Block4First : Map<16, 64> {};
struct Block4Second : Map<16, 64> {};
struct X4 : Map<16, 64> {};
struct Block5First : Map<32, 128> {};
struct Block5Second : Map<32, 128> {};
struct Block5Third : Map<32, 128> {};
struct X5 : Map<32, 64> {};
struct FusionInput : Map<8, 64> {};
struct FusionFirst : Map<8, 64> {};
struct FusionSecond : Map<8, 64> {};
struct HeatmapInput : Map<8, 64> {};
struct KeypointInput : Map<8, 64> {};
struct HeatmapFirst : Map<8, 64> {};
struct HeatmapSecond : Map<8, 64> {};
struct KeypointFirst : Map<8, 64> {};
struct KeypointSecond : Map<8, 64> {};
struct KeypointThird : Map<8, 64> {};
struct Block2Input : Map<4, 32> {};

using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

template <class... Edges>
using With = schedule::Placed<GraphArguments, Edges...>;

template <int kChannels, int kTaps, int kStride, int kColumns, int kRowBlocks>
using Shape = convolution_int8::Shape<kChannels, kTaps, kStride, kColumns, false, kRowBlocks>;
using Block2Shape = Shape<32, 9, 1, 32, 4>;
using Block3Shape = Shape<64, 9, 1, 64, 1>;
using Block5Shape = Shape<128, 9, 1, 128, 1>;
using PointwiseShape = Shape<64, 1, 1, 64, 1>;

struct ConvolutionValues {
    int height;
    int width;
    const uint8_t * weights;
    int zero_point;
    const float * multipliers;
    const float * biases;
};

template <int kTensor, int kDivisor, int kZeroPoint = 0>
struct ConvolutionOf {
    static ConvolutionValues of(const GraphArguments & graph) {
        return {graph.height / kDivisor,
                graph.width / kDivisor,
                graph.model.part<uint8_t>(kTensor),
                kZeroPoint,
                nullptr,
                nullptr};
    }
};

struct Input {
    using Element = uint8_t;
};
struct Output {
    using Element = uint8_t;
};
struct RowsOutput {
    using Element = float;
};

template <class S>
struct Weighted : S {
    static int height(const ConvolutionValues & a) { return a.height; }
    static int width(const ConvolutionValues & a) { return a.width; }
    static Vector<uint8_t> padding(const ConvolutionValues & a, int) { return Vector<uint8_t>::splat(a.zero_point); }
    static const uint8_t * stream(const ConvolutionValues & a) { return a.weights; }
    static int map_stride(const ConvolutionValues &) { return S::kColumns; }
    static const float * multipliers(const ConvolutionValues & a) { return a.multipliers; }
    static const float * biases(const ConvolutionValues & a) { return a.biases; }
    static int out_stride(const ConvolutionValues &) { return S::kColumns; }
    static int out_columns(const ConvolutionValues &) { return S::kColumns; }
};

template <class S>
struct From : Weighted<S> {
    template <class N>
    static const uint8_t * input(const N & a) {
        return a.template read<Input>();
    }
};

template <class Base>
struct To : Base {
    template <class N>
    static uint8_t * maps(const N & a, int cb) {
        return a.template write<Output>() + 32 * cb;
    }
};

template <class Base>
struct ToRows : Base {
    template <class N>
    static float * out(const N & a) {
        return a.template write<RowsOutput>();
    }
};

using CodesUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<Output>>;
using RowsUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<RowsOutput>>;

template <class S, int kTensor, int kDivisor, class Source, class Maps, int kZeroPoint = 0>
using Codes = schedule::Bound<int8_maps::CodesEntry<CodesUses, To<From<S>>>,
                              ConvolutionOf<kTensor, kDivisor, kZeroPoint>, Source, Maps>;

template <class S, int kTensor, class Source, class Target>
using Rows =
    schedule::Bound<int8_maps::RowsSchedule<RowsUses, ToRows<From<S>>>, ConvolutionOf<kTensor, 8>, Source, Target>;

struct KeypointConvolution {
    static ConvolutionValues of(const With<Reads<Scaling>> & graph) {
        const ImageScaling * scaling = graph.read<Scaling>();
        return {graph.height / 8,
                graph.width / 8,
                graph.model.part<uint8_t>(tensor::kKeypointLayer0),
                0,
                scaling->keypoint_multipliers,
                scaling->keypoint_biases};
    }
};

using KeypointLayout = To<From<PointwiseShape>>;
using KeypointLayer0 =
    schedule::Bound<int8_maps::CodesEntry<CodesUses, KeypointLayout, convolution_int8::OverriddenCodes<KeypointLayout>>,
                    KeypointConvolution, KeypointInput, KeypointFirst>;

template <int kStatistic>
struct Lap {
    static runtime::Status run(const GraphArguments & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct PartStart {
    static runtime::Status run(const GraphArguments & a) {
        *a.part_timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct PartLap {
    static runtime::Status run(const GraphArguments & a) {
        a.part_timer->lap(kStatistic);
        return {};
    }
};

void zero_row(uint8_t * row, size_t bytes) {
    for (size_t v = 0; v < bytes / kVectorBytes; v++) vector::vectors(row)[v] = Vector<uint8_t>::zero();
}

struct BandUnits {
    static int units(const GraphArguments &) { return kBands; }
};

struct ImageRowUnits {
    static int units(const GraphArguments & a) { return a.height; }
};

struct HalfRowUnits {
    static int units(const GraphArguments & a) { return a.height / 2; }
};

struct QuarterRowUnits {
    static int units(const GraphArguments & a) { return a.height / 4; }
};

struct CellRowUnits {
    static int units(const GraphArguments & a) { return a.height / 8; }
};

struct ImageArrival {
    static runtime::Status run(const GraphArguments & a) {
        runtime::invalidate_host_input(a.image, static_cast<size_t>(a.height) * a.width);
        return {};
    }
};

using ImageUses = With<Writes<Image>>;

struct ImageLayout {
    static const uint8_t * image(const ImageUses & a) { return a.image; }
    static int height(const ImageUses & a) { return a.height; }
    static int width(const ImageUses & a) { return a.width; }
    static uint8_t * image_rows(const ImageUses & a) { return a.write<Image>(); }
};

template <class L, class A>
concept ImageCopyLayout = requires(const A & a) {
    { L::image(a) } -> std::convertible_to<const uint8_t *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::image_rows(a) } -> std::convertible_to<uint8_t *>;
};

template <class A, ImageCopyLayout<A> L>
struct ImageBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const size_t row_bytes = padded_image_row_bytes(L::width(a));
        const ImageCopyJob job{L::image(a), L::image_rows(a) + row_bytes, row_bytes, L::height(a), L::width(a)};
        copy_image_band(job, unit.index);
    }
};

using ImageSchedule = schedule::Pipeline<
    ImageUses, schedule::Chain<schedule::Stage<ImageBands<ImageUses, ImageLayout>, schedule::OnWorkers<0>>>, BandUnits>;

using SumUses = With<Reads<Image>, Writes<BandSums>>;

struct SumLayout {
    static const uint8_t * image_rows(const SumUses & a) { return a.read<Image>(); }
    static int height(const SumUses & a) { return a.height; }
    static int width(const SumUses & a) { return a.width; }
    static ImageSums * band_sums(const SumUses & a) { return a.write<BandSums>(); }
};

template <class L, class A>
concept BandSumsLayout = requires(const A & a) {
    { L::image_rows(a) } -> std::convertible_to<const uint8_t *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::band_sums(a) } -> std::convertible_to<ImageSums *>;
};

template <class A, BandSumsLayout<A> L>
struct SumBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const size_t row_bytes = padded_image_row_bytes(L::width(a));
        sum_band(L::image_rows(a) + row_bytes, static_cast<int>(row_bytes), L::height(a), unit.index, L::band_sums(a));
    }
};

using SumSchedule =
    schedule::Pipeline<SumUses, schedule::Chain<schedule::Stage<SumBands<SumUses, SumLayout>, schedule::OnWorkers<0>>>,
                       BandUnits>;

ImageNormalization image_normalization(const ImageSums & sums, int height, int width) {
    uint64_t s1 = 0;
    uint64_t s2 = 0;
    for (int band = 0; band < kBands; band++) {
        s1 += sums.sums[band];
        s2 += sums.squares[band];
    }

    const auto n = static_cast<int64_t>(height) * width;
    const int64_t numerator = n * static_cast<int64_t>(s2) - static_cast<int64_t>(s1) * static_cast<int64_t>(s1);
    const double variance = static_cast<double>(numerator) / static_cast<double>(n * n);
    ImageNormalization normalization;
    normalization.mean = static_cast<float>(static_cast<double>(s1) / static_cast<double>(n));
    normalization.inverse_std = static_cast<float>(1.0 / sqrt(variance + 1e-5));
    return normalization;
}

void eight_channel_constants(const LayerTensor & layer, EightChannelConstants & constants) {
    for (int n = 0; n < 8; n++) {
        constants.multipliers[n] = Vector<float>::splat(layer.constants[n]);
        constants.biases[n] = Vector<float>::splat(layer.constants[32 + n]);
    }
}

struct ScalingSetup {
    static runtime::Status run(const With<Reads<BandSums>, Writes<Scaling>> & a) {
        const ImageNormalization normalization = image_normalization(*a.read<BandSums>(), a.height, a.width);
        a.statistics[stat::kImageMeanBits] = std::bit_cast<int32_t>(normalization.mean);
        a.statistics[stat::kImageInverseStdBits] = std::bit_cast<int32_t>(normalization.inverse_std);
        ImageScaling & scaling = *a.write<Scaling>();

        {
            const LayerTensor layer = layer_tensor(a.model.part<uint8_t>(tensor::kBlock1Layer0), 12);
            const auto * tap_sums = reinterpret_cast<const int32_t *>(layer.constants + 64);
            memcpy(scaling.layer0.weights, layer.weights, sizeof scaling.layer0.weights);
            for (int n = 0; n < 4; n++) {
                const float multiplier = layer.constants[n] * normalization.inverse_std;
                scaling.layer0.multipliers[n] = multiplier;
                for (int border_class = 0; border_class < 9; border_class++) {
                    const float shift = normalization.mean * static_cast<float>(tap_sums[32 * border_class + n]);
                    const float scaled_shift = shift * multiplier;
                    scaling.layer0.biases[n][border_class] = layer.constants[32 + n] - scaled_shift;
                }
            }
        }

        eight_channel_constants(layer_tensor(a.model.part<uint8_t>(tensor::kBlock1Layer1), 72), scaling.layer1);
        eight_channel_constants(layer_tensor(a.model.part<uint8_t>(tensor::kBlock1Layer2), 144), scaling.layer2);

        {
            const LayerTensor layer = layer_tensor(a.model.part<uint8_t>(tensor::kBlock1Layer3), 432);
            for (int n = 0; n < 24; n++) {
                scaling.layer3.scales[n] = Vector<float>::splat(layer.constants[n]);
                scaling.layer3.biases[n] = Vector<float>::splat(layer.constants[32 + n]);
                const float multiplier = layer.constants[64 + n] * normalization.inverse_std;
                const float weighted_mean = layer.constants[96 + n] * normalization.mean;
                const float scaled_mean = weighted_mean * normalization.inverse_std;
                scaling.layer3.skip_multipliers[n] = Vector<float>::splat(multiplier);
                scaling.layer3.skip_offsets[n] = Vector<float>::splat(layer.constants[128 + n] - scaled_mean);
                scaling.layer3.inverse_scales[n] = Vector<float>::splat(layer.constants[160 + n]);
            }
        }

        {
            const uint8_t * keypoint_layer = a.model.part<uint8_t>(tensor::kKeypointLayer0);
            const auto * constants = reinterpret_cast<const float *>(
                keypoint_layer + PointwiseShape::kColumnBlocks * PointwiseShape::kColumnBlockBytes);
            const auto * tap_sums = reinterpret_cast<const int32_t *>(constants + 128);
            for (int n = 0; n < 64; n++) {
                const float multiplier = constants[n] * normalization.inverse_std;
                const float shift = normalization.mean * static_cast<float>(tap_sums[n]);
                const float scaled_shift = shift * multiplier;
                scaling.keypoint_multipliers[n] = multiplier;
                scaling.keypoint_biases[n] = constants[64 + n] - scaled_shift;
            }
        }
        return {};
    }
};

using Layer0Uses = With<Reads<Image>, Reads<Scaling>, Writes<Block1First>>;

struct Layer0Layout {
    static const uint8_t * image_rows(const Layer0Uses & a) { return a.read<Image>(); }
    static const ImageScaling * scaling(const Layer0Uses & a) { return a.read<Scaling>(); }
    static uint8_t * block1_first(const Layer0Uses & a) { return a.write<Block1First>(); }
    static int height(const Layer0Uses & a) { return a.height; }
    static int width(const Layer0Uses & a) { return a.width; }
};

template <class L, class A>
concept Block1FirstLayout = requires(const A & a) {
    { L::image_rows(a) } -> std::convertible_to<const uint8_t *>;
    { L::scaling(a) } -> std::convertible_to<const ImageScaling *>;
    { L::block1_first(a) } -> std::convertible_to<uint8_t *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, Block1FirstLayout<A> L>
struct Layer0Rows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const size_t row_bytes = padded_image_row_bytes(L::width(a));
        const size_t map_row = static_cast<size_t>(L::width(a)) * 4;
        uint8_t * map = L::block1_first(a) + map_row;
        if (unit.index == 0) zero_row(map - map_row, map_row);
        if (unit.index == L::height(a) - 1) zero_row(map + L::height(a) * map_row, map_row);
        const Layer0Job job{L::image_rows(a) + row_bytes, static_cast<int>(row_bytes), L::height(a), L::width(a), map,
                            &L::scaling(a)->layer0};
        layer0_row(&job, unit.index);
    }
};

using Layer0Schedule =
    schedule::Pipeline<Layer0Uses,
                       schedule::Chain<schedule::Stage<Layer0Rows<Layer0Uses, Layer0Layout>, schedule::OnWorkers<0>>>,
                       ImageRowUnits>;

using Layer1Uses = With<Reads<Block1First>, Reads<Scaling>, Writes<Block1Second>>;

struct Layer1Layout {
    static const uint8_t * block1_first(const Layer1Uses & a) { return a.read<Block1First>(); }
    static const ImageScaling * scaling(const Layer1Uses & a) { return a.read<Scaling>(); }
    static uint8_t * block1_second(const Layer1Uses & a) { return a.write<Block1Second>(); }
    static const int32_t * weights(const Layer1Uses & a) {
        return layer_tensor(a.model.part<uint8_t>(tensor::kBlock1Layer1), 72).weights;
    }
    static int height(const Layer1Uses & a) { return a.height; }
    static int width(const Layer1Uses & a) { return a.width; }
};

template <class L, class A>
concept Block1SecondLayout = requires(const A & a) {
    { L::block1_first(a) } -> std::convertible_to<const uint8_t *>;
    { L::scaling(a) } -> std::convertible_to<const ImageScaling *>;
    { L::block1_second(a) } -> std::convertible_to<uint8_t *>;
    { L::weights(a) } -> std::convertible_to<const int32_t *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, Block1SecondLayout<A> L>
struct Layer1Rows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const size_t input_row = static_cast<size_t>(L::width(a)) * 4;
        const size_t output_row = static_cast<size_t>(L::width(a) / 2) * 8;
        uint8_t * output = L::block1_second(a) + output_row;
        if (unit.index == 0) zero_row(output - output_row, output_row);
        if (unit.index == L::height(a) / 2 - 1) zero_row(output + (L::height(a) / 2) * output_row, output_row);
        const EightChannelJob job{L::block1_first(a) + input_row, L::width(a), output, L::width(a) / 2, L::weights(a),
                                  &L::scaling(a)->layer1};
        layer1_row(&job, unit.index);
    }
};

using Layer1Schedule =
    schedule::Pipeline<Layer1Uses,
                       schedule::Chain<schedule::Stage<Layer1Rows<Layer1Uses, Layer1Layout>, schedule::OnWorkers<0>>>,
                       HalfRowUnits>;

using Layer2Uses = With<Reads<Block1Second>, Reads<Scaling>, Writes<Block1Third>>;

struct Layer2Layout {
    static const uint8_t * block1_second(const Layer2Uses & a) { return a.read<Block1Second>(); }
    static const ImageScaling * scaling(const Layer2Uses & a) { return a.read<Scaling>(); }
    static uint8_t * block1_third(const Layer2Uses & a) { return a.write<Block1Third>(); }
    static const int32_t * weights(const Layer2Uses & a) {
        return layer_tensor(a.model.part<uint8_t>(tensor::kBlock1Layer2), 144).weights;
    }
    static int height(const Layer2Uses & a) { return a.height; }
    static int width(const Layer2Uses & a) { return a.width; }
};

template <class L, class A>
concept Block1ThirdLayout = requires(const A & a) {
    { L::block1_second(a) } -> std::convertible_to<const uint8_t *>;
    { L::scaling(a) } -> std::convertible_to<const ImageScaling *>;
    { L::block1_third(a) } -> std::convertible_to<uint8_t *>;
    { L::weights(a) } -> std::convertible_to<const int32_t *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, Block1ThirdLayout<A> L>
struct Layer2Rows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const size_t map_row = static_cast<size_t>(L::width(a) / 2) * 8;
        uint8_t * output = L::block1_third(a) + map_row;
        if (unit.index == 0) zero_row(output - map_row, map_row);
        if (unit.index == L::height(a) / 2 - 1) zero_row(output + (L::height(a) / 2) * map_row, map_row);
        const EightChannelJob job{
            L::block1_second(a) + map_row, L::width(a) / 2, output, L::width(a) / 2, L::weights(a),
            &L::scaling(a)->layer2};
        layer2_row(&job, unit.index);
    }
};

using Layer2Schedule =
    schedule::Pipeline<Layer2Uses,
                       schedule::Chain<schedule::Stage<Layer2Rows<Layer2Uses, Layer2Layout>, schedule::OnWorkers<0>>>,
                       HalfRowUnits>;

using Layer3Uses = With<Reads<Block1Third>, Reads<Image>, Reads<Scaling>, Writes<Block2Input>>;

struct Layer3Layout {
    static const uint8_t * block1_third(const Layer3Uses & a) { return a.read<Block1Third>(); }
    static const uint8_t * image_rows(const Layer3Uses & a) { return a.read<Image>(); }
    static const ImageScaling * scaling(const Layer3Uses & a) { return a.read<Scaling>(); }
    static uint8_t * block2_input(const Layer3Uses & a) { return a.write<Block2Input>(); }
    static const int32_t * weights(const Layer3Uses & a) {
        return layer_tensor(a.model.part<uint8_t>(tensor::kBlock1Layer3), 432).weights;
    }
    static int width(const Layer3Uses & a) { return a.width; }
};

template <class L, class A>
concept Block2InputLayout = requires(const A & a) {
    { L::block1_third(a) } -> std::convertible_to<const uint8_t *>;
    { L::image_rows(a) } -> std::convertible_to<const uint8_t *>;
    { L::scaling(a) } -> std::convertible_to<const ImageScaling *>;
    { L::block2_input(a) } -> std::convertible_to<uint8_t *>;
    { L::weights(a) } -> std::convertible_to<const int32_t *>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, Block2InputLayout<A> L>
struct Layer3Rows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const size_t map_row = static_cast<size_t>(L::width(a) / 2) * 8;
        const size_t row_bytes = padded_image_row_bytes(L::width(a));
        const Layer3Job job{L::block1_third(a) + map_row,
                            L::width(a) / 2,
                            L::image_rows(a) + row_bytes,
                            static_cast<int>(row_bytes),
                            L::block2_input(a),
                            L::width(a) / 4,
                            L::weights(a),
                            &L::scaling(a)->layer3};
        layer3_row(&job, unit.index);
    }
};

using Layer3Schedule =
    schedule::Pipeline<Layer3Uses,
                       schedule::Chain<schedule::Stage<Layer3Rows<Layer3Uses, Layer3Layout>, schedule::OnWorkers<0>>>,
                       QuarterRowUnits>;

struct HeatmapInputItemUnits {
    static int units(const GraphArguments & a) {
        return (static_cast<int>(cell_count(a)) + kHeatmapInputItemCells - 1) / kHeatmapInputItemCells;
    }
};

using FusionUses = With<Reads<X3>, Reads<X4>, Reads<X5>, Writes<FusionInput>>;

struct FusionLayout {
    static const float * fusion_scales(const FusionUses & a) { return a.model.part<float>(tensor::kFusionScales); }
    static const uint8_t * x3(const FusionUses & a) { return a.read<X3>(); }
    static const uint8_t * x4(const FusionUses & a) { return a.read<X4>(); }
    static const uint8_t * x5(const FusionUses & a) { return a.read<X5>(); }
    static uint8_t * fusion_input(const FusionUses & a) { return a.write<FusionInput>(); }
    static int height(const FusionUses & a) { return a.height; }
    static int width(const FusionUses & a) { return a.width; }
};

template <class L, class A>
concept FusionInputLayout = requires(const A & a) {
    { L::fusion_scales(a) } -> std::convertible_to<const float *>;
    { L::x3(a) } -> std::convertible_to<const uint8_t *>;
    { L::x4(a) } -> std::convertible_to<const uint8_t *>;
    { L::x5(a) } -> std::convertible_to<const uint8_t *>;
    { L::fusion_input(a) } -> std::convertible_to<uint8_t *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, FusionInputLayout<A> L>
struct FusionRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const auto * fusion_scales = L::fusion_scales(a);
        FusionJob job{L::x3(a), L::x4(a), L::x5(a), L::fusion_input(a), L::height(a) / 8, L::width(a) / 8, {}};
        for (int s = 0; s < 3; s++) {
            for (int k = 0; k < 2; k++) job.scales[s][k] = vector::load_unaligned(fusion_scales + 64 * s + 32 * k);
        }
        fusion_row(&job, unit.index);
    }
};

using FusionSchedule =
    schedule::Pipeline<FusionUses,
                       schedule::Chain<schedule::Stage<FusionRows<FusionUses, FusionLayout>, schedule::OnWorkers<0>>>,
                       CellRowUnits>;

using HeatmapInputUses = With<Reads<DescriptorMap>, Writes<HeatmapInput>>;

struct HeatmapInputLayout {
    static const float * fusion_scales(const HeatmapInputUses & a) {
        return a.model.part<float>(tensor::kFusionScales);
    }
    static const float * descriptor_map(const HeatmapInputUses & a) { return a.read<DescriptorMap>(); }
    static uint8_t * heatmap_input(const HeatmapInputUses & a) { return a.write<HeatmapInput>(); }
    static int cells(const HeatmapInputUses & a) { return static_cast<int>(cell_count(a)); }
};

template <class L, class A>
concept QuantizedHeatmapInputLayout = requires(const A & a) {
    { L::fusion_scales(a) } -> std::convertible_to<const float *>;
    { L::descriptor_map(a) } -> std::convertible_to<const float *>;
    { L::heatmap_input(a) } -> std::convertible_to<uint8_t *>;
    { L::cells(a) } -> std::convertible_to<int>;
};

template <class A, QuantizedHeatmapInputLayout<A> L>
struct HeatmapInputCells {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const auto * fusion_scales = L::fusion_scales(a);
        HeatmapInputJob job{L::descriptor_map(a), L::heatmap_input(a), L::cells(a), {}};
        for (int k = 0; k < 2; k++) job.inverse_scales[k] = vector::load_unaligned(fusion_scales + 192 + 32 * k);
        quantize_heatmap_input(&job, unit.index);
    }
};

using HeatmapInputSchedule = schedule::Pipeline<
    HeatmapInputUses,
    schedule::Chain<schedule::Stage<HeatmapInputCells<HeatmapInputUses, HeatmapInputLayout>, schedule::OnWorkers<0>>>,
    HeatmapInputItemUnits>;

using SpaceToDepthUses = With<Reads<Image>, Writes<KeypointInput>>;

struct SpaceToDepthLayout {
    static const uint8_t * image_rows(const SpaceToDepthUses & a) { return a.read<Image>(); }
    static uint8_t * keypoint_input(const SpaceToDepthUses & a) { return a.write<KeypointInput>(); }
    static int width(const SpaceToDepthUses & a) { return a.width; }
};

template <class L, class A>
concept KeypointInputLayout = requires(const A & a) {
    { L::image_rows(a) } -> std::convertible_to<const uint8_t *>;
    { L::keypoint_input(a) } -> std::convertible_to<uint8_t *>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, KeypointInputLayout<A> L>
struct SpaceToDepthRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const size_t row_bytes = padded_image_row_bytes(L::width(a));
        const SpaceToDepthJob job{L::image_rows(a) + row_bytes, row_bytes, L::width(a) / 8, L::keypoint_input(a)};
        space_to_depth_row(&job, unit.index);
    }
};

using SpaceToDepthSchedule = schedule::Pipeline<
    SpaceToDepthUses,
    schedule::Chain<schedule::Stage<SpaceToDepthRows<SpaceToDepthUses, SpaceToDepthLayout>, schedule::OnWorkers<0>>>,
    CellRowUnits>;

using HeatmapUses = With<Reads<Logits>, Writes<Heatmap>>;

struct HeatmapLayout {
    static const float * logits(const HeatmapUses & a) { return a.read<Logits>(); }
    static float * heatmap(const HeatmapUses & a) { return a.write<Heatmap>(); }
    static int width(const HeatmapUses & a) { return a.width; }
};

template <class L, class A>
concept CellSoftmaxLayout = requires(const A & a) {
    { L::logits(a) } -> std::convertible_to<const float *>;
    { L::heatmap(a) } -> std::convertible_to<float *>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, CellSoftmaxLayout<A> L>
struct HeatmapRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const CellHeatmapJob job{L::logits(a), L::heatmap(a), L::width(a) / 8, heatmap_stride(L::width(a))};
        softmax_cell_row(job, unit.index);
    }
};

using HeatmapSchedule = schedule::Pipeline<
    HeatmapUses, schedule::Chain<schedule::Stage<HeatmapRows<HeatmapUses, HeatmapLayout>, schedule::OnWorkers<0>>>,
    CellRowUnits>;

struct ReliabilityItemUnits {
    static int units(const GraphArguments & a) {
        return (static_cast<int>(cell_count(a)) + kReliabilityItemCells - 1) / kReliabilityItemCells;
    }
};

using ReliabilityUses = With<Reads<ReliabilityRows>, Writes<Reliability>>;

struct ReliabilityLayout {
    static const float * reliability_rows(const ReliabilityUses & a) { return a.read<ReliabilityRows>(); }
    static float * reliability(const ReliabilityUses & a) { return a.write<Reliability>(); }
    static int cells(const ReliabilityUses & a) { return static_cast<int>(cell_count(a)); }
};

template <class L, class A>
concept CellReliabilityLayout = requires(const A & a) {
    { L::reliability_rows(a) } -> std::convertible_to<const float *>;
    { L::reliability(a) } -> std::convertible_to<float *>;
    { L::cells(a) } -> std::convertible_to<int>;
};

template <class A, CellReliabilityLayout<A> L>
struct ReliabilityItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const ReliabilityJob job{L::reliability_rows(a), L::reliability(a), L::cells(a)};
        compute_reliability(&job, unit.index);
    }
};

using ReliabilitySchedule = schedule::Pipeline<
    ReliabilityUses,
    schedule::Chain<schedule::Stage<ReliabilityItems<ReliabilityUses, ReliabilityLayout>, schedule::OnWorkers<0>>>,
    ReliabilityItemUnits>;

void fill_taps(SampleTaps * taps, int first, int end, int size) {
    for (int k = first; k < end; k++) taps[k] = sample_taps(k, size);
}

using TapUses = With<Writes<ColumnTaps>, Writes<RowTaps>>;

struct TapLayout {
    static SampleTaps * column_taps(const TapUses & a) { return a.write<ColumnTaps>(); }
    static SampleTaps * row_taps(const TapUses & a) { return a.write<RowTaps>(); }
    static int height(const TapUses & a) { return a.height; }
    static int width(const TapUses & a) { return a.width; }
};

template <class L, class A>
concept SampleTapsLayout = requires(const A & a) {
    { L::column_taps(a) } -> std::convertible_to<SampleTaps *>;
    { L::row_taps(a) } -> std::convertible_to<SampleTaps *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class A, SampleTapsLayout<A> L>
struct TapBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const int band = unit.index;
        fill_taps(L::column_taps(a), L::width(a) * band / kBands, L::width(a) * (band + 1) / kBands, L::width(a));
        fill_taps(L::row_taps(a), L::height(a) * band / kBands, L::height(a) * (band + 1) / kBands, L::height(a));
    }
};

using TapSchedule =
    schedule::Pipeline<TapUses, schedule::Chain<schedule::Stage<TapBands<TapUses, TapLayout>, schedule::OnWorkers<0>>>,
                       BandUnits>;

struct CandidateRing : schedule::Staging<float> {
    static size_t count(const GraphArguments & a) { return static_cast<size_t>(5) * heatmap_stride(a.width); }
};

using CandidateUses = With<Reads<Heatmap>, Reads<Reliability>, Reads<ColumnTaps>, Reads<RowTaps>, Writes<RowValues>,
                           Writes<CandidateScores>, Writes<CandidatePositions>, Writes<CandidateCounts>>;

struct CandidateLayout {
    static const float * heatmap(const CandidateUses & a) { return a.read<Heatmap>(); }
    static int height(const CandidateUses & a) { return a.height; }
    static int width(const CandidateUses & a) { return a.width; }
    static float threshold(const CandidateUses & a) { return a.threshold; }
    static const float * reliability(const CandidateUses & a) { return a.read<Reliability>(); }
    static const SampleTaps * column_taps(const CandidateUses & a) { return a.read<ColumnTaps>(); }
    static const SampleTaps * row_taps(const CandidateUses & a) { return a.read<RowTaps>(); }
    static float * row_values(const CandidateUses & a) { return a.write<RowValues>(); }
    static float * candidate_scores(const CandidateUses & a) { return a.write<CandidateScores>(); }
    static int32_t * candidate_positions(const CandidateUses & a) { return a.write<CandidatePositions>(); }
    static int * candidate_counts(const CandidateUses & a) { return a.write<CandidateCounts>(); }
    static int capacity(const CandidateUses & a) { return static_cast<int>(band_capacity(a)); }
};

template <class L, class A>
concept CandidateListsLayout = requires(const A & a) {
    { L::heatmap(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::threshold(a) } -> std::convertible_to<float>;
    { L::reliability(a) } -> std::convertible_to<const float *>;
    { L::column_taps(a) } -> std::convertible_to<const SampleTaps *>;
    { L::row_taps(a) } -> std::convertible_to<const SampleTaps *>;
    { L::row_values(a) } -> std::convertible_to<float *>;
    { L::candidate_scores(a) } -> std::convertible_to<float *>;
    { L::candidate_positions(a) } -> std::convertible_to<int32_t *>;
    { L::candidate_counts(a) } -> std::convertible_to<int *>;
    { L::capacity(a) } -> std::convertible_to<int>;
};

template <class A, CandidateListsLayout<A> L>
struct CandidateBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<CandidateRing> ring) {
        const CandidateJob job{L::heatmap(a),
                               L::height(a),
                               L::width(a),
                               heatmap_stride(L::width(a)),
                               L::threshold(a),
                               L::reliability(a),
                               L::column_taps(a),
                               L::row_taps(a),
                               L::row_values(a),
                               L::candidate_scores(a),
                               L::candidate_positions(a),
                               L::candidate_counts(a),
                               L::capacity(a)};
        collect_candidates(&job, unit.index, ring.data);
    }
};

using CandidateSchedule = schedule::Pipeline<
    CandidateUses,
    schedule::Chain<schedule::Stage<CandidateBands<CandidateUses, CandidateLayout>, schedule::OnWorkers<0>>>,
    BandUnits>;

using SortUses = With<Updates<CandidateScores>, Updates<CandidatePositions>, Reads<CandidateCounts>,
                      Writes<ScratchScores>, Writes<ScratchPositions>, Writes<SortedBands>>;

struct SortLayout {
    static float * candidate_scores(const SortUses & a) { return a.write<CandidateScores>(); }
    static int32_t * candidate_positions(const SortUses & a) { return a.write<CandidatePositions>(); }
    static float * scratch_scores(const SortUses & a) { return a.write<ScratchScores>(); }
    static int32_t * scratch_positions(const SortUses & a) { return a.write<ScratchPositions>(); }
    static const int * candidate_counts(const SortUses & a) { return a.read<CandidateCounts>(); }
    static int capacity(const SortUses & a) { return static_cast<int>(band_capacity(a)); }
    static SortedBand * sorted_bands(const SortUses & a) { return a.write<SortedBands>(); }
};

template <class L, class A>
concept SortedBandsLayout = requires(const A & a) {
    { L::candidate_scores(a) } -> std::convertible_to<float *>;
    { L::candidate_positions(a) } -> std::convertible_to<int32_t *>;
    { L::scratch_scores(a) } -> std::convertible_to<float *>;
    { L::scratch_positions(a) } -> std::convertible_to<int32_t *>;
    { L::candidate_counts(a) } -> std::convertible_to<const int *>;
    { L::capacity(a) } -> std::convertible_to<int>;
    { L::sorted_bands(a) } -> std::convertible_to<SortedBand *>;
};

template <class A, SortedBandsLayout<A> L>
struct SortBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const SortJob job{L::candidate_scores(a),  L::candidate_positions(a), L::scratch_scores(a),
                          L::scratch_positions(a), L::candidate_counts(a),    L::capacity(a),
                          L::sorted_bands(a)};
        sort_band(&job, unit.index);
    }
};

using SortSchedule = schedule::Pipeline<
    SortUses, schedule::Chain<schedule::Stage<SortBands<SortUses, SortLayout>, schedule::OnWorkers<0>>>, BandUnits>;

struct KeypointMerge {
    static runtime::Status run(
        const With<Reads<CandidateCounts>, Reads<SortedBands>, Reads<CandidateScores>, Reads<CandidatePositions>,
                   Reads<ScratchScores>, Reads<ScratchPositions>, Writes<SelectedCount>, Writes<Keypoints>> & a) {
        const int * counts = a.read<CandidateCounts>();
        const SortedBand * sorted = a.read<SortedBands>();
        const float * band_scores[kBands];
        const int32_t * band_positions[kBands];
        int band_left[kBands];
        float heads[kBands];
        int candidates = 0;
        for (int band = 0; band < kBands; band++) {
            candidates += counts[band];
            band_scores[band] = sorted[band].scores;
            band_positions[band] = sorted[band].positions;
            band_left[band] = counts[band];
            heads[band] = band_left[band] > 0 ? band_scores[band][0] : 0.0f;
        }
        a.statistics[stat::kCandidates] = candidates;

        float * keypoints = a.write<Keypoints>();
        int count = 0;
        while (count < a.max_keypoints) {
            int best = -1;
            for (int band = 0; band < kBands; band++) {
                if (band_left[band] > 0 && (best < 0 || heads[band] > heads[best])) best = band;
            }
            if (best < 0) break;

            const float best_score = heads[best];
            const int32_t position = *band_positions[best]++;
            band_scores[best]++;
            if (--band_left[best] > 0) heads[best] = *band_scores[best];
            keypoints[2 * count] = static_cast<float>(position & 0xffff);
            keypoints[2 * count + 1] = static_cast<float>(position >> 16);
            a.scores[count++] = best_score;
        }
        memcpy(a.keypoints, keypoints, static_cast<size_t>(count) * 8);
        a.statistics[stat::kKeypoints] = count;
        *a.write<SelectedCount>() = count;
        return {};
    }
};

struct CellItemUnits {
    static int units(const GraphArguments & a) { return (static_cast<int>(cell_count(a)) + 31) / 32; }
};

using NormalizeUses = With<Updates<DescriptorMap>>;

struct NormalizeLayout {
    static float * descriptor_map(const NormalizeUses & a) { return a.write<DescriptorMap>(); }
    static int cells(const NormalizeUses & a) { return static_cast<int>(cell_count(a)); }
};

template <class L, class A>
concept CellNormsLayout = requires(const A & a) {
    { L::descriptor_map(a) } -> std::convertible_to<float *>;
    { L::cells(a) } -> std::convertible_to<int>;
};

template <class A, CellNormsLayout<A> L>
struct NormalizedCells {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        normalize_cells(L::descriptor_map(a), L::cells(a), unit.index);
    }
};

using NormalizeSchedule = schedule::Pipeline<
    NormalizeUses,
    schedule::Chain<schedule::Stage<NormalizedCells<NormalizeUses, NormalizeLayout>, schedule::OnWorkers<0>>>,
    CellItemUnits>;

using SampleUses = With<Reads<SelectedCount>, Reads<DescriptorMap>, Reads<Keypoints>, Reads<ColumnTaps>, Reads<RowTaps>,
                        Writes<Descriptors>>;

struct KeypointItemUnits {
    static int units(const SampleUses & a) {
        return (*a.read<SelectedCount>() + kSampleItemKeypoints - 1) / kSampleItemKeypoints;
    }
};

struct SampleLayout {
    static const float * descriptor_map(const SampleUses & a) { return a.read<DescriptorMap>(); }
    static int height(const SampleUses & a) { return a.height; }
    static int width(const SampleUses & a) { return a.width; }
    static const float * keypoints(const SampleUses & a) { return a.read<Keypoints>(); }
    static const int * selected_count(const SampleUses & a) { return a.read<SelectedCount>(); }
    static _Float16 * descriptors(const SampleUses & a) { return a.write<Descriptors>(); }
    static const SampleTaps * column_taps(const SampleUses & a) { return a.read<ColumnTaps>(); }
    static const SampleTaps * row_taps(const SampleUses & a) { return a.read<RowTaps>(); }
};

template <class L, class A>
concept KeypointDescriptorsLayout = requires(const A & a) {
    { L::descriptor_map(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::keypoints(a) } -> std::convertible_to<const float *>;
    { L::selected_count(a) } -> std::convertible_to<const int *>;
    { L::descriptors(a) } -> std::convertible_to<_Float16 *>;
    { L::column_taps(a) } -> std::convertible_to<const SampleTaps *>;
    { L::row_taps(a) } -> std::convertible_to<const SampleTaps *>;
};

template <class A, KeypointDescriptorsLayout<A> L>
struct SampledDescriptors {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        const SampleJob job{L::descriptor_map(a),  L::width(a) / 8,   L::height(a) / 8,  L::keypoints(a),
                            *L::selected_count(a), L::descriptors(a), L::column_taps(a), L::row_taps(a)};
        sample_descriptors(&job, unit.index);
    }
};

using SampleSchedule = schedule::Pipeline<
    SampleUses, schedule::Chain<schedule::Stage<SampledDescriptors<SampleUses, SampleLayout>, schedule::OnWorkers<0>>>,
    KeypointItemUnits>;

struct DescriptorCopy {
    static runtime::Status run(runtime::Session & session, const With<Reads<SelectedCount>, Reads<Descriptors>> & a) {
        const int count = *a.read<SelectedCount>();
        const runtime::Status status =
            runtime::copy_memory_parallel(session, a.descriptors, a.read<Descriptors>(),
                                          static_cast<size_t>(count) * protocol::xfeat::kDescriptorDimensions * 2);
        if (!status) return status;
        a.features->count = count;
        return {};
    }
};

using XfeatGraph = schedule::Graph<
    GraphArguments, GraphLayout,
    schedule::Sequence<
        schedule::Serial<ImageArrival>, ImageSchedule, SumSchedule, schedule::Serial<ScalingSetup>, Layer0Schedule,
        Layer1Schedule, Layer2Schedule, Layer3Schedule, schedule::Serial<Lap<stat::kBlock1Microseconds>>,
        Codes<Block2Shape, tensor::kBlock2Layer0, 4, Block2Input, Block2First, 128>,
        Codes<Block2Shape, tensor::kBlock2Layer1, 4, Block2First, Block2Second>,
        Codes<Shape<32, 9, 2, 64, 1>, tensor::kBlock3Layer0, 4, Block2Second, Block3First>,
        Codes<Block3Shape, tensor::kBlock3Layer1, 8, Block3First, Block3Second>,
        Codes<PointwiseShape, tensor::kBlock3Layer2, 8, Block3Second, X3>,
        Codes<Shape<64, 9, 2, 64, 1>, tensor::kBlock4Layer0, 8, X3, Block4First>,
        Codes<Block3Shape, tensor::kBlock4Layer1, 16, Block4First, Block4Second>,
        Codes<Block3Shape, tensor::kBlock4Layer2, 16, Block4Second, X4>,
        Codes<Shape<64, 9, 2, 128, 1>, tensor::kBlock5Layer0, 16, X4, Block5First>,
        Codes<Block5Shape, tensor::kBlock5Layer1, 32, Block5First, Block5Second>,
        Codes<Block5Shape, tensor::kBlock5Layer2, 32, Block5Second, Block5Third>,
        Codes<Shape<128, 1, 1, 64, 1>, tensor::kBlock5Layer3, 32, Block5Third, X5>,
        schedule::Serial<Lap<stat::kBackboneMicroseconds>>, FusionSchedule,
        Codes<Block3Shape, tensor::kFusionLayer0, 8, FusionInput, FusionFirst>,
        Codes<Block3Shape, tensor::kFusionLayer1, 8, FusionFirst, FusionSecond>,
        Rows<PointwiseShape, tensor::kFusionLayer2, FusionSecond, DescriptorMap>,
        schedule::Serial<Lap<stat::kFusionMicroseconds>>, HeatmapInputSchedule, SpaceToDepthSchedule,
        Codes<PointwiseShape, tensor::kHeatmapLayer0, 8, HeatmapInput, HeatmapFirst, 128>,
        Codes<PointwiseShape, tensor::kHeatmapLayer1, 8, HeatmapFirst, HeatmapSecond>,
        Rows<Shape<64, 1, 1, kReliabilityColumns, 1>, tensor::kHeatmapLayer2, HeatmapSecond, ReliabilityRows>,
        KeypointLayer0, Codes<PointwiseShape, tensor::kKeypointLayer1, 8, KeypointFirst, KeypointSecond>,
        Codes<PointwiseShape, tensor::kKeypointLayer2, 8, KeypointSecond, KeypointThird>,
        Rows<Shape<64, 1, 1, kLogitColumns, 1>, tensor::kKeypointLayer3, KeypointThird, Logits>,
        schedule::Serial<Lap<stat::kHeadsMicroseconds>>, HeatmapSchedule, schedule::Serial<PartStart>,
        ReliabilitySchedule, schedule::Serial<PartLap<stat::kReliabilityMicroseconds>>,
        schedule::Serial<Lap<stat::kHeatmapMicroseconds>>, TapSchedule, CandidateSchedule,
        schedule::Serial<Lap<stat::kNmsMicroseconds>>, SortSchedule, schedule::Serial<KeypointMerge>,
        schedule::Serial<Lap<stat::kKeypointSelectionMicroseconds>>, schedule::Serial<PartStart>, NormalizeSchedule,
        schedule::Serial<PartLap<stat::kCellNormalizationMicroseconds>>, SampleSchedule,
        schedule::Serial<DescriptorCopy>, schedule::Serial<Lap<stat::kDescriptorsMicroseconds>>>>;

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const int height = arguments.height;
    const int width = arguments.width;
    const int max_keypoints = arguments.max_keypoints;
    Features * features = feature_slot(session, arguments.slot);
    const int model_slot = arguments.references[0];
    if (!session.model_mapped(model_slot) || height % 32 != 0 || width % 32 != 0 || height < 64 || width < 64 ||
        height > kMaximumSide || width > kMaximumSide || max_keypoints < 1 || features == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const runtime::Status status = reserve_features(features, max_keypoints, protocol::xfeat::kDescriptorDimensions);
    if (!status) return status;
    features->count = 0;
    features->height = height;
    features->width = width;
    const LayerWeights model{session.model_base(model_slot), arguments.references + 1};
    runtime::StageTimer timer(arguments.statistics);
    runtime::StageTimer part_timer(arguments.statistics);
    const GraphArguments graph_arguments{model,
                                         height,
                                         width,
                                         max_keypoints,
                                         arguments.threshold,
                                         arguments.image,
                                         features,
                                         arguments.keypoints,
                                         arguments.scores,
                                         arguments.descriptors,
                                         arguments.statistics,
                                         &timer,
                                         &part_timer};
    return XfeatGraph::run(use, graph_arguments);
}

}
