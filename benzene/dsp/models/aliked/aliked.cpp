#include "dsp/models/aliked/aliked.h"

#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <hexagon_protos.h>
#include <hexagon_types.h>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/modules/feature_slots.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/models/modules/score_sort.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/scalar/bilinear.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/transpose.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::aliked {
namespace {

namespace tensor = protocol::aliked::tensor;
namespace convolution_int8 = kernels::convolution_int8;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
using SeluVectors = vector::SeluConstants;

constexpr int kMaximumWidth = 2048;
constexpr int kMaximumDescriptorHeight = 4096;
constexpr size_t kDeformableLaneTableBytes = 96 * 128;
constexpr size_t kDeformableTableBytes = 32 * 96 * 4;
constexpr int kDescriptorScratchVectors = 64 * 4;
constexpr int kSortSlices = 4;
constexpr int kBands = 4;

struct Block1Conv1Tensor {
    static constexpr int kChannels = 16;
    static constexpr size_t kWeightBytes = scalar::round_up<size_t>(kChannels * 9 * 4, vector::kVectorBytes);
    const int32_t * weights;
    const float * constants;
    explicit Block1Conv1Tensor(const uint8_t * tensor)
        : weights(reinterpret_cast<const int32_t *>(tensor)),
          constants(reinterpret_cast<const float *>(tensor + kWeightBytes)) {}
};

struct ScoreHeadTensor {
    const int32_t * weights = nullptr;
    const int32_t * corrections = nullptr;
    const float * constants = nullptr;
    ScoreHeadTensor() = default;
    ScoreHeadTensor(const uint8_t * tensor, int output_channels, int input_groups)
        : weights(reinterpret_cast<const int32_t *>(tensor)),
          corrections(reinterpret_cast<const int32_t *>(tensor + weight_bytes(output_channels, input_groups))),
          constants(
              reinterpret_cast<const float *>(tensor + weight_bytes(output_channels, input_groups) +
                                              scalar::round_up<size_t>(output_channels * 4, vector::kVectorBytes))) {}
    static constexpr size_t weight_bytes(int output_channels, int input_groups) {
        return scalar::round_up<size_t>(output_channels * 9 * input_groups * 4, vector::kVectorBytes);
    }
};

struct StageConstants {
    const float * x1_pool_k;
    const float * x1_pool_z;
    const float * x2_pool_k;
    const float * x2_pool_z;
    const float * x3_pool_k;
    const float * x3_pool_z;
    const float * aggregation_scale[4];
    const float * aggregation_zero[4];
    const float * score1_selu;
    const float * score_zero[3];
    const float * patch_r;
    const float * patch_z;
    const float * samples_r;
    const float * samples_z;
    static constexpr size_t kVectors = 2 + 2 + 4 + 8 + 10 + 3 + 16;
    explicit StageConstants(const uint8_t * tensor) {
        const auto * v = reinterpret_cast<const float *>(tensor);
        x1_pool_k = v;
        x1_pool_z = v + 32;
        x2_pool_k = v + 64;
        x2_pool_z = v + 96;
        x3_pool_k = v + 128;
        x3_pool_z = v + 192;
        for (int k = 0; k < 4; k++) {
            aggregation_scale[k] = v + 256 + 32 * k;
            aggregation_zero[k] = v + 384 + 32 * k;
        }
        score1_selu = v + 512;
        for (int k = 0; k < 3; k++) score_zero[k] = v + 832 + 32 * k;
        patch_r = v + 928;
        patch_z = v + 1056;
        samples_r = v + 1184;
        samples_z = v + 1312;
    }
};
static_assert(StageConstants::kVectors * 32 == 1440);

struct UpsampleTaps {
    const int * first;
    const int * second;
    const float * first_weight;
    const float * second_weight;
};

struct SamplePosition {
    int y;
    int x;
    float weight[4];
};

inline SeluVectors splat_selu_constants(const float * constants) {
    SeluVectors c;
    c.positive_scale = Vector<float>::splat(constants[0]);
    c.positive_offset = Vector<float>::splat(constants[1]);
    c.exponent_scale = Vector<float>::splat(constants[2]);
    c.exponent_offset = Vector<float>::splat(constants[3]);
    c.negative_offset = Vector<float>::splat(constants[4]);
    for (int i = 0; i < 5; i++) c.exponential[i] = Vector<float>::splat(constants[5 + i]);
    return c;
}

inline SeluVectors lane_selu_constants(const float * vectors) {
    const auto lanes = [&](int k) { return vector::load_unaligned(vectors + 32 * k); };
    SeluVectors c;
    c.positive_scale = lanes(0);
    c.positive_offset = lanes(1);
    c.exponent_scale = lanes(2);
    c.exponent_offset = lanes(3);
    c.negative_offset = lanes(4);
    for (int i = 0; i < 5; i++) c.exponential[i] = lanes(5 + i);
    return c;
}

inline Vector<int32_t> selu_codes(Vector<int32_t> accumulators, const SeluVectors & constants) {
    const Vector<float> y = vector::selu_requantize(to_float(accumulators), constants);
    return truncate_to_int32(y);
}

inline Vector<int32_t> selu_codes_of_values(Vector<float> values, const SeluVectors & constants) {
    return truncate_to_int32(vector::selu_requantize(values, constants));
}

inline Vector<uint8_t> pack_codes(Vector<int32_t> v0, Vector<int32_t> v1, Vector<int32_t> v2, Vector<int32_t> v3) {
    return pack_to_uint8_saturating(pack_to_int16_saturating(v3, v2), pack_to_int16_saturating(v1, v0));
}

constexpr int kChannels = Block1Conv1Tensor::kChannels;

struct Block1Job {
    const uint8_t * image;
    size_t row_bytes;
    int height;
    int width;
    const int32_t * weights;
    const SeluVectors * constants;
    uint8_t * output;
};

struct ChannelConstants {
    alignas(128) SeluVectors channels[kChannels];
};

inline void interleave_pixel_words(const Vector<uint8_t> words[4], Vector<uint8_t> out[4]) {
    const VectorPair<uint8_t> quads01 = interleave_chunks<4>(words[1], words[0]);
    const VectorPair<uint8_t> quads23 = interleave_chunks<4>(words[3], words[2]);
    const VectorPair<uint8_t> low = interleave_chunks<8>(quads23.low(), quads01.low());
    const VectorPair<uint8_t> high = interleave_chunks<8>(quads23.high(), quads01.high());
    out[0] = low.low();
    out[1] = low.high();
    out[2] = high.low();
    out[3] = high.high();
}

void block1_conv1_row(const Block1Job & a, int y) {
    const uint8_t * rows[3];
    for (int dy = 0; dy < 3; dy++) rows[dy] = a.image + static_cast<ptrdiff_t>(y - 1 + dy) * a.row_bytes;
    uint8_t * output_row = a.output + static_cast<size_t>(y) * a.width * 32;
    const Vector<int32_t> zero = Vector<int32_t>::zero();

    for (int x0 = 0; x0 < a.width; x0 += 128) {
        VectorPair<uint16_t> taps[9];
        for (int dy = 0; dy < 3; dy++) {
            const auto * row = vector::vectors(rows[dy] + x0);
            const Vector<uint8_t> current = row[0];
            taps[3 * dy] = widen(slide_up(current, row[-1], 1));
            taps[3 * dy + 1] = widen(current);
            taps[3 * dy + 2] = widen(slide_down(row[1], current, 1));
        }

        for (int half = 0; half < 2; half++) {
            const int first_pixel = x0 + 64 * half;
            if (first_pixel >= a.width) break;

            Vector<uint8_t> even_words[4];
            Vector<uint8_t> odd_words[4];
            for (int quad = 0; quad < 4; quad++) {
                Vector<int32_t> even[4];
                Vector<int32_t> odd[4];
#pragma clang loop unroll(full)
                for (int c = 0; c < 4; c++) {
                    const int channel = 4 * quad + c;
                    VectorPair<int32_t> sums = make_pair(zero, zero);
                    const int32_t * weights = a.weights + 9 * channel;
#pragma clang loop unroll(full)
                    for (int tap = 0; tap < 9; tap++) {
                        const Vector<int16_t> pixels =
                            reinterpret<int16_t>(half != 0 ? taps[tap].high() : taps[tap].low());
                        sums = multiply_accumulate_widening(sums, pixels, weights[tap]);
                    }
                    even[c] = selu_codes(sums.low(), a.constants[channel]);
                    odd[c] = selu_codes(sums.high(), a.constants[channel]);
                }

                even_words[quad] = pack_to_uint8_interleaved(even[0], even[1], even[2], even[3]);
                odd_words[quad] = pack_to_uint8_interleaved(odd[0], odd[1], odd[2], odd[3]);
            }

            Vector<uint8_t> even_pixels[4];
            Vector<uint8_t> odd_pixels[4];
            interleave_pixel_words(even_words, even_pixels);
            interleave_pixel_words(odd_words, odd_pixels);

            auto * destination = vector::vectors(output_row + static_cast<size_t>(first_pixel) * 32);
            for (int k = 0; k < 4; k++) {
                const VectorPair<uint8_t> pixels = interleave_chunks<16>(odd_pixels[k], even_pixels[k]);
                for (int part = 0; part < 2; part++) {
                    const VectorPair<uint8_t> padded =
                        interleave_chunks<16>(reinterpret<uint8_t>(zero), part != 0 ? pixels.high() : pixels.low());
                    const int pixel = first_pixel + 16 * k + 8 * part;
                    if (pixel < a.width) destination[4 * k + 2 * part] = padded.low();
                    if (pixel + 4 < a.width) destination[4 * k + 2 * part + 1] = padded.high();
                }
            }
        }
    }
}

constexpr int kMaximumPooledWidth = 2048 / 32;

struct PoolingArguments {
    const uint8_t * input;
    int height;
    int width;
    int channels;
    int window;
    const float * multipliers;
    const float * offsets;
    uint8_t * output;
    uint8_t * upper_half;
};

inline Vector<int32_t> requantize(Vector<int32_t> sums, Vector<float> multipliers, Vector<float> offsets) {
    return truncate_to_int32(to_float(sums) * multipliers + offsets);
}

inline Vector<int32_t> low_lanes_as_words(Vector<int16_t> halfwords) {
    return reinterpret<int32_t>(widen(reinterpret<uint16_t>(halfwords)).low());
}

inline VectorPair<int16_t> row_sum(const uint8_t * first, size_t row_bytes, int rows) {
    VectorPair<int16_t> sum = reinterpret<int16_t>(widen(vector::load(first)));
    for (int r = 1; r < rows; r++) {
        const VectorPair<int16_t> next = reinterpret<int16_t>(widen(vector::load(first + r * row_bytes)));
        sum = make_pair(sum.high() + next.high(), sum.low() + next.low());
    }
    return sum;
}

inline Vector<int16_t> add_upper_pixel(Vector<int16_t> halfwords) {
    return halfwords + rotate_right_bytes(halfwords, 64);
}

template <int Window>
void pool32_row(const PoolingArguments & a, const uint8_t * rows, size_t row_bytes, int y, Vector<float> k0,
                Vector<float> z0) {
    const int output_width = a.width / Window;
    uint8_t * output = a.output + static_cast<size_t>(y) * output_width * 32;
    uint8_t * upper = a.upper_half != nullptr ? a.upper_half + static_cast<size_t>(y) * output_width * 64 : nullptr;
    const Mask upper_halves = and_not(Mask::first_bytes(64), Mask::first_bytes(32)) | !Mask::first_bytes(96);

    for (int x = 0; x < output_width; x += 4) {
        Vector<int32_t> codes[4];
        if (Window == 2) {
#pragma clang loop unroll(full)
            for (int pair = 0; pair < 2; pair++) {
                const VectorPair<int16_t> sums =
                    row_sum(rows + static_cast<size_t>(2 * x + 4 * pair) * 32, row_bytes, 2);
                codes[2 * pair] = requantize(low_lanes_as_words(add_upper_pixel(sums.low())), k0, z0);
                codes[2 * pair + 1] = requantize(low_lanes_as_words(add_upper_pixel(sums.high())), k0, z0);
            }
        } else {
#pragma clang loop unroll(full)
            for (int p = 0; p < 4; p++) {
                const VectorPair<int16_t> sums = row_sum(rows + static_cast<size_t>(4 * (x + p)) * 32, row_bytes, 4);
                const Vector<int16_t> total = add_upper_pixel(sums.low() + sums.high());
                codes[p] = requantize(low_lanes_as_words(total), k0, z0);
            }
        }

        const Vector<uint8_t> packed = pack_codes(codes[0], codes[1], codes[2], codes[3]);
        store(output + static_cast<size_t>(x) * 32, packed);
        if (upper != nullptr) {
            const VectorPair<uint8_t> spread = interleave_chunks<32>(packed, packed);
            store_masked(upper + static_cast<size_t>(x) * 64, upper_halves, spread.low());
            store_masked(upper + static_cast<size_t>(x) * 64 + 128, upper_halves, spread.high());
        }
    }
}

void pool_row(const PoolingArguments & a, int y) {
    const int output_width = a.width / a.window;
    const size_t row_bytes = static_cast<size_t>(a.width) * a.channels;
    const uint8_t * rows = a.input + static_cast<size_t>(y) * a.window * row_bytes;
    const Vector<float> k0 = vector::load_unaligned(a.multipliers);
    const Vector<float> z0 = vector::load_unaligned(a.offsets);

    if (a.channels == 64) {
        const Vector<float> k1 = vector::load_unaligned(a.multipliers + 32);
        const Vector<float> z1 = vector::load_unaligned(a.offsets + 32);
        alignas(128) uint8_t row_codes[kMaximumPooledWidth * 64 + 128];

        for (int x = 0; x < output_width; x += 2) {
            Vector<int32_t> codes[4];
            for (int p = 0; p < 2; p++) {
                const int pixel = x + p < output_width ? x + p : x;
                const uint8_t * first = rows + static_cast<size_t>(pixel) * 4 * 64;
                const VectorPair<int16_t> a01 = row_sum(first, row_bytes, 4);
                const VectorPair<int16_t> a23 = row_sum(first + 128, row_bytes, 4);
                const Vector<int16_t> total = a01.low() + a01.high() + (a23.low() + a23.high());
                const VectorPair<uint32_t> words = widen(reinterpret<uint16_t>(total));
                codes[2 * p] = requantize(reinterpret<int32_t>(words.low()), k0, z0);
                codes[2 * p + 1] = requantize(reinterpret<int32_t>(words.high()), k1, z1);
            }
            store(row_codes + static_cast<size_t>(x) * 64, pack_codes(codes[0], codes[1], codes[2], codes[3]));
        }

        memcpy(a.output + static_cast<size_t>(y) * output_width * 64, row_codes, static_cast<size_t>(output_width) * 64);
        return;
    }

    if (a.window == 2) {
        pool32_row<2>(a, rows, row_bytes, y, k0, z0);
    } else {
        pool32_row<4>(a, rows, row_bytes, y, k0, z0);
    }
}

constexpr int kDequantizeItemPixels = 64;
constexpr int kItemPixels = 32;
constexpr int kPixelRowWords = 96;

struct SamplingConstants {
    Vector<int32_t> zero_codes[4];
    Vector<float> rounding[4];
};

struct DeformableArguments {
    const uint8_t * input;
    int height;
    int width;
    int channels;
    const SamplingConstants * constants;
    const float * offsets;
    float * dequantized;
    uint8_t * tables;
    const uint8_t * residual;
    int residual_channels;
    uint8_t * columns;
    int column_stride;

    uint8_t * item_table(int item) const { return tables + static_cast<size_t>(item) * kDeformableTableBytes; }
};

void dequantize_pixels(const DeformableArguments & a, int item) {
    const int chunks = a.channels / 32;
    const int pixels = a.height * a.width;
    const int first = kDequantizeItemPixels * item;

    for (int p = first; p < first + kDequantizeItemPixels && p <= pixels; p++) {
        auto * out = vector::vectors(a.dequantized + static_cast<size_t>(p) * a.channels);
        if (p == pixels) {
            for (int chunk = 0; chunk < chunks; chunk++) out[chunk] = Vector<float>::zero();
            continue;
        }

        const uint8_t * codes = a.input + static_cast<size_t>(p) * a.channels;
        for (int chunk = 0; chunk < chunks; chunk++) {
            const VectorPair<uint16_t> halfwords = widen(vector::load_unaligned(codes + 32 * chunk));
            const Vector<int32_t> words = reinterpret<int32_t>(widen(halfwords.low()).low());
            out[chunk] = to_float(words - a.constants->zero_codes[chunk]);
        }
    }
}

struct TapTable {
    Vector<float> weights[4];
    Vector<int32_t> corners[4];
};

void position_table(const DeformableArguments & a, const float * offsets, HVX_Vector rows, HVX_Vector columns,
                    TapTable * table) {
    Vector<uint32_t> offset_columns[32];
    vector::transpose_words_32x32_in_registers(offsets, 128, offset_columns, offset_columns + 16);

    const float limit = static_cast<float>(a.height > a.width ? a.height : a.width) / 4.0f;
    const Vector<float> upper = Vector<float>::splat(limit);
    const Vector<float> lower = Vector<float>::splat(-limit);
    const Vector<float> minus_one = Vector<float>::splat(-1.0f);
    const Vector<float> one = Vector<float>::splat(1.0f);
    const Vector<float> height = Vector<float>::splat(static_cast<float>(a.height));
    const Vector<float> width = Vector<float>::splat(static_cast<float>(a.width));
    const Vector<float> rows_f32 = to_float(Vector<int32_t>{rows});
    const Vector<float> columns_f32 = to_float(Vector<int32_t>{columns});
    const Vector<int32_t> zero_pixel = Vector<int32_t>::splat(a.height * a.width);
    const Vector<int32_t> last_row = Vector<int32_t>::splat(a.height - 1);
    const Vector<int32_t> last_column = Vector<int32_t>::splat(a.width - 1);
    const Vector<int32_t> minus_one_int = Vector<int32_t>::splat(-1);
    const int width_halfwords = (a.width << 16) | a.width;

#pragma clang loop unroll(full)
    for (int tap = 0; tap < 9; tap++) {
        const Vector<float> dy = min(max(reinterpret<float>(offset_columns[2 * tap]), lower), upper);
        const Vector<float> dx = min(max(reinterpret<float>(offset_columns[2 * tap + 1]), lower), upper);
        const Vector<float> base_y = rows_f32 + static_cast<float>(tap / 3 - 1);
        const Vector<float> base_x = columns_f32 + static_cast<float>(tap % 3 - 1);
        const Vector<float> py = base_y + dy;
        const Vector<float> px = base_x + dx;
        const Mask inside = ((py > minus_one) & (height > py)) & ((px > minus_one) & (width > px));

        const Vector<int32_t> truncated_y = truncate_to_int32(py);
        const Vector<int32_t> truncated_x = truncate_to_int32(px);
        const Vector<int32_t> iy = select(to_float(truncated_y) > py, truncated_y + minus_one_int, truncated_y);
        const Vector<int32_t> ix = select(to_float(truncated_x) > px, truncated_x + minus_one_int, truncated_x);

        const Vector<float> ly = py - to_float(iy);
        const Vector<float> lx = px - to_float(ix);
        const Vector<float> hy = one - ly;
        const Vector<float> hx = one - lx;
        const Vector<float> weights[4] = {hy * hx, hy * lx, ly * hx, ly * lx};

        const Vector<int32_t> next_y = iy - minus_one_int;
        const Vector<int32_t> next_x = ix - minus_one_int;
        const Mask row_valid[2] = {and_not(iy > minus_one_int, iy > last_row),
                                   and_not(next_y > minus_one_int, next_y > last_row)};
        const Mask column_valid[2] = {and_not(ix > minus_one_int, ix > last_column),
                                      and_not(next_x > minus_one_int, next_x > last_column)};

        const Vector<int32_t> row_start[2] = {multiply_by_halfwords(iy, width_halfwords),
                                              multiply_by_halfwords(next_y, width_halfwords)};
        const Vector<int32_t> column[2] = {ix, next_x};

        TapTable & entry = table[tap];
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            entry.weights[c] = select(inside, weights[c], Vector<float>::zero());
            const Mask valid = inside & (row_valid[c / 2] & column_valid[c % 2]);
            entry.corners[c] = select(valid, row_start[c / 2] + column[c % 2], zero_pixel);
        }
    }
}

inline Vector<int32_t> sample_chunk(const Vector<float> * const corners[4], const Vector<float> weights[4], int chunk,
                                    Vector<float> rounding) {
    Vector<float> value = weights[0] * corners[0][chunk];
    value = value + weights[1] * corners[1][chunk];
    value = value + weights[2] * corners[2][chunk];
    value = value + weights[3] * corners[3][chunk];
    return truncate_to_int32(value + rounding);
}

template <int Chunks, int ResidualChunks>
[[gnu::always_inline]] inline void sample_pixel(const float * __restrict weights_row,
                                                const int32_t * __restrict corners_row,
                                                const Vector<float> * __restrict pixels, const Vector<float> * rounding,
                                                const uint8_t * __restrict residual,
                                                Vector<uint8_t> * __restrict columns) {
    constexpr int kCodes = 9 * Chunks + ResidualChunks;
    constexpr int kVectors = (kCodes + 3) / 4;
    Vector<int32_t> codes[4 * kVectors];

#pragma clang loop unroll(full)
    for (int tap = 0; tap < 9; tap++) {
        const Vector<float> * corners[4];
        Vector<float> weights[4];
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            weights[c] = Vector<float>::splat(weights_row[8 * tap + c]);
            corners[c] = pixels + static_cast<size_t>(corners_row[8 * tap + 4 + c]) * Chunks;
        }

#pragma clang loop unroll(full)
        for (int chunk = 0; chunk < Chunks; chunk++) {
            const int index = tap * Chunks + chunk;
            codes[index] = sample_chunk(corners, weights, chunk, rounding[chunk]);
            if (index % 4 == 3) {
                columns[index / 4].bits =
                    pack_codes(codes[index - 3], codes[index - 2], codes[index - 1], codes[index]).bits;
            }
        }
    }

#pragma clang loop unroll(full)
    for (int index = 9 * Chunks; index < 4 * kVectors; index++) {
        const int chunk = index - 9 * Chunks;
        if (chunk < ResidualChunks) {
            const VectorPair<uint16_t> halfwords = widen(vector::load_unaligned(residual + 32 * chunk));
            codes[index] = reinterpret<int32_t>(widen(halfwords.low()).low());
        } else {
            codes[index] = Vector<int32_t>::zero();
        }
        if (index % 4 == 3) {
            columns[index / 4].bits =
                pack_codes(codes[index - 3], codes[index - 2], codes[index - 1], codes[index]).bits;
        }
    }
}

static_assert(kPixelRowWords * 4 * kItemPixels <= kDeformableTableBytes, "deformable table");
static_assert(kPixelRowWords * 128 <= kDeformableLaneTableBytes, "deformable lane table");

void item_positions(const DeformableArguments & a, int item, uint8_t * lane_table) {
    const int first = kItemPixels * item;

    alignas(128) int32_t lane_rows[kItemPixels];
    alignas(128) int32_t lane_columns[kItemPixels];
    for (int lane = 0, y = first / a.width, x = first % a.width; lane < kItemPixels; lane++) {
        lane_rows[lane] = y;
        lane_columns[lane] = x;
        if (++x == a.width) {
            x = 0;
            y++;
        }
    }

    auto * lanes = reinterpret_cast<TapTable *>(lane_table);
    position_table(a, a.offsets + static_cast<size_t>(first) * 32, vector::load(lane_rows).bits,
                   vector::load(lane_columns).bits, lanes);

    auto * rows = reinterpret_cast<Vector<uint32_t> *>(a.item_table(item));
    for (int block = 0; block < kPixelRowWords / 32; block++) {
        Vector<uint32_t> columns[32];
        vector::transpose_words_32x32_in_registers(lanes + 4 * block, 128, columns, columns + 16);
        for (int pixel = 0; pixel < 32; pixel++) rows[pixel * (kPixelRowWords / 32) + block] = columns[pixel];
    }
}

template <int Chunks, int ResidualChunks>
void sample_pixel_columns(const DeformableArguments & a, int item) {
    const int first = kItemPixels * item;
    const int end = first + kItemPixels < a.height * a.width ? first + kItemPixels : a.height * a.width;
    const uint8_t * table = a.item_table(item);

    Vector<float> rounding[Chunks];
#pragma clang loop unroll(full)
    for (int chunk = 0; chunk < Chunks; chunk++) rounding[chunk] = a.constants->rounding[chunk];

    for (int p = first; p < end; p++) {
        const uint8_t * row = table + static_cast<size_t>(p - first) * kPixelRowWords * 4;
        for (int line = 0; line < kPixelRowWords * 4; line += 32) {
            vector::prefetch_to_l1(row + kPixelRowWords * 4 + line);
        }
        sample_pixel<Chunks, ResidualChunks>(
            reinterpret_cast<const float *>(row), reinterpret_cast<const int32_t *>(row),
            vector::vectors(a.dequantized), rounding, a.residual + static_cast<size_t>(p) * (32 * ResidualChunks),
            vector::vectors(a.columns + static_cast<size_t>(p) * a.column_stride));
    }
}

void fill_sampling_constants(const uint8_t * padding, int channels, SamplingConstants & constants) {
    for (int chunk = 0; chunk < channels / 32; chunk++) {
        alignas(128) int32_t zero_codes[32];
        alignas(128) float rounding[32];
        for (int lane = 0; lane < 32; lane++) {
            const float z = static_cast<float>(padding[32 * chunk + lane]);
            zero_codes[lane] = static_cast<int32_t>(z);
            rounding[lane] = z + 0.5f;
        }
        constants.zero_codes[chunk] = vector::load(zero_codes);
        constants.rounding[chunk] = vector::load(rounding);
    }
}

constexpr int kPadPixels = 32;
constexpr int kHalo = 3;

constexpr int score_band_buffer_bytes(int width) {
    return 12 * (width + 64) * 4;
}

constexpr size_t thread_vtcm_bytes(int width) {
    return score_band_buffer_bytes(width) + static_cast<size_t>(6) * width * 32 + static_cast<size_t>(width) * 16 + 128;
}

constexpr int kFactors[4] = {1, 2, 8, 32};

struct ScoreConstants {
    SeluVectors score1;
    Vector<uint8_t> pads[4];
    SeluVectors layers[2][4];
};

struct ScoreJob {
    int height;
    int width;
    const float * parts[4];
    UpsampleTaps column_taps[4];
    const Vector<float> * weight_lanes[4];
    UpsampleTaps row_taps[4];
    ScoreHeadTensor layers[3];
    const ScoreConstants * constants;
    float * score_map;
};

inline Vector<float> gather_four_pixels(const float * a, const float * b, const float * c, const float * d) {
    const Vector<float> v0 = vector::load_unaligned(a);
    const Vector<float> v1 = rotate_right_bytes(vector::load_unaligned(b), 96);
    const Vector<float> v2 = rotate_right_bytes(vector::load_unaligned(c), 64);
    const Vector<float> v3 = rotate_right_bytes(vector::load_unaligned(d), 32);
    const Vector<float> low = select(Mask::first_bytes(32), v0, v1);
    const Vector<float> high = select(Mask::first_bytes(96), v2, v3);
    return select(Mask::first_bytes(64), low, high);
}

struct ThreadRows {
    uint8_t * rings;
    float * horizontal[4][2];
    int horizontal_source[4][2];
    float * staging;
};

struct PlaneRows {
    uint8_t * base;
    int row_bytes;
    uint8_t * row(int ring_index, int plane) const {
        return base + static_cast<size_t>(ring_index * 2 + plane) * row_bytes;
    }
};

inline int ring(int row) {
    return ((row % 3) + 3) % 3;
}

void fill_pad_row(uint8_t * row, int width, Vector<uint8_t> pad) {
    auto * words = vector::vectors(row);
    for (int v = 0; v < (width + 2 * kPadPixels) / 32; v++) words[v] = pad;
}

const Vector<float> * horizontal_row(const ScoreJob & a, ThreadRows & thread, int k, int r) {
    float * row = thread.horizontal[k][r & 1];
    if (thread.horizontal_source[k][r & 1] == r) return vector::vectors(row);

    thread.horizontal_source[k][r & 1] = r;
    const int source_width = a.width / kFactors[k];
    const float * source = a.parts[k] + static_cast<size_t>(r) * source_width * 8;
    auto * staging = vector::vectors(thread.staging);
    for (int v = 0; v < (source_width * 32 + 127) / 128; v++) staging[v] = vector::load_unaligned(source + 32 * v);

    const UpsampleTaps & taps = a.column_taps[k];
    const Vector<float> * weights = a.weight_lanes[k];
    const float * pixels = thread.staging;
    auto * out = vector::vectors(row);
    for (int x = 0; x < a.width; x += 4) {
        const Vector<float> first = gather_four_pixels(pixels + 8 * taps.first[x], pixels + 8 * taps.first[x + 1],
                                                       pixels + 8 * taps.first[x + 2], pixels + 8 * taps.first[x + 3]);
        const Vector<float> second =
            gather_four_pixels(pixels + 8 * taps.second[x], pixels + 8 * taps.second[x + 1],
                               pixels + 8 * taps.second[x + 2], pixels + 8 * taps.second[x + 3]);
        out[x / 4] = weights[x / 2] * first + weights[x / 2 + 1] * second;
    }
    return out;
}

void score1_row(const ScoreJob & a, ThreadRows & thread, int y, uint8_t * plane0, uint8_t * plane1) {
    const int W = a.width;
    const auto * u1 = vector::vectors(a.parts[0] + static_cast<size_t>(y) * W * 8);
    const Vector<float> * h[3][2];
    Vector<float> m[3][2];
    for (int k = 1; k <= 3; k++) {
        const UpsampleTaps & taps = a.row_taps[k];
        h[k - 1][0] = horizontal_row(a, thread, k, taps.first[y]);
        h[k - 1][1] = horizontal_row(a, thread, k, taps.second[y]);
        m[k - 1][0] = Vector<float>::splat(taps.first_weight[y]);
        m[k - 1][1] = Vector<float>::splat(taps.second_weight[y]);
    }

    auto * out0 = vector::vectors(plane0 + kPadPixels * 4);
    auto * out1 = vector::vectors(plane1 + kPadPixels * 4);
    const SeluVectors constants = a.constants->score1;
    const auto sixteen_pixels = [&](int index) {
        Vector<int32_t> codes[4];
#pragma clang loop unroll(full)
        for (int v = 0; v < 4; v++) {
            Vector<float> sum = u1[index + v];
#pragma clang loop unroll(full)
            for (int k = 0; k < 3; k++) {
                const Vector<float> top = m[k][0] * h[k][0][index + v];
                const Vector<float> bottom = m[k][1] * h[k][1][index + v];
                sum = sum + (top + bottom);
            }
            codes[v] = selu_codes_of_values(sum, constants);
        }
        return pack_codes(codes[0], codes[1], codes[2], codes[3]);
    };

    for (int x = 0; x < W; x += 32) {
        const Vector<uint8_t> low = sixteen_pixels(x / 4);
        asm volatile("" ::: "memory");
        const Vector<uint8_t> high = sixteen_pixels(x / 4 + 4);
        const VectorPair<uint8_t> planes = deinterleave_chunks<4>(high, low);
        out0[x / 32] = planes.low();
        out1[x / 32] = planes.high();
    }
}

constexpr int kLayerGroups = 4;

template <int Outputs, int Planes, int Groups>
inline void layer_sums(const ScoreHeadTensor & layer, const uint8_t * const rows[3][2], int x,
                       Vector<int32_t> sums[Outputs][Groups]) {
#pragma clang loop unroll(full)
    for (int n = 0; n < Outputs; n++) {
#pragma clang loop unroll(full)
        for (int g = 0; g < Groups; g++) sums[n][g] = Vector<int32_t>::zero();
    }

#pragma clang loop unroll(full)
    for (int dy = 0; dy < 3; dy++) {
#pragma clang loop unroll(full)
        for (int plane = 0; plane < Planes; plane++) {
            const auto * words = vector::vectors(rows[dy][plane] + static_cast<size_t>(kPadPixels + x) * 4);
            Vector<uint8_t> loaded[Groups + 2];
#pragma clang loop unroll(full)
            for (int g = 0; g < Groups + 2; g++) loaded[g] = words[g - 1];

#pragma clang loop unroll(full)
            for (int dx = 0; dx < 3; dx++) {
                Vector<uint8_t> shifted[Groups];
#pragma clang loop unroll(full)
                for (int g = 0; g < Groups; g++) {
                    shifted[g] = dx == 1   ? loaded[g + 1]
                                 : dx == 0 ? slide_up(loaded[g + 1], loaded[g], 4)
                                           : slide_down(loaded[g + 2], loaded[g + 1], 4);
                }

                const int tap = 3 * dy + dx;
#pragma clang loop unroll(full)
                for (int n = 0; n < Outputs; n++) {
                    const int32_t weight = layer.weights[(n * 9 + tap) * Planes + plane];
#pragma clang loop unroll(full)
                    for (int g = 0; g < Groups; g++)
                        sums[n][g] = dot_product_accumulate_scalar(sums[n][g], shifted[g], weight);
                }
            }
        }
    }

#pragma clang loop unroll(full)
    for (int n = 0; n < Outputs; n++) {
        const Vector<int32_t> correction = Vector<int32_t>::splat(layer.corrections[n]);
#pragma clang loop unroll(full)
        for (int g = 0; g < Groups; g++) sums[n][g] = sums[n][g] - correction;
    }
}

template <int Planes, int Groups>
inline void hidden_step(const ScoreJob & a, int index, const uint8_t * const rows[3][2], int x, Vector<uint8_t> * out) {
    Vector<int32_t> sums[4][Groups];
    layer_sums<4, Planes, Groups>(a.layers[index], rows, x, sums);
#pragma clang loop unroll(full)
    for (int g = 0; g < Groups; g++) {
        Vector<int32_t> codes[4];
#pragma clang loop unroll(full)
        for (int n = 0; n < 4; n++) codes[n] = selu_codes(sums[n][g], a.constants->layers[index][n]);
        out[x / 32 + g] = pack_to_uint8_interleaved(codes[0], codes[1], codes[2], codes[3]);
    }
}

template <int Planes>
void hidden_row(const ScoreJob & a, int index, const uint8_t * const rows[3][2], uint8_t * output) {
    auto * out = vector::vectors(output + kPadPixels * 4);
    const int width = a.width;
    int x = 0;
    for (; x + 32 * kLayerGroups <= width; x += 32 * kLayerGroups)
        hidden_step<Planes, kLayerGroups>(a, index, rows, x, out);
    for (; x < width; x += 32) hidden_step<Planes, 1>(a, index, rows, x, out);
}

template <int Groups>
inline void score_step(const ScoreJob & a, const uint8_t * const rows[3][2], int x, float * output) {
    const ScoreHeadTensor & layer = a.layers[2];
    Vector<int32_t> sums[1][Groups];
    layer_sums<1, 1, Groups>(layer, rows, x, sums);
    const Vector<float> scale = Vector<float>::splat(layer.constants[0]);
    const Vector<float> bias = Vector<float>::splat(layer.constants[1]);
    const Vector<float> minus_log2e = Vector<float>::splat(-1.4426950408889634f);
    const Vector<float> one = Vector<float>::splat(1.0f);

#pragma clang loop unroll(full)
    for (int g = 0; g < Groups; g++) {
        const Vector<float> logit = to_float(sums[0][g]) * scale + bias;
        const Vector<float> exponential = vector::exp2(logit * minus_log2e);
        store(output + x + 32 * g, vector::reciprocal(one + exponential));
    }
}

void score_row(const ScoreJob & a, const uint8_t * const rows[3][2], float * output) {
    const int width = a.width;
    int x = 0;
    for (; x + 32 * kLayerGroups <= width; x += 32 * kLayerGroups) score_step<kLayerGroups>(a, rows, x, output);
    for (; x < width; x += 32) score_step<1>(a, rows, x, output);
}

void score_band(const ScoreJob & a, int band, uint8_t * area) {
    const int first = a.height * band / kBands;
    const int end = a.height * (band + 1) / kBands;
    const int row_bytes = (a.width + 2 * kPadPixels) * 4;
    const Vector<uint8_t> * pads = a.constants->pads;

    ThreadRows rows_of_thread;
    uint8_t * upsampling_rows = area + score_band_buffer_bytes(a.width);
    rows_of_thread.rings = area;
    for (int k = 1; k < 4; k++) {
        for (int slot = 0; slot < 2; slot++) {
            rows_of_thread.horizontal[k][slot] =
                reinterpret_cast<float *>(upsampling_rows + static_cast<size_t>(2 * (k - 1) + slot) * a.width * 32);
            rows_of_thread.horizontal_source[k][slot] = -1;
        }
    }
    rows_of_thread.staging = reinterpret_cast<float *>(upsampling_rows + static_cast<size_t>(6) * a.width * 32);

    const PlaneRows level1{rows_of_thread.rings, row_bytes};
    uint8_t * level2_rows = rows_of_thread.rings + 6 * row_bytes;
    uint8_t * level3_rows = rows_of_thread.rings + 9 * row_bytes;
    const auto score2_row = [&](int y) { return level2_rows + static_cast<size_t>(ring(y)) * row_bytes; };
    const auto score3_row = [&](int y) { return level3_rows + static_cast<size_t>(ring(y)) * row_bytes; };

    for (int r = 0; r < 3; r++) {
        fill_pad_row(level1.row(r, 0), a.width, pads[0]);
        fill_pad_row(level1.row(r, 1), a.width, pads[1]);
        fill_pad_row(score2_row(r), a.width, pads[2]);
        fill_pad_row(score3_row(r), a.width, pads[3]);
    }

    for (int t = first - kHalo; t < end + kHalo; t++) {
        if (t >= 0 && t < a.height) {
            score1_row(a, rows_of_thread, t, level1.row(ring(t), 0), level1.row(ring(t), 1));
        } else {
            fill_pad_row(level1.row(ring(t), 0), a.width, pads[0]);
            fill_pad_row(level1.row(ring(t), 1), a.width, pads[1]);
        }

        const int y2 = t - 1;
        if (y2 >= first - 2 && y2 < end + 2) {
            if (y2 >= 0 && y2 < a.height) {
                const uint8_t * rows[3][2];
                for (int dy = 0; dy < 3; dy++) {
                    rows[dy][0] = level1.row(ring(y2 - 1 + dy), 0);
                    rows[dy][1] = level1.row(ring(y2 - 1 + dy), 1);
                }
                hidden_row<2>(a, 0, rows, score2_row(y2));
            } else {
                fill_pad_row(score2_row(y2), a.width, pads[2]);
            }
        }

        const int y3 = t - 2;
        if (y3 >= first - 1 && y3 < end + 1) {
            if (y3 >= 0 && y3 < a.height) {
                const uint8_t * rows[3][2];
                for (int dy = 0; dy < 3; dy++) {
                    rows[dy][0] = score2_row(y3 - 1 + dy);
                    rows[dy][1] = nullptr;
                }
                hidden_row<1>(a, 1, rows, score3_row(y3));
            } else {
                fill_pad_row(score3_row(y3), a.width, pads[3]);
            }
        }

        const int y4 = t - 3;
        if (y4 >= first && y4 < end) {
            const uint8_t * rows[3][2];
            for (int dy = 0; dy < 3; dy++) {
                rows[dy][0] = score3_row(y4 - 1 + dy);
                rows[dy][1] = nullptr;
            }
            score_row(a, rows, a.score_map + static_cast<size_t>(y4) * a.width);
        }
    }
}

Vector<uint8_t> pad_words(const float * zero_points) {
    alignas(128) uint8_t bytes[128];
    for (int i = 0; i < 128; i++) bytes[i] = static_cast<uint8_t>(zero_points[i % 4]);
    return vector::load(bytes);
}

constexpr size_t tap_base(int part, int height, int width) {
    return static_cast<size_t>(part) * 2 * (width + height);
}

UpsampleTaps column_taps(const int * indices, const float * weights, int part, int height, int width) {
    const size_t base = tap_base(part, height, width);
    return {indices + base, indices + base + width, weights + base, weights + base + width};
}

UpsampleTaps row_taps(const int * indices, const float * weights, int part, int height, int width) {
    const size_t base = tap_base(part, height, width) + static_cast<size_t>(2) * width;
    return {indices + base, indices + base + height, weights + base, weights + base + height};
}

void fill_upsample_taps(int source, int target, int * indices, float * weights, int first, int end) {
    for (int i = first; i < end; i++) {
        const scalar::BilinearTap tap = scalar::bilinear_tap_aligned(i, source, target);
        indices[i] = tap.i0;
        indices[target + i] = tap.i1;
        weights[i] = tap.l0;
        weights[target + i] = tap.l1;
    }
}

void fill_weight_lanes(const UpsampleTaps & taps, int first, int end, Vector<float> * lanes) {
    for (int x = first; x < end; x += 4) {
        alignas(128) float group[64];
        for (int j = 0; j < 4; j++) {
            for (int c = 0; c < 8; c++) {
                group[8 * j + c] = taps.first_weight[x + j];
                group[32 + 8 * j + c] = taps.second_weight[x + j];
            }
        }
        lanes[x / 2] = vector::load(group);
        lanes[x / 2 + 1] = vector::load(group + 32);
    }
}

struct TapJob {
    int height;
    int width;
    int * indices;
    float * weights;
    Vector<float> * lanes;
};

void fill_band_taps(const TapJob & a, int band) {
    const int first_column = a.width * band / kBands;
    const int end_column = a.width * (band + 1) / kBands;
    const int first_row = a.height * band / kBands;
    const int end_row = a.height * (band + 1) / kBands;
    for (int part = 1; part < 4; part++) {
        const size_t base = tap_base(part, a.height, a.width);
        const size_t rows = base + static_cast<size_t>(2) * a.width;
        fill_upsample_taps(a.width / kFactors[part], a.width, a.indices + base, a.weights + base, first_column,
                           end_column);
        fill_upsample_taps(a.height / kFactors[part], a.height, a.indices + rows, a.weights + rows, first_row, end_row);
        fill_weight_lanes(column_taps(a.indices, a.weights, part, a.height, a.width), first_column, end_column,
                          a.lanes + static_cast<size_t>(part - 1) * a.width / 2);
    }
}

constexpr int kRadius = 2;
constexpr float kSoftArgmaxScale = 14.426950408889634f;
constexpr int kItemKeypoints = 8;

inline Vector<float> previous_lanes(Vector<float> current, Vector<float> previous, int lanes) {
    return slide_up(current, previous, 4 * lanes);
}
inline Vector<float> next_lanes(Vector<float> current, Vector<float> next, int lanes) {
    return slide_down(next, current, 4 * lanes);
}

void horizontal_max_row(const float * input, float * output, int width) {
    const auto * row = vector::vectors(input);
    auto * out = vector::vectors(output);
    const int vectors = width / 32;
    const Vector<float> zero = Vector<float>::zero();

    for (int v = 0; v < vectors; v++) {
        const Vector<float> previous = v > 0 ? row[v - 1] : zero;
        const Vector<float> current = row[v];
        const Vector<float> next = v + 1 < vectors ? row[v + 1] : zero;
        Vector<float> m = max(current, previous_lanes(current, previous, 1));
        m = max(m, previous_lanes(current, previous, 2));
        m = max(m, next_lanes(current, next, 1));
        out[v] = max(m, next_lanes(current, next, 2));
    }
}

constexpr int kNmsRingRows = 6;
constexpr int kInitialMask = 0;
constexpr int kSuppression = 1;
constexpr int kMaskUpdate = 2;

struct NmsPass {
    const float * scores;
    float * mask;
    float * suppressed;
    float * supp;
    int height;
    int width;
};

template <int kKind>
void nms_band(const NmsPass & a, int band, float * ring) {
    const int height = a.height;
    const int width = a.width;
    const int vectors = width / 32;
    const int ring_row_stride = width + 32;
    const int first_y = height * band / kBands;
    const int end_y = height * (band + 1) / kBands;
    const Vector<float> zero = Vector<float>::zero();
    const Vector<float> one = Vector<float>::splat(1.0f);
    const float * source = kKind == kInitialMask ? a.scores : kKind == kSuppression ? a.mask : a.suppressed;
    auto * zero_row = vector::vectors(ring + static_cast<size_t>(kNmsRingRows) * ring_row_stride);
    for (int v = 0; v < ring_row_stride / 32; v++) zero_row[v] = zero;
    int next = first_y - kRadius > 0 ? first_y - kRadius : 0;

    for (int y = first_y; y < end_y; y += 2) {
        const int needed = y + kRadius + 1 < height - 1 ? y + kRadius + 1 : height - 1;
        while (next <= needed) {
            horizontal_max_row(source + static_cast<size_t>(next) * width,
                               ring + static_cast<size_t>(next % kNmsRingRows) * ring_row_stride, width);
            next++;
        }

        const Vector<float> * window[kNmsRingRows];
        for (int r = 0; r < kNmsRingRows; r++) {
            const int ry = y - kRadius + r;
            window[r] = ry >= 0 && ry < height
                            ? vector::vectors(ring + static_cast<size_t>(ry % kNmsRingRows) * ring_row_stride)
                            : zero_row;
        }

        const int two = y + 1 < end_y;
        const size_t offset0 = static_cast<size_t>(y) * width;
        const size_t offset1 = two != 0 ? offset0 + width : offset0;
        const Vector<float> * last_row = two != 0 ? window[5] : window[0];

        if constexpr (kKind == kInitialMask) {
            const auto * scores0 = vector::vectors(a.scores + offset0);
            const auto * scores1 = vector::vectors(a.scores + offset1);
            auto * mask0 = vector::vectors(a.mask + offset0);
            auto * mask1 = vector::vectors(a.mask + offset1);
            for (int v = 0; v < vectors; v++) {
                const Vector<float> shared = max(max(window[1][v], window[2][v]), max(window[3][v], window[4][v]));
                const Vector<float> max0 = max(shared, window[0][v]);
                const Vector<float> max1 = two != 0 ? max(shared, last_row[v]) : max0;
                mask0[v] = select(reinterpret<int32_t>(scores0[v]) == reinterpret<int32_t>(max0), one, zero);
                mask1[v] = select(reinterpret<int32_t>(scores1[v]) == reinterpret<int32_t>(max1), one, zero);
            }
        } else if constexpr (kKind == kSuppression) {
            const auto * scores0 = vector::vectors(a.scores + offset0);
            const auto * scores1 = vector::vectors(a.scores + offset1);
            auto * suppressed0 = vector::vectors(a.suppressed + offset0);
            auto * suppressed1 = vector::vectors(a.suppressed + offset1);
            auto * supp0 = vector::vectors(a.supp + offset0);
            auto * supp1 = vector::vectors(a.supp + offset1);
            for (int v = 0; v < vectors; v++) {
                const Vector<float> shared = max(max(window[1][v], window[2][v]), max(window[3][v], window[4][v]));
                const Vector<float> max0 = max(shared, window[0][v]);
                const Vector<float> max1 = two != 0 ? max(shared, last_row[v]) : max0;
                const Mask s0 = max0 > zero;
                const Mask s1 = max1 > zero;
                supp0[v] = select(s0, one, zero);
                suppressed0[v] = select(s0, zero, scores0[v]);
                supp1[v] = select(s1, one, zero);
                suppressed1[v] = select(s1, zero, scores1[v]);
            }
        } else {
            auto * mask0 = vector::vectors(a.mask + offset0);
            auto * mask1 = vector::vectors(a.mask + offset1);
            const auto * suppressed0 = vector::vectors(a.suppressed + offset0);
            const auto * suppressed1 = vector::vectors(a.suppressed + offset1);
            const auto * supp0 = vector::vectors(a.supp + offset0);
            const auto * supp1 = vector::vectors(a.supp + offset1);
            for (int v = 0; v < vectors; v++) {
                const Vector<float> shared = max(max(window[1][v], window[2][v]), max(window[3][v], window[4][v]));
                const Vector<float> max0 = max(shared, window[0][v]);
                const Vector<float> max1 = two != 0 ? max(shared, last_row[v]) : max0;
                const Mask is_new0 = reinterpret<int32_t>(suppressed0[v]) == reinterpret<int32_t>(max0);
                const Mask not_supp0 = reinterpret<int32_t>(supp0[v]) == reinterpret<int32_t>(zero);
                mask0[v] = select(is_new0 & not_supp0, one, mask0[v]);
                const Mask is_new1 = reinterpret<int32_t>(suppressed1[v]) == reinterpret<int32_t>(max1);
                const Mask not_supp1 = reinterpret<int32_t>(supp1[v]) == reinterpret<int32_t>(zero);
                mask1[v] = select(is_new1 & not_supp1, one, mask1[v]);
            }
        }
    }
}

struct CandidateJob {
    const float * scores;
    const float * mask;
    int height;
    int width;
    float threshold;
    float * candidate_scores;
    int32_t * candidate_positions;
    int * counts;
    int capacity;
};

void collect_candidates(const CandidateJob & a, int band) {
    const int H = a.height;
    const int W = a.width;
    const int first = H * band / 4;
    const int end = H * (band + 1) / 4;
    float * scores = a.candidate_scores + static_cast<size_t>(band) * a.capacity;
    int32_t * positions = a.candidate_positions + static_cast<size_t>(band) * a.capacity;
    const Vector<float> threshold = Vector<float>::splat(a.threshold);
    const Vector<uint32_t> lane_bits = vector::load(vector::kWordLaneBits.bits);
    const Vector<float> one = Vector<float>::splat(1.0f);
    int count = 0;
    alignas(128) uint32_t reduced[32];

    for (int y = first; y < end; y++) {
        if (y < kRadius || y >= H - kRadius) continue;

        const float * score_row = a.scores + static_cast<size_t>(y) * W;
        const auto * scores_v = vector::vectors(score_row);
        const auto * mask = vector::vectors(a.mask + static_cast<size_t>(y) * W);
        for (int v = 0; v < W / 32; v++) {
            const Mask candidate =
                (reinterpret<int32_t>(mask[v]) == reinterpret<int32_t>(one)) & (scores_v[v] > threshold);
            Vector<uint32_t> bits = select(candidate, lane_bits, Vector<uint32_t>::zero());
            bits = vector::or_to_all_lanes(bits);
            store(reduced, bits);
            for (uint32_t m = reduced[0]; m != 0; m &= m - 1) {
                const int x = 32 * v + static_cast<int>(Q6_R_ct0_R(m));
                if (x < kRadius || x >= W - kRadius || count >= a.capacity) continue;
                scores[count] = score_row[x];
                positions[count++] = (y << 16) | x;
            }
        }
    }
    a.counts[band] = count;
}

struct RefinementJob {
    const float * score_map;
    int height;
    int width;
    const int32_t * positions;
    int count;
    float * keypoints;
    float * normalized;
    float * scores;
};

float bilinear_score(const RefinementJob & a, float nx, float ny) {
    const float width_scale = static_cast<float>(a.width - 1);
    const float height_scale = static_cast<float>(a.height - 1);

    const float x_shifted = nx + 1.0f;
    const float x_halved = x_shifted / 2.0f;
    const float ix = x_halved * width_scale;
    const float y_shifted = ny + 1.0f;
    const float y_halved = y_shifted / 2.0f;
    const float iy = y_halved * height_scale;

    const float ix_nw = floorf(ix);
    const float iy_nw = floorf(iy);
    const float ix_se = ix_nw + 1.0f;
    const float iy_se = iy_nw + 1.0f;

    const float east = ix - ix_nw;
    const float west = ix_se - ix;
    const float south = iy - iy_nw;
    const float north = iy_se - iy;
    const float weights[4] = {west * north, east * north, west * south, east * south};
    const int xs[4] = {static_cast<int>(ix_nw), static_cast<int>(ix_se), static_cast<int>(ix_nw),
                       static_cast<int>(ix_se)};
    const int ys[4] = {static_cast<int>(iy_nw), static_cast<int>(iy_nw), static_cast<int>(iy_se),
                       static_cast<int>(iy_se)};

    float value = 0.0f;
    for (int c = 0; c < 4; c++) {
        if (xs[c] < 0 || xs[c] >= a.width || ys[c] < 0 || ys[c] >= a.height) continue;
        const float term = a.score_map[static_cast<size_t>(ys[c]) * a.width + xs[c]] * weights[c];
        value = value + term;
    }
    return value;
}

void refine_keypoints(const RefinementJob & a, int item) {
    const float width_scale = static_cast<float>(a.width - 1);
    const float height_scale = static_cast<float>(a.height - 1);
    const int first = kItemKeypoints * item;
    alignas(128) float window[32];

    for (int k = first; k < first + kItemKeypoints && k < a.count; k++) {
        const int x = a.positions[k] & 0xffff;
        const int y = a.positions[k] >> 16;
        for (int dy = 0; dy < 5; dy++) {
            for (int dx = 0; dx < 5; dx++) {
                window[5 * dy + dx] = a.score_map[static_cast<size_t>(y - kRadius + dy) * a.width + x - kRadius + dx];
            }
        }

        float maximum = window[0];
        for (int t = 1; t < 25; t++) maximum = window[t] > maximum ? window[t] : maximum;
        for (int t = 25; t < 32; t++) window[t] = maximum;
        const Vector<float> exponents = (vector::load(window) - maximum) * kSoftArgmaxScale;
        store(window, vector::exp2(exponents));

        float total = 0.0f;
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        for (int t = 0; t < 25; t++) {
            const float e = window[t];
            const float weighted_x = e * static_cast<float>(t % 5 - kRadius);
            const float weighted_y = e * static_cast<float>(t / 5 - kRadius);
            total = total + e;
            sum_x = sum_x + weighted_x;
            sum_y = sum_y + weighted_y;
        }

        const float residual_x = sum_x / total;
        const float residual_y = sum_y / total;
        const float kx = static_cast<float>(x) + residual_x;
        const float ky = static_cast<float>(y) + residual_y;
        const float ratio_x = kx / width_scale;
        const float doubled_x = ratio_x * 2.0f;
        const float nx = doubled_x - 1.0f;
        const float ratio_y = ky / height_scale;
        const float doubled_y = ratio_y * 2.0f;
        const float ny = doubled_y - 1.0f;
        a.normalized[2 * k] = nx;
        a.normalized[2 * k + 1] = ny;
        a.scores[k] = bilinear_score(a, nx, ny);

        const float shifted_x = nx + 1.0f;
        const float scaled_x = width_scale * shifted_x;
        a.keypoints[2 * k] = scaled_x / 2.0f;
        const float shifted_y = ny + 1.0f;
        const float scaled_y = height_scale * shifted_y;
        a.keypoints[2 * k + 1] = scaled_y / 2.0f;
    }
}

constexpr int kSamples = 16;
constexpr int kPatchBytes = 9 * 128;
constexpr int kSortRowsStride = kMaximumDescriptorHeight + 2;
constexpr int kItemPatches = 4;
constexpr int kItemSamples = 8;
constexpr int kItemDescriptors = 32;
constexpr int kPrefetchItems = 8;

inline Vector<int32_t> codes_as_words(const uint8_t * codes) {
    const VectorPair<uint16_t> halfwords = widen(vector::load_unaligned(codes));
    return reinterpret<int32_t>(widen(halfwords.low()).low());
}

inline Vector<float> dequantize(const uint8_t * codes, Vector<float> zero, Vector<float> scale) {
    return (to_float(codes_as_words(codes)) - zero) * scale;
}

struct CodeMap {
    const uint8_t * codes;
    int width;
    Vector<float> zero;
    Vector<float> scale;
    Vector<float> at(int row, int column) const {
        return dequantize(codes + (static_cast<size_t>(row) * width + column) * 32, zero, scale);
    }
};
struct ValueMap {
    const float * values;
    int width;
    Vector<float> at(int row, int column) const {
        return vector::load(values + (static_cast<size_t>(row) * width + column) * 32);
    }
};

struct FeatureMaps {
    int height;
    int width;
    CodeMap agg1;
    CodeMap agg2;
    ValueMap agg3;
    ValueMap agg4;
    UpsampleTaps row_taps[4];
    UpsampleTaps column_taps[4];
    bool agg2_in_vtcm;
};

inline int clamp_index(int v, int size) {
    return v < 0 ? 0 : v >= size ? size - 1 : v;
}

template <int Rows, int Columns, class Map>
inline void upsampled_block(const Map & map, const UpsampleTaps & row_taps, const UpsampleTaps & column_taps,
                            const int * rows, const int * columns, Vector<float> * __restrict out) {
    Vector<float> horizontal[Rows][2][Columns];
#pragma clang loop unroll(full)
    for (int i = 0; i < Rows; i++) {
        const int source_rows[2] = {row_taps.first[rows[i]], row_taps.second[rows[i]]};
#pragma clang loop unroll(full)
        for (int k = 0; k < 2; k++) {
#pragma clang loop unroll(full)
            for (int j = 0; j < Columns; j++) {
                const int c = columns[j];
                const Vector<float> left = map.at(source_rows[k], column_taps.first[c]);
                const Vector<float> right = map.at(source_rows[k], column_taps.second[c]);
                horizontal[i][k][j] = column_taps.first_weight[c] * left + column_taps.second_weight[c] * right;
            }
        }
    }

#pragma clang loop unroll(full)
    for (int i = 0; i < Rows; i++) {
        const Vector<float> m0 = Vector<float>::splat(row_taps.first_weight[rows[i]]);
        const Vector<float> m1 = Vector<float>::splat(row_taps.second_weight[rows[i]]);
#pragma clang loop unroll(full)
        for (int j = 0; j < Columns; j++) {
            out[4 * (Columns * i + j)] = m0 * horizontal[i][0][j] + m1 * horizontal[i][1][j];
        }
    }
}

template <int Rows, int Columns>
inline void feature_block(const FeatureMaps & maps, int y, int x, Vector<float> * __restrict out) {
    int rows[Rows];
    int columns[Columns];
#pragma clang loop unroll(full)
    for (int i = 0; i < Rows; i++) rows[i] = clamp_index(y + i, maps.height);
#pragma clang loop unroll(full)
    for (int j = 0; j < Columns; j++) columns[j] = clamp_index(x + j, maps.width);

#pragma clang loop unroll(full)
    for (int i = 0; i < Rows; i++) {
#pragma clang loop unroll(full)
        for (int j = 0; j < Columns; j++) out[4 * (Columns * i + j)] = maps.agg1.at(rows[i], columns[j]);
    }
    upsampled_block<Rows, Columns>(maps.agg2, maps.row_taps[1], maps.column_taps[1], rows, columns, out + 1);
    upsampled_block<Rows, Columns>(maps.agg3, maps.row_taps[2], maps.column_taps[2], rows, columns, out + 2);
    upsampled_block<Rows, Columns>(maps.agg4, maps.row_taps[3], maps.column_taps[3], rows, columns, out + 3);
}

template <class Map>
inline void upsampled_corners(const Map & map, const UpsampleTaps & row_taps, const UpsampleTaps & column_taps,
                              const int rows[2], const int columns[2], Vector<float> * __restrict out) {
    const int source_rows[3] = {row_taps.first[rows[0]], row_taps.second[rows[0]], row_taps.second[rows[1]]};
    const int source_columns[3] = {column_taps.first[columns[0]], column_taps.second[columns[0]],
                                   column_taps.second[columns[1]]};
    const Mask rows_chained = Mask::uniform(row_taps.first[rows[1]] != source_rows[0]);
    const Mask columns_chained = Mask::uniform(column_taps.first[columns[1]] != source_columns[0]);

    Vector<float> sources[3][3];
#pragma clang loop unroll(full)
    for (int r = 0; r < 3; r++) {
#pragma clang loop unroll(full)
        for (int c = 0; c < 3; c++) sources[r][c] = map.at(source_rows[r], source_columns[c]);
    }

    const Vector<float> l00 = Vector<float>::splat(column_taps.first_weight[columns[0]]);
    const Vector<float> l01 = Vector<float>::splat(column_taps.second_weight[columns[0]]);
    const Vector<float> l10 = Vector<float>::splat(column_taps.first_weight[columns[1]]);
    const Vector<float> l11 = Vector<float>::splat(column_taps.second_weight[columns[1]]);
    Vector<float> horizontal[3][2];
#pragma clang loop unroll(full)
    for (int r = 0; r < 3; r++) {
        horizontal[r][0] = l00 * sources[r][0] + l01 * sources[r][1];
        const Vector<float> left = select(columns_chained, sources[r][1], sources[r][0]);
        const Vector<float> right = select(columns_chained, sources[r][2], sources[r][1]);
        horizontal[r][1] = l10 * left + l11 * right;
    }

    const Vector<float> m00 = Vector<float>::splat(row_taps.first_weight[rows[0]]);
    const Vector<float> m01 = Vector<float>::splat(row_taps.second_weight[rows[0]]);
    const Vector<float> m10 = Vector<float>::splat(row_taps.first_weight[rows[1]]);
    const Vector<float> m11 = Vector<float>::splat(row_taps.second_weight[rows[1]]);
#pragma clang loop unroll(full)
    for (int j = 0; j < 2; j++) {
        out[4 * j] = m00 * horizontal[0][j] + m01 * horizontal[1][j];
        const Vector<float> top = select(rows_chained, horizontal[1][j], horizontal[0][j]);
        const Vector<float> bottom = select(rows_chained, horizontal[2][j], horizontal[1][j]);
        out[4 * (2 + j)] = m10 * top + m11 * bottom;
    }
}

inline void corner_feature_vectors(const FeatureMaps & maps, int y, int x, Vector<float> * __restrict out) {
    const int rows[2] = {clamp_index(y, maps.height), clamp_index(y + 1, maps.height)};
    const int columns[2] = {clamp_index(x, maps.width), clamp_index(x + 1, maps.width)};
    Vector<float> agg1[4];
#pragma clang loop unroll(full)
    for (int corner = 0; corner < 4; corner++) agg1[corner] = maps.agg1.at(rows[corner / 2], columns[corner % 2]);
    upsampled_corners(maps.agg2, maps.row_taps[1], maps.column_taps[1], rows, columns, out + 1);
    upsampled_corners(maps.agg3, maps.row_taps[2], maps.column_taps[2], rows, columns, out + 2);
    upsampled_corners(maps.agg4, maps.row_taps[3], maps.column_taps[3], rows, columns, out + 3);
#pragma clang loop unroll(full)
    for (int corner = 0; corner < 4; corner++) out[4 * corner] = agg1[corner];
}

inline void normalize_batch(Vector<float> * vectors, int count) {
    tile::l2_normalize_batch<4>(vectors, count);
}

inline Vector<uint8_t> quantize(const Vector<float> v[4], const float * r, const float * z) {
    Vector<int32_t> codes[4];
    for (int k = 0; k < 4; k++) {
        const Vector<float> rk = vector::load_unaligned(r + 32 * k);
        const Vector<float> zk = vector::load_unaligned(z + 32 * k);
        codes[k] = truncate_to_int32(v[k] * rk + zk);
    }
    return pack_codes(codes[0], codes[1], codes[2], codes[3]);
}

struct KeypointGeometry {
    float x;
    float y;
};

inline KeypointGeometry keypoint_pixels(const float * keypoints, int n, float width_scale, float height_scale) {
    const float half_x = keypoints[2 * n] / 2.0f;
    const float shifted_x = half_x + 0.5f;
    const float half_y = keypoints[2 * n + 1] / 2.0f;
    const float shifted_y = half_y + 0.5f;
    return {shifted_x * width_scale, shifted_y * height_scale};
}

CodeMap code_map(const uint8_t * codes, int width, const StageConstants & constants, int part) {
    return {codes, width, vector::load_unaligned(constants.aggregation_zero[part]),
            vector::load_unaligned(constants.aggregation_scale[part])};
}

struct SmallMapJob {
    CodeMap codes[2];
    float * values[2];
    int widths[2];
    int first_rows;
};

void dequantize_small_maps(const SmallMapJob & a, int item) {
    const int map = item < a.first_rows ? 0 : 1;
    const int row = map == 0 ? item : item - a.first_rows;
    const CodeMap & codes = a.codes[map];
    auto * out = vector::vectors(a.values[map] + static_cast<size_t>(row) * a.widths[map] * 32);
    for (int x = 0; x < a.widths[map]; x++) out[x] = codes.at(row, x);
}

struct PatchJob {
    FeatureMaps maps;
    const float * keypoints;
    int count;
    uint8_t * patches;
    const float * patch_r;
    const float * patch_z;
};

void patch_codes(const PatchJob & a, int item, Vector<float> * window) {
    const FeatureMaps maps = a.maps;
    const int first = kItemPatches * item;

    for (int n = first; n < first + kItemPatches && n < a.count; n++) {
        const KeypointGeometry k =
            keypoint_pixels(a.keypoints, n, static_cast<float>(maps.width - 1), static_cast<float>(maps.height - 1));
        int corner_x = static_cast<int>(static_cast<float>(static_cast<int>(k.x)) - 0.5f);
        int corner_y = static_cast<int>(static_cast<float>(static_cast<int>(k.y)) - 0.5f);
        corner_x = corner_x < 0 ? 0 : corner_x > maps.width - 4 ? maps.width - 4 : corner_x;
        corner_y = corner_y < 0 ? 0 : corner_y > maps.height - 4 ? maps.height - 4 : corner_y;

        for (int row = 0; row < 3; row++) feature_block<1, 3>(maps, corner_y + row, corner_x, window + 12 * row);
        normalize_batch(window, 9);

        auto * row = vector::vectors(a.patches + static_cast<size_t>(n) * kPatchBytes);
        for (int tap = 0; tap < 9; tap++) row[tap] = quantize(window + 4 * tap, a.patch_r, a.patch_z);
    }
}

inline float clamp_offset(float v, float limit) {
    const float low = v < -limit ? -limit : v;
    return low > limit ? limit : low;
}
inline int floor_to_int(float v) {
    const int truncated = static_cast<int>(v);
    return v < static_cast<float>(truncated) ? truncated - 1 : truncated;
}

inline int sort_row(int y, int height) {
    const int clamped = y < -1 ? -1 : y > height - 1 ? height - 1 : y;
    return clamped + 1;
}

struct PlanJob {
    const float * keypoints;
    int count;
    int height;
    int width;
    const float * offsets;
    SamplePosition * positions;
    int * row_counts;
};

void plan_positions(const PlanJob & a, int slice) {
    const int height = a.height;
    const float limit = static_cast<float>(height > a.width ? height : a.width) / 4.0f;
    const float width_scale = static_cast<float>(a.width - 1);
    const float height_scale = static_cast<float>(height - 1);
    int * counts = a.row_counts + static_cast<size_t>(slice) * kSortRowsStride;
    memset(counts, 0, static_cast<size_t>(height + 1) * 4);
    const int end = a.count * (slice + 1) / kSortSlices;

    for (int n = a.count * slice / kSortSlices; n < end; n++) {
        const KeypointGeometry k = keypoint_pixels(a.keypoints, n, width_scale, height_scale);
        const float * offsets = a.offsets + static_cast<size_t>(n) * 32;
        for (int p = 0; p < kSamples; p++) {
            const float dx = clamp_offset(offsets[p], limit);
            const float dy = clamp_offset(offsets[kSamples + p], limit);
            const float position_x = k.x + dx;
            const float position_y = k.y + dy;

            const float doubled_x = 2.0f * position_x;
            const float ratio_x = doubled_x / width_scale;
            const float nx = ratio_x - 1.0f;
            const float doubled_y = 2.0f * position_y;
            const float ratio_y = doubled_y / height_scale;
            const float ny = ratio_y - 1.0f;

            const float shifted_x = nx + 1.0f;
            const float halved_x = shifted_x * 0.5f;
            const float ix = halved_x * width_scale;
            const float shifted_y = ny + 1.0f;
            const float halved_y = shifted_y * 0.5f;
            const float iy = halved_y * height_scale;

            const int x0 = floor_to_int(ix);
            const int y0 = floor_to_int(iy);
            const float ix_nw = static_cast<float>(x0);
            const float iy_nw = static_cast<float>(y0);
            const float ix_se = ix_nw + 1.0f;
            const float iy_se = iy_nw + 1.0f;

            const float east = ix - ix_nw;
            const float west = ix_se - ix;
            const float south = iy - iy_nw;
            const float north = iy_se - iy;

            SamplePosition & sample = a.positions[kSamples * n + p];
            sample.y = y0;
            sample.x = x0;
            sample.weight[0] = west * north;
            sample.weight[1] = east * north;
            sample.weight[2] = west * south;
            sample.weight[3] = east * south;
            counts[sort_row(y0, height)]++;
        }
    }
}

struct ScatterJob {
    int count;
    int height;
    const SamplePosition * positions;
    int * row_counts;
    int * sample_order;
};

void scatter_order(const ScatterJob & a, int slice) {
    int * next = a.row_counts + static_cast<size_t>(slice) * kSortRowsStride;
    const int end = kSamples * (a.count * (slice + 1) / kSortSlices);
    for (int i = kSamples * (a.count * slice / kSortSlices); i < end; i++) {
        a.sample_order[next[sort_row(a.positions[i].y, a.height)]++] = i;
    }
}

struct SampleJob {
    FeatureMaps maps;
    const SamplePosition * positions;
    const int * sample_order;
    int count;
    uint8_t * samples;
    const float * samples_r;
    const float * samples_z;
};

inline int item_bottom_row(const SampleJob & a, int item) {
    const int total = kSamples * a.count;
    const int last = (kItemSamples * (item + 1) < total ? kItemSamples * (item + 1) : total) - 1;
    return clamp_index(a.positions[a.sample_order[last]].y + 1, a.maps.height);
}

inline void prefetch_rows_after(const uint8_t * codes, int width, int previous, int bottom) {
    const int first = previous + 1 > bottom - 3 ? previous + 1 : bottom - 3;
    if (first > bottom) return;
    const uint32_t row_bytes = static_cast<uint32_t>(width) * 32;
    vector::prefetch_to_l2(codes + first * row_bytes, row_bytes / 4, row_bytes / 4, 4 * (bottom - first + 1));
}

void prefetch_new_rows(const SampleJob & a, const FeatureMaps & maps, int item) {
    const int ahead = item + kPrefetchItems;
    if (kItemSamples * ahead >= kSamples * a.count) return;

    const int step = maps.agg2_in_vtcm ? 1 : 2;
    const int bottom = item_bottom_row(a, ahead);
    const int previous_bottom = ahead >= step ? item_bottom_row(a, ahead - step) : -1;
    if (maps.agg2_in_vtcm || item % 2 == 0) {
        prefetch_rows_after(maps.agg1.codes, maps.width, previous_bottom, bottom);
    } else {
        const UpsampleTaps & row_taps = maps.row_taps[1];
        const int source_bottom = row_taps.second[bottom];
        const int previous_source_bottom = previous_bottom >= 0 ? row_taps.second[previous_bottom] : -1;
        prefetch_rows_after(maps.agg2.codes, maps.agg2.width, previous_source_bottom, source_bottom);
    }
}

void sample_codes(const SampleJob & a, int item, Vector<float> * corners) {
    const FeatureMaps maps = a.maps;
    const int total = kSamples * a.count;
    const int first = kItemSamples * item;
    const int count = total - first < kItemSamples ? total - first : kItemSamples;

    prefetch_new_rows(a, maps, item);
    for (int i = 0; i < count; i++) {
        const SamplePosition & sample = a.positions[a.sample_order[first + i]];
        corner_feature_vectors(maps, sample.y, sample.x, corners + 16 * i);
    }
    normalize_batch(corners, 4 * count);

    for (int i = 0; i < count; i++) {
        const int index = a.sample_order[first + i];
        const SamplePosition & sample = a.positions[index];
        Vector<float> value[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                  Vector<float>::zero()};
#pragma clang loop unroll(full)
        for (int c = 0; c < 4; c++) {
            const int cy = sample.y + c / 2;
            const int cx = sample.x + c % 2;
            const bool inside = cy >= 0 && cy < maps.height && cx >= 0 && cx < maps.width;
            const Vector<float> weight = Vector<float>::splat(inside ? sample.weight[c] : 0.0f);
            const Vector<float> * corner = corners + 16 * i + 4 * c;
#pragma clang loop unroll(full)
            for (int lane_group = 0; lane_group < 4; lane_group++) {
                value[lane_group] = value[lane_group] + corner[lane_group] * weight;
            }
        }

        vector::vector_at<uint8_t>(a.samples + static_cast<size_t>(index) * 128) =
            quantize(value, a.samples_r, a.samples_z);
    }
}

struct NormalizeJob {
    const float * rows;
    int count;
    _Float16 * descriptors;
};

void normalize_descriptors(const NormalizeJob & a, int item, Vector<float> * v) {
    const int first = kItemDescriptors * item;
    const int count = a.count - first < kItemDescriptors ? a.count - first : kItemDescriptors;

    for (int i = 0; i < count; i++) {
        const auto * row = vector::vectors(a.rows + static_cast<size_t>(first + i) * 128);
        for (int k = 0; k < 4; k++) v[4 * i + k] = row[k];
    }
    normalize_batch(v, count);

    for (int i = 0; i < count; i++) {
        _Float16 * out = a.descriptors + static_cast<size_t>(first + i) * 128;
        for (int half = 0; half < 2; half++) {
            store_unaligned(out + 64 * half, to_float16(v[4 * i + 2 * half], v[4 * i + 2 * half + 1]));
        }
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
    uint32_t * count;
    const uint8_t * vtcm;
    size_t vtcm_bytes;
};

struct GraphLayout {
    static constexpr GraphArguments planned() {
        return GraphArguments{{},      480,     640,     1024,    0.0f,    nullptr, nullptr,
                              nullptr, nullptr, nullptr, nullptr, nullptr, 0};
    }
};

bool in_vtcm(const GraphArguments & a, const void * pointer) {
    const auto * bytes = static_cast<const uint8_t *>(pointer);
    return bytes >= a.vtcm && bytes < a.vtcm + a.vtcm_bytes;
}

constexpr size_t kMapSlackPixels = 8;
constexpr size_t kReadSlackBytes = 256;

constexpr size_t pixel_count(const GraphArguments & a, int divisor) {
    return static_cast<size_t>(a.height / divisor) * (a.width / divisor);
}

constexpr size_t image_row_bytes(int width) {
    return (static_cast<size_t>(width) + 127) / 128 * 128 + 256;
}

constexpr size_t keypoint_capacity(const GraphArguments & a) {
    return static_cast<size_t>(a.max_keypoints + 63) / 64 * 64;
}

constexpr size_t candidate_capacity(const GraphArguments & a) {
    return pixel_count(a, 1) / 16;
}

struct Image : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (static_cast<size_t>(a.height) + 2) * image_row_bytes(a.width);
    }
};

struct ModelConstants {
    ChannelConstants block1;
    SamplingConstants sampling[4];
    ScoreConstants score;
};

struct Constants : schedule::Tensor<ModelConstants, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

template <int kDivisor, int kChannels, schedule::Memory kMemory = schedule::Memory::kChosen>
struct Map : schedule::Tensor<uint8_t, kMemory> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (pixel_count(a, kDivisor) + kMapSlackPixels) * kChannels + kReadSlackBytes;
    }
};

struct Block1Mid : Map<1, 32> {};
struct X1 : Map<1, 32> {};
struct X1Pool : Map<2, 32> {};
struct Block2Concatenated : Map<2, 64> {};
struct X2 : Map<2, 32> {};
struct X2Pool : Map<8, 32> {};
struct Block3Mid : Map<8, 64> {};
struct X3 : Map<8, 64> {};
struct X3Pool : Map<32, 64> {};
struct Block4Mid : Map<32, 128> {};
struct X4 : Map<32, 128> {};

template <int kPart>
struct Aggregation : Map<kFactors[kPart], 32, (kPart < 2 ? schedule::Memory::kDdr : schedule::Memory::kChosen)> {};

struct CopiedAggregation1 : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) { return pixel_count(a, 2) * 32; }
};

template <int kPart>
struct Part : schedule::Tensor<float, (kPart < 2 ? schedule::Memory::kDdr : schedule::Memory::kChosen)> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return pixel_count(a, kFactors[kPart]) * 8 * sizeof(float) + kReadSlackBytes;
    }
};

struct Offsets : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (pixel_count(a, 8) + kItemPixels) * 32 * sizeof(float);
    }
};

struct Dequantized : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) { return (pixel_count(a, 8) + 1) * 64 * sizeof(float); }
};

struct Tables : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (pixel_count(a, 8) + kItemPixels - 1) / kItemPixels * kDeformableTableBytes;
    }
};

struct Columns : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) {
        const size_t block3 = pixel_count(a, 8) * 640;
        const size_t block4 = pixel_count(a, 32) * 1280;
        return (block3 > block4 ? block3 : block4) + kMapSlackPixels * 1280 + kReadSlackBytes;
    }
};

struct TapIndices : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return tap_base(4, a.height, a.width) * sizeof(int); }
};

struct TapWeights : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return tap_base(4, a.height, a.width) * sizeof(float); }
};

struct WeightLanes : schedule::Tensor<Vector<float>> {
    static constexpr size_t bytes(const GraphArguments & a) { return static_cast<size_t>(3) * a.width * 64; }
};

struct ScoreMap : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return pixel_count(a, 1) * sizeof(float); }
};

struct NmsScores : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) { return pixel_count(a, 1) * sizeof(float); }
};

template <int kMap>
struct DetectionMap : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) { return pixel_count(a, 1) * sizeof(float); }
};

struct CandidateScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * candidate_capacity(a) * sizeof(float); }
};

struct CandidatePositions : schedule::Tensor<int32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * candidate_capacity(a) * sizeof(int32_t); }
};

struct CandidateCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct Threshold : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct SortScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * candidate_capacity(a) * sizeof(float); }
};

struct SortPositions : schedule::Tensor<int32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return kBands * candidate_capacity(a) * sizeof(int32_t); }
};

struct SortedBands : schedule::Tensor<score_sort::SortedBand, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
};

struct SelectedPositions : schedule::Tensor<int32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return keypoint_capacity(a) * sizeof(int32_t); }
};

struct Selection {
    int count;
};

struct SelectedKeypoints : schedule::Tensor<Selection, schedule::Memory::kDdr> {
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

struct Normalized : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return keypoint_capacity(a) * 2 * sizeof(float); }
};

struct KeypointScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return keypoint_capacity(a) * sizeof(float); }
};

struct SmallMaps : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (pixel_count(a, 8) + pixel_count(a, 32)) * 32 * sizeof(float) + kReadSlackBytes;
    }
};

template <size_t kRowBytes>
struct KeypointRows : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return (keypoint_capacity(a) + kMapSlackPixels) * kRowBytes + kReadSlackBytes;
    }
};

struct Patches : KeypointRows<kPatchBytes> {};
struct Hidden : KeypointRows<32> {};
struct Samples : KeypointRows<kSamples * 128> {};
struct FeatureCodes : KeypointRows<kSamples * 128> {};

struct SampleOffsets : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return keypoint_capacity(a) * 32 * sizeof(float); }
};

struct DescriptorRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const GraphArguments & a) { return keypoint_capacity(a) * 128 * sizeof(float); }
};

struct SamplePositions : schedule::Tensor<SamplePosition, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) {
        return keypoint_capacity(a) * kSamples * sizeof(SamplePosition);
    }
};

struct SampleOrder : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments & a) { return keypoint_capacity(a) * kSamples * sizeof(int); }
};

struct RowCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const GraphArguments &) {
        return static_cast<size_t>(kSortSlices) * kSortRowsStride * sizeof(int);
    }
};

using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

template <class... Edges>
using With = schedule::Placed<GraphArguments, Edges...>;

template <int kChannels, int kTaps, int kColumns, int kRowBlocks, int kStripRows = 0>
using Shape = convolution_int8::Shape<kChannels, kTaps, 1, kColumns, false, kRowBlocks, kStripRows>;

struct ConvolutionValues {
    int height;
    int width;
    const uint8_t * weights;
    const uint8_t * padding;
    const float * selu;
};

template <class S>
struct Weighted : int8_maps::Layout<S> {
    static Vector<uint8_t> padding(const ConvolutionValues & a, int g) {
        alignas(128) uint8_t bytes[128] = {};
        if (a.padding != nullptr) {
            memcpy(bytes, a.padding + 128 * g, S::kChannels - 128 * g < 128 ? S::kChannels - 128 * g : 128);
        }
        return vector::load<uint8_t>(bytes);
    }
    static const float * selu(const ConvolutionValues & a) { return a.selu; }
};

template <class S, int kStride>
struct SeluMaps : Weighted<S> {
    static int map_stride(const ConvolutionValues &) { return kStride; }
};

template <class S, int kStride, int kColumns>
struct FloatRows : Weighted<S> {
    static int out_stride(const ConvolutionValues &) { return kStride; }
    static int out_columns(const ConvolutionValues &) { return kColumns; }
};

using CodesUses = int8_maps::CodesUses<ConvolutionValues>;
using CodesIntoUses = int8_maps::UpdatedCodesUses<ConvolutionValues>;
using RowsUses = int8_maps::RowsUses<ConvolutionValues>;

template <class S, class V, class Source, class Target, class Uses = CodesUses, int kStride = S::kColumns>
using Codes = schedule::Bound<
    int8_maps::CodesEntry<Uses, SeluMaps<S, kStride>, convolution_int8::SeluCodes<SeluMaps<S, kStride>>>, V, Source,
    Target>;

template <class S, class V, class Source, class Target, int kStride, int kColumns>
using Rows = schedule::Bound<int8_maps::RowsSchedule<RowsUses, FloatRows<S, kStride, kColumns>>, V, Source, Target>;

template <class S>
ConvolutionValues selu_values(const LayerWeights & model, int weights, int height, int width) {
    const uint8_t * aux = model.part<uint8_t>(weights + 1);
    constexpr size_t kConstants =
        scalar::round_up<size_t>(static_cast<size_t>(convolution_int8::kSeluConstantCount) * S::kColumns * 4, 128);
    return {height, width, model.part<uint8_t>(weights), S::kTaps == 9 ? aux + kConstants : nullptr,
            reinterpret_cast<const float *>(aux)};
}

template <class S, int kWeights, int kDivisor>
struct SeluOf {
    static ConvolutionValues of(const GraphArguments & g) {
        return selu_values<S>(g.model, kWeights, g.height / kDivisor, g.width / kDivisor);
    }
};

template <int kWeights, int kDivisor, bool kPadded>
struct RowsOf {
    static ConvolutionValues of(const GraphArguments & g) {
        return {g.height / kDivisor, g.width / kDivisor, g.model.part<uint8_t>(kWeights),
                kPadded ? g.model.part<uint8_t>(kWeights + 1) : nullptr, nullptr};
    }
};

int keypoint_rows(const Selection & selection) {
    return (selection.count + 63) / 64 * 64;
}

using Offset0Shape = Shape<kPatchBytes, 1, 32, 1>;
using Offset2Shape = Shape<32, 1, 32, 1>;
using FeaturesShape = Shape<128, 1, 128, 4>;
using AggregationShape = Shape<kSamples * 128, 1, 128, 1>;

struct Offset0Of {
    static ConvolutionValues of(const With<Reads<SelectedKeypoints>> & g) {
        return selu_values<Offset0Shape>(g.model, tensor::kDescriptorOffset0,
                                         keypoint_rows(*g.read<SelectedKeypoints>()) / 32, 32);
    }
};

struct Offset2Of {
    static ConvolutionValues of(const With<Reads<SelectedKeypoints>> & g) {
        return {keypoint_rows(*g.read<SelectedKeypoints>()) / 32, 32, g.model.part<uint8_t>(tensor::kDescriptorOffset2),
                nullptr, nullptr};
    }
};

struct FeaturesOf {
    static ConvolutionValues of(const With<Reads<SelectedKeypoints>> & g) {
        return selu_values<FeaturesShape>(g.model, tensor::kDescriptorFeatures,
                                          keypoint_rows(*g.read<SelectedKeypoints>()) * kSamples / 64, 64);
    }
};

struct AggregationOf {
    static ConvolutionValues of(const With<Reads<SelectedKeypoints>> & g) {
        return {keypoint_rows(*g.read<SelectedKeypoints>()) / 32, 32,
                g.model.part<uint8_t>(tensor::kDescriptorAggregation), nullptr, nullptr};
    }
};

struct ImageArrival {
    static runtime::Status run(const GraphArguments & a) {
        runtime::invalidate_host_input(a.image, static_cast<size_t>(a.height) * a.width);
        return {};
    }
};

struct ImageJob {
    const uint8_t * source;
    uint8_t * rows;
    size_t row_bytes;
    int height;
    int width;
};

void copy_image_band(const ImageJob & a, int band) {
    const Vector<uint8_t> zero = Vector<uint8_t>::splat(0);
    const size_t row_bytes = a.row_bytes;
    const size_t width = static_cast<size_t>(a.width);
    const size_t whole = width / vector::kVectorBytes * vector::kVectorBytes;
    const int first = a.height * band / kBands;
    const int end = a.height * (band + 1) / kBands;
    const auto clear = [&](uint8_t * row, size_t from) {
        for (size_t x = from; x < row_bytes; x += vector::kVectorBytes) vector::store(row + x, zero);
    };
    vector::prefetch_bytes(a.source + first * width, (end - first) * width);
    if (band == 0) clear(a.rows, 0);
    if (band == kBands - 1) clear(a.rows + (static_cast<size_t>(a.height) + 1) * row_bytes, 0);
    for (int y = first; y < end; y++) {
        uint8_t * row = a.rows + (static_cast<size_t>(y) + 1) * row_bytes;
        const uint8_t * source = a.source + y * width;
        vector::store(row, zero);
        for (size_t x = 0; x < whole; x += vector::kVectorBytes) {
            vector::store(row + vector::kVectorBytes + x, vector::load_unaligned<uint8_t>(source + x));
        }
        clear(row, vector::kVectorBytes + whole);
        if (whole < width) memcpy(row + vector::kVectorBytes + whole, source + whole, width - whole);
    }
}

struct ImageBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const ImageJob & a, schedule::Unit unit) { copy_image_band(a, unit.index); }
};

struct ImageOf {
    static ImageJob of(const With<Writes<Image>> & g) {
        return {g.image, g.write<Image>(), image_row_bytes(g.width), g.height, g.width};
    }
};

using ImageSchedule = schedule::WorkerPipeline<ImageJob, ImageBands, schedule::FixedUnits<kBands>>;

struct Block1ConstantsSetup {
    static runtime::Status run(const With<Writes<Constants>> & a) {
        ModelConstants & constants = *a.write<Constants>();
        const Block1Conv1Tensor block1(a.model.part<uint8_t>(tensor::kBlock1Conv1));
        for (int channel = 0; channel < kChannels; channel++) {
            constants.block1.channels[channel] =
                splat_selu_constants(block1.constants + convolution_int8::kSeluConstantCount * channel);
        }
        return {};
    }
};

struct SamplingConstantsSetup {
    static runtime::Status run(const With<Updates<Constants>> & a) {
        ModelConstants & constants = *a.write<Constants>();
        constexpr int kOffsetTensors[4] = {tensor::kBlock3Conv1Offset, tensor::kBlock3Conv2Offset,
                                           tensor::kBlock4Conv1Offset, tensor::kBlock4Conv2Offset};
        constexpr int kOffsetChannels[4] = {32, 64, 64, 128};
        for (int layer = 0; layer < 4; layer++) {
            fill_sampling_constants(a.model.part<uint8_t>(kOffsetTensors[layer] + 1), kOffsetChannels[layer],
                                    constants.sampling[layer]);
        }
        return {};
    }
};

struct ScoreConstantsSetup {
    static runtime::Status run(const With<Updates<Constants>> & a) {
        ModelConstants & constants = *a.write<Constants>();
        const StageConstants stage(a.model.part<uint8_t>(tensor::kStageConstants));
        ScoreConstants & score = constants.score;
        score.score1 = lane_selu_constants(stage.score1_selu);
        float score1_zero_low[4];
        float score1_zero_high[4];
        for (int c = 0; c < 4; c++) {
            score1_zero_low[c] = stage.score_zero[0][c];
            score1_zero_high[c] = stage.score_zero[0][4 + c];
        }
        score.pads[0] = pad_words(score1_zero_low);
        score.pads[1] = pad_words(score1_zero_high);
        score.pads[2] = pad_words(stage.score_zero[1]);
        score.pads[3] = pad_words(stage.score_zero[2]);
        const ScoreHeadTensor layers[2] = {ScoreHeadTensor(a.model.part<uint8_t>(tensor::kScoreHead2), 4, 2),
                                           ScoreHeadTensor(a.model.part<uint8_t>(tensor::kScoreHead4), 4, 1)};
        for (int index = 0; index < 2; index++) {
            for (int n = 0; n < 4; n++) {
                score.layers[index][n] =
                    splat_selu_constants(layers[index].constants + convolution_int8::kSeluConstantCount * n);
            }
        }
        return {};
    }
};

struct Block1Rows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const Block1Job & a) { return a.height; }
    static void run(const Block1Job & a, schedule::Unit unit) { block1_conv1_row(a, unit.index); }
};

struct Block1Of {
    static Block1Job of(const With<Reads<Image>, Reads<Constants>, Writes<Block1Mid>> & g) {
        const size_t row_bytes = image_row_bytes(g.width);
        return {g.read<Image>() + row_bytes + 128,
                row_bytes,
                g.height,
                g.width,
                Block1Conv1Tensor(g.model.part<uint8_t>(tensor::kBlock1Conv1)).weights,
                g.read<Constants>()->block1.channels,
                g.write<Block1Mid>()};
    }
};

using Block1Schedule = schedule::WorkerPipeline<Block1Job, Block1Rows>;

struct PooledRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const PoolingArguments & a) { return a.height / a.window; }
    static void run(const PoolingArguments & a, schedule::Unit unit) { pool_row(a, unit.index); }
};

using PoolSchedule = schedule::WorkerPipeline<PoolingArguments, PooledRows>;

struct Pool1Of {
    static PoolingArguments of(const With<Reads<X1>, Writes<X1Pool>, Writes<Block2Concatenated>> & g) {
        const StageConstants constants(g.model.part<uint8_t>(tensor::kStageConstants));
        return {g.read<X1>(),
                g.height,
                g.width,
                32,
                2,
                constants.x1_pool_k,
                constants.x1_pool_z,
                g.write<X1Pool>(),
                g.write<Block2Concatenated>()};
    }
};

struct Pool2Of {
    static PoolingArguments of(const With<Reads<X2>, Writes<X2Pool>> & g) {
        const StageConstants constants(g.model.part<uint8_t>(tensor::kStageConstants));
        return {g.read<X2>(),        g.height / 2,        g.width / 2,       32,     4,
                constants.x2_pool_k, constants.x2_pool_z, g.write<X2Pool>(), nullptr};
    }
};

struct Pool3Of {
    static PoolingArguments of(const With<Reads<X3>, Writes<X3Pool>> & g) {
        const StageConstants constants(g.model.part<uint8_t>(tensor::kStageConstants));
        return {g.read<X3>(),        g.height / 8,        g.width / 8,       64,     4,
                constants.x3_pool_k, constants.x3_pool_z, g.write<X3Pool>(), nullptr};
    }
};

struct DequantizedPixels {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const DeformableArguments & a) { return a.height * a.width / kDequantizeItemPixels + 1; }
    static void run(const DeformableArguments & a, schedule::Unit unit) { dequantize_pixels(a, unit.index); }
};

struct LaneTable : schedule::Staging<uint8_t, kDeformableLaneTableBytes> {};

struct PixelPositions {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const DeformableArguments & a, schedule::Unit unit, schedule::Local<LaneTable> lanes) {
        item_positions(a, unit.index, lanes.data);
    }
};

template <int kChunks, int kResidualChunks>
struct SampledColumns {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const DeformableArguments & a, schedule::Unit unit) {
        sample_pixel_columns<kChunks, kResidualChunks>(a, unit.index);
    }
};

struct PixelItemUnits {
    static int units(const DeformableArguments & a) { return (a.height * a.width + kItemPixels - 1) / kItemPixels; }
};

using DequantizeSchedule = schedule::WorkerPipeline<DeformableArguments, DequantizedPixels>;
using PositionSchedule = schedule::WorkerPipeline<DeformableArguments, PixelPositions, PixelItemUnits>;
template <int kChunks, int kResidualChunks>
using SamplingSchedule =
    schedule::WorkerPipeline<DeformableArguments, SampledColumns<kChunks, kResidualChunks>, PixelItemUnits>;

template <class Source, int kDivisor, int kChannels, int kLayer>
struct DequantizeOf {
    static DeformableArguments of(const With<Reads<Source>, Reads<Constants>, Writes<Dequantized>> & g) {
        DeformableArguments a{};
        a.input = g.template read<Source>();
        a.height = g.height / kDivisor;
        a.width = g.width / kDivisor;
        a.channels = kChannels;
        a.constants = &g.template read<Constants>()->sampling[kLayer];
        a.dequantized = g.template write<Dequantized>();
        return a;
    }
};

template <int kDivisor>
struct PositionOf {
    static DeformableArguments of(const With<Reads<Offsets>, Writes<Tables>> & g) {
        DeformableArguments a{};
        a.height = g.height / kDivisor;
        a.width = g.width / kDivisor;
        a.offsets = g.read<Offsets>();
        a.tables = g.write<Tables>();
        return a;
    }
};

template <int kDivisor, int kChannels, int kLayer, int kColumnStride>
DeformableArguments sampling_values(const GraphArguments & g, const ModelConstants * constants,
                                    const float * dequantized, const uint8_t * tables, uint8_t * columns) {
    DeformableArguments a{};
    a.height = g.height / kDivisor;
    a.width = g.width / kDivisor;
    a.channels = kChannels;
    a.constants = &constants->sampling[kLayer];
    a.dequantized = const_cast<float *>(dequantized);
    a.tables = const_cast<uint8_t *>(tables);
    a.columns = columns;
    a.column_stride = kColumnStride;
    return a;
}

constexpr int column_stride(int channels, int residual_channels) {
    return (9 * channels / 32 + residual_channels / 32 + 3) / 4 * 128;
}

template <int kDivisor, int kChannels, int kLayer, int kColumnStride>
struct SamplingOf {
    static_assert(kColumnStride == column_stride(kChannels, 0), "deformable column stride");
    static DeformableArguments of(
        const With<Reads<Dequantized>, Reads<Tables>, Reads<Constants>, Writes<Columns>> & g) {
        return sampling_values<kDivisor, kChannels, kLayer, kColumnStride>(
            g, g.template read<Constants>(), g.template read<Dequantized>(), g.template read<Tables>(),
            g.template write<Columns>());
    }
};

template <class Residual, int kDivisor, int kChannels, int kResidualChannels, int kLayer, int kColumnStride>
struct ResidualSamplingOf {
    static_assert(kColumnStride == column_stride(kChannels, kResidualChannels), "deformable column stride");
    static DeformableArguments of(
        const With<Reads<Dequantized>, Reads<Tables>, Reads<Constants>, Reads<Residual>, Writes<Columns>> & g) {
        DeformableArguments a = sampling_values<kDivisor, kChannels, kLayer, kColumnStride>(
            g, g.template read<Constants>(), g.template read<Dequantized>(), g.template read<Tables>(),
            g.template write<Columns>());
        a.residual = g.template read<Residual>();
        a.residual_channels = kResidualChannels;
        return a;
    }
};

template <class Source, class Target, int kDivisor, int kChannels, int kColumnStride, int kN, int kOffsetWeights,
          int kWeights, int kLayer, class Sampling>
using Deformable = schedule::Sequence<
    Rows<Shape<kChannels, 9, 32, 1>, RowsOf<kOffsetWeights, kDivisor, true>, Source, Offsets, 32, 32>,
    schedule::Bound<DequantizeSchedule, DequantizeOf<Source, kDivisor, kChannels, kLayer>>,
    schedule::Bound<PositionSchedule, PositionOf<kDivisor>>, Sampling,
    Codes<Shape<kColumnStride, 1, kN, 1>, SeluOf<Shape<kColumnStride, 1, kN, 1>, kWeights, kDivisor>, Columns, Target>>;

struct TapBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const TapJob & a, schedule::Unit unit) { fill_band_taps(a, unit.index); }
};

struct TapOf {
    static TapJob of(const With<Writes<TapIndices>, Writes<TapWeights>, Writes<WeightLanes>> & g) {
        return {g.height, g.width, g.write<TapIndices>(), g.write<TapWeights>(), g.write<WeightLanes>()};
    }
};

using TapSchedule = schedule::WorkerPipeline<TapJob, TapBands, schedule::FixedUnits<kBands>>;

struct BandArea : schedule::Staging<uint8_t> {
    static size_t count(const ScoreJob & a) { return thread_vtcm_bytes(a.width); }
};

struct ScoreBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const ScoreJob & a, schedule::Unit unit, schedule::Local<BandArea> area) {
        score_band(a, unit.index, area.data);
    }
};

struct ScoreOf {
    static ScoreJob of(const With<Reads<Part<0>>, Reads<Part<1>>, Reads<Part<2>>, Reads<Part<3>>, Reads<TapIndices>,
                                  Reads<TapWeights>, Reads<WeightLanes>, Reads<Constants>, Writes<ScoreMap>> & g) {
        ScoreJob job;
        job.height = g.height;
        job.width = g.width;
        job.parts[0] = g.read<Part<0>>();
        job.parts[1] = g.read<Part<1>>();
        job.parts[2] = g.read<Part<2>>();
        job.parts[3] = g.read<Part<3>>();
        job.column_taps[0] = {};
        job.row_taps[0] = {};
        job.weight_lanes[0] = nullptr;
        for (int k = 1; k < 4; k++) {
            job.column_taps[k] = column_taps(g.read<TapIndices>(), g.read<TapWeights>(), k, g.height, g.width);
            job.row_taps[k] = row_taps(g.read<TapIndices>(), g.read<TapWeights>(), k, g.height, g.width);
            job.weight_lanes[k] = g.read<WeightLanes>() + static_cast<size_t>(k - 1) * g.width / 2;
        }
        job.layers[0] = ScoreHeadTensor(g.model.part<uint8_t>(tensor::kScoreHead2), 4, 2);
        job.layers[1] = ScoreHeadTensor(g.model.part<uint8_t>(tensor::kScoreHead4), 4, 1);
        job.layers[2] = ScoreHeadTensor(g.model.part<uint8_t>(tensor::kScoreHead6), 1, 1);
        job.constants = &g.read<Constants>()->score;
        job.score_map = g.write<ScoreMap>();
        return job;
    }
};

using ScoreSchedule = schedule::WorkerPipeline<ScoreJob, ScoreBands, schedule::FixedUnits<kBands>>;

struct NmsCopy {
    static runtime::Status run(runtime::Session & session, const With<Reads<ScoreMap>, Writes<NmsScores>> & a) {
        if (!in_vtcm(a, a.write<NmsScores>())) return {};
        return runtime::copy_memory_parallel(session, a.write<NmsScores>(), a.read<ScoreMap>(),
                                             pixel_count(a, 1) * sizeof(float));
    }
};

const float * nms_scores(const GraphArguments & g, const float * copied, const float * score_map) {
    return in_vtcm(g, copied) ? copied : score_map;
}

struct NmsRing : schedule::Staging<float> {
    static size_t count(const NmsPass & a) { return static_cast<size_t>(kNmsRingRows + 1) * (a.width + 32); }
};

template <int kKind>
struct PassBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const NmsPass & a, schedule::Unit unit, schedule::Local<NmsRing> ring) {
        nms_band<kKind>(a, unit.index, ring.data);
    }
};

template <int kKind>
using PassSchedule = schedule::WorkerPipeline<NmsPass, PassBands<kKind>, schedule::FixedUnits<kBands>>;

struct InitialMaskOf {
    static NmsPass of(const With<Reads<NmsScores>, Reads<ScoreMap>, Writes<DetectionMap<1>>> & g) {
        return {nms_scores(g, g.read<NmsScores>(), g.read<ScoreMap>()),
                g.write<DetectionMap<1>>(),
                nullptr,
                nullptr,
                g.height,
                g.width};
    }
};

struct SuppressionOf {
    static NmsPass of(const With<Reads<NmsScores>, Reads<ScoreMap>, Reads<DetectionMap<1>>, Writes<DetectionMap<2>>,
                                 Writes<DetectionMap<3>>> & g) {
        return {nms_scores(g, g.read<NmsScores>(), g.read<ScoreMap>()),
                const_cast<float *>(g.read<DetectionMap<1>>()),
                g.write<DetectionMap<2>>(),
                g.write<DetectionMap<3>>(),
                g.height,
                g.width};
    }
};

struct MaskUpdateOf {
    static NmsPass of(const With<Updates<DetectionMap<1>>, Reads<DetectionMap<2>>, Reads<DetectionMap<3>>> & g) {
        return {nullptr,
                g.write<DetectionMap<1>>(),
                const_cast<float *>(g.read<DetectionMap<2>>()),
                const_cast<float *>(g.read<DetectionMap<3>>()),
                g.height,
                g.width};
    }
};

using SuppressionRound = schedule::Sequence<schedule::Bound<PassSchedule<kSuppression>, SuppressionOf>,
                                            schedule::Bound<PassSchedule<kMaskUpdate>, MaskUpdateOf>>;

struct CandidateBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const CandidateJob & a, schedule::Unit unit) { collect_candidates(a, unit.index); }
};

using CandidateSchedule = schedule::WorkerPipeline<CandidateJob, CandidateBands, schedule::FixedUnits<kBands>>;

template <class N>
CandidateJob candidate_job(const N & g, float threshold) {
    return {nms_scores(g, g.template read<NmsScores>(), g.template read<ScoreMap>()),
            g.template read<DetectionMap<1>>(),
            g.height,
            g.width,
            threshold,
            g.template write<CandidateScores>(),
            g.template write<CandidatePositions>(),
            g.template write<CandidateCounts>(),
            static_cast<int>(candidate_capacity(g))};
}

struct FirstCandidatesOf {
    static CandidateJob of(
        const With<Reads<NmsScores>, Reads<ScoreMap>, Reads<DetectionMap<1>>, Writes<CandidateScores>,
                   Writes<CandidatePositions>, Writes<CandidateCounts>> & g) {
        return candidate_job(g, g.threshold);
    }
};

struct MeanCandidatesOf {
    static CandidateJob of(
        const With<Reads<NmsScores>, Reads<ScoreMap>, Reads<DetectionMap<1>>, Reads<Threshold>, Writes<CandidateScores>,
                   Writes<CandidatePositions>, Writes<CandidateCounts>> & g) {
        return candidate_job(g, *g.read<Threshold>());
    }
};

int candidate_total(const int * counts) {
    return counts[0] + counts[1] + counts[2] + counts[3];
}

struct NoCandidates {
    static bool usable(const With<Reads<CandidateCounts>> & a) {
        return candidate_total(a.read<CandidateCounts>()) == 0;
    }
};

struct MeanThreshold {
    static runtime::Status run(const With<Reads<ScoreMap>, Writes<Threshold>> & a) {
        const int pixels = a.height * a.width;
        const float * score_map = a.read<ScoreMap>();
        double sum = 0.0;
        for (int i = 0; i < pixels; i++) sum += static_cast<double>(score_map[i]);
        *a.write<Threshold>() = static_cast<float>(sum / static_cast<double>(pixels));
        return {};
    }
};

struct SortOf {
    static score_sort::SortJob of(
        const With<Updates<CandidateScores>, Updates<CandidatePositions>, Reads<CandidateCounts>, Writes<SortScores>,
                   Writes<SortPositions>, Writes<SortedBands>> & g) {
        return {g.write<CandidateScores>(),
                g.write<CandidatePositions>(),
                g.write<SortScores>(),
                g.write<SortPositions>(),
                g.read<CandidateCounts>(),
                static_cast<int>(candidate_capacity(g)),
                g.write<SortedBands>()};
    }
};

struct KeypointMerge {
    static runtime::Status run(
        const With<Reads<CandidateCounts>, Reads<SortedBands>, Reads<CandidateScores>, Reads<CandidatePositions>,
                   Reads<SortScores>, Reads<SortPositions>, Writes<SelectedPositions>, Writes<SelectedKeypoints>> & a) {
        int32_t * out = a.write<SelectedPositions>();
        const int count = score_sort::merge_bands<kBands>(
            a.read<SortedBands>(), a.read<CandidateCounts>(), a.max_keypoints,
            [&](int index, float, int32_t position) { out[index] = position; });
        *a.write<SelectedKeypoints>() = Selection{count};
        return {};
    }
};

struct RefinedKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const RefinementJob & a) { return (a.count + kItemKeypoints - 1) / kItemKeypoints; }
    static void run(const RefinementJob & a, schedule::Unit unit) { refine_keypoints(a, unit.index); }
};

struct RefinementOf {
    static RefinementJob of(const With<Reads<ScoreMap>, Reads<SelectedKeypoints>, Reads<SelectedPositions>,
                                       Writes<Keypoints>, Writes<Normalized>, Writes<KeypointScores>> & g) {
        return {g.read<ScoreMap>(),
                g.height,
                g.width,
                g.read<SelectedPositions>(),
                g.read<SelectedKeypoints>()->count,
                g.write<Keypoints>(),
                g.write<Normalized>(),
                g.write<KeypointScores>()};
    }
};

using RefinementSchedule = schedule::WorkerPipeline<RefinementJob, RefinedKeypoints>;

struct KeypointOutputs {
    static runtime::Status run(const With<Reads<SelectedKeypoints>, Reads<Keypoints>, Reads<KeypointScores>> & a) {
        const int count = a.read<SelectedKeypoints>()->count;
        *a.count = static_cast<uint32_t>(count);
        memcpy(a.keypoints, a.read<Keypoints>(), static_cast<size_t>(count) * 8);
        memcpy(a.scores, a.read<KeypointScores>(), static_cast<size_t>(count) * 4);
        return {};
    }
};

struct HasKeypoints {
    static bool usable(const With<Reads<SelectedKeypoints>> & a) { return a.read<SelectedKeypoints>()->count > 0; }
};

FeatureMaps feature_maps(const GraphArguments & g, const uint8_t * agg1, const uint8_t * agg2, const float * small,
                         const int * indices, const float * weights) {
    const StageConstants constants(g.model.part<uint8_t>(tensor::kStageConstants));
    FeatureMaps maps;
    maps.height = g.height;
    maps.width = g.width;
    maps.agg1 = code_map(agg1, g.width, constants, 0);
    maps.agg2 = code_map(agg2, g.width / 2, constants, 1);
    maps.agg3 = {small, g.width / 8};
    maps.agg4 = {small + pixel_count(g, 8) * 32, g.width / 32};
    maps.row_taps[0] = {};
    maps.column_taps[0] = {};
    for (int part = 1; part < 4; part++) {
        maps.row_taps[part] = row_taps(indices, weights, part, g.height, g.width);
        maps.column_taps[part] = column_taps(indices, weights, part, g.height, g.width);
    }
    maps.agg2_in_vtcm = false;
    return maps;
}

struct SmallMapRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const SmallMapJob & a) { return a.first_rows + a.first_rows / 4; }
    static void run(const SmallMapJob & a, schedule::Unit unit) { dequantize_small_maps(a, unit.index); }
};

struct SmallMapOf {
    static SmallMapJob of(const With<Reads<Aggregation<2>>, Reads<Aggregation<3>>, Writes<SmallMaps>> & g) {
        const StageConstants constants(g.model.part<uint8_t>(tensor::kStageConstants));
        float * small = g.write<SmallMaps>();
        return {{code_map(g.read<Aggregation<2>>(), g.width / 8, constants, 2),
                 code_map(g.read<Aggregation<3>>(), g.width / 32, constants, 3)},
                {small, small + pixel_count(g, 8) * 32},
                {g.width / 8, g.width / 32},
                g.height / 8};
    }
};

using SmallMapSchedule = schedule::WorkerPipeline<SmallMapJob, SmallMapRows>;

struct PatchTail {
    static runtime::Status run(const With<Reads<SelectedKeypoints>, Writes<Patches>> & a) {
        const int count = a.read<SelectedKeypoints>()->count;
        memset(a.write<Patches>() + static_cast<size_t>(count) * kPatchBytes, 0,
               static_cast<size_t>(keypoint_rows(*a.read<SelectedKeypoints>()) - count) * kPatchBytes);
        return {};
    }
};

struct DescriptorScratch : schedule::Staging<Vector<float>, kDescriptorScratchVectors> {};

struct PatchItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const PatchJob & a) { return (a.count + kItemPatches - 1) / kItemPatches; }
    static void run(const PatchJob & a, schedule::Unit unit, schedule::Local<DescriptorScratch> scratch) {
        patch_codes(a, unit.index, scratch.data);
    }
};

struct PatchOf {
    static PatchJob of(
        const With<Reads<Aggregation<0>>, Reads<Aggregation<1>>, Reads<SmallMaps>, Reads<TapIndices>, Reads<TapWeights>,
                   Reads<Normalized>, Reads<SelectedKeypoints>, Updates<Patches>> & g) {
        const StageConstants constants(g.model.part<uint8_t>(tensor::kStageConstants));
        return {feature_maps(g, g.read<Aggregation<0>>(), g.read<Aggregation<1>>(), g.read<SmallMaps>(),
                             g.read<TapIndices>(), g.read<TapWeights>()),
                g.read<Normalized>(),
                g.read<SelectedKeypoints>()->count,
                g.write<Patches>(),
                constants.patch_r,
                constants.patch_z};
    }
};

using PatchSchedule = schedule::WorkerPipeline<PatchJob, PatchItems>;

struct SampleTail {
    static runtime::Status run(const With<Reads<SelectedKeypoints>, Writes<Samples>> & a) {
        const int count = a.read<SelectedKeypoints>()->count;
        memset(a.write<Samples>() + static_cast<size_t>(count) * kSamples * 128, 0,
               static_cast<size_t>(keypoint_rows(*a.read<SelectedKeypoints>()) - count) * kSamples * 128);
        return {};
    }
};

struct Aggregation1Copy {
    static runtime::Status run(runtime::Session & session,
                               const With<Reads<Aggregation<1>>, Writes<CopiedAggregation1>> & a) {
        if (!in_vtcm(a, a.write<CopiedAggregation1>())) return {};
        return runtime::copy_memory_parallel(session, a.write<CopiedAggregation1>(), a.read<Aggregation<1>>(),
                                             pixel_count(a, 2) * 32);
    }
};

struct PlannedSlices {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const PlanJob & a, schedule::Unit unit) { plan_positions(a, unit.index); }
};

struct PlanOf {
    static PlanJob of(const With<Reads<Normalized>, Reads<SelectedKeypoints>, Reads<SampleOffsets>,
                                 Writes<SamplePositions>, Writes<RowCounts>> & g) {
        return {g.read<Normalized>(),
                g.read<SelectedKeypoints>()->count,
                g.height,
                g.width,
                g.read<SampleOffsets>(),
                g.write<SamplePositions>(),
                g.write<RowCounts>()};
    }
};

using PlanSchedule = schedule::WorkerPipeline<PlanJob, PlannedSlices, schedule::FixedUnits<kSortSlices>>;

struct RowPrefix {
    static runtime::Status run(const With<Updates<RowCounts>> & a) {
        int * row_counts = a.write<RowCounts>();
        int place = 0;
        for (int row = 0; row <= a.height; row++) {
            for (int slice = 0; slice < kSortSlices; slice++) {
                int & count = row_counts[static_cast<size_t>(slice) * kSortRowsStride + row];
                const int samples = count;
                count = place;
                place += samples;
            }
        }
        return {};
    }
};

struct ScatteredSlices {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const ScatterJob & a, schedule::Unit unit) { scatter_order(a, unit.index); }
};

struct ScatterOf {
    static ScatterJob of(
        const With<Reads<SelectedKeypoints>, Reads<SamplePositions>, Updates<RowCounts>, Writes<SampleOrder>> & g) {
        return {g.read<SelectedKeypoints>()->count, g.height, g.read<SamplePositions>(), g.write<RowCounts>(),
                g.write<SampleOrder>()};
    }
};

using ScatterSchedule = schedule::WorkerPipeline<ScatterJob, ScatteredSlices, schedule::FixedUnits<kSortSlices>>;

struct SampledItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const SampleJob & a) { return (kSamples * a.count + kItemSamples - 1) / kItemSamples; }
    static void run(const SampleJob & a, schedule::Unit unit, schedule::Local<DescriptorScratch> scratch) {
        sample_codes(a, unit.index, scratch.data);
    }
};

struct SampleOf {
    static SampleJob of(const With<Reads<Aggregation<0>>, Reads<Aggregation<1>>, Reads<CopiedAggregation1>,
                                   Reads<SmallMaps>, Reads<TapIndices>, Reads<TapWeights>, Reads<SamplePositions>,
                                   Reads<SampleOrder>, Reads<SelectedKeypoints>, Updates<Samples>> & g) {
        const StageConstants constants(g.model.part<uint8_t>(tensor::kStageConstants));
        const bool copied = in_vtcm(g, g.read<CopiedAggregation1>());
        SampleJob job{
            feature_maps(g, g.read<Aggregation<0>>(), copied ? g.read<CopiedAggregation1>() : g.read<Aggregation<1>>(),
                         g.read<SmallMaps>(), g.read<TapIndices>(), g.read<TapWeights>()),
            g.read<SamplePositions>(),
            g.read<SampleOrder>(),
            g.read<SelectedKeypoints>()->count,
            g.write<Samples>(),
            constants.samples_r,
            constants.samples_z};
        job.maps.agg2_in_vtcm = copied;
        return job;
    }
};

using SampleSchedule = schedule::WorkerPipeline<SampleJob, SampledItems>;

struct NormalizedItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const NormalizeJob & a) { return (a.count + kItemDescriptors - 1) / kItemDescriptors; }
    static void run(const NormalizeJob & a, schedule::Unit unit, schedule::Local<DescriptorScratch> scratch) {
        normalize_descriptors(a, unit.index, scratch.data);
    }
};

struct NormalizeOf {
    static NormalizeJob of(const With<Reads<DescriptorRows>, Reads<SelectedKeypoints>, Writes<Descriptors>> & g) {
        return {g.read<DescriptorRows>(), g.read<SelectedKeypoints>()->count, g.write<Descriptors>()};
    }
};

using NormalizeSchedule = schedule::WorkerPipeline<NormalizeJob, NormalizedItems>;

struct DescriptorCopy {
    static runtime::Status run(runtime::Session & session,
                               const With<Reads<SelectedKeypoints>, Reads<Descriptors>> & a) {
        return copy_descriptors(session, a.features, a.descriptors, a.read<Descriptors>(),
                                a.read<SelectedKeypoints>()->count, protocol::aliked::kDescriptorDimensions);
    }
};

using DescriptorEntries = schedule::Sequence<
    schedule::Bound<SmallMapSchedule, SmallMapOf>, schedule::Serial<PatchTail>, schedule::Bound<PatchSchedule, PatchOf>,
    Codes<Offset0Shape, Offset0Of, Patches, Hidden>, Rows<Offset2Shape, Offset2Of, Hidden, SampleOffsets, 32, 32>,
    schedule::Serial<SampleTail>, schedule::Serial<Aggregation1Copy>, schedule::Bound<PlanSchedule, PlanOf>,
    schedule::Serial<RowPrefix>, schedule::Bound<ScatterSchedule, ScatterOf>, schedule::Bound<SampleSchedule, SampleOf>,
    Codes<FeaturesShape, FeaturesOf, Samples, FeatureCodes>,
    Rows<AggregationShape, AggregationOf, FeatureCodes, DescriptorRows, 128, 128>,
    schedule::Bound<NormalizeSchedule, NormalizeOf>, schedule::Serial<DescriptorCopy>>;

template <class S, int kWeights, int kDivisor, class Source, class Target>
using SeluLayer = Codes<S, SeluOf<S, kWeights, kDivisor>, Source, Target>;

template <int kPart, int kRowBlocks>
using PartRows = Rows<Shape<32, 1, 32, kRowBlocks>, RowsOf<tensor::kScoreHead0Part1 + kPart, kFactors[kPart], false>,
                      Aggregation<kPart>, Part<kPart>, 8, 8>;

using AlikedGraph = schedule::Graph<
    GraphArguments, GraphLayout,
    schedule::Sequence<
        schedule::Serial<ImageArrival>, schedule::Bound<ImageSchedule, ImageOf>, schedule::Serial<Block1ConstantsSetup>,
        schedule::Bound<Block1Schedule, Block1Of>,
        SeluLayer<Shape<32, 9, 32, 8>, tensor::kBlock1Conv2, 1, Block1Mid, X1>,
        SeluLayer<Shape<32, 1, 32, 8>, tensor::kConv1, 1, X1, Aggregation<0>>, PartRows<0, 8>,
        schedule::Bound<PoolSchedule, Pool1Of>,
        Codes<Shape<32, 9, 32, 8>, SeluOf<Shape<32, 9, 32, 8>, tensor::kBlock2Conv1, 2>, X1Pool, Block2Concatenated,
              CodesIntoUses, 64>,
        SeluLayer<Shape<64, 9, 32, 8, 16>, tensor::kBlock2Conv2, 2, Block2Concatenated, X2>,
        SeluLayer<Shape<32, 1, 32, 8>, tensor::kConv2, 2, X2, Aggregation<1>>, PartRows<1, 8>,
        schedule::Bound<PoolSchedule, Pool2Of>, schedule::Serial<SamplingConstantsSetup>,
        Deformable<X2Pool, Block3Mid, 8, 32, 384, 64, tensor::kBlock3Conv1Offset, tensor::kBlock3Conv1, 0,
                   schedule::Bound<SamplingSchedule<1, 0>, SamplingOf<8, 32, 0, 384>>>,
        Deformable<Block3Mid, X3, 8, 64, 640, 64, tensor::kBlock3Conv2Offset, tensor::kBlock3Conv2, 1,
                   schedule::Bound<SamplingSchedule<2, 1>, ResidualSamplingOf<X2Pool, 8, 64, 32, 1, 640>>>,
        SeluLayer<Shape<64, 1, 32, 1>, tensor::kConv3, 8, X3, Aggregation<2>>, PartRows<2, 1>,
        schedule::Bound<PoolSchedule, Pool3Of>,
        Deformable<X3Pool, Block4Mid, 32, 64, 640, 128, tensor::kBlock4Conv1Offset, tensor::kBlock4Conv1, 2,
                   schedule::Bound<SamplingSchedule<2, 0>, SamplingOf<32, 64, 2, 640>>>,
        Deformable<Block4Mid, X4, 32, 128, 1280, 128, tensor::kBlock4Conv2Offset, tensor::kBlock4Conv2, 3,
                   schedule::Bound<SamplingSchedule<4, 2>, ResidualSamplingOf<X3Pool, 32, 128, 64, 3, 1280>>>,
        SeluLayer<Shape<128, 1, 32, 1>, tensor::kConv4, 32, X4, Aggregation<3>>, PartRows<3, 1>,
        schedule::Bound<TapSchedule, TapOf>, schedule::Serial<ScoreConstantsSetup>,
        schedule::Bound<ScoreSchedule, ScoreOf>, schedule::Serial<NmsCopy>,
        schedule::Bound<PassSchedule<kInitialMask>, InitialMaskOf>, SuppressionRound, SuppressionRound,
        schedule::Bound<CandidateSchedule, FirstCandidatesOf>,
        schedule::Either<
            NoCandidates,
            schedule::Sequence<schedule::Serial<MeanThreshold>, schedule::Bound<CandidateSchedule, MeanCandidatesOf>>,
            schedule::Sequence<>>,
        schedule::Bound<score_sort::SortSchedule<kBands>, SortOf>, schedule::Serial<KeypointMerge>,
        schedule::Bound<RefinementSchedule, RefinementOf>, schedule::Serial<KeypointOutputs>,
        schedule::Either<HasKeypoints, DescriptorEntries, schedule::Sequence<>>>>;

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const int height = arguments.height;
    const int width = arguments.width;
    Features * features = feature_slot(session, arguments.slot);
    if (height % 32 != 0 || width % 32 != 0 || height < 64 || width < 64 || width > kMaximumWidth ||
        height > kMaximumDescriptorHeight || arguments.max_keypoints < 1 || features == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const runtime::Result<LayerWeights> model =
        parts_in_model(session, arguments.references, protocol::aliked::kReferences);
    if (!model) return std::unexpected(model.error());

    const runtime::Status status =
        prepare_features(features, arguments.max_keypoints, protocol::aliked::kDescriptorDimensions, height, width);
    if (!status) return status;
    const GraphArguments graph_arguments{*model,
                                         height,
                                         width,
                                         arguments.max_keypoints,
                                         arguments.threshold,
                                         arguments.image,
                                         features,
                                         arguments.keypoints,
                                         arguments.scores,
                                         arguments.descriptors,
                                         arguments.count,
                                         session.vtcm(),
                                         session.vtcm_bytes()};
    return AlikedGraph::run(use, graph_arguments);
}

}
