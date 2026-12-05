#include "dsp/models/aliked/aliked.h"

#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <HAP_perf.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/feature_slots.h"
#include "dsp/models/layer_weights.h"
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
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/transpose.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::aliked {
namespace {

namespace tensor = protocol::aliked::tensor;
namespace stat = protocol::aliked::stat;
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

struct Block1Layout {
    static const uint8_t * image(const Block1Job & a) { return a.image; }
    static size_t row_bytes(const Block1Job & a) { return a.row_bytes; }
    static int width(const Block1Job & a) { return a.width; }
    static const int32_t * weights(const Block1Job & a) { return a.weights; }
    static const SeluVectors * constants(const Block1Job & a) { return a.constants; }
    static uint8_t * output(const Block1Job & a) { return a.output; }
};

template <class L, class A>
concept Block1CodesLayout = requires(const A & a) {
    { L::image(a) } -> std::convertible_to<const uint8_t *>;
    { L::row_bytes(a) } -> std::convertible_to<size_t>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::weights(a) } -> std::convertible_to<const int32_t *>;
    { L::constants(a) } -> std::convertible_to<const SeluVectors *>;
    { L::output(a) } -> std::convertible_to<uint8_t *>;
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

template <class L, class A>
    requires Block1CodesLayout<L, A>
void block1_conv1_row(const A & a, int y) {
    const uint8_t * rows[3];
    for (int dy = 0; dy < 3; dy++) rows[dy] = L::image(a) + static_cast<ptrdiff_t>(y - 1 + dy) * L::row_bytes(a);
    uint8_t * output_row = L::output(a) + static_cast<size_t>(y) * L::width(a) * 32;
    const Vector<int32_t> zero = Vector<int32_t>::zero();

    for (int x0 = 0; x0 < L::width(a); x0 += 128) {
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
            if (first_pixel >= L::width(a)) break;

            Vector<uint8_t> even_words[4];
            Vector<uint8_t> odd_words[4];
            for (int quad = 0; quad < 4; quad++) {
                Vector<int32_t> even[4];
                Vector<int32_t> odd[4];
#pragma clang loop unroll(full)
                for (int c = 0; c < 4; c++) {
                    const int channel = 4 * quad + c;
                    VectorPair<int32_t> sums = make_pair(zero, zero);
                    const int32_t * weights = L::weights(a) + 9 * channel;
#pragma clang loop unroll(full)
                    for (int tap = 0; tap < 9; tap++) {
                        const Vector<int16_t> pixels =
                            reinterpret<int16_t>(half != 0 ? taps[tap].high() : taps[tap].low());
                        sums = multiply_accumulate_widening(sums, pixels, weights[tap]);
                    }
                    even[c] = selu_codes(sums.low(), L::constants(a)[channel]);
                    odd[c] = selu_codes(sums.high(), L::constants(a)[channel]);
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
                    if (pixel < L::width(a)) destination[4 * k + 2 * part] = padded.low();
                    if (pixel + 4 < L::width(a)) destination[4 * k + 2 * part + 1] = padded.high();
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

struct PoolingLayout {
    static const uint8_t * input(const PoolingArguments & a) { return a.input; }
    static int width(const PoolingArguments & a) { return a.width; }
    static int channels(const PoolingArguments & a) { return a.channels; }
    static int window(const PoolingArguments & a) { return a.window; }
    static const float * multipliers(const PoolingArguments & a) { return a.multipliers; }
    static const float * offsets(const PoolingArguments & a) { return a.offsets; }
    static uint8_t * output(const PoolingArguments & a) { return a.output; }
    static uint8_t * upper_half(const PoolingArguments & a) { return a.upper_half; }
};

template <class L, class A>
concept PooledCodesLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const uint8_t *>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::channels(a) } -> std::convertible_to<int>;
    { L::window(a) } -> std::convertible_to<int>;
    { L::multipliers(a) } -> std::convertible_to<const float *>;
    { L::offsets(a) } -> std::convertible_to<const float *>;
    { L::output(a) } -> std::convertible_to<uint8_t *>;
    { L::upper_half(a) } -> std::convertible_to<uint8_t *>;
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

template <class L, int Window, class A>
    requires PooledCodesLayout<L, A>
void pool32_row(const A & a, const uint8_t * rows, size_t row_bytes, int y, Vector<float> k0, Vector<float> z0) {
    const int output_width = L::width(a) / Window;
    uint8_t * output = L::output(a) + static_cast<size_t>(y) * output_width * 32;
    uint8_t * upper =
        L::upper_half(a) != nullptr ? L::upper_half(a) + static_cast<size_t>(y) * output_width * 64 : nullptr;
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

template <class L, class A>
    requires PooledCodesLayout<L, A>
void pool_row(const A & a, int y) {
    const int output_width = L::width(a) / L::window(a);
    const size_t row_bytes = static_cast<size_t>(L::width(a)) * L::channels(a);
    const uint8_t * rows = L::input(a) + static_cast<size_t>(y) * L::window(a) * row_bytes;
    const Vector<float> k0 = vector::load_unaligned(L::multipliers(a));
    const Vector<float> z0 = vector::load_unaligned(L::offsets(a));

    if (L::channels(a) == 64) {
        const Vector<float> k1 = vector::load_unaligned(L::multipliers(a) + 32);
        const Vector<float> z1 = vector::load_unaligned(L::offsets(a) + 32);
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

        memcpy(L::output(a) + static_cast<size_t>(y) * output_width * 64, row_codes,
               static_cast<size_t>(output_width) * 64);
        return;
    }

    if (L::window(a) == 2) {
        pool32_row<L, 2>(a, rows, row_bytes, y, k0, z0);
    } else {
        pool32_row<L, 4>(a, rows, row_bytes, y, k0, z0);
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
};

struct DeformableLayout {
    static const uint8_t * input(const DeformableArguments & a) { return a.input; }
    static int height(const DeformableArguments & a) { return a.height; }
    static int width(const DeformableArguments & a) { return a.width; }
    static int channels(const DeformableArguments & a) { return a.channels; }
    static const SamplingConstants * constants(const DeformableArguments & a) { return a.constants; }
    static const float * offsets(const DeformableArguments & a) { return a.offsets; }
    static float * dequantized(const DeformableArguments & a) { return a.dequantized; }
    static uint8_t * item_table(const DeformableArguments & a, int item) {
        return a.tables + static_cast<size_t>(item) * kDeformableTableBytes;
    }
    static const uint8_t * residual(const DeformableArguments & a) { return a.residual; }
    static uint8_t * columns(const DeformableArguments & a) { return a.columns; }
    static int column_stride(const DeformableArguments & a) { return a.column_stride; }
};

template <class L, class A>
concept PixelGridLayout = requires(const A & a) {
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept DequantizedPixelsLayout = PixelGridLayout<L, A> && requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const uint8_t *>;
    { L::channels(a) } -> std::convertible_to<int>;
    { L::constants(a) } -> std::convertible_to<const SamplingConstants *>;
    { L::dequantized(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
concept SampleTablesLayout = PixelGridLayout<L, A> && requires(const A & a, int item) {
    { L::offsets(a) } -> std::convertible_to<const float *>;
    { L::item_table(a, item) } -> std::convertible_to<uint8_t *>;
};

template <class L, class A>
concept SampledColumnsLayout = PixelGridLayout<L, A> && requires(const A & a, int item) {
    { L::constants(a) } -> std::convertible_to<const SamplingConstants *>;
    { L::dequantized(a) } -> std::convertible_to<const float *>;
    { L::item_table(a, item) } -> std::convertible_to<const uint8_t *>;
    { L::residual(a) } -> std::convertible_to<const uint8_t *>;
    { L::columns(a) } -> std::convertible_to<uint8_t *>;
    { L::column_stride(a) } -> std::convertible_to<int>;
};

template <class L, class A>
    requires DequantizedPixelsLayout<L, A>
void dequantize_pixels(const A & a, int item) {
    const int chunks = L::channels(a) / 32;
    const int pixels = L::height(a) * L::width(a);
    const int first = kDequantizeItemPixels * item;

    for (int p = first; p < first + kDequantizeItemPixels && p <= pixels; p++) {
        auto * out = vector::vectors(L::dequantized(a) + static_cast<size_t>(p) * L::channels(a));
        if (p == pixels) {
            for (int chunk = 0; chunk < chunks; chunk++) out[chunk] = Vector<float>::zero();
            continue;
        }

        const uint8_t * codes = L::input(a) + static_cast<size_t>(p) * L::channels(a);
        for (int chunk = 0; chunk < chunks; chunk++) {
            const VectorPair<uint16_t> halfwords = widen(vector::load_unaligned(codes + 32 * chunk));
            const Vector<int32_t> words = reinterpret<int32_t>(widen(halfwords.low()).low());
            out[chunk] = to_float(words - L::constants(a)->zero_codes[chunk]);
        }
    }
}

struct TapTable {
    Vector<float> weights[4];
    Vector<int32_t> corners[4];
};

template <class L, class A>
    requires SampleTablesLayout<L, A>
void position_table(const A & a, const float * offsets, HVX_Vector rows, HVX_Vector columns, TapTable * table) {
    Vector<uint32_t> offset_columns[32];
    vector::transpose_words_32x32_in_registers(offsets, 128, offset_columns, offset_columns + 16);

    const float limit = static_cast<float>(L::height(a) > L::width(a) ? L::height(a) : L::width(a)) / 4.0f;
    const Vector<float> upper = Vector<float>::splat(limit);
    const Vector<float> lower = Vector<float>::splat(-limit);
    const Vector<float> minus_one = Vector<float>::splat(-1.0f);
    const Vector<float> one = Vector<float>::splat(1.0f);
    const Vector<float> height = Vector<float>::splat(static_cast<float>(L::height(a)));
    const Vector<float> width = Vector<float>::splat(static_cast<float>(L::width(a)));
    const Vector<float> rows_f32 = to_float(Vector<int32_t>{rows});
    const Vector<float> columns_f32 = to_float(Vector<int32_t>{columns});
    const Vector<int32_t> zero_pixel = Vector<int32_t>::splat(L::height(a) * L::width(a));
    const Vector<int32_t> last_row = Vector<int32_t>::splat(L::height(a) - 1);
    const Vector<int32_t> last_column = Vector<int32_t>::splat(L::width(a) - 1);
    const Vector<int32_t> minus_one_int = Vector<int32_t>::splat(-1);
    const int width_halfwords = (L::width(a) << 16) | L::width(a);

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

template <class L, class A>
    requires SampleTablesLayout<L, A>
void item_positions(const A & a, int item, uint8_t * lane_table) {
    const int first = kItemPixels * item;

    alignas(128) int32_t lane_rows[kItemPixels];
    alignas(128) int32_t lane_columns[kItemPixels];
    for (int lane = 0, y = first / L::width(a), x = first % L::width(a); lane < kItemPixels; lane++) {
        lane_rows[lane] = y;
        lane_columns[lane] = x;
        if (++x == L::width(a)) {
            x = 0;
            y++;
        }
    }

    auto * lanes = reinterpret_cast<TapTable *>(lane_table);
    position_table<L>(a, L::offsets(a) + static_cast<size_t>(first) * 32, vector::load(lane_rows).bits,
                      vector::load(lane_columns).bits, lanes);

    auto * rows = reinterpret_cast<Vector<uint32_t> *>(L::item_table(a, item));
    for (int block = 0; block < kPixelRowWords / 32; block++) {
        Vector<uint32_t> columns[32];
        vector::transpose_words_32x32_in_registers(lanes + 4 * block, 128, columns, columns + 16);
        for (int pixel = 0; pixel < 32; pixel++) rows[pixel * (kPixelRowWords / 32) + block] = columns[pixel];
    }
}

template <class L, int Chunks, int ResidualChunks, class A>
    requires SampledColumnsLayout<L, A>
void sample_pixel_columns(const A & a, int item) {
    const int first = kItemPixels * item;
    const int end = first + kItemPixels < L::height(a) * L::width(a) ? first + kItemPixels : L::height(a) * L::width(a);
    const uint8_t * table = L::item_table(a, item);

    Vector<float> rounding[Chunks];
#pragma clang loop unroll(full)
    for (int chunk = 0; chunk < Chunks; chunk++) rounding[chunk] = L::constants(a)->rounding[chunk];

    for (int p = first; p < end; p++) {
        const uint8_t * row = table + static_cast<size_t>(p - first) * kPixelRowWords * 4;
        for (int line = 0; line < kPixelRowWords * 4; line += 32) {
            vector::prefetch_to_l1(row + kPixelRowWords * 4 + line);
        }
        sample_pixel<Chunks, ResidualChunks>(
            reinterpret_cast<const float *>(row), reinterpret_cast<const int32_t *>(row),
            vector::vectors(L::dequantized(a)), rounding,
            L::residual(a) + static_cast<size_t>(p) * (32 * ResidualChunks),
            vector::vectors(L::columns(a) + static_cast<size_t>(p) * L::column_stride(a)));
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
    uint64_t * band_microseconds;
};

struct ScoreLayout {
    static int height(const ScoreJob & a) { return a.height; }
    static int width(const ScoreJob & a) { return a.width; }
    static const float * const * parts(const ScoreJob & a) { return a.parts; }
    static const UpsampleTaps * column_taps(const ScoreJob & a) { return a.column_taps; }
    static const Vector<float> * const * weight_lanes(const ScoreJob & a) { return a.weight_lanes; }
    static const UpsampleTaps * row_taps(const ScoreJob & a) { return a.row_taps; }
    static const ScoreHeadTensor * layers(const ScoreJob & a) { return a.layers; }
    static const ScoreConstants * constants(const ScoreJob & a) { return a.constants; }
    static float * score_map(const ScoreJob & a) { return a.score_map; }
    static uint64_t * band_microseconds(const ScoreJob & a) { return a.band_microseconds; }
};

template <class L, class A>
concept ScoreMapLayout = requires(const A & a) {
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::parts(a) } -> std::convertible_to<const float * const *>;
    { L::column_taps(a) } -> std::convertible_to<const UpsampleTaps *>;
    { L::weight_lanes(a) } -> std::convertible_to<const Vector<float> * const *>;
    { L::row_taps(a) } -> std::convertible_to<const UpsampleTaps *>;
    { L::layers(a) } -> std::convertible_to<const ScoreHeadTensor *>;
    { L::constants(a) } -> std::convertible_to<const ScoreConstants *>;
    { L::score_map(a) } -> std::convertible_to<float *>;
    { L::band_microseconds(a) } -> std::convertible_to<uint64_t *>;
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
    uint64_t upsampling_microseconds;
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

template <class L, class A>
    requires ScoreMapLayout<L, A>
const Vector<float> * horizontal_row(const A & a, ThreadRows & thread, int k, int r) {
    float * row = thread.horizontal[k][r & 1];
    if (thread.horizontal_source[k][r & 1] == r) return vector::vectors(row);

    thread.horizontal_source[k][r & 1] = r;
    const uint64_t start = HAP_perf_get_time_us();
    const int source_width = L::width(a) / kFactors[k];
    const float * source = L::parts(a)[k] + static_cast<size_t>(r) * source_width * 8;
    auto * staging = vector::vectors(thread.staging);
    for (int v = 0; v < (source_width * 32 + 127) / 128; v++) staging[v] = vector::load_unaligned(source + 32 * v);

    const UpsampleTaps & taps = L::column_taps(a)[k];
    const Vector<float> * weights = L::weight_lanes(a)[k];
    const float * pixels = thread.staging;
    auto * out = vector::vectors(row);
    for (int x = 0; x < L::width(a); x += 4) {
        const Vector<float> first = gather_four_pixels(pixels + 8 * taps.first[x], pixels + 8 * taps.first[x + 1],
                                                       pixels + 8 * taps.first[x + 2], pixels + 8 * taps.first[x + 3]);
        const Vector<float> second =
            gather_four_pixels(pixels + 8 * taps.second[x], pixels + 8 * taps.second[x + 1],
                               pixels + 8 * taps.second[x + 2], pixels + 8 * taps.second[x + 3]);
        out[x / 4] = weights[x / 2] * first + weights[x / 2 + 1] * second;
    }
    thread.upsampling_microseconds += HAP_perf_get_time_us() - start;
    return out;
}

template <class L, class A>
    requires ScoreMapLayout<L, A>
void score1_row(const A & a, ThreadRows & thread, int y, uint8_t * plane0, uint8_t * plane1) {
    const int W = L::width(a);
    const auto * u1 = vector::vectors(L::parts(a)[0] + static_cast<size_t>(y) * W * 8);
    const Vector<float> * h[3][2];
    Vector<float> m[3][2];
    for (int k = 1; k <= 3; k++) {
        const UpsampleTaps & taps = L::row_taps(a)[k];
        h[k - 1][0] = horizontal_row<L>(a, thread, k, taps.first[y]);
        h[k - 1][1] = horizontal_row<L>(a, thread, k, taps.second[y]);
        m[k - 1][0] = Vector<float>::splat(taps.first_weight[y]);
        m[k - 1][1] = Vector<float>::splat(taps.second_weight[y]);
    }

    auto * out0 = vector::vectors(plane0 + kPadPixels * 4);
    auto * out1 = vector::vectors(plane1 + kPadPixels * 4);
    const SeluVectors constants = L::constants(a)->score1;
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

template <class L, int Planes, int Groups, class A>
    requires ScoreMapLayout<L, A>
inline void hidden_step(const A & a, int index, const uint8_t * const rows[3][2], int x, Vector<uint8_t> * out) {
    Vector<int32_t> sums[4][Groups];
    layer_sums<4, Planes, Groups>(L::layers(a)[index], rows, x, sums);
#pragma clang loop unroll(full)
    for (int g = 0; g < Groups; g++) {
        Vector<int32_t> codes[4];
#pragma clang loop unroll(full)
        for (int n = 0; n < 4; n++) codes[n] = selu_codes(sums[n][g], L::constants(a)->layers[index][n]);
        out[x / 32 + g] = pack_to_uint8_interleaved(codes[0], codes[1], codes[2], codes[3]);
    }
}

template <class L, int Planes, class A>
    requires ScoreMapLayout<L, A>
void hidden_row(const A & a, int index, const uint8_t * const rows[3][2], uint8_t * output) {
    auto * out = vector::vectors(output + kPadPixels * 4);
    const int width = L::width(a);
    int x = 0;
    for (; x + 32 * kLayerGroups <= width; x += 32 * kLayerGroups)
        hidden_step<L, Planes, kLayerGroups>(a, index, rows, x, out);
    for (; x < width; x += 32) hidden_step<L, Planes, 1>(a, index, rows, x, out);
}

template <class L, int Groups, class A>
    requires ScoreMapLayout<L, A>
inline void score_step(const A & a, const uint8_t * const rows[3][2], int x, float * output) {
    const ScoreHeadTensor & layer = L::layers(a)[2];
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

template <class L, class A>
    requires ScoreMapLayout<L, A>
void score_row(const A & a, const uint8_t * const rows[3][2], float * output) {
    const int width = L::width(a);
    int x = 0;
    for (; x + 32 * kLayerGroups <= width; x += 32 * kLayerGroups) score_step<L, kLayerGroups>(a, rows, x, output);
    for (; x < width; x += 32) score_step<L, 1>(a, rows, x, output);
}

template <class L, class A>
    requires ScoreMapLayout<L, A>
void score_band(const A & a, int band, uint8_t * area) {
    const int first = L::height(a) * band / kBands;
    const int end = L::height(a) * (band + 1) / kBands;
    const int row_bytes = (L::width(a) + 2 * kPadPixels) * 4;
    const Vector<uint8_t> * pads = L::constants(a)->pads;

    ThreadRows rows_of_thread;
    uint8_t * upsampling_rows = area + score_band_buffer_bytes(L::width(a));
    rows_of_thread.rings = area;
    for (int k = 1; k < 4; k++) {
        for (int slot = 0; slot < 2; slot++) {
            rows_of_thread.horizontal[k][slot] =
                reinterpret_cast<float *>(upsampling_rows + static_cast<size_t>(2 * (k - 1) + slot) * L::width(a) * 32);
            rows_of_thread.horizontal_source[k][slot] = -1;
        }
    }
    rows_of_thread.staging = reinterpret_cast<float *>(upsampling_rows + static_cast<size_t>(6) * L::width(a) * 32);
    rows_of_thread.upsampling_microseconds = 0;

    const PlaneRows level1{rows_of_thread.rings, row_bytes};
    uint8_t * level2_rows = rows_of_thread.rings + 6 * row_bytes;
    uint8_t * level3_rows = rows_of_thread.rings + 9 * row_bytes;
    const auto score2_row = [&](int y) { return level2_rows + static_cast<size_t>(ring(y)) * row_bytes; };
    const auto score3_row = [&](int y) { return level3_rows + static_cast<size_t>(ring(y)) * row_bytes; };

    for (int r = 0; r < 3; r++) {
        fill_pad_row(level1.row(r, 0), L::width(a), pads[0]);
        fill_pad_row(level1.row(r, 1), L::width(a), pads[1]);
        fill_pad_row(score2_row(r), L::width(a), pads[2]);
        fill_pad_row(score3_row(r), L::width(a), pads[3]);
    }

    for (int t = first - kHalo; t < end + kHalo; t++) {
        if (t >= 0 && t < L::height(a)) {
            score1_row<L>(a, rows_of_thread, t, level1.row(ring(t), 0), level1.row(ring(t), 1));
        } else {
            fill_pad_row(level1.row(ring(t), 0), L::width(a), pads[0]);
            fill_pad_row(level1.row(ring(t), 1), L::width(a), pads[1]);
        }

        const int y2 = t - 1;
        if (y2 >= first - 2 && y2 < end + 2) {
            if (y2 >= 0 && y2 < L::height(a)) {
                const uint8_t * rows[3][2];
                for (int dy = 0; dy < 3; dy++) {
                    rows[dy][0] = level1.row(ring(y2 - 1 + dy), 0);
                    rows[dy][1] = level1.row(ring(y2 - 1 + dy), 1);
                }
                hidden_row<L, 2>(a, 0, rows, score2_row(y2));
            } else {
                fill_pad_row(score2_row(y2), L::width(a), pads[2]);
            }
        }

        const int y3 = t - 2;
        if (y3 >= first - 1 && y3 < end + 1) {
            if (y3 >= 0 && y3 < L::height(a)) {
                const uint8_t * rows[3][2];
                for (int dy = 0; dy < 3; dy++) {
                    rows[dy][0] = score2_row(y3 - 1 + dy);
                    rows[dy][1] = nullptr;
                }
                hidden_row<L, 1>(a, 1, rows, score3_row(y3));
            } else {
                fill_pad_row(score3_row(y3), L::width(a), pads[3]);
            }
        }

        const int y4 = t - 3;
        if (y4 >= first && y4 < end) {
            const uint8_t * rows[3][2];
            for (int dy = 0; dy < 3; dy++) {
                rows[dy][0] = score3_row(y4 - 1 + dy);
                rows[dy][1] = nullptr;
            }
            score_row<L>(a, rows, L::score_map(a) + static_cast<size_t>(y4) * L::width(a));
        }
    }

    L::band_microseconds(a)[band] = rows_of_thread.upsampling_microseconds;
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
    const float scale = static_cast<float>(source - 1) / static_cast<float>(target - 1);
    for (int i = first; i < end; i++) {
        const float position = scale * static_cast<float>(i);
        const int index = static_cast<int>(position);
        const float second_weight = position - static_cast<float>(index);
        indices[i] = index;
        indices[target + i] = index < source - 1 ? index + 1 : index;
        weights[target + i] = second_weight;
        weights[i] = 1.0f - second_weight;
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

struct TapLayout {
    static int height(const TapJob & a) { return a.height; }
    static int width(const TapJob & a) { return a.width; }
    static int * indices(const TapJob & a) { return a.indices; }
    static float * weights(const TapJob & a) { return a.weights; }
    static Vector<float> * lanes(const TapJob & a) { return a.lanes; }
};

template <class L, class A>
concept UpsamplingTapsLayout = requires(const A & a) {
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::indices(a) } -> std::convertible_to<int *>;
    { L::weights(a) } -> std::convertible_to<float *>;
    { L::lanes(a) } -> std::convertible_to<Vector<float> *>;
};

template <class L, class A>
    requires UpsamplingTapsLayout<L, A>
void fill_band_taps(const A & a, int band) {
    const int first_column = L::width(a) * band / kBands;
    const int end_column = L::width(a) * (band + 1) / kBands;
    const int first_row = L::height(a) * band / kBands;
    const int end_row = L::height(a) * (band + 1) / kBands;
    for (int part = 1; part < 4; part++) {
        const size_t base = tap_base(part, L::height(a), L::width(a));
        const size_t rows = base + static_cast<size_t>(2) * L::width(a);
        fill_upsample_taps(L::width(a) / kFactors[part], L::width(a), L::indices(a) + base, L::weights(a) + base,
                           first_column, end_column);
        fill_upsample_taps(L::height(a) / kFactors[part], L::height(a), L::indices(a) + rows, L::weights(a) + rows,
                           first_row, end_row);
        fill_weight_lanes(column_taps(L::indices(a), L::weights(a), part, L::height(a), L::width(a)), first_column,
                          end_column, L::lanes(a) + static_cast<size_t>(part - 1) * L::width(a) / 2);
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

inline Vector<float> vertical_max(const float * map, int width, int height, int y, int v) {
    Vector<float> m = Vector<float>::zero();
    for (int dy = -kRadius; dy <= kRadius; dy++) {
        if (y + dy < 0 || y + dy >= height) continue;
        m = max(m, vector::vectors(map + static_cast<size_t>(y + dy) * width)[v]);
    }
    return m;
}

constexpr int kHorizontalMax = 0;
constexpr int kInitialMask = 1;
constexpr int kSuppression = 2;
constexpr int kMaskUpdate = 3;

struct RowPass {
    const float * scores;
    const float * horizontal_input;
    float * maps[4];
    int height;
    int width;
};

struct RowPassLayout {
    static const float * scores(const RowPass & a) { return a.scores; }
    static const float * horizontal_input(const RowPass & a) { return a.horizontal_input; }
    static float * const * maps(const RowPass & a) { return a.maps; }
    static int height(const RowPass & a) { return a.height; }
    static int width(const RowPass & a) { return a.width; }
};

template <class L, class A>
concept DetectionMapsLayout = requires(const A & a) {
    { L::scores(a) } -> std::convertible_to<const float *>;
    { L::horizontal_input(a) } -> std::convertible_to<const float *>;
    { L::maps(a) } -> std::convertible_to<float * const *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class L, int kKind, class A>
    requires DetectionMapsLayout<L, A>
void row_pass(const A & a, int y) {
    const int W = L::width(a);
    const size_t offset = static_cast<size_t>(y) * W;
    if constexpr (kKind == kHorizontalMax) {
        horizontal_max_row(L::horizontal_input(a) + offset, L::maps(a)[0] + offset, W);
    } else if constexpr (kKind == kInitialMask) {
        const auto * scores = vector::vectors(L::scores(a) + offset);
        auto * mask = vector::vectors(L::maps(a)[1] + offset);
        const Vector<float> one = Vector<float>::splat(1.0f);
        const Vector<float> zero = Vector<float>::zero();
        for (int v = 0; v < W / 32; v++) {
            const Vector<float> m = vertical_max(L::maps(a)[0], W, L::height(a), y, v);
            mask[v] = select(reinterpret<int32_t>(scores[v]) == reinterpret<int32_t>(m), one, zero);
        }
    } else if constexpr (kKind == kSuppression) {
        const auto * scores = vector::vectors(L::scores(a) + offset);
        auto * suppressed = vector::vectors(L::maps(a)[2] + offset);
        auto * supp = vector::vectors(L::maps(a)[3] + offset);
        const Vector<float> one = Vector<float>::splat(1.0f);
        const Vector<float> zero = Vector<float>::zero();
        for (int v = 0; v < W / 32; v++) {
            const Vector<float> m = vertical_max(L::maps(a)[0], W, L::height(a), y, v);
            const Mask s = m > zero;
            supp[v] = select(s, one, zero);
            suppressed[v] = select(s, zero, scores[v]);
        }
    } else {
        auto * mask = vector::vectors(L::maps(a)[1] + offset);
        const auto * suppressed = vector::vectors(L::maps(a)[2] + offset);
        const auto * supp = vector::vectors(L::maps(a)[3] + offset);
        const Vector<float> one = Vector<float>::splat(1.0f);
        const Vector<float> zero = Vector<float>::zero();
        for (int v = 0; v < W / 32; v++) {
            const Vector<float> m = vertical_max(L::maps(a)[0], W, L::height(a), y, v);
            const Mask is_new = reinterpret<int32_t>(suppressed[v]) == reinterpret<int32_t>(m);
            const Mask not_supp = reinterpret<int32_t>(supp[v]) == reinterpret<int32_t>(zero);
            mask[v] = select(is_new & not_supp, one, mask[v]);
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

struct CandidateLayout {
    static const float * scores(const CandidateJob & a) { return a.scores; }
    static const float * mask(const CandidateJob & a) { return a.mask; }
    static int height(const CandidateJob & a) { return a.height; }
    static int width(const CandidateJob & a) { return a.width; }
    static float threshold(const CandidateJob & a) { return a.threshold; }
    static float * candidate_scores(const CandidateJob & a) { return a.candidate_scores; }
    static int32_t * candidate_positions(const CandidateJob & a) { return a.candidate_positions; }
    static int * counts(const CandidateJob & a) { return a.counts; }
    static int capacity(const CandidateJob & a) { return a.capacity; }
};

template <class L, class A>
concept KeypointCandidatesLayout = requires(const A & a) {
    { L::scores(a) } -> std::convertible_to<const float *>;
    { L::mask(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::threshold(a) } -> std::convertible_to<float>;
    { L::candidate_scores(a) } -> std::convertible_to<float *>;
    { L::candidate_positions(a) } -> std::convertible_to<int32_t *>;
    { L::counts(a) } -> std::convertible_to<int *>;
    { L::capacity(a) } -> std::convertible_to<int>;
};

template <class L, class A>
    requires KeypointCandidatesLayout<L, A>
void collect_candidates(const A & a, int band) {
    const int H = L::height(a);
    const int W = L::width(a);
    const int first = H * band / 4;
    const int end = H * (band + 1) / 4;
    float * scores = L::candidate_scores(a) + static_cast<size_t>(band) * L::capacity(a);
    int32_t * positions = L::candidate_positions(a) + static_cast<size_t>(band) * L::capacity(a);
    const Vector<float> threshold = Vector<float>::splat(L::threshold(a));
    const Vector<uint32_t> lane_bits = vector::load(vector::kWordLaneBits.bits);
    const Vector<float> one = Vector<float>::splat(1.0f);
    int count = 0;
    alignas(128) uint32_t reduced[32];

    for (int y = first; y < end; y++) {
        if (y < kRadius || y >= H - kRadius) continue;

        const float * score_row = L::scores(a) + static_cast<size_t>(y) * W;
        const auto * scores_v = vector::vectors(score_row);
        const auto * mask = vector::vectors(L::mask(a) + static_cast<size_t>(y) * W);
        for (int v = 0; v < W / 32; v++) {
            const Mask candidate =
                (reinterpret<int32_t>(mask[v]) == reinterpret<int32_t>(one)) & (scores_v[v] > threshold);
            Vector<uint32_t> bits = select(candidate, lane_bits, Vector<uint32_t>::zero());
            bits = vector::or_to_all_lanes(bits);
            store(reduced, bits);
            for (uint32_t m = reduced[0]; m != 0; m &= m - 1) {
                const int x = 32 * v + static_cast<int>(Q6_R_ct0_R(m));
                if (x < kRadius || x >= W - kRadius || count >= L::capacity(a)) continue;
                scores[count] = score_row[x];
                positions[count++] = (y << 16) | x;
            }
        }
    }
    L::counts(a)[band] = count;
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

struct RefinementLayout {
    static const float * score_map(const RefinementJob & a) { return a.score_map; }
    static int height(const RefinementJob & a) { return a.height; }
    static int width(const RefinementJob & a) { return a.width; }
    static const int32_t * positions(const RefinementJob & a) { return a.positions; }
    static int count(const RefinementJob & a) { return a.count; }
    static float * keypoints(const RefinementJob & a) { return a.keypoints; }
    static float * normalized(const RefinementJob & a) { return a.normalized; }
    static float * scores(const RefinementJob & a) { return a.scores; }
};

template <class L, class A>
concept RefinedKeypointsLayout = requires(const A & a) {
    { L::score_map(a) } -> std::convertible_to<const float *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::positions(a) } -> std::convertible_to<const int32_t *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::keypoints(a) } -> std::convertible_to<float *>;
    { L::normalized(a) } -> std::convertible_to<float *>;
    { L::scores(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires RefinedKeypointsLayout<L, A>
float bilinear_score(const A & a, float nx, float ny) {
    const float width_scale = static_cast<float>(L::width(a) - 1);
    const float height_scale = static_cast<float>(L::height(a) - 1);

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
        if (xs[c] < 0 || xs[c] >= L::width(a) || ys[c] < 0 || ys[c] >= L::height(a)) continue;
        const float term = L::score_map(a)[static_cast<size_t>(ys[c]) * L::width(a) + xs[c]] * weights[c];
        value = value + term;
    }
    return value;
}

template <class L, class A>
    requires RefinedKeypointsLayout<L, A>
void refine_keypoints(const A & a, int item) {
    const float width_scale = static_cast<float>(L::width(a) - 1);
    const float height_scale = static_cast<float>(L::height(a) - 1);
    const int first = kItemKeypoints * item;
    alignas(128) float window[32];

    for (int k = first; k < first + kItemKeypoints && k < L::count(a); k++) {
        const int x = L::positions(a)[k] & 0xffff;
        const int y = L::positions(a)[k] >> 16;
        for (int dy = 0; dy < 5; dy++) {
            for (int dx = 0; dx < 5; dx++) {
                window[5 * dy + dx] =
                    L::score_map(a)[static_cast<size_t>(y - kRadius + dy) * L::width(a) + x - kRadius + dx];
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
        L::normalized(a)[2 * k] = nx;
        L::normalized(a)[2 * k + 1] = ny;
        L::scores(a)[k] = bilinear_score<L>(a, nx, ny);

        const float shifted_x = nx + 1.0f;
        const float scaled_x = width_scale * shifted_x;
        L::keypoints(a)[2 * k] = scaled_x / 2.0f;
        const float shifted_y = ny + 1.0f;
        const float scaled_y = height_scale * shifted_y;
        L::keypoints(a)[2 * k + 1] = scaled_y / 2.0f;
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

inline Vector<float> squares_tree(const Vector<float> v[4]) {
    Vector<float> lanes = v[0] * v[0] + v[1] * v[1];
    lanes = lanes + v[2] * v[2];
    lanes = lanes + v[3] * v[3];
    return vector::sum_to_all_lanes(lanes);
}

void normalize_batch(Vector<float> * vectors, int count) {
    Vector<float> sums = Vector<float>::zero();
    for (int i = 0; i < count; i++) {
        const Vector<float> lanes = squares_tree(vectors + 4 * i);
        sums = slide_down(lanes, sums, 4);
    }
    if (count < 32) sums = slide_down(Vector<float>::zero(), sums, 4 * (32 - count));

    const Vector<float> reciprocal = vector::l2_normalization_scale(sums);
    alignas(128) float scales[32];
    store(scales, reciprocal);

    for (int i = 0; i < count; i++) {
        const Vector<float> scale = Vector<float>::splat(scales[i]);
        for (int k = 0; k < 4; k++) vectors[4 * i + k] = vectors[4 * i + k] * scale;
    }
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

struct SmallMapLayout {
    static const CodeMap * codes(const SmallMapJob & a) { return a.codes; }
    static float * const * values(const SmallMapJob & a) { return a.values; }
    static const int * widths(const SmallMapJob & a) { return a.widths; }
    static int first_rows(const SmallMapJob & a) { return a.first_rows; }
};

template <class L, class A>
concept SmallMapValuesLayout = requires(const A & a) {
    { L::codes(a) } -> std::convertible_to<const CodeMap *>;
    { L::values(a) } -> std::convertible_to<float * const *>;
    { L::widths(a) } -> std::convertible_to<const int *>;
    { L::first_rows(a) } -> std::convertible_to<int>;
};

template <class L, class A>
    requires SmallMapValuesLayout<L, A>
void dequantize_small_maps(const A & a, int item) {
    const int map = item < L::first_rows(a) ? 0 : 1;
    const int row = map == 0 ? item : item - L::first_rows(a);
    const CodeMap & codes = L::codes(a)[map];
    auto * out = vector::vectors(L::values(a)[map] + static_cast<size_t>(row) * L::widths(a)[map] * 32);
    for (int x = 0; x < L::widths(a)[map]; x++) out[x] = codes.at(row, x);
}

struct PatchJob {
    FeatureMaps maps;
    const float * keypoints;
    int count;
    uint8_t * patches;
    const float * patch_r;
    const float * patch_z;
};

struct PatchLayout {
    static const FeatureMaps & maps(const PatchJob & a) { return a.maps; }
    static const float * keypoints(const PatchJob & a) { return a.keypoints; }
    static int count(const PatchJob & a) { return a.count; }
    static uint8_t * patches(const PatchJob & a) { return a.patches; }
    static const float * patch_r(const PatchJob & a) { return a.patch_r; }
    static const float * patch_z(const PatchJob & a) { return a.patch_z; }
};

template <class L, class A>
concept PatchCodesLayout = requires(const A & a) {
    { L::maps(a) } -> std::convertible_to<const FeatureMaps &>;
    { L::keypoints(a) } -> std::convertible_to<const float *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::patches(a) } -> std::convertible_to<uint8_t *>;
    { L::patch_r(a) } -> std::convertible_to<const float *>;
    { L::patch_z(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
    requires PatchCodesLayout<L, A>
void patch_codes(const A & a, int item, Vector<float> * window) {
    const FeatureMaps maps = L::maps(a);
    const int first = kItemPatches * item;

    for (int n = first; n < first + kItemPatches && n < L::count(a); n++) {
        const KeypointGeometry k = keypoint_pixels(L::keypoints(a), n, static_cast<float>(maps.width - 1),
                                                   static_cast<float>(maps.height - 1));
        int corner_x = static_cast<int>(static_cast<float>(static_cast<int>(k.x)) - 0.5f);
        int corner_y = static_cast<int>(static_cast<float>(static_cast<int>(k.y)) - 0.5f);
        corner_x = corner_x < 0 ? 0 : corner_x > maps.width - 4 ? maps.width - 4 : corner_x;
        corner_y = corner_y < 0 ? 0 : corner_y > maps.height - 4 ? maps.height - 4 : corner_y;

        for (int row = 0; row < 3; row++) feature_block<1, 3>(maps, corner_y + row, corner_x, window + 12 * row);
        normalize_batch(window, 9);

        auto * row = vector::vectors(L::patches(a) + static_cast<size_t>(n) * kPatchBytes);
        for (int tap = 0; tap < 9; tap++) row[tap] = quantize(window + 4 * tap, L::patch_r(a), L::patch_z(a));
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

struct PlanLayout {
    static const float * keypoints(const PlanJob & a) { return a.keypoints; }
    static int count(const PlanJob & a) { return a.count; }
    static int height(const PlanJob & a) { return a.height; }
    static int width(const PlanJob & a) { return a.width; }
    static const float * offsets(const PlanJob & a) { return a.offsets; }
    static SamplePosition * positions(const PlanJob & a) { return a.positions; }
    static int * row_counts(const PlanJob & a) { return a.row_counts; }
};

template <class L, class A>
concept SamplePositionsLayout = requires(const A & a) {
    { L::keypoints(a) } -> std::convertible_to<const float *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::offsets(a) } -> std::convertible_to<const float *>;
    { L::positions(a) } -> std::convertible_to<SamplePosition *>;
    { L::row_counts(a) } -> std::convertible_to<int *>;
};

template <class L, class A>
    requires SamplePositionsLayout<L, A>
void plan_positions(const A & a, int slice) {
    const int height = L::height(a);
    const float limit = static_cast<float>(height > L::width(a) ? height : L::width(a)) / 4.0f;
    const float width_scale = static_cast<float>(L::width(a) - 1);
    const float height_scale = static_cast<float>(height - 1);
    int * counts = L::row_counts(a) + static_cast<size_t>(slice) * kSortRowsStride;
    memset(counts, 0, static_cast<size_t>(height + 1) * 4);
    const int end = L::count(a) * (slice + 1) / kSortSlices;

    for (int n = L::count(a) * slice / kSortSlices; n < end; n++) {
        const KeypointGeometry k = keypoint_pixels(L::keypoints(a), n, width_scale, height_scale);
        const float * offsets = L::offsets(a) + static_cast<size_t>(n) * 32;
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

            SamplePosition & sample = L::positions(a)[kSamples * n + p];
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

struct ScatterLayout {
    static int count(const ScatterJob & a) { return a.count; }
    static int height(const ScatterJob & a) { return a.height; }
    static const SamplePosition * positions(const ScatterJob & a) { return a.positions; }
    static int * row_counts(const ScatterJob & a) { return a.row_counts; }
    static int * sample_order(const ScatterJob & a) { return a.sample_order; }
};

template <class L, class A>
concept SampleOrderLayout = requires(const A & a) {
    { L::count(a) } -> std::convertible_to<int>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::positions(a) } -> std::convertible_to<const SamplePosition *>;
    { L::row_counts(a) } -> std::convertible_to<int *>;
    { L::sample_order(a) } -> std::convertible_to<int *>;
};

template <class L, class A>
    requires SampleOrderLayout<L, A>
void scatter_order(const A & a, int slice) {
    int * next = L::row_counts(a) + static_cast<size_t>(slice) * kSortRowsStride;
    const int end = kSamples * (L::count(a) * (slice + 1) / kSortSlices);
    for (int i = kSamples * (L::count(a) * slice / kSortSlices); i < end; i++) {
        L::sample_order(a)[next[sort_row(L::positions(a)[i].y, L::height(a))]++] = i;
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

struct SampleLayout {
    static const FeatureMaps & maps(const SampleJob & a) { return a.maps; }
    static const SamplePosition * positions(const SampleJob & a) { return a.positions; }
    static const int * sample_order(const SampleJob & a) { return a.sample_order; }
    static int count(const SampleJob & a) { return a.count; }
    static uint8_t * samples(const SampleJob & a) { return a.samples; }
    static const float * samples_r(const SampleJob & a) { return a.samples_r; }
    static const float * samples_z(const SampleJob & a) { return a.samples_z; }
};

template <class L, class A>
concept SampleCodesLayout = requires(const A & a) {
    { L::maps(a) } -> std::convertible_to<const FeatureMaps &>;
    { L::positions(a) } -> std::convertible_to<const SamplePosition *>;
    { L::sample_order(a) } -> std::convertible_to<const int *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::samples(a) } -> std::convertible_to<uint8_t *>;
    { L::samples_r(a) } -> std::convertible_to<const float *>;
    { L::samples_z(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
    requires SampleCodesLayout<L, A>
inline int item_bottom_row(const A & a, int item) {
    const int total = kSamples * L::count(a);
    const int last = (kItemSamples * (item + 1) < total ? kItemSamples * (item + 1) : total) - 1;
    return clamp_index(L::positions(a)[L::sample_order(a)[last]].y + 1, L::maps(a).height);
}

inline void prefetch_rows_after(const uint8_t * codes, int width, int previous, int bottom) {
    const int first = previous + 1 > bottom - 3 ? previous + 1 : bottom - 3;
    if (first > bottom) return;
    const uint32_t row_bytes = static_cast<uint32_t>(width) * 32;
    vector::prefetch_to_l2(codes + first * row_bytes, row_bytes / 4, row_bytes / 4, 4 * (bottom - first + 1));
}

template <class L, class A>
    requires SampleCodesLayout<L, A>
void prefetch_new_rows(const A & a, const FeatureMaps & maps, int item) {
    const int ahead = item + kPrefetchItems;
    if (kItemSamples * ahead >= kSamples * L::count(a)) return;

    const int step = maps.agg2_in_vtcm ? 1 : 2;
    const int bottom = item_bottom_row<L>(a, ahead);
    const int previous_bottom = ahead >= step ? item_bottom_row<L>(a, ahead - step) : -1;
    if (maps.agg2_in_vtcm || item % 2 == 0) {
        prefetch_rows_after(maps.agg1.codes, maps.width, previous_bottom, bottom);
    } else {
        const UpsampleTaps & row_taps = maps.row_taps[1];
        const int source_bottom = row_taps.second[bottom];
        const int previous_source_bottom = previous_bottom >= 0 ? row_taps.second[previous_bottom] : -1;
        prefetch_rows_after(maps.agg2.codes, maps.agg2.width, previous_source_bottom, source_bottom);
    }
}

template <class L, class A>
    requires SampleCodesLayout<L, A>
void sample_codes(const A & a, int item, Vector<float> * corners) {
    const FeatureMaps maps = L::maps(a);
    const int total = kSamples * L::count(a);
    const int first = kItemSamples * item;
    const int count = total - first < kItemSamples ? total - first : kItemSamples;

    prefetch_new_rows<L>(a, maps, item);
    for (int i = 0; i < count; i++) {
        const SamplePosition & sample = L::positions(a)[L::sample_order(a)[first + i]];
        corner_feature_vectors(maps, sample.y, sample.x, corners + 16 * i);
    }
    normalize_batch(corners, 4 * count);

    for (int i = 0; i < count; i++) {
        const int index = L::sample_order(a)[first + i];
        const SamplePosition & sample = L::positions(a)[index];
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

        vector::vector_at<uint8_t>(L::samples(a) + static_cast<size_t>(index) * 128) =
            quantize(value, L::samples_r(a), L::samples_z(a));
    }
}

struct NormalizeJob {
    const float * rows;
    int count;
    _Float16 * descriptors;
};

struct NormalizeLayout {
    static const float * rows(const NormalizeJob & a) { return a.rows; }
    static int count(const NormalizeJob & a) { return a.count; }
    static _Float16 * descriptors(const NormalizeJob & a) { return a.descriptors; }
};

template <class L, class A>
concept NormalizedDescriptorsLayout = requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const float *>;
    { L::count(a) } -> std::convertible_to<int>;
    { L::descriptors(a) } -> std::convertible_to<_Float16 *>;
};

template <class L, class A>
    requires NormalizedDescriptorsLayout<L, A>
void normalize_descriptors(const A & a, int item, Vector<float> * v) {
    const int first = kItemDescriptors * item;
    const int count = L::count(a) - first < kItemDescriptors ? L::count(a) - first : kItemDescriptors;

    for (int i = 0; i < count; i++) {
        const auto * row = vector::vectors(L::rows(a) + static_cast<size_t>(first + i) * 128);
        for (int k = 0; k < 4; k++) v[4 * i + k] = row[k];
    }
    normalize_batch(v, count);

    for (int i = 0; i < count; i++) {
        _Float16 * out = L::descriptors(a) + static_cast<size_t>(first + i) * 128;
        for (int half = 0; half < 2; half++) {
            const VectorPair<float> dealt = deinterleave(v[4 * i + 2 * half + 1], v[4 * i + 2 * half]);
            store_unaligned(out + 64 * half, to_float16_interleaved(dealt.low(), dealt.high()));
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
    int32_t * statistics;
    const uint8_t * vtcm;
    size_t vtcm_bytes;
    runtime::StageTimer * timer;
    runtime::StageTimer * part_timer;
    runtime::StageTimer * sampling_timer;
};

struct GraphLayout {
    static constexpr GraphArguments planned() {
        return GraphArguments{{},      480,     640,     1024,    0.0f, nullptr, nullptr, nullptr,
                              nullptr, nullptr, nullptr, nullptr, 0,    nullptr, nullptr, nullptr};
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

struct BandTimes : schedule::Tensor<uint64_t, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kBands;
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

struct Selection {
    int count;
    const int32_t * positions;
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
    static Vector<uint8_t> padding(const ConvolutionValues & a, int g) {
        alignas(128) uint8_t bytes[128] = {};
        if (a.padding != nullptr) {
            memcpy(bytes, a.padding + 128 * g, S::kChannels - 128 * g < 128 ? S::kChannels - 128 * g : 128);
        }
        return vector::load<uint8_t>(bytes);
    }
    static const uint8_t * stream(const ConvolutionValues & a) { return a.weights; }
    static const float * selu(const ConvolutionValues & a) { return a.selu; }
    template <class N>
    static const uint8_t * input(const N & a) {
        return a.template read<Input>();
    }
};

template <class S, int kStride>
struct SeluMaps : Weighted<S> {
    template <class N>
    static uint8_t * maps(const N & a, int cb) {
        return a.template write<Output>() + 32 * cb;
    }
    static int map_stride(const ConvolutionValues &) { return kStride; }
};

template <class S, int kStride, int kColumns>
struct FloatRows : Weighted<S> {
    template <class N>
    static float * out(const N & a) {
        return a.template write<RowsOutput>();
    }
    static int out_stride(const ConvolutionValues &) { return kStride; }
    static int out_columns(const ConvolutionValues &) { return kColumns; }
};

using CodesUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<Output>>;
using CodesIntoUses = schedule::Placed<ConvolutionValues, Reads<Input>, Updates<Output>>;
using RowsUses = schedule::Placed<ConvolutionValues, Reads<Input>, Writes<RowsOutput>>;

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

struct SamplingStart {
    static runtime::Status run(const GraphArguments & a) {
        *a.sampling_timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

struct SamplingLap {
    static runtime::Status run(const GraphArguments & a) {
        a.sampling_timer->lap(stat::kDeformableSamplingMicroseconds);
        return {};
    }
};

template <class A>
struct BandUnits {
    static int units(const A &) { return kBands; }
};

template <class A>
struct SliceUnits {
    static int units(const A &) { return kSortSlices; }
};

template <class P, class A, class U>
using Rowwise = schedule::Pipeline<A, schedule::Chain<schedule::Stage<P, schedule::OnWorkers<0>>>, U>;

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

struct ImageLayout {
    static const uint8_t * source(const ImageJob & a) { return a.source; }
    static uint8_t * rows(const ImageJob & a) { return a.rows; }
    static size_t row_bytes(const ImageJob & a) { return a.row_bytes; }
    static int height(const ImageJob & a) { return a.height; }
    static int width(const ImageJob & a) { return a.width; }
};

template <class L, class A>
concept PaddedImageLayout = requires(const A & a) {
    { L::source(a) } -> std::convertible_to<const uint8_t *>;
    { L::rows(a) } -> std::convertible_to<uint8_t *>;
    { L::row_bytes(a) } -> std::convertible_to<size_t>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
};

template <class L, class A>
    requires PaddedImageLayout<L, A>
void copy_image_band(const A & a, int band) {
    const Vector<uint8_t> zero = Vector<uint8_t>::splat(0);
    const size_t row_bytes = L::row_bytes(a);
    const size_t width = static_cast<size_t>(L::width(a));
    const size_t whole = width / vector::kVectorBytes * vector::kVectorBytes;
    const int first = L::height(a) * band / kBands;
    const int end = L::height(a) * (band + 1) / kBands;
    const auto clear = [&](uint8_t * row, size_t from) {
        for (size_t x = from; x < row_bytes; x += vector::kVectorBytes) vector::store(row + x, zero);
    };
    vector::prefetch_bytes(L::source(a) + first * width, (end - first) * width);
    if (band == 0) clear(L::rows(a), 0);
    if (band == kBands - 1) clear(L::rows(a) + (static_cast<size_t>(L::height(a)) + 1) * row_bytes, 0);
    for (int y = first; y < end; y++) {
        uint8_t * row = L::rows(a) + (static_cast<size_t>(y) + 1) * row_bytes;
        const uint8_t * source = L::source(a) + y * width;
        vector::store(row, zero);
        for (size_t x = 0; x < whole; x += vector::kVectorBytes) {
            vector::store(row + vector::kVectorBytes + x, vector::load_unaligned<uint8_t>(source + x));
        }
        clear(row, vector::kVectorBytes + whole);
        if (whole < width) memcpy(row + vector::kVectorBytes + whole, source + whole, width - whole);
    }
}

template <class A, PaddedImageLayout<A> L>
struct ImageBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { copy_image_band<L>(a, unit.index); }
};

struct ImageOf {
    static ImageJob of(const With<Writes<Image>> & g) {
        return {g.image, g.write<Image>(), image_row_bytes(g.width), g.height, g.width};
    }
};

using ImageSchedule = Rowwise<ImageBands<ImageJob, ImageLayout>, ImageJob, BandUnits<ImageJob>>;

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

template <class A, Block1CodesLayout<A> L>
struct Block1Rows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { block1_conv1_row<L>(a, unit.index); }
};

struct Block1RowUnits {
    static int units(const Block1Job & a) { return a.height; }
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

using Block1Schedule = Rowwise<Block1Rows<Block1Job, Block1Layout>, Block1Job, Block1RowUnits>;

template <class A, PooledCodesLayout<A> L>
struct PooledRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { pool_row<L>(a, unit.index); }
};

struct PooledRowUnits {
    static int units(const PoolingArguments & a) { return a.height / a.window; }
};

using PoolSchedule = Rowwise<PooledRows<PoolingArguments, PoolingLayout>, PoolingArguments, PooledRowUnits>;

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

template <class A, DequantizedPixelsLayout<A> L>
struct DequantizedPixels {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { dequantize_pixels<L>(a, unit.index); }
};

struct LaneTable : schedule::Staging<uint8_t, kDeformableLaneTableBytes> {};

template <class A, SampleTablesLayout<A> L>
struct PixelPositions {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<LaneTable> lanes) {
        item_positions<L>(a, unit.index, lanes.data);
    }
};

template <class A, SampledColumnsLayout<A> L, int kChunks, int kResidualChunks>
struct SampledColumns {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) {
        sample_pixel_columns<L, kChunks, kResidualChunks>(a, unit.index);
    }
};

struct DequantizeUnits {
    static int units(const DeformableArguments & a) { return a.height * a.width / kDequantizeItemPixels + 1; }
};

struct PixelItemUnits {
    static int units(const DeformableArguments & a) { return (a.height * a.width + kItemPixels - 1) / kItemPixels; }
};

using DequantizeSchedule =
    Rowwise<DequantizedPixels<DeformableArguments, DeformableLayout>, DeformableArguments, DequantizeUnits>;
using PositionSchedule =
    Rowwise<PixelPositions<DeformableArguments, DeformableLayout>, DeformableArguments, PixelItemUnits>;
template <int kChunks, int kResidualChunks>
using SamplingSchedule = Rowwise<SampledColumns<DeformableArguments, DeformableLayout, kChunks, kResidualChunks>,
                                 DeformableArguments, PixelItemUnits>;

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
    schedule::Serial<SamplingStart>,
    schedule::Bound<DequantizeSchedule, DequantizeOf<Source, kDivisor, kChannels, kLayer>>,
    schedule::Bound<PositionSchedule, PositionOf<kDivisor>>, Sampling, schedule::Serial<SamplingLap>,
    Codes<Shape<kColumnStride, 1, kN, 1>, SeluOf<Shape<kColumnStride, 1, kN, 1>, kWeights, kDivisor>, Columns, Target>>;

template <class A, UpsamplingTapsLayout<A> L>
struct TapBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { fill_band_taps<L>(a, unit.index); }
};

struct TapOf {
    static TapJob of(const With<Writes<TapIndices>, Writes<TapWeights>, Writes<WeightLanes>> & g) {
        return {g.height, g.width, g.write<TapIndices>(), g.write<TapWeights>(), g.write<WeightLanes>()};
    }
};

using TapSchedule = Rowwise<TapBands<TapJob, TapLayout>, TapJob, BandUnits<TapJob>>;

struct BandArea : schedule::Staging<uint8_t> {
    static size_t count(const ScoreJob & a) { return thread_vtcm_bytes(a.width); }
};

template <class A, ScoreMapLayout<A> L>
struct ScoreBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<BandArea> area) {
        score_band<L>(a, unit.index, area.data);
    }
};

struct ScoreOf {
    static ScoreJob of(
        const With<Reads<Part<0>>, Reads<Part<1>>, Reads<Part<2>>, Reads<Part<3>>, Reads<TapIndices>, Reads<TapWeights>,
                   Reads<WeightLanes>, Reads<Constants>, Writes<ScoreMap>, Writes<BandTimes>> & g) {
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
        job.band_microseconds = g.write<BandTimes>();
        return job;
    }
};

using ScoreSchedule = Rowwise<ScoreBands<ScoreJob, ScoreLayout>, ScoreJob, BandUnits<ScoreJob>>;

struct UpsamplingStatistic {
    static runtime::Status run(const With<Reads<BandTimes>> & a) {
        uint64_t upsampling = 0;
        for (int band = 0; band < kBands; band++) upsampling += a.read<BandTimes>()[band];
        a.statistics[stat::kScoreUpsamplingMicroseconds] = static_cast<int32_t>(upsampling / kBands);
        return {};
    }
};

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

template <class A, DetectionMapsLayout<A> L, int kKind>
struct PassRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { row_pass<L, kKind>(a, unit.index); }
};

struct PassRowUnits {
    static int units(const RowPass & a) { return a.height; }
};

template <int kKind>
using PassSchedule = Rowwise<PassRows<RowPass, RowPassLayout, kKind>, RowPass, PassRowUnits>;

RowPass row_pass_of(const GraphArguments & g) {
    RowPass pass{};
    pass.height = g.height;
    pass.width = g.width;
    return pass;
}

struct ScoreMaxOf {
    static RowPass of(const With<Reads<NmsScores>, Reads<ScoreMap>, Writes<DetectionMap<0>>> & g) {
        RowPass pass = row_pass_of(g);
        pass.horizontal_input = nms_scores(g, g.read<NmsScores>(), g.read<ScoreMap>());
        pass.maps[0] = g.write<DetectionMap<0>>();
        return pass;
    }
};

template <int kMap>
struct MapMaxOf {
    static RowPass of(const With<Reads<DetectionMap<kMap>>, Writes<DetectionMap<0>>> & g) {
        RowPass pass = row_pass_of(g);
        pass.horizontal_input = g.template read<DetectionMap<kMap>>();
        pass.maps[0] = g.template write<DetectionMap<0>>();
        return pass;
    }
};

struct InitialMaskOf {
    static RowPass of(
        const With<Reads<NmsScores>, Reads<ScoreMap>, Reads<DetectionMap<0>>, Writes<DetectionMap<1>>> & g) {
        RowPass pass = row_pass_of(g);
        pass.scores = nms_scores(g, g.read<NmsScores>(), g.read<ScoreMap>());
        pass.maps[0] = const_cast<float *>(g.read<DetectionMap<0>>());
        pass.maps[1] = g.write<DetectionMap<1>>();
        return pass;
    }
};

struct SuppressionOf {
    static RowPass of(const With<Reads<NmsScores>, Reads<ScoreMap>, Reads<DetectionMap<0>>, Writes<DetectionMap<2>>,
                                 Writes<DetectionMap<3>>> & g) {
        RowPass pass = row_pass_of(g);
        pass.scores = nms_scores(g, g.read<NmsScores>(), g.read<ScoreMap>());
        pass.maps[0] = const_cast<float *>(g.read<DetectionMap<0>>());
        pass.maps[2] = g.write<DetectionMap<2>>();
        pass.maps[3] = g.write<DetectionMap<3>>();
        return pass;
    }
};

struct MaskUpdateOf {
    static RowPass of(const With<Reads<DetectionMap<0>>, Updates<DetectionMap<1>>, Reads<DetectionMap<2>>,
                                 Reads<DetectionMap<3>>> & g) {
        RowPass pass = row_pass_of(g);
        pass.maps[0] = const_cast<float *>(g.read<DetectionMap<0>>());
        pass.maps[1] = g.write<DetectionMap<1>>();
        pass.maps[2] = const_cast<float *>(g.read<DetectionMap<2>>());
        pass.maps[3] = const_cast<float *>(g.read<DetectionMap<3>>());
        return pass;
    }
};

using SuppressionRound = schedule::Sequence<schedule::Bound<PassSchedule<kHorizontalMax>, MapMaxOf<1>>,
                                            schedule::Bound<PassSchedule<kSuppression>, SuppressionOf>,
                                            schedule::Bound<PassSchedule<kHorizontalMax>, MapMaxOf<2>>,
                                            schedule::Bound<PassSchedule<kMaskUpdate>, MaskUpdateOf>>;

template <class A, KeypointCandidatesLayout<A> L>
struct CandidateBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { collect_candidates<L>(a, unit.index); }
};

using CandidateSchedule = Rowwise<CandidateBands<CandidateJob, CandidateLayout>, CandidateJob, BandUnits<CandidateJob>>;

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

struct KeypointSort {
    static runtime::Status run(const With<Reads<CandidateCounts>, Updates<CandidateScores>, Updates<CandidatePositions>,
                                          Writes<SortScores>, Writes<SortPositions>, Writes<SelectedKeypoints>> & a) {
        const int * counts = a.read<CandidateCounts>();
        const size_t capacity = candidate_capacity(a);
        a.statistics[stat::kCandidates] = candidate_total(counts);

        float * candidate_scores = a.write<CandidateScores>();
        int32_t * candidate_positions = a.write<CandidatePositions>();
        float * scores = a.write<SortScores>();
        int32_t * positions = a.write<SortPositions>();
        int count = 0;
        for (int band = 0; band < kBands; band++) {
            memmove(scores + count, candidate_scores + static_cast<size_t>(band) * capacity,
                    static_cast<size_t>(counts[band]) * 4);
            memmove(positions + count, candidate_positions + static_cast<size_t>(band) * capacity,
                    static_cast<size_t>(counts[band]) * 4);
            count += counts[band];
        }
        float * sorted_scores;
        int32_t * sorted_positions;
        sort_descending(scores, positions, candidate_scores, candidate_positions, count, &sorted_scores,
                        &sorted_positions);

        Selection & selection = *a.write<SelectedKeypoints>();
        selection.count = count < a.max_keypoints ? count : a.max_keypoints;
        selection.positions = sorted_positions;
        return {};
    }
};

template <class A, RefinedKeypointsLayout<A> L>
struct RefinedKeypoints {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { refine_keypoints<L>(a, unit.index); }
};

struct RefinementUnits {
    static int units(const RefinementJob & a) { return (a.count + kItemKeypoints - 1) / kItemKeypoints; }
};

struct RefinementOf {
    static RefinementJob of(
        const With<Reads<ScoreMap>, Reads<SelectedKeypoints>, Reads<SortPositions>, Reads<CandidatePositions>,
                   Writes<Keypoints>, Writes<Normalized>, Writes<KeypointScores>> & g) {
        const Selection & selection = *g.read<SelectedKeypoints>();
        return {g.read<ScoreMap>(),
                g.height,
                g.width,
                selection.positions,
                selection.count,
                g.write<Keypoints>(),
                g.write<Normalized>(),
                g.write<KeypointScores>()};
    }
};

using RefinementSchedule = Rowwise<RefinedKeypoints<RefinementJob, RefinementLayout>, RefinementJob, RefinementUnits>;

struct KeypointOutputs {
    static runtime::Status run(const With<Reads<SelectedKeypoints>, Reads<Keypoints>, Reads<KeypointScores>> & a) {
        const int count = a.read<SelectedKeypoints>()->count;
        a.statistics[stat::kKeypoints] = count;
        memcpy(a.keypoints, a.read<Keypoints>(), static_cast<size_t>(count) * 8);
        memcpy(a.scores, a.read<KeypointScores>(), static_cast<size_t>(count) * 4);
        a.timer->lap(stat::kKeypointSelectionMicroseconds);
        a.statistics[stat::kKeypointSelectionMicroseconds] -= a.statistics[stat::kNmsMicroseconds];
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

template <class A, SmallMapValuesLayout<A> L>
struct SmallMapRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { dequantize_small_maps<L>(a, unit.index); }
};

struct SmallMapUnits {
    static int units(const SmallMapJob & a) { return a.first_rows + a.first_rows / 4; }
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

using SmallMapSchedule = Rowwise<SmallMapRows<SmallMapJob, SmallMapLayout>, SmallMapJob, SmallMapUnits>;

struct PatchTail {
    static runtime::Status run(const With<Reads<SelectedKeypoints>, Writes<Patches>> & a) {
        const int count = a.read<SelectedKeypoints>()->count;
        memset(a.write<Patches>() + static_cast<size_t>(count) * kPatchBytes, 0,
               static_cast<size_t>(keypoint_rows(*a.read<SelectedKeypoints>()) - count) * kPatchBytes);
        return {};
    }
};

struct DescriptorScratch : schedule::Staging<Vector<float>, kDescriptorScratchVectors> {};

template <class A, PatchCodesLayout<A> L>
struct PatchItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<DescriptorScratch> scratch) {
        patch_codes<L>(a, unit.index, scratch.data);
    }
};

struct PatchUnits {
    static int units(const PatchJob & a) { return (a.count + kItemPatches - 1) / kItemPatches; }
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

using PatchSchedule = Rowwise<PatchItems<PatchJob, PatchLayout>, PatchJob, PatchUnits>;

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

template <class A, SamplePositionsLayout<A> L>
struct PlannedSlices {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { plan_positions<L>(a, unit.index); }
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

using PlanSchedule = Rowwise<PlannedSlices<PlanJob, PlanLayout>, PlanJob, SliceUnits<PlanJob>>;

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

template <class A, SampleOrderLayout<A> L>
struct ScatteredSlices {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit) { scatter_order<L>(a, unit.index); }
};

struct ScatterOf {
    static ScatterJob of(
        const With<Reads<SelectedKeypoints>, Reads<SamplePositions>, Updates<RowCounts>, Writes<SampleOrder>> & g) {
        return {g.read<SelectedKeypoints>()->count, g.height, g.read<SamplePositions>(), g.write<RowCounts>(),
                g.write<SampleOrder>()};
    }
};

using ScatterSchedule = Rowwise<ScatteredSlices<ScatterJob, ScatterLayout>, ScatterJob, SliceUnits<ScatterJob>>;

template <class A, SampleCodesLayout<A> L>
struct SampledItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<DescriptorScratch> scratch) {
        sample_codes<L>(a, unit.index, scratch.data);
    }
};

struct SampleUnits {
    static int units(const SampleJob & a) { return (kSamples * a.count + kItemSamples - 1) / kItemSamples; }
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

using SampleSchedule = Rowwise<SampledItems<SampleJob, SampleLayout>, SampleJob, SampleUnits>;

template <class A, NormalizedDescriptorsLayout<A> L>
struct NormalizedItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const A & a, schedule::Unit unit, schedule::Local<DescriptorScratch> scratch) {
        normalize_descriptors<L>(a, unit.index, scratch.data);
    }
};

struct NormalizeUnits {
    static int units(const NormalizeJob & a) { return (a.count + kItemDescriptors - 1) / kItemDescriptors; }
};

struct NormalizeOf {
    static NormalizeJob of(const With<Reads<DescriptorRows>, Reads<SelectedKeypoints>, Writes<Descriptors>> & g) {
        return {g.read<DescriptorRows>(), g.read<SelectedKeypoints>()->count, g.write<Descriptors>()};
    }
};

using NormalizeSchedule = Rowwise<NormalizedItems<NormalizeJob, NormalizeLayout>, NormalizeJob, NormalizeUnits>;

struct DescriptorCopy {
    static runtime::Status run(runtime::Session & session,
                               const With<Reads<SelectedKeypoints>, Reads<Descriptors>> & a) {
        return runtime::copy_memory_parallel(
            session, a.descriptors, a.read<Descriptors>(),
            static_cast<size_t>(a.read<SelectedKeypoints>()->count) * protocol::aliked::kDescriptorDimensions * 2);
    }
};

struct FeatureCount {
    static runtime::Status run(const With<Reads<SelectedKeypoints>> & a) {
        a.features->count = a.read<SelectedKeypoints>()->count;
        return {};
    }
};

using DescriptorEntries = schedule::Sequence<
    schedule::Serial<PartStart>, schedule::Bound<SmallMapSchedule, SmallMapOf>, schedule::Serial<PatchTail>,
    schedule::Bound<PatchSchedule, PatchOf>, schedule::Serial<PartLap<stat::kDescriptorPatchesMicroseconds>>,
    Codes<Offset0Shape, Offset0Of, Patches, Hidden>, Rows<Offset2Shape, Offset2Of, Hidden, SampleOffsets, 32, 32>,
    schedule::Serial<PartLap<stat::kDescriptorConvolutionsMicroseconds>>, schedule::Serial<SampleTail>,
    schedule::Serial<Aggregation1Copy>, schedule::Bound<PlanSchedule, PlanOf>, schedule::Serial<RowPrefix>,
    schedule::Bound<ScatterSchedule, ScatterOf>, schedule::Bound<SampleSchedule, SampleOf>,
    schedule::Serial<PartLap<stat::kDescriptorSamplesMicroseconds>>,
    Codes<FeaturesShape, FeaturesOf, Samples, FeatureCodes>,
    Rows<AggregationShape, AggregationOf, FeatureCodes, DescriptorRows, 128, 128>,
    schedule::Serial<PartLap<stat::kDescriptorConvolutionsMicroseconds>>,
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
        schedule::Bound<Block1Schedule, Block1Of>, schedule::Serial<PartLap<stat::kBlock1Conv1Microseconds>>,
        SeluLayer<Shape<32, 9, 32, 8>, tensor::kBlock1Conv2, 1, Block1Mid, X1>,
        schedule::Serial<PartLap<stat::kBlock1Conv2Microseconds>>,
        SeluLayer<Shape<32, 1, 32, 8>, tensor::kConv1, 1, X1, Aggregation<0>>,
        schedule::Serial<PartLap<stat::kConv1Microseconds>>, PartRows<0, 8>,
        schedule::Serial<PartLap<stat::kPart1Microseconds>>, schedule::Serial<Lap<stat::kBlock1Microseconds>>,
        schedule::Bound<PoolSchedule, Pool1Of>, schedule::Serial<PartStart>,
        Codes<Shape<32, 9, 32, 8>, SeluOf<Shape<32, 9, 32, 8>, tensor::kBlock2Conv1, 2>, X1Pool, Block2Concatenated,
              CodesIntoUses, 64>,
        schedule::Serial<PartLap<stat::kBlock2Conv1Microseconds>>,
        SeluLayer<Shape<64, 9, 32, 8, 16>, tensor::kBlock2Conv2, 2, Block2Concatenated, X2>,
        schedule::Serial<PartLap<stat::kBlock2Conv2Microseconds>>,
        SeluLayer<Shape<32, 1, 32, 8>, tensor::kConv2, 2, X2, Aggregation<1>>, PartRows<1, 8>,
        schedule::Serial<Lap<stat::kBlock2Microseconds>>, schedule::Bound<PoolSchedule, Pool2Of>,
        schedule::Serial<PartStart>, schedule::Serial<SamplingConstantsSetup>,
        Deformable<X2Pool, Block3Mid, 8, 32, 384, 64, tensor::kBlock3Conv1Offset, tensor::kBlock3Conv1, 0,
                   schedule::Bound<SamplingSchedule<1, 0>, SamplingOf<8, 32, 0, 384>>>,
        Deformable<Block3Mid, X3, 8, 64, 640, 64, tensor::kBlock3Conv2Offset, tensor::kBlock3Conv2, 1,
                   schedule::Bound<SamplingSchedule<2, 1>, ResidualSamplingOf<X2Pool, 8, 64, 32, 1, 640>>>,
        schedule::Serial<PartLap<stat::kBlock3Microseconds>>,
        SeluLayer<Shape<64, 1, 32, 1>, tensor::kConv3, 8, X3, Aggregation<2>>, PartRows<2, 1>,
        schedule::Bound<PoolSchedule, Pool3Of>,
        Deformable<X3Pool, Block4Mid, 32, 64, 640, 128, tensor::kBlock4Conv1Offset, tensor::kBlock4Conv1, 2,
                   schedule::Bound<SamplingSchedule<2, 0>, SamplingOf<32, 64, 2, 640>>>,
        Deformable<Block4Mid, X4, 32, 128, 1280, 128, tensor::kBlock4Conv2Offset, tensor::kBlock4Conv2, 3,
                   schedule::Bound<SamplingSchedule<4, 2>, ResidualSamplingOf<X3Pool, 32, 128, 64, 3, 1280>>>,
        SeluLayer<Shape<128, 1, 32, 1>, tensor::kConv4, 32, X4, Aggregation<3>>, PartRows<3, 1>,
        schedule::Serial<Lap<stat::kDeformableMicroseconds>>, schedule::Bound<TapSchedule, TapOf>,
        schedule::Serial<ScoreConstantsSetup>, schedule::Bound<ScoreSchedule, ScoreOf>,
        schedule::Serial<UpsamplingStatistic>, schedule::Serial<Lap<stat::kScoreHeadMicroseconds>>,
        schedule::Serial<NmsCopy>, schedule::Serial<PartStart>,
        schedule::Bound<PassSchedule<kHorizontalMax>, ScoreMaxOf>,
        schedule::Bound<PassSchedule<kInitialMask>, InitialMaskOf>, SuppressionRound, SuppressionRound,
        schedule::Serial<PartLap<stat::kNmsMicroseconds>>, schedule::Bound<CandidateSchedule, FirstCandidatesOf>,
        schedule::Either<
            NoCandidates,
            schedule::Sequence<schedule::Serial<MeanThreshold>, schedule::Bound<CandidateSchedule, MeanCandidatesOf>>,
            schedule::Sequence<>>,
        schedule::Serial<KeypointSort>, schedule::Bound<RefinementSchedule, RefinementOf>,
        schedule::Serial<KeypointOutputs>, schedule::Either<HasKeypoints, DescriptorEntries, schedule::Sequence<>>,
        schedule::Serial<FeatureCount>, schedule::Serial<Lap<stat::kDescriptorsMicroseconds>>>>;

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const int height = arguments.height;
    const int width = arguments.width;
    Features * features = feature_slot(session, arguments.slot);
    const int model_slot = arguments.references[0];
    if (!session.model_mapped(model_slot) || height % 32 != 0 || width % 32 != 0 || height < 64 || width < 64 ||
        width > kMaximumWidth || height > kMaximumDescriptorHeight || arguments.max_keypoints < 1 ||
        features == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const runtime::Status status =
        reserve_features(features, arguments.max_keypoints, protocol::aliked::kDescriptorDimensions);
    if (!status) return status;
    features->count = 0;
    features->height = height;
    features->width = width;
    const LayerWeights model{session.model_base(model_slot), arguments.references + 1};
    runtime::StageTimer timer(arguments.statistics);
    runtime::StageTimer part_timer(arguments.statistics);
    runtime::StageTimer sampling_timer(arguments.statistics);
    const GraphArguments graph_arguments{model,
                                         height,
                                         width,
                                         arguments.max_keypoints,
                                         arguments.threshold,
                                         arguments.image,
                                         features,
                                         arguments.keypoints,
                                         arguments.scores,
                                         arguments.descriptors,
                                         arguments.statistics,
                                         session.vtcm(),
                                         session.vtcm_bytes(),
                                         &timer,
                                         &part_timer,
                                         &sampling_timer};
    return AlikedGraph::run(use, graph_arguments);
}

}
