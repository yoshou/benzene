#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/loma/context.h"
#include "dsp/models/loma/graphs.h"
#include "dsp/models/loma/refiner.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::loma {
namespace {

namespace loma = protocol::loma;

constexpr int kBuckets = 65536;
constexpr int kItemKeypoints = 32;
constexpr int kCopyLogitsItemPixels = 1024;
constexpr float kLog2e = 1.4426950408889634f;

constexpr float kEvenCoefficients[4] = {-0.03515625f, 0.26171875f, 0.87890625f, -0.10546875f};
constexpr float kOddCoefficients[4] = {-0.10546875f, 0.87890625f, 0.26171875f, -0.03515625f};

struct HorizontalJob {
    const float * previous;
    int width;
    int height;
    float * horizontal;
};

void horizontal_row(const HorizontalJob & a, int r) {
    const int input_width = a.width / 2;
    const float * row = a.previous + static_cast<size_t>(r) * input_width;

    alignas(128) float padded[kMaximumSide / 2 + 128];
    float * x = padded + 32;
    for (int k = -2; k < input_width + 34; k++) x[k] = row[k < 0 ? 0 : k < input_width ? k : input_width - 1];

    float * out = a.horizontal + static_cast<size_t>(r) * a.width;
    Vector<float> even_coefficients[4];
    Vector<float> odd_coefficients[4];
    for (int k = 0; k < 4; k++) {
        even_coefficients[k] = Vector<float>::splat(kEvenCoefficients[k]);
        odd_coefficients[k] = Vector<float>::splat(kOddCoefficients[k]);
    }

    for (int m = 0; m < input_width; m += 32) {
        const auto at = [&](int d) { return vector::load_unaligned(x + m + d); };
        Vector<float> even = even_coefficients[0] * at(-2);
        Vector<float> odd = odd_coefficients[0] * at(-1);
        for (int k = 1; k < 4; k++) {
            even = even + even_coefficients[k] * at(k - 2);
            odd = odd + odd_coefficients[k] * at(k - 1);
        }

        const VectorPair<float> interleaved = interleave(odd, even);
        const int count = 2 * (input_width - m < 32 ? input_width - m : 32);
        if (count == 64) {
            store_unaligned(out + 2 * m, interleaved.low());
            store_unaligned(out + 2 * m + 32, interleaved.high());
        } else {
            alignas(128) float values[64];
            store(values, interleaved.low());
            store(values + 32, interleaved.high());
            memcpy(out + 2 * m, values, static_cast<size_t>(count) * 4);
        }
    }
}

struct HorizontalRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HorizontalJob & a) { return a.height / 2; }
    static void run(const HorizontalJob & a, schedule::Unit unit) { horizontal_row(a, unit.index); }
};

using HorizontalSchedule = schedule::WorkerPipeline<HorizontalJob, HorizontalRows>;

struct VerticalJob {
    const float * horizontal;
    int width;
    int height;
    const float * deltas;
    int delta_stride;
    float * logits;
};

void vertical_row(const VerticalJob & a, int i) {
    const int input_height = a.height / 2;
    const int m = i / 2;
    const bool even = i % 2 == 0;
    const float * coefficients = even ? kEvenCoefficients : kOddCoefficients;

    const float * rows[4];
    for (int k = 0; k < 4; k++) {
        int r = m + (even ? k - 2 : k - 1);
        r = r < 0 ? 0 : r >= input_height ? input_height - 1 : r;
        rows[k] = a.horizontal + static_cast<size_t>(r) * a.width;
    }
    Vector<float> c[4];
    for (int k = 0; k < 4; k++) c[k] = Vector<float>::splat(coefficients[k]);
    float * out = a.logits + static_cast<size_t>(i) * a.width;
    const float * delta_row = a.deltas + static_cast<size_t>(i) * a.width * a.delta_stride;

    for (int j = 0; j < a.width; j += 32) {
        const auto at = [&](int k) { return vector::load_unaligned(rows[k] + j); };
        Vector<float> v = c[0] * at(0);
        for (int k = 1; k < 4; k++) v = v + c[k] * at(k);
        const int count = a.width - j < 32 ? a.width - j : 32;

        if (a.delta_stride == 8) {
            const float * d = delta_row + static_cast<size_t>(j) * 8;
            Vector<float> quarters[4];
            for (int k = 0; k < 4; k++) {
                quarters[k] =
                    deinterleave(vector::load_unaligned(d + 64 * k + 32), vector::load_unaligned(d + 64 * k)).low();
            }
            const Vector<float> halves[2] = {deinterleave(quarters[1], quarters[0]).low(),
                                             deinterleave(quarters[3], quarters[2]).low()};
            v = v + deinterleave(halves[1], halves[0]).low();
        } else {
            alignas(128) float deltas[32] = {};
            for (int k = 0; k < count; k++) deltas[k] = delta_row[static_cast<size_t>(j + k) * a.delta_stride];
            v = v + vector::load(deltas);
        }

        if (count == 32) {
            store_unaligned(out + j, v);
        } else {
            alignas(128) float values[32];
            store(values, v);
            memcpy(out + j, values, static_cast<size_t>(count) * 4);
        }
    }
}

struct VerticalRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const VerticalJob & a) { return a.height; }
    static void run(const VerticalJob & a, schedule::Unit unit) { vertical_row(a, unit.index); }
};

using VerticalSchedule = schedule::WorkerPipeline<VerticalJob, VerticalRows>;

struct CopyLogitsJob {
    const float * deltas;
    int pixels;
    int delta_stride;
    float * logits;
};

struct CopyLogitBlocks {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const CopyLogitsJob & a) { return (a.pixels + kCopyLogitsItemPixels - 1) / kCopyLogitsItemPixels; }
    static void run(const CopyLogitsJob & a, schedule::Unit unit) {
        const int end = (unit.index + 1) * kCopyLogitsItemPixels < a.pixels ? (unit.index + 1) * kCopyLogitsItemPixels
                                                                            : a.pixels;
        for (int p = unit.index * kCopyLogitsItemPixels; p < end; p++) {
            a.logits[p] = a.deltas[static_cast<size_t>(p) * a.delta_stride];
        }
    }
};

using CopyLogitsSchedule = schedule::WorkerPipeline<CopyLogitsJob, CopyLogitBlocks>;

inline Vector<float> load_lanes(const float * values, int count, Vector<float> fill) {
    const Vector<float> v = vector::load_unaligned(values);
    return count < 32 ? select(Mask::first_bytes(4 * count), v, fill) : v;
}

struct MaximumJob {
    const float * logits;
    int height;
    int width;
    float * row_maxima;
};

void row_maximum(const MaximumJob & a, int y) {
    const float * row = a.logits + static_cast<size_t>(y) * a.width;
    const Vector<float> first = Vector<float>::splat(row[0]);

    Vector<float> m = first;
    for (int x = 0; x < a.width; x += 32) {
        m = max(m, load_lanes(row + x, a.width - x < 32 ? a.width - x : 32, first));
    }
    for (int shift = 16; shift >= 1; shift /= 2) m = max(m, rotate_right_bytes(m, 4 * shift));

    alignas(128) float lanes[32];
    store(lanes, m);
    a.row_maxima[y] = lanes[0];
}

struct MaximumRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const MaximumJob & a) { return a.height; }
    static void run(const MaximumJob & a, schedule::Unit unit) { row_maximum(a, unit.index); }
};

using MaximumSchedule = schedule::WorkerPipeline<MaximumJob, MaximumRows>;

struct ExponentialJob {
    const float * logits;
    int height;
    int width;
    float maximum;
    float * exponentials;
    float * row_totals;
};

void exponential_row(const ExponentialJob & a, int y) {
    const float * row = a.logits + static_cast<size_t>(y) * a.width;
    float * e = a.exponentials + static_cast<size_t>(y) * a.width;
    const Vector<float> maximum = Vector<float>::splat(a.maximum);
    const Vector<float> log2e = Vector<float>::splat(kLog2e);

    Vector<float> lanes = Vector<float>::zero();
    for (int x = 0; x < a.width; x += 32) {
        const int count = a.width - x < 32 ? a.width - x : 32;
        const Vector<float> d = load_lanes(row + x, count, Vector<float>::zero()) - maximum;
        Vector<float> v = vector::exp2(d * log2e);

        if (count < 32) {
            v = select(Mask::first_bytes(4 * count), v, Vector<float>::zero());
            alignas(128) float values[32];
            store(values, v);
            memcpy(e + x, values, static_cast<size_t>(count) * 4);
        } else {
            store_unaligned(e + x, v);
        }
        lanes = lanes + v;
    }
    for (int shift = 16; shift >= 1; shift /= 2) lanes = lanes + rotate_right_bytes(lanes, 4 * shift);

    alignas(128) float total[32];
    store(total, lanes);
    a.row_totals[y] = total[0];
}

struct ExponentialRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const ExponentialJob & a) { return a.height; }
    static void run(const ExponentialJob & a, schedule::Unit unit) { exponential_row(a, unit.index); }
};

using ExponentialSchedule = schedule::WorkerPipeline<ExponentialJob, ExponentialRows>;

struct NmsJob {
    const float * exponentials;
    int height;
    int width;
    uint32_t * candidates;
    uint64_t * row_lists;
    int * row_counts;
    uint32_t * histograms;
    uint32_t * largest;
};

void nms_row(const NmsJob & a, int y, uint32_t * histogram, uint32_t & largest) {
    const int width = a.width;
    const float * rows[3];
    for (int k = 0; k < 3; k++) {
        const int r = y - 1 + k;
        rows[k] = r >= 0 && r < a.height ? a.exponentials + static_cast<size_t>(r) * width : nullptr;
    }
    uint32_t * candidates = a.candidates + static_cast<size_t>(y) * width;
    uint64_t * list = a.row_lists + static_cast<size_t>(y) * width;
    int listed = 0;

    const Vector<float> zero = Vector<float>::zero();
    const Vector<uint32_t> one = Vector<uint32_t>::splat(1);
    Vector<float> previous[3] = {zero, zero, zero};
    Vector<float> current[3];
    for (int k = 0; k < 3; k++) {
        current[k] = rows[k] != nullptr ? load_lanes(rows[k], width < 32 ? width : 32, zero) : zero;
    }
    Vector<uint32_t> zero_maxima = reinterpret<uint32_t>(zero);
    for (int x = 0; x < width; x += 32) {
        const int count = width - x < 32 ? width - x : 32;
        Vector<float> m = current[1];
        Vector<float> next[3];
        for (int k = 0; k < 3; k++) {
            next[k] = rows[k] != nullptr && x + 32 < width
                          ? load_lanes(rows[k] + x + 32, width - x - 32 < 32 ? width - x - 32 : 32, zero)
                          : zero;
            const Vector<float> left = slide_up(current[k], previous[k], 4);
            const Vector<float> right = slide_down(next[k], current[k], 4);
            m = max(m, max(current[k], max(left, right)));
        }

        const Vector<float> centre = current[1];
        Mask maximum = reinterpret<int32_t>(centre) == reinterpret<int32_t>(m);
        if (count < 32) maximum = maximum & Mask::first_bytes(4 * count);
        const Vector<uint32_t> codes =
            select(maximum, reinterpret<uint32_t>(centre), Vector<uint32_t>::splat(0xFFFFFFFFu));
        if (count == 32) {
            store_unaligned(candidates + x, codes);
        } else {
            alignas(128) uint32_t values[32];
            store(values, codes);
            memcpy(candidates + x, values, static_cast<size_t>(count) * 4);
        }

        const Mask at_zero = maximum & (reinterpret<int32_t>(centre) == reinterpret<int32_t>(zero));
        zero_maxima = zero_maxima + select(at_zero, one, reinterpret<uint32_t>(zero));
        const Mask positive = and_not(maximum, reinterpret<int32_t>(centre) == reinterpret<int32_t>(zero));
        if (any_lane(positive)) {
            alignas(128) uint32_t values[32];
            store(values, reinterpret<uint32_t>(select(positive, centre, zero)));
            for (int i = 0; i < count; i++) {
                if (values[i] != 0) {
                    histogram[values[i] >> 16]++;
                    if (values[i] > largest) largest = values[i];
                    const auto index = static_cast<uint32_t>(static_cast<size_t>(y) * width + x + i);
                    list[listed++] = (static_cast<uint64_t>(values[i]) << 32) | (0xFFFFFFFFu - index);
                }
            }
        }

        for (int k = 0; k < 3; k++) {
            previous[k] = current[k];
            current[k] = next[k];
        }
    }

    a.row_counts[y] = listed;
    alignas(128) uint32_t lane_counts[32];
    store(lane_counts, zero_maxima);
    uint32_t zeros = 0;
    for (int i = 0; i < 32; i++) zeros += lane_counts[i];
    histogram[0] += zeros;
}

struct NmsBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const NmsJob & a, schedule::Unit unit) {
        const int band = unit.index;
        uint32_t * histogram = a.histograms + static_cast<size_t>(band) * kBuckets;
        memset(histogram, 0, kBuckets * sizeof(uint32_t));
        uint32_t & largest = a.largest[32 * band];
        largest = 0;
        const int end = a.height * (band + 1) / kLanes;
        for (int y = a.height * band / kLanes; y < end; y++) nms_row(a, y, histogram, largest);
    }
};

using NmsSchedule = schedule::WorkerPipeline<NmsJob, NmsBands, schedule::FixedUnits<kLanes>>;

struct PositionJob {
    const float * logits;
    int height;
    int width;
    int count;
    const int * chosen;
    const float * values;
    float total;
    float * positions;
    float * scores;
};

void position_block(const PositionJob & a, int item) {
    const float * logits = a.logits;
    const int height = a.height;
    const int width = a.width;
    const int count = a.count;
    const int * chosen = a.chosen;
    const float * values = a.values;
    const float total = a.total;
    float * positions = a.positions;
    float * scores = a.scores;
    const float ux = 2.0f / static_cast<float>(width);
    const float uy = 2.0f / static_cast<float>(height);
    const int first = kItemKeypoints * item;

    alignas(128) float patch[9][32] = {};
    const int lanes = count - first < kItemKeypoints ? count - first : kItemKeypoints;
    for (int i = 0; i < lanes; i++) {
        const int p = chosen[first + i];
        const int y = p / width, x = p % width;
        for (int k = 0; k < 9; k++) {
            const int yy = y + k / 3 - 1, xx = x + k % 3 - 1;
            patch[k][i] =
                yy >= 0 && yy < height && xx >= 0 && xx < width ? logits[static_cast<size_t>(yy) * width + xx] : 0.0f;
        }
    }

    Vector<float> z[9];
    for (int k = 0; k < 9; k++) z[k] = vector::load(patch[k]) * 2.0f;
    Vector<float> m = z[0];
    for (int k = 1; k < 9; k++) m = max(m, z[k]);
    Vector<float> w[9];
    for (int k = 0; k < 9; k++) w[k] = vector::exp2((z[k] - m) * kLog2e);
    Vector<float> total_w = w[0];
    for (int k = 1; k < 9; k++) total_w = total_w + w[k];

    Vector<float> num_x = Vector<float>::zero();
    Vector<float> num_y = Vector<float>::zero();
    for (int k = 0; k < 9; k++) {
        const float dx = ux * static_cast<float>(k % 3 - 1);
        const float dy = uy * static_cast<float>(k / 3 - 1);
        const Vector<float> tx = w[k] * dx;
        const Vector<float> ty = w[k] * dy;
        num_x = k == 0 ? tx : num_x + tx;
        num_y = k == 0 ? ty : num_y + ty;
    }

    alignas(128) float sums[3][32];
    store(sums[0], total_w);
    store(sums[1], num_x);
    store(sums[2], num_y);
    for (int i = 0; i < lanes; i++) {
        const int index = first + i;
        const int p = chosen[index];
        const int y = p / width, x = p % width;

        float xn = 2.0f * static_cast<float>(x);
        xn = xn + 1.0f;
        xn = xn / static_cast<float>(width);
        xn = xn - 1.0f;
        float yn = 2.0f * static_cast<float>(y);
        yn = yn + 1.0f;
        yn = yn / static_cast<float>(height);
        yn = yn - 1.0f;

        const float offset_x = sums[1][i] / sums[0][i];
        const float offset_y = sums[2][i] / sums[0][i];
        positions[2 * index] = xn + offset_x;
        positions[2 * index + 1] = yn + offset_y;
        scores[index] = values[index] / total;
    }
}

struct PositionBlocks {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const PositionJob & a) { return (a.count + kItemKeypoints - 1) / kItemKeypoints; }
    static void run(const PositionJob & a, schedule::Unit unit) { position_block(a, unit.index); }
};

using PositionSchedule = schedule::WorkerPipeline<PositionJob, PositionBlocks>;

template <class... Edges>
using Detector = schedule::Placed<DetectorArguments, Edges...>;

constexpr int kDetectorDivisors[loma::kDetectorEncoderLayers] = {1, 2, 4, 4, 8, 8};
constexpr int kDetectorStrides[loma::kDetectorEncoderLayers] = {64, 256, 256, 512, 512, 512};

struct DetectorImage {
    using Element = uint8_t;
    static const uint8_t * address(const DetectorArguments & a) { return a.image; }
};

struct Scores {
    using Element = float;
    static float * address(const DetectorArguments & a) { return a.scores; }
};

template <int kLayer>
struct DetectorLayer : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return pixels(a.height, a.width, kDetectorDivisors[kLayer]) * kDetectorStrides[kLayer] + kSlack;
    }
};

template <int kPool>
struct DetectorPool : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return pixels(a.height, a.width, 2 << kPool) * (64 << kPool) + kSlack;
    }
};

struct LogitRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorArguments & a) { return pixels(a.height, a.width, 1) * 32 + kSlack; }
};

template <int kScale>
struct ScaleLogits : schedule::Tensor<float, (kScale < 3 ? schedule::Memory::kDdr : schedule::Memory::kChosen)> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        if constexpr (kScale < 3) {
            return pixels(a.height, a.width, 8 >> kScale) * sizeof(float) + kSlack;
        } else {
            return (pixels(a.height, a.width, 1) + 1024) * sizeof(float);
        }
    }
};

template <int kScale>
struct HorizontalLogits : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        const int height = a.height / (8 >> kScale);
        const int width = a.width / (8 >> kScale);
        return (static_cast<size_t>(height / 2) * width + 32) * sizeof(float);
    }
};

struct Exponentials : schedule::Tensor<float> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 256) * sizeof(float);
    }
};

struct Candidates : schedule::Tensor<uint32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 256) * sizeof(uint32_t);
    }
};

struct RowMaxima : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.height) * sizeof(float); }
};

struct RowTotals : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.height) * sizeof(float); }
};

struct RowCounts : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.height) * sizeof(int); }
};

struct Histograms : schedule::Tensor<uint32_t, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kLanes) * kBuckets;
};

struct Largest : schedule::Tensor<uint32_t, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kLanes) * 32;
};

struct RowLists : schedule::Tensor<uint64_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 128) * sizeof(uint64_t);
    }
};

struct SelectedKeys : schedule::Tensor<uint64_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return (pixels(a.height, a.width, 1) + 128) * sizeof(uint64_t);
    }
};

struct Chosen : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.count) * sizeof(int); }
};

struct ChosenValues : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) { return static_cast<size_t>(a.count) * sizeof(float); }
};

struct SoftmaxTotals {
    float maximum;
    float total;
};

struct Softmax : schedule::Tensor<SoftmaxTotals, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct DetectorLayout {
    static constexpr DetectorArguments planned() { return {nullptr, nullptr, 768, 1024, 0, 2048, nullptr, nullptr}; }
};

template <int kTensor, int kDivisor, int kStride>
struct DetectorConvolution {
    static ConvolutionValues of(const DetectorArguments & a) {
        return {a.height / kDivisor, a.width / kDivisor, convolution_weights(a.weights[kTensor]), 0, 0, kStride, 0};
    }
};

struct DetectorImageConvolution {
    static ConvolutionValues of(const DetectorArguments & a) {
        return {a.height, a.width, convolution_weights(a.weights[loma::detector_encoder(0)]), a.zero_point, 0, 64, 0};
    }
};

template <int kLayer, int kChannels, int kColumns, class Source>
using DetectorEncoding = schedule::Bound<
    Codes<kChannels, 9, kColumns>,
    DetectorConvolution<loma::detector_encoder(kLayer), kDetectorDivisors[kLayer], kDetectorStrides[kLayer]>, Source,
    DetectorLayer<kLayer>>;

using DetectorEncoder = schedule::Sequence<
    schedule::Bound<Codes<1, 9, 64>, DetectorImageConvolution, DetectorImage, DetectorLayer<0>>,
    schedule::Bound<PoolSchedule, PoolOf<DetectorArguments, 1, 64, 64>, DetectorLayer<0>, DetectorPool<0>>,
    DetectorEncoding<1, 64, 128, DetectorPool<0>>,
    schedule::Bound<PoolSchedule, PoolOf<DetectorArguments, 2, 128, 256>, DetectorLayer<1>, DetectorPool<1>>,
    DetectorEncoding<2, 128, 256, DetectorPool<1>>, DetectorEncoding<3, 256, 256, DetectorLayer<2>>,
    schedule::Bound<PoolSchedule, PoolOf<DetectorArguments, 4, 256, 512>, DetectorLayer<3>, DetectorPool<2>>,
    DetectorEncoding<4, 256, 512, DetectorPool<2>>, DetectorEncoding<5, 512, 512, DetectorLayer<4>>>;

struct DetectorRefiner {
    using Arguments = DetectorArguments;
    using Deltas = LogitRows;
    static constexpr int kDeltaColumns = 8;
    static constexpr int kHiddenBlocks = loma::kDetectorHiddenBlocks;
};

template <int kScale, int kInput, int kWidth, int kContext, class SourceTensor>
struct DetectorScaleOf : RefinerShape<kInput, kWidth, kContext, 32>, DetectorRefiner {
    using Source = SourceTensor;
    static constexpr int kReferences = loma::detector_refiner(kScale);
    static constexpr int kContextQuantizer = loma::detector_context_quantizer(kScale + 1);
    static Size size(const DetectorArguments & a) { return {a.height / (8 >> kScale), a.width / (8 >> kScale)}; }
};

template <int kScale>
struct DetectorScale;
template <>
struct DetectorScale<0> : DetectorScaleOf<0, 512, 512, 256, DetectorLayer<5>> {};
template <>
struct DetectorScale<1> : DetectorScaleOf<1, 512, 256, 128, DetectorLayer<3>> {};
template <>
struct DetectorScale<2> : DetectorScaleOf<2, 256, 64, 32, DetectorLayer<1>> {};
template <>
struct DetectorScale<3> : DetectorScaleOf<3, 128, 32, 0, FullInput> {};

struct CopyLogitsOf {
    static CopyLogitsJob of(const Detector<Reads<LogitRows>, Writes<ScaleLogits<0>>> & a) {
        return {a.read<LogitRows>(), static_cast<int>(pixels(a.height, a.width, 8)), 8, a.write<ScaleLogits<0>>()};
    }
};

template <int kScale>
struct HorizontalLogitsOf {
    static HorizontalJob of(const Detector<Reads<ScaleLogits<kScale - 1>>, Writes<HorizontalLogits<kScale>>> & a) {
        const Size size = DetectorScale<kScale>::size(a);
        return {a.template read<ScaleLogits<kScale - 1>>(), size.width, size.height,
                a.template write<HorizontalLogits<kScale>>()};
    }
};

template <int kScale>
struct VerticalLogitsOf {
    static VerticalJob of(
        const Detector<Reads<HorizontalLogits<kScale>>, Reads<LogitRows>, Writes<ScaleLogits<kScale>>> & a) {
        const Size size = DetectorScale<kScale>::size(a);
        return {a.template read<HorizontalLogits<kScale>>(), size.width, size.height, a.template read<LogitRows>(), 8,
                a.template write<ScaleLogits<kScale>>()};
    }
};

template <int kScale>
using LogitUpsampling = schedule::Sequence<schedule::Bound<HorizontalSchedule, HorizontalLogitsOf<kScale>>,
                                           schedule::Bound<VerticalSchedule, VerticalLogitsOf<kScale>>>;

using DetectorScales = schedule::Sequence<Refiner<DetectorScale<0>>, schedule::Bound<CopyLogitsSchedule, CopyLogitsOf>,
                                          InPlaceContext<DetectorScale<0>, DetectorScale<1>>, Refiner<DetectorScale<1>>,
                                          LogitUpsampling<1>, InPlaceContext<DetectorScale<1>, DetectorScale<2>>,
                                          Refiner<DetectorScale<2>>, LogitUpsampling<2>,
                                          FeatureContext<DetectorScale<2>, DetectorScale<3>, DetectorLayer<0>>,
                                          Refiner<DetectorScale<3>>, LogitUpsampling<3>>;

struct MaximumOf {
    static MaximumJob of(const Detector<Reads<ScaleLogits<3>>, Writes<RowMaxima>> & a) {
        return {a.read<ScaleLogits<3>>(), a.height, a.width, a.write<RowMaxima>()};
    }
};

struct SoftmaxMaximum {
    static runtime::Status run(const Detector<Reads<RowMaxima>, Writes<Softmax>> & a) {
        const float * row_maxima = a.read<RowMaxima>();
        float maximum = row_maxima[0];
        for (int y = 1; y < a.height; y++) maximum = row_maxima[y] > maximum ? row_maxima[y] : maximum;
        a.write<Softmax>()->maximum = maximum;
        return {};
    }
};

struct ExponentialOf {
    static ExponentialJob of(
        const Detector<Reads<ScaleLogits<3>>, Reads<Softmax>, Writes<Exponentials>, Writes<RowTotals>> & a) {
        return {a.read<ScaleLogits<3>>(), a.height, a.width, a.read<Softmax>()->maximum, a.write<Exponentials>(),
                a.write<RowTotals>()};
    }
};

struct SoftmaxTotal {
    static runtime::Status run(const Detector<Reads<RowTotals>, Updates<Softmax>> & a) {
        const float * row_totals = a.read<RowTotals>();
        double total = 0.0;
        for (int y = 0; y < a.height; y++) total += static_cast<double>(row_totals[y]);
        a.write<Softmax>()->total = static_cast<float>(total);
        return {};
    }
};

struct NmsOf {
    static NmsJob of(const Detector<Reads<Exponentials>, Writes<Candidates>, Writes<RowLists>, Writes<RowCounts>,
                                    Writes<Histograms>, Writes<Largest>> & a) {
        return {a.read<Exponentials>(),
                a.height,
                a.width,
                a.write<Candidates>(),
                a.write<RowLists>(),
                a.write<RowCounts>(),
                a.write<Histograms>(),
                a.write<Largest>()};
    }
};

struct KeypointSelection {
    static runtime::Status run(
        const Detector<Reads<Histograms>, Reads<Largest>, Reads<RowLists>, Reads<RowCounts>, Reads<Candidates>,
                       Writes<SelectedKeys>, Writes<Chosen>, Writes<ChosenValues>> & a) {
        const size_t P = pixels(a.height, a.width, 1);
        const uint32_t * histograms = a.read<Histograms>();
        const uint32_t * lane_largest = a.read<Largest>();
        const uint64_t * row_lists = a.read<RowLists>();
        const int * row_counts = a.read<RowCounts>();
        const uint32_t * candidates = a.read<Candidates>();
        uint64_t * selection = a.write<SelectedKeys>();

        int64_t above = 0;
        uint32_t largest = 0;
        for (int t = 0; t < kLanes; t++) largest = lane_largest[32 * t] > largest ? lane_largest[32 * t] : largest;
        int bucket = static_cast<int>(largest >> 16);
        for (; bucket >= 0; bucket--) {
            int64_t n = 0;
            for (int t = 0; t < kLanes; t++) n += histograms[static_cast<size_t>(t) * kBuckets + bucket];
            if (above + n >= a.count) break;
            above += n;
        }

        size_t selected = 0;
        const uint32_t floor_bits = bucket > 0 ? static_cast<uint32_t>(bucket) << 16 : 1u;
        for (int y = 0; y < a.height; y++) {
            const uint64_t * list = row_lists + static_cast<size_t>(y) * a.width;
            for (int k = 0; k < row_counts[y]; k++) {
                if (static_cast<uint32_t>(list[k] >> 32) >= floor_bits) selection[selected++] = list[k];
            }
        }
        std::sort(selection, selection + selected, [](uint64_t x, uint64_t y) { return x > y; });

        int * chosen = a.write<Chosen>();
        float * values = a.write<ChosenValues>();
        int n = 0;
        for (; n < a.count && static_cast<size_t>(n) < selected; n++) {
            const uint64_t key = selection[n];
            const auto bits = static_cast<uint32_t>(key >> 32);
            chosen[n] = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key));
            values[n] = std::bit_cast<float>(bits);
        }
        for (size_t p = 0; n < a.count && p < P; p++) {
            if (candidates[p] == 0u) {
                chosen[n] = static_cast<int32_t>(p);
                values[n++] = 0.0f;
            }
        }
        for (size_t p = 0; n < a.count && p < P; p++) {
            if (candidates[p] == 0xFFFFFFFFu) {
                chosen[n] = static_cast<int32_t>(p);
                values[n++] = 0.0f;
            }
        }
        return {};
    }
};

struct PositionOf {
    static PositionJob of(const Detector<Reads<ScaleLogits<3>>, Reads<Chosen>, Reads<ChosenValues>, Reads<Softmax>,
                                         Writes<Keypoints>, Writes<Scores>> & a) {
        return {a.read<ScaleLogits<3>>(),
                a.height,
                a.width,
                a.count,
                a.read<Chosen>(),
                a.read<ChosenValues>(),
                a.read<Softmax>()->total,
                a.write<Keypoints>(),
                a.write<Scores>()};
    }
};

using KeypointEntries =
    schedule::Sequence<schedule::Bound<MaximumSchedule, MaximumOf>, schedule::Serial<SoftmaxMaximum>,
                       schedule::Bound<ExponentialSchedule, ExponentialOf>, schedule::Serial<SoftmaxTotal>,
                       schedule::Bound<NmsSchedule, NmsOf>, schedule::Serial<KeypointSelection>,
                       schedule::Bound<PositionSchedule, PositionOf>>;

using DetectorGraph = schedule::Graph<DetectorArguments, DetectorLayout,
                                      schedule::Sequence<DetectorEncoder, DetectorScales, KeypointEntries>>;

}

runtime::Status run_detector(const schedule::GraphUse & use, const DetectorArguments & arguments) {
    return DetectorGraph::run(use, arguments);
}

}
