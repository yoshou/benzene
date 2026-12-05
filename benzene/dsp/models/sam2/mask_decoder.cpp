#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>

#include "dsp/models/layer_weights.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/primitives/attention.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/tile/rows.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/transpose.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace attention = primitives::attention;
namespace decoder_part = protocol::sam2::mask_decoder_part;
namespace fp16 = tile::fp16;
namespace gemm_fp16 = primitives::gemm_fp16;
namespace head_part = protocol::sam2::mask_head_part;
namespace rows = tile::rows;
namespace layer_part = protocol::sam2::decoder_layer_part;
namespace stat = protocol::sam2::mask_decoder_stat;
using fp16::kVectors;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;
using Words = vector::transpose_network::Words;
using protocol::sam2::DecoderPrompt;
using protocol::sam2::kDecoderLayers;
using protocol::sam2::kFeatS0Channels;
using protocol::sam2::kFeatS1Channels;
using protocol::sam2::kGrid;
using protocol::sam2::kHidden;
using protocol::sam2::kImageSize;
using protocol::sam2::kLowRes;
using protocol::sam2::kMaskTokens;
using protocol::sam2::kMaximumPoints;
using protocol::sam2::kNoObjectScore;
using protocol::sam2::kTokens;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

constexpr int kHeads = 8;
constexpr int kInternal = 128;
constexpr int kMlpHidden = 2048;
constexpr int kOutputTokens = 2 + kMaskTokens;
constexpr int kMaximumTokens = kOutputTokens + kMaximumPoints + 1;
constexpr int kUpscaledGrid = 2 * kGrid;
constexpr int kLowResPixels = kLowRes * kLowRes;
constexpr float kNormEpsilon = 1e-5f;
constexpr float kNorm2dEpsilon = 1e-6f;
constexpr int kRowsPerItem = 16;
constexpr int kLayerReferences = protocol::blob_references(layer_part::kCount);
constexpr int kDecoderReferences = protocol::blob_references(decoder_part::kCount);

struct AntialiasTaps {
    int first[kLowRes];
    int taps[kLowRes];
    float weights[kLowRes][8];
};

void add_rows(const float * a, const float * b, float * out, int rows) {
    for (int i = 0; i < rows * kHidden; i++) out[i] = a[i] + b[i];
}

void to_f16_rows(const float * x, _Float16 * out, int values) {
    const Vector<float> * in = vector::vectors(x);
    Vector<_Float16> * rows = vector::vectors(out);
    for (int v = 0; v < values / 64; v++) rows[v] = to_float16(in[2 * v], in[2 * v + 1]);
}

void to_f32_rows(const _Float16 * x, float * out, int values) {
    for (int i = 0; i < values; i++) out[i] = static_cast<float>(x[i]);
}

void point_encoding(float x, float y, const float * gaussian, float * out) {
    const float cx = 2.0f * ((x + 0.5f) / static_cast<float>(kImageSize)) - 1.0f;
    const float cy = 2.0f * ((y + 0.5f) / static_cast<float>(kImageSize)) - 1.0f;
    constexpr float kTwoPi = 6.283185307179586f;
    for (int j = 0; j < kHidden / 2; j++) {
        const float v = kTwoPi * (cx * gaussian[j] + cy * gaussian[kHidden / 2 + j]);
        out[j] = sinf(v);
        out[kHidden / 2 + j] = cosf(v);
    }
}

int make_tokens(const LayerWeights & decoder, const float * points, const int32_t * labels, int count, float * tokens) {
    memcpy(tokens, decoder.part<float>(decoder_part::kTokens), sizeof(float) * kOutputTokens * kHidden);
    const float * not_a_point = decoder.part<float>(decoder_part::kNotAPoint);
    const float * embeddings = decoder.part<float>(decoder_part::kPointEmbeddings);
    int token = kOutputTokens;
    for (int p = 0; p < count; p++, token++) {
        float * out = tokens + token * kHidden;
        if (labels[p] < 0) {
            memcpy(out, not_a_point, sizeof(float) * kHidden);
            continue;
        }
        point_encoding(points[2 * p], points[2 * p + 1], decoder.part<float>(decoder_part::kPositionGaussian), out);
        for (int i = 0; i < kHidden; i++) out[i] += embeddings[labels[p] * kHidden + i];
    }
    const int padding = count == 0 ? 2 : 1;
    for (int p = 0; p < padding; p++, token++) memcpy(tokens + token * kHidden, not_a_point, sizeof(float) * kHidden);
    return token;
}

template <int kChannels>
void normalize_and_activate(Vector<float> (&x)[kChannels], const float * norm) {
    tile::layer_norm_lanes(x, norm, norm + kChannels, kNorm2dEpsilon);
    for (int c = 0; c < kChannels; c++) x[c] = vector::gelu_erf(x[c]);
}

void taps_2x2(const float * row, size_t stride, int x, Vector<float> (&taps)[4]) {
    for (int r = 0; r < 2; r++) {
        const float * at = row + r * stride + 2 * x;
        const VectorPair<float> columns = deinterleave(vector::load(at + 32), vector::load(at));
        taps[2 * r] = columns.low();
        taps[2 * r + 1] = columns.high();
    }
}

void antialias_taps(AntialiasTaps * a) {
    const float scale = static_cast<float>(kImageSize) / static_cast<float>(kLowRes);
    const float support = scale;
    const float inverse = 1.0f / scale;
    for (int i = 0; i < kLowRes; i++) {
        const float center = scale * (static_cast<float>(i) + 0.5f);
        int first = static_cast<int>(center - support + 0.5f);
        first = first > 0 ? first : 0;
        int end = static_cast<int>(center + support + 0.5f);
        end = end < kImageSize ? end : kImageSize;
        float total = 0.0f;
        for (int j = 0; j < end - first; j++) {
            const float t = (static_cast<float>(j + first) - center + 0.5f) * inverse;
            const float w = t > -1.0f && t < 1.0f ? 1.0f - fabsf(t) : 0.0f;
            a->weights[i][j] = w;
            total += w;
        }
        for (int j = 0; j < end - first; j++) a->weights[i][j] /= total;
        a->first[i] = first;
        a->taps[i] = end - first;
    }
}

constexpr int kHeadDimensions = kInternal / kHeads;
constexpr int kKeyBlocks = kTokens / 32;
constexpr size_t kImageKeyTiles = static_cast<size_t>(kHeads) * kKeyBlocks;
struct ImageKeys : schedule::Region<Vector<_Float16>, kImageKeyTiles * kVectors> {};
struct ImageValues : schedule::Region<Vector<_Float16>, kImageKeyTiles * kVectors> {};
struct TokenKeys : schedule::Region<Vector<_Float16>, kHeads * kVectors> {};
struct TokenValues : schedule::Region<Vector<_Float16>, kHeads * kVectors> {};
struct KeyBlockUnits {
    template <class A>
    static int units(const A &) {
        return kKeyBlocks;
    }
};

struct ImageArguments {
    const _Float16 * keys_pe16;
    const _Float16 * keys16;
    const uint8_t * key_weights;
    const uint8_t * value_weights;
    _Float16 * queries;
};

struct ImageLayout {
    static const _Float16 * keys_pe16(const ImageArguments & a) { return a.keys_pe16; }
    static const _Float16 * keys16(const ImageArguments & a) { return a.keys16; }
    static _Float16 * queries(const ImageArguments & a) { return a.queries; }
};

struct ImageInputA : fp16::Buffer<kHidden / 32> {};
struct ImageInputB : fp16::Buffer<kHidden / 32> {};
template <int kTiles>
struct KeyQueryOutput : fp16::Buffer<kTiles> {};
struct ValueOutput : fp16::Buffer<kInternal / 32> {};
template <int kTiles>
struct KeyQueryWeights : gemm_fp16::Weights<kHidden / 32, kTiles> {
    static const uint8_t * source(const ImageArguments & a) { return a.key_weights; }
};
struct ValueWeights : gemm_fp16::Weights<kHidden / 32, kInternal / 32> {
    static const uint8_t * source(const ImageArguments & a) { return a.value_weights; }
};

template <class L, class A>
concept KeyLayout = requires(const A & a) {
    { L::keys_pe16(a) } -> std::convertible_to<const _Float16 *>;
    { L::keys16(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, KeyLayout<A> L>
struct GatherImage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<ImageInputA> keys_pe,
                    schedule::Out<ImageInputB> keys) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            rows::pair_to_tiles<kHidden>(L::keys_pe16(a) + row * kHidden, L::keys_pe16(a) + (row + 1) * kHidden,
                                         keys_pe.data, line);
            rows::pair_to_tiles<kHidden>(L::keys16(a) + row * kHidden, L::keys16(a) + (row + 1) * kHidden, keys.data,
                                         line);
        }
    }
};

inline void head_columns(const Vector<_Float16> * tile, int which, Vector<_Float16> * out) {
    for (int line = 0; line < 16; line++) {
        const Vector<_Float16> values = which != 0 ? rotate_right_bytes(tile[line], 64) : tile[line];
        out[line] = select(Mask::first_bytes(64), values, Vector<_Float16>::zero());
    }
}

inline void head_rows(const Vector<_Float16> * transposed, int which, Vector<_Float16> * out) {
    for (int line = 0; line < 8; line++) {
        out[line] = transposed[8 * which + line];
        out[8 + line] = Vector<_Float16>::zero();
    }
}

template <class L, class A>
concept ImageQueryLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, class L, bool kQueries>
    requires(!kQueries || ImageQueryLayout<L, A>)
struct ArrangeImage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kKeyQueryTiles = kQueries ? 2 * kInternal / 32 : kInternal / 32;

    static void run(const A & a, schedule::Unit unit, schedule::In<KeyQueryOutput<kKeyQueryTiles>> kq,
                    schedule::In<ValueOutput> v, schedule::HeldOut<ImageKeys> keys,
                    schedule::HeldOut<ImageValues> values) {
        const int block = unit.index;
        Vector<_Float16> transposed[16];
        for (int pair = 0; pair < kHeads / 2; pair++) {
            for (int which = 0; which < 2; which++) {
                const int head = 2 * pair + which;
                head_columns(kq.data + pair * kVectors, which,
                             keys.data + (static_cast<size_t>(head) * kKeyBlocks + block) * kVectors);
            }
            fp16::transpose_tile(v.data + pair * kVectors, transposed);
            for (int which = 0; which < 2; which++) {
                const int head = 2 * pair + which;
                head_rows(transposed, which, values.data + (static_cast<size_t>(head) * kKeyBlocks + block) * kVectors);
            }
            if constexpr (kQueries) {
                fp16::transpose_tile(kq.data + (kInternal / 32 + pair) * kVectors, transposed);
                for (int which = 0; which < 2; which++) {
                    const int head = 2 * pair + which;
                    Vector<_Float16> * queries = vector::vectors(L::queries(a)) +
                                                 (static_cast<size_t>(head) * kKeyBlocks + block) * 2 * kVectors;
                    head_rows(transposed, which, queries);
                    tile::attention::write_score_block(queries + kVectors, kHeadDimensions);
                }
            }
        }
    }
};

template <bool kQueries>
using ImageSchedule = schedule::Pipeline<
    ImageArguments,
    schedule::Chain<
        schedule::Stage<GatherImage<ImageArguments, ImageLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<
            schedule::Fuse<
                gemm_fp16::Multiply<
                    ImageInputA, KeyQueryWeights<ArrangeImage<ImageArguments, ImageLayout, kQueries>::kKeyQueryTiles>,
                    KeyQueryOutput<ArrangeImage<ImageArguments, ImageLayout, kQueries>::kKeyQueryTiles>>,
                gemm_fp16::Multiply<ImageInputB, ValueWeights, ValueOutput>>,
            schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<ArrangeImage<ImageArguments, ImageLayout, kQueries>, schedule::OnWorkers<1>>>,
    KeyBlockUnits>;

struct TokenArguments {
    const _Float16 * queries;
    _Float16 * outputs;
    int count;
    int keys;
    int key_blocks;
};

struct HeadUnits {
    static int units(const TokenArguments &) { return kHeads; }
};

template <int kDimensions, int kWidth>
inline void token_rows(const _Float16 * values, int count, int head, Words (&rows)[32]) {
    const Mask kept = Mask::first_bytes(2 * kDimensions);
    for (int r = 0; r < 32; r++) {
        rows[r] = r < count
                      ? vector::reinterpret<uint32_t>(select(
                            kept, vector::load_unaligned(values + static_cast<size_t>(r) * kWidth + kDimensions * head),
                            Vector<_Float16>::zero()))
                      : Words::zero();
    }
}

template <int kDimensions, int kWidth>
struct TokenBuffers {
    struct Queries : fp16::Buffer<2> {};
    struct Scores : fp16::Buffer<kKeyBlocks> {};
    struct Probabilities : fp16::Buffer<kKeyBlocks + 1> {};
    struct Outputs : fp16::Buffer<1> {};
};

template <int kDimensions, int kWidth, class Keys, class Values>
struct TokenLayout : TokenBuffers<kDimensions, kWidth> {
    static constexpr int kDTiles = 1;
    static attention::KeyRange keys(const TokenArguments & a, int unit) {
        const size_t first = static_cast<size_t>(unit) * a.key_blocks;
        return {(a.keys + 31) / 32, a.keys, first, first};
    }
    using KeyTiles = Keys;
    using ValueTiles = Values;
    static int value_stride(const TokenArguments & a) { return a.key_blocks; }
    static const _Float16 * queries(const TokenArguments & a) { return a.queries; }
    static _Float16 * outputs(const TokenArguments & a) { return a.outputs; }
    static int count(const TokenArguments & a) { return a.count; }
};

template <class L, class A>
concept QueryLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
};

template <class L, class A>
concept TokenQueryLayout = QueryLayout<L, A> && requires(const A & a) {
    { L::count(a) } -> std::convertible_to<int>;
};

template <class A, TokenQueryLayout<A> L, int kDimensions, int kWidth>
struct TokenQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit,
                    schedule::Out<typename TokenBuffers<kDimensions, kWidth>::Queries> queries) {
        Words rows[32];
        token_rows<kDimensions, kWidth>(L::queries(a), L::count(a), unit.index, rows);
        fp16::transpose_rows(rows, queries.data, nullptr);
        tile::attention::write_score_block(queries.data + kVectors, kDimensions);
    }
};

template <class L, class A>
concept TokenOutputLayout = requires(const A & a) {
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
    { L::count(a) } -> std::convertible_to<int>;
};

template <class A, TokenOutputLayout<A> L, int kDimensions, int kWidth>
struct TokenOutputs {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit,
                    schedule::In<typename TokenBuffers<kDimensions, kWidth>::Outputs> outputs) {
        Words rows[32];
        fp16::untranspose_rows(outputs.data, nullptr, rows);
        for (int r = 0; r < L::count(a); r++) {
            const auto address =
                reinterpret_cast<uintptr_t>(L::outputs(a) + static_cast<size_t>(r) * kWidth + kDimensions * unit.index);
            const int offset = static_cast<int>(address & 127);
            const Mask bytes = Mask::first_bytes_up_to_128(offset + 2 * kDimensions) & !Mask::first_bytes(offset);
            store_masked(reinterpret_cast<void *>(address & ~uintptr_t{127}), bytes,
                         rotate_right_bytes(vector::reinterpret<_Float16>(rows[r]), (128 - offset) & 127));
        }
    }
};

template <int kDimensions, int kWidth, class Keys, class Values>
using TokenSchedule = schedule::Pipeline<
    TokenArguments,
    schedule::Chain<
        schedule::Stage<
            TokenQueries<TokenArguments, TokenLayout<kDimensions, kWidth, Keys, Values>, kDimensions, kWidth>,
            schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::HeldScores<TokenArguments, TokenLayout<kDimensions, kWidth, Keys, Values>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<attention::Softmax<TokenArguments, TokenLayout<kDimensions, kWidth, Keys, Values>>,
                        schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<attention::HeldValues<TokenArguments, TokenLayout<kDimensions, kWidth, Keys, Values>>,
                        schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<
            TokenOutputs<TokenArguments, TokenLayout<kDimensions, kWidth, Keys, Values>, kDimensions, kWidth>,
            schedule::OnWorkers<2>>>,
    HeadUnits>;

struct ImageToTokenArguments {
    const _Float16 * queries;
    int keys;
    const uint8_t * output_weights;
    float * keys32;
    _Float16 * keys16;
    _Float16 * keys_pe16;
    const float * positions;
    const float * gamma;
    const float * beta;
};

struct ImageToTokenLayout {
    static const _Float16 * queries(const ImageToTokenArguments & a) { return a.queries; }
    static int keys(const ImageToTokenArguments & a) { return a.keys; }
    static float * keys32(const ImageToTokenArguments & a) { return a.keys32; }
    static _Float16 * keys16(const ImageToTokenArguments & a) { return a.keys16; }
    static _Float16 * keys_pe16(const ImageToTokenArguments & a) { return a.keys_pe16; }
    static const float * positions(const ImageToTokenArguments & a) { return a.positions; }
    static const float * gamma(const ImageToTokenArguments & a) { return a.gamma; }
    static const float * beta(const ImageToTokenArguments & a) { return a.beta; }
};

struct HeadQueries : fp16::Buffer<kHeads * 2> {};
struct HeadScores : fp16::Buffer<kHeads> {};
struct HeadProbabilities : fp16::Buffer<kHeads * 2> {};
struct HeadOutputs : fp16::Buffer<kHeads> {};
struct ImageOutputInput : fp16::Buffer<kInternal / 32> {};
struct ImageOutputTiles : fp16::Buffer<kHidden / 32> {};
struct ImageOutputWeights : gemm_fp16::Weights<kInternal / 32, kHidden / 32> {
    static const uint8_t * source(const ImageToTokenArguments & a) { return a.output_weights; }
};

template <class A, QueryLayout<A> L>
struct CopyHeadQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<HeadQueries> queries) {
        for (int head = 0; head < kHeads; head++) {
            const Vector<_Float16> * source =
                vector::vectors(L::queries(a)) + (static_cast<size_t>(head) * kKeyBlocks + unit.index) * 2 * kVectors;
            for (int i = 0; i < 2 * kVectors; i++) queries.data[head * 2 * kVectors + i] = source[i];
        }
    }
};

struct HeadScoresOf {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<HeadQueries> queries, schedule::HeldIn<TokenKeys> keys,
                    schedule::Out<HeadScores> scores) {
        tile::clear_fp16_accumulator();
        for (int head = 0; head < kHeads; head++) {
            tile::attention::multiply_keys(keys.data + head * kVectors, queries.data + head * 2 * kVectors, 1, 1,
                                           scores.data + head * kVectors);
        }
    }
};

template <class L, class A>
concept KeyCountLayout = requires(const A & a) {
    { L::keys(a) } -> std::convertible_to<int>;
};

template <class A, KeyCountLayout<A> L>
struct HeadSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::In<HeadScores> scores, schedule::Out<HeadProbabilities> probabilities) {
        for (int head = 0; head < kHeads; head++) {
            tile::attention::softmax(scores.data + head * kVectors, L::keys(a),
                                     probabilities.data + head * 2 * kVectors);
        }
    }
};

struct HeadValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<HeadProbabilities> probabilities, schedule::HeldIn<TokenValues> values,
                    schedule::Out<HeadOutputs> outputs) {
        tile::clear_fp16_accumulator();
        for (int head = 0; head < kHeads; head++) {
            tile::attention::multiply_values(values.data + head * kVectors, kVectors,
                                             probabilities.data + head * 2 * kVectors, 1, 1,
                                             outputs.data + head * kVectors);
        }
    }
};

struct HeadOutputsToTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<HeadOutputs> outputs, schedule::Out<ImageOutputInput> tiles) {
        Vector<_Float16> joined[16];
        for (int pair = 0; pair < kHeads / 2; pair++) {
            for (int line = 0; line < 8; line++) {
                joined[line] = outputs.data[(2 * pair) * kVectors + line];
                joined[8 + line] = outputs.data[(2 * pair + 1) * kVectors + line];
            }
            fp16::transpose_tile(joined, tiles.data + pair * kVectors);
        }
    }
};

template <class L, class A>
concept KeyNormLayout = requires(const A & a) {
    { L::keys32(a) } -> std::convertible_to<float *>;
    { L::keys16(a) } -> std::convertible_to<_Float16 *>;
    { L::keys_pe16(a) } -> std::convertible_to<_Float16 *>;
    { L::positions(a) } -> std::convertible_to<const float *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
};

template <class A, KeyNormLayout<A> L>
struct AccumulateNorm4 {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<ImageOutputTiles> tiles) {
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHidden / 32];
            rows::tile_rows_f32<kHidden>(tiles.data, line, x[0], x[1]);
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            for (int p = 0; p < 2; p++) {
                const Vector<float> * keys = vector::vectors(L::keys32(a) + (row + p) * kHidden);
                for (int i = 0; i < kHidden / 32; i++) x[p][i] = x[p][i] + keys[i];
            }
            tile::layer_norm<2, kHidden / 32>(x, gamma, beta, kNormEpsilon);
            for (int p = 0; p < 2; p++) {
                Vector<float> * keys = vector::vectors(L::keys32(a) + (row + p) * kHidden);
                const Vector<float> * positions = vector::vectors(L::positions(a) + (row + p) * kHidden);
                for (int i = 0; i < kHidden / 32; i++) keys[i] = x[p][i];
                rows::store<kHidden>(L::keys16(a) + (row + p) * kHidden, x[p]);
                for (int i = 0; i < kHidden / 32; i++) x[p][i] = x[p][i] + positions[i];
                rows::store<kHidden>(L::keys_pe16(a) + (row + p) * kHidden, x[p]);
            }
        }
    }
};

using ImageToTokenSchedule = schedule::Pipeline<
    ImageToTokenArguments,
    schedule::Chain<
        schedule::Stage<CopyHeadQueries<ImageToTokenArguments, ImageToTokenLayout>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<HeadScoresOf, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<HeadSoftmax<ImageToTokenArguments, ImageToTokenLayout>, schedule::OnWorkers<1>,
                        schedule::Ring<3>>,
        schedule::Stage<HeadValues, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<HeadOutputsToTiles, schedule::OnWorkers<2>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<ImageOutputInput, ImageOutputWeights, ImageOutputTiles>,
                        schedule::OnDriver<2>, schedule::Ring<3>>,
        schedule::Stage<AccumulateNorm4<ImageToTokenArguments, ImageToTokenLayout>, schedule::OnWorkers<3>>>,
    KeyBlockUnits>;

struct UpscalingArguments {
    const _Float16 * input;
    const uint8_t * weights;
    const _Float16 * features;
    _Float16 * output;
    const float * gamma;
    const float * beta;
};

template <int kGridSide, int kRowBlocks>
struct GridBlockUnits {
    static int units(const UpscalingArguments &) { return kGridSide * kGridSide / (32 * kRowBlocks); }
};

struct UpscalingLayout {
    static const _Float16 * input(const UpscalingArguments & a) { return a.input; }
    static const _Float16 * features(const UpscalingArguments & a) { return a.features; }
    static _Float16 * output(const UpscalingArguments & a) { return a.output; }
    static const float * gamma(const UpscalingArguments & a) { return a.gamma; }
    static const float * beta(const UpscalingArguments & a) { return a.beta; }
};

template <int kChannels, int kRowBlocks>
struct UpscalingInput : fp16::Buffer<kRowBlocks * kChannels / 32> {};
template <int kChannels, int kRowBlocks>
struct UpscalingOutput : fp16::Buffer<kRowBlocks * kChannels / 32> {};
template <int kInputChannels, int kOutputChannels, int kRowBlocks>
struct UpscalingWeights : gemm_fp16::Weights<kInputChannels / 32, 4 * kOutputChannels / 32> {
    static const uint8_t * source(const UpscalingArguments & a) { return a.weights; }
};

template <class L, class A>
concept InputLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, InputLayout<A> L, int kChannels, int kRowBlocks>
struct GatherUpscaling {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<UpscalingInput<kChannels, kRowBlocks>> tiles) {
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            for (int line = 0; line < 16; line++) {
                rows::pair_to_tiles<kChannels>(
                    L::input(a) + (first + 2 * line) * kChannels, L::input(a) + (first + 2 * line + 1) * kChannels,
                    tiles.data + static_cast<size_t>(block) * (kChannels / 32) * kVectors, line);
            }
        }
    }
};

template <class L, class A>
concept UpscaledLayout = requires(const A & a) {
    { L::features(a) } -> std::convertible_to<const _Float16 *>;
    { L::output(a) } -> std::convertible_to<_Float16 *>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
};

template <class A, UpscaledLayout<A> L, int kChannels, int kGridSide, int kRowBlocks, bool kNormalized>
struct WriteUpscaled {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kTiles = kChannels / 32;

    static size_t pixel(int token, int tap) {
        return static_cast<size_t>(2 * (token / kGridSide) + tap / 2) * (2 * kGridSide) + 2 * (token % kGridSide) +
               tap % 2;
    }

    static void run(const A & a, schedule::Unit unit, schedule::In<UpscalingOutput<4 * kChannels, kRowBlocks>> tiles) {
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        for (int block = 0; block < kRowBlocks; block++) {
            const int first = (unit.index * kRowBlocks + block) * 32;
            const Vector<_Float16> * block_tiles = tiles.data + static_cast<size_t>(block) * 4 * kTiles * kVectors;
            for (int line = 0; line < 16; line++) {
                if constexpr (kChannels == 32 && !kNormalized) {
                    Vector<float> x[8];
                    size_t pixels[4];
                    for (int half = 0; half < 2; half++) {
                        const VectorPair<_Float16> pair = fp16::rows_of_lines(
                            block_tiles[(2 * half) * kVectors + line], block_tiles[(2 * half + 1) * kVectors + line]);
                        for (int p = 0; p < 2; p++) {
                            const int k = 2 * half + p;
                            pixels[k] = pixel(first + 2 * line + p, 2 * half);
                            const VectorPair<float> values = to_float32(p != 0 ? pair.high() : pair.low());
                            const VectorPair<float> features =
                                to_float32(vector::load(L::features(a) + pixels[k] * kChannels));
                            x[2 * k] = values.low() + features.low();
                            x[2 * k + 1] = values.high() + features.high();
                        }
                    }
                    vector::gelu_erf_batch<8>(x);
                    for (int k = 0; k < 4; k++)
                        vector::store(L::output(a) + pixels[k] * kChannels, to_float16(x[2 * k], x[2 * k + 1]));
                } else {
                    for (int taps = 0; taps < 4; taps += 2) {
                        Vector<float> x[4][kTiles];
                        size_t pixels[4];
                        for (int t = 0; t < 2; t++) {
                            const int tap = taps + t;
                            rows::tile_rows_f32<kChannels>(block_tiles + static_cast<size_t>(tap) * kTiles * kVectors,
                                                           line, x[2 * t], x[2 * t + 1]);
                            for (int p = 0; p < 2; p++) {
                                const int k = 2 * t + p;
                                pixels[k] = pixel(first + 2 * line + p, tap);
                                Vector<float> feature[kTiles];
                                rows::load<kChannels>(L::features(a) + pixels[k] * kChannels, feature);
                                for (int i = 0; i < kTiles; i++) x[k][i] = x[k][i] + feature[i];
                            }
                        }
                        if constexpr (kNormalized) {
                            for (int k = 0; k < 4; k += 2) {
                                Vector<float> pair[2][kTiles];
                                for (int i = 0; i < kTiles; i++) {
                                    pair[0][i] = x[k][i];
                                    pair[1][i] = x[k + 1][i];
                                }
                                tile::layer_norm<2, kTiles>(pair, gamma, beta, kNorm2dEpsilon);
                                for (int i = 0; i < kTiles; i++) {
                                    x[k][i] = pair[0][i];
                                    x[k + 1][i] = pair[1][i];
                                }
                            }
                        }
                        vector::gelu_erf_batch<4 * kTiles>(&x[0][0]);
                        for (int k = 0; k < 4; k++) rows::store<kChannels>(L::output(a) + pixels[k] * kChannels, x[k]);
                    }
                }
            }
        }
    }
};

template <int kInputChannels, int kOutputChannels, int kGridSide, int kRowBlocks, bool kNormalized>
using UpscalingSchedule = schedule::Pipeline<
    UpscalingArguments,
    schedule::Chain<schedule::Stage<GatherUpscaling<UpscalingArguments, UpscalingLayout, kInputChannels, kRowBlocks>,
                                    schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<gemm_fp16::Multiply<UpscalingInput<kInputChannels, kRowBlocks>,
                                                        UpscalingWeights<kInputChannels, kOutputChannels, kRowBlocks>,
                                                        UpscalingOutput<4 * kOutputChannels, kRowBlocks>, kRowBlocks>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<WriteUpscaled<UpscalingArguments, UpscalingLayout, kOutputChannels, kGridSide,
                                                  kRowBlocks, kNormalized>,
                                    schedule::OnWorkers<1>>>,
    GridBlockUnits<kGridSide, kRowBlocks>>;

struct MatrixArguments {
    const float * x;
    const float * matrix;
    int inputs;
    int outputs;
    float * y;
    int rows;
    bool accumulate;
    bool relu;
};

struct MatrixLayout {
    static const float * x(const MatrixArguments & a) { return a.x; }
    static const float * matrix(const MatrixArguments & a) { return a.matrix; }
    static int inputs(const MatrixArguments & a) { return a.inputs; }
    static int outputs(const MatrixArguments & a) { return a.outputs; }
    static float * y(const MatrixArguments & a) { return a.y; }
    static bool accumulate(const MatrixArguments & a) { return a.accumulate; }
    static bool relu(const MatrixArguments & a) { return a.relu; }
};

template <class L, class A>
concept MatrixRowsLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::matrix(a) } -> std::convertible_to<const float *>;
    { L::inputs(a) } -> std::convertible_to<int>;
    { L::outputs(a) } -> std::convertible_to<int>;
    { L::y(a) } -> std::convertible_to<float *>;
    { L::accumulate(a) } -> std::convertible_to<bool>;
    { L::relu(a) } -> std::convertible_to<bool>;
};

template <class A, MatrixRowsLayout<A> L>
struct MultiplyRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int inputs = L::inputs(a);
        const int outputs = L::outputs(a);
        const int groups = outputs / 32;
        const int row = unit.index / groups;
        const int column = unit.index % groups * 32;
        const float * x = L::x(a) + static_cast<size_t>(row) * inputs;
        const float * weights = L::matrix(a) + column;
        if (unit.index + runtime::kHvxThreads < groups) {
            const int next = (unit.index + runtime::kHvxThreads) * 32;
            vector::prefetch_to_l2(L::matrix(a) + next, 128, static_cast<uint32_t>(outputs) * 4,
                                   static_cast<uint32_t>(inputs + 1));
        }
        Vector<float> sum = vector::load(L::matrix(a) + static_cast<size_t>(inputs) * outputs + column);
        for (int i = 0; i < inputs; i++) {
            sum = sum + Vector<float>::splat(x[i]) * vector::load(weights + static_cast<size_t>(i) * outputs);
        }
        if (L::relu(a)) sum = max(sum, Vector<float>::zero());
        Vector<float> & y = vector::vector_at<float>(L::y(a) + static_cast<size_t>(row) * outputs + column);
        y = L::accumulate(a) ? y + sum : sum;
    }
};

struct MatrixUnits {
    static int units(const MatrixArguments & a) { return a.rows * (a.outputs / 32); }
};

using MatrixSchedule = schedule::Pipeline<
    MatrixArguments,
    schedule::Chain<schedule::Stage<MultiplyRows<MatrixArguments, MatrixLayout>, schedule::OnWorkers<0>>>, MatrixUnits>;

void normalize_tokens(float * queries, int count, const float * gamma, const float * beta) {
    for (int r = 0; r < count; r++) {
        Vector<float> x[1][kHidden / 32];
        Vector<float> * row = vector::vectors(queries + r * kHidden);
        for (int i = 0; i < kHidden / 32; i++) x[0][i] = row[i];
        tile::layer_norm<1, kHidden / 32>(x, vector::vectors(gamma), vector::vectors(beta), kNormEpsilon);
        for (int i = 0; i < kHidden / 32; i++) row[i] = x[0][i];
    }
}

template <int kDimensions, int kWidth>
void token_keys(const _Float16 * keys, const _Float16 * values, int count, Vector<_Float16> * key_tiles,
                Vector<_Float16> * value_tiles) {
    Words rows[32];
    for (int head = 0; head < kHeads; head++) {
        Vector<_Float16> * key = key_tiles + head * kVectors;
        token_rows<kDimensions, kWidth>(keys, count, head, rows);
        for (int line = 0; line < 16; line++) {
            key[line] = fp16::lines_of_rows(vector::reinterpret<_Float16>(rows[2 * line]),
                                            vector::reinterpret<_Float16>(rows[2 * line + 1]))
                            .low();
        }
        token_rows<kDimensions, kWidth>(values, count, head, rows);
        Vector<_Float16> tile[16];
        for (int line = 0; line < 16; line++) {
            tile[line] = fp16::lines_of_rows(vector::reinterpret<_Float16>(rows[2 * line]),
                                             vector::reinterpret<_Float16>(rows[2 * line + 1]))
                             .low();
        }
        fp16::transpose_tile(tile, value_tiles + head * kVectors);
    }
}

struct Timing {
    runtime::StageTimer * timer;
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const Timing & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct DecoderArguments : Timing {
    const LayerWeights * layers;
    LayerWeights decoder;
    LayerWeights heads;
    const FrameFeatures * features;
    const Conditioned * conditioned;
    Decoded * decoded;
    const uint8_t * mask;
    const float * points;
    const int32_t * labels;
    int point_count;
    bool mask_prompt;
    bool multimask;
    float * low_res;
    float * ious;
    int32_t * chosen;
    float * object_score;
    float * obj_ptr;
};

constexpr int token_count(const DecoderArguments & a) {
    return kOutputTokens + a.point_count + (a.point_count == 0 ? 2 : 1);
}

struct DecoderLayout {
    static constexpr DecoderArguments planned() { return {}; }
};

template <class... Edges>
using Decoder = schedule::Placed<DecoderArguments, Edges...>;

struct ImageEmbedding {
    using Element = float;
    static const float * address(const DecoderArguments & a) {
        return a.mask_prompt ? a.features->embedding.get() : a.conditioned->embedding.get();
    }
};

struct FeatS0 {
    using Element = _Float16;
    static const _Float16 * address(const DecoderArguments & a) { return a.features->feat_s0.get(); }
};

struct FeatS1 {
    using Element = _Float16;
    static const _Float16 * address(const DecoderArguments & a) { return a.features->feat_s1.get(); }
};

struct PromptMask {
    using Element = uint8_t;
    static const uint8_t * address(const DecoderArguments & a) { return a.mask; }
};

struct LowResLogits {
    using Element = float;
    static float * address(const DecoderArguments & a) { return a.decoded->low_res.get(); }
};

struct KeyRows : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct KeyHalves : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct PositionedKeyHalves : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct ImageQueries : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = kImageKeyTiles * 2 * 1024;
};

struct FirstUpscaled : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kUpscaledGrid) * kUpscaledGrid * 64;
};

struct Upscaled : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kLowResPixels) * kFeatS0Channels + 64;
};

struct DenseRows : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * kHidden;
};

struct DownsampledMask : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kLowResPixels;
};

struct FirstScaledMask : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(4) * (kLowRes / 2) * (kLowRes / 2);
};

struct SecondScaledMask : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kTokens) * 16;
};

struct AntialiasRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kImageSize) * kLowRes;
};

struct AntialiasTable : schedule::Tensor<AntialiasTaps, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct TokenRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kHidden;
};

struct TokenPositions : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kHidden;
};

struct TokenSums : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kHidden;
};

struct TokenQueryRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kHidden;
};

struct TokenKeyRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kHidden;
};

struct TokenValueRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kHidden;
};

struct AttendedRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kHidden;
};

struct HiddenRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(kMaximumTokens) * kMlpHidden;
};

struct TokenQueryHalves : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(32) * kHidden;
};

struct TokenKeyHalves : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(32) * kHidden;
};

struct TokenValueHalves : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(32) * kHidden;
};

struct TokenOutputHalves : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = static_cast<size_t>(32) * kHidden;
};

template <int kLayer>
struct HeadHiddenRow : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kHidden;
};

struct IouScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 32;
};

struct ObjectScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 32;
};

struct PointerRow : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kHidden;
};

struct HyperRow : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 32;
};

struct ChosenTokenRow : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kHidden;
};

struct Choice {
    int mask;
    float object_score;
};

struct ChoiceRecord : schedule::Tensor<Choice, schedule::Memory::kDdr> {
    static constexpr size_t kCount = 1;
};

struct LowResRowUnits {
    static int units(const DecoderArguments &) { return kLowRes; }
};

struct ScaledRowUnits {
    static int units(const DecoderArguments &) { return kLowRes / 2; }
};

struct GridRowUnits {
    static int units(const DecoderArguments &) { return kGrid; }
};

struct ImageRowUnits {
    static int units(const DecoderArguments &) { return kImageSize; }
};

struct SourceItemUnits {
    static int units(const DecoderArguments &) { return kTokens / kRowsPerItem; }
};

struct PixelGroupUnits {
    static int units(const DecoderArguments &) { return kLowResPixels / 128; }
};

using DownsampleUses = Decoder<Reads<PromptMask>, Writes<DownsampledMask>>;

struct DownsampleLayout {
    static const float * weights(const DownsampleUses & a) {
        return a.decoder.part<float>(decoder_part::kMaskDownsample);
    }
    static const uint8_t * prompt_mask(const DownsampleUses & a) { return a.read<PromptMask>(); }
    static float * downsampled_mask(const DownsampleUses & a) { return a.write<DownsampledMask>(); }
};

template <class L, class A>
concept DownsampledMaskLayout = requires(const A & a) {
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::prompt_mask(a) } -> std::convertible_to<const uint8_t *>;
    { L::downsampled_mask(a) } -> std::convertible_to<float *>;
};

template <class A, DownsampledMaskLayout<A> L>
struct DownsampleRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const float * w = L::weights(a);
        const uint8_t * mask = L::prompt_mask(a);
        float * downsampled = L::downsampled_mask(a);
        for (int x = 0; x < kLowRes; x++) {
            float sum = w[16];
            for (int ky = 0; ky < 4; ky++) {
                const uint8_t * row = mask + static_cast<size_t>(4 * y + ky) * kImageSize + 4 * x;
                for (int kx = 0; kx < 4; kx++) sum += w[ky * 4 + kx] * static_cast<float>(row[kx]);
            }
            downsampled[y * kLowRes + x] = sum;
        }
    }
};

using DownsampleSchedule = schedule::Pipeline<
    DownsampleUses,
    schedule::Chain<schedule::Stage<DownsampleRows<DownsampleUses, DownsampleLayout>, schedule::OnWorkers<0>>>,
    LowResRowUnits>;

using FirstScalingUses = Decoder<Reads<DownsampledMask>, Writes<FirstScaledMask>>;

struct FirstScalingLayout {
    static const float * weights(const FirstScalingUses & a) {
        return a.decoder.part<float>(decoder_part::kMaskScaling1);
    }
    static const float * norm(const FirstScalingUses & a) {
        return a.decoder.part<float>(decoder_part::kMaskScaling1Norm);
    }
    static const float * downsampled_mask(const FirstScalingUses & a) { return a.read<DownsampledMask>(); }
    static float * first_scaled_mask(const FirstScalingUses & a) { return a.write<FirstScaledMask>(); }
};

template <class L, class A>
concept FirstScaledMaskLayout = requires(const A & a) {
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::norm(a) } -> std::convertible_to<const float *>;
    { L::downsampled_mask(a) } -> std::convertible_to<const float *>;
    { L::first_scaled_mask(a) } -> std::convertible_to<float *>;
};

template <class A, FirstScaledMaskLayout<A> L>
struct FirstScalingRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const float * w = L::weights(a);
        const float * norm = L::norm(a);
        const float * downsampled = L::downsampled_mask(a);
        float * scaled = L::first_scaled_mask(a);
        constexpr int kOut = kLowRes / 2;
        for (int x = 0; x < kOut; x += 32) {
            Vector<float> taps[4];
            taps_2x2(downsampled + static_cast<size_t>(2 * y) * kLowRes, kLowRes, x, taps);
            Vector<float> out[4];
            for (int c = 0; c < 4; c++) {
                out[c] = Vector<float>::splat(w[16 + c]);
                for (int k = 0; k < 4; k++) out[c] = out[c] + taps[k] * w[c * 4 + k];
            }
            normalize_and_activate(out, norm);
            for (int c = 0; c < 4; c++) vector::store(scaled + (static_cast<size_t>(c) * kOut + y) * kOut + x, out[c]);
        }
    }
};

using FirstScalingSchedule = schedule::Pipeline<
    FirstScalingUses,
    schedule::Chain<schedule::Stage<FirstScalingRows<FirstScalingUses, FirstScalingLayout>, schedule::OnWorkers<0>>>,
    ScaledRowUnits>;

using SecondScalingUses = Decoder<Reads<FirstScaledMask>, Writes<SecondScaledMask>>;

struct SecondScalingLayout {
    static const float * weights(const SecondScalingUses & a) {
        return a.decoder.part<float>(decoder_part::kMaskScaling2);
    }
    static const float * norm(const SecondScalingUses & a) {
        return a.decoder.part<float>(decoder_part::kMaskScaling2Norm);
    }
    static const float * first_scaled_mask(const SecondScalingUses & a) { return a.read<FirstScaledMask>(); }
    static float * second_scaled_mask(const SecondScalingUses & a) { return a.write<SecondScaledMask>(); }
};

template <class L, class A>
concept SecondScaledMaskLayout = requires(const A & a) {
    { L::weights(a) } -> std::convertible_to<const float *>;
    { L::norm(a) } -> std::convertible_to<const float *>;
    { L::first_scaled_mask(a) } -> std::convertible_to<const float *>;
    { L::second_scaled_mask(a) } -> std::convertible_to<float *>;
};

template <class A, SecondScaledMaskLayout<A> L>
struct SecondScalingRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const float * w = L::weights(a);
        const float * norm = L::norm(a);
        const float * scaled = L::first_scaled_mask(a);
        constexpr int kIn = kLowRes / 2;
        for (int x = 0; x < kGrid; x += 32) {
            Vector<float> taps[4][4];
            for (int i = 0; i < 4; i++) {
                taps_2x2(scaled + (static_cast<size_t>(i) * kIn + 2 * y) * kIn, kIn, x, taps[i]);
            }
            Vector<float> out[16];
            for (int c = 0; c < 16; c++) {
                out[c] = Vector<float>::splat(w[16 * 16 + c]);
                for (int i = 0; i < 4; i++) {
                    for (int k = 0; k < 4; k++) out[c] = out[c] + taps[i][k] * w[(c * 4 + i) * 4 + k];
                }
            }
            normalize_and_activate(out, norm);

            for (int stage = 0; stage < 4; stage++) {
                Vector<float> shuffled[16];
                for (int v = 0; v < 8; v++) {
                    const VectorPair<float> pair = interleave(out[v + 8], out[v]);
                    shuffled[2 * v] = pair.low();
                    shuffled[2 * v + 1] = pair.high();
                }
                for (int v = 0; v < 16; v++) out[v] = shuffled[v];
            }
            Vector<float> * rows =
                vector::vectors(L::second_scaled_mask(a) + (static_cast<size_t>(y) * kGrid + x) * 16);
            for (int v = 0; v < 16; v++) rows[v] = out[v];
        }
    }
};

using SecondScalingSchedule = schedule::Pipeline<
    SecondScalingUses,
    schedule::Chain<schedule::Stage<SecondScalingRows<SecondScalingUses, SecondScalingLayout>, schedule::OnWorkers<0>>>,
    GridRowUnits>;

using AntialiasRowsUses = Decoder<Reads<PromptMask>, Reads<AntialiasTable>, Writes<AntialiasRows>>;

struct AntialiasRowsLayout {
    static const AntialiasTaps * antialias_table(const AntialiasRowsUses & a) { return a.read<AntialiasTable>(); }
    static const uint8_t * prompt_mask(const AntialiasRowsUses & a) { return a.read<PromptMask>(); }
    static float * antialias_rows(const AntialiasRowsUses & a) { return a.write<AntialiasRows>(); }
};

template <class L, class A>
concept PromptRowSumsLayout = requires(const A & a) {
    { L::antialias_table(a) } -> std::convertible_to<const AntialiasTaps *>;
    { L::prompt_mask(a) } -> std::convertible_to<const uint8_t *>;
    { L::antialias_rows(a) } -> std::convertible_to<float *>;
};

template <class A, PromptRowSumsLayout<A> L>
struct AntialiasRowSums {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const AntialiasTaps & taps = *L::antialias_table(a);
        const uint8_t * row = L::prompt_mask(a) + static_cast<size_t>(y) * kImageSize;
        float * rows = L::antialias_rows(a);
        for (int x = 0; x < kLowRes; x++) {
            float sum = 0.0f;
            for (int j = 0; j < taps.taps[x]; j++) {
                sum += taps.weights[x][j] * (static_cast<float>(row[taps.first[x] + j]) * 20.0f - 10.0f);
            }
            rows[static_cast<size_t>(y) * kLowRes + x] = sum;
        }
    }
};

using AntialiasRowsSchedule = schedule::Pipeline<
    AntialiasRowsUses,
    schedule::Chain<schedule::Stage<AntialiasRowSums<AntialiasRowsUses, AntialiasRowsLayout>, schedule::OnWorkers<0>>>,
    ImageRowUnits>;

using AntialiasColumnsUses = Decoder<Reads<AntialiasRows>, Reads<AntialiasTable>, Writes<LowResLogits>>;

struct AntialiasColumnsLayout {
    static const AntialiasTaps * antialias_table(const AntialiasColumnsUses & a) { return a.read<AntialiasTable>(); }
    static const float * antialias_rows(const AntialiasColumnsUses & a) { return a.read<AntialiasRows>(); }
    static float * low_res_logits(const AntialiasColumnsUses & a) { return a.write<LowResLogits>(); }
};

template <class L, class A>
concept LogitColumnSumsLayout = requires(const A & a) {
    { L::antialias_table(a) } -> std::convertible_to<const AntialiasTaps *>;
    { L::antialias_rows(a) } -> std::convertible_to<const float *>;
    { L::low_res_logits(a) } -> std::convertible_to<float *>;
};

template <class A, LogitColumnSumsLayout<A> L>
struct AntialiasColumnSums {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const AntialiasTaps & taps = *L::antialias_table(a);
        const float * rows = L::antialias_rows(a);
        float * out = L::low_res_logits(a);
        for (int x = 0; x < kLowRes; x++) {
            float sum = 0.0f;
            for (int j = 0; j < taps.taps[y]; j++) {
                sum += taps.weights[y][j] * rows[static_cast<size_t>(taps.first[y] + j) * kLowRes + x];
            }
            out[y * kLowRes + x] = sum;
        }
    }
};

using AntialiasColumnsSchedule =
    schedule::Pipeline<AntialiasColumnsUses,
                       schedule::Chain<schedule::Stage<
                           AntialiasColumnSums<AntialiasColumnsUses, AntialiasColumnsLayout>, schedule::OnWorkers<0>>>,
                       LowResRowUnits>;

template <class L, class A>
concept KeySourceLayout = requires(const A & a) {
    { L::kDenseRows } -> std::convertible_to<bool>;
    { L::dense_position(a) } -> std::convertible_to<const float *>;
    { L::image_embedding(a) } -> std::convertible_to<const float *>;
    { L::dense_values(a) } -> std::convertible_to<const float *>;
    { L::key_rows(a) } -> std::convertible_to<float *>;
    { L::key_halves(a) } -> std::convertible_to<_Float16 *>;
    { L::positioned_key_halves(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, KeySourceLayout<A> L>
struct SourceRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const float * positions = L::dense_position(a);
        for (int row = unit.index * kRowsPerItem; row < (unit.index + 1) * kRowsPerItem; row++) {
            const size_t offset = static_cast<size_t>(row) * kHidden;
            const Vector<float> * image = vector::vectors(L::image_embedding(a) + offset);
            const Vector<float> * dense = vector::vectors(L::dense_values(a) + (L::kDenseRows ? offset : 0));
            const Vector<float> * position = vector::vectors(positions + offset);
            Vector<float> * keys = vector::vectors(L::key_rows(a) + offset);
            Vector<_Float16> * keys16 = vector::vectors(L::key_halves(a) + offset);
            Vector<_Float16> * keys_pe16 = vector::vectors(L::positioned_key_halves(a) + offset);
            for (int i = 0; i < kHidden / 64; i++) {
                const Vector<float> low = image[2 * i] + dense[2 * i];
                const Vector<float> high = image[2 * i + 1] + dense[2 * i + 1];
                keys[2 * i] = low;
                keys[2 * i + 1] = high;
                keys16[i] = to_float16(low, high);
                keys_pe16[i] = to_float16(low + position[2 * i], high + position[2 * i + 1]);
            }
        }
    }
};

using MaskSourceUses =
    Decoder<Reads<ImageEmbedding>, Reads<DenseRows>, Writes<KeyRows>, Writes<KeyHalves>, Writes<PositionedKeyHalves>>;

struct MaskSourceLayout {
    static constexpr bool kDenseRows = true;
    static const float * dense_position(const MaskSourceUses & a) {
        return a.decoder.part<float>(decoder_part::kDensePosition);
    }
    static const float * image_embedding(const MaskSourceUses & a) { return a.read<ImageEmbedding>(); }
    static const float * dense_values(const MaskSourceUses & a) { return a.read<DenseRows>(); }
    static float * key_rows(const MaskSourceUses & a) { return a.write<KeyRows>(); }
    static _Float16 * key_halves(const MaskSourceUses & a) { return a.write<KeyHalves>(); }
    static _Float16 * positioned_key_halves(const MaskSourceUses & a) { return a.write<PositionedKeyHalves>(); }
};

using MaskSourceSchedule = schedule::Pipeline<
    MaskSourceUses,
    schedule::Chain<schedule::Stage<SourceRows<MaskSourceUses, MaskSourceLayout>, schedule::OnWorkers<0>>>,
    SourceItemUnits>;

using PointSourceUses = Decoder<Reads<ImageEmbedding>, Writes<KeyRows>, Writes<KeyHalves>, Writes<PositionedKeyHalves>>;

struct PointSourceLayout {
    static constexpr bool kDenseRows = false;
    static const float * dense_position(const PointSourceUses & a) {
        return a.decoder.part<float>(decoder_part::kDensePosition);
    }
    static const float * image_embedding(const PointSourceUses & a) { return a.read<ImageEmbedding>(); }
    static const float * dense_values(const PointSourceUses & a) {
        return a.decoder.part<float>(decoder_part::kNoMaskEmbedding);
    }
    static float * key_rows(const PointSourceUses & a) { return a.write<KeyRows>(); }
    static _Float16 * key_halves(const PointSourceUses & a) { return a.write<KeyHalves>(); }
    static _Float16 * positioned_key_halves(const PointSourceUses & a) { return a.write<PositionedKeyHalves>(); }
};

using PointSourceSchedule = schedule::Pipeline<
    PointSourceUses,
    schedule::Chain<schedule::Stage<SourceRows<PointSourceUses, PointSourceLayout>, schedule::OnWorkers<0>>>,
    SourceItemUnits>;

using MaskLogitsUses = Decoder<Reads<Upscaled>, Reads<HyperRow>, Reads<ChoiceRecord>, Writes<LowResLogits>>;

struct MaskLogitsLayout {
    static const _Float16 * upscaled(const MaskLogitsUses & a) { return a.read<Upscaled>(); }
    static const float * hyper_row(const MaskLogitsUses & a) { return a.read<HyperRow>(); }
    static const Choice * choice(const MaskLogitsUses & a) { return a.read<ChoiceRecord>(); }
    static float * low_res_logits(const MaskLogitsUses & a) { return a.write<LowResLogits>(); }
};

template <class L, class A>
concept HyperLogitsLayout = requires(const A & a) {
    { L::upscaled(a) } -> std::convertible_to<const _Float16 *>;
    { L::hyper_row(a) } -> std::convertible_to<const float *>;
    { L::choice(a) } -> std::convertible_to<const Choice *>;
    { L::low_res_logits(a) } -> std::convertible_to<float *>;
};

template <class A, HyperLogitsLayout<A> L>
struct MaskLogits {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int item = unit.index;
        const _Float16 * upscaled = L::upscaled(a);
        float * out = L::low_res_logits(a);
        if (item + runtime::kHvxThreads < kLowResPixels / 128) {
            vector::prefetch_to_l2(vector::vectors(upscaled) + static_cast<size_t>(item + runtime::kHvxThreads) * 64,
                                   8192, 8192, 1);
        }
        const Vector<float> hyper = vector::load(L::hyper_row(a));
        const bool absent = !(L::choice(a)->object_score > 0.0f);
        const Mask last_lane = Mask::first_bytes(124);
        alignas(128) float values[32];
        for (int group = item * 4; group < (item + 1) * 4; group++) {
            if (absent) {
                for (int p = 0; p < 32; p++) out[group * 32 + p] = kNoObjectScore;
                continue;
            }
            Vector<float> sums = Vector<float>::zero();
            for (int v = 0; v < 16; v++) {
                const VectorPair<float> pixels = to_float32(vector::vectors(upscaled)[group * 16 + v]);
                sums = select(last_lane, rotate_right_bytes(sums, 4), vector::sum_to_all_lanes(pixels.low() * hyper));
                sums = select(last_lane, rotate_right_bytes(sums, 4), vector::sum_to_all_lanes(pixels.high() * hyper));
            }
            vector::store(values, sums);
            for (int p = 0; p < 32; p++) out[group * 32 + p] = values[p];
        }
    }
};

using MaskLogitsSchedule = schedule::Pipeline<
    MaskLogitsUses,
    schedule::Chain<schedule::Stage<MaskLogits<MaskLogitsUses, MaskLogitsLayout>, schedule::OnWorkers<0>>>,
    PixelGroupUnits>;

using SelfAttentionSchedule = TokenSchedule<kHidden / kHeads, kHidden, TokenKeys, TokenValues>;
using TokenToImageSchedule = TokenSchedule<kHeadDimensions, kInternal, ImageKeys, ImageValues>;
using FirstUpscalingSchedule = UpscalingSchedule<kHidden, 64, kGrid, 1, true>;
using SecondUpscalingSchedule = UpscalingSchedule<64, kFeatS0Channels, kUpscaledGrid, 4, false>;

template <int kLayer, int kPart>
struct LayerPart {
    static const float * floats(const DecoderArguments & a) { return a.layers[kLayer].part<float>(kPart); }
};

template <int kPart>
struct DecoderPart {
    static const float * floats(const DecoderArguments & a) { return a.decoder.part<float>(kPart); }
};

template <int kPart>
struct HeadPart {
    static const float * floats(const DecoderArguments & a) { return a.heads.part<float>(kPart); }
};

struct TokenSetup {
    static runtime::Status run(const Decoder<Writes<TokenRows>, Writes<TokenPositions>> & a) {
        float * tokens = a.write<TokenRows>();
        const int count = make_tokens(a.decoder, a.points, a.labels, a.point_count, tokens);
        memcpy(a.write<TokenPositions>(), tokens, sizeof(float) * count * kHidden);
        return {};
    }
};

struct MaskArrival {
    static runtime::Status run(const DecoderArguments & a) {
        runtime::invalidate_host_input(a.mask, static_cast<size_t>(kImageSize) * kImageSize);
        return {};
    }
};

struct SumTokens {
    static runtime::Status run(const Decoder<Reads<TokenRows>, Reads<TokenPositions>, Writes<TokenSums>> & a) {
        add_rows(a.read<TokenRows>(), a.read<TokenPositions>(), a.write<TokenSums>(), token_count(a));
        return {};
    }
};

struct SelfAttentionInputs {
    static runtime::Status run(
        const Decoder<Reads<TokenQueryRows>, Reads<TokenKeyRows>, Reads<TokenValueRows>, Writes<TokenQueryHalves>,
                      Writes<TokenKeyHalves>, Writes<TokenValueHalves>, Writes<TokenKeys>, Writes<TokenValues>> & a) {
        const int count = token_count(a);
        to_f16_rows(a.read<TokenQueryRows>(), a.write<TokenQueryHalves>(), count * kHidden);
        to_f16_rows(a.read<TokenKeyRows>(), a.write<TokenKeyHalves>(), count * kHidden);
        to_f16_rows(a.read<TokenValueRows>(), a.write<TokenValueHalves>(), count * kHidden);
        token_keys<kHidden / kHeads, kHidden>(a.write<TokenKeyHalves>(), a.write<TokenValueHalves>(), count,
                                              a.write<TokenKeys>(), a.write<TokenValues>());
        return {};
    }
};

struct TokenToImageQueries {
    static runtime::Status run(const Decoder<Reads<TokenQueryRows>, Writes<TokenQueryHalves>> & a) {
        to_f16_rows(a.read<TokenQueryRows>(), a.write<TokenQueryHalves>(), token_count(a) * kInternal);
        return {};
    }
};

struct ImageToTokenInputs {
    static runtime::Status run(const Decoder<Reads<TokenKeyRows>, Reads<TokenValueRows>, Writes<TokenKeyHalves>,
                                             Writes<TokenValueHalves>, Writes<TokenKeys>, Writes<TokenValues>> & a) {
        const int count = token_count(a);
        to_f16_rows(a.read<TokenKeyRows>(), a.write<TokenKeyHalves>(), count * kInternal);
        to_f16_rows(a.read<TokenValueRows>(), a.write<TokenValueHalves>(), count * kInternal);
        token_keys<kHeadDimensions, kInternal>(a.write<TokenKeyHalves>(), a.write<TokenValueHalves>(), count,
                                               a.write<TokenKeys>(), a.write<TokenValues>());
        return {};
    }
};

template <int kWidth>
struct WidenOutputs {
    static runtime::Status run(const Decoder<Reads<TokenOutputHalves>, Writes<AttendedRows>> & a) {
        to_f32_rows(a.read<TokenOutputHalves>(), a.write<AttendedRows>(), token_count(a) * kWidth);
        return {};
    }
};

template <class Gamma, class Beta>
struct NormalizeTokens {
    static runtime::Status run(const Decoder<Updates<TokenRows>> & a) {
        normalize_tokens(a.write<TokenRows>(), token_count(a), Gamma::floats(a), Beta::floats(a));
        return {};
    }
};

struct Choose {
    static runtime::Status run(const Decoder<Reads<TokenRows>, Updates<IouScores>, Reads<ObjectScores>,
                                             Writes<ChosenTokenRow>, Writes<ChoiceRecord>> & a) {
        float * iou = a.write<IouScores>();
        for (int m = 0; m < kMaskTokens; m++) iou[m] = 1.0f / (1.0f + expf(-iou[m]));
        int chosen = 0;
        if (!a.mask_prompt && a.multimask) {
            chosen = 1;
            for (int m = 2; m < kMaskTokens; m++) chosen = iou[m] > iou[chosen] ? m : chosen;
        }
        memcpy(a.write<ChosenTokenRow>(), a.read<TokenRows>() + (2 + chosen) * kHidden, sizeof(float) * kHidden);
        *a.write<ChoiceRecord>() = {chosen, a.read<ObjectScores>()[0]};
        return {};
    }
};

struct MaskAppearance {
    static runtime::Status run(const Decoder<Reads<PromptMask>, Updates<ChoiceRecord>> & a) {
        const uint8_t * mask = a.read<PromptMask>();
        bool appearing = false;
        for (size_t i = 0; i < static_cast<size_t>(kImageSize) * kImageSize && !appearing; i++) appearing = mask[i];
        a.write<ChoiceRecord>()->object_score = appearing ? 10.0f : -10.0f;
        return {};
    }
};

struct AntialiasSetup {
    static runtime::Status run(const Decoder<Writes<AntialiasTable>> & a) {
        antialias_taps(a.write<AntialiasTable>());
        return {};
    }
};

struct HostOutputs {
    static runtime::Status run(
        const Decoder<Reads<PointerRow>, Reads<IouScores>, Reads<ChoiceRecord>, Reads<LowResLogits>> & a) {
        const Choice choice = *a.read<ChoiceRecord>();
        const float * pointer = a.read<PointerRow>();
        const float * no_object = a.heads.part<float>(head_part::kNoObjectPointer);
        const bool present = choice.object_score > 0.0f;
        for (int i = 0; i < kHidden; i++) a.obj_ptr[i] = present ? pointer[i] : no_object[i];
        if (a.mask_prompt) {
            for (int m = 0; m < kMaskTokens; m++) a.ious[m] = 1.0f;
        } else {
            memcpy(a.ious, a.read<IouScores>(), sizeof(float) * kMaskTokens);
        }
        *a.chosen = choice.mask;
        *a.object_score = choice.object_score;
        memcpy(a.low_res, a.read<LowResLogits>(), sizeof(float) * kLowResPixels);
        a.decoded->object_score = choice.object_score;
        return {};
    }
};

template <class M, class X, class Y, int kInputs, int kOutputs, bool kAccumulate = false, bool kRelu = false>
struct LinearOf {
    static MatrixArguments of(const Decoder<Reads<X>, std::conditional_t<kAccumulate, Updates<Y>, Writes<Y>>> & a) {
        return {a.template read<X>(),  M::floats(a),   kInputs,     kOutputs,
                a.template write<Y>(), token_count(a), kAccumulate, kRelu};
    }
};

struct MaskDenseOf {
    static MatrixArguments of(const Decoder<Reads<SecondScaledMask>, Writes<DenseRows>> & a) {
        return {a.read<SecondScaledMask>(),
                a.decoder.part<float>(decoder_part::kMaskScaling3),
                16,
                kHidden,
                a.write<DenseRows>(),
                kTokens,
                false,
                false};
    }
};

template <class M, class X, int kRow, class Y, int kOutputs, bool kRelu>
struct HeadLayerOf {
    static MatrixArguments of(const Decoder<Reads<X>, Writes<Y>> & a) {
        return {a.template read<X>() + kRow * kHidden,
                M::floats(a),
                kHidden,
                kOutputs,
                a.template write<Y>(),
                1,
                false,
                kRelu};
    }
};

struct SelfAttentionOf {
    static TokenArguments of(const Decoder<Reads<TokenQueryHalves>, Writes<TokenOutputHalves>> & a) {
        const int count = token_count(a);
        return {a.read<TokenQueryHalves>(), a.write<TokenOutputHalves>(), count, count, 1};
    }
};

struct TokenToImageOf {
    static TokenArguments of(const Decoder<Reads<TokenQueryHalves>, Writes<TokenOutputHalves>> & a) {
        return {a.read<TokenQueryHalves>(), a.write<TokenOutputHalves>(), token_count(a), kTokens, kKeyBlocks};
    }
};

template <int kLayer>
struct ImageOf {
    static ImageArguments of(const Decoder<Reads<PositionedKeyHalves>, Reads<KeyHalves>, Writes<ImageQueries>> & a) {
        const LayerWeights & layer = a.layers[kLayer];
        return {a.read<PositionedKeyHalves>(), a.read<KeyHalves>(), layer.part<uint8_t>(layer_part::kImageKeyQuery),
                layer.part<uint8_t>(layer_part::kImageValue), a.write<ImageQueries>()};
    }
};

struct FinalImageOf {
    static ImageArguments of(const Decoder<Reads<PositionedKeyHalves>, Reads<KeyHalves>> & a) {
        return {a.read<PositionedKeyHalves>(), a.read<KeyHalves>(), a.decoder.part<uint8_t>(decoder_part::kFinalKey),
                a.decoder.part<uint8_t>(decoder_part::kFinalValue), nullptr};
    }
};

template <int kLayer>
struct ImageToTokenOf {
    static ImageToTokenArguments of(
        const Decoder<Reads<ImageQueries>, Updates<KeyRows>, Writes<KeyHalves>, Writes<PositionedKeyHalves>> & a) {
        const LayerWeights & layer = a.layers[kLayer];
        return {a.read<ImageQueries>(),
                token_count(a),
                layer.part<uint8_t>(layer_part::kImageOutput),
                a.write<KeyRows>(),
                a.write<KeyHalves>(),
                a.write<PositionedKeyHalves>(),
                a.decoder.part<float>(decoder_part::kDensePosition),
                layer.part<float>(layer_part::kNorm4Gamma),
                layer.part<float>(layer_part::kNorm4Beta)};
    }
};

struct FirstUpscalingOf {
    static UpscalingArguments of(const Decoder<Reads<KeyHalves>, Reads<FeatS1>, Writes<FirstUpscaled>> & a) {
        return {a.read<KeyHalves>(),
                a.decoder.part<uint8_t>(decoder_part::kUpscaling1),
                a.read<FeatS1>(),
                a.write<FirstUpscaled>(),
                a.decoder.part<float>(decoder_part::kUpscalingNormGamma),
                a.decoder.part<float>(decoder_part::kUpscalingNormBeta)};
    }
};

struct SecondUpscalingOf {
    static UpscalingArguments of(const Decoder<Reads<FirstUpscaled>, Reads<FeatS0>, Writes<Upscaled>> & a) {
        return {a.read<FirstUpscaled>(),
                a.decoder.part<uint8_t>(decoder_part::kUpscaling2),
                a.read<FeatS0>(),
                a.write<Upscaled>(),
                a.decoder.part<float>(decoder_part::kUpscalingNormGamma),
                a.decoder.part<float>(decoder_part::kUpscalingNormBeta)};
    }
};

struct MaskPrompted {
    static bool usable(const DecoderArguments & a) { return a.mask_prompt; }
};

template <int kMask>
struct ChosenMask {
    static bool usable(const Decoder<Reads<ChoiceRecord>> & a) { return a.read<ChoiceRecord>()->mask == kMask; }
};

template <int kLayer>
using SelfQueryInput = std::conditional_t<kLayer == 0, TokenRows, TokenSums>;

template <int kLayer>
using SelfAttentionEntries = schedule::Sequence<
    std::conditional_t<kLayer == 0, schedule::Sequence<>, schedule::Serial<SumTokens>>,
    schedule::Bound<MatrixSchedule, LinearOf<LayerPart<kLayer, layer_part::kSelfQuery>, SelfQueryInput<kLayer>,
                                             TokenQueryRows, kHidden, kHidden>>,
    schedule::Bound<MatrixSchedule, LinearOf<LayerPart<kLayer, layer_part::kSelfKey>, SelfQueryInput<kLayer>,
                                             TokenKeyRows, kHidden, kHidden>>,
    schedule::Bound<MatrixSchedule,
                    LinearOf<LayerPart<kLayer, layer_part::kSelfValue>, TokenRows, TokenValueRows, kHidden, kHidden>>,
    schedule::Serial<SelfAttentionInputs>, schedule::Serial<Lap<stat::kTokenMicroseconds>>,
    schedule::Bound<SelfAttentionSchedule, SelfAttentionOf>, schedule::Serial<Lap<stat::kAttentionMicroseconds>>,
    schedule::Serial<WidenOutputs<kHidden>>,
    schedule::Bound<MatrixSchedule, LinearOf<LayerPart<kLayer, layer_part::kSelfOutput>, AttendedRows, TokenRows,
                                             kHidden, kHidden, kLayer != 0>>,
    schedule::Serial<
        NormalizeTokens<LayerPart<kLayer, layer_part::kNorm1Gamma>, LayerPart<kLayer, layer_part::kNorm1Beta>>>,
    schedule::Serial<Lap<stat::kTokenMicroseconds>>>;

template <class Query, class Output>
using TokenToImageEntries = schedule::Sequence<
    schedule::Serial<SumTokens>,
    schedule::Bound<MatrixSchedule, LinearOf<Query, TokenSums, TokenQueryRows, kHidden, kInternal>>,
    schedule::Serial<TokenToImageQueries>, schedule::Bound<TokenToImageSchedule, TokenToImageOf>,
    schedule::Serial<WidenOutputs<kInternal>>,
    schedule::Bound<MatrixSchedule, LinearOf<Output, AttendedRows, TokenRows, kInternal, kHidden, true>>>;

template <int kLayer>
using MlpEntries = schedule::Sequence<
    schedule::Serial<
        NormalizeTokens<LayerPart<kLayer, layer_part::kNorm2Gamma>, LayerPart<kLayer, layer_part::kNorm2Beta>>>,
    schedule::Bound<MatrixSchedule, LinearOf<LayerPart<kLayer, layer_part::kFc1>, TokenRows, HiddenRows, kHidden,
                                             kMlpHidden, false, true>>,
    schedule::Bound<MatrixSchedule,
                    LinearOf<LayerPart<kLayer, layer_part::kFc2>, HiddenRows, TokenRows, kMlpHidden, kHidden, true>>,
    schedule::Serial<
        NormalizeTokens<LayerPart<kLayer, layer_part::kNorm3Gamma>, LayerPart<kLayer, layer_part::kNorm3Beta>>>,
    schedule::Serial<Lap<stat::kTokenMicroseconds>>>;

template <int kLayer>
using ImageToTokenEntries = schedule::Sequence<
    schedule::Serial<SumTokens>,
    schedule::Bound<MatrixSchedule,
                    LinearOf<LayerPart<kLayer, layer_part::kTokenKey>, TokenSums, TokenKeyRows, kHidden, kInternal>>,
    schedule::Bound<MatrixSchedule, LinearOf<LayerPart<kLayer, layer_part::kTokenValue>, TokenRows, TokenValueRows,
                                             kHidden, kInternal>>,
    schedule::Serial<ImageToTokenInputs>, schedule::Serial<Lap<stat::kTokenMicroseconds>>,
    schedule::Bound<ImageToTokenSchedule, ImageToTokenOf<kLayer>>, schedule::Serial<Lap<stat::kAttentionMicroseconds>>>;

template <int kLayer>
using LayerEntries = schedule::Sequence<
    SelfAttentionEntries<kLayer>, schedule::Bound<ImageSchedule<true>, ImageOf<kLayer>>,
    schedule::Serial<Lap<stat::kImageMicroseconds>>,
    TokenToImageEntries<LayerPart<kLayer, layer_part::kTokenQuery>, LayerPart<kLayer, layer_part::kTokenOutput>>,
    MlpEntries<kLayer>, ImageToTokenEntries<kLayer>>;

template <int... kLayer>
schedule::Sequence<LayerEntries<kLayer>...> layer_entries(std::integer_sequence<int, kLayer...>);

using FinalEntries = schedule::Sequence<
    schedule::Bound<ImageSchedule<false>, FinalImageOf>, schedule::Serial<Lap<stat::kImageMicroseconds>>,
    TokenToImageEntries<DecoderPart<decoder_part::kFinalQuery>, DecoderPart<decoder_part::kFinalOutput>>,
    schedule::Serial<
        NormalizeTokens<DecoderPart<decoder_part::kFinalNormGamma>, DecoderPart<decoder_part::kFinalNormBeta>>>,
    schedule::Serial<Lap<stat::kTokenMicroseconds>>>;

template <int kFirstPart, class X, int kRow, class Y, int kOutputs>
using HeadEntries = schedule::Sequence<
    schedule::Bound<MatrixSchedule, HeadLayerOf<HeadPart<kFirstPart>, X, kRow, HeadHiddenRow<0>, kHidden, true>>,
    schedule::Bound<MatrixSchedule,
                    HeadLayerOf<HeadPart<kFirstPart + 1>, HeadHiddenRow<0>, 0, HeadHiddenRow<1>, kHidden, true>>,
    schedule::Bound<MatrixSchedule, HeadLayerOf<HeadPart<kFirstPart + 2>, HeadHiddenRow<1>, 0, Y, kOutputs, false>>>;

template <int kMask>
using HyperHead = HeadEntries<head_part::kHypernetwork + 3 * kMask, ChosenTokenRow, 0, HyperRow, 32>;

template <int kMask>
struct HyperChoice {
    using Type = schedule::Either<ChosenMask<kMask>, HyperHead<kMask>, typename HyperChoice<kMask + 1>::Type>;
};

template <>
struct HyperChoice<kMaskTokens - 1> {
    using Type = HyperHead<kMaskTokens - 1>;
};

using MaskSourceEntries =
    schedule::Sequence<schedule::Serial<MaskArrival>, DownsampleSchedule, FirstScalingSchedule, SecondScalingSchedule,
                       schedule::Bound<MatrixSchedule, MaskDenseOf>, MaskSourceSchedule>;

using MaskHeadEntries =
    schedule::Sequence<schedule::Serial<MaskAppearance>, schedule::Serial<AntialiasSetup>, AntialiasRowsSchedule,
                       AntialiasColumnsSchedule, schedule::Serial<Lap<stat::kHeadsMicroseconds>>>;

using PointHeadEntries = schedule::Sequence<
    schedule::Serial<Lap<stat::kHeadsMicroseconds>>, schedule::Bound<FirstUpscalingSchedule, FirstUpscalingOf>,
    schedule::Bound<SecondUpscalingSchedule, SecondUpscalingOf>, schedule::Serial<Lap<stat::kUpscalingMicroseconds>>,
    typename HyperChoice<0>::Type, MaskLogitsSchedule, schedule::Serial<Lap<stat::kHeadsMicroseconds>>>;

using DecoderGraph = schedule::Graph<
    DecoderArguments, DecoderLayout,
    schedule::Sequence<
        schedule::Serial<TokenSetup>, schedule::Either<MaskPrompted, MaskSourceEntries, PointSourceSchedule>,
        schedule::Serial<Lap<stat::kPromptMicroseconds>>,
        decltype(layer_entries(std::make_integer_sequence<int, kDecoderLayers>{})), FinalEntries,
        HeadEntries<head_part::kIouHead, TokenRows, 1, IouScores, 32>,
        HeadEntries<head_part::kScoreHead, TokenRows, 0, ObjectScores, 32>, schedule::Serial<Choose>,
        HeadEntries<head_part::kPointerProjection, ChosenTokenRow, 0, PointerRow, kHidden>,
        schedule::Either<MaskPrompted, MaskHeadEntries, PointHeadEntries>, schedule::Serial<HostOutputs>>>;

}

runtime::Status run_mask_decoder(runtime::Session & session, const MaskDecoderArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    FrameFeatures * features = frame_features(session);
    Conditioned * conditioned = conditioned_embedding(session);
    Decoded * decoded = decoded_mask(session);
    if (features == nullptr || conditioned == nullptr || decoded == nullptr) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    const bool mask_prompt = a.prompt == DecoderPrompt::kMask;
    if (!features->valid || (mask_prompt ? a.mask == nullptr : !conditioned->valid) || a.point_count < 0 ||
        a.point_count > kMaximumPoints || (mask_prompt && a.point_count != 0)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    for (int p = 0; p < a.point_count; p++) {
        if (a.labels[p] < -1 || a.labels[p] > 3) return std::unexpected(runtime::Error::kBadParameter);
    }

    LayerWeights layers[kDecoderLayers];
    for (int l = 0; l < kDecoderLayers; l++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.references + l * kLayerReferences);
        if (!layer) return std::unexpected(layer.error());
        layers[l] = *layer;
    }
    const int32_t * own_references = a.references + kDecoderLayers * kLayerReferences;
    const runtime::Result<LayerWeights> decoder = layer_in_model(session, own_references);
    const runtime::Result<LayerWeights> heads = layer_in_model(session, own_references + kDecoderReferences);
    if (!decoder) return std::unexpected(decoder.error());
    if (!heads) return std::unexpected(heads.error());
    if (!decoded->low_res && !runtime::allocate(decoded->low_res, kLowResPixels)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    decoded->valid = false;

    runtime::StageTimer timer(a.statistics);
    const DecoderArguments arguments{{&timer},    layers,    *decoder, *heads,   features,       conditioned,
                                     decoded,     a.mask,    a.points, a.labels, a.point_count,  mask_prompt,
                                     a.multimask, a.low_res, a.ious,   a.chosen, a.object_score, a.obj_ptr};
    const runtime::Status status = DecoderGraph::run(use, arguments);
    if (!status) return status;
    decoded->valid = true;
    call_timer.lap(stat::kTotalMicroseconds);
    return {};
}

}
