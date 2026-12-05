#include "dsp/models/cosmos3_edge/cosmos3_edge.h"
#include "dsp/tile/attention.h"

#include <atomic>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/gemm_w8a8.h"
#include "dsp/kernels/gemv.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/primitives/gemm_w8a8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::cosmos3_edge {
namespace {

namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
namespace activations = primitives::activations;
namespace gemv = kernels::gemv;
namespace gemm_w8a8 = primitives::gemm_w8a8;
namespace int8 = tile::int8;
namespace vt = vision_transformer;
namespace w8a8 = kernels::gemm_w8a8;
namespace layer_part = protocol::cosmos3_edge::llm_layer_part;
namespace q4_part = protocol::cosmos3_edge::llm_layer_4bit_part;
namespace tail_part = protocol::cosmos3_edge::vision_tail_part;
namespace vision_part = protocol::cosmos3_edge::vision_layer_part;
namespace head_reference = protocol::cosmos3_edge::llm_head_reference;
namespace block_stat = protocol::block_stat;
namespace decode_stat = protocol::cosmos3_edge::llm_decode_stat;
namespace prefill_stat = protocol::cosmos3_edge::llm_prefill_stat;
namespace vision_stat = protocol::cosmos3_edge::vision_stat;
using protocol::cosmos3_edge::kLlmHidden;
using protocol::cosmos3_edge::kLlmLayer4BitReferences;
using protocol::cosmos3_edge::kLlmLayerReferences;
using protocol::cosmos3_edge::kRopeValuesPerToken;
using protocol::cosmos3_edge::kVisionHidden;
using protocol::cosmos3_edge::kVisionLayerReferences;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;
using Words = fp16::Words;

constexpr int kQueryHeads = 16;
constexpr int kKvHeads = 8;
constexpr int kHeadDimensions = 128;
constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kQueryWidth = kQueryHeads * kHeadDimensions;
constexpr int kKvWidth = kKvHeads * kHeadDimensions;
constexpr int kQkvColumns = kQueryWidth + 2 * kKvWidth;
constexpr int kLlmMlpHidden = 9216;
constexpr int kMaximumKeyBlocks = 128;
constexpr int kMaximumKvCacheLayers = 64;
constexpr int kMaximumLayers = 64;

constexpr int kVisionHeads = 16;
constexpr int kVisionHeadDimensions = 72;
constexpr int kVisionHeadTiles = 3;
constexpr int kVisionMlpHidden = 4320;
constexpr int kMaximumImages = 64;
constexpr int kGroupPatches = 2048;
constexpr int kBatchPatches = 5 * kGroupPatches;
constexpr int kGroupRows = 2112;
constexpr int kVisionKeyBlocks = 64;
constexpr int kPatchWidth = 1152;
constexpr int kTokenWidth = 4 * kPatchWidth;
constexpr int kProjectorHidden = 11520;
constexpr int kOutputWidth = 2048;
constexpr int kProjectorRows = kGroupPatches / 4;

constexpr int kPlannedTokens = 1024;
constexpr int kPlannedLayers = 28;
constexpr int kPlannedDecodeChunks = 3;
constexpr int kPlannedColumns = 131072;
constexpr int kPlannedVisionLayers = 27;
constexpr int kPlannedBatchRows = 9600;
constexpr int kPlannedGroups = 8;
constexpr int kPlannedGroupRows = 1216;

static_assert(kBatchPatches <= vt::kMlpChunkTokens);
static_assert(kLlmHidden % 128 == 0 && kQueryWidth % 128 == 0 && kLlmMlpHidden % 128 == 0 &&
              kLlmMlpHidden <= gemv::kMaximumK && kQkvColumns % 32 == 0);

constexpr int row_blocks_of(int rows) {
    return (rows + 63) / 64;
}

constexpr int key_blocks_of(int tokens) {
    return (tokens + 31) / 32;
}

struct RmsNorm {
    const float * gamma;
    float epsilon;
    template <int kK>
    void apply(const Vector<float> * const (&rows)[4], Vector<_Float16> * const (&out)[4]) const {
        tile::rms_norm_quad<kK / 32>(rows, vector::vectors(gamma), epsilon, out);
    }
};

struct LayerNorm {
    const float * gamma;
    const float * beta;
    float epsilon;
    template <int kK>
    void apply(const Vector<float> * const (&rows)[4], Vector<_Float16> * const (&out)[4]) const {
        tile::layer_norm_quad<kK / 32>(rows, vector::vectors(gamma), vector::vectors(beta), epsilon, out);
    }
};

template <int kK, class Norm>
struct NormArguments {
    const float * x;
    const int * rows;
    int count;
    Norm norm;
    int first_block;
    int blocks;
    float * row_scales;
};

template <int kKValue, class Norm>
struct NormLayout {
    static constexpr int kK = kKValue;
    static const float * x(const NormArguments<kKValue, Norm> & a) { return a.x; }
    static const int * rows(const NormArguments<kKValue, Norm> & a) { return a.rows; }
    static int count(const NormArguments<kKValue, Norm> & a) { return a.count; }
    static const Norm & norm(const NormArguments<kKValue, Norm> & a) { return a.norm; }
    static int first_block(const NormArguments<kKValue, Norm> & a) { return a.first_block; }
    static float * row_scales(const NormArguments<kKValue, Norm> & a) { return a.row_scales; }
};

template <class L, class A>
concept RowNormLayout =
    requires(const A & a, const Vector<float> * const (&inputs)[4], Vector<_Float16> * const (&outputs)[4]) {
        { L::kK } -> std::convertible_to<int>;
        { L::x(a) } -> std::convertible_to<const float *>;
        { L::rows(a) } -> std::convertible_to<const int *>;
        { L::count(a) } -> std::convertible_to<int>;
        L::norm(a).template apply<L::kK>(inputs, outputs);
        { L::first_block(a) } -> std::convertible_to<int>;
        { L::row_scales(a) } -> std::convertible_to<float *>;
    };

template <class A, RowNormLayout<A> L, class Tiles>
struct NormTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr size_t kQuadBytes = static_cast<size_t>(4) * L::kK * sizeof(float);
    static constexpr size_t kSlotBytes = kQuadBytes + kQuadBytes / 2;

    struct QuadSlots : schedule::LaneSlots<kSlotBytes, schedule::kLaneSlots> {};

    static int row_of(const A & a, int r) {
        if (r >= L::count(a)) return -1;
        return L::rows(a) != nullptr ? L::rows(a)[r] : r;
    }

    static void run(const A & a, schedule::Unit unit, schedule::HeldOut<Tiles> chunk_tiles,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<QuadSlots> slots) {
        schedule::Lane lane(*lane_ring.data, slots, runtime::DmaBypass::kDestination);
        runtime::DmaRing & ring = lane.ring();
        Vector<uint8_t> * tiles = chunk_tiles.data + static_cast<size_t>(unit.index) * (L::kK / 32) * int8::kVectors;
        const int block = L::first_block(a) + unit.index;
        int pushed[16];
        const auto push = [&](int quad) {
            pushed[quad] = 0;
            for (int r = 0; r < 4; r++) {
                const int row = row_of(a, 64 * block + 4 * quad + r);
                if (row < 0) continue;
                ring.push_contiguous(lane.slot(quad) + static_cast<size_t>(r) * L::kK * sizeof(float),
                                     L::x(a) + static_cast<size_t>(row) * L::kK, L::kK * sizeof(float));
                pushed[quad]++;
            }
        };
        for (int quad = 0; quad < QuadSlots::kSlots - 1; quad++) push(quad);
        for (int quad = 0; quad < 16; quad++) {
            if (quad + QuadSlots::kSlots - 1 < 16) push(quad + QuadSlots::kSlots - 1);
            for (int i = 0; i < pushed[quad]; i++) ring.pop();
            const int first = 64 * block + 4 * quad;
            const Vector<float> * inputs[4];
            Vector<_Float16> * outputs[4];
            const Vector<_Float16> * quad_rows[4];
            auto * halves = reinterpret_cast<Vector<_Float16> *>(lane.slot(quad) + kQuadBytes);
            for (int r = 0; r < 4; r++) {
                outputs[r] = halves + r * (L::kK / 64);
                quad_rows[r] = outputs[r];
                inputs[r] =
                    vector::vectors(reinterpret_cast<const float *>(lane.slot(quad)) + static_cast<size_t>(r) * L::kK);
            }
            if (pushed[quad] > 0) L::norm(a).template apply<L::kK>(inputs, outputs);
            float scales[4];
            int8::quantize_quad<L::kK>(quad_rows, pushed[quad], tiles + quad, scales);
            for (int r = 0; r < 4; r++) L::row_scales(a)[first + r] = scales[r];
        }
    }
};

struct NormUnits {
    template <int kK, class Norm>
    static int units(const NormArguments<kK, Norm> & a) {
        return a.blocks;
    }
};

template <int kK, class Norm, class Tiles>
using NormSchedule =
    schedule::Pipeline<NormArguments<kK, Norm>,
                       schedule::Chain<schedule::Stage<NormTiles<NormArguments<kK, Norm>, NormLayout<kK, Norm>, Tiles>,
                                                       schedule::OnWorkers<0>>>,
                       NormUnits>;

struct Handover {
    _Float16 * values;
    uint16_t * maxima;
    int blocks;
    int groups;
    int rows;
};

struct HandoverInput {
    const _Float16 * values;
    const uint16_t * maxima;
    int blocks;
    int groups;
    int rows;
};

constexpr int kHandoverRanges = 8;

constexpr int kHandoverPieceBlocks = 8;
constexpr size_t kHandoverPieceBytes = static_cast<size_t>(kHandoverPieceBlocks) * 32 * 64 * sizeof(_Float16);

struct HandoverSlots : schedule::LaneSlots<kHandoverPieceBytes, schedule::kLaneSlots> {};

void handover_tiles(const HandoverInput & h, int rows, int row_block, int first, int end, uint8_t * tiles,
                    float * row_scales, runtime::DmaRing & lane_ring, uint8_t * slots) {
    Vector<int16_t> maximum = Vector<int16_t>::zero();
    for (int g = 0; g < h.groups; g++) {
        maximum = max(maximum, vector::load(reinterpret_cast<const int16_t *>(h.maxima) +
                                            static_cast<size_t>(g) * h.rows + 64 * row_block));
    }
    alignas(128) uint16_t bits[64];
    vector::store(bits, vector::reinterpret<uint16_t>(maximum));
    uint32_t inverse[64];
    for (int r = 0; r < 64; r++) {
        const bool valid = 64 * row_block + r < rows;
        const vector::Int8Scale scale = valid ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
        inverse[r] = scale.inverse_bits;
        if (row_scales != nullptr) row_scales[64 * row_block + r] = scale.scale;
    }

    schedule::Lane lane(lane_ring, schedule::Local<HandoverSlots>{slots}, runtime::DmaBypass::kDestination);
    runtime::DmaRing & ring = lane.ring();
    const _Float16 * values = h.values + (static_cast<size_t>(row_block) * h.blocks + first) * 32 * 64;
    const int pieces = (end - first + kHandoverPieceBlocks - 1) / kHandoverPieceBlocks;
    const auto blocks_of = [&](int piece) {
        const int left = end - first - piece * kHandoverPieceBlocks;
        return left < kHandoverPieceBlocks ? left : kHandoverPieceBlocks;
    };
    const auto push = [&](int piece) {
        ring.push_contiguous(lane.slot(piece), values + static_cast<size_t>(piece) * kHandoverPieceBlocks * 32 * 64,
                             static_cast<uint32_t>(blocks_of(piece)) * 32 * 64 * sizeof(_Float16));
    };
    for (int piece = 0; piece < HandoverSlots::kSlots - 1 && piece < pieces; piece++) push(piece);
    for (int piece = 0; piece < pieces; piece++) {
        if (piece + HandoverSlots::kSlots - 1 < pieces) push(piece + HandoverSlots::kSlots - 1);
        ring.pop();
        const Vector<_Float16> * pairs = vector::vectors(reinterpret_cast<const _Float16 *>(lane.slot(piece)));
        Vector<uint8_t> * line =
            vector::vectors(tiles + static_cast<size_t>(first + piece * kHandoverPieceBlocks) * int8::kBytes);
        for (int b = 0; b < blocks_of(piece); b++) {
#pragma clang loop unroll(full)
            for (int quad = 0; quad < 16; quad++) {
                line[b * int8::kVectors + quad] =
                    int8::hidden_line(pairs[32 * b + 2 * quad], pairs[32 * b + 2 * quad + 1],
                                      int8::pair_inverse(inverse[4 * quad], inverse[4 * quad + 1]),
                                      int8::pair_inverse(inverse[4 * quad + 2], inverse[4 * quad + 3]));
            }
        }
    }
}

struct HandoverArguments {
    HandoverInput input;
    int first_row_block;
    int row_blocks;
    int rows;
    float * row_scales;
};

struct HandoverLayout {
    static const HandoverInput & input(const HandoverArguments & a) { return a.input; }
    static int first_row_block(const HandoverArguments & a) { return a.first_row_block; }
    static int rows(const HandoverArguments & a) { return a.rows; }
    static float * row_scales(const HandoverArguments & a) { return a.row_scales; }
};

template <class L, class A>
concept HandoverRowsLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const HandoverInput &>;
    { L::first_row_block(a) } -> std::convertible_to<int>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
};

template <class A, HandoverRowsLayout<A> L, class Tiles>
struct HandoverTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::HeldOut<Tiles> chunk_tiles,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<HandoverSlots> slots) {
        const HandoverInput & h = L::input(a);
        const int block = unit.index / kHandoverRanges;
        const int range = unit.index % kHandoverRanges;
        handover_tiles(
            h, L::rows(a), L::first_row_block(a) + block, range * h.blocks / kHandoverRanges,
            (range + 1) * h.blocks / kHandoverRanges,
            reinterpret_cast<uint8_t *>(chunk_tiles.data) + static_cast<size_t>(block) * h.blocks * int8::kBytes,
            range == 0 ? L::row_scales(a) : nullptr, *lane_ring.data, slots.data);
    }
};

struct HandoverUnits {
    static int units(const HandoverArguments & a) { return a.row_blocks * kHandoverRanges; }
};

template <class Tiles>
using HandoverSchedule = schedule::Pipeline<
    HandoverArguments,
    schedule::Chain<schedule::Stage<HandoverTiles<HandoverArguments, HandoverLayout, Tiles>, schedule::OnWorkers<0>>>,
    HandoverUnits>;

enum class Activation : uint8_t { kReluSquared, kGelu };

template <class L, class A>
concept HiddenLayout = gemm_w8a8::ChunkLayout<L, A> && requires(const A & a) {
    { L::handover(a) } -> std::convertible_to<const Handover &>;
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::smoothing(a) } -> std::convertible_to<const float *>;
};

template <class L, Activation kActivation>
struct WriteHidden {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <class A, int kParts>
        requires HiddenLayout<L, A>
    static void write(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                      schedule::In<gemm_w8a8::StreamSums<L>> in, const _Float16 * table) {
        const Handover & h = L::handover(a);
        const int block = gemm_w8a8::stream_row_block<L>(a, unit.index);
        const int column_block = gemm_w8a8::stream_column_block<L>(a, unit.index);
        const int column = 32 * column_block;
        uint16_t * maxima = h.maxima + static_cast<size_t>(column_block / L::kGroup) * h.rows + 64 * block;
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        Vector<int16_t> part_maxima = Vector<int16_t>::zero();
        auto * sums = const_cast<Vector<uint8_t> *>(in.data);
        Vector<_Float16> * out =
            vector::vectors(h.values + (static_cast<size_t>(block) * h.blocks + column_block) * 32 * 64);
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        for (int quad = first_quad; quad < end_quad; quad++) {
            const float * row_scales = L::row_scales(a) + 64 * block + 4 * quad;
            Vector<int16_t> pair_maxima[2] = {Vector<int16_t>::zero(), Vector<int16_t>::zero()};
            if constexpr (kActivation == Activation::kGelu) {
                constexpr int kFull = L::kGroup / 4 * 4;
#pragma clang loop unroll(full)
                for (int first = 0; first < kFull; first += 4) {
                    int8::gelu_lines<4>(sums + static_cast<size_t>(first) * int8::kSumVectors, quad, row_scales,
                                        L::column_scales(a) + column + 32 * first, L::bias(a) + column + 32 * first,
                                        table);
                }
                if constexpr (kFull < L::kGroup) {
                    int8::gelu_lines<L::kGroup - kFull>(sums + static_cast<size_t>(kFull) * int8::kSumVectors, quad,
                                                        row_scales, L::column_scales(a) + column + 32 * kFull,
                                                        L::bias(a) + column + 32 * kFull, table);
                }
#pragma clang loop unroll(full)
                for (int b = 0; b < L::kGroup; b++) {
                    const Vector<float> s = vector::load(L::smoothing(a) + column + 32 * b);
                    const Vector<_Float16> smoothing = to_float16_interleaved(s, s);
#pragma clang loop unroll(full)
                    for (int pair = 0; pair < 2; pair++) {
                        const Vector<_Float16> y =
                            int8::gelu_pair(sums + static_cast<size_t>(b) * int8::kSumVectors, quad, pair, smoothing);
                        pair_maxima[pair] = max(pair_maxima[pair], vector::reinterpret<int16_t>(y) & magnitude);
                        out[b * 32 + 2 * quad + pair] = y;
                    }
                }
            } else {
#pragma clang loop unroll(full)
                for (int b = 0; b < L::kGroup; b++) {
                    Vector<float> v[4];
                    int8::quad_values(sums + static_cast<size_t>(b) * int8::kSumVectors, quad, row_scales,
                                      vector::load(L::column_scales(a) + column + 32 * b), Vector<float>::zero(), v);
                    const Vector<float> s = vector::load(L::smoothing(a) + column + 32 * b);
#pragma clang loop unroll(full)
                    for (int row = 0; row < 4; row++) {
                        const Vector<float> positive = max(v[row], Vector<float>::zero());
                        v[row] = positive * positive * s;
                    }
#pragma clang loop unroll(full)
                    for (int pair = 0; pair < 2; pair++) {
                        const Vector<_Float16> y = to_float16_interleaved(v[2 * pair], v[2 * pair + 1]);
                        pair_maxima[pair] = max(pair_maxima[pair], vector::reinterpret<int16_t>(y) & magnitude);
                        out[b * 32 + 2 * quad + pair] = y;
                    }
                }
            }
            const int shift = 8 * quad;
            part_maxima = select(
                vector::and_not(vector::Mask::first_bytes_up_to_128(shift + 8), vector::Mask::first_bytes(shift)),
                rotate_right_bytes(int8::pair_magnitudes(pair_maxima), 128 - shift), part_maxima);
        }
        vector::store_masked(maxima,
                             vector::and_not(vector::Mask::first_bytes_up_to_128(8 * end_quad),
                                             vector::Mask::first_bytes(8 * first_quad)),
                             part_maxima);
    }
};

struct GemmArguments {
    float * row_scales;
    int rows;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    float * out;
    int stride;
    Handover handover;
    const float * smoothing;
};

template <int kKValue, int kNValue, int kGroupValue, int kSliceBlocksValue, int kChunkBlocksValue>
struct Gemm {
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    static constexpr int kGroup = kGroupValue;
    static constexpr int kSliceBlocks = kSliceBlocksValue;
    static constexpr int kChunkBlocks = kChunkBlocksValue;
    static const uint8_t * stream(const GemmArguments & a) { return a.stream; }
    static int rows(const GemmArguments & a) { return a.rows; }
    static const float * row_scales(const GemmArguments & a) { return a.row_scales; }
    static const float * column_scales(const GemmArguments & a) { return a.column_scales; }
    static const float * bias(const GemmArguments & a) { return a.bias; }
    static float * out(const GemmArguments & a) { return a.out; }
    static int out_stride(const GemmArguments & a) { return a.stride; }
    static const Handover & handover(const GemmArguments & a) { return a.handover; }
    static const float * smoothing(const GemmArguments & a) { return a.smoothing; }
};

template <class A, class L>
using Accumulate = gemm_w8a8::StreamWriteRows<A, L, true>;
template <class A, class L>
using Assign = gemm_w8a8::StreamWriteRows<A, L, false>;
template <class A, HiddenLayout<A> L>
struct ReluSquared : WriteHidden<L, Activation::kReluSquared> {
    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<gemm_w8a8::StreamSums<L>> in) {
        WriteHidden<L, Activation::kReluSquared>::write(a, unit, part, in, nullptr);
    }
};

struct ErfGeluTable : schedule::Region<_Float16, vector::kGeluTableEntries> {};

template <class A, HiddenLayout<A> L>
struct Gelu : WriteHidden<L, Activation::kGelu> {
    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<gemm_w8a8::StreamSums<L>> in, schedule::HeldIn<ErfGeluTable> table) {
        WriteHidden<L, Activation::kGelu>::write(a, unit, part, in, table.data);
    }
};

struct QkvArguments {
    float * row_scales;
    int rows;
    const uint8_t * stream;
    const float * column_scales;
    const float * rope;
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
    _Float16 * cache_keys;
    _Float16 * cache_values;
    int cache_capacity;
    int blocks;
};

struct QkvLayout {
    static constexpr int kK = kLlmHidden;
    static constexpr int kN = kQkvColumns;
    static constexpr int kGroup = kHeadTiles;
    static constexpr int kSliceBlocks = 32;
    static constexpr int kChunkBlocks = 24;
    static const uint8_t * stream(const QkvArguments & a) { return a.stream; }
    static float * row_scales(const QkvArguments & a) { return a.row_scales; }
    static int rows(const QkvArguments & a) { return a.rows; }
    static const float * column_scales(const QkvArguments & a) { return a.column_scales; }
    static const float * rope(const QkvArguments & a) { return a.rope; }
    static _Float16 * queries(const QkvArguments & a) { return a.queries; }
    static _Float16 * keys(const QkvArguments & a) { return a.keys; }
    static _Float16 * values(const QkvArguments & a) { return a.values; }
    static _Float16 * cache_keys(const QkvArguments & a) { return a.cache_keys; }
    static _Float16 * cache_values(const QkvArguments & a) { return a.cache_values; }
    static int cache_capacity(const QkvArguments & a) { return a.cache_capacity; }
    static int blocks(const QkvArguments & a) { return a.blocks; }
};

template <class L, class A>
concept QkvOutputLayout = gemm_w8a8::ChunkLayout<L, A> && requires(const A & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::rope(a) } -> std::convertible_to<const float *>;
    { L::queries(a) } -> std::convertible_to<_Float16 *>;
    { L::keys(a) } -> std::convertible_to<_Float16 *>;
    { L::values(a) } -> std::convertible_to<_Float16 *>;
    { L::cache_keys(a) } -> std::convertible_to<_Float16 *>;
    { L::cache_values(a) } -> std::convertible_to<_Float16 *>;
    { L::cache_capacity(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <class A, QkvOutputLayout<A> L>
struct WriteQkv {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<gemm_w8a8::StreamSums<L>> sums);
};

inline void row_pair_lines(const Words (&rows)[32], Vector<_Float16> * first, Vector<_Float16> * second) {
    for (int line = 0; line < 16; line++) {
        const VectorPair<_Float16> lines = fp16::lines_of_rows(vector::reinterpret<_Float16>(rows[2 * line]),
                                                               vector::reinterpret<_Float16>(rows[2 * line + 1]));
        first[line] = lines.low();
        second[line] = lines.high();
    }
}

template <class A, QkvOutputLayout<A> L>
template <int kParts>
void WriteQkv<A, L>::run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                         schedule::In<gemm_w8a8::StreamSums<L>> sums) {
    static_assert(kParts == 4);
    const int block = 2 * gemm_w8a8::stream_row_block<L>(a, unit.index) + part.index / 2;
    if (block >= L::blocks(a)) return;
    const int pair = part.index % 2;
    const int column_block = gemm_w8a8::stream_column_block<L>(a, unit.index);
    const int section = column_block < kQueryWidth / 32 ? 0 : column_block < (kQueryWidth + kKvWidth) / 32 ? 1 : 2;
    const int head =
        (section == 0 ? column_block : column_block - kQueryWidth / 32 - (section - 1) * kKvWidth / 32) / kHeadTiles;
    const int first_block = column_block + 2 * pair;
    Words words[32];
    for (int quad = 0; quad < 8; quad++) {
        const int row = 32 * block + 4 * quad;
        Vector<float> v[2][4];
#pragma clang loop unroll(full)
        for (int t = 0; t < 2; t++) {
            int8::quad_values(sums.data + static_cast<size_t>(2 * pair + t) * int8::kSumVectors,
                              8 * (part.index / 2) + quad, L::row_scales(a) + row,
                              vector::load(L::column_scales(a) + 32 * (first_block + t)), Vector<float>::zero(), v[t]);
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            if (section < 2) {
                const int token = row + i < L::rows(a) ? row + i : L::rows(a) - 1;
                const float * angles = L::rope(a) + static_cast<size_t>(token) * kRopeValuesPerToken + 32 * pair;
                const Vector<float> c = vector::load(angles);
                const Vector<float> s = vector::load(angles + 64);
                const Vector<float> x0 = v[0][i];
                v[0][i] = x0 * c - v[1][i] * s;
                v[1][i] = v[1][i] * c + x0 * s;
            }
            words[4 * quad + i] = vector::reinterpret<uint32_t>(to_float16(v[0][i], v[1][i]));
        }
    }

    const size_t pair_tile = static_cast<size_t>(2 * pair) * fp16::kHalfwords;
    if (section == 0) {
        Vector<_Float16> * tiles = vector::vectors(
            L::queries(a) + (static_cast<size_t>(head) * L::blocks(a) + block) * kHeadTiles * fp16::kHalfwords +
            pair_tile);
        fp16::transpose_rows(words, tiles, tiles + 16);
    } else if (section == 1) {
        Vector<_Float16> * tiles = vector::vectors(
            L::keys(a) + (static_cast<size_t>(head) * L::blocks(a) + block) * kHeadTiles * fp16::kHalfwords +
            pair_tile);
        row_pair_lines(words, tiles, tiles + 16);
        if (L::cache_keys(a) != nullptr) {
            Vector<_Float16> * transposed = vector::vectors(
                L::cache_keys(a) +
                (static_cast<size_t>(head) * L::cache_capacity(a) + block) * kHeadTiles * fp16::kHalfwords + pair_tile);
            fp16::transpose_rows(words, transposed, transposed + 16);
        }
    } else {
        if (L::cache_values(a) != nullptr) {
            Vector<_Float16> * lines = vector::vectors(
                L::cache_values(a) +
                (static_cast<size_t>(head) * L::cache_capacity(a) + block) * kHeadTiles * fp16::kHalfwords + pair_tile);
            row_pair_lines(words, lines, lines + 16);
        }
        const auto value_tile = [&](int t) {
            return vector::vectors(L::values(a) +
                                   ((static_cast<size_t>(head) * kHeadTiles + 2 * pair + t) * L::blocks(a) + block) *
                                       fp16::kHalfwords);
        };
        fp16::transpose_rows(words, value_tile(0), value_tile(1));
    }
}

struct CausalArguments {
    const _Float16 * queries;
    int blocks;
    int tokens;
    int kv_head;
    _Float16 * outputs;
};

struct HeadTiles {
    const _Float16 * keys;
    const _Float16 * values;
    size_t halfwords;
};

inline const Vector<_Float16> * tiles_at(const uint8_t * slot, size_t tiles) {
    return reinterpret_cast<const Vector<_Float16> *>(reinterpret_cast<uintptr_t>(slot) + tiles * fp16::kBytes);
}

template <class A, int A::* kHead>
struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = HeadTiles;
    static int transfers(const Source &, int) { return 2; }
    static schedule::Transfer transfer(const Source & s, int head, int part) {
        const uint32_t bytes = static_cast<uint32_t>(s.halfwords * sizeof(_Float16));
        return {static_cast<size_t>(part) * bytes,
                (part == 0 ? s.keys : s.values) + head * s.halfwords,
                bytes,
                1,
                bytes,
                bytes};
    }
    static int segment(const A & a, int) { return a.*kHead; }
};

struct CausalLayout {
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kMaximumKeyBlocks> {};
    struct Probabilities : fp16::Buffer<kMaximumKeyBlocks + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    using KeyValues = HeadKeyValues<CausalArguments, &CausalArguments::kv_head>;
    static attention::KeySpans spans(const CausalArguments & a, int unit, const uint8_t * slot) {
        const int block = unit % a.blocks;
        const size_t value_tiles = static_cast<size_t>(a.blocks) * kHeadTiles;
        attention::KeySpans k;
        k.count = 1;
        k.scale = 1.0f;
        k.spans[0] = {tiles_at(slot, 0), tiles_at(slot, value_tiles), a.blocks, block + 1, 32 * (block + 1), true};
        return k;
    }
    static float * statistics(const CausalArguments &, int) { return nullptr; }
    static const _Float16 * queries(const CausalArguments & a) { return a.queries; }
    static int blocks(const CausalArguments & a) { return a.blocks; }
    static int tokens(const CausalArguments & a) { return a.tokens; }
    static int kv_head(const CausalArguments & a) { return a.kv_head; }
    static _Float16 * outputs(const CausalArguments & a) { return a.outputs; }
};

using CausalKeyValues = CausalLayout::KeyValues;

template <class L, class A>
concept KvHeadLayout = requires(const A & a) {
    { L::blocks(a) } -> std::convertible_to<int>;
    { L::kv_head(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept CausalQueryLayout = KvHeadLayout<L, A> && requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, CausalQueryLayout<A> L>
    requires attention::Shaped<L>
struct LoadCausalQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const int index = unit.index;
        const int head = 2 * L::kv_head(a) + index / L::blocks(a);
        const Vector<_Float16> * tiles =
            vector::vectors(L::queries(a) + (static_cast<size_t>(head) * L::blocks(a) + index % L::blocks(a)) *
                                                kHeadTiles * fp16::kHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        tile::attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

template <class L, class A>
concept CausalRowsLayout = KvHeadLayout<L, A> && requires(const A & a) {
    { L::tokens(a) } -> std::convertible_to<int>;
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, CausalRowsLayout<A> L>
    requires attention::Shaped<L>
struct WriteCausalRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in) {
        const int index = unit.index;
        const int head = 2 * L::kv_head(a) + index / L::blocks(a);
        const int first = 32 * (index % L::blocks(a));
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            fp16::untranspose_rows(in.data + 32 * half, in.data + 32 * half + 16, rows);
            for (int r = 0; r < 32 && first + r < L::tokens(a); r++) {
                vector::vectors(L::outputs(a) + static_cast<size_t>(first + r) * kQueryWidth +
                                head * kHeadDimensions)[half] = vector::reinterpret<_Float16>(rows[r]);
            }
        }
    }
};

struct CausalUnits {
    static int units(const CausalArguments & a) { return 2 * a.blocks; }
};

using CausalSchedule = schedule::Pipeline<
    CausalArguments,
    schedule::Chain<
        schedule::Stage<LoadCausalQueries<CausalArguments, CausalLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::SpanScores<CausalArguments, CausalLayout>, schedule::OnDriver<0>, schedule::Ring<6>>,
        schedule::Stage<attention::SpanSoftmax<CausalArguments, CausalLayout>, schedule::OnWorkers<1>,
                        schedule::Ring<6>>,
        schedule::Stage<attention::SpanValues<CausalArguments, CausalLayout>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteCausalRows<CausalArguments, CausalLayout>, schedule::OnWorkers<2>>>,
    CausalUnits>;

constexpr int kMlpChunkRows = 1536;

using LlmFc1 = Gemm<kLlmHidden, kLlmMlpHidden, 32, 32, 24>;
using LlmFc2 = Gemm<kLlmMlpHidden, kLlmHidden, 2, 6, 6>;
static_assert(kMlpChunkRows == 64 * LlmFc1::kChunkBlocks && kMlpChunkRows % (64 * LlmFc2::kChunkBlocks) == 0);

constexpr int kMlpGroups = kLlmMlpHidden / (32 * LlmFc1::kGroup);

struct KvCache {
    runtime::HeapArray<_Float16> keys[kMaximumKvCacheLayers];
    runtime::HeapArray<_Float16> values[kMaximumKvCacheLayers];
    int layers;
    int capacity;
    int keys_count;
};

struct LanguageModelGuard {
    std::atomic<int> in_use;
};

struct LanguageModelState {
    KvCache kv_cache;
};

void rotate_head(float * head, const float * rope) {
    Vector<float> * v = vector::vectors(head);
    for (int pair = 0; pair < 2; pair++) {
        const Vector<float> c = vector::load(rope + 32 * pair);
        const Vector<float> s = vector::load(rope + 64 + 32 * pair);
        const Vector<float> x0 = v[2 * pair];
        v[2 * pair] = x0 * c - v[2 * pair + 1] * s;
        v[2 * pair + 1] = v[2 * pair + 1] * c + x0 * s;
    }
}

void append_to_cache(_Float16 * cache_keys, _Float16 * cache_values, int capacity, int position, const float * keys,
                     const float * values) {
    alignas(128) static constexpr int16_t kOddLanes[64] = {
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
        1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
    const int block = position / 32;
    const int key = position % 32;
    const vector::Mask word =
        vector::and_not(vector::Mask::first_bytes_up_to_128(4 * key + 4), vector::Mask::first_bytes(4 * key));
    const vector::Mask odd = vector::load(kOddLanes) > Vector<int16_t>::zero();
    const vector::Mask halfwords = key % 2 != 0 ? odd : !odd;
    for (int head = 0; head < kKvHeads; head++) {
        const size_t first = (static_cast<size_t>(head) * capacity + block) * kHeadTiles * fp16::kHalfwords;
        Vector<_Float16> * transposed = vector::vectors(cache_keys + first);
        Vector<_Float16> * lines = vector::vectors(cache_values + first);
        const Vector<float> * k = vector::vectors(keys + head * kHeadDimensions);
        const Vector<float> * v = vector::vectors(values + head * kHeadDimensions);
        alignas(128) uint32_t pairs[kHeadDimensions / 2];
        vector::vectors(reinterpret_cast<_Float16 *>(pairs))[0] = to_float16(k[0], k[1]);
        vector::vectors(reinterpret_cast<_Float16 *>(pairs))[1] = to_float16(k[2], k[3]);
        for (int p = 0; p < kHeadDimensions / 2; p++) {
            vector::store_masked(transposed + p, word, Vector<uint32_t>::splat(pairs[p]));
        }
        for (int t = 0; t < kHeadTiles; t++) {
            const Vector<_Float16> h = to_float16(v[t], Vector<float>::zero());
            vector::store_masked(lines + 16 * t + key / 2, halfwords, vector::interleave(h, h).low());
        }
    }
}

constexpr int kDecodeChunkBlocks = 32;
constexpr int kDecodeBatch = 8;
constexpr size_t kDecodePieceBytes =
    static_cast<size_t>(kDecodeBatch) * kHeadTiles * fp16::kHalfwords * sizeof(_Float16);
constexpr int kPartialFloats = 160;

struct DecodeAttentionArguments {
    const _Float16 * keys;
    const _Float16 * values;
    int capacity;
    int keys_count;
    int chunks;
    const float * queries;
    float * partials;
};

struct DecodeAttentionLayout {
    static const _Float16 * keys(const DecodeAttentionArguments & a) { return a.keys; }
    static const _Float16 * values(const DecodeAttentionArguments & a) { return a.values; }
    static int capacity(const DecodeAttentionArguments & a) { return a.capacity; }
    static int keys_count(const DecodeAttentionArguments & a) { return a.keys_count; }
    static int chunks(const DecodeAttentionArguments & a) { return a.chunks; }
    static const float * queries(const DecodeAttentionArguments & a) { return a.queries; }
    static float * partials(const DecodeAttentionArguments & a) { return a.partials; }
};

struct DecodeSlots : schedule::LaneSlots<kDecodePieceBytes, schedule::kLaneSlots> {};

struct DecodeScores : schedule::Scratch<Vector<_Float16>, 2 * 16> {};

template <class L, class A>
concept KeyChunksLayout = requires(const A & a) {
    { L::chunks(a) } -> std::convertible_to<int>;
    { L::keys_count(a) } -> std::convertible_to<int>;
};

template <class A, KeyChunksLayout<A> L>
struct DecodePieces {
    const A * a;
    int unit;
    int item = 0;
    int phase = 0;
    int batch = 0;

    int global_item() const { return unit + item * schedule::kLanes; }
    bool done() const { return global_item() >= kKvHeads * L::chunks(*a); }
    int first_block() const { return global_item() % L::chunks(*a) * kDecodeChunkBlocks; }
    int blocks() const {
        const int left = (L::keys_count(*a) + 31) / 32 - first_block();
        return left < kDecodeChunkBlocks ? left : kDecodeChunkBlocks;
    }
    int batches() const { return (blocks() + kDecodeBatch - 1) / kDecodeBatch; }
    int batch_blocks() const {
        return blocks() - kDecodeBatch * batch < kDecodeBatch ? blocks() - kDecodeBatch * batch : kDecodeBatch;
    }
    void next() {
        if (++batch < batches()) return;
        batch = 0;
        if (++phase < 2) return;
        phase = 0;
        item++;
    }
};

template <class L, class A>
concept DecodeLayout = KeyChunksLayout<L, A> && requires(const A & a) {
    { L::keys(a) } -> std::convertible_to<const _Float16 *>;
    { L::values(a) } -> std::convertible_to<const _Float16 *>;
    { L::capacity(a) } -> std::convertible_to<int>;
    { L::queries(a) } -> std::convertible_to<const float *>;
    { L::partials(a) } -> std::convertible_to<float *>;
};

template <class A, DecodeLayout<A> L>
struct DecodeItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlockVectors = kHeadTiles * 16;

    static void run(const A & a, schedule::Unit unit, schedule::Local<DecodeScores> scratch,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<DecodeSlots> slots) {
        schedule::Lane lane(*lane_ring.data, slots, runtime::DmaBypass::kBoth);
        runtime::DmaRing & ring = lane.ring();
        const int newest = (L::keys_count(a) - 1) / 32;
        DecodePieces<A, L> fetched{&a, unit.index};
        int pushed = 0;
        const auto push = [&]() {
            const int first = fetched.first_block() + kDecodeBatch * fetched.batch;
            const int count = fetched.batch_blocks();
            const _Float16 * source =
                (fetched.phase == 0 ? L::keys(a) : L::values(a)) +
                (static_cast<size_t>(fetched.global_item() / L::chunks(a)) * L::capacity(a) + first) * kHeadTiles *
                    fp16::kHalfwords;
            ring.set_bypass(first <= newest && newest < first + count ? runtime::DmaBypass::kDestination
                                                                      : runtime::DmaBypass::kBoth);
            ring.push_contiguous(lane.slot(pushed++), source,
                                 static_cast<uint32_t>(count) * kHeadTiles * fp16::kHalfwords * sizeof(_Float16));
            fetched.next();
        };
        for (int i = 0; i < DecodeSlots::kSlots - 1 && !fetched.done(); i++) push();

        alignas(128) uint32_t pairs[2][kHeadDimensions / 2];
        alignas(128) float statistics[2][2][32];
        Vector<float> out[2][kHeadTiles];
        const Vector<float> scale =
            Vector<float>::splat(1.4426950408889634f / sqrtf(static_cast<float>(kHeadDimensions)));
        int popped = 0;
        for (DecodePieces<A, L> piece{&a, unit.index}; !piece.done(); piece.next()) {
            if (!fetched.done()) push();
            ring.pop();
            const Vector<_Float16> * tiles = reinterpret_cast<const Vector<_Float16> *>(lane.slot(popped++));
            const int kv_head = piece.global_item() / L::chunks(a);
            const int count = piece.batch_blocks();
            if (piece.phase == 0) {
                if (piece.batch == 0) {
                    for (int q = 0; q < 2; q++) {
                        const Vector<float> * query =
                            vector::vectors(L::queries(a) + (2 * kv_head + q) * kHeadDimensions);
                        vector::vectors(reinterpret_cast<_Float16 *>(pairs[q]))[0] = to_float16(query[0], query[1]);
                        vector::vectors(reinterpret_cast<_Float16 *>(pairs[q]))[1] = to_float16(query[2], query[3]);
                    }
                }
                scores(tiles, count, pairs, scale, scratch.data + piece.batch * kDecodeBatch / 2);
                if (piece.batch + 1 == piece.batches()) {
                    softmax(scratch.data, L::keys_count(a) - 32 * piece.first_block(), statistics);
#pragma clang loop unroll(full)
                    for (int t = 0; t < kHeadTiles; t++) out[0][t] = out[1][t] = Vector<float>::zero();
                }
            } else {
                values(tiles, count, scratch.data, piece.batch, out);
                if (piece.batch + 1 == piece.batches()) {
                    for (int q = 0; q < 2; q++) {
                        float * partial =
                            L::partials(a) + (static_cast<size_t>(piece.global_item()) * 2 + q) * kPartialFloats;
                        vector::vectors(partial)[0] =
                            select(vector::Mask::first_bytes(4), vector::load(statistics[q][0]),
                                   rotate_right_bytes(vector::load(statistics[q][1]), 124));
                        const Vector<float> inverse = vector::reciprocal(vector::load(statistics[q][1]));
#pragma clang loop unroll(full)
                        for (int t = 0; t < kHeadTiles; t++) vector::vectors(partial)[1 + t] = out[q][t] * inverse;
                    }
                }
            }
        }
    }

    static void scores(const Vector<_Float16> * tiles, int count, const uint32_t (&pairs)[2][kHeadDimensions / 2],
                       Vector<float> scale, Vector<_Float16> * out) {
        const Vector<_Float16> * lines[kDecodeBatch];
        for (int b = 0; b < kDecodeBatch; b++) lines[b] = tiles + (b < count ? b : count - 1) * kBlockVectors;
        Vector<float> s[2][kDecodeBatch];
#pragma clang loop unroll(full)
        for (int b = 0; b < kDecodeBatch; b++) s[0][b] = s[1][b] = Vector<float>::zero();
        for (int p = 0; p < kHeadDimensions / 2; p++) {
            const Vector<_Float16> w0 = vector::reinterpret<_Float16>(Vector<uint32_t>::splat(pairs[0][p]));
            const Vector<_Float16> w1 = vector::reinterpret<_Float16>(Vector<uint32_t>::splat(pairs[1][p]));
#pragma clang loop unroll(full)
            for (int b = 0; b < kDecodeBatch; b++) {
                const Vector<_Float16> line = lines[b][p];
                s[0][b] = vector::dot_product_accumulate(s[0][b], line, w0);
                s[1][b] = vector::dot_product_accumulate(s[1][b], line, w1);
            }
        }
#pragma clang loop unroll(full)
        for (int b = 0; b < kDecodeBatch; b += 2) {
            out[b / 2] = to_float16(s[0][b] * scale, s[0][b + 1] * scale);
            out[16 + b / 2] = to_float16(s[1][b] * scale, s[1][b + 1] * scale);
        }
    }

    static void softmax(Vector<_Float16> * scores, int keys, float (&statistics)[2][2][32]) {
        keys = keys < 32 * kDecodeChunkBlocks ? keys : 32 * kDecodeChunkBlocks;
        const Vector<_Float16> lowest = Vector<_Float16>::splat_bits(0xFBFF);
        for (int q = 0; q < 2; q++) {
            Vector<_Float16> * v = scores + 16 * q;
            if (keys % 64 != 0) v[keys / 64] = select(vector::Mask::first_bytes(2 * (keys % 64)), v[keys / 64], lowest);
            for (int i = (keys + 63) / 64; i < 16; i++) v[i] = lowest;
            Vector<_Float16> maximum = lowest;
            for (int i = 0; i < 16; i++) maximum = max(maximum, v[i]);
            for (int bytes = 64; bytes >= 2; bytes >>= 1) maximum = max(maximum, rotate_right_bytes(maximum, bytes));
            const Vector<int16_t> offset = round_to_int16(maximum) + Vector<int16_t>::splat(1);
            Vector<float> sums[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                     Vector<float>::zero()};
            tile::attention::softmax_exp2(v, v, 1, to_float16(offset - Vector<int16_t>::splat(26)),
                                          offset - Vector<int16_t>::splat(12), sums);
            vector::store(statistics[q][0], to_float((vector::reinterpret<int32_t>(offset) << 16) >> 16));
            vector::store(statistics[q][1], vector::sum_to_all_lanes((sums[0] + sums[1]) + (sums[2] + sums[3])));
        }
    }

    static void values(const Vector<_Float16> * tiles, int count, const Vector<_Float16> * probabilities, int batch,
                       Vector<float> (&out)[2][kHeadTiles]) {
        for (int block = 0; block < count; block++) {
            const Vector<_Float16> * tile = tiles + block * kBlockVectors;
            const int key_block = kDecodeBatch * batch + block;
            const auto * p0 = reinterpret_cast<const uint32_t *>(probabilities) + 16 * key_block;
            const auto * p1 = reinterpret_cast<const uint32_t *>(probabilities + 16) + 16 * key_block;
            for (int i = 0; i < 16; i++) {
                const Vector<_Float16> w0 = vector::reinterpret<_Float16>(Vector<uint32_t>::splat(p0[i]));
                const Vector<_Float16> w1 = vector::reinterpret<_Float16>(Vector<uint32_t>::splat(p1[i]));
#pragma clang loop unroll(full)
                for (int t = 0; t < kHeadTiles; t++) {
                    const Vector<_Float16> line = tile[16 * t + i];
                    out[0][t] = vector::dot_product_accumulate(out[0][t], line, w0);
                    out[1][t] = vector::dot_product_accumulate(out[1][t], line, w1);
                }
            }
        }
    }
};

struct DecodeUnits {
    static int units(const DecodeAttentionArguments & a) {
        const int items = kKvHeads * a.chunks;
        return items < schedule::kLanes ? items : schedule::kLanes;
    }
};

using DecodeAttentionSchedule =
    schedule::Pipeline<DecodeAttentionArguments,
                       schedule::Chain<schedule::Stage<DecodeItems<DecodeAttentionArguments, DecodeAttentionLayout>,
                                                       schedule::OnWorkers<0>>>,
                       DecodeUnits>;

void merge_chunks(const float * partials, int chunks, _Float16 * outputs) {
    for (int head = 0; head < kQueryHeads; head++) {
        float running = 0.0f;
        float total = 0.0f;
        Vector<float> merged[kHeadTiles];
        for (int chunk = 0; chunk < chunks; chunk++) {
            const float * partial =
                partials + ((static_cast<size_t>(head / 2) * chunks + chunk) * 2 + head % 2) * kPartialFloats;
            const float offset = partial[0];
            const float sum = partial[1];
            if (chunk == 0) {
                for (int t = 0; t < kHeadTiles; t++) merged[t] = vector::vectors(partial)[1 + t];
                running = offset;
                total = sum;
                continue;
            }
            float kept;
            float added;
            tile::attention::merge_part(offset, sum, running, total, kept, added);
            const Vector<float> keep = Vector<float>::splat(kept);
            const Vector<float> add = Vector<float>::splat(added);
            for (int t = 0; t < kHeadTiles; t++) merged[t] = merged[t] * keep + vector::vectors(partial)[1 + t] * add;
        }
        Vector<_Float16> * o = vector::vectors(outputs + head * kHeadDimensions);
        o[0] = to_float16(merged[0], merged[1]);
        o[1] = to_float16(merged[2], merged[3]);
    }
}

struct DecodeWeights {
    LayerWeights weights;
    const uint8_t * blob_4bit;
    const int32_t * offsets_4bit;
};

gemv::CodesArguments layer_gemv(const DecodeWeights & layer, int stream_part, int scales_part, int part_4bit,
                                const gemv::Row & row, const gemv::Output & out, int k, int n, gemv::Codes * codes) {
    if (layer.blob_4bit != nullptr) {
        return {{gemv::Format::kQ4, k, n, layer.blob_4bit + layer.offsets_4bit[part_4bit], nullptr, row, out}, codes};
    }
    return {{gemv::Format::kInt8, k, n, layer.weights.part<uint8_t>(stream_part),
             layer.weights.part<float>(scales_part), row, out},
            codes};
}

gemv::Row normalized(const float * x, const float * gamma) {
    return {gemv::Row::Kind::kNormalized, x, gamma, 1e-5f, nullptr, nullptr};
}

void prefetch_row_parameters(const float * parameters) {
    vector::prefetch_to_l2(parameters, 128, 128, kLlmHidden * 4 / 128);
}

struct BatchPlan {
    int input_patch;
    int patches;
    int first_group;
    int groups;
};

struct GroupPlan {
    int first_image;
    int images;
    int input_patch;
    int first_patch;
    int patches;
    int layout_rows;
};

struct VisionPlan {
    BatchPlan batches[kMaximumImages];
    GroupPlan groups[kMaximumImages];
};

struct GroupTable {
    int patch_of_row[kGroupRows];
    int image_first_rows[kMaximumImages + 1];
    int image_patches[kMaximumImages];
    int16_t unit_images[kGroupRows / 32];
    int16_t unit_blocks[kGroupRows / 32];
};

void fill_group_table(const GroupPlan & group, const int32_t * offsets, GroupTable & table) {
    table.image_first_rows[0] = 0;
    for (int i = 0; i < group.images; i++) {
        const int image = group.first_image + i;
        table.image_patches[i] = offsets[image + 1] - offsets[image];
        table.image_first_rows[i + 1] = table.image_first_rows[i] + (table.image_patches[i] + 31) / 32 * 32;
        for (int row = table.image_first_rows[i]; row < table.image_first_rows[i + 1]; row++) {
            const int index = row - table.image_first_rows[i];
            table.patch_of_row[row] = index < table.image_patches[i] ? offsets[image] - group.input_patch + index : -1;
        }
    }
    int count = 0;
    for (int i = 0; i < group.images; i++) {
        for (int row = table.image_first_rows[i]; row < table.image_first_rows[i + 1]; row += 32) {
            table.unit_images[count] = static_cast<int16_t>(i);
            table.unit_blocks[count++] = static_cast<int16_t>(row / 32);
        }
    }
}

struct VisionQkvArguments {
    float * row_scales;
    int rows;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
};

struct VisionQkvLayout {
    static constexpr int kK = kVisionHidden;
    static constexpr int kN = 3 * kVisionHidden;
    static constexpr int kGroup = 4;
    static constexpr int kSliceBlocks = kVisionHidden / 32;
    static constexpr int kChunkBlocks = kGroupRows / 64;
    static const uint8_t * stream(const VisionQkvArguments & a) { return a.stream; }
    static float * row_scales(const VisionQkvArguments & a) { return a.row_scales; }
    static int rows(const VisionQkvArguments & a) { return a.rows; }
    static const float * column_scales(const VisionQkvArguments & a) { return a.column_scales; }
    static const float * bias(const VisionQkvArguments & a) { return a.bias; }
    static _Float16 * queries(const VisionQkvArguments & a) { return a.queries; }
    static _Float16 * keys(const VisionQkvArguments & a) { return a.keys; }
    static _Float16 * values(const VisionQkvArguments & a) { return a.values; }
};

template <class L, class A>
concept VisionQkvOutputLayout = gemm_w8a8::ChunkLayout<L, A> && requires(const A & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::queries(a) } -> std::convertible_to<_Float16 *>;
    { L::keys(a) } -> std::convertible_to<_Float16 *>;
    { L::values(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, VisionQkvOutputLayout<A> L>
struct WriteVisionQkv {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<gemm_w8a8::StreamSums<L>> sums);
};

template <class A, VisionQkvOutputLayout<A> L>
template <int kParts>
void WriteVisionQkv<A, L>::run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                               schedule::In<gemm_w8a8::StreamSums<L>> sums) {
    static_assert(kParts == 4 && kVisionHeads == 16);
    const int blocks = L::rows(a) / 32;
    const int row_block = gemm_w8a8::stream_row_block<L>(a, unit.index);
    const int column_block = gemm_w8a8::stream_column_block<L>(a, unit.index);
    const int section = column_block / (kVisionHidden / 32);
    const int group = column_block % (kVisionHidden / 32) / 4;
    const auto values = [&](int b, int block, int quad, Vector<float>(&v)[4]) {
        const int column = 32 * (column_block + b);
        int8::quad_values(sums.data + static_cast<size_t>(b) * int8::kSumVectors, 8 * (block % 2) + quad,
                          L::row_scales(a) + 32 * block + 4 * quad, vector::load(L::column_scales(a) + column),
                          vector::load(L::bias(a) + column), v);
    };
    const auto tile = [&](int head, int block, int t) {
        _Float16 * base = section == 0 ? L::queries(a) : section == 1 ? L::keys(a) : L::values(a);
        const size_t index = section == 2 ? (static_cast<size_t>(head) * kVisionHeadTiles + t) * blocks + block
                                          : (static_cast<size_t>(head) * blocks + block) * kVisionHeadTiles + t;
        return vector::vectors(base + index * fp16::kHalfwords);
    };

    if (group < 8) {
        const int head = 2 * group + part.index % 2;
        const int block = 2 * row_block + part.index / 2;
        if (32 * block >= L::rows(a)) return;
        Words rows[32];
        for (int quad = 0; quad < 8; quad++) {
            Vector<float> low[4];
            Vector<float> high[4];
            values(2 * (part.index % 2), block, quad, low);
            values(2 * (part.index % 2) + 1, block, quad, high);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++) rows[4 * quad + i] = vector::reinterpret<uint32_t>(to_float16(low[i], high[i]));
        }
        if (section == 1) {
            row_pair_lines(rows, tile(head, block, 0), tile(head, block, 1));
        } else {
            fp16::transpose_rows(rows, tile(head, block, 0), tile(head, block, 1));
        }
        return;
    }

    const Vector<_Float16> zero = Vector<_Float16>::zero();
    for (int half = 0; half < 2; half++) {
        const int block = 2 * row_block + half;
        if (32 * block >= L::rows(a)) break;
        Words rows[32];
        for (int quad = 0; quad < 8; quad++) {
            Vector<float> v[4];
            values(part.index, block, quad, v);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++) {
                rows[4 * quad + i] = vector::reinterpret<uint32_t>(to_float16(v[i], Vector<float>::zero()));
            }
        }
        if (section == 1) {
            for (int line = 0; line < 16; line++) {
                const Vector<_Float16> pairs = fp16::lines_of_rows(vector::reinterpret<_Float16>(rows[2 * line]),
                                                                   vector::reinterpret<_Float16>(rows[2 * line + 1]))
                                                   .low();
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; k++) {
                    tile(4 * part.index + k, block, 2)[line] =
                        select(vector::Mask::first_bytes(32), rotate_right_bytes(pairs, 32 * k), zero);
                }
            }
        } else {
            Vector<_Float16> lines[16];
            fp16::transpose_rows(rows, lines, nullptr);
            for (int k = 0; k < 4; k++) {
                Vector<_Float16> * t = tile(4 * part.index + k, block, 2);
#pragma clang loop unroll(full)
                for (int line = 0; line < 16; line++) t[line] = line < 4 ? lines[4 * k + line] : zero;
            }
        }
    }
}

struct VisionAttentionArguments {
    const _Float16 * queries;
    _Float16 * outputs;
    const GroupTable * table;
    int layout_rows;
    int first_patch;
    int head;
};

struct VisionAttentionLayout {
    static constexpr int kDTiles = kVisionHeadTiles;
    struct Queries : fp16::Buffer<kVisionHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kVisionKeyBlocks> {};
    struct Probabilities : fp16::Buffer<kVisionKeyBlocks + 1> {};
    struct Outputs : fp16::Buffer<kVisionHeadTiles> {};
    using KeyValues = HeadKeyValues<VisionAttentionArguments, &VisionAttentionArguments::head>;
    static attention::KeySpans spans(const VisionAttentionArguments & a, int unit, const uint8_t * slot) {
        const int image = a.table->unit_images[unit];
        const int first = a.table->image_first_rows[image] / 32;
        const int keys = a.table->image_patches[image];
        const size_t value_tiles = static_cast<size_t>(a.layout_rows / 32) * kVisionHeadTiles;
        attention::KeySpans k;
        k.count = 1;
        k.scale = 1.0f;
        k.spans[0] = {tiles_at(slot, static_cast<size_t>(first) * kVisionHeadTiles),
                      tiles_at(slot, value_tiles + first),
                      a.layout_rows / 32,
                      (keys + 31) / 32,
                      keys,
                      false};
        return k;
    }
    static float * statistics(const VisionAttentionArguments &, int) { return nullptr; }
    static const _Float16 * queries(const VisionAttentionArguments & a) { return a.queries; }
    static _Float16 * outputs(const VisionAttentionArguments & a) { return a.outputs; }
    static const int * patch_of_row(const VisionAttentionArguments & a) { return a.table->patch_of_row; }
    static const int16_t * unit_blocks(const VisionAttentionArguments & a) { return a.table->unit_blocks; }
    static int layout_rows(const VisionAttentionArguments & a) { return a.layout_rows; }
    static int first_patch(const VisionAttentionArguments & a) { return a.first_patch; }
    static int head(const VisionAttentionArguments & a) { return a.head; }
};

using VisionKeyValues = VisionAttentionLayout::KeyValues;

template <class L, class A>
concept VisionHeadLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
    { L::outputs(a) } -> std::convertible_to<_Float16 *>;
    { L::patch_of_row(a) } -> std::convertible_to<const int *>;
    { L::unit_blocks(a) } -> std::convertible_to<const int16_t *>;
    { L::layout_rows(a) } -> std::convertible_to<int>;
    { L::first_patch(a) } -> std::convertible_to<int>;
    { L::head(a) } -> std::convertible_to<int>;
};

template <class A, VisionHeadLayout<A> L>
    requires attention::Shaped<L>
struct LoadVisionQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const int block = L::unit_blocks(a)[unit.index];
        const Vector<_Float16> * tiles =
            vector::vectors(L::queries(a) + (static_cast<size_t>(L::head(a)) * (L::layout_rows(a) / 32) + block) *
                                                kVisionHeadTiles * fp16::kHalfwords);
        for (int v = 0; v < kVisionHeadTiles * 16; v++) out.data[v] = tiles[v];
        tile::attention::write_score_block(out.data + kVisionHeadTiles * 16, kVisionHeadDimensions);
    }
};

template <class A, VisionHeadLayout<A> L>
    requires attention::Shaped<L>
struct WriteVisionRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> in) {
        const int block = L::unit_blocks(a)[unit.index];
        Words low[32];
        Words high[32];
        fp16::untranspose_rows(in.data, in.data + 16, low);
        fp16::untranspose_rows(in.data + 32, nullptr, high);
        const size_t first_byte = static_cast<size_t>(L::head(a)) * kVisionHeadDimensions * sizeof(_Float16);
        const int tail = static_cast<int>((first_byte + 128) % 128);
        const vector::Mask mask =
            vector::and_not(vector::Mask::first_bytes_up_to_128(tail + 16), vector::Mask::first_bytes(tail));
        for (int r = 0; r < 32; r++) {
            const int patch = L::patch_of_row(a)[32 * block + r];
            if (patch < 0) continue;
            uint8_t * row = reinterpret_cast<uint8_t *>(L::outputs(a) +
                                                        static_cast<size_t>(L::first_patch(a) + patch) * kVisionHidden);
            vector::store_unaligned(row + first_byte, low[r]);
            vector::store_masked(row + (first_byte + 128) / 128 * 128, mask, rotate_right_bytes(high[r], 128 - tail));
        }
    }
};

struct VisionBlockUnits {
    static int units(const VisionAttentionArguments & a) { return a.layout_rows / 32; }
};

using VisionAttentionSchedule = schedule::Pipeline<
    VisionAttentionArguments,
    schedule::Chain<
        schedule::Stage<LoadVisionQueries<VisionAttentionArguments, VisionAttentionLayout>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::SpanScores<VisionAttentionArguments, VisionAttentionLayout>, schedule::OnDriver<0>,
                        schedule::Ring<6>>,
        schedule::Stage<attention::SpanSoftmax<VisionAttentionArguments, VisionAttentionLayout>, schedule::OnWorkers<1>,
                        schedule::Ring<6>>,
        schedule::Stage<attention::SpanValues<VisionAttentionArguments, VisionAttentionLayout>, schedule::OnDriver<1>,
                        schedule::Ring<3>>,
        schedule::Stage<WriteVisionRows<VisionAttentionArguments, VisionAttentionLayout>, schedule::OnWorkers<2>>>,
    VisionBlockUnits>;

struct TailNorm {
    const float * post_gamma;
    const float * post_beta;
    const float * merger_gamma;
    const float * merger_beta;
    template <int kK>
    void apply(const Vector<float> * const (&rows)[4], Vector<_Float16> * const (&out)[4]) const {
        static_assert(kK == 4 * kPatchWidth);
        constexpr int kVectors = kPatchWidth / 32;
        for (int r = 0; r < 4; r++) {
            auto * row = const_cast<Vector<float> *>(rows[r]);
            for (int patch = 0; patch < 4; patch++) {
                Vector<float> * values = row + patch * kVectors;
                tile::layer_norm_row<kVectors>(values, values, vector::vectors(post_gamma), vector::vectors(post_beta),
                                               1e-6f);
                tile::layer_norm_row<kVectors>(values, values, vector::vectors(merger_gamma) + patch * kVectors,
                                               vector::vectors(merger_beta) + patch * kVectors, 1e-6f);
            }
            for (int i = 0; i < kK / 64; i++) out[r][i] = to_float16(row[2 * i], row[2 * i + 1]);
        }
    }
};

using TailFc1 = Gemm<kTokenWidth, kProjectorHidden, 8, 8, 8>;
using TailFc2 = Gemm<kProjectorHidden, kOutputWidth, 2, 4, 5>;

constexpr int kProjectorGroups = kProjectorHidden / (32 * TailFc1::kGroup);

struct Timing {
    runtime::StageTimer * timer;
    int32_t * statistics;
};

struct TimerStart {
    static runtime::Status run(const Timing & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const Timing & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

template <int kK, class NormValue, class A>
struct NormMultiply : Timing {
    using Norm = NormValue;
    using Gemm = A;
    NormArguments<kK, NormValue> norm;
    A gemm;
    int row_blocks;
};

template <class A>
struct HandoverMultiply : Timing {
    using Gemm = A;
    HandoverArguments handover;
    A gemm;
    int row_blocks;
};

template <class L, class V>
struct StreamChunks {
    static int count(const V & a) { return w8a8::chunks<L>(a.row_blocks); }
};

template <class L, class V>
struct WeightsFeed {
    static schedule::StreamFeed<w8a8::SliceStream<typename V::Gemm, L>> of(const V & a) {
        return {a.gemm, w8a8::stream_segments<L>(a.row_blocks)};
    }
};

template <class L, class V>
struct NormChunk {
    static NormArguments<L::kK, typename V::Norm> of(const V & a, int chunk) {
        NormArguments<L::kK, typename V::Norm> n = a.norm;
        n.first_block = chunk * L::kChunkBlocks;
        n.blocks = a.row_blocks - n.first_block < L::kChunkBlocks ? a.row_blocks - n.first_block : L::kChunkBlocks;
        return n;
    }
};

template <class L, class V>
struct HandoverChunk {
    static HandoverArguments of(const V & a, int chunk) {
        HandoverArguments h = a.handover;
        h.first_row_block = chunk * L::kChunkBlocks;
        h.row_blocks =
            a.row_blocks - h.first_row_block < L::kChunkBlocks ? a.row_blocks - h.first_row_block : L::kChunkBlocks;
        return h;
    }
};

template <class L, class V>
struct GemmChunk {
    static w8a8::ChunkArguments<typename V::Gemm> of(const V & a, int chunk) {
        return w8a8::chunk_arguments<L>(a.gemm, chunk, a.row_blocks);
    }
};

template <class L, class V, template <class, class> class Write, int kNormStatistic, int kGemmStatistic>
using NormMultiplyEntries = schedule::Sequence<
    schedule::Start<w8a8::SliceStream<typename V::Gemm, L>, WeightsFeed<L, V>>,
    schedule::Repeat<StreamChunks<L, V>,
                     schedule::Bound<NormSchedule<L::kK, typename V::Norm, w8a8::ChunkTiles<L>>, NormChunk<L, V>>,
                     schedule::Serial<Lap<kNormStatistic>>,
                     schedule::Bound<w8a8::StreamSchedule<typename V::Gemm, L, Write>, GemmChunk<L, V>>,
                     schedule::Serial<Lap<kGemmStatistic>>>>;

template <class L, class V, template <class, class> class Write>
using HandoverMultiplyEntries = schedule::Sequence<
    schedule::Start<w8a8::SliceStream<typename V::Gemm, L>, WeightsFeed<L, V>>,
    schedule::Repeat<StreamChunks<L, V>, schedule::Bound<HandoverSchedule<w8a8::ChunkTiles<L>>, HandoverChunk<L, V>>,
                     schedule::Bound<w8a8::StreamSchedule<typename V::Gemm, L, Write>, GemmChunk<L, V>>>>;

struct PrefillValues : Timing {
    int tokens;
    int layer_count;
    const LayerWeights * layers;
    KvCache * cache;
    const float * x;
    const float * rope;
    float * y;
    bool all_rows;
    runtime::StageTimer * layers_timer;
};

template <class... Edges>
using Prefill = schedule::Placed<PrefillValues, Edges...>;

constexpr int mlp_rows_of(int tokens) {
    const int rows = row_blocks_of(tokens) * 64;
    return rows < kMlpChunkRows ? rows : kMlpChunkRows;
}

template <int kHeads>
constexpr size_t head_tile_bytes(int tokens) {
    return static_cast<size_t>(kHeads) * key_blocks_of(tokens) * kHeadTiles * fp16::kBytes;
}

struct Rows : schedule::Tensor<float> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(a.tokens) * kLlmHidden * sizeof(float);
    }
};

struct RopeRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(a.tokens) * kRopeValuesPerToken * sizeof(float);
    }
};

struct RowScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(row_blocks_of(a.tokens) * 64 + 64) * sizeof(float);
    }
};

struct QueryTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) { return head_tile_bytes<kQueryHeads>(a.tokens); }
};

struct KeyTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) { return head_tile_bytes<kKvHeads>(a.tokens); }
};

struct ValueTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) { return head_tile_bytes<kKvHeads>(a.tokens); }
};

struct AttentionRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(a.tokens) * kQueryWidth * sizeof(_Float16);
    }
};

struct MlpHalves : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(mlp_rows_of(a.tokens)) * kLlmMlpHidden * sizeof(_Float16);
    }
};

struct MlpMaxima : schedule::Tensor<uint16_t> {
    static constexpr size_t bytes(const PrefillValues & a) {
        return static_cast<size_t>(mlp_rows_of(a.tokens)) * kMlpGroups * sizeof(uint16_t);
    }
};

struct PrefillLayout {
    static constexpr PrefillValues planned() {
        PrefillValues a{};
        a.tokens = kPlannedTokens;
        a.layer_count = kPlannedLayers;
        return a;
    }
    static constexpr schedule::Slots<CausalKeyValues> slots(const PrefillValues & a, const CausalKeyValues *) {
        return {2, static_cast<size_t>(2) * key_blocks_of(a.tokens) * kHeadTiles * fp16::kBytes};
    }
};

struct PrefillInputs {
    static runtime::Status run(runtime::Session & session, const Prefill<Writes<Rows>, Writes<RopeRows>> & a) {
        const runtime::Status status =
            runtime::copy_memory(session, a.write<Rows>(), a.x, static_cast<size_t>(a.tokens) * kLlmHidden * 4);
        if (!status) return status;
        float * rope = a.write<RopeRows>();
        for (int token = 0; token < a.tokens; token++) {
            Vector<float> * row = vector::vectors(rope + static_cast<size_t>(token) * kRopeValuesPerToken);
            const float * cosines = a.rope + static_cast<size_t>(token) * 64;
            const float * sines = a.rope + static_cast<size_t>(a.tokens + token) * 64;
            row[0] = vector::load_unaligned(cosines);
            row[1] = vector::load_unaligned(cosines + 32);
            row[2] = vector::load_unaligned(sines);
            row[3] = vector::load_unaligned(sines + 32);
        }
        return {};
    }
};

struct LayersStart {
    static runtime::Status run(const PrefillValues & a) {
        *a.layers_timer = runtime::StageTimer(a.statistics);
        return {};
    }
};

struct LayersLap {
    static runtime::Status run(const PrefillValues & a) {
        a.layers_timer->lap(prefill_stat::kLayersMicroseconds);
        return {};
    }
};

struct PrefillOutputs {
    static runtime::Status run(runtime::Session & session, const Prefill<Reads<Rows>> & a) {
        const float * rows = a.read<Rows>();
        return runtime::copy_memory(session, a.y,
                                    a.all_rows ? rows : rows + static_cast<size_t>(a.tokens - 1) * kLlmHidden,
                                    static_cast<size_t>(a.all_rows ? a.tokens : 1) * kLlmHidden * 4);
    }
};

struct Layers {
    static constexpr int count(const PrefillValues & a) { return a.layer_count; }
};

struct LayerValues : PrefillValues {
    LayerWeights layer;
    _Float16 * cache_keys;
    _Float16 * cache_values;
    int cache_capacity;
};

template <class... Edges>
using Layer = schedule::Placed<LayerValues, Edges...>;

struct LayerOf {
    static LayerValues of(const PrefillValues & a, int index) {
        const bool cached = index < a.cache->layers;
        return {a, a.layers[index], cached ? a.cache->keys[index].get() : nullptr,
                cached ? a.cache->values[index].get() : nullptr, a.cache->capacity};
    }
};

using QkvMultiply = NormMultiply<kLlmHidden, RmsNorm, QkvArguments>;

struct QkvOf {
    static QkvMultiply of(const Layer<Reads<Rows>, Reads<RopeRows>, Writes<RowScales>, Writes<QueryTiles>,
                                      Writes<KeyTiles>, Writes<ValueTiles>> & a) {
        const LayerValues & values = a;
        float * row_scales = a.write<RowScales>();
        const QkvArguments qkv{row_scales,
                               values.tokens,
                               values.layer.part<uint8_t>(layer_part::kQkvWeights),
                               values.layer.part<float>(layer_part::kQkvScales),
                               a.read<RopeRows>(),
                               a.write<QueryTiles>(),
                               a.write<KeyTiles>(),
                               a.write<ValueTiles>(),
                               values.cache_keys,
                               values.cache_values,
                               values.cache_capacity,
                               key_blocks_of(values.tokens)};
        return {{values.timer, values.statistics},
                {a.read<Rows>(), nullptr, values.tokens,
                 RmsNorm{values.layer.part<float>(layer_part::kInputNormGamma), 1e-5f}, 0, 0, row_scales},
                qkv,
                row_blocks_of(values.tokens)};
    }
};

struct CausalValues {
    CausalArguments causal;
    HeadTiles tiles;
};

struct CausalOf {
    static CausalValues of(
        const Layer<Reads<QueryTiles>, Reads<KeyTiles>, Reads<ValueTiles>, Writes<AttentionRows>> & a) {
        const LayerValues & values = a;
        const int blocks = key_blocks_of(values.tokens);
        return {
            {a.read<QueryTiles>(), blocks, values.tokens, 0, a.write<AttentionRows>()},
            {a.read<KeyTiles>(), a.read<ValueTiles>(), static_cast<size_t>(blocks) * kHeadTiles * fp16::kHalfwords}};
    }
};

struct CausalFeed {
    static schedule::StreamFeed<CausalKeyValues> of(const CausalValues & a) { return {a.tiles, kKvHeads}; }
};

struct KvHeads {
    static constexpr int count(const CausalValues &) { return kKvHeads; }
};

struct CausalHead {
    static CausalArguments of(const CausalValues & a, int kv_head) {
        CausalArguments b = a.causal;
        b.kv_head = kv_head;
        return b;
    }
};

struct OutputOf {
    static vt::ProjectionArguments of(const Layer<Reads<AttentionRows>, Writes<RowScales>, Updates<Rows>> & a) {
        const LayerValues & values = a;
        return {a.read<AttentionRows>(),
                nullptr,
                values.tokens,
                values.layer.part<float>(layer_part::kOutputInverseScale),
                a.write<RowScales>(),
                values.layer.part<uint8_t>(layer_part::kOutputWeights),
                values.layer.part<float>(layer_part::kOutputScales),
                nullptr,
                a.write<Rows>()};
    }
};

struct MlpChunks {
    static constexpr int count(const PrefillValues & a) { return (a.tokens + kMlpChunkRows - 1) / kMlpChunkRows; }
};

struct MlpChunkRows {
    int first;
    int rows;
};

constexpr MlpChunkRows mlp_chunk_rows(int tokens, int chunk) {
    const int first = chunk * kMlpChunkRows;
    return {first, tokens - first < kMlpChunkRows ? tokens - first : kMlpChunkRows};
}

using Fc1Multiply = NormMultiply<kLlmHidden, RmsNorm, GemmArguments>;

struct Fc1Of {
    static Fc1Multiply of(const Layer<Reads<Rows>, Writes<RowScales>, Writes<MlpHalves>, Writes<MlpMaxima>> & a,
                          int chunk) {
        const LayerValues & values = a;
        const MlpChunkRows rows = mlp_chunk_rows(values.tokens, chunk);
        float * row_scales = a.write<RowScales>() + rows.first;
        GemmArguments fc1{};
        fc1.row_scales = row_scales;
        fc1.rows = rows.rows;
        fc1.stream = values.layer.part<uint8_t>(layer_part::kFc1Weights);
        fc1.column_scales = values.layer.part<float>(layer_part::kFc1Scales);
        fc1.handover = {a.write<MlpHalves>(), a.write<MlpMaxima>(), kLlmMlpHidden / 32, kMlpGroups,
                        mlp_rows_of(values.tokens)};
        fc1.smoothing = values.layer.part<float>(layer_part::kFc2InverseScale);
        return {{values.timer, values.statistics},
                {a.read<Rows>() + static_cast<size_t>(rows.first) * kLlmHidden, nullptr, rows.rows,
                 RmsNorm{values.layer.part<float>(layer_part::kPostAttentionNormGamma), 1e-5f}, 0, 0, row_scales},
                fc1,
                row_blocks_of(rows.rows)};
    }
};

using Fc2Multiply = HandoverMultiply<GemmArguments>;

struct Fc2Of {
    static Fc2Multiply of(const Layer<Reads<MlpHalves>, Reads<MlpMaxima>, Writes<RowScales>, Updates<Rows>> & a,
                          int chunk) {
        const LayerValues & values = a;
        const MlpChunkRows rows = mlp_chunk_rows(values.tokens, chunk);
        float * row_scales = a.write<RowScales>() + rows.first;
        GemmArguments fc2{};
        fc2.row_scales = row_scales;
        fc2.rows = rows.rows;
        fc2.stream = values.layer.part<uint8_t>(layer_part::kFc2Weights);
        fc2.column_scales = values.layer.part<float>(layer_part::kFc2Scales);
        fc2.out = a.write<Rows>() + static_cast<size_t>(rows.first) * kLlmHidden;
        fc2.stride = kLlmHidden;
        return {{values.timer, values.statistics},
                {{a.read<MlpHalves>(), a.read<MlpMaxima>(), kLlmMlpHidden / 32, kMlpGroups, mlp_rows_of(values.tokens)},
                 0,
                 0,
                 rows.rows,
                 row_scales},
                fc2,
                row_blocks_of(rows.rows)};
    }
};

using LayerEntries = schedule::Sequence<
    schedule::Serial<TimerStart>,
    schedule::With<QkvOf, NormMultiplyEntries<QkvLayout, QkvMultiply, WriteQkv, block_stat::kNorm1Microseconds,
                                              block_stat::kQkvMicroseconds>>,
    schedule::With<CausalOf, schedule::Start<CausalKeyValues, CausalFeed>,
                   schedule::Repeat<KvHeads, schedule::Bound<CausalSchedule, CausalHead>>>,
    schedule::Serial<Lap<block_stat::kAttentionMicroseconds>>,
    schedule::Bound<vt::ProjectionSchedule<kQueryWidth, kLlmHidden, true>, OutputOf>,
    schedule::Serial<Lap<block_stat::kOutputMicroseconds>>,
    schedule::Repeat<
        MlpChunks,
        schedule::With<Fc1Of, NormMultiplyEntries<LlmFc1, Fc1Multiply, ReluSquared, block_stat::kNorm2Microseconds,
                                                  block_stat::kFc1Microseconds>>,
        schedule::With<Fc2Of, HandoverMultiplyEntries<LlmFc2, Fc2Multiply, Accumulate>>,
        schedule::Serial<Lap<block_stat::kFc2Microseconds>>>>;

using PrefillGraph = schedule::Graph<PrefillValues, PrefillLayout,
                                     schedule::Sequence<schedule::Serial<PrefillInputs>, schedule::Serial<LayersStart>,
                                                        schedule::Repeat<Layers, schedule::With<LayerOf, LayerEntries>>,
                                                        schedule::Serial<LayersLap>, schedule::Serial<PrefillOutputs>>>;

struct DecodeStepValues : Timing {
    const DecodeWeights * layers;
    int layer_count;
    KvCache * cache;
    int position;
    int chunks;
    int capacity_chunks;
    const float * x;
    const float * rope;
    const float * head_gamma;
    gemv::Format head_format;
    const uint8_t * head_stream;
    const float * head_scales;
    int columns;
    float * logits;
};

template <class... Edges>
using Decode = schedule::Placed<DecodeStepValues, Edges...>;

struct DecodeRow : schedule::Tensor<float> {
    static constexpr int kCount = kLlmHidden;
};

struct QkvRow : schedule::Tensor<float> {
    static constexpr int kCount = kQkvColumns;
};

struct MlpRow : schedule::Tensor<float> {
    static constexpr int kCount = kLlmMlpHidden;
};

struct HeadRows : schedule::Tensor<_Float16> {
    static constexpr int kCount = kQueryWidth;
};

struct TokenRope : schedule::Tensor<float> {
    static constexpr int kCount = kRopeValuesPerToken;
};

struct Partials : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecodeStepValues & a) {
        return static_cast<size_t>(kKvHeads) * (a.capacity_chunks > 0 ? a.capacity_chunks : 1) * 2 * kPartialFloats *
               sizeof(float);
    }
};

struct Logits : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecodeStepValues & a) { return static_cast<size_t>(a.columns) * sizeof(float); }
};

struct GemvCodes : schedule::Tensor<gemv::Codes, schedule::Memory::kDdr> {
    static constexpr int kCount = 1;
};

struct DecodeStepLayout {
    static constexpr DecodeStepValues planned() {
        DecodeStepValues a{};
        a.layer_count = kPlannedLayers;
        a.chunks = kPlannedDecodeChunks;
        a.capacity_chunks = kPlannedDecodeChunks;
        a.columns = kPlannedColumns;
        return a;
    }
};

struct DecodeInputs {
    static runtime::Status run(const Decode<Writes<DecodeRow>, Writes<TokenRope>> & a) {
        Vector<float> * x = vector::vectors(a.write<DecodeRow>());
        for (int v = 0; v < kLlmHidden / 32; v++) x[v] = vector::load_unaligned(a.x + 32 * v);
        Vector<float> * rope = vector::vectors(a.write<TokenRope>());
        for (int v = 0; v < kRopeValuesPerToken / 32; v++) rope[v] = vector::load_unaligned(a.rope + 32 * v);
        return {};
    }
};

struct DecodeStart {
    static runtime::Status run(const DecodeStepValues & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        prefetch_row_parameters(a.layer_count > 0 ? a.layers[0].weights.part<float>(layer_part::kInputNormGamma)
                                                  : a.head_gamma);
        return {};
    }
};

struct ClearCodes {
    static runtime::Status run(const Decode<Writes<GemvCodes>> & a) {
        a.write<GemvCodes>()->ready.store(0, std::memory_order_relaxed);
        return {};
    }
};

template <class V>
using GemvEntries = schedule::Sequence<schedule::Serial<ClearCodes>, schedule::Bound<gemv::Schedule, V>>;

struct DecodeLayers {
    static constexpr int count(const DecodeStepValues & a) { return a.layer_count; }
};

struct DecodeLayerValues : DecodeStepValues {
    DecodeWeights layer;
    const float * next_gamma;
    _Float16 * cache_keys;
    _Float16 * cache_values;
};

template <class... Edges>
using DecodeLayer = schedule::Placed<DecodeLayerValues, Edges...>;

struct DecodeLayerOf {
    static DecodeLayerValues of(const DecodeStepValues & a, int index) {
        return {a, a.layers[index],
                index + 1 < a.layer_count ? a.layers[index + 1].weights.part<float>(layer_part::kInputNormGamma)
                                          : a.head_gamma,
                a.cache->keys[index].get(), a.cache->values[index].get()};
    }
};

template <int kPart>
struct PrefetchPart {
    static runtime::Status run(const DecodeLayerValues & a) {
        prefetch_row_parameters(a.layer.weights.part<float>(kPart));
        return {};
    }
};

struct PrefetchNext {
    static runtime::Status run(const DecodeLayerValues & a) {
        prefetch_row_parameters(a.next_gamma);
        return {};
    }
};

struct QkvGemv {
    static gemv::CodesArguments of(const DecodeLayer<Reads<DecodeRow>, Writes<QkvRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(
            values.layer, layer_part::kQkvWeights, layer_part::kQkvScales, q4_part::kQkv,
            normalized(a.read<DecodeRow>(), values.layer.weights.part<float>(layer_part::kInputNormGamma)),
            {a.write<QkvRow>(), gemv::Epilogue::kStore, nullptr}, kLlmHidden, kQkvColumns, a.write<GemvCodes>());
    }
};

struct RopeAppend {
    static runtime::Status run(const DecodeLayer<Updates<QkvRow>, Reads<TokenRope>> & a) {
        const DecodeLayerValues & values = a;
        float * qkv = a.write<QkvRow>();
        const float * rope = a.read<TokenRope>();
        for (int h = 0; h < kQueryHeads; h++) rotate_head(qkv + h * kHeadDimensions, rope);
        for (int h = 0; h < kKvHeads; h++) rotate_head(qkv + kQueryWidth + h * kHeadDimensions, rope);
        append_to_cache(values.cache_keys, values.cache_values, values.cache->capacity, values.position,
                        qkv + kQueryWidth, qkv + kQueryWidth + kKvWidth);
        return {};
    }
};

struct DecodeAttentionOf {
    static DecodeAttentionArguments of(const DecodeLayer<Reads<QkvRow>, Writes<Partials>> & a) {
        const DecodeLayerValues & values = a;
        return {values.cache_keys, values.cache_values, values.cache->capacity, values.position + 1,
                values.chunks,     a.read<QkvRow>(),    a.write<Partials>()};
    }
};

struct MergeChunks {
    static runtime::Status run(const DecodeLayer<Reads<Partials>, Writes<HeadRows>> & a) {
        merge_chunks(a.read<Partials>(), a.chunks, a.write<HeadRows>());
        return {};
    }
};

struct OutputGemv {
    static gemv::CodesArguments of(const DecodeLayer<Reads<HeadRows>, Updates<DecodeRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(values.layer, layer_part::kOutputWeights, layer_part::kOutputScales, q4_part::kOutput,
                          {gemv::Row::Kind::kHalves, nullptr, nullptr, 0.0f, a.read<HeadRows>(),
                           values.layer.weights.part<float>(layer_part::kOutputInverseScale)},
                          {a.write<DecodeRow>(), gemv::Epilogue::kAccumulate, nullptr}, kQueryWidth, kLlmHidden,
                          a.write<GemvCodes>());
    }
};

struct Fc1Gemv {
    static gemv::CodesArguments of(const DecodeLayer<Reads<DecodeRow>, Writes<MlpRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(
            values.layer, layer_part::kFc1Weights, layer_part::kFc1Scales, q4_part::kFc1,
            normalized(a.read<DecodeRow>(), values.layer.weights.part<float>(layer_part::kPostAttentionNormGamma)),
            {a.write<MlpRow>(), gemv::Epilogue::kReluSquared,
             values.layer.weights.part<float>(layer_part::kFc2InverseScale)},
            kLlmHidden, kLlmMlpHidden, a.write<GemvCodes>());
    }
};

struct Fc2Gemv {
    static gemv::CodesArguments of(const DecodeLayer<Reads<MlpRow>, Updates<DecodeRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(values.layer, layer_part::kFc2Weights, layer_part::kFc2Scales, q4_part::kFc2,
                          {gemv::Row::Kind::kValues, a.read<MlpRow>(), nullptr, 0.0f, nullptr, nullptr},
                          {a.write<DecodeRow>(), gemv::Epilogue::kAccumulate, nullptr}, kLlmMlpHidden, kLlmHidden,
                          a.write<GemvCodes>());
    }
};

struct HeadGemv {
    static gemv::CodesArguments of(const Decode<Reads<DecodeRow>, Writes<Logits>, Updates<GemvCodes>> & a) {
        const DecodeStepValues & values = a;
        return {{values.head_format,
                 kLlmHidden,
                 values.columns,
                 values.head_stream,
                 values.head_scales,
                 normalized(a.read<DecodeRow>(), values.head_gamma),
                 {a.write<Logits>(), gemv::Epilogue::kStore, nullptr}},
                a.write<GemvCodes>()};
    }
};

struct DecodeOutputs {
    static runtime::Status run(const Decode<Reads<Logits>> & a) {
        memcpy(a.logits, a.read<Logits>(), static_cast<size_t>(a.columns) * 4);
        return {};
    }
};

using DecodeLayerEntries =
    schedule::Sequence<schedule::Serial<PrefetchPart<layer_part::kOutputInverseScale>>, GemvEntries<QkvGemv>,
                       schedule::Serial<Lap<decode_stat::kNormAndQkvMicroseconds>>, schedule::Serial<RopeAppend>,
                       schedule::Serial<Lap<decode_stat::kRopeAndAppendMicroseconds>>,
                       schedule::Bound<DecodeAttentionSchedule, DecodeAttentionOf>, schedule::Serial<MergeChunks>,
                       schedule::Serial<Lap<decode_stat::kAttentionMicroseconds>>,
                       schedule::Serial<PrefetchPart<layer_part::kPostAttentionNormGamma>>, GemvEntries<OutputGemv>,
                       schedule::Serial<Lap<decode_stat::kOutputMicroseconds>>, GemvEntries<Fc1Gemv>,
                       schedule::Serial<Lap<decode_stat::kNorm2AndFc1Microseconds>>, schedule::Serial<PrefetchNext>,
                       GemvEntries<Fc2Gemv>, schedule::Serial<Lap<decode_stat::kFc2Microseconds>>>;

using DecodeStepGraph = schedule::Graph<
    DecodeStepValues, DecodeStepLayout,
    schedule::Sequence<schedule::Serial<DecodeInputs>, schedule::Serial<DecodeStart>,
                       schedule::Repeat<DecodeLayers, schedule::With<DecodeLayerOf, DecodeLayerEntries>>,
                       GemvEntries<HeadGemv>, schedule::Serial<Lap<decode_stat::kHeadMicroseconds>>,
                       schedule::Serial<DecodeOutputs>>>;

struct VisionEncoderValues : Timing {
    const LayerWeights * layers;
    int layer_count;
    LayerWeights tail;
    const float * x;
    const int32_t * image_offsets;
    float * y;
    const VisionPlan * plan;
    int batch_count;
    int batch_rows;
    int group_count;
    int group_rows;
};

template <class... Edges>
using Vision = schedule::Placed<VisionEncoderValues, Edges...>;

struct VisionRows : schedule::Tensor<float> {
    static constexpr size_t bytes(const VisionEncoderValues & a) {
        return static_cast<size_t>(a.batch_rows) * kVisionHidden * sizeof(float);
    }
};

struct VisionRowScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const VisionEncoderValues & a) {
        return static_cast<size_t>(a.batch_rows + kGroupRows + 64) * sizeof(float);
    }
};

struct VisionHiddenScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const VisionEncoderValues & a) {
        return static_cast<size_t>(a.batch_rows) * sizeof(float);
    }
};

struct VisionHiddenTiles : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const VisionEncoderValues & a) {
        return static_cast<size_t>(a.batch_rows) * kVisionMlpHidden;
    }
};

constexpr size_t vision_head_tile_bytes(int layout_rows) {
    return static_cast<size_t>(kVisionHeads) * (layout_rows / 32) * kVisionHeadTiles * fp16::kBytes;
}

struct VisionQueryTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const VisionEncoderValues & a) { return vision_head_tile_bytes(a.group_rows); }
};

struct VisionKeyTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const VisionEncoderValues & a) { return vision_head_tile_bytes(a.group_rows); }
};

struct VisionValueTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const VisionEncoderValues & a) { return vision_head_tile_bytes(a.group_rows); }
};

struct VisionAttentionRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const VisionEncoderValues & a) {
        return static_cast<size_t>(a.batch_rows) * kVisionHidden * sizeof(_Float16);
    }
};

struct GroupTables : schedule::Tensor<GroupTable, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const VisionEncoderValues & a) {
        return static_cast<size_t>(a.group_count) * sizeof(GroupTable);
    }
};

struct ProjectorHalves : schedule::Tensor<_Float16> {
    static constexpr int kCount = kProjectorRows * kProjectorHidden;
};

struct ProjectorMaxima : schedule::Tensor<uint16_t> {
    static constexpr int kCount = kProjectorRows * kProjectorGroups;
};

struct VisionEncoderLayout {
    static constexpr VisionEncoderValues planned() {
        VisionEncoderValues a{};
        a.layer_count = kPlannedVisionLayers;
        a.batch_count = 1;
        a.batch_rows = kPlannedBatchRows;
        a.group_count = kPlannedGroups;
        a.group_rows = kPlannedGroupRows;
        return a;
    }
    static constexpr schedule::Slots<VisionKeyValues> slots(const VisionEncoderValues & a, const VisionKeyValues *) {
        return {2, static_cast<size_t>(2) * (a.group_rows / 32) * kVisionHeadTiles * fp16::kBytes};
    }
};

struct VisionStart {
    static runtime::Status run(const Vision<Writes<GroupTables>> & a) {
        a.timer->lap(vision_stat::kWorkspaceMicroseconds);
        GroupTable * tables = a.write<GroupTables>();
        for (int group = 0; group < a.group_count; group++) {
            fill_group_table(a.plan->groups[group], a.image_offsets, tables[group]);
        }
        return {};
    }
};

struct Batches {
    static constexpr int count(const VisionEncoderValues & a) { return a.batch_count; }
};

struct BatchValues : VisionEncoderValues {
    int input_patch;
    int patches;
    int first_group;
    int groups;
};

template <class... Edges>
using Batch = schedule::Placed<BatchValues, Edges...>;

struct BatchOf {
    static BatchValues of(const VisionEncoderValues & a, int batch) {
        const BatchPlan & plan = a.plan->batches[batch];
        return {a, plan.input_patch, plan.patches, plan.first_group, plan.groups};
    }
};

struct BatchInputs {
    static runtime::Status run(runtime::Session & session, const Batch<Writes<VisionRows>> & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        const runtime::Status status = runtime::copy_memory(session, a.write<VisionRows>(),
                                                            a.x + static_cast<size_t>(a.input_patch) * kVisionHidden,
                                                            static_cast<size_t>(a.patches) * kVisionHidden * 4);
        if (!status) return status;
        a.timer->lap(vision_stat::kGroupSetupMicroseconds);
        return {};
    }
};

struct VisionLayers {
    static constexpr int count(const VisionEncoderValues & a) { return a.layer_count; }
};

struct VisionLayerValues : BatchValues {
    LayerWeights layer;
};

template <class... Edges>
using VisionLayer = schedule::Placed<VisionLayerValues, Edges...>;

struct VisionLayerOf {
    static VisionLayerValues of(const BatchValues & a, int index) { return {a, a.layers[index]}; }
};

struct AttentionPhase {
    static VisionLayerValues of(const VisionLayer<Writes<VisionAttentionRows>> & a) { return a; }
};

struct BatchGroups {
    static constexpr int count(const BatchValues & a) { return a.groups; }
};

struct GroupValues : VisionLayerValues {
    int group;
    int first_patch;
    int layout_rows;
};

template <class... Edges>
using Group = schedule::Placed<GroupValues, Edges...>;

struct GroupOf {
    static GroupValues of(const VisionLayerValues & a, int index) {
        const GroupPlan & plan = a.plan->groups[a.first_group + index];
        return {a, a.first_group + index, plan.first_patch, plan.layout_rows};
    }
};

using VisionQkvMultiply = NormMultiply<kVisionHidden, LayerNorm, VisionQkvArguments>;

struct VisionQkvOf {
    static VisionQkvMultiply of(
        const Group<Reads<VisionRows>, Reads<GroupTables>, Writes<VisionRowScales>, Writes<VisionQueryTiles>,
                    Writes<VisionKeyTiles>, Writes<VisionValueTiles>> & a) {
        const GroupValues & values = a;
        float * row_scales = a.write<VisionRowScales>();
        const VisionQkvArguments qkv{row_scales,
                                     values.layout_rows,
                                     values.layer.part<uint8_t>(vision_part::kQkvWeights),
                                     values.layer.part<float>(vision_part::kQkvScales),
                                     values.layer.part<float>(vision_part::kQkvBias),
                                     a.write<VisionQueryTiles>(),
                                     a.write<VisionKeyTiles>(),
                                     a.write<VisionValueTiles>()};
        return {{values.timer, values.statistics},
                {a.read<VisionRows>() + static_cast<size_t>(values.first_patch) * kVisionHidden,
                 a.read<GroupTables>()[values.group].patch_of_row, values.layout_rows,
                 LayerNorm{values.layer.part<float>(vision_part::kNorm1Gamma),
                           values.layer.part<float>(vision_part::kNorm1Beta), 1e-6f},
                 0, 0, row_scales},
                qkv,
                row_blocks_of(values.layout_rows)};
    }
};

struct VisionHeadsValues {
    VisionAttentionArguments attention;
    HeadTiles tiles;
};

struct VisionAttentionOf {
    static VisionHeadsValues of(const Group<Reads<VisionQueryTiles>, Reads<VisionKeyTiles>, Reads<VisionValueTiles>,
                                            Reads<GroupTables>, Updates<VisionAttentionRows>> & a) {
        const GroupValues & values = a;
        return {{a.read<VisionQueryTiles>(), a.write<VisionAttentionRows>(), a.read<GroupTables>() + values.group,
                 values.layout_rows, values.first_patch, 0},
                {a.read<VisionKeyTiles>(), a.read<VisionValueTiles>(),
                 static_cast<size_t>(values.layout_rows / 32) * kVisionHeadTiles * fp16::kHalfwords}};
    }
};

struct VisionFeed {
    static schedule::StreamFeed<VisionKeyValues> of(const VisionHeadsValues & a) { return {a.tiles, kVisionHeads}; }
};

struct VisionHeads {
    static constexpr int count(const VisionHeadsValues &) { return kVisionHeads; }
};

struct VisionHead {
    static VisionAttentionArguments of(const VisionHeadsValues & a, int head) {
        VisionAttentionArguments b = a.attention;
        b.head = head;
        return b;
    }
};

struct LayersElapsed {
    static runtime::Status run(const Timing & a) {
        a.statistics[vision_stat::kLayersMicroseconds] += a.timer->elapsed();
        return {};
    }
};

using GroupEntries = schedule::Sequence<
    schedule::Serial<TimerStart>,
    schedule::With<VisionQkvOf, NormMultiplyEntries<VisionQkvLayout, VisionQkvMultiply, WriteVisionQkv,
                                                    block_stat::kNorm1Microseconds, block_stat::kQkvMicroseconds>>,
    schedule::With<VisionAttentionOf, schedule::Start<VisionKeyValues, VisionFeed>,
                   schedule::Repeat<VisionHeads, schedule::Bound<VisionAttentionSchedule, VisionHead>>>,
    schedule::Serial<Lap<block_stat::kAttentionMicroseconds>>, schedule::Serial<LayersElapsed>>;

struct VisionOutputOf {
    static vt::ProjectionArguments of(
        const VisionLayer<Reads<VisionAttentionRows>, Writes<VisionRowScales>, Updates<VisionRows>> & a) {
        const VisionLayerValues & values = a;
        return {a.read<VisionAttentionRows>(),
                nullptr,
                values.patches,
                values.layer.part<float>(vision_part::kOutputInverseScale),
                a.write<VisionRowScales>(),
                values.layer.part<uint8_t>(vision_part::kOutputWeights),
                values.layer.part<float>(vision_part::kOutputScales),
                values.layer.part<float>(vision_part::kOutputBias),
                a.write<VisionRows>()};
    }
};

struct VisionMlpTables {
    static runtime::Status run(
        const VisionLayer<Writes<activations::GeluTable>, Writes<vt::Smoothing<kVisionMlpHidden>>> & a) {
        const VisionLayerValues & values = a;
        vector::place_gelu_table(a.write<activations::GeluTable>(), vector::GeluForm::kTanh);
        Vector<_Float16> * smoothing = a.write<vt::Smoothing<kVisionMlpHidden>>();
        const float * inverse_scale = values.layer.part<float>(vision_part::kFc2InverseScale);
        for (int block = 0; block < kVisionMlpHidden / 32; block++) {
            const Vector<float> scale = vector::load(inverse_scale + 32 * block);
            smoothing[block] = to_float16_interleaved(scale, scale);
        }
        return {};
    }
};

struct VisionFc1Of {
    static vt::Fc1Arguments of(const VisionLayer<Reads<VisionRows>, Writes<VisionRowScales>, Writes<VisionHiddenTiles>,
                                                 Writes<VisionHiddenScales>> & a) {
        const VisionLayerValues & values = a;
        return {a.read<VisionRows>(),
                0,
                values.patches,
                values.layer.part<float>(vision_part::kNorm2Gamma),
                values.layer.part<float>(vision_part::kNorm2Beta),
                1e-6f,
                a.write<VisionRowScales>(),
                values.layer.part<uint8_t>(vision_part::kFc1Weights),
                values.layer.part<float>(vision_part::kFc1Scales),
                values.layer.part<float>(vision_part::kFc1Bias),
                a.write<VisionHiddenTiles>(),
                a.write<VisionHiddenScales>()};
    }
};

struct VisionFc2Of {
    static vt::Fc2Arguments of(
        const VisionLayer<Reads<VisionHiddenTiles>, Reads<VisionHiddenScales>, Updates<VisionRows>> & a) {
        const VisionLayerValues & values = a;
        return {a.read<VisionHiddenTiles>(),
                a.read<VisionHiddenScales>(),
                0,
                values.patches,
                values.layer.part<uint8_t>(vision_part::kFc2Weights),
                values.layer.part<float>(vision_part::kFc2Scales),
                values.layer.part<float>(vision_part::kFc2Bias),
                a.write<VisionRows>()};
    }
};

using VisionLayerEntries = schedule::Sequence<
    schedule::With<AttentionPhase, schedule::Repeat<BatchGroups, schedule::With<GroupOf, GroupEntries>>,
                   schedule::Serial<TimerStart>,
                   schedule::Bound<vt::ProjectionSchedule<kVisionHidden, kVisionHidden, true>, VisionOutputOf>,
                   schedule::Serial<Lap<block_stat::kOutputMicroseconds>>>,
    schedule::Serial<VisionMlpTables>, schedule::Bound<vt::Fc1Schedule<kVisionHidden, kVisionMlpHidden>, VisionFc1Of>,
    schedule::Serial<Lap<block_stat::kFc1Microseconds>>,
    schedule::Bound<vt::Fc2Schedule<kVisionHidden, kVisionMlpHidden>, VisionFc2Of>,
    schedule::Serial<Lap<block_stat::kFc2Microseconds>>, schedule::Serial<LayersElapsed>>;

struct TailValues : BatchValues {
    int first_patch;
    int tokens;
    float * output;
};

template <class... Edges>
using Tail = schedule::Placed<TailValues, Edges...>;

struct TailOf {
    static TailValues of(const BatchValues & a, int index) {
        const GroupPlan & plan = a.plan->groups[a.first_group + index];
        return {a, plan.first_patch, plan.patches / 4, a.y + static_cast<size_t>(plan.input_patch / 4) * kOutputWidth};
    }
};

struct TailTables {
    static runtime::Status run(const Tail<Writes<ErfGeluTable>> & a) {
        *a.timer = runtime::StageTimer(a.statistics);
        vector::place_gelu_table(a.write<ErfGeluTable>(), vector::GeluForm::kErf);
        return {};
    }
};

using TailFc1Multiply = NormMultiply<kTokenWidth, TailNorm, GemmArguments>;

struct TailFc1Of {
    static TailFc1Multiply of(
        const Tail<Reads<VisionRows>, Writes<VisionRowScales>, Writes<ProjectorHalves>, Writes<ProjectorMaxima>> & a) {
        const TailValues & values = a;
        float * row_scales = a.write<VisionRowScales>();
        GemmArguments fc1{};
        fc1.row_scales = row_scales;
        fc1.rows = values.tokens;
        fc1.stream = values.tail.part<uint8_t>(tail_part::kFc1Weights);
        fc1.column_scales = values.tail.part<float>(tail_part::kFc1Scales);
        fc1.bias = values.tail.part<float>(tail_part::kFc1Bias);
        fc1.handover = {a.write<ProjectorHalves>(), a.write<ProjectorMaxima>(), kProjectorHidden / 32, kProjectorGroups,
                        kProjectorRows};
        fc1.smoothing = values.tail.part<float>(tail_part::kFc2InverseScale);
        return {{values.timer, values.statistics},
                {a.read<VisionRows>() + static_cast<size_t>(values.first_patch) * kVisionHidden, nullptr, values.tokens,
                 TailNorm{values.tail.part<float>(tail_part::kPostNormGamma),
                          values.tail.part<float>(tail_part::kPostNormBeta),
                          values.tail.part<float>(tail_part::kMergerNormGamma),
                          values.tail.part<float>(tail_part::kMergerNormBeta)},
                 0, 0, row_scales},
                fc1,
                row_blocks_of(values.tokens)};
    }
};

using TailFc2Multiply = HandoverMultiply<GemmArguments>;

struct TailFc2Of {
    static TailFc2Multiply of(const Tail<Reads<ProjectorHalves>, Reads<ProjectorMaxima>, Writes<VisionRowScales>> & a) {
        const TailValues & values = a;
        float * row_scales = a.write<VisionRowScales>();
        GemmArguments fc2{};
        fc2.row_scales = row_scales;
        fc2.rows = values.tokens;
        fc2.stream = values.tail.part<uint8_t>(tail_part::kFc2Weights);
        fc2.column_scales = values.tail.part<float>(tail_part::kFc2Scales);
        fc2.bias = values.tail.part<float>(tail_part::kFc2Bias);
        fc2.out = values.output;
        fc2.stride = kOutputWidth;
        return {{values.timer, values.statistics},
                {{a.read<ProjectorHalves>(), a.read<ProjectorMaxima>(), kProjectorHidden / 32, kProjectorGroups,
                  kProjectorRows},
                 0,
                 0,
                 values.tokens,
                 row_scales},
                fc2,
                row_blocks_of(values.tokens)};
    }
};

using TailEntries = schedule::Sequence<
    schedule::Serial<TailTables>,
    schedule::With<TailFc1Of, NormMultiplyEntries<TailFc1, TailFc1Multiply, Gelu, vision_stat::kTailMicroseconds,
                                                  vision_stat::kTailMicroseconds>>,
    schedule::With<TailFc2Of, HandoverMultiplyEntries<TailFc2, TailFc2Multiply, Assign>>,
    schedule::Serial<Lap<vision_stat::kTailMicroseconds>>>;

using BatchEntries =
    schedule::Sequence<schedule::Serial<BatchInputs>,
                       schedule::Repeat<VisionLayers, schedule::With<VisionLayerOf, VisionLayerEntries>>,
                       schedule::Repeat<BatchGroups, schedule::With<TailOf, TailEntries>>>;

using VisionEncoderGraph =
    schedule::Graph<VisionEncoderValues, VisionEncoderLayout,
                    schedule::Sequence<schedule::Serial<VisionStart>,
                                       schedule::Repeat<Batches, schedule::With<BatchOf, BatchEntries>>>>;

struct VisionShape {
    int batches;
    int batch_rows;
    int groups;
    int group_rows;
};

runtime::Result<VisionShape> plan_vision(const int32_t * offsets, int images, VisionPlan & plan) {
    VisionShape shape{0, 0, 0, 0};
    for (int first = 0; first < images; shape.batches++) {
        int end = first + 1;
        while (end < images && offsets[end + 1] - offsets[first] <= kBatchPatches) end++;
        const int batch_patches = offsets[end] - offsets[first];
        if (batch_patches > kBatchPatches) return std::unexpected(runtime::Error::kBadParameter);
        BatchPlan & batch = plan.batches[shape.batches];
        batch = {offsets[first], batch_patches, shape.groups, 0};
        for (int g = first; g < end; batch.groups++, shape.groups++) {
            int e = g + 1;
            while (e < end && offsets[e + 1] - offsets[g] <= kGroupPatches && e - g < kMaximumImages) e++;
            const int patches = offsets[e] - offsets[g];
            if (patches % 4 != 0) return std::unexpected(runtime::Error::kBadParameter);
            int layout_rows = 0;
            for (int image = g; image < e; image++) {
                const int image_patches = offsets[image + 1] - offsets[image];
                if (image_patches < 1 || image_patches > 32 * kVisionKeyBlocks) {
                    return std::unexpected(runtime::Error::kBadParameter);
                }
                layout_rows += (image_patches + 31) / 32 * 32;
            }
            if (layout_rows > kGroupRows) return std::unexpected(runtime::Error::kBadParameter);
            plan.groups[shape.groups] = {g, e - g, offsets[g], offsets[g] - offsets[first], patches, layout_rows};
            if (layout_rows > shape.group_rows) shape.group_rows = layout_rows;
            g = e;
        }
        const int batch_rows = row_blocks_of(batch_patches) * 64;
        if (batch_rows > shape.batch_rows) shape.batch_rows = batch_rows;
        first = end;
    }
    return shape;
}

}

runtime::Status run_prefill(runtime::Session & session, const PrefillArguments & arguments) {
    const int layers = arguments.layers;
    if (layers < 1 || layers > kMaximumLayers || arguments.tokens < 1 ||
        key_blocks_of(arguments.tokens) > kMaximumKeyBlocks) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights weights[kMaximumLayers];
    for (int index = 0; index < layers; index++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, arguments.references + index * kLlmLayerReferences);
        if (!layer) return std::unexpected(runtime::Error::kBadParameter);
        weights[index] = *layer;
    }
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    LanguageModelGuard * guard = session.state<LanguageModelGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse language_model(guard->in_use);
    if (!language_model.taken()) return std::unexpected(runtime::Error::kBadParameter);
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    KvCache & cache = state->kv_cache;
    if (cache.layers > 0 && arguments.tokens > cache.capacity * 32) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    runtime::StageTimer timer(arguments.statistics);
    runtime::StageTimer layers_timer(arguments.statistics);
    PrefillValues values{};
    values.timer = &timer;
    values.statistics = arguments.statistics;
    values.tokens = arguments.tokens;
    values.layer_count = layers;
    values.layers = weights;
    values.cache = &cache;
    values.x = arguments.x;
    values.rope = arguments.rope;
    values.y = arguments.y;
    values.all_rows = arguments.all_rows;
    values.layers_timer = &layers_timer;
    const runtime::Status status = PrefillGraph::run(use, values);
    if (!status) return status;
    if (cache.layers > 0) cache.keys_count = arguments.tokens;
    return {};
}

runtime::Status run_decode_step(runtime::Session & session, const DecodeStepArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    LanguageModelGuard * guard = session.state<LanguageModelGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse language_model(guard->in_use);
    if (!language_model.taken()) return std::unexpected(runtime::Error::kBadParameter);
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    KvCache & cache = state->kv_cache;
    const int layers = arguments.layers;
    if (layers < 0 || layers > kMaximumLayers ||
        (layers > 0 && (layers > cache.layers || cache.keys_count >= cache.capacity * 32))) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    DecodeWeights weights[kMaximumLayers];
    for (int index = 0; index < layers; index++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, arguments.references + index * kLlmLayerReferences);
        if (!layer) return std::unexpected(runtime::Error::kBadParameter);
        weights[index] = {*layer, nullptr, nullptr};
    }
    const bool decode_4bit = arguments.references_4bit != nullptr;
    const int layers_4bit = decode_4bit ? arguments.layers_4bit : 0;
    if (decode_4bit) {
        if (layers_4bit < layers) return std::unexpected(runtime::Error::kBadParameter);
        for (int i = 0; i <= layers_4bit; i++) {
            if (!session.model_mapped(arguments.references_4bit[i * kLlmLayer4BitReferences])) {
                return std::unexpected(runtime::Error::kBadParameter);
            }
        }
        for (int index = 0; index < layers; index++) {
            const int32_t * reference_4bit = arguments.references_4bit + index * kLlmLayer4BitReferences;
            weights[index].blob_4bit = session.model_base(reference_4bit[0]) + reference_4bit[1];
            weights[index].offsets_4bit = reference_4bit + 2;
        }
    }
    const int32_t * head = arguments.head;
    if (!session.model_mapped(head[head_reference::kNormSlot]) ||
        (!decode_4bit && (!session.model_mapped(head[head_reference::kLmHeadSlot]) ||
                          !session.model_mapped(head[head_reference::kScalesSlot])))) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const int columns = head[head_reference::kColumns];
    if (columns < 32 || columns % 32 != 0) return std::unexpected(runtime::Error::kBadParameter);

    runtime::StageTimer timer(arguments.statistics);
    DecodeStepValues values{};
    values.timer = &timer;
    values.statistics = arguments.statistics;
    values.layers = weights;
    values.layer_count = layers;
    values.cache = &cache;
    values.position = cache.keys_count;
    values.chunks = (cache.keys_count + kDecodeChunkBlocks * 32) / (kDecodeChunkBlocks * 32);
    values.capacity_chunks = (cache.capacity + kDecodeChunkBlocks - 1) / kDecodeChunkBlocks;
    values.x = arguments.x;
    values.rope = arguments.rope;
    values.head_gamma = reinterpret_cast<const float *>(session.model_base(head[head_reference::kNormSlot]) +
                                                        head[head_reference::kNormOffset]);
    if (decode_4bit) {
        const int32_t * lm_head = arguments.references_4bit + layers_4bit * kLlmLayer4BitReferences;
        values.head_format = gemv::Format::kQ4;
        values.head_stream = session.model_base(lm_head[0]) + lm_head[1];
        values.head_scales = nullptr;
    } else {
        values.head_format = gemv::Format::kInt8;
        values.head_stream =
            session.model_base(head[head_reference::kLmHeadSlot]) + head[head_reference::kLmHeadOffset];
        values.head_scales = reinterpret_cast<const float *>(session.model_base(head[head_reference::kScalesSlot]) +
                                                             head[head_reference::kScalesOffset]);
    }
    values.columns = columns;
    values.logits = arguments.logits;
    const runtime::Status status = DecodeStepGraph::run(use, values);
    if (!status) return status;
    if (layers > 0) cache.keys_count = values.position + 1;
    return {};
}

runtime::Status run_vision_encoder(runtime::Session & session, const VisionEncoderArguments & arguments) {
    const runtime::Result<LayerWeights> tail = layer_in_model(session, arguments.tail);
    if (!tail) return std::unexpected(tail.error());
    if (arguments.layers < 0 || arguments.layers > kMaximumLayers || arguments.images < 1 ||
        arguments.images > kMaximumImages) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights weights[kMaximumLayers];
    for (int index = 0; index < arguments.layers; index++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, arguments.references + index * kVisionLayerReferences);
        if (!layer) return std::unexpected(runtime::Error::kBadParameter);
        weights[index] = *layer;
    }
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    runtime::StageTimer timer(arguments.statistics);
    VisionPlan plan;
    const runtime::Result<VisionShape> shape = plan_vision(arguments.image_offsets, arguments.images, plan);
    if (!shape) return std::unexpected(shape.error());

    VisionEncoderValues values{};
    values.timer = &timer;
    values.statistics = arguments.statistics;
    values.layers = weights;
    values.layer_count = arguments.layers;
    values.tail = *tail;
    values.x = arguments.x;
    values.image_offsets = arguments.image_offsets;
    values.y = arguments.y;
    values.plan = &plan;
    values.batch_count = shape->batches;
    values.batch_rows = shape->batch_rows;
    values.group_count = shape->groups;
    values.group_rows = shape->group_rows;
    return VisionEncoderGraph::run(use, values);
}

runtime::Status initialize_kv_cache(runtime::Session & session, int layers, int capacity) {
    LanguageModelGuard * guard = session.state<LanguageModelGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    KvCache & cache = state->kv_cache;
    cache = KvCache{};
    if (capacity <= 0 || layers <= 0) return {};
    if (layers > kMaximumKvCacheLayers) return std::unexpected(runtime::Error::kBadParameter);
    const int blocks = (capacity + 31) / 32;
    const size_t halfwords = static_cast<size_t>(kKvHeads) * blocks * kHeadTiles * fp16::kHalfwords;
    for (int layer = 0; layer < layers; layer++) {
        if (!runtime::allocate(cache.keys[layer], halfwords) || !runtime::allocate(cache.values[layer], halfwords)) {
            cache = KvCache{};
            return std::unexpected(runtime::Error::kNoMemory);
        }
        memset(cache.keys[layer].get(), 0, halfwords * 2);
        memset(cache.values[layer].get(), 0, halfwords * 2);
        cache.layers = layer + 1;
    }
    cache.capacity = blocks;
    return {};
}

runtime::Status prepare_workspaces(runtime::Session &, int) {
    return {};
}

}
