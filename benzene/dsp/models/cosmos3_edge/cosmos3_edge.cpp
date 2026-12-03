#include "dsp/models/cosmos3_edge/cosmos3_edge.h"
#include "dsp/tile/attention.h"

#include <algorithm>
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
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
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
namespace layer_part = protocol::cosmos3_edge::llm_layer_part;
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

    struct QuadSlots : schedule::LaneSlots<kSlotBytes> {};

    static int row_of(const A & a, int r) {
        if (r >= L::count(a)) return -1;
        return L::rows(a) != nullptr ? L::rows(a)[r] : r;
    }

    static void run(const A & a, schedule::Unit unit, schedule::Held<Tiles> chunk_tiles,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<QuadSlots> slots) {
        schedule::Lane lane(*lane_ring.data, slots.data, kSlotBytes, runtime::DmaBypass::kDestination);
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
        for (int quad = 0; quad < schedule::kLaneSlots - 1; quad++) push(quad);
        for (int quad = 0; quad < 16; quad++) {
            if (quad + schedule::kLaneSlots - 1 < 16) push(quad + schedule::kLaneSlots - 1);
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

template <int kK, class Norm, class Tiles>
using NormSchedule =
    schedule::Pipeline<NormArguments<kK, Norm>,
                       schedule::Chain<schedule::Stage<NormTiles<NormArguments<kK, Norm>, NormLayout<kK, Norm>, Tiles>,
                                                       schedule::OnWorkers<0>>>>;

template <class L, template <class, class> class Write, class Norm, class Parent, class A>
    requires gemm_w8a8::StreamLayout<L, A>
runtime::Status normalize_and_multiply(Parent & parent, const float * x, const int * rows, int count, int layout_rows,
                                       const Norm & norm, float * row_scales, const A & gemm,
                                       runtime::StageTimer & timer, int norm_stat, int gemm_stat) {
    kernels::gemm_w8a8::StreamFrame<Parent, A, L> frame(parent);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    const int row_blocks = (layout_rows + 63) / 64;
    frame.template start<kernels::gemm_w8a8::SliceStream<A, L>>(gemm,
                                                                kernels::gemm_w8a8::stream_segments<L>(row_blocks));
    for (int chunk = 0, first = 0; first < row_blocks; chunk++, first += L::kChunkBlocks) {
        const int blocks = row_blocks - first < L::kChunkBlocks ? row_blocks - first : L::kChunkBlocks;
        const NormArguments<L::kK, Norm> a{x, rows, count, norm, first, row_scales};
        runtime::Status status = NormSchedule<L::kK, Norm, kernels::gemm_w8a8::ChunkTiles<L>>::run(frame, a, blocks);
        if (!status) return status;
        timer.lap(norm_stat);
        status = kernels::gemm_w8a8::run_chunk<L, Write>(frame, gemm, chunk, first, blocks);
        if (!status) return status;
        timer.lap(gemm_stat);
    }
    return {};
}

struct Handover {
    _Float16 * values;
    uint16_t * maxima;
    int blocks;
    int groups;
    int rows;
};

constexpr int kHandoverRanges = 8;

constexpr int kHandoverPieceBlocks = 8;
constexpr size_t kHandoverPieceBytes = static_cast<size_t>(kHandoverPieceBlocks) * 32 * 64 * sizeof(_Float16);

void handover_tiles(const Handover & h, int rows, int row_block, int first, int end, uint8_t * tiles,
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

    schedule::Lane lane(lane_ring, slots, kHandoverPieceBytes, runtime::DmaBypass::kDestination);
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
    for (int piece = 0; piece < schedule::kLaneSlots - 1 && piece < pieces; piece++) push(piece);
    for (int piece = 0; piece < pieces; piece++) {
        if (piece + schedule::kLaneSlots - 1 < pieces) push(piece + schedule::kLaneSlots - 1);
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
    const Handover * handover;
    int first_row_block;
    int rows;
    float * row_scales;
};

struct HandoverLayout {
    static const Handover * handover(const HandoverArguments & a) { return a.handover; }
    static int first_row_block(const HandoverArguments & a) { return a.first_row_block; }
    static int rows(const HandoverArguments & a) { return a.rows; }
    static float * row_scales(const HandoverArguments & a) { return a.row_scales; }
};

struct HandoverSlots : schedule::LaneSlots<kHandoverPieceBytes> {};

template <class L, class A>
concept HandoverRowsLayout = requires(const A & a) {
    { L::handover(a) } -> std::convertible_to<const Handover *>;
    { L::first_row_block(a) } -> std::convertible_to<int>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
};

template <class A, HandoverRowsLayout<A> L, class Tiles>
struct HandoverTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Held<Tiles> chunk_tiles,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<HandoverSlots> slots) {
        const Handover & h = *L::handover(a);
        const int block = unit.index / kHandoverRanges;
        const int range = unit.index % kHandoverRanges;
        handover_tiles(
            h, L::rows(a), L::first_row_block(a) + block, range * h.blocks / kHandoverRanges,
            (range + 1) * h.blocks / kHandoverRanges,
            reinterpret_cast<uint8_t *>(chunk_tiles.data) + static_cast<size_t>(block) * h.blocks * int8::kBytes,
            range == 0 ? L::row_scales(a) : nullptr, *lane_ring.data, slots.data);
    }
};

template <class Tiles>
using HandoverSchedule = schedule::Pipeline<
    HandoverArguments,
    schedule::Chain<schedule::Stage<HandoverTiles<HandoverArguments, HandoverLayout, Tiles>, schedule::OnWorkers<0>>>>;

template <class L, class F>
runtime::Status load_handover(F & frame, const Handover & h, int rows, int first_row_block, int row_blocks,
                              float * row_scales) {
    const HandoverArguments a{&h, first_row_block, rows, row_scales};
    return HandoverSchedule<kernels::gemm_w8a8::ChunkTiles<L>>::run(frame, a, row_blocks * kHandoverRanges);
}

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
    const Handover * input;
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
    static int row_blocks(const GemmArguments & a) { return (a.rows + 63) / 64; }
    template <class F>
    static runtime::Status load(F & frame, const GemmArguments & a, int first_row_block, int row_blocks) {
        return load_handover<Gemm>(frame, *a.input, a.rows, first_row_block, row_blocks, a.row_scales);
    }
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

template <class A, HiddenLayout<A> L>
struct Gelu : WriteHidden<L, Activation::kGelu> {
    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<gemm_w8a8::StreamSums<L>> in, schedule::Held<activations::GeluTable> table) {
        WriteHidden<L, Activation::kGelu>::write(a, unit, part, in, table.data);
    }
};

template <class L, template <class, class> class Write>
runtime::Status streamed(runtime::Session & session, const GemmArguments & a) {
    return kernels::gemm_w8a8::run_streamed<L, Write>(session, a);
}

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
struct HeadKeyValues : schedule::Stream {
    using Source = HeadTiles;
    static constexpr runtime::DmaBypass kBypass = runtime::DmaBypass::kDestination;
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

using CausalSchedule = schedule::Pipeline<
    CausalArguments,
    schedule::Chain<
        schedule::Stage<LoadCausalQueries<CausalArguments, CausalLayout>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::SpanScores<CausalArguments, CausalLayout>, schedule::OnDriver<0>, schedule::Ring<6>>,
        schedule::Stage<attention::SpanSoftmax<CausalArguments, CausalLayout>, schedule::OnWorkers<1>,
                        schedule::Ring<6>>,
        schedule::Stage<attention::SpanValues<CausalArguments, CausalLayout>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteCausalRows<CausalArguments, CausalLayout>, schedule::OnWorkers<2>>>>;

runtime::Status causal_attention(runtime::Session & session, const _Float16 * queries, const _Float16 * keys,
                                 const _Float16 * values, int tokens, _Float16 * outputs) {
    const int blocks = (tokens + 31) / 32;
    if (blocks > kMaximumKeyBlocks) return std::unexpected(runtime::Error::kBadParameter);
    const size_t halfwords = static_cast<size_t>(blocks) * kHeadTiles * fp16::kHalfwords;
    const HeadTiles tiles{keys, values, halfwords};
    schedule::Frame<CausalLayout::KeyValues> frame(
        session, schedule::Slots<CausalLayout::KeyValues>{2, 2 * halfwords * sizeof(_Float16)});
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    frame.start<CausalLayout::KeyValues>(tiles, kKvHeads);
    CausalArguments a{queries, blocks, tokens, 0, outputs};
    for (int kv_head = 0; kv_head < kKvHeads; kv_head++) {
        a.kv_head = kv_head;
        if (const runtime::Status status = CausalSchedule::run(frame, a, 2 * blocks); !status) return status;
    }
    return {};
}

struct DecoderWorkspace {
    int capacity;
    int mlp_rows;
    runtime::HeapArray<float> x;
    runtime::HeapArray<float> rope;
    runtime::HeapArray<uint8_t> tiles;
    runtime::HeapArray<float> row_scales;
    runtime::HeapArray<_Float16> queries;
    runtime::HeapArray<_Float16> keys;
    runtime::HeapArray<_Float16> values;
    runtime::HeapArray<_Float16> attention_output;
    runtime::HeapArray<_Float16> hidden;
    runtime::HeapArray<uint16_t> hidden_maxima;
    runtime::HeapArray<float> qkv;
    runtime::HeapArray<float> mlp;
    runtime::HeapArray<float> partials;
    int partial_chunks;
};

constexpr int kMlpChunkRows = 1536;

runtime::Status allocate_decoder(DecoderWorkspace * w, int tokens) {
    if (w->capacity >= tokens && w->x) return {};
    *w = DecoderWorkspace{};
    const size_t rows64 = static_cast<size_t>(tokens + 63) / 64 * 64;
    const size_t blocks = (static_cast<size_t>(tokens) + 31) / 32;
    const size_t chunk64 = rows64 < static_cast<size_t>(kMlpChunkRows) ? rows64 : kMlpChunkRows;
    bool ok = runtime::allocate(w->x, static_cast<size_t>(tokens) * kLlmHidden) &&
              runtime::allocate(w->rope, static_cast<size_t>(tokens) * kRopeValuesPerToken) &&
              runtime::allocate(w->row_scales, rows64 + 64);
    if (tokens > 1) {
        ok = ok && runtime::allocate(w->tiles, rows64 * kLlmHidden) &&
             runtime::allocate(w->queries, static_cast<size_t>(kQueryHeads) * blocks * kHeadTiles * fp16::kHalfwords) &&
             runtime::allocate(w->keys, static_cast<size_t>(kKvHeads) * blocks * kHeadTiles * fp16::kHalfwords) &&
             runtime::allocate(w->values, static_cast<size_t>(kKvHeads) * blocks * kHeadTiles * fp16::kHalfwords) &&
             runtime::allocate(w->attention_output, static_cast<size_t>(tokens) * kQueryWidth) &&
             runtime::allocate(w->hidden, chunk64 * kLlmMlpHidden) &&
             runtime::allocate(w->hidden_maxima, chunk64 * (kLlmMlpHidden / 256));
    } else {
        ok = ok && runtime::allocate(w->qkv, kQkvColumns) && runtime::allocate(w->mlp, kLlmMlpHidden) &&
             runtime::allocate(w->attention_output, kQueryWidth);
    }
    if (!ok) {
        *w = DecoderWorkspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    w->capacity = tokens;
    w->mlp_rows = static_cast<int>(chunk64);
    return {};
}

using LlmFc1 = Gemm<kLlmHidden, kLlmMlpHidden, 32, 32, 24>;
using LlmFc2 = Gemm<kLlmMlpHidden, kLlmHidden, 2, 6, 6>;
static_assert(kMlpChunkRows == 64 * LlmFc1::kChunkBlocks && kMlpChunkRows % (64 * LlmFc2::kChunkBlocks) == 0);

struct KvCache {
    runtime::HeapArray<_Float16> keys[kMaximumKvCacheLayers];
    runtime::HeapArray<_Float16> values[kMaximumKvCacheLayers];
    int layers;
    int capacity;
    int keys_count;
};

runtime::Status run_decoder_layer(runtime::Session & session, const LayerWeights & layer, DecoderWorkspace * w,
                                  int tokens, _Float16 * cache_keys, _Float16 * cache_values, int cache_capacity,
                                  int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    const int blocks = (tokens + 31) / 32;
    const int layout_rows = (tokens + 63) / 64 * 64;
    const QkvArguments qkv{w->row_scales.get(),
                           tokens,
                           layer.part<uint8_t>(layer_part::kQkvWeights),
                           layer.part<float>(layer_part::kQkvScales),
                           w->rope.get(),
                           w->queries.get(),
                           w->keys.get(),
                           w->values.get(),
                           cache_keys,
                           cache_values,
                           cache_capacity,
                           blocks};
    runtime::Status status = normalize_and_multiply<QkvLayout, WriteQkv>(
        session, w->x.get(), nullptr, tokens, layout_rows,
        RmsNorm{layer.part<float>(layer_part::kInputNormGamma), 1e-5f}, w->row_scales.get(), qkv, timer,
        block_stat::kNorm1Microseconds, block_stat::kQkvMicroseconds);
    if (!status) return status;

    status =
        causal_attention(session, w->queries.get(), w->keys.get(), w->values.get(), tokens, w->attention_output.get());
    if (!status) return status;
    timer.lap(block_stat::kAttentionMicroseconds);

    status = vision_transformer::linear<kQueryWidth, kLlmHidden, true>(
        session, w->row_scales.get(), w->attention_output.get(), tokens,
        layer.part<float>(layer_part::kOutputInverseScale),
        {layer.part<uint8_t>(layer_part::kOutputWeights), layer.part<float>(layer_part::kOutputScales)}, nullptr,
        w->x.get());
    if (!status) return status;
    timer.lap(block_stat::kOutputMicroseconds);

    const Handover handover{w->hidden.get(), w->hidden_maxima.get(), kLlmMlpHidden / 32,
                            kLlmMlpHidden / (32 * LlmFc1::kGroup), w->mlp_rows};
    for (int first = 0; first < tokens; first += kMlpChunkRows) {
        const int rows = tokens - first < kMlpChunkRows ? tokens - first : kMlpChunkRows;
        GemmArguments fc1{};
        fc1.row_scales = w->row_scales.get() + first;
        fc1.rows = rows;
        fc1.stream = layer.part<uint8_t>(layer_part::kFc1Weights);
        fc1.column_scales = layer.part<float>(layer_part::kFc1Scales);
        fc1.handover = handover;
        fc1.smoothing = layer.part<float>(layer_part::kFc2InverseScale);
        status = normalize_and_multiply<LlmFc1, ReluSquared>(
            session, w->x.get() + static_cast<size_t>(first) * kLlmHidden, nullptr, rows, (rows + 63) / 64 * 64,
            RmsNorm{layer.part<float>(layer_part::kPostAttentionNormGamma), 1e-5f}, fc1.row_scales, fc1, timer,
            block_stat::kNorm2Microseconds, block_stat::kFc1Microseconds);
        if (!status) return status;

        GemmArguments fc2{};
        fc2.input = &handover;
        fc2.row_scales = w->row_scales.get() + first;
        fc2.rows = rows;
        fc2.stream = layer.part<uint8_t>(layer_part::kFc2Weights);
        fc2.column_scales = layer.part<float>(layer_part::kFc2Scales);
        fc2.out = w->x.get() + static_cast<size_t>(first) * kLlmHidden;
        fc2.stride = kLlmHidden;
        status = streamed<LlmFc2, Accumulate>(session, fc2);
        if (!status) return status;
        timer.lap(block_stat::kFc2Microseconds);
    }
    return {};
}

struct LanguageModelGuard {
    std::atomic<int> in_use;
};

struct VisionGuard {
    std::atomic<int> in_use;
};

struct LanguageModelState {
    KvCache kv_cache;
    DecoderWorkspace prefill;
    DecoderWorkspace decode;
    runtime::GrowingArray<float> logits;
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

void append_to_cache(const KvCache & cache, int layer, int position, const float * keys, const float * values) {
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
        const size_t first = (static_cast<size_t>(head) * cache.capacity + block) * kHeadTiles * fp16::kHalfwords;
        Vector<_Float16> * transposed = vector::vectors(cache.keys[layer].get() + first);
        Vector<_Float16> * lines = vector::vectors(cache.values[layer].get() + first);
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

struct DecodeSlots : schedule::LaneSlots<kDecodePieceBytes> {};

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
        schedule::Lane lane(*lane_ring.data, slots.data, kDecodePieceBytes, runtime::DmaBypass::kBoth);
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
        for (int i = 0; i < schedule::kLaneSlots - 1 && !fetched.done(); i++) push();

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

using DecodeAttentionSchedule =
    schedule::Pipeline<DecodeAttentionArguments,
                       schedule::Chain<schedule::Stage<DecodeItems<DecodeAttentionArguments, DecodeAttentionLayout>,
                                                       schedule::OnWorkers<0>>>>;

void merge_chunks(const DecodeAttentionArguments & a, _Float16 * outputs) {
    for (int head = 0; head < kQueryHeads; head++) {
        float running = 0.0f;
        float total = 0.0f;
        Vector<float> merged[kHeadTiles];
        for (int chunk = 0; chunk < a.chunks; chunk++) {
            const float * partial =
                a.partials + ((static_cast<size_t>(head / 2) * a.chunks + chunk) * 2 + head % 2) * kPartialFloats;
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

runtime::Status decode_attention(runtime::Session & session, const DecodeAttentionArguments & a, _Float16 * outputs) {
    const int items = kKvHeads * a.chunks;
    if (const runtime::Status status =
            DecodeAttentionSchedule::run(session, a, items < schedule::kLanes ? items : schedule::kLanes);
        !status) {
        return status;
    }
    merge_chunks(a, outputs);
    return {};
}

struct DecodeLayer {
    LayerWeights weights;
    const uint8_t * blob_4bit;
    const int32_t * offsets_4bit;

    runtime::Status linear(runtime::Session & session, int stream_part, int scales_part, int part_4bit,
                           const gemv::Row & x, const gemv::Output & y, int k, int n) const {
        if (blob_4bit != nullptr) {
            return gemv::run(session, {gemv::Format::kQ4, k, n, blob_4bit + offsets_4bit[part_4bit], nullptr, x, y});
        }
        return gemv::run(session, {gemv::Format::kInt8, k, n, weights.part<uint8_t>(stream_part),
                                   weights.part<float>(scales_part), x, y});
    }
};

gemv::Row normalized(const float * x, const float * gamma) {
    return {gemv::Row::Kind::kNormalized, x, gamma, 1e-5f, nullptr, nullptr};
}

void prefetch_row_parameters(const float * parameters) {
    vector::prefetch_to_l2(parameters, 128, 128, kLlmHidden * 4 / 128);
}

runtime::Status decode(runtime::Session & session, LanguageModelState & state, const int32_t * references, int layers,
                       const int32_t * head, const int32_t * references_4bit, int layers_4bit, DecoderWorkspace * w,
                       float * logits, int columns, int32_t * statistics) {
    namespace q4 = protocol::cosmos3_edge::llm_layer_4bit_part;
    runtime::StageTimer timer(statistics);
    KvCache & cache = state.kv_cache;
    const int position = cache.keys_count;
    float * x = w->x.get();
    float * qkv = w->qkv.get();
    float * mlp = w->mlp.get();
    _Float16 * attention_rows = w->attention_output.get();
    const float * rope = w->rope.get();
    runtime::Status status;
    const auto layer_weights = [&](int index) {
        const int32_t * reference = references + index * kLlmLayerReferences;
        return LayerWeights{session.model_base(reference[0]) + reference[1], reference + 2};
    };
    const float * head_gamma = reinterpret_cast<const float *>(session.model_base(head[head_reference::kNormSlot]) +
                                                               head[head_reference::kNormOffset]);
    prefetch_row_parameters(layers > 0 ? layer_weights(0).part<float>(layer_part::kInputNormGamma) : head_gamma);

    for (int index = 0; index < layers; index++) {
        const int32_t * reference = references + index * kLlmLayerReferences;
        const int32_t * reference_4bit =
            references_4bit != nullptr ? references_4bit + index * kLlmLayer4BitReferences : nullptr;
        const DecodeLayer layer{
            {session.model_base(reference[0]) + reference[1], reference + 2},
            reference_4bit != nullptr ? session.model_base(reference_4bit[0]) + reference_4bit[1] : nullptr,
            reference_4bit != nullptr ? reference_4bit + 2 : nullptr};

        prefetch_row_parameters(layer.weights.part<float>(layer_part::kOutputInverseScale));
        status = layer.linear(session, layer_part::kQkvWeights, layer_part::kQkvScales, q4::kQkv,
                              normalized(x, layer.weights.part<float>(layer_part::kInputNormGamma)),
                              {qkv, gemv::Epilogue::kStore, nullptr}, kLlmHidden, kQkvColumns);
        if (!status) return status;
        timer.lap(decode_stat::kNormAndQkvMicroseconds);

        for (int h = 0; h < kQueryHeads; h++) rotate_head(qkv + h * kHeadDimensions, rope);
        for (int h = 0; h < kKvHeads; h++) rotate_head(qkv + kQueryWidth + h * kHeadDimensions, rope);
        append_to_cache(cache, index, position, qkv + kQueryWidth, qkv + kQueryWidth + kKvWidth);
        timer.lap(decode_stat::kRopeAndAppendMicroseconds);

        const DecodeAttentionArguments attention{cache.keys[index].get(),
                                                 cache.values[index].get(),
                                                 cache.capacity,
                                                 position + 1,
                                                 (position + kDecodeChunkBlocks * 32) / (kDecodeChunkBlocks * 32),
                                                 qkv,
                                                 w->partials.get()};
        status = decode_attention(session, attention, attention_rows);
        if (!status) return status;
        timer.lap(decode_stat::kAttentionMicroseconds);

        prefetch_row_parameters(layer.weights.part<float>(layer_part::kPostAttentionNormGamma));
        status = layer.linear(session, layer_part::kOutputWeights, layer_part::kOutputScales, q4::kOutput,
                              {gemv::Row::Kind::kHalves, nullptr, nullptr, 0.0f, attention_rows,
                               layer.weights.part<float>(layer_part::kOutputInverseScale)},
                              {x, gemv::Epilogue::kAccumulate, nullptr}, kQueryWidth, kLlmHidden);
        if (!status) return status;
        timer.lap(decode_stat::kOutputMicroseconds);

        status =
            layer.linear(session, layer_part::kFc1Weights, layer_part::kFc1Scales, q4::kFc1,
                         normalized(x, layer.weights.part<float>(layer_part::kPostAttentionNormGamma)),
                         {mlp, gemv::Epilogue::kReluSquared, layer.weights.part<float>(layer_part::kFc2InverseScale)},
                         kLlmHidden, kLlmMlpHidden);
        if (!status) return status;
        timer.lap(decode_stat::kNorm2AndFc1Microseconds);

        prefetch_row_parameters(index + 1 < layers ? layer_weights(index + 1).part<float>(layer_part::kInputNormGamma)
                                                   : head_gamma);
        status = layer.linear(session, layer_part::kFc2Weights, layer_part::kFc2Scales, q4::kFc2,
                              {gemv::Row::Kind::kValues, mlp, nullptr, 0.0f, nullptr, nullptr},
                              {x, gemv::Epilogue::kAccumulate, nullptr}, kLlmMlpHidden, kLlmHidden);
        if (!status) return status;
        timer.lap(decode_stat::kFc2Microseconds);
    }

    const gemv::Row row = normalized(x, head_gamma);
    const gemv::Output out{state.logits.get(), gemv::Epilogue::kStore, nullptr};
    if (references_4bit != nullptr) {
        const int32_t * lm_head = references_4bit + layers_4bit * kLlmLayer4BitReferences;
        status = gemv::run(session, {gemv::Format::kQ4, kLlmHidden, columns,
                                     session.model_base(lm_head[0]) + lm_head[1], nullptr, row, out});
    } else {
        status = gemv::run(session,
                           {gemv::Format::kInt8, kLlmHidden, columns,
                            session.model_base(head[head_reference::kLmHeadSlot]) + head[head_reference::kLmHeadOffset],
                            reinterpret_cast<const float *>(session.model_base(head[head_reference::kScalesSlot]) +
                                                            head[head_reference::kScalesOffset]),
                            row, out});
    }
    timer.lap(decode_stat::kHeadMicroseconds);
    if (!status) return status;
    memcpy(logits, state.logits.get(), static_cast<size_t>(columns) * 4);
    if (layers > 0) cache.keys_count = position + 1;
    return {};
}

struct VisionWorkspace {
    int patches;
    int first_patch;
    int images;
    int layout_rows;
    int image_first_rows[kMaximumImages + 1];
    int image_patches[kMaximumImages];
    runtime::HeapArray<int> patch_of_row;
    runtime::HeapArray<float> x;
    runtime::HeapArray<float> row_scales;
    runtime::HeapArray<float> hidden_scales;
    runtime::HeapArray<uint8_t> shared;
    _Float16 * attention_output;
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
    uint8_t * hidden_tiles;
    _Float16 * projector;
    uint16_t * projector_maxima;
    int batch_capacity;
};

runtime::Status allocate_vision(VisionWorkspace * w, int batch_patches) {
    if (w->batch_capacity >= batch_patches) return {};
    const size_t rows = static_cast<size_t>(batch_patches + 63) / 64 * 64;
    const auto pages = [](size_t bytes) { return (bytes + 4095) / 4096 * 4096; };
    const size_t output_bytes = pages(rows * kVisionHidden * sizeof(_Float16));
    const size_t head_tile_bytes = pages(static_cast<size_t>(kVisionHeads) * (kGroupRows / 32) * kVisionHeadTiles *
                                         fp16::kHalfwords * sizeof(_Float16));
    const size_t tokens64 = kGroupPatches / 4;
    const size_t projector_bytes = pages(tokens64 * kProjectorHidden * sizeof(_Float16));
    const size_t attention_bytes = output_bytes + 3 * head_tile_bytes;
    const size_t hidden_bytes = rows * kVisionMlpHidden;
    const size_t tail_bytes = projector_bytes + tokens64 * (kProjectorHidden / 256) * sizeof(uint16_t);
    const size_t shared_bytes = std::max({attention_bytes, hidden_bytes, tail_bytes});
    w->batch_capacity = 0;
    const bool ok = runtime::allocate(w->patch_of_row, kGroupRows) && runtime::allocate(w->x, rows * kVisionHidden) &&
                    runtime::allocate(w->row_scales, rows + kGroupRows + 64) &&
                    runtime::allocate(w->hidden_scales, rows) && runtime::allocate(w->shared, shared_bytes, 4096);
    if (!ok) return std::unexpected(runtime::Error::kNoMemory);
    uint8_t * shared = w->shared.get();
    w->attention_output = reinterpret_cast<_Float16 *>(shared);
    w->queries = reinterpret_cast<_Float16 *>(shared + output_bytes);
    w->keys = reinterpret_cast<_Float16 *>(shared + output_bytes + head_tile_bytes);
    w->values = reinterpret_cast<_Float16 *>(shared + output_bytes + 2 * head_tile_bytes);
    w->hidden_tiles = shared;
    w->projector = reinterpret_cast<_Float16 *>(shared);
    w->projector_maxima = reinterpret_cast<uint16_t *>(shared + projector_bytes);
    w->batch_capacity = batch_patches;
    return {};
}

runtime::Status set_image_layout(VisionWorkspace * w, int patches, int images, const int32_t * offsets) {
    if (images < 1 || images > kMaximumImages) return std::unexpected(runtime::Error::kBadParameter);
    w->patches = patches;
    w->images = images;
    w->image_first_rows[0] = 0;
    for (int image = 0; image < images; image++) {
        w->image_patches[image] = offsets[image + 1] - offsets[image];
        if (w->image_patches[image] < 1 || w->image_patches[image] > 32 * kVisionKeyBlocks) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
        w->image_first_rows[image + 1] = w->image_first_rows[image] + (w->image_patches[image] + 31) / 32 * 32;
        for (int row = w->image_first_rows[image]; row < w->image_first_rows[image + 1]; row++) {
            const int index = row - w->image_first_rows[image];
            w->patch_of_row[row] = index < w->image_patches[image] ? offsets[image] + index : -1;
        }
    }
    w->layout_rows = w->image_first_rows[images];
    if (w->layout_rows > kGroupRows) return std::unexpected(runtime::Error::kBadParameter);
    return {};
}

struct VisionQkvArguments {
    float * row_scales;
    int rows;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    VisionWorkspace * w;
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
    static VisionWorkspace * w(const VisionQkvArguments & a) { return a.w; }
};

template <class L, class A>
concept VisionQkvOutputLayout = gemm_w8a8::ChunkLayout<L, A> && requires(const A & a) {
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::rows(a) } -> std::convertible_to<int>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::w(a) } -> std::convertible_to<const VisionWorkspace *>;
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
    const VisionWorkspace & w = *L::w(a);
    const int blocks = w.layout_rows / 32;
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
        _Float16 * base = section == 0 ? w.queries : section == 1 ? w.keys : w.values;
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
    const VisionWorkspace * w;
    const int16_t * unit_images;
    const int16_t * unit_blocks;
    int head;
};

struct VisionLayout {
    static constexpr int kDTiles = kVisionHeadTiles;
    struct Queries : fp16::Buffer<kVisionHeadTiles + 1> {};
    struct Scores : fp16::Buffer<kVisionKeyBlocks> {};
    struct Probabilities : fp16::Buffer<kVisionKeyBlocks + 1> {};
    struct Outputs : fp16::Buffer<kVisionHeadTiles> {};
    using KeyValues = HeadKeyValues<VisionAttentionArguments, &VisionAttentionArguments::head>;
    static attention::KeySpans spans(const VisionAttentionArguments & a, int unit, const uint8_t * slot) {
        const int image = a.unit_images[unit];
        const int first = a.w->image_first_rows[image] / 32;
        const int keys = a.w->image_patches[image];
        const size_t value_tiles = static_cast<size_t>(a.w->layout_rows / 32) * kVisionHeadTiles;
        attention::KeySpans k;
        k.count = 1;
        k.scale = 1.0f;
        k.spans[0] = {tiles_at(slot, static_cast<size_t>(first) * kVisionHeadTiles),
                      tiles_at(slot, value_tiles + first),
                      a.w->layout_rows / 32,
                      (keys + 31) / 32,
                      keys,
                      false};
        return k;
    }
    static float * statistics(const VisionAttentionArguments &, int) { return nullptr; }
    static const VisionWorkspace * w(const VisionAttentionArguments & a) { return a.w; }
    static const int16_t * unit_blocks(const VisionAttentionArguments & a) { return a.unit_blocks; }
    static int head(const VisionAttentionArguments & a) { return a.head; }
};

template <class L, class A>
concept VisionHeadLayout = requires(const A & a) {
    { L::w(a) } -> std::convertible_to<const VisionWorkspace *>;
    { L::unit_blocks(a) } -> std::convertible_to<const int16_t *>;
    { L::head(a) } -> std::convertible_to<int>;
};

template <class A, VisionHeadLayout<A> L>
    requires attention::Shaped<L>
struct LoadVisionQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> out) {
        const int block = L::unit_blocks(a)[unit.index];
        const Vector<_Float16> * tiles =
            vector::vectors(L::w(a)->queries + (static_cast<size_t>(L::head(a)) * (L::w(a)->layout_rows / 32) + block) *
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
        const VisionWorkspace & w = *L::w(a);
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
            const int patch = w.patch_of_row[32 * block + r];
            if (patch < 0) continue;
            uint8_t * row = reinterpret_cast<uint8_t *>(w.attention_output +
                                                        static_cast<size_t>(w.first_patch + patch) * kVisionHidden);
            vector::store_unaligned(row + first_byte, low[r]);
            vector::store_masked(row + (first_byte + 128) / 128 * 128, mask, rotate_right_bytes(high[r], 128 - tail));
        }
    }
};

using VisionAttentionSchedule = schedule::Pipeline<
    VisionAttentionArguments,
    schedule::Chain<schedule::Stage<LoadVisionQueries<VisionAttentionArguments, VisionLayout>, schedule::OnWorkers<0>,
                                    schedule::Ring<3>>,
                    schedule::Stage<attention::SpanScores<VisionAttentionArguments, VisionLayout>,
                                    schedule::OnDriver<0>, schedule::Ring<6>>,
                    schedule::Stage<attention::SpanSoftmax<VisionAttentionArguments, VisionLayout>,
                                    schedule::OnWorkers<1>, schedule::Ring<6>>,
                    schedule::Stage<attention::SpanValues<VisionAttentionArguments, VisionLayout>,
                                    schedule::OnDriver<1>, schedule::Ring<3>>,
                    schedule::Stage<WriteVisionRows<VisionAttentionArguments, VisionLayout>, schedule::OnWorkers<2>>>>;

struct VisionUnits {
    int16_t images[kGroupRows / 32];
    int16_t blocks[kGroupRows / 32];
};

runtime::Status vision_attention(runtime::Session & session, VisionWorkspace * w) {
    VisionUnits * units = session.state<VisionUnits>();
    if (units == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    int count = 0;
    for (int image = 0; image < w->images; image++) {
        for (int row = w->image_first_rows[image]; row < w->image_first_rows[image + 1]; row += 32) {
            units->images[count] = static_cast<int16_t>(image);
            units->blocks[count++] = static_cast<int16_t>(row / 32);
        }
    }
    const size_t halfwords = static_cast<size_t>(w->layout_rows / 32) * kVisionHeadTiles * fp16::kHalfwords;
    const HeadTiles tiles{w->keys, w->values, halfwords};
    schedule::Frame<VisionLayout::KeyValues> frame(
        session, schedule::Slots<VisionLayout::KeyValues>{2, 2 * halfwords * sizeof(_Float16)});
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    frame.start<VisionLayout::KeyValues>(tiles, kVisionHeads);
    VisionAttentionArguments a{w, units->images, units->blocks, 0};
    for (int head = 0; head < kVisionHeads; head++) {
        a.head = head;
        if (const runtime::Status status = VisionAttentionSchedule::run(frame, a, count); !status) return status;
    }
    return {};
}

runtime::Status run_vision_attention(runtime::Session & session, const LayerWeights & layer, VisionWorkspace * w,
                                     int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    const VisionQkvArguments qkv{w->row_scales.get(),
                                 w->layout_rows,
                                 layer.part<uint8_t>(vision_part::kQkvWeights),
                                 layer.part<float>(vision_part::kQkvScales),
                                 layer.part<float>(vision_part::kQkvBias),
                                 w};
    runtime::Status status = normalize_and_multiply<VisionQkvLayout, WriteVisionQkv>(
        session, w->x.get() + static_cast<size_t>(w->first_patch) * kVisionHidden, w->patch_of_row.get(),
        w->layout_rows, w->layout_rows,
        LayerNorm{layer.part<float>(vision_part::kNorm1Gamma), layer.part<float>(vision_part::kNorm1Beta), 1e-6f},
        w->row_scales.get(), qkv, timer, block_stat::kNorm1Microseconds, block_stat::kQkvMicroseconds);
    if (!status) return status;

    status = vision_attention(session, w);
    if (!status) return status;
    timer.lap(block_stat::kAttentionMicroseconds);
    statistics[vision_stat::kLayersMicroseconds] += timer.elapsed();
    return {};
}

runtime::Status run_vision_rows(runtime::Session & session, const LayerWeights & layer, VisionWorkspace * w,
                                int patches, int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    runtime::Status status = vision_transformer::linear<kVisionHidden, kVisionHidden, true>(
        session, w->row_scales.get(), w->attention_output, patches, layer.part<float>(vision_part::kOutputInverseScale),
        {layer.part<uint8_t>(vision_part::kOutputWeights), layer.part<float>(vision_part::kOutputScales)},
        layer.part<float>(vision_part::kOutputBias), w->x.get());
    if (!status) return status;
    timer.lap(block_stat::kOutputMicroseconds);

    const vision_transformer::MlpWeights mlp{
        layer.part<float>(vision_part::kNorm2Gamma),
        layer.part<float>(vision_part::kNorm2Beta),
        {layer.part<uint8_t>(vision_part::kFc1Weights), layer.part<float>(vision_part::kFc1Scales)},
        layer.part<float>(vision_part::kFc1Bias),
        {layer.part<uint8_t>(vision_part::kFc2Weights), layer.part<float>(vision_part::kFc2Scales)},
        layer.part<float>(vision_part::kFc2Bias),
        layer.part<float>(vision_part::kFc2InverseScale)};
    status = vision_transformer::mlp<kVisionHidden, kVisionMlpHidden>(
        session, {w->x.get(), patches, w->row_scales.get(), w->hidden_tiles, w->hidden_scales.get()}, mlp, 1e-6f,
        vector::GeluForm::kTanh, statistics);
    if (!status) return status;
    statistics[vision_stat::kLayersMicroseconds] += timer.elapsed();
    return {};
}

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

runtime::Status run_vision_tail(runtime::Session & session, const LayerWeights & layer, VisionWorkspace * w,
                                const float * x, int patches, float * y, int32_t * statistics) {
    if (patches % 4 != 0) return std::unexpected(runtime::Error::kBadParameter);
    runtime::StageTimer timer(statistics);
    const int tokens = patches / 4;
    const Handover handover{w->projector, w->projector_maxima, kProjectorHidden / 32,
                            kProjectorHidden / (32 * TailFc1::kGroup), kGroupPatches / 4};
    {
        schedule::Frame<activations::GeluTable> table(session);
        if (const runtime::Status placed = table.status(); !placed) return placed;
        vector::place_gelu_table(table.get<activations::GeluTable>(), vector::GeluForm::kErf);
        GemmArguments fc1{};
        fc1.row_scales = w->row_scales.get();
        fc1.rows = tokens;
        fc1.stream = layer.part<uint8_t>(tail_part::kFc1Weights);
        fc1.column_scales = layer.part<float>(tail_part::kFc1Scales);
        fc1.bias = layer.part<float>(tail_part::kFc1Bias);
        fc1.handover = handover;
        fc1.smoothing = layer.part<float>(tail_part::kFc2InverseScale);
        const TailNorm norm{layer.part<float>(tail_part::kPostNormGamma), layer.part<float>(tail_part::kPostNormBeta),
                            layer.part<float>(tail_part::kMergerNormGamma),
                            layer.part<float>(tail_part::kMergerNormBeta)};
        const runtime::Status status = normalize_and_multiply<TailFc1, Gelu>(
            table, x, nullptr, tokens, (tokens + 63) / 64 * 64, norm, w->row_scales.get(), fc1, timer,
            vision_stat::kTailMicroseconds, vision_stat::kTailMicroseconds);
        if (!status) return status;
    }
    GemmArguments fc2{};
    fc2.input = &handover;
    fc2.row_scales = w->row_scales.get();
    fc2.rows = tokens;
    fc2.stream = layer.part<uint8_t>(tail_part::kFc2Weights);
    fc2.column_scales = layer.part<float>(tail_part::kFc2Scales);
    fc2.bias = layer.part<float>(tail_part::kFc2Bias);
    fc2.out = y;
    fc2.stride = kOutputWidth;
    const runtime::Status status = streamed<TailFc2, Assign>(session, fc2);
    if (!status) return status;
    timer.lap(vision_stat::kTailMicroseconds);
    return {};
}

}

runtime::Status run_prefill(runtime::Session & session, const PrefillArguments & arguments) {
    const int layers = arguments.layers;
    if (layers < 1 || arguments.tokens < 1 || (arguments.tokens + 31) / 32 > kMaximumKeyBlocks) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    for (int index = 0; index < layers; index++) {
        if (!layer_in_model(session, arguments.references + index * kLlmLayerReferences)) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
    }
    LanguageModelGuard * guard = session.state<LanguageModelGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    KvCache & cache = state->kv_cache;
    if (cache.layers > 0 && arguments.tokens > cache.capacity * 32)
        return std::unexpected(runtime::Error::kBadParameter);
    DecoderWorkspace * w = &state->prefill;
    if (const runtime::Status allocated = allocate_decoder(w, arguments.tokens); !allocated) return allocated;

    const int tokens = arguments.tokens;
    runtime::Status status =
        runtime::copy_memory(session, w->x.get(), arguments.x, static_cast<size_t>(tokens) * kLlmHidden * 4);
    if (!status) return status;
    for (int token = 0; token < tokens; token++) {
        Vector<float> * row = vector::vectors(w->rope.get() + static_cast<size_t>(token) * kRopeValuesPerToken);
        const float * cosines = arguments.rope + static_cast<size_t>(token) * 64;
        const float * sines = arguments.rope + static_cast<size_t>(tokens + token) * 64;
        row[0] = vector::load_unaligned(cosines);
        row[1] = vector::load_unaligned(cosines + 32);
        row[2] = vector::load_unaligned(sines);
        row[3] = vector::load_unaligned(sines + 32);
    }

    runtime::StageTimer timer(arguments.statistics);
    for (int index = 0; index < layers; index++) {
        const runtime::Result<LayerWeights> layer =
            layer_in_model(session, arguments.references + index * kLlmLayerReferences);
        if (!layer) return std::unexpected(layer.error());
        const bool cached = index < cache.layers;
        status = run_decoder_layer(session, *layer, w, tokens, cached ? cache.keys[index].get() : nullptr,
                                   cached ? cache.values[index].get() : nullptr, cache.capacity, arguments.statistics);
        if (!status) return status;
    }
    timer.lap(prefill_stat::kLayersMicroseconds);

    status = runtime::copy_memory(
        session, arguments.y,
        arguments.all_rows ? w->x.get() : w->x.get() + static_cast<size_t>(tokens - 1) * kLlmHidden,
        static_cast<size_t>(arguments.all_rows ? tokens : 1) * kLlmHidden * 4);
    if (!status) return status;
    if (cache.layers > 0) cache.keys_count = tokens;
    return {};
}

runtime::Status run_decode_step(runtime::Session & session, const DecodeStepArguments & arguments) {
    LanguageModelGuard * guard = session.state<LanguageModelGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const KvCache & cache = state->kv_cache;
    const int layers = arguments.layers;
    if (layers < 0 || (layers > 0 && (layers > cache.layers || cache.keys_count >= cache.capacity * 32))) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    for (int index = 0; index < layers; index++) {
        if (!layer_in_model(session, arguments.references + index * kLlmLayerReferences)) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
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
    }
    const int32_t * head = arguments.head;
    if (!session.model_mapped(head[head_reference::kNormSlot]) ||
        (!decode_4bit && (!session.model_mapped(head[head_reference::kLmHeadSlot]) ||
                          !session.model_mapped(head[head_reference::kScalesSlot])))) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    const int columns = head[head_reference::kColumns];
    DecoderWorkspace * w = &state->decode;
    if (const runtime::Status allocated = allocate_decoder(w, 1); !allocated) return allocated;
    const int chunks = (cache.capacity + kDecodeChunkBlocks - 1) / kDecodeChunkBlocks;
    if (cache.layers > 0 && w->partial_chunks < chunks) {
        w->partial_chunks = 0;
        if (!runtime::allocate(w->partials, static_cast<size_t>(kKvHeads) * chunks * 2 * kPartialFloats)) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
        w->partial_chunks = chunks;
    }
    if (columns % 32 != 0 || state->logits.reserve(columns) == nullptr)
        return std::unexpected(runtime::Error::kNoMemory);
    for (int v = 0; v < kLlmHidden / 32; v++)
        vector::vectors(w->x.get())[v] = vector::load_unaligned(arguments.x + 32 * v);
    for (int v = 0; v < kRopeValuesPerToken / 32; v++) {
        vector::vectors(w->rope.get())[v] = vector::load_unaligned(arguments.rope + 32 * v);
    }
    return decode(session, *state, arguments.references, layers, head, arguments.references_4bit, layers_4bit, w,
                  arguments.logits, columns, arguments.statistics);
}

runtime::Status run_vision_encoder(runtime::Session & session, const VisionEncoderArguments & arguments) {
    const runtime::Result<LayerWeights> tail = layer_in_model(session, arguments.tail);
    if (!tail) return std::unexpected(tail.error());
    for (int index = 0; index < arguments.layers; index++) {
        if (!layer_in_model(session, arguments.references + index * kVisionLayerReferences)) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
    }
    VisionGuard * guard = session.state<VisionGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    VisionWorkspace * w = session.state<VisionWorkspace>();
    if (w == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    runtime::StageTimer workspace_timer(arguments.statistics);
    const int total = arguments.image_offsets[arguments.images];
    runtime::Status status = allocate_vision(w, total < kBatchPatches ? total : kBatchPatches);
    workspace_timer.lap(vision_stat::kWorkspaceMicroseconds);
    if (!status) return status;

    int32_t offsets[kMaximumImages + 1];
    int group_first[kBatchPatches / 32 + 1];
    for (int first = 0; first < arguments.images;) {
        runtime::StageTimer setup_timer(arguments.statistics);
        int end = first + 1;
        while (end < arguments.images &&
               arguments.image_offsets[end + 1] - arguments.image_offsets[first] <= kBatchPatches) {
            end++;
        }
        const int batch_patches = arguments.image_offsets[end] - arguments.image_offsets[first];
        if (batch_patches > kBatchPatches) return std::unexpected(runtime::Error::kBadParameter);
        int groups = 0;
        for (int g = first; g < end; groups++) {
            group_first[groups] = g;
            int e = g + 1;
            while (e < end && arguments.image_offsets[e + 1] - arguments.image_offsets[g] <= kGroupPatches &&
                   e - g < kMaximumImages) {
                e++;
            }
            if ((arguments.image_offsets[e] - arguments.image_offsets[g]) % 4 != 0) {
                return std::unexpected(runtime::Error::kBadParameter);
            }
            g = e;
        }
        group_first[groups] = end;
        status = runtime::copy_memory(session, w->x.get(),
                                      arguments.x + static_cast<size_t>(arguments.image_offsets[first]) * kVisionHidden,
                                      static_cast<size_t>(batch_patches) * kVisionHidden * 4);
        if (!status) return status;
        setup_timer.lap(vision_stat::kGroupSetupMicroseconds);

        const auto use_group = [&](int g) {
            const int a = group_first[g];
            const int b = group_first[g + 1];
            for (int image = a; image <= b; image++)
                offsets[image - a] = arguments.image_offsets[image] - arguments.image_offsets[a];
            w->first_patch = arguments.image_offsets[a] - arguments.image_offsets[first];
            return set_image_layout(w, offsets[b - a], b - a, offsets);
        };
        for (int index = 0; index < arguments.layers; index++) {
            const runtime::Result<LayerWeights> layer =
                layer_in_model(session, arguments.references + index * kVisionLayerReferences);
            if (!layer) return std::unexpected(layer.error());
            for (int g = 0; g < groups; g++) {
                status = use_group(g);
                if (!status) return status;
                status = run_vision_attention(session, *layer, w, arguments.statistics);
                if (!status) return status;
            }
            status = run_vision_rows(session, *layer, w, batch_patches, arguments.statistics);
            if (!status) return status;
        }
        for (int g = 0; g < groups; g++) {
            const int a = group_first[g];
            const int patches = arguments.image_offsets[group_first[g + 1]] - arguments.image_offsets[a];
            const int batch_first = arguments.image_offsets[a] - arguments.image_offsets[first];
            status = run_vision_tail(
                session, *tail, w, w->x.get() + static_cast<size_t>(batch_first) * kVisionHidden, patches,
                arguments.y + static_cast<size_t>(arguments.image_offsets[a] / 4) * kOutputWidth, arguments.statistics);
            if (!status) return status;
        }
        first = end;
    }
    return {};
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

runtime::Status prepare_workspaces(runtime::Session & session, int prefill_tokens) {
    LanguageModelGuard * guard = session.state<LanguageModelGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (prefill_tokens > 0) {
        if (const runtime::Status allocated = allocate_decoder(&state->prefill, prefill_tokens); !allocated)
            return allocated;
    }
    return allocate_decoder(&state->decode, 1);
}

}
