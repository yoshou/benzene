#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/kernels/gemm_w8a8.h"
#include "dsp/primitives/gemm_w8a8/stream.h"
#include "dsp/primitives/gemm_w8a8/write.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::models::cosmos3_edge {

namespace gemm_w8a8 = primitives::gemm_w8a8;
namespace int8 = tile::int8;
namespace w8a8 = kernels::gemm_w8a8;
using vector::Vector;
using vector::VectorPair;

constexpr int row_blocks_of(int rows) {
    return (rows + 63) / 64;
}

template <int kK, class Norm>
struct NormValues {
    Norm norm;
    int count;
    size_t input_offset = 0;
    int scales_offset = 0;
    int map_index = 0;
    int first_block = 0;
    int blocks = 0;
};

struct NormInput {
    using Element = float;
};

struct NormRowScales {
    using Element = float;
};

template <int kK, class Norm, class... Map>
using NormUses = schedule::Placed<NormValues<kK, Norm>, schedule::Reads<NormInput>, schedule::Reads<Map>...,
                                  schedule::Writes<NormRowScales>>;

template <int kK, class Norm, class Tiles, class... Map>
struct NormTiles {
    static_assert(sizeof...(Map) <= 1);
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr size_t kQuadBytes = static_cast<size_t>(4) * kK * sizeof(float);
    using Uses = NormUses<kK, Norm, Map...>;

    struct QuadSlots : schedule::LaneSlots<kQuadBytes, schedule::kLaneSlots> {};
    struct QuadScratch : schedule::Scratch<Vector<_Float16>, 4 * kK / 64> {};

    static int units(const NormValues<kK, Norm> & a) { return a.blocks; }

    static const int * row_map(const Uses & a) {
        const int * rows = nullptr;
        ((rows = Map::rows(a.template read<Map>(), a.map_index)), ...);
        return rows;
    }

    static int row_of(const int * rows, int count, int r) {
        if (r >= count) return -1;
        if constexpr (sizeof...(Map) > 0) {
            return rows[r];
        } else {
            return r;
        }
    }

    static void run(const Uses & a, schedule::Unit unit, schedule::HeldOut<Tiles> chunk_tiles,
                    schedule::Local<QuadScratch> scratch, schedule::Local<schedule::LaneRing> lane_ring,
                    schedule::Local<QuadSlots> slots) {
        schedule::Lane lane(*lane_ring.data, slots, runtime::DmaBypass::kDestination);
        runtime::DmaRing & ring = lane.ring();
        Vector<uint8_t> * tiles = chunk_tiles.data + static_cast<size_t>(unit.index) * (kK / 32) * int8::kVectors;
        const float * x = a.template read<NormInput>() + a.input_offset;
        const int * rows = row_map(a);
        float * row_scales = a.template write<NormRowScales>() + a.scales_offset;
        const int block = a.first_block + unit.index;
        int pushed[16];
        const auto push = [&](int quad) {
            pushed[quad] = 0;
            for (int r = 0; r < 4; r++) {
                const int row = row_of(rows, a.count, 64 * block + 4 * quad + r);
                if (row < 0) continue;
                ring.push_contiguous(lane.slot(quad) + static_cast<size_t>(r) * kK * sizeof(float),
                                     x + static_cast<size_t>(row) * kK, kK * sizeof(float));
                pushed[quad]++;
            }
        };
        for (int quad = 0; quad < QuadSlots::kSlots - 1; quad++) push(quad);
        for (int quad = 0; quad < 16; quad++) {
            if (quad + QuadSlots::kSlots - 1 < 16) push(quad + QuadSlots::kSlots - 1);
            for (int i = 0; i < pushed[quad]; i++) ring.pop();
            const int first = 64 * block + 4 * quad;
            Vector<float> * inputs[4];
            Vector<_Float16> * outputs[4];
            const Vector<_Float16> * quad_rows[4];
            for (int r = 0; r < 4; r++) {
                outputs[r] = scratch.data + r * (kK / 64);
                quad_rows[r] = outputs[r];
                inputs[r] = vector::vectors(reinterpret_cast<float *>(lane.slot(quad)) + static_cast<size_t>(r) * kK);
            }
            float scales[4];
            if (pushed[quad] > 0) {
                a.norm.template quantize<kK>(inputs, pushed[quad], outputs, tiles + quad, scales);
            } else {
                int8::quantize_quad<kK>(quad_rows, 0, tiles + quad, scales);
            }
            for (int r = 0; r < 4; r++) row_scales[first + r] = scales[r];
        }
    }
};

template <int kK, class Norm, class Tiles, class... Map>
using NormSchedule = schedule::WorkerPipeline<NormUses<kK, Norm, Map...>, NormTiles<kK, Norm, Tiles, Map...>>;

constexpr int kHandoverRanges = 8;

constexpr int kHandoverPieceBlocks = 8;
constexpr size_t kHandoverPieceBytes = static_cast<size_t>(kHandoverPieceBlocks) * 32 * 64 * sizeof(_Float16);

struct HandoverSlots : schedule::LaneSlots<kHandoverPieceBytes, schedule::kLaneSlots> {};

struct HandoverValues {
    int blocks;
    int groups;
    int maxima_rows;
    int rows;
    int scales_offset = 0;
    int first_row_block = 0;
    int row_blocks = 0;
};

struct HandoverHalves {
    using Element = _Float16;
};

struct HandoverMaxima {
    using Element = uint16_t;
};

struct HandoverRowScales {
    using Element = float;
};

using HandoverUses = schedule::Placed<HandoverValues, schedule::Reads<HandoverHalves>, schedule::Reads<HandoverMaxima>,
                                      schedule::Writes<HandoverRowScales>>;

inline void handover_tiles(const HandoverUses & a, int row_block, int first, int end, uint8_t * tiles,
                           float * row_scales, runtime::DmaRing & lane_ring, uint8_t * slots) {
    Vector<int16_t> maximum = Vector<int16_t>::zero();
    for (int g = 0; g < a.groups; g++) {
        maximum = max(maximum, vector::load(reinterpret_cast<const int16_t *>(a.read<HandoverMaxima>()) +
                                            static_cast<size_t>(g) * a.maxima_rows + 64 * row_block));
    }
    alignas(128) uint16_t bits[64];
    vector::store(bits, vector::reinterpret<uint16_t>(maximum));
    uint32_t inverse[64];
    for (int r = 0; r < 64; r++) {
        const bool valid = 64 * row_block + r < a.rows;
        const vector::Int8Scale scale = valid ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
        inverse[r] = scale.inverse_bits;
        if (row_scales != nullptr) row_scales[64 * row_block + r] = scale.scale;
    }

    schedule::Lane lane(lane_ring, schedule::Local<HandoverSlots>{slots}, runtime::DmaBypass::kDestination);
    runtime::DmaRing & ring = lane.ring();
    const _Float16 * values = a.read<HandoverHalves>() + (static_cast<size_t>(row_block) * a.blocks + first) * 32 * 64;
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

template <class Tiles>
struct HandoverTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HandoverValues & a) { return a.row_blocks * kHandoverRanges; }

    static void run(const HandoverUses & a, schedule::Unit unit, schedule::HeldOut<Tiles> chunk_tiles,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<HandoverSlots> slots) {
        const int block = unit.index / kHandoverRanges;
        const int range = unit.index % kHandoverRanges;
        handover_tiles(
            a, a.first_row_block + block, range * a.blocks / kHandoverRanges, (range + 1) * a.blocks / kHandoverRanges,
            reinterpret_cast<uint8_t *>(chunk_tiles.data) + static_cast<size_t>(block) * a.blocks * int8::kBytes,
            range == 0 ? a.write<HandoverRowScales>() + a.scales_offset : nullptr, *lane_ring.data, slots.data);
    }
};

template <class Tiles>
using HandoverSchedule = schedule::WorkerPipeline<HandoverUses, HandoverTiles<Tiles>>;

enum class Activation : uint8_t { kReluSquared, kGelu };

template <class L, class A>
concept HiddenLayout = gemm_w8a8::ChunkLayout<L, A> && requires(const A & a) {
    { L::halves(a) } -> std::convertible_to<_Float16 *>;
    { L::maxima(a) } -> std::convertible_to<uint16_t *>;
    { L::maxima_rows(a) } -> std::convertible_to<int>;
    { L::row_scales(a) } -> std::convertible_to<const float *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::bias(a) } -> std::convertible_to<const float *>;
    { L::relu_smoothing(a) } -> std::convertible_to<const float *>;
    { L::gelu_smoothing(a) } -> std::convertible_to<const _Float16 *>;
};

template <class L, Activation kActivation>
struct WriteHidden {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <class A, int kParts>
        requires HiddenLayout<L, A>
    static void write(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                      schedule::In<gemm_w8a8::StreamSums<L>> in, const _Float16 * table) {
        const int block = gemm_w8a8::stream_row_block<L>(a, unit.index);
        const int column_block = gemm_w8a8::stream_column_block<L>(a, unit.index);
        const int column = 32 * column_block;
        uint16_t * maxima =
            L::maxima(a) + static_cast<size_t>(column_block / L::kGroup) * L::maxima_rows(a) + 64 * block;
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        Vector<int16_t> part_maxima = Vector<int16_t>::zero();
        auto * sums = const_cast<Vector<uint8_t> *>(in.data);
        Vector<_Float16> * out =
            vector::vectors(L::halves(a) + (static_cast<size_t>(block) * (L::kN / 32) + column_block) * 32 * 64);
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
                    const auto smoothing = vector::vectors(L::gelu_smoothing(a))[column_block + b];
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
                    const Vector<float> s = vector::load(L::relu_smoothing(a) + column + 32 * b);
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

struct GemmValues {
    int scales_offset;
    int rows;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    size_t output_offset;
    int stride;
    int maxima_rows;
    const float * relu_smoothing;
    const _Float16 * gelu_smoothing;
};

struct GemmRowScales {
    using Element = float;
};

struct GemmOutput {
    using Element = float;
};

using HiddenUses = schedule::Placed<w8a8::ChunkArguments<GemmValues>, schedule::Reads<GemmRowScales>,
                                    schedule::Writes<HandoverHalves>, schedule::Writes<HandoverMaxima>>;

template <bool kAccumulate>
using RowsUses =
    schedule::Placed<w8a8::ChunkArguments<GemmValues>, schedule::Reads<GemmRowScales>,
                     std::conditional_t<kAccumulate, schedule::Updates<GemmOutput>, schedule::Writes<GemmOutput>>>;

template <int kKValue, int kNValue, int kGroupValue, int kSliceBlocksValue, int kChunkBlocksValue>
struct Gemm {
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    static constexpr int kGroup = kGroupValue;
    static constexpr int kSliceBlocks = kSliceBlocksValue;
    static constexpr int kChunkBlocks = kChunkBlocksValue;
    static const uint8_t * stream(const GemmValues & a) { return a.stream; }
    static int rows(const GemmValues & a) { return a.rows; }
    template <class A>
    static const float * row_scales(const A & a) {
        return a.template read<GemmRowScales>() + a.scales_offset;
    }
    static const float * column_scales(const GemmValues & a) { return a.column_scales; }
    static const float * bias(const GemmValues & a) { return a.bias; }
    template <class A>
    static float * out(const A & a) {
        return a.template write<GemmOutput>() + a.output_offset;
    }
    static int out_stride(const GemmValues & a) { return a.stride; }
    template <class A>
    static _Float16 * halves(const A & a) {
        return a.template write<HandoverHalves>();
    }
    template <class A>
    static uint16_t * maxima(const A & a) {
        return a.template write<HandoverMaxima>();
    }
    static int maxima_rows(const GemmValues & a) { return a.maxima_rows; }
    static const float * relu_smoothing(const GemmValues & a) { return a.relu_smoothing; }
    static const _Float16 * gelu_smoothing(const GemmValues & a) { return a.gelu_smoothing; }
};

template <class A, class L>
using Accumulate = gemm_w8a8::StreamWriteRows<A, L, true>;
template <class A, class L>
using Assign = gemm_w8a8::StreamWriteRows<A, L, false>;

template <int kK, class NormValue, class A>
struct NormMultiply {
    using Norm = NormValue;
    using Gemm = A;
    NormValues<kK, NormValue> norm;
    A gemm;
    int row_blocks;
};

template <class A>
struct HandoverMultiply {
    using Gemm = A;
    HandoverValues handover;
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
    static NormValues<L::kK, typename V::Norm> of(const V & a, int chunk) {
        NormValues<L::kK, typename V::Norm> n = a.norm;
        n.first_block = chunk * L::kChunkBlocks;
        n.blocks = a.row_blocks - n.first_block < L::kChunkBlocks ? a.row_blocks - n.first_block : L::kChunkBlocks;
        return n;
    }
};

template <class L, class V>
struct HandoverChunk {
    static HandoverValues of(const V & a, int chunk) {
        HandoverValues h = a.handover;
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

template <class L, class V, class A, template <class, class> class Write, class... Ts>
using GemmEntry = schedule::Bound<w8a8::StreamSchedule<A, L, Write>, GemmChunk<L, V>, Ts...>;

template <class L, class V, class GemmBound, class Input, class RowScales, class... Map>
using NormMultiplyEntries = schedule::Sequence<
    schedule::Start<w8a8::SliceStream<typename V::Gemm, L>, WeightsFeed<L, V>>,
    schedule::Repeat<StreamChunks<L, V>,
                     schedule::Bound<NormSchedule<L::kK, typename V::Norm, w8a8::ChunkTiles<L>, Map...>,
                                     NormChunk<L, V>, Input, Map..., RowScales>,
                     GemmBound>>;

template <class L, class V, class GemmBound, class Halves, class Maxima, class RowScales>
using HandoverMultiplyEntries =
    schedule::Sequence<schedule::Start<w8a8::SliceStream<typename V::Gemm, L>, WeightsFeed<L, V>>,
                       schedule::Repeat<StreamChunks<L, V>,
                                        schedule::Bound<HandoverSchedule<w8a8::ChunkTiles<L>>, HandoverChunk<L, V>,
                                                        Halves, Maxima, RowScales>,
                                        GemmBound>>;

}
