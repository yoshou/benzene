#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dsp/models/cosmos3_edge/cosmos3_edge.h"
#include "dsp/models/cosmos3_edge/language_model.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/primitives/gemv.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::cosmos3_edge {
namespace {

namespace fp16 = tile::fp16;
namespace gemv = primitives::gemv;
namespace q4_part = protocol::cosmos3_edge::llm_layer_4bit_part;
namespace head_reference = protocol::cosmos3_edge::llm_head_reference;
using protocol::cosmos3_edge::Decode4BitFormat;
using protocol::cosmos3_edge::decode_4bit_stream_bytes;
using protocol::cosmos3_edge::kLlmLayer4BitReferences;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

constexpr int kPlannedDecodeChunks = 3;
constexpr int kPlannedColumns = 131072;

static_assert(kLlmHidden % 256 == 0 && kQueryWidth % 256 == 0 && kLlmMlpHidden % 256 == 0 &&
              kLlmMlpHidden <= gemv::kMaximumK && kQkvColumns % 32 == 0);

void rotate_head(float * head, const float * rope) {
    Vector<float> * v = vector::vectors(head);
    for (int pair = 0; pair < 2; pair++) rotate_pair(v[2 * pair], v[2 * pair + 1], rope + 32 * pair);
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

struct DecodeSlots : schedule::LaneSlots<kDecodePieceBytes, schedule::kLaneSlots> {};

struct DecodeScores : schedule::Scratch<Vector<_Float16>, 2 * 16> {};

struct DecodePieces {
    const DecodeAttentionArguments * a;
    int unit;
    int item = 0;
    int phase = 0;
    int batch = 0;

    int global_item() const { return unit + item * schedule::kLanes; }
    bool done() const { return global_item() >= kKvHeads * a->chunks; }
    int first_block() const { return global_item() % a->chunks * kDecodeChunkBlocks; }
    int blocks() const {
        const int left = (a->keys_count + 31) / 32 - first_block();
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

struct DecodeItems {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlockVectors = kHeadTiles * 16;

    static int units(const DecodeAttentionArguments & a) {
        const int items = kKvHeads * a.chunks;
        return items < schedule::kLanes ? items : schedule::kLanes;
    }

    static void run(const DecodeAttentionArguments & a, schedule::Unit unit, schedule::Local<DecodeScores> scratch,
                    schedule::Local<schedule::LaneRing> lane_ring, schedule::Local<DecodeSlots> slots) {
        schedule::Lane lane(*lane_ring.data, slots, runtime::DmaBypass::kBoth);
        runtime::DmaRing & ring = lane.ring();
        const int newest = (a.keys_count - 1) / 32;
        DecodePieces fetched{&a, unit.index};
        int pushed = 0;
        const auto push = [&]() {
            const int first = fetched.first_block() + kDecodeBatch * fetched.batch;
            const int count = fetched.batch_blocks();
            const _Float16 * source =
                (fetched.phase == 0 ? a.keys : a.values) +
                (static_cast<size_t>(fetched.global_item() / a.chunks) * a.capacity + first) * kHeadTiles *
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
        for (DecodePieces piece{&a, unit.index}; !piece.done(); piece.next()) {
            if (!fetched.done()) push();
            ring.pop();
            const Vector<_Float16> * tiles = reinterpret_cast<const Vector<_Float16> *>(lane.slot(popped++));
            const int kv_head = piece.global_item() / a.chunks;
            const int count = piece.batch_blocks();
            if (piece.phase == 0) {
                if (piece.batch == 0) {
                    for (int q = 0; q < 2; q++) {
                        const Vector<float> * query =
                            vector::vectors(a.queries + (2 * kv_head + q) * kHeadDimensions);
                        vector::vectors(reinterpret_cast<_Float16 *>(pairs[q]))[0] = to_float16(query[0], query[1]);
                        vector::vectors(reinterpret_cast<_Float16 *>(pairs[q]))[1] = to_float16(query[2], query[3]);
                    }
                }
                scores(tiles, count, pairs, scale, scratch.data + piece.batch * kDecodeBatch / 2);
                if (piece.batch + 1 == piece.batches()) {
                    softmax(scratch.data, a.keys_count - 32 * piece.first_block(), statistics);
#pragma clang loop unroll(full)
                    for (int t = 0; t < kHeadTiles; t++) out[0][t] = out[1][t] = Vector<float>::zero();
                }
            } else {
                values(tiles, count, scratch.data, piece.batch, out);
                if (piece.batch + 1 == piece.batches()) {
                    for (int q = 0; q < 2; q++) {
                        float * partial =
                            a.partials + (static_cast<size_t>(piece.global_item()) * 2 + q) * kPartialFloats;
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

using DecodeAttentionSchedule = schedule::WorkerPipeline<DecodeAttentionArguments, DecodeItems>;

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

gemv::Format decode_4bit_format(Decode4BitFormat format) {
    return format == Decode4BitFormat::kGroup128 ? gemv::Format::kQ4Group128 : gemv::Format::kQ4;
}

runtime::Result<LayerWeights> layer_4bit_in_model(const runtime::Session & session, const int32_t * reference,
                                                  Decode4BitFormat format) {
    const runtime::Result<uint8_t *> blob = mapped_region_in_model(session, reference, 1);
    if (!blob) return std::unexpected(blob.error());
    const uint64_t remaining = session.model_bytes(reference[0]) - static_cast<uint64_t>(reference[1]);
    const uint64_t part_bytes[q4_part::kCount] = {
        decode_4bit_stream_bytes(kQkvColumns, kLlmHidden, format),
        decode_4bit_stream_bytes(kLlmHidden, kQueryWidth, format),
        decode_4bit_stream_bytes(kLlmMlpHidden, kLlmHidden, format),
        decode_4bit_stream_bytes(kLlmHidden, kLlmMlpHidden, format),
    };
    for (int part = 0; part < q4_part::kCount; part++) {
        const int32_t part_offset = reference[2 + part];
        if (part_offset < 0 || static_cast<uint64_t>(part_offset) + part_bytes[part] > remaining) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
    }
    return LayerWeights{*blob, reference + 2};
}

gemv::CodesArguments layer_gemv(const DecodeWeights & layer, gemv::Format decode_format, int stream_part,
                                int scales_part, int part_4bit, const gemv::Row & row, const gemv::Output & out, int k,
                                int n, gemv::Codes * codes) {
    if (layer.blob_4bit != nullptr) {
        return {{decode_format, k, n, layer.blob_4bit + layer.offsets_4bit[part_4bit], nullptr, row, out}, codes};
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

struct DecodeStepValues {
    const DecodeWeights * layers;
    int layer_count;
    KvCache * cache;
    int position;
    int chunks;
    int capacity_chunks;
    const float * x;
    const float * rope;
    const float * head_gamma;
    gemv::Format decode_format;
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

struct PrefetchFirst {
    static runtime::Status run(const DecodeStepValues & a) {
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
        if constexpr (kPart == layer_part::kOutputInverseScale) {
            vector::prefetch_to_l2(a.layer.weights.part<_Float16>(kPart), 128, 128, kQueryWidth * 2 / 128);
        } else {
            prefetch_row_parameters(a.layer.weights.part<float>(kPart));
        }
        return {};
    }
};

struct PrefetchNext {
    static runtime::Status run(const DecodeLayerValues & a) {
        prefetch_row_parameters(a.next_gamma);
        return {};
    }
};

template <int kWidth>
struct LayerGemvPlan {
    static gemv::CodesArguments plan(const DecodeLayerValues & a) {
        const auto format = a.layer.blob_4bit != nullptr ? a.decode_format : gemv::Format::kInt8;
        return {{.format = format, .k = kWidth}, nullptr};
    }
};

struct QkvGemv : LayerGemvPlan<kLlmHidden> {
    static gemv::CodesArguments of(const DecodeLayer<Reads<DecodeRow>, Writes<QkvRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(
            values.layer, values.decode_format, layer_part::kQkvWeights, layer_part::kQkvScales, q4_part::kQkv,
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

struct OutputGemv : LayerGemvPlan<kQueryWidth> {
    static gemv::CodesArguments of(const DecodeLayer<Reads<HeadRows>, Updates<DecodeRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(values.layer, values.decode_format, layer_part::kOutputWeights, layer_part::kOutputScales,
                          q4_part::kOutput,
                          {gemv::Row::Kind::kHalves, nullptr, nullptr, 0.0f, a.read<HeadRows>(),
                           values.layer.weights.part<_Float16>(layer_part::kOutputInverseScale)},
                          {a.write<DecodeRow>(), gemv::Epilogue::kAccumulate, nullptr}, kQueryWidth, kLlmHidden,
                          a.write<GemvCodes>());
    }
};

struct Fc1Gemv : LayerGemvPlan<kLlmHidden> {
    static gemv::CodesArguments of(const DecodeLayer<Reads<DecodeRow>, Writes<MlpRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(
            values.layer, values.decode_format, layer_part::kFc1Weights, layer_part::kFc1Scales, q4_part::kFc1,
            normalized(a.read<DecodeRow>(), values.layer.weights.part<float>(layer_part::kPostAttentionNormGamma)),
            {a.write<MlpRow>(), gemv::Epilogue::kReluSquared,
             values.layer.weights.part<float>(layer_part::kFc2InverseScale)},
            kLlmHidden, kLlmMlpHidden, a.write<GemvCodes>());
    }
};

struct Fc2Gemv : LayerGemvPlan<kLlmMlpHidden> {
    static gemv::CodesArguments of(const DecodeLayer<Reads<MlpRow>, Updates<DecodeRow>, Updates<GemvCodes>> & a) {
        const DecodeLayerValues & values = a;
        return layer_gemv(values.layer, values.decode_format, layer_part::kFc2Weights, layer_part::kFc2Scales,
                          q4_part::kFc2, {gemv::Row::Kind::kValues, a.read<MlpRow>(), nullptr, 0.0f, nullptr, nullptr},
                          {a.write<DecodeRow>(), gemv::Epilogue::kAccumulate, nullptr}, kLlmMlpHidden, kLlmHidden,
                          a.write<GemvCodes>());
    }
};

struct HeadGemv {
    static gemv::CodesArguments plan(const DecodeStepValues & a) {
        return {{.format = a.decode_format, .k = kLlmHidden}, nullptr};
    }
    static gemv::CodesArguments of(const Decode<Reads<DecodeRow>, Writes<Logits>, Updates<GemvCodes>> & a) {
        const DecodeStepValues & values = a;
        return {{values.decode_format,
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
    static runtime::Status run(runtime::Session & session, const Decode<Reads<Logits>> & a) {
        return runtime::copy_memory(session, a.logits, a.read<Logits>(), static_cast<size_t>(a.columns) * 4);
    }
};

using DecodeLayerEntries =
    schedule::Sequence<schedule::Serial<PrefetchPart<layer_part::kOutputInverseScale>>, GemvEntries<QkvGemv>,
                       schedule::Serial<RopeAppend>, schedule::Bound<DecodeAttentionSchedule, DecodeAttentionOf>,
                       schedule::Serial<MergeChunks>,
                       schedule::Serial<PrefetchPart<layer_part::kPostAttentionNormGamma>>, GemvEntries<OutputGemv>,
                       GemvEntries<Fc1Gemv>, schedule::Serial<PrefetchNext>, GemvEntries<Fc2Gemv>>;

using DecodeStepGraph = schedule::Graph<
    DecodeStepValues, DecodeStepLayout,
    schedule::Sequence<schedule::Serial<DecodeInputs>, schedule::Serial<PrefetchFirst>,
                       schedule::Repeat<DecodeLayers, schedule::With<DecodeLayerOf, DecodeLayerEntries>>,
                       GemvEntries<HeadGemv>, schedule::Serial<DecodeOutputs>>>;

}

runtime::Status run_decode_step(runtime::Session & session, const DecodeStepArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    LanguageModelState * state = session.state<LanguageModelState>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse language_model(state->in_use);
    if (!language_model.taken()) return std::unexpected(runtime::Error::kBadParameter);
    KvCache & cache = state->kv_cache;
    const int layers = arguments.layers;
    if (layers < 0 || layers > kMaximumLayers || arguments.x == nullptr || arguments.rope == nullptr ||
        arguments.logits == nullptr ||
        (layers > 0 && (layers > cache.layers || cache.keys_count >= cache.capacity * 32))) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights base_weights[kMaximumLayers];
    if (const runtime::Status resolved =
            layers_in_model<kLlmLayerReferences>(session, arguments.references, layers, base_weights);
        !resolved) {
        return resolved;
    }
    const int32_t * head = arguments.head;
    if (head == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    const int columns = head[head_reference::kColumns];
    if (columns < 32 || columns % 32 != 0) return std::unexpected(runtime::Error::kBadParameter);
    DecodeWeights weights[kMaximumLayers];
    for (int index = 0; index < layers; index++) weights[index] = {base_weights[index], nullptr, nullptr};
    const bool decode_4bit = arguments.references_4bit != nullptr;
    const int layers_4bit = decode_4bit ? arguments.layers_4bit : 0;
    const uint8_t * lm_head_4bit = nullptr;
    if (decode_4bit) {
        if (layers_4bit < layers) return std::unexpected(runtime::Error::kBadParameter);
        for (int i = 0; i < layers_4bit; i++) {
            const runtime::Result<LayerWeights> layer_4bit = layer_4bit_in_model(
                session, arguments.references_4bit + i * kLlmLayer4BitReferences, arguments.format_4bit);
            if (!layer_4bit) return std::unexpected(layer_4bit.error());
            if (i < layers) {
                weights[i].blob_4bit = layer_4bit->blob;
                weights[i].offsets_4bit = layer_4bit->offsets;
            }
        }
        const uint64_t head_4bit_bytes = decode_4bit_stream_bytes(columns, kLlmHidden, arguments.format_4bit);
        const runtime::Result<uint8_t *> lm_head =
            mapped_region_in_model(session, arguments.references_4bit + layers_4bit * kLlmLayer4BitReferences,
                                   static_cast<size_t>(head_4bit_bytes));
        if (!lm_head) return std::unexpected(lm_head.error());
        lm_head_4bit = *lm_head;
    }
    const runtime::Result<uint8_t *> head_norm =
        mapped_region_in_model(session, head[head_reference::kNormSlot], head[head_reference::kNormOffset],
                               static_cast<size_t>(kLlmHidden) * sizeof(float));
    if (!head_norm) return std::unexpected(head_norm.error());
    const uint8_t * head_stream = lm_head_4bit;
    const float * head_scales = nullptr;
    if (!decode_4bit) {
        const runtime::Result<uint8_t *> stream =
            mapped_region_in_model(session, head[head_reference::kLmHeadSlot], head[head_reference::kLmHeadOffset], 1);
        const runtime::Result<uint8_t *> scales =
            mapped_region_in_model(session, head[head_reference::kScalesSlot], head[head_reference::kScalesOffset],
                                   static_cast<size_t>(columns) * sizeof(float));
        if (!stream || !scales) return std::unexpected(runtime::Error::kBadParameter);
        head_stream = *stream;
        head_scales = reinterpret_cast<const float *>(*scales);
    }

    DecodeStepValues values{};
    values.layers = weights;
    values.layer_count = layers;
    values.cache = &cache;
    values.position = cache.keys_count;
    values.chunks = (cache.keys_count + kDecodeChunkBlocks * 32) / (kDecodeChunkBlocks * 32);
    values.capacity_chunks = (cache.capacity + kDecodeChunkBlocks - 1) / kDecodeChunkBlocks;
    values.x = arguments.x;
    values.rope = arguments.rope;
    values.head_gamma = reinterpret_cast<const float *>(*head_norm);
    values.decode_format = decode_4bit ? decode_4bit_format(arguments.format_4bit) : gemv::Format::kInt8;
    values.head_stream = head_stream;
    values.head_scales = head_scales;
    values.columns = columns;
    values.logits = arguments.logits;
    const runtime::Status status = DecodeStepGraph::run(use, values);
    if (!status) return status;
    if (layers > 0) cache.keys_count = values.position + 1;
    return {};
}

}
