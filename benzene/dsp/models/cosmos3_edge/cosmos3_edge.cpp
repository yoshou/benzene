// Cosmos3-Edge on the DSP: the language model (prefill, then decode steps on a KV cache) and the vision encoder. The
// GEMMs are kernels/w8a8.h streamed GEMMs (weights through VTCM in runs of column blocks) with a writer per layer kind;
// attention is kernels/attention.h on HMX (the prefill's causal GQA, the vision encoder's images) or HVX on the KV
// cache's tiles (a decode step's one query); the decode's linear layers are kernels/gemv.h.
#include "dsp/models/cosmos3_edge/cosmos3_edge.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/reductions.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/attention.h"
#include "dsp/kernels/fetch.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/kernels/gelu.h"
#include "dsp/kernels/gemv.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/kernels/w8a8.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/models/shared/vision_transformer.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/int8_scale_table.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/status.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector_math/functions.h"
#include "benzene/protocol.h"

namespace benzene::models::cosmos3_edge {
namespace {

namespace attention = kernels::attention;
namespace fetch = kernels::fetch;
namespace fp16_tile = kernels::fp16_tile;
namespace gelu = kernels::gelu;
namespace gemv = kernels::gemv;
namespace w8a8 = kernels::w8a8;
namespace layer_part = protocol::cosmos3_edge::llm_layer_part;
namespace tail_part = protocol::cosmos3_edge::vision_tail_part;
namespace vision_part = protocol::cosmos3_edge::vision_layer_part;
namespace head_reference = protocol::cosmos3_edge::llm_head_reference;
namespace block_stat = protocol::block_stat;
namespace decode_stat = protocol::cosmos3_edge::llm_decode_stat;
namespace prefill_stat = protocol::cosmos3_edge::llm_prefill_stat;
namespace vision_stat = protocol::cosmos3_edge::vision_stat;
using hvx::Vector;
using hvx::VectorPair;
using protocol::cosmos3_edge::kLlmHidden;
using protocol::cosmos3_edge::kLlmLayer4BitReferences;
using protocol::cosmos3_edge::kLlmLayerReferences;
using protocol::cosmos3_edge::kRopeValuesPerToken;
using protocol::cosmos3_edge::kVisionHidden;
using protocol::cosmos3_edge::kVisionLayerReferences;
using Words = attention::Words;

constexpr int kQueryHeads = 16;
constexpr int kKvHeads = 8;
constexpr int kHeadDimensions = 128;
constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kQueryWidth = kQueryHeads * kHeadDimensions;
constexpr int kKvWidth = kKvHeads * kHeadDimensions;
constexpr int kQkvColumns = kQueryWidth + 2 * kKvWidth;
constexpr int kLlmMlpHidden = 9216;
constexpr int kMostKeyBlocks = 128;  // a prefill's tokens / 32
constexpr size_t kTileHalfwords = 1024;
constexpr int kMaximumKvCacheLayers = 64;

constexpr int kVisionHeads = 16;
constexpr int kVisionHeadDimensions = 72;
constexpr int kVisionHeadTiles = 3;     // 96 dimensions, the last 24 zero
constexpr int kVisionMlpHidden = 4320;  // 4304 zero-padded
constexpr int kMaximumImages = 64;
constexpr int kGroupPatches = 2048;
constexpr int kBatchPatches = 5 * kGroupPatches;  // a batch's layer by layer (run_vision_encoder)
constexpr int kGroupRows = 2112;                  // the padded layout of a group: images on 32-row boundaries
constexpr int kVisionKeyBlocks = 64;              // an image's patches / 32
constexpr int kPatchWidth = 1152;
constexpr int kTokenWidth = 4 * kPatchWidth;
constexpr int kProjectorHidden = 11520;
constexpr int kOutputWidth = 2048;

template <size_t kVectors>
using HalfTiles = schedule::Buffer<Vector<_Float16>, kVectors>;

// ---- norms into W8A8 activation tiles (per 64-row block kK / 32 tiles) and their rows' scales: per unit a row block,
// its rows of x streamed into VTCM by the thread's lane (kernels/fetch.h; x was written by HVX stores: through L2) quad
// by quad (layout row r: row rows[r] of x, or r itself without a map; -1 and rows past `count` padding: code 128, scale
// 0, the valid rows of a quad first), normalized into fp16, then quantized (kernels/w8a8.h quantize_quad) into a
// streamed GEMM's chunk tiles; the GEMM's next run of column blocks comes in meanwhile (its frame's stream).

struct RmsNorm {
    const float * gamma;
    float epsilon;
    template <int kK>
    void apply(const Vector<float> * const (&rows)[4], Vector<_Float16> * const (&out)[4]) const {
        kernels::layer_norm::rms_normalize_quad<kK / 32>(rows, hvx::vectors(gamma), epsilon, out);
    }
};

struct LayerNorm {
    const float * gamma;
    const float * beta;
    float epsilon;
    template <int kK>
    void apply(const Vector<float> * const (&rows)[4], Vector<_Float16> * const (&out)[4]) const {
        w8a8::normalize_quad<kK>(rows, hvx::vectors(gamma), hvx::vectors(beta), epsilon, out);
    }
};

template <int kK, class Norm>
struct NormArguments {
    const float * x;
    const int * rows;
    int count;
    Norm norm;
    const runtime::Int8Scale * scales;
    int first_block;  // the chunk's
    float * row_scales;
};

// Into the frame's region Tiles (a chunk's tiles).
template <int kK, class Norm, class Tiles>
struct NormTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr size_t kQuadBytes = static_cast<size_t>(4) * kK * sizeof(float);
    static constexpr size_t kSlotBytes = kQuadBytes + kQuadBytes / 2;  // the quad's rows, then their fp16 values

    struct QuadSlots : fetch::Slots<kSlotBytes> {};

    static int row_of(const NormArguments<kK, Norm> & a, int r) {
        if (r >= a.count) return -1;
        return a.rows != nullptr ? a.rows[r] : r;
    }

    static void run(const NormArguments<kK, Norm> & a, schedule::Unit unit, schedule::Held<Tiles> chunk_tiles,
                    schedule::Local<fetch::Ring> lane_ring, schedule::Local<QuadSlots> slots) {
        fetch::Lane lane(*lane_ring.data, slots.data, kSlotBytes, runtime::DmaBypass::kDestination);
        runtime::DmaRing & ring = lane.ring();
        Vector<uint8_t> * tiles = chunk_tiles.data + static_cast<size_t>(unit.index) * (kK / 32) * w8a8::kTileVectors;
        const int block = a.first_block + unit.index;
        int pushed[16];
        const auto push = [&](int quad) {
            pushed[quad] = 0;
            for (int r = 0; r < 4; r++) {
                const int row = row_of(a, 64 * block + 4 * quad + r);
                if (row < 0) continue;
                ring.push_contiguous(lane.slot(quad) + static_cast<size_t>(r) * kK * sizeof(float),
                                     a.x + static_cast<size_t>(row) * kK, kK * sizeof(float));
                pushed[quad]++;
            }
        };
        for (int quad = 0; quad < fetch::kSlots - 1; quad++) push(quad);
        for (int quad = 0; quad < 16; quad++) {
            if (quad + fetch::kSlots - 1 < 16) push(quad + fetch::kSlots - 1);
            for (int i = 0; i < pushed[quad]; i++) ring.pop();
            const int first = 64 * block + 4 * quad;
            const Vector<float> * inputs[4];
            Vector<_Float16> * outputs[4];
            const Vector<_Float16> * quad_rows[4];
            auto * halves = reinterpret_cast<Vector<_Float16> *>(lane.slot(quad) + kQuadBytes);
            for (int r = 0; r < 4; r++) {
                outputs[r] = halves + r * (kK / 64);
                quad_rows[r] = outputs[r];
                inputs[r] =
                    hvx::vectors(reinterpret_cast<const float *>(lane.slot(quad)) + static_cast<size_t>(r) * kK);
            }
            if (pushed[quad] > 0) a.norm.template apply<kK>(inputs, outputs);
            float scales[4];
            w8a8::quantize_quad<kK>(quad_rows, pushed[quad], a.scales, tiles + quad, scales);
            for (int r = 0; r < 4; r++) a.row_scales[first + r] = scales[r];
        }
    }
};

template <int kK, class Norm, class Tiles>
using NormSchedule =
    schedule::Pipeline<NormArguments<kK, Norm>,
                       schedule::Chain<schedule::Stage<NormTiles<kK, Norm, Tiles>, schedule::OnWorkers<0>>>>;

// A streamed GEMM L on normalized rows (layout rows: those of NormTiles) chunk by chunk in its frame (in `parent`, a
// session or a frame), each chunk's tiles normalized into the frame's chunk tiles while the chunk's first run of
// column blocks comes in; the norms' and the GEMM's times lapped into norm_stat and gemm_stat.
template <class L, class Norm, class Parent>
runtime::Status normalize_and_multiply(Parent & parent, const float * x, const int * rows, int count, int layout_rows,
                                       const Norm & norm, float * row_scales, const typename L::Arguments & gemm,
                                       runtime::StageTimer & timer, int norm_stat, int gemm_stat) {
    w8a8::StreamFrame<Parent, L> frame(parent);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    const int row_blocks = (layout_rows + 63) / 64;
    frame.template start<w8a8::RunStream<L>>(gemm, w8a8::stream_segments<L>(row_blocks));
    for (int chunk = 0, first = 0; first < row_blocks; chunk++, first += L::kChunkBlocks) {
        const int blocks = row_blocks - first < L::kChunkBlocks ? row_blocks - first : L::kChunkBlocks;
        const NormArguments<L::kK, Norm> a{x,     rows,      count, norm, runtime::int8_scales(frame.session()),
                                           first, row_scales};
        runtime::Status status = NormSchedule<L::kK, Norm, w8a8::ChunkTiles<L>>::run(frame, a, blocks);
        if (!status) return status;
        timer.lap(norm_stat);
        status = w8a8::run_chunk<L>(frame, gemm, chunk, first, blocks);
        if (!status) return status;
        timer.lap(gemm_stat);
    }
    return {};
}

// ---- an MLP's hidden activations from fc1 to fc2 (kernels/w8a8.h): per 64-row block and column block, per quad its
// two fp16 pairs of rows; per group of fc1's writer columns and row their largest magnitude (fp16 bits). fc2's load
// quantizes a chunk's rows into its tiles in VTCM, per row by the int8 scale of the largest of its groups'.

struct Handover {
    _Float16 * values;  // [row blocks][column blocks][16 quads][2 pairs][64]
    uint16_t * maxima;  // [groups][rows]
    int blocks;         // column blocks
    int groups;
    int rows;  // per group (a multiple of 64)
};

constexpr int kHandoverRanges = 8;  // a row block's column blocks in ranges, one per item of the load

// Column blocks [first, end) of row block `row_block` of the handover (rows valid below `rows`) into `tiles` (the row
// block's, VTCM), its values streamed in pieces of kHandoverPieceBlocks column blocks into the slots of a lane (they
// were written by HVX stores: through L2); the rows' scales into row_scales (of the handover's rows) unless nullptr.
constexpr int kHandoverPieceBlocks = 8;
constexpr size_t kHandoverPieceBytes = static_cast<size_t>(kHandoverPieceBlocks) * 32 * 64 * sizeof(_Float16);

void handover_tiles(const Handover & h, const runtime::Int8Scale * scales, int rows, int row_block, int first, int end,
                    uint8_t * tiles, float * row_scales, runtime::DmaRing & lane_ring, uint8_t * slots) {
    Vector<int16_t> maximum = Vector<int16_t>::zero();
    for (int g = 0; g < h.groups; g++) {
        maximum = max(maximum, hvx::load(reinterpret_cast<const int16_t *>(h.maxima) + static_cast<size_t>(g) * h.rows +
                                         64 * row_block));
    }
    alignas(128) uint16_t bits[64];
    hvx::store(bits, hvx::reinterpret<uint16_t>(maximum));
    uint32_t inverse[64];
    for (int r = 0; r < 64; r++) {
        const bool valid = 64 * row_block + r < rows;
        const runtime::Int8Scale scale = valid ? scales[bits[r]] : runtime::Int8Scale{0.0f, 0, 0};
        inverse[r] = scale.inverse_bits;
        if (row_scales != nullptr) row_scales[64 * row_block + r] = scale.scale;
    }

    fetch::Lane lane(lane_ring, slots, kHandoverPieceBytes, runtime::DmaBypass::kDestination);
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
    for (int piece = 0; piece < fetch::kSlots - 1 && piece < pieces; piece++) push(piece);
    for (int piece = 0; piece < pieces; piece++) {
        if (piece + fetch::kSlots - 1 < pieces) push(piece + fetch::kSlots - 1);
        ring.pop();
        const Vector<_Float16> * pairs = hvx::vectors(reinterpret_cast<const _Float16 *>(lane.slot(piece)));
        Vector<uint8_t> * line =
            hvx::vectors(tiles + static_cast<size_t>(first + piece * kHandoverPieceBlocks) * w8a8::kTileBytes);
        for (int b = 0; b < blocks_of(piece); b++) {
#pragma clang loop unroll(full)
            for (int quad = 0; quad < 16; quad++) {
                line[b * w8a8::kTileVectors + quad] =
                    w8a8::hidden_line(pairs[32 * b + 2 * quad], pairs[32 * b + 2 * quad + 1],
                                      w8a8::pair_inverse(inverse[4 * quad], inverse[4 * quad + 1]),
                                      w8a8::pair_inverse(inverse[4 * quad + 2], inverse[4 * quad + 3]));
            }
        }
    }
}

struct HandoverArguments {
    const Handover * handover;
    const runtime::Int8Scale * scales;
    int first_row_block;
    int rows;            // valid rows of the handover
    float * row_scales;  // of the handover's rows
};

struct HandoverSlots : fetch::Slots<kHandoverPieceBytes> {};

// Per unit a row block's range of column blocks, into the frame's region Tiles (a chunk's tiles).
template <class Tiles>
struct HandoverTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const HandoverArguments & a, schedule::Unit unit, schedule::Held<Tiles> chunk_tiles,
                    schedule::Local<fetch::Ring> lane_ring, schedule::Local<HandoverSlots> slots) {
        const Handover & h = *a.handover;
        const int block = unit.index / kHandoverRanges;
        const int range = unit.index % kHandoverRanges;
        handover_tiles(
            h, a.scales, a.rows, a.first_row_block + block, range * h.blocks / kHandoverRanges,
            (range + 1) * h.blocks / kHandoverRanges,
            reinterpret_cast<uint8_t *>(chunk_tiles.data) + static_cast<size_t>(block) * h.blocks * w8a8::kTileBytes,
            range == 0 ? a.row_scales : nullptr, *lane_ring.data, slots.data);
    }
};

template <class Tiles>
using HandoverSchedule =
    schedule::Pipeline<HandoverArguments,
                       schedule::Chain<schedule::Stage<HandoverTiles<Tiles>, schedule::OnWorkers<0>>>>;

// Row blocks [first_row_block, + row_blocks) of the handover (rows valid below `rows`) into the frame's chunk tiles of
// the streamed GEMM L, their rows' scales into row_scales (of the handover's rows).
template <class L, class F>
runtime::Status load_handover(F & frame, const Handover & h, int rows, int first_row_block, int row_blocks,
                              float * row_scales) {
    const HandoverArguments a{&h, runtime::int8_scales(frame.session()), first_row_block, rows, row_scales};
    return HandoverSchedule<w8a8::ChunkTiles<L>>::run(frame, a, row_blocks * kHandoverRanges);
}

// ---- writers of the streamed GEMMs

// x[row] += v (+ bias) for the rows below `rows` (f32 rows `stride` apart), or y[row] = v (+ bias) without kAccumulate.
template <class L, bool kAccumulate>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const w8a8::StreamRun<L> & r, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<w8a8::StreamSums<L>> sums) {
        const typename L::Arguments & a = *r.layer;
        const int block = w8a8::stream_row_block(r, unit.index);
        const int column = 32 * w8a8::stream_column_block(r, unit.index);
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        if (kAccumulate) {  // the part's rows of the group's columns
            const int first = 64 * block + 4 * first_quad;
            const int end = 64 * block + 4 * end_quad < a.rows ? 64 * block + 4 * end_quad : a.rows;
            if (first < end) {
                hvx::prefetch_to_l2(a.out + static_cast<size_t>(first) * a.stride + column, 128 * L::kGroup,
                                    4 * a.stride, static_cast<uint32_t>(end - first));
            }
        }
        for (int quad = first_quad; quad < end_quad; quad++) {
            const int first = 64 * block + 4 * quad;
            if (first >= a.rows) break;
            const int rows = a.rows - first < 4 ? a.rows - first : 4;
            for (int b = 0; b < L::kGroup; b++) {
                Vector<float> v[4];
                w8a8::quad_values(sums.data + static_cast<size_t>(b) * w8a8::kSliceVectors, quad, a.row_scales + first,
                                  hvx::load(a.column_scales + column + 32 * b),
                                  a.bias != nullptr ? hvx::load(a.bias + column + 32 * b) : Vector<float>::zero(), v);
                for (int row = 0; row < rows; row++) {
                    Vector<float> * out =
                        hvx::vectors(a.out + static_cast<size_t>(first + row) * a.stride + column) + b;
                    *out = kAccumulate ? *out + v[row] : v[row];
                }
            }
        }
    }
};

// The hidden activation times fc2's inverse smoothing into a Handover, every quad of the row block (padding rows
// included): ReLU^2 of v in f32, then fp16; or GELU of x = fp16(v + bias) by the table in VTCM, gathered into the
// unit's sums (w8a8::gelu_lines, 4 blocks at a time).
enum class Activation : uint8_t { kReluSquared, kGelu };

template <class L, Activation kActivation>
struct WriteHidden {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    // GELU: by `table` (VTCM).
    template <int kParts>
    static void write(const w8a8::StreamRun<L> & r, schedule::Unit unit, schedule::Part<kParts> part,
                      schedule::In<w8a8::StreamSums<L>> in, const _Float16 * table) {
        const typename L::Arguments & a = *r.layer;
        const Handover & h = a.handover;
        const int block = w8a8::stream_row_block(r, unit.index);
        const int column_block = w8a8::stream_column_block(r, unit.index);
        const int column = 32 * column_block;
        uint16_t * maxima = h.maxima + static_cast<size_t>(column_block / L::kGroup) * h.rows + 64 * block;
        const int first_quad = 16 * part.index / kParts;
        const int end_quad = 16 * (part.index + 1) / kParts;
        Vector<int16_t> part_maxima = Vector<int16_t>::zero();  // rows 4 quad + r in lane 4 quad + r (vector stores:
                                                                // fc2's load reads them by HVX loads)
        auto * sums = const_cast<Vector<uint8_t> *>(in.data);
        Vector<_Float16> * out =
            hvx::vectors(h.values + (static_cast<size_t>(block) * h.blocks + column_block) * 32 * 64);
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        for (int quad = first_quad; quad < end_quad; quad++) {
            const float * row_scales = a.row_scales + 64 * block + 4 * quad;
            Vector<int16_t> pair_maxima[2] = {Vector<int16_t>::zero(), Vector<int16_t>::zero()};
            if constexpr (kActivation == Activation::kGelu) {
                constexpr int kFull = L::kGroup / 4 * 4;
#pragma clang loop unroll(full)
                for (int first = 0; first < kFull; first += 4) {
                    w8a8::gelu_lines<4>(sums + static_cast<size_t>(first) * w8a8::kSliceVectors, quad, row_scales,
                                        a.column_scales + column + 32 * first, a.bias + column + 32 * first, table);
                }
                if constexpr (kFull < L::kGroup) {
                    w8a8::gelu_lines<L::kGroup - kFull>(sums + static_cast<size_t>(kFull) * w8a8::kSliceVectors, quad,
                                                        row_scales, a.column_scales + column + 32 * kFull,
                                                        a.bias + column + 32 * kFull, table);
                }
#pragma clang loop unroll(full)
                for (int b = 0; b < L::kGroup; b++) {
                    const Vector<float> s = hvx::load(a.smoothing + column + 32 * b);
                    const Vector<_Float16> smoothing = to_float16_interleaved(s, s);
#pragma clang loop unroll(full)
                    for (int pair = 0; pair < 2; pair++) {
                        const Vector<_Float16> y =
                            w8a8::gelu_pair(sums + static_cast<size_t>(b) * w8a8::kSliceVectors, quad, pair, smoothing);
                        pair_maxima[pair] = max(pair_maxima[pair], hvx::reinterpret<int16_t>(y) & magnitude);
                        out[b * 32 + 2 * quad + pair] = y;
                    }
                }
            } else {
#pragma clang loop unroll(full)
                for (int b = 0; b < L::kGroup; b++) {
                    Vector<float> v[4];
                    w8a8::quad_values(sums + static_cast<size_t>(b) * w8a8::kSliceVectors, quad, row_scales,
                                      hvx::load(a.column_scales + column + 32 * b), Vector<float>::zero(), v);
                    const Vector<float> s = hvx::load(a.smoothing + column + 32 * b);
#pragma clang loop unroll(full)
                    for (int row = 0; row < 4; row++) {
                        const Vector<float> positive = max(v[row], Vector<float>::zero());
                        v[row] = positive * positive * s;
                    }
#pragma clang loop unroll(full)
                    for (int pair = 0; pair < 2; pair++) {
                        const Vector<_Float16> y = to_float16_interleaved(v[2 * pair], v[2 * pair + 1]);
                        pair_maxima[pair] = max(pair_maxima[pair], hvx::reinterpret<int16_t>(y) & magnitude);
                        out[b * 32 + 2 * quad + pair] = y;
                    }
                }
            }
            const int shift = 8 * quad;
            part_maxima =
                select(hvx::and_not(hvx::Mask::first_bytes_up_to_128(shift + 8), hvx::Mask::first_bytes(shift)),
                       rotate_right_bytes(w8a8::pair_magnitudes(pair_maxima), 128 - shift), part_maxima);
        }
        hvx::store_masked(
            maxima,
            hvx::and_not(hvx::Mask::first_bytes_up_to_128(8 * end_quad), hvx::Mask::first_bytes(8 * first_quad)),
            part_maxima);
    }
};

// Arguments of the row-writing and hidden-writing streamed GEMMs.
struct GemmArguments {
    const Handover * input;  // the handover read into each chunk (run_streamed)
    float * row_scales;      // the rows' activation scales [row blocks * 64]
    int rows;
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;  // nullptr: none
    float * out;         // WriteRows
    int stride;
    Handover handover;        // WriteHidden
    const float * smoothing;  // the next GEMM's inverse smoothing (WriteHidden)
};

// A streamed GEMM layout of kKValue x kNValue (its chunks' tiles normalized, or a handover's), a writer W.
template <int kKValue, int kNValue, int kGroupValue, int kRunBlocksValue, int kChunkBlocksValue,
          template <class> class Writer>
struct Gemm {
    using Arguments = GemmArguments;
    static constexpr int kK = kKValue;
    static constexpr int kN = kNValue;
    static constexpr int kGroup = kGroupValue;
    static constexpr int kRunBlocks = kRunBlocksValue;
    static constexpr int kChunkBlocks = kChunkBlocksValue;
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    static int row_blocks(const Arguments & a) { return (a.rows + 63) / 64; }
    template <class F>
    static runtime::Status load(F & frame, const Arguments & a, int first_row_block, int row_blocks) {
        return load_handover<Gemm>(frame, *a.input, a.rows, first_row_block, row_blocks, a.row_scales);
    }
    using Write = Writer<Gemm>;
};

template <class L>
using Accumulate = WriteRows<L, true>;
template <class L>
using Assign = WriteRows<L, false>;
template <class L>
struct ReluSquared : WriteHidden<L, Activation::kReluSquared> {
    template <int kParts>
    static void run(const w8a8::StreamRun<L> & r, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<w8a8::StreamSums<L>> in) {
        WriteHidden<L, Activation::kReluSquared>::write(r, unit, part, in, nullptr);
    }
};

// The GELU table: a region of the frame the GEMM's is made from (kernels/gelu.h).
template <class L>
struct Gelu : WriteHidden<L, Activation::kGelu> {
    template <int kParts>
    static void run(const w8a8::StreamRun<L> & r, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<w8a8::StreamSums<L>> in, schedule::Held<gelu::Table> table) {
        WriteHidden<L, Activation::kGelu>::write(r, unit, part, in, table.data);
    }
};

template <class L>
runtime::Status streamed(runtime::Session & session, const GemmArguments & a) {
    return w8a8::run_streamed<L>(session, a);
}

// ---- the language model's prefill

// The prefill's attention tiles (kernels/attention.h) in the workspace: Q^T [head][block][4], K [kv head][block][4] and
// V^T [kv head][4][block]. With a KV cache, a decode step's tiles go there too: K^T and V [kv head][key block][4], the
// transposed layouts, so that a decode step's products accumulate along vectors.
struct QkvArguments {
    float * row_scales;
    int rows;  // tokens
    const uint8_t * stream;
    const float * column_scales;
    const float * rope;  // per token 64 cosines, then 64 sines
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
    _Float16 * cache_keys;  // nullptr: no cache
    _Float16 * cache_values;
    int cache_capacity;  // key blocks
    int blocks;
};

// Per writer part a 32-row block and a pair of a head's column blocks (q, k or v in the export's dimension order
// [0 .. 31, 64 .. 95, 32 .. 63, 96 .. 127]: pair p holds dimensions i and i + 64, which q and k rotate (rotate_half)
// by angle 32 p + i % 32).
struct QkvLayout;

struct WriteQkv {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const w8a8::StreamRun<QkvLayout> & r, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<w8a8::StreamSums<QkvLayout>> sums);
};

struct QkvLayout {
    using Arguments = QkvArguments;
    static constexpr int kK = kLlmHidden;
    static constexpr int kN = kQkvColumns;
    static constexpr int kGroup = kHeadTiles;
    static constexpr int kRunBlocks = 32;
    static constexpr int kChunkBlocks = 24;
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    using Write = WriteQkv;
};

// Two tiles whose line i holds rows 2 i and 2 i + 1 (fp16_tile), from 32 rows of 64 halfwords.
inline void row_pair_lines(const Words (&rows)[32], Vector<_Float16> * first, Vector<_Float16> * second) {
    for (int line = 0; line < 16; line++) {
        const VectorPair<_Float16> lines = fp16_tile::lines_of_rows(hvx::reinterpret<_Float16>(rows[2 * line]),
                                                                    hvx::reinterpret<_Float16>(rows[2 * line + 1]));
        first[line] = lines.low();
        second[line] = lines.high();
    }
}

template <int kParts>
void WriteQkv::run(const w8a8::StreamRun<QkvLayout> & r, schedule::Unit unit, schedule::Part<kParts> part,
                   schedule::In<w8a8::StreamSums<QkvLayout>> sums) {
    static_assert(kParts == 4);
    const QkvArguments & a = *r.layer;
    const int block = 2 * w8a8::stream_row_block(r, unit.index) + part.index / 2;
    if (block >= a.blocks) return;
    const int pair = part.index % 2;
    const int column_block = w8a8::stream_column_block(r, unit.index);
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
            w8a8::quad_values(sums.data + static_cast<size_t>(2 * pair + t) * w8a8::kSliceVectors,
                              8 * (part.index / 2) + quad, a.row_scales + row,
                              hvx::load(a.column_scales + 32 * (first_block + t)), Vector<float>::zero(), v[t]);
        }
#pragma clang loop unroll(full)
        for (int i = 0; i < 4; i++) {
            if (section < 2) {
                const int token = row + i < a.rows ? row + i : a.rows - 1;
                const float * angles = a.rope + static_cast<size_t>(token) * kRopeValuesPerToken + 32 * pair;
                const Vector<float> c = hvx::load(angles);
                const Vector<float> s = hvx::load(angles + 64);
                const Vector<float> x0 = v[0][i];
                v[0][i] = x0 * c - v[1][i] * s;
                v[1][i] = v[1][i] * c + x0 * s;
            }
            words[4 * quad + i] = hvx::reinterpret<uint32_t>(to_float16(v[0][i], v[1][i]));
        }
    }

    const size_t pair_tile = static_cast<size_t>(2 * pair) * kTileHalfwords;  // within a block's 4 tiles
    if (section == 0) {
        Vector<_Float16> * tiles = hvx::vectors(
            a.queries + (static_cast<size_t>(head) * a.blocks + block) * kHeadTiles * kTileHalfwords + pair_tile);
        attention::transpose_rows(words, tiles, tiles + 16);
    } else if (section == 1) {
        Vector<_Float16> * tiles = hvx::vectors(
            a.keys + (static_cast<size_t>(head) * a.blocks + block) * kHeadTiles * kTileHalfwords + pair_tile);
        row_pair_lines(words, tiles, tiles + 16);
        if (a.cache_keys != nullptr) {
            Vector<_Float16> * transposed = hvx::vectors(
                a.cache_keys + (static_cast<size_t>(head) * a.cache_capacity + block) * kHeadTiles * kTileHalfwords +
                pair_tile);
            attention::transpose_rows(words, transposed, transposed + 16);
        }
    } else {
        if (a.cache_values != nullptr) {
            Vector<_Float16> * lines = hvx::vectors(
                a.cache_values + (static_cast<size_t>(head) * a.cache_capacity + block) * kHeadTiles * kTileHalfwords +
                pair_tile);
            row_pair_lines(words, lines, lines + 16);
        }
        const auto value_tile = [&](int t) {
            return hvx::vectors(a.values +
                                ((static_cast<size_t>(head) * kHeadTiles + 2 * pair + t) * a.blocks + block) *
                                    kTileHalfwords);
        };
        attention::transpose_rows(words, value_tile(0), value_tile(1));
    }
}

// The causal GQA attention of one KV head's two query heads: its K / V^T tiles in VTCM (the caller's region), per unit
// a query head and block against key blocks 0 .. block (the last masked causally).
struct CausalArguments {
    const _Float16 * queries;
    int blocks;
    int tokens;
    int kv_head;
    _Float16 * outputs;  // [tokens][2048]
};

// Per head its K tiles [block][4], then its V^T tiles [4][block] (QKV's writer wrote them: through L2): a segment each
// of an attention's frame (causal per KV head, the vision's per head).
struct HeadTiles {
    const _Float16 * keys;
    const _Float16 * values;
    size_t halfwords;  // a head's K (V^T) tiles
};

// The tile `tiles` tiles from a slot's start (no slot, the softmax's runs: lengths only, the address unused).
inline const Vector<_Float16> * tiles_at(const uint8_t * slot, size_t tiles) {
    return reinterpret_cast<const Vector<_Float16> *>(reinterpret_cast<uintptr_t>(slot) + tiles * fp16_tile::kBytes);
}

// A: the attention's Arguments, kHead its member of the units' head (KV head).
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
    using Arguments = CausalArguments;
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : HalfTiles<static_cast<size_t>(kHeadTiles + 1) * 16> {};
    struct Scores : HalfTiles<static_cast<size_t>(kMostKeyBlocks) * 16> {};
    struct Probabilities : HalfTiles<static_cast<size_t>(kMostKeyBlocks + 1) * 16> {};
    struct Outputs : HalfTiles<static_cast<size_t>(kHeadTiles) * 16> {};
    using KeyValues = HeadKeyValues<CausalArguments, &CausalArguments::kv_head>;
    static attention::KeyRuns runs(const Arguments & a, int unit, const uint8_t * slot) {
        const int block = unit % a.blocks;
        const size_t value_tiles = static_cast<size_t>(a.blocks) * kHeadTiles;
        attention::KeyRuns k;
        k.count = 1;
        k.scale = 1.0f;
        k.runs[0] = {tiles_at(slot, 0), tiles_at(slot, value_tiles), a.blocks, block + 1, 32 * (block + 1), true};
        return k;
    }
    static float * statistics(const Arguments &, int) { return nullptr; }
};

struct LoadCausalQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const CausalArguments & a, schedule::Unit unit, schedule::Out<CausalLayout::Queries> out) {
        const int index = unit.index;
        const int head = 2 * a.kv_head + index / a.blocks;
        const Vector<_Float16> * tiles = hvx::vectors(
            a.queries + (static_cast<size_t>(head) * a.blocks + index % a.blocks) * kHeadTiles * kTileHalfwords);
        for (int v = 0; v < kHeadTiles * 16; v++) out.data[v] = tiles[v];
        attention::write_score_block(out.data + kHeadTiles * 16, kHeadDimensions);
    }
};

struct WriteCausalRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const CausalArguments & a, schedule::Unit unit, schedule::In<CausalLayout::Outputs> in) {
        const int index = unit.index;
        const int head = 2 * a.kv_head + index / a.blocks;
        const int first = 32 * (index % a.blocks);
        for (int half = 0; half < 2; half++) {
            Words rows[32];
            attention::untranspose_rows(in.data + 32 * half, in.data + 32 * half + 16, rows);
            for (int r = 0; r < 32 && first + r < a.tokens; r++) {
                hvx::vectors(a.outputs + static_cast<size_t>(first + r) * kQueryWidth + head * kHeadDimensions)[half] =
                    hvx::reinterpret<_Float16>(rows[r]);
            }
        }
    }
};

using CausalSchedule = schedule::Pipeline<
    CausalArguments,
    schedule::Chain<schedule::Stage<LoadCausalQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<attention::RunScores<CausalLayout>, schedule::OnDriver<0>, schedule::Ring<6>>,
                    schedule::Stage<attention::RunSoftmax<CausalLayout>, schedule::OnWorkers<1>, schedule::Ring<6>>,
                    schedule::Stage<attention::RunValues<CausalLayout>, schedule::OnDriver<1>, schedule::Ring<3>>,
                    schedule::Stage<WriteCausalRows, schedule::OnWorkers<2>>>>;

// Per KV head its tiles in a slot of the frame's stream (two: the next head's arriving while the current one runs),
// then its two query heads' blocks.
runtime::Status causal_attention(runtime::Session & session, const _Float16 * queries, const _Float16 * keys,
                                 const _Float16 * values, int tokens, _Float16 * outputs) {
    const int blocks = (tokens + 31) / 32;
    if (blocks > kMostKeyBlocks) return std::unexpected(runtime::Error::kBadParameter);
    const size_t halfwords = static_cast<size_t>(blocks) * kHeadTiles * kTileHalfwords;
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

// The language model's buffers (a prefill or a decode step).
struct DecoderWorkspace {
    int capacity;                       // tokens
    int mlp_rows;                       // per fc1 -> fc2 chunk
    runtime::HeapArray<float> x;        // the residual stream [tokens][2048]
    runtime::HeapArray<float> rope;     // per token 64 cosines, then 64 sines
    runtime::HeapArray<uint8_t> tiles;  // activation tiles (norm1, norm2)
    runtime::HeapArray<float> row_scales;
    runtime::HeapArray<_Float16> queries;  // the attention's tiles
    runtime::HeapArray<_Float16> keys;
    runtime::HeapArray<_Float16> values;
    runtime::HeapArray<_Float16> attention_output;  // [tokens][2048]
    runtime::HeapArray<_Float16> hidden;            // fc1 -> fc2 (Handover)
    runtime::HeapArray<uint16_t> hidden_maxima;
    // a decode step
    runtime::HeapArray<float> qkv;
    runtime::HeapArray<float> mlp;
    runtime::HeapArray<float> partials;  // the attention's chunks (DecodeAttentionArguments)
    int partial_chunks;
};

constexpr int kMlpChunkRows = 1536;  // fc1's chunk, a whole number of fc2's (LlmFc1, LlmFc2)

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
             runtime::allocate(w->queries, static_cast<size_t>(kQueryHeads) * blocks * kHeadTiles * kTileHalfwords) &&
             runtime::allocate(w->keys, static_cast<size_t>(kKvHeads) * blocks * kHeadTiles * kTileHalfwords) &&
             runtime::allocate(w->values, static_cast<size_t>(kKvHeads) * blocks * kHeadTiles * kTileHalfwords) &&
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

using LlmFc1 = Gemm<kLlmHidden, kLlmMlpHidden, 32, 32, 24, ReluSquared>;
using LlmFc2 = Gemm<kLlmMlpHidden, kLlmHidden, 2, 6, 6, Accumulate>;
static_assert(kMlpChunkRows == 64 * LlmFc1::kChunkBlocks && kMlpChunkRows % (64 * LlmFc2::kChunkBlocks) == 0);

// The KV cache: per layer a decode step's K^T and V tiles [kv head][capacity][4].
struct KvCache {
    runtime::HeapArray<_Float16> keys[kMaximumKvCacheLayers];
    runtime::HeapArray<_Float16> values[kMaximumKvCacheLayers];
    int layers;
    int capacity;  // key blocks
    int keys_count;
};

// One decoder layer of the prefill on w->x; its keys and values also into the cache's layer (cache_keys nullptr: none).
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
    runtime::Status status = normalize_and_multiply<QkvLayout>(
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
        status = normalize_and_multiply<LlmFc1>(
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
        status = streamed<LlmFc2>(session, fc2);
        if (!status) return status;
        timer.lap(block_stat::kFc2Microseconds);
    }
    return {};
}

// ---- the decode step

// One call at a time: the calls share the session's state (the KV cache and the decoder workspaces).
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

// rotate_half RoPE of one head's 128 values (the export's order) in place, as WriteQkv.
void rotate_head(float * head, const float * rope) {
    Vector<float> * v = hvx::vectors(head);
    for (int pair = 0; pair < 2; pair++) {
        const Vector<float> c = hvx::load(rope + 32 * pair);
        const Vector<float> s = hvx::load(rope + 64 + 32 * pair);
        const Vector<float> x0 = v[2 * pair];
        v[2 * pair] = x0 * c - v[2 * pair + 1] * s;
        v[2 * pair + 1] = v[2 * pair + 1] * c + x0 * s;
    }
}

// The new key and value (fp16) of every KV head at key `position` into the cache's tiles by masked vector stores (the
// decode attention reads them through L2): in K^T tile t's line j the word of the key (dimensions 32 t + 2 j, + 1); in
// V tile t's line of the key's pair its halfwords (even or odd).
void append_to_cache(const KvCache & cache, int layer, int position, const float * keys, const float * values) {
    alignas(128) static constexpr int16_t kOddLanes[64] = {
        0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
        1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
    const int block = position / 32;
    const int key = position % 32;
    const hvx::Mask word = hvx::and_not(hvx::Mask::first_bytes_up_to_128(4 * key + 4), hvx::Mask::first_bytes(4 * key));
    const hvx::Mask odd = hvx::load(kOddLanes) > Vector<int16_t>::zero();
    const hvx::Mask halfwords = key % 2 != 0 ? odd : !odd;
    for (int head = 0; head < kKvHeads; head++) {
        const size_t first = (static_cast<size_t>(head) * cache.capacity + block) * kHeadTiles * kTileHalfwords;
        Vector<_Float16> * transposed = hvx::vectors(cache.keys[layer].get() + first);
        Vector<_Float16> * lines = hvx::vectors(cache.values[layer].get() + first);
        const Vector<float> * k = hvx::vectors(keys + head * kHeadDimensions);
        const Vector<float> * v = hvx::vectors(values + head * kHeadDimensions);
        alignas(128) uint32_t pairs[kHeadDimensions / 2];  // the key's dimension pairs (fp16)
        hvx::vectors(reinterpret_cast<_Float16 *>(pairs))[0] = to_float16(k[0], k[1]);
        hvx::vectors(reinterpret_cast<_Float16 *>(pairs))[1] = to_float16(k[2], k[3]);
        for (int p = 0; p < kHeadDimensions / 2; p++) {  // vector p of the block: tile p / 16, line p % 16
            hvx::store_masked(transposed + p, word, Vector<uint32_t>::splat(pairs[p]));
        }
        for (int t = 0; t < kHeadTiles; t++) {
            const Vector<_Float16> h = to_float16(v[t], Vector<float>::zero());
            hvx::store_masked(lines + 16 * t + key / 2, halfwords, hvx::interleave(h, h).low());
        }
    }
}

// A decode step's attention on HVX. Items: per KV head its chunks of up to kDecodeChunkBlocks key blocks; per lane
// (kernels/fetch.h) a unit, the items lane, lane + kLanes, .., their K^T and V tiles streamed into VTCM in pieces of
// kBatch blocks. Per item: the scores of its two query heads (vdmpy of a K^T line, a dimension pair of 32 keys, by the
// query's pair: f32 per key) times log2(e) / sqrt(d) into fp16; the softmax of kernels/attention.h (2^(s - I), I above
// the largest; vector_math::softmax_exp2); the item's output (vdmpy of a V line, a key pair of 32 dimensions, by their
// probabilities) over its sum, with the offset and the sum. The chunks are merged in f32 afterwards as
// attention::merge_weights merges key passes.
constexpr int kDecodeChunkBlocks = 32;  // 1024 keys: one softmax tile of scores
constexpr int kDecodeBatch = 8;         // key blocks per piece and per pass over the queries' pairs
constexpr size_t kDecodePieceBytes = static_cast<size_t>(kDecodeBatch) * kHeadTiles * kTileHalfwords * sizeof(_Float16);
constexpr int kPartialFloats = 160;  // per chunk and query head: offset, sum, (padding), then the 128 outputs from 32

struct DecodeAttentionArguments {
    const _Float16 * keys;    // the layer's K^T tiles [kv head][capacity][4]
    const _Float16 * values;  // its V tiles
    int capacity;             // key blocks
    int keys_count;
    int chunks;             // per KV head
    const float * queries;  // [16][128], rotated
    float * partials;       // [kv head][chunk][2][kPartialFloats]
};

struct DecodeSlots : fetch::Slots<kDecodePieceBytes> {};

struct DecodeScores : schedule::Scratch<Vector<_Float16>, 2 * 16> {};  // per query head 1024 keys

// The pieces of a unit in order: per item its K^T pieces, then its V pieces.
struct DecodePieces {
    const DecodeAttentionArguments * a;
    int unit;
    int item = 0;   // of the unit
    int phase = 0;  // 0: K^T, 1: V
    int batch = 0;

    int global_item() const { return unit + item * fetch::kLanes; }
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

    static void run(const DecodeAttentionArguments & a, schedule::Unit unit, schedule::Local<DecodeScores> scratch,
                    schedule::Local<fetch::Ring> lane_ring, schedule::Local<DecodeSlots> slots) {
        fetch::Lane lane(*lane_ring.data, slots.data, kDecodePieceBytes, runtime::DmaBypass::kBoth);
        runtime::DmaRing & ring = lane.ring();
        const int newest = (a.keys_count - 1) / 32;
        DecodePieces fetched{&a, unit.index};
        int pushed = 0;
        const auto push = [&]() {  // the block holding the newest key through L2 (HVX stores wrote it this step)
            const int first = fetched.first_block() + kDecodeBatch * fetched.batch;
            const int count = fetched.batch_blocks();
            const _Float16 * source = (fetched.phase == 0 ? a.keys : a.values) +
                                      (static_cast<size_t>(fetched.global_item() / a.chunks) * a.capacity + first) *
                                          kHeadTiles * kTileHalfwords;
            ring.set_bypass(first <= newest && newest < first + count ? runtime::DmaBypass::kDestination
                                                                      : runtime::DmaBypass::kBoth);
            ring.push_contiguous(lane.slot(pushed++), source,
                                 static_cast<uint32_t>(count) * kHeadTiles * kTileHalfwords * sizeof(_Float16));
            fetched.next();
        };
        for (int i = 0; i < fetch::kSlots - 1 && !fetched.done(); i++) push();

        alignas(128) uint32_t pairs[2][kHeadDimensions / 2];
        alignas(128) float statistics[2][2][32];  // per query head its offset and its sum, in every lane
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
                        const Vector<float> * query = hvx::vectors(a.queries + (2 * kv_head + q) * kHeadDimensions);
                        hvx::vectors(reinterpret_cast<_Float16 *>(pairs[q]))[0] = to_float16(query[0], query[1]);
                        hvx::vectors(reinterpret_cast<_Float16 *>(pairs[q]))[1] = to_float16(query[2], query[3]);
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
                        hvx::vectors(partial)[0] = select(hvx::Mask::first_bytes(4), hvx::load(statistics[q][0]),
                                                          rotate_right_bytes(hvx::load(statistics[q][1]), 124));
                        const Vector<float> inverse = vector_math::reciprocal(hvx::load(statistics[q][1]));
#pragma clang loop unroll(full)
                        for (int t = 0; t < kHeadTiles; t++) hvx::vectors(partial)[1 + t] = out[q][t] * inverse;
                    }
                }
            }
        }
    }

    // The scores of `count` key blocks (up to kDecodeBatch) of the two query heads into the scratch's pairs of blocks.
    static void scores(const Vector<_Float16> * tiles, int count, const uint32_t (&pairs)[2][kHeadDimensions / 2],
                       Vector<float> scale, Vector<_Float16> * out) {
        const Vector<_Float16> * lines[kDecodeBatch];
        for (int b = 0; b < kDecodeBatch; b++) lines[b] = tiles + (b < count ? b : count - 1) * kBlockVectors;
        Vector<float> s[2][kDecodeBatch];
#pragma clang loop unroll(full)
        for (int b = 0; b < kDecodeBatch; b++) s[0][b] = s[1][b] = Vector<float>::zero();
        for (int p = 0; p < kHeadDimensions / 2; p++) {
            const Vector<_Float16> w0 = hvx::reinterpret<_Float16>(Vector<uint32_t>::splat(pairs[0][p]));
            const Vector<_Float16> w1 = hvx::reinterpret<_Float16>(Vector<uint32_t>::splat(pairs[1][p]));
#pragma clang loop unroll(full)
            for (int b = 0; b < kDecodeBatch; b++) {
                const Vector<_Float16> line = lines[b][p];
                s[0][b] = hvx::dot_product_accumulate(s[0][b], line, w0);
                s[1][b] = hvx::dot_product_accumulate(s[1][b], line, w1);
            }
        }
#pragma clang loop unroll(full)
        for (int b = 0; b < kDecodeBatch; b += 2) {
            out[b / 2] = to_float16(s[0][b] * scale, s[0][b + 1] * scale);
            out[16 + b / 2] = to_float16(s[1][b] * scale, s[1][b + 1] * scale);
        }
    }

    // Per query head: its keys past `keys` masked, the probabilities in place, its offset and sum.
    static void softmax(Vector<_Float16> * scores, int keys, float (&statistics)[2][2][32]) {
        keys = keys < 32 * kDecodeChunkBlocks ? keys : 32 * kDecodeChunkBlocks;
        const Vector<_Float16> lowest = Vector<_Float16>::splat_bits(0xFBFF);
        for (int q = 0; q < 2; q++) {
            Vector<_Float16> * v = scores + 16 * q;
            if (keys % 64 != 0) v[keys / 64] = select(hvx::Mask::first_bytes(2 * (keys % 64)), v[keys / 64], lowest);
            for (int i = (keys + 63) / 64; i < 16; i++) v[i] = lowest;
            Vector<_Float16> maximum = lowest;
            for (int i = 0; i < 16; i++) maximum = max(maximum, v[i]);
            for (int bytes = 64; bytes >= 2; bytes >>= 1) maximum = max(maximum, rotate_right_bytes(maximum, bytes));
            const Vector<int16_t> offset = round_to_int16(maximum) + Vector<int16_t>::splat(1);
            Vector<float> sums[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                     Vector<float>::zero()};
            vector_math::softmax_exp2(v, v, 1, to_float16(offset - Vector<int16_t>::splat(26)),
                                      offset - Vector<int16_t>::splat(12), sums);
            hvx::store(statistics[q][0], to_float((hvx::reinterpret<int32_t>(offset) << 16) >> 16));
            hvx::store(statistics[q][1], vector_math::sum_to_all_lanes((sums[0] + sums[1]) + (sums[2] + sums[3])));
        }
    }

    // The outputs of `count` key blocks of batch `batch` by their probabilities.
    static void values(const Vector<_Float16> * tiles, int count, const Vector<_Float16> * probabilities, int batch,
                       Vector<float> (&out)[2][kHeadTiles]) {
        for (int block = 0; block < count; block++) {
            const Vector<_Float16> * tile = tiles + block * kBlockVectors;
            const int key_block = kDecodeBatch * batch + block;
            const auto * p0 = reinterpret_cast<const uint32_t *>(probabilities) + 16 * key_block;
            const auto * p1 = reinterpret_cast<const uint32_t *>(probabilities + 16) + 16 * key_block;
            for (int i = 0; i < 16; i++) {
                const Vector<_Float16> w0 = hvx::reinterpret<_Float16>(Vector<uint32_t>::splat(p0[i]));
                const Vector<_Float16> w1 = hvx::reinterpret<_Float16>(Vector<uint32_t>::splat(p1[i]));
#pragma clang loop unroll(full)
                for (int t = 0; t < kHeadTiles; t++) {
                    const Vector<_Float16> line = tile[16 * t + i];
                    out[0][t] = hvx::dot_product_accumulate(out[0][t], line, w0);
                    out[1][t] = hvx::dot_product_accumulate(out[1][t], line, w1);
                }
            }
        }
    }
};

using DecodeAttentionSchedule =
    schedule::Pipeline<DecodeAttentionArguments, schedule::Chain<schedule::Stage<DecodeItems, schedule::OnWorkers<0>>>>;

// The heads' outputs (fp16) from their chunks: running offset M, sum L and output O, per chunk (offset I, sum l, output
// o) with m = max(M, I) the weights L 2^(M - m) and l 2^(I - m) over their total.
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
                for (int t = 0; t < kHeadTiles; t++) merged[t] = hvx::vectors(partial)[1 + t];
                running = offset;
                total = sum;
                continue;
            }
            float kept;
            float added;
            attention::merge_part(running, total, offset, sum, kept, added);
            const Vector<float> keep = Vector<float>::splat(kept);
            const Vector<float> add = Vector<float>::splat(added);
            for (int t = 0; t < kHeadTiles; t++) merged[t] = merged[t] * keep + hvx::vectors(partial)[1 + t] * add;
        }
        Vector<_Float16> * o = hvx::vectors(outputs + head * kHeadDimensions);
        o[0] = to_float16(merged[0], merged[1]);
        o[1] = to_float16(merged[2], merged[3]);
    }
}

runtime::Status decode_attention(runtime::Session & session, const DecodeAttentionArguments & a, _Float16 * outputs) {
    const int items = kKvHeads * a.chunks;
    if (const runtime::Status status =
            DecodeAttentionSchedule::run(session, a, items < fetch::kLanes ? items : fetch::kLanes);
        !status) {
        return status;
    }
    merge_chunks(a, outputs);
    return {};
}

// The decode's linear layers: int8 (the GEMM's stream) or Q4_0.
struct DecodeLayer {
    LayerWeights weights;
    const uint8_t * blob_4bit;
    const int32_t * offsets_4bit;

    runtime::Status linear(runtime::Session & session, int stream_part, int scales_part, int part_4bit,
                           const gemv::Row & x, const gemv::Output & y, int k, int n) const {
        const runtime::Int8Scale * scales = runtime::int8_scales(session);
        if (blob_4bit != nullptr) {
            return gemv::run(session, scales, gemv::Format::kQ4, k, n, blob_4bit + offsets_4bit[part_4bit], nullptr, x,
                             y);
        }
        return gemv::run(session, scales, gemv::Format::kInt8, k, n, weights.part<uint8_t>(stream_part),
                         weights.part<float>(scales_part), x, y);
    }
};

// The RMSNorm (epsilon 1e-5, gamma) of the residual stream as a gemv row.
gemv::Row normalized(const float * x, const float * gamma) {
    return {gemv::Row::Kind::kNormalized, x, gamma, 1e-5f, nullptr, nullptr};
}

// A next gemv's row parameters (kLlmHidden floats) into L2 while the current gemv streams (its lanes issue DMA only):
// the first unit quantizes the row with them.
void prefetch_row_parameters(const float * parameters) {
    hvx::prefetch_to_l2(parameters, 128, 128, kLlmHidden * 4 / 128);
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

        // the output projection's input as the prefill's: the fp16 rows times the inverse smoothing in fp16
        prefetch_row_parameters(layer.weights.part<float>(layer_part::kPostAttentionNormGamma));
        status = layer.linear(session, layer_part::kOutputWeights, layer_part::kOutputScales, q4::kOutput,
                              {gemv::Row::Kind::kHalves, nullptr, nullptr, 0.0f, attention_rows,
                               layer.weights.part<float>(layer_part::kOutputInverseScale)},
                              {x, gemv::Epilogue::kAccumulate, nullptr}, kQueryWidth, kLlmHidden);
        if (!status) return status;
        timer.lap(decode_stat::kOutputMicroseconds);

        // ReLU^2 times fc2's inverse smoothing in f32, as the prefill's WriteHidden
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
    const runtime::Int8Scale * scales = runtime::int8_scales(session);
    if (references_4bit != nullptr) {
        const int32_t * lm_head = references_4bit + layers_4bit * kLlmLayer4BitReferences;
        status = gemv::run(session, scales, gemv::Format::kQ4, kLlmHidden, columns,
                           session.model_base(lm_head[0]) + lm_head[1], nullptr, row, out);
    } else {
        status = gemv::run(session, scales, gemv::Format::kInt8, kLlmHidden, columns,
                           session.model_base(head[head_reference::kLmHeadSlot]) + head[head_reference::kLmHeadOffset],
                           reinterpret_cast<const float *>(session.model_base(head[head_reference::kScalesSlot]) +
                                                           head[head_reference::kScalesOffset]),
                           row, out);
    }
    timer.lap(decode_stat::kHeadMicroseconds);
    if (!status) return status;
    memcpy(logits, state.logits.get(), static_cast<size_t>(columns) * 4);
    if (layers > 0) cache.keys_count = position + 1;
    return {};
}

// ---- the vision encoder: groups of whole images of up to kGroupPatches patches, in a layout with each image on a
// 32-row boundary (its padding rows after it)

struct VisionWorkspace {
    int patches;      // the group's
    int first_patch;  // the group's first in the batch
    int images;
    int layout_rows;
    int image_first_rows[kMaximumImages + 1];
    int image_patches[kMaximumImages];
    runtime::HeapArray<int> patch_of_row;  // layout row -> patch of the group (-1: padding)
    runtime::HeapArray<float> x;           // the batch's [patches][1152]
    runtime::HeapArray<float> row_scales;
    runtime::HeapArray<float> hidden_scales;
    runtime::HeapArray<Vector<_Float16>> gelu_tanh;
    runtime::HeapArray<Vector<_Float16>> gelu_erf;
    // in `shared`: a layer's attention (the batch's output rows, the group's tiles), then its MLP (the batch's hidden
    // tiles, vision_transformer::mlp), then the tail
    runtime::HeapArray<uint8_t> shared;
    _Float16 * attention_output;  // [patches][1152]
    _Float16 * queries;           // Q^T [head][block][3]
    _Float16 * keys;              // K [head][block][3]
    _Float16 * values;            // V^T [head][3][block]
    uint8_t * hidden_tiles;
    _Float16 * projector;  // [tokens][11520]
    uint16_t * projector_maxima;
    int batch_capacity;  // patches of the batch buffers
};

// The buffers for batches of `batch_patches` patches (grown when a call needs more).
runtime::Status allocate_vision(VisionWorkspace * w, int batch_patches) {
    if (w->batch_capacity >= batch_patches) return {};
    const size_t rows = static_cast<size_t>(batch_patches + 63) / 64 * 64;
    const auto pages = [](size_t bytes) { return (bytes + 4095) / 4096 * 4096; };
    const size_t output_bytes = pages(rows * kVisionHidden * sizeof(_Float16));
    const size_t head_tile_bytes = pages(static_cast<size_t>(kVisionHeads) * (kGroupRows / 32) * kVisionHeadTiles *
                                         kTileHalfwords * sizeof(_Float16));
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

// The vision QKV, whose stream holds the attention's tile layout: per section (Q, K, V) of 36 column blocks, block
// 2 h + t is d-tile t of head h and block 32 + m dims 64 .. 71 of heads 4 m .. 4 m + 3. Per writer unit 4 column
// blocks: two heads' d-tiles 0 and 1 (per part a head and a 32-row block), or the section's last unit, d-tile 2 of
// every head (per part four heads, both 32-row blocks), whose dims 72 .. 95 are zero.
struct VisionQkvArguments {
    float * row_scales;
    int rows;  // layout rows
    const uint8_t * stream;
    const float * column_scales;
    const float * bias;
    VisionWorkspace * w;
};

struct VisionQkvLayout;

struct WriteVisionQkv {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const w8a8::StreamRun<VisionQkvLayout> & r, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<w8a8::StreamSums<VisionQkvLayout>> sums);
};

struct VisionQkvLayout {
    using Arguments = VisionQkvArguments;
    static constexpr int kK = kVisionHidden;
    static constexpr int kN = 3 * kVisionHidden;
    static constexpr int kGroup = 4;
    static constexpr int kRunBlocks = kVisionHidden / 32;
    static constexpr int kChunkBlocks = kGroupRows / 64;
    static const uint8_t * stream(const Arguments & a) { return a.stream; }
    using Write = WriteVisionQkv;
};

template <int kParts>
void WriteVisionQkv::run(const w8a8::StreamRun<VisionQkvLayout> & r, schedule::Unit unit, schedule::Part<kParts> part,
                         schedule::In<w8a8::StreamSums<VisionQkvLayout>> sums) {
    static_assert(kParts == 4 && kVisionHeads == 16);
    const VisionQkvArguments & a = *r.layer;
    const VisionWorkspace & w = *a.w;
    const int blocks = w.layout_rows / 32;
    const int row_block = w8a8::stream_row_block(r, unit.index);
    const int column_block = w8a8::stream_column_block(r, unit.index);
    const int section = column_block / (kVisionHidden / 32);
    const int group = column_block % (kVisionHidden / 32) / 4;
    const auto values = [&](int b, int block, int quad, Vector<float>(&v)[4]) {
        const int column = 32 * (column_block + b);
        w8a8::quad_values(sums.data + static_cast<size_t>(b) * w8a8::kSliceVectors, 8 * (block % 2) + quad,
                          a.row_scales + 32 * block + 4 * quad, hvx::load(a.column_scales + column),
                          hvx::load(a.bias + column), v);
    };
    const auto tile = [&](int head, int block, int t) {
        _Float16 * base = section == 0 ? w.queries : section == 1 ? w.keys : w.values;
        const size_t index = section == 2 ? (static_cast<size_t>(head) * kVisionHeadTiles + t) * blocks + block
                                          : (static_cast<size_t>(head) * blocks + block) * kVisionHeadTiles + t;
        return hvx::vectors(base + index * kTileHalfwords);
    };

    if (group < 8) {
        const int head = 2 * group + part.index % 2;
        const int block = 2 * row_block + part.index / 2;
        if (32 * block >= a.rows) return;
        Words rows[32];
        for (int quad = 0; quad < 8; quad++) {
            Vector<float> low[4];
            Vector<float> high[4];
            values(2 * (part.index % 2), block, quad, low);
            values(2 * (part.index % 2) + 1, block, quad, high);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++) rows[4 * quad + i] = hvx::reinterpret<uint32_t>(to_float16(low[i], high[i]));
        }
        if (section == 1) {
            row_pair_lines(rows, tile(head, block, 0), tile(head, block, 1));
        } else {
            attention::transpose_rows(rows, tile(head, block, 0), tile(head, block, 1));
        }
        return;
    }

    const Vector<_Float16> zero = Vector<_Float16>::zero();
    for (int half = 0; half < 2; half++) {
        const int block = 2 * row_block + half;
        if (32 * block >= a.rows) break;
        Words rows[32];  // per row the 32 columns of heads 4 part .. + 3, then zeros
        for (int quad = 0; quad < 8; quad++) {
            Vector<float> v[4];
            values(part.index, block, quad, v);
#pragma clang loop unroll(full)
            for (int i = 0; i < 4; i++) {
                rows[4 * quad + i] = hvx::reinterpret<uint32_t>(to_float16(v[i], Vector<float>::zero()));
            }
        }
        if (section == 1) {
            for (int line = 0; line < 16; line++) {
                const Vector<_Float16> pairs = fp16_tile::lines_of_rows(hvx::reinterpret<_Float16>(rows[2 * line]),
                                                                        hvx::reinterpret<_Float16>(rows[2 * line + 1]))
                                                   .low();
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; k++) {
                    tile(4 * part.index + k, block, 2)[line] =
                        select(hvx::Mask::first_bytes(32), rotate_right_bytes(pairs, 32 * k), zero);
                }
            }
        } else {
            Vector<_Float16> lines[16];
            attention::transpose_rows(rows, lines, nullptr);
            for (int k = 0; k < 4; k++) {
                Vector<_Float16> * t = tile(4 * part.index + k, block, 2);
#pragma clang loop unroll(full)
                for (int line = 0; line < 16; line++) t[line] = line < 4 ? lines[4 * k + line] : zero;
            }
        }
    }
}

// The vision attention of one head: its K / V^T tiles in a slot of the frame's stream, per unit a query block of an
// image against the image's key blocks.
struct VisionAttentionArguments {
    const VisionWorkspace * w;
    const int16_t * unit_images;  // per unit its image
    const int16_t * unit_blocks;  // its query block
    int head;
};

struct VisionLayout {
    using Arguments = VisionAttentionArguments;
    static constexpr int kDTiles = kVisionHeadTiles;
    struct Queries : HalfTiles<static_cast<size_t>(kVisionHeadTiles + 1) * 16> {};
    struct Scores : HalfTiles<static_cast<size_t>(kVisionKeyBlocks) * 16> {};
    struct Probabilities : HalfTiles<static_cast<size_t>(kVisionKeyBlocks + 1) * 16> {};
    struct Outputs : HalfTiles<static_cast<size_t>(kVisionHeadTiles) * 16> {};
    using KeyValues = HeadKeyValues<VisionAttentionArguments, &VisionAttentionArguments::head>;
    static attention::KeyRuns runs(const Arguments & a, int unit, const uint8_t * slot) {
        const int image = a.unit_images[unit];
        const int first = a.w->image_first_rows[image] / 32;
        const int keys = a.w->image_patches[image];
        const size_t value_tiles = static_cast<size_t>(a.w->layout_rows / 32) * kVisionHeadTiles;
        attention::KeyRuns k;
        k.count = 1;
        k.scale = 1.0f;
        k.runs[0] = {tiles_at(slot, static_cast<size_t>(first) * kVisionHeadTiles),
                     tiles_at(slot, value_tiles + first),
                     a.w->layout_rows / 32,
                     (keys + 31) / 32,
                     keys,
                     false};
        return k;
    }
    static float * statistics(const Arguments &, int) { return nullptr; }
};

struct LoadVisionQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const VisionAttentionArguments & a, schedule::Unit unit, schedule::Out<VisionLayout::Queries> out) {
        const int block = a.unit_blocks[unit.index];
        const Vector<_Float16> * tiles =
            hvx::vectors(a.w->queries + (static_cast<size_t>(a.head) * (a.w->layout_rows / 32) + block) *
                                            kVisionHeadTiles * kTileHalfwords);
        for (int v = 0; v < kVisionHeadTiles * 16; v++) out.data[v] = tiles[v];
        attention::write_score_block(out.data + kVisionHeadTiles * 16, kVisionHeadDimensions);
    }
};

// The block's rows of its image (in patch order) at the head's 72 columns: dimensions 0 .. 63 by an unaligned store,
// 64 .. 71 by a masked one (rows of 1152 halfwords keep those 16 bytes within an aligned vector).
struct WriteVisionRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const VisionAttentionArguments & a, schedule::Unit unit, schedule::In<VisionLayout::Outputs> in) {
        const VisionWorkspace & w = *a.w;
        const int block = a.unit_blocks[unit.index];
        Words low[32];
        Words high[32];
        attention::untranspose_rows(in.data, in.data + 16, low);
        attention::untranspose_rows(in.data + 32, nullptr, high);
        const size_t first_byte = static_cast<size_t>(a.head) * kVisionHeadDimensions * sizeof(_Float16);
        const int tail = static_cast<int>((first_byte + 128) % 128);
        const hvx::Mask mask = hvx::and_not(hvx::Mask::first_bytes_up_to_128(tail + 16), hvx::Mask::first_bytes(tail));
        for (int r = 0; r < 32; r++) {
            const int patch = w.patch_of_row[32 * block + r];
            if (patch < 0) continue;
            uint8_t * row = reinterpret_cast<uint8_t *>(w.attention_output +
                                                        static_cast<size_t>(w.first_patch + patch) * kVisionHidden);
            hvx::store_unaligned(row + first_byte, low[r]);
            hvx::store_masked(row + (first_byte + 128) / 128 * 128, mask, rotate_right_bytes(high[r], 128 - tail));
        }
    }
};

using VisionAttentionSchedule = schedule::Pipeline<
    VisionAttentionArguments,
    schedule::Chain<schedule::Stage<LoadVisionQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<attention::RunScores<VisionLayout>, schedule::OnDriver<0>, schedule::Ring<6>>,
                    schedule::Stage<attention::RunSoftmax<VisionLayout>, schedule::OnWorkers<1>, schedule::Ring<6>>,
                    schedule::Stage<attention::RunValues<VisionLayout>, schedule::OnDriver<1>, schedule::Ring<3>>,
                    schedule::Stage<WriteVisionRows, schedule::OnWorkers<2>>>>;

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
    const size_t halfwords = static_cast<size_t>(w->layout_rows / 32) * kVisionHeadTiles * kTileHalfwords;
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

// A layer's norm1, QKV and attention for the group (of the batch's x from its first patch on), the attention's rows
// into the batch's.
runtime::Status run_vision_attention(runtime::Session & session, const LayerWeights & layer, VisionWorkspace * w,
                                     int32_t * statistics) {
    runtime::StageTimer timer(statistics);
    const VisionQkvArguments qkv{w->row_scales.get(),
                                 w->layout_rows,
                                 layer.part<uint8_t>(vision_part::kQkvWeights),
                                 layer.part<float>(vision_part::kQkvScales),
                                 layer.part<float>(vision_part::kQkvBias),
                                 w};
    runtime::Status status = normalize_and_multiply<VisionQkvLayout>(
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

// A layer's output projection and MLP on the batch's `patches` rows.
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
        session, {w->x.get(), patches, w->row_scales.get(), w->hidden_tiles, w->hidden_scales.get(), &w->gelu_tanh},
        mlp, 1e-6f, vector_math::GeluForm::kTanh, statistics);
    if (!status) return status;
    statistics[vision_stat::kLayersMicroseconds] += timer.elapsed();
    return {};
}

// The tail: per token (4 consecutive patches) each patch's post LayerNorm, then its merger LayerNorm (over the patch's
// 1152 values, with its slot's quarter of the tiled gamma / beta), all in f32, quantized into the tokens' tiles
// (normalize_and_multiply); the projector's fc1 (GELU erf) and fc2 into y.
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
            auto * row = const_cast<Vector<float> *>(rows[r]);  // the token's patches in its lane slot, in place
            for (int patch = 0; patch < 4; patch++) {
                Vector<float> * values = row + patch * kVectors;
                kernels::layer_norm::normalize_row<kVectors>(values, values, hvx::vectors(post_gamma),
                                                             hvx::vectors(post_beta), 1e-6f);
                kernels::layer_norm::normalize_row<kVectors>(values, values,
                                                             hvx::vectors(merger_gamma) + patch * kVectors,
                                                             hvx::vectors(merger_beta) + patch * kVectors, 1e-6f);
            }
            for (int i = 0; i < kK / 64; i++) out[r][i] = to_float16(row[2 * i], row[2 * i + 1]);
        }
    }
};

using TailFc1 = Gemm<kTokenWidth, kProjectorHidden, 8, 8, 8, Gelu>;
using TailFc2 = Gemm<kProjectorHidden, kOutputWidth, 2, 4, 5, Assign>;

runtime::Status run_vision_tail(runtime::Session & session, const LayerWeights & layer, VisionWorkspace * w,
                                const float * x, int patches, float * y, int32_t * statistics) {
    if (patches % 4 != 0) return std::unexpected(runtime::Error::kBadParameter);
    runtime::StageTimer timer(statistics);
    const int tokens = patches / 4;
    const Handover handover{w->projector, w->projector_maxima, kProjectorHidden / 32,
                            kProjectorHidden / (32 * TailFc1::kGroup), kGroupPatches / 4};
    {  // fc1 in a frame of the GELU table (built once into w->gelu_erf)
        schedule::Frame<gelu::Table> table(session);
        if (const runtime::Status placed = table.status(); !placed) return placed;
        if (!gelu::place_table(w->gelu_erf, table.get<gelu::Table>(), vector_math::GeluForm::kErf)) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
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
        const runtime::Status status = normalize_and_multiply<TailFc1>(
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
    const runtime::Status status = streamed<TailFc2>(session, fc2);
    if (!status) return status;
    timer.lap(vision_stat::kTailMicroseconds);
    return {};
}

}  // namespace

runtime::Status run_prefill(runtime::Session & session, const PrefillArguments & arguments) {
    const int layers = arguments.layers;
    if (layers < 1 || arguments.tokens < 1 || (arguments.tokens + 31) / 32 > kMostKeyBlocks) {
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
    for (int token = 0; token < tokens; token++) {  // vector stores: the workers read the rows by HVX loads
        Vector<float> * row = hvx::vectors(w->rope.get() + static_cast<size_t>(token) * kRopeValuesPerToken);
        const float * cosines = arguments.rope + static_cast<size_t>(token) * 64;
        const float * sines = arguments.rope + static_cast<size_t>(tokens + token) * 64;
        row[0] = hvx::load_unaligned(cosines);
        row[1] = hvx::load_unaligned(cosines + 32);
        row[2] = hvx::load_unaligned(sines);
        row[3] = hvx::load_unaligned(sines + 32);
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
    for (int v = 0; v < kLlmHidden / 32; v++) hvx::vectors(w->x.get())[v] = hvx::load_unaligned(arguments.x + 32 * v);
    for (int v = 0; v < kRopeValuesPerToken / 32; v++) {
        hvx::vectors(w->rope.get())[v] = hvx::load_unaligned(arguments.rope + 32 * v);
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

    // batches of whole images of at most kBatchPatches patches, layer by layer; a batch's groups of at most
    // kGroupPatches patches for the norm1, QKV and attention, its rows together for the output projection and MLP
    int32_t offsets[kMaximumImages + 1];
    int group_first[kBatchPatches / 32 + 1];  // the batch's groups: their first images, then the batch's end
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
    const size_t halfwords = static_cast<size_t>(kKvHeads) * blocks * kHeadTiles * kTileHalfwords;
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

}  // namespace benzene::models::cosmos3_edge
