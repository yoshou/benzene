#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/attention.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/kernels/rows.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/pipeline.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace attention = kernels::attention;
namespace attention_part = protocol::sam2::memory_attention_part;
namespace fp16_tile = kernels::fp16_tile;
namespace layer_norm = kernels::layer_norm;
namespace layer_part = protocol::sam2::memory_layer_part;
namespace rows = kernels::rows;
namespace stat = protocol::sam2::memory_attention_stat;
using fp16_tile::kVectors;
using hvx::Vector;
using hvx::VectorPair;
using protocol::sam2::kHidden;
using protocol::sam2::kMaximumMemories;
using protocol::sam2::kMaximumPointers;
using protocol::sam2::kMemoryDimensions;
using protocol::sam2::kMemoryFrames;
using protocol::sam2::kMemoryLayers;
using protocol::sam2::kPointerTokens;
using protocol::sam2::kTokens;
using Words = hvx::transpose_network::Words;

constexpr float kNormEpsilon = 1e-5f;   // nn.LayerNorm's default
constexpr float kPositionScale = 0.1f;  // pos_enc_at_input: curr + 0.1 * curr_pos
constexpr int kMlpHidden = 2048;
constexpr int kHiddenTiles = kHidden / 32;
constexpr int kMemoryTiles = kMemoryDimensions / 32;
constexpr int kMlpTiles = kMlpHidden / 32;
constexpr int kBlocks = kTokens / 32;  // query blocks; key blocks of a pass
constexpr int kPassKeys = kBlocks * 32;
constexpr int kPointerValues = kMaximumPointers * kPointerTokens * kMemoryDimensions;
constexpr int kMaximumMemoryTokens = kMaximumMemories * kTokens + kMaximumPointers * kPointerTokens;
constexpr int kRowsPerItem = 16;
constexpr int kLayerReferences = protocol::blob_references(layer_part::kCount);
constexpr int kSineDimensions = kHidden / 2;  // get_1d_sine_pe: sin | cos of 128 frequencies
// K and V^T tiles of the keys of an attention call or pass, in a layer's frame: K [key block][d tile], V^T
// [d tile][key block].
constexpr size_t kKeyTiles = static_cast<size_t>(kBlocks) * kHiddenTiles;
struct KeyTileRegion : schedule::Region<Vector<_Float16>, kKeyTiles * kVectors> {};
struct ValueTileRegion : schedule::Region<Vector<_Float16>, kKeyTiles * kVectors> {};
using LayerFrame = schedule::Frame<KeyTileRegion, ValueTileRegion>;

struct Workspace {
    runtime::HeapArray<float> x;              // the residual stream [kTokens][kHidden]
    runtime::HeapArray<_Float16> queries;     // Q^T per query block: its tiles and the scores' output block
    runtime::HeapArray<float> state;          // the cross-attention's running O rows [kTokens][kHidden]
    runtime::HeapArray<float> statistics;     // per query block a pass's offsets and sums, then the running ones
    runtime::HeapArray<_Float16> key_inputs;  // the memory tokens + their positions [memory tokens][64]
    runtime::HeapArray<int> value_rows;       // per memory token: its bank row (the value projection's input)
};

runtime::Status allocate_workspace(Workspace * w) {
    if (w->x) return {};
    bool allocated = runtime::allocate(w->x, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->queries, static_cast<size_t>(kBlocks) * (kHiddenTiles + 1) * 1024);
    allocated &= runtime::allocate(w->state, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->statistics, static_cast<size_t>(kBlocks) * 4 * 32);
    allocated &= runtime::allocate(w->key_inputs, static_cast<size_t>(kMaximumMemoryTokens) * kMemoryDimensions);
    allocated &= runtime::allocate(w->value_rows, static_cast<size_t>(kMaximumMemoryTokens));
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    return {};
}

// The cross-attention's inputs per memory token: the key input (memory + its position, fp32 sum rounded to fp16) and
// the value input's bank row. A spatial memory's position: memory position + maskmem_tpos_enc[6 - t_pos]; an object
// pointer's 4 tokens (its 64-value quarters): its temporal position encoding.
struct MemoryInputJob {
    const _Float16 * bank;
    int pointer_slot;  // the bank slot holding the pointer tokens
    int count;         // memory tokens
    const int32_t * slots;
    const int32_t * times;
    int memories;
    const float * memory_position;     // [kTokens][64]
    const float * temporal_encodings;  // [kMemoryFrames][64]
    const float * pointer_positions;   // [pointers][64]
    _Float16 * key_inputs;
    int * value_rows;
};

void make_memory_inputs(void * context, int item, int) {
    const auto * job = static_cast<const MemoryInputJob *>(context);
    const int spatial = job->memories * kTokens;
    const int end = (item + 1) * kRowsPerItem < job->count ? (item + 1) * kRowsPerItem : job->count;
    for (int row = item * kRowsPerItem; row < end; row++) {
        const Vector<float> * position;
        Vector<float> addend[2];
        int bank_row;
        if (row < spatial) {
            const int memory = row / kTokens;
            const int token = row % kTokens;
            const Vector<float> * time =
                hvx::vectors(job->temporal_encodings + (kMemoryFrames - 1 - job->times[memory]) * kMemoryDimensions);
            position = hvx::vectors(job->memory_position + static_cast<size_t>(token) * kMemoryDimensions);
            addend[0] = position[0] + time[0];
            addend[1] = position[1] + time[1];
            bank_row = job->slots[memory] * kTokens + token;
        } else {
            const int pointer_token = row - spatial;
            position = hvx::vectors(job->pointer_positions + (pointer_token / kPointerTokens) * kMemoryDimensions);
            addend[0] = position[0];
            addend[1] = position[1];
            bank_row = job->pointer_slot * kTokens + pointer_token;
        }
        const VectorPair<float> memory = to_float32(hvx::vectors(job->bank + static_cast<size_t>(bank_row) * 64)[0]);
        hvx::vectors(job->key_inputs + static_cast<size_t>(row) * kMemoryDimensions)[0] =
            to_float16(memory.low() + addend[0], memory.high() + addend[1]);
        job->value_rows[row] = bank_row;
    }
}

// get_1d_sine_pe(distance / scale, 256) through obj_ptr_tpos_proj (fp32).
void pointer_position(const float * weights, const float * bias, int distance, int scale, float * out) {
    const float t = static_cast<float>(distance) / static_cast<float>(scale);
    float encoding[kHidden];
    for (int i = 0; i < kSineDimensions; i++) {
        const float frequency = powf(10000.0f, static_cast<float>(2 * (i / 2)) / static_cast<float>(kSineDimensions));
        encoding[i] = sinf(t / frequency);
        encoding[kSineDimensions + i] = cosf(t / frequency);
    }
    for (int o = 0; o < kMemoryDimensions; o++) {
        float sum = bias[o];
        for (int i = 0; i < kHidden; i++) sum += weights[o * kHidden + i] * encoding[i];
        out[o] = sum;
    }
}

struct AddJob {
    const float * embedding;
    const float * vector;  // [kHidden]
    float * out;
};

void add_vector(void * context, int item, int) {
    const auto * job = static_cast<const AddJob *>(context);
    const Vector<float> * vector = hvx::vectors(job->vector);
    for (int row = item * kRowsPerItem; row < (item + 1) * kRowsPerItem; row++) {
        const Vector<float> * x = hvx::vectors(job->embedding + static_cast<size_t>(row) * kHidden);
        Vector<float> * out = hvx::vectors(job->out + static_cast<size_t>(row) * kHidden);
        for (int i = 0; i < kHidden / 32; i++) out[i] = x[i] + vector[i];
    }
}

// ---- the pipelines of a layer

struct LayerArguments {
    float * x;                // the residual stream
    const float * embedding;  // layer 0: x = embedding + 0.1 positions
    const float * positions;
    const float * gamma;  // the pipeline's norm
    const float * beta;
    const uint8_t * weights;   // its projection: q | k | v, q, the output, fc1 or the memory keys'
    const uint8_t * weights2;  // the memory values', fc2
    const float * rotations;   // [kTokens][4][2][32]: per position and group of 32 dimension pairs cos, then sin
    _Float16 * queries;        // Q^T per query block
    // a cross-attention pass: memory tokens [first_key, first_key + keys), the first `spatial` of all rotated
    const _Float16 * key_inputs;
    const _Float16 * bank;
    const int * value_rows;
    int first_key;
    int keys;
    int spatial;
    bool first_pass;
    float * state;        // the running O rows
    float * statistics;   // per query block: the pass's offsets and sums, the running ones
    float * conditioned;  // the last layer: the final norm of x
    const float * final_gamma;
    const float * final_beta;
};

struct HiddenTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct QkvTiles : fp16_tile::Buffer<3 * kHiddenTiles> {};
struct QueryOutputTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct ProjectionInput : fp16_tile::Buffer<kHiddenTiles> {};
struct ProjectionOutput : fp16_tile::Buffer<kHiddenTiles> {};
struct KeyInputTiles : fp16_tile::Buffer<kMemoryTiles> {};
struct ValueInputTiles : fp16_tile::Buffer<kMemoryTiles> {};
struct MemoryKeyTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct MemoryValueTiles : fp16_tile::Buffer<kHiddenTiles> {};
struct MlpHiddenTiles : fp16_tile::Buffer<kMlpTiles> {};
struct MlpActivatedTiles : fp16_tile::Buffer<kMlpTiles> {};
struct MlpOutputTiles : fp16_tile::Buffer<kHiddenTiles> {};

template <int kK, int kN>
struct LayerWeightsOf : fp16_tile::Weights<kK, kN> {
    static const uint8_t * source(const LayerArguments & a) { return a.weights; }
};
template <int kK, int kN>
struct LayerWeights2Of : fp16_tile::Weights<kK, kN> {
    static const uint8_t * source(const LayerArguments & a) { return a.weights2; }
};
using QkvWeights = LayerWeightsOf<kHiddenTiles, 3 * kHiddenTiles>;
using SquareWeights = LayerWeightsOf<kHiddenTiles, kHiddenTiles>;
using MemoryKeyWeights = LayerWeightsOf<kMemoryTiles, kHiddenTiles>;
using MemoryValueWeights = LayerWeights2Of<kMemoryTiles, kHiddenTiles>;
using Fc1Weights = LayerWeightsOf<kHiddenTiles, kMlpTiles>;
using Fc2Weights = LayerWeights2Of<kMlpTiles, kHiddenTiles>;

// The axial RoPE of a 64-value group j of a row at `position`: pairs (2 i, 2 i + 1) as complex numbers times
// cos + i sin of the table (fp32 arithmetic).
[[gnu::always_inline]] inline Vector<_Float16> rotate(Vector<_Float16> values, const float * rotations, int position,
                                                      int group) {
    const Vector<float> * rotation = hvx::vectors(rotations + static_cast<size_t>(position) * 4 * 64);
    const VectorPair<float> pairs = to_float32_deinterleaved(values);
    const Vector<float> c = rotation[2 * group];
    const Vector<float> s = rotation[2 * group + 1];
    return to_float16_interleaved(pairs.low() * c - pairs.high() * s, pairs.low() * s + pairs.high() * c);
}

// The norm of the unit's rows of x into activation tiles (layer 0's first: x = embedding + 0.1 positions first).
template <bool kFirst>
struct NormalizeX {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::Out<HiddenTiles> tiles) {
        const auto * gamma = hvx::vectors(a.gamma);
        const auto * beta = hvx::vectors(a.beta);
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHiddenTiles];
            for (int p = 0; p < 2; p++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line + p;
                Vector<float> * stream = hvx::vectors(a.x + row * kHidden);
                if constexpr (kFirst) {
                    const Vector<float> * embedding = hvx::vectors(a.embedding + row * kHidden);
                    const Vector<float> * positions = hvx::vectors(a.positions + row * kHidden);
                    for (int i = 0; i < kHiddenTiles; i++) {
                        x[p][i] = embedding[i] + positions[i] * kPositionScale;
                        stream[i] = x[p][i];
                    }
                } else {
                    for (int i = 0; i < kHiddenTiles; i++) x[p][i] = stream[i];
                }
            }
            layer_norm::normalize<2, kHiddenTiles>(x, gamma, beta, kNormEpsilon);
            rows::store_pair_to_tiles<kHidden>(x[0], x[1], tiles.data, line);
        }
    }
};

// Rotated q of a row block (output tiles) -> its Q^T tiles and the scores' output block.
inline void write_queries(const Vector<_Float16> * q, const float * rotations, int block, Vector<_Float16> * queries) {
    for (int group = 0; group < kHiddenTiles / 2; group++) {
        Words rotated[32];
        for (int line = 0; line < 16; line++) {
            const VectorPair<_Float16> pair =
                fp16_tile::rows_of_lines(q[(2 * group) * kVectors + line], q[(2 * group + 1) * kVectors + line]);
            rotated[2 * line] = hvx::reinterpret<uint32_t>(rotate(pair.low(), rotations, 32 * block + 2 * line, group));
            rotated[2 * line + 1] =
                hvx::reinterpret<uint32_t>(rotate(pair.high(), rotations, 32 * block + 2 * line + 1, group));
        }
        attention::transpose_rows(rotated, queries + (2 * group) * kVectors, queries + (2 * group + 1) * kVectors);
    }
    attention::write_score_block(queries + kHiddenTiles * kVectors, kHidden);
}

// Rotated (when `rotated`) k of a row block -> its K tiles; v -> its V^T tiles, in the VTCM region.
inline void write_keys(const Vector<_Float16> * k, const Vector<_Float16> * v, const float * rotations, int position,
                       bool rotated, int block, Vector<_Float16> * keys, Vector<_Float16> * values) {
    Vector<_Float16> * key = keys + static_cast<size_t>(block) * kHiddenTiles * kVectors;
    for (int group = 0; group < kHiddenTiles / 2; group++) {
        for (int line = 0; line < 16; line++) {
            const Vector<_Float16> * first = k + (2 * group) * kVectors;
            const Vector<_Float16> * second = k + (2 * group + 1) * kVectors;
            if (!rotated) {
                key[(2 * group) * kVectors + line] = first[line];
                key[(2 * group + 1) * kVectors + line] = second[line];
                continue;
            }
            const VectorPair<_Float16> pair = fp16_tile::rows_of_lines(first[line], second[line]);
            const VectorPair<_Float16> lines =
                fp16_tile::lines_of_rows(rotate(pair.low(), rotations, position + 2 * line, group),
                                         rotate(pair.high(), rotations, position + 2 * line + 1, group));
            key[(2 * group) * kVectors + line] = lines.low();
            key[(2 * group + 1) * kVectors + line] = lines.high();
        }
        fp16_tile::transpose_tile_pair(v + (2 * group) * kVectors, v + (2 * group + 1) * kVectors,
                                       values + (static_cast<size_t>(2 * group) * kBlocks + block) * kVectors,
                                       values + (static_cast<size_t>(2 * group + 1) * kBlocks + block) * kVectors);
    }
}

struct SelfArrange {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::In<QkvTiles> qkv,
                    schedule::Held<KeyTileRegion> keys, schedule::Held<ValueTileRegion> values) {
        write_queries(qkv.data, a.rotations, unit.index,
                      hvx::vectors(a.queries) + static_cast<size_t>(unit.index) * (kHiddenTiles + 1) * kVectors);
        write_keys(qkv.data + kHiddenTiles * kVectors, qkv.data + 2 * kHiddenTiles * kVectors, a.rotations,
                   32 * unit.index, true, unit.index, keys.data, values.data);
    }
};

struct QueryArrange {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::In<QueryOutputTiles> q) {
        write_queries(q.data, a.rotations, unit.index,
                      hvx::vectors(a.queries) + static_cast<size_t>(unit.index) * (kHiddenTiles + 1) * kVectors);
    }
};

using SelfQkvSchedule =
    schedule::Pipeline<LayerArguments,
                       schedule::Chain<schedule::Stage<NormalizeX<false>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                                       schedule::Stage<fp16_tile::Matmul<HiddenTiles, QkvWeights, QkvTiles>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<SelfArrange, schedule::OnWorkers<1>>>>;

using FirstSelfQkvSchedule =
    schedule::Pipeline<LayerArguments,
                       schedule::Chain<schedule::Stage<NormalizeX<true>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                                       schedule::Stage<fp16_tile::Matmul<HiddenTiles, QkvWeights, QkvTiles>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<SelfArrange, schedule::OnWorkers<1>>>>;

using CrossQuerySchedule =
    schedule::Pipeline<LayerArguments,
                       schedule::Chain<schedule::Stage<NormalizeX<false>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                                       schedule::Stage<fp16_tile::Matmul<HiddenTiles, SquareWeights, QueryOutputTiles>,
                                                       schedule::OnDriver<0>, schedule::Ring<3>>,
                                       schedule::Stage<QueryArrange, schedule::OnWorkers<1>>>>;

// The attention of a query block against the keys in the VTCM region.
struct AttentionLayout {
    using Arguments = LayerArguments;
    static constexpr int kDTiles = kHiddenTiles;
    struct Queries : fp16_tile::Buffer<kHiddenTiles + 1> {};
    struct Scores : fp16_tile::Buffer<kBlocks> {};
    struct Probabilities : fp16_tile::Buffer<kBlocks + 1> {};
    struct Outputs : fp16_tile::Buffer<kHiddenTiles> {};
    static attention::KeyRange keys(const Arguments & a, int) { return {(a.keys + 31) / 32, a.keys, 0, 0}; }
    using KeyTiles = KeyTileRegion;
    using ValueTiles = ValueTileRegion;
    static int value_stride(const Arguments &) { return kBlocks; }
};

struct CopyQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::Out<AttentionLayout::Queries> queries) {
        const Vector<_Float16> * source =
            hvx::vectors(a.queries) + static_cast<size_t>(unit.index) * (kHiddenTiles + 1) * kVectors;
        for (int i = 0; i < (kHiddenTiles + 1) * kVectors; i++) queries.data[i] = source[i];
    }
};

// O^T -> the output projection's activation tiles.
struct OutputsToTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<AttentionLayout::Outputs> outputs, schedule::Out<ProjectionInput> tiles) {
        for (int tile = 0; tile < kHiddenTiles; tile += 2) {
            fp16_tile::transpose_tile_pair(outputs.data + tile * kVectors, outputs.data + (tile + 1) * kVectors,
                                           tiles.data + tile * kVectors, tiles.data + (tile + 1) * kVectors);
        }
    }
};

// x += the projection (fp32).
template <class Tiles>
inline void accumulate_x(float * x, int block, const Vector<_Float16> * tiles) {
    for (int line = 0; line < 16; line++) {
        Vector<float> values[2][kHiddenTiles];
        rows::tile_rows_f32<kHidden>(tiles, line, values[0], values[1]);
        for (int p = 0; p < 2; p++) {
            Vector<float> * stream = hvx::vectors(x + (32 * static_cast<size_t>(block) + 2 * line + p) * kHidden);
            for (int i = 0; i < kHiddenTiles; i++) stream[i] = stream[i] + values[p][i];
        }
    }
}

struct AccumulateProjection {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::In<ProjectionOutput> projection) {
        accumulate_x<ProjectionOutput>(a.x, unit.index, projection.data);
    }
};

using SelfAttentionSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<schedule::Stage<CopyQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<attention::HeldScores<AttentionLayout>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<attention::Softmax<AttentionLayout>, schedule::OnWorkers<1>, schedule::Ring<2>>,
                    schedule::Stage<attention::HeldValues<AttentionLayout>, schedule::OnDriver<1>, schedule::Ring<2>>,
                    schedule::Stage<OutputsToTiles, schedule::OnWorkers<2>, schedule::Ring<2>>,
                    schedule::Stage<fp16_tile::Matmul<ProjectionInput, SquareWeights, ProjectionOutput>,
                                    schedule::OnDriver<2>, schedule::Ring<2>>,
                    schedule::Stage<AccumulateProjection, schedule::OnWorkers<3>>>>;

// ---- the cross-attention's passes over the memory tokens: their K / V into the VTCM region, then every query block
// against them, merged into the running O rows

struct GatherMemory {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::Out<KeyInputTiles> keys,
                    schedule::Out<ValueInputTiles> values) {
        const int first = a.first_key + 32 * unit.index;
        const _Float16 * zero = kZeroRow;
        for (int line = 0; line < 16; line++) {
            const _Float16 * key_rows[2];
            const _Float16 * value_rows[2];
            for (int p = 0; p < 2; p++) {
                const int token = first + 2 * line + p;
                const bool valid = token < a.first_key + a.keys;
                key_rows[p] = valid ? a.key_inputs + static_cast<size_t>(token) * kMemoryDimensions : zero;
                value_rows[p] = valid ? a.bank + static_cast<size_t>(a.value_rows[token]) * kMemoryDimensions : zero;
            }
            rows::pair_to_tiles<kMemoryDimensions>(key_rows[0], key_rows[1], keys.data, line);
            rows::pair_to_tiles<kMemoryDimensions>(value_rows[0], value_rows[1], values.data, line);
        }
    }

    alignas(128) static constexpr _Float16 kZeroRow[kMemoryDimensions] = {};
};

struct MemoryArrange {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::In<MemoryKeyTiles> keys,
                    schedule::In<MemoryValueTiles> values, schedule::Held<KeyTileRegion> key_tiles,
                    schedule::Held<ValueTileRegion> value_tiles) {
        const int first = a.first_key + 32 * unit.index;  // the spatial memories start at multiples of kTokens
        write_keys(keys.data, values.data, a.rotations, first % kTokens, first < a.spatial, unit.index, key_tiles.data,
                   value_tiles.data);
    }
};

using MemoryKvSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<
        schedule::Stage<GatherMemory, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<schedule::Fuse<fp16_tile::Matmul<KeyInputTiles, MemoryKeyWeights, MemoryKeyTiles>,
                                       fp16_tile::Matmul<ValueInputTiles, MemoryValueWeights, MemoryValueTiles>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<MemoryArrange, schedule::OnWorkers<1>>>>;

// The pass's softmax, its offsets and sums per query into the unit's statistics.
struct PassSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::In<AttentionLayout::Scores> scores,
                    schedule::Out<AttentionLayout::Probabilities> probabilities) {
        attention::softmax(scores.data, probabilities.data, a.keys,
                           hvx::vectors(a.statistics + static_cast<size_t>(unit.index) * 4 * 32));
    }
};

// O = (a O + b O_pass) / (a + b), a = l 2^(I - m), b = l_pass 2^(I_pass - m), m = max(I, I_pass), per query.
struct MergePass {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::In<AttentionLayout::Outputs> outputs) {
        alignas(128) float weights[2][32];
        attention::merge_weights(a.statistics + static_cast<size_t>(unit.index) * 4 * 32, a.first_pass, weights);
        for (int pair = 0; pair < kHiddenTiles / 2; pair++) {
            Words o[32];
            attention::untranspose_rows(outputs.data + (2 * pair) * kVectors, outputs.data + (2 * pair + 1) * kVectors,
                                        o);
            for (int q = 0; q < 32; q++) {
                Vector<float> * state =
                    hvx::vectors(a.state + (32 * static_cast<size_t>(unit.index) + q) * kHidden + 64 * pair);
                attention::merge_row(state, hvx::reinterpret<_Float16>(o[q]), weights, q, a.first_pass);
            }
        }
    }
};

using PassSchedule = schedule::Pipeline<
    LayerArguments,
    schedule::Chain<schedule::Stage<CopyQueries, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<attention::HeldScores<AttentionLayout>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<PassSoftmax, schedule::OnWorkers<1>, schedule::Ring<2>>,
                    schedule::Stage<attention::HeldValues<AttentionLayout>, schedule::OnDriver<1>, schedule::Ring<2>>,
                    schedule::Stage<MergePass, schedule::OnWorkers<2>>>>;

// The running O rows as the cross output projection's activation tiles.
struct StateTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::Out<ProjectionInput> tiles) {
        for (int line = 0; line < 16; line++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * line;
            const Vector<float> * even = hvx::vectors(a.state + row * kHidden);
            const Vector<float> * odd = hvx::vectors(a.state + (row + 1) * kHidden);
            Vector<float> x[2][kHiddenTiles];
            for (int i = 0; i < kHiddenTiles; i++) {
                x[0][i] = even[i];
                x[1][i] = odd[i];
            }
            rows::store_pair_to_tiles<kHidden>(x[0], x[1], tiles.data, line);
        }
    }
};

using CrossProjectionSchedule = schedule::Pipeline<
    LayerArguments, schedule::Chain<schedule::Stage<StateTiles, schedule::OnWorkers<0>, schedule::Ring<3>>,
                                    schedule::Stage<fp16_tile::Matmul<ProjectionInput, SquareWeights, ProjectionOutput>,
                                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                                    schedule::Stage<AccumulateProjection, schedule::OnWorkers<1>>>>;

// ---- the MLP: norm3, fc1 with ReLU, fc2 into x (the last layer: then the final norm into the conditioned embedding)

struct Relu {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<MlpHiddenTiles> hidden, schedule::Out<MlpActivatedTiles> activated) {
        for (size_t i = 0; i < MlpHiddenTiles::kCount; i++)
            activated.data[i] = max(hidden.data[i], Vector<_Float16>::zero());
    }
};

template <bool kLast>
struct AccumulateMlp {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const LayerArguments & a, schedule::Unit unit, schedule::In<MlpOutputTiles> out) {
        accumulate_x<MlpOutputTiles>(a.x, unit.index, out.data);
        if constexpr (kLast) {
            const auto * gamma = hvx::vectors(a.final_gamma);
            const auto * beta = hvx::vectors(a.final_beta);
            for (int pair = 0; pair < 16; pair++) {
                const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * pair;
                Vector<float> x[2][kHiddenTiles];
                for (int p = 0; p < 2; p++) {
                    const Vector<float> * stream = hvx::vectors(a.x + (row + p) * kHidden);
                    for (int i = 0; i < kHiddenTiles; i++) x[p][i] = stream[i];
                }
                layer_norm::normalize<2, kHiddenTiles>(x, gamma, beta, kNormEpsilon);
                for (int p = 0; p < 2; p++) {
                    Vector<float> * conditioned = hvx::vectors(a.conditioned + (row + p) * kHidden);
                    for (int i = 0; i < kHiddenTiles; i++) conditioned[i] = x[p][i];
                }
            }
        }
    }
};

template <bool kLast>
using MlpSchedule =
    schedule::Pipeline<LayerArguments,
                       schedule::Chain<schedule::Stage<NormalizeX<false>, schedule::OnWorkers<0>, schedule::Ring<3>>,
                                       schedule::Stage<fp16_tile::Matmul<HiddenTiles, Fc1Weights, MlpHiddenTiles>,
                                                       schedule::OnDriver<0>, schedule::Ring<2>>,
                                       schedule::Stage<Relu, schedule::OnWorkers<1>, schedule::Ring<2>>,
                                       schedule::Stage<fp16_tile::Matmul<MlpActivatedTiles, Fc2Weights, MlpOutputTiles>,
                                                       schedule::OnDriver<1>, schedule::Ring<3>>,
                                       schedule::Stage<AccumulateMlp<kLast>, schedule::OnWorkers<2>>>>;

struct LayerRun {
    runtime::Session & session;
    Workspace & w;
    const LayerWeights & own;
    const FrameFeatures * features;
    const _Float16 * bank;
    float * conditioned;
    int memory_tokens;
    int memories;  // the spatial memories' key rows: frames of kTokens rows, then the pointer tokens'
    int32_t * statistics;
};

LayerArguments layer_arguments(LayerRun & run) {
    LayerArguments a{};
    Workspace & w = run.w;
    a.x = w.x.get();
    a.embedding = run.features->embedding.get();
    a.positions = run.own.part<float>(attention_part::kEmbeddingPosition);
    a.rotations = run.own.part<float>(attention_part::kRotations);
    a.queries = w.queries.get();
    a.key_inputs = w.key_inputs.get();
    a.bank = run.bank;
    a.value_rows = w.value_rows.get();
    a.spatial = run.memories * kTokens;
    a.state = w.state.get();
    a.statistics = w.statistics.get();
    a.conditioned = run.conditioned;
    a.final_gamma = run.own.part<float>(attention_part::kNormGamma);
    a.final_beta = run.own.part<float>(attention_part::kNormBeta);
    return a;
}

// A layer's attentions, in a frame of their K / V^T tiles (the MLP after them takes all of VTCM).
runtime::Status attend_layer(LayerRun & run, const LayerWeights & layer, bool first, LayerArguments & a,
                             runtime::StageTimer & timer) {
    LayerFrame frame(run.session);
    if (const runtime::Status placed = frame.status(); !placed) return placed;
    a.gamma = layer.part<float>(layer_part::kNorm1Gamma);
    a.beta = layer.part<float>(layer_part::kNorm1Beta);
    a.weights = layer.part<uint8_t>(layer_part::kSelfQkv);
    runtime::Status status =
        first ? FirstSelfQkvSchedule::run(frame, a, kBlocks) : SelfQkvSchedule::run(frame, a, kBlocks);
    if (!status) return status;
    timer.lap(stat::kSelfProjectionsMicroseconds);
    a.keys = kTokens;
    a.weights = layer.part<uint8_t>(layer_part::kSelfOutput);
    status = SelfAttentionSchedule::run(frame, a, kBlocks);
    if (!status) return status;
    timer.lap(stat::kSelfAttentionMicroseconds);

    a.gamma = layer.part<float>(layer_part::kNorm2Gamma);
    a.beta = layer.part<float>(layer_part::kNorm2Beta);
    a.weights = layer.part<uint8_t>(layer_part::kCrossQuery);
    status = CrossQuerySchedule::run(frame, a, kBlocks);
    if (!status) return status;
    timer.lap(stat::kCrossProjectionsMicroseconds);
    for (int first_key = 0; first_key < run.memory_tokens; first_key += kPassKeys) {
        a.first_key = first_key;
        a.keys = run.memory_tokens - first_key < kPassKeys ? run.memory_tokens - first_key : kPassKeys;
        a.first_pass = first_key == 0;
        a.weights = layer.part<uint8_t>(layer_part::kCrossKey);
        a.weights2 = layer.part<uint8_t>(layer_part::kCrossValue);
        status = MemoryKvSchedule::run(frame, a, (a.keys + 31) / 32);
        if (!status) return status;
        timer.lap(stat::kCrossProjectionsMicroseconds);
        status = PassSchedule::run(frame, a, kBlocks);
        if (!status) return status;
        timer.lap(stat::kCrossAttentionMicroseconds);
    }
    a.weights = layer.part<uint8_t>(layer_part::kCrossOutput);
    status = CrossProjectionSchedule::run(frame, a, kBlocks);
    if (!status) return status;
    timer.lap(stat::kOutputsMicroseconds);
    return {};
}

runtime::Status run_layer(LayerRun & run, const LayerWeights & layer, bool first, bool last) {
    runtime::StageTimer timer(run.statistics);
    LayerArguments a = layer_arguments(run);
    runtime::Status status = attend_layer(run, layer, first, a, timer);
    if (!status) return status;

    a.gamma = layer.part<float>(layer_part::kNorm3Gamma);
    a.beta = layer.part<float>(layer_part::kNorm3Beta);
    a.weights = layer.part<uint8_t>(layer_part::kFc1);
    a.weights2 = layer.part<uint8_t>(layer_part::kFc2);
    status = last ? MlpSchedule<true>::run(run.session, a, kBlocks) : MlpSchedule<false>::run(run.session, a, kBlocks);
    if (!status) return status;
    timer.lap(stat::kMlpMicroseconds);
    return {};
}

}  // namespace

runtime::Status allocate_memory_bank(runtime::Session & session, int slots) {
    CallGuard * guard = session.state<CallGuard>();
    MemoryBank * bank = memory_bank(session);
    if (guard == nullptr || bank == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken() || slots < 0) return std::unexpected(runtime::Error::kBadParameter);
    bank->features.reset();
    bank->slots = 0;
    if (slots == 0) return {};
    // the slots, then the pointer tokens' rows (a slot's size: the value projection maps rows within it)
    if (!runtime::allocate(bank->features, (static_cast<size_t>(slots) + 1) * kTokens * kMemoryDimensions)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    static_assert(kPointerValues <= kTokens * kMemoryDimensions);
    memset(bank->features.get(), 0, (static_cast<size_t>(slots) + 1) * kTokens * kMemoryDimensions * 2);
    bank->slots = slots;
    return {};
}

runtime::Status run_memory_attention(runtime::Session & session, const MemoryAttentionArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

    FrameFeatures * features = frame_features(session);
    MemoryBank * bank = memory_bank(session);
    Conditioned * conditioned = conditioned_embedding(session);
    Workspace * w = session.state<Workspace>();
    if (features == nullptr || bank == nullptr || conditioned == nullptr || w == nullptr) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    if (!features->valid || a.memories < 0 || a.memories > kMaximumMemories || a.pointer_count < 0 ||
        a.pointer_count > kMaximumPointers || (a.memories == 0 && a.pointer_count != 0) || a.distance_scale < 1) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    for (int m = 0; m < a.memories; m++) {
        if (a.memory_slots[m] < 0 || a.memory_slots[m] >= bank->slots || a.memory_times[m] < 0 ||
            a.memory_times[m] >= kMemoryFrames) {
            return std::unexpected(runtime::Error::kBadParameter);
        }
    }

    LayerWeights layers[kMemoryLayers];
    for (int l = 0; l < kMemoryLayers; l++) {
        const runtime::Result<LayerWeights> layer = layer_in_model(session, a.references + l * kLayerReferences);
        if (!layer) return std::unexpected(layer.error());
        layers[l] = *layer;
    }
    const runtime::Result<LayerWeights> own = layer_in_model(session, a.references + kMemoryLayers * kLayerReferences);
    if (!own) return std::unexpected(own.error());

    conditioned->valid = false;
    if (!conditioned->embedding && !runtime::allocate(conditioned->embedding, static_cast<size_t>(kTokens) * kHidden)) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    runtime::Status status;
    if (a.memories == 0) {  // an initial conditioning frame: the embedding + no_mem_embed
        AddJob job{features->embedding.get(), own->part<float>(attention_part::kNoMemoryEmbedding),
                   conditioned->embedding.get()};
        status = runtime::parallel_for(session, runtime::kHvxThreads, kTokens / kRowsPerItem, add_vector, &job);
    } else {
        status = allocate_workspace(w);
        if (!status) return status;
        runtime::StageTimer inputs_timer(a.statistics);
        // the pointer tokens (a pointer's 64-value quarters) as fp16 rows in the bank's last slot, their positions
        _Float16 * pointer_rows = bank->features.get() + static_cast<size_t>(bank->slots) * kTokens * kMemoryDimensions;
        alignas(128) float pointer_positions[kMaximumPointers * kMemoryDimensions];
        for (int p = 0; p < a.pointer_count; p++) {
            for (int v = 0; v < kHidden / 64; v++) {  // (explicit conversions: see to_f16_rows in mask_decoder.cpp)
                const float * values = a.pointers + p * kHidden + 64 * v;
                hvx::vectors(pointer_rows + p * kHidden)[v] =
                    to_float16(hvx::load_unaligned(values), hvx::load_unaligned(values + 32));
            }
            pointer_position(own->part<float>(attention_part::kPointerPositionWeights),
                             own->part<float>(attention_part::kPointerPositionBias), a.pointer_distances[p],
                             a.distance_scale, pointer_positions + p * kMemoryDimensions);
        }
        const int spatial = a.memories * kTokens;
        const int memory_tokens = spatial + a.pointer_count * kPointerTokens;
        MemoryInputJob input_job{bank->features.get(),
                                 bank->slots,
                                 memory_tokens,
                                 a.memory_slots,
                                 a.memory_times,
                                 a.memories,
                                 own->part<float>(attention_part::kMemoryPosition),
                                 own->part<float>(attention_part::kTemporalEncodings),
                                 pointer_positions,
                                 w->key_inputs.get(),
                                 w->value_rows.get()};
        status = runtime::parallel_for(session, runtime::kHvxThreads, (memory_tokens + kRowsPerItem - 1) / kRowsPerItem,
                                       make_memory_inputs, &input_job);
        if (!status) return status;
        a.statistics[stat::kMemoryTokens] = memory_tokens;
        inputs_timer.lap(stat::kMemoryInputsMicroseconds);

        LayerRun run{
            session,       *w,         *own,        features, bank->features.get(), conditioned->embedding.get(),
            memory_tokens, a.memories, a.statistics};
        for (int l = 0; l < kMemoryLayers; l++) {
            status = run_layer(run, layers[l], l == 0, l == kMemoryLayers - 1);
            if (!status) return status;
        }
    }
    if (!status) return status;
    if (a.conditioned != nullptr) {
        status = runtime::copy_memory(session, a.conditioned, conditioned->embedding.get(),
                                      static_cast<size_t>(kTokens) * kHidden * sizeof(float));
        if (!status) return status;
    }
    conditioned->valid = true;
    call_timer.lap(stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::sam2
