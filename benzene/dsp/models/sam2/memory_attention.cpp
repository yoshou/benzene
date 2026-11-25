#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/flash_attention/flash_attention.h"
#include "dsp/kernels/gemm_fp16/gemm_fp16.h"
#include "dsp/kernels/layer_norm/layer_norm.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace attention = kernels::flash_attention;
namespace attention_part = protocol::sam2::memory_attention_part;
namespace gemm_fp16 = kernels::gemm_fp16;
namespace layer_norm = kernels::layer_norm;
namespace layer_part = protocol::sam2::memory_layer_part;
namespace stat = protocol::sam2::memory_attention_stat;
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

constexpr float kNormEpsilon = 1e-5f;   // nn.LayerNorm's default
constexpr float kPositionScale = 0.1f;  // pos_enc_at_input: curr + 0.1 * curr_pos
constexpr int kMlpHidden = 2048;
constexpr int kPointerValues = kMaximumPointers * kPointerTokens * kMemoryDimensions;
constexpr int kMaximumMemoryTokens = kMaximumMemories * kTokens + kMaximumPointers * kPointerTokens;
constexpr int kRowsPerItem = 16;
constexpr int kLayerReferences = protocol::blob_references(layer_part::kCount);
constexpr int kSineDimensions = kHidden / 2;  // get_1d_sine_pe: sin | cos of 128 frequencies

struct Workspace {
    runtime::HeapArray<float> x;  // the residual stream [kTokens][kHidden]
    runtime::HeapArray<_Float16> normalized;
    runtime::HeapArray<_Float16> q;
    runtime::HeapArray<_Float16> k;  // self-attention: [kTokens][kHidden]; cross-attention: [memory tokens][kHidden]
    runtime::HeapArray<_Float16> v;
    runtime::HeapArray<_Float16> output;      // the attention output [kTokens][kHidden]
    runtime::HeapArray<_Float16> hidden;      // [kTokens][kMlpHidden]
    runtime::HeapArray<_Float16> key_inputs;  // the memory tokens + their positions [memory tokens][64]
    runtime::HeapArray<int> value_rows;       // per memory token: its bank row (the value projection's input)
};

runtime::Status allocate_workspace(Workspace * w) {
    if (w->x) return {};
    bool allocated = runtime::allocate(w->x, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->normalized, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->q, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->k, static_cast<size_t>(kMaximumMemoryTokens) * kHidden);
    allocated &= runtime::allocate(w->v, static_cast<size_t>(kMaximumMemoryTokens) * kHidden);
    allocated &= runtime::allocate(w->output, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(w->hidden, static_cast<size_t>(kTokens) * kMlpHidden);
    allocated &= runtime::allocate(w->key_inputs, static_cast<size_t>(kMaximumMemoryTokens) * kMemoryDimensions);
    allocated &= runtime::allocate(w->value_rows, static_cast<size_t>(kMaximumMemoryTokens));
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    return {};
}

// Frames of kTokens rows [frames * kTokens][kHidden] fp16 rotated in place by the axial RoPE of their positions (a
// row's index in its frame): per position and group j of 32 dimension pairs (2 i, 2 i + 1), the table holds cos then
// sin (fp32); fp32 arithmetic. An item takes kRowsPerItem positions through every frame, so that their table rows come
// from DDR once; it fetches the next frame's rows into L2 while it rotates a frame's.
struct RotationJob {
    _Float16 * rows;
    int frames;
    const float * table;  // [kTokens][4][2][32]
};

void rotate_rows(void * context, int item, int) {
    const auto * job = static_cast<const RotationJob *>(context);
    constexpr auto kBlockBytes = static_cast<uint32_t>(kRowsPerItem * kHidden * sizeof(_Float16));
    const int first = item * kRowsPerItem;
    for (int frame = 0; frame < job->frames; frame++) {
        _Float16 * block = job->rows + (static_cast<size_t>(frame) * kTokens + first) * kHidden;
        if (frame + 1 < job->frames) {
            hvx::prefetch_to_l2(block + static_cast<size_t>(kTokens) * kHidden, kBlockBytes, kBlockBytes, 1);
        }
        for (int position = 0; position < kRowsPerItem; position++) {
            Vector<_Float16> * values = hvx::vectors(block + static_cast<size_t>(position) * kHidden);
            const Vector<float> * rotation = hvx::vectors(job->table + static_cast<size_t>(first + position) * 4 * 64);
            for (int j = 0; j < kHidden / 64; j++) {
                const VectorPair<float> pairs = to_float32_deinterleaved(values[j]);  // the real, then imaginary parts
                const Vector<float> c = rotation[2 * j];
                const Vector<float> s = rotation[2 * j + 1];
                values[j] =
                    to_float16_interleaved(pairs.low() * c - pairs.high() * s, pairs.low() * s + pairs.high() * c);
            }
        }
    }
}

runtime::Status rotate(runtime::Session & session, _Float16 * rows, int frames, const float * table) {
    RotationJob job{rows, frames, table};
    return runtime::parallel_for(session, runtime::kHvxThreads, kTokens / kRowsPerItem, rotate_rows, &job);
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

gemm_fp16::Arguments f16_gemm(const uint8_t * weights, const _Float16 * input, int row_stride, int M, int K, int N,
                              _Float16 * output) {
    gemm_fp16::Arguments call;
    call.input_rows = input;
    call.row_stride = row_stride;
    call.weights = weights;
    call.M = M;
    call.K = K;
    call.N = N;
    call.f16_groups[0] = output;
    call.f16_group_width = N;
    call.f16_row_stride = N;
    call.skip_cache_flush = true;  // the DMA reads only the model file's streams
    return call;
}

// x += the GEMM of fp16 rows (the residual stream).
gemm_fp16::Arguments accumulate_gemm(const uint8_t * weights, const _Float16 * input, int K, float * x) {
    gemm_fp16::Arguments call;
    call.input_rows = input;
    call.row_stride = K;
    call.weights = weights;
    call.M = kTokens;
    call.K = K;
    call.N = kHidden;
    call.output_form = gemm_fp16::OutputForm::kRowsF32Accumulate;
    call.rows_f32 = x;
    call.skip_cache_flush = true;
    return call;
}

attention::Arguments single_head(const _Float16 * q, const _Float16 * k, const _Float16 * v, _Float16 * o, int keys) {
    return {.source = attention::Source::kRows,
            .queries = kTokens,
            .keys = keys,
            .query_heads = 1,
            .kv_heads = 1,
            .head_dimensions = kHidden,
            .q = const_cast<_Float16 *>(q),
            .k = const_cast<_Float16 *>(k),
            .v = const_cast<_Float16 *>(v),
            .o = o};
}

struct LayerRun {
    runtime::Session & session;
    Workspace & w;
    const LayerWeights & own;
    const _Float16 * bank;
    const int * value_rows;
    int memory_tokens;
    int memories;  // the spatial memories' key rows: frames of kTokens rows, then the pointer tokens'
    int32_t * statistics;
};

runtime::Status normalize(LayerRun & run, const LayerWeights & layer, int gamma_part, layer_norm::Arguments norm) {
    norm.rows = kTokens;
    norm.channels = kHidden;
    if (norm.input.f32 == nullptr) norm.input = {.f32 = run.w.x.get(), .stride = kHidden};
    norm.gamma = layer.part<float>(gamma_part);
    norm.beta = layer.part<float>(gamma_part + 1);
    norm.epsilon = kNormEpsilon;
    norm.f16 = run.w.normalized.get();
    norm.f16_stride = kHidden;
    return layer_norm::run(run.session, norm);
}

runtime::Status run_layer(LayerRun & run, const LayerWeights & layer, const FrameFeatures * first_input) {
    Workspace & w = run.w;
    runtime::Session & session = run.session;
    const float * rotations = run.own.part<float>(attention_part::kRotations);
    const auto stream = [&](int part) { return layer.part<uint8_t>(part); };
    runtime::StageTimer timer(run.statistics);

    layer_norm::Arguments norm1;
    if (first_input != nullptr) {  // layer 0's input: curr + 0.1 * curr_pos
        norm1.input = {.f32 = first_input->embedding.get(), .stride = kHidden};
        norm1.addend = {.f32 = run.own.part<float>(attention_part::kEmbeddingPosition), .stride = kHidden};
        norm1.addend_scale = kPositionScale;
        norm1.sum = w.x.get();
        norm1.sum_stride = kHidden;
    }
    runtime::Status status = normalize(run, layer, layer_part::kNorm1Gamma, norm1);
    if (!status) return status;
    timer.lap(stat::kNormsMicroseconds);

    gemm_fp16::Arguments qkv =
        f16_gemm(stream(layer_part::kSelfQkv), w.normalized.get(), kHidden, kTokens, kHidden, 3 * kHidden, w.q.get());
    qkv.f16_groups[1] = w.k.get();
    qkv.f16_groups[2] = w.v.get();
    qkv.f16_group_width = kHidden;
    qkv.f16_row_stride = kHidden;
    status = gemm_fp16::run(session, qkv);
    if (status) status = rotate(session, w.q.get(), 1, rotations);
    if (status) status = rotate(session, w.k.get(), 1, rotations);
    if (!status) return status;
    timer.lap(stat::kSelfProjectionsMicroseconds);
    status = attention::run(session, single_head(w.q.get(), w.k.get(), w.v.get(), w.output.get(), kTokens));
    if (!status) return status;
    timer.lap(stat::kSelfAttentionMicroseconds);
    status =
        gemm_fp16::run(session, accumulate_gemm(stream(layer_part::kSelfOutput), w.output.get(), kHidden, w.x.get()));
    if (!status) return status;
    timer.lap(stat::kOutputsMicroseconds);

    status = normalize(run, layer, layer_part::kNorm2Gamma, {});
    if (!status) return status;
    timer.lap(stat::kNormsMicroseconds);
    status = gemm_fp16::run(session, f16_gemm(stream(layer_part::kCrossQuery), w.normalized.get(), kHidden, kTokens,
                                              kHidden, kHidden, w.q.get()));
    if (status) status = rotate(session, w.q.get(), 1, rotations);
    if (status) {
        status = gemm_fp16::run(session, f16_gemm(stream(layer_part::kCrossKey), w.key_inputs.get(), kMemoryDimensions,
                                                  run.memory_tokens, kMemoryDimensions, kHidden, w.k.get()));
    }
    if (status) status = rotate(session, w.k.get(), run.memories, rotations);  // the pointer tokens keep theirs
    if (status) {
        gemm_fp16::Arguments values = f16_gemm(stream(layer_part::kCrossValue), run.bank, kMemoryDimensions,
                                               run.memory_tokens, kMemoryDimensions, kHidden, w.v.get());
        values.input_map = run.value_rows;
        status = gemm_fp16::run(session, values);
    }
    if (!status) return status;
    timer.lap(stat::kCrossProjectionsMicroseconds);
    status = attention::run(session, single_head(w.q.get(), w.k.get(), w.v.get(), w.output.get(), run.memory_tokens));
    if (!status) return status;
    timer.lap(stat::kCrossAttentionMicroseconds);
    status =
        gemm_fp16::run(session, accumulate_gemm(stream(layer_part::kCrossOutput), w.output.get(), kHidden, w.x.get()));
    if (!status) return status;
    timer.lap(stat::kOutputsMicroseconds);

    status = normalize(run, layer, layer_part::kNorm3Gamma, {});
    if (!status) return status;
    timer.lap(stat::kNormsMicroseconds);
    gemm_fp16::Arguments fc1 =
        f16_gemm(stream(layer_part::kFc1), w.normalized.get(), kHidden, kTokens, kHidden, kMlpHidden, w.hidden.get());
    fc1.activation = gemm_fp16::Activation::kRelu;
    status = gemm_fp16::run(session, fc1);
    if (status) {
        status =
            gemm_fp16::run(session, accumulate_gemm(stream(layer_part::kFc2), w.hidden.get(), kMlpHidden, w.x.get()));
    }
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

        LayerRun run{session,       *w,         *own,        bank->features.get(), w->value_rows.get(),
                     memory_tokens, a.memories, a.statistics};
        for (int l = 0; l < kMemoryLayers; l++) {
            status = run_layer(run, layers[l], l == 0 ? features : nullptr);
            if (!status) return status;
        }
        runtime::StageTimer norm_timer(a.statistics);
        layer_norm::Arguments norm{.rows = kTokens, .channels = kHidden};
        norm.input = {.f32 = w->x.get(), .stride = kHidden};
        norm.gamma = own->part<float>(attention_part::kNormGamma);
        norm.beta = own->part<float>(attention_part::kNormBeta);
        norm.epsilon = kNormEpsilon;
        norm.f32 = conditioned->embedding.get();
        norm.f32_stride = kHidden;
        status = layer_norm::run(session, norm);
        norm_timer.lap(stat::kNormsMicroseconds);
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
