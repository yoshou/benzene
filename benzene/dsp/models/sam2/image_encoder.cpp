#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/flash_attention/flash_attention.h"
#include "dsp/kernels/gemm_fp16/gemm_fp16.h"
#include "dsp/kernels/layer_norm/layer_norm.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/models/shared/layer_weights.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace attention = kernels::flash_attention;
namespace block_part = protocol::sam2::hiera_block_part;
namespace block_stat = protocol::block_stat;
namespace encoder_part = protocol::sam2::image_encoder_part;
namespace encoder_stat = protocol::sam2::image_encoder_stat;
namespace gemm_fp16 = kernels::gemm_fp16;
namespace layer_norm = kernels::layer_norm;
using hvx::Vector;
using hvx::VectorPair;
using protocol::sam2::kFeatS0Channels;
using protocol::sam2::kFeatS1Channels;
using protocol::sam2::kGrid;
using protocol::sam2::kHidden;
using protocol::sam2::kHieraBlockReferences;
using protocol::sam2::kHieraBlocks;
using protocol::sam2::kHieraPatchGrid;
using protocol::sam2::kHieraPatchInputs;
using protocol::sam2::kHieraPatchKernel;
using protocol::sam2::kHieraPatchStrip;
using protocol::sam2::kImageSize;
using protocol::sam2::kTokens;

constexpr int kHeadDimensions = 96;
constexpr float kNormEpsilon = 1e-6f;
constexpr int kPatchTokens = kHieraPatchGrid * kHieraPatchGrid;
constexpr int kStripValues = kHieraPatchKernel * 3;    // a window row's pixels x channels
constexpr int kStrips = kImageSize * kHieraPatchGrid;  // per image row, per patch column
constexpr int kRowsPerItem = 16;

struct BlockGeometry {
    int grid;  // the input grid's side
    int dimensions;
    int output_dimensions;  // heads of kHeadDimensions
    int window;             // the window side on the input grid (0: global attention)
    bool pools;             // queries and shortcut max-pooled 2 x 2 (the output grid is half the input's)
    int layout;             // index of its window layout (kLayouts)
};

constexpr BlockGeometry kBlocks[kHieraBlocks] = {
    {256, 96, 96, 8, false, 0},   {256, 96, 192, 8, true, 1},   {128, 192, 192, 4, false, 2},
    {128, 192, 384, 4, true, 3},  {64, 384, 384, 14, false, 4}, {64, 384, 384, 14, false, 4},
    {64, 384, 384, 14, false, 4}, {64, 384, 384, 0, false, 5},  {64, 384, 384, 14, false, 4},
    {64, 384, 384, 14, false, 4}, {64, 384, 384, 0, false, 5},  {64, 384, 384, 14, false, 4},
    {64, 384, 384, 14, false, 4}, {64, 384, 384, 0, false, 5},  {64, 384, 768, 14, true, 6},
    {32, 768, 768, 7, false, 7},
};
constexpr int kLayouts = 8;
// The blocks whose output the neck reads (stage ends): their stage's residual buffer.
constexpr int kStageEnds[4] = {0, 2, 13, 15};

constexpr int round_up(int value, int multiple) {
    return (value + multiple - 1) / multiple * multiple;
}

// A block's rows for its attention. Windowed: window i (row-major over the padded grid) holds its window tokens
// (row-major, the zero-padded positions included: their q / k / v are the biases) in rows [i * slot, + tokens) of q,
// k, v; its (pooled) queries in rows [i * query_slot, + query_tokens) of the queries and the attention output. Global:
// the grid's tokens in raster order.
struct Layout {
    int windows;
    int qkv_rows;  // the qkv GEMM's rows: every window token (windowed) or grid token
    int key_rows;
    int query_rows;
    runtime::HeapArray<int> qkv_inputs;   // per qkv GEMM row: its normalized row (-1: a padding position)
    runtime::HeapArray<int> qkv_outputs;  // per qkv GEMM row: its q / k / v row
    runtime::HeapArray<int> outputs;      // per output token: its attention output row (the output projection's map)
    runtime::HeapArray<int> pooled;       // per query row: its 4 q rows (-1: a slot's padding, zeros)
    runtime::HeapArray<int> shortcut;     // per output token: its 4 input tokens
    runtime::HeapArray<int> first_tokens;
    runtime::HeapArray<int> token_counts;
    runtime::HeapArray<int> key_first_tokens;
    runtime::HeapArray<int> key_token_counts;
};

runtime::Status build_layout(const BlockGeometry & g, Layout * layout) {
    const int grid = g.grid;
    if (g.window == 0) {
        layout->qkv_rows = layout->key_rows = layout->query_rows = grid * grid;
        return {};
    }
    const int window = g.window;
    const int side = (grid + window - 1) / window;  // windows per side of the padded grid
    const int windows = side * side;
    const int tokens = window * window;
    const int slot = round_up(tokens, 32);
    const int query_window = g.pools ? window / 2 : window;
    const int query_tokens = query_window * query_window;
    const int query_slot = round_up(query_tokens, 32);
    const int output_grid = g.pools ? grid / 2 : grid;
    layout->windows = windows;
    layout->qkv_rows = windows * tokens;
    layout->key_rows = windows * slot;
    layout->query_rows = windows * query_slot;

    bool allocated = runtime::allocate(layout->qkv_inputs, static_cast<size_t>(layout->qkv_rows));
    allocated &= runtime::allocate(layout->qkv_outputs, static_cast<size_t>(layout->qkv_rows));
    allocated &= runtime::allocate(layout->outputs, static_cast<size_t>(output_grid) * output_grid);
    allocated &= runtime::allocate(layout->first_tokens, static_cast<size_t>(windows));
    allocated &= runtime::allocate(layout->token_counts, static_cast<size_t>(windows));
    if (g.pools) {
        allocated &= runtime::allocate(layout->pooled, static_cast<size_t>(layout->query_rows) * 4);
        allocated &= runtime::allocate(layout->shortcut, static_cast<size_t>(output_grid) * output_grid * 4);
        allocated &= runtime::allocate(layout->key_first_tokens, static_cast<size_t>(windows));
        allocated &= runtime::allocate(layout->key_token_counts, static_cast<size_t>(windows));
    }
    if (!allocated) return std::unexpected(runtime::Error::kNoMemory);

    for (int w = 0; w < windows; w++) {
        const int wy = w / side;
        const int wx = w % side;
        for (int i = 0; i < tokens; i++) {
            const int y = wy * window + i / window;
            const int x = wx * window + i % window;
            layout->qkv_inputs[w * tokens + i] = y < grid && x < grid ? y * grid + x : -1;
            layout->qkv_outputs[w * tokens + i] = w * slot + i;
        }
        layout->first_tokens[w] = w * query_slot;
        layout->token_counts[w] = query_tokens;
        if (!g.pools) continue;
        layout->key_first_tokens[w] = w * slot;
        layout->key_token_counts[w] = tokens;
        for (int j = 0; j < query_slot; j++) {
            int * sources = &layout->pooled[(static_cast<size_t>(w) * query_slot + j) * 4];
            for (int k = 0; k < 4; k++) {
                const int y = 2 * (j / query_window) + k / 2;
                const int x = 2 * (j % query_window) + k % 2;
                sources[k] = j < query_tokens ? w * slot + y * window + x : -1;
            }
        }
    }
    for (int y = 0; y < output_grid; y++) {
        for (int x = 0; x < output_grid; x++) {
            const int w = (y / query_window) * side + x / query_window;
            const int token = y * output_grid + x;
            layout->outputs[token] = w * query_slot + (y % query_window) * query_window + x % query_window;
            if (!g.pools) continue;
            for (int k = 0; k < 4; k++) layout->shortcut[token * 4 + k] = (2 * y + k / 2) * grid + 2 * x + k % 2;
        }
    }
    return {};
}

// The image encoder's own buffers (fp16 rows unless noted), kept for the next frame.
struct Workspace {
    bool ready;
    Layout layouts[kLayouts];
    runtime::HeapArray<int> patch_taps;      // per patch token and window row: its strip (-1: outside the image)
    runtime::HeapArray<float> residual32;    // block 0's residual stream fp32 [256 * 256][96]
    runtime::HeapArray<_Float16> stages[4];  // the stages' residual streams (the neck's inputs)
    runtime::HeapArray<_Float16> normalized;
    runtime::HeapArray<_Float16> q;
    runtime::HeapArray<_Float16> k;
    runtime::HeapArray<_Float16> v;
    runtime::HeapArray<_Float16> queries;  // the pooled queries
    runtime::HeapArray<_Float16> output;   // the attention output
    // the MLP hidden rows; before them in a frame the strips and patch embeddings, in a pooling block the shortcut's
    // projection
    runtime::HeapArray<_Float16> hidden;
    runtime::HeapArray<_Float16> lateral3;  // the neck's level 3 [32 * 32][256]
};

size_t qkv_values() {
    size_t values = 0;
    for (const BlockGeometry & g : kBlocks) {
        const int side = g.window == 0 ? 1 : (g.grid + g.window - 1) / g.window;
        const size_t rows = g.window == 0 ? static_cast<size_t>(g.grid) * g.grid
                                          : static_cast<size_t>(side) * side * round_up(g.window * g.window, 32);
        values = rows * g.output_dimensions > values ? rows * g.output_dimensions : values;
    }
    return values;
}

runtime::Status prepare_workspace(Workspace * w) {
    if (w->ready) return {};
    for (int b = 0; b < kHieraBlocks; b++) {
        Layout & layout = w->layouts[kBlocks[b].layout];
        if (layout.qkv_rows == 0) {
            if (const runtime::Status built = build_layout(kBlocks[b], &layout); !built) {
                *w = Workspace{};  // (a layout left with its sizes but not its maps)
                return built;
            }
        }
    }

    const size_t qkv = qkv_values();
    size_t hidden = 0;
    for (const BlockGeometry & g : kBlocks) {
        const int output_grid = g.pools ? g.grid / 2 : g.grid;
        const size_t values = static_cast<size_t>(output_grid) * output_grid * 4 * g.output_dimensions;
        hidden = values > hidden ? values : hidden;
    }
    const size_t stem = static_cast<size_t>(kStrips) * kHieraPatchStrip + 64 + static_cast<size_t>(kPatchTokens) * 96;
    hidden = stem > hidden ? stem : hidden;

    bool allocated = runtime::allocate(w->patch_taps, static_cast<size_t>(kPatchTokens) * kHieraPatchKernel);
    allocated &= runtime::allocate(w->residual32, static_cast<size_t>(kPatchTokens) * 96);
    for (int stage = 0; stage < 4; stage++) {
        const BlockGeometry & g = kBlocks[kStageEnds[stage]];
        allocated &= runtime::allocate(w->stages[stage], static_cast<size_t>(g.grid) * g.grid * g.output_dimensions);
    }
    allocated &= runtime::allocate(w->normalized, static_cast<size_t>(kPatchTokens) * 96);
    allocated &= runtime::allocate(w->q, qkv);
    allocated &= runtime::allocate(w->k, qkv);
    allocated &= runtime::allocate(w->v, qkv);
    allocated &= runtime::allocate(w->queries, qkv);
    allocated &= runtime::allocate(w->output, qkv);
    allocated &= runtime::allocate(w->hidden, hidden);
    allocated &= runtime::allocate(w->lateral3, static_cast<size_t>(32 * 32) * kHidden);
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    // q / k / v rows the layouts leave unwritten (the slots' padding) only need to be finite
    for (_Float16 * rows : {w->q.get(), w->k.get(), w->v.get(), w->output.get()}) memset(rows, 0, qkv * 2);

    for (int y = 0; y < kHieraPatchGrid; y++) {
        for (int x = 0; x < kHieraPatchGrid; x++) {
            for (int ky = 0; ky < kHieraPatchKernel; ky++) {
                const int row = 4 * y + ky - kHieraPatchKernel / 2;
                w->patch_taps[(static_cast<size_t>(y) * kHieraPatchGrid + x) * kHieraPatchKernel + ky] =
                    row >= 0 && row < kImageSize ? row * kHieraPatchGrid + x : -1;
            }
        }
    }
    w->ready = true;
    return {};
}

struct StripJob {
    const uint8_t * image;
    const _Float16 * pixel_values;  // [3][256]
    _Float16 * strips;
};

constexpr int kRowLead = 16;  // zeros before a normalized row: the first strips' pixels left of the image

// The strips of image row y: per patch column x, the 7 pixels from 4 x - 3 in (column, channel) order as the
// normalized values (zeros outside the image), then zeros to kHieraPatchStrip. The row's bytes are normalized once (the
// channel of byte j is j % 3), then each strip is the 21 consecutive values from byte 12 x - 9, two strips per vector.
void make_strips(void * context, int y, int) {
    const auto * job = static_cast<const StripJob *>(context);
    const uint8_t * row = job->image + static_cast<size_t>(y) * kImageSize * 3;
    alignas(128) _Float16 values[kRowLead + kImageSize * 3 + 64];
    const _Float16 zero = static_cast<_Float16>(0.0f);
    for (int j = 0; j < kRowLead; j++) values[j] = zero;
    for (int j = 0; j < kImageSize * 3; j += 3) {
        values[kRowLead + j] = job->pixel_values[row[j]];
        values[kRowLead + j + 1] = job->pixel_values[256 + row[j + 1]];
        values[kRowLead + j + 2] = job->pixel_values[512 + row[j + 2]];
    }
    const Vector<_Float16> nothing = Vector<_Float16>::zero();
    const hvx::Mask first = hvx::Mask::first_bytes(kStripValues * 2);
    const hvx::Mask second = hvx::Mask::first_bytes(64 + kStripValues * 2) & !hvx::Mask::first_bytes(64);
    Vector<_Float16> * strips = hvx::vectors(job->strips + static_cast<size_t>(y) * kHieraPatchGrid * kHieraPatchStrip);
    const _Float16 * start = values + kRowLead - 3 * (kHieraPatchKernel / 2);  // byte 12 x - 9 of strip x = 0
    for (int pair = 0; pair < kHieraPatchGrid / 2; pair++) {
        const Vector<_Float16> a = hvx::load_unaligned(start + 24 * pair);
        const Vector<_Float16> b = hvx::load_unaligned(start + 24 * pair + 12);
        strips[pair] = select(first, a, select(second, rotate_right_bytes(b, 64), nothing));
    }
}

struct PoolJob {
    const _Float16 * input;
    _Float16 * output;
    const int * sources;  // per output row 4 input rows (-1: a zero row)
    int rows;
    int vectors;  // per row
};

void pool_rows(void * context, int item, int) {
    const auto * job = static_cast<const PoolJob *>(context);
    const int end = (item + 1) * kRowsPerItem < job->rows ? (item + 1) * kRowsPerItem : job->rows;
    for (int row = item * kRowsPerItem; row < end; row++) {
        const int * sources = job->sources + static_cast<size_t>(row) * 4;
        Vector<_Float16> * out = hvx::vectors(job->output + static_cast<size_t>(row) * job->vectors * 64);
        if (sources[0] < 0) {
            for (int i = 0; i < job->vectors; i++) out[i] = Vector<_Float16>::zero();
            continue;
        }
        const Vector<_Float16> * in[4];
        for (int k = 0; k < 4; k++)
            in[k] = hvx::vectors(job->input + static_cast<size_t>(sources[k]) * job->vectors * 64);
        for (int i = 0; i < job->vectors; i++) out[i] = max(max(in[0][i], in[1][i]), max(in[2][i], in[3][i]));
    }
}

runtime::Status max_pool(runtime::Session & session, const _Float16 * input, _Float16 * output, const int * sources,
                         int rows, int channels) {
    PoolJob job{input, output, sources, rows, channels / 64};
    return runtime::parallel_for(session, runtime::kHvxThreads, (rows + kRowsPerItem - 1) / kRowsPerItem, pool_rows,
                                 &job);
}

struct TopDownJob {
    const _Float16 * lateral3;  // [32 * 32][256]
    float * embedding;          // [64 * 64][256]: += the nearest upsampling of lateral3
    _Float16 * embedding_f16;
};

void add_top_down(void * context, int item, int) {
    const auto * job = static_cast<const TopDownJob *>(context);
    for (int row = item * kRowsPerItem; row < (item + 1) * kRowsPerItem; row++) {
        const int source = (row / kGrid / 2) * (kGrid / 2) + (row % kGrid) / 2;
        const Vector<_Float16> * top = hvx::vectors(job->lateral3 + static_cast<size_t>(source) * kHidden);
        Vector<float> * x = hvx::vectors(job->embedding + static_cast<size_t>(row) * kHidden);
        Vector<_Float16> * x16 = hvx::vectors(job->embedding_f16 + static_cast<size_t>(row) * kHidden);
        for (int i = 0; i < kHidden / 64; i++) {
            const VectorPair<float> values = to_float32(top[i]);
            x[2 * i] = x[2 * i] + values.low();
            x[2 * i + 1] = x[2 * i + 1] + values.high();
            x16[i] = to_float16(x[2 * i], x[2 * i + 1]);
        }
    }
}

// A GEMM of fp16 rows into fp16 rows (one group), optionally with a residual (the output itself).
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

gemm_fp16::Arguments f32_gemm(const uint8_t * weights, const _Float16 * input, int row_stride, int M, int K, int N,
                              float * output, bool accumulate) {
    gemm_fp16::Arguments call;
    call.input_rows = input;
    call.row_stride = row_stride;
    call.weights = weights;
    call.M = M;
    call.K = K;
    call.N = N;
    call.output_form =
        accumulate ? gemm_fp16::OutputForm::kRowsF32Accumulate : gemm_fp16::OutputForm::kRowsF32Activation;
    call.rows_f32 = output;
    call.skip_cache_flush = true;
    return call;
}

// The stem's buffers in the hidden rows: the strips [kStrips][kHieraPatchStrip] (64 values of slack after them: the
// GEMM reads 64-byte rows in whole vectors), then the patch embeddings [256 * 256][96].
_Float16 * strips(Workspace & w) {
    return w.hidden.get();
}
_Float16 * patch_embeddings(Workspace & w) {
    return w.hidden.get() + static_cast<size_t>(kStrips) * kHieraPatchStrip + 64;
}

struct EncoderRun {
    runtime::Session & session;
    Workspace & w;
    const float * positions;  // [256 * 256][96]
    int32_t * statistics;
};

runtime::Status run_block(EncoderRun & run, const LayerWeights & weights, int index) {
    const BlockGeometry & g = kBlocks[index];
    const Layout & layout = run.w.layouts[g.layout];
    Workspace & w = run.w;
    runtime::Session & session = run.session;
    const int tokens = g.grid * g.grid;
    const int output_grid = g.pools ? g.grid / 2 : g.grid;
    const int output_tokens = output_grid * output_grid;
    const int C = g.dimensions;
    const int Co = g.output_dimensions;
    const int heads = Co / kHeadDimensions;
    const bool windowed = g.window != 0;
    // The residual stream: block 0's in fp32, then each stage's in fp16 (the stage's buffer, which the neck reads).
    int stage = 0;
    while (kStageEnds[stage] < index) stage++;
    _Float16 * x = w.stages[stage].get();
    runtime::StageTimer timer(run.statistics);

    layer_norm::Arguments norm1{.rows = tokens, .channels = C};
    if (index == 0) {
        norm1.input = {.f16 = patch_embeddings(w), .stride = C};
        norm1.addend = {.f32 = run.positions, .stride = C};
        norm1.sum = w.residual32.get();
        norm1.sum_stride = C;
    } else if (index == 1) {
        norm1.input = {.f32 = w.residual32.get(), .stride = C};
        norm1.sum_f16 = w.stages[0].get();  // stage 1's output for the neck
        norm1.sum_f16_stride = C;
    } else {
        norm1.input = {.f16 = g.pools ? w.stages[stage - 1].get() : x, .stride = C};
    }
    norm1.gamma = weights.part<float>(block_part::kNorm1Gamma);
    norm1.beta = weights.part<float>(block_part::kNorm1Beta);
    norm1.epsilon = kNormEpsilon;
    norm1.f16 = w.normalized.get();
    norm1.f16_stride = C;
    runtime::Status status = layer_norm::run(session, norm1);
    if (!status) return status;
    timer.lap(block_stat::kNorm1Microseconds);

    if (g.pools) {  // the shortcut: max_pool(proj(norm1(x))), the output's residual
        status = gemm_fp16::run(session, f16_gemm(weights.part<uint8_t>(block_part::kShortcut), w.normalized.get(), C,
                                                  tokens, C, Co, w.hidden.get()));
        if (!status) return status;
        timer.lap(block_stat::kQkvMicroseconds);
        status = max_pool(session, w.hidden.get(), x, layout.shortcut.get(), output_tokens, Co);
        if (!status) return status;
        timer.lap(encoder_stat::kPoolingMicroseconds);
    }

    gemm_fp16::Arguments qkv =
        f16_gemm(weights.part<uint8_t>(block_part::kQkv), w.normalized.get(), C, layout.qkv_rows, C, 3 * Co, w.q.get());
    qkv.f16_groups[1] = w.k.get();
    qkv.f16_groups[2] = w.v.get();
    qkv.f16_group_width = Co;
    qkv.f16_row_stride = Co;
    qkv.input_map = layout.qkv_inputs.get();
    qkv.output_map = layout.qkv_outputs.get();
    status = gemm_fp16::run(session, qkv);
    if (!status) return status;
    timer.lap(block_stat::kQkvMicroseconds);
    if (g.pools) {
        status = max_pool(session, w.q.get(), w.queries.get(), layout.pooled.get(), layout.query_rows, Co);
        if (!status) return status;
        timer.lap(encoder_stat::kPoolingMicroseconds);
    }

    const attention::Segments segments{.count = layout.windows,
                                       .first_tokens = layout.first_tokens.get(),
                                       .token_counts = layout.token_counts.get(),
                                       .key_first_tokens = layout.key_first_tokens.get(),
                                       .key_token_counts = layout.key_token_counts.get()};
    status = attention::run(session, {.source = attention::Source::kRows,
                                      .queries = layout.query_rows,
                                      .keys = layout.key_rows,
                                      .query_heads = heads,
                                      .kv_heads = heads,
                                      .head_dimensions = kHeadDimensions,
                                      .segments = windowed ? &segments : nullptr,
                                      .q = g.pools ? w.queries.get() : w.q.get(),
                                      .k = w.k.get(),
                                      .v = w.v.get(),
                                      .o = w.output.get()});
    if (!status) return status;
    timer.lap(block_stat::kAttentionMicroseconds);

    // the output projection plus the residual (the shortcut in a pooling block)
    gemm_fp16::Arguments projection =
        index == 0 ? f32_gemm(weights.part<uint8_t>(block_part::kOutput), w.output.get(), Co, output_tokens, Co, Co,
                              w.residual32.get(), true)
                   : f16_gemm(weights.part<uint8_t>(block_part::kOutput), w.output.get(), Co, output_tokens, Co, Co, x);
    if (index != 0) projection.residual = x;
    projection.input_map = layout.outputs.get();
    status = gemm_fp16::run(session, projection);
    if (!status) return status;
    timer.lap(block_stat::kOutputMicroseconds);

    layer_norm::Arguments norm2{.rows = output_tokens, .channels = Co};
    norm2.input = index == 0 ? layer_norm::Rows{.f32 = w.residual32.get(), .stride = Co}
                             : layer_norm::Rows{.f16 = x, .stride = Co};
    norm2.gamma = weights.part<float>(block_part::kNorm2Gamma);
    norm2.beta = weights.part<float>(block_part::kNorm2Beta);
    norm2.epsilon = kNormEpsilon;
    norm2.f16 = w.normalized.get();
    norm2.f16_stride = Co;
    status = layer_norm::run(session, norm2);
    if (!status) return status;
    timer.lap(block_stat::kNorm2Microseconds);

    gemm_fp16::Arguments fc1 = f16_gemm(weights.part<uint8_t>(block_part::kFc1), w.normalized.get(), Co, output_tokens,
                                        Co, 4 * Co, w.hidden.get());
    fc1.activation = gemm_fp16::Activation::kGeluErf;
    status = gemm_fp16::run(session, fc1);
    if (!status) return status;
    timer.lap(block_stat::kFc1Microseconds);

    gemm_fp16::Arguments fc2 = index == 0 ? f32_gemm(weights.part<uint8_t>(block_part::kFc2), w.hidden.get(), 4 * Co,
                                                     output_tokens, 4 * Co, Co, w.residual32.get(), true)
                                          : f16_gemm(weights.part<uint8_t>(block_part::kFc2), w.hidden.get(), 4 * Co,
                                                     output_tokens, 4 * Co, Co, x);
    if (index != 0) fc2.residual = x;
    status = gemm_fp16::run(session, fc2);
    if (!status) return status;
    timer.lap(block_stat::kFc2Microseconds);
    return {};
}

// The FPN neck (top-down into level 2 only; levels 0 and 1 straight through conv_s0 / conv_s1, folded into their
// lateral convolutions) into the frame features.
runtime::Status run_neck(runtime::Session & session, const LayerWeights & encoder, Workspace & w,
                         FrameFeatures & features) {
    const auto stream = [&](int part) { return encoder.part<uint8_t>(part); };
    runtime::Status status =
        gemm_fp16::run(session, f16_gemm(stream(encoder_part::kFeatS0), w.stages[0].get(), 96, kPatchTokens, 96,
                                         kFeatS0Channels, features.feat_s0.get()));
    if (!status) return status;
    status = gemm_fp16::run(session, f16_gemm(stream(encoder_part::kFeatS1), w.stages[1].get(), 192, 128 * 128, 192,
                                              kFeatS1Channels, features.feat_s1.get()));
    if (!status) return status;
    status = gemm_fp16::run(session, f16_gemm(stream(encoder_part::kLateral3), w.stages[3].get(), 768, 32 * 32, 768,
                                              kHidden, w.lateral3.get()));
    if (!status) return status;
    status = gemm_fp16::run(session, f32_gemm(stream(encoder_part::kLateral2), w.stages[2].get(), 384, kTokens, 384,
                                              kHidden, features.embedding.get(), false));
    if (!status) return status;
    TopDownJob job{w.lateral3.get(), features.embedding.get(), features.embedding_f16.get()};
    return runtime::parallel_for(session, runtime::kHvxThreads, kTokens / kRowsPerItem, add_top_down, &job);
}

runtime::Status allocate_features(FrameFeatures * f) {
    if (f->embedding) return {};
    bool allocated = runtime::allocate(f->embedding, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(f->embedding_f16, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(f->feat_s0, static_cast<size_t>(kPatchTokens) * kFeatS0Channels);
    allocated &= runtime::allocate(f->feat_s1, static_cast<size_t>(128 * 128) * kFeatS1Channels);
    if (!allocated) {
        *f = FrameFeatures{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    return {};
}

}  // namespace

runtime::Status run_image_encoder(runtime::Session & session, const ImageEncoderArguments & arguments) {
    runtime::StageTimer call_timer(arguments.statistics);
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

    LayerWeights blocks[kHieraBlocks];
    for (int b = 0; b < kHieraBlocks; b++) {
        const runtime::Result<LayerWeights> block =
            layer_in_model(session, arguments.references + b * kHieraBlockReferences);
        if (!block) return std::unexpected(block.error());
        blocks[b] = *block;
    }
    const runtime::Result<LayerWeights> encoder =
        layer_in_model(session, arguments.references + kHieraBlocks * kHieraBlockReferences);
    if (!encoder) return std::unexpected(encoder.error());

    runtime::StageTimer timer(arguments.statistics);
    Workspace * w = session.state<Workspace>();
    FrameFeatures * features = frame_features(session);
    if (w == nullptr || features == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    features->valid = false;
    runtime::Status status = prepare_workspace(w);
    if (status) status = allocate_features(features);
    timer.lap(encoder_stat::kWorkspaceMicroseconds);
    if (!status) return status;

    runtime::invalidate_host_input(arguments.image, static_cast<size_t>(kImageSize) * kImageSize * 3);
    StripJob strip_job{arguments.image, encoder->part<_Float16>(encoder_part::kPixelValues), strips(*w)};
    status = runtime::parallel_for(session, runtime::kHvxThreads, kImageSize, make_strips, &strip_job);
    if (!status) return status;
    gemm_fp16::Arguments stem = f16_gemm(encoder->part<uint8_t>(encoder_part::kPatchEmbedding), strips(*w),
                                         kHieraPatchStrip, kPatchTokens, kHieraPatchInputs, 96, patch_embeddings(*w));
    stem.taps = kHieraPatchKernel;
    stem.input_map = w->patch_taps.get();
    status = gemm_fp16::run(session, stem);
    if (!status) return status;
    timer.lap(encoder_stat::kPatchEmbeddingMicroseconds);

    EncoderRun run{session, *w, encoder->part<float>(encoder_part::kPositions), arguments.statistics};
    for (int b = 0; b < kHieraBlocks; b++) {
        status = run_block(run, blocks[b], b);
        if (!status) return status;
    }

    runtime::StageTimer neck_timer(arguments.statistics);
    status = run_neck(session, *encoder, *w, *features);
    if (!status) return status;
    neck_timer.lap(encoder_stat::kNeckMicroseconds);

    if (arguments.embedding != nullptr) {
        status = runtime::copy_memory(session, arguments.embedding, features->embedding.get(),
                                      static_cast<size_t>(kTokens) * kHidden * sizeof(float));
        if (status) {
            status = runtime::copy_memory(session, arguments.feat_s0, features->feat_s0.get(),
                                          static_cast<size_t>(kPatchTokens) * kFeatS0Channels * 2);
        }
        if (status) {
            status = runtime::copy_memory(session, arguments.feat_s1, features->feat_s1.get(),
                                          static_cast<size_t>(128 * 128) * kFeatS1Channels * 2);
        }
        if (!status) return status;
    }
    features->valid = true;
    call_timer.lap(encoder_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::sam2
