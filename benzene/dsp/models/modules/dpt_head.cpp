#include "dsp/models/modules/dpt_head.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::models::dpt_head {
namespace {

namespace convolution = protocol::dpt_head::convolution;
namespace convolution_part = protocol::dpt_head::convolution_part;
namespace dpt_stat = protocol::dpt_head::stat;
namespace prediction_part = protocol::dpt_head::prediction_part;
namespace conv = kernels::convolution_fp16;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kProjectChannels[4] = {256, 512, 1024, 1024};
constexpr int kMaximumImageColumns = 4096;

// The session's workspace (Session::state's key).
struct SessionWorkspace {
    Workspace workspace;
};

struct NormJob {
    const _Float16 * source;
    const float * gamma;
    const float * beta;
    _Float16 * destination;
    int first_row;
};

// LayerNorm (tile/layer_norm.h) of a row of kWidth fp16 values, in f32.
template <int kWidth>
void normalize_token(void * context, int row, int) {
    const auto * job = static_cast<const NormJob *>(context);
    const auto * x = vector::vectors(job->source + static_cast<size_t>(job->first_row + row) * kWidth);
    vector::prefetch_to_l2(x + kWidth / 64, kWidth * 2, kWidth * 2, 1);
    tile::layer_norm_f16_row<kWidth / 32>(x, vector::vectors(job->destination + static_cast<size_t>(row) * kWidth),
                                          vector::vectors(job->gamma), vector::vectors(job->beta), 1e-5f);
}

struct ResampleJob {
    const _Float16 * source;
    _Float16 * destination;
    int input_rows;
    int input_columns;
    int output_rows;
    int output_columns;
    int channels;
    const float * column_positions;  // final resampling: + position embedding (channels < 64 by column, >= 64 by row)
    const float * row_positions;
    bool accumulate;                 // + the destination's values (before the position embedding)
    const int * column_sources;      // per output column x0, x1
    const float * column_fractions;  // per output column lx
};

// Bilinear, align_corners=True.
void resample_row(void * context, int oy, int) {
    const auto * job = static_cast<const ResampleJob *>(context);
    const float fy = job->output_rows > 1 ? static_cast<float>(oy) * static_cast<float>(job->input_rows - 1) /
                                                static_cast<float>(job->output_rows - 1)
                                          : 0.0f;
    const int y0 = static_cast<int>(fy);
    const int y1 = y0 + 1 < job->input_rows ? y0 + 1 : y0;
    const float ly = fy - static_cast<float>(y0);
    const int vectors = job->channels / 64;
    if (job->accumulate) {  // the row's destination, read back (pixels as the box's rows: a row passes 64 KB)
        vector::prefetch_to_l2(job->destination + static_cast<size_t>(oy) * job->output_columns * job->channels,
                               static_cast<uint32_t>(job->channels) * 2, static_cast<uint32_t>(job->channels) * 2,
                               static_cast<uint32_t>(job->output_columns));
        // the source rows by the hardware prefetcher (a thread's next prefetch cancels a running one)
    } else {
        vector::prefetch_to_l2(job->source + static_cast<size_t>(y0) * job->input_columns * job->channels,
                               static_cast<uint32_t>(job->input_columns) * job->channels * 2,
                               static_cast<uint32_t>(y1 - y0) * job->input_columns * job->channels * 2, 2);
    }

    for (int ox = 0; ox < job->output_columns; ox++) {
        const int x0 = job->column_sources[2 * ox];
        const int x1 = job->column_sources[2 * ox + 1];
        const float lx = job->column_fractions[ox];
        const Vector<float> w00 = Vector<float>::splat((1 - ly) * (1 - lx));
        const Vector<float> w01 = Vector<float>::splat((1 - ly) * lx);
        const Vector<float> w10 = Vector<float>::splat(ly * (1 - lx));
        const Vector<float> w11 = Vector<float>::splat(ly * lx);

        const auto * a =
            vector::vectors(job->source + (static_cast<size_t>(y0) * job->input_columns + x0) * job->channels);
        const auto * b =
            vector::vectors(job->source + (static_cast<size_t>(y0) * job->input_columns + x1) * job->channels);
        const auto * c =
            vector::vectors(job->source + (static_cast<size_t>(y1) * job->input_columns + x0) * job->channels);
        const auto * d =
            vector::vectors(job->source + (static_cast<size_t>(y1) * job->input_columns + x1) * job->channels);
        auto * out =
            vector::vectors(job->destination + (static_cast<size_t>(oy) * job->output_columns + ox) * job->channels);

        for (int k = 0; k < vectors; k++) {
            const VectorPair<float> ea = to_float32(a[k]);
            const VectorPair<float> eb = to_float32(b[k]);
            const VectorPair<float> ec = to_float32(c[k]);
            const VectorPair<float> ed = to_float32(d[k]);
            Vector<float> low = (ea.low() * w00 + eb.low() * w01) + (ec.low() * w10 + ed.low() * w11);
            Vector<float> high = (ea.high() * w00 + eb.high() * w01) + (ec.high() * w10 + ed.high() * w11);
            if (job->accumulate) {
                const VectorPair<float> existing = to_float32(out[k]);
                low = low + existing.low();
                high = high + existing.high();
            }
            if (job->column_positions) {
                const float * table = k == 0 ? job->column_positions + static_cast<size_t>(ox) * 64
                                             : job->row_positions + static_cast<size_t>(oy) * 64;
                low = low + vector::vectors(table)[0];
                high = high + vector::vectors(table)[1];
            }
            out[k] = to_float16(low, high);
        }
    }
}

// The output columns' sources and fractions once per call (as resample_row's rows).
struct ColumnTable {
    int sources[2 * kMaximumImageColumns];
    float fractions[kMaximumImageColumns];
};

runtime::Status resample(runtime::Session & session, const _Float16 * source, int input_rows, int input_columns,
                         _Float16 * destination, int output_rows, int output_columns, int channels,
                         const float * column_positions, const float * row_positions, bool accumulate = false) {
    ColumnTable * table = session.state<ColumnTable>();
    if (table == nullptr || output_columns > kMaximumImageColumns) return std::unexpected(runtime::Error::kNoMemory);
    for (int ox = 0; ox < output_columns; ox++) {
        const float fx = output_columns > 1 ? static_cast<float>(ox) * static_cast<float>(input_columns - 1) /
                                                  static_cast<float>(output_columns - 1)
                                            : 0.0f;
        const int x0 = static_cast<int>(fx);
        table->sources[2 * ox] = x0;
        table->sources[2 * ox + 1] = x0 + 1 < input_columns ? x0 + 1 : x0;
        table->fractions[ox] = fx - static_cast<float>(x0);
    }
    ResampleJob job{source,   destination,      input_rows,    input_columns, output_rows,    output_columns,
                    channels, column_positions, row_positions, accumulate,    table->sources, table->fractions};
    return runtime::parallel_for(session, runtime::kHvxThreads, output_rows, resample_row, &job);
}

// Convolution `which` of the head with shape S and writer W on `input` (pixels of S::kChannels channels).
template <class S, class W>
runtime::Status convolve(runtime::Session & session, const HeadWeights & head, int which, const _Float16 * input,
                         int rows, int columns, int output_rows, int output_columns,
                         const typename W::Arguments & out) {
    return conv::run<S, W>(session, {input, rows, columns, S::kChannels}, output_rows, output_columns,
                           convolution_weights(head, which), out);
}

template <int kTaps, int kRows, bool kReluInput = false>
using Features = conv::Shape<kFeatures, kTaps, kTaps, 1, kFeatures, kRows, kReluInput, true>;

// conv2(relu(conv1(relu(x)))) + relu(x) [+ skip] on a grid: DPT's inplace ReLU also rectifies the residual.
runtime::Status residual_conv_unit(runtime::Session & session, const HeadWeights & head, int conv1, const _Float16 * x,
                                   int rows, int columns, const _Float16 * skip, _Float16 * temporary, _Float16 * out) {
    const runtime::Status first = convolve<Features<3, 4, true>, conv::ToRows<kFeatures, false, true>>(
        session, head, conv1, x, rows, columns, rows, columns, {temporary, nullptr, nullptr});
    if (!first) return first;
    return convolve<Features<3, 4>, conv::ToRows<kFeatures, true>>(session, head, conv1 + 1, temporary, rows, columns,
                                                                   rows, columns, {out, x, skip});
}

runtime::Status allocate_workspace(Workspace * w, int patch_rows, int patch_columns, int patch_size,
                                   const float * position_tables) {
    *w = Workspace{};
    w->positions = position_tables != nullptr;
    w->patch_rows = patch_rows;
    w->patch_columns = patch_columns;
    w->height = patch_rows * patch_size;
    w->width = patch_columns * patch_size;
    w->stride2_rows = (patch_rows - 1) / 2 + 1;
    w->stride2_columns = (patch_columns - 1) / 2 + 1;
    const size_t patches = static_cast<size_t>(patch_rows) * patch_columns;
    const size_t H = w->height;
    const size_t W = w->width;

    bool allocated = runtime::allocate(w->normalized, patches * 2048);
    for (int k = 0; k < 4 && w->positions; k++) {
        allocated &= runtime::allocate(w->project_positions[k], patches * kProjectChannels[k]);
    }
    for (int k = 0; k < 4; k++) allocated &= runtime::allocate(w->projected[k], patches * kProjectChannels[k]);
    allocated &= runtime::allocate(w->layer1, 16 * patches * 256);
    allocated &= runtime::allocate(w->layer2, 4 * patches * 512);
    allocated &= runtime::allocate(w->layer4, static_cast<size_t>(w->stride2_rows) * w->stride2_columns * 1024);
    allocated &= runtime::allocate(w->fusion_inputs[0], 16 * patches * kFeatures);
    allocated &= runtime::allocate(w->fusion_inputs[1], 4 * patches * kFeatures);
    allocated &= runtime::allocate(w->fusion_inputs[2], patches * kFeatures);
    allocated &=
        runtime::allocate(w->fusion_inputs[3], static_cast<size_t>(w->stride2_rows) * w->stride2_columns * kFeatures);
    allocated &= runtime::allocate(w->temporary, 16 * patches * kFeatures);
    allocated &= runtime::allocate(w->refined, 16 * patches * kFeatures);
    allocated &= runtime::allocate(w->fused, 16 * patches * kFeatures);
    allocated &= runtime::allocate(w->upsampled, 64 * patches * kFeatures);
    allocated &= runtime::allocate(w->fusion_output, 64 * patches * kFeatures);
    allocated &= runtime::allocate(w->head_features, 64 * patches * kHeadFeatures);
    allocated &= runtime::allocate(w->image_features, H * W * kHeadFeatures);
    if (w->positions) {
        allocated &= runtime::allocate(w->column_positions, W * 64);
        allocated &= runtime::allocate(w->row_positions, H * 64);
    }
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    if (!w->positions) return {};

    const float * table = position_tables;
    for (int k = 0; k < 4; k++) {
        const int C = kProjectChannels[k];
        const float * columns = table;
        const float * rows = table + static_cast<size_t>(patch_columns) * C / 2;
        for (int y = 0; y < patch_rows; y++) {
            for (int x = 0; x < patch_columns; x++) {
                _Float16 * destination =
                    w->project_positions[k].get() + (static_cast<size_t>(y) * patch_columns + x) * C;
                // explicit conversions: the toolchain's auto-vectorizer (Hexagon Tools 21.0.04, -mhvx-ieee-fp) lowers
                // float
                // -> _Float16 loops with vcvt's operands reversed, which swaps the 32-lane halves of every output
                // vector
                const float * column = columns + static_cast<size_t>(x) * C / 2;
                const float * row = rows + static_cast<size_t>(y) * C / 2;
                for (int c = 0; c < C / 2; c += 64) {
                    vector::store_unaligned(destination + c, to_float16(vector::load_unaligned(column + c),
                                                                        vector::load_unaligned(column + c + 32)));
                    vector::store_unaligned(destination + C / 2 + c, to_float16(vector::load_unaligned(row + c),
                                                                                vector::load_unaligned(row + c + 32)));
                }
            }
        }
        table += static_cast<size_t>(patch_columns + patch_rows) * C / 2;
    }
    memcpy(w->column_positions.get(), table, W * 64 * 4);
    memcpy(w->row_positions.get(), table + W * 64, H * 64 * 4);
    return {};
}

struct LastConvolutionJob {
    const float * hidden_rows;
    const float * weights;
    const float * bias;
    float * out;
    int channels;
    int pixels;
};

// Lane p of the result: the sum of v[p]'s lanes (v overwritten), halving the vectors by adding their interleaved
// halves.
template <int kBytes = 4, int kCount = 32>
[[gnu::always_inline]] inline Vector<float> lane_sums(Vector<float> (&v)[32]) {
    if constexpr (kCount == 1) {
        return v[0];
    } else {
#pragma clang loop unroll(full)
        for (int k = 0; k < kCount / 2; k++) {
            const VectorPair<float> pair = vector::interleave_chunks<kBytes>(v[2 * k + 1], v[2 * k]);
            v[k] = pair.low() + pair.high();
        }
        return lane_sums<2 * kBytes, kCount / 2>(v);
    }
}

// 32 pixels: per output channel the dot products of their hidden rows (lane p: pixel p), the activations, then
// out[pixel][channel].
void last_convolution(void * context, int item, int) {
    const auto * job = static_cast<const LastConvolutionJob *>(context);
    const Vector<float> log2e = Vector<float>::splat(1.4426950408889634f);
    const Vector<float> one = Vector<float>::splat(1.0f);
    const Vector<float> sign_bit = Vector<float>::splat_bits(0x80000000u);
    const Vector<float> magnitude_mask = Vector<float>::splat_bits(0x7fffffffu);
    const int first_pixel = item * 32;
    const int pixels = job->pixels - first_pixel < 32 ? job->pixels - first_pixel : 32;
    const Vector<float> * hidden = vector::vectors(job->hidden_rows + static_cast<size_t>(first_pixel) * 32);
    vector::prefetch_to_l2(hidden + 32, 4096, 4096, 1);

    Vector<float> results[4];
    for (int o = 0; o < job->channels; o++) {
        const Vector<float> weights = vector::load(job->weights + o * 32);
        Vector<float> products[32];
#pragma clang loop unroll(full)
        for (int p = 0; p < 32; p++) products[p] = hidden[p < pixels ? p : 0] * weights;
        Vector<float> y = lane_sums(products) + job->bias[o];
        if (o == job->channels - 1 || job->channels == 2) {  // confidence: 1 + exp; depth: exp
            const Vector<float> e = vector::exp2(y * log2e);
            y = o == job->channels - 1 ? e + one : e;
        } else {  // points: inv_log = sign(y) (exp |y| - 1)
            const Vector<float> e = vector::exp2((y & magnitude_mask) * log2e) - one;
            y = e | (y & sign_bit);
        }
        results[o] = y;
    }

    float * out = job->out + static_cast<size_t>(first_pixel) * job->channels;
    if (pixels == 32) {  // the channels interleaved per pixel
        const VectorPair<float> low = vector::interleave(results[1], results[0]);
        if (job->channels == 2) {
            vector::store_unaligned(out, low.low());
            vector::store_unaligned(out + 32, low.high());
            return;
        }
        const VectorPair<float> high = vector::interleave(results[3], results[2]);
        const VectorPair<float> first = vector::interleave_chunks<8>(high.low(), low.low());
        const VectorPair<float> second = vector::interleave_chunks<8>(high.high(), low.high());
        vector::store_unaligned(out, first.low());
        vector::store_unaligned(out + 32, first.high());
        vector::store_unaligned(out + 64, second.low());
        vector::store_unaligned(out + 96, second.high());
        return;
    }
    alignas(128) float values[4][32];
    for (int o = 0; o < job->channels; o++) vector::store(values[o], results[o]);
    for (int p = 0; p < pixels; p++) {
        for (int o = 0; o < job->channels; o++) out[p * job->channels + o] = values[o][p];
    }
}

// The prediction heads' own buffer: output_conv2.0's output, the last convolution's input [pixels][32] (fp32).
struct PredictionWorkspace {
    size_t pixels;
    runtime::HeapArray<float> hidden_rows;
};

runtime::Status allocate_prediction_workspace(PredictionWorkspace * w, size_t pixels) {
    if (w->hidden_rows && w->pixels == pixels) return {};

    *w = PredictionWorkspace{};
    if (!runtime::allocate(w->hidden_rows, pixels * 32)) return std::unexpected(runtime::Error::kNoMemory);
    w->pixels = pixels;
    return {};
}

}  // namespace

runtime::Status load_head(const runtime::Session & session, const int32_t * references, HeadWeights * head) {
    for (int i = 0; i <= convolution::kCount; i++) {
        const runtime::Result<LayerWeights> part =
            layer_in_model(session, references + i * protocol::blob_references(convolution_part::kCount));
        if (!part) return std::unexpected(part.error());
        head->parts[i] = *part;
    }
    return {};
}

int position_table_values(int patch_rows, int patch_columns, int patch_size) {
    return (patch_columns + patch_rows) * (128 + 256 + 512 + 512) +
           (patch_size * patch_columns + patch_size * patch_rows) * 64;
}

runtime::Result<Workspace *> session_workspace(runtime::Session & session, int patch_rows, int patch_columns,
                                               int patch_size, const float * position_tables) {
    SessionWorkspace * state = session.state<SessionWorkspace>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    Workspace * w = &state->workspace;
    if (!w->normalized || w->patch_rows != patch_rows || w->patch_columns != patch_columns ||
        w->height != patch_rows * patch_size || w->width != patch_columns * patch_size ||
        w->positions != (position_tables != nullptr)) {
        const runtime::Status allocated = allocate_workspace(w, patch_rows, patch_columns, patch_size, position_tables);
        if (!allocated) return std::unexpected(allocated.error());
    }
    return w;
}

const uint8_t * convolution_weights(const HeadWeights & head, int which) {
    return head.parts[which].part<uint8_t>(convolution_part::kWeights);
}

namespace {

// The projects of the trunk on kept rows of kWidth.
template <int kWidth>
runtime::Status project_tokens(runtime::Session & session, const HeadWeights & head, Workspace * w,
                               const _Float16 * const kept[kKeptOutputs], int first_token, const float * norm_gamma,
                               const float * norm_beta, runtime::StageTimer & timer) {
    const int H = w->patch_rows;
    const int W = w->patch_columns;
    runtime::Status status;
    for (int k = 0; k < kKeptOutputs; k++) {
        NormJob norm_job{kept[k], norm_gamma, norm_beta, w->normalized.get(), first_token};
        status = runtime::parallel_for(session, runtime::kHvxThreads, H * W, normalize_token<kWidth>, &norm_job);
        if (!status) return status;
        timer.lap(dpt_stat::kElementwiseMicroseconds);
        const conv::ToRows<256>::Arguments out{w->projected[k].get(), nullptr, w->project_positions[k].get()};
        const _Float16 * normalized = w->normalized.get();
        const int which = convolution::kProject0 + k;
        switch (k) {
            case 0:
                status = convolve<conv::Shape<kWidth, 1, 1, 1, 256, 1, false, true>, conv::ToRows<256>>(
                    session, head, which, normalized, H, W, H, W, out);
                break;
            case 1:
                status = convolve<conv::Shape<kWidth, 1, 1, 1, 512, 1, false, true>, conv::ToRows<512>>(
                    session, head, which, normalized, H, W, H, W, {out.out, nullptr, out.second});
                break;
            default:
                status = convolve<conv::Shape<kWidth, 1, 1, 1, 1024, 1, false, true>, conv::ToRows<1024>>(
                    session, head, which, normalized, H, W, H, W, {out.out, nullptr, out.second});
                break;
        }
        if (!status) return status;
        timer.lap(dpt_stat::kProjectsMicroseconds);
    }
    return {};
}

}  // namespace

runtime::Status run_trunk(runtime::Session & session, const HeadWeights & head, Workspace * w,
                          const _Float16 * const kept[kKeptOutputs], int first_token, const float * norm_gamma,
                          const float * norm_beta, int32_t * statistics, int token_width) {
    const int H = w->patch_rows;
    const int W = w->patch_columns;
    const int H2 = w->stride2_rows;
    const int W2 = w->stride2_columns;
    runtime::StageTimer timer(statistics);
    if (token_width != 2048 && token_width != 1024) return std::unexpected(runtime::Error::kBadParameter);
    runtime::Status status =
        token_width == 2048 ? project_tokens<2048>(session, head, w, kept, first_token, norm_gamma, norm_beta, timer)
                            : project_tokens<1024>(session, head, w, kept, first_token, norm_gamma, norm_beta, timer);
    if (!status) return status;

    status = convolve<conv::Shape<256, 1, 1, 1, 16 * 256, 1, false, true>, conv::ToTransposed<4, 256>>(
        session, head, convolution::kResize0, w->projected[0].get(), H, W, H, W, {w->layer1.get(), W});
    if (!status) return status;
    status = convolve<conv::Shape<512, 1, 1, 1, 4 * 512, 1, false, true>, conv::ToTransposed<2, 512>>(
        session, head, convolution::kResize1, w->projected[1].get(), H, W, H, W, {w->layer2.get(), W});
    if (!status) return status;
    status = convolve<conv::Shape<1024, 3, 3, 2, 1024, 1, false, true>, conv::ToRows<1024>>(
        session, head, convolution::kResize3, w->projected[3].get(), H, W, H2, W2, {w->layer4.get(), nullptr, nullptr});
    if (!status) return status;
    timer.lap(dpt_stat::kProjectsMicroseconds);

    status = convolve<conv::Shape<256, 3, 3, 1, kFeatures, 4, false, true>, conv::ToRows<kFeatures>>(
        session, head, convolution::kLayer1Rn, w->layer1.get(), 4 * H, 4 * W, 4 * H, 4 * W,
        {w->fusion_inputs[0].get(), nullptr, nullptr});
    if (!status) return status;
    status = convolve<conv::Shape<512, 3, 3, 1, kFeatures, 2, false, true>, conv::ToRows<kFeatures>>(
        session, head, convolution::kLayer2Rn, w->layer2.get(), 2 * H, 2 * W, 2 * H, 2 * W,
        {w->fusion_inputs[1].get(), nullptr, nullptr});
    if (!status) return status;
    status = convolve<conv::Shape<1024, 3, 3, 1, kFeatures, 1, false, true>, conv::ToRows<kFeatures>>(
        session, head, convolution::kLayer3Rn, w->projected[2].get(), H, W, H, W,
        {w->fusion_inputs[2].get(), nullptr, nullptr});
    if (!status) return status;
    status = convolve<conv::Shape<1024, 3, 3, 1, kFeatures, 1, false, true>, conv::ToRows<kFeatures>>(
        session, head, convolution::kLayer4Rn, w->layer4.get(), H2, W2, H2, W2,
        {w->fusion_inputs[3].get(), nullptr, nullptr});
    if (!status) return status;
    timer.lap(dpt_stat::kLayerRnMicroseconds);

    status = residual_conv_unit(session, head, convolution::kRefine4Unit2Conv1, w->fusion_inputs[3].get(), H2, W2,
                                nullptr, w->temporary.get(), w->fused.get());
    if (!status) return status;
    status = resample(session, w->fused.get(), H2, W2, w->upsampled.get(), H, W, kFeatures, nullptr, nullptr);
    if (!status) return status;
    status = convolve<Features<1, 4>, conv::ToRows<kFeatures>>(session, head, convolution::kRefine4Output,
                                                               w->upsampled.get(), H, W, H, W,
                                                               {w->fusion_output.get(), nullptr, nullptr});
    if (!status) return status;

    constexpr int kRefineFirstConvolution[3] = {convolution::kRefine3Unit1Conv1, convolution::kRefine2Unit1Conv1,
                                                convolution::kRefine1Unit1Conv1};
    const _Float16 * layer_inputs[3] = {w->fusion_inputs[2].get(), w->fusion_inputs[1].get(),
                                        w->fusion_inputs[0].get()};
    constexpr int kScales[3] = {1, 2, 4};
    for (int level = 0; level < 3; level++) {
        const int rows = H * kScales[level];
        const int columns = W * kScales[level];
        const int first = kRefineFirstConvolution[level];
        status = residual_conv_unit(session, head, first, layer_inputs[level], rows, columns, w->fusion_output.get(),
                                    w->temporary.get(), w->fused.get());
        if (!status) return status;
        status = residual_conv_unit(session, head, first + 2, w->fused.get(), rows, columns, nullptr,
                                    w->temporary.get(), w->refined.get());
        if (!status) return status;
        status = resample(session, w->refined.get(), rows, columns, w->upsampled.get(), 2 * rows, 2 * columns,
                          kFeatures, nullptr, nullptr);
        if (!status) return status;
        status = convolve<Features<1, 4>, conv::ToRows<kFeatures>>(session, head, first + 4, w->upsampled.get(),
                                                                   2 * rows, 2 * columns, 2 * rows, 2 * columns,
                                                                   {w->fusion_output.get(), nullptr, nullptr});
        if (!status) return status;
    }
    timer.lap(dpt_stat::kRefineNetsMicroseconds);

    status = convolve<conv::Shape<kFeatures, 3, 3, 1, kHeadFeatures, 8>, conv::ToRows<kHeadFeatures>>(
        session, head, convolution::kOutputConv1, w->fusion_output.get(), 8 * H, 8 * W, 8 * H, 8 * W,
        {w->head_features.get(), nullptr, nullptr});
    if (!status) return status;
    timer.lap(dpt_stat::kOutputConvolutionsMicroseconds);
    return {};
}

runtime::Status upsample_to_image(runtime::Session & session, Workspace * w, bool accumulate) {
    if (!w->positions) return std::unexpected(runtime::Error::kBadParameter);
    return resample(session, w->head_features.get(), 8 * w->patch_rows, 8 * w->patch_columns, w->image_features.get(),
                    w->height, w->width, kHeadFeatures, w->column_positions.get(), w->row_positions.get(), accumulate);
}

runtime::Status resample_head_features(runtime::Session & session, Workspace * w, int rows, int columns) {
    if (rows < 1 || columns < 1 || rows > w->height || columns > w->width) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    return resample(session, w->head_features.get(), 8 * w->patch_rows, 8 * w->patch_columns, w->image_features.get(),
                    rows, columns, kHeadFeatures, nullptr, nullptr);
}

runtime::Status run_prediction(runtime::Session & session, const HeadWeights & head, Workspace * w,
                               const _Float16 * const kept[kKeptOutputs], int first_token, int channels, float * out,
                               int32_t * statistics) {
    if (channels != 2 && channels != 4) return std::unexpected(runtime::Error::kBadParameter);
    PredictionWorkspace * own = session.state<PredictionWorkspace>();
    if (own == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int image_pixels = w->height * w->width;
    if (const runtime::Status allocated = allocate_prediction_workspace(own, static_cast<size_t>(image_pixels));
        !allocated) {
        return allocated;
    }
    float * hidden_rows = own->hidden_rows.get();
    const LayerWeights & misc = head.parts[convolution::kCount];
    runtime::Status status =
        run_trunk(session, head, w, kept, first_token, misc.part<float>(prediction_part::kNormGamma),
                  misc.part<float>(prediction_part::kNormBeta), statistics);
    if (!status) return status;
    runtime::StageTimer timer(statistics);
    status = upsample_to_image(session, w, false);
    if (!status) return status;
    timer.lap(dpt_stat::kElementwiseMicroseconds);
    status = convolve<conv::Shape<kHeadFeatures, 3, 3, 1, 32, 8>, conv::ToF32Relu>(
        session, head, convolution::kOutputConv2, w->image_features.get(), w->height, w->width, w->height, w->width,
        {hidden_rows});
    if (!status) return status;
    timer.lap(dpt_stat::kOutputConvolutionsMicroseconds);

    LastConvolutionJob last_job{hidden_rows,
                                misc.part<float>(prediction_part::kLastConvWeights),
                                misc.part<float>(prediction_part::kLastConvBias),
                                out,
                                channels,
                                image_pixels};
    status =
        runtime::parallel_for(session, runtime::kHvxThreads, (image_pixels + 31) / 32, last_convolution, &last_job);
    if (!status) return status;
    timer.lap(dpt_stat::kElementwiseMicroseconds);
    return {};
}

}  // namespace benzene::models::dpt_head
