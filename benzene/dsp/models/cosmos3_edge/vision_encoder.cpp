#include <cstddef>
#include <cstdint>

#include "dsp/models/cosmos3_edge/cosmos3_edge.h"
#include "dsp/models/cosmos3_edge/gemm.h"
#include "dsp/models/cosmos3_edge/head_tiles.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/vision_transformer/mlp.h"
#include "dsp/models/modules/vision_transformer/projection.h"
#include "dsp/models/modules/gelu_table.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention/scores.h"
#include "dsp/primitives/attention/softmax.h"
#include "dsp/primitives/attention/values.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/math.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::cosmos3_edge {
namespace {

namespace attention = primitives::attention;
namespace activations = primitives::activations;
namespace tail_part = protocol::cosmos3_edge::vision_tail_part;
namespace vision_part = protocol::cosmos3_edge::vision_layer_part;
using protocol::cosmos3_edge::kVisionHidden;
using protocol::cosmos3_edge::kVisionLayerReferences;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;

constexpr int kVisionHeads = 16;
constexpr int kVisionHeadDimensions = 72;
constexpr int kVisionHeadTiles = 3;
constexpr int kVisionMlpHidden = 4320;
constexpr int kMaximumImages = protocol::cosmos3_edge::kMaximumVisionImages;
constexpr int kGroupPatches = 2048;
constexpr int kBatchPatches = 5 * kGroupPatches;
constexpr int kGroupRows = 2112;
constexpr int kVisionKeyBlocks = 64;
constexpr int kPatchWidth = 1152;
constexpr int kTokenWidth = 4 * kPatchWidth;
constexpr int kProjectorHidden = 11520;
constexpr int kOutputWidth = 2048;
constexpr int kProjectorRows = kGroupPatches / 4;

constexpr int kPlannedVisionLayers = 27;
constexpr int kPlannedBatchRows = 9600;
constexpr int kPlannedGroups = 8;
constexpr int kPlannedGroupRows = 1216;

static_assert(kBatchPatches <= vt::kMlpChunkTokens);

struct LayerNorm {
    const float * gamma;
    const float * beta;
    float epsilon;
    template <int kK>
    void quantize(Vector<float> * const (&rows)[4], int count, Vector<_Float16> * const (&out)[4],
                  Vector<uint8_t> * line, float * scales) const {
        int8::normalize_and_quantize_quad<kK>(rows, count, vector::vectors(gamma), vector::vectors(beta), epsilon, out,
                                              line, scales);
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
    const vt::HeadStripes<kVisionHeadTiles> stripes =
        vt::head_stripes<kVisionHeads, kVisionHeadTiles, 3, false>(blocks);
    const auto tile = [&](int head, int block, int t) {
        _Float16 * base = section == 0 ? L::queries(a) : section == 1 ? L::keys(a) : L::values(a);
        const size_t index =
            section == 2 ? stripes.value_tile(head, t, block) : stripes.head_block(head, block) * kVisionHeadTiles + t;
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
    using KeyValues = HeadKeyValues<VisionAttentionArguments, &VisionAttentionArguments::head, kVisionHeadTiles>;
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
        const vt::HeadStripes<kVisionHeadTiles> stripes =
            vt::head_stripes<kVisionHeads, kVisionHeadTiles, 3, false>(L::layout_rows(a) / 32);
        const Vector<_Float16> * tiles =
            vector::vectors(L::queries(a) + stripes.head_block(L::head(a), block) * kVisionHeadTiles * fp16::kHalfwords);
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
    void quantize(Vector<float> * const (&rows)[4], int count, Vector<_Float16> * const (&out)[4],
                  Vector<uint8_t> * line, float * scales) const {
        static_assert(kK == 4 * kPatchWidth);
        constexpr int kVectors = kPatchWidth / 32;
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        Vector<int16_t> maxima[4];
        for (int r = 0; r < 4; r++) {
            Vector<float> * row = rows[r];
            for (int patch = 0; patch < 4; patch++) {
                Vector<float> * values = row + patch * kVectors;
                tile::layer_norm_row<kVectors>(values, values, vector::vectors(post_gamma), vector::vectors(post_beta),
                                               1e-6f);
                tile::layer_norm_row<kVectors>(values, values, vector::vectors(merger_gamma) + patch * kVectors,
                                               vector::vectors(merger_beta) + patch * kVectors, 1e-6f);
            }
            Vector<int16_t> m = Vector<int16_t>::zero();
            for (int i = 0; i < kK / 64; i++) {
                const Vector<_Float16> v = to_float16(row[2 * i], row[2 * i + 1]);
                out[r][i] = v;
                m = max(m, vector::reinterpret<int16_t>(v) & magnitude);
            }
            maxima[r] = m;
        }
        int8::finish_quantize_quad<kK>(maxima, count, out, line, scales);
    }
};

using TailFc1 = Gemm<kTokenWidth, kProjectorHidden, 8, 8, 8>;
using TailFc2 = Gemm<kProjectorHidden, kOutputWidth, 2, 4, 5>;

constexpr int kProjectorGroups = kProjectorHidden / (32 * TailFc1::kGroup);

struct VisionEncoderValues {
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

struct VisionGroupTables {
    static void run(const Vision<Writes<GroupTables>> & a) {
        GroupTable * tables = a.write<GroupTables>();
        for (int group = 0; group < a.group_count; group++) {
            fill_group_table(a.plan->groups[group], a.image_offsets, tables[group]);
        }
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
        return runtime::copy_memory(session, a.write<VisionRows>(),
                                    a.x + static_cast<size_t>(a.input_patch) * kVisionHidden,
                                    static_cast<size_t>(a.patches) * kVisionHidden * 4);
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
        return {{a.read<VisionRows>() + static_cast<size_t>(values.first_patch) * kVisionHidden,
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
    HeadTiles<kVisionHeadTiles> tiles;
};

struct VisionAttentionOf {
    static VisionHeadsValues of(const Group<Reads<VisionQueryTiles>, Reads<VisionKeyTiles>, Reads<VisionValueTiles>,
                                            Reads<GroupTables>, Updates<VisionAttentionRows>> & a) {
        const GroupValues & values = a;
        return {{a.read<VisionQueryTiles>(), a.write<VisionAttentionRows>(), a.read<GroupTables>() + values.group,
                 values.layout_rows, values.first_patch, 0},
                {a.read<VisionKeyTiles>(), a.read<VisionValueTiles>(),
                 vt::head_stripes<kVisionHeads, kVisionHeadTiles, 3, false>(values.layout_rows / 32)}};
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

using GroupEntries = schedule::Sequence<
    schedule::With<VisionQkvOf, NormMultiplyEntries<VisionQkvLayout, VisionQkvMultiply, WriteVisionQkv>>,
    schedule::With<VisionAttentionOf, schedule::Start<VisionKeyValues, VisionFeed>,
                   schedule::Repeat<VisionHeads, schedule::Bound<VisionAttentionSchedule, VisionHead>>>>;

struct VisionOutputOf {
    static vt::ProjectionArguments of(
        const VisionLayer<Reads<VisionAttentionRows>, Writes<VisionRowScales>, Updates<VisionRows>> & a) {
        const VisionLayerValues & values = a;
        return {a.read<VisionAttentionRows>(),
                nullptr,
                values.patches,
                values.layer.part<_Float16>(vision_part::kOutputInverseScale),
                a.write<VisionRowScales>(),
                values.layer.part<uint8_t>(vision_part::kOutputWeights),
                values.layer.part<float>(vision_part::kOutputScales),
                values.layer.part<float>(vision_part::kOutputBias),
                a.write<VisionRows>()};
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
                   schedule::Bound<vt::ProjectionSchedule<kVisionHidden, kVisionHidden, true>, VisionOutputOf>>,
    schedule::Serial<
        vt::LoadMlpTables<kVisionMlpHidden, vision_part::kFc2InverseScale, vector::GeluForm::kTanh, VisionLayerValues>>,
    schedule::Bound<vt::Fc1Schedule<kVisionHidden, kVisionMlpHidden>, VisionFc1Of>,
    schedule::Bound<vt::Fc2Schedule<kVisionHidden, kVisionMlpHidden>, VisionFc2Of>>;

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
        fc1.gelu_smoothing = values.tail.part<_Float16>(tail_part::kFc2InverseScale);
        return {{a.read<VisionRows>() + static_cast<size_t>(values.first_patch) * kVisionHidden, nullptr, values.tokens,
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
        return {{{a.read<ProjectorHalves>(), a.read<ProjectorMaxima>(), kProjectorHidden / 32, kProjectorGroups,
                  kProjectorRows},
                 0,
                 0,
                 values.tokens,
                 row_scales},
                fc2,
                row_blocks_of(values.tokens)};
    }
};

using TailEntries =
    schedule::Sequence<schedule::Serial<FillGeluTable<TailValues, vector::GeluForm::kErf, ErfGeluTable>>,
                       schedule::With<TailFc1Of, NormMultiplyEntries<TailFc1, TailFc1Multiply, Gelu>>,
                       schedule::With<TailFc2Of, HandoverMultiplyEntries<TailFc2, TailFc2Multiply, Assign>>>;

using BatchEntries =
    schedule::Sequence<schedule::Serial<BatchInputs>,
                       schedule::Repeat<VisionLayers, schedule::With<VisionLayerOf, VisionLayerEntries>>,
                       schedule::Repeat<BatchGroups, schedule::With<TailOf, TailEntries>>>;

using VisionEncoderGraph =
    schedule::Graph<VisionEncoderValues, VisionEncoderLayout,
                    schedule::Sequence<schedule::Serial<VisionGroupTables>,
                                       schedule::Repeat<Batches, schedule::With<BatchOf, BatchEntries>>>>;

struct VisionShape {
    int batches;
    int batch_rows;
    int groups;
    int group_rows;
};

runtime::Result<VisionShape> plan_vision(const int32_t * offsets, int images, VisionPlan & plan) {
    if (offsets == nullptr || offsets[0] != 0) return std::unexpected(runtime::Error::kBadParameter);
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

runtime::Status run_vision_encoder(runtime::Session & session, const VisionEncoderArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const runtime::Result<LayerWeights> tail = layer_in_model(session, arguments.tail);
    if (!tail) return std::unexpected(tail.error());
    if (arguments.layers < 0 || arguments.layers > kMaximumLayers || arguments.images < 1 ||
        arguments.images > kMaximumImages || arguments.x == nullptr || arguments.image_offsets == nullptr ||
        arguments.y == nullptr) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights weights[kMaximumLayers];
    if (const runtime::Status resolved =
            layers_in_model<kVisionLayerReferences>(session, arguments.references, arguments.layers, weights);
        !resolved) {
        return resolved;
    }
    VisionPlan plan;
    const runtime::Result<VisionShape> shape = plan_vision(arguments.image_offsets, arguments.images, plan);
    if (!shape) return std::unexpected(shape.error());

    VisionEncoderValues values{};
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

}
