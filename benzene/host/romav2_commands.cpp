#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "host/command_line.h"
#include "host/commands.h"
#include "host/dpt_head.h"
#include "host/fastrpc.h"
#include "host/files.h"
#include "host/model_file.h"
#include "host/timing.h"
#include "benzene/protocol.h"

namespace benzene::host {
namespace {

namespace rv = protocol::romav2;
namespace block_part = protocol::vision_transformer::block_part;
namespace dinov3_tail_part = protocol::romav2::dinov3_tail_part;
namespace matcher_part = protocol::romav2::matcher_part;
namespace feature_stat = protocol::romav2::feature_stat;
namespace match_stat = protocol::romav2::match_stat;
namespace fine_stat = protocol::romav2::fine_stat;
namespace refine_stat = protocol::romav2::refine_stat;
namespace convolution_part = protocol::romav2::convolution_part;
namespace depthwise_part = protocol::romav2::depthwise_part;
namespace refiner_part = protocol::romav2::refiner_part;
namespace image_part = protocol::romav2::image_part;
namespace dpt_stat = protocol::dpt_head::stat;

constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};  // ImageNet
constexpr float kStd[3] = {0.229f, 0.224f, 0.225f};
constexpr int kRopePeriods = 16;  // per axis (a head half's 16 lane pairs)
constexpr int kFourierFrequencies = 512;
constexpr int kMaximumRanges = 8;

// A bundle (python/benzene/models/romav2/prepare_bundle.py): meta.txt "2 height width", images.u8 the two images'
// planes [2][3][height][width] (A, B) at the network's resolution.
struct Bundle {
    int height = 0;
    int width = 0;
    MallocBuffer<uint8_t> images;
};

bool read_bundle(const char * directory, Bundle * bundle) {
    const std::string meta_path = join_path(directory, "meta.txt");
    const File meta = open_file(meta_path.c_str(), "r");
    int images = 0;
    if (!meta || fscanf(meta.get(), "%d %d %d", &images, &bundle->height, &bundle->width) != 3 || images != 2 ||
        bundle->height % rv::kPatchSize != 0 || bundle->width % rv::kPatchSize != 0 ||
        bundle->height / rv::kPatchSize > rv::kMaximumPatchSide ||
        bundle->width / rv::kPatchSize > rv::kMaximumPatchSide) {
        fprintf(stderr, "bad %s\n", meta_path.c_str());
        return false;
    }
    const std::string images_path = join_path(directory, "images.u8");
    size_t bytes = 0;
    bundle->images = load_file(images_path.c_str(), &bytes);
    if (!bundle->images || bytes != static_cast<size_t>(2) * 3 * bundle->height * bundle->width) {
        fprintf(stderr, "bad %s\n", images_path.c_str());
        return false;
    }
    return true;
}

struct Weights {
    std::vector<WeightRange> ranges;
    int32_t features[rv::kFeatureReferences] = {};
    int32_t match[rv::kMatchReferences] = {};
    int32_t fine[rv::kFineReferences] = {};
    int32_t refine[rv::kRefineReferences] = {};
    MallocBuffer<float> dinov3_periods;
    MallocBuffer<float> matcher_periods;
    MallocBuffer<float> fourier;  // scale omega [kFourierFrequencies][2]
};

// The reference of a blob in the last range: {slot, offset, parts}; false and a message when it is missing or lies
// before the range.
bool blob_reference(const ModelTable & table, const char * name, int parts, std::vector<WeightRange> * ranges,
                    int32_t * reference) {
    const TensorRecord * record = find_layer(table, name, parts);
    if (record == nullptr) return false;
    WeightRange & range = ranges->back();
    if (record->offset < range.offset) {
        fprintf(stderr, "%s before its range\n", name);
        return false;
    }
    if (record->offset + record->bytes > range.offset + range.bytes)
        range.bytes = record->offset + record->bytes - range.offset;
    reference[0] = static_cast<int32_t>(ranges->size() - 1);
    reference[1] = static_cast<int32_t>(record->offset - range.offset);
    for (int i = 0; i < parts; i++) reference[2 + i] = static_cast<int32_t>(record->parts[i]);
    return true;
}

MallocBuffer<float> f32_tensor(const char * model, const ModelTable & table, const char * name, size_t values) {
    const TensorRecord * record = table.find(name);
    if (record == nullptr || record->bytes != values * sizeof(float)) {
        fprintf(stderr, "%s: missing or not %zu floats\n", name, values);
        return {};
    }
    return read_f32_tensor(model, *record);
}

// DINOv3's blocks and tail in a range, the matcher's blob and blocks in a range, the DPT head in a range.
bool plan_weights(const ModelTable & table, const char * model, Weights * weights) {
    std::vector<WeightRange> & ranges = weights->ranges;
    const int blocks = plan_layer_groups(table, "romav2.dinov3.blocks", block_part::kCount, rv::kDinov3Blocks, 0, 0,
                                         model, weights->features, &ranges);
    if (blocks != rv::kDinov3Blocks) {
        fprintf(stderr, "romav2.dinov3.blocks: %d of %d\n", blocks, rv::kDinov3Blocks);
        return false;
    }
    if (!blob_reference(table, "romav2.dinov3.tail", dinov3_tail_part::kCount, &ranges,
                        weights->features + rv::kDinov3Blocks * rv::kBlockReferences)) {
        return false;
    }

    const TensorRecord * matcher = find_layer(table, "romav2.matcher", matcher_part::kCount);
    if (matcher == nullptr || !add_range(model, matcher->offset, 0, kMaximumRanges, &ranges) ||
        !blob_reference(table, "romav2.matcher", matcher_part::kCount, &ranges, weights->match)) {
        return false;
    }
    int32_t * block_references = weights->match + protocol::blob_references(matcher_part::kCount);
    for (int block = 0; block < rv::kMatcherBlocks; block++) {
        char name[48];
        snprintf(name, sizeof name, "romav2.matcher.blocks.%d", block);
        if (!blob_reference(table, name, block_part::kCount, &ranges,
                            block_references + block * rv::kBlockReferences)) {
            return false;
        }
    }
    int32_t * dpt_references = block_references + rv::kMatcherBlocks * rv::kBlockReferences;
    const DptHeadTensors dpt{"romav2.dpt", "misc", protocol::dpt_head::prediction_part::kCount, dpt_references};
    if (!plan_dpt_heads(table, model, &dpt, 1, kMaximumRanges, &ranges)) return false;

    // the CNNs in one range from VGG's first convolution on
    const TensorRecord * first_cnn = find_layer(table, "romav2.fine.0", convolution_part::kCount);
    if (first_cnn == nullptr || !add_range(model, first_cnn->offset, 0, kMaximumRanges, &ranges)) return false;
    const int convolution_stride = protocol::blob_references(convolution_part::kCount);
    for (int k = 0; k < rv::kFineConvolutions; k++) {
        char name[48];
        snprintf(name, sizeof name, "romav2.fine.%d", k);
        if (!blob_reference(table, name, convolution_part::kCount, &ranges, weights->fine + k * convolution_stride)) {
            return false;
        }
    }
    if (!blob_reference(table, "romav2.fine.image", image_part::kCount, &ranges,
                        weights->fine + rv::kFineConvolutions * convolution_stride)) {
        return false;
    }
    const int scales[rv::kRefinerScales] = {4, 2, 1};
    for (int index = 0; index < rv::kRefinerScales; index++) {
        int32_t * at = weights->refine + index * rv::kRefinerReferences;
        char name[48];
        snprintf(name, sizeof name, "romav2.ref%d.proj", scales[index]);
        if (!blob_reference(table, name, convolution_part::kCount, &ranges, at)) return false;
        at += convolution_stride;
        for (int block = 0; block < rv::kRefinerBlocks; block++) {
            snprintf(name, sizeof name, "romav2.ref%d.block%d.dw", scales[index], block);
            if (!blob_reference(table, name, depthwise_part::kCount, &ranges, at)) return false;
            at += protocol::blob_references(depthwise_part::kCount);
            snprintf(name, sizeof name, "romav2.ref%d.block%d.pw", scales[index], block);
            if (!blob_reference(table, name, convolution_part::kCount, &ranges, at)) return false;
            at += convolution_stride;
        }
        snprintf(name, sizeof name, "romav2.ref%d.head", scales[index]);
        if (!blob_reference(table, name, convolution_part::kCount, &ranges, at)) return false;
        at += convolution_stride;
        snprintf(name, sizeof name, "romav2.ref%d.own", scales[index]);
        if (!blob_reference(table, name, refiner_part::kCount, &ranges, at)) return false;
    }

    weights->dinov3_periods = f32_tensor(model, table, "romav2.dinov3.periods", kRopePeriods);
    weights->matcher_periods = f32_tensor(model, table, "romav2.matcher.periods", kRopePeriods);
    weights->fourier = f32_tensor(model, table, "romav2.matcher.fourier", 2 * kFourierFrequencies);
    return weights->dinov3_periods && weights->matcher_periods && weights->fourier;
}

bool load_weights(Weights * weights) {
    const double start = now_microseconds();
    for (size_t g = 0; g < weights->ranges.size(); g++) {
        WeightRange & range = weights->ranges[g];
        if (!allocate_range(&range) || !read_range(range) ||
            !map_into_slot(range.buffer, range.bytes, static_cast<int>(g))) {
            return false;
        }
    }
    uint64_t bytes = 0;
    for (const WeightRange & range : weights->ranges) bytes += range.bytes;
    print_model_load(bytes, static_cast<int>(weights->ranges.size()), now_microseconds() - start);
    return true;
}

// ---- the inputs

// The ImageNet-normalized patches of an image's planes [3][H][W]: [patches][kPatchInputs] fp16 in (c, ky, kx) order,
// each value fp16((code / 255 - mean) / std) as the reference computes it in fp32.
void image_patches(const uint8_t * planes, int height, int width, _Float16 * patches) {
    const int columns = width / rv::kPatchSize;
    const int patches_count = height / rv::kPatchSize * columns;
    for (int patch = 0; patch < patches_count; patch++) {
        const int y0 = patch / columns * rv::kPatchSize;
        const int x0 = patch % columns * rv::kPatchSize;
        _Float16 * out = patches + static_cast<size_t>(patch) * rv::kPatchInputs;
        for (int c = 0; c < 3; c++) {
            for (int ky = 0; ky < rv::kPatchSize; ky++) {
                const uint8_t * row = planes + (static_cast<size_t>(c) * height + y0 + ky) * width + x0;
                for (int kx = 0; kx < rv::kPatchSize; kx++) {
                    const float x = static_cast<float>(row[kx]) / 255.0f;
                    *out++ = static_cast<_Float16>((x - kMean[c]) / kStd[c]);
                }
            }
        }
    }
}

// bf16 round-to-nearest-even of a float (finite values).
float bf16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, 4);
    return x;
}

// An entry of a RoPE table (protocol.h romav2) from a coordinate in [-1, 1]: the angles 2 pi coordinate / period_j,
// lanes j and j + 16 sharing period j; with `half_precision` every step rounded to bf16 as the matcher's tables are
// computed (dtype bf16), else in f32 as DINOv3's.
void rope_entry(const float * periods, float coordinate, bool half_precision, float * entry) {
    for (int j = 0; j < kRopePeriods; j++) {
        float angle;
        if (half_precision) {
            angle = bf16(bf16(6.2831855f * coordinate) / periods[j]);
        } else {
            angle = 6.2831855f * coordinate / periods[j];
        }
        float cosine = cosf(angle);
        float sine = sinf(angle);
        if (half_precision) {
            cosine = bf16(cosine);
            sine = bf16(sine);
        }
        entry[j] = cosine;
        entry[j + 16] = cosine;
        entry[32 + j] = -sine;
        entry[32 + j + 16] = sine;
    }
}

// The table of a patch grid: entry 0 the identity, then the rows' coordinates, then the columns' (normalized per axis
// to (-1, 1): 2 (i + 0.5) / n - 1, each step in the table's precision).
std::vector<float> rope_table(const float * periods, int rows, int columns, bool half_precision) {
    std::vector<float> table(static_cast<size_t>(rv::rope_table_values(rows, columns)), 0.0f);
    for (int j = 0; j < 32; j++) table[j] = 1.0f;  // the identity: cos 1, sin 0
    const auto coordinate = [&](int i, int n) {
        float c = (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
        if (half_precision) return bf16(bf16(2.0f * bf16(c)) - 1.0f);
        return 2.0f * c - 1.0f;
    };
    for (int i = 0; i < rows; i++) {
        rope_entry(periods, coordinate(i, rows), half_precision, table.data() + (1 + i) * rv::kRopeValues);
    }
    for (int i = 0; i < columns; i++) {
        rope_entry(periods, coordinate(i, columns), half_precision, table.data() + (1 + rows + i) * rv::kRopeValues);
    }
    return table;
}

// The Fourier embedding of the patch grid: per patch [sin(phases) | cos(phases)], phases = (x, y) (scale omega)^T of
// its normalized centre (x = -1 + (2 c + 1) / columns).
std::vector<float> fourier_embedding(const float * weights, int rows, int columns) {
    std::vector<float> out(static_cast<size_t>(rows) * columns * rv::kMatchWidth);
    for (int r = 0; r < rows; r++) {
        const float y = -1.0f + (2.0f * static_cast<float>(r) + 1.0f) / static_cast<float>(rows);
        for (int c = 0; c < columns; c++) {
            const float x = -1.0f + (2.0f * static_cast<float>(c) + 1.0f) / static_cast<float>(columns);
            float * embedding = out.data() + (static_cast<size_t>(r) * columns + c) * rv::kMatchWidth;
            for (int k = 0; k < kFourierFrequencies; k++) {
                const float phase = x * weights[2 * k] + y * weights[2 * k + 1];
                embedding[k] = sinf(phase);
                embedding[kFourierFrequencies + k] = cosf(phase);
            }
        }
    }
    return out;
}

// The image's codes as the first convolution reads them: [height][width][kImageChannels] (R, G, B, zeros) from its
// planes [3][height][width].
void image_codes(const uint8_t * planes, int height, int width, uint8_t * out) {
    const size_t pixels = static_cast<size_t>(height) * width;
    memset(out, 0, pixels * rv::kImageChannels);
    for (size_t p = 0; p < pixels; p++) {
        for (int c = 0; c < 3; c++) out[p * rv::kImageChannels + c] = planes[c * pixels + p];
    }
}

// ---- the calls

void print_features(int slot, const int32_t * s, double call_microseconds) {
    printf("romav2 features %c: %.1f ms (call %.1f) | ", slot == 0 ? 'A' : 'B',
           s[feature_stat::kTotalMicroseconds] / 1e3, call_microseconds / 1e3);
    print_block_stages(s);
    printf(" | embedding %.1f features %.1f workspace %.1f\n", s[feature_stat::kEmbeddingMicroseconds] / 1e3,
           s[feature_stat::kFeaturesMicroseconds] / 1e3, s[feature_stat::kWorkspaceMicroseconds] / 1e3);
}

void print_fine(int slot, const int32_t * s, double call_microseconds) {
    printf("romav2 fine %c: %.1f ms (call %.1f) | convolutions %.1f pools %.1f workspace %.1f\n", slot == 0 ? 'A' : 'B',
           s[fine_stat::kTotalMicroseconds] / 1e3, call_microseconds / 1e3,
           s[fine_stat::kConvolutionsMicroseconds] / 1e3, s[fine_stat::kPoolsMicroseconds] / 1e3,
           s[fine_stat::kWorkspaceMicroseconds] / 1e3);
}

void print_refine(const int32_t * s, double call_microseconds) {
    printf("romav2 refine: %.1f ms (call %.1f) | workspace %.1f\n", s[refine_stat::kTotalMicroseconds] / 1e3,
           call_microseconds / 1e3, s[refine_stat::kWorkspaceMicroseconds] / 1e3);
    const int scales[rv::kRefinerScales] = {4, 2, 1};
    for (int index = 0; index < rv::kRefinerScales; index++) {
        const int32_t * t = s + index * refine_stat::kPerScale;
        printf(
            "  refiner %d: resample %.1f projection %.1f input %.1f blocks %.1f (depthwise %.1f) head %.1f update "
            "%.1f\n",
            scales[index], t[refine_stat::kResampleMicroseconds] / 1e3, t[refine_stat::kProjectionMicroseconds] / 1e3,
            t[refine_stat::kInputMicroseconds] / 1e3, t[refine_stat::kBlocksMicroseconds] / 1e3,
            t[refine_stat::kDepthwiseMicroseconds] / 1e3, t[refine_stat::kHeadMicroseconds] / 1e3,
            t[refine_stat::kUpdateMicroseconds] / 1e3);
    }
}

void print_match(const int32_t * s, double call_microseconds) {
    printf("romav2 match: %.1f ms (call %.1f) | ", s[match_stat::kTotalMicroseconds] / 1e3, call_microseconds / 1e3);
    print_block_stages(s);
    printf(" | projector %.1f output %.1f embedding %.1f dpt %.1f workspace %.1f\n",
           s[match_stat::kProjectorMicroseconds] / 1e3, s[match_stat::kOutputMicroseconds] / 1e3,
           s[match_stat::kMatchEmbeddingMicroseconds] / 1e3, s[match_stat::kDptMicroseconds] / 1e3,
           s[match_stat::kWorkspaceMicroseconds] / 1e3);
    print_dpt_head("romav2 dpt", s + match_stat::kDptStatistics, 0.0);
}

}  // namespace

int run_romav2(int argc, char ** argv) {
    bool keep = false;
    const char * repeat_text = nullptr;
    const Option options[] = {{"--keep", nullptr, &keep}, {"--repeat", &repeat_text}};
    if (!parse_command_line(argc, argv, 3, options, 2, "model.hexmodel bundle_dir out_dir [--keep] [--repeat N]")) {
        return 1;
    }
    int repeat =
        1;  // runs of the pair in one session: the first warms up (the DSP's workspaces), the outputs are the last's
    if (repeat_text != nullptr && !parse_integer(repeat_text, "--repeat", 1, 100, &repeat)) return 1;
    const char * model = argv[2];
    const char * output = argv[4];

    ModelTable table;
    if (!load_table_of_model(model, &table) || !make_directory(output)) return 1;
    Bundle bundle;
    if (!read_bundle(argv[3], &bundle)) return 1;
    Weights weights;
    if (!plan_weights(table, model, &weights) || !load_weights(&weights)) return 1;

    const int rows = bundle.height / rv::kPatchSize;
    const int columns = bundle.width / rv::kPatchSize;
    const int patches = rows * columns;
    const size_t image_bytes = static_cast<size_t>(3) * bundle.height * bundle.width;
    const std::vector<float> dinov3_rope = rope_table(weights.dinov3_periods.get(), rows, columns, false);
    const std::vector<float> matcher_rope = rope_table(weights.matcher_periods.get(), rows, columns, true);
    const std::vector<float> fourier = fourier_embedding(weights.fourier.get(), rows, columns);

    auto * patch_rows =
        static_cast<_Float16 *>(allocate_rpc_memory(static_cast<uint64_t>(patches) * rv::kPatchInputs * 2));
    const size_t feature_values = static_cast<size_t>(patches) * rv::kFeatureWidth;
    auto * features = keep ? static_cast<_Float16 *>(allocate_rpc_memory(feature_values * 2)) : nullptr;
    const size_t coarse_values = static_cast<size_t>(16) * patches * rv::kCoarseChannels;
    const size_t matched_values = static_cast<size_t>(2) * patches * rv::kMatchWidth;
    auto * coarse = static_cast<float *>(allocate_rpc_memory(coarse_values * 4));
    auto * matched = keep ? static_cast<_Float16 *>(allocate_rpc_memory(matched_values * 2)) : nullptr;
    // the fine maps of both images: the codes with the convolution's slack after them (its loads run past a row)
    const size_t pixels = static_cast<size_t>(bundle.height) * bundle.width;
    constexpr size_t kInputSlack = 64 << 10;
    auto * codes = static_cast<uint8_t *>(allocate_rpc_memory(pixels * rv::kImageChannels + kInputSlack));
    const size_t map_bytes =
        pixels * rv::kFineChannels[0] + pixels / 4 * rv::kFineChannels[1] + pixels / 16 * rv::kFineChannels[2];
    auto * maps = keep ? static_cast<uint8_t *>(allocate_rpc_memory(map_bytes)) : nullptr;
    auto * warp = static_cast<float *>(allocate_rpc_memory(pixels * 2 * 4));
    auto * confidence = static_cast<float *>(allocate_rpc_memory(pixels * 4 * 4));
    if (patch_rows == nullptr || coarse == nullptr || codes == nullptr || warp == nullptr || confidence == nullptr ||
        (keep && (features == nullptr || matched == nullptr || maps == nullptr))) {
        return 1;
    }

    for (int run = 0; run < repeat; run++) {
        const bool last = run == repeat - 1;
        if (repeat > 1) printf("run %d\n", run);
        for (int slot = 0; slot < rv::kImageSlots; slot++) {
            if (stopped_by_signal()) return 1;
            image_patches(bundle.images.get() + slot * image_bytes, bundle.height, bundle.width, patch_rows);
            int32_t s[feature_stat::kCount] = {};
            const double start = now_microseconds();
            const int error = benzene_romav2_features(
                session(), weights.features, rv::kFeatureReferences, reinterpret_cast<const uint16_t *>(patch_rows),
                patches * rv::kPatchInputs, dinov3_rope.data(), static_cast<int>(dinov3_rope.size()),
                static_cast<uint32_t>(rows), static_cast<uint32_t>(columns), static_cast<uint32_t>(slot),
                reinterpret_cast<uint16_t *>(features), keep ? static_cast<int>(feature_values) : 0, s,
                feature_stat::kCount);
            const double end = now_microseconds();
            if (!rpc_succeeded(error, "romav2_features (%d)", slot)) return 1;
            print_features(slot, s, end - start);
            if (last && keep &&
                !write_file(output, slot == 0 ? "features_a.f16" : "features_b.f16", features, feature_values * 2)) {
                return 1;
            }
        }

        int32_t s[match_stat::kCount] = {};
        const double start = now_microseconds();
        const int error = benzene_romav2_match(
            session(), weights.match, rv::kMatchReferences, matcher_rope.data(), static_cast<int>(matcher_rope.size()),
            fourier.data(), static_cast<int>(fourier.size()), coarse, static_cast<int>(coarse_values),
            reinterpret_cast<uint16_t *>(matched), keep ? static_cast<int>(matched_values) : 0, s, match_stat::kCount);
        const double end = now_microseconds();
        if (!rpc_succeeded(error, "romav2_match")) return 1;
        print_match(s, end - start);
        if (last && !write_file(output, "coarse.f32", coarse, coarse_values * 4)) return 1;
        if (last && keep && !write_file(output, "matched.f16", matched, matched_values * 2)) return 1;

        for (int slot = 0; slot < rv::kImageSlots; slot++) {
            if (stopped_by_signal()) return 1;
            image_codes(bundle.images.get() + slot * image_bytes, bundle.height, bundle.width, codes);
            int32_t f[fine_stat::kCount] = {};
            const double fine_start = now_microseconds();
            const int fine_error = benzene_romav2_fine(
                session(), weights.fine, rv::kFineReferences, codes, static_cast<int>(pixels) * rv::kImageChannels,
                static_cast<uint32_t>(bundle.height), static_cast<uint32_t>(bundle.width), static_cast<uint32_t>(slot),
                maps, keep ? static_cast<int>(map_bytes) : 0, f, fine_stat::kCount);
            const double fine_end = now_microseconds();
            if (!rpc_succeeded(fine_error, "romav2_fine (%d)", slot)) return 1;
            print_fine(slot, f, fine_end - fine_start);
            if (last && keep && !write_file(output, slot == 0 ? "maps_a.u8" : "maps_b.u8", maps, map_bytes)) return 1;
        }

        int32_t r[refine_stat::kCount] = {};
        const double refine_start = now_microseconds();
        const int refine_error =
            benzene_romav2_refine(session(), weights.refine, rv::kRefineReferences, warp, static_cast<int>(pixels) * 2,
                                  confidence, static_cast<int>(pixels) * 4, r, refine_stat::kCount);
        const double refine_end = now_microseconds();
        if (!rpc_succeeded(refine_error, "romav2_refine")) return 1;
        print_refine(r, refine_end - refine_start);
    }
    if (!write_file(output, "warp.f32", warp, pixels * 2 * 4)) return 1;
    if (!write_file(output, "confidence.f32", confidence, pixels * 4 * 4)) return 1;
    return 0;
}

}  // namespace benzene::host
