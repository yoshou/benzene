// benzene abot_recon: ABot-Recon over a stream of frames (python/benzene/models/abot_recon).
//
// Per frame the frame call (DINOv2 and the decoder), the camera head (the adjacent pose: every frame, in order) and
// the point head (the local point map and its confidence). The trajectory composes the adjacent poses as the
// checkout's AdjacentPoseHead does (fp32): frame f's camera-to-world pose is frame f - 1's times its adjacent pose,
// frame 0's the identity.
//
// The DSP's address space holds every weight and the KV caches (the global blocks' 11 frames) at once: buffers of at
// most kBufferBytes, each within a 256 MiB IOVA window.
//
// The bundle (python benzene.models.abot_recon.prepare_bundle): meta.txt "frames height width", images.f32 the frames'
// model input planes [frames][3][height][width] (the checkout's preprocessing, before ImageNet normalization).
// Outputs in out_dir: points.f32 [frames][height][width][3] (x z, y z, z), confidence.f32 [frames][height][width],
// poses.f32 [frames][4][4] (camera-to-world), relative.f32 [frames][4][4] (the adjacent poses), times.txt per frame
// "frame frame_ms camera_ms point_ms"; with --output decoder.f16 [frames][tokens][kOutputWidth] (the decoder's output).
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "host/command_line.h"
#include "host/commands.h"
#include "host/dinov2_inputs.h"
#include "host/fastrpc.h"
#include "host/files.h"
#include "host/model_file.h"
#include "host/timing.h"
#include "benzene/protocol.h"

namespace benzene::host {
namespace {

namespace ar = protocol::abot_recon;
namespace block_part = protocol::vision_transformer::block_part;
namespace frame_stat = protocol::abot_recon::frame_stat;
namespace head_stat = protocol::abot_recon::head_stat;

constexpr int kBlocks = 24 + ar::kLayers;        // 24 DINOv2 blocks, then the decoder blocks
constexpr uint64_t kBufferBytes = 248ull << 20;  // per rpcmem buffer: within one 256 MiB IOVA window
constexpr int kMaximumRanges = 10;
constexpr const char * kHeads[3] = {"abot_recon.point", "abot_recon.confidence", "abot_recon.camera"};

struct Weights {
    std::vector<WeightRange> ranges;
    int32_t blocks[kBlocks * ar::kBlockReferences];
    int32_t tail[ar::kTailReferences];
    int32_t heads[3][ar::kHeadReferences];  // point, confidence, camera decoders
    int32_t pose[ar::kCameraReferences];
};

// A layer blob's references {slot, offset in the slot's range, parts}.
void set_references(const TensorRecord & record, int slot, const WeightRange & range, int32_t * reference) {
    reference[0] = slot;
    reference[1] = static_cast<int32_t>(record.offset - range.offset);
    for (uint32_t i = 0; i < record.part_count; i++) reference[2 + i] = static_cast<int32_t>(record.parts[i]);
}

// Every blob in ranges of at most kBufferBytes, in model file order (as export_hexmodel writes them).
bool plan_weights(const ModelTable & table, const char * model, Weights * w) {
    std::vector<const TensorRecord *> records;
    std::vector<int32_t *> references;
    for (int block = 0; block < kBlocks; block++) {
        char name[48];
        snprintf(name, sizeof name, "abot_recon.blocks.%d", block);
        records.push_back(find_layer(table, name, block_part::kCount));
        references.push_back(w->blocks + block * ar::kBlockReferences);
    }
    records.push_back(find_layer(table, "abot_recon.tail", ar::tail_part::kCount));
    references.push_back(w->tail);
    for (int head = 0; head < 3; head++) {
        for (int block = 0; block < ar::kHeadBlocks; block++) {
            char name[48];
            snprintf(name, sizeof name, "%s.blocks.%d", kHeads[head], block);
            records.push_back(find_layer(table, name, block_part::kCount));
            references.push_back(w->heads[head] + block * ar::kBlockReferences);
        }
        records.push_back(find_layer(table, kHeads[head], ar::head_part::kCount));
        references.push_back(w->heads[head] + ar::kHeadBlocks * ar::kBlockReferences);
    }
    records.push_back(find_layer(table, "abot_recon.pose", ar::camera_part::kCount));
    references.push_back(w->pose);
    records.push_back(find_layer(table, "abot_recon.refiner", ar::refiner_part::kCount));
    references.push_back(w->pose + protocol::blob_references(ar::camera_part::kCount));
    records.push_back(find_layer(table, "abot_recon.temporal", ar::temporal_part::kCount));
    references.push_back(w->pose + protocol::blob_references(ar::camera_part::kCount) +
                         protocol::blob_references(ar::refiner_part::kCount));
    for (size_t i = 0; i < records.size(); i++) {
        if (records[i] == nullptr) return false;
        if (i > 0 && records[i]->offset < records[i - 1]->offset) {
            fprintf(stderr, "%s out of order\n", records[i]->name);
            return false;
        }
    }

    std::vector<WeightRange> & ranges = w->ranges;
    for (size_t i = 0; i < records.size(); i++) {
        const TensorRecord & record = *records[i];
        if ((ranges.empty() || record.offset + record.bytes - ranges.back().offset > kBufferBytes) &&
            !add_range(model, record.offset, 0, kMaximumRanges, &ranges)) {
            return false;
        }
        ranges.back().bytes = record.offset + record.bytes - ranges.back().offset;
        const int slot = static_cast<int>(ranges.size()) - 1;
        set_references(record, slot, ranges.back(), references[i]);
    }
    return true;
}

// The KV caches: kv_cache_bytes per global block, as many blocks per rpcmem buffer as kBufferBytes holds, mapped into
// the slots after the weights'.
struct KvCaches {
    uint64_t layer_bytes = 0;
    int per_buffer = 0;
    uint64_t buffer_bytes = 0;
    std::vector<uint8_t *> buffers;
    int32_t references[ar::kKvCacheReferences];
};

bool allocate_kv_caches(int frame_tiles, int first_slot, KvCaches * caches) {
    caches->layer_bytes = ar::kv_cache_bytes(frame_tiles);
    caches->per_buffer = static_cast<int>(kBufferBytes / caches->layer_bytes);
    if (caches->per_buffer < 1) {
        fprintf(stderr, "a KV cache of %llu bytes exceeds a buffer\n",
                static_cast<unsigned long long>(caches->layer_bytes));
        return false;
    }
    caches->buffer_bytes = caches->layer_bytes * caches->per_buffer;
    const int buffers = (ar::kKvCacheLayers + caches->per_buffer - 1) / caches->per_buffer;
    if (first_slot + buffers > protocol::kModelSlots) {
        fprintf(stderr, "%d KV cache buffers past the model slots\n", buffers);
        return false;
    }
    for (int b = 0; b < buffers; b++) {
        auto * buffer = static_cast<uint8_t *>(allocate_rpc_memory(caches->buffer_bytes));
        if (buffer == nullptr || !map_into_slot(buffer, caches->buffer_bytes, first_slot + b)) return false;
        caches->buffers.push_back(buffer);
    }
    for (int layer = 0; layer < ar::kKvCacheLayers; layer++) {
        caches->references[2 * layer] = first_slot + layer / caches->per_buffer;
        caches->references[2 * layer + 1] = static_cast<int32_t>(layer % caches->per_buffer * caches->layer_bytes);
    }
    return true;
}

struct Bundle {
    int frames = 0;
    int height = 0;
    int width = 0;
    MallocBuffer<float> images;
};

bool read_bundle(const char * directory, Bundle * bundle) {
    const std::string meta_path = join_path(directory, "meta.txt");
    const File meta = open_file(meta_path.c_str(), "r");
    if (!meta || fscanf(meta.get(), "%d %d %d", &bundle->frames, &bundle->height, &bundle->width) != 3 ||
        bundle->frames < 1 || bundle->height % ar::kPatchSize != 0 || bundle->width % ar::kPatchSize != 0) {
        fprintf(stderr, "bad %s\n", meta_path.c_str());
        return false;
    }
    const std::string images_path = join_path(directory, "images.f32");
    size_t image_bytes = 0;
    bundle->images = load_file<float>(images_path.c_str(), &image_bytes);
    if (!bundle->images ||
        image_bytes != static_cast<size_t>(bundle->frames) * 3 * bundle->height * bundle->width * sizeof(float)) {
        fprintf(stderr, "bad %s\n", images_path.c_str());
        return false;
    }
    return true;
}

// c = a b for 4 x 4 row-major matrices (fp32, the checkout's torch.matmul order of sums)
void multiply(const float * a, const float * b, float * c) {
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) sum += a[4 * i + k] * b[4 * k + j];
            c[4 * i + j] = sum;
        }
    }
}

void print_frame(int frame, const int32_t * s, double call_microseconds) {
    printf("frame %d: %.1f ms (call %.1f) | dinov2 %.1f ", frame, s[frame_stat::kTotalMicroseconds] / 1e3,
           call_microseconds / 1e3, s[frame_stat::kDinov2Microseconds] / 1e3);
    print_block_stages(s);
    printf(" kv cache %.1f\n", s[frame_stat::kKvCacheMicroseconds] / 1e3);
}

void print_head(const char * name, const int32_t * s, double call_microseconds) {
    printf("  %s head %.1f ms (call %.1f) | projections %.1f ", name, s[head_stat::kTotalMicroseconds] / 1e3,
           call_microseconds / 1e3, s[head_stat::kProjectionsMicroseconds] / 1e3);
    print_block_stages(s);
    printf(" prediction %.1f\n", s[head_stat::kPredictionMicroseconds] / 1e3);
}

}  // namespace

int run_abot_recon(int argc, char ** argv) {
    bool keep_output = false;
    const Option options[] = {{"--output", nullptr, &keep_output}};
    if (!parse_command_line(argc, argv, 3, options, 1, "model.hexmodel bundle_dir out_dir [--output]")) return 1;
    const char * model = argv[2];
    const char * output = argv[4];

    ModelTable table;
    if (!load_table_of_model(model, &table) || !make_directory(output)) return 1;
    Bundle bundle;
    if (!read_bundle(argv[3], &bundle)) return 1;
    const int S = bundle.frames;
    const int height = bundle.height;
    const int width = bundle.width;
    const int patch_rows = height / ar::kPatchSize;
    const int patch_columns = width / ar::kPatchSize;
    const int patches_per_frame = patch_rows * patch_columns;
    const int tokens = ar::kRegisterTokens + patches_per_frame;
    Weights w;
    if (!plan_weights(table, model, &w)) return 1;

    // the weights read on threads while DINOv2's inputs are made, then mapped
    const double load_start = now_microseconds();
    std::vector<std::thread> loaders;
    std::vector<char> loaded(w.ranges.size());
    for (size_t r = 0; r < w.ranges.size(); r++) {
        loaders.emplace_back([&w, &loaded, r] { loaded[r] = allocate_range(&w.ranges[r]) && read_range(w.ranges[r]); });
    }
    _Float16 * patches = nullptr;
    std::vector<float> positions;
    float special[ar::kDinov2SpecialTokens * ar::kHidden];
    bool ready =
        dinov2_inputs(model, table, "abot_recon", bundle.images.get(), S, height, width, &patches, &positions, special);
    for (std::thread & loader : loaders) loader.join();
    for (size_t r = 0; r < w.ranges.size(); r++) {
        ready = ready && loaded[r] && map_into_slot(w.ranges[r].buffer, w.ranges[r].bytes, static_cast<int>(r));
    }
    KvCaches caches;
    if (!ready || !allocate_kv_caches((tokens + 31) / 32, static_cast<int>(w.ranges.size()), &caches)) return 1;
    print_model_load(w.ranges.back().offset + w.ranges.back().bytes - w.ranges.front().offset,
                     static_cast<int>(w.ranges.size()), now_microseconds() - load_start);
    printf("KV caches: %zu buffers of %.0f MiB\n", caches.buffers.size(), caches.buffer_bytes / 1048576.0);

    if (!rpc_succeeded(benzene_abot_recon_stream(session(), static_cast<uint32_t>(patch_rows),
                                                 static_cast<uint32_t>(patch_columns)),
                       "abot_recon_stream")) {
        return 1;
    }
    const size_t pixels = static_cast<size_t>(height) * width;
    std::vector<float> points(static_cast<size_t>(S) * pixels * ar::kPointChannels);
    std::vector<float> confidence(static_cast<size_t>(S) * pixels);
    std::vector<float> poses(static_cast<size_t>(S) * 16);
    std::vector<float> relative(static_cast<size_t>(S) * 16);
    std::string times;
    const size_t output_values = static_cast<size_t>(tokens) * ar::kOutputWidth;
    std::vector<_Float16> decoder_output(keep_output ? static_cast<size_t>(S) * output_values : 0);

    for (int f = 0; f < S; f++) {
        int32_t s[frame_stat::kCount] = {};
        double call_start = now_microseconds();
        int error = benzene_abot_recon_frame(
            session(), w.blocks, kBlocks * ar::kBlockReferences, w.tail, ar::kTailReferences, caches.references,
            ar::kKvCacheReferences,
            reinterpret_cast<const uint16_t *>(patches) + static_cast<size_t>(f) * patches_per_frame * ar::kPatchInputs,
            patches_per_frame * ar::kPatchInputs, positions.data(), static_cast<int>(positions.size()), special,
            ar::kDinov2SpecialTokens * ar::kHidden,
            keep_output ? reinterpret_cast<uint16_t *>(decoder_output.data() + f * output_values) : nullptr,
            keep_output ? static_cast<int>(output_values) : 0, s, frame_stat::kCount);
        const double frame_microseconds = now_microseconds() - call_start;
        if (!rpc_succeeded(error, "abot_recon_frame (frame %d)", f)) return 1;
        print_frame(f, s, frame_microseconds);

        float pose[ar::kPoseValues];
        int32_t camera_statistics[head_stat::kCount] = {};
        call_start = now_microseconds();
        error =
            benzene_abot_recon_camera_head(session(), w.heads[2], ar::kHeadReferences, w.pose, ar::kCameraReferences,
                                           pose, ar::kPoseValues, camera_statistics, head_stat::kCount);
        if (!rpc_succeeded(error, "abot_recon_camera_head (frame %d)", f)) return 1;
        print_head("camera", camera_statistics, now_microseconds() - call_start);
        float * adjacent = relative.data() + static_cast<size_t>(f) * 16;
        memcpy(adjacent, pose, sizeof(pose));
        adjacent[12] = adjacent[13] = adjacent[14] = 0.0f;
        adjacent[15] = 1.0f;
        float * world = poses.data() + static_cast<size_t>(f) * 16;
        if (f == 0) {
            memcpy(world, adjacent, 16 * sizeof(float));
        } else {
            multiply(world - 16, adjacent, world);
        }

        int32_t point_statistics[head_stat::kCount] = {};
        call_start = now_microseconds();
        error = benzene_abot_recon_point_head(
            session(), w.heads[0], ar::kHeadReferences, w.heads[1], ar::kHeadReferences,
            points.data() + static_cast<size_t>(f) * pixels * ar::kPointChannels,
            static_cast<int>(pixels * ar::kPointChannels), confidence.data() + static_cast<size_t>(f) * pixels,
            static_cast<int>(pixels), point_statistics, head_stat::kCount);
        if (!rpc_succeeded(error, "abot_recon_point_head (frame %d)", f)) return 1;
        print_head("point", point_statistics, now_microseconds() - call_start);

        char line[96];
        snprintf(line, sizeof line, "%d %.3f %.3f %.3f\n", f, s[frame_stat::kTotalMicroseconds] / 1e3,
                 camera_statistics[head_stat::kTotalMicroseconds] / 1e3,
                 point_statistics[head_stat::kTotalMicroseconds] / 1e3);
        times += line;
        if (stopped_by_signal()) return 1;
    }

    const bool written = write_file(output, "points.f32", points.data(), points.size() * 4) &&
                         write_file(output, "confidence.f32", confidence.data(), confidence.size() * 4) &&
                         write_file(output, "poses.f32", poses.data(), poses.size() * 4) &&
                         write_file(output, "relative.f32", relative.data(), relative.size() * 4) &&
                         write_file(output, "times.txt", times.data(), times.size()) &&
                         (!keep_output || write_file(output, "decoder.f16", decoder_output.data(),
                                                     decoder_output.size() * sizeof(_Float16)));
    return written ? 0 : 1;
}

}  // namespace benzene::host
