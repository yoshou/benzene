#include "host/vggt_network.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "host/camera_head.h"
#include "host/dinov2_inputs.h"
#include "host/dpt_head.h"
#include "host/fastrpc.h"
#include "host/timing.h"

namespace benzene::host {
namespace {

namespace block_part = protocol::vision_transformer::block_part;
namespace dpt_stat = protocol::dpt_head::stat;
namespace tail_part = protocol::vggt::tail_part;
namespace transformer_stat = protocol::vggt::transformer_stat;
using protocol::vggt::kHidden;
using protocol::vggt::kPatchSize;
using protocol::vggt::kSpecialTokens;
using protocol::vision_transformer::BlockKind;

constexpr int kDinov2Blocks = 24;
constexpr uint64_t kGroupBytes = 240ull << 20;  // blocks per rpcmem buffer: within one 256 MiB IOVA window
constexpr int kMaximumRanges = 8;

// The blocks in ranges of at most kGroupBytes, the tail with the last.
bool plan_blocks(const ModelTable & table, const char * model, VggtWeights * weights) {
    std::vector<WeightRange> & ranges = weights->ranges;
    for (int block = 0; block < kVggtBlocks; block++) {
        char name[48];
        snprintf(name, sizeof name, "vggt.blocks.%d", block);
        const TensorRecord * record = find_layer(table, name, block_part::kCount);
        if (record == nullptr) return false;
        if ((ranges.empty() || record->offset + record->bytes - ranges.back().offset > kGroupBytes) &&
            !add_range(model, record->offset, 0, kMaximumRanges, &ranges)) {
            return false;
        }
        WeightRange & group = ranges.back();
        group.bytes = record->offset + record->bytes - group.offset;

        int32_t * reference = weights->blocks + block * protocol::vggt::kBlockReferences;
        const BlockKind kind = block < kDinov2Blocks              ? BlockKind::kDinov2
                               : (block - kDinov2Blocks) % 2 != 0 ? BlockKind::kGlobal
                                                                  : BlockKind::kFrame;
        reference[0] = static_cast<int32_t>(ranges.size() - 1);
        reference[1] = static_cast<int32_t>(record->offset - group.offset);
        reference[2] = static_cast<int32_t>(kind);
        for (int i = 0; i < block_part::kCount; i++) reference[3 + i] = static_cast<int32_t>(record->parts[i]);
    }

    const TensorRecord * tail = find_layer(table, "vggt.tail", tail_part::kCount);
    if (tail == nullptr) return false;
    WeightRange & last_group = ranges.back();
    if (tail->offset < last_group.offset) {
        fprintf(stderr, "vggt.tail before the last blocks\n");
        return false;
    }
    last_group.bytes = tail->offset + tail->bytes - last_group.offset;
    weights->tail[0] = static_cast<int32_t>(ranges.size() - 1);
    weights->tail[1] = static_cast<int32_t>(tail->offset - last_group.offset);
    for (int i = 0; i < tail_part::kCount; i++) weights->tail[2 + i] = static_cast<int32_t>(tail->parts[i]);
    return true;
}

}  // namespace

bool read_vggt_bundle(const char * directory, VggtBundle * bundle) {
    const std::string meta_path = join_path(directory, "meta.txt");
    const File meta = open_file(meta_path.c_str(), "r");
    if (!meta || fscanf(meta.get(), "%d %d %d", &bundle->frames, &bundle->height, &bundle->width) != 3 ||
        bundle->frames < 1 || bundle->height % kPatchSize != 0 || bundle->width % kPatchSize != 0) {
        fprintf(stderr, "bad %s\n", meta_path.c_str());
        return false;
    }
    const std::string images_path = join_path(directory, "images.u8");
    size_t image_bytes = 0;
    bundle->images = load_file(images_path.c_str(), &image_bytes);
    if (!bundle->images || image_bytes != static_cast<size_t>(bundle->frames) * 3 * bundle->height * bundle->width) {
        fprintf(stderr, "bad %s\n", images_path.c_str());
        return false;
    }
    return true;
}

bool plan_vggt_weights(const ModelTable & table, const char * model, VggtWeights * weights) {
    return plan_blocks(table, model, weights) &&
           plan_camera_head(table, model, "vggt", kMaximumRanges, &weights->ranges, weights->camera);
}

bool plan_vggt_dpt_heads(const ModelTable & table, const char * model, const DptHeadTensors * heads, int count,
                         VggtWeights * weights) {
    return plan_dpt_heads(table, model, heads, count, kMaximumRanges, &weights->ranges);
}

bool load_vggt_weights(const char * model, const ModelTable & table, const VggtBundle & bundle, VggtWeights * weights,
                       _Float16 ** patches, std::vector<float> * grid_positions, float * special) {
    const double start = now_microseconds();
    std::vector<std::thread> loaders;
    std::vector<char> loaded(weights->ranges.size());
    for (size_t g = 0; g < weights->ranges.size(); g++) {
        loaders.emplace_back([&weights, &loaded, g] {
            loaded[g] = allocate_range(&weights->ranges[g]) && read_range(weights->ranges[g]);
        });
    }
    bool ready = dinov2_inputs(model, table, "vggt", bundle.images.get(), bundle.frames, bundle.height, bundle.width,
                               patches, grid_positions, special);
    for (std::thread & loader : loaders) loader.join();
    for (size_t g = 0; g < weights->ranges.size(); g++) {
        const WeightRange & range = weights->ranges[g];
        ready = ready && loaded[g] && map_into_slot(range.buffer, range.bytes, static_cast<int>(g));
    }
    if (!ready) return false;

    const WeightRange & first = weights->ranges.front();
    const WeightRange & last = weights->ranges.back();
    print_model_load(last.offset + last.bytes - first.offset, static_cast<int>(weights->ranges.size()),
                     now_microseconds() - start);
    return true;
}

bool run_vggt_transformer(const char * name, const VggtWeights & weights, const VggtBundle & bundle,
                          const _Float16 * patches, const std::vector<float> & grid_positions, const float * special,
                          _Float16 * kept, size_t kept_values) {
    const int patch_rows = bundle.height / kPatchSize;
    const int patch_columns = bundle.width / kPatchSize;
    const int tokens = bundle.frames * (kSpecialTokens + patch_rows * patch_columns);
    int32_t statistics[transformer_stat::kCount] = {};
    const double start = now_microseconds();
    const int error = benzene_vggt_transformer(
        session(), weights.blocks, kVggtBlocks * protocol::vggt::kBlockReferences, weights.tail,
        protocol::vggt::kTailReferences, reinterpret_cast<const uint16_t *>(patches),
        bundle.frames * patch_rows * patch_columns * protocol::vggt::kPatchInputs, grid_positions.data(),
        patch_rows * patch_columns * kHidden, special, kSpecialTokens * kHidden, static_cast<uint32_t>(bundle.frames),
        static_cast<uint32_t>(patch_rows), static_cast<uint32_t>(patch_columns), reinterpret_cast<uint16_t *>(kept),
        static_cast<int>(kept_values), statistics, transformer_stat::kCount);
    const double end = now_microseconds();
    if (!rpc_succeeded(error, "vggt_transformer")) return false;
    printf("%s %d frames %dx%d (%d tokens): transformer %.0f ms (call %.0f) | ", name, bundle.frames, bundle.height,
           bundle.width, tokens, statistics[transformer_stat::kTotalMicroseconds] / 1e3, (end - start) / 1e3);
    print_block_stages(statistics);
    printf(" | embedding %.1f dinov2 output %.1f kept outputs %.1f workspace %.1f\n",
           statistics[transformer_stat::kEmbeddingMicroseconds] / 1e3,
           statistics[transformer_stat::kDinov2OutputMicroseconds] / 1e3,
           statistics[transformer_stat::kKeptOutputsMicroseconds] / 1e3,
           statistics[transformer_stat::kWorkspaceMicroseconds] / 1e3);
    return true;
}

bool run_vggt_camera_head(const VggtWeights & weights, int frames, std::vector<float> * pose) {
    pose->assign(static_cast<size_t>(protocol::camera_head::kIterations) * frames * protocol::camera_head::kPoseValues,
                 0.0f);
    int32_t statistics[protocol::camera_head::stat::kCount] = {};
    const double start = now_microseconds();
    const int error =
        benzene_vggt_camera_head(session(), weights.camera, protocol::camera_head::kReferences, pose->data(),
                                 static_cast<int>(pose->size()), statistics, protocol::camera_head::stat::kCount);
    const double end = now_microseconds();
    if (!rpc_succeeded(error, "vggt_camera_head")) return false;
    print_camera_head(statistics, end - start);
    return true;
}

bool run_vggt_dpt_head(const char * head, const int32_t * references, int channels, const std::vector<float> & uv,
                       float * out, size_t values) {
    int32_t s[dpt_stat::kCount] = {};
    const double start = now_microseconds();
    const int error = benzene_vggt_dpt_head(session(), references, protocol::dpt_head::kPredictionReferences,
                                            static_cast<uint32_t>(channels), uv.data(), static_cast<int>(uv.size()),
                                            out, static_cast<int>(values), s, dpt_stat::kCount);
    const double end = now_microseconds();
    if (!rpc_succeeded(error, "vggt_dpt_head (%s)", head)) return false;
    print_dpt_head(head, s, end - start);
    return true;
}

}  // namespace benzene::host
