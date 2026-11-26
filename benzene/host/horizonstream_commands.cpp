// benzene horizonstream: HorizonStream over a stream of frames (python/benzene/models/horizonstream).
//
// The checkout's schedule (runner.chunk_schedule): the first chunk of kWindow frames (or all of a shorter stream) in
// one frames call, then chunks of `--sliding` frames (at most the temporal RoPE period; 21, the reported inference's),
// their frames one call each; after every frames call the camera and depth heads, after a chunk's last frame its metric
// scale.
//
// The DSP's address space holds the aggregator's weights and the KV caches together (12 buffers within 256 MiB IOVA
// windows), not the heads' weights as well: those two buffers are mapped for the head calls in place of the last two
// KV cache buffers (the caches keep their contents in their rpcmem buffers; a frames call finds them anew).
//
// Outputs in out_dir: depth.f32 [frames][height][width][2] (the depth times its chunk's metric scale, the confidence),
// cam.f32 [frames][window][9] (window: the first chunk's frames; the camera head's last iteration, translations times
// the metric scale), scale.f32 [frames] (the frame's chunk's metric scale), times.txt per frames call
// "first_frame frames total_ms"; with --tokens inter.f16 [kKeptOutputs][frames][1 + patches][kKeptOutputWidth] (the
// kept outputs: frame | global blocks 4, 11, 17, 23 of the readout and patch tokens).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "host/camera_head.h"
#include "host/command_line.h"
#include "host/commands.h"
#include "host/dinov2_inputs.h"
#include "host/dpt_head.h"
#include "host/fastrpc.h"
#include "host/files.h"
#include "host/model_file.h"
#include "host/timing.h"
#include "host/vggt_network.h"
#include "benzene/protocol.h"

namespace benzene::host {
namespace {

namespace hs = protocol::horizonstream;
namespace frames_stat = protocol::horizonstream::frames_stat;
namespace kda_part = protocol::horizonstream::kda_part;
namespace tail_part = protocol::horizonstream::tail_part;
namespace metric_part = protocol::horizonstream::metric_part;
namespace block_part = protocol::horizonstream::block_part;

constexpr int kBlocks = 24 + 2 * hs::kLayers;    // 24 DINOv2 blocks, then the frame / global pairs
constexpr uint64_t kBufferBytes = 248ull << 20;  // per rpcmem buffer: within one 256 MiB IOVA window
constexpr int kMaximumRanges = 8;
constexpr int kPoseValues = protocol::camera_head::kPoseValues;
constexpr int kIterations = protocol::camera_head::kIterations;

struct Weights {
    std::vector<WeightRange> ranges;  // the aggregator's, then the camera head's, then the depth and metric heads'
    int aggregator_ranges = 0;
    int32_t blocks[kBlocks * hs::kBlockReferences];
    int32_t kda[hs::kKeptOutputs * hs::kKdaReferences];
    int32_t tail[hs::kTailReferences];
    int32_t camera[protocol::camera_head::kReferences];
    int32_t dpt[protocol::dpt_head::kPredictionReferences];
    int32_t metric[hs::kMetricReferences];
};

// A layer blob's references {slot, offset in the slot's range, parts}.
void set_references(const TensorRecord & record, int slot, const WeightRange & range, int32_t * reference) {
    reference[0] = slot;
    reference[1] = static_cast<int32_t>(record.offset - range.offset);
    for (uint32_t i = 0; i < record.part_count; i++) reference[2 + i] = static_cast<int32_t>(record.parts[i]);
}

// The blocks, the KDA blocks and the tail in ranges of at most kBufferBytes, in model file order.
bool plan_aggregator(const ModelTable & table, const char * model, Weights * w) {
    std::vector<const TensorRecord *> records;
    for (int block = 0; block < kBlocks; block++) {
        char name[48];
        snprintf(name, sizeof name, "horizonstream.blocks.%d", block);
        records.push_back(find_layer(table, name, block_part::kCount));
    }
    for (int k = 0; k < hs::kKeptOutputs; k++) {
        char name[48];
        snprintf(name, sizeof name, "horizonstream.kda.%d", k);
        records.push_back(find_layer(table, name, kda_part::kCount));
    }
    records.push_back(find_layer(table, "horizonstream.tail", tail_part::kCount));
    for (size_t i = 0; i < records.size(); i++) {
        if (records[i] == nullptr) return false;
        if (i > 0 && records[i]->offset < records[i - 1]->offset) {
            fprintf(stderr, "%s out of order\n", records[i]->name);
            return false;
        }
    }

    std::vector<WeightRange> & ranges = w->ranges;
    std::vector<int> slots;
    for (const TensorRecord * record : records) {
        if ((ranges.empty() || record->offset + record->bytes - ranges.back().offset > kBufferBytes) &&
            !add_range(model, record->offset, 0, kMaximumRanges, &ranges)) {
            return false;
        }
        ranges.back().bytes = record->offset + record->bytes - ranges.back().offset;
        slots.push_back(static_cast<int>(ranges.size()) - 1);
    }
    for (int block = 0; block < kBlocks; block++) {
        const auto index = static_cast<size_t>(block);
        set_references(*records[index], slots[index], ranges[slots[index]], w->blocks + block * hs::kBlockReferences);
    }
    for (int k = 0; k < hs::kKeptOutputs; k++) {
        const size_t index = static_cast<size_t>(kBlocks + k);
        set_references(*records[index], slots[index], ranges[slots[index]], w->kda + k * hs::kKdaReferences);
    }
    set_references(*records.back(), slots.back(), ranges[slots.back()], w->tail);
    w->aggregator_ranges = static_cast<int>(ranges.size());
    return true;
}

// The camera head in a range, then the depth head with the metric head (after it in the file) in another.
bool plan_heads(const ModelTable & table, const char * model, Weights * w) {
    if (!plan_camera_head(table, model, "horizonstream", kMaximumRanges, &w->ranges, w->camera)) return false;
    const DptHeadTensors depth{"horizonstream.dpt", "misc", protocol::dpt_head::prediction_part::kCount, w->dpt};
    if (!plan_dpt_heads(table, model, &depth, 1, kMaximumRanges, &w->ranges)) return false;
    const TensorRecord * metric = find_layer(table, "horizonstream.metric", metric_part::kCount);
    if (metric == nullptr) return false;
    WeightRange & range = w->ranges.back();
    if (metric->offset < range.offset) {
        fprintf(stderr, "horizonstream.metric before the depth head\n");
        return false;
    }
    range.bytes = std::max(range.bytes, metric->offset + metric->bytes - range.offset);
    set_references(*metric, static_cast<int>(w->ranges.size()) - 1, range, w->metric);
    return true;
}

// The KV caches: kv_cache_bytes per layer, as many layers per rpcmem buffer as kBufferBytes holds.
struct KvCaches {
    uint64_t layer_bytes = 0;
    int per_buffer = 0;
    uint64_t buffer_bytes = 0;
    int first_slot = 0;
    std::vector<uint8_t *> buffers;
    int32_t references[hs::kKvCacheReferences];
};

bool plan_kv_caches(int patch_tiles, KvCaches * caches) {
    caches->layer_bytes = protocol::horizonstream::kv_cache_bytes(patch_tiles);
    caches->per_buffer = static_cast<int>(kBufferBytes / caches->layer_bytes);
    if (caches->per_buffer < 1) {
        fprintf(stderr, "a KV cache of %llu bytes exceeds a buffer\n",
                static_cast<unsigned long long>(caches->layer_bytes));
        return false;
    }
    caches->buffer_bytes = caches->layer_bytes * caches->per_buffer;
    return true;
}

// The buffers mapped into slots first_slot on, and the frames calls' references.
bool allocate_kv_caches(int first_slot, KvCaches * caches) {
    const int buffers = (hs::kKvCacheLayers + caches->per_buffer - 1) / caches->per_buffer;
    caches->first_slot = first_slot;
    if (first_slot + buffers > protocol::kModelSlots) {
        fprintf(stderr, "%d KV cache buffers past the model slots\n", buffers);
        return false;
    }
    for (int b = 0; b < buffers; b++) {
        auto * buffer = static_cast<uint8_t *>(allocate_rpc_memory(caches->buffer_bytes));
        if (buffer == nullptr || !map_into_slot(buffer, caches->buffer_bytes, first_slot + b)) return false;
        caches->buffers.push_back(buffer);
    }
    for (int layer = 0; layer < hs::kKvCacheLayers; layer++) {
        caches->references[2 * layer] = first_slot + layer / caches->per_buffer;
        caches->references[2 * layer + 1] = static_cast<int32_t>(layer % caches->per_buffer * caches->layer_bytes);
    }
    return true;
}

// A head range's buffer: at least a KV cache buffer's bytes, so that a swap exchanges equal IOVA windows (in the room
// a smaller buffer's window left, the DSP heap could grow, and the KV cache buffer would not map back).
uint64_t head_buffer_bytes(const WeightRange & range, const KvCaches & caches) {
    return std::max(range.bytes, caches.buffer_bytes);
}

// The heads' buffers into the DSP in place of the last KV cache buffers (heads true), or back.
bool swap_heads(const Weights & w, const KvCaches & caches, bool heads) {
    const int head_ranges = static_cast<int>(w.ranges.size()) - w.aggregator_ranges;
    const int kv_buffers = static_cast<int>(caches.buffers.size());
    for (int i = 0; i < head_ranges; i++) {
        const int b = kv_buffers - head_ranges + i;
        const WeightRange & range = w.ranges[static_cast<size_t>(w.aggregator_ranges + i)];
        const uint64_t range_bytes = head_buffer_bytes(range, caches);
        const bool done =
            heads
                ? unmap_slot(caches.buffers[static_cast<size_t>(b)], caches.buffer_bytes, caches.first_slot + b) &&
                      map_into_slot(range.buffer, range_bytes, w.aggregator_ranges + i)
                : unmap_slot(range.buffer, range_bytes, w.aggregator_ranges + i) &&
                      map_into_slot(caches.buffers[static_cast<size_t>(b)], caches.buffer_bytes, caches.first_slot + b);
        if (!done) return false;
    }
    return true;
}

// [start, end) of every chunk (runner.chunk_schedule).
std::vector<std::pair<int, int>> chunk_schedule(int frames, int sliding) {
    std::vector<std::pair<int, int>> chunks;
    if (frames <= hs::kWindow) return {{0, frames}};
    chunks.push_back({0, hs::kWindow});
    while (chunks.back().second < frames) {
        const int start = chunks.back().second;
        chunks.push_back({start, std::min(start + sliding, frames)});
    }
    return chunks;
}

void print_frames(int first, int frames, const int32_t * s, double call_microseconds) {
    printf("frames %d..%d: %.1f ms (call %.1f) | dinov2 %.1f ", first, first + frames - 1,
           s[frames_stat::kTotalMicroseconds] / 1e3, call_microseconds / 1e3,
           s[frames_stat::kDinov2Microseconds] / 1e3);
    print_block_stages(s);
    printf(" gate %.1f kv cache %.1f kda %.1f kept %.1f workspace %.1f\n", s[frames_stat::kGateMicroseconds] / 1e3,
           s[frames_stat::kKvCacheMicroseconds] / 1e3, s[frames_stat::kKdaMicroseconds] / 1e3,
           s[frames_stat::kKeptOutputsMicroseconds] / 1e3, s[frames_stat::kWorkspaceMicroseconds] / 1e3);
}

}  // namespace

int run_horizonstream(int argc, char ** argv) {
    const char * sliding_text = nullptr;
    bool keep_tokens = false;
    const Option options[] = {{"--sliding", &sliding_text}, {"--tokens", nullptr, &keep_tokens}};
    if (!parse_command_line(argc, argv, 3, options, 2, "model.hexmodel bundle_dir out_dir [--sliding N] [--tokens]")) {
        return 1;
    }
    int sliding = hs::kTemporalPeriod;
    if (sliding_text != nullptr && !parse_integer(sliding_text, "--sliding", 1, hs::kTemporalPeriod, &sliding)) {
        return 1;
    }
    const char * model = argv[2];
    const char * output = argv[4];

    ModelTable table;
    if (!load_table_of_model(model, &table) || !make_directory(output)) return 1;
    VggtBundle bundle;
    if (!read_vggt_bundle(argv[3], &bundle)) return 1;
    const int S = bundle.frames;
    const int window = std::min(S, hs::kWindow);
    const int height = bundle.height;
    const int width = bundle.width;
    const int patch_rows = height / hs::kPatchSize;
    const int patch_columns = width / hs::kPatchSize;
    const int patch_tiles = (1 + patch_rows * patch_columns + 31) / 32;
    Weights w;
    KvCaches caches;
    if (!plan_aggregator(table, model, &w) || !plan_heads(table, model, &w) || !plan_kv_caches(patch_tiles, &caches)) {
        return 1;
    }

    // the weights read on threads while DINOv2's inputs are made; the aggregator's mapped, the heads' kept for swaps
    const double load_start = now_microseconds();
    std::vector<std::thread> loaders;
    std::vector<char> loaded(w.ranges.size());
    for (size_t r = 0; r < w.ranges.size(); r++) {
        loaders.emplace_back([&w, &caches, &loaded, r] {
            WeightRange & range = w.ranges[r];
            if (static_cast<int>(r) < w.aggregator_ranges) {
                loaded[r] = allocate_range(&range) && read_range(range);
            } else {
                range.buffer = static_cast<uint8_t *>(allocate_rpc_memory(head_buffer_bytes(range, caches)));
                loaded[r] = range.buffer != nullptr && read_range(range);
            }
        });
    }
    _Float16 * patches = nullptr;
    std::vector<float> positions;
    float special[hs::kDinov2SpecialTokens * hs::kHidden];
    bool ready = dinov2_inputs(model, table, "horizonstream", bundle.images.get(), S, height, width, &patches,
                               &positions, special);
    for (std::thread & loader : loaders) loader.join();
    for (int r = 0; r < w.aggregator_ranges; r++) {
        ready = ready && loaded[r] && map_into_slot(w.ranges[r].buffer, w.ranges[r].bytes, r);
    }
    for (size_t r = w.aggregator_ranges; r < w.ranges.size(); r++) ready = ready && loaded[r];
    if (!ready || !allocate_kv_caches(static_cast<int>(w.ranges.size()), &caches)) return 1;
    print_model_load(w.ranges.back().offset + w.ranges.back().bytes - w.ranges.front().offset,
                     static_cast<int>(w.ranges.size()), now_microseconds() - load_start);
    printf("KV caches: %zu buffers of %.0f MiB\n", caches.buffers.size(), caches.buffer_bytes / 1048576.0);

    if (!rpc_succeeded(benzene_horizonstream_stream(session(), static_cast<uint32_t>(patch_rows),
                                                    static_cast<uint32_t>(patch_columns)),
                       "horizonstream_stream")) {
        return 1;
    }
    const std::vector<float> uv = dpt_uv_tables(patch_rows, patch_columns, height, width);
    const size_t pixels = static_cast<size_t>(height) * width;
    std::vector<float> depth(static_cast<size_t>(S) * pixels * 2);
    std::vector<float> cameras(static_cast<size_t>(S) * window * kPoseValues);
    std::vector<float> scales(static_cast<size_t>(S));
    std::string times;
    const int patches_per_frame = patch_rows * patch_columns;
    // the kept outputs: a frames call's [kKeptOutputs][frames][1 + patches][width], the stream's [..][S][..][..]
    const size_t frame_kept = static_cast<size_t>(1 + patches_per_frame) * hs::kKeptOutputWidth;
    _Float16 * call_kept = nullptr;
    std::vector<_Float16> kept;
    if (keep_tokens) {
        const uint64_t call_kept_bytes = hs::kKeptOutputs * hs::kMaximumFrames * frame_kept * sizeof(_Float16);
        call_kept = static_cast<_Float16 *>(allocate_rpc_memory(call_kept_bytes));
        if (call_kept == nullptr || !keep_mapped(reinterpret_cast<uint8_t *>(call_kept), call_kept_bytes)) return 1;
        kept.resize(hs::kKeptOutputs * static_cast<size_t>(S) * frame_kept);
    }

    const std::vector<std::pair<int, int>> chunks = chunk_schedule(S, sliding);
    for (size_t chunk = 0; chunk < chunks.size(); chunk++) {
        const auto [start, end] = chunks[chunk];
        const int chunk_frames = end - start;
        const bool first_chunk = chunk == 0;
        const int rope_start = static_cast<int>(chunk) * chunk_frames % hs::kTemporalPeriod;
        for (int first = start; first < end; first += first_chunk ? chunk_frames : 1) {
            const int frames = first_chunk ? chunk_frames : 1;
            int32_t s[frames_stat::kCount] = {};
            double call_start = now_microseconds();
            int error = benzene_horizonstream_frames(
                session(), w.blocks, kBlocks * hs::kBlockReferences, w.kda, hs::kKeptOutputs * hs::kKdaReferences,
                w.tail, hs::kTailReferences, caches.references, hs::kKvCacheReferences,
                reinterpret_cast<const uint16_t *>(patches) +
                    static_cast<size_t>(first) * patches_per_frame * hs::kPatchInputs,
                frames * patches_per_frame * hs::kPatchInputs, positions.data(), static_cast<int>(positions.size()),
                special, hs::kDinov2SpecialTokens * hs::kHidden, static_cast<uint32_t>(frames), first_chunk ? 1u : 0u,
                static_cast<uint32_t>(first - start), static_cast<uint32_t>(rope_start),
                reinterpret_cast<uint16_t *>(call_kept),
                keep_tokens ? static_cast<int>(hs::kKeptOutputs * frames * frame_kept) : 0, s, frames_stat::kCount);
            const double call_end = now_microseconds();
            if (!rpc_succeeded(error, "horizonstream_frames (frame %d)", first)) return 1;
            for (int k = 0; keep_tokens && k < hs::kKeptOutputs; k++) {
                memcpy(kept.data() + (static_cast<size_t>(k) * S + first) * frame_kept,
                       call_kept + static_cast<size_t>(k) * frames * frame_kept,
                       frames * frame_kept * sizeof(_Float16));
            }
            print_frames(first, frames, s, call_end - call_start);
            char line[96];
            snprintf(line, sizeof line, "%d %d %.3f\n", first, frames, s[frames_stat::kTotalMicroseconds] / 1e3);
            times += line;

            if (!swap_heads(w, caches, true)) return 1;
            std::vector<float> pose(static_cast<size_t>(kIterations) * frames * window * kPoseValues);
            int32_t camera_statistics[protocol::camera_head::stat::kCount] = {};
            call_start = now_microseconds();
            error = benzene_horizonstream_camera_head(session(), w.camera, protocol::camera_head::kReferences,
                                                      pose.data(), static_cast<int>(pose.size()), camera_statistics,
                                                      protocol::camera_head::stat::kCount);
            if (!rpc_succeeded(error, "horizonstream_camera_head")) return 1;
            print_camera_head(camera_statistics, now_microseconds() - call_start);
            memcpy(cameras.data() + static_cast<size_t>(first) * window * kPoseValues,
                   pose.data() + static_cast<size_t>(kIterations - 1) * frames * window * kPoseValues,
                   sizeof(float) * frames * window * kPoseValues);

            int32_t dpt_statistics[protocol::dpt_head::stat::kCount] = {};
            call_start = now_microseconds();
            error = benzene_horizonstream_dpt_head(
                session(), w.dpt, protocol::dpt_head::kPredictionReferences, uv.data(), static_cast<int>(uv.size()),
                depth.data() + static_cast<size_t>(first) * pixels * 2, static_cast<int>(frames * pixels * 2),
                dpt_statistics, protocol::dpt_head::stat::kCount);
            if (!rpc_succeeded(error, "horizonstream_dpt_head")) return 1;
            print_dpt_head("depth", dpt_statistics, now_microseconds() - call_start);

            if (first + frames == end) {
                float scale = 0.0f;
                int32_t metric_statistics[hs::metric_stat::kCount] = {};
                error = benzene_horizonstream_metric_scale(session(), w.metric, hs::kMetricReferences, &scale,
                                                           metric_statistics, hs::metric_stat::kCount);
                if (!rpc_succeeded(error, "horizonstream_metric_scale")) return 1;
                printf("chunk %zu: frames %d..%d, metric scale %.4f\n", chunk, start, end - 1, scale);
                for (int f = start; f < end; f++) scales[static_cast<size_t>(f)] = scale;
            }
            if (!swap_heads(w, caches, false) || stopped_by_signal()) return 1;
        }
    }

    // the depths and translations times their chunk's metric scale
    for (int f = 0; f < S; f++) {
        const float scale = scales[static_cast<size_t>(f)];
        float * d = depth.data() + static_cast<size_t>(f) * pixels * 2;
        for (size_t p = 0; p < pixels; p++) d[2 * p] *= scale;
        float * c = cameras.data() + static_cast<size_t>(f) * window * kPoseValues;
        for (int slot = 0; slot < window; slot++) {
            for (int i = 0; i < 3; i++) c[slot * kPoseValues + i] *= scale;
        }
    }
    const bool written = write_file(output, "depth.f32", depth.data(), depth.size() * 4) &&
                         write_file(output, "cam.f32", cameras.data(), cameras.size() * 4) &&
                         write_file(output, "scale.f32", scales.data(), scales.size() * 4) &&
                         write_file(output, "times.txt", times.data(), times.size()) &&
                         (!keep_tokens || write_file(output, "inter.f16", kept.data(), kept.size() * sizeof(_Float16)));
    return written ? 0 : 1;
}

}  // namespace benzene::host
