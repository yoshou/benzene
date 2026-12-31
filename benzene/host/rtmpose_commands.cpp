#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "host/command_line.h"
#include "host/commands.h"
#include "host/fastrpc.h"
#include "host/files.h"
#include "host/model_file.h"
#include "host/timing.h"
#include "benzene/protocol.h"

namespace benzene::host {
namespace {

namespace rtp = protocol::rtmpose;
namespace cproto = protocol::cspnext;

constexpr int kMaximumRanges = 8;

struct Weights {
    std::vector<WeightRange> ranges;
    int32_t refs[rtp::kReferences] = {};
};

bool blob_reference(const ModelTable & table, const char * name, int parts, std::vector<WeightRange> * ranges,
                    int32_t * reference) {
    const TensorRecord * record = find_layer(table, name, parts);
    if (record == nullptr) return false;
    WeightRange & range = ranges->back();
    if (record->offset < range.offset) {
        fprintf(stderr, "%s before its range\n", name);
        return false;
    }
    if (record->offset + record->bytes > range.offset + range.bytes) {
        range.bytes = record->offset + record->bytes - range.offset;
    }
    reference[0] = static_cast<int32_t>(ranges->size() - 1);
    reference[1] = static_cast<int32_t>(record->offset - range.offset);
    for (int i = 0; i < parts; i++) reference[2 + i] = static_cast<int32_t>(record->parts[i]);
    return true;
}

bool plan_weights(const ModelTable & table, const char * model, Weights * w) {
    auto & ranges = w->ranges;
    const TensorRecord * first = find_layer(table, "rtp.conv.0", cproto::sat_conv_part::kCount);
    if (first == nullptr || !add_range(model, first->offset, 0, kMaximumRanges, &ranges)) return false;

    int32_t * at = w->refs;
    char name[48];
    for (int i = 0; i < rtp::kSatConvs; i++) {
        snprintf(name, sizeof name, "rtp.conv.%d", i);
        if (!blob_reference(table, name, cproto::sat_conv_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::sat_conv_part::kCount);
    }
    for (int i = 0; i < rtp::kDwConvs; i++) {
        snprintf(name, sizeof name, "rtp.dw.%d", i);
        if (!blob_reference(table, name, cproto::dw5x5_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::dw5x5_part::kCount);
    }
    for (int i = 0; i < rtp::kResAdds; i++) {
        snprintf(name, sizeof name, "rtp.add.%d", i);
        if (!blob_reference(table, name, cproto::add_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::add_part::kCount);
    }
    for (int i = 0; i < rtp::kChannelAttns; i++) {
        snprintf(name, sizeof name, "rtp.ca.%d", i);
        if (!blob_reference(table, name, cproto::ca_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::ca_part::kCount);
    }
    if (!blob_reference(table, "rtp.head.final", rtp::final_conv_part::kCount, &ranges, at)) return false;
    at += protocol::blob_references(rtp::final_conv_part::kCount);
    for (int i = 0; i < rtp::kHeadLinears; i++) {
        snprintf(name, sizeof name, "rtp.head.lin.%d", i);
        if (!blob_reference(table, name, rtp::w8a8_linear_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(rtp::w8a8_linear_part::kCount);
    }
    if (!blob_reference(table, "rtp.head.meta", rtp::head_meta_part::kCount, &ranges, at)) return false;
    return true;
}

}  // namespace

int run_rtmpose(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s rtmpose <model.hexmodel> <inputs.bin> <outputs.bin> [--batch B] [--repeat R]\n",
                argv[0]);
        return 1;
    }
    const char * model_path = argv[2];
    const char * inputs_path = argv[3];
    const char * outputs_path = argv[4];
    int batch_size = 1;
    int repeat = 1;
    for (int i = 5; i < argc; i++) {
        if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            batch_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--repeat") == 0 && i + 1 < argc) {
            repeat = atoi(argv[++i]);
        } else {
            fprintf(stderr, "unknown option: %s\n", argv[i]);
            return 1;
        }
    }
    if (batch_size < 1 || batch_size > rtp::kMaxBatch || repeat < 1) {
        fprintf(stderr, "invalid --batch (%d, max %d) or --repeat (%d)\n", batch_size, rtp::kMaxBatch, repeat);
        return 1;
    }

    ModelTable table;
    if (!load_table_of_model(model_path, &table)) return 1;
    Weights weights;
    if (!plan_weights(table, model_path, &weights)) return 1;
    const double load_start = now_microseconds();
    if (!load_ranges(weights.ranges.data(), static_cast<int>(weights.ranges.size()), 0)) return 1;
    uint64_t total_model_bytes = 0;
    for (const auto & r : weights.ranges) total_model_bytes += r.bytes;
    print_model_load(total_model_bytes, static_cast<int>(weights.ranges.size()), now_microseconds() - load_start);

    size_t input_bytes = 0;
    auto * rpc_images = static_cast<uint8_t *>(load_file_into_rpc_memory(inputs_path, &input_bytes));
    MallocBuffer<uint8_t> fallback_images;
    const uint8_t * images_base = rpc_images;
    if (images_base == nullptr) {
        fallback_images = load_file<uint8_t>(inputs_path, &input_bytes);
        images_base = fallback_images.get();
    }
    if (images_base == nullptr || input_bytes == 0 || (input_bytes % static_cast<size_t>(rtp::kImageBytes)) != 0) {
        fprintf(stderr, "inputs size %zu not a non-zero multiple of %d\n", input_bytes, rtp::kImageBytes);
        return 1;
    }
    const int total_images = static_cast<int>(input_bytes / static_cast<size_t>(rtp::kImageBytes));
    constexpr int kSimXPerImg = rtp::kKeypoints * rtp::kSimccX;
    constexpr int kSimYPerImg = rtp::kKeypoints * rtp::kSimccY;

    const size_t x_total = static_cast<size_t>(total_images) * kSimXPerImg;
    const size_t y_total = static_cast<size_t>(total_images) * kSimYPerImg;
    auto * rpc_x = static_cast<float *>(allocate_rpc_memory(x_total * sizeof(float)));
    auto * rpc_y = static_cast<float *>(allocate_rpc_memory(y_total * sizeof(float)));
    std::vector<float> fallback_x, fallback_y;
    float * all_x = rpc_x;
    float * all_y = rpc_y;
    if (all_x == nullptr) {
        fallback_x.resize(x_total);
        all_x = fallback_x.data();
    }
    if (all_y == nullptr) {
        fallback_y.resize(y_total);
        all_y = fallback_y.data();
    }
    std::vector<double> per_img_ms;
    std::vector<double> per_call_ms;

    for (int rep = 0; rep < repeat; rep++) {
        for (int start = 0; start < total_images; start += batch_size) {
            const int cur_b = std::min(batch_size, total_images - start);
            const uint8_t * img_ptr = images_base + static_cast<size_t>(start) * rtp::kImageBytes;
            float * x_ptr = all_x + static_cast<size_t>(start) * kSimXPerImg;
            float * y_ptr = all_y + static_cast<size_t>(start) * kSimYPerImg;

            const double t0 = now_microseconds();
            const AEEResult rc = benzene_rtmpose(
                session(), weights.refs, rtp::kReferences, img_ptr, cur_b * rtp::kImageBytes,
                static_cast<uint32_t>(cur_b), x_ptr, cur_b * kSimXPerImg, y_ptr, cur_b * kSimYPerImg);
            const double dt = (now_microseconds() - t0) * 1e-3;
            if (!rpc_succeeded(rc, "rtmpose")) return 1;

            if (rep == repeat - 1) {
                per_call_ms.push_back(dt);
                per_img_ms.push_back(dt / static_cast<double>(cur_b));
            }
        }
    }

    std::vector<uint8_t> out_bytes((x_total + y_total) * sizeof(float));
    memcpy(out_bytes.data(), all_x, x_total * sizeof(float));
    memcpy(out_bytes.data() + x_total * sizeof(float), all_y, y_total * sizeof(float));
    if (!write_file(outputs_path, out_bytes.data(), out_bytes.size())) return 1;

    if (!per_img_ms.empty()) {
        std::vector<double> sorted_img = per_img_ms;
        std::sort(sorted_img.begin(), sorted_img.end());
        const double med_img = sorted_img[sorted_img.size() / 2];
        double sum_call = 0.0;
        for (double v : per_call_ms) sum_call += v;
        const double mean_img = sum_call / static_cast<double>(total_images);
        printf("rtmpose: %d crops (batch=%d, repeat=%d) | median %.2f ms/crop (%.1f FPS) | mean %.2f ms/crop (%.1f FPS)\n",
               total_images, batch_size, repeat, med_img, 1000.0 / med_img, mean_img, 1000.0 / mean_img);
    }
    return 0;
}

}  // namespace benzene::host
