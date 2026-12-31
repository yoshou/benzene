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

namespace rtm = protocol::rtmdet;
namespace cproto = protocol::cspnext;

constexpr int kMaximumRanges = 8;

struct Weights {
    std::vector<WeightRange> ranges;
    int32_t refs[rtm::kReferences] = {};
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
    const TensorRecord * first = find_layer(table, "rtm.conv.0", cproto::sat_conv_part::kCount);
    if (first == nullptr || !add_range(model, first->offset, 0, kMaximumRanges, &ranges)) return false;

    int32_t * at = w->refs;
    char name[48];
    for (int i = 0; i < rtm::kSatConvs; i++) {
        snprintf(name, sizeof name, "rtm.conv.%d", i);
        if (!blob_reference(table, name, cproto::sat_conv_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::sat_conv_part::kCount);
    }
    for (int i = 0; i < rtm::kDwConvs; i++) {
        snprintf(name, sizeof name, "rtm.dw.%d", i);
        if (!blob_reference(table, name, cproto::dw5x5_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::dw5x5_part::kCount);
    }
    for (int i = 0; i < rtm::kResAdds; i++) {
        snprintf(name, sizeof name, "rtm.add.%d", i);
        if (!blob_reference(table, name, cproto::add_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::add_part::kCount);
    }
    for (int i = 0; i < rtm::kChannelAttns; i++) {
        snprintf(name, sizeof name, "rtm.ca.%d", i);
        if (!blob_reference(table, name, cproto::ca_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(cproto::ca_part::kCount);
    }
    if (!blob_reference(table, "rtm.head.out", rtm::head_out_part::kCount, &ranges, at)) return false;
    return true;
}

}  // namespace

int run_rtmdet(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s rtmdet <model.hexmodel> <inputs.bin> <outputs.bin> [--batch B] [--repeat R]\n",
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
    if (batch_size < 1 || batch_size > rtm::kMaxBatch || repeat < 1) {
        fprintf(stderr, "invalid --batch (%d, max %d) or --repeat (%d)\n", batch_size, rtm::kMaxBatch, repeat);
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
    if (images_base == nullptr || input_bytes == 0 || (input_bytes % static_cast<size_t>(rtm::kImageBytes)) != 0) {
        fprintf(stderr, "inputs size %zu not a non-zero multiple of %d\n", input_bytes, rtm::kImageBytes);
        return 1;
    }
    const int total_images = static_cast<int>(input_bytes / static_cast<size_t>(rtm::kImageBytes));
    constexpr int kClsPerImg = rtm::kNumAnchors;
    constexpr int kRegPerImg = rtm::kNumAnchors * 4;

    const size_t cls_total = static_cast<size_t>(total_images) * kClsPerImg;
    const size_t reg_total = static_cast<size_t>(total_images) * kRegPerImg;
    auto * rpc_cls = static_cast<float *>(allocate_rpc_memory(cls_total * sizeof(float)));
    auto * rpc_reg = static_cast<float *>(allocate_rpc_memory(reg_total * sizeof(float)));
    std::vector<float> fallback_cls, fallback_reg;
    float * all_cls = rpc_cls;
    float * all_reg = rpc_reg;
    if (all_cls == nullptr) {
        fallback_cls.resize(cls_total);
        all_cls = fallback_cls.data();
    }
    if (all_reg == nullptr) {
        fallback_reg.resize(reg_total);
        all_reg = fallback_reg.data();
    }
    std::vector<double> per_img_ms;
    std::vector<double> per_call_ms;

    for (int rep = 0; rep < repeat; rep++) {
        for (int start = 0; start < total_images; start += batch_size) {
            const int cur_b = std::min(batch_size, total_images - start);
            const uint8_t * img_ptr = images_base + static_cast<size_t>(start) * rtm::kImageBytes;
            float * cls_ptr = all_cls + static_cast<size_t>(start) * kClsPerImg;
            float * reg_ptr = all_reg + static_cast<size_t>(start) * kRegPerImg;

            const double t0 = now_microseconds();
            const AEEResult rc = benzene_rtmdet(
                session(), weights.refs, rtm::kReferences, img_ptr, cur_b * rtm::kImageBytes,
                static_cast<uint32_t>(cur_b), cls_ptr, cur_b * kClsPerImg, reg_ptr, cur_b * kRegPerImg);
            const double dt = (now_microseconds() - t0) * 1e-3;
            if (!rpc_succeeded(rc, "rtmdet")) return 1;

            if (rep == repeat - 1) {
                per_call_ms.push_back(dt);
                per_img_ms.push_back(dt / static_cast<double>(cur_b));
            }
        }
    }

    std::vector<uint8_t> out_bytes((cls_total + reg_total) * sizeof(float));
    memcpy(out_bytes.data(), all_cls, cls_total * sizeof(float));
    memcpy(out_bytes.data() + cls_total * sizeof(float), all_reg, reg_total * sizeof(float));
    if (!write_file(outputs_path, out_bytes.data(), out_bytes.size())) return 1;

    if (!per_img_ms.empty()) {
        std::vector<double> sorted_img = per_img_ms;
        std::sort(sorted_img.begin(), sorted_img.end());
        const double med_img = sorted_img[sorted_img.size() / 2];
        double sum_call = 0.0;
        for (double v : per_call_ms) sum_call += v;
        const double mean_img = sum_call / static_cast<double>(total_images);
        printf("rtmdet: %d imgs (batch=%d, repeat=%d) | median %.2f ms/img (%.1f FPS) | mean %.2f ms/img (%.1f FPS)\n",
               total_images, batch_size, repeat, med_img, 1000.0 / med_img, mean_img, 1000.0 / mean_img);
    }
    return 0;
}

}  // namespace benzene::host
