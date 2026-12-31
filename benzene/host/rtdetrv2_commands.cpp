#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "host/commands.h"
#include "host/fastrpc.h"
#include "host/files.h"
#include "host/model_file.h"
#include "host/timing.h"
#include "benzene/protocol.h"

namespace benzene::host {
namespace {

namespace rtd = protocol::rtdetrv2;

constexpr int kMaximumRanges = 8;

struct Weights {
    std::vector<WeightRange> ranges;
    int32_t refs[rtd::kReferences] = {};
};

bool plan_weights(const ModelTable & table, const char * model, Weights * w) {
    auto & ranges = w->ranges;
    const TensorRecord * first = find_layer(table, "rtd.conv.0", rtd::sat_conv_part::kCount);
    if (first == nullptr || !add_range(model, first->offset, 0, kMaximumRanges, &ranges)) return false;

    int32_t * at = w->refs;
    char name[48];
    for (int i = 0; i < rtd::kSatConvs; i++) {
        snprintf(name, sizeof name, "rtd.conv.%d", i);
        if (!append_blob_reference(table, name, rtd::sat_conv_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(rtd::sat_conv_part::kCount);
    }
    for (int i = 0; i < rtd::kSatLinears; i++) {
        snprintf(name, sizeof name, "rtd.satlin.%d", i);
        if (!append_blob_reference(table, name, rtd::sat_linear_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(rtd::sat_linear_part::kCount);
    }
    for (int i = 0; i < rtd::kI32Linears; i++) {
        snprintf(name, sizeof name, "rtd.i32lin.%d", i);
        if (!append_blob_reference(table, name, rtd::i32_linear_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(rtd::i32_linear_part::kCount);
    }
    for (int i = 0; i < rtd::kTotalLinears; i++) {
        snprintf(name, sizeof name, "rtd.lin.%d", i);
        if (!append_blob_reference(table, name, rtd::w8a8_linear_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(rtd::w8a8_linear_part::kCount);
    }
    if (!append_blob_reference(table, "rtd.aifi.meta", rtd::aifi_meta_part::kCount, &ranges, at)) return false;
    at += protocol::blob_references(rtd::aifi_meta_part::kCount);
    if (!append_blob_reference(table, "rtd.dec.common", rtd::dec_common_part::kCount, &ranges, at)) return false;
    at += protocol::blob_references(rtd::dec_common_part::kCount);
    for (int i = 0; i < rtd::kDecoderLayers; i++) {
        snprintf(name, sizeof name, "rtd.dec.meta.%d", i);
        if (!append_blob_reference(table, name, rtd::dec_layer_meta_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(rtd::dec_layer_meta_part::kCount);
    }
    return true;
}

}

int run_rtdetrv2(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s rtdetrv2 <model.hexmodel> <inputs.bin> <outputs.bin> [--batch B] [--repeat R]\n",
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
    if (batch_size < 1 || batch_size > rtd::kMaxBatch || repeat < 1) {
        fprintf(stderr, "invalid --batch (%d, max %d) or --repeat (%d)\n", batch_size, rtd::kMaxBatch, repeat);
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
    RpcBuffer<uint8_t> rpc_images = load_file_into_rpc_buffer<uint8_t>(inputs_path, &input_bytes);
    MallocBuffer<uint8_t> fallback_images;
    const uint8_t * images_base = rpc_images.get();
    if (images_base == nullptr) {
        fallback_images = load_file<uint8_t>(inputs_path, &input_bytes);
        images_base = fallback_images.get();
    }
    if (images_base == nullptr || input_bytes == 0 || (input_bytes % static_cast<size_t>(rtd::kImageBytes)) != 0) {
        fprintf(stderr, "inputs size %zu not a non-zero multiple of %d\n", input_bytes, rtd::kImageBytes);
        return 1;
    }
    const int total_images = static_cast<int>(input_bytes / static_cast<size_t>(rtd::kImageBytes));
    constexpr int kLogitsPerImg = rtd::kQueries * rtd::kClasses;
    constexpr int kBoxesPerImg = rtd::kQueries * 4;

    const size_t logits_total = static_cast<size_t>(total_images) * kLogitsPerImg;
    const size_t boxes_total = static_cast<size_t>(total_images) * kBoxesPerImg;
    RpcBuffer<float> rpc_logits = allocate_rpc_buffer<float>(logits_total);
    RpcBuffer<float> rpc_boxes = allocate_rpc_buffer<float>(boxes_total);
    std::vector<float> fallback_logits;
    std::vector<float> fallback_boxes;
    float * all_logits = rpc_logits.get();
    float * all_boxes = rpc_boxes.get();
    if (all_logits == nullptr) {
        fallback_logits.resize(logits_total);
        all_logits = fallback_logits.data();
    }
    if (all_boxes == nullptr) {
        fallback_boxes.resize(boxes_total);
        all_boxes = fallback_boxes.data();
    }
    std::vector<double> per_img_ms;
    std::vector<double> per_call_ms;

    for (int rep = 0; rep < repeat; rep++) {
        for (int start = 0; start < total_images; start += batch_size) {
            const int cur_b = std::min(batch_size, total_images - start);
            const uint8_t * img_ptr = images_base + static_cast<size_t>(start) * rtd::kImageBytes;
            float * log_ptr = all_logits + static_cast<size_t>(start) * kLogitsPerImg;
            float * box_ptr = all_boxes + static_cast<size_t>(start) * kBoxesPerImg;

            const double t0 = now_microseconds();
            const AEEResult rc = benzene_rtdetrv2(session(), weights.refs, rtd::kReferences, img_ptr,
                                                  cur_b * rtd::kImageBytes, static_cast<uint32_t>(cur_b), log_ptr,
                                                  cur_b * kLogitsPerImg, box_ptr, cur_b * kBoxesPerImg);
            const double dt = (now_microseconds() - t0) * 1e-3;
            if (!rpc_succeeded(rc, "rtdetrv2")) return 1;

            if (rep == repeat - 1) {
                per_call_ms.push_back(dt);
                per_img_ms.push_back(dt / static_cast<double>(cur_b));
            }
        }
    }

    std::vector<uint8_t> out_bytes((logits_total + boxes_total) * sizeof(float));
    memcpy(out_bytes.data(), all_logits, logits_total * sizeof(float));
    memcpy(out_bytes.data() + logits_total * sizeof(float), all_boxes, boxes_total * sizeof(float));
    if (!write_file(outputs_path, out_bytes.data(), out_bytes.size())) return 1;

    if (!per_img_ms.empty()) {
        std::vector<double> sorted_img = per_img_ms;
        std::sort(sorted_img.begin(), sorted_img.end());
        const double med_img = sorted_img[sorted_img.size() / 2];
        double sum_call = 0.0;
        for (double v : per_call_ms) sum_call += v;
        const double mean_img = sum_call / static_cast<double>(total_images);
        printf(
            "rtdetrv2: %d imgs (batch=%d, repeat=%d) | median %.2f ms/img (%.1f FPS) | mean %.2f ms/img (%.1f FPS)\n",
            total_images, batch_size, repeat, med_img, 1000.0 / med_img, mean_img, 1000.0 / mean_img);
    }
    return 0;
}

}
