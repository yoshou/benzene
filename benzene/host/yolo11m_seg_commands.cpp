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

namespace yolo = protocol::yolo11m_seg;

constexpr int kMaximumRanges = 8;

struct Weights {
    std::vector<WeightRange> ranges;
    int32_t refs[yolo::kReferences] = {};
};

bool plan_weights(const ModelTable & table, const char * model, Weights * w) {
    auto & ranges = w->ranges;
    const TensorRecord * first = find_layer(table, "yolo.conv.0", yolo::sat_conv_part::kCount);
    if (first == nullptr || !add_range(model, first->offset, 0, kMaximumRanges, &ranges)) return false;

    int32_t * at = w->refs;
    char name[48];
    for (int i = 0; i < yolo::kSatConvs; i++) {
        snprintf(name, sizeof name, "yolo.conv.%d", i);
        if (!append_blob_reference(table, name, yolo::sat_conv_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(yolo::sat_conv_part::kCount);
    }
    for (int i = 0; i < yolo::kFastAdds; i++) {
        snprintf(name, sizeof name, "yolo.add.%d", i);
        if (!append_blob_reference(table, name, yolo::add_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(yolo::add_part::kCount);
    }
    for (int i = 0; i < yolo::kPsaLinears; i++) {
        snprintf(name, sizeof name, "yolo.psa.lin.%d", i);
        if (!append_blob_reference(table, name, yolo::w8a8_linear_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(yolo::w8a8_linear_part::kCount);
    }
    if (!append_blob_reference(table, "yolo.psa.meta", yolo::psa_meta_part::kCount, &ranges, at)) return false;
    at += protocol::blob_references(yolo::psa_meta_part::kCount);
    for (int i = 0; i < yolo::kHeadI32; i++) {
        snprintf(name, sizeof name, "yolo.head.i32.%d", i);
        if (!append_blob_reference(table, name, yolo::i32_conv_part::kCount, &ranges, at)) return false;
        at += protocol::blob_references(yolo::i32_conv_part::kCount);
    }
    if (!append_blob_reference(table, "yolo.proto.meta", yolo::proto_meta_part::kCount, &ranges, at)) return false;
    return true;
}

}

int run_yolo11m_seg(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s yolo11m_seg <model.hexmodel> <inputs.bin> <outputs.bin> [--batch B] [--repeat R]\n",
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
    if (batch_size < 1 || batch_size > yolo::kMaxBatch || repeat < 1) {
        fprintf(stderr, "invalid --batch (%d, max %d) or --repeat (%d)\n", batch_size, yolo::kMaxBatch, repeat);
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
    if (images_base == nullptr || input_bytes == 0 || (input_bytes % static_cast<size_t>(yolo::kImageBytes)) != 0) {
        fprintf(stderr, "inputs size %zu not a non-zero multiple of %d\n", input_bytes, yolo::kImageBytes);
        return 1;
    }
    const int total_images = static_cast<int>(input_bytes / static_cast<size_t>(yolo::kImageBytes));
    constexpr int kRegPerImg = yolo::kNumAnchors * 4;
    constexpr int kClsPerImg = yolo::kNumAnchors * yolo::kClasses;
    constexpr int kMcPerImg = yolo::kNumAnchors * yolo::kMasks;
    constexpr int kProtoPerImg = yolo::kProtoBytes;
    constexpr int kProtoQLen = 2 * yolo::kMasks;

    const size_t reg_total = static_cast<size_t>(total_images) * kRegPerImg;
    const size_t cls_total = static_cast<size_t>(total_images) * kClsPerImg;
    const size_t mc_total = static_cast<size_t>(total_images) * kMcPerImg;
    const size_t proto_total = static_cast<size_t>(total_images) * kProtoPerImg;

    RpcBuffer<float> rpc_reg = allocate_rpc_buffer<float>(reg_total);
    RpcBuffer<uint16_t> rpc_cls = allocate_rpc_buffer<uint16_t>(cls_total);
    RpcBuffer<uint16_t> rpc_mc = allocate_rpc_buffer<uint16_t>(mc_total);
    RpcBuffer<uint8_t> rpc_proto = allocate_rpc_buffer<uint8_t>(proto_total);
    RpcBuffer<float> rpc_pq = allocate_rpc_buffer<float>(kProtoQLen);

    std::vector<float> fb_reg;
    std::vector<uint16_t> fb_cls, fb_mc;
    std::vector<uint8_t> fb_proto;
    float fb_pq[kProtoQLen] = {};

    float * all_reg = rpc_reg.get();
    if (all_reg != nullptr) {
        keep_mapped(reinterpret_cast<uint8_t *>(all_reg), reg_total * sizeof(float));
    } else {
        fb_reg.resize(reg_total);
        all_reg = fb_reg.data();
    }
    uint16_t * all_cls = rpc_cls.get();
    if (all_cls != nullptr) {
        keep_mapped(reinterpret_cast<uint8_t *>(all_cls), cls_total * sizeof(uint16_t));
    } else {
        fb_cls.resize(cls_total);
        all_cls = fb_cls.data();
    }
    uint16_t * all_mc = rpc_mc.get();
    if (all_mc != nullptr) {
        keep_mapped(reinterpret_cast<uint8_t *>(all_mc), mc_total * sizeof(uint16_t));
    } else {
        fb_mc.resize(mc_total);
        all_mc = fb_mc.data();
    }
    uint8_t * all_proto = rpc_proto.get();
    if (all_proto != nullptr) {
        keep_mapped(all_proto, proto_total * sizeof(uint8_t));
    } else {
        fb_proto.resize(proto_total);
        all_proto = fb_proto.data();
    }
    float * proto_q = rpc_pq.get();
    if (proto_q != nullptr) {
        keep_mapped(reinterpret_cast<uint8_t *>(proto_q), kProtoQLen * sizeof(float));
    } else {
        proto_q = fb_pq;
    }
    if (rpc_images.get() != nullptr) keep_mapped(rpc_images.get(), input_bytes);

    RpcBuffer<int32_t> rpc_refs = allocate_rpc_buffer<int32_t>(yolo::kReferences);
    const int32_t * refs_ptr = weights.refs;
    if (rpc_refs.get() != nullptr) {
        memcpy(rpc_refs.get(), weights.refs, sizeof(weights.refs));
        keep_mapped(reinterpret_cast<uint8_t *>(rpc_refs.get()), sizeof(weights.refs));
        refs_ptr = rpc_refs.get();
    }

    std::vector<double> warm_img_ms;
    std::vector<double> warm_call_ms;
    double first_call_ms = 0.0;
    int call_idx = 0;

    for (int rep = 0; rep < repeat; rep++) {
        for (int start = 0; start < total_images; start += batch_size) {
            const int cur_b = std::min(batch_size, total_images - start);
            const uint8_t * img_ptr = images_base + static_cast<size_t>(start) * yolo::kImageBytes;
            float * reg_ptr = all_reg + static_cast<size_t>(start) * kRegPerImg;
            uint16_t * cls_ptr = all_cls + static_cast<size_t>(start) * kClsPerImg;
            uint16_t * mc_ptr = all_mc + static_cast<size_t>(start) * kMcPerImg;
            uint8_t * proto_ptr = all_proto + static_cast<size_t>(start) * kProtoPerImg;

            const double t0 = now_microseconds();
            const AEEResult rc = benzene_yolo11m_seg(
                session(), refs_ptr, yolo::kReferences, img_ptr, cur_b * yolo::kImageBytes,
                static_cast<uint32_t>(cur_b), reg_ptr, cur_b * kRegPerImg, cls_ptr, cur_b * kClsPerImg, mc_ptr,
                cur_b * kMcPerImg, proto_ptr, cur_b * kProtoPerImg, proto_q, kProtoQLen);
            const double dt = (now_microseconds() - t0) * 1e-3;
            if (!rpc_succeeded(rc, "yolo11m_seg")) return 1;

            if (call_idx == 0) first_call_ms = dt;
            if (repeat == 1 || rep > 0) {
                warm_call_ms.push_back(dt);
                warm_img_ms.push_back(dt / static_cast<double>(cur_b));
            }
            call_idx++;
        }
    }

    const size_t reg_b = reg_total * sizeof(float);
    const size_t cls_b = cls_total * sizeof(uint16_t);
    const size_t mc_b = mc_total * sizeof(uint16_t);
    const size_t proto_b = proto_total * sizeof(uint8_t);
    const size_t pq_b = kProtoQLen * sizeof(float);
    std::vector<uint8_t> out_bytes(reg_b + cls_b + mc_b + proto_b + pq_b);
    size_t off = 0;
    memcpy(out_bytes.data() + off, all_reg, reg_b);
    off += reg_b;
    memcpy(out_bytes.data() + off, all_cls, cls_b);
    off += cls_b;
    memcpy(out_bytes.data() + off, all_mc, mc_b);
    off += mc_b;
    memcpy(out_bytes.data() + off, all_proto, proto_b);
    off += proto_b;
    memcpy(out_bytes.data() + off, proto_q, pq_b);
    if (!write_file(outputs_path, out_bytes.data(), out_bytes.size())) return 1;

    if (!warm_img_ms.empty()) {
        std::vector<double> sorted_img = warm_img_ms;
        std::sort(sorted_img.begin(), sorted_img.end());
        const double med_img = sorted_img[sorted_img.size() / 2];
        double sum_call = 0.0;
        for (double v : warm_call_ms) sum_call += v;
        const int warm_reps = (repeat == 1) ? 1 : (repeat - 1);
        const double mean_img = sum_call / static_cast<double>(warm_reps * total_images);
        printf(
            "yolo11m_seg: %d imgs (batch=%d, repeat=%d) | call0 %.2f ms | warm median %.2f ms/img (%.1f FPS) | warm "
            "mean %.2f ms/img (%.1f FPS)\n",
            total_images, batch_size, repeat, first_call_ms, med_img, 1000.0 / med_img, mean_img, 1000.0 / mean_img);
    }
    return 0;
}

}
