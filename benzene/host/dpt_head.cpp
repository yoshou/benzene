#include "host/dpt_head.h"

#include <cmath>
#include <cstdio>

#include "host/math.h"

namespace benzene::host {
namespace {

namespace convolution = protocol::dpt_head::convolution;
namespace convolution_part = protocol::dpt_head::convolution_part;
namespace w8a8_convolution_part = protocol::dpt_head::w8a8_convolution_part;

void uv_embedding(float * embedding, int n, double span, int channels) {
    const int quarter = channels / 4;
    for (int i = 0; i < n; i++) {
        const double u = n > 1 ? -span * (n - 1) / n + 2.0 * span * (n - 1) / n * i / (n - 1) : 0.0;
        for (int d = 0; d < quarter; d++) {
            const double angle = u * (1.0 / math::pow(100.0, static_cast<double>(d) / quarter));
            const math::SineCosine sc = math::sine_cosine(angle);
            embedding[static_cast<size_t>(i) * 2 * quarter + d] =
                static_cast<float>(0.1 * static_cast<double>(static_cast<float>(sc.sine)));
            embedding[static_cast<size_t>(i) * 2 * quarter + quarter + d] =
                static_cast<float>(0.1 * static_cast<double>(static_cast<float>(sc.cosine)));
        }
    }
}

}

bool plan_dpt_heads(const ModelTable & table, const char * model, const DptHeadTensors * heads, int count,
                    int maximum_ranges, std::vector<WeightRange> * ranges) {
    constexpr int kConvolutions = convolution::kCount;
    std::vector<int> conv_parts(static_cast<size_t>(count));
    std::vector<const TensorRecord *> records;
    const TensorRecord * first = nullptr;
    const TensorRecord * last = nullptr;
    for (int head = 0; head < count; head++) {
        int parts = static_cast<int>(convolution_part::kCount);
        if (heads[head].references_length != nullptr) {
            char probe[48];
            snprintf(probe, sizeof probe, "%s.0", heads[head].prefix);
            const TensorRecord * first_conv = table.find(probe);
            if (first_conv != nullptr && first_conv->part_count == w8a8_convolution_part::kCount) {
                parts = static_cast<int>(w8a8_convolution_part::kCount);
            }
        }
        conv_parts[static_cast<size_t>(head)] = parts;
        for (int index = 0; index <= kConvolutions; index++) {
            char name[48];
            if (index < kConvolutions) {
                snprintf(name, sizeof name, "%s.%d", heads[head].prefix, index);
            } else {
                snprintf(name, sizeof name, "%s.%s", heads[head].prefix, heads[head].own);
            }
            const int expected_parts =
                index < kConvolutions
                    ? (parts == w8a8_convolution_part::kCount && protocol::dpt_head::is_hybrid_fp16_convolution(index)
                           ? static_cast<int>(convolution_part::kCount)
                           : parts)
                    : heads[head].own_parts;
            const TensorRecord * record = find_layer(table, name, expected_parts);
            if (record == nullptr) return false;
            records.push_back(record);
            if (first == nullptr || record->offset < first->offset) first = record;
            if (last == nullptr || record->offset > last->offset) last = record;
        }
    }

    if (!add_range(model, first->offset, last->offset + last->bytes - first->offset, maximum_ranges, ranges)) {
        return false;
    }
    const auto slot = static_cast<int32_t>(ranges->size() - 1);
    for (int head = 0; head < count; head++) {
        const int conv_stride = protocol::blob_references(conv_parts[static_cast<size_t>(head)]);
        for (int index = 0; index <= kConvolutions; index++) {
            const TensorRecord & record = *records[static_cast<size_t>(head) * (kConvolutions + 1) + index];
            int32_t * reference = heads[head].references + index * conv_stride;
            reference[0] = slot;
            reference[1] = static_cast<int32_t>(record.offset - first->offset);
            for (uint32_t i = 0; i < record.part_count; i++) reference[2 + i] = static_cast<int32_t>(record.parts[i]);
        }
        if (heads[head].references_length != nullptr) {
            *heads[head].references_length =
                kConvolutions * conv_stride + protocol::blob_references(heads[head].own_parts);
        }
    }
    return true;
}

std::vector<float> dpt_uv_tables(int patch_rows, int patch_columns, int height, int width) {
    static const int kProjectChannels[4] = {256, 512, 1024, 1024};
    std::vector<float> tables(
        static_cast<size_t>((patch_columns + patch_rows) * (128 + 256 + 512 + 512) + (width + height) * 64));
    const double aspect = static_cast<double>(width) / static_cast<double>(height);
    const double diagonal = sqrt(aspect * aspect + 1.0);
    const double span_x = aspect / diagonal;
    const double span_y = 1.0 / diagonal;

    float * table = tables.data();
    for (const int channels : kProjectChannels) {
        uv_embedding(table, patch_columns, span_x, channels);
        uv_embedding(table + static_cast<size_t>(patch_columns) * channels / 2, patch_rows, span_y, channels);
        table += static_cast<size_t>(patch_columns + patch_rows) * channels / 2;
    }

    uv_embedding(table, width, span_x, 128);
    uv_embedding(table + static_cast<size_t>(width) * 64, height, span_y, 128);
    return tables;
}

void print_dpt_head(const char * head, double call_microseconds) {
    printf("%s head %.1f ms\n", head, call_microseconds / 1e3);
}

}
