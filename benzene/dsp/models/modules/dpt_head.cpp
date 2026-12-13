#include <cstdint>

#include "dsp/models/modules/dpt_head.h"
#include "benzene/protocol.h"

namespace benzene::models::dpt_head {

namespace convolution = protocol::dpt_head::convolution;
namespace convolution_part = protocol::dpt_head::convolution_part;
namespace w8a8_convolution_part = protocol::dpt_head::w8a8_convolution_part;

runtime::Status load_head(const runtime::Session & session, const int32_t * references, HeadWeights * head) {
    return layers_in_model<protocol::blob_references(convolution_part::kCount)>(session, references,
                                                                                convolution::kCount + 1, head->parts);
}

runtime::Status load_head_w8a8(const runtime::Session & session, const int32_t * references, HeadWeights * head) {
    return layers_in_model<protocol::blob_references(w8a8_convolution_part::kCount)>(
        session, references, convolution::kCount + 1, head->parts);
}

int position_table_values(int patch_rows, int patch_columns, int patch_size) {
    return (patch_columns + patch_rows) * (128 + 256 + 512 + 512) +
           (patch_size * patch_columns + patch_size * patch_rows) * 64;
}

const uint8_t * convolution_weights(const HeadWeights & head, int which) {
    return head.parts[which].part<uint8_t>(convolution_part::kWeights);
}

const uint8_t * w8a8_convolution_weights(const HeadWeights & head, int which) {
    return head.parts[which].part<uint8_t>(w8a8_convolution_part::kWeights);
}

const float * w8a8_convolution_scales(const HeadWeights & head, int which) {
    return head.parts[which].part<float>(w8a8_convolution_part::kScales);
}

const float * w8a8_convolution_bias(const HeadWeights & head, int which) {
    return head.parts[which].part<float>(w8a8_convolution_part::kBias);
}

const float * w8a8_convolution_inverse_smooth(const HeadWeights & head, int which) {
    return head.parts[which].part<float>(w8a8_convolution_part::kInverseSmooth);
}

}
