#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/kernels/max_pool_int8.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace fine_stat = protocol::romav2::fine_stat;
namespace convolution_part = protocol::romav2::convolution_part;
namespace image_part = protocol::romav2::image_part;
namespace convolution_int8 = kernels::convolution_int8;
namespace max_pool_int8 = kernels::max_pool_int8;
using convolution_int8::allocate_with_slack;
using convolution_int8::kSlack;

// The first convolution: the image's codes (kImageChannels per pixel) padded with their own zero point per channel.
struct ImageArguments : convolution_int8::MapArguments {
    const uint8_t * padding_codes;  // a vector, the channels' codes in its first lanes
};

template <int kRowBlocks>
struct ImageLayer : convolution_int8::MapLayer<rv::kImageChannels, 9, rv::kFineChannels[0], kRowBlocks> {
    using Arguments = ImageArguments;
    static vector::Vector<uint8_t> padding(const ImageArguments & a, int) { return vector::load(a.padding_codes); }
};

using FirstLayer = ImageLayer<convolution_int8::kRowBlocks<rv::kImageChannels, 9>>;

size_t map_bytes(int pixels, int scale_index) {
    const int scale = 1 << scale_index;
    return static_cast<size_t>(pixels) / (scale * scale) * rv::kFineChannels[scale_index];
}

runtime::Status allocate_fine(State * state, int pixels) {
    if (state->fine_pixels == pixels && state->fine_work) return {};
    state->fine_pixels = 0;
    for (int slot = 0; slot < rv::kImageSlots; slot++) {
        state->fine_ready[slot] = false;
        if (!allocate_with_slack(state->fine[slot], fine_map_offset(pixels, 3))) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
    }
    // the work maps: the first convolution's output (64 at 1), a pool (at most 64 at 1/2 or 128 at 1/4), two at 1/4
    // (256) or one at 1/2 (128)
    const size_t P = static_cast<size_t>(pixels);
    const size_t work = P * 64 + kSlack + P / 4 * 64 + kSlack + P / 4 * 128 + kSlack;
    if (!allocate_with_slack(state->fine_work, work)) return std::unexpected(runtime::Error::kNoMemory);
    state->fine_pixels = pixels;
    return {};
}

runtime::Result<const uint8_t *> weights_of(const runtime::Session & session, const int32_t * references, int index) {
    const runtime::Result<LayerWeights> layer =
        layer_in_model(session, references + index * protocol::blob_references(convolution_part::kCount));
    if (!layer) return std::unexpected(layer.error());
    return layer->part<uint8_t>(convolution_part::kWeights);
}

}  // namespace

size_t fine_map_offset(int pixels, int scale_index) {
    size_t offset = 0;
    for (int k = 0; k < scale_index; k++) offset += map_bytes(pixels, k) + kSlack;
    return offset;
}

runtime::Status run_fine(runtime::Session & session, const FineArguments & a) {
    runtime::StageTimer call_timer(a.statistics);
    if (a.slot < 0 || a.slot >= rv::kImageSlots || a.image == nullptr || a.height < 16 || a.width < 16 ||
        a.height % 16 != 0 || a.width % 16 != 0 || a.height > 16 * rv::kMaximumPatchSide ||
        a.width > 16 * rv::kMaximumPatchSide) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(state->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);
    const int H = a.height;
    const int W = a.width;
    const int pixels = H * W;
    if (a.maps != nullptr &&
        static_cast<size_t>(a.map_bytes) != map_bytes(pixels, 0) + map_bytes(pixels, 1) + map_bytes(pixels, 2)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    const uint8_t * weights[rv::kFineConvolutions];
    for (int k = 0; k < rv::kFineConvolutions; k++) {
        const runtime::Result<const uint8_t *> w = weights_of(session, a.references, k);
        if (!w) return std::unexpected(w.error());
        weights[k] = *w;
    }
    const runtime::Result<LayerWeights> image = layer_in_model(
        session, a.references + rv::kFineConvolutions * protocol::blob_references(convolution_part::kCount));
    if (!image) return std::unexpected(image.error());

    runtime::StageTimer workspace_timer(a.statistics);
    runtime::Status status = allocate_fine(state, pixels);
    if (!status) return status;
    state->fine_ready[a.slot] = false;
    workspace_timer.lap(fine_stat::kWorkspaceMicroseconds);

    uint8_t * maps = state->fine[a.slot].get();
    uint8_t * map1 = maps + fine_map_offset(pixels, 0);
    uint8_t * map2 = maps + fine_map_offset(pixels, 1);
    uint8_t * map4 = maps + fine_map_offset(pixels, 2);
    uint8_t * first = state->fine_work.get();                                   // 64 at 1
    uint8_t * pooled = first + static_cast<size_t>(pixels) * 64 + kSlack;       // 64 at 1/2, 128 at 1/4
    uint8_t * second = pooled + static_cast<size_t>(pixels) / 4 * 64 + kSlack;  // 128 at 1/2, 256 at 1/4
    uint8_t * third = first;                                                    // 256 at 1/4

    runtime::StageTimer timer(a.statistics);
    {
        ImageArguments arguments{};
        arguments.input = a.image;
        arguments.height = H;
        arguments.width = W;
        arguments.stream = weights[0];
        arguments.codes = first;
        arguments.codes_stride = rv::kFineChannels[0];
        arguments.padding_codes = image->part<uint8_t>(image_part::kPadding);
        status = convolution_int8::run_codes<FirstLayer, convolution_int8::LinearCodes<FirstLayer>>(session, arguments);
        if (!status) return status;
    }
    status = convolution_int8::run_codes<64, 9, 64>(session, weights[1], first, H, W, 0, map1, 64);
    if (!status) return status;
    timer.lap(fine_stat::kConvolutionsMicroseconds);
    status = max_pool_int8::run(session, map1, H, W, 64, 64, pooled);
    if (!status) return status;
    timer.lap(fine_stat::kPoolsMicroseconds);
    status = convolution_int8::run_codes<64, 9, 128>(session, weights[2], pooled, H / 2, W / 2, 0, second, 128);
    if (!status) return status;
    status = convolution_int8::run_codes<128, 9, 128>(session, weights[3], second, H / 2, W / 2, 0, map2, 128);
    if (!status) return status;
    timer.lap(fine_stat::kConvolutionsMicroseconds);
    status = max_pool_int8::run(session, map2, H / 2, W / 2, 128, 128, pooled);
    if (!status) return status;
    timer.lap(fine_stat::kPoolsMicroseconds);
    status = convolution_int8::run_codes<128, 9, 256>(session, weights[4], pooled, H / 4, W / 4, 0, second, 256);
    if (!status) return status;
    status = convolution_int8::run_codes<256, 9, 256>(session, weights[5], second, H / 4, W / 4, 0, third, 256);
    if (!status) return status;
    status = convolution_int8::run_codes<256, 9, 256>(session, weights[6], third, H / 4, W / 4, 0, second, 256);
    if (!status) return status;
    status = convolution_int8::run_codes<256, 9, 256>(session, weights[7], second, H / 4, W / 4, 0, map4, 256);
    if (!status) return status;
    timer.lap(fine_stat::kConvolutionsMicroseconds);
    state->fine_ready[a.slot] = true;

    if (a.maps != nullptr) {
        uint8_t * out = a.maps;
        for (int k = 0; k < 3; k++) {
            status = runtime::copy_memory(session, out, maps + fine_map_offset(pixels, k), map_bytes(pixels, k));
            if (!status) return status;
            out += map_bytes(pixels, k);
        }
    }
    call_timer.lap(fine_stat::kTotalMicroseconds);
    return {};
}

}  // namespace benzene::models::romav2
