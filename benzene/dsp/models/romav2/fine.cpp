#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/layer_weights.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/primitives/max_pool_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace fine_stat = protocol::romav2::fine_stat;
namespace convolution_part = protocol::romav2::convolution_part;
namespace image_part = protocol::romav2::image_part;
namespace convolution_int8 = kernels::convolution_int8;
namespace max_pool_int8 = primitives::max_pool_int8;
using convolution_int8::allocate_with_slack;
using convolution_int8::kSlack;
using schedule::Reads;
using schedule::Writes;
using vector::Vector;

size_t map_bytes(int pixels, int scale_index) {
    const int scale = 1 << scale_index;
    return static_cast<size_t>(pixels) / (scale * scale) * rv::kFineChannels[scale_index];
}

runtime::Status allocate_fine(State * state, int pixels) {
    if (state->fine_pixels == pixels) return {};
    state->fine_pixels = 0;
    for (int slot = 0; slot < rv::kImageSlots; slot++) {
        state->fine_ready[slot] = false;
        if (!allocate_with_slack(state->fine[slot], fine_map_offset(pixels, 3))) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
    }
    state->fine_pixels = pixels;
    return {};
}

runtime::Result<const uint8_t *> weights_of(const runtime::Session & session, const int32_t * references, int index) {
    const runtime::Result<LayerWeights> layer =
        layer_in_model(session, references + index * protocol::blob_references(convolution_part::kCount));
    if (!layer) return std::unexpected(layer.error());
    return layer->part<uint8_t>(convolution_part::kWeights);
}

struct FineValues {
    int height;
    int width;
    const uint8_t * image;
    const uint8_t * padding_codes;
    const uint8_t * weights[rv::kFineConvolutions];
    uint8_t * maps;
    uint8_t * host_maps;
    runtime::StageTimer * timer;
};

template <class... Edges>
using Fine = schedule::Placed<FineValues, Edges...>;

struct FineLayout {
    static constexpr FineValues planned() {
        FineValues a{};
        a.height = 640;
        a.width = 640;
        return a;
    }
};

constexpr size_t scaled_pixels(const FineValues & a, int scale) {
    return static_cast<size_t>(a.height / scale) * (a.width / scale);
}

struct ImageCodes {
    using Element = uint8_t;
    static uint8_t * address(const FineValues & a) { return const_cast<uint8_t *>(a.image); }
};

template <int kScale>
struct FineMap {
    using Element = uint8_t;
    static uint8_t * address(const FineValues & a) { return a.maps + fine_map_offset(a.height * a.width, kScale); }
};

struct FirstCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const FineValues & a) { return scaled_pixels(a, 1) * rv::kFineChannels[0] + kSlack; }
};

template <int kScale>
struct PooledCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const FineValues & a) {
        return scaled_pixels(a, 2 << kScale) * rv::kFineChannels[kScale] + kSlack;
    }
};

struct HalfCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const FineValues & a) { return scaled_pixels(a, 2) * rv::kFineChannels[1] + kSlack; }
};

template <int kLayer>
struct QuarterCodes : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const FineValues & a) { return scaled_pixels(a, 4) * rv::kFineChannels[2] + kSlack; }
};

struct Input {
    using Element = uint8_t;
};

struct Output {
    using Element = uint8_t;
};

struct ConvolutionValues {
    int height;
    int width;
    const uint8_t * weights;
};

struct ImageConvolutionValues : ConvolutionValues {
    const uint8_t * padding_codes;
};

template <class S>
struct CodesLayout : S {
    template <class U>
    static const uint8_t * input(const U & a) {
        return a.template read<Input>();
    }
    static int height(const ConvolutionValues & a) { return a.height; }
    static int width(const ConvolutionValues & a) { return a.width; }
    static Vector<uint8_t> padding(const ConvolutionValues &, int) { return Vector<uint8_t>::zero(); }
    static const uint8_t * stream(const ConvolutionValues & a) { return a.weights; }
    template <class U>
    static uint8_t * maps(const U & a, int column_block) {
        return a.template write<Output>() + 32 * column_block;
    }
    static int map_stride(const ConvolutionValues &) { return S::kColumns; }
};

template <int kChannels, int kColumns>
using LayerShape =
    convolution_int8::Shape<kChannels, 9, 1, kColumns, false, convolution_int8::kRowBlocks<kChannels, 9>>;

struct ImageLayout : CodesLayout<LayerShape<rv::kImageChannels, rv::kFineChannels[0]>> {
    static Vector<uint8_t> padding(const ImageConvolutionValues & a, int) { return vector::load(a.padding_codes); }
};

template <int kChannels, int kColumns>
using Codes = int8_maps::CodesEntry<schedule::Placed<ConvolutionValues, Reads<Input>, Writes<Output>>,
                                    CodesLayout<LayerShape<kChannels, kColumns>>>;

using ImageCodesEntry =
    int8_maps::CodesEntry<schedule::Placed<ImageConvolutionValues, Reads<Input>, Writes<Output>>, ImageLayout>;

struct ImageConvolutionOf {
    static ImageConvolutionValues of(const FineValues & a) {
        return {{a.height, a.width, a.weights[0]}, a.padding_codes};
    }
};

template <int kLayer, int kScale>
struct ConvolutionOf {
    static ConvolutionValues of(const FineValues & a) {
        return {a.height / kScale, a.width / kScale, a.weights[kLayer]};
    }
};

struct PoolValues {
    int height;
    int width;
    int channels;
};

using PoolUses = schedule::Placed<PoolValues, Reads<Input>, Writes<Output>>;

struct PoolLayout {
    static const uint8_t * input(const PoolUses & a) { return a.read<Input>(); }
    static int width(const PoolValues & a) { return a.width; }
    static int channels(const PoolValues & a) { return a.channels; }
    static int input_stride(const PoolValues & a) { return a.channels; }
    static uint8_t * out(const PoolUses & a) { return a.write<Output>(); }
};

struct PoolRows {
    static int units(const PoolValues & a) { return a.height / 2; }
};

using PoolSchedule = schedule::Pipeline<
    PoolUses, schedule::Chain<schedule::Stage<max_pool_int8::Pool<PoolUses, PoolLayout>, schedule::OnWorkers<0>>>,
    PoolRows>;

template <int kScale>
struct PoolOf {
    static PoolValues of(const FineValues & a) {
        return {a.height >> kScale, a.width >> kScale, rv::kFineChannels[kScale]};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const FineValues & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct HostMaps {
    static runtime::Status run(runtime::Session & session,
                               const Fine<Reads<FineMap<0>>, Reads<FineMap<1>>, Reads<FineMap<2>>> & a) {
        if (a.host_maps == nullptr) return {};
        const int pixels = a.height * a.width;
        const uint8_t * maps[3] = {a.read<FineMap<0>>(), a.read<FineMap<1>>(), a.read<FineMap<2>>()};
        uint8_t * out = a.host_maps;
        for (int k = 0; k < 3; k++) {
            const runtime::Status status = runtime::copy_memory(session, out, maps[k], map_bytes(pixels, k));
            if (!status) return status;
            out += map_bytes(pixels, k);
        }
        return {};
    }
};

using FineEntries =
    schedule::Sequence<schedule::Serial<Lap<fine_stat::kWorkspaceMicroseconds>>,
                       schedule::Bound<ImageCodesEntry, ImageConvolutionOf, ImageCodes, FirstCodes>,
                       schedule::Bound<Codes<64, 64>, ConvolutionOf<1, 1>, FirstCodes, FineMap<0>>,
                       schedule::Serial<Lap<fine_stat::kConvolutionsMicroseconds>>,
                       schedule::Bound<PoolSchedule, PoolOf<0>, FineMap<0>, PooledCodes<0>>,
                       schedule::Serial<Lap<fine_stat::kPoolsMicroseconds>>,
                       schedule::Bound<Codes<64, 128>, ConvolutionOf<2, 2>, PooledCodes<0>, HalfCodes>,
                       schedule::Bound<Codes<128, 128>, ConvolutionOf<3, 2>, HalfCodes, FineMap<1>>,
                       schedule::Serial<Lap<fine_stat::kConvolutionsMicroseconds>>,
                       schedule::Bound<PoolSchedule, PoolOf<1>, FineMap<1>, PooledCodes<1>>,
                       schedule::Serial<Lap<fine_stat::kPoolsMicroseconds>>,
                       schedule::Bound<Codes<128, 256>, ConvolutionOf<4, 4>, PooledCodes<1>, QuarterCodes<0>>,
                       schedule::Bound<Codes<256, 256>, ConvolutionOf<5, 4>, QuarterCodes<0>, QuarterCodes<1>>,
                       schedule::Bound<Codes<256, 256>, ConvolutionOf<6, 4>, QuarterCodes<1>, QuarterCodes<2>>,
                       schedule::Bound<Codes<256, 256>, ConvolutionOf<7, 4>, QuarterCodes<2>, FineMap<2>>,
                       schedule::Serial<Lap<fine_stat::kConvolutionsMicroseconds>>, schedule::Serial<HostMaps>>;

using FineGraph = schedule::Graph<FineValues, FineLayout, FineEntries>;

}

size_t fine_map_offset(int pixels, int scale_index) {
    size_t offset = 0;
    for (int k = 0; k < scale_index; k++) offset += map_bytes(pixels, k) + kSlack;
    return offset;
}

runtime::Status run_fine(runtime::Session & session, const FineArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    runtime::StageTimer call_timer(a.statistics);
    if (a.slot < 0 || a.slot >= rv::kImageSlots || a.image == nullptr || a.height < 16 || a.width < 16 ||
        a.height % 16 != 0 || a.width % 16 != 0 || a.height > 16 * rv::kMaximumPatchSide ||
        a.width > 16 * rv::kMaximumPatchSide) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int pixels = a.height * a.width;
    if (a.maps != nullptr &&
        static_cast<size_t>(a.map_bytes) != map_bytes(pixels, 0) + map_bytes(pixels, 1) + map_bytes(pixels, 2)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    FineValues values{};
    for (int k = 0; k < rv::kFineConvolutions; k++) {
        const runtime::Result<const uint8_t *> w = weights_of(session, a.references, k);
        if (!w) return std::unexpected(w.error());
        values.weights[k] = *w;
    }
    const runtime::Result<LayerWeights> image = layer_in_model(
        session, a.references + rv::kFineConvolutions * protocol::blob_references(convolution_part::kCount));
    if (!image) return std::unexpected(image.error());

    runtime::StageTimer timer(a.statistics);
    if (const runtime::Status allocated = allocate_fine(state, pixels); !allocated) return allocated;
    state->fine_ready[a.slot] = false;
    values.height = a.height;
    values.width = a.width;
    values.image = a.image;
    values.padding_codes = image->part<uint8_t>(image_part::kPadding);
    values.maps = state->fine[a.slot].get();
    values.host_maps = a.maps;
    values.timer = &timer;
    if (const runtime::Status status = FineGraph::run(use, values); !status) return status;
    state->fine_ready[a.slot] = true;
    call_timer.lap(fine_stat::kTotalMicroseconds);
    return {};
}

}
