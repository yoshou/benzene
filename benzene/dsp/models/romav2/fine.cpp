#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/modules/horizontal_band.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/int8_maps.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace convolution_part = protocol::romav2::convolution_part;
namespace image_part = protocol::romav2::image_part;
namespace convolution_int8 = kernels::convolution_int8;
using convolution_int8::kSlack;
using schedule::Reads;
using schedule::Writes;
using vector::Vector;

constexpr int kScale01BandRows = 12;

template <class T>
bool allocate_with_slack(runtime::HeapArray<T> & buffer, size_t bytes) {
    return runtime::allocate_bytes(buffer, bytes + kSlack);
}

size_t map_bytes(int pixels, int scale_index) {
    const int scale = 1 << scale_index;
    return static_cast<size_t>(pixels) / (scale * scale) * rv::kFineChannels[scale_index];
}

runtime::Status allocate_fine(State * state, int height, int width) {
    if (state->fine_height == height && state->fine_width == width) return {};
    state->fine_height = 0;
    state->fine_width = 0;
    const int pixels = height * width;
    for (int slot = 0; slot < rv::kImageSlots; slot++) {
        state->fine_ready[slot] = false;
        if (!allocate_with_slack(state->fine[slot], fine_map_offset(pixels, 3))) {
            return std::unexpected(runtime::Error::kNoMemory);
        }
    }
    state->fine_height = height;
    state->fine_width = width;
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

struct ConvolutionTag {};
using ConvolutionValues = int8_maps::Values<ConvolutionTag>;
using CodesUses = int8_maps::CodesUses<ConvolutionValues>;

struct ImageConvolutionValues : ConvolutionValues {
    const uint8_t * padding_codes;
};

struct BandImageValues : int8_maps::BandValues {
    const uint8_t * padding_codes;
};

template <int kChannels, int kColumns, int kStripRows = 0>
using LayerShape =
    convolution_int8::Shape<kChannels, 9, 1, kColumns, false, convolution_int8::kRowBlocks<kChannels, 9>, kStripRows>;

struct ImageLayout : int8_maps::Layout<LayerShape<rv::kImageChannels, rv::kFineChannels[0]>> {
    static Vector<uint8_t> padding(const ImageConvolutionValues & a, int) { return vector::load(a.padding_codes); }
};

struct BandImageLayout : int8_maps::BandLayout<LayerShape<rv::kImageChannels, rv::kFineChannels[0], 16>> {
    static Vector<uint8_t> padding(const BandImageValues & a, int) { return vector::load(a.padding_codes); }
};

template <int kChannels, int kColumns, int kStripRows = 0>
using Codes = int8_maps::SaturatedCodesEntry<CodesUses, int8_maps::Layout<LayerShape<kChannels, kColumns, kStripRows>>>;

using ImageCodesEntry = int8_maps::SaturatedCodesEntry<int8_maps::CodesUses<ImageConvolutionValues>, ImageLayout>;

using BandImageEntry = int8_maps::SaturatedStripCodesSchedule<int8_maps::BandUses<BandImageValues>, BandImageLayout>;

template <int kChannels, int kColumns, int kStripRows = 8, int kRing = 3>
using BandCodes =
    int8_maps::SaturatedStripCodesSchedule<int8_maps::BandUses<>,
                                           int8_maps::BandLayout<LayerShape<kChannels, kColumns, kStripRows>>, kRing>;

template <int kChannels, int kColumns, int kStripRows = 8, int kRing = 3>
using DualBandCodes =
    int8_maps::SaturatedStripCodesSchedule<int8_maps::DualBandUses<>,
                                           int8_maps::DualBandLayout<LayerShape<kChannels, kColumns, kStripRows>>,
                                           kRing>;

struct BandImageOf {
    static BandImageValues of(const FineValues & a, const horizontal_band::Window & window) {
        return {int8_maps::band_values(window, a.weights[0]), a.padding_codes};
    }
};

template <int kLayer>
struct BandConvolutionOf {
    static int8_maps::BandValues of(const FineValues & a, const horizontal_band::Window & window) {
        return int8_maps::band_values(window, a.weights[kLayer]);
    }
};

template <int kLayer>
struct DualBandConvolutionOf {
    static int8_maps::DualBandValues of(const FineValues & a, const horizontal_band::Window & window) {
        return int8_maps::dual_band_values(window, a.weights[kLayer]);
    }
};

using Scale01Band = horizontal_band::Chain<
    FineValues, ImageCodes, PooledCodes<1>, rv::kImageChannels, kScale01BandRows,
    horizontal_band::Stage<BandImageEntry, BandImageOf, rv::kFineChannels[0]>,
    horizontal_band::DualStage<DualBandCodes<64, 64, 8, 3>, DualBandConvolutionOf<1>, FineMap<0>, rv::kFineChannels[0],
                               1, 2>,
    horizontal_band::Stage<BandCodes<64, 128, 8, 3>, BandConvolutionOf<2>, rv::kFineChannels[1]>,
    horizontal_band::DualStage<DualBandCodes<128, 128, 8, 2>, DualBandConvolutionOf<3>, FineMap<1>,
                               rv::kFineChannels[1], 1, 2>>;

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

template <int kScale>
struct PoolOf {
    static int8_maps::PoolValues of(const FineValues & a) {
        return {a.height >> kScale, a.width >> kScale, rv::kFineChannels[kScale], rv::kFineChannels[kScale]};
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
    schedule::Sequence<Scale01Band::Entries,
                       schedule::Bound<Codes<128, 256, 0>, ConvolutionOf<4, 4>, PooledCodes<1>, QuarterCodes<0>>,
                       schedule::Bound<Codes<256, 256, 0>, ConvolutionOf<5, 4>, QuarterCodes<0>, QuarterCodes<1>>,
                       schedule::Bound<Codes<256, 256, 0>, ConvolutionOf<6, 4>, QuarterCodes<1>, QuarterCodes<2>>,
                       schedule::Bound<Codes<256, 256, 0>, ConvolutionOf<7, 4>, QuarterCodes<2>, FineMap<2>>,
                       schedule::Serial<HostMaps>>;

using SmallFineEntries =
    schedule::Sequence<schedule::Bound<ImageCodesEntry, ImageConvolutionOf, ImageCodes, FirstCodes>,
                       schedule::Bound<Codes<64, 64, 0>, ConvolutionOf<1, 1>, FirstCodes, FineMap<0>>,
                       schedule::Bound<int8_maps::PoolSchedule, PoolOf<0>, FineMap<0>, PooledCodes<0>>,
                       schedule::Bound<Codes<64, 128, 0>, ConvolutionOf<2, 2>, PooledCodes<0>, HalfCodes>,
                       schedule::Bound<Codes<128, 128, 0>, ConvolutionOf<3, 2>, HalfCodes, FineMap<1>>,
                       schedule::Bound<int8_maps::PoolSchedule, PoolOf<1>, FineMap<1>, PooledCodes<1>>,
                       schedule::Bound<Codes<128, 256, 0>, ConvolutionOf<4, 4>, PooledCodes<1>, QuarterCodes<0>>,
                       schedule::Bound<Codes<256, 256, 0>, ConvolutionOf<5, 4>, QuarterCodes<0>, QuarterCodes<1>>,
                       schedule::Bound<Codes<256, 256, 0>, ConvolutionOf<6, 4>, QuarterCodes<1>, QuarterCodes<2>>,
                       schedule::Bound<Codes<256, 256, 0>, ConvolutionOf<7, 4>, QuarterCodes<2>, FineMap<2>>,
                       schedule::Serial<HostMaps>>;

using FineGraph = schedule::Graph<FineValues, FineLayout, FineEntries>;
using SmallFineGraph = schedule::Graph<FineValues, FineLayout, SmallFineEntries>;

}

size_t fine_map_offset(int pixels, int scale_index) {
    size_t offset = 0;
    for (int k = 0; k < scale_index; k++) offset += map_bytes(pixels, k) + kSlack;
    return offset;
}

runtime::Status run_fine(runtime::Session & session, const FineArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    if (a.slot < 0 || a.slot >= rv::kImageSlots || a.image == nullptr ||
        reinterpret_cast<uintptr_t>(a.image) % 128 != 0 || a.height < 16 || a.width < 16 || a.height % 16 != 0 ||
        a.width % 16 != 0 || a.height > 16 * rv::kMaximumPatchSide || a.width > 16 * rv::kMaximumPatchSide) {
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

    if (const runtime::Status allocated = allocate_fine(state, a.height, a.width); !allocated) return allocated;
    state->fine_ready[a.slot] = false;
    values.height = a.height;
    values.width = a.width;
    values.image = a.image;
    values.padding_codes = image->part<uint8_t>(image_part::kPadding);
    values.maps = state->fine[a.slot].get();
    values.host_maps = a.maps;
    const runtime::Status status = a.width >= 128 ? FineGraph::run(use, values) : SmallFineGraph::run(use, values);
    if (!status) return status;
    state->fine_ready[a.slot] = true;
    return {};
}

}
