#include <cstddef>
#include <cstdint>

#include "dsp/kernels/native_int8.h"
#include "dsp/kernels/convolution_int8.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/romav2/romav2.h"
#include "dsp/models/romav2/state.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/native_int8.h"
#include "benzene/protocol.h"

namespace benzene::models::romav2 {
namespace {

namespace rv = protocol::romav2;
namespace fine_part = protocol::romav2::fine_part;
namespace image_part = protocol::romav2::image_part;
namespace convolution_int8 = kernels::convolution_int8;
namespace native = kernels::native_int8;
namespace native_int8 = tile::native_int8;
using convolution_int8::kSlack;
using schedule::Reads;
using schedule::Writes;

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

struct FineValues {
    int height;
    int width;
    const uint8_t * image;
    const uint8_t * padding_codes;
    native::Weights weights[rv::kFineConvolutions];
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

struct ImageCodes {
    using Element = uint8_t;
    static uint8_t * address(const FineValues & a) { return const_cast<uint8_t *>(a.image); }
};

template <int kScale>
struct FineMap {
    using Element = uint8_t;
    static uint8_t * address(const FineValues & a) { return a.maps + fine_map_offset(a.height * a.width, kScale); }
};

struct NativePooled1 : schedule::Tensor<uint8_t> {
    static constexpr size_t bytes(const FineValues & a) {
        return native_int8::native_map_bytes(a.height / 4, a.width / 4, rv::kFineChannels[1]);
    }
};

using Scale01Values = native::RowValues<4>;
using Scale01Uses =
    schedule::Placed<Scale01Values, Reads<ImageCodes>, Writes<FineMap<0>>, Writes<FineMap<1>>, Writes<NativePooled1>>;
using ImageRows = native::HwcRows<rv::kImageChannels, 8, true, true>;
using FullRows = native::Rows<rv::kFineChannels[0], 8, 1, true>;
using FullPool = native::PooledRows<rv::kFineChannels[0], 8, 2, true>;
using HalfRows = native::Rows<rv::kFineChannels[1], 8, 2, true>;
using HalfPool = native::RowResult<NativePooled1, rv::kFineChannels[1], true>;
using Scale01Schedule = native::RowGraph<Scale01Uses, 2, 8, native::Read<Scale01Uses, ImageCodes, ImageRows>,
                                         native::Convolution<Scale01Uses, 0, ImageRows, FullRows>,
                                         native::Convolution<Scale01Uses, 1, FullRows, FullPool, 4, FineMap<0>>,
                                         native::Convolution<Scale01Uses, 2, FullPool, HalfRows>,
                                         native::Convolution<Scale01Uses, 3, HalfRows, HalfPool, 4, FineMap<1>>>;

struct Scale01Backbone {
    static Scale01Values of(const FineValues & a) {
        return {a.height, a.width, {a.weights[0], a.weights[1], a.weights[2], a.weights[3]}, a.padding_codes};
    }
};

using QuarterValues = native::RowValues<4>;
using QuarterUses = schedule::Placed<QuarterValues, Reads<NativePooled1>, Writes<FineMap<2>>>;
using QuarterInput = native::Rows<rv::kFineChannels[1], 8, 1, true>;
struct QuarterA : native::Rows<rv::kFineChannels[2], 8, 1, true> {};
struct QuarterB : native::Rows<rv::kFineChannels[2], 8, 1, true> {};
struct QuarterC : native::Rows<rv::kFineChannels[2], 8, 1, true> {};
using QuarterOutput = native::RowResult<FineMap<2>, rv::kFineChannels[2], false, true>;
using QuarterSchedule = native::RowGraph<QuarterUses, 1, 1, native::Read<QuarterUses, NativePooled1, QuarterInput>,
                                         native::Convolution<QuarterUses, 0, QuarterInput, QuarterA, 3>,
                                         native::Convolution<QuarterUses, 1, QuarterA, QuarterB, 3>,
                                         native::Convolution<QuarterUses, 2, QuarterB, QuarterC, 3>,
                                         native::Convolution<QuarterUses, 3, QuarterC, QuarterOutput, 3>>;

struct QuarterBackbone {
    static QuarterValues of(const FineValues & a) {
        return {a.height / 4, a.width / 4, {a.weights[4], a.weights[5], a.weights[6], a.weights[7]}};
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

using FineEntries = schedule::Sequence<
    schedule::Bound<Scale01Schedule, Scale01Backbone, ImageCodes, FineMap<0>, FineMap<1>, NativePooled1>,
    schedule::Bound<QuarterSchedule, QuarterBackbone, NativePooled1, FineMap<2>>, schedule::Serial<HostMaps>>;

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
    constexpr int kStride = protocol::blob_references(fine_part::kCount);
    for (int k = 0; k < rv::kFineConvolutions; k++) {
        const auto layer = layer_in_model(session, a.references + k * kStride);
        if (!layer) return std::unexpected(layer.error());
        values.weights[k] = {layer->part<uint8_t>(fine_part::kWeights), layer->part<uint8_t>(fine_part::kOutput)};
    }
    const auto image = layer_in_model(session, a.references + rv::kFineConvolutions * kStride);
    if (!image) return std::unexpected(image.error());

    if (const runtime::Status allocated = allocate_fine(state, a.height, a.width); !allocated) return allocated;
    state->fine_ready[a.slot] = false;
    values.height = a.height;
    values.width = a.width;
    values.image = a.image;
    values.padding_codes = image->part<uint8_t>(image_part::kPadding);
    values.maps = state->fine[a.slot].get();
    values.host_maps = a.maps;
    const runtime::Status status = FineGraph::run(use, values);
    if (!status) return status;
    state->fine_ready[a.slot] = true;
    return {};
}

}
