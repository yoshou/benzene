#include "dsp/models/anysplat/anysplat.h"

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/kernels/convolution_fp16.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/dpt_head.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/models/vggt/vggt.h"
#include "dsp/runtime/cache.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::anysplat {
namespace {

namespace conv = kernels::convolution_fp16;
namespace convolution = protocol::dpt_head::convolution;
namespace head_part = protocol::anysplat::gaussian_head_part;
using dpt_head::ImageFeatures;
using dpt_head::ImageGrid;
using dpt_head::kHeadFeatures;
using protocol::anysplat::kGaussianOutputChannels;
using protocol::anysplat::kMergerInputs;
using protocol::anysplat::kMergerKernel;
using protocol::anysplat::kMergerStrip;
using protocol::vggt::kKeptOutputWidth;
using protocol::vggt::kPatchSize;
using protocol::vggt::kSpecialTokens;
using schedule::Reads;
using schedule::Writes;

constexpr int kHalf = kMergerKernel / 2;
static_assert(kMergerInputs == kMergerKernel * kMergerStrip && 3 * kMergerKernel <= kMergerStrip);
static_assert(protocol::vggt::kKeptOutputs == dpt_head::kKeptOutputs);

struct GaussianValues : dpt_head::TrunkValues {
    const uint8_t * image;
    const uint8_t * merger_weights;
    const uint8_t * output_weights;
    _Float16 * out;
};

template <class... Edges>
using Gaussian = schedule::Placed<GaussianValues, Edges...>;

struct GaussianLayout {
    static constexpr GaussianValues planned() {
        GaussianValues a{};
        static_cast<dpt_head::Geometry &>(a) = dpt_head::image_geometry(32, 32, kPatchSize);
        return a;
    }
};

struct PixelValues : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const dpt_head::Geometry &) { return 256 * sizeof(_Float16); }
};

struct Strips : dpt_head::Map<ImageGrid, kMergerStrip, _Float16, schedule::Memory::kDdr> {};

struct GaussianHidden : dpt_head::Map<ImageGrid, kHeadFeatures> {};

struct HostImage {
    static runtime::Status run(const GaussianValues & a) {
        runtime::invalidate_host_input(a.image, static_cast<size_t>(3) * a.height * a.width);
        return {};
    }
};

struct PixelValueTable {
    static runtime::Status run(const Gaussian<Writes<PixelValues>> & a) {
        _Float16 * values = a.write<PixelValues>();
        for (int u = 0; u < 256; u++) values[u] = static_cast<_Float16>(static_cast<float>(u) / 255.0f);
        return {};
    }
};

using StripUses = Gaussian<Reads<PixelValues>, Writes<Strips>>;

struct StripRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const GaussianValues & a) { return a.height; }

    static void run(const StripUses & a, schedule::Unit unit) {
        const int y = unit.index;
        const int height = a.height;
        const int width = a.width;
        const uint8_t * image = a.image;
        const _Float16 * pixel_values = a.read<PixelValues>();
        const _Float16 zero = static_cast<_Float16>(0.0f);
        _Float16 * strip = a.write<Strips>() + static_cast<size_t>(y) * width * kMergerStrip;
        for (int x = 0; x < width; x++, strip += kMergerStrip) {
            vector::store(strip, vector::Vector<_Float16>::zero());
            for (int c = 0; c < 3; c++) {
                const uint8_t * row = image + (static_cast<size_t>(c) * height + y) * width;
                _Float16 * values = strip + c * kMergerKernel;
                if (x >= kHalf && x + kHalf < width) {
                    for (int kx = 0; kx < kMergerKernel; kx++) values[kx] = pixel_values[row[x + kx - kHalf]];
                } else {
                    for (int kx = 0; kx < kMergerKernel; kx++) {
                        const int source = x + kx - kHalf;
                        values[kx] = source >= 0 && source < width ? pixel_values[row[source]] : zero;
                    }
                }
            }
        }
    }
};

using StripSchedule = schedule::WorkerPipeline<StripUses, StripRows>;

using FeatureRows = conv::ToRows<kHeadFeatures, false, true>;
using GaussianRows = conv::ToRows<kGaussianOutputChannels>;

struct MergerOf {
    static fp16_maps::ConvolutionArguments<FeatureRows> of(const Gaussian<Reads<Strips>, Writes<ImageFeatures>> & a) {
        return {a.read<Strips>(),
                a.height,
                a.width,
                a.height,
                a.width,
                a.merger_weights,
                {a.write<ImageFeatures>(), nullptr, nullptr}};
    }
};

struct GaussianHiddenOf {
    static fp16_maps::ConvolutionArguments<FeatureRows> of(
        const Gaussian<Reads<ImageFeatures>, Writes<GaussianHidden>> & a) {
        return dpt_head::convolution_arguments<FeatureRows, ImageGrid, ImageGrid>(
            a, convolution::kOutputConv2, a.read<ImageFeatures>(), {a.write<GaussianHidden>(), nullptr, nullptr});
    }
};

struct GaussianOutputOf {
    static fp16_maps::ConvolutionArguments<GaussianRows> of(const Gaussian<Reads<GaussianHidden>> & a) {
        return {a.read<GaussianHidden>(), a.height, a.width, a.height, a.width, a.output_weights,
                {a.out, nullptr, nullptr}};
    }
};

using GaussianEntries = schedule::Sequence<
    dpt_head::TrunkEntries<kKeptOutputWidth>, schedule::Serial<HostImage>, schedule::Serial<PixelValueTable>,
    StripSchedule,
    fp16_maps::ConvolutionEntries<conv::Shape<kMergerStrip, kMergerKernel, 1, 1, kHeadFeatures, 8>, FeatureRows,
                                  MergerOf>,
    dpt_head::ResampleEntries<kHeadFeatures, dpt_head::ImageSumOf>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHeadFeatures, 3, 3, 1, kHeadFeatures, 8>, FeatureRows, GaussianHiddenOf>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHeadFeatures, 1, 1, 1, kGaussianOutputChannels, 4, false, true>,
                                  GaussianRows, GaussianOutputOf>>;

using GaussianGraph = schedule::Graph<GaussianValues, GaussianLayout, GaussianEntries>;

}

runtime::Status run_gaussian_head(runtime::Session & session, const GaussianHeadArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const vggt::KeptOutputs kept = vggt::kept_outputs(session);
    const int pixels = kept.patch_rows * kPatchSize * kept.patch_columns * kPatchSize;
    if (kept.outputs[0] == nullptr || arguments.frame < 0 || arguments.frame >= kept.frames ||
        arguments.position_tables == nullptr ||
        arguments.position_values != dpt_head::position_table_values(kept.patch_rows, kept.patch_columns, kPatchSize) ||
        arguments.image == nullptr || arguments.image_values != 3 * pixels ||
        arguments.out_values != pixels * kGaussianOutputChannels ||
        reinterpret_cast<uintptr_t>(arguments.out) % 128 != 0) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    dpt_head::HeadWeights head{};
    if (const runtime::Status loaded = dpt_head::load_head(session, arguments.references, &head); !loaded) {
        return loaded;
    }
    const LayerWeights & own = head.parts[convolution::kCount];

    GaussianValues values{};
    static_cast<dpt_head::Geometry &>(values) =
        dpt_head::image_geometry(kept.patch_rows, kept.patch_columns, kPatchSize);
    values.head = &head;
    for (int k = 0; k < dpt_head::kKeptOutputs; k++) values.kept[k] = kept.outputs[k];
    values.first_token = arguments.frame * kept.tokens_per_frame + kSpecialTokens;
    values.norm_gamma = own.part<float>(head_part::kNormGamma);
    values.norm_beta = own.part<float>(head_part::kNormBeta);
    values.positions = arguments.position_tables;
    values.image = arguments.image;
    values.merger_weights = own.part<uint8_t>(head_part::kMergerWeights);
    values.output_weights = own.part<uint8_t>(head_part::kOutputWeights);
    values.out = arguments.out;
    return GaussianGraph::run(use, values);
}

}
