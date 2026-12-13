#include <cmath>
#include <cstddef>
#include <cstdint>

#include "dsp/models/abot_recon/abot_recon.h"
#include "dsp/models/abot_recon/head_decoder.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::abot_recon {
namespace {

using protocol::abot_recon::kPatchSize;
using protocol::abot_recon::kPointChannels;
using vector::Vector;

constexpr int kPixels = kPatchSize * kPatchSize;

constexpr int padded_columns(int channels) {
    return (channels * kPixels + 31) / 32 * 32;
}

struct PredictionValues : HeadValues {
    float * out;
};

template <int kChannels>
struct PredictionRows : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const vt::Geometry & g) {
        return static_cast<size_t>(g.patch_rows) * g.patch_columns * padded_columns(kChannels) * sizeof(float);
    }
};

template <int kChannels>
struct PredictionOf {
    static fp16_maps::Values<conv::ToF32Rows<padded_columns(kChannels)>> of(const HeadValues & a) {
        const int patches = a.patch_rows * a.patch_columns;
        return {1, patches, 1, patches, a.head.part<uint8_t>(head_part::kPredictionWeights), {},
                static_cast<size_t>(kRegisterTokens) * kHidden};
    }
};

template <int kChannels>
using PixelUses = schedule::Placed<PredictionValues, Reads<PredictionRows<kChannels>>>;

template <int kChannels>
struct WritePixels {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const PredictionValues & a) { return a.patch_rows; }

    static void run(const PixelUses<kChannels> & a, schedule::Unit unit) {
        const int patch_row = unit.index;
        const int patch_columns = a.patch_columns;
        const int width = patch_columns * kPatchSize;
        const float * prediction = a.template read<PredictionRows<kChannels>>();
        constexpr int kColumns = padded_columns(kChannels);
        for (int j = 0; j < patch_columns; j++) {
            const float * patch = prediction + static_cast<size_t>(patch_row * patch_columns + j) * kColumns;
            for (int ky = 0; ky < kPatchSize; ky++) {
                const size_t first = static_cast<size_t>(patch_row * kPatchSize + ky) * width + j * kPatchSize;
                for (int kx = 0; kx < kPatchSize; kx++) {
                    const int pixel = ky * kPatchSize + kx;
                    if constexpr (kChannels == kPointChannels) {
                        const float log_depth = patch[2 * kPixels + pixel];
                        const float z = expf(log_depth < 10.0f ? log_depth : 10.0f);
                        float * point = a.out + (first + kx) * kPointChannels;
                        point[0] = patch[pixel] * z;
                        point[1] = patch[kPixels + pixel] * z;
                        point[2] = z;
                    } else {
                        a.out[first + kx] = 1.0f / (1.0f + expf(-patch[pixel]));
                    }
                }
            }
        }
    }
};

template <int kChannels>
using PixelSchedule = schedule::WorkerPipeline<PixelUses<kChannels>, WritePixels<kChannels>>;

struct PointValues : vt::Geometry {
    const LayerWeights * blocks[2];
    LayerWeights heads[2];
    float * outputs[2];
    const _Float16 * decoder_rows;
};

struct PointLayout {
    static constexpr PointValues planned() {
        PointValues a{};
        static_cast<vt::Geometry &>(a) = head_geometry(kPlannedPatchRows, kPlannedPatchColumns);
        return a;
    }
};

template <int kHead>
struct PointHeadOf {
    static PredictionValues of(const PointValues & a) {
        return {{a, a.blocks[kHead], a.heads[kHead], a.decoder_rows}, a.outputs[kHead]};
    }
};

template <int kHead, int kChannels>
using PointHeadEntries = schedule::With<
    PointHeadOf<kHead>, HeadDecoderEntries<kHidden>,
    fp16_maps::ConvolutionEntries<conv::Shape<kHidden, 1, 1, 1, padded_columns(kChannels), 4, false, true>,
                                  conv::ToF32Rows<padded_columns(kChannels)>, PredictionOf<kChannels>,
                                  HeadOutputRows<kHidden>, PredictionRows<kChannels>>,
    schedule::Bound<PixelSchedule<kChannels>, schedule::Value<PredictionValues>, PredictionRows<kChannels>>>;

using PointGraph =
    schedule::Graph<PointValues, PointLayout,
                    schedule::Sequence<schedule::Serial<vt::FrameRowTables>, schedule::Serial<vt::FramePositionTable>,
                                       PointHeadEntries<0, kPointChannels>, PointHeadEntries<1, 1>>>;

}

runtime::Status run_point_head(runtime::Session & session, const PointHeadArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int pixels = state->patches * kPixels;
    if (!state->output_ready || a.point_values != pixels * kPointChannels || a.confidence_values != pixels) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights blocks[2][kHeadBlocks];
    PointValues values{};
    static_cast<vt::Geometry &>(values) = head_geometry(state->patch_rows, state->patch_columns);
    if (const runtime::Status fit = segments_fit<FrameSegments<segment_attention::Unweighted>>(values); !fit) {
        return fit;
    }
    const int32_t * references[2] = {a.point, a.confidence};
    for (int head = 0; head < 2; head++) {
        const runtime::Status resolved = head_layers(session, references[head], blocks[head], values.heads[head]);
        if (!resolved) return resolved;
        values.blocks[head] = blocks[head];
    }
    values.outputs[0] = a.points;
    values.outputs[1] = a.confidence_out;
    values.decoder_rows = state->output.get();
    return PointGraph::run(use, values);
}

}
