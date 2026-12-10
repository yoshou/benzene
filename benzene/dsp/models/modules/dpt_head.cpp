#include "dsp/models/modules/dpt_head.h"

#include <cstddef>
#include <cstdint>

namespace benzene::models::dpt_head {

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

namespace {

struct FrameValues : Geometry {
    const HeadWeights * head;
    const _Float16 * kept[kKeptOutputs];
    int frames;
    int frame_tokens;
    int first_token;
    int channels;
    const float * positions;
    float * out;
};

struct FrameLayout {
    static constexpr FrameValues planned() {
        FrameValues a{};
        static_cast<Geometry &>(a) = image_geometry(28, 37, 14);
        a.frames = 8;
        return a;
    }
};

struct Frames {
    static constexpr int count(const FrameValues & a) { return a.frames; }
};

struct Frame {
    static PredictionValues of(const FrameValues & a, int frame) {
        const LayerWeights & misc = a.head->parts[convolution::kCount];
        PredictionValues values{};
        static_cast<Geometry &>(values) = a;
        values.head = a.head;
        for (int k = 0; k < kKeptOutputs; k++) values.kept[k] = a.kept[k];
        values.first_token = frame * a.frame_tokens + a.first_token;
        values.norm_gamma = misc.part<float>(prediction_part::kNormGamma);
        values.norm_beta = misc.part<float>(prediction_part::kNormBeta);
        values.positions = a.positions;
        values.channels = a.channels;
        values.out = a.out + static_cast<size_t>(frame) * a.height * a.width * a.channels;
        return values;
    }
};

using PredictionGraph = schedule::Graph<
    FrameValues, FrameLayout,
    schedule::Sequence<schedule::Repeat<Frames, schedule::With<Frame, PredictionEntries<kPredictionTokenWidth>>>>>;

using W8a8PredictionGraph = schedule::Graph<
    FrameValues, FrameLayout,
    schedule::Sequence<schedule::Repeat<Frames, schedule::With<Frame, W8a8PredictionEntries<kPredictionTokenWidth>>>>>;

template <class Graph>
runtime::Status run_prediction_graph(const schedule::GraphUse & use, const PredictionArguments & a,
                                     const HeadWeights & head) {
    FrameValues values{};
    static_cast<Geometry &>(values) = image_geometry(a.patch_rows, a.patch_columns, a.patch_size);
    values.head = &head;
    for (int k = 0; k < kKeptOutputs; k++) values.kept[k] = a.kept[k];
    values.frames = a.frames;
    values.frame_tokens = a.frame_tokens;
    values.first_token = a.first_token;
    values.channels = a.channels;
    values.positions = a.position_tables;
    values.out = a.out;
    return Graph::run(use, values);
}

bool prediction_usable(const PredictionArguments & a) {
    bool usable = (a.channels == 2 || a.channels == 4) && a.position_tables != nullptr && a.out != nullptr &&
                  a.frames >= 1 && a.frame_tokens >= 1 && a.first_token >= 0 && a.patch_rows >= 1 &&
                  a.patch_columns >= 1 && a.patch_size >= 1;
    for (int k = 0; k < kKeptOutputs; k++) usable = usable && a.kept[k] != nullptr;
    return usable;
}

}

runtime::Status run_prediction(const schedule::GraphUse & use, const PredictionArguments & a) {
    if (!prediction_usable(a)) return std::unexpected(runtime::Error::kBadParameter);
    HeadWeights head{};
    if (const runtime::Status loaded = load_head(use.session(), a.references, &head); !loaded) return loaded;
    return run_prediction_graph<PredictionGraph>(use, a, head);
}

runtime::Status run_prediction_w8a8(const schedule::GraphUse & use, const PredictionArguments & a) {
    if (!prediction_usable(a)) return std::unexpected(runtime::Error::kBadParameter);
    HeadWeights head{};
    if (const runtime::Status loaded = load_head_w8a8(use.session(), a.references, &head); !loaded) return loaded;
    return run_prediction_graph<W8a8PredictionGraph>(use, a, head);
}

}
