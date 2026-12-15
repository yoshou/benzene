#include "dsp/models/modules/dpt_head/prediction.h"
#include "dsp/models/modules/dpt_head/trunk_w8a8.h"

namespace benzene::models::dpt_head {
namespace {

template <int kWidth>
using W8a8PredictionEntries =
    schedule::Sequence<W8a8TrunkEntries<kWidth>,
                       PositionedResampleEntries<kHeadFeatures, ImageOf, HeadFeatures, ImageFeatures>,
                       FusedPredictionEntry>;

using W8a8PredictionGraph = schedule::Graph<
    FrameValues, FrameLayout,
    schedule::Sequence<schedule::Repeat<Frames, schedule::With<Frame, W8a8PredictionEntries<kPredictionTokenWidth>>>>>;

}

runtime::Status run_prediction_w8a8(const schedule::GraphUse & use, const PredictionArguments & a) {
    if (!prediction_usable(a)) return std::unexpected(runtime::Error::kBadParameter);
    HeadWeights head{};
    if (const runtime::Status loaded = load_head_w8a8(use.session(), a.references, &head); !loaded) return loaded;
    return run_prediction_graph<W8a8PredictionGraph>(use, a, head);
}

}
