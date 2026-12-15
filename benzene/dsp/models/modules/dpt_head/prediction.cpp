#include "dsp/models/modules/dpt_head/prediction.h"
#include "dsp/models/modules/dpt_head/trunk.h"

namespace benzene::models::dpt_head {
namespace {

template <int kWidth>
using PredictionEntries =
    schedule::Sequence<TrunkEntries<kWidth>,
                       PositionedResampleEntries<kHeadFeatures, ImageOf, HeadFeatures, ImageFeatures>,
                       FusedPredictionEntry>;

using PredictionGraph = schedule::Graph<
    FrameValues, FrameLayout,
    schedule::Sequence<schedule::Repeat<Frames, schedule::With<Frame, PredictionEntries<kPredictionTokenWidth>>>>>;

}

runtime::Status run_prediction(const schedule::GraphUse & use, const PredictionArguments & a) {
    if (!prediction_usable(a)) return std::unexpected(runtime::Error::kBadParameter);
    HeadWeights head{};
    if (const runtime::Status loaded = load_head(use.session(), a.references, &head); !loaded) return loaded;
    return run_prediction_graph<PredictionGraph>(use, a, head);
}

}
