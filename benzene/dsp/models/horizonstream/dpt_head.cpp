#include "dsp/models/horizonstream/horizonstream.h"
#include "dsp/models/horizonstream/state.h"
#include "dsp/models/modules/dpt_head.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::horizonstream {

using protocol::horizonstream::kPatchSize;

runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & a) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const int height = state->patch_rows * kPatchSize;
    const int width = state->patch_columns * kPatchSize;
    if (state->frames < 1 || a.out_values != state->frames * height * width * 2 ||
        a.position_values != dpt_head::position_table_values(state->patch_rows, state->patch_columns, kPatchSize)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    static_assert(kKeptOutputs == dpt_head::kKeptOutputs && kKeptWidth == dpt_head::kPredictionTokenWidth);
    dpt_head::PredictionArguments prediction{};
    prediction.references = a.references;
    for (int k = 0; k < kKeptOutputs; k++) prediction.kept[k] = state->kept[k].get();
    prediction.frames = state->frames;
    prediction.frame_tokens = state->patch_tokens;
    prediction.first_token = 1;
    prediction.patch_rows = state->patch_rows;
    prediction.patch_columns = state->patch_columns;
    prediction.patch_size = kPatchSize;
    prediction.position_tables = a.position_tables;
    prediction.channels = 2;
    prediction.out = a.out;
    return dpt_head::run_prediction(use, prediction);
}

}
