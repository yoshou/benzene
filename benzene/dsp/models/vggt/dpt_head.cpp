#include "dsp/models/modules/dpt_head.h"
#include "dsp/models/vggt/vggt.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::vggt {

using protocol::vggt::kKeptOutputs;
using protocol::vggt::kKeptOutputWidth;
using protocol::vggt::kPatchSize;
using protocol::vggt::kSpecialTokens;

static_assert(kKeptOutputs == dpt_head::kKeptOutputs);

runtime::Status run_dpt_head(runtime::Session & session, const DptHeadArguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    const KeptOutputs kept = kept_outputs(session);
    if (kept.outputs[0] == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    if ((arguments.channels != 2 && arguments.channels != 4) ||
        arguments.out_values !=
            kept.frames * kept.patch_rows * kPatchSize * kept.patch_columns * kPatchSize * arguments.channels ||
        arguments.position_values != dpt_head::position_table_values(kept.patch_rows, kept.patch_columns, kPatchSize)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }

    static_assert(kKeptOutputWidth == dpt_head::kPredictionTokenWidth);
    dpt_head::PredictionArguments a{};
    a.references = arguments.references;
    for (int k = 0; k < kKeptOutputs; k++) a.kept[k] = kept.outputs[k];
    a.frames = kept.frames;
    a.frame_tokens = kept.tokens_per_frame;
    a.first_token = kSpecialTokens;
    a.patch_rows = kept.patch_rows;
    a.patch_columns = kept.patch_columns;
    a.patch_size = kPatchSize;
    a.position_tables = arguments.position_tables;
    a.channels = arguments.channels;
    a.out = arguments.out;
    return arguments.w8a8 ? dpt_head::run_prediction_w8a8(use, a) : dpt_head::run_prediction(use, a);
}

}
