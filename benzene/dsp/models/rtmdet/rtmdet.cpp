#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/cspnext/graphs.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/rtmdet/graphs.h"
#include "dsp/models/rtmdet/rtmdet.h"
#include "dsp/models/rtmdet/state.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::rtmdet {
namespace {

using namespace cspnext;
namespace rtm = protocol::rtmdet;
namespace cproto = protocol::cspnext;
namespace hop = rtm::head_out_part;

struct LoadedModel {
    ConvRef convs[rtm::kSatConvs];
    DwRef dws[rtm::kDwConvs];
    AddRef adds[rtm::kResAdds];
    CaRef cas[rtm::kChannelAttns];
    HeadOutRef head_out;
};

runtime::Status load_model(const runtime::Session & session, const int32_t * refs, LoadedModel * m) {
    const int32_t * at = refs;
    for (int i = 0; i < rtm::kSatConvs; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->convs[i] = conv_ref(*lw);
        at += protocol::blob_references(cproto::sat_conv_part::kCount);
    }
    for (int i = 0; i < rtm::kDwConvs; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->dws[i] = dw_ref(*lw);
        at += protocol::blob_references(cproto::dw5x5_part::kCount);
    }
    for (int i = 0; i < rtm::kResAdds; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->adds[i] = add_ref(*lw);
        at += protocol::blob_references(cproto::add_part::kCount);
    }
    for (int i = 0; i < rtm::kChannelAttns; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->cas[i] = ca_ref(*lw);
        at += protocol::blob_references(cproto::ca_part::kCount);
    }
    const auto ho = layer_in_model(session, at);
    if (!ho) return std::unexpected(ho.error());
    m->head_out = {ho->part<float>(hop::kClsWeights), ho->part<float>(hop::kClsBias), ho->part<float>(hop::kRegWeights),
                   ho->part<float>(hop::kRegBias), ho->part<float>(hop::kInQ)};
    return {};
}

}

runtime::Status run(runtime::Session & session, const Arguments & a) {
    if (a.references == nullptr || a.images == nullptr || a.cls_logits == nullptr || a.reg_dists == nullptr ||
        a.batch <= 0 || a.batch > rtm::kMaxBatch) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LoadedModel m{};
    if (auto s = load_model(session, a.references, &m); !s) return s;

    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (auto s = state->ensure(a.batch); !s) return s;

    const schedule::GraphUse use(session);
    if (auto s = use.status(); !s) return s;

    const BackboneValues bb{
        .batch = a.batch,
        .images = a.images,
        .c3_ddr = state->c3.get(),
        .c4_ddr = state->c4.get(),
        .c5_ddr = state->c5.get(),
        .convs = m.convs,
        .dws = m.dws,
        .adds = m.adds,
        .cas = m.cas,
    };

    const NeckHeadValues nh{
        .batch = a.batch,
        .c3_ddr = state->c3.get(),
        .c4_ddr = state->c4.get(),
        .c5_ddr = state->c5.get(),
        .cls_out = a.cls_logits,
        .reg_out = a.reg_dists,
        .convs = m.convs,
        .dws = m.dws,
        .adds = m.adds,
        .cas = m.cas,
        .head_out = m.head_out,
    };

    const runtime::HmxHold hmx_hold(session);
    if (auto s = run_backbone(use, bb); !s) return s;
    return run_neck_head(use, nh);
}

}
