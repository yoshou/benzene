#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/yolo11m_seg/graphs.h"
#include "dsp/models/yolo11m_seg/state.h"
#include "dsp/models/yolo11m_seg/yolo11m_seg.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::yolo11m_seg {
namespace {

namespace yolo = protocol::yolo11m_seg;

runtime::Status load_model(const runtime::Session & session, const int32_t * refs, LoadedModel * m) {
    const int32_t * at = refs;
    for (int i = 0; i < yolo::kSatConvs; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->convs[i] = {lw->part<uint8_t>(yolo::sat_conv_part::kWeights),
                       lw->part<uint8_t>(yolo::sat_conv_part::kOutputBlocks),
                       lw->part<uint8_t>(yolo::sat_conv_part::kAux), lw->part<uint8_t>(yolo::sat_conv_part::kPadCodes)};
        at += protocol::blob_references(yolo::sat_conv_part::kCount);
    }
    for (int i = 0; i < yolo::kFastAdds; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->adds[i] = {lw->part<uint8_t>(yolo::add_part::kParams)};
        at += protocol::blob_references(yolo::add_part::kCount);
    }
    for (int i = 0; i < yolo::kPsaLinears; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        const float * sb = lw->part<float>(yolo::w8a8_linear_part::kScalesBias);
        const int n_cols = (i == 0 || i == 2) ? yolo::kPsaFfnDim : yolo::kPsaHidden;
        m->psa_lins[i] = {lw->part<uint8_t>(yolo::w8a8_linear_part::kStream), sb, sb + n_cols,
                          lw->part<float>(yolo::w8a8_linear_part::kInvSmooth)};
        at += protocol::blob_references(yolo::w8a8_linear_part::kCount);
    }
    {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->psa_meta = {lw->part<float>(yolo::psa_meta_part::kInDq), lw->part<float>(yolo::psa_meta_part::kOutQ),
                       lw->part<_Float16>(yolo::psa_meta_part::kPeWeights),
                       lw->part<_Float16>(yolo::psa_meta_part::kPeBias)};
        at += protocol::blob_references(yolo::psa_meta_part::kCount);
    }
    for (int i = 0; i < yolo::kHeadI32; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        const float * sb = lw->part<float>(yolo::i32_conv_part::kScalesBias);
        const int n_cols = (i < 3) ? 64 : ((i < 6) ? yolo::kClassesPad : yolo::kMasks);
        m->head_i32[i] = {lw->part<uint8_t>(yolo::i32_conv_part::kStream), sb, sb + n_cols};
        at += protocol::blob_references(yolo::i32_conv_part::kCount);
    }
    {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->proto_q = lw->part<float>(yolo::proto_meta_part::kProtoQ);
    }
    return {};
}

}

runtime::Status run(runtime::Session & session, const Arguments & a) {
    if (a.references == nullptr || a.images == nullptr || a.reg_dists == nullptr || a.cls_logits == nullptr ||
        a.mask_coeffs == nullptr || a.protos_u8 == nullptr || a.proto_q == nullptr || a.batch <= 0 ||
        a.batch > yolo::kMaxBatch) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (auto s = state->ensure(a.batch); !s) return s;

    const int slot0 = a.references[0];
    const uint8_t * s0_base = session.model_mapped(slot0) ? session.model_base(slot0) : nullptr;
    const uint32_t s0_bytes = session.model_mapped(slot0) ? session.model_bytes(slot0) : 0;
    const bool hit = state->model_cached && s0_base != nullptr && state->cached_slot0_base == s0_base &&
                     state->cached_slot0_bytes == s0_bytes &&
                     std::memcmp(state->cached_refs, a.references, sizeof(state->cached_refs)) == 0;
    if (!hit) {
        if (auto s = load_model(session, a.references, &state->model); !s) return s;
        state->cached_slot0_base = s0_base;
        state->cached_slot0_bytes = s0_bytes;
        std::memcpy(state->cached_refs, a.references, sizeof(state->cached_refs));
        state->model_cached = true;
    }
    const LoadedModel & m = state->model;

    const schedule::GraphUse use(session);
    if (auto s = use.status(); !s) return s;

    for (int i = 0; i < 2 * yolo::kMasks; i++) a.proto_q[i] = m.proto_q[i];

    const BackboneValues bb{
        .batch = a.batch,
        .images = a.images,
        .p3_ddr = state->p3,
        .m5_ddr = state->m5,
        .p4_ddr = state->p4,
        .p5_ddr = state->p5,
        .convs = m.convs,
        .adds = m.adds,
        .psa_lins = m.psa_lins,
        .psa_meta = m.psa_meta,
    };

    const NeckHeadValues nh{
        .batch = a.batch,
        .p3_ddr = state->p3,
        .p4_ddr = state->p4,
        .p5_ddr = state->p5,
        .n4_ddr = state->n4,
        .m17_ddr = state->m17,
        .reg_out = a.reg_dists,
        .cls_out = a.cls_logits,
        .mc_out = a.mask_coeffs,
        .protos_u8_out = a.protos_u8,
        .convs = m.convs,
        .adds = m.adds,
        .head_i32 = m.head_i32,
    };

    const runtime::HmxHold hmx_hold(session);
    if (auto s = run_backbone(use, bb); !s) return s;
    return run_neck_head(use, nh);
}

}
