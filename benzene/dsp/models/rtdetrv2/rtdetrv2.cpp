#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/rtdetrv2/graphs.h"
#include "dsp/models/rtdetrv2/rtdetrv2.h"
#include "dsp/models/rtdetrv2/state.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {
namespace {

namespace rtd = protocol::rtdetrv2;

struct LoadedModel {
    LayerWeights sat_convs[rtd::kSatConvs];
    LayerWeights sat_linears[rtd::kSatLinears];
    LayerWeights i32_linears[rtd::kI32Linears];
    LayerWeights linears[rtd::kTotalLinears];
    LayerWeights aifi_meta;
    LayerWeights dec_common;
    LayerWeights dec_meta[rtd::kDecoderLayers];
};

runtime::Status load_model(runtime::Session & session, const int32_t * references, LoadedModel & out) {
    const int32_t * ref = references;
    constexpr int kConvStride = protocol::blob_references(rtd::sat_conv_part::kCount);
    if (const auto st = layers_in_model<kConvStride>(session, ref, rtd::kSatConvs, out.sat_convs); !st) return st;
    ref += rtd::kSatConvs * kConvStride;

    constexpr int kSatLinStride = protocol::blob_references(rtd::sat_linear_part::kCount);
    if (const auto st = layers_in_model<kSatLinStride>(session, ref, rtd::kSatLinears, out.sat_linears); !st) {
        return st;
    }
    ref += rtd::kSatLinears * kSatLinStride;

    constexpr int kI32LinStride = protocol::blob_references(rtd::i32_linear_part::kCount);
    if (const auto st = layers_in_model<kI32LinStride>(session, ref, rtd::kI32Linears, out.i32_linears); !st) {
        return st;
    }
    ref += rtd::kI32Linears * kI32LinStride;

    constexpr int kLinStride = protocol::blob_references(rtd::w8a8_linear_part::kCount);
    if (const auto st = layers_in_model<kLinStride>(session, ref, rtd::kTotalLinears, out.linears); !st) return st;
    ref += rtd::kTotalLinears * kLinStride;

    const auto aifi = layer_in_model(session, ref);
    if (!aifi) return std::unexpected(aifi.error());
    out.aifi_meta = *aifi;
    ref += protocol::blob_references(rtd::aifi_meta_part::kCount);

    const auto dc = layer_in_model(session, ref);
    if (!dc) return std::unexpected(dc.error());
    out.dec_common = *dc;
    ref += protocol::blob_references(rtd::dec_common_part::kCount);

    constexpr int kDecMetaStride = protocol::blob_references(rtd::dec_layer_meta_part::kCount);
    if (const auto st = layers_in_model<kDecMetaStride>(session, ref, rtd::kDecoderLayers, out.dec_meta); !st) {
        return st;
    }
    return {};
}

}

runtime::Status run(runtime::Session & session, const Arguments & a) {
    if (a.references == nullptr || a.images == nullptr || a.pred_logits == nullptr || a.pred_boxes == nullptr ||
        a.batch <= 0 || a.batch > rtd::kMaxBatch) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LoadedModel model{};
    if (const runtime::Status st = load_model(session, a.references, model); !st) return st;

    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (const runtime::Status st = state->ensure(a.batch); !st) return st;

    const schedule::GraphUse use(session);
    if (const runtime::Status st = use.status(); !st) return st;

    runtime::invalidate_host_input(a.images, static_cast<size_t>(a.batch) * rtd::kImageBytes);

    kernels::planar_int8::ConvRef convs[rtd::kSatConvs];
    for (int i = 0; i < rtd::kSatConvs; i++) convs[i] = conv_ref(model.sat_convs[i]);

    const EarlyValues early{
        .images = a.images,
        .p3_ddr = state->p3_ddr.get(),
        .c3_ddr = state->c3_ddr.get(),
        .batch = a.batch,
        .convs = convs,
    };

    namespace aifi_part = rtd::aifi_meta_part;
    AifiValues aifi{};
    aifi.c3_ddr = state->c3_ddr.get();
    aifi.l4_ddr = state->l4_ddr.get();
    aifi.l5_ddr = state->l5_ddr.get();
    aifi.batch = a.batch;
    aifi.convs = convs;
    aifi.aifi_lin[0] = linear_ref(model.linears[0], 512);
    aifi.aifi_lin[1] = linear_ref(model.linears[1], 256);
    aifi.aifi_lin[2] = linear_ref(model.linears[2], 256);
    aifi.aifi_lin[3] = linear_ref(model.linears[3], 1024);
    aifi.aifi_lin[4] = linear_ref(model.linears[4], 256);
    aifi.aifi_norm1 = model.aifi_meta.part<float>(aifi_part::kNorm1);
    aifi.aifi_norm2 = model.aifi_meta.part<float>(aifi_part::kNorm2);
    aifi.aifi_pos = model.aifi_meta.part<_Float16>(aifi_part::kPosEmbed);
    aifi.p5_out_q = model.aifi_meta.part<float>(aifi_part::kP5OutQ);

    const PanValues pan{
        .l4_ddr = state->l4_ddr.get(),
        .p3_ddr = state->p3_ddr.get(),
        .l5_ddr = state->l5_ddr.get(),
        .memory_u8 = state->memory_u8.get(),
        .batch = a.batch,
        .convs = convs,
    };

    namespace dc_part = rtd::dec_common_part;
    namespace dm_part = rtd::dec_layer_meta_part;
    DecoderValues dec{};
    dec.memory_u8 = state->memory_u8.get();
    dec.pred_logits = a.pred_logits;
    dec.pred_boxes = a.pred_boxes;
    dec.batch = a.batch;
    dec.enc_out_lin = i32_linear_ref(model.i32_linears[0], 256);
    dec.enc_score_lin = linear_ref(model.linears[5], 96);
    dec.enc_bbox0_lin = linear_ref(model.linears[6], 256);
    dec.enc_bbox1_lin = linear_ref(model.linears[7], 256);
    dec.enc_norm = model.dec_common.part<float>(dc_part::kEncNorm);
    dec.enc_bbox2 = model.dec_common.part<float>(dc_part::kEncBbox2);
    dec.anchors = model.dec_common.part<float>(dc_part::kAnchors);
    dec.valid_mask = model.dec_common.part<uint8_t>(dc_part::kValidMask);
    dec.qpos0_wt_b = model.dec_common.part<float>(dc_part::kQPos0);
    dec.qpos1_lin = linear_ref(model.linears[8], 256);
    dec.dec_score5_lin = linear_ref(model.linears[9], 96);
    for (int l = 0; l < rtd::kDecoderLayers; l++) {
        const int base = rtd::kAifiLinears + rtd::kDecCommonLinears + l * rtd::kDecLayerLinears;
        auto & lp = dec.layers[l];
        lp.self_qk = linear_ref(model.linears[base + 0], 512);
        lp.self_v = linear_ref(model.linears[base + 1], 256);
        lp.self_out = linear_ref(model.linears[base + 2], 256);
        lp.cross_val = sat_linear_ref(model.sat_linears[l]);
        lp.cross_off_attw = linear_ref(model.linears[base + 3], 288);
        lp.cross_out = linear_ref(model.linears[base + 4], 256);
        lp.ffn_fc1 = sat_linear_ref(model.sat_linears[6 + l]);
        lp.ffn_fc2 = i32_linear_ref(model.i32_linears[1 + l], 256);
        lp.bbox0 = linear_ref(model.linears[base + 5], 256);
        lp.bbox1 = linear_ref(model.linears[base + 6], 256);
        lp.norm1 = model.dec_meta[l].part<float>(dm_part::kNorm1);
        lp.norm2 = model.dec_meta[l].part<float>(dm_part::kNorm2);
        lp.norm3 = model.dec_meta[l].part<float>(dm_part::kNorm3);
        lp.val_dq = model.dec_meta[l].part<float>(dm_part::kValDq);
        lp.bbox2 = model.dec_meta[l].part<float>(dm_part::kBbox2);
    }

    const runtime::HmxHold hmx_hold(session);
    if (const runtime::Status st = run_backbone_early(use, early); !st) return st;
    if (const runtime::Status st = run_backbone_aifi(use, aifi); !st) return st;
    if (const runtime::Status st = run_encoder_pan(use, pan); !st) return st;
    if (const runtime::Status st = run_decoder(use, dec); !st) return st;
    return {};
}

}
