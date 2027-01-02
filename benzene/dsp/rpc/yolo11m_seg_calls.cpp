#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/yolo11m_seg/yolo11m_seg.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace yolo = benzene::protocol::yolo11m_seg;
namespace yolo11m_seg = benzene::models::yolo11m_seg;

AEEResult benzene_yolo11m_seg(remote_handle64 handle, const int32_t * references, int references_length,
                              const uint8_t * images, int images_length, uint32_t batch, float * reg_dists,
                              int reg_dists_length, uint16_t * cls_logits, int cls_logits_length,
                              uint16_t * mask_coeffs, int mask_coeffs_length, uint8_t * protos_u8, int protos_u8_length,
                              float * proto_q, int proto_q_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != yolo::kReferences || batch == 0 ||
        batch > static_cast<uint32_t>(yolo::kMaxBatch) || proto_q_length != 2 * yolo::kMasks) {
        return AEE_EBADPARM;
    }
    const int b = static_cast<int>(batch);
    if (images_length != b * yolo::kImageBytes || reg_dists_length != b * yolo::kNumAnchors * 4 ||
        cls_logits_length != b * yolo::kNumAnchors * yolo::kClasses ||
        mask_coeffs_length != b * yolo::kNumAnchors * yolo::kMasks || protos_u8_length != b * yolo::kProtoBytes) {
        return AEE_EBADPARM;
    }
    const yolo11m_seg::Arguments arguments{
        .references = references,
        .images = images,
        .batch = b,
        .reg_dists = reg_dists,
        .cls_logits = cls_logits,
        .mask_coeffs = mask_coeffs,
        .protos_u8 = protos_u8,
        .proto_q = proto_q,
    };
    return aee_code(yolo11m_seg::run(*session, arguments));
}
