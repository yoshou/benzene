#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/rtdetrv2/rtdetrv2.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace rtd = benzene::protocol::rtdetrv2;
namespace rtdetrv2 = benzene::models::rtdetrv2;

AEEResult benzene_rtdetrv2(remote_handle64 handle, const int32_t * references, int references_length,
                           const uint8_t * images, int images_length, uint32_t batch, float * pred_logits,
                           int pred_logits_length, float * pred_boxes, int pred_boxes_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != rtd::kReferences || batch == 0 ||
        batch > static_cast<uint32_t>(rtd::kMaxBatch)) {
        return AEE_EBADPARM;
    }
    const int b = static_cast<int>(batch);
    if (images_length != b * rtd::kImageBytes || pred_logits_length != b * rtd::kQueries * rtd::kClasses ||
        pred_boxes_length != b * rtd::kQueries * 4) {
        return AEE_EBADPARM;
    }
    const rtdetrv2::Arguments arguments{
        .references = references,
        .images = images,
        .batch = b,
        .pred_logits = pred_logits,
        .pred_boxes = pred_boxes,
    };
    return aee_code(rtdetrv2::run(*session, arguments));
}
