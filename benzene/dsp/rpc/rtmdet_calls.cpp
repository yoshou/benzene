#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/rtmdet/rtmdet.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace rtm = benzene::protocol::rtmdet;
namespace rtmdet = benzene::models::rtmdet;

AEEResult benzene_rtmdet(remote_handle64 handle, const int32_t * references, int references_length,
                         const uint8_t * images, int images_length, uint32_t batch, float * cls_logits,
                         int cls_logits_length, float * reg_dists, int reg_dists_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != rtm::kReferences || batch == 0 ||
        batch > static_cast<uint32_t>(rtm::kMaxBatch)) {
        return AEE_EBADPARM;
    }
    const int b = static_cast<int>(batch);
    if (images_length != b * rtm::kImageBytes || cls_logits_length != b * rtm::kNumAnchors * rtm::kClasses ||
        reg_dists_length != b * rtm::kNumAnchors * 4) {
        return AEE_EBADPARM;
    }
    const rtmdet::Arguments arguments{
        .references = references,
        .images = images,
        .batch = b,
        .cls_logits = cls_logits,
        .reg_dists = reg_dists,
    };
    return aee_code(rtmdet::run(*session, arguments));
}
