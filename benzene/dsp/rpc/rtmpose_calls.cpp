#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/rtmpose/rtmpose.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace rtp = benzene::protocol::rtmpose;
namespace rtmpose = benzene::models::rtmpose;

AEEResult benzene_rtmpose(remote_handle64 handle, const int32_t * references, int references_length,
                          const uint8_t * images, int images_length, uint32_t batch, float * simcc_x,
                          int simcc_x_length, float * simcc_y, int simcc_y_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != rtp::kReferences || batch == 0 ||
        batch > static_cast<uint32_t>(rtp::kMaxBatch)) {
        return AEE_EBADPARM;
    }
    const int b = static_cast<int>(batch);
    if (images_length != b * rtp::kImageBytes || simcc_x_length != b * rtp::kKeypoints * rtp::kSimccX ||
        simcc_y_length != b * rtp::kKeypoints * rtp::kSimccY) {
        return AEE_EBADPARM;
    }
    const rtmpose::Arguments arguments{
        .references = references,
        .images = images,
        .batch = b,
        .simcc_x = simcc_x,
        .simcc_y = simcc_y,
    };
    return aee_code(rtmpose::run(*session, arguments));
}
