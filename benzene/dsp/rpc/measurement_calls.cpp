#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/rpc/rpc_helpers.h"
#include "dsp/runtime/measurement.h"

using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::kMeasurement;
using benzene::runtime::Result;
using benzene::runtime::Session;

namespace {

AEEResult length_of(const Result<int> & length, uint32_t * written) {
    if (!length) return aee_code(length.error());
    *written = static_cast<uint32_t>(*length);
    return AEE_SUCCESS;
}

}

AEEResult benzene_measurement_select(remote_handle64 handle, const char * selections) {
    const Session * session = session_from_handle(handle);
    if (session == nullptr) return AEE_EBADPARM;
    if constexpr (kMeasurement) {
        return aee_code(benzene::runtime::select_measurement(*session, selections));
    } else {
        return AEE_EUNSUPPORTED;
    }
}

AEEResult benzene_measurement_events(remote_handle64 handle, const uint32_t * events, int events_length) {
    const Session * session = session_from_handle(handle);
    if (session == nullptr) return AEE_EBADPARM;
    if constexpr (kMeasurement) {
        return aee_code(benzene::runtime::choose_measured_events(*session, events, events_length));
    } else {
        return AEE_EUNSUPPORTED;
    }
}

AEEResult benzene_measurement_totals(remote_handle64 handle, uint64_t * totals, int totals_length, uint32_t * length) {
    const Session * session = session_from_handle(handle);
    if (session == nullptr) return AEE_EBADPARM;
    if constexpr (kMeasurement) {
        return length_of(benzene::runtime::measured_totals(*session, totals, totals_length), length);
    } else {
        return AEE_EUNSUPPORTED;
    }
}

AEEResult benzene_measurement_names(remote_handle64 handle, uint8_t * text, int text_length, uint32_t * length) {
    const Session * session = session_from_handle(handle);
    if (session == nullptr) return AEE_EBADPARM;
    if constexpr (kMeasurement) {
        return length_of(benzene::runtime::measured_names(*session, text, text_length), length);
    } else {
        return AEE_EUNSUPPORTED;
    }
}
