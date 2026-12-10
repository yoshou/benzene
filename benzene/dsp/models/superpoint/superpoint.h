#pragma once

#include "dsp/models/modules/feature_slots.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"

namespace benzene::models::superpoint {

using Arguments = ExtractorArguments;

runtime::Status run(runtime::Session & session, const Arguments & arguments);

}
