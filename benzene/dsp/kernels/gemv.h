#pragma once

#include <atomic>
#include <cstddef>

#include "dsp/primitives/gemv.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemv {

using primitives::gemv::Arguments;
using primitives::gemv::Epilogue;
using primitives::gemv::Format;
using primitives::gemv::Output;
using primitives::gemv::Row;

using Schedule =
    schedule::Pipeline<primitives::gemv::RunArguments,
                       schedule::Chain<schedule::Stage<primitives::gemv::Multiply, schedule::OnWorkers<0>>>>;

inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    using primitives::gemv::block_bytes;
    using primitives::gemv::Codes;
    using primitives::gemv::kMaximumK;
    using primitives::gemv::kPieceBytes;
    using primitives::gemv::RunArguments;
    if (a.k % 128 != 0 || a.n % 32 != 0 || a.k > kMaximumK) return std::unexpected(runtime::Error::kBadParameter);
    const size_t slot_bytes = a.format == Format::kInt8 || block_bytes(a.format, a.k) <= kPieceBytes
                                  ? kPieceBytes
                                  : block_bytes(a.format, a.k);
    Codes * codes = session.state<Codes>();
    if (codes == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    codes->ready.store(0, std::memory_order_relaxed);
    const int blocks = a.n / 32;
    const int per_unit = (blocks + schedule::kLanes - 1) / schedule::kLanes;
    const RunArguments arguments{a, codes, per_unit, slot_bytes};
    return Schedule::run(session, arguments, (blocks + per_unit - 1) / per_unit);
}

}
