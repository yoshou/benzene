#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "dsp/primitives/gemv.h"
#include "dsp/runtime/int8_scale_table.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"

// The decode's linear layers on HVX (primitives/gemv.h): one row against a weight stream, a unit per lane.
namespace benzene::kernels::gemv {

using primitives::gemv::Epilogue;
using primitives::gemv::Format;
using primitives::gemv::Output;
using primitives::gemv::Row;

using Schedule =
    schedule::Pipeline<primitives::gemv::Arguments,
                       schedule::Chain<schedule::Stage<primitives::gemv::Multiply, schedule::OnWorkers<0>>>>;

// y = the linear layer of x (the format's weight stream; column_scales for int8): a unit per lane.
inline runtime::Status run(runtime::Session & session, const runtime::Int8Scale * scales, Format format, int k, int n,
                           const uint8_t * stream, const float * column_scales, const Row & x, const Output & y) {
    using primitives::gemv::Arguments;
    using primitives::gemv::block_bytes;
    using primitives::gemv::Codes;
    using primitives::gemv::kMaximumK;
    using primitives::gemv::kPieceBytes;
    if (k % 128 != 0 || n % 32 != 0 || k > kMaximumK) return std::unexpected(runtime::Error::kBadParameter);
    const size_t slot_bytes =
        format == Format::kInt8 || block_bytes(format, k) <= kPieceBytes ? kPieceBytes : block_bytes(format, k);
    Codes * codes = session.state<Codes>();
    if (codes == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    codes->ready.store(0, std::memory_order_relaxed);
    const int blocks = n / 32;
    const int per_unit = (blocks + schedule::kLanes - 1) / schedule::kLanes;
    const Arguments a{format, k, n, stream, column_scales, scales, x, codes, per_unit, slot_bytes, y};
    return Schedule::run(session, a, (blocks + per_unit - 1) / per_unit);
}

}  // namespace benzene::kernels::gemv
