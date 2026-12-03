#pragma once

#include <atomic>
#include <cstdint>

#include "dsp/primitives/gemv.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemv {

using primitives::gemv::Epilogue;
using primitives::gemv::Format;
using primitives::gemv::Output;
using primitives::gemv::Row;

struct Arguments {
    Format format;
    int k;
    int n;
    const uint8_t * stream;
    const float * column_scales;
    Row row;
    Output out;
};

struct CodesArguments : Arguments {
    primitives::gemv::Codes * codes;
};

struct Layout {
    static Format format(const CodesArguments & a) { return a.format; }
    static int k(const CodesArguments & a) { return a.k; }
    static int n(const CodesArguments & a) { return a.n; }
    static const uint8_t * stream(const CodesArguments & a) { return a.stream; }
    static const float * column_scales(const CodesArguments & a) { return a.column_scales; }
    static const Row & row(const CodesArguments & a) { return a.row; }
    static const Output & out(const CodesArguments & a) { return a.out; }
    static primitives::gemv::Codes * codes(const CodesArguments & a) { return a.codes; }
};

using Schedule = schedule::Pipeline<
    CodesArguments,
    schedule::Chain<schedule::Stage<primitives::gemv::Multiply<CodesArguments, Layout>, schedule::OnWorkers<0>>>>;

inline runtime::Status run(runtime::Session & session, const Arguments & a) {
    using primitives::gemv::Codes;
    using primitives::gemv::kMaximumK;
    using primitives::gemv::Multiply;
    if (a.k % 128 != 0 || a.n % 32 != 0 || a.k > kMaximumK) return std::unexpected(runtime::Error::kBadParameter);
    Codes * codes = session.state<Codes>();
    if (codes == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    codes->ready.store(0, std::memory_order_relaxed);
    const CodesArguments arguments{a, codes};
    return Schedule::run(session, arguments, Multiply<CodesArguments, Layout>::units(arguments));
}

}
