#pragma once

#include <cstdint>

#include "dsp/primitives/gemv.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemv {

using primitives::gemv::Codes;
using primitives::gemv::Epilogue;
using primitives::gemv::Format;
using primitives::gemv::kMaximumK;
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
    Codes * codes;
};

struct Layout {
    static Format format(const CodesArguments & a) { return a.format; }
    static int k(const CodesArguments & a) { return a.k; }
    static int n(const CodesArguments & a) { return a.n; }
    static const uint8_t * stream(const CodesArguments & a) { return a.stream; }
    static const float * column_scales(const CodesArguments & a) { return a.column_scales; }
    static const Row & row(const CodesArguments & a) { return a.row; }
    static const Output & out(const CodesArguments & a) { return a.out; }
    static Codes * codes(const CodesArguments & a) { return a.codes; }
};

struct ColumnUnits {
    static int units(const CodesArguments & a) { return primitives::gemv::Multiply<CodesArguments, Layout>::units(a); }
};

using Schedule = schedule::Pipeline<
    CodesArguments,
    schedule::Chain<schedule::Stage<primitives::gemv::Multiply<CodesArguments, Layout>, schedule::OnWorkers<0>>>,
    ColumnUnits>;

}
