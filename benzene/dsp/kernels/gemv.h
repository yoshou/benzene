#pragma once

#include <cstdint>
#include <type_traits>

#include "dsp/primitives/gemv.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::gemv {

using primitives::gemv::Codes;
using primitives::gemv::Epilogue;
using primitives::gemv::Format;
using primitives::gemv::kMaximumK;
using primitives::gemv::Multiply;
using primitives::gemv::RowElement;
using primitives::gemv::RowKind;

struct Values {
    Format format;
    int k;
    int n;
    const uint8_t * stream;
    const float * column_scales;
    const float * gamma;
    float epsilon;
    const _Float16 * row_smoothing;
    Epilogue epilogue;
    const float * output_smoothing;
};

struct InputRow {
    using Element = float;
};

struct InputHalves {
    using Element = _Float16;
};

struct OutputRow {
    using Element = float;
};

struct RowCodes {
    using Element = Codes;
};

template <RowKind kRow>
using RowPort = std::conditional_t<kRow == RowKind::kHalves, InputHalves, InputRow>;

template <RowKind kRow, bool kAccumulate>
using Uses =
    schedule::Placed<Values, schedule::Reads<RowPort<kRow>>,
                     std::conditional_t<kAccumulate, schedule::Updates<OutputRow>, schedule::Writes<OutputRow>>,
                     schedule::Updates<RowCodes>>;

template <RowKind kRowValue, bool kAccumulateValue>
struct Layout {
    static constexpr RowKind kRow = kRowValue;
    static constexpr bool kAccumulate = kAccumulateValue;
    static Format format(const Values & a) { return a.format; }
    static int k(const Values & a) { return a.k; }
    static int n(const Values & a) { return a.n; }
    static const uint8_t * stream(const Values & a) { return a.stream; }
    static const float * column_scales(const Values & a) { return a.column_scales; }
    static const RowElement<kRow> * row(const Uses<kRow, kAccumulate> & a) { return a.template read<RowPort<kRow>>(); }
    static const float * gamma(const Values & a) { return a.gamma; }
    static float epsilon(const Values & a) { return a.epsilon; }
    static const _Float16 * row_smoothing(const Values & a) { return a.row_smoothing; }
    static float * out(const Uses<kRow, kAccumulate> & a) { return a.template write<OutputRow>(); }
    static Epilogue epilogue(const Values & a) { return a.epilogue; }
    static const float * output_smoothing(const Values & a) { return a.output_smoothing; }
    static Codes * codes(const Uses<kRow, kAccumulate> & a) { return a.template write<RowCodes>(); }
};

template <RowKind kRow, bool kAccumulate>
using Schedule =
    schedule::WorkerPipeline<Uses<kRow, kAccumulate>, Multiply<Uses<kRow, kAccumulate>, Layout<kRow, kAccumulate>>>;

}
