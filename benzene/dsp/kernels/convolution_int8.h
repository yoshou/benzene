#pragma once

#include <cstddef>
#include <type_traits>

#include "dsp/primitives/convolution_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::convolution_int8 {

using primitives::convolution_int8::kRowBlocks;
using primitives::convolution_int8::kSeluConstantCount;
using primitives::convolution_int8::kSlack;
using primitives::convolution_int8::LinearCodes;
using primitives::convolution_int8::OverriddenCodes;
using primitives::convolution_int8::SeluCodes;
using primitives::convolution_int8::Shape;

template <class T>
bool allocate_with_slack(runtime::HeapArray<T> & buffer, size_t bytes) {
    return runtime::allocate_bytes(buffer, bytes + kSlack);
}

template <class L, class G, class Write, bool kStagedInput = false>
using Schedule = schedule::Pipeline<
    typename L::Arguments,
    schedule::Chain<
        schedule::Stage<std::conditional_t<kStagedInput, primitives::convolution_int8::StagedIm2col<L, G>,
                                           primitives::convolution_int8::Im2col<L, G>>,
                        schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<primitives::convolution_int8::Multiply<L, G>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<Write, schedule::OnWorkers<1>>>>;

template <class L, class G, class Write>
runtime::Status run_units(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::convolution_int8::kStageBytes;
    using primitives::convolution_int8::kStaged;
    if constexpr (kStaged<L>) {
        if (schedule::lane_slots_bytes(kStageBytes<L>) <= session.vtcm_bytes() / 4) {
            return Schedule<L, G, Write, true>::run(session, a, G::units(a));
        }
    }
    return Schedule<L, G, Write>::run(session, a, G::units(a));
}

template <class L, class R>
runtime::Status run_codes(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::convolution_int8::Flat;
    using primitives::convolution_int8::Strips;
    using primitives::convolution_int8::WriteCodes;
    if constexpr (L::kStripRows > 0) {
        if (Strips<L>::usable(a)) return run_units<L, Strips<L>, WriteCodes<L, Strips<L>, R>>(session, a);
    }
    return run_units<L, Flat<L>, WriteCodes<L, Flat<L>, R>>(session, a);
}

template <class L>
runtime::Status run_rows(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::convolution_int8::Flat;
    using primitives::convolution_int8::WriteRows;
    return run_units<L, Flat<L>, WriteRows<L, Flat<L>>>(session, a);
}

}
