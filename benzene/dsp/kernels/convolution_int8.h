#pragma once

#include <cstddef>

#include "dsp/primitives/convolution_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::convolution_int8 {

using primitives::convolution_int8::CodesLayer;
using primitives::convolution_int8::InputLayer;
using primitives::convolution_int8::kRowBlocks;
using primitives::convolution_int8::kSeluConstantCount;
using primitives::convolution_int8::kSlack;
using primitives::convolution_int8::LinearCodes;
using primitives::convolution_int8::OverriddenCodes;
using primitives::convolution_int8::Requantization;
using primitives::convolution_int8::RowsLayer;
using primitives::convolution_int8::SeluCodes;
using primitives::convolution_int8::Shape;
using primitives::convolution_int8::Tiling;

template <class T>
bool allocate_with_slack(runtime::HeapArray<T> & buffer, size_t bytes) {
    return runtime::allocate_bytes(buffer, bytes + kSlack);
}

template <InputLayer L, Tiling<L> G, class Write, class Im2col = primitives::convolution_int8::Im2col<L, G>>
using Schedule = schedule::Pipeline<typename L::Arguments,
                                    schedule::Chain<schedule::Stage<Im2col, schedule::OnWorkers<0>, schedule::Ring<3>>,
                                                    schedule::Stage<primitives::convolution_int8::Multiply<L, G>,
                                                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                                                    schedule::Stage<Write, schedule::OnWorkers<1>>>>;

template <InputLayer L, Tiling<L> G, class Write>
runtime::Status run_units(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::convolution_int8::kStageBytes;
    using primitives::convolution_int8::PointwiseLayer;
    using primitives::convolution_int8::StagedIm2col;
    if constexpr (PointwiseLayer<L> && L::kChannels >= 256) {
        if (schedule::lane_slots_bytes(kStageBytes<L>) <= session.vtcm_bytes() / 4) {
            return Schedule<L, G, Write, StagedIm2col<L, G>>::run(session, a, G::units(a));
        }
    }
    return Schedule<L, G, Write>::run(session, a, G::units(a));
}

template <InputLayer L, Requantization<L> R>
    requires CodesLayer<L>
runtime::Status run_codes(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::convolution_int8::RasterTiles;
    using primitives::convolution_int8::StripTiles;
    using primitives::convolution_int8::WriteCodes;
    if constexpr (L::kStripRows > 0) {
        if (StripTiles<L>::usable(a)) return run_units<L, StripTiles<L>, WriteCodes<L, StripTiles<L>, R>>(session, a);
    }
    return run_units<L, RasterTiles<L>, WriteCodes<L, RasterTiles<L>, R>>(session, a);
}

template <InputLayer L>
    requires RowsLayer<L>
runtime::Status run_rows(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::convolution_int8::RasterTiles;
    using primitives::convolution_int8::WriteRows;
    return run_units<L, RasterTiles<L>, WriteRows<L, RasterTiles<L>>>(session, a);
}

}
