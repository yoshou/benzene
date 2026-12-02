#pragma once

#include <cstdint>
#include <type_traits>

#include "dsp/primitives/convolution_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"

// 3x3 (pad 1) and 1x1 convolutions of uint8 NHWC maps on HMX (primitives/convolution_int8.h): the im2col, the HMX
// products and the layer's writer over its whole output in one pipeline run.
namespace benzene::kernels::convolution_int8 {

using primitives::convolution_int8::kRowBlocks;
using primitives::convolution_int8::kSeluConstantCount;
using primitives::convolution_int8::kSlack;
using primitives::convolution_int8::LinearCodes;
using primitives::convolution_int8::MapArguments;
using primitives::convolution_int8::MapLayer;
using primitives::convolution_int8::MapLayerOf;
using primitives::convolution_int8::OverriddenCodes;
using primitives::convolution_int8::SeluCodes;
using primitives::convolution_int8::Shape;

// Room for a map (or any buffer the kernels read or write past its end) of `bytes`, and kSlack more.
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

// The layer over its whole output in one run; a staged layer's input by the lanes when their slots take at most a
// quarter of VTCM.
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

// Codes requantized by R into the layer's maps, in strips where the layer and the map allow.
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

// Standard single-map NHWC layer into uint8 codes.
template <int kChannels, int kTaps, int kColumns>
runtime::Status run_codes(runtime::Session & session, const uint8_t * stream, const uint8_t * input, int height,
                          int width, int zero_point, uint8_t * out, int out_stride) {
    using L = MapLayerOf<kChannels, kTaps, kColumns>;
    const MapArguments a{input, height, width, stream, zero_point, out, out_stride, nullptr, 0, 0};
    return run_codes<L, LinearCodes<L>>(session, a);
}

// fp32 rows (primitives::convolution_int8::WriteRows).
template <class L>
runtime::Status run_rows(runtime::Session & session, const typename L::Arguments & a) {
    using primitives::convolution_int8::Flat;
    using primitives::convolution_int8::WriteRows;
    return run_units<L, Flat<L>, WriteRows<L, Flat<L>>>(session, a);
}

// Standard single-map NHWC layer into fp32 rows.
template <int kChannels, int kTaps, int kColumns>
runtime::Status run_rows(runtime::Session & session, const uint8_t * stream, const uint8_t * input, int height,
                         int width, float * out, int out_stride, int out_columns) {
    using L = MapLayerOf<kChannels, kTaps, kColumns>;
    const MapArguments a{input, height, width, stream, 0, nullptr, 0, out, out_stride, out_columns};
    return run_rows<L>(session, a);
}

}  // namespace benzene::kernels::convolution_int8
