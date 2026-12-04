#pragma once

#include <cstddef>

#include "dsp/primitives/convolution_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::convolution_int8 {

using primitives::convolution_int8::CodesLayout;
using primitives::convolution_int8::InputLayout;
using primitives::convolution_int8::kRowBlocks;
using primitives::convolution_int8::kSeluConstantCount;
using primitives::convolution_int8::kSlack;
using primitives::convolution_int8::LinearCodes;
using primitives::convolution_int8::OverriddenCodes;
using primitives::convolution_int8::Requantization;
using primitives::convolution_int8::RowsLayout;
using primitives::convolution_int8::SeluCodes;
using primitives::convolution_int8::Shape;
using primitives::convolution_int8::Tiling;

template <class T>
bool allocate_with_slack(runtime::HeapArray<T> & buffer, size_t bytes) {
    return runtime::allocate_bytes(buffer, bytes + kSlack);
}

inline constexpr size_t kLeastStagedUnitBytes = 40 * 1024;

template <class L, class A>
concept StagedLayout = primitives::convolution_int8::PointwiseLayout<L, A> &&
                       L::kRowBlocks * primitives::convolution_int8::kStageBytes<L> >= kLeastStagedUnitBytes;

template <class A, class L, class G, bool kStaged = StagedLayout<L, A>>
struct Im2colOf {
    using Type = primitives::convolution_int8::Im2col<A, L, G>;
};
template <class A, class L, class G>
struct Im2colOf<A, L, G, true> {
    using Type = primitives::convolution_int8::StagedIm2col<A, L, G>;
};

template <class A, InputLayout<A> L, Tiling<A> G, class Write>
using Schedule = schedule::Pipeline<
    A,
    schedule::Chain<
        schedule::Stage<typename Im2colOf<A, L, G>::Type, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<primitives::convolution_int8::Multiply<A, L, G>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<Write, schedule::OnWorkers<1>>>,
    G>;

template <class L, class G, class Write, class A>
    requires InputLayout<L, A> && Tiling<G, A>
runtime::Status run_units(runtime::Session & session, const A & a) {
    return Schedule<A, L, G, Write>::run(session, a, G::units(a));
}

template <class L, class R, class A>
    requires InputLayout<L, A> && CodesLayout<L, A> && Requantization<R, A>
runtime::Status run_codes(runtime::Session & session, const A & a) {
    using primitives::convolution_int8::RasterTiles;
    using primitives::convolution_int8::StripTiles;
    using primitives::convolution_int8::WriteCodes;
    if constexpr (L::kStripRows > 0) {
        if (StripTiles<L>::usable(a)) {
            return run_units<L, StripTiles<L>, WriteCodes<A, L, StripTiles<L>, R>>(session, a);
        }
    }
    return run_units<L, RasterTiles<L>, WriteCodes<A, L, RasterTiles<L>, R>>(session, a);
}

template <class L, class A>
    requires InputLayout<L, A> && RowsLayout<L, A>
runtime::Status run_rows(runtime::Session & session, const A & a) {
    using primitives::convolution_int8::RasterTiles;
    using primitives::convolution_int8::WriteRows;
    return run_units<L, RasterTiles<L>, WriteRows<A, L, RasterTiles<L>>>(session, a);
}

}
