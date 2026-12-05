#pragma once

#include <cstddef>

#include "dsp/primitives/convolution_int8.h"
#include "dsp/runtime/heap.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::convolution_int8 {

using primitives::convolution_int8::InputLayout;
using primitives::convolution_int8::kRowBlocks;
using primitives::convolution_int8::kSeluConstantCount;
using primitives::convolution_int8::kSlack;
using primitives::convolution_int8::LinearCodes;
using primitives::convolution_int8::OverriddenCodes;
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

}
