#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/primitives/convolution_w8a8/im2col.h"
#include "dsp/primitives/convolution_w8a8/multiply.h"
#include "dsp/primitives/convolution_w8a8/scale_and_amax.h"
#include "dsp/primitives/convolution_w8a8/write.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::kernels::convolution_w8a8 {

using primitives::convolution_w8a8::Layout;
using primitives::convolution_w8a8::Position;
using primitives::convolution_w8a8::ScaleAndAmax;
using primitives::convolution_w8a8::Scaled;
using primitives::convolution_w8a8::Shape;
using primitives::convolution_w8a8::Shaped;
using primitives::convolution_w8a8::ToRows;
using primitives::convolution_w8a8::ToTransposed;
using primitives::convolution_w8a8::Writer;

constexpr int kRing = 3;

struct ScaleAndAmaxValues {
    const float * inverse_smooth;
    int pixels;
};

struct ScaleAndAmaxInput {
    using Element = _Float16;
};

struct ScaleAndAmaxScaled {
    using Element = _Float16;
};

struct ScaleAndAmaxAmax {
    using Element = uint16_t;
};

using ScaleAndAmaxUses = schedule::Placed<ScaleAndAmaxValues, schedule::Reads<ScaleAndAmaxInput>,
                                          schedule::Writes<ScaleAndAmaxScaled>, schedule::Writes<ScaleAndAmaxAmax>>;

template <int kChannelsValue, bool kReluInputValue>
struct ScaleAndAmaxLayout {
    static constexpr int kChannels = kChannelsValue;
    static constexpr bool kReluInput = kReluInputValue;
    static const _Float16 * input(const ScaleAndAmaxUses & a) { return a.read<ScaleAndAmaxInput>(); }
    static const float * inverse_smooth(const ScaleAndAmaxUses & a) { return a.inverse_smooth; }
    static _Float16 * scaled(const ScaleAndAmaxUses & a) { return a.write<ScaleAndAmaxScaled>(); }
    static uint16_t * amax(const ScaleAndAmaxUses & a) { return a.write<ScaleAndAmaxAmax>(); }
    static int pixels(const ScaleAndAmaxUses & a) { return a.pixels; }
};

template <int kChannels, bool kReluInput>
using ScaleAndAmaxSchedule =
    schedule::WorkerPipeline<ScaleAndAmaxUses,
                             ScaleAndAmax<ScaleAndAmaxUses, ScaleAndAmaxLayout<kChannels, kReluInput>>>;

template <class A>
struct RunArguments : A {
    int first_block;
    int blocks;
};

template <Shaped L>
struct Runs : L {
    static constexpr int kRunBlocks = [] {
        constexpr size_t kRunBytes = size_t{6800} * 1024;
        const size_t local_bytes = L::kTaps == 1 ? static_cast<size_t>(4) * 4 * L::kChannels * sizeof(_Float16) : 0;
        const size_t room = kRunBytes - kRing * L::kActivationBytes - local_bytes;
        const size_t per_block = L::kColumnBlockBytes + kRing * L::kRows * tile::int8::kSumBytes;
        int blocks = static_cast<int>(room / per_block);
        if (blocks >= L::kColumnBlocks) return L::kColumnBlocks;
        return blocks / 2 * 2;
    }();
    static_assert(kRunBlocks > 0);
    template <class A>
    static int first_block(const A & a) {
        return a.first_block;
    }
    template <class A>
    static int blocks(const A & a) {
        return a.blocks;
    }
};

template <Shaped L>
struct RunUnits {
    template <class A>
    static int units(const A & a) {
        return primitives::convolution_w8a8::units<L>(a);
    }
};

template <class A, Layout<A> L, Writer W>
using Schedule = schedule::Pipeline<
    A,
    schedule::Chain<
        schedule::Stage<primitives::convolution_w8a8::Im2col<A, Runs<L>>, schedule::OnWorkers<0>, schedule::Split<4>,
                        schedule::Ring<kRing>>,
        schedule::Stage<primitives::convolution_w8a8::Multiply<A, Runs<L>>, schedule::OnDriver<0>,
                        schedule::Ring<kRing>>,
        schedule::Stage<primitives::convolution_w8a8::Write<A, Runs<L>, W>, schedule::OnWorkers<1>,
                        schedule::Split<4>>>,
    RunUnits<L>>;

template <Shaped L>
constexpr int kRuns = (L::kColumnBlocks + Runs<L>::kRunBlocks - 1) / Runs<L>::kRunBlocks;

template <Shaped L, class A>
RunArguments<A> run_arguments(const A & a, int run) {
    constexpr int kRunBlocks = Runs<L>::kRunBlocks;
    const int first = run * kRunBlocks;
    return {a, first, L::kColumnBlocks - first < kRunBlocks ? L::kColumnBlocks - first : kRunBlocks};
}

}
