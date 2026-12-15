#pragma once

#include <concepts>
#include <cstddef>

#include "dsp/primitives/gemm_fp16.h"
#include "dsp/schedule/graph/tensors.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/rows.h"
#include "dsp/vector/vector.h"

namespace benzene::models::sam2 {

struct RowInput {
    using Element = _Float16;
};

struct RowOutput {
    using Element = _Float16;
};

template <class A, class Port>
concept Using =
    requires(const A & a) { a.template read<Port>(); } || requires(const A & a) { a.template write<Port>(); };

template <class Port, Using<Port> A>
[[gnu::always_inline]] inline typename Port::Element * values_of(const A & a) {
    if constexpr (requires { a.template write<Port>(); }) {
        return a.template write<Port>();
    } else {
        return const_cast<typename Port::Element *>(a.template read<Port>());
    }
}

template <class A>
struct RowLayout {
    static const _Float16 * input(const A & a) { return a.template read<RowInput>(); }
    static _Float16 * output(const A & a) { return a.template write<RowOutput>(); }
};

template <class L, class A>
concept RowInputLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
};

template <class L, class A>
concept RowOutputLayout = requires(const A & a) {
    { L::output(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, RowInputLayout<A> L, class Tiles, int kChannels, int kRowBlocks = 1>
struct GatherRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<Tiles> tiles) {
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            vector::Vector<_Float16> * block_tiles =
                tiles.data + static_cast<size_t>(block) * (kChannels / 32) * tile::fp16::kVectors;
            for (int line = 0; line < 16; line++) {
                tile::rows::pair_to_tiles<kChannels>(L::input(a) + (first + 2 * line) * kChannels,
                                                     L::input(a) + (first + 2 * line + 1) * kChannels, block_tiles,
                                                     line);
            }
        }
    }
};

template <class A, RowOutputLayout<A> L, class Tiles, int kChannels, int kRowBlocks = 1>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<Tiles> tiles) {
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            const vector::Vector<_Float16> * block_tiles =
                tiles.data + static_cast<size_t>(block) * (kChannels / 32) * tile::fp16::kVectors;
            for (int line = 0; line < 16; line++) {
                tile::rows::tiles_to_pair<kChannels>(block_tiles, line, L::output(a) + (first + 2 * line) * kChannels,
                                                     L::output(a) + (first + 2 * line + 1) * kChannels);
            }
        }
    }
};

template <class A, class Gather, class Input, class Weights, class Output, class Write, class Units, int kRowBlocks = 1>
using RowProjectionSchedule = schedule::Pipeline<
    A,
    schedule::Chain<schedule::Stage<Gather, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<primitives::gemm_fp16::Multiply<Input, Weights, Output, kRowBlocks>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Write, schedule::OnWorkers<1>>>,
    Units>;

}
