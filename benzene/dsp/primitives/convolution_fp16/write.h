#pragma once

#include "dsp/primitives/convolution_fp16/layout.h"
#include "dsp/schedule/primitive.h"

namespace benzene::primitives::convolution_fp16 {

template <class A, RunLayout<A> L>
    requires(L::kRunBlocks > 0)
struct Write {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<Outputs<L>> outputs) {
        const Position origin = unit_origin<L>(a, unit.index);
        const int pixels = L::output_height(a) * L::output_width(a);
        for (int row = 0; row < L::kRows; row++) {
            Position first;
            int count;
            if constexpr (L::kFlat) {
                first = advance(origin, 32 * row, L::output_width(a));
                count = pixels - first.pixel < 32 ? pixels - first.pixel : 32;
            } else {
                first = {origin.pixel + row * L::output_width(a), origin.y + row, origin.x};
                count = first.y < L::output_height(a)
                            ? (L::output_width(a) - origin.x < 32 ? L::output_width(a) - origin.x : 32)
                            : 0;
            }
            if (count <= 0) break;
            const Vector<_Float16> * tiles = outputs.data + static_cast<size_t>(row) * L::kRunBlocks * fp16::kVectors;
            for (int column = 0; column < L::blocks(a); column += 2) {
                const Vector<_Float16> * left = tiles + static_cast<size_t>(column) * fp16::kVectors;
                const Vector<_Float16> * right = column + 1 < L::blocks(a) ? left + fp16::kVectors : nullptr;
                const int channel = 32 * (L::first_block(a) + column);
                const int columns = right != nullptr ? 64 : 32;
                Position at = first;
                for (int line = 0; 2 * line < count; line++) {
                    const VectorPair<_Float16> rows =
                        fp16::rows_of_lines(left[line], right != nullptr ? right[line] : Vector<_Float16>::zero());
                    L::write(a, at, channel, rows.low(), columns);
                    step(at, L::output_width(a));
                    if (2 * line + 1 >= count) break;
                    L::write(a, at, channel, rows.high(), columns);
                    step(at, L::output_width(a));
                }
            }
        }
    }
};

template <int kColumns, bool kReluResidual = false, bool kRelu = false, bool kSecondValue = false>
struct ToRows {
    using Output = _Float16;
    struct Arguments {};
    static constexpr bool kResidual = kReluResidual;
    static constexpr bool kSecond = kSecondValue;
    static constexpr bool kAligned = kColumns % 64 == 0;

    template <class L, class A>
    [[gnu::always_inline]] static void write(const A & a, const Position & position, int column, Vector<_Float16> row,
                                             int columns) {
        const size_t at = static_cast<size_t>(position.pixel) * kColumns + column;
        if constexpr (kResidual) row = row + max(load(L::residual(a) + at), Vector<_Float16>::zero());
        if constexpr (kSecond) row = row + load(L::second(a) + at);
        if constexpr (kRelu) row = max(row, Vector<_Float16>::zero());
        _Float16 * out = L::output(a);
        if constexpr (kAligned) {
            vector::store(out + at, row);
        } else if (columns == 64) {
            vector::store_unaligned(out + at, row);
        } else {
            vector::store_first_bytes(out + at, row, 2 * columns);
        }
    }

    [[gnu::always_inline]] static Vector<_Float16> load(const _Float16 * at) {
        return kAligned ? vector::load(at) : vector::load_unaligned(at);
    }
};

template <int kKernel, int kChannels>
struct ToTransposed {
    using Output = _Float16;
    struct Arguments {
        int input_width;
    };
    static constexpr bool kResidual = false;
    static constexpr bool kSecond = false;

    template <class L, class A>
    [[gnu::always_inline]] static void write(const A & a, const Position & position, int column, Vector<_Float16> row,
                                             int) {
        _Float16 * out = L::output(a);
        const Arguments & arguments = L::output_arguments(a);
        const int tap = column / kChannels;
        const int y = position.y * kKernel + tap / kKernel;
        const int x = position.x * kKernel + tap % kKernel;
        vector::store(
            out + (static_cast<size_t>(y) * arguments.input_width * kKernel + x) * kChannels + column % kChannels, row);
    }
};

template <int kColumns>
struct ToF32Rows {
    using Output = float;
    struct Arguments {};
    static constexpr bool kResidual = false;
    static constexpr bool kSecond = false;

    template <class L, class A>
    [[gnu::always_inline]] static void write(const A & a, const Position & position, int column, Vector<_Float16> row,
                                             int columns) {
        const VectorPair<float> values = to_float32(row);
        float * target = L::output(a) + static_cast<size_t>(position.pixel) * kColumns + column;
        vector::store(target, values.low());
        if (columns == 64) vector::store(target + 32, values.high());
    }
};

struct ToF32Relu {
    using Output = float;
    struct Arguments {};
    static constexpr bool kResidual = false;
    static constexpr bool kSecond = false;

    template <class L, class A>
    [[gnu::always_inline]] static void write(const A & a, const Position & position, int, Vector<_Float16> row, int) {
        vector::store(L::output(a) + static_cast<size_t>(position.pixel) * 32,
                      max(to_float32(row).low(), Vector<float>::zero()));
    }
};

}
