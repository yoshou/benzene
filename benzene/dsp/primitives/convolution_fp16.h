#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/accumulator.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::convolution_fp16 {

namespace fp16 = tile::fp16;
using vector::Vector;
using vector::VectorPair;

constexpr int kMaximumChannels = 2048;

alignas(128) inline constexpr _Float16 kZeroPixel[kMaximumChannels] = {};

template <int kChannelsValue, int kTapRowsValue, int kTapColumnsValue, int kStrideValue, int kColumnsValue,
          int kRowsValue, bool kReluInputValue = false, bool kFlatValue = false>
struct Shape {
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kTapRows = kTapRowsValue;
    static constexpr int kTapColumns = kTapColumnsValue;
    static constexpr int kTaps = kTapRows * kTapColumns;
    static constexpr int kStride = kStrideValue;
    static constexpr int kColumns = kColumnsValue;
    static constexpr int kRows = kRowsValue;
    static constexpr bool kReluInput = kReluInputValue;
    static constexpr bool kFlat = kFlatValue;
    static constexpr int kChannelTiles = kChannels / 32;
    static constexpr int kInputRows = (kRows - 1) * kStride + kTapRows;
    static constexpr int kTileSets = kFlat ? kRows * kTaps : kInputRows * kTapColumns;
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kTaps * kChannelTiles + 1) * fp16::kBytes;
    static constexpr size_t kActivationBytes = static_cast<size_t>(kTileSets) * kChannelTiles * fp16::kBytes;
    static_assert(kChannels % 64 == 0 && kChannels <= kMaximumChannels && kColumns % 32 == 0 && kTapRows % 2 == 1 &&
                  kTapColumns % 2 == 1);
};

struct Position {
    int pixel;
    int y;
    int x;
};

template <class L>
concept Shaped = std::derived_from<
    L, Shape<L::kChannels, L::kTapRows, L::kTapColumns, L::kStride, L::kColumns, L::kRows, L::kReluInput, L::kFlat>>;

template <class L, class A>
concept Layout = Shaped<L> && requires(const A & a, const Position & position, Vector<_Float16> row) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::output_height(a) } -> std::convertible_to<int>;
    { L::output_width(a) } -> std::convertible_to<int>;
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
    L::write(a, position, 0, row, 64);
};

template <class W>
concept Writer = requires(typename W::Output * out, const typename W::Arguments & a, const Position & position,
                          Vector<_Float16> row) {
    W::write(out, a, position, 0, row, 64);
};

template <class L, class A>
concept RunLayout = Layout<L, A> && requires(const A & a) {
    { L::first_block(a) } -> std::convertible_to<int>;
    { L::blocks(a) } -> std::convertible_to<int>;
};

template <Shaped L>
struct Activations : fp16::Buffer<L::kTileSets * L::kChannelTiles> {};
template <Shaped L>
    requires(L::kRunBlocks > 0)
struct Outputs : fp16::Buffer<L::kRows * L::kRunBlocks> {};

template <class L, class A>
    requires Layout<L, A>
int segments(const A & a) {
    return (L::output_width(a) + 31) / 32;
}

template <class L, class A>
    requires Layout<L, A>
int units(const A & a) {
    return L::kFlat ? (L::output_height(a) * L::output_width(a) + 32 * L::kRows - 1) / (32 * L::kRows)
                    : (L::output_height(a) + L::kRows - 1) / L::kRows * segments<L>(a);
}

template <class L, class A>
    requires Layout<L, A>
[[gnu::always_inline]] inline Position unit_origin(const A & a, int unit) {
    if constexpr (L::kFlat) {
        const int pixel = unit * L::kRows * 32;
        const int y = pixel / L::output_width(a);
        return {pixel, y, pixel - y * L::output_width(a)};
    }
    const int y = unit / segments<L>(a) * L::kRows;
    const int x = unit % segments<L>(a) * 32;
    return {y * L::output_width(a) + x, y, x};
}

[[gnu::always_inline]] inline void step(Position & position, int width) {
    position.pixel++;
    if (++position.x == width) {
        position.x = 0;
        position.y++;
    }
}

[[gnu::always_inline]] inline Position advance(const Position & position, int pixels, int width) {
    const int pixel = position.pixel + pixels;
    const int y = pixel / width;
    return {pixel, y, pixel - y * width};
}

template <class A, Layout<A> L>
struct Im2col {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Activations<L>> activations) {
        const Position origin = unit_origin<L>(a, unit.index);
        const int first_set = L::kTileSets * part.index / kParts;
        const int end_set = L::kTileSets * (part.index + 1) / kParts;
        prefetch_sets(a, unit_origin<L>(a, unit.index + 1), first_set, end_set);
        const int pixels = L::output_height(a) * L::output_width(a);
        for (int set = first_set; set < end_set; set++) {
            const Vector<_Float16> * sources[32];
            if constexpr (L::kFlat) {
                const int tap = set % L::kTaps;
                const int dy = tap / L::kTapColumns - L::kTapRows / 2;
                const int dx = tap % L::kTapColumns - L::kTapColumns / 2;
                Position at = advance(origin, set / L::kTaps * 32, L::output_width(a));
                for (int p = 0; p < 32; p++) {
                    const int y = at.y * L::kStride + dy;
                    const int x = at.x * L::kStride + dx;
                    sources[p] = source(a, at.pixel < pixels, y, x);
                    step(at, L::output_width(a));
                }
            } else {
                const int y = origin.y * L::kStride - L::kTapRows / 2 + set / L::kTapColumns;
                const int x = origin.x * L::kStride + set % L::kTapColumns - L::kTapColumns / 2;
                if (set % L::kTapColumns == 0 &&
                    static_cast<size_t>(L::width(a)) * L::kChannels * sizeof(_Float16) > 0xFFFFu) {
                    const int ny = y + 1;
                    const int nx = origin.x * L::kStride - L::kTapColumns / 2;
                    const int cx0 = nx > 0 ? nx : 0;
                    const int cx1 = nx + 31 * L::kStride + L::kTapColumns < L::width(a)
                                        ? nx + 31 * L::kStride + L::kTapColumns
                                        : L::width(a);
                    if (ny >= 0 && ny < L::height(a) && cx1 > cx0) {
                        vector::prefetch_bytes(
                            L::input(a) + (static_cast<size_t>(ny) * L::width(a) + cx0) * L::kChannels,
                            static_cast<size_t>(cx1 - cx0) * L::kChannels * sizeof(_Float16));
                    }
                }
                Vector<_Float16> * out =
                    activations.data + static_cast<size_t>(set) * L::kChannelTiles * fp16::kVectors;
                if (y >= 0 && y < L::height(a) && x >= 0 && x + 31 * L::kStride < L::width(a) &&
                    origin.x + 32 <= L::output_width(a)) {
                    lines(vector::vectors(L::input(a) + (static_cast<size_t>(y) * L::width(a) + x) * L::kChannels),
                          out);
                    continue;
                }
                for (int p = 0; p < 32; p++) {
                    sources[p] = source(a, origin.x + p < L::output_width(a), y, x + p * L::kStride);
                }
            }
            Vector<_Float16> * out = activations.data + static_cast<size_t>(set) * L::kChannelTiles * fp16::kVectors;
            for (int pair = 0; pair < L::kChannels / 64; pair++) {
#pragma clang loop unroll(full)
                for (int line = 0; line < 16; line++) {
                    Vector<_Float16> even = sources[2 * line][pair];
                    Vector<_Float16> odd = sources[2 * line + 1][pair];
                    if constexpr (L::kReluInput) {
                        even = max(even, Vector<_Float16>::zero());
                        odd = max(odd, Vector<_Float16>::zero());
                    }
                    const VectorPair<_Float16> lines = fp16::lines_of_rows(even, odd);
                    out[(2 * pair) * fp16::kVectors + line] = lines.low();
                    out[(2 * pair + 1) * fp16::kVectors + line] = lines.high();
                }
            }
        }
    }

    static void prefetch_sets(const A & a, const Position & origin, int first_set, int end_set) {
        const int pixels = L::output_height(a) * L::output_width(a);
        if (origin.pixel >= pixels || first_set >= end_set) return;
        const uint32_t pixel_bytes = static_cast<uint32_t>(L::kChannels) * sizeof(_Float16);
        int y;
        int end_y;
        int x;
        int end_x;
        if constexpr (L::kFlat) {
            const int first = origin.pixel + first_set / L::kTaps * 32;
            int end = origin.pixel + ((end_set - 1) / L::kTaps + 1) * 32;
            end = end < pixels ? end : pixels;
            if (first >= end) return;
            if constexpr (L::kTaps == 1 && L::kStride == 1) {
                vector::prefetch_to_l2(L::input(a) + static_cast<size_t>(first) * L::kChannels, pixel_bytes,
                                       pixel_bytes, static_cast<uint32_t>(end - first));
                return;
            }
            const int row = first / L::output_width(a);
            const int last_row = (end - 1) / L::output_width(a);
            y = row * L::kStride - L::kTapRows / 2;
            end_y = last_row * L::kStride + L::kTapRows / 2 + 1;
            x = row == last_row ? (first - row * L::output_width(a)) * L::kStride - L::kTapColumns / 2 : 0;
            end_x = row == last_row ? (end - 1 - row * L::output_width(a)) * L::kStride + L::kTapColumns / 2 + 1
                                    : L::width(a);
        } else {
            y = origin.y * L::kStride - L::kTapRows / 2 + first_set / L::kTapColumns;
            end_y = origin.y * L::kStride - L::kTapRows / 2 + (end_set - 1) / L::kTapColumns + 1;
            x = origin.x * L::kStride - L::kTapColumns / 2;
            end_x = x + 31 * L::kStride + L::kTapColumns;
        }
        y = y > 0 ? y : 0;
        end_y = end_y < L::height(a) ? end_y : L::height(a);
        x = x > 0 ? x : 0;
        end_x = end_x < L::width(a) ? end_x : L::width(a);
        if (end_y <= y || end_x <= x) return;
        const size_t stride_bytes = static_cast<size_t>(L::width(a)) * pixel_bytes;
        const size_t box_width = static_cast<size_t>(end_x - x) * pixel_bytes;
        if (stride_bytes <= 0xFFFFu && box_width <= 0xFFFFu) {
            vector::prefetch_to_l2(L::input(a) + (static_cast<size_t>(y) * L::width(a) + x) * L::kChannels,
                                   static_cast<uint32_t>(box_width), static_cast<uint32_t>(stride_bytes),
                                   static_cast<uint32_t>(end_y - y));
        } else {
            // Prefetch the bottom (newest) row slice with 1D prefetch_bytes to avoid 16-bit l2fetch stride overflow.
            vector::prefetch_bytes(L::input(a) + (static_cast<size_t>(end_y - 1) * L::width(a) + x) * L::kChannels,
                                   box_width);
        }
    }

    [[gnu::always_inline]] static void lines(const Vector<_Float16> * first, Vector<_Float16> * out) {
        constexpr int kPixelVectors = L::kChannels / 64;
        for (int pair = 0; pair < kPixelVectors; pair++) {
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) {
                Vector<_Float16> even = first[(2 * line) * L::kStride * kPixelVectors + pair];
                Vector<_Float16> odd = first[(2 * line + 1) * L::kStride * kPixelVectors + pair];
                if constexpr (L::kReluInput) {
                    even = max(even, Vector<_Float16>::zero());
                    odd = max(odd, Vector<_Float16>::zero());
                }
                const VectorPair<_Float16> pairs = fp16::lines_of_rows(even, odd);
                out[(2 * pair) * fp16::kVectors + line] = pairs.low();
                out[(2 * pair + 1) * fp16::kVectors + line] = pairs.high();
            }
        }
    }

    [[gnu::always_inline]] static const Vector<_Float16> * source(const A & a, bool valid, int y, int x) {
        return vector::vectors(valid && y >= 0 && y < L::height(a) && x >= 0 && x < L::width(a)
                                   ? L::input(a) + (static_cast<size_t>(y) * L::width(a) + x) * L::kChannels
                                   : kZeroPixel);
    }
};

template <class A, RunLayout<A> L>
    requires(L::kRunBlocks > 0)
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    struct ColumnWeights : schedule::ProgressiveWeights<static_cast<size_t>(L::kRunBlocks) * L::kColumnBlockBytes,
                                                        runtime::DmaBypass::kBoth> {
        static int transfers(const A & a) { return L::blocks(a); }
        static schedule::Transfer transfer(const A & a, int block) {
            constexpr uint32_t kBytes = static_cast<uint32_t>(L::kColumnBlockBytes);
            return {static_cast<size_t>(block) * kBytes,
                    L::stream(a) + (static_cast<size_t>(L::first_block(a)) + block) * kBytes,
                    kBytes,
                    1,
                    kBytes,
                    kBytes};
        }
    };

    static void run(const A & a, schedule::Unit unit, schedule::In<Activations<L>> activations,
                    schedule::Resident<ColumnWeights> weights, schedule::Out<Outputs<L>> outputs) {
        tile::clear_fp16_accumulator();
        constexpr int kPerLoad = tile::tiles_per_load(L::kChannelTiles);
        const int blocks = L::blocks(a);
        const bool placing = unit.index == 0;
        int rows = L::kRows;
        if constexpr (L::kFlat) {
            const int first = unit.index * 32 * L::kRows;
            const int left = (L::output_height(a) * L::output_width(a) - first + 31) / 32;
            rows = left < rows ? left : rows;
        } else {
            const int left = L::output_height(a) - unit_origin<L>(a, unit.index).y;
            rows = left < rows ? left : rows;
        }
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < blocks; column++) {
                if (placing && row == 0) weights.wait(column);
                const uint8_t * block = weights.data + column * L::kColumnBlockBytes;
                for (int tap = 0; tap < L::kTaps; tap++) {
                    const int set =
                        L::kFlat ? row * L::kTaps + tap
                                 : (row * L::kStride + tap / L::kTapColumns) * L::kTapColumns + tap % L::kTapColumns;
                    for (int first = 0; first < L::kChannelTiles; first += kPerLoad) {
                        const int count = L::kChannelTiles - first < kPerLoad ? L::kChannelTiles - first : kPerLoad;
                        tile::multiply_fp16(
                            activations.data + (static_cast<size_t>(set) * L::kChannelTiles + first) * fp16::kVectors,
                            block + (static_cast<size_t>(tap) * L::kChannelTiles + first) * fp16::kBytes,
                            static_cast<uint32_t>(count) * fp16::kBytes - 1);
                    }
                }
                tile::load_output_block(block + static_cast<size_t>(L::kTaps) * L::kChannelTiles * fp16::kBytes);
                tile::store_fp16(outputs.data + (static_cast<size_t>(row) * L::kRunBlocks + column) * fp16::kVectors);
            }
        }
    }
};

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

template <int kColumns, bool kReluResidual = false, bool kRelu = false>
struct ToRows {
    using Output = _Float16;
    struct Arguments {
        const _Float16 * residual = nullptr;
        const _Float16 * second = nullptr;
    };
    static constexpr bool kAligned = kColumns % 64 == 0;

    [[gnu::always_inline]] static void write(_Float16 * out, const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int columns) {
        const size_t at = static_cast<size_t>(position.pixel) * kColumns + column;
        if (a.residual != nullptr) {
            const Vector<_Float16> residual = load(a.residual + at);
            row = row + (kReluResidual ? max(residual, Vector<_Float16>::zero()) : residual);
        }
        if (a.second != nullptr) row = row + load(a.second + at);
        if constexpr (kRelu) row = max(row, Vector<_Float16>::zero());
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

    [[gnu::always_inline]] static void write(_Float16 * out, const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int) {
        const int tap = column / kChannels;
        const int y = position.y * kKernel + tap / kKernel;
        const int x = position.x * kKernel + tap % kKernel;
        vector::store(out + (static_cast<size_t>(y) * a.input_width * kKernel + x) * kChannels + column % kChannels,
                      row);
    }
};

template <int kColumns>
struct ToF32Rows {
    using Output = float;
    struct Arguments {};

    [[gnu::always_inline]] static void write(float * out, const Arguments &, const Position & position, int column,
                                             Vector<_Float16> row, int columns) {
        const VectorPair<float> values = to_float32(row);
        float * target = out + static_cast<size_t>(position.pixel) * kColumns + column;
        vector::store(target, values.low());
        if (columns == 64) vector::store(target + 32, values.high());
    }
};

struct ToF32Relu {
    using Output = float;
    struct Arguments {};

    [[gnu::always_inline]] static void write(float * out, const Arguments &, const Position & position, int,
                                             Vector<_Float16> row, int) {
        vector::store(out + static_cast<size_t>(position.pixel) * 32,
                      max(to_float32(row).low(), Vector<float>::zero()));
    }
};

}
