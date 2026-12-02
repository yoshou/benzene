#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/accumulator.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"

// fp16 convolutions (kernels of odd sizes, padded by half their size) as HMX GEMMs. On strips, per unit kRows output
// rows of a 32-pixel column segment: the unit's input rows become activation tiles once per kernel column (its 32
// pixels of the segment, shifted by the column's offset, zero outside the input), and each output row takes, per tap,
// the tiles of its input row and kernel column. Flat (kFlat), per unit kRows blocks of 32 consecutive output pixels,
// each with its own tiles per tap. Each tap's tiles go against the tap's weight tiles (the weight stream,
// python/benzene/kernels/gemm_fp16.py, K tap-major), the arguments' column blocks resident (progressive: the first
// unit multiplies each column block as it arrives). The output tiles are written
// back by the writer: Writer::write(arguments, position, column, row, columns) of one output pixel's `columns` (64, or
// 32 for a last odd column block) columns from `column`, fp16.
namespace benzene::primitives::convolution_fp16 {

namespace fp16 = tile::fp16;
using vector::Vector;
using vector::VectorPair;

constexpr int kMaximumChannels = 2048;

// The input of the taps outside the image.
alignas(128) inline constexpr _Float16 kZeroPixel[kMaximumChannels] = {};

// NHWC fp16 pixels, `stride` halfwords apart (the shape's channels; aligned to 128 bytes, as the pixels' base).
struct Pixels {
    const _Float16 * data;
    int height;
    int width;
    int stride;
};

// kChannels input channels (a multiple of 64), a kernel of kTapRows x kTapColumns taps (odd), kStride, kColumns output
// columns (a multiple of 32), kRows output rows (flat: blocks of 32 pixels) per unit, kReluInput: the input through
// ReLU. The kernel adds kRunBlocks: the most column blocks of one Arguments (kernels/convolution_fp16.h).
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
    static constexpr int kInputRows = (kRows - 1) * kStride + kTapRows;                 // of a strip
    static constexpr int kTileSets = kFlat ? kRows * kTaps : kInputRows * kTapColumns;  // each kChannelTiles tiles
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kTaps * kChannelTiles + 1) * fp16::kBytes;
    static constexpr size_t kActivationBytes = static_cast<size_t>(kTileSets) * kChannelTiles * fp16::kBytes;
    static_assert(kChannels % 64 == 0 && kChannels <= kMaximumChannels && kColumns % 32 == 0 && kTapRows % 2 == 1 &&
                  kTapColumns % 2 == 1);
};

// The arguments: every unit against column blocks [first_block, first_block + blocks) (at most S::kRunBlocks); strip u
// is output rows (u / segments) kRows on of column segment u % segments.
template <class S, class Writer>
struct Arguments {
    Pixels input;
    int output_height;
    int output_width;
    int segments;
    const uint8_t * stream;
    typename Writer::Arguments out;
    int first_block;
    int blocks;
};

template <class S>
struct Activations : fp16::Buffer<S::kTileSets * S::kChannelTiles> {};
template <class S>
struct Outputs : fp16::Buffer<S::kRows * S::kRunBlocks> {};

// An output pixel: its index and its row and column in the output grid.
struct Position {
    int pixel;
    int y;
    int x;
};

// The unit's first output pixel.
template <class S, class Writer>
[[gnu::always_inline]] inline Position unit_origin(const Arguments<S, Writer> & args, int unit) {
    if constexpr (S::kFlat) {
        const int pixel = unit * S::kRows * 32;
        const int y = pixel / args.output_width;
        return {pixel, y, pixel - y * args.output_width};
    }
    const int y = unit / args.segments * S::kRows;
    const int x = unit % args.segments * 32;
    return {y * args.output_width + x, y, x};
}

// The next output pixel of a flat block (an output grid `width` pixels wide).
[[gnu::always_inline]] inline void step(Position & position, int width) {
    position.pixel++;
    if (++position.x == width) {
        position.x = 0;
        position.y++;
    }
}

// The output pixel `pixels` on (one division).
[[gnu::always_inline]] inline Position advance(const Position & position, int pixels, int width) {
    const int pixel = position.pixel + pixels;
    const int y = pixel / width;
    return {pixel, y, pixel - y * width};
}

// The unit's tile sets (strips: input row, kernel column; flat: block, tap), split by them; each part prefetches its
// sets' input of the next unit (a thread's next prefetch cancels a running one).
template <class S, class Writer>
struct Im2col {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    // The input of tile sets [first_set, end_set) of the unit at `origin`, as one box: of a strip, the sets' input rows
    // under the segment (with the kernel's columns); flat, the sets' blocks' input rows (with the kernel's; within one
    // output row the blocks' columns, else whole rows), a 1 x 1 kernel's as the pixels themselves.
    static void prefetch_sets(const Arguments<S, Writer> & args, const Position & origin, int first_set, int end_set) {
        const int pixels = args.output_height * args.output_width;
        if (origin.pixel >= pixels || first_set >= end_set) return;
        const uint32_t pixel_bytes = static_cast<uint32_t>(args.input.stride) * sizeof(_Float16);
        int y;
        int end_y;
        int x;
        int end_x;
        if constexpr (S::kFlat) {
            const int first = origin.pixel + first_set / S::kTaps * 32;
            int end = origin.pixel + ((end_set - 1) / S::kTaps + 1) * 32;
            end = end < pixels ? end : pixels;
            if (first >= end) return;
            if constexpr (S::kTaps == 1 && S::kStride == 1) {
                vector::prefetch_to_l2(args.input.data + static_cast<size_t>(first) * args.input.stride, pixel_bytes,
                                       pixel_bytes, static_cast<uint32_t>(end - first));
                return;
            }
            const int row = first / args.output_width;
            const int last_row = (end - 1) / args.output_width;
            y = row * S::kStride - S::kTapRows / 2;
            end_y = last_row * S::kStride + S::kTapRows / 2 + 1;
            x = row == last_row ? (first - row * args.output_width) * S::kStride - S::kTapColumns / 2 : 0;
            end_x = row == last_row ? (end - 1 - row * args.output_width) * S::kStride + S::kTapColumns / 2 + 1
                                    : args.input.width;
        } else {
            y = origin.y * S::kStride - S::kTapRows / 2 + first_set / S::kTapColumns;
            end_y = origin.y * S::kStride - S::kTapRows / 2 + (end_set - 1) / S::kTapColumns + 1;
            x = origin.x * S::kStride - S::kTapColumns / 2;
            end_x = x + 31 * S::kStride + S::kTapColumns;
        }
        y = y > 0 ? y : 0;
        end_y = end_y < args.input.height ? end_y : args.input.height;
        x = x > 0 ? x : 0;
        end_x = end_x < args.input.width ? end_x : args.input.width;
        if (end_y <= y || end_x <= x) return;
        vector::prefetch_to_l2(args.input.data + (static_cast<size_t>(y) * args.input.width + x) * args.input.stride,
                               static_cast<uint32_t>(end_x - x) * pixel_bytes,
                               static_cast<uint32_t>(args.input.width) * pixel_bytes, static_cast<uint32_t>(end_y - y));
    }

    // A tile set from 32 pixels kStride pixels apart from `first` (rows of kChannels channels).
    [[gnu::always_inline]] static void lines(const Vector<_Float16> * first, Vector<_Float16> * out) {
        constexpr int kPixelVectors = S::kChannels / 64;
        for (int pair = 0; pair < kPixelVectors; pair++) {
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) {
                Vector<_Float16> even = first[(2 * line) * S::kStride * kPixelVectors + pair];
                Vector<_Float16> odd = first[(2 * line + 1) * S::kStride * kPixelVectors + pair];
                if constexpr (S::kReluInput) {
                    even = max(even, Vector<_Float16>::zero());
                    odd = max(odd, Vector<_Float16>::zero());
                }
                const VectorPair<_Float16> pairs = fp16::lines_of_rows(even, odd);
                out[(2 * pair) * fp16::kVectors + line] = pairs.low();
                out[(2 * pair + 1) * fp16::kVectors + line] = pairs.high();
            }
        }
    }

    // The input pixel (y, x) of a valid output pixel, or the zero pixel.
    [[gnu::always_inline]] static const Vector<_Float16> * source(const Arguments<S, Writer> & args, bool valid, int y,
                                                                  int x) {
        return vector::vectors(valid && y >= 0 && y < args.input.height && x >= 0 && x < args.input.width
                                   ? args.input.data +
                                         (static_cast<size_t>(y) * args.input.width + x) * args.input.stride
                                   : kZeroPixel);
    }

    template <int kParts>
    static void run(const Arguments<S, Writer> & args, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Activations<S>> activations) {
        const Position origin = unit_origin(args, unit.index);
        const int first_set = S::kTileSets * part.index / kParts;
        const int end_set = S::kTileSets * (part.index + 1) / kParts;
        prefetch_sets(args, unit_origin(args, unit.index + 1), first_set, end_set);  // the part's of the next unit
        const int pixels = args.output_height * args.output_width;
        for (int set = first_set; set < end_set; set++) {
            const Vector<_Float16> * sources[32];
            if constexpr (S::kFlat) {  // block set / kTaps, tap set % kTaps
                const int tap = set % S::kTaps;
                const int dy = tap / S::kTapColumns - S::kTapRows / 2;
                const int dx = tap % S::kTapColumns - S::kTapColumns / 2;
                Position at = advance(origin, set / S::kTaps * 32, args.output_width);
                for (int p = 0; p < 32; p++) {
                    const int y = at.y * S::kStride + dy;
                    const int x = at.x * S::kStride + dx;
                    sources[p] = source(args, at.pixel < pixels, y, x);
                    step(at, args.output_width);
                }
            } else {  // input row set / kTapColumns, kernel column set % kTapColumns
                const int y = origin.y * S::kStride - S::kTapRows / 2 + set / S::kTapColumns;
                const int x = origin.x * S::kStride + set % S::kTapColumns - S::kTapColumns / 2;
                Vector<_Float16> * out =
                    activations.data + static_cast<size_t>(set) * S::kChannelTiles * fp16::kVectors;
                if (y >= 0 && y < args.input.height && x >= 0 && x + 31 * S::kStride < args.input.width &&
                    origin.x + 32 <= args.output_width) {  // the 32 pixels inside: kStride pixels apart
                    lines(vector::vectors(args.input.data +
                                          (static_cast<size_t>(y) * args.input.width + x) * S::kChannels),
                          out);
                    continue;
                }
                for (int p = 0; p < 32; p++) {
                    sources[p] = source(args, origin.x + p < args.output_width, y, x + p * S::kStride);
                }
            }
            Vector<_Float16> * out = activations.data + static_cast<size_t>(set) * S::kChannelTiles * fp16::kVectors;
            for (int pair = 0; pair < S::kChannels / 64; pair++) {
#pragma clang loop unroll(full)
                for (int line = 0; line < 16; line++) {
                    Vector<_Float16> even = sources[2 * line][pair];
                    Vector<_Float16> odd = sources[2 * line + 1][pair];
                    if constexpr (S::kReluInput) {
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
};

// The arguments' column blocks of the weight stream: a transfer per block.
template <class S, class Writer>
struct ColumnWeights : schedule::Weights<static_cast<size_t>(S::kRunBlocks) * S::kColumnBlockBytes> {
    static constexpr bool kProgressive = true;
    static int transfers(const Arguments<S, Writer> & args) { return args.blocks; }
    static schedule::Transfer transfer(const Arguments<S, Writer> & args, int block) {
        constexpr uint32_t kBytes = static_cast<uint32_t>(S::kColumnBlockBytes);
        return {static_cast<size_t>(block) * kBytes,
                args.stream + (static_cast<size_t>(args.first_block) + block) * kBytes,
                kBytes,
                1,
                kBytes,
                kBytes};
    }
};

// HMX: per output row of the unit and column block of the arguments, every tap's tile set times the tap's weight tiles.
template <class S, class Writer>
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const Arguments<S, Writer> & args, schedule::Unit unit, schedule::In<Activations<S>> activations,
                    schedule::Resident<ColumnWeights<S, Writer>> weights, schedule::Out<Outputs<S>> outputs) {
        tile::clear_fp16_accumulator();
        constexpr int kPerLoad = tile::tiles_per_load(S::kChannelTiles);
        const int blocks = args.blocks;
        const bool placing = unit.index == 0;
        int rows = S::kRows;  // those with output pixels
        if constexpr (S::kFlat) {
            const int first = unit.index * 32 * S::kRows;
            const int left = (args.output_height * args.output_width - first + 31) / 32;
            rows = left < rows ? left : rows;
        } else {
            const int left = args.output_height - unit_origin(args, unit.index).y;
            rows = left < rows ? left : rows;
        }
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < blocks; column++) {
                if (placing && row == 0) weights.wait(column);
                const uint8_t * block = weights.data + column * S::kColumnBlockBytes;
                for (int tap = 0; tap < S::kTaps; tap++) {
                    const int set =
                        S::kFlat ? row * S::kTaps + tap
                                 : (row * S::kStride + tap / S::kTapColumns) * S::kTapColumns + tap % S::kTapColumns;
                    for (int first = 0; first < S::kChannelTiles; first += kPerLoad) {
                        const int count = S::kChannelTiles - first < kPerLoad ? S::kChannelTiles - first : kPerLoad;
                        tile::multiply_fp16(
                            activations.data + (static_cast<size_t>(set) * S::kChannelTiles + first) * fp16::kVectors,
                            block + (static_cast<size_t>(tap) * S::kChannelTiles + first) * fp16::kBytes,
                            static_cast<uint32_t>(count) * fp16::kBytes - 1);
                    }
                }
                tile::load_output_block(block + static_cast<size_t>(S::kTaps) * S::kChannelTiles * fp16::kBytes);
                tile::store_fp16(outputs.data + (static_cast<size_t>(row) * S::kRunBlocks + column) * fp16::kVectors);
            }
        }
    }
};

// The unit's output tiles to the writer, pixel by pixel (64 columns: two column blocks, or one and zeros when kColumns
// is 32).
template <class S, class Writer>
struct Write {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Arguments<S, Writer> & args, schedule::Unit unit, schedule::In<Outputs<S>> outputs) {
        const Position origin = unit_origin(args, unit.index);
        const int pixels = args.output_height * args.output_width;
        for (int row = 0; row < S::kRows; row++) {
            // the row's first pixel and its pixels (a strip's row ends at the grid's)
            Position first;
            int count;
            if constexpr (S::kFlat) {
                first = advance(origin, 32 * row, args.output_width);
                count = pixels - first.pixel < 32 ? pixels - first.pixel : 32;
            } else {
                first = {origin.pixel + row * args.output_width, origin.y + row, origin.x};
                count = first.y < args.output_height
                            ? (args.output_width - origin.x < 32 ? args.output_width - origin.x : 32)
                            : 0;
            }
            if (count <= 0) break;
            const Vector<_Float16> * tiles = outputs.data + static_cast<size_t>(row) * S::kRunBlocks * fp16::kVectors;
            for (int column = 0; column < args.blocks; column += 2) {
                const Vector<_Float16> * a = tiles + static_cast<size_t>(column) * fp16::kVectors;
                const Vector<_Float16> * b = column + 1 < args.blocks ? a + fp16::kVectors : nullptr;
                const int channel = 32 * (args.first_block + column);
                const int columns = b != nullptr ? 64 : 32;
                Position at = first;
                for (int line = 0; 2 * line < count; line++) {
                    const VectorPair<_Float16> rows =
                        fp16::rows_of_lines(a[line], b != nullptr ? b[line] : Vector<_Float16>::zero());
                    Writer::write(args.out, at, channel, rows.low(), columns);
                    step(at, args.output_width);
                    if (2 * line + 1 >= count) break;
                    Writer::write(args.out, at, channel, rows.high(), columns);
                    step(at, args.output_width);
                }
            }
        }
    }
};

// ---- writers

// The first `bytes` bytes of v to any address, by masked stores (nothing else of the vectors there is written).
[[gnu::always_inline]] inline void store_first_bytes(void * address, Vector<_Float16> v, int bytes) {
    const auto at = reinterpret_cast<uintptr_t>(address);
    const int offset = static_cast<int>(at & 127);
    auto * base = reinterpret_cast<HVX_Vector *>(at - static_cast<uintptr_t>(offset));
    const HVX_Vector rotated = Q6_V_vlalign_VVR(v.bits, v.bits, offset);  // byte j: v's byte j - offset
    const int end = offset + bytes;
    Q6_vmem_QRIV(Q6_Q_and_QQn(Q6_Q_vsetq2_R(end < 128 ? end : 128), Q6_Q_vsetq_R(offset)), base, rotated);
    if (end > 128) Q6_vmem_QRIV(Q6_Q_vsetq_R(end - 128), base + 1, rotated);
}

// fp16 rows of kColumns columns (+ relu(residual) with kReluResidual, else + residual; + second; then ReLU with kRelu),
// each residual nullptr when absent; rows of kColumns not a multiple of 64 (128-byte aligned only at pixel 0) take
// unaligned and masked stores.
template <int kColumns, bool kReluResidual = false, bool kRelu = false>
struct ToRows {
    struct Arguments {
        _Float16 * out;
        const _Float16 * residual;
        const _Float16 * second;
    };
    static constexpr bool kAligned = kColumns % 64 == 0;

    [[gnu::always_inline]] static Vector<_Float16> load(const _Float16 * at) {
        return kAligned ? vector::load(at) : vector::load_unaligned(at);
    }

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int columns) {
        const size_t at = static_cast<size_t>(position.pixel) * kColumns + column;
        if (a.residual != nullptr) {
            const Vector<_Float16> residual = load(a.residual + at);
            row = row + (kReluResidual ? max(residual, Vector<_Float16>::zero()) : residual);
        }
        if (a.second != nullptr) row = row + load(a.second + at);
        if constexpr (kRelu) row = max(row, Vector<_Float16>::zero());
        if constexpr (kAligned) {
            vector::store(a.out + at, row);
        } else if (columns == 64) {
            vector::store_unaligned(a.out + at, row);
        } else {
            store_first_bytes(a.out + at, row, 2 * columns);
        }
    }
};

// A transposed convolution (kernel = stride = kKernel, columns (tap, output channel)) of the input pixels to the
// kKernel x kKernel output pixels of each, fp16 rows of kChannels (a multiple of 64) in a grid kKernel times the
// input's.
template <int kKernel, int kChannels>
struct ToTransposed {
    struct Arguments {
        _Float16 * out;
        int input_width;
    };

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int) {
        const int tap = column / kChannels;
        const int y = position.y * kKernel + tap / kKernel;
        const int x = position.x * kKernel + tap % kKernel;
        vector::store(a.out + (static_cast<size_t>(y) * a.input_width * kKernel + x) * kChannels + column % kChannels,
                      row);
    }
};

// f32 rows of kColumns columns (a 32-column chunk one vector).
template <int kColumns>
struct ToF32Rows {
    struct Arguments {
        float * out;
    };

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int columns) {
        const VectorPair<float> values = to_float32(row);
        float * out = a.out + static_cast<size_t>(position.pixel) * kColumns + column;
        vector::store(out, values.low());
        if (columns == 64) vector::store(out + 32, values.high());
    }
};

// f32 rows of 32 columns through ReLU (kColumns = 32).
struct ToF32Relu {
    struct Arguments {
        float * out;
    };

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int, Vector<_Float16> row,
                                             int) {
        vector::store(a.out + static_cast<size_t>(position.pixel) * 32,
                      max(to_float32(row).low(), Vector<float>::zero()));
    }
};

}  // namespace benzene::primitives::convolution_fp16
