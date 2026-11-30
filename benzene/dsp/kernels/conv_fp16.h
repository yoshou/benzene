#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/hmx/instructions.h"
#include "dsp/hvx/prefetch.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fetch.h"
#include "dsp/kernels/fp16_tile.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// fp16 convolutions (kernels of odd sizes, padded by half their size) as HMX GEMMs. On strips, per unit kRows output
// rows of a 32-pixel column segment: the unit's input rows become activation tiles once per kernel column (its 32
// pixels of the segment, shifted by the column's offset, zero outside the input), and each output row takes, per tap,
// the tiles of its input row and kernel column. Flat (kFlat), per unit kRows blocks of 32 consecutive output pixels,
// each with its own tiles per tap. Each tap's tiles go against the tap's weight tiles (the weight stream,
// python/benzene/kernels/gemm_fp16.py, K tap-major), in VTCM in runs of column blocks: the driver's own DMA places a
// run's during its first unit, which multiplies each column block as it arrives. The output tiles are written
// back by the writer W: W::write(arguments, position, column, row, columns) of one output pixel's `columns` (64, or 32
// for a last odd column block) columns from `column`, fp16.
namespace benzene::kernels::conv_fp16 {

using hvx::Vector;
using hvx::VectorPair;

constexpr size_t kVtcmBudget = size_t{7} << 20;  // a run's weights and buffers
constexpr int kMaximumChannels = 2048;

// The input of the taps outside the image.
alignas(128) inline constexpr _Float16 kZeroPixel[kMaximumChannels] = {};

// NHWC fp16 pixels, `stride` halfwords apart (the shape's channels; aligned to 128 bytes, as the pixels' base).
struct Pixels {
    const _Float16 * data;
    int rows;
    int columns;
    int stride;
};

// kC input channels (a multiple of 64), a kernel of kTapRows x kTapColumns taps (odd), kStride, kN output columns (a
// multiple of 32), kRows output rows (flat: blocks of 32 pixels) per unit, kReluInput: the input through ReLU.
template <int kCValue, int kTapRowsValue, int kTapColumnsValue, int kStrideValue, int kNValue, int kRowsValue,
          bool kReluInputValue = false, bool kFlatValue = false>
struct Shape {
    static constexpr int kC = kCValue;
    static constexpr int kTapRows = kTapRowsValue;
    static constexpr int kTapColumns = kTapColumnsValue;
    static constexpr int kTaps = kTapRows * kTapColumns;
    static constexpr int kStride = kStrideValue;
    static constexpr int kN = kNValue;
    static constexpr int kRows = kRowsValue;
    static constexpr bool kReluInput = kReluInputValue;
    static constexpr bool kFlat = kFlatValue;
    static constexpr int kCTiles = kC / 32;
    static constexpr int kInputRows = (kRows - 1) * kStride + kTapRows;                 // of a strip
    static constexpr int kTileSets = kFlat ? kRows * kTaps : kInputRows * kTapColumns;  // each kCTiles tiles
    static constexpr size_t kColumnBlockBytes = static_cast<size_t>(kTaps * kCTiles + 1) * fp16_tile::kBytes;
    static constexpr size_t kTileBytes = static_cast<size_t>(kTileSets) * kCTiles * fp16_tile::kBytes;
    // the most column blocks per run: all of them, or an even number (the writers take them in pairs)
    static constexpr int kRunBlocks = [] {
        const size_t room = kVtcmBudget - 3 * kTileBytes;
        int blocks = static_cast<int>(room / (kColumnBlockBytes + 3 * kRows * fp16_tile::kBytes));
        return blocks >= kN / 32 ? kN / 32 : blocks / 2 * 2;
    }();
    static_assert(kC % 64 == 0 && kC <= kMaximumChannels && kN % 32 == 0 && kTapRows % 2 == 1 && kTapColumns % 2 == 1 &&
                  kRunBlocks > 0);
};

// A run: units [first_unit, first_unit + units) against column blocks [first_block, first_block + blocks); strip u is
// output rows (u / segments) kRows on of column segment u % segments.
template <class S, class W>
struct Run {
    Pixels input;
    int output_rows;
    int output_columns;
    int segments;
    const uint8_t * stream;
    typename W::Arguments out;
    int first_block;
    int blocks;
    int first_unit;
    uint8_t * weights;          // the run's column blocks (VTCM)
    runtime::DmaRing * driver;  // places them (Multiply)
};

template <class S>
struct Tiles : fp16_tile::Buffer<S::kTileSets * S::kCTiles> {};
template <class S>
struct Outputs : fp16_tile::Buffer<S::kRows * S::kRunBlocks> {};

// An output pixel: its index and its row and column in the output grid.
struct Position {
    int pixel;
    int y;
    int x;
};

// The unit's first output pixel.
template <class S, class W>
[[gnu::always_inline]] inline Position unit_origin(const Run<S, W> & r, int unit) {
    const int index = r.first_unit + unit;
    if constexpr (S::kFlat) {
        const int pixel = index * S::kRows * 32;
        const int y = pixel / r.output_columns;
        return {pixel, y, pixel - y * r.output_columns};
    }
    const int y = index / r.segments * S::kRows;
    const int x = index % r.segments * 32;
    return {y * r.output_columns + x, y, x};
}

// The next output pixel of a flat block.
[[gnu::always_inline]] inline void step(Position & position, int columns) {
    position.pixel++;
    if (++position.x == columns) {
        position.x = 0;
        position.y++;
    }
}

// The output pixel `pixels` on (one division).
[[gnu::always_inline]] inline Position advance(const Position & position, int pixels, int columns) {
    const int pixel = position.pixel + pixels;
    const int y = pixel / columns;
    return {pixel, y, pixel - y * columns};
}

// The unit's tile sets (strips: input row, kernel column; flat: block, tap), split by them; each part prefetches its
// sets' input of the next unit (a thread's next prefetch cancels a running one).
template <class S, class W>
struct BuildTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    // The input of tile sets [first_set, end_set) of the unit at `origin`, as one box: of a strip, the sets' input rows
    // under the segment (with the kernel's columns); flat, the sets' blocks' input rows (with the kernel's; within one
    // output row the blocks' columns, else whole rows), a 1 x 1 kernel's as the pixels themselves.
    static void prefetch_sets(const Run<S, W> & r, const Position & origin, int first_set, int end_set) {
        const int pixels = r.output_rows * r.output_columns;
        if (origin.pixel >= pixels || first_set >= end_set) return;
        const uint32_t pixel_bytes = static_cast<uint32_t>(r.input.stride) * sizeof(_Float16);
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
                hvx::prefetch_to_l2(r.input.data + static_cast<size_t>(first) * r.input.stride, pixel_bytes,
                                    pixel_bytes, static_cast<uint32_t>(end - first));
                return;
            }
            const int row = first / r.output_columns;
            const int last_row = (end - 1) / r.output_columns;
            y = row * S::kStride - S::kTapRows / 2;
            end_y = last_row * S::kStride + S::kTapRows / 2 + 1;
            x = row == last_row ? (first - row * r.output_columns) * S::kStride - S::kTapColumns / 2 : 0;
            end_x = row == last_row ? (end - 1 - row * r.output_columns) * S::kStride + S::kTapColumns / 2 + 1
                                    : r.input.columns;
        } else {
            y = origin.y * S::kStride - S::kTapRows / 2 + first_set / S::kTapColumns;
            end_y = origin.y * S::kStride - S::kTapRows / 2 + (end_set - 1) / S::kTapColumns + 1;
            x = origin.x * S::kStride - S::kTapColumns / 2;
            end_x = x + 31 * S::kStride + S::kTapColumns;
        }
        y = y > 0 ? y : 0;
        end_y = end_y < r.input.rows ? end_y : r.input.rows;
        x = x > 0 ? x : 0;
        end_x = end_x < r.input.columns ? end_x : r.input.columns;
        if (end_y <= y || end_x <= x) return;
        hvx::prefetch_to_l2(r.input.data + (static_cast<size_t>(y) * r.input.columns + x) * r.input.stride,
                            static_cast<uint32_t>(end_x - x) * pixel_bytes,
                            static_cast<uint32_t>(r.input.columns) * pixel_bytes, static_cast<uint32_t>(end_y - y));
    }

    // A tile set from 32 pixels kStride pixels apart from `first` (rows of kC channels).
    [[gnu::always_inline]] static void lines(const Vector<_Float16> * first, Vector<_Float16> * out) {
        constexpr int kPixelVectors = S::kC / 64;
        for (int pair = 0; pair < kPixelVectors; pair++) {
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) {
                Vector<_Float16> even = first[(2 * line) * S::kStride * kPixelVectors + pair];
                Vector<_Float16> odd = first[(2 * line + 1) * S::kStride * kPixelVectors + pair];
                if constexpr (S::kReluInput) {
                    even = max(even, Vector<_Float16>::zero());
                    odd = max(odd, Vector<_Float16>::zero());
                }
                const VectorPair<_Float16> pairs = fp16_tile::lines_of_rows(even, odd);
                out[(2 * pair) * fp16_tile::kVectors + line] = pairs.low();
                out[(2 * pair + 1) * fp16_tile::kVectors + line] = pairs.high();
            }
        }
    }

    // The input pixel (y, x) of a valid output pixel, or the zero pixel.
    [[gnu::always_inline]] static const Vector<_Float16> * source(const Run<S, W> & r, bool valid, int y, int x) {
        return hvx::vectors(valid && y >= 0 && y < r.input.rows && x >= 0 && x < r.input.columns
                                ? r.input.data + (static_cast<size_t>(y) * r.input.columns + x) * r.input.stride
                                : kZeroPixel);
    }

    template <int kParts>
    static void run(const Run<S, W> & r, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Tiles<S>> tiles) {
        const Position origin = unit_origin(r, unit.index);
        const int first_set = S::kTileSets * part.index / kParts;
        const int end_set = S::kTileSets * (part.index + 1) / kParts;
        prefetch_sets(r, unit_origin(r, unit.index + 1), first_set, end_set);  // the part's of the next unit
        const int pixels = r.output_rows * r.output_columns;
        for (int set = first_set; set < end_set; set++) {
            const Vector<_Float16> * sources[32];
            if constexpr (S::kFlat) {  // block set / kTaps, tap set % kTaps
                const int tap = set % S::kTaps;
                const int dy = tap / S::kTapColumns - S::kTapRows / 2;
                const int dx = tap % S::kTapColumns - S::kTapColumns / 2;
                Position at = advance(origin, set / S::kTaps * 32, r.output_columns);
                for (int p = 0; p < 32; p++) {
                    const int y = at.y * S::kStride + dy;
                    const int x = at.x * S::kStride + dx;
                    sources[p] = source(r, at.pixel < pixels, y, x);
                    step(at, r.output_columns);
                }
            } else {  // input row set / kTapColumns, kernel column set % kTapColumns
                const int y = origin.y * S::kStride - S::kTapRows / 2 + set / S::kTapColumns;
                const int x = origin.x * S::kStride + set % S::kTapColumns - S::kTapColumns / 2;
                Vector<_Float16> * out = tiles.data + static_cast<size_t>(set) * S::kCTiles * fp16_tile::kVectors;
                if (y >= 0 && y < r.input.rows && x >= 0 && x + 31 * S::kStride < r.input.columns &&
                    origin.x + 32 <= r.output_columns) {  // the 32 pixels inside: kStride pixels apart
                    lines(hvx::vectors(r.input.data + (static_cast<size_t>(y) * r.input.columns + x) * S::kC), out);
                    continue;
                }
                for (int p = 0; p < 32; p++) {
                    sources[p] = source(r, origin.x + p < r.output_columns, y, x + p * S::kStride);
                }
            }
            Vector<_Float16> * out = tiles.data + static_cast<size_t>(set) * S::kCTiles * fp16_tile::kVectors;
            for (int pair = 0; pair < S::kC / 64; pair++) {
#pragma clang loop unroll(full)
                for (int line = 0; line < 16; line++) {
                    Vector<_Float16> even = sources[2 * line][pair];
                    Vector<_Float16> odd = sources[2 * line + 1][pair];
                    if constexpr (S::kReluInput) {
                        even = max(even, Vector<_Float16>::zero());
                        odd = max(odd, Vector<_Float16>::zero());
                    }
                    const VectorPair<_Float16> lines = fp16_tile::lines_of_rows(even, odd);
                    out[(2 * pair) * fp16_tile::kVectors + line] = lines.low();
                    out[(2 * pair + 1) * fp16_tile::kVectors + line] = lines.high();
                }
            }
        }
    }
};

// HMX: per output row of the unit and column block of the run, every tap's tile set times the tap's weight tiles.
template <class S, class W>
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static constexpr int kAhead = runtime::DmaRing::kCapacity - 2;

    static void run(const Run<S, W> & r, schedule::Unit unit, schedule::In<Tiles<S>> tiles,
                    schedule::Out<Outputs<S>> out) {
        hmx::clear_fp16_accumulator();
        constexpr int kPerLoad = hmx::tiles_per_load(S::kCTiles);
        const int blocks = r.blocks;
        const bool placing = r.first_unit + unit.index == 0;
        int pushed = 0;
        const auto push_to = [&](int end) {
            for (end = end < blocks ? end : blocks; pushed < end; pushed++) {
                r.driver->push_contiguous(
                    r.weights + static_cast<size_t>(pushed) * S::kColumnBlockBytes,
                    r.stream + (static_cast<size_t>(r.first_block) + pushed) * S::kColumnBlockBytes,
                    static_cast<uint32_t>(S::kColumnBlockBytes));
            }
        };
        if (placing) {
            r.driver->initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
            push_to(kAhead);
        }
        int rows = S::kRows;  // those with output pixels
        if constexpr (S::kFlat) {
            const int first = (r.first_unit + unit.index) * 32 * S::kRows;
            const int left = (r.output_rows * r.output_columns - first + 31) / 32;
            rows = left < rows ? left : rows;
        } else {
            const int left = r.output_rows - unit_origin(r, unit.index).y;
            rows = left < rows ? left : rows;
        }
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < blocks; column++) {
                if (placing && row == 0) {
                    r.driver->pop();
                    push_to(column + 1 + kAhead);
                }
                const uint8_t * weights = r.weights + column * S::kColumnBlockBytes;
                for (int tap = 0; tap < S::kTaps; tap++) {
                    const int set =
                        S::kFlat ? row * S::kTaps + tap
                                 : (row * S::kStride + tap / S::kTapColumns) * S::kTapColumns + tap % S::kTapColumns;
                    for (int first = 0; first < S::kCTiles; first += kPerLoad) {
                        const int count = S::kCTiles - first < kPerLoad ? S::kCTiles - first : kPerLoad;
                        hmx::multiply_fp16(
                            tiles.data + (static_cast<size_t>(set) * S::kCTiles + first) * fp16_tile::kVectors,
                            weights + (static_cast<size_t>(tap) * S::kCTiles + first) * fp16_tile::kBytes,
                            static_cast<uint32_t>(count) * fp16_tile::kBytes - 1);
                    }
                }
                hmx::load_output_block(weights + static_cast<size_t>(S::kTaps) * S::kCTiles * fp16_tile::kBytes);
                hmx::store_fp16(out.data + (static_cast<size_t>(row) * S::kRunBlocks + column) * fp16_tile::kVectors);
            }
        }
    }
};

// The unit's output tiles to W, pixel by pixel (64 columns: two column blocks, or one and zeros when kN is 32).
template <class S, class W>
struct WriteTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Run<S, W> & r, schedule::Unit unit, schedule::In<Outputs<S>> in) {
        const Position origin = unit_origin(r, unit.index);
        const int pixels = r.output_rows * r.output_columns;
        for (int row = 0; row < S::kRows; row++) {
            // the row's first pixel and its pixels (a strip's row ends at the grid's)
            Position first;
            int count;
            if constexpr (S::kFlat) {
                first = advance(origin, 32 * row, r.output_columns);
                count = pixels - first.pixel < 32 ? pixels - first.pixel : 32;
            } else {
                first = {origin.pixel + row * r.output_columns, origin.y + row, origin.x};
                count =
                    first.y < r.output_rows ? (r.output_columns - origin.x < 32 ? r.output_columns - origin.x : 32) : 0;
            }
            if (count <= 0) break;
            const Vector<_Float16> * tiles = in.data + static_cast<size_t>(row) * S::kRunBlocks * fp16_tile::kVectors;
            for (int column = 0; column < r.blocks; column += 2) {
                const Vector<_Float16> * a = tiles + static_cast<size_t>(column) * fp16_tile::kVectors;
                const Vector<_Float16> * b = column + 1 < r.blocks ? a + fp16_tile::kVectors : nullptr;
                const int channel = 32 * (r.first_block + column);
                const int columns = b != nullptr ? 64 : 32;
                Position at = first;
                for (int line = 0; 2 * line < count; line++) {
                    const VectorPair<_Float16> rows =
                        fp16_tile::rows_of_lines(a[line], b != nullptr ? b[line] : Vector<_Float16>::zero());
                    W::write(r.out, at, channel, rows.low(), columns);
                    step(at, r.output_columns);
                    if (2 * line + 1 >= count) break;
                    W::write(r.out, at, channel, rows.high(), columns);
                    step(at, r.output_columns);
                }
            }
        }
    }
};

template <class S, class W>
using Schedule = schedule::Pipeline<
    Run<S, W>,
    schedule::Chain<schedule::Stage<BuildTiles<S, W>, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<3>>,
                    schedule::Stage<Multiply<S, W>, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<WriteTiles<S, W>, schedule::OnWorkers<1>>>>;

// The convolution of `input` into the output grid (output_rows x output_columns pixels): per run of column blocks the
// strips in runs of at most kMaximumUnits.
template <class S, class W>
runtime::Status run(runtime::Session & session, const Pixels & input, int output_rows, int output_columns,
                    const uint8_t * stream, const typename W::Arguments & out) {
    if (input.stride != S::kC) return std::unexpected(runtime::Error::kBadParameter);
    const int segments = (output_columns + 31) / 32;
    const int units = S::kFlat ? (output_rows * output_columns + 32 * S::kRows - 1) / (32 * S::kRows)
                               : (output_rows + S::kRows - 1) / S::kRows * segments;
    const int chunks = (units + schedule::kMaximumUnits - 1) / schedule::kMaximumUnits;
    const int per_chunk = chunks > 0 ? (units + chunks - 1) / chunks : 0;
    constexpr size_t kWeightBytes = static_cast<size_t>(S::kRunBlocks) * S::kColumnBlockBytes;
    runtime::DmaRing * driver = fetch::driver_ring(session);
    if (driver == nullptr || kWeightBytes > session.vtcm_bytes()) return std::unexpected(runtime::Error::kNoMemory);
    uint8_t * weights = session.vtcm() + session.vtcm_bytes() - kWeightBytes;
    runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - kWeightBytes));
    for (int first_block = 0; first_block < S::kN / 32; first_block += S::kRunBlocks) {
        const int blocks = S::kN / 32 - first_block < S::kRunBlocks ? S::kN / 32 - first_block : S::kRunBlocks;
        for (int first = 0; first < units; first += per_chunk) {
            const Run<S, W> r{input,       output_rows, output_columns, segments, stream, out,
                              first_block, blocks,      first,          weights,  driver};
            if (const runtime::Status status =
                    Schedule<S, W>::run(below, r, units - first < per_chunk ? units - first : per_chunk);
                !status) {
                return status;
            }
        }
    }
    return {};
}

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

// fp16 rows of kN columns (+ relu(residual) with kReluResidual, else + residual; + second; then ReLU with kRelu), each
// residual nullptr when absent; rows of kN not a multiple of 64 (128-byte aligned only at pixel 0) take unaligned and
// masked stores.
template <int kN, bool kReluResidual = false, bool kRelu = false>
struct ToRows {
    struct Arguments {
        _Float16 * out;
        const _Float16 * residual;
        const _Float16 * second;
    };
    static constexpr bool kAligned = kN % 64 == 0;

    [[gnu::always_inline]] static Vector<_Float16> load(const _Float16 * at) {
        return kAligned ? hvx::load(at) : hvx::load_unaligned(at);
    }

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int columns) {
        const size_t at = static_cast<size_t>(position.pixel) * kN + column;
        if (a.residual != nullptr) {
            const Vector<_Float16> residual = load(a.residual + at);
            row = row + (kReluResidual ? max(residual, Vector<_Float16>::zero()) : residual);
        }
        if (a.second != nullptr) row = row + load(a.second + at);
        if constexpr (kRelu) row = max(row, Vector<_Float16>::zero());
        if constexpr (kAligned) {
            hvx::store(a.out + at, row);
        } else if (columns == 64) {
            hvx::store_unaligned(a.out + at, row);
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
        int input_columns;
    };

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int) {
        const int tap = column / kChannels;
        const int y = position.y * kKernel + tap / kKernel;
        const int x = position.x * kKernel + tap % kKernel;
        hvx::store(a.out + (static_cast<size_t>(y) * a.input_columns * kKernel + x) * kChannels + column % kChannels,
                   row);
    }
};

// f32 rows of kN columns (a 32-column chunk one vector).
template <int kN>
struct ToF32Rows {
    struct Arguments {
        float * out;
    };

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int column,
                                             Vector<_Float16> row, int columns) {
        const VectorPair<float> values = to_float32(row);
        float * out = a.out + static_cast<size_t>(position.pixel) * kN + column;
        hvx::store(out, values.low());
        if (columns == 64) hvx::store(out + 32, values.high());
    }
};

// f32 rows of 32 columns through ReLU (kN = 32).
struct ToF32Relu {
    struct Arguments {
        float * out;
    };

    [[gnu::always_inline]] static void write(const Arguments & a, const Position & position, int, Vector<_Float16> row,
                                             int) {
        hvx::store(a.out + static_cast<size_t>(position.pixel) * 32, max(to_float32(row).low(), Vector<float>::zero()));
    }
};

}  // namespace benzene::kernels::conv_fp16
