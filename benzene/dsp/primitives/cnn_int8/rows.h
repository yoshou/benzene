#pragma once

#include "dsp/primitives/cnn_int8/layout.h"
#include "dsp/schedule/dataflow/patterns.h"
#include "dsp/schedule/storage.h"

namespace benzene::primitives::cnn_int8 {

template <int kCount>
struct RowValues {
    int height;
    int width;
    std::array<Weights, kCount> weights;
    const uint8_t * padding_codes = nullptr;
    schedule::AxisWindow columns{width};

    template <int kScale>
    size_t column(int y) const {
        return (static_cast<size_t>(y) * columns.extent + columns.offset) / kScale;
    }
};

template <class A>
concept RowArguments = requires(const A & a, int y) {
    { a.height } -> std::convertible_to<int>;
    { a.width } -> std::convertible_to<int>;
    { a.columns } -> std::convertible_to<schedule::AxisWindow>;
    { a.padding_codes } -> std::convertible_to<const uint8_t *>;
    { a.template column<1>(y) } -> std::convertible_to<size_t>;
};

template <int kScale, int kWidthMultiple, int kRadius = 1, int kHeightFactor = 2>
struct RowWindow : IntegerTiles {
    static_assert(kScale > 0 && kScale <= INT_MAX / 64 && kWidthMultiple > 0 && kHeightFactor > 0);
    static constexpr int kWindowQuantum = 64 * kScale;
    static constexpr int kHalo = ((kRadius - 1) / kWindowQuantum + 1) * kWindowQuantum;
    static_assert(kRadius > 0 && kWindowQuantum % kWidthMultiple == 0);

    static int extent(const auto & a) { return a.width; }
    static bool valid(const auto & a) {
        return a.columns.extent == a.width && !a.columns.offset && !a.columns.left && !a.columns.right &&
               valid_window(a);
    }
    static bool valid_window(const auto & a) {
        return fits(a.height, a.columns.extent) && a.height % (kHeightFactor * kScale) == 0 && a.width > 0 &&
               a.width % kWidthMultiple == 0 && a.width <= a.columns.extent && a.columns.offset >= 0 &&
               a.columns.offset <= a.columns.extent - a.width && a.columns.left >= 0 && a.columns.left < a.width &&
               a.columns.right >= 0 && a.columns.right < a.width - a.columns.left;
    }
    template <class A>
    static A window(const A & a, int first, int step) {
        A w = a;
        w.columns = schedule::AxisWindow::at(a.width, first, step, kHalo);
        w.width = w.columns.size(step);
        return w;
    }
};

template <class L, class A>
concept RowsLayout = Shaped<L> && RowArguments<A> && requires(const A & a) {
    typename L::Access;
    { L::kScale } -> std::convertible_to<int>;
    { L::kRingRows } -> std::convertible_to<int>;
    { L::kTiles } -> std::convertible_to<int>;
    { L::kDepth } -> std::convertible_to<int>;
    { L::kUnitRows } -> std::convertible_to<int>;
    { L::kPairs } -> std::convertible_to<int>;
    { L::kSlotRows } -> std::convertible_to<int>;
    { L::kGray } -> std::convertible_to<bool>;
    { L::kHybrid } -> std::convertible_to<bool>;
    { L::kThreeQuarter } -> std::convertible_to<bool>;
    { L::kPool } -> std::convertible_to<bool>;
    { L::kHwc } -> std::convertible_to<bool>;
    { L::kPadding } -> std::convertible_to<bool>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::units(a) } -> std::convertible_to<int>;
    { L::segments(a) } -> std::convertible_to<int>;
    { L::full(a) } -> std::convertible_to<int>;
    { L::half_tail(a) } -> std::convertible_to<bool>;
    { L::three_quarter_tail(a) } -> std::convertible_to<bool>;
    { L::tail(a) } -> std::convertible_to<bool>;
    { L::tail_tiles(a) } -> std::convertible_to<int>;
    { L::remainder(a) } -> std::convertible_to<int>;
    { L::row_bytes(a) } -> std::convertible_to<size_t>;
    { L::stride(a) } -> std::convertible_to<size_t>;
    { L::first(a) } -> std::convertible_to<int>;
    { L::end(a) } -> std::convertible_to<int>;
};

template <class L, class A>
concept ResultLayout = Shaped<L> && L::kBlocks > 0 && OutputPort<typename L::Port, A> && requires {
    { L::kPool } -> std::convertible_to<bool>;
    { L::kHwc } -> std::convertible_to<bool>;
};

template <class L, class A, class I>
concept ShiftLayout = RowsLayout<L, A> && !L::kGray && !L::kPool && L::kScale == I::kScale &&
                      L::kHybrid == I::kHybrid && L::kUnitRows == I::kUnitRows && L::kThreeQuarter == I::kThreeQuarter;

template <class L, class A, class I>
concept PoolLayout = RowsLayout<L, A> && L::kPool && L::kScale == I::kScale * 2 && L::kUnitRows == I::kUnitRows;

template <class L, class A, class I>
concept OutputLayout = ShiftLayout<L, A, I> || PoolLayout<L, A, I> || ResultLayout<L, A>;

template <int kChannels, int kRing, int kReduction = 1, bool kUseTail = false, bool kPooled = false, int kBatch = 2,
          bool kUseThreeQuarter = false>
struct Rows : Shape<kChannels> {
    static_assert(kRing >= 2 && kReduction > 0 && !(kChannels == 1 && kPooled));
    static_assert(kBatch == 2 || kBatch == 4);
    static_assert(kRing >= kBatch);
    static_assert(!kUseThreeQuarter || (kChannels != 1 && kUseTail && kBatch == 4));
    static constexpr bool kGray = kChannels == 1;
    static constexpr bool kHybrid = kUseTail;
    static constexpr bool kThreeQuarter = kUseThreeQuarter;
    static constexpr bool kPool = kPooled;
    static constexpr bool kHwc = false;
    static constexpr bool kPadding = false;
    static constexpr int kScale = kReduction;
    static constexpr int kRingRows = kRing;
    static constexpr int kUnitRows = kBatch;
    static constexpr int kPairs = kBatch / 2;
    static constexpr int kSlotRows = kPooled ? kPairs : kBatch;
    static_assert(kRing % kSlotRows == 0);
    static constexpr int kDepth = kRing / kSlotRows;
    static constexpr int kTiles = kGray ? 1 : 9 * (kChannels / 32);
    using Access = std::conditional_t<kGray, schedule::Exact,
                                      std::conditional_t<kPool, schedule::Downsample<2, 1, 1>, schedule::Stencil<>>>;

    static constexpr int ring_index(int y) {
        if constexpr ((kRing & (kRing - 1)) == 0)
            return y & (kRing - 1);
        else
            return static_cast<int>(static_cast<unsigned>(y) % static_cast<unsigned>(kRing));
    }

    static int height(const auto & a) { return static_cast<unsigned>(a.height) / kScale; }
    static int width(const auto & a) { return static_cast<unsigned>(a.width) / kScale; }
    static int units(const auto & a) { return height(a) / kUnitRows; }
    static int segments(const auto & a) { return (width(a) + 63u) / 64; }
    static bool half_tail(const auto & a) { return kHybrid && tile_int8::uses_half_tail(width(a)); }
    static bool three_quarter_tail(const auto & a) {
        return kThreeQuarter && tile_int8::uses_three_quarter_tail(width(a));
    }
    static bool tail(const auto & a) { return half_tail(a) || three_quarter_tail(a); }
    static int tail_tiles(const auto & a) { return three_quarter_tail(a) ? 3 : (half_tail(a) ? kPairs : 0); }
    static int full(const auto & a) { return tail(a) ? (width(a) >> 6) : segments(a); }
    static int remainder(const auto & a) { return width(a) & 63; }
    static size_t row_bytes(const auto & a) {
        if constexpr (kGray && kHybrid) {
            const size_t count = full(a);
            if (count > schedule::kVtcmBytes / tile_int8::kTileBytes) return schedule::kVtcmBytes + 1;
            return count * tile_int8::kTileBytes;
        }
        constexpr size_t kSegment = (kGray ? 1 : 3 * kChannels / 32) * tile_int8::kTileBytes;
        if constexpr (!kGray && kHybrid) {
            const size_t full_count = full(a);
            if (full_count > schedule::kVtcmBytes / kSegment) return schedule::kVtcmBytes + 1;
            const size_t tail_bytes = three_quarter_tail(a)
                                          ? static_cast<size_t>(3 * (kChannels / 32) * 12) * vector::kVectorBytes
                                          : (half_tail(a) ? kSegment / 2 : 0);
            const size_t total = full_count * kSegment + tail_bytes;
            if (total > schedule::kVtcmBytes) return schedule::kVtcmBytes + 1;
            return tile_int8::round_up_tile(total);
        }
        const size_t count = segments(a);
        if (count > schedule::kVtcmBytes / kSegment) return schedule::kVtcmBytes + 1;
        return tile_int8::round_up_tile(count * kSegment);
    }
    static size_t stride(const auto & a) {
        if constexpr (kGray && kHybrid) {
            const size_t rows = kUnitRows * row_bytes(a);
            const size_t total = rows + (tail(a) ? kPairs * tile_int8::kTileBytes : 0);
            return total > schedule::kVtcmBytes ? schedule::kVtcmBytes + 1 : total;
        }
        return kSlotRows * row_bytes(a);
    }
    static int first(const auto & a) { return a.columns.left / (64 * kScale); }
    static int end(const auto & a) { return a.columns.right ? (a.width - a.columns.right) / (64 * kScale) : full(a); }
};

template <int kChannels, int kRing, bool kPaddingValue, bool kHybrid>
struct HwcRows : Rows<kChannels, kRing, 1, kHybrid> {
    static constexpr bool kHwc = true;
    static constexpr bool kPadding = kPaddingValue;
};

template <int kChannels, int kRing, int kScale, bool kHybrid = false, int kBatch = 2, bool kUseThreeQuarter = false>
using PooledRows = Rows<kChannels, kRing, kScale, kHybrid, true, kBatch, kUseThreeQuarter>;

template <class PortType, int kChannels, bool kPooled, bool kInterleaved = false>
struct RowResult : Shape<kChannels> {
    using Port = PortType;
    static constexpr bool kPool = kPooled;
    static constexpr bool kHwc = kInterleaved;
};

template <int kBlocks, bool kPadding>
struct Border {
    using Element = uint8_t;
    static constexpr size_t kBytes = 3 * kBlocks * tile_int8::kTileBytes;
    static void init(uint8_t * p, const auto & a) {
        if constexpr (kPadding)
            tile_int8::fill_padding_row_tiles<kBlocks>(p, a.padding_codes);
        else
            tile_int8::clear_zero_tiles(p, 3 * kBlocks);
    }
};

template <Shaped I, Shaped O, int kSlots>
struct Accumulated : Shape<O::kChannels> {
    using Result = O;
    static constexpr int kDepth = kSlots;
    static size_t stride(const auto & a) {
        constexpr size_t kStep = I::kUnitRows * O::kBlocks * tile_int8::kTileBytes;
        const size_t segments = I::full(a);
        if (!segments) return vector::kVectorBytes;
        return segments > schedule::kVtcmBytes / kStep ? schedule::kVtcmBytes + 1 : segments * kStep;
    }
};

template <class L, class A, class I>
concept ProductLayout =
    ShiftLayout<L, A, I> || (std::derived_from<L, Accumulated<I, typename L::Result, L::kDepth>> &&
                             (PoolLayout<typename L::Result, A, I> || ResultLayout<typename L::Result, A>));

template <class I>
struct HasTail {
    static bool active(const auto & a) { return I::tail(a); }
};

template <class I, class O, int kSlots, bool kInput>
struct Tail : HasTail<I> {
    using Element = uint8_t;
    static constexpr int kDepth = kSlots;
    static size_t stride(const auto & a) {
        return static_cast<size_t>(I::tail_tiles(a)) * (kInput ? I::kTiles : O::kBlocks) * tile_int8::kTileBytes;
    }
};

}
