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

template <int kScale, int kWidthMultiple, int kRadius = 1>
struct RowWindow : IntegerTiles {
    static_assert(kScale > 0 && kScale <= INT_MAX / 64 && kWidthMultiple > 0);
    static constexpr int kWindowQuantum = 64 * kScale;
    static constexpr int kHalo = ((kRadius - 1) / kWindowQuantum + 1) * kWindowQuantum;
    static_assert(kRadius > 0 && kWindowQuantum % kWidthMultiple == 0);

    static int extent(const auto & a) { return a.width; }
    static bool valid(const auto & a) {
        return a.columns.extent == a.width && !a.columns.offset && !a.columns.left && !a.columns.right &&
               valid_window(a);
    }
    static bool valid_window(const auto & a) {
        return fits(a.height, a.columns.extent) && a.height % (2 * kScale) == 0 && a.width > 0 &&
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
    { L::kMask } -> std::convertible_to<int>;
    { L::kTiles } -> std::convertible_to<int>;
    { L::kDepth } -> std::convertible_to<int>;
    { L::kGray } -> std::convertible_to<bool>;
    { L::kHybrid } -> std::convertible_to<bool>;
    { L::kPool } -> std::convertible_to<bool>;
    { L::kHwc } -> std::convertible_to<bool>;
    { L::kPadding } -> std::convertible_to<bool>;
    { L::height(a) } -> std::convertible_to<int>;
    { L::width(a) } -> std::convertible_to<int>;
    { L::units(a) } -> std::convertible_to<int>;
    { L::segments(a) } -> std::convertible_to<int>;
    { L::full(a) } -> std::convertible_to<int>;
    { L::tail(a) } -> std::convertible_to<bool>;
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
concept ShiftLayout = RowsLayout<L, A> && !L::kGray && !L::kPool && L::kScale == I::kScale && L::kHybrid == I::kHybrid;

template <class L, class A, class I>
concept PoolLayout = RowsLayout<L, A> && L::kPool && L::kScale == I::kScale * 2;

template <class L, class A, class I>
concept OutputLayout = ShiftLayout<L, A, I> || PoolLayout<L, A, I> || ResultLayout<L, A>;

template <int kChannels, int kRing, int kReduction = 1, bool kUseTail = false, bool kPooled = false>
struct Rows : Shape<kChannels> {
    static_assert(kRing >= 2 && (kRing & (kRing - 1)) == 0);
    static_assert(kReduction > 0 && !(kChannels == 1 && (kUseTail || kPooled)));
    static constexpr bool kGray = kChannels == 1;
    static constexpr bool kHybrid = kUseTail;
    static constexpr bool kPool = kPooled;
    static constexpr bool kHwc = false;
    static constexpr bool kPadding = false;
    static constexpr int kScale = kReduction;
    static constexpr int kMask = kRing - 1;
    static constexpr int kDepth = kPooled ? kRing : kRing / 2;
    static constexpr int kTiles = kGray ? 1 : 9 * (kChannels / 32);
    using Access = std::conditional_t<kGray, schedule::Exact,
                                      std::conditional_t<kPool, schedule::Downsample<2, 1, 1>, schedule::Stencil<>>>;

    static int height(const auto & a) { return static_cast<unsigned>(a.height) / kScale; }
    static int width(const auto & a) { return static_cast<unsigned>(a.width) / kScale; }
    static int units(const auto & a) { return height(a) / 2; }
    static int segments(const auto & a) { return (width(a) + 63u) / 64; }
    static int full(const auto & a) { return (width(a) + (kHybrid ? 31u : 63u)) / 64; }
    static bool tail(const auto & a) { return kHybrid && tile_int8::uses_half_tail(width(a)); }
    static int remainder(const auto & a) { return width(a) & 63; }
    static size_t row_bytes(const auto & a) {
        constexpr size_t kSegment = (kGray ? 1 : 3 * kChannels / 32) * tile_int8::kTileBytes;
        const size_t count = kHybrid ? (width(a) + 31u) / 32 : segments(a);
        constexpr size_t kSize = kHybrid ? kSegment / 2 : kSegment;
        if (count > schedule::kVtcmBytes / kSize) return schedule::kVtcmBytes + 1;
        return tile_int8::round_up_tile(count * kSize);
    }
    static size_t stride(const auto & a) { return (kPool ? 1 : 2) * row_bytes(a); }
    static int first(const auto & a) { return a.columns.left / (64 * kScale); }
    static int end(const auto & a) { return a.columns.right ? (a.width - a.columns.right) / (64 * kScale) : full(a); }
};

template <int kChannels, int kRing, bool kPaddingValue, bool kHybrid>
struct HwcRows : Rows<kChannels, kRing, 1, kHybrid> {
    static constexpr bool kHwc = true;
    static constexpr bool kPadding = kPaddingValue;
};

template <int kChannels, int kRing, int kScale, bool kHybrid = false>
using PooledRows = Rows<kChannels, kRing, kScale, kHybrid, true>;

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
        constexpr size_t kStep = 2 * O::kBlocks * tile_int8::kTileBytes;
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
    static size_t stride(const auto &) { return (kInput ? I::kTiles : O::kBlocks) * tile_int8::kTileBytes; }
};

}
