#pragma once

#include <array>
#include <climits>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "dsp/schedule/dependency.h"
#include "dsp/schedule/window.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/native_int8.h"

namespace benzene::primitives::native_int8 {

namespace tile_int8 = tile::native_int8;
using schedule::Engine;
using schedule::In;
using schedule::Out;
using schedule::Resident;
using schedule::Shared;
using schedule::Unit;
using schedule::Update;
using schedule::When;
using vector::Vector;

struct Weights {
    const uint8_t * stream;
    const uint8_t * output;
};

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

struct IntegerTiles {
    static void driver_init(const auto &) { tile::clear_integer_accumulator(); }
    static bool fits(int height, int width) { return height > 0 && width > 0 && width <= (INT_MAX - 63) / height; }
};

template <class A>
concept RowArguments = requires(const A & a, int y) {
    { a.height } -> std::convertible_to<int>;
    { a.width } -> std::convertible_to<int>;
    { a.columns } -> std::convertible_to<schedule::AxisWindow>;
    { a.padding_codes } -> std::convertible_to<const uint8_t *>;
    { a.template column<1>(y) } -> std::convertible_to<size_t>;
};

template <class A, int kIndex>
concept Weighted = kIndex >= 0 && requires(const A & a) {
    requires kIndex < std::tuple_size<decltype(a.weights)>::value;
    { a.weights[kIndex].stream } -> std::convertible_to<const uint8_t *>;
    { a.weights[kIndex].output } -> std::convertible_to<const uint8_t *>;
};

template <class P, class A>
concept InputPort = requires(const A & a) {
    { a.template read<P>() } -> std::convertible_to<const uint8_t *>;
};

template <class P, class A, class T = uint8_t>
concept OutputPort = requires(const A & a) {
    { a.template write<P>() } -> std::convertible_to<T *>;
};

template <class P, class A>
concept TapPort = std::is_void_v<P> || OutputPort<P, A>;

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

template <int kIndex, int kBlocks>
struct Bias {
    using Element = uint8_t;
    static constexpr size_t kBytes = kBlocks * tile_int8::kBiasBlockBytes;
    static bool valid(const Weighted<kIndex> auto & a) { return a.weights[kIndex].output != nullptr; }
    static void init(uint8_t * p, const Weighted<kIndex> auto & a) { memcpy(p, a.weights[kIndex].output, kBytes); }
};

template <int kIndex, int kTiles, int kBlocks, bool kWithOutput = false>
struct Kernel {
    static constexpr size_t kBytes = kWithOutput ? tile_int8::packed_weight_stream_bytes<kTiles, kBlocks>()
                                                 : tile_int8::packed_weights_only_bytes<kTiles, kBlocks>();
    static const uint8_t * source(const Weighted<kIndex> auto & a) { return a.weights[kIndex].stream; }
    static uint32_t push(runtime::DmaRing & ring, uint8_t * p, const Weighted<kIndex> auto & a) {
        if constexpr (kWithOutput)
            return tile_int8::push_packed_weights_with_output<kTiles, kBlocks>(ring, p, source(a));
        else
            return tile_int8::push_packed_weights_only<kTiles, kBlocks>(ring, p, source(a));
    }
};

template <int kChannelsValue>
struct Shape {
    static_assert(kChannelsValue > 0 && (kChannelsValue == 1 || kChannelsValue % 32 == 0));
    using Element = uint8_t;
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kBlocks = kChannelsValue / 32;
    static bool fits(int height, int width) {
        if constexpr (kChannels == 1)
            return IntegerTiles::fits(height, width);
        else
            return tile_int8::tile_count_of(height, width) <=
                   (SIZE_MAX - tile_int8::kTileBytes) / tile_int8::kTileBytes / kBlocks;
    }
};

template <class L>
concept Shaped = std::derived_from<L, Shape<L::kChannels>>;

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

template <class A, InputPort<A> Port, RowsLayout<A> I>
    requires(!I::kPool && I::kScale == 1)
struct ReadRows {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return a.template read<Port>() && I::fits(a.height, a.columns.extent); }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, Out<I> rows) {
        const auto * image = a.template read<Port>();
        const size_t pitch = I::row_bytes(a);
        for (int r = 0; r < 2; r++) {
            const int y = 2 * u.index + r;
            auto * dst = vector::vectors(rows.data + r * pitch);
            if constexpr (I::kGray) {
                tile_int8::pack_single_channel_row(image + a.columns.offset, a.height, a.width, a.columns.extent, y,
                                                   dst);
            } else if constexpr (I::kHwc) {
                tile_int8::pack_hwc_row_to_ring<I::kBlocks>(image + a.template column<1>(y) * I::kChannels,
                                                            I::kPadding ? a.padding_codes : nullptr, a.width,
                                                            I::full(a), I::tail(a), I::remainder(a), dst);
            } else {
                auto * map = vector::vectors(tile_int8::align_tile_pointer(image));
                tile_int8::shift_native_map_row<I::kBlocks>(map + a.columns.offset / 4, y, a.width,
                                                            tile_int8::row_quads_of(a.columns.extent),
                                                            tile_int8::plane_quads_of(a.height, a.columns.extent),
                                                            I::full(a), I::tail(a), I::remainder(a), dst);
            }
        }
    }
};

template <class A, RowsLayout<A> I, class T>
    requires I::kHybrid
struct GatherTail {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return I::tail(a) ? I::units(a) : 0; }
    static void run(const A & a, Unit u, When<HasTail<I>, In<I, typename I::Access>> rows, Out<T> output) {
        const size_t stride = rows.value.stride / ((I::kPool ? 1 : 2) * vector::kVectorBytes);
        const size_t offset = static_cast<size_t>(I::full(a)) * 3 * I::kBlocks * tile_int8::kTileVectors;
        tile_int8::pack_half_tail_pair<I::kBlocks, I::kMask, I::kPadding>(
            vector::vectors(rows.value.data), stride, offset, I::height(a), u.index, vector::vectors(output.data),
            I::kPadding ? a.padding_codes : nullptr);
    }
};

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O>
    requires Weighted<A, kWeight>
struct RowKernel {
    static constexpr Engine kEngine = Engine::kHmx;
    static constexpr int kBlocks = O::kBlocks;
    using W = Kernel<kWeight, I::kTiles, kBlocks>;
    using B = Bias<kWeight, kBlocks>;
    static constexpr bool kDirect = RowsLayout<O, A>;
    static constexpr size_t kBlock = kBlocks * tile_int8::kTileBytes;
    static constexpr size_t kStep = kDirect ? 3 * kBlock : kBlock;
    static int units(const A & a) { return I::units(a); }
    static constexpr size_t kCenter = kDirect ? kBlock : 0;
    static size_t output_stride(const A & a, int segments) {
        if constexpr (kDirect)
            return O::row_bytes(a);
        else
            return segments * kBlock;
    }
};

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O>
    requires Weighted<A, kWeight> && (!I::kGray)
struct ConvolveRows : RowKernel<A, kWeight, I, O> {
    using Base = RowKernel<A, kWeight, I, O>;
    static void run(const A & a, Unit u, In<I, typename I::Access> input, Resident<typename Base::W> filter,
                    Shared<typename Base::B> bias, Shared<Border<I::kBlocks, I::kPadding>> border, Out<O> output) {
        constexpr int kTileRow = 3 * I::kBlocks;
        constexpr size_t kBytes = kTileRow * tile_int8::kTileBytes;
        const int segments = I::full(a);
        const int height = I::height(a);
        const size_t stride = input.stride / (I::kPool ? 1 : 2);
        const size_t pitch = Base::output_stride(a, segments);
        const auto row = [&](int y) { return input.data + static_cast<size_t>(y & I::kMask) * stride; };
        for (int r = 0; r < 2; ++r) {
            const int y = 2 * u.index + r;
            const bool last = y + 1 == height;
            auto * top = y ? row(y - 1) : border.data;
            auto * mid = row(y);
            auto * bottom = last ? border.data : row(y + 1);
            auto * dst = output.data + r * pitch + Base::kCenter;
            for (int s = 0; s < segments; s++) {
                tile_int8::multiply_packed_saturated_3row<kTileRow>(top, mid, bottom, filter.data, bias.data,
                                                                    O::kBlocks, dst, tile_int8::kTileBytes);
                top += y ? kBytes : 0;
                mid += kBytes;
                bottom += last ? 0 : kBytes;
                dst += Base::kStep;
            }
        }
    }
};

template <class A, int kWeight, RowsLayout<A> I, ProductLayout<A, I> O>
    requires Weighted<A, kWeight> && I::kGray
struct ConvolveGray : RowKernel<A, kWeight, I, O> {
    using Base = RowKernel<A, kWeight, I, O>;
    static void run(const A & a, In<I> input, Resident<typename Base::W> filter, Shared<typename Base::B> bias,
                    Out<O> output) {
        const auto * src = input.data;
        const int segments = I::segments(a);
        const size_t pitch = Base::output_stride(a, segments);
        for (int r = 0; r < 2; ++r) {
            auto * dst = output.data + r * pitch + Base::kCenter;
            for (int s = 0; s < segments; ++s) {
                tile_int8::multiply_packed_saturated_tile<1>(src, filter.data, bias.data, O::kBlocks, dst,
                                                             tile_int8::kTileBytes);
                src += tile_int8::kTileBytes;
                dst += Base::kStep;
            }
        }
    }
};

template <class A, int kWeight, RowsLayout<A> I, OutputLayout<A, I> O, int kSlots>
    requires Weighted<A, kWeight> && I::kHybrid
struct ConvolveTail {
    static constexpr Engine kEngine = Engine::kHmx;
    static int units(const A & a) { return I::units(a); }
    static void run(When<HasTail<I>, In<Tail<I, O, kSlots, true>>> in,
                    Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> w, Shared<Bias<kWeight, O::kBlocks>> bias,
                    Out<Tail<I, O, kSlots, false>> out) {
        if (in.active)
            tile_int8::multiply_packed_saturated_tile<I::kTiles>(in.value.data, w.data, bias.data, O::kBlocks, out.data,
                                                                 tile_int8::kTileBytes);
    }
};

inline const Vector<uint8_t> * tail_vectors() {
    return nullptr;
}
template <class C, class T>
inline const Vector<uint8_t> * tail_vectors(When<C, In<T>> tail) {
    return tail.active ? vector::vectors(tail.value.data) : nullptr;
}

template <class Port, class I, class O, bool kShifted = false>
inline void tap(const auto & a, int unit, const Vector<uint8_t> * input, size_t stride, const Vector<uint8_t> * tail) {
    if constexpr (!std::is_void_v<Port>) {
        constexpr size_t kSize = O::kBlocks * tile_int8::kTileVectors;
        auto * base = a.template write<Port>();
        const int first = I::first(a);
        const int end = I::end(a);
        const int width = I::width(a);
        for (int row = 0; row < 2; row++) {
            auto * dst = base + a.template column<I::kScale>(2 * unit + row) * O::kChannels;
            const auto * src = input + row * stride;
            for (int s = first; s < end; s++) {
                const int pixels = width - 64 * s;
                tile_int8::unpack_native_segment_to_hwc<O::kBlocks>(
                    src + (kShifted ? 3 * s + 1 : s) * kSize, tile_int8::kTileVectors, 0, pixels < 64 ? pixels : 64,
                    dst + static_cast<size_t>(64 * s) * O::kChannels);
            }
            if (tail && !a.columns.right)
                tile_int8::unpack_native_segment_to_hwc<O::kBlocks>(
                    tail, tile_int8::kTileVectors, row * 8, I::remainder(a),
                    dst + static_cast<size_t>(64 * I::full(a)) * O::kChannels);
        }
    }
}

template <class Port, class I, class O>
bool valid_tap(const auto & a) {
    if constexpr (std::is_void_v<Port>)
        return true;
    else
        return a.template write<Port>() && O::fits(I::height(a), a.columns.extent / I::kScale);
}

template <class A, RowsLayout<A> I, ShiftLayout<A, I> O, TapPort<A> Tap = void, class... Extra>
struct Shift {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return valid_tap<Tap, I, O>(a); }
    static int units(const A & a) { return I::units(a); }
    static void run(const A & a, Unit u, Update<O> rows, Extra... extra) {
        const auto * tail = tail_vectors(extra...);
        auto * pair = vector::vectors(rows.data);
        const auto stride = O::row_bytes(a) / vector::kVectorBytes;
        tap<Tap, I, O, true>(a, u.index, pair, stride, tail);
        for (int r = 0; r < 2; ++r) {
            auto * row = pair + r * stride;
            if constexpr (I::kHybrid)
                tile_int8::shift_hybrid_row_in_place<O::kBlocks>(row, tail, r, I::width(a), I::full(a), I::tail(a),
                                                                 I::remainder(a));
            else
                tile_int8::shift_row_in_place<O::kBlocks>(row, I::width(a), I::segments(a));
        }
    }
};

template <class A, RowsLayout<A> I, PoolLayout<A, I> O, int kSlots, TapPort<A> Tap, class... Extra>
struct Pool {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) { return valid_tap<Tap, I, O>(a); }
    static int units(const A & a) { return I::units(a); }
    [[gnu::noinline]] static void pool_into_hybrid_next_ring(const A & a, const Vector<uint8_t> * sums,
                                                             const Vector<uint8_t> * tail_sums, size_t sum_row_vectors,
                                                             Vector<uint8_t> * ring_row) {
        constexpr int kBlocks = O::kBlocks;
        constexpr size_t kNextSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
        constexpr size_t kNextCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const int width = I::width(a);
        const int full = I::full(a);
        const bool half_tail = I::tail(a);
        const int tail_pixels = I::remainder(a);
        const int next_width = O::width(a);
        const int next_full = O::full(a);
        const int next_tail_pixels = O::remainder(a);

        alignas(128) Vector<uint8_t> tail_packed[kBlocks * tile_int8::kTileVectors];
        for (int s0 = 0; s0 < full; s0++) {
            const int s1 = s0 >> 1;
            const int half = (s0 & 1) * 8;
            const int valid_in = width - 64 * s0 < 64 ? width - 64 * s0 : 64;
            const int pooled_quads = valid_in / 8;
            if (s1 < next_full) {
                Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top =
                        sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + sum_row_vectors;
                    Vector<uint8_t> * destination =
                        center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                }
            } else {
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top =
                        sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + sum_row_vectors;
                    Vector<uint8_t> * destination = tail_packed + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                }
            }
        }
        if (half_tail) {
            const int pooled_quads = tail_pixels / 8;
            for (int cb = 0; cb < kBlocks; cb++) {
                const Vector<uint8_t> * top = tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                const Vector<uint8_t> * bottom = top + 8;
                Vector<uint8_t> * destination = tail_packed + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
            }
        }
        tile_int8::shift_hybrid_row_in_place<kBlocks>(ring_row, tail_packed, 0, next_width, next_full, true,
                                                      next_tail_pixels);
    }

    static void run(const A & a, Unit u, In<Accumulated<I, O, kSlots>> input, Out<O> out, Extra... extra) {
        constexpr int kBlocks = O::kBlocks;
        const int full = I::full(a);
        const int width = I::width(a);
        const auto * sums = vector::vectors(input.data);
        const auto * tail_sums = tail_vectors(extra...);
        const size_t sum_row_vectors = static_cast<size_t>(full * kBlocks) * tile_int8::kTileVectors;
        tap<Tap, I, O>(a, u.index, sums, sum_row_vectors, tail_sums);

        const auto zero = Vector<uint8_t>::zero();
        const int next_width = O::width(a);
        auto * ring_row = vector::vectors(out.data);
        constexpr size_t kNextSegVectors = static_cast<size_t>(3 * kBlocks) * tile_int8::kTileVectors;
        constexpr size_t kNextCenter = static_cast<size_t>(kBlocks) * tile_int8::kTileVectors;

        if constexpr (O::kHybrid) {
            if (O::tail(a)) {
                pool_into_hybrid_next_ring(a, sums, tail_sums, sum_row_vectors, ring_row);
                return;
            }
        }
        const int segments0 = I::segments(a);
        for (int s0 = 0; s0 < full; s0++) {
            const int s1 = s0 >> 1;
            const int half = (s0 & 1) * 8;
            const int valid_in = width - 64 * s0 < 64 ? width - 64 * s0 : 64;
            const int pooled_quads = valid_in / 8;
            Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
            for (int cb = 0; cb < kBlocks; cb++) {
                const Vector<uint8_t> * top = sums + static_cast<size_t>(s0 * kBlocks + cb) * tile_int8::kTileVectors;
                const Vector<uint8_t> * bottom = top + sum_row_vectors;
                Vector<uint8_t> * destination = center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                if (s0 + 1 == segments0 && (s0 & 1) == 0) {
                    Vector<uint8_t> * upper = center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + 8;
                    for (int q = 0; q < 8; q++) upper[q] = zero;
                }
            }
        }
        if constexpr (I::kHybrid) {
            if (I::tail(a)) {
                const int s1 = full >> 1;
                const int half = (full & 1) * 8;
                const int pooled_quads = I::remainder(a) / 8;
                Vector<uint8_t> * center_base = ring_row + static_cast<size_t>(s1) * kNextSegVectors + kNextCenter;
                for (int cb = 0; cb < kBlocks; cb++) {
                    const Vector<uint8_t> * top = tail_sums + static_cast<size_t>(cb) * tile_int8::kTileVectors;
                    const Vector<uint8_t> * bottom = top + 8;
                    Vector<uint8_t> * destination =
                        center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + half;
                    tile_int8::pool_native_segment(top, bottom, destination, pooled_quads);
                    for (int q = pooled_quads; q < 8; q++) destination[q] = zero;
                    if ((full & 1) == 0) {
                        Vector<uint8_t> * upper = center_base + static_cast<size_t>(cb) * tile_int8::kTileVectors + 8;
                        for (int q = 0; q < 8; q++) upper[q] = zero;
                    }
                }
            }
        }
        tile_int8::shift_row_in_place<kBlocks>(ring_row, next_width, O::segments(a));
    }
};

template <class A, RowsLayout<A> I, ResultLayout<A> O, int kSlots, TapPort<A> Tap, class... Extra>
struct WriteRows {
    static constexpr Engine kEngine = Engine::kHvx;
    static constexpr int kScale = I::kScale * (O::kPool ? 2 : 1);
    static constexpr int kPixels = O::kPool ? 32 : 64;
    static constexpr int kBlocks = O::kBlocks;
    using Row = Vector<uint8_t>;

    static bool valid(const A & a) {
        return valid_tap<Tap, I, O>(a) && a.template write<typename O::Port>() && a.columns.extent % kScale == 0 &&
               a.width % kScale == 0 && O::fits(a.height / kScale, a.columns.extent / kScale);
    }
    static int units(const A & a) { return I::units(a); }

    static void segment(const A & a, int y, int index, int pixels, const Row * input, size_t stride) {
        const int count = O::kPool ? pixels / 2 : pixels;
        const int quads = (count + 3) / 4;
        auto * output = a.template write<typename O::Port>();
        if constexpr (O::kHwc) {
            alignas(128) Row pooled[kBlocks * 8];
            for (int cb = 0; cb < kBlocks; ++cb) {
                const auto * src = input + cb * tile_int8::kTileVectors;
                tile_int8::pool_native_segment(src, src + stride, pooled + cb * 8, quads);
            }
            auto * dst = output + (a.template column<kScale>(y) + kPixels * index) * O::kChannels;
            tile_int8::unpack_native_segment_to_hwc<kBlocks>(pooled, 8, 0, count, dst);
        } else {
            const int width = a.columns.extent / kScale;
            const int plane = tile_int8::plane_quads_of(a.height / kScale, width);
            auto * row = vector::vectors(tile_int8::align_tile_pointer(output)) + a.columns.offset / (4 * kScale) +
                         static_cast<size_t>(y) * tile_int8::row_quads_of(width) + index * (kPixels / 4);
            for (int cb = 0; cb < kBlocks; ++cb) {
                auto * dst = row + static_cast<size_t>(cb) * plane;
                const auto * src = input + cb * tile_int8::kTileVectors;
                if constexpr (O::kPool)
                    tile_int8::pool_native_segment(src, src + stride, dst, quads);
                else
                    for (int q = 0; q < quads; q++) dst[q] = src[q];
                const int tail = count - 4 * (quads - 1);
                if (tail < 4)
                    dst[quads - 1] = vector::reinterpret<uint8_t>(vector::reinterpret<uint32_t>(dst[quads - 1]) &
                                                                  tile_int8::tail_word_mask(tail));
            }
        }
    }

    static void run(const A & a, Unit u, In<Accumulated<I, O, kSlots>> input, Extra... extra) {
        constexpr size_t kStep = kBlocks * tile_int8::kTileVectors;
        const auto * sums = vector::vectors(input.data);
        const auto * tail = tail_vectors(extra...);
        const size_t stride = I::full(a) * kStep;
        tap<Tap, I, O>(a, u.index, sums, stride, tail);
        if constexpr (O::kHwc && !O::kPool) {
            tap<typename O::Port, I, O>(a, u.index, sums, stride, tail);
        } else {
            constexpr int kRows = O::kPool ? 1 : 2;
            const int first = I::first(a);
            const int end = I::end(a);
            const int width = I::width(a);
            for (int r = 0; r < kRows; ++r) {
                const int y = kRows * u.index + r;
                for (int s = first; s < end; ++s) {
                    const int pixels = width - 64 * s;
                    segment(a, y, s, pixels < 64 ? pixels : 64, sums + r * stride + s * kStep, stride);
                }
                if (tail && !a.columns.right) segment(a, y, I::full(a), I::remainder(a), tail + 8 * r, 8);
            }
        }
    }
};

template <int kCount, int kDepthValue>
struct TileValues {
    static_assert(kDepthValue >= 2 && kDepthValue <= schedule::kVtcmBytes / tile_int8::kTileBytes);
    static constexpr int kDepth = kDepthValue;
    const int height;
    const int width;
    std::array<Weights, kCount> weights;
    const int row_quads = IntegerTiles::fits(height, width) ? tile_int8::row_quads_of(width) : 0;
    const int tiles = row_quads ? tile_int8::tile_count_of(height, width) : 0;
    const schedule::TileWindow window =
        schedule::TileWindow::raster<tile_int8::kTileVectors>(height, row_quads, row_quads + 1, kDepth);
    TileValues(int rows, int columns, std::array<Weights, kCount> filters)
        : height(rows), width(columns), weights(filters) {}
    int units() const { return tiles; }
};

template <class A>
concept TileArguments = requires(const A & a) {
    { A::kDepth } -> std::convertible_to<int>;
    { a.height } -> std::convertible_to<int>;
    { a.width } -> std::convertible_to<int>;
    { a.row_quads } -> std::convertible_to<int>;
    { a.tiles } -> std::convertible_to<int>;
    { a.window } -> std::convertible_to<schedule::TileWindow>;
    { a.units() } -> std::convertible_to<int>;
};

template <class L, class A>
concept MapLayout = Shaped<L> && TileArguments<A> && L::kBlocks > 0 && requires(const A & a) {
    { L::depth(a) } -> std::convertible_to<int>;
    { L::stride(a) } -> std::convertible_to<size_t>;
    { L::plane(a) } -> std::convertible_to<size_t>;
};

template <class L>
concept PortLayout = requires { typename L::Port; };

template <class L, class A>
concept ReadMapLayout = MapLayout<L, A> && InputPort<typename L::Port, A> && requires(const A & a) {
    { a.template in_vtcm<typename L::Port>() } -> std::convertible_to<bool>;
    { L::active(a) } -> std::convertible_to<bool>;
    { L::base(a) } -> std::convertible_to<const uint8_t *>;
};

template <class L, class A>
concept WriteMapLayout = Shaped<L> && L::kBlocks > 0 &&
                         TileArguments<A> && OutputPort<typename L::Port, A> && requires(const A & a, Unit u) {
                             { a.template in_vtcm<typename L::Port>() } -> std::convertible_to<bool>;
                             { L::active(a) } -> std::convertible_to<bool>;
                             { L::kDepth } -> std::convertible_to<int>;
                             { L::stride(a) } -> std::convertible_to<size_t>;
                             { L::target(a, u) } -> std::convertible_to<uint8_t *>;
                         };

template <class L>
concept PackedLayout =
    std::derived_from<L, schedule::RingBuffer<uint8_t, L::kTiles * tile_int8::kTileBytes, L::kDepth>>;

template <class L>
concept TileLayout = PackedLayout<L> && L::kTiles == L::kBlocks;

template <class L>
concept ScoreLayout =
    std::derived_from<L, schedule::RingBuffer<uint8_t, 4 * L::kBlocks * tile_int8::kTileBytes, L::kDepth>> &&
    requires { typename L::Constants; };

struct TileWindow : IntegerTiles {
    static bool valid(const auto & a) {
        return fits(a.height, a.width) && a.row_quads == tile_int8::row_quads_of(a.width) &&
               a.tiles == tile_int8::tile_count_of(a.height, a.width) && a.window.tiles > 0 &&
               a.window.tiles <= a.tiles;
    }
};

struct Raster {
    static bool valid(const auto & a, int n, int count, int depth) {
        return n == count && n == a.tiles && depth == a.window.tiles && (depth == n || depth > 2 * a.window.halo);
    }
    static schedule::Interval input(const auto & a, int i, int count) {
        return {a.window.first(i), a.window.end(i, count)};
    }
    static schedule::Interval readers(const auto & a, int i, int count) { return input(a, i, count); }
};

template <int kChannels>
struct Map : Shape<kChannels> {
    static constexpr int kPlanes = kChannels / 32;
    static int depth(const auto & a) { return a.window.tiles; }
    static size_t stride(const auto &) { return tile_int8::kTileBytes; }
    static size_t plane(const auto & a) { return depth(a) * tile_int8::kTileBytes; }
};

template <class PortType, int kChannels>
struct ReadMap : Map<kChannels> {
    using Port = PortType;
    static bool active(const auto & a) { return !a.template in_vtcm<Port>(); }
    static const uint8_t * base(const auto & a) { return tile_int8::align_tile_pointer(a.template read<Port>()); }
};

template <TileArguments A, OutputPort<A> PortType, int kChannels>
struct WriteMap : Shape<kChannels> {
    using Port = PortType;
    static constexpr int kDepth = A::kDepth;
    static bool active(const A & a) { return !a.template in_vtcm<Port>(); }
    static size_t stride(const A &) { return tile_int8::kTileBytes * (kChannels / 32); }
    static uint8_t * target(const A & a, Unit u) {
        return tile_int8::align_tile_pointer(a.template write<Port>()) + u.index * tile_int8::kTileBytes;
    }
};

template <int kBlocks>
inline void move_tile(uint8_t * dst, size_t dst_pitch, const uint8_t * src, size_t src_pitch) {
    for (int b = 0; b < kBlocks; b++) {
        auto * out = vector::vectors(dst + dst_pitch * b);
        const auto * in = vector::vectors(src + src_pitch * b);
        for (int j = 0; j < tile_int8::kTileVectors; ++j) out[j] = in[j];
    }
}

template <class A, ReadMapLayout<A> I>
struct Load {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return I::active(a) ? a.tiles : 0; }
    static bool valid(const A & a) { return a.template read<typename I::Port>() && I::fits(a.height, a.width); }
    static void run(const A & a, Unit u, Out<I> tile) {
        move_tile<I::kBlocks>(tile.data, I::plane(a), I::base(a) + u.index * tile_int8::kTileBytes,
                              a.tiles * tile_int8::kTileBytes);
    }
};

template <class A, WriteMapLayout<A> O>
struct Store {
    static constexpr Engine kEngine = Engine::kHvx;
    static int units(const A & a) { return O::active(a) ? a.tiles : 0; }
    static bool valid(const A & a) { return a.template write<typename O::Port>() && O::fits(a.height, a.width); }
    static void run(const A & a, Unit u, When<O, In<O>> tile) {
        move_tile<O::kBlocks>(O::target(a, u), a.tiles * tile_int8::kTileBytes, tile.value.data, tile_int8::kTileBytes);
    }
};

template <class A, MapLayout<A> I, int kKernel = 3>
struct Packed : schedule::RingBuffer<uint8_t, kKernel * kKernel * I::kBlocks * tile_int8::kTileBytes, A::kDepth> {
    static_assert(kKernel == 1 || kKernel == 3);
    static constexpr int kTiles = kKernel * kKernel * I::kBlocks;
};

template <class A, MapLayout<A> I, int kKernel = 3>
    requires(!PortLayout<I> || ReadMapLayout<I, A>)
struct Gather {
    static constexpr Engine kEngine = Engine::kHvx;
    using Source = In<I, std::conditional_t<kKernel == 3, Raster, schedule::Exact>>;
    static constexpr bool kPaged = ReadMapLayout<I, A>;
    using Input = std::conditional_t<kPaged, When<I, Source>, Source>;
    static void run(const A & a, Unit u, Input map, Out<Packed<A, I, kKernel>> tiles) {
        const uint8_t * p;
        bool ring = true;
        if constexpr (kPaged) {
            ring = map.active;
            p = ring ? map.value.data : I::base(a);
        } else
            p = map.data;
        const auto * src = vector::vectors(p);
        auto * dst = vector::vectors(tiles.data);
        const int plane = (ring ? a.window.tiles : a.tiles) * tile_int8::kTileVectors;
        if constexpr (kKernel == 3)
            tile_int8::build_raster_tile_activations<I::kBlocks>(src, a.height, a.width, a.row_quads, plane,
                                                                 ring ? a.window.row_mask : -1, u.index, dst);
        else
            tile_int8::gather_pointwise_tile_activations<I::kBlocks>(src, plane, ring ? 0 : u.index, dst);
    }
};

template <int kChannels, int kSlots = 1>
struct Tile : schedule::RingBuffer<uint8_t, kChannels / 32 * tile_int8::kTileBytes, kSlots> {
    static_assert(kChannels % 32 == 0);
    static constexpr int kBlocks = kChannels / 32;
    static constexpr int kTiles = kBlocks;
};

template <TileArguments A, int kChannels, int kWeight>
    requires Weighted<A, kWeight>
struct Scores : schedule::RingBuffer<uint8_t, kChannels / 32 * 4 * tile_int8::kTileBytes, A::kDepth> {
    static_assert(kChannels % 32 == 0);
    static constexpr int kBlocks = kChannels / 32;
    using Constants = Bias<kWeight, kBlocks>;
};

template <TileArguments A, int kWeight, PackedLayout I, class O>
    requires Weighted<A, kWeight> && (TileLayout<O> || WriteMapLayout<O, A> || (MapLayout<O, A> && !PortLayout<O>))
struct Multiply {
    static constexpr Engine kEngine = Engine::kHmx;
    static void run(const A & a, Unit u, In<I> x, Resident<Kernel<kWeight, I::kTiles, O::kBlocks>> w,
                    Shared<Bias<kWeight, O::kBlocks>> b, Out<O> y) {
        auto * dst = y.data;
        size_t stride = tile_int8::kTileBytes;
        if constexpr (WriteMapLayout<O, A>) {
            if (!O::active(a)) {
                dst = O::target(a, u);
                stride *= a.tiles;
            }
        } else if constexpr (MapLayout<O, A>)
            stride = O::plane(a);
        tile_int8::multiply_packed_saturated_tile<I::kTiles>(x.data, w.data, b.data, O::kBlocks, dst, stride);
    }
};

template <TileArguments A, int kWeight, TileLayout I, ScoreLayout O>
    requires Weighted<A, kWeight> && std::same_as<typename O::Constants, Bias<kWeight, O::kBlocks>>
struct Accumulate {
    static constexpr Engine kEngine = Engine::kHmx;
    static void run(In<I> x, Resident<Kernel<kWeight, I::kTiles, O::kBlocks, true>> w, Out<O> y) {
        tile_int8::multiply_packed_int32_tile<I::kTiles>(x.data, w.data, O::kBlocks, y.data);
    }
};

template <TileArguments A, ScoreLayout I, OutputPort<A, float> Port>
struct WriteScores {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) {
        return a.template write<Port>() &&
               static_cast<size_t>(a.height) * a.width <= SIZE_MAX / sizeof(typename Port::Element) / 32 / I::kBlocks;
    }
    static void run(const A & a, Unit u, In<I> input, Shared<typename I::Constants> bias) {
        tile_int8::write_fp32_tile<I::kBlocks>(vector::vectors(input.data),
                                               reinterpret_cast<const Vector<float> *>(bias.data),
                                               a.template write<Port>(), a.height, a.width, a.row_quads, u.index);
    }
};

template <TileArguments A, TileLayout I, OutputPort<A> Port>
struct WriteHwc {
    static constexpr Engine kEngine = Engine::kHvx;
    static bool valid(const A & a) {
        return a.template write<Port>() &&
               static_cast<size_t>(a.height) * a.width <= SIZE_MAX / sizeof(typename Port::Element) / 32 / I::kBlocks;
    }
    static void run(const A & a, Unit u, In<I> input) {
        tile_int8::unpack_raster_tile_to_hwc<I::kBlocks>(vector::vectors(input.data), a.template write<Port>(),
                                                         a.height, a.width, a.row_quads, u.index);
    }
};

}
