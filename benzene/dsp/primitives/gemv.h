#pragma once

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>

#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/int8.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::gemv {

using vector::Vector;
using vector::VectorPair;

enum class Format : uint8_t { kInt8, kQ4 };

constexpr int kMaximumK = 16384;

struct Codes {
    alignas(128) int32_t words[kMaximumK / 4];
    alignas(128) int32_t block_sums[kMaximumK / 32];
    alignas(128) _Float16 halves[kMaximumK];
    int32_t total;
    float row_scale;
    std::atomic<int> ready;
};

struct Row {
    enum class Kind : uint8_t { kValues, kNormalized, kHalves };
    Kind kind;
    const float * values;
    const float * gamma;
    float epsilon;
    const _Float16 * halves;
    const float * smoothing;
};

enum class Epilogue : uint8_t { kStore, kAccumulate, kReluSquared };

struct Output {
    float * y;
    Epilogue epilogue;
    const float * smoothing;
};

template <class L, class A>
concept Layout = requires(const A & a) {
    { L::format(a) } -> std::convertible_to<Format>;
    { L::k(a) } -> std::convertible_to<int>;
    { L::n(a) } -> std::convertible_to<int>;
    { L::stream(a) } -> std::convertible_to<const uint8_t *>;
    { L::column_scales(a) } -> std::convertible_to<const float *>;
    { L::row(a) } -> std::convertible_to<const Row &>;
    { L::out(a) } -> std::convertible_to<const Output &>;
    { L::codes(a) } -> std::convertible_to<Codes *>;
};

template <class A, Layout<A> L>
struct Multiply {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr size_t kPieceBytes = size_t{96} << 10;
    static constexpr size_t kFirstPieceBytes = size_t{16} << 10;
    struct ColumnSlots : schedule::Staging<uint8_t> {
        static constexpr int kSlots = 4;
        static size_t slot_bytes(const A & a) {
            return L::format(a) == Format::kInt8 || block_bytes(L::format(a), L::k(a)) <= kPieceBytes
                       ? kPieceBytes
                       : block_bytes(L::format(a), L::k(a));
        }
        static size_t count(const A & a) { return kSlots * slot_bytes(a); }
    };

    static void run(const A & a, schedule::Unit unit, schedule::Local<schedule::LaneRing> lane_ring,
                    schedule::Local<ColumnSlots> slots) {
        const int per_unit = blocks_per_unit(a);
        const int first = unit.index * per_unit;
        const int end = first + per_unit < L::n(a) / 32 ? first + per_unit : L::n(a) / 32;
        schedule::Lane lane(*lane_ring.data, slots, a, runtime::DmaBypass::kBoth);
        if (L::format(a) == Format::kInt8) {
            int8_unit(a, unit.index, first, end, lane);
        } else {
            q4_unit(a, unit.index, first, end, lane);
        }
    }

    static int units(const A & a) { return (L::n(a) / 32 + blocks_per_unit(a) - 1) / blocks_per_unit(a); }

    static int blocks_per_unit(const A & a) { return (L::n(a) / 32 + schedule::kLanes - 1) / schedule::kLanes; }

    static size_t block_bytes(Format format, int k) {
        return format == Format::kInt8 ? static_cast<size_t>(k / 32) * tile::int8::kWeightBytes + 1024
                                       : static_cast<size_t>(k) * 16 + static_cast<size_t>(k / 64) * 128;
    }

    [[gnu::always_inline]] static void write(const Output & out, int block, Vector<float> v) {
        Vector<float> & y = vector::vectors(out.y)[block];
        if (out.epilogue == Epilogue::kAccumulate) {
            y = y + v;
        } else if (out.epilogue == Epilogue::kReluSquared) {
            const Vector<float> positive = max(v, Vector<float>::zero());
            y = positive * positive * vector::load(out.smoothing + 32 * block);
        } else {
            y = v;
        }
    }

    static void quantize_row(const A & a) {
        const Row & row = L::row(a);
        const int k = L::k(a);
        const Format format = L::format(a);
        Codes * codes = L::codes(a);
        Vector<_Float16> * h = vector::vectors(codes->halves);
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        Vector<int16_t> maximum = Vector<int16_t>::zero();
        if (row.kind == Row::Kind::kHalves) {
            for (int v = 0; v < k / 64; v++) {
                h[v] = vector::vectors(row.halves)[v] *
                       to_float16(vector::load(row.smoothing + 64 * v), vector::load(row.smoothing + 64 * v + 32));
                maximum = max(maximum, vector::reinterpret<int16_t>(h[v]) & magnitude);
            }
        } else if (row.kind == Row::Kind::kNormalized) {
            const Vector<float> * values = vector::vectors(row.values);
            const Vector<float> scale = tile::rms_scale(values, k / 32, row.epsilon);
            for (int v = 0; v < k / 64; v++) {
                h[v] = to_float16(values[2 * v] * scale * vector::load(row.gamma + 64 * v),
                                  values[2 * v + 1] * scale * vector::load(row.gamma + 64 * v + 32));
                maximum = max(maximum, vector::reinterpret<int16_t>(h[v]) & magnitude);
            }
        } else {
            const Vector<float> * values = vector::vectors(row.values);
            for (int v = 0; v < k / 64; v++) {
                h[v] = to_float16(values[2 * v], values[2 * v + 1]);
                maximum = max(maximum, vector::reinterpret<int16_t>(h[v]) & magnitude);
            }
        }
        const vector::Int8Scale scale = vector::kInt8Scales[vector::max_f16_magnitude_bits(maximum)];
        const Vector<_Float16> inverse = Vector<_Float16>::splat_bits(scale.inverse_bits);
        Vector<int32_t> totals = Vector<int32_t>::zero();
        for (int v = 0; v < k / 128; v++) {
            const Vector<_Float16> low = h[2 * v] * inverse;
            const Vector<_Float16> high = h[2 * v + 1] * inverse;
            const Vector<int8_t> c = vector::reinterpret<int8_t>(
                vector::deinterleave_halves(vector::reinterpret<int16_t>(round_to_int8_interleaved(low, high))));
            vector::vectors(codes->words)[v] = vector::reinterpret<int32_t>(c);
            const Vector<int32_t> fours =
                vector::dot_product_accumulate(Vector<int32_t>::zero(), c, Vector<int8_t>::splat(1));
            totals = totals + fours;
            if (format == Format::kQ4) {
                alignas(128) int32_t words[32];
                vector::store(words, fours);
                for (int group = 0; group < 4; group++) {
                    int32_t sum = 0;
                    for (int w = 0; w < 8; w++) sum += words[8 * group + w];
                    codes->block_sums[4 * v + group] = sum;
                }
            }
        }
        codes->total = vector::extract_word(vector::sum_to_all_lanes(totals), 0);
        codes->row_scale = scale.scale;
    }

    static void await_codes(const A & a, int unit) {
        if (unit == 0) {
            quantize_row(a);
            L::codes(a)->ready.store(1, std::memory_order_release);
            return;
        }
        while (L::codes(a)->ready.load(std::memory_order_acquire) == 0) {}
    }

    static void int8_unit(const A & a, int unit, int first, int end, schedule::Lane & lane) {
        const size_t block = block_bytes(Format::kInt8, L::k(a));
        const size_t tiles = block - 1024;
        const size_t total = static_cast<size_t>(end - first) * tiles;
        const uint8_t * stream = L::stream(a) + static_cast<size_t>(first) * block;
        const size_t whole = tiles <= kPieceBytes ? kPieceBytes / tiles : 0;
        const auto next = [&](size_t at) {
            const size_t block_end = at - at % tiles + tiles;
            size_t to;
            if (at == 0 && tiles > kFirstPieceBytes) {
                to = kFirstPieceBytes;
            } else if (whole == 0 || at % tiles != 0) {
                to = at + kPieceBytes < block_end ? at + kPieceBytes : block_end;
            } else {
                to = at + whole * tiles;
            }
            return to < total ? to : total;
        };
        runtime::DmaRing & ring = lane.ring();
        int pushed = 0;
        size_t push_at = 0;
        const auto push = [&]() {
            const size_t to = next(push_at);
            const uint8_t * source = stream + push_at / tiles * block + push_at % tiles;
            if (push_at % tiles + (to - push_at) <= tiles) {
                ring.push_contiguous(lane.slot(pushed), source, static_cast<uint32_t>(to - push_at));
            } else {
                ring.push(lane.slot(pushed), source, static_cast<uint32_t>(tiles),
                          static_cast<uint32_t>((to - push_at) / tiles), static_cast<uint32_t>(tiles),
                          static_cast<uint32_t>(block));
            }
            pushed++;
            push_at = to;
        };
        for (int p = 0; p < ColumnSlots::kSlots - 1 && push_at < total; p++) push();
        await_codes(a, unit);
        const Vector<float> row_scale = Vector<float>::splat(L::codes(a)->row_scale);

        Vector<int32_t> sums[4];
        for (size_t at = 0, p = 0; at < total; p++) {
            if (push_at < total) push();
            ring.pop();
            const size_t to = next(at);
            const auto * vectors = reinterpret_cast<const Vector<uint8_t> *>(lane.slot(static_cast<int>(p)));
            for (size_t x = at; x < to;) {
                const size_t offset = x % tiles;
                if (offset == 0) {
                    sums[0] = Vector<int32_t>::splat(-128 * L::codes(a)->total);
                    sums[1] = sums[2] = sums[3] = Vector<int32_t>::zero();
                }
                const size_t bytes = tiles - offset < to - x ? tiles - offset : to - x;
                accumulate(vectors + (x - at) / 128, L::codes(a)->words + offset / 128, static_cast<int>(bytes / 128),
                           sums);
                x += bytes;
                if (offset + bytes == tiles) {
                    const int column_block = first + static_cast<int>((x - 1) / tiles);
                    const Vector<int32_t> sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                    write(L::out(a), column_block,
                          to_float(sum) * vector::load(L::column_scales(a) + 32 * column_block) * row_scale);
                }
            }
            at = to;
        }
    }

    [[gnu::always_inline]] static void accumulate(const Vector<uint8_t> * __restrict vectors,
                                                  const int32_t * __restrict words, int count,
                                                  Vector<int32_t> (&sums)[4]) {
        for (int v = 0; v < count; v += 4) {
#pragma clang loop unroll(full)
            for (int u = 0; u < 4; u++)
                sums[u] = vector::dot_product_accumulate_scalar(sums[u], vectors[v + u] ^ 0x80, words[v + u]);
        }
    }

    static void q4_unit(const A & a, int unit, int first, int end, schedule::Lane & lane) {
        const size_t bytes = block_bytes(Format::kQ4, L::k(a));
        const int per_group = static_cast<int>(ColumnSlots::slot_bytes(a) / bytes);
        const int groups = (end - first + per_group - 1) / per_group;
        const auto group_end = [&](int g) {
            return first + (g + 1) * per_group < end ? first + (g + 1) * per_group : end;
        };
        runtime::DmaRing & ring = lane.ring();
        const auto push = [&](int g) {
            const int b0 = first + g * per_group;
            ring.push_contiguous(lane.slot(g), L::stream(a) + static_cast<size_t>(b0) * bytes,
                                 static_cast<uint32_t>(static_cast<size_t>(group_end(g) - b0) * bytes));
        };
        for (int g = 0; g < ColumnSlots::kSlots - 1 && g < groups; g++) push(g);
        await_codes(a, unit);
        for (int g = 0; g < groups; g++) {
            if (g + ColumnSlots::kSlots - 1 < groups) push(g + ColumnSlots::kSlots - 1);
            ring.pop();
            for (int block = first + g * per_group; block < group_end(g); block++) {
                const uint8_t * weights = lane.slot(g) + static_cast<size_t>(block - first - g * per_group) * bytes;
                write(L::out(a), block, q4_block(a, weights));
            }
        }
    }

    static Vector<float> q4_block(const A & a, const uint8_t * __restrict weights) {
        const Vector<uint8_t> * codes = vector::vectors(weights);
        const Vector<_Float16> * scales =
            vector::vectors(reinterpret_cast<const _Float16 *>(weights + static_cast<size_t>(L::k(a)) * 16));
        const int32_t * __restrict words = L::codes(a)->words;
        const Vector<uint8_t> low_nibbles = Vector<uint8_t>::splat(0x0F);
        Vector<float> y = Vector<float>::zero();
        for (int b = 0; b < L::k(a) / 32; b++) {
            Vector<int32_t> sum = Vector<int32_t>::splat(-8 * L::codes(a)->block_sums[b]);

#pragma clang loop unroll(full)
            for (int h = 0; h < 4; h++) {
                const Vector<uint8_t> v = codes[4 * b + h];
                sum = vector::dot_product_accumulate_scalar(sum, v & low_nibbles, words[8 * b + 2 * h]);
                sum = vector::dot_product_accumulate_scalar(sum, v >> 4, words[8 * b + 2 * h + 1]);
            }
            const VectorPair<float> both = to_float32_deinterleaved(scales[b / 2]);
            y = y + to_float(sum) * (b % 2 == 0 ? both.low() : both.high());
        }
        return y * Vector<float>::splat(L::codes(a)->row_scale);
    }
};

struct Arguments {
    Format format;
    int k;
    int n;
    const uint8_t * stream;
    const float * column_scales;
    Row row;
    Output out;
};

struct CodesArguments : Arguments {
    Codes * codes;
};

struct ArgumentsLayout {
    static Format format(const CodesArguments & a) { return a.format; }
    static int k(const CodesArguments & a) { return a.k; }
    static int n(const CodesArguments & a) { return a.n; }
    static const uint8_t * stream(const CodesArguments & a) { return a.stream; }
    static const float * column_scales(const CodesArguments & a) { return a.column_scales; }
    static const Row & row(const CodesArguments & a) { return a.row; }
    static const Output & out(const CodesArguments & a) { return a.out; }
    static Codes * codes(const CodesArguments & a) { return a.codes; }
};

struct ColumnUnits {
    static int units(const CodesArguments & a) { return Multiply<CodesArguments, ArgumentsLayout>::units(a); }
};

using Schedule = schedule::Pipeline<
    CodesArguments, schedule::Chain<schedule::Stage<Multiply<CodesArguments, ArgumentsLayout>, schedule::OnWorkers<0>>>,
    ColumnUnits>;

}
