#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "dsp/hvx/dot_products.h"
#include "dsp/hvx/lane_movement.h"
#include "dsp/hvx/reductions.h"
#include "dsp/hvx/vector.h"
#include "dsp/kernels/fetch.h"
#include "dsp/kernels/layer_norm.h"
#include "dsp/kernels/w8a8.h"
#include "dsp/runtime/int8_scale_table.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/pipeline.h"

// One row against a weight stream on HVX (the decode's linear layers): the row (Row: f32 values, their RMSNorm or fp16
// values times a smoothing) quantized as the GEMMs' activations (int8 codes q, a row scale), the value of column c
// v = (sum_k W[c][k] q[k]) * column scale[c] * row scale (Q4_0: per block its scale), then the Output's epilogue. A
// word of 4 codes is the scalar operand of a vrmpy by the stream's bytes of 4 depths of 32 columns. A unit (one per
// lane, kernels/fetch.h) is a range of column blocks streamed into VTCM by its lane's DMA; the first unit quantizes the
// row while the lanes' first transfers run, the others wait for its codes.
//   int8: the W8A8 stream (kernels/w8a8.h), its bytes + 128 (unsigned) times the signed codes, less 128 sum q; only
//         the blocks' weight tiles streamed (the output blocks, unused, stay in DDR), in pieces within a block (its
//         sums carried from one to the next) or of whole blocks, a lane's first piece small (its first compute
//         sooner).
//   Q4_0: python/benzene/kernels/gemv.py gemv_q4_stream: per 32 columns, per 32 depths 4 vectors of nibbles (vector h:
//         bytes 4 c .. 4 c + 3 of column c, low nibbles depths 8 h + j, high nibbles 8 h + 4 + j), codes + 8, then the
//         blocks' fp16 scales (lane 2 c + (b & 1) of vector b / 2); per block the sum of (code - 8) q; streamed in
//         whole blocks.
namespace benzene::kernels::gemv {

using hvx::Vector;
using hvx::VectorPair;

enum class Format : uint8_t { kInt8, kQ4 };

constexpr int kMostK = 16384;
constexpr size_t kPieceBytes = size_t{96} << 10;
constexpr int kSlots = 4;  // per lane: three pieces in flight while one is summed
constexpr size_t kFirstPieceBytes = size_t{16} << 10;

// The quantized row: per 4 depths a word of 4 codes (signed), their total, per 32 depths their sum; the row in fp16,
// its scale; `ready` once they are.
struct Codes {
    alignas(128) int32_t words[kMostK / 4];
    alignas(128) int32_t block_sums[kMostK / 32];
    alignas(128) _Float16 halves[kMostK];
    int32_t total;
    float row_scale;
    std::atomic<int> ready;
};

// The row: fp16(values), fp16(values * rms_scale * gamma) (kernels/layer_norm.h RMSNorm), or halves * fp16(smoothing).
struct Row {
    enum class Kind : uint8_t { kValues, kNormalized, kHalves };
    Kind kind;
    const float * values;
    const float * gamma;  // kNormalized
    float epsilon;
    const _Float16 * halves;  // kHalves
    const float * smoothing;
};

// y = v, y += v, or y = max(v, 0)^2 * smoothing.
enum class Epilogue : uint8_t { kStore, kAccumulate, kReluSquared };

struct Output {
    float * y;
    Epilogue epilogue;
    const float * smoothing;  // kReluSquared
};

struct Arguments {
    Format format;
    int k;
    int n;
    const uint8_t * weights;
    const float * column_scales;  // int8
    const runtime::Int8Scale * scales;
    Row row;
    Codes * codes;
    int blocks_per_unit;
    fetch::Lanes * lanes;
    uint8_t * pool;  // VTCM: the lanes' slots
    size_t slot_bytes;
    Output out;
};

[[gnu::always_inline]] inline void write(const Output & out, int block, Vector<float> v) {
    Vector<float> & y = hvx::vectors(out.y)[block];
    if (out.epilogue == Epilogue::kAccumulate) {
        y = y + v;
    } else if (out.epilogue == Epilogue::kReluSquared) {
        const Vector<float> positive = max(v, Vector<float>::zero());
        y = positive * positive * hvx::load(out.smoothing + 32 * block);
    } else {
        y = v;
    }
}

inline size_t block_bytes(Format format, int k) {
    return format == Format::kInt8 ? static_cast<size_t>(k / 32) * w8a8::kWeightTileBytes + 1024
                                   : static_cast<size_t>(k) * 16 + static_cast<size_t>(k / 64) * 128;
}

// The row (k values, a multiple of 128) in fp16, quantized as the GEMMs' activations (the largest magnitude's int8
// scale, codes round(h inverse)) into `codes`.
inline void prepare(const runtime::Int8Scale * scales, const Row & row, int k, Format format, Codes * codes) {
    Vector<_Float16> * h = hvx::vectors(codes->halves);
    const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
    Vector<int16_t> maximum = Vector<int16_t>::zero();
    if (row.kind == Row::Kind::kHalves) {
        for (int v = 0; v < k / 64; v++) {
            h[v] = hvx::vectors(row.halves)[v] *
                   to_float16(hvx::load(row.smoothing + 64 * v), hvx::load(row.smoothing + 64 * v + 32));
            maximum = max(maximum, hvx::reinterpret<int16_t>(h[v]) & magnitude);
        }
    } else if (row.kind == Row::Kind::kNormalized) {
        const Vector<float> * values = hvx::vectors(row.values);
        const Vector<float> scale = layer_norm::rms_scale(values, k / 32, row.epsilon);
        for (int v = 0; v < k / 64; v++) {
            h[v] = to_float16(values[2 * v] * scale * hvx::load(row.gamma + 64 * v),
                              values[2 * v + 1] * scale * hvx::load(row.gamma + 64 * v + 32));
            maximum = max(maximum, hvx::reinterpret<int16_t>(h[v]) & magnitude);
        }
    } else {
        const Vector<float> * values = hvx::vectors(row.values);
        for (int v = 0; v < k / 64; v++) {
            h[v] = to_float16(values[2 * v], values[2 * v + 1]);
            maximum = max(maximum, hvx::reinterpret<int16_t>(h[v]) & magnitude);
        }
    }
    const runtime::Int8Scale scale = scales[hvx::max_f16_magnitude_bits(maximum)];
    const Vector<_Float16> inverse = Vector<_Float16>::splat_bits(scale.inverse_bits);
    Vector<int32_t> totals = Vector<int32_t>::zero();
    for (int v = 0; v < k / 128; v++) {
        const Vector<_Float16> a = h[2 * v] * inverse;
        const Vector<_Float16> b = h[2 * v + 1] * inverse;
        const Vector<int8_t> c = hvx::reinterpret<int8_t>(  // depths 128 v ..
            hvx::deinterleave_halves(hvx::reinterpret<int16_t>(round_to_int8_interleaved(a, b))));
        hvx::vectors(codes->words)[v] = hvx::reinterpret<int32_t>(c);
        const Vector<int32_t> fours = hvx::dot_product_accumulate(Vector<int32_t>::zero(), c, Vector<int8_t>::splat(1));
        totals = totals + fours;
        if (format == Format::kQ4) {
            alignas(128) int32_t words[32];
            hvx::store(words, fours);
            for (int group = 0; group < 4; group++) {
                int32_t sum = 0;
                for (int w = 0; w < 8; w++) sum += words[8 * group + w];
                codes->block_sums[4 * v + group] = sum;
            }
        }
    }
    codes->total = hvx::extract_word(vector_math::sum_to_all_lanes(totals), 0);
    codes->row_scale = scale.scale;
}

// The row's codes: the first unit quantizes it, the others wait for them.
inline void await_codes(const Arguments & a, bool first) {
    if (first) {
        prepare(a.scales, a.row, a.k, a.format, a.codes);
        a.codes->ready.store(1, std::memory_order_release);
        return;
    }
    while (a.codes->ready.load(std::memory_order_acquire) == 0) {}
}

struct Columns {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const Arguments & a, schedule::Unit unit) {
        const int first = unit.index * a.blocks_per_unit;
        const int end = first + a.blocks_per_unit < a.n / 32 ? first + a.blocks_per_unit : a.n / 32;
        fetch::Lane lane(*a.lanes, a.pool, a.slot_bytes, runtime::DmaBypass::kBoth, kSlots);
        if (a.format == Format::kInt8) {
            int8_unit(a, unit.index == 0, first, end, lane);
        } else {
            q4_unit(a, unit.index == 0, first, end, lane);
        }
    }

    // The unit's blocks' weight tiles (their output blocks left in DDR) in pieces: the first small, then up to
    // kPieceBytes of a block's tiles, or whole blocks' (one transfer of rows); per block its weight vectors' sums (from
    // -128 sum q), then y.
    static void int8_unit(const Arguments & a, bool leader, int first, int end, fetch::Lane & lane) {
        const size_t block = block_bytes(Format::kInt8, a.k);
        const size_t tiles = block - 1024;
        const size_t total = static_cast<size_t>(end - first) * tiles;
        const uint8_t * stream = a.weights + static_cast<size_t>(first) * block;
        const size_t whole = tiles <= kPieceBytes ? kPieceBytes / tiles : 0;  // blocks of a piece of whole blocks
        const auto next = [&](size_t at) {  // the end of the piece from `at` on (offsets in the tiles)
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
        for (int p = 0; p < kSlots - 1 && push_at < total; p++) push();
        await_codes(a, leader);
        const Vector<float> row_scale = Vector<float>::splat(a.codes->row_scale);

        Vector<int32_t> sums[4];
        for (size_t at = 0, p = 0; at < total; p++) {
            if (push_at < total) push();
            ring.pop();
            const size_t to = next(at);
            const auto * vectors = reinterpret_cast<const Vector<uint8_t> *>(lane.slot(static_cast<int>(p)));
            for (size_t x = at; x < to;) {
                const size_t offset = x % tiles;  // in the column block's tiles
                if (offset == 0) {
                    sums[0] = Vector<int32_t>::splat(-128 * a.codes->total);
                    sums[1] = sums[2] = sums[3] = Vector<int32_t>::zero();
                }
                const size_t bytes = tiles - offset < to - x ? tiles - offset : to - x;
                accumulate(vectors + (x - at) / 128, a.codes->words + offset / 128, static_cast<int>(bytes / 128),
                           sums);
                x += bytes;
                if (offset + bytes == tiles) {
                    const int column_block = first + static_cast<int>((x - 1) / tiles);
                    const Vector<int32_t> sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                    write(a.out, column_block,
                          to_float(sum) * hvx::load(a.column_scales + 32 * column_block) * row_scale);
                }
            }
            at = to;
        }
    }

    // `count` weight vectors (a multiple of 4) of 4 depths each by their codes' words.
    [[gnu::always_inline]] static void accumulate(const Vector<uint8_t> * __restrict vectors,
                                                  const int32_t * __restrict words, int count,
                                                  Vector<int32_t> (&sums)[4]) {
        for (int v = 0; v < count; v += 4) {
#pragma clang loop unroll(full)
            for (int u = 0; u < 4; u++)
                sums[u] = hvx::dot_product_accumulate_scalar(sums[u], vectors[v + u] ^ 0x80, words[v + u]);
        }
    }

    // The unit's blocks in groups of whole blocks.
    static void q4_unit(const Arguments & a, bool leader, int first, int end, fetch::Lane & lane) {
        const size_t bytes = block_bytes(Format::kQ4, a.k);
        const int per_group = static_cast<int>(a.slot_bytes / bytes);
        const int groups = (end - first + per_group - 1) / per_group;
        const auto group_end = [&](int g) {
            return first + (g + 1) * per_group < end ? first + (g + 1) * per_group : end;
        };
        runtime::DmaRing & ring = lane.ring();
        const auto push = [&](int g) {
            const int b0 = first + g * per_group;
            ring.push_contiguous(lane.slot(g), a.weights + static_cast<size_t>(b0) * bytes,
                                 static_cast<uint32_t>(static_cast<size_t>(group_end(g) - b0) * bytes));
        };
        for (int g = 0; g < kSlots - 1 && g < groups; g++) push(g);
        await_codes(a, leader);
        for (int g = 0; g < groups; g++) {
            if (g + kSlots - 1 < groups) push(g + kSlots - 1);
            ring.pop();
            for (int block = first + g * per_group; block < group_end(g); block++) {
                const uint8_t * weights = lane.slot(g) + static_cast<size_t>(block - first - g * per_group) * bytes;
                write(a.out, block, q4_block(a, weights));
            }
        }
    }

    static Vector<float> q4_block(const Arguments & a, const uint8_t * __restrict weights) {
        const Vector<uint8_t> * codes = hvx::vectors(weights);
        const Vector<_Float16> * scales =
            hvx::vectors(reinterpret_cast<const _Float16 *>(weights + static_cast<size_t>(a.k) * 16));
        const int32_t * __restrict words = a.codes->words;
        const Vector<uint8_t> low_nibbles = Vector<uint8_t>::splat(0x0F);
        Vector<float> y = Vector<float>::zero();
        for (int b = 0; b < a.k / 32; b++) {
            Vector<int32_t> sum = Vector<int32_t>::splat(-8 * a.codes->block_sums[b]);  // sum (code - 8) q

#pragma clang loop unroll(full)
            for (int h = 0; h < 4; h++) {
                const Vector<uint8_t> v = codes[4 * b + h];
                sum = hvx::dot_product_accumulate_scalar(sum, v & low_nibbles, words[8 * b + 2 * h]);
                sum = hvx::dot_product_accumulate_scalar(sum, v >> 4, words[8 * b + 2 * h + 1]);
            }
            const VectorPair<float> both = to_float32_deinterleaved(scales[b / 2]);
            y = y + to_float(sum) * (b % 2 == 0 ? both.low() : both.high());
        }
        return y * Vector<float>::splat(a.codes->row_scale);
    }
};

using Schedule = schedule::Pipeline<Arguments, schedule::Chain<schedule::Stage<Columns, schedule::OnWorkers<0>>>>;

// y = the linear layer of x (the format's stream; column_scales for int8): the lanes' slots at the top of the session's
// VTCM, then a unit per lane.
inline runtime::Status run(runtime::Session & session, const runtime::Int8Scale * scales, Format format, int k, int n,
                           const uint8_t * weights, const float * column_scales, const Row & x, const Output & y) {
    if (k % 128 != 0 || n % 32 != 0 || k > kMostK) return std::unexpected(runtime::Error::kBadParameter);
    const size_t slot_bytes =
        format == Format::kInt8 || block_bytes(format, k) <= kPieceBytes ? kPieceBytes : block_bytes(format, k);
    const size_t pool_bytes = fetch::pool_bytes(slot_bytes, kSlots);
    fetch::Lanes * lanes = session.state<fetch::Lanes>();
    Codes * codes = session.state<Codes>();
    if (lanes == nullptr || codes == nullptr || pool_bytes > session.vtcm_bytes()) {
        return std::unexpected(runtime::Error::kNoMemory);
    }
    codes->ready.store(0, std::memory_order_relaxed);
    const int blocks = n / 32;
    const int per_unit = (blocks + fetch::kLanes - 1) / fetch::kLanes;
    const Arguments a{format,
                      k,
                      n,
                      weights,
                      column_scales,
                      scales,
                      x,
                      codes,
                      per_unit,
                      lanes,
                      session.vtcm() + session.vtcm_bytes() - pool_bytes,
                      slot_bytes,
                      y};
    runtime::Session below = session.with_vtcm_bytes(static_cast<uint32_t>(session.vtcm_bytes() - pool_bytes));
    return Schedule::run(below, a, (blocks + per_unit - 1) / per_unit);
}

}  // namespace benzene::kernels::gemv
