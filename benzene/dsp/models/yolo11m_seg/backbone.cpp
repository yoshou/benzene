#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/models/yolo11m_seg/graphs.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::yolo11m_seg {
namespace {

namespace yolo = protocol::yolo11m_seg;
namespace cnn = tile::cnn_int8;
namespace fp16 = tile::fp16;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

constexpr int kPsaBlocks = 13;
constexpr int kPsaHeads = yolo::kPsaHeads;
constexpr int kPsaHidden = yolo::kPsaHidden;

struct PsaConvArgs {
    const float * params;
    int ib;
    size_t plane_vecs;
};
struct PsaFp16Port : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {};
using PsaUnpackUses = schedule::Placed<PsaConvArgs, Reads<SrcPort>, Writes<PsaFp16Port>>;
using PsaPackUses = schedule::Placed<PsaConvArgs, Reads<PsaFp16Port>, Updates<DstPort>>;

struct PsaUnpackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const PsaUnpackUses & a, schedule::Part<kParts> part) {
        const int q0 = part.index * 25;
        const int q1 = q0 + 25;
        const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>()) + 8 * a.plane_vecs;
        _Float16 * dst = a.write<PsaFp16Port>();
        const size_t ib_off = static_cast<size_t>(a.ib) * kT5 * kVecsPerTile;
        for (int h = 0; h < 4; h++) {
            const Vector<float> sc0 = vector::load_unaligned(a.params + 32 * (2 * h + 0));
            const Vector<float> off0 = vector::load_unaligned(a.params + 256 + 32 * (2 * h + 0));
            const Vector<float> sc1 = vector::load_unaligned(a.params + 32 * (2 * h + 1));
            const Vector<float> off1 = vector::load_unaligned(a.params + 256 + 32 * (2 * h + 1));
            const Vector<uint8_t> * s0 = src + static_cast<size_t>(2 * h + 0) * a.plane_vecs + ib_off;
            const Vector<uint8_t> * s1 = src + static_cast<size_t>(2 * h + 1) * a.plane_vecs + ib_off;
            for (int q = q0; q < q1; q++) {
                Vector<float> f0[4], f1[4];
                w8a8::unpack_quad_to_4_f32(s0[q], sc0, off0, f0);
                w8a8::unpack_quad_to_4_f32(s1[q], sc1, off1, f1);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    vector::vectors(dst + static_cast<size_t>(4 * q + r) * kPsaHidden)[h] =
                        vector::to_float16(f0[r], f1[r]);
                }
            }
        }
    }
};

struct PsaPackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const PsaPackUses & a, schedule::Part<kParts> part) {
        const int q0 = part.index * 25;
        const int q1 = q0 + 25;
        const _Float16 * src = a.read<PsaFp16Port>();
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>()) + 8 * a.plane_vecs;
        const size_t ib_off = static_cast<size_t>(a.ib) * kT5 * kVecsPerTile;
        for (int h = 0; h < 4; h++) {
            const Vector<float> inv0 = vector::load_unaligned(a.params + 32 * (2 * h + 0));
            const Vector<float> zm0 = vector::load_unaligned(a.params + 256 + 32 * (2 * h + 0)) + 0.5f;
            const Vector<float> inv1 = vector::load_unaligned(a.params + 32 * (2 * h + 1));
            const Vector<float> zm1 = vector::load_unaligned(a.params + 256 + 32 * (2 * h + 1)) + 0.5f;
            Vector<uint8_t> * d0 = dst + static_cast<size_t>(2 * h + 0) * a.plane_vecs + ib_off;
            Vector<uint8_t> * d1 = dst + static_cast<size_t>(2 * h + 1) * a.plane_vecs + ib_off;
            for (int q = q0; q < q1; q++) {
                const VectorPair<float> f0 =
                    vector::to_float32(vector::vectors(src + static_cast<size_t>(4 * q + 0) * kPsaHidden)[h]);
                const VectorPair<float> f1 =
                    vector::to_float32(vector::vectors(src + static_cast<size_t>(4 * q + 1) * kPsaHidden)[h]);
                const VectorPair<float> f2 =
                    vector::to_float32(vector::vectors(src + static_cast<size_t>(4 * q + 2) * kPsaHidden)[h]);
                const VectorPair<float> f3 =
                    vector::to_float32(vector::vectors(src + static_cast<size_t>(4 * q + 3) * kPsaHidden)[h]);
                d0[q] = w8a8::quant_4_f32_to_quad(f0.low(), f1.low(), f2.low(), f3.low(), inv0, zm0);
                d1[q] = w8a8::quant_4_f32_to_quad(f0.high(), f1.high(), f2.high(), f3.high(), inv1, zm1);
            }
        }
    }
};

struct OnePsaUnit {
    static int units(const PsaConvArgs &) { return 1; }
};

using PsaUnpackPipe =
    schedule::Pipeline<PsaUnpackUses,
                       schedule::Chain<schedule::Stage<PsaUnpackStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OnePsaUnit>;
using PsaPackPipe =
    schedule::Pipeline<PsaPackUses,
                       schedule::Chain<schedule::Stage<PsaPackStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OnePsaUnit>;

struct PsaAttnArgs {
    const _Float16 * qk;  // [400, 256]: [Q(128), K(128)] per token
    const _Float16 * v;   // [400, 256]: 4 heads x val_dim=64
    _Float16 * out;
    int tokens;
    int blocks;
};

struct PsaKTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kPsaHeads) * kPsaBlocks * kTileBytes; }
};
struct PsaVTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kPsaHeads) * 2 * kPsaBlocks * kTileBytes; }
};

using PsaPackKvUses = schedule::Placed<PsaAttnArgs, Writes<PsaKTiles>, Writes<PsaVTiles>>;
using PsaAttnUses = schedule::Placed<PsaAttnArgs, Reads<PsaKTiles>, Reads<PsaVTiles>>;

struct PsaPairUnits {
    static constexpr int units(const PsaAttnArgs & a) { return (kPsaHeads / 2) * a.blocks; }
};

struct PsaPackKvStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const PsaPackKvUses & a, schedule::Unit unit) {
        const int pair = scalar::fast_div<kPsaBlocks>(unit.index);
        const int block = unit.index - pair * kPsaBlocks;
        const int h0 = 2 * pair;
        const int h1 = 2 * pair + 1;
        const int t0 = 32 * block;
        const Vector<_Float16> zero = Vector<_Float16>::zero();

        auto * k_all = vector::vectors(reinterpret_cast<_Float16 *>(a.write<PsaKTiles>()));
        auto * v_all = vector::vectors(reinterpret_cast<_Float16 *>(a.write<PsaVTiles>()));

        // K occupies vecs [2, 3] of each 256-col QK row (2 heads per vector).
        Vector<_Float16> * k0 = k_all + (static_cast<size_t>(h0) * kPsaBlocks + block) * kVecsPerTile;
        Vector<_Float16> * k1 = k_all + (static_cast<size_t>(h1) * kPsaBlocks + block) * kVecsPerTile;
        for (int line = 0; line < 16; line++) {
            const int r_ev = t0 + 2 * line;
            const int r_od = t0 + 2 * line + 1;
            const Vector<_Float16> ev =
                (r_ev < a.tokens) ? vector::vectors(a.qk + static_cast<size_t>(r_ev) * kPsaHidden)[2 + pair] : zero;
            const Vector<_Float16> od =
                (r_od < a.tokens) ? vector::vectors(a.qk + static_cast<size_t>(r_od) * kPsaHidden)[2 + pair] : zero;
            const VectorPair<_Float16> p = fp16::lines_of_rows(ev, od);
            k0[line] = p.low();
            k1[line] = p.high();
        }

        // Each head's V (val_dim=64) is one FP16 vector; transpose into two 32-col tiles.
        for (int sub = 0; sub < 2; sub++) {
            const int head = h0 + sub;
            fp16::Words vw[32];
            for (int r = 0; r < 32; r++) {
                const int row = t0 + r;
                vw[r] = (row < a.tokens) ? vector::reinterpret<uint32_t>(
                                               vector::vectors(a.v + static_cast<size_t>(row) * kPsaHidden)[head])
                                         : fp16::Words::zero();
            }
            Vector<_Float16> * vd0 = v_all + (static_cast<size_t>(head) * 2 * kPsaBlocks + block) * kVecsPerTile;
            Vector<_Float16> * vd1 = vd0 + static_cast<size_t>(kPsaBlocks) * kVecsPerTile;
            fp16::transpose_rows(vw, vd0, vd1);
        }
    }
};

struct PsaQSlot : fp16::Buffer<4> {};
struct PsaScoreSlot : fp16::Buffer<2 * kPsaBlocks> {};
struct PsaProbSlot : fp16::Buffer<2 * (kPsaBlocks + 1)> {};
struct PsaOutSlot : fp16::Buffer<4> {};

struct PsaPackQStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const PsaAttnUses & a, schedule::Unit unit, schedule::Out<PsaQSlot> q_slot) {
        const int pair = scalar::fast_div<kPsaBlocks>(unit.index);
        const int block = unit.index - pair * kPsaBlocks;
        const int t0 = 32 * block;
        fp16::Words qw[32];
        for (int r = 0; r < 32; r++) {
            const int row = t0 + r;
            qw[r] =
                (row < a.tokens)
                    ? vector::reinterpret<uint32_t>(vector::vectors(a.qk + static_cast<size_t>(row) * kPsaHidden)[pair])
                    : fp16::Words::zero();
        }
        fp16::transpose_rows(qw, q_slot.data + 0 * kVecsPerTile, q_slot.data + 2 * kVecsPerTile);
        tile::attention::write_score_block(q_slot.data + 1 * kVecsPerTile, yolo::kPsaKeyDim);
        tile::attention::write_score_block(q_slot.data + 3 * kVecsPerTile, yolo::kPsaKeyDim);
    }
};

struct PsaScoresStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const PsaAttnUses & a, schedule::Unit unit, schedule::In<PsaQSlot> q_slot,
                    schedule::Out<PsaScoreSlot> scores) {
        const int pair = scalar::fast_div<kPsaBlocks>(unit.index);
        const auto * k_all = vector::vectors(reinterpret_cast<const _Float16 *>(a.read<PsaKTiles>()));
        tile::clear_fp16_accumulator();
        for (int sub = 0; sub < 2; sub++) {
            const int head = 2 * pair + sub;
            tile::attention::multiply_keys(k_all + static_cast<size_t>(head) * kPsaBlocks * kVecsPerTile,
                                           q_slot.data + static_cast<size_t>(sub) * 2 * kVecsPerTile, 1, a.blocks,
                                           scores.data + static_cast<size_t>(sub) * kPsaBlocks * kVecsPerTile);
        }
    }
};

struct PsaSoftmaxStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const PsaAttnUses & a, schedule::In<PsaScoreSlot> scores, schedule::Out<PsaProbSlot> probs) {
        for (int sub = 0; sub < 2; sub++) {
            tile::attention::softmax(scores.data + static_cast<size_t>(sub) * kPsaBlocks * kVecsPerTile, a.tokens,
                                     probs.data + static_cast<size_t>(sub) * (kPsaBlocks + 1) * kVecsPerTile);
        }
    }
};

struct PsaValuesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const PsaAttnUses & a, schedule::Unit unit, schedule::In<PsaProbSlot> probs,
                    schedule::Out<PsaOutSlot> out_slot) {
        const int pair = scalar::fast_div<kPsaBlocks>(unit.index);
        const auto * v_all = vector::vectors(reinterpret_cast<const _Float16 *>(a.read<PsaVTiles>()));
        tile::clear_fp16_accumulator();
        for (int sub = 0; sub < 2; sub++) {
            const int head = 2 * pair + sub;
            tile::attention::multiply_values(v_all + static_cast<size_t>(head) * 2 * kPsaBlocks * kVecsPerTile,
                                             static_cast<size_t>(kPsaBlocks) * kVecsPerTile,
                                             probs.data + static_cast<size_t>(sub) * (kPsaBlocks + 1) * kVecsPerTile, 2,
                                             a.blocks, out_slot.data + static_cast<size_t>(sub) * 2 * kVecsPerTile);
        }
    }
};

struct PsaUnpackOutStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const PsaAttnUses & a, schedule::Unit unit, schedule::In<PsaOutSlot> out_slot) {
        const int pair = scalar::fast_div<kPsaBlocks>(unit.index);
        const int block = unit.index - pair * kPsaBlocks;
        const int t0 = 32 * block;
        const int valid = std::min(32, a.tokens - t0);
        for (int sub = 0; sub < 2; sub++) {
            const int head = 2 * pair + sub;
            fp16::Words rows[32];
            fp16::untranspose_rows(out_slot.data + static_cast<size_t>(2 * sub + 0) * kVecsPerTile,
                                   out_slot.data + static_cast<size_t>(2 * sub + 1) * kVecsPerTile, rows);
            for (int r = 0; r < valid; r++) {
                vector::vectors(a.out + static_cast<size_t>(t0 + r) * kPsaHidden)[head] =
                    vector::reinterpret<_Float16>(rows[r]);
            }
        }
    }
};

using PsaPackKvPipe =
    schedule::Pipeline<PsaPackKvUses, schedule::Chain<schedule::Stage<PsaPackKvStage, schedule::OnWorkers<0>>>,
                       PsaPairUnits>;

using PsaAttnCorePipe =
    schedule::Pipeline<PsaAttnUses,
                       schedule::Chain<schedule::Stage<PsaPackQStage, schedule::OnWorkers<0>, schedule::Ring<2>>,
                                       schedule::Stage<PsaScoresStage, schedule::OnDriver<0>, schedule::Ring<2>>,
                                       schedule::Stage<PsaSoftmaxStage, schedule::OnWorkers<1>, schedule::Ring<2>>,
                                       schedule::Stage<PsaValuesStage, schedule::OnDriver<1>, schedule::Ring<2>>,
                                       schedule::Stage<PsaUnpackOutStage, schedule::OnWorkers<2>>>,
                       PsaPairUnits>;

struct PsaPeArgs {
    const _Float16 * v;
    _Float16 * ctx;
    const _Float16 * pe_w;  // [9][256]
    const _Float16 * pe_b;  // [256]
};
struct OnePeUnit {
    static int units(const PsaPeArgs &) { return 1; }
};
struct PsaPeStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const PsaPeArgs & a, schedule::Part<kParts> part) {
        const int y0 = kH5 * part.index / kParts;
        const int y1 = kH5 * (part.index + 1) / kParts;

        auto mac_tap = [](Vector<float> & lo, Vector<float> & hi, Vector<_Float16> v, Vector<_Float16> w)
                           __attribute__((always_inline)) {
                               const VectorPair<float> vf = vector::to_float32(v);
                               const VectorPair<float> wf = vector::to_float32(w);
                               lo = lo + vf.low() * wf.low();
                               hi = hi + vf.high() * wf.high();
                           };

        for (int h = 0; h < 4; h++) {
            const VectorPair<float> bf = vector::to_float32(vector::load_unaligned(a.pe_b + 64 * h));
            const Vector<_Float16> w00 = vector::load_unaligned(a.pe_w + 0 * kPsaHidden + 64 * h);
            const Vector<_Float16> w01 = vector::load_unaligned(a.pe_w + 1 * kPsaHidden + 64 * h);
            const Vector<_Float16> w02 = vector::load_unaligned(a.pe_w + 2 * kPsaHidden + 64 * h);
            const Vector<_Float16> w10 = vector::load_unaligned(a.pe_w + 3 * kPsaHidden + 64 * h);
            const Vector<_Float16> w11 = vector::load_unaligned(a.pe_w + 4 * kPsaHidden + 64 * h);
            const Vector<_Float16> w12 = vector::load_unaligned(a.pe_w + 5 * kPsaHidden + 64 * h);
            const Vector<_Float16> w20 = vector::load_unaligned(a.pe_w + 6 * kPsaHidden + 64 * h);
            const Vector<_Float16> w21 = vector::load_unaligned(a.pe_w + 7 * kPsaHidden + 64 * h);
            const Vector<_Float16> w22 = vector::load_unaligned(a.pe_w + 8 * kPsaHidden + 64 * h);

            auto do_border = [&](int y, int x) __attribute__((always_inline)) {
                Vector<float> lo = bf.low();
                Vector<float> hi = bf.high();
                const int dy_lo = (y > 0) ? -1 : 0;
                const int dy_hi = (y + 1 < kH5) ? 1 : 0;
                const int dx_lo = (x > 0) ? -1 : 0;
                const int dx_hi = (x + 1 < kW5) ? 1 : 0;
                for (int dy = dy_lo; dy <= dy_hi; dy++) {
                    const int row_base = (y + dy) * kW5;
                    const int tap_row = (dy + 1) * 3;
                    for (int dx = dx_lo; dx <= dx_hi; dx++) {
                        const int tap = tap_row + (dx + 1);
                        const Vector<_Float16> v =
                            vector::vectors(a.v + static_cast<size_t>(row_base + x + dx) * kPsaHidden)[h];
                        const Vector<_Float16> w =
                            vector::load_unaligned(a.pe_w + static_cast<size_t>(tap) * kPsaHidden + 64 * h);
                        mac_tap(lo, hi, v, w);
                    }
                }
                Vector<_Float16> & cp = vector::vectors(a.ctx + static_cast<size_t>(y * kW5 + x) * kPsaHidden)[h];
                const VectorPair<float> cf = vector::to_float32(cp);
                cp = vector::to_float16(cf.low() + lo, cf.high() + hi);
            };

            for (int y = y0; y < y1; y++) {
                if (y == 0 || y == kH5 - 1) {
                    for (int x = 0; x < kW5; x++) do_border(y, x);
                    continue;
                }
                do_border(y, 0);
                const _Float16 * r0 = a.v + static_cast<size_t>((y - 1) * kW5) * kPsaHidden;
                const _Float16 * r1 = a.v + static_cast<size_t>(y * kW5) * kPsaHidden;
                const _Float16 * r2 = a.v + static_cast<size_t>((y + 1) * kW5) * kPsaHidden;
                Vector<_Float16> r0_p = vector::vectors(r0 + 0 * kPsaHidden)[h];
                Vector<_Float16> r0_c = vector::vectors(r0 + 1 * kPsaHidden)[h];
                Vector<_Float16> r1_p = vector::vectors(r1 + 0 * kPsaHidden)[h];
                Vector<_Float16> r1_c = vector::vectors(r1 + 1 * kPsaHidden)[h];
                Vector<_Float16> r2_p = vector::vectors(r2 + 0 * kPsaHidden)[h];
                Vector<_Float16> r2_c = vector::vectors(r2 + 1 * kPsaHidden)[h];
                for (int x = 1; x < kW5 - 1; x++) {
                    const Vector<_Float16> r0_n = vector::vectors(r0 + static_cast<size_t>(x + 1) * kPsaHidden)[h];
                    const Vector<_Float16> r1_n = vector::vectors(r1 + static_cast<size_t>(x + 1) * kPsaHidden)[h];
                    const Vector<_Float16> r2_n = vector::vectors(r2 + static_cast<size_t>(x + 1) * kPsaHidden)[h];
                    Vector<_Float16> & cp = vector::vectors(a.ctx + static_cast<size_t>(y * kW5 + x) * kPsaHidden)[h];
                    const VectorPair<float> cf = vector::to_float32(cp);
                    Vector<float> lo = cf.low() + bf.low();
                    Vector<float> hi = cf.high() + bf.high();
                    mac_tap(lo, hi, r0_p, w00);
                    mac_tap(lo, hi, r0_c, w01);
                    mac_tap(lo, hi, r0_n, w02);
                    mac_tap(lo, hi, r1_p, w10);
                    mac_tap(lo, hi, r1_c, w11);
                    mac_tap(lo, hi, r1_n, w12);
                    mac_tap(lo, hi, r2_p, w20);
                    mac_tap(lo, hi, r2_c, w21);
                    mac_tap(lo, hi, r2_n, w22);
                    cp = vector::to_float16(lo, hi);
                    r0_p = r0_c;
                    r0_c = r0_n;
                    r1_p = r1_c;
                    r1_c = r1_n;
                    r2_p = r2_c;
                    r2_c = r2_n;
                }
                do_border(y, kW5 - 1);
            }
        }
    }
};

using PsaPePipe =
    schedule::Pipeline<PsaPeArgs,
                       schedule::Chain<schedule::Stage<PsaPeStage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
                       OnePeUnit>;

inline constexpr auto kStemLayout = make_stream_layout<2>({{
    {0, 2 * cnn::packed_weight_column_bytes<1>(), 2 * kBiasBytes},
    {1, 4 * cnn::packed_weight_column_bytes<18>(), 4 * kBiasBytes},
}});

inline constexpr auto kEarlyLayout = make_stream_layout<10>({{
    {2, 4 * cnn::packed_weight_column_bytes<4>(), 4 * kBiasBytes},
    {3, 1 * cnn::packed_weight_column_bytes<2>(), 1 * kBiasBytes},
    {4, 1 * cnn::packed_weight_column_bytes<2>(), 1 * kBiasBytes},
    {5, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasBytes},
    {6, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasBytes},
    {7, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasBytes},
    {8, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasBytes},
    {9, 2 * cnn::packed_weight_column_bytes<2>(), 2 * kBiasBytes},
    {10, 8 * cnn::packed_weight_column_bytes<6>(), 8 * kBiasBytes},
    {11, 8 * cnn::packed_weight_column_bytes<72>(), 8 * kBiasBytes},
}});

inline constexpr auto kP3Layout = make_stream_layout<9>({{
    {12, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {13, 2 * cnn::packed_weight_column_bytes<4>(), 2 * kBiasBytes},
    {14, 2 * cnn::packed_weight_column_bytes<4>(), 2 * kBiasBytes},
    {15, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {16, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {17, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {18, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {19, 4 * cnn::packed_weight_column_bytes<4>(), 4 * kBiasBytes},
    {20, 16 * cnn::packed_weight_column_bytes<12>(), 16 * kBiasBytes},
}});

inline constexpr auto kP4Layout = make_stream_layout<9>({{
    {22, 16 * cnn::packed_weight_column_bytes<16>(), 16 * kBiasBytes},
    {23, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {24, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {25, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {26, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {27, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {28, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {29, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {30, 16 * cnn::packed_weight_column_bytes<24>(), 16 * kBiasBytes},
}});

inline constexpr auto kM7Layout = make_stream_layout<1>({{
    {31, 16 * cnn::packed_weight_column_bytes<144>(), 16 * kBiasBytes},
}});

inline constexpr auto kP5Layout = make_stream_layout<13>({{
    {32, 16 * cnn::packed_weight_column_bytes<16>(), 16 * kBiasBytes},
    {33, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {34, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {35, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {36, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {37, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {38, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {39, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {40, 16 * cnn::packed_weight_column_bytes<24>(), 16 * kBiasBytes},
    {41, 8 * cnn::packed_weight_column_bytes<16>(), 8 * kBiasBytes},
    {42, 16 * cnn::packed_weight_column_bytes<32>(), 16 * kBiasBytes},
    {43, 16 * cnn::packed_weight_column_bytes<16>(), 16 * kBiasBytes},
    {44, 16 * cnn::packed_weight_column_bytes<16>(), 16 * kBiasBytes},
}});

struct StemStream : ResidentConvStream<BackboneValues, 2, kStemLayout> {};
struct EarlyStream : ResidentConvStream<BackboneValues, 10, kEarlyLayout> {};
struct P3Stream : ResidentConvStream<BackboneValues, 9, kP3Layout> {
    static constexpr bool kAnchor = true;
};
struct P4Stream : ResidentConvStream<BackboneValues, 9, kP4Layout> {
    static constexpr bool kAnchor = true;
};
struct M7Stream : ResidentConvStream<BackboneValues, 1, kM7Layout> {
    static constexpr bool kAnchor = true;
};
struct P5Stream : ResidentConvStream<BackboneValues, 13, kP5Layout> {
    static constexpr bool kAnchor = true;
};

template <class Stream>
struct BbRootFeed {
    static schedule::StreamFeed<Stream> of(const BackboneValues & v) { return {&v, 1}; }
};

template <class Stream>
struct BbChunkFeed {
    static schedule::StreamFeed<Stream> of(const BatchChunkScope<BackboneValues> & v) { return {v.root, 1}; }
};

struct P3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const BackboneValues & v) { return v.p3_ddr; }
};
struct M5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const BackboneValues & v) { return v.m5_ddr; }
};
struct P4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const BackboneValues & v) { return v.p4_ddr; }
};
struct P5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const BackboneValues & v) { return v.p5_ddr; }
};

constexpr int kM0SubTiles = 308;
constexpr int kM2StripTiles = 220;
constexpr int kP2HalfTiles = 105;

struct RgbSubStrip : FixedTensor<cnn::round_up_tile(124 * kW0 * 3 + 128)> {};
struct Stem0SubBuf : FixedTensor<2 * kM0SubTiles * kTileBytes> {};
struct M1StripBuf : FixedTensor<4 * kM2StripTiles * kTileBytes> {};
struct M2Cv1Cat : FixedTensor<6 * kM2StripTiles * kTileBytes> {};
struct M2C3kCat : FixedTensor<2 * kM2StripTiles * kTileBytes> {};
struct M2TmpA : FixedTensor<1 * kM2StripTiles * kTileBytes> {};
struct M2TmpB : FixedTensor<1 * kM2StripTiles * kTileBytes> {};
struct P2HalfBuf : FixedTensor<8 * kP2HalfTiles * kTileBytes> {};

struct M3In : FixedTensor<8 * kT3 * kTileBytes> {
    static constexpr bool kAnchor = true;
};
struct M4Cv1Cat : FixedTensor<12 * kT3 * kTileBytes> {};
struct M4C3kCat : FixedTensor<4 * kT3 * kTileBytes> {};
struct M4TmpA : FixedTensor<2 * kT3 * kTileBytes> {};
struct M4TmpB : FixedTensor<2 * kT3 * kTileBytes> {};
struct P3Buf : FixedTensor<16 * kT3 * kTileBytes> {};
struct M5Buf : FixedTensor<16 * kT4 * kTileBytes> {};

constexpr int kP45MaxB = 2;
struct M5In : FixedTensor<16 * kP45MaxB * kT4 * kTileBytes> {};
struct M6Cv1Cat : FixedTensor<24 * kP45MaxB * kT4 * kTileBytes> {};
struct M6C3kCat : FixedTensor<8 * kP45MaxB * kT4 * kTileBytes> {};
struct M6TmpA : FixedTensor<4 * kP45MaxB * kT4 * kTileBytes> {};
struct M6TmpB : FixedTensor<4 * kP45MaxB * kT4 * kTileBytes> {};
struct P4Buf : FixedTensor<16 * kP45MaxB * kT4 * kTileBytes> {
    static constexpr bool kAnchor = true;
};

struct M7Buf : FixedTensor<16 * kP45MaxB * kT5 * kTileBytes> {};
struct M8Cv1Cat : FixedTensor<24 * kP45MaxB * kT5 * kTileBytes> {};
struct M8C3kCat : FixedTensor<8 * kP45MaxB * kT5 * kTileBytes> {};
struct M8TmpA : FixedTensor<4 * kP45MaxB * kT5 * kTileBytes> {};
struct M8TmpB : FixedTensor<4 * kP45MaxB * kT5 * kTileBytes> {};
struct M8Buf : FixedTensor<16 * kP45MaxB * kT5 * kTileBytes> {};
struct SppMid : FixedTensor<8 * kP45MaxB * kT5 * kTileBytes> {};
struct SppCat : FixedTensor<32 * kP45MaxB * kT5 * kTileBytes> {};
struct SppOut : FixedTensor<16 * kP45MaxB * kT5 * kTileBytes> {};
struct M10Cat : FixedTensor<16 * kP45MaxB * kT5 * kTileBytes> {};
struct P5Buf : FixedTensor<16 * kP45MaxB * kT5 * kTileBytes> {};

struct PsaX : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return yolo::kPsaTokens * kPsaHidden * sizeof(_Float16); }
};
struct PsaQK : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return yolo::kPsaTokens * kPsaHidden * sizeof(_Float16); }
};
struct PsaV : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return yolo::kPsaTokens * kPsaHidden * sizeof(_Float16); }
};
struct PsaCtx : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return yolo::kPsaTokens * kPsaHidden * sizeof(_Float16); }
};
struct PsaY1 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return yolo::kPsaTokens * kPsaHidden * sizeof(_Float16); }
};
struct PsaH : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return yolo::kPsaTokens * yolo::kPsaFfnDim * sizeof(_Float16); }
};
struct PsaY2 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return yolo::kPsaTokens * kPsaHidden * sizeof(_Float16); }
};

struct BackboneLayout {
    static constexpr BackboneValues planned() {
        BackboneValues v{};
        v.batch = yolo::kMaxBatch;
        return v;
    }
    template <class T>
    static constexpr size_t bytes(const BackboneValues &, const T *) {
        return T::bytes();
    }
};

using P3Scope = BatchChunkScope<BackboneValues>;
using P45Scope = BatchChunkScope<BackboneValues>;

struct EarlyStripScope {
    const P3Scope * img;
    int s;
    int batch;
    int y2_lo;
    const uint8_t * image;
    const ConvRef * convs;
    const AddRef * adds;
};

struct TwoStrips {
    static constexpr int count(const P3Scope &) { return 2; }
};

struct EarlyStripOf {
    static constexpr EarlyStripScope of(const P3Scope & a, int s) {
        return {&a,      s,     1, (s == 0) ? 0 : 72, a.root->images + static_cast<size_t>(a.b0) * yolo::kImageBytes,
                a.convs, a.adds};
    }
};

struct StemSubScope {
    const EarlyStripScope * st;
    int sub;
    int y2_sub_lo;
    int h2_sub;
    int y1_lo, h1;
    int y0_lo, h0;
    size_t dst_tile_off;
};

struct ThreeSubs {
    static constexpr int count(const EarlyStripScope &) { return 3; }
};

struct StemSubOf {
    static constexpr StemSubScope of(const EarlyStripScope & st, int sub) {
        const int off_y2 = sub * 30;
        const int y2_sub_lo = st.y2_lo + off_y2;
        const int h2_sub = (sub < 2) ? 30 : 28;
        const int y1_lo = std::max(0, 2 * y2_sub_lo - 1);
        const int y1_hi = std::min(kH1, 2 * (y2_sub_lo + h2_sub - 1) + 2);
        const int y0_lo = std::max(0, 2 * y1_lo - 1);
        const int y0_hi = std::min(kH0, 2 * (y1_hi - 1) + 2);
        return {
            &st, sub, y2_sub_lo, h2_sub, y1_lo, y1_hi - y1_lo, y0_lo, y0_hi - y0_lo, static_cast<size_t>(sub) * 75u};
    }
};

struct RgbSubDmaOf {
    static DmaRgbStripArgs of(const StemSubScope & v) {
        return {v.st->image, v.y0_lo, v.h0, static_cast<size_t>(kW0) * 3};
    }
};

struct Stem0SubOf {
    static RowStem0Args of(const StemSubScope & v) {
        return {v.y0_lo, v.y1_lo, v.h1, kM0SubTiles * kTileBytes, kStemLayout.off[0].w_off, kStemLayout.off[0].bias_off,
                0,       0,       0,    v.st->convs[0].aux};
    }
};

struct Stem0SiluOf {
    static LutInplaceArgs of(const StemSubScope & v) {
        return {v.st->convs[0].aux, v.h1 * quads_per_row(kW1), kM0SubTiles * kTileBytes, 0, 0};
    }
};

struct Stem1SubOf {
    static Conv3x3Args of(const StemSubScope & v) {
        return {v.st->convs[1],
                1,
                v.h2_sub,
                2 * v.y2_sub_lo - v.y1_lo,
                v.h1,
                kM0SubTiles * kTileBytes,
                kM2StripTiles * kTileBytes,
                kM0SubTiles * kTileBytes,
                kM2StripTiles * kTileBytes,
                0,
                0,
                v.dst_tile_off,
                kStemLayout.off[1].w_off,
                kStemLayout.off[1].bias_off};
    }
};

struct TwoM3Halves {
    static constexpr int count(const EarlyStripScope &) { return 2; }
};

struct M3HalfScope {
    const EarlyStripScope * st;
    int m2_tiles;
    size_t m2_src_tile_off;
    int m3_in_y_off;
    int m3_in_h;
    size_t m3_dst_tile_off;
};

struct M3HalfOf {
    static constexpr M3HalfScope of(const EarlyStripScope & st, int h) {
        if (st.s == 0 && h == 0) return {&st, 100, 0u, 0, 40, 0u};
        if (st.s == 0 && h == 1) return {&st, 105, 95u, 2, 42, 25u};
        if (st.s == 1 && h == 0) return {&st, 105, 15u, 2, 42, 50u};
        return {&st, 105, 115u, 2, 42, 75u};
    }
};

struct M2Cv2HalfOf {
    static Conv1x1Args of(const M3HalfScope & v) {
        return {v.st->convs[10],   v.m2_tiles, kM2StripTiles * kTileBytes, kP2HalfTiles * kTileBytes,   0, 0,
                v.m2_src_tile_off, 0,          kEarlyLayout.off[8].w_off,  kEarlyLayout.off[8].bias_off};
    }
};

struct M3HalfConvOf {
    static Conv3x3Args of(const M3HalfScope & v) {
        return {v.st->convs[11],
                1,
                20,
                v.m3_in_y_off,
                v.m3_in_h,
                kP2HalfTiles * kTileBytes,
                kT3 * kTileBytes,
                kP2HalfTiles * kTileBytes,
                kT3 * kTileBytes,
                0,
                0,
                v.m3_dst_tile_off,
                kEarlyLayout.off[9].w_off,
                kEarlyLayout.off[9].bias_off};
    }
};

using EarlyStripSeq = schedule::Sequence<
    schedule::Serial<DeclareTensors<EarlyStripScope, M1StripBuf>>,
    schedule::Repeat<ThreeSubs,
                     schedule::With<StemSubOf, schedule::Bound<DmaRgbStripPipe, RgbSubDmaOf, RgbSubStrip>,
                                    schedule::Bound<RowStem0Pipe<kH0, kW0, 2, 4, 20, StemStream>, Stem0SubOf,
                                                    RgbSubStrip, Stem0SubBuf>,
                                    schedule::Bound<LutInplacePipe<2, 0, kBodyAct>, Stem0SiluOf, Stem0SubBuf>,
                                    schedule::Bound<StreamedConv3x3Pipe<kW1, 2, 2, 4, StemStream, 0, 4, kBodyAct,
                                                                        PadMode::kQuad128, 1, 1, true>,
                                                    Stem1SubOf, Stem0SubBuf, M1StripBuf>>>,
    typename StreamedC3k2Builder<EarlyStripScope, 88, kW2, 4, 2, 8, 8, 2, 0, EarlyStream, kEarlyLayout, 0, M1StripBuf,
                                 M2Cv1Cat, M2C3kCat, M2TmpA, M2TmpB, P2HalfBuf, kBodyAct, kM2StripTiles, true,
                                 false>::Seq,
    schedule::Repeat<TwoM3Halves,
                     schedule::With<M3HalfOf,
                                    schedule::Bound<StreamedConv1x1Pipe<6, 8, EarlyStream, kBodyAct>, M2Cv2HalfOf,
                                                    M2Cv1Cat, P2HalfBuf>,
                                    schedule::Bound<StreamedConv3x3Pipe<kW2, 2, 8, 8, EarlyStream, 0, 1, kBodyAct,
                                                                        PadMode::kQuad128, 1, 1, true>,
                                                    M3HalfConvOf, P2HalfBuf, M3In>>>>;

struct SppPoolOf {
    static SppPoolArgs of(const P45Scope & v) {
        const size_t img_b = static_cast<size_t>(kT5) * kTileBytes;
        const size_t cb_b = static_cast<size_t>(v.batch) * img_b;
        return {v.batch, cb_b, img_b};
    }
};

struct PsaLoopCount {
    static constexpr int count(const P45Scope & c) { return c.batch; }
};

struct PsaItem {
    const P45Scope * c;
    int ib;
};

struct PsaItemOf {
    static constexpr PsaItem of(const P45Scope & c, int ib) { return {&c, ib}; }
};

struct PsaUnpackOf {
    static PsaConvArgs of(const PsaItem & it) {
        return {it.c->root->psa_meta.in_dq, it.ib, static_cast<size_t>(it.c->batch * kT5) * kVecsPerTile};
    }
};
struct PsaPackOf {
    static PsaConvArgs of(const PsaItem & it) {
        return {it.c->root->psa_meta.out_q, it.ib, static_cast<size_t>(it.c->batch * kT5) * kVecsPerTile};
    }
};
struct PsaQkvOf {
    static w8a8::LinearArgs plan(const PsaItem &) { return {.rows = yolo::kPsaTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<PsaItem, Reads<PsaX>, Writes<PsaQK>, Writes<PsaV>> & a) {
        return {.lin = a.c->root->psa_lins[0],
                .rows = yolo::kPsaTokens,
                .src_a = a.read<PsaX>(),
                .dst = a.write<PsaQK>(),
                .dst2 = a.write<PsaV>()};
    }
};
struct PsaPackKvOf {
    static PsaAttnArgs plan(const PsaItem &) { return {nullptr, nullptr, nullptr, yolo::kPsaTokens, kPsaBlocks}; }
    static PsaAttnArgs of(const schedule::Placed<PsaItem, Reads<PsaQK>, Reads<PsaV>> & a) {
        return {a.read<PsaQK>(), a.read<PsaV>(), nullptr, yolo::kPsaTokens, kPsaBlocks};
    }
};
struct PsaAttnOf {
    static PsaAttnArgs plan(const PsaItem &) { return {nullptr, nullptr, nullptr, yolo::kPsaTokens, kPsaBlocks}; }
    static PsaAttnArgs of(const schedule::Placed<PsaItem, Reads<PsaQK>, Writes<PsaCtx>> & a) {
        return {a.read<PsaQK>(), nullptr, a.write<PsaCtx>(), yolo::kPsaTokens, kPsaBlocks};
    }
};
struct PsaPeOf {
    static PsaPeArgs plan(const PsaItem &) { return {}; }
    static PsaPeArgs of(const schedule::Placed<PsaItem, Reads<PsaV>, Updates<PsaCtx>> & a) {
        return {a.read<PsaV>(), a.write<PsaCtx>(), a.c->root->psa_meta.pe_weights, a.c->root->psa_meta.pe_bias};
    }
};
struct PsaProjOf {
    static w8a8::LinearArgs plan(const PsaItem &) { return {.rows = yolo::kPsaTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<PsaItem, Reads<PsaCtx>, Reads<PsaX>, Writes<PsaY1>> & a) {
        return {.lin = a.c->root->psa_lins[1],
                .rows = yolo::kPsaTokens,
                .src_a = a.read<PsaCtx>(),
                .dst = a.write<PsaY1>(),
                .residual = a.read<PsaX>()};
    }
};
struct PsaFfn0Of {
    static w8a8::LinearArgs plan(const PsaItem &) { return {.rows = yolo::kPsaTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<PsaItem, Reads<PsaY1>, Writes<PsaH>> & a) {
        return {
            .lin = a.c->root->psa_lins[2], .rows = yolo::kPsaTokens, .src_a = a.read<PsaY1>(), .dst = a.write<PsaH>()};
    }
};
struct PsaFfn1Of {
    static w8a8::LinearArgs plan(const PsaItem &) { return {.rows = yolo::kPsaTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<PsaItem, Reads<PsaH>, Reads<PsaY1>, Writes<PsaY2>> & a) {
        return {.lin = a.c->root->psa_lins[3],
                .rows = yolo::kPsaTokens,
                .src_a = a.read<PsaH>(),
                .dst = a.write<PsaY2>(),
                .residual = a.read<PsaY1>()};
    }
};

using BackboneSequence = schedule::Sequence<
    schedule::Start<P3Stream, BbRootFeed<P3Stream>>,
    schedule::Serial<DeclareTensors<BackboneValues, P3Ddr, M5Ddr, P4Ddr, P5Ddr>>,
    schedule::Repeat<
        BatchChunkCount<BackboneValues, 1>,
        schedule::With<
            BatchChunkOf<BackboneValues, 1>, schedule::Start<StemStream, BbChunkFeed<StemStream>>,
            schedule::Start<EarlyStream, BbChunkFeed<EarlyStream>>, schedule::Serial<DeclareTensors<P3Scope, M3In>>,
            schedule::Repeat<TwoStrips, schedule::With<EarlyStripOf, EarlyStripSeq>>,
            typename StreamedC3k2Builder<P3Scope, kH3, kW3, 8, 4, 16, 8, 12, 2, P3Stream, kP3Layout, 0, M3In, M4Cv1Cat,
                                         M4C3kCat, M4TmpA, M4TmpB, P3Buf, kBodyAct, kT3, true, false>::Seq,
            schedule::Bound<StreamedConv1x1ActStorePipe<12, 16, P3Stream, kBodyAct>,
                            Conv1x1StoreOf<P3Scope, 20, kT3, 16, kP3Layout.off[8].w_off, kP3Layout.off[8].bias_off>,
                            M4Cv1Cat, P3Buf, P3Ddr>,
            schedule::Bound<Conv3x3Pipe<kW3, 2, 16, 16, 0, 1, kBodyAct>, Conv3x3Of<P3Scope, 21, kH3, kW3, 2>, P3Buf,
                            M5Buf>,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<P3Scope, 16, kT4>, M5Buf,
                            M5Ddr>>>,
    schedule::Start<P4Stream, BbRootFeed<P4Stream>>, schedule::Start<M7Stream, BbRootFeed<M7Stream>>,
    schedule::Repeat<
        BatchChunkCount<BackboneValues, kP45MaxB>,
        schedule::With<
            BatchChunkOf<BackboneValues, kP45MaxB>,
            schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<P45Scope, 16, kT4>, M5Ddr, M5In>,
            typename StreamedC3k2Builder<P45Scope, kH4, kW4, 16, 8, 16, 8, 22, 4, P4Stream, kP4Layout, 0, M5In,
                                         M6Cv1Cat, M6C3kCat, M6TmpA, M6TmpB, P4Buf, kBodyAct, kT4, true, false>::Seq,
            schedule::Bound<StreamedConv1x1ActStorePipe<24, 16, P4Stream, kBodyAct>,
                            Conv1x1StoreOf<P45Scope, 30, kT4, 16, kP4Layout.off[8].w_off, kP4Layout.off[8].bias_off>,
                            M6Cv1Cat, P4Buf, P4Ddr>,
            schedule::Bound<
                StreamedConv3x3Pipe<kW4, 2, 16, 16, M7Stream, 0, 1, kBodyAct>,
                Conv3x3Of<P45Scope, 31, kH4, kW4, 2, 0, 0, kT4, kT5, kM7Layout.off[0].w_off, kM7Layout.off[0].bias_off>,
                P4Buf, M7Buf>,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<P45Scope, 16, kT5>, M7Buf,
                            P5Ddr>>>,
    schedule::Start<P5Stream, BbRootFeed<P5Stream>>,
    schedule::Repeat<
        BatchChunkCount<BackboneValues, kP45MaxB>,
        schedule::With<
            BatchChunkOf<BackboneValues, kP45MaxB>,
            schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<P45Scope, 16, kT5>, P5Ddr, M7Buf>,
            typename StreamedC3k2Builder<P45Scope, kH5, kW5, 16, 8, 16, 20, 32, 6, P5Stream, kP5Layout, 0, M7Buf,
                                         M8Cv1Cat, M8C3kCat, M8TmpA, M8TmpB, M8Buf>::Seq,
            schedule::Bound<
                StreamedConv1x1Pipe<16, 8, P5Stream, kBodyAct>,
                Conv1x1Of<P45Scope, 41, kT5, 0, 0, kT5, kT5, 0, 0, kP5Layout.off[9].w_off, kP5Layout.off[9].bias_off>,
                M8Buf, SppMid>,
            schedule::Bound<SppMaxPoolPipe<kH5, kW5, 8>, SppPoolOf, SppMid, SppCat>,
            schedule::Bound<
                StreamedConv1x1Pipe<32, 16, P5Stream, kBodyAct>,
                Conv1x1Of<P45Scope, 42, kT5, 0, 0, kT5, kT5, 0, 0, kP5Layout.off[10].w_off, kP5Layout.off[10].bias_off>,
                SppCat, SppOut>,
            schedule::Bound<
                StreamedConv1x1Pipe<16, 16, P5Stream, ActMode::kPc>,
                Conv1x1Of<P45Scope, 43, kT5, 0, 0, kT5, kT5, 0, 0, kP5Layout.off[11].w_off, kP5Layout.off[11].bias_off>,
                SppOut, M10Cat>,
            schedule::Repeat<
                PsaLoopCount,
                schedule::
                    With<PsaItemOf, schedule::Bound<PsaUnpackPipe, PsaUnpackOf, M10Cat, PsaX>,
                         schedule::Bound<
                             w8a8::W8A8LinearPipe<256, 512, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Split2>, PsaQkvOf>,
                         schedule::Bound<PsaPackKvPipe, PsaPackKvOf, PsaKTiles, PsaVTiles>,
                         schedule::Bound<PsaAttnCorePipe, PsaAttnOf, PsaKTiles, PsaVTiles>,
                         schedule::Bound<PsaPePipe, PsaPeOf>,
                         schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Add>,
                                         PsaProjOf>,
                         schedule::Bound<w8a8::W8A8LinearPipe<256, 512, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Silu>,
                                         PsaFfn0Of>,
                         schedule::Bound<w8a8::W8A8LinearPipe<512, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Add>,
                                         PsaFfn1Of>,
                         schedule::Bound<PsaPackPipe, PsaPackOf, PsaY2, M10Cat>>>,
            schedule::Bound<StreamedConv1x1ActStorePipe<16, 16, P5Stream, ActMode::kPc>,
                            Conv1x1StoreOf<P45Scope, 44, kT5, 16, kP5Layout.off[12].w_off, kP5Layout.off[12].bias_off>,
                            M10Cat, P5Buf, P5Ddr>>>>;

using BackboneGraph = schedule::Graph<BackboneValues, BackboneLayout, BackboneSequence>;

}

runtime::Status run_backbone(const schedule::GraphUse & use, const BackboneValues & a) {
    return BackboneGraph::run(use, a);
}

}
