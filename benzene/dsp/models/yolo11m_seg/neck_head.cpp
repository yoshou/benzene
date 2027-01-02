#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/models/yolo11m_seg/graphs.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::yolo11m_seg {
namespace {

namespace yolo = protocol::yolo11m_seg;
namespace cnn = tile::cnn_int8;
namespace i8 = tile::int8;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;

enum class HeadOutKind : uint8_t {
    kRegDfl = 0,  // K=64, N=64 -> 4 fp32 (ltrb * stride)
    kCls80 = 1,   // K=256, N=96 -> 80 fp16
    kMc32 = 2,    // K=64, N=32 -> 32 fp16
};

struct HeadI32Args {
    w8a8::I32LinearRef lin{};
    int batch = 1;
    int tiles_per_img = 0;
    int hw = 0;
    int anchor_off = 0;
    float stride = 8.0f;
    size_t src_plane_bytes = 0;
    int b0 = 0;
    void * dst = nullptr;
};

using HeadI32Uses = schedule::Placed<HeadI32Args, Reads<SrcPort>>;

template <int kN>
struct HeadSumsBuf : i8::SumBuffer<kN / 32> {};

struct HeadI32Units {
    static constexpr int units(const HeadI32Args & a) { return a.batch * a.tiles_per_img; }
};

template <int kK, int kN>
struct HeadI32HmxStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kKT = kK / 32;
    static constexpr int kBlocks = kN / 32;
    struct DeepWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(kBlocks + 1) / 2 * 2 * i8::column_block_bytes<kK>(),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const HeadI32Uses &) { return kBlocks; }
        static schedule::Transfer transfer(const HeadI32Uses & a, int block) {
            return i8::deep_transfer<kK>(a.lin.stream, block);
        }
    };

    static void run(const HeadI32Uses & a, schedule::Unit unit, schedule::Resident<DeepWeights> weights,
                    schedule::Out<HeadSumsBuf<kN>> sums) {
        const uint8_t * act0 = a.read<SrcPort>() + static_cast<size_t>(unit.index) * kTileBytes;
        for (int b = 0; b < kBlocks; b++) {
            if (unit.index == 0) weights.wait(b);
            const uint8_t * w = weights.data + static_cast<size_t>(b / 2) * 2 * i8::column_block_bytes<kK>() +
                                static_cast<size_t>(b % 2) * kWeightBytes;
            tile::clear_integer_accumulator();
            for (int k = 0; k < kKT; k++) {
                tile::multiply_uint8_int8_deep_weights(act0 + static_cast<size_t>(k) * a.src_plane_bytes,
                                                       w + static_cast<size_t>(k) * 2 * kWeightBytes, kTileBytes - 1);
            }
            i8::store_int32_as_uint8_slices(sums.data + static_cast<size_t>(b) * i8::kSumVectors,
                                            w + static_cast<size_t>(kKT) * 2 * kWeightBytes);
        }
    }
};

template <int kN>
[[gnu::always_inline]] inline void max_halves_broadcast_f32(Vector<float> v[kN], Mask m64) {
#pragma clang loop unroll(full)
    for (int step = 0; step < 4; step++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < kN; k++) {
            const vector::VectorPair<float> p = vector::deinterleave_chunks<4>(v[k], v[k]);
            v[k] = max(p.low(), p.high());
        }
    }
#pragma clang loop unroll(full)
    for (int k = 0; k < kN; k++) {
        const vector::VectorPair<float> q = vector::deinterleave_chunks<4>(v[k], v[k]);
        v[k] = vector::select(m64, q.low(), q.high());
    }
}

template <int kN>
[[gnu::always_inline]] inline void sum_halves_pair_f32(Vector<float> v[kN]) {
#pragma clang loop unroll(full)
    for (int step = 0; step < 4; step++) {
#pragma clang loop unroll(full)
        for (int k = 0; k < kN; k++) {
            const vector::VectorPair<float> p = vector::deinterleave_chunks<4>(v[k], v[k]);
            v[k] = p.low() + p.high();
        }
    }
}

struct DflScratch : schedule::Staging<float, 10 * 32> {};

[[gnu::noinline]] inline void dfl_half_quad(const Vector<uint8_t> * __restrict sum_blk, int quad_idx,
                                            const Vector<float> * __restrict sc_bi, Vector<float> * __restrict out_dn) {
    alignas(128) static constexpr float kDflRamp[32] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    };
    const Vector<float> sc = sc_bi[0];
    const Vector<float> bi_v = sc_bi[1];
    const Vector<float> ramp = vector::load(kDflRamp);
    const Vector<float> vlog2e = Vector<float>::splat(vector::math_constants::kLog2E);
    const Mask m64 = Mask::first_bytes(64);
    Vector<int32_t> is[4];
    i8::load_int32_row_quad(sum_blk, quad_idx, is);
    Vector<float> f[4], m[4];
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) {
        f[r] = vector::to_float(is[r]) * sc + bi_v;
        m[r] = f[r];
    }
    max_halves_broadcast_f32<4>(m, m64);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) f[r] = (f[r] - m[r]) * vlog2e;
    vector::exp2_softmax_batch<4>(f);
#pragma clang loop unroll(full)
    for (int r = 0; r < 4; r++) m[r] = f[r] * ramp;
    sum_halves_pair_f32<4>(f);
    sum_halves_pair_f32<4>(m);
    const Vector<float> d01 = vector::interleave_chunks<8>(f[1], f[0]).low();
    const Vector<float> d23 = vector::interleave_chunks<8>(f[3], f[2]).low();
    out_dn[0] = vector::interleave_chunks<16>(d23, d01).low();
    const Vector<float> n01 = vector::interleave_chunks<8>(m[1], m[0]).low();
    const Vector<float> n23 = vector::interleave_chunks<8>(m[3], m[2]).low();
    out_dn[1] = vector::interleave_chunks<16>(n23, n01).low();
}

template <int kN, int kTilesImg, HeadOutKind kKind>
struct HeadI32WriteStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlocks = kN / 32;

    template <int kParts>
    static void run(const HeadI32Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<HeadSumsBuf<kN>> sums, schedule::Local<DflScratch> scratch) {
        const int bi = (a.batch == 1) ? 0 : scalar::fast_div<kTilesImg>(unit.index);
        const int ti = unit.index - bi * kTilesImg;
        const int base_quad = ti * 16 + part.index * 4;
        const size_t img_anchor_base = static_cast<size_t>(a.b0 + bi) * yolo::kNumAnchors + a.anchor_off;

        if constexpr (kKind == HeadOutKind::kRegDfl) {
            static_assert(kBlocks == 2);
            Vector<float> * sv = vector::vectors(scratch.data);
            sv[0] = vector::load_unaligned(a.lin.col_scales + 0);
            sv[1] = vector::load_unaligned(a.lin.bias + 0);
            sv[2] = vector::load_unaligned(a.lin.col_scales + 32);
            sv[3] = vector::load_unaligned(a.lin.bias + 32);
            auto * dst_all = static_cast<float *>(a.dst);

            for (int pair = 0; pair < 2; pair++) {
                const int p0 = (base_quad + 2 * pair) * 4;
                if (p0 >= a.hw) return;
                dfl_half_quad(sums.data + 0 * i8::kSumVectors, part.index * 4 + 2 * pair + 0, sv + 0, sv + 4);
                dfl_half_quad(sums.data + 1 * i8::kSumVectors, part.index * 4 + 2 * pair + 0, sv + 2, sv + 6);
                sv[4] = vector::interleave_chunks<8>(sv[6], sv[4]).low();
                sv[5] = vector::interleave_chunks<8>(sv[7], sv[5]).low();
                dfl_half_quad(sums.data + 0 * i8::kSumVectors, part.index * 4 + 2 * pair + 1, sv + 0, sv + 6);
                dfl_half_quad(sums.data + 1 * i8::kSumVectors, part.index * 4 + 2 * pair + 1, sv + 2, sv + 8);
                const Mask m64 = Mask::first_bytes(64);
                const Vector<float> den1 = vector::interleave_chunks<8>(sv[8], sv[6]).low();
                const Vector<float> num1 = vector::interleave_chunks<8>(sv[9], sv[7]).low();
                const Vector<float> den8 = vector::select(m64, sv[4], den1);
                const Vector<float> num8 = vector::select(m64, sv[5], num1);
                const Vector<float> res8 = num8 * vector::reciprocal(den8) * Vector<float>::splat(a.stride);
                vector::store_unaligned(dst_all + (img_anchor_base + p0) * 4, res8);
            }
        } else {
            (void)scratch;
            Vector<float> sc[kBlocks], bi_v[kBlocks];
#pragma clang loop unroll(full)
            for (int b = 0; b < kBlocks; b++) {
                sc[b] = vector::load_unaligned(a.lin.col_scales + 32 * b);
                bi_v[b] = vector::load_unaligned(a.lin.bias + 32 * b);
            }
            if constexpr (kKind == HeadOutKind::kCls80) {
                static_assert(kBlocks == 3);
                auto * dst_all = static_cast<uint16_t *>(a.dst);
                const Mask m64 = Mask::first_bytes(64);
                const Mask m96 = Mask::first_bytes(96);

                for (int q = 0; q < 4; q++) {
                    const int quad_idx = part.index * 4 + q;
                    const int p0 = (base_quad + q) * 4;
                    if (p0 >= a.hw) return;

                    Vector<int32_t> is0[4], is1[4], is2[4];
                    i8::load_int32_row_quad(sums.data + 0 * i8::kSumVectors, quad_idx, is0);
                    i8::load_int32_row_quad(sums.data + 1 * i8::kSumVectors, quad_idx, is1);
                    i8::load_int32_row_quad(sums.data + 2 * i8::kSumVectors, quad_idx, is2);

                    auto cvt_row = [&](int r, Vector<_Float16> & a_v, Vector<_Float16> & b_v)
                                       __attribute__((always_inline)) {
                                           const Vector<float> f0 = vector::to_float(is0[r]) * sc[0] + bi_v[0];
                                           const Vector<float> f1 = vector::to_float(is1[r]) * sc[1] + bi_v[1];
                                           const Vector<float> f2 = vector::to_float(is2[r]) * sc[2] + bi_v[2];
                                           a_v = vector::to_float16(f0, f1);
                                           b_v = vector::to_float16(f2, f2);
                                       };

                    auto * out = reinterpret_cast<_Float16 *>(dst_all + (img_anchor_base + p0) * yolo::kClasses);
                    Vector<_Float16> a0, b0, a1, b1, a2, b2, a3, b3;
                    cvt_row(0, a0, b0);
                    vector::store_unaligned(out + 0, a0);
                    cvt_row(1, a1, b1);
                    vector::store_unaligned(out + 64, vector::slide_up(a1, vector::rotate_right_bytes(b0, 32), 32));
                    cvt_row(2, a2, b2);
                    vector::store_unaligned(out + 128, vector::select(m64, vector::slide_down(b1, a1, 96),
                                                                      vector::rotate_right_bytes(a2, 64)));
                    cvt_row(3, a3, b3);
                    vector::store_unaligned(out + 192, vector::select(m96, vector::slide_down(b2, a2, 64),
                                                                      vector::rotate_right_bytes(a3, 32)));
                    vector::store_unaligned(out + 256, vector::slide_down(b3, a3, 32));
                }
            } else {
                static_assert(kBlocks == 1);
                auto * dst_all = static_cast<uint16_t *>(a.dst);
                for (int q = 0; q < 4; q++) {
                    const int quad_idx = part.index * 4 + q;
                    const int p0 = (base_quad + q) * 4;
                    if (p0 >= a.hw) return;

                    Vector<int32_t> is0[4];
                    i8::load_int32_row_quad(sums.data, quad_idx, is0);
                    const Vector<float> f0 = vector::to_float(is0[0]) * sc[0] + bi_v[0];
                    const Vector<float> f1 = vector::to_float(is0[1]) * sc[0] + bi_v[0];
                    const Vector<float> f2 = vector::to_float(is0[2]) * sc[0] + bi_v[0];
                    const Vector<float> f3 = vector::to_float(is0[3]) * sc[0] + bi_v[0];
                    uint16_t * out = dst_all + (img_anchor_base + p0) * yolo::kMasks;
                    vector::store_unaligned(reinterpret_cast<_Float16 *>(out + 0), vector::to_float16(f0, f1));
                    vector::store_unaligned(reinterpret_cast<_Float16 *>(out + 64), vector::to_float16(f2, f3));
                }
            }
        }
    }
};

template <int kK, int kN, int kTilesImg, HeadOutKind kKind>
using HeadI32Pipe = schedule::Pipeline<
    HeadI32Uses,
    schedule::Chain<
        schedule::Stage<HeadI32HmxStage<kK, kN>, schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<HeadI32WriteStage<kN, kTilesImg, kKind>, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    HeadI32Units>;

inline constexpr auto kTd0Layout = make_stream_layout<9>({{
    {45, 16 * cnn::packed_weight_column_bytes<32>(), 16 * kBiasBytes},
    {46, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {47, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {48, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {49, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {50, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {51, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {52, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {53, 16 * cnn::packed_weight_column_bytes<24>(), 16 * kBiasBytes},
}});

inline constexpr auto kTd1C3kLayout = make_stream_layout<9>({{
    {54, 8 * cnn::packed_weight_column_bytes<32>(), 8 * kBiasBytes},
    {55, 2 * cnn::packed_weight_column_bytes<4>(), 2 * kBiasBytes},
    {56, 2 * cnn::packed_weight_column_bytes<4>(), 2 * kBiasBytes},
    {57, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {58, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {59, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {60, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {61, 4 * cnn::packed_weight_column_bytes<4>(), 4 * kBiasBytes},
    {62, 8 * cnn::packed_weight_column_bytes<12>(), 8 * kBiasBytes},
}});

inline constexpr auto kP3HeadLayout = make_stream_layout<8>({{
    {87, 2 * cnn::packed_weight_column_bytes<72>(), 2 * kBiasBytes},
    {88, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {89, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {90, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {91, 2 * cnn::packed_weight_column_bytes<72>(), 2 * kBiasBytes},
    {92, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {105, 8 * cnn::packed_weight_column_bytes<9>(), 8 * kBiasBytes},
    {106, 8 * cnn::packed_weight_column_bytes<9>(), 8 * kBiasBytes},
}});

inline constexpr auto kProtoLayout = make_stream_layout<4>({{
    {83, 8 * cnn::packed_weight_column_bytes<72>(), 8 * kBiasBytes},
    {84, 32 * cnn::packed_weight_column_bytes<8>(), 32 * kBiasBytes},
    {85, 8 * cnn::packed_weight_column_bytes<72>(), 8 * kBiasBytes},
    {86, 1 * cnn::packed_weight_column_bytes<8>(), 1 * kBiasBytes},
}});

inline constexpr auto kBu0Layout = make_stream_layout<9>({{
    {64, 16 * cnn::packed_weight_column_bytes<24>(), 16 * kBiasBytes},
    {65, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {66, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {67, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {68, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {69, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {70, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {71, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {72, 16 * cnn::packed_weight_column_bytes<24>(), 16 * kBiasBytes},
}});

inline constexpr auto kM20Layout = make_stream_layout<1>({{
    {73, 16 * cnn::packed_weight_column_bytes<144>(), 16 * kBiasBytes},
}});

inline constexpr auto kP4HeadLayout = make_stream_layout<8>({{
    {93, 2 * cnn::packed_weight_column_bytes<144>(), 2 * kBiasBytes},
    {94, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {95, 8 * cnn::packed_weight_column_bytes<16>(), 8 * kBiasBytes},
    {96, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {97, 2 * cnn::packed_weight_column_bytes<144>(), 2 * kBiasBytes},
    {98, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {107, 16 * cnn::packed_weight_column_bytes<9>(), 16 * kBiasBytes},
    {108, 8 * cnn::packed_weight_column_bytes<9>(), 8 * kBiasBytes},
}});

inline constexpr auto kBu1Layout = make_stream_layout<9>({{
    {74, 16 * cnn::packed_weight_column_bytes<32>(), 16 * kBiasBytes},
    {75, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {76, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes},
    {77, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {78, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {79, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {80, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes},
    {81, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {82, 16 * cnn::packed_weight_column_bytes<24>(), 16 * kBiasBytes},
}});

inline constexpr auto kP5HeadLayout = make_stream_layout<8>({{
    {99, 2 * cnn::packed_weight_column_bytes<144>(), 2 * kBiasBytes},
    {100, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {101, 8 * cnn::packed_weight_column_bytes<16>(), 8 * kBiasBytes},
    {102, 8 * cnn::packed_weight_column_bytes<8>(), 8 * kBiasBytes},
    {103, 2 * cnn::packed_weight_column_bytes<144>(), 2 * kBiasBytes},
    {104, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes},
    {109, 16 * cnn::packed_weight_column_bytes<9>(), 16 * kBiasBytes},
    {110, 8 * cnn::packed_weight_column_bytes<9>(), 8 * kBiasBytes},
}});

struct Td0Stream : ResidentConvStream<NeckHeadValues, 9, kTd0Layout> {};
struct Td1C3kStream : ResidentConvStream<NeckHeadValues, 9, kTd1C3kLayout> {
    static constexpr bool kAnchor = true;
};
struct P3HeadStream : ResidentConvStream<NeckHeadValues, 8, kP3HeadLayout> {
    static constexpr bool kAnchor = true;
};
struct ProtoStream : ResidentConvStream<NeckHeadValues, 4, kProtoLayout> {
    static constexpr bool kAnchor = true;
};
struct Bu0Stream : ResidentConvStream<NeckHeadValues, 9, kBu0Layout> {};
struct M20Stream : ResidentConvStream<NeckHeadValues, 1, kM20Layout> {
    static constexpr bool kAnchor = true;
};
struct P4HeadStream : ResidentConvStream<NeckHeadValues, 8, kP4HeadLayout> {
    static constexpr bool kAnchor = true;
};
struct Bu1Stream : ResidentConvStream<NeckHeadValues, 9, kBu1Layout> {};
struct P5HeadStream : ResidentConvStream<NeckHeadValues, 8, kP5HeadLayout> {};

template <class Stream>
struct NhRootFeed {
    static schedule::StreamFeed<Stream> of(const NeckHeadValues & v) { return {&v, 1}; }
};

using NhScope = BatchChunkScope<NeckHeadValues>;

template <class Stream>
struct NhChunkFeed {
    static schedule::StreamFeed<Stream> of(const NhScope & v) { return {v.root, 1}; }
};

struct P3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const NeckHeadValues & v) { return v.p3_ddr; }
};
struct P4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const NeckHeadValues & v) { return v.p4_ddr; }
};
struct P5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const NeckHeadValues & v) { return v.p5_ddr; }
};
struct N4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const NeckHeadValues & v) { return v.n4_ddr; }
};
struct M17Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const NeckHeadValues & v) { return v.m17_ddr; }
};
struct ProtosU8Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const NeckHeadValues & v) { return v.protos_u8_out; }
};

constexpr int kTd0MaxB = 2;
struct P5In : FixedTensor<16 * kTd0MaxB * kT5 * kTileBytes> {};
struct Td0Cat1 : FixedTensor<32 * kT4 * kTileBytes> {};
struct M13Cv1Cat : FixedTensor<24 * kTd0MaxB * kT4 * kTileBytes> {};
struct M13C3kCat : FixedTensor<8 * kTd0MaxB * kT4 * kTileBytes> {};
struct M13TmpA : FixedTensor<4 * kTd0MaxB * kT4 * kTileBytes> {};
struct M13TmpB : FixedTensor<4 * kTd0MaxB * kT4 * kTileBytes> {};
struct N4Buf : FixedTensor<16 * kTd0MaxB * kT4 * kTileBytes> {};

constexpr int kT3Strip = 10;
constexpr int kProtoInTiles = 20;
constexpr int kProtoD2sTiles = 100;
constexpr int kProtoSubTiles = 40;

struct P3StripStream : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = const uint8_t *;
    static constexpr int kSlots = 2;
    static constexpr size_t kSlotBytes = 16 * kT3Strip * kTileBytes;

    static int transfers(const Source &, int) { return 1; }
    static schedule::Transfer transfer(const Source & p3_img, int seg, int) {
        return {0,
                p3_img + static_cast<size_t>(seg) * kT3Strip * kTileBytes,
                static_cast<uint32_t>(kT3Strip * kTileBytes),
                16,
                static_cast<uint32_t>(kT3Strip * kTileBytes),
                static_cast<uint32_t>(kT3 * kTileBytes)};
    }
    template <class Args>
    static int segment(const Args &, int unit) {
        return unit;
    }
};

struct P3StripFeed {
    static schedule::StreamFeed<P3StripStream> of(const NhScope & sc) {
        return {sc.root->p3_ddr + static_cast<size_t>(sc.b0) * kP3ImgBytes, 10};
    }
};

struct N4In1 : FixedTensor<16 * kT4 * kTileBytes> {};
struct M16Cv1Cat : FixedTensor<12 * kT3 * kTileBytes> {};
struct M16C3kCat : FixedTensor<4 * kT3 * kTileBytes> {};
struct M16TmpA : FixedTensor<2 * kT3 * kTileBytes> {};
struct M16TmpB : FixedTensor<2 * kT3 * kTileBytes> {};
struct F3Buf : FixedTensor<8 * kT3 * kTileBytes> {
    static constexpr bool kAnchor = true;
};
struct M17Buf : FixedTensor<8 * kT4 * kTileBytes> {};
struct H3A : FixedTensor<8 * kT3 * kTileBytes> {};
struct H3B : FixedTensor<8 * kT3 * kTileBytes> {};
struct ProtoCv1 : FixedTensor<8 * kT3 * kTileBytes> {};
struct ProtoUp1x1 : FixedTensor<32 * kProtoInTiles * kTileBytes> {};
struct ProtoD2s : FixedTensor<8 * kProtoD2sTiles * kTileBytes> {
    static constexpr bool kAnchor = true;
};
struct ProtoCv2 : FixedTensor<8 * kProtoSubTiles * kTileBytes> {};
struct ProtoCv3 : FixedTensor<1 * kProtoSubTiles * kTileBytes> {};

constexpr int kBuMaxB = 2;
struct Bu0Cat : FixedTensor<24 * kBuMaxB * kT4 * kTileBytes> {};
struct M19Cv1Cat : FixedTensor<24 * kBuMaxB * kT4 * kTileBytes> {};
struct M19C3kCat : FixedTensor<8 * kBuMaxB * kT4 * kTileBytes> {};
struct M19TmpA : FixedTensor<4 * kBuMaxB * kT4 * kTileBytes> {};
struct M19TmpB : FixedTensor<4 * kBuMaxB * kT4 * kTileBytes> {};
struct F4Buf : FixedTensor<16 * kBuMaxB * kT4 * kTileBytes> {
    static constexpr bool kAnchor = true;
};
struct M20Buf : FixedTensor<16 * kBuMaxB * kT5 * kTileBytes> {
    static constexpr bool kAnchor = true;
};
struct H4A : FixedTensor<16 * kBuMaxB * kT4 * kTileBytes> {
    static constexpr bool kAnchor = true;
};
struct H4B : FixedTensor<8 * kBuMaxB * kT4 * kTileBytes> {};
struct Bu1Cat : FixedTensor<32 * kBuMaxB * kT5 * kTileBytes> {};
struct M22Cv1Cat : FixedTensor<24 * kBuMaxB * kT5 * kTileBytes> {};
struct M22C3kCat : FixedTensor<8 * kBuMaxB * kT5 * kTileBytes> {};
struct M22TmpA : FixedTensor<4 * kBuMaxB * kT5 * kTileBytes> {};
struct M22TmpB : FixedTensor<4 * kBuMaxB * kT5 * kTileBytes> {};
struct F5Buf : FixedTensor<16 * kBuMaxB * kT5 * kTileBytes> {};
struct H5A : FixedTensor<16 * kBuMaxB * kT5 * kTileBytes> {};
struct H5B : FixedTensor<8 * kBuMaxB * kT5 * kTileBytes> {};

struct NeckHeadLayout {
    static constexpr NeckHeadValues planned() {
        NeckHeadValues v{};
        v.batch = yolo::kMaxBatch;
        return v;
    }
    template <class T>
    static constexpr size_t bytes(const NeckHeadValues &, const T *) {
        return T::bytes();
    }
};

struct Td0ImgCount {
    static constexpr int count(const NhScope & sc) { return sc.batch; }
};
struct Td0ImgScope {
    const NhScope * sc;
    int ib;
};
struct Td0ImgOf {
    static constexpr Td0ImgScope of(const NhScope & sc, int ib) { return {&sc, ib}; }
};

struct UpP5ImgOf {
    static Upsample2xArgs of(const Td0ImgScope & it) {
        return {1,
                static_cast<size_t>(it.sc->batch * kT5) * kTileBytes,
                static_cast<size_t>(kT5) * kTileBytes,
                static_cast<size_t>(kT4) * kTileBytes,
                static_cast<size_t>(kT4) * kTileBytes,
                0,
                static_cast<size_t>(it.ib * kT5) * kTileBytes};
    }
};

struct LoadP4ImgOf {
    static DmaPlanesArgs of(const Td0ImgScope & it) {
        return {static_cast<size_t>(it.sc->b0 + it.ib) * kP4ImgBytes,
                1,
                16,
                kT4 * kTileBytes,
                kT4 * kTileBytes,
                16 * kT4 * kTileBytes,
                kT4 * kTileBytes,
                0,
                kP4ImgBytes};
    }
};

struct M13Cv1ImgOf {
    static Conv1x1Args of(const Td0ImgScope & it) {
        return {it.sc->convs[45],
                kT4,
                kT4 * kTileBytes,
                static_cast<size_t>(it.sc->batch * kT4) * kTileBytes,
                0,
                0,
                0,
                static_cast<size_t>(it.ib * kT4),
                kTd0Layout.off[0].w_off,
                kTd0Layout.off[0].bias_off};
    }
};

using Td0Cv1Seq = schedule::Sequence<
    schedule::Serial<DeclareTensors<NhScope, M13Cv1Cat>>,
    schedule::Repeat<Td0ImgCount,
                     schedule::With<Td0ImgOf, schedule::Serial<DeclareTensors<Td0ImgScope, Td0Cat1>>,
                                    schedule::Bound<Upsample2xPipe<kH5, kW5, 16, true>, UpP5ImgOf, P5In, Td0Cat1>,
                                    schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kDestination, true>,
                                                    LoadP4ImgOf, P4Ddr, Td0Cat1>,
                                    schedule::Bound<StreamedConv1x1Pipe<32, 16, Td0Stream, kBodyAct, 1, true>,
                                                    M13Cv1ImgOf, Td0Cat1, M13Cv1Cat>>>>;

struct N4UpStripSlot : i8::Buffer<16 * kT3Strip> {};

struct Td1StripUnits {
    static int units(const Conv1x1Args &) { return 10; }
};

struct Td1UpN4Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kInRq = quads_per_row(kW4);
    static constexpr int kOutRq = quads_per_row(kW3);

    template <int kParts>
    static void run(const ops::Conv1x1Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<N4UpStripSlot> slot) {
        constexpr int kTotalRows = 16 * 4;
        const int r0 = kTotalRows * part.index / kParts;
        const int r1 = kTotalRows * (part.index + 1) / kParts;
        if (r0 >= r1) return;
        const uint8_t * src_base = a.read<SrcPort>();
        const int y0 = unit.index * 4;
        for (int r = r0; r < r1; r++) {
            const int cb = r >> 2;
            const int ly = r & 3;
            const Vector<uint8_t> * sr = vector::vectors(src_base + static_cast<size_t>(cb) * (kT4 * kTileBytes)) +
                                         static_cast<size_t>(y0 + ly) * kInRq;
            Vector<uint8_t> * dst_cb = slot.data + static_cast<size_t>(cb) * (kT3Strip * kVecsPerTile);
            Vector<uint8_t> * dr0 = dst_cb + static_cast<size_t>(2 * ly) * kOutRq;
            Vector<uint8_t> * dr1 = dst_cb + static_cast<size_t>(2 * ly + 1) * kOutRq;
            for (int q = 0; q < kInRq; q++) {
                const vector::VectorPair<uint8_t> dup = vector::interleave(sr[q], sr[q]);
                const vector::VectorPair<uint32_t> w_ev_od = vector::deinterleave(
                    vector::reinterpret<uint32_t>(dup.high()), vector::reinterpret<uint32_t>(dup.low()));
                const Vector<uint8_t> q_lo = vector::reinterpret<uint8_t>(w_ev_od.low());
                const Vector<uint8_t> q_hi = vector::reinterpret<uint8_t>(w_ev_od.high());
                dr0[2 * q + 0] = q_lo;
                dr1[2 * q + 0] = q_lo;
                dr0[2 * q + 1] = q_hi;
                dr1[2 * q + 1] = q_hi;
            }
        }
    }
};

struct Td1M16Cv1HmxStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<32>();
    static constexpr size_t kStripCbB = kT3Strip * kTileBytes;

    static void run(const ops::Conv1x1Uses & a, schedule::Unit unit, schedule::In<N4UpStripSlot> n4_up,
                    schedule::Streamed<P3StripStream> p3, schedule::Streamed<Td1C3kStream> w,
                    schedule::Out<ops::ColPairSignal>) {
        if (unit.index == 0) cnn::clear_both_integer_accumulators();
        const uint8_t * act_a = reinterpret_cast<const uint8_t *>(n4_up.data);
        const uint8_t * act_b = p3.data;
        const uint8_t * w_base = w.data + a.stream_w_off;
        const uint8_t * b_base = w.data + a.stream_b_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * kStripCbB;
        for (int p = 0; p < 4; p++) {
            const int cb0 = 2 * p;
            cnn::multiply_dual_strided_column_pair_saturated<16, 16>(
                act_a, act_b, kStripCbB, w_base + static_cast<size_t>(cb0) * kColB,
                w_base + static_cast<size_t>(cb0 + 1) * kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, kT3Strip);
        }
    }
};

struct Td1M16Cv1ActStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kVecsPerCb = kT3Strip * kVecsPerTile;

    template <int kParts>
    static void run(const ops::Conv1x1Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<ops::ColPairSignal>) {
        constexpr int kGrand = 8 * kVecsPerCb;
        const int w0 = kGrand * part.index / kParts;
        const int w1 = kGrand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        uint8_t * dst_base = a.write<DstPort>() + static_cast<size_t>(unit.index) * (kT3Strip * kTileBytes);
        for (int c = 0; c < 8; c++) {
            const int lo = std::max(w0, c * kVecsPerCb) - c * kVecsPerCb;
            const int hi = std::min(w1, (c + 1) * kVecsPerCb) - c * kVecsPerCb;
            if (lo >= hi) continue;
            ops::apply_act_cb<kBodyAct>(a.conv.aux, vector::vectors(dst_base + static_cast<size_t>(c) * a.dst_cb_bytes),
                                        c, lo, hi);
        }
    }
};

using Td1Cv1Pipe = schedule::Pipeline<
    ops::Conv1x1Uses,
    schedule::Chain<schedule::Stage<Td1UpN4Stage, schedule::OnWorkers<1>, schedule::Split<kWorkers>, schedule::Ring<2>>,
                    schedule::Stage<Td1M16Cv1HmxStage, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<Td1M16Cv1ActStage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    Td1StripUnits>;

struct Td1Cv1Of {
    static Conv1x1Args of(const NhScope & sc) {
        return {sc.convs[54],
                kT3Strip,
                kT4 * kTileBytes,
                kT3 * kTileBytes,
                0,
                0,
                0,
                0,
                kTd1C3kLayout.off[0].w_off,
                kTd1C3kLayout.off[0].bias_off};
    }
};

template <int kI32Idx, int kH, int kW, int kAnchorOff, int kStrideInt, HeadOutKind kKind>
struct NhI32Of {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static HeadI32Args of(const NhScope & v) {
        void * dst = (kKind == HeadOutKind::kRegDfl)
                         ? static_cast<void *>(v.root->reg_out)
                         : ((kKind == HeadOutKind::kCls80) ? static_cast<void *>(v.root->cls_out)
                                                           : static_cast<void *>(v.root->mc_out));
        return {v.root->head_i32[kI32Idx],
                v.batch,
                kT,
                kH * kW,
                kAnchorOff,
                static_cast<float>(kStrideInt),
                static_cast<size_t>(v.batch * kT) * kTileBytes,
                v.b0,
                dst};
    }
};

struct ProtoHaloArgs {
    size_t src_tile_off;
};

using ProtoHaloUses = schedule::Placed<ProtoHaloArgs, Updates<SrcPort>>;

struct OneProtoHaloUnit {
    static int units(const ProtoHaloArgs &) { return 1; }
};

struct ShiftProtoHaloStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kCopyVecs = 20 * kVecsPerTile;

    template <int kParts>
    static void run(const ProtoHaloUses & a, schedule::Part<kParts> part) {
        constexpr int kGrand = 8 * kCopyVecs;
        const int w0 = kGrand * part.index / kParts;
        const int w1 = kGrand * (part.index + 1) / kParts;
        if (w0 >= w1) return;
        uint8_t * base = a.write<SrcPort>();
        const size_t src_off = a.src_tile_off * kTileBytes;
        for (int c = 0; c < 8; c++) {
            const int lo = std::max(w0, c * kCopyVecs) - c * kCopyVecs;
            const int hi = std::min(w1, (c + 1) * kCopyVecs) - c * kCopyVecs;
            if (lo >= hi) continue;
            uint8_t * cb_base = base + static_cast<size_t>(c) * (kProtoD2sTiles * kTileBytes);
            const Vector<uint8_t> * src = vector::vectors(cb_base + src_off);
            Vector<uint8_t> * dst = vector::vectors(cb_base);
            for (int v = lo; v < hi; v++) dst[v] = src[v];
        }
    }
};

using ShiftProtoHaloPipe = schedule::Pipeline<
    ProtoHaloUses,
    schedule::Chain<schedule::Stage<ShiftProtoHaloStage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneProtoHaloUnit>;

template <class Scope, size_t kSrcTileOff>
struct ProtoHaloOf {
    static ProtoHaloArgs of(const Scope &) { return {kSrcTileOff}; }
};

struct ProtoMidCount {
    static constexpr int count(const NhScope &) { return 3; }
};

struct ProtoMidScope {
    const NhScope * nh;
    int m;
};

struct ProtoMidOf {
    static constexpr ProtoMidScope of(const NhScope & nh, int m) { return {&nh, m}; }
};

template <size_t kInTileOff>
struct ProtoUp1x1FixedOf {
    static Conv1x1Args of(const NhScope & nh) {
        return {nh.convs[84],
                kProtoInTiles,
                kT3 * kTileBytes,
                kProtoInTiles * kTileBytes,
                0,
                0,
                kInTileOff,
                0,
                kProtoLayout.off[1].w_off,
                kProtoLayout.off[1].bias_off};
    }
};

struct ProtoUp1x1MidOf {
    static Conv1x1Args of(const ProtoMidScope & ps) {
        return {ps.nh->convs[84],
                kProtoInTiles,
                kT3 * kTileBytes,
                kProtoInTiles * kTileBytes,
                0,
                0,
                static_cast<size_t>(ps.m + 1) * kProtoInTiles,
                0,
                kProtoLayout.off[1].w_off,
                kProtoLayout.off[1].bias_off};
    }
};

template <class Scope, size_t kDstTileOff>
struct ProtoD2sFixedOf {
    static Upsample2xArgs of(const Scope &) {
        return {1,
                kProtoInTiles * kTileBytes,
                kProtoInTiles * kTileBytes,
                kProtoD2sTiles * kTileBytes,
                kProtoD2sTiles * kTileBytes,
                kDstTileOff * kTileBytes,
                0};
    }
};

template <class Scope, int kOutH, int kInYOff, int kInHTotal>
struct ProtoCv2FixedOf {
    static Conv3x3Args of(const Scope & sc) {
        const NhScope & nh = [&]() -> const NhScope & {
            if constexpr (std::is_same_v<Scope, ProtoMidScope>)
                return *sc.nh;
            else
                return sc;
        }();
        return {nh.convs[85],
                1,
                kOutH,
                kInYOff,
                kInHTotal,
                kProtoD2sTiles * kTileBytes,
                kProtoSubTiles * kTileBytes,
                kProtoD2sTiles * kTileBytes,
                kProtoSubTiles * kTileBytes,
                0,
                0,
                0,
                kProtoLayout.off[2].w_off,
                kProtoLayout.off[2].bias_off};
    }
};

template <class Scope, int kOutTiles, size_t kOutTileOffBase, size_t kMidStrideTiles = 0>
struct ProtoCv3StoreOf {
    static Conv1x1StoreArgs of(const Scope & sc) {
        const NhScope & nh = [&]() -> const NhScope & {
            if constexpr (std::is_same_v<Scope, ProtoMidScope>)
                return *sc.nh;
            else
                return sc;
        }();
        size_t out_tile_off = kOutTileOffBase;
        if constexpr (std::is_same_v<Scope, ProtoMidScope>) out_tile_off += static_cast<size_t>(sc.m) * kMidStrideTiles;
        Conv1x1StoreArgs a{};
        a.conv = nh.convs[86];
        a.tiles = kOutTiles;
        a.src_cb_bytes = kProtoSubTiles * kTileBytes;
        a.dst_cb_bytes = kProtoSubTiles * kTileBytes;
        a.stream_w_off = kProtoLayout.off[3].w_off;
        a.stream_b_off = kProtoLayout.off[3].bias_off;
        a.batch = 1;
        a.tiles_per_img = kOutTiles;
        a.ddr_img_off = static_cast<size_t>(nh.b0) * yolo::kProtoBytes + out_tile_off * kTileBytes;
        a.ddr_img_bytes = yolo::kProtoBytes;
        return a;
    }
};

template <class Scope, int kOutH, int kInYOff, int kInHTotal, size_t kOutTileOffBase, size_t kMidStrideTiles = 0>
using ProtoSubSeq = schedule::Sequence<
    schedule::Bound<StreamedConv3x3SinglePipe<kOutH, kW2, 8, 8, ProtoStream, kBodyAct, PadMode::kQuad128, false, 4>,
                    ProtoCv2FixedOf<Scope, kOutH, kInYOff, kInHTotal>, ProtoD2s, ProtoCv2>,
    schedule::Bound<StreamedConv1x1Chunk1CbActStorePipe<8, 10, ProtoStream, kBodyAct>,
                    ProtoCv3StoreOf<Scope, tiles_for_hw(kOutH, kW2), kOutTileOffBase, kMidStrideTiles>, ProtoCv2,
                    ProtoCv3, ProtosU8Ddr>>;

using ProtoRollingSeq = schedule::Sequence<
    // Chunk 0: in 0..15 -> d2s 0..31 -> out 0..27 (70 tiles), copy halo [24..31] -> [0..7]
    schedule::Bound<StreamedConv1x1Pipe<8, 32, ProtoStream, ActMode::kNone>, ProtoUp1x1FixedOf<0>, ProtoCv1,
                    ProtoUp1x1>,
    schedule::Bound<DepthToSpace2xPipe<16, kW3, 8, false>, ProtoD2sFixedOf<NhScope, 0>, ProtoUp1x1, ProtoD2s>,
    ProtoSubSeq<NhScope, 16, 0, 32, 0>, ProtoSubSeq<NhScope, 12, 16, 32, 40>,
    schedule::Bound<ShiftProtoHaloPipe, ProtoHaloOf<NhScope, 60>, ProtoD2s>,
    // Chunks 1..3: in 16..63 -> d2s [8..39] -> out 28..123 (240 tiles), copy halo [32..39] -> [0..7]
    schedule::Repeat<
        ProtoMidCount,
        schedule::With<ProtoMidOf,
                       schedule::Bound<StreamedConv1x1Pipe<8, 32, ProtoStream, ActMode::kNone>, ProtoUp1x1MidOf,
                                       ProtoCv1, ProtoUp1x1>,
                       schedule::Bound<DepthToSpace2xPipe<16, kW3, 8, true>, ProtoD2sFixedOf<ProtoMidScope, 20>,
                                       ProtoUp1x1, ProtoD2s>,
                       ProtoSubSeq<ProtoMidScope, 16, 4, 40, 70, 80>, ProtoSubSeq<ProtoMidScope, 16, 20, 40, 110, 80>,
                       schedule::Bound<ShiftProtoHaloPipe, ProtoHaloOf<ProtoMidScope, 80>, ProtoD2s>>>,
    // Chunk 4: in 64..79 -> d2s [8..39] -> out 124..159 (90 tiles)
    schedule::Bound<StreamedConv1x1Pipe<8, 32, ProtoStream, ActMode::kNone>, ProtoUp1x1FixedOf<80>, ProtoCv1,
                    ProtoUp1x1>,
    schedule::Bound<DepthToSpace2xPipe<16, kW3, 8, true>, ProtoD2sFixedOf<NhScope, 20>, ProtoUp1x1, ProtoD2s>,
    ProtoSubSeq<NhScope, 16, 4, 40, 310>, ProtoSubSeq<NhScope, 12, 20, 40, 350>, ProtoSubSeq<NhScope, 8, 32, 40, 380>>;

template <int kLvl, int kH, int kW, int kInCb, int kBandH, int kDwBandH, int kAnchorOff, int kStrideInt, int kConvBase,
          int kDwConvBase, class WStream, const StreamLayoutInfo<8> & kInfo, class InT, class TmpAT, class TmpBT,
          class BeforeCls = schedule::Sequence<>>
using LevelHeadSeq = schedule::Sequence<
    schedule::Bound<StreamedConv3x3SinglePipe<kH, kW, kInCb, 2, WStream, kBodyAct, PadMode::kQuad128, false, kBandH>,
                    Conv3x3Of<NhScope, kConvBase + 0, kH, kW, 1, 0, 0, tiles_for_hw(kH, kW), tiles_for_hw(kH, kW),
                              kInfo.off[0].w_off, kInfo.off[0].bias_off>,
                    InT, TmpAT>,
    schedule::Bound<StreamedConv3x3SinglePipe<kH, kW, 2, 2, WStream, kBodyAct, PadMode::kQuad128, false, kBandH>,
                    Conv3x3Of<NhScope, kConvBase + 1, kH, kW, 1, 0, 0, tiles_for_hw(kH, kW), tiles_for_hw(kH, kW),
                              kInfo.off[1].w_off, kInfo.off[1].bias_off>,
                    TmpAT, TmpBT>,
    schedule::Bound<HeadI32Pipe<64, 64, tiles_for_hw(kH, kW), HeadOutKind::kRegDfl>,
                    NhI32Of<0 + kLvl, kH, kW, kAnchorOff, kStrideInt, HeadOutKind::kRegDfl>, TmpBT>,
    schedule::Bound<StreamedConv3x3SinglePipe<kH, kW, kInCb, 2, WStream, kBodyAct, PadMode::kQuad128, false, kBandH>,
                    Conv3x3Of<NhScope, kConvBase + 4, kH, kW, 1, 0, 0, tiles_for_hw(kH, kW), tiles_for_hw(kH, kW),
                              kInfo.off[4].w_off, kInfo.off[4].bias_off>,
                    InT, TmpAT>,
    schedule::Bound<StreamedConv3x3SinglePipe<kH, kW, 2, 2, WStream, kBodyAct, PadMode::kQuad128, false, kBandH>,
                    Conv3x3Of<NhScope, kConvBase + 5, kH, kW, 1, 0, 0, tiles_for_hw(kH, kW), tiles_for_hw(kH, kW),
                              kInfo.off[5].w_off, kInfo.off[5].bias_off>,
                    TmpAT, TmpBT>,
    schedule::Bound<HeadI32Pipe<64, 32, tiles_for_hw(kH, kW), HeadOutKind::kMc32>,
                    NhI32Of<6 + kLvl, kH, kW, kAnchorOff, kStrideInt, HeadOutKind::kMc32>, TmpBT>,
    BeforeCls,
    schedule::Bound<StreamedGrouped3x3SinglePipe<kH, kW, kInCb, WStream, kBodyAct, PadMode::kQuad128, false, kDwBandH>,
                    Conv3x3Of<NhScope, kDwConvBase + 0, kH, kW, 1, 0, 0, tiles_for_hw(kH, kW), tiles_for_hw(kH, kW),
                              kInfo.off[6].w_off, kInfo.off[6].bias_off>,
                    InT, TmpAT>,
    schedule::Bound<StreamedConv1x1Pipe<kInCb, 8, WStream, kBodyAct>,
                    Conv1x1Of<NhScope, kConvBase + 2, tiles_for_hw(kH, kW), 0, 0, tiles_for_hw(kH, kW),
                              tiles_for_hw(kH, kW), 0, 0, kInfo.off[2].w_off, kInfo.off[2].bias_off>,
                    TmpAT, TmpBT>,
    schedule::Bound<StreamedGrouped3x3SinglePipe<kH, kW, 8, WStream, kBodyAct, PadMode::kQuad128, false, kDwBandH>,
                    Conv3x3Of<NhScope, kDwConvBase + 1, kH, kW, 1, 0, 0, tiles_for_hw(kH, kW), tiles_for_hw(kH, kW),
                              kInfo.off[7].w_off, kInfo.off[7].bias_off>,
                    TmpBT, TmpAT>,
    schedule::Bound<StreamedConv1x1Pipe<8, 8, WStream, kBodyAct>,
                    Conv1x1Of<NhScope, kConvBase + 3, tiles_for_hw(kH, kW), 0, 0, tiles_for_hw(kH, kW),
                              tiles_for_hw(kH, kW), 0, 0, kInfo.off[3].w_off, kInfo.off[3].bias_off>,
                    TmpAT, TmpBT>,
    schedule::Bound<HeadI32Pipe<256, 96, tiles_for_hw(kH, kW), HeadOutKind::kCls80>,
                    NhI32Of<3 + kLvl, kH, kW, kAnchorOff, kStrideInt, HeadOutKind::kCls80>, TmpBT>>;

using Bu0PrepSeq = schedule::Sequence<schedule::Serial<DeclareTensors<NhScope, Bu0Cat>>,
                                      schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kDestination, true>,
                                                      ChunkDmaOf<NhScope, 8, kT4, 0>, M17Ddr, Bu0Cat>,
                                      schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kDestination, true>,
                                                      ChunkDmaOf<NhScope, 16, kT4, 8>, N4Ddr, Bu0Cat>>;

struct CopyM20ToBu1Of {
    static CopyPlanesArgs of(const NhScope & v) {
        const size_t cb_b = static_cast<size_t>(v.batch * kT5) * kTileBytes;
        return {v.batch * kT5, cb_b, cb_b, 0, 0};
    }
};

using Bu1PrepSeq = schedule::Sequence<schedule::Serial<DeclareTensors<NhScope, Bu1Cat>>,
                                      schedule::Bound<CopyPlanesPipe<16, true>, CopyM20ToBu1Of, M20Buf, Bu1Cat>,
                                      schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kDestination, true>,
                                                      ChunkDmaOf<NhScope, 16, kT5, 16>, P5Ddr, Bu1Cat>>;

using NeckHeadSequence = schedule::Sequence<
    schedule::Serial<DeclareTensors<NeckHeadValues, N4Ddr, M17Ddr, ProtosU8Ddr>>,
    schedule::Start<Td0Stream, NhRootFeed<Td0Stream>>, schedule::Start<Td1C3kStream, NhRootFeed<Td1C3kStream>>,
    schedule::Start<P3HeadStream, NhRootFeed<P3HeadStream>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, kTd0MaxB>,
        schedule::With<
            BatchChunkOf<NeckHeadValues, kTd0MaxB>,
            schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<NhScope, 16, kT5>, P5Ddr, P5In>, Td0Cv1Seq,
            typename StreamedC3k2Builder<NhScope, kH4, kW4, 32, 8, 16, 8, 45, 8, Td0Stream, kTd0Layout, 0, Td0Cat1,
                                         M13Cv1Cat, M13C3kCat, M13TmpA, M13TmpB, N4Buf, kBodyAct, kT4, false,
                                         false>::Seq,
            schedule::Bound<StreamedConv1x1ActStorePipe<24, 16, Td0Stream, kBodyAct>,
                            Conv1x1StoreOf<NhScope, 53, kT4, 16, kTd0Layout.off[8].w_off, kTd0Layout.off[8].bias_off>,
                            M13Cv1Cat, N4Buf, N4Ddr>>>,
    schedule::Start<ProtoStream, NhRootFeed<ProtoStream>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, 1>,
        schedule::With<BatchChunkOf<NeckHeadValues, 1>, schedule::Start<P3StripStream, P3StripFeed>,
                       schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<NhScope, 16, kT4>, N4Ddr, N4In1>,
                       schedule::Bound<Td1Cv1Pipe, Td1Cv1Of, N4In1, M16Cv1Cat>,
                       typename StreamedC3k2Builder<NhScope, kH3, kW3, 32, 4, 8, 8, 54, 10, Td1C3kStream, kTd1C3kLayout,
                                                    0, N4In1, M16Cv1Cat, M16C3kCat, M16TmpA, M16TmpB, F3Buf, kBodyAct,
                                                    kT3, false, true>::Seq,
                       schedule::Bound<Conv3x3Pipe<kW3, 2, 8, 8, 0, 1, kBodyAct>, Conv3x3Of<NhScope, 63, kH3, kW3, 2>,
                                       F3Buf, M17Buf>,
                       schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>,
                                       ChunkDmaOf<NhScope, 8, kT4>, M17Buf, M17Ddr>,
                       LevelHeadSeq<0, kH3, kW3, 8, 4, 20, 0, 8, 87, 105, P3HeadStream, kP3HeadLayout, F3Buf, H3A, H3B>,
                       schedule::Bound<StreamedConv3x3SinglePipe<kH3, kW3, 8, 8, ProtoStream, kBodyAct,
                                                                 PadMode::kQuad128, false, 4>,
                                       Conv3x3Of<NhScope, 83, kH3, kW3, 1, 0, 0, kT3, kT3, kProtoLayout.off[0].w_off,
                                                 kProtoLayout.off[0].bias_off>,
                                       F3Buf, ProtoCv1>,
                       ProtoRollingSeq>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, kBuMaxB>,
        schedule::With<
            BatchChunkOf<NeckHeadValues, kBuMaxB>, schedule::Start<Bu0Stream, NhChunkFeed<Bu0Stream>>, Bu0PrepSeq,
            typename StreamedC3k2Builder<NhScope, kH4, kW4, 24, 8, 16, 8, 64, 12, Bu0Stream, kBu0Layout, 0, Bu0Cat,
                                         M19Cv1Cat, M19C3kCat, M19TmpA, M19TmpB, F4Buf, kBodyAct, kT4, true,
                                         false>::Seq,
            schedule::Start<M20Stream, NhChunkFeed<M20Stream>>,
            schedule::Bound<
                StreamedConv1x1Pipe<24, 16, Bu0Stream, kBodyAct>,
                Conv1x1Of<NhScope, 72, kT4, 0, 0, kT4, kT4, 0, 0, kBu0Layout.off[8].w_off, kBu0Layout.off[8].bias_off>,
                M19Cv1Cat, F4Buf>,
            schedule::Start<P4HeadStream, NhChunkFeed<P4HeadStream>>,
            schedule::Bound<StreamedConv3x3Pipe<kW4, 2, 16, 16, M20Stream, 0, 1, kBodyAct>,
                            Conv3x3Of<NhScope, 73, kH4, kW4, 2, 0, 0, kT4, kT5, kM20Layout.off[0].w_off,
                                      kM20Layout.off[0].bias_off>,
                            F4Buf, M20Buf>,
            LevelHeadSeq<1, kH4, kW4, 16, 8, 40, 6400, 16, 93, 107, P4HeadStream, kP4HeadLayout, F4Buf, H4A, H4B,
                         schedule::Start<Bu1Stream, NhChunkFeed<Bu1Stream>>>,
            schedule::Start<P5HeadStream, NhChunkFeed<P5HeadStream>>, Bu1PrepSeq,
            typename StreamedC3k2Builder<NhScope, kH5, kW5, 32, 8, 16, 20, 74, 14, Bu1Stream, kBu1Layout, 0, Bu1Cat,
                                         M22Cv1Cat, M22C3kCat, M22TmpA, M22TmpB, F5Buf>::Seq,
            LevelHeadSeq<2, kH5, kW5, 16, 20, 20, 8000, 32, 99, 109, P5HeadStream, kP5HeadLayout, F5Buf, H5A, H5B>>>>;

using NeckHeadGraph = schedule::Graph<NeckHeadValues, NeckHeadLayout, NeckHeadSequence>;

}

runtime::Status run_neck_head(const schedule::GraphUse & use, const NeckHeadValues & a) {
    return NeckHeadGraph::run(use, a);
}

}
