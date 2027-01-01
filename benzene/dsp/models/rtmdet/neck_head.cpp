#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/cspnext/graphs.h"
#include "dsp/models/rtmdet/graphs.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/dot_products.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::rtmdet {
namespace {

using namespace cspnext;
namespace rtm = protocol::rtmdet;
namespace i8 = tile::int8;
using kernels::planar_int8::kWorkers;
using kernels::planar_int8::SrcPort;
using schedule::Reads;
using vector::Vector;
using vector::VectorPair;

struct HeadOutArgs {
    HeadOutRef ho{};
    int level = 0;
    int batch = 1;
    int h = 0;
    int w = 0;
    int anchor_off = 0;
    float stride = 8.0f;
    size_t cb_bytes = 0;
    size_t img_bytes = 0;
    float * out = nullptr;
};

using HeadOutSingleUses = schedule::Placed<HeadOutArgs, Reads<SrcPort>>;

struct OneHeadOutUnit {
    static int units(const HeadOutArgs &) { return 1; }
};

template <int kN>
[[gnu::always_inline]] inline void sum_halves_batch_f32(Vector<float> v[kN]) {
    for (int shift : {32, 16, 8, 4}) {
#pragma clang loop unroll(full)
        for (int k = 0; k < kN; k++) v[k] = v[k] + vector::rotate_right_bytes(v[k], shift);
    }
}

struct HeadClsScratch : schedule::Staging<float, 32> {};
struct HeadRegScratch : schedule::Staging<uint8_t, 4096> {};

struct HeadClsOutStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const HeadOutSingleUses & a, schedule::Part<kParts> part, schedule::Local<HeadClsScratch> scratch) {
        const int rq = quads_per_row(a.w);
        const int total_rows = a.batch * a.h;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const float * cw = a.ho.cls_w + static_cast<size_t>(a.level) * 192;
        const float cb_bias = a.ho.cls_b[a.level];
        Vector<_Float16> wv[6];
        for (int cb = 0; cb < 6; cb++) {
            const Vector<float> wf = vector::load_unaligned(cw + cb * 32);
            wv[cb] = vector::to_float16(wf, wf);
        }

        const uint8_t * src_all = a.read<SrcPort>();
        float * sbuf = scratch.data;
        for (int gr = r0; gr < r1; gr++) {
            const int bi = gr / a.h;
            const int y = gr - bi * a.h;
            const uint8_t * cls_base = src_all + static_cast<size_t>(bi) * a.img_bytes;
            float * cls_row = a.out + static_cast<size_t>(bi) * rtm::kNumAnchors + a.anchor_off + y * a.w;

            for (int xq = 0; xq < rq; xq++) {
                const int qidx = y * rq + xq;
                Vector<float> acc[2] = {Vector<float>::zero(), Vector<float>::zero()};
#pragma clang loop unroll(full)
                for (int cb = 0; cb < 6; cb++) {
                    const Vector<uint8_t> raw = vector::vectors(cls_base + static_cast<size_t>(cb) * a.cb_bytes)[qidx];
                    const VectorPair<uint16_t> h = vector::widen(i8::unpack_saturated_quad(raw));
                    const Vector<_Float16> px01 = vector::to_float16(vector::reinterpret<int16_t>(h.low()));
                    const Vector<_Float16> px23 = vector::to_float16(vector::reinterpret<int16_t>(h.high()));
                    acc[0] = vector::dot_product_accumulate(acc[0], px01, wv[cb]);
                    acc[1] = vector::dot_product_accumulate(acc[1], px23, wv[cb]);
                }
                sum_halves_batch_f32<2>(acc);
                const Vector<float> packed = vector::collect_lane0_of_four(
                    acc[0], vector::rotate_right_bytes(acc[0], 64), acc[1], vector::rotate_right_bytes(acc[1], 64));
                vector::store(sbuf, packed);
                cls_row[xq * 4 + 0] = sbuf[0] + cb_bias;
                cls_row[xq * 4 + 1] = sbuf[1] + cb_bias;
                cls_row[xq * 4 + 2] = sbuf[2] + cb_bias;
                cls_row[xq * 4 + 3] = sbuf[3] + cb_bias;
            }
        }
    }
};

[[gnu::noinline]] inline void head_reg_dot_chunk(const uint8_t * reg_base, size_t cb_bytes, int y_rq, int xq0, int nq,
                                                 const Vector<_Float16> * __restrict wv_vtcm, const float * rb,
                                                 float * __restrict raw_buf, float * __restrict exp_buf) {
    for (int i = 0; i < nq; i++) {
        const int qidx = y_rq + (xq0 + i);
        Vector<float> acc0[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                 Vector<float>::zero()};
        Vector<float> acc1[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                 Vector<float>::zero()};
#pragma clang loop unroll(disable)
        for (int cb = 0; cb < 6; cb++) {
            const Vector<uint8_t> raw = vector::vectors(reg_base + static_cast<size_t>(cb) * cb_bytes)[qidx];
            const VectorPair<uint16_t> h = vector::widen(i8::unpack_saturated_quad(raw));
            const Vector<_Float16> px01 = vector::to_float16(vector::reinterpret<int16_t>(h.low()));
            const Vector<_Float16> px23 = vector::to_float16(vector::reinterpret<int16_t>(h.high()));
            acc0[0] = vector::dot_product_accumulate(acc0[0], px01, wv_vtcm[0 * 6 + cb]);
            acc1[0] = vector::dot_product_accumulate(acc1[0], px23, wv_vtcm[0 * 6 + cb]);
            acc0[1] = vector::dot_product_accumulate(acc0[1], px01, wv_vtcm[1 * 6 + cb]);
            acc1[1] = vector::dot_product_accumulate(acc1[1], px23, wv_vtcm[1 * 6 + cb]);
            acc0[2] = vector::dot_product_accumulate(acc0[2], px01, wv_vtcm[2 * 6 + cb]);
            acc1[2] = vector::dot_product_accumulate(acc1[2], px23, wv_vtcm[2 * 6 + cb]);
            acc0[3] = vector::dot_product_accumulate(acc0[3], px01, wv_vtcm[3 * 6 + cb]);
            acc1[3] = vector::dot_product_accumulate(acc1[3], px23, wv_vtcm[3 * 6 + cb]);
        }
        sum_halves_batch_f32<4>(acc0);
        sum_halves_batch_f32<4>(acc1);
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; k++) {
            const Vector<float> packed = vector::collect_lane0_of_four(
                acc0[k], vector::rotate_right_bytes(acc0[k], 64), acc1[k], vector::rotate_right_bytes(acc1[k], 64));
            vector::store(exp_buf, packed);
            const float bias_k = rb[k];
            float * rk = raw_buf + k * 32;
            rk[i * 4 + 0] = exp_buf[0] + bias_k;
            rk[i * 4 + 1] = exp_buf[1] + bias_k;
            rk[i * 4 + 2] = exp_buf[2] + bias_k;
            rk[i * 4 + 3] = exp_buf[3] + bias_k;
        }
    }
}

struct HeadRegOutStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const HeadOutSingleUses & a, schedule::Part<kParts> part, schedule::Local<HeadRegScratch> scratch) {
        const int rq = quads_per_row(a.w);
        const int total_rows = a.batch * a.h;
        const int r0 = total_rows * part.index / kParts;
        const int r1 = total_rows * (part.index + 1) / kParts;
        if (r0 >= r1) return;

        const float * rw = a.ho.reg_w + static_cast<size_t>(a.level) * 4 * 192;
        const float * rb = a.ho.reg_b + static_cast<size_t>(a.level) * 4;
        const uint8_t * src_all = a.read<SrcPort>();
        const Vector<float> vlog2e = Vector<float>::splat(vector::math_constants::kLog2E);
        const Vector<float> vstride = Vector<float>::splat(a.stride);

        auto * wv_vtcm = reinterpret_cast<Vector<_Float16> *>(scratch.data);
        auto * raw_buf = reinterpret_cast<float *>(scratch.data + 3072);
        auto * exp_buf = reinterpret_cast<float *>(scratch.data + 3584);

        for (int k = 0; k < 4; k++) {
            for (int cb = 0; cb < 6; cb++) {
                const Vector<float> wf = vector::load_unaligned(rw + k * 192 + cb * 32);
                wv_vtcm[k * 6 + cb] = vector::to_float16(wf, wf);
            }
        }

        for (int gr = r0; gr < r1; gr++) {
            const int bi = gr / a.h;
            const int y = gr - bi * a.h;
            const uint8_t * reg_base = src_all + static_cast<size_t>(bi) * a.img_bytes;
            float * reg_row = a.out + (static_cast<size_t>(bi) * rtm::kNumAnchors + a.anchor_off + y * a.w) * 4;

            for (int xq0 = 0; xq0 < rq; xq0 += 8) {
                const int nq = std::min(8, rq - xq0);
                head_reg_dot_chunk(reg_base, a.cb_bytes, y * rq, xq0, nq, wv_vtcm, rb, raw_buf, exp_buf);
                if (nq < 8) {
                    for (int k = 0; k < 4; k++) {
                        for (int p = nq * 4; p < 32; p++) raw_buf[k * 32 + p] = 0.0f;
                    }
                }
                Vector<float> ev[4] = {
                    vector::load(raw_buf + 0) * vlog2e,
                    vector::load(raw_buf + 32) * vlog2e,
                    vector::load(raw_buf + 64) * vlog2e,
                    vector::load(raw_buf + 96) * vlog2e,
                };
                vector::exp2_batch<4>(ev);
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; k++) vector::store(exp_buf + k * 32, ev[k] * vstride);
                for (int p = 0; p < nq * 4; p++) {
                    float * dst = reg_row + (xq0 * 4 + p) * 4;
                    dst[0] = exp_buf[0 + p];
                    dst[1] = exp_buf[32 + p];
                    dst[2] = exp_buf[64 + p];
                    dst[3] = exp_buf[96 + p];
                }
            }
        }
    }
};

using HeadClsOutPipe = schedule::Pipeline<
    HeadOutSingleUses,
    schedule::Chain<schedule::Stage<HeadClsOutStage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneHeadOutUnit>;

using HeadRegOutPipe = schedule::Pipeline<
    HeadOutSingleUses,
    schedule::Chain<schedule::Stage<HeadRegOutStage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneHeadOutUnit>;

struct C3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const NeckHeadValues & v) { return v.c3_ddr; }
};
struct C4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const NeckHeadValues & v) { return v.c4_ddr; }
};
struct C5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const NeckHeadValues & v) { return v.c5_ddr; }
};

struct Red0Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const NeckHeadValues & v) { return static_cast<size_t>(v.batch) * kRed0ImgBytes; }
};
struct Red1Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const NeckHeadValues & v) { return static_cast<size_t>(v.batch) * kRed1ImgBytes; }
};
struct Bu0DownDdr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const NeckHeadValues & v) { return static_cast<size_t>(v.batch) * kBu0DownImgBytes; }
};
struct P3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const NeckHeadValues & v) { return static_cast<size_t>(v.batch) * kP3ImgBytes; }
};
struct P4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const NeckHeadValues & v) { return static_cast<size_t>(v.batch) * kP4ImgBytes; }
};
struct P5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const NeckHeadValues & v) { return static_cast<size_t>(v.batch) * kP5ImgBytes; }
};

constexpr int kTd0MaxB = 4;
struct C5In : FixedTensor<24 * kTd0MaxB * kT5 * kTileBytes> {};
struct Red0Buf : FixedTensor<12 * kTd0MaxB * kT5 * kTileBytes> {};
struct Td0Cat : FixedTensor<24 * kTd0MaxB * kT4 * kTileBytes> {};
struct Td0Main : FixedTensor<6 * kTd0MaxB * kT4 * kTileBytes> {};
struct Td0Short : FixedTensor<6 * kTd0MaxB * kT4 * kTileBytes> {};
struct Td0TmpA : FixedTensor<6 * kTd0MaxB * kT4 * kTileBytes> {};
struct Td0TmpB : FixedTensor<6 * kTd0MaxB * kT4 * kTileBytes> {};
struct Td0CspCat : FixedTensor<12 * kTd0MaxB * kT4 * kTileBytes> {};
struct Td0Out : FixedTensor<12 * kTd0MaxB * kT4 * kTileBytes> {};
struct Red1Buf : FixedTensor<6 * kTd0MaxB * kT4 * kTileBytes> {};
struct DummyCa : FixedTensor<128> {};

constexpr int kTd1MaxB = 2;
struct Red1In : FixedTensor<6 * kTd1MaxB * kT4 * kTileBytes> {};
struct Td1Cat : FixedTensor<12 * kTd1MaxB * kT3 * kTileBytes> {};
struct Td1Main : FixedTensor<3 * kTd1MaxB * kT3 * kTileBytes> {};
struct Td1Short : FixedTensor<3 * kTd1MaxB * kT3 * kTileBytes> {};
struct Td1TmpA : FixedTensor<3 * kTd1MaxB * kT3 * kTileBytes> {};
struct Td1TmpB : FixedTensor<3 * kTd1MaxB * kT3 * kTileBytes> {};
struct Td1CspCat : FixedTensor<6 * kTd1MaxB * kT3 * kTileBytes> {};
struct P3Feat : FixedTensor<6 * kTd1MaxB * kT3 * kTileBytes> {};
struct Bu0Down : FixedTensor<6 * kTd1MaxB * kT4 * kTileBytes> {};

constexpr int kBuMaxB = 5;
struct Bu0Cat : FixedTensor<12 * kBuMaxB * kT4 * kTileBytes> {};
struct Bu0Main : FixedTensor<6 * kBuMaxB * kT4 * kTileBytes> {};
struct Bu0Short : FixedTensor<6 * kBuMaxB * kT4 * kTileBytes> {};
struct Bu0TmpA : FixedTensor<6 * kBuMaxB * kT4 * kTileBytes> {};
struct Bu0TmpB : FixedTensor<6 * kBuMaxB * kT4 * kTileBytes> {};
struct Bu0CspCat : FixedTensor<12 * kBuMaxB * kT4 * kTileBytes> {};
struct P4Feat : FixedTensor<12 * kBuMaxB * kT4 * kTileBytes> {};
struct Bu1Cat : FixedTensor<24 * kBuMaxB * kT5 * kTileBytes> {};
struct Bu1Main : FixedTensor<12 * kBuMaxB * kT5 * kTileBytes> {};
struct Bu1Short : FixedTensor<12 * kBuMaxB * kT5 * kTileBytes> {};
struct Bu1TmpA : FixedTensor<12 * kBuMaxB * kT5 * kTileBytes> {};
struct Bu1TmpB : FixedTensor<12 * kBuMaxB * kT5 * kTileBytes> {};
struct Bu1CspCat : FixedTensor<24 * kBuMaxB * kT5 * kTileBytes> {};
struct P5Feat : FixedTensor<24 * kBuMaxB * kT5 * kTileBytes> {};

constexpr int kHead21MaxB = 5;
struct H5In : FixedTensor<24 * kHead21MaxB * kT5 * kTileBytes> {};
struct H5Out : FixedTensor<6 * kHead21MaxB * kT5 * kTileBytes> {};
struct H5A : FixedTensor<6 * kHead21MaxB * kT5 * kTileBytes> {};
struct H5B : FixedTensor<6 * kHead21MaxB * kT5 * kTileBytes> {};
struct H4In : FixedTensor<12 * kHead21MaxB * kT4 * kTileBytes> {};
struct H4Out : FixedTensor<6 * kHead21MaxB * kT4 * kTileBytes> {};
struct H4A : FixedTensor<6 * kHead21MaxB * kT4 * kTileBytes> {};
struct H4B : FixedTensor<6 * kHead21MaxB * kT4 * kTileBytes> {};

constexpr int kHead0MaxB = 2;
struct H3In : FixedTensor<6 * kHead0MaxB * kT3 * kTileBytes> {};
struct H3Out : FixedTensor<6 * kHead0MaxB * kT3 * kTileBytes> {};
struct H3A : FixedTensor<6 * kHead0MaxB * kT3 * kTileBytes> {};
struct H3B : FixedTensor<6 * kHead0MaxB * kT3 * kTileBytes> {};

struct NeckHeadLayout {
    static constexpr NeckHeadValues planned() {
        NeckHeadValues v{};
        v.batch = rtm::kMaxBatch;
        return v;
    }
    template <class T>
    static constexpr size_t bytes(const NeckHeadValues &, const T *) {
        return T::bytes();
    }
};

using NhScope = BatchChunkScope<NeckHeadValues>;

template <int kLvl, int kH, int kW, int kAnchorOff, int kStrideInt, bool kIsCls>
struct ChunkHeadOutOf {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static HeadOutArgs of(const NhScope & v) {
        return {v.root->head_out,
                kLvl,
                v.batch,
                kH,
                kW,
                kAnchorOff,
                static_cast<float>(kStrideInt),
                static_cast<size_t>(v.batch * kT) * kTileBytes,
                static_cast<size_t>(kT) * kTileBytes,
                kIsCls ? (v.root->cls_out + static_cast<size_t>(v.b0) * rtm::kNumAnchors)
                       : (v.root->reg_out + static_cast<size_t>(v.b0) * rtm::kNumAnchors * 4)};
    }
};

using Bu0PrepSeq = schedule::Sequence<schedule::Serial<DeclareTensors<NhScope, Bu0Cat>>,
                                      schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kDestination, true>,
                                                      ChunkDmaOf<NhScope, 6, kT4, 0>, Bu0DownDdr, Bu0Cat>,
                                      schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kDestination, true>,
                                                      ChunkDmaOf<NhScope, 6, kT4, 6>, Red1Ddr, Bu0Cat>>;

using Bu1PrepSeq = schedule::Sequence<
    schedule::Serial<DeclareTensors<NhScope, Bu1Cat>>,
    schedule::Bound<Conv3x3Pipe<kW4, 2, 12, 12, 0, kConv3x3TU<12>, kFastSilu, PadMode::kQuad128, 1, 1, true>,
                    Conv3x3Of<NhScope, 69, kH4, kW4, 2>, P4Feat, Bu1Cat>,
    schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kDestination, true>, ChunkDmaOf<NhScope, 12, kT5, 12>,
                    Red0Ddr, Bu1Cat>>;

using NeckHeadSequence = schedule::Sequence<
    schedule::Serial<DeclareTensors<NeckHeadValues, Red0Ddr, Red1Ddr>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, kTd0MaxB>,
        schedule::With<
            BatchChunkOf<NeckHeadValues, kTd0MaxB>,
            schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kBoth>, ChunkDmaOf<NhScope, 24, kT5>, C5Ddr, C5In>,
            schedule::Bound<Conv1x1Pipe<24, 12, kFastSilu>, Conv1x1Of<NhScope, 45, kT5>, C5In, Red0Buf>,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<NhScope, 12, kT5>,
                            Red0Buf, Red0Ddr>,
            schedule::Bound<Upsample2xPipe<kH5, kW5, 12>, Upsample2xOf<NhScope, kH5, kW5, 0>, Red0Buf, Td0Cat>,
            schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kBoth, true>, ChunkDmaOf<NhScope, 12, kT4, 12>, C4Ddr,
                            Td0Cat>,
            typename CspLayerBuilder<NhScope, kH4, kW4, 24, 6, 12, 2, false, false, kTd0MaxB, 46, 12, 0, 0, Td0Cat,
                                     Td0Short, Td0Main, Td0TmpA, Td0TmpB, Td0CspCat, DummyCa, Td0Out, kFastSilu>::Seq,
            schedule::Bound<Conv1x1Pipe<12, 6, kFastSilu>, Conv1x1Of<NhScope, 53, kT4>, Td0Out, Red1Buf>,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<NhScope, 6, kT4>, Red1Buf,
                            Red1Ddr>>>,
    schedule::Serial<DeclareTensors<NeckHeadValues, P3Ddr, Bu0DownDdr>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, kTd1MaxB>,
        schedule::With<
            BatchChunkOf<NeckHeadValues, kTd1MaxB>,
            schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<NhScope, 6, kT4>, Red1Ddr, Red1In>,
            schedule::Bound<Upsample2xPipe<kH4, kW4, 6>, Upsample2xOf<NhScope, kH4, kW4, 0>, Red1In, Td1Cat>,
            schedule::Bound<DmaLoadPlanesPipe<runtime::DmaBypass::kBoth, true>, ChunkDmaOf<NhScope, 6, kT3, 6>, C3Ddr,
                            Td1Cat>,
            typename CspLayerBuilder<NhScope, kH3, kW3, 12, 3, 6, 2, false, false, kTd1MaxB, 54, 14, 0, 0, Td1Cat,
                                     Td1Short, Td1Main, Td1TmpA, Td1TmpB, Td1CspCat, DummyCa, P3Feat, kFastSilu>::Seq,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<NhScope, 6, kT3>, P3Feat,
                            P3Ddr>,
            Conv3x3SiluSeq<NhScope, 61, kH3, kW3, 2, 6, 6, P3Feat, Bu0Down, kConv3x3TU<6>, kFastSilu>,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<NhScope, 6, kT4>, Bu0Down,
                            Bu0DownDdr>>>,
    schedule::Serial<DeclareTensors<NeckHeadValues, P4Ddr, P5Ddr>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, kBuMaxB>,
        schedule::With<
            BatchChunkOf<NeckHeadValues, kBuMaxB>, Bu0PrepSeq,
            typename CspLayerBuilder<NhScope, kH4, kW4, 12, 6, 12, 2, false, false, kBuMaxB, 62, 16, 0, 0, Bu0Cat,
                                     Bu0Short, Bu0Main, Bu0TmpA, Bu0TmpB, Bu0CspCat, DummyCa, P4Feat, kFastSilu>::Seq,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<NhScope, 12, kT4>, P4Feat,
                            P4Ddr>,
            Bu1PrepSeq,
            typename CspLayerBuilder<NhScope, kH5, kW5, 24, 12, 24, 2, false, false, kBuMaxB, 70, 18, 0, 0, Bu1Cat,
                                     Bu1Short, Bu1Main, Bu1TmpA, Bu1TmpB, Bu1CspCat, DummyCa, P5Feat, kFastSilu>::Seq,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<NhScope, 24, kT5>, P5Feat,
                            P5Ddr>>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, kHead21MaxB>,
        schedule::With<BatchChunkOf<NeckHeadValues, kHead21MaxB>,
                       schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<NhScope, 24, kT5>, P5Ddr, H5In>,
                       Conv3x3SiluSeq<NhScope, 79, kH5, kW5, 1, 24, 6, H5In, H5Out, kConv3x3TU<24>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 84, kH5, kW5, 1, 6, 6, H5Out, H5A, kConv3x3TU<6>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 85, kH5, kW5, 1, 6, 6, H5A, H5B, kConv3x3TU<6>, ActMode::kPc>,
                       schedule::Bound<HeadClsOutPipe, ChunkHeadOutOf<2, kH5, kW5, 8000, 32, true>, H5B>,
                       Conv3x3SiluSeq<NhScope, 90, kH5, kW5, 1, 6, 6, H5Out, H5A, kConv3x3TU<6>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 91, kH5, kW5, 1, 6, 6, H5A, H5B, kConv3x3TU<6>, ActMode::kPc>,
                       schedule::Bound<HeadRegOutPipe, ChunkHeadOutOf<2, kH5, kW5, 8000, 32, false>, H5B>,
                       schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<NhScope, 12, kT4>, P4Ddr, H4In>,
                       Conv3x3SiluSeq<NhScope, 78, kH4, kW4, 1, 12, 6, H4In, H4Out, kConv3x3TU<12>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 82, kH4, kW4, 1, 6, 6, H4Out, H4A, kConv3x3TU<6>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 83, kH4, kW4, 1, 6, 6, H4A, H4B, kConv3x3TU<6>, ActMode::kPc>,
                       schedule::Bound<HeadClsOutPipe, ChunkHeadOutOf<1, kH4, kW4, 6400, 16, true>, H4B>,
                       Conv3x3SiluSeq<NhScope, 88, kH4, kW4, 1, 6, 6, H4Out, H4A, kConv3x3TU<6>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 89, kH4, kW4, 1, 6, 6, H4A, H4B, kConv3x3TU<6>, ActMode::kPc>,
                       schedule::Bound<HeadRegOutPipe, ChunkHeadOutOf<1, kH4, kW4, 6400, 16, false>, H4B>>>,
    schedule::Repeat<
        BatchChunkCount<NeckHeadValues, kHead0MaxB>,
        schedule::With<BatchChunkOf<NeckHeadValues, kHead0MaxB>,
                       schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<NhScope, 6, kT3>, P3Ddr, H3In>,
                       Conv3x3SiluSeq<NhScope, 77, kH3, kW3, 1, 6, 6, H3In, H3Out, kConv3x3TU<6>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 80, kH3, kW3, 1, 6, 6, H3Out, H3A, kConv3x3TU<6>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 81, kH3, kW3, 1, 6, 6, H3A, H3B, kConv3x3TU<6>, ActMode::kPc>,
                       schedule::Bound<HeadClsOutPipe, ChunkHeadOutOf<0, kH3, kW3, 0, 8, true>, H3B>,
                       Conv3x3SiluSeq<NhScope, 86, kH3, kW3, 1, 6, 6, H3Out, H3A, kConv3x3TU<6>, ActMode::kPc>,
                       Conv3x3SiluSeq<NhScope, 87, kH3, kW3, 1, 6, 6, H3A, H3B, kConv3x3TU<6>, ActMode::kPc>,
                       schedule::Bound<HeadRegOutPipe, ChunkHeadOutOf<0, kH3, kW3, 0, 8, false>, H3B>>>>;

using NeckHeadGraph = schedule::Graph<NeckHeadValues, NeckHeadLayout, NeckHeadSequence>;

}

runtime::Status run_neck_head(const schedule::GraphUse & use, const NeckHeadValues & a) {
    return NeckHeadGraph::run(use, a);
}

}
