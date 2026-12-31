#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/modules/cspnext/graphs.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/rtmdet/rtmdet.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::rtmdet {
namespace {

using namespace cspnext;
namespace rtm = protocol::rtmdet;
namespace cproto = protocol::cspnext;
namespace hop = rtm::head_out_part;

constexpr int kH0 = 640, kW0 = 640;
constexpr int kH1 = 320, kW1 = 320;
constexpr int kH2 = 160, kW2 = 160;
constexpr int kH3 = 80, kW3 = 80;
constexpr int kH4 = 40, kW4 = 40;
constexpr int kH5 = 20, kW5 = 20;

constexpr int kT2 = tiles_for_hw(kH2, kW2);  // 400
constexpr int kT3 = tiles_for_hw(kH3, kW3);  // 100
constexpr int kT4 = tiles_for_hw(kH4, kW4);  // 25
constexpr int kT5 = tiles_for_hw(kH5, kW5);  // 7

constexpr size_t kS2InImgB = 6 * kT3 * kTileB;    // 1,228,800 B (80x80 x 192)
constexpr size_t kC3ImgB = 6 * kT3 * kTileB;      // 1,228,800 B
constexpr size_t kS3InImgB = 12 * kT4 * kTileB;   //   614,400 B (40x40 x 384)
constexpr size_t kC4ImgB = 12 * kT4 * kTileB;     //   614,400 B
constexpr size_t kC5ImgB = 24 * kT5 * kTileB;     //   344,064 B (20x20 x 768)
constexpr size_t kRed0ImgB = 12 * kT5 * kTileB;   //   172,032 B
constexpr size_t kRed1ImgB = 6 * kT4 * kTileB;    //   307,200 B
constexpr size_t kBu0DownImgB = 6 * kT4 * kTileB; //   307,200 B
constexpr size_t kP3ImgB = 6 * kT3 * kTileB;      // 1,228,800 B
constexpr size_t kP4ImgB = 12 * kT4 * kTileB;     //   614,400 B

struct HeadOutRef {
    const float * cls_w;   // [3][192]
    const float * cls_b;   // [3]
    const float * reg_w;   // [3][4][192]
    const float * reg_b;   // [3][4]
    const float * in_q;    // unused at runtime
};

struct LoadedModel {
    ConvRef convs[rtm::kSatConvs];
    DwRef dws[rtm::kDwConvs];
    AddRef adds[rtm::kResAdds];
    CaRef cas[rtm::kChannelAttns];
    HeadOutRef head_out;
};

runtime::Status load_model(const runtime::Session & session, const int32_t * refs, LoadedModel * m) {
    const int32_t * at = refs;
    for (int i = 0; i < rtm::kSatConvs; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->convs[i] = conv_ref(*lw);
        at += protocol::blob_references(cproto::sat_conv_part::kCount);
    }
    for (int i = 0; i < rtm::kDwConvs; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->dws[i] = dw_ref(*lw);
        at += protocol::blob_references(cproto::dw5x5_part::kCount);
    }
    for (int i = 0; i < rtm::kResAdds; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->adds[i] = add_ref(*lw);
        at += protocol::blob_references(cproto::add_part::kCount);
    }
    for (int i = 0; i < rtm::kChannelAttns; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->cas[i] = ca_ref(*lw);
        at += protocol::blob_references(cproto::ca_part::kCount);
    }
    const auto ho = layer_in_model(session, at);
    if (!ho) return std::unexpected(ho.error());
    m->head_out = {ho->part<float>(hop::kClsWeights), ho->part<float>(hop::kClsBias), ho->part<float>(hop::kRegWeights),
                   ho->part<float>(hop::kRegBias), ho->part<float>(hop::kInQ)};
    return {};
}

struct Workspace {
    int capacity = 0;
    AlignedBuf s2_in;
    AlignedBuf c3;
    AlignedBuf s3_in;
    AlignedBuf c4;
    AlignedBuf c5;
    AlignedBuf red0;
    AlignedBuf red1;
    AlignedBuf bu0_down;
    AlignedBuf p3;
    AlignedBuf p4;

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const int cap = (batch < 5) ? 5 : batch;
        s2_in = alloc_aligned(static_cast<size_t>(cap) * kS2InImgB);
        c3 = alloc_aligned(static_cast<size_t>(cap) * kC3ImgB);
        s3_in = alloc_aligned(static_cast<size_t>(cap) * kS3InImgB);
        c4 = alloc_aligned(static_cast<size_t>(cap) * kC4ImgB);
        c5 = alloc_aligned(static_cast<size_t>(cap) * kC5ImgB);
        red0 = alloc_aligned(static_cast<size_t>(cap) * kRed0ImgB);
        red1 = alloc_aligned(static_cast<size_t>(cap) * kRed1ImgB);
        bu0_down = alloc_aligned(static_cast<size_t>(cap) * kBu0DownImgB);
        p3 = alloc_aligned(static_cast<size_t>(cap) * kP3ImgB);
        p4 = alloc_aligned(static_cast<size_t>(cap) * kP4ImgB);
        if (!s2_in || !c3 || !s3_in || !c4 || !c5 || !red0 || !red1 || !bu0_down || !p3 || !p4) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        runtime::flush_data_cache();
        capacity = cap;
        return {};
    }
};

// ===========================================================================
// Ultra-Fast HVX FP16-Dot + Vectorized exp2 Detection Head Output Stages
// ===========================================================================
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

// Fold lanes 0..15 -> lane 0 AND lanes 16..31 -> lane 16 in 4 shifts + 4 adds across kN vectors simultaneously!
template <int kN>
[[gnu::always_inline]] inline void sum_halves_batch_f32(Vector<float> v[kN]) {
    for (int shift : {32, 16, 8, 4}) {
#pragma clang loop unroll(full)
        for (int k = 0; k < kN; k++) v[k] = v[k] + vector::rotate_right_bytes(v[k], shift);
    }
}

struct HeadClsScratch : schedule::Staging<float, 32> {};
struct HeadRegScratch : schedule::Staging<uint8_t, 4096> {};  // wv[4][6] FP16 (3072B) + raw[4][32] + exp[4][32] in VTCM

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
                    const Vector<uint8_t> raw =
                        vector::vectors(cls_base + static_cast<size_t>(cb) * a.cb_bytes)[qidx];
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
        // Unpack each cb ONCE and dot-accumulate into all 4 reg outputs (12 live HVX regs -> 0 spills!).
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

        auto * wv_vtcm = reinterpret_cast<Vector<_Float16> *>(scratch.data);       // [4][6] = 3072 B
        auto * raw_buf = reinterpret_cast<float *>(scratch.data + 3072);           // [4][32] = 512 B
        auto * exp_buf = reinterpret_cast<float *>(scratch.data + 3584);           // [4][32] = 512 B

        // Pre-convert all 24 reg weight vectors ONCE into VTCM (zero per-quad DDR reloads, zero spills!).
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

// ===========================================================================
// GRAPH 1: Phase1 (Batched Repeat of Row-Level Streamed Stem + Stage 1 + Stage 2.0 -> s2_in DDR)
// ===========================================================================
struct P1Values {
    int batch = 1;
    const uint8_t * images = nullptr;
    uint8_t * s2_in_ddr = nullptr;
    ConvRef convs[rtm::kSatConvs]{};
    DwRef dws[rtm::kDwConvs]{};
    AddRef adds[rtm::kResAdds]{};
    CaRef cas[rtm::kChannelAttns]{};
};

// Resident VTCM stream for Stem0 + Stem1 + Stem2 + Stage1.0 weights (~128 KiB total -> DMA'd ONCE for whole batch!).
inline constexpr auto kP1StemLayout = make_stream_layout<4>({{
    {0, 1 * cnn::packed_weight_column_bytes<1>(), 1 * kBiasB},
    {1, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasB},
    {2, 2 * cnn::packed_weight_column_bytes<9>(), 2 * kBiasB},
    {3, 3 * cnn::packed_weight_column_bytes<18>(), 3 * kBiasB},
}});

struct P1StemStream : ResidentConvStream<P1Values, 4, kP1StemLayout> {};

struct P1StemFeed {
    static schedule::StreamFeed<P1StemStream> of(const P1Values & v) { return {&v, 1}; }
};

struct P1BatchCount {
    static constexpr int count(const P1Values & v) { return v.batch; }
};

struct P1ImgScope {
    int batch = 1;  // always 1 per image inside Stage 1
    const uint8_t * image = nullptr;
    uint8_t * s2_in_ddr = nullptr;
    const ConvRef * convs = nullptr;
    const DwRef * dws = nullptr;
    const AddRef * adds = nullptr;
    const CaRef * cas = nullptr;
};

struct P1ImgOf {
    static P1ImgScope of(const P1Values & v, int bi) {
        return {1,
                v.images + static_cast<size_t>(bi) * rtm::kImageBytes,
                v.s2_in_ddr + static_cast<size_t>(bi) * kS2InImgB,
                v.convs,
                v.dws,
                v.adds,
                v.cas};
    }
};

// 4-row units at 320x320 (4 rows * 80 quads = 20 tiles exact!):
// Max strip halo heights: h0<=69 -> 18*20=360 tiles, h1<=67 -> 17*20=340 tiles, h2<=65 -> 17*20=340 tiles.
struct P1RgbStrip : FixedTensor<cnn::round_up_tile(140 * kW0 * 3 + 128)> {};  // 270 KiB (UDMA RGB strip + 128B guard)
struct P1Stem0Buf : FixedTensor<360 * kTileB> {};                             // 720 KiB (1 cb)
struct P1Stem1Buf : FixedTensor<340 * kTileB> {};                             // 680 KiB (1 cb)
struct P1Stem2Buf : FixedTensor<2 * 340 * kTileB> {};                         // 1.36 MiB (2 cb)
struct P1S1Buf : FixedTensor<3 * kT2 * kTileB> {};                            // 2.40 MiB (3 cb)
struct P1S1Main : FixedTensor<2 * kT2 * kTileB> {};                           // 1.60 MiB
struct P1S1Short : FixedTensor<2 * kT2 * kTileB> {};                          // 1.60 MiB
struct P1S1TmpA : FixedTensor<2 * kT2 * kTileB> {};                           // 1.60 MiB
struct P1S1TmpB : FixedTensor<2 * kT2 * kTileB> {};                           // 1.60 MiB
struct P1S1Cat : FixedTensor<4 * kT2 * kTileB> {};                            // 3.20 MiB
struct P1S1CaTmp : FixedTensor<128 * sizeof(float)> {};                       // 512 B
struct P1S1Out : FixedTensor<3 * kT2 * kTileB> {};                            // 2.40 MiB
struct P1S2In : FixedTensor<6 * kT3 * kTileB> {};                             // 1.20 MiB

struct P1StripScope {
    const P1ImgScope * img;
    int s;
    int y_rgb_lo, h_rgb;
    int y0_lo, h0;
    int y1_lo, h1;
    int y2_lo, h2;
};

struct P1StripCount {
    static constexpr int count(const P1ImgScope &) { return 5; }
};

struct P1StripOf {
    static constexpr P1StripScope of(const P1ImgScope & a, int s) {
        const int y2_lo = std::max(0, 64 * s - 1);
        const int y2_hi = std::min(kH1, 64 * s + 64);
        const int y1_lo = std::max(0, y2_lo - 1);
        const int y1_hi = std::min(kH1, y2_hi + 1);
        const int y0_lo = std::max(0, y1_lo - 1);
        const int y0_hi = std::min(kH1, y1_hi + 1);
        const int y_rgb_lo = std::max(0, 2 * y0_lo - 1);
        const int y_rgb_hi = std::min(kH0, 2 * (y0_hi - 1) + 2);
        return {&a, s, y_rgb_lo, y_rgb_hi - y_rgb_lo, y0_lo, y0_hi - y0_lo, y1_lo, y1_hi - y1_lo, y2_lo, y2_hi - y2_lo};
    }
};

struct P1RgbDmaOf {
    static DmaRgbStripArgs of(const P1StripScope & v) {
        return {v.img->image, v.y_rgb_lo, v.h_rgb, static_cast<size_t>(kW0) * 3};
    }
};

constexpr SiluMode kFastSilu = SiluMode::kG16U7;

struct P1Stem0Of {
    static RowStem0Args of(const P1StripScope & v) {
        return {v.y_rgb_lo,
                v.y0_lo,
                v.h0,
                360 * kTileB,
                kP1StemLayout.off[0].w_off,
                kP1StemLayout.off[0].bias_off,
                124,
                116,
                104,
                v.img->convs[0].aux};
    }
};

struct P1Stem1Of {
    static RowStemMidArgs of(const P1StripScope & v) {
        return {v.img->convs[1].pad_codes,
                v.h1,
                v.y1_lo - v.y0_lo,
                v.h0,
                340 * kTileB,
                kP1StemLayout.off[1].w_off,
                kP1StemLayout.off[1].bias_off,
                v.img->convs[1].aux};
    }
};

struct P1Stem2Of {
    static RowStemMidArgs of(const P1StripScope & v) {
        return {v.img->convs[2].pad_codes,
                v.h2,
                v.y2_lo - v.y1_lo,
                v.h1,
                340 * kTileB,
                kP1StemLayout.off[2].w_off,
                kP1StemLayout.off[2].bias_off,
                v.img->convs[2].aux};
    }
};

struct P1Stage10Of {
    static Conv3x3Args of(const P1StripScope & v) {
        return {v.img->convs[3],
                1,
                32,
                64 * v.s - v.y2_lo,
                v.h2,
                340 * kTileB,
                static_cast<size_t>(kT2) * kTileB,
                340 * kTileB,
                static_cast<size_t>(kT2) * kTileB,
                0,
                0,
                static_cast<size_t>(v.s) * 80,
                kP1StemLayout.off[3].w_off,
                kP1StemLayout.off[3].bias_off};
    }
};

struct P1StoreS2InOf {
    static DmaPlanesArgs of(const P1ImgScope & v) {
        return {v.s2_in_ddr, 1, 6, static_cast<size_t>(kT3) * kTileB, static_cast<size_t>(kT3) * kTileB, 0, false};
    }
};

struct P1Stem0SiluOf {
    static SiluInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[0].aux, v.h0 * quads_per_row(kW1), 360 * kTileB, 0, 0};
    }
};

struct P1Stem1SiluOf {
    static SiluInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[1].aux, v.h1 * quads_per_row(kW1), 340 * kTileB, 0, 0};
    }
};

struct P1Stem2SiluOf {
    static SiluInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[2].aux, v.h2 * quads_per_row(kW1), 340 * kTileB, 0, 0};
    }
};

using P1ImgSeq = schedule::Sequence<
    schedule::Serial<DeclareTensors<P1ImgScope, P1S1Buf>>,
    schedule::Repeat<
        P1StripCount,
        schedule::With<
            P1StripOf,
            schedule::Bound<DmaRgbStripPipe, P1RgbDmaOf, P1RgbStrip>,
            schedule::Bound<RowStem0Pipe<kH0, kW0, 1, 4, 20, P1StemStream>, P1Stem0Of, P1RgbStrip, P1Stem0Buf>,
            schedule::Bound<SiluInplacePipe<1, 0, kFastSilu>, P1Stem0SiluOf, P1Stem0Buf>,
            schedule::Bound<RowStemMidPipe<kW1, 1, 4, 20, P1StemStream>, P1Stem1Of, P1Stem0Buf, P1Stem1Buf>,
            schedule::Bound<SiluInplacePipe<1, 0, kFastSilu>, P1Stem1SiluOf, P1Stem1Buf>,
            schedule::Bound<RowStemMidPipe<kW1, 2, 4, 20, P1StemStream>, P1Stem2Of, P1Stem1Buf, P1Stem2Buf>,
            schedule::Bound<SiluInplacePipe<2, 0, kFastSilu>, P1Stem2SiluOf, P1Stem2Buf>,
            schedule::Bound<StreamedConv3x3SiluUpdPipe<kW1, 2, 2, 3, P1StemStream, 0, kConv3x3TU<2>, kFastSilu>,
                            P1Stage10Of, P1Stem2Buf, P1S1Buf>>>,
    // Stage 1 CSPLayer (160x160, 3 cb -> mid 2 cb -> 2 blocks -> CA 4 cb -> out 3 cb)
    typename CspLayerBuilder<P1ImgScope, kH2, kW2, 3, 2, 3, 2, true, true, 1, 4, 0, 0, 0,
                             P1S1Buf, P1S1Short, P1S1Main, P1S1TmpA, P1S1TmpB, P1S1Cat, P1S1CaTmp, P1S1Out,
                             kFastSilu>::Seq,
    // Stage 2.0 (s2: 160x160 3 cb -> 80x80 6 cb) + Overlapped vlut32 SiLU -> UDMA store to s2_in_ddr
    Conv3x3SiluSeq<P1ImgScope, 11, kH2, kW2, 2, 3, 6, P1S1Out, P1S2In, kConv3x3TU<3>, kFastSilu>,
    schedule::Bound<DmaStorePlanesPipe, P1StoreS2InOf, P1S2In>>;

using P1Seq = schedule::Sequence<
    schedule::Start<P1StemStream, P1StemFeed>,
    schedule::Repeat<P1BatchCount, schedule::With<P1ImgOf, P1ImgSeq>>>;

struct P1Layout : StaticLayout<P1Values> {};
using Phase1Graph = schedule::Graph<P1Values, P1Layout, P1Seq>;

// ===========================================================================
// Shared Runtime-Batch Values for Stage 2, Stage 3+4, PAFPN, and Head Graphs
// ===========================================================================
struct BatchValues {
    int batch = 1;
    uint8_t * s2_in_ddr = nullptr;
    uint8_t * c3_ddr = nullptr;
    uint8_t * s3_in_ddr = nullptr;
    uint8_t * c4_ddr = nullptr;
    uint8_t * c5_ddr = nullptr;
    uint8_t * red0_ddr = nullptr;
    uint8_t * red1_ddr = nullptr;
    uint8_t * bu0_down_ddr = nullptr;
    uint8_t * p3_ddr = nullptr;
    uint8_t * p4_ddr = nullptr;
    float * cls_out = nullptr;
    float * reg_out = nullptr;
    ConvRef convs[rtm::kSatConvs]{};
    DwRef dws[rtm::kDwConvs]{};
    AddRef adds[rtm::kResAdds]{};
    CaRef cas[rtm::kChannelAttns]{};
    HeadOutRef head_out{};
};

template <uint8_t * BatchValues::* Ptr, int kCb, int kT, bool kToVtcm, int kVtcmCbOffPlanes = 0>
struct BatchDmaOf {
    static DmaPlanesArgs of(const BatchValues & v) {
        const size_t vtcm_cb = static_cast<size_t>(v.batch * kT) * kTileB;
        return {v.*Ptr,
                v.batch,
                kCb,
                static_cast<size_t>(kT) * kTileB,
                vtcm_cb,
                static_cast<size_t>(kVtcmCbOffPlanes) * vtcm_cb,
                kToVtcm};
    }
};

// ===========================================================================
// GRAPH 2: Stage2Graph (kMaxB=3, 80x80 CSPLayer -> c3_ddr + Stage 3.0 -> s3_in_ddr)
// ===========================================================================
struct Stage2Def {
    static constexpr int kMaxB = 3;
    using V = BatchValues;

    struct S2In : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct S2Main : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct S2Short : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct S2TmpA : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct S2TmpB : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct S2Cat : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct S2CaTmp : FixedTensor<kMaxB * 192 * sizeof(float)> {};
    struct C3Buf : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct S3In : FixedTensor<12 * kMaxB * kT4 * kTileB> {};

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::s2_in_ddr, 6, kT3, true>, S2In>,
        typename CspLayerBuilder<V, kH3, kW3, 6, 3, 6, 4, true, true, kMaxB, 12, 2, 2, 1,
                                 S2In, S2Short, S2Main, S2TmpA, S2TmpB, S2Cat, S2CaTmp, C3Buf, kFastSilu>::Seq,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::c3_ddr, 6, kT3, false>, C3Buf>,
        Conv3x3SiluSeq<V, 23, kH3, kW3, 2, 6, 12, C3Buf, S3In, 1, kFastSilu>,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::s3_in_ddr, 12, kT4, false>, S3In>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

// ===========================================================================
// GRAPH 3: Stage34Graph (kMaxB=5 -> B=1..5 IN ONE SINGLE PASS! ~15 MiB weights!)
// ===========================================================================
struct Stage34Def {
    static constexpr int kMaxB = 5;
    using V = BatchValues;

    struct S3In : FixedTensor<12 * kMaxB * kT4 * kTileB> {};
    struct S3Main : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct S3Short : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct S3TmpA : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct S3TmpB : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct S3Cat : FixedTensor<12 * kMaxB * kT4 * kTileB> {};
    struct S3CaTmp : FixedTensor<kMaxB * 384 * sizeof(float)> {};
    struct C4Buf : FixedTensor<12 * kMaxB * kT4 * kTileB> {};

    struct S4In : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct SppMid : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct SppCat : FixedTensor<48 * kMaxB * kT5 * kTileB> {};
    struct S4SppOut : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct S4Main : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct S4Short : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct S4TmpA : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct S4TmpB : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct S4Cat : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct S4CaTmp : FixedTensor<kMaxB * 768 * sizeof(float)> {};
    struct C5Buf : FixedTensor<24 * kMaxB * kT5 * kTileB> {};

    using Stage40Seq = schedule::Sequence<
        schedule::Serial<DeclareTensors<V, S4In>>,
        schedule::Bound<Conv3x3SiluUpdPipe<kW4, 2, 12, 12, 0, kConv3x3TU<12>, SiluMode::kPc>,
                        Conv3x3Of<V, 35, kH4, kW4, 2>, C4Buf, S4In>,
        schedule::Bound<Conv3x3SiluUpdPipe<kW4, 2, 12, 12, 12, kConv3x3TU<12>, SiluMode::kPc>,
                        Conv3x3Of<V, 35, kH4, kW4, 2>, C4Buf, S4In>>;

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::s3_in_ddr, 12, kT4, true>, S3In>,
        typename CspLayerBuilder<V, kH4, kW4, 12, 6, 12, 4, true, true, kMaxB, 24, 6, 6, 2,
                                 S3In, S3Short, S3Main, S3TmpA, S3TmpB, S3Cat, S3CaTmp, C4Buf, kFastSilu>::Seq,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::c4_ddr, 12, kT4, false>, C4Buf>,
        Stage40Seq,
        typename SppBottleneckBuilder<V, kH5, kW5, 24, 36, S4In, SppMid, SppCat, S4SppOut, SiluMode::kPc>::Seq,
        typename CspLayerBuilder<V, kH5, kW5, 24, 12, 24, 2, false, true, kMaxB, 38, 10, 0, 3,
                                 S4SppOut, S4Short, S4Main, S4TmpA, S4TmpB, S4Cat, S4CaTmp, C5Buf, SiluMode::kPc>::Seq,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::c5_ddr, 24, kT5, false>, C5Buf>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

// ===========================================================================
// GRAPH 4: PafpnTd0Graph (kMaxB=4: Red0 + Td0 40x40 + Red1 -> red0_ddr, red1_ddr)
// ===========================================================================
struct PafpnTd0Def {
    static constexpr int kMaxB = 4;
    using V = BatchValues;

    struct C5In : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct Red0Buf : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct Td0Cat : FixedTensor<24 * kMaxB * kT4 * kTileB> {};
    struct Td0Main : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Td0Short : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Td0TmpA : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Td0TmpB : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Td0CspCat : FixedTensor<12 * kMaxB * kT4 * kTileB> {};
    struct Td0Out : FixedTensor<12 * kMaxB * kT4 * kTileB> {};
    struct Red1Buf : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct DummyCa : FixedTensor<128> {};

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::c5_ddr, 24, kT5, true>, C5In>,
        schedule::Bound<Conv1x1SiluPipe<24, 12, kFastSilu>, Conv1x1Of<V, 45, kT5>, C5In, Red0Buf>,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::red0_ddr, 12, kT5, false>, Red0Buf>,
        schedule::Bound<Upsample2xPipe<kH5, kW5, 12>, Upsample2xOf<V, kH5, kW5, 0>, Red0Buf, Td0Cat>,
        schedule::Bound<DmaLoadPlanesUpdPipe, BatchDmaOf<&V::c4_ddr, 12, kT4, true, 12>, Td0Cat>,
        typename CspLayerBuilder<V, kH4, kW4, 24, 6, 12, 2, false, false, kMaxB, 46, 12, 0, 0,
                                 Td0Cat, Td0Short, Td0Main, Td0TmpA, Td0TmpB, Td0CspCat, DummyCa, Td0Out,
                                 kFastSilu>::Seq,
        schedule::Bound<Conv1x1SiluPipe<12, 6, kFastSilu>, Conv1x1Of<V, 53, kT4>, Td0Out, Red1Buf>,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::red1_ddr, 6, kT4, false>, Red1Buf>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

// ===========================================================================
// GRAPH 5: PafpnTd1Graph (kMaxB=2: Td1 80x80 -> p3_ddr + bu0_down -> bu0_down_ddr)
// ===========================================================================
struct PafpnTd1Def {
    static constexpr int kMaxB = 2;
    using V = BatchValues;

    struct Red1In : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Td1Cat : FixedTensor<12 * kMaxB * kT3 * kTileB> {};
    struct Td1Main : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct Td1Short : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct Td1TmpA : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct Td1TmpB : FixedTensor<3 * kMaxB * kT3 * kTileB> {};
    struct Td1CspCat : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct P3Feat : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct Bu0Down : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct DummyCa : FixedTensor<128> {};

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::red1_ddr, 6, kT4, true>, Red1In>,
        schedule::Bound<Upsample2xPipe<kH4, kW4, 6>, Upsample2xOf<V, kH4, kW4, 0>, Red1In, Td1Cat>,
        schedule::Bound<DmaLoadPlanesUpdPipe, BatchDmaOf<&V::c3_ddr, 6, kT3, true, 6>, Td1Cat>,
        typename CspLayerBuilder<V, kH3, kW3, 12, 3, 6, 2, false, false, kMaxB, 54, 14, 0, 0,
                                 Td1Cat, Td1Short, Td1Main, Td1TmpA, Td1TmpB, Td1CspCat, DummyCa, P3Feat,
                                 kFastSilu>::Seq,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::p3_ddr, 6, kT3, false>, P3Feat>,
        Conv3x3SiluSeq<V, 61, kH3, kW3, 2, 6, 6, P3Feat, Bu0Down, kConv3x3TU<6>, kFastSilu>,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::bu0_down_ddr, 6, kT4, false>, Bu0Down>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

// ===========================================================================
// GRAPH 6: PafpnBuGraph (kMaxB=5 -> B=1..5 IN ONE SINGLE PASS! Bu0 40x40 + Bu1 20x20)
// ===========================================================================
struct PafpnBuDef {
    static constexpr int kMaxB = 5;
    using V = BatchValues;

    struct Bu0Cat : FixedTensor<12 * kMaxB * kT4 * kTileB> {};
    struct Bu0Main : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Bu0Short : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Bu0TmpA : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Bu0TmpB : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct Bu0CspCat : FixedTensor<12 * kMaxB * kT4 * kTileB> {};
    struct P4Feat : FixedTensor<12 * kMaxB * kT4 * kTileB> {};

    struct Bu1Cat : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct Bu1Main : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct Bu1Short : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct Bu1TmpA : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct Bu1TmpB : FixedTensor<12 * kMaxB * kT5 * kTileB> {};
    struct Bu1CspCat : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct P5Feat : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct DummyCa : FixedTensor<128> {};

    using Bu0PrepSeq = schedule::Sequence<
        schedule::Serial<DeclareTensors<V, Bu0Cat>>,
        schedule::Bound<DmaLoadPlanesUpdPipe, BatchDmaOf<&V::bu0_down_ddr, 6, kT4, true, 0>, Bu0Cat>,
        schedule::Bound<DmaLoadPlanesUpdPipe, BatchDmaOf<&V::red1_ddr, 6, kT4, true, 6>, Bu0Cat>>;

    using Bu1PrepSeq = schedule::Sequence<
        schedule::Serial<DeclareTensors<V, Bu1Cat>>,
        schedule::Bound<Conv3x3SiluUpdPipe<kW4, 2, 12, 12, 0, kConv3x3TU<12>, kFastSilu>, Conv3x3Of<V, 69, kH4, kW4, 2>,
                        P4Feat, Bu1Cat>,
        schedule::Bound<DmaLoadPlanesUpdPipe, BatchDmaOf<&V::red0_ddr, 12, kT5, true, 12>, Bu1Cat>>;

    using Seq = schedule::Sequence<
        Bu0PrepSeq,
        typename CspLayerBuilder<V, kH4, kW4, 12, 6, 12, 2, false, false, kMaxB, 62, 16, 0, 0,
                                 Bu0Cat, Bu0Short, Bu0Main, Bu0TmpA, Bu0TmpB, Bu0CspCat, DummyCa, P4Feat,
                                 kFastSilu>::Seq,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::p4_ddr, 12, kT4, false>, P4Feat>,
        Bu1PrepSeq,
        typename CspLayerBuilder<V, kH5, kW5, 24, 12, 24, 2, false, false, kMaxB, 70, 18, 0, 0,
                                 Bu1Cat, Bu1Short, Bu1Main, Bu1TmpA, Bu1TmpB, Bu1CspCat, DummyCa, P5Feat,
                                 kFastSilu>::Seq,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::c5_ddr, 24, kT5, false>, P5Feat>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

// ===========================================================================
// GRAPH 7: HeadL21Graph (kMaxB=5 -> B=1..5 IN ONE PASS: Level 2 20x20 + Level 1 40x40)
// GRAPH 8: HeadL0Graph  (kMaxB=2: Level 0 80x80)
// ===========================================================================
template <int kLvl, int kH, int kW, int kAnchorOff, int kStrideInt, bool kIsCls>
struct BatchHeadOutOf {
    static constexpr int kT = tiles_for_hw(kH, kW);
    static HeadOutArgs of(const BatchValues & v) {
        return {v.head_out,
                kLvl,
                v.batch,
                kH,
                kW,
                kAnchorOff,
                static_cast<float>(kStrideInt),
                static_cast<size_t>(v.batch * kT) * kTileB,
                static_cast<size_t>(kT) * kTileB,
                kIsCls ? v.cls_out : v.reg_out};
    }
};

struct HeadL21Def {
    static constexpr int kMaxB = 5;
    using V = BatchValues;

    struct H5In : FixedTensor<24 * kMaxB * kT5 * kTileB> {};
    struct H5Out : FixedTensor<6 * kMaxB * kT5 * kTileB> {};
    struct H5A : FixedTensor<6 * kMaxB * kT5 * kTileB> {};
    struct H5B : FixedTensor<6 * kMaxB * kT5 * kTileB> {};

    struct H4In : FixedTensor<12 * kMaxB * kT4 * kTileB> {};
    struct H4Out : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct H4A : FixedTensor<6 * kMaxB * kT4 * kTileB> {};
    struct H4B : FixedTensor<6 * kMaxB * kT4 * kTileB> {};

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::c5_ddr, 24, kT5, true>, H5In>,
        Conv3x3SiluSeq<V, 79, kH5, kW5, 1, 24, 6, H5In, H5Out, kConv3x3TU<24>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 84, kH5, kW5, 1, 6, 6, H5Out, H5A, kConv3x3TU<6>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 85, kH5, kW5, 1, 6, 6, H5A, H5B, kConv3x3TU<6>, SiluMode::kPc>,
        schedule::Bound<HeadClsOutPipe, BatchHeadOutOf<2, kH5, kW5, 8000, 32, true>, H5B>,
        Conv3x3SiluSeq<V, 90, kH5, kW5, 1, 6, 6, H5Out, H5A, kConv3x3TU<6>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 91, kH5, kW5, 1, 6, 6, H5A, H5B, kConv3x3TU<6>, SiluMode::kPc>,
        schedule::Bound<HeadRegOutPipe, BatchHeadOutOf<2, kH5, kW5, 8000, 32, false>, H5B>,

        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::p4_ddr, 12, kT4, true>, H4In>,
        Conv3x3SiluSeq<V, 78, kH4, kW4, 1, 12, 6, H4In, H4Out, kConv3x3TU<12>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 82, kH4, kW4, 1, 6, 6, H4Out, H4A, kConv3x3TU<6>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 83, kH4, kW4, 1, 6, 6, H4A, H4B, kConv3x3TU<6>, SiluMode::kPc>,
        schedule::Bound<HeadClsOutPipe, BatchHeadOutOf<1, kH4, kW4, 6400, 16, true>, H4B>,
        Conv3x3SiluSeq<V, 88, kH4, kW4, 1, 6, 6, H4Out, H4A, kConv3x3TU<6>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 89, kH4, kW4, 1, 6, 6, H4A, H4B, kConv3x3TU<6>, SiluMode::kPc>,
        schedule::Bound<HeadRegOutPipe, BatchHeadOutOf<1, kH4, kW4, 6400, 16, false>, H4B>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

struct HeadL0Def {
    static constexpr int kMaxB = 2;
    using V = BatchValues;

    struct H3In : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct H3Out : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct H3A : FixedTensor<6 * kMaxB * kT3 * kTileB> {};
    struct H3B : FixedTensor<6 * kMaxB * kT3 * kTileB> {};

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::p3_ddr, 6, kT3, true>, H3In>,
        Conv3x3SiluSeq<V, 77, kH3, kW3, 1, 6, 6, H3In, H3Out, kConv3x3TU<6>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 80, kH3, kW3, 1, 6, 6, H3Out, H3A, kConv3x3TU<6>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 81, kH3, kW3, 1, 6, 6, H3A, H3B, kConv3x3TU<6>, SiluMode::kPc>,
        schedule::Bound<HeadClsOutPipe, BatchHeadOutOf<0, kH3, kW3, 0, 8, true>, H3B>,
        Conv3x3SiluSeq<V, 86, kH3, kW3, 1, 6, 6, H3Out, H3A, kConv3x3TU<6>, SiluMode::kPc>,
        Conv3x3SiluSeq<V, 87, kH3, kW3, 1, 6, 6, H3A, H3B, kConv3x3TU<6>, SiluMode::kPc>,
        schedule::Bound<HeadRegOutPipe, BatchHeadOutOf<0, kH3, kW3, 0, 8, false>, H3B>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

BatchValues make_batch_values(const LoadedModel & m, Workspace & ws, int b0, int cur_b, float * cls_logits,
                              float * reg_dists) {
    BatchValues v{};
    v.batch = cur_b;
    v.s2_in_ddr = ws.s2_in.get() + static_cast<size_t>(b0) * kS2InImgB;
    v.c3_ddr = ws.c3.get() + static_cast<size_t>(b0) * kC3ImgB;
    v.s3_in_ddr = ws.s3_in.get() + static_cast<size_t>(b0) * kS3InImgB;
    v.c4_ddr = ws.c4.get() + static_cast<size_t>(b0) * kC4ImgB;
    v.c5_ddr = ws.c5.get() + static_cast<size_t>(b0) * kC5ImgB;
    v.red0_ddr = ws.red0.get() + static_cast<size_t>(b0) * kRed0ImgB;
    v.red1_ddr = ws.red1.get() + static_cast<size_t>(b0) * kRed1ImgB;
    v.bu0_down_ddr = ws.bu0_down.get() + static_cast<size_t>(b0) * kBu0DownImgB;
    v.p3_ddr = ws.p3.get() + static_cast<size_t>(b0) * kP3ImgB;
    v.p4_ddr = ws.p4.get() + static_cast<size_t>(b0) * kP4ImgB;
    v.cls_out = cls_logits + static_cast<size_t>(b0) * rtm::kNumAnchors;
    v.reg_out = reg_dists + static_cast<size_t>(b0) * rtm::kNumAnchors * 4;
    std::memcpy(v.convs, m.convs, sizeof(v.convs));
    std::memcpy(v.dws, m.dws, sizeof(v.dws));
    std::memcpy(v.adds, m.adds, sizeof(v.adds));
    std::memcpy(v.cas, m.cas, sizeof(v.cas));
    v.head_out = m.head_out;
    return v;
}

template <class Def>
runtime::Status run_batched(const schedule::GraphUse & use, const LoadedModel & m, Workspace & ws, int total_b,
                            float * cls_logits, float * reg_dists) {
    for (int b0 = 0; b0 < total_b;) {
        const int rem = total_b - b0;
        const int chunks = (rem + Def::kMaxB - 1) / Def::kMaxB;
        const int cur_b = (rem + chunks - 1) / chunks;
        const BatchValues v = make_batch_values(m, ws, b0, cur_b, cls_logits, reg_dists);
        if (auto s = Def::Graph::run(use, v); !s) return s;
        b0 += cur_b;
    }
    return {};
}

}  // namespace

runtime::Status run(runtime::Session & session, const Arguments & a) {
    LoadedModel m{};
    if (auto s = load_model(session, a.references, &m); !s) return s;

    Workspace * ws = session.state<Workspace>();
    if (ws == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (auto s = ws->ensure(a.batch); !s) return s;

    const schedule::GraphUse use(session);
    if (auto s = use.status(); !s) return s;

    const runtime::HmxHold hmx_hold(session);

    // Phase 1: streamed Stem + Stage 1 + Stage 2.0 across ALL images (weights loaded once!)
    {
        P1Values v{};
        v.batch = a.batch;
        v.images = a.images;
        v.s2_in_ddr = ws->s2_in.get();
        std::memcpy(v.convs, m.convs, sizeof(v.convs));
        std::memcpy(v.dws, m.dws, sizeof(v.dws));
        std::memcpy(v.adds, m.adds, sizeof(v.adds));
        std::memcpy(v.cas, m.cas, sizeof(v.cas));
        if (auto s = Phase1Graph::run(use, v); !s) return s;
    }

    // Batched Backbone Stages 2, 3+4 -> PAFPN -> BBox Head (single pass for B=1..5 on heavy stages!)
    if (auto s = run_batched<Stage2Def>(use, m, *ws, a.batch, a.cls_logits, a.reg_dists); !s) return s;
    if (auto s = run_batched<Stage34Def>(use, m, *ws, a.batch, a.cls_logits, a.reg_dists); !s) return s;
    if (auto s = run_batched<PafpnTd0Def>(use, m, *ws, a.batch, a.cls_logits, a.reg_dists); !s) return s;
    if (auto s = run_batched<PafpnTd1Def>(use, m, *ws, a.batch, a.cls_logits, a.reg_dists); !s) return s;
    if (auto s = run_batched<PafpnBuDef>(use, m, *ws, a.batch, a.cls_logits, a.reg_dists); !s) return s;
    if (auto s = run_batched<HeadL21Def>(use, m, *ws, a.batch, a.cls_logits, a.reg_dists); !s) return s;
    return run_batched<HeadL0Def>(use, m, *ws, a.batch, a.cls_logits, a.reg_dists);
}

}  // namespace benzene::models::rtmdet
