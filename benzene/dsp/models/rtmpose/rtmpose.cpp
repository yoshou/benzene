#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/models/modules/cspnext/graphs.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/rtmpose/rtmpose.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/quantization.h"
#include "benzene/protocol.h"

namespace benzene::models::rtmpose {
namespace {

using namespace cspnext;
namespace fp16 = tile::fp16;
namespace rtp = protocol::rtmpose;
namespace cproto = protocol::cspnext;
namespace fcp = rtp::final_conv_part;
namespace wlp = rtp::w8a8_linear_part;
namespace hmp = rtp::head_meta_part;

constexpr int kH0 = 384, kW0 = 288;
constexpr int kH1 = 192, kW1 = 144;
constexpr int kH2 = 96, kW2 = 72;
constexpr int kH3 = 48, kW3 = 36;
constexpr int kH4 = 24, kW4 = 18;
constexpr int kH5 = 12, kW5 = 9;

constexpr int kT2 = tiles_for_hw(kH2, kW2);  // 108
constexpr int kT3 = tiles_for_hw(kH3, kW3);  // 27
constexpr int kT4 = tiles_for_hw(kH4, kW4);  // 8
constexpr int kT5 = tiles_for_hw(kH5, kW5);  // 3

constexpr size_t kS1InImgB = 4 * kT2 * kTileB;    // 884,736 B (96x72 x 128)
constexpr size_t kS2InImgB = 8 * kT3 * kTileB;    // 442,368 B (48x36 x 256)
constexpr size_t kS3InImgB = 16 * kT4 * kTileB;   // 262,144 B (24x18 x 512)

constexpr int kFinalRowK = 7 * 1024;
constexpr int kFinalNBlocks = rtp::kKeypointsPad / 32;  // 5
constexpr size_t kFinalDyStreamB = static_cast<size_t>(kFinalNBlocks) * i8::column_block_bytes<kFinalRowK>();

constexpr int kGauBlocks = (rtp::kKeypoints + 31) / 32;  // 5 (160 padded tokens)
constexpr int kGauDTiles = rtp::kGauS / 32;              // 4
constexpr int kGauETiles = rtp::kGauE / 32;              // 16

struct FinalConvRef {
    const uint8_t * weights;
    const float * col_scales;
    const float * bias;
    const uint8_t * pad_codes;
};

struct W8A8LinearRef {
    const uint8_t * stream;
    const float * col_scales;
    const float * bias;
    const float * inv_smooth;
};

struct HeadMetaRef {
    float mlp_g;
    float gau_g;
    const float * gamma0;
    const float * gamma1;
    const float * beta0;
    const float * beta1;
    const float * res_scale;
};

struct LoadedModel {
    ConvRef convs[rtp::kSatConvs];
    DwRef dws[rtp::kDwConvs];
    AddRef adds[rtp::kResAdds];
    CaRef cas[rtp::kChannelAttns];
    FinalConvRef final_conv;
    W8A8LinearRef linears[rtp::kHeadLinears];
    HeadMetaRef meta;
};

runtime::Status load_model(const runtime::Session & session, const int32_t * refs, LoadedModel * m) {
    const int32_t * at = refs;
    for (int i = 0; i < rtp::kSatConvs; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->convs[i] = conv_ref(*lw);
        at += protocol::blob_references(cproto::sat_conv_part::kCount);
    }
    for (int i = 0; i < rtp::kDwConvs; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->dws[i] = dw_ref(*lw);
        at += protocol::blob_references(cproto::dw5x5_part::kCount);
    }
    for (int i = 0; i < rtp::kResAdds; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->adds[i] = add_ref(*lw);
        at += protocol::blob_references(cproto::add_part::kCount);
    }
    for (int i = 0; i < rtp::kChannelAttns; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        m->cas[i] = ca_ref(*lw);
        at += protocol::blob_references(cproto::ca_part::kCount);
    }
    {
        const auto fc = layer_in_model(session, at);
        if (!fc) return std::unexpected(fc.error());
        const float * sb = fc->part<float>(fcp::kScalesBias);
        m->final_conv = {fc->part<uint8_t>(fcp::kWeights), sb, sb + rtp::kKeypointsPad,
                         fc->part<uint8_t>(fcp::kPadCodes)};
        at += protocol::blob_references(fcp::kCount);
    }
    constexpr int kLinN[rtp::kHeadLinears] = {rtp::kHidden, 2 * rtp::kGauE + rtp::kGauS, rtp::kHidden, rtp::kSimccXY};
    for (int i = 0; i < rtp::kHeadLinears; i++) {
        const auto lw = layer_in_model(session, at);
        if (!lw) return std::unexpected(lw.error());
        const float * sb = lw->part<float>(wlp::kScalesBias);
        m->linears[i] = {lw->part<uint8_t>(wlp::kStream), sb, sb + kLinN[i], lw->part<float>(wlp::kInvSmooth)};
        at += protocol::blob_references(wlp::kCount);
    }
    {
        const auto hm = layer_in_model(session, at);
        if (!hm) return std::unexpected(hm.error());
        const float * sc = hm->part<float>(hmp::kScalars);
        m->meta = {sc[0], sc[1], sc + 2, sc + 130, sc + 258, sc + 386, sc + 514};
    }
    return {};
}

struct Workspace {
    int capacity = 0;
    AlignedBuf s1_in;
    AlignedBuf s2_in;
    AlignedBuf s3_in;

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const int cap = (batch < 8) ? 8 : batch;
        s1_in = alloc_aligned(static_cast<size_t>(cap) * kS1InImgB);
        s2_in = alloc_aligned(static_cast<size_t>(cap) * kS2InImgB);
        s3_in = alloc_aligned(static_cast<size_t>(cap) * kS3InImgB);
        if (!s1_in || !s2_in || !s3_in) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        runtime::flush_data_cache();
        capacity = cap;
        return {};
    }
};

// ===========================================================================
// GRAPH 1: Phase1 (Batched Repeat of 4-Row Split<4> Streamed Stem + Stage 1.0 -> s1_in DDR)
// ===========================================================================
struct P1Values {
    int batch = 1;
    const uint8_t * images = nullptr;
    uint8_t * s1_in_ddr = nullptr;
    ConvRef convs[4]{};
};

inline constexpr auto kP1StemLayout = make_stream_layout<4>({{
    {0, 1 * cnn::packed_weight_column_bytes<1>(), 1 * kBiasB},
    {1, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasB},
    {2, 2 * cnn::packed_weight_column_bytes<9>(), 2 * kBiasB},
    {3, 4 * cnn::packed_weight_column_bytes<18>(), 4 * kBiasB},
}});

struct P1StemStream : ResidentConvStream<P1Values, 4, kP1StemLayout> {};

struct P1StemFeed {
    static schedule::StreamFeed<P1StemStream> of(const P1Values & v) { return {&v, 1}; }
};

struct P1BatchCount {
    static constexpr int count(const P1Values & v) { return v.batch; }
};

struct P1ImgScope {
    int batch = 1;
    const uint8_t * image = nullptr;
    uint8_t * s1_in_ddr = nullptr;
    const ConvRef * convs = nullptr;
};

struct P1ImgOf {
    static P1ImgScope of(const P1Values & v, int bi) {
        return {1, v.images + static_cast<size_t>(bi) * rtp::kImageBytes,
                v.s1_in_ddr + static_cast<size_t>(bi) * kS1InImgB, v.convs};
    }
};

// 3 strips of 64 rows at 192x144 (Rq=36 -> 4 rows = 9 tiles exact!).
// Max halo heights: h0 <= 69 (18*9=162 tiles), h1 <= 67 (17*9=153 tiles), h2 <= 65 (17*9=153 tiles x 2 cb).
struct P1RgbStrip : FixedTensor<cnn::round_up_tile(140 * kW0 * 3 + 128)> {};  // 122 KiB (UDMA RGB strip + 128B guard)
struct P1Stem0Buf : FixedTensor<162 * kTileB> {};                             // 324 KiB
struct P1Stem1Buf : FixedTensor<153 * kTileB> {};                             // 306 KiB
struct P1Stem2Buf : FixedTensor<2 * 153 * kTileB> {};                         // 612 KiB
struct P1S1In : FixedTensor<4 * kT2 * kTileB> {};                             // 864 KiB

struct P1StripScope {
    const P1ImgScope * img;
    int s;
    int y_rgb_lo, h_rgb;
    int y0_lo, h0;
    int y1_lo, h1;
    int y2_lo, h2;
};

struct P1StripCount {
    static constexpr int count(const P1ImgScope &) { return 3; }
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
                162 * kTileB,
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
                153 * kTileB,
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
                153 * kTileB,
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
                153 * kTileB,
                static_cast<size_t>(kT2) * kTileB,
                153 * kTileB,
                static_cast<size_t>(kT2) * kTileB,
                0,
                0,
                static_cast<size_t>(v.s) * 36,
                kP1StemLayout.off[3].w_off,
                kP1StemLayout.off[3].bias_off};
    }
};

struct P1StoreS1InOf {
    static DmaPlanesArgs of(const P1ImgScope & v) {
        return {v.s1_in_ddr, 1, 4, static_cast<size_t>(kT2) * kTileB, static_cast<size_t>(kT2) * kTileB, 0, false};
    }
};

struct P1Stem0SiluOf {
    static SiluInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[0].aux, v.h0 * quads_per_row(kW1), 162 * kTileB, 0, 0};
    }
};

struct P1Stem1SiluOf {
    static SiluInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[1].aux, v.h1 * quads_per_row(kW1), 153 * kTileB, 0, 0};
    }
};

struct P1Stem2SiluOf {
    static SiluInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[2].aux, v.h2 * quads_per_row(kW1), 153 * kTileB, 0, 0};
    }
};

using P1ImgSeq = schedule::Sequence<
    schedule::Serial<DeclareTensors<P1ImgScope, P1S1In>>,
    schedule::Repeat<
        P1StripCount,
        schedule::With<
            P1StripOf,
            schedule::Bound<DmaRgbStripPipe, P1RgbDmaOf, P1RgbStrip>,
            schedule::Bound<RowStem0Pipe<kH0, kW0, 1, 4, 9, P1StemStream>, P1Stem0Of, P1RgbStrip, P1Stem0Buf>,
            schedule::Bound<SiluInplacePipe<1, 0, kFastSilu>, P1Stem0SiluOf, P1Stem0Buf>,
            schedule::Bound<RowStemMidPipe<kW1, 1, 4, 9, P1StemStream>, P1Stem1Of, P1Stem0Buf, P1Stem1Buf>,
            schedule::Bound<SiluInplacePipe<1, 0, kFastSilu>, P1Stem1SiluOf, P1Stem1Buf>,
            schedule::Bound<RowStemMidPipe<kW1, 2, 4, 9, P1StemStream>, P1Stem2Of, P1Stem1Buf, P1Stem2Buf>,
            schedule::Bound<SiluInplacePipe<2, 0, kFastSilu>, P1Stem2SiluOf, P1Stem2Buf>,
            schedule::Bound<StreamedConv3x3SiluUpdPipe<kW1, 2, 2, 4, P1StemStream, 0, kConv3x3TU<2>, kFastSilu>,
                            P1Stage10Of, P1Stem2Buf, P1S1In>>>,
    schedule::Bound<DmaStorePlanesPipe, P1StoreS1InOf, P1S1In>>;

using P1Seq = schedule::Sequence<
    schedule::Start<P1StemStream, P1StemFeed>,
    schedule::Repeat<P1BatchCount, schedule::With<P1ImgOf, P1ImgSeq>>>;

struct P1Layout : StaticLayout<P1Values> {};
using Phase1Graph = schedule::Graph<P1Values, P1Layout, P1Seq>;

// ===========================================================================
// Shared Runtime-Batch Values for Stage 1, Stage 2, Stage 3+4 Graphs
// ===========================================================================
struct BatchValues {
    int batch = 1;
    uint8_t * s1_in_ddr = nullptr;
    uint8_t * s2_in_ddr = nullptr;
    uint8_t * s3_in_ddr = nullptr;
    float * simcc_x = nullptr;
    float * simcc_y = nullptr;
    ConvRef convs[rtp::kSatConvs]{};
    DwRef dws[rtp::kDwConvs]{};
    AddRef adds[rtp::kResAdds]{};
    CaRef cas[rtp::kChannelAttns]{};
    FinalConvRef final_conv{};
    W8A8LinearRef linears[rtp::kHeadLinears]{};
    HeadMetaRef meta{};
};

template <uint8_t * BatchValues::* Ptr, int kCb, int kT, bool kToVtcm>
struct BatchDmaOf {
    static DmaPlanesArgs of(const BatchValues & v) {
        return {v.*Ptr, v.batch, kCb, static_cast<size_t>(kT) * kTileB, static_cast<size_t>(v.batch * kT) * kTileB, 0,
                kToVtcm};
    }
};

// ===========================================================================
// GRAPH 2: Stage1Graph (kMaxB=4, 96x72 Stage 1 + Stage 2.0 -> s2_in_ddr; only 480 KiB weights!)
// ===========================================================================
struct Stage1Def {
    static constexpr int kMaxB = 4;
    using V = BatchValues;

    struct S1In : FixedTensor<4 * kMaxB * kT2 * kTileB> {};
    struct S1Short : FixedTensor<2 * kMaxB * kT2 * kTileB> {};
    struct S1Main : FixedTensor<2 * kMaxB * kT2 * kTileB> {};
    struct S1TmpA : FixedTensor<2 * kMaxB * kT2 * kTileB> {};
    struct S1TmpB : FixedTensor<2 * kMaxB * kT2 * kTileB> {};
    struct S1Cat : FixedTensor<4 * kMaxB * kT2 * kTileB> {};
    struct S1CaTmp : FixedTensor<kMaxB * 128 * sizeof(float)> {};
    struct S1Out : FixedTensor<4 * kMaxB * kT2 * kTileB> {};
    struct S2In : FixedTensor<8 * kMaxB * kT3 * kTileB> {};

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::s1_in_ddr, 4, kT2, true>, S1In>,
        typename CspLayerBuilder<V, kH2, kW2, 4, 2, 4, 3, true, true, kMaxB, 4, 0, 0, 0,
                                 S1In, S1Short, S1Main, S1TmpA, S1TmpB, S1Cat, S1CaTmp, S1Out, kFastSilu>::Seq,
        Conv3x3SiluSeq<V, 13, kH2, kW2, 2, 4, 8, S1Out, S2In, kConv3x3TU<4>, kFastSilu>,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::s2_in_ddr, 8, kT3, false>, S2In>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

// ===========================================================================
// GRAPH 3: Stage2Graph (kMaxB=6 -> B=1..6 IN ONE PASS! 48x36 Stage 2 + Stage 3.0 -> s3_in_ddr)
// ===========================================================================
struct Stage2Def {
    static constexpr int kMaxB = 6;
    using V = BatchValues;

    struct S2In : FixedTensor<8 * kMaxB * kT3 * kTileB> {};
    struct S2Short : FixedTensor<4 * kMaxB * kT3 * kTileB> {};
    struct S2Main : FixedTensor<4 * kMaxB * kT3 * kTileB> {};
    struct S2TmpA : FixedTensor<4 * kMaxB * kT3 * kTileB> {};
    struct S2TmpB : FixedTensor<4 * kMaxB * kT3 * kTileB> {};
    struct S2Cat : FixedTensor<8 * kMaxB * kT3 * kTileB> {};
    struct S2CaTmp : FixedTensor<kMaxB * 256 * sizeof(float)> {};
    struct S2Out : FixedTensor<8 * kMaxB * kT3 * kTileB> {};
    struct S3In : FixedTensor<16 * kMaxB * kT4 * kTileB> {};

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::s2_in_ddr, 8, kT3, true>, S2In>,
        typename CspLayerBuilder<V, kH3, kW3, 8, 4, 8, 6, true, true, kMaxB, 14, 3, 3, 1,
                                 S2In, S2Short, S2Main, S2TmpA, S2TmpB, S2Cat, S2CaTmp, S2Out, kFastSilu>::Seq,
        Conv3x3SiluSeq<V, 29, kH3, kW3, 2, 8, 16, S2Out, S3In, kConv3x3TU<8>, kFastSilu>,
        schedule::Bound<DmaStorePlanesPipe, BatchDmaOf<&V::s3_in_ddr, 16, kT4, false>, S3In>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

// ===========================================================================
// 100% VTCM-Resident RTMCCHead Pipelines (fused directly after Stage 4 in Stage34HeadDef!)
// ===========================================================================
struct DstBPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct DstCPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct DstDPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct GauKTilesPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct GauVTilesPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};

// 5a. Unpack VTCM S4Out [32 cb][B][3 tiles] -> VTCM S4Flat [B][12][9][1024] uint8 (ZERO DDR!)
struct UnpackS4Args {
    int batch = 1;
};

using UnpackS4Uses = schedule::Placed<UnpackS4Args, Reads<SrcPort>, Writes<DstPort>>;

struct OneUnpackUnit {
    static int units(const UnpackS4Args &) { return 1; }
};

struct UnpackS4Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const UnpackS4Uses & a, schedule::Part<kParts> part) {
        constexpr int kRq = quads_per_row(kW5);  // 3
        constexpr int kQuadsPerImg = kH5 * kRq;  // 36
        constexpr size_t kImgB = static_cast<size_t>(kT5) * kTileB;
        const size_t cb_bytes = static_cast<size_t>(a.batch) * kImgB;
        const int total_q = a.batch * kQuadsPerImg;
        const int q0 = total_q * part.index / kParts;
        const int q1 = total_q * (part.index + 1) / kParts;
        if (q0 >= q1) return;

        const uint8_t * s4_vtcm = a.read<SrcPort>();
        uint8_t * flat_vtcm = a.write<DstPort>();
        alignas(128) uint8_t px4[4][1024];
        alignas(128) uint8_t tmp[128];

        for (int gq = q0; gq < q1; gq++) {
            const int bi = fast_div<kQuadsPerImg>(gq);
            const int lq = gq - bi * kQuadsPerImg;
            const int y = fast_div<kRq>(lq);
            const int xq = lq - y * kRq;
            const int n_valid = std::min(4, kW5 - xq * 4);
            const uint8_t * img_base = s4_vtcm + static_cast<size_t>(bi) * kImgB;

            for (int cb = 0; cb < 32; cb++) {
                const Vector<uint8_t> * src = vector::vectors(img_base + static_cast<size_t>(cb) * cb_bytes);
                vector::store(tmp, i8::unpack_saturated_quad(src[lq]));
                for (int p = 0; p < n_valid; p++) std::memcpy(px4[p] + cb * 32, tmp + p * 32, 32);
            }
            uint8_t * dst_base =
                flat_vtcm + (static_cast<size_t>(bi) * rtp::kFeatSpatial + static_cast<size_t>(y * kW5 + xq * 4)) * 1024;
            for (int p = 0; p < n_valid; p++) {
                const Vector<uint8_t> * sv = vector::vectors(px4[p]);
                Vector<uint8_t> * dv = vector::vectors(dst_base + static_cast<size_t>(p) * 1024);
#pragma clang loop unroll(full)
                for (int v = 0; v < 8; v++) dv[v] = sv[v];
            }
        }
    }
};

using UnpackS4Pipe = schedule::Pipeline<
    UnpackS4Uses,
    schedule::Chain<schedule::Stage<UnpackS4Stage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneUnpackUnit>;

// 5b. final_layer 7x7 Conv (1024 -> 133->160): VTCM S4Flat -> VTCM FinalAcc (ZERO DDR!)
struct Final7Args {
    FinalConvRef fc{};
    int batch = 1;
    int dy = 0;
};

using Final7Uses = schedule::Placed<Final7Args, Reads<SrcPort>, Updates<DstPort>>;

struct Final7PackSlot : i8::Buffer<kFinalRowK / 32> {};
struct Final7SumsSlot : i8::SumBuffer<kFinalNBlocks> {};

struct PackFinal7Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Final7Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Final7PackSlot> slot) {
        const uint8_t * s4_flat = a.read<SrcPort>();
        const int total_px = a.batch * rtp::kFeatSpatial;
        const int base_q = unit.index * 16 + part.index * 4;
        const int dy_off = a.dy - 3;
        const uint8_t * pad = a.fc.pad_codes;

        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int p0 = (base_q + q) * 4;
            int bi[4], py[4], px[4];
            for (int r = 0; r < 4; r++) {
                const int idx = p0 + r;
                if (idx < total_px) {
                    bi[r] = fast_div<rtp::kFeatSpatial>(idx);
                    const int sp = idx - bi[r] * rtp::kFeatSpatial;
                    const int sy = fast_div<kW5>(sp);
                    py[r] = sy + dy_off;
                    px[r] = sp - sy * kW5;
                } else {
                    bi[r] = -1;
                    py[r] = -1;
                    px[r] = -1;
                }
            }
            for (int dx = 0; dx < 7; dx++) {
                const uint8_t * ptrs[4];
                for (int r = 0; r < 4; r++) {
                    const int ix = px[r] + dx - 3;
                    if (bi[r] >= 0 && py[r] >= 0 && py[r] < kH5 && ix >= 0 && ix < kW5) {
                        ptrs[r] = s4_flat + (static_cast<size_t>(bi[r]) * rtp::kFeatSpatial +
                                             static_cast<size_t>(py[r] * kW5 + ix)) *
                                                1024;
                    } else {
                        ptrs[r] = pad;
                    }
                }
                const int base_kt = dx * 32;
                for (int g = 0; g < 8; g++) {
                    const size_t off = static_cast<size_t>(g) * 128;
                    const Vector<uint8_t> v0 = vector::load_unaligned(ptrs[0] + off);
                    const Vector<uint8_t> v1 = vector::load_unaligned(ptrs[1] + off);
                    const Vector<uint8_t> v2 = vector::load_unaligned(ptrs[2] + off);
                    const Vector<uint8_t> v3 = vector::load_unaligned(ptrs[3] + off);
                    Vector<uint8_t> out4[4];
                    vector::interleave_four(v0, v1, v2, v3, out4);
#pragma clang loop unroll(full)
                    for (int k = 0; k < 4; k++) {
                        slot.data[static_cast<size_t>(base_kt + 4 * g + k) * kVecsPerTile + quad_idx] = out4[k];
                    }
                }
            }
        }
    }
};

struct HmxFinal7Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = kFinalNBlocks;
    struct DeepWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(kBlocks + 1) / 2 * 2 * i8::column_block_bytes<kFinalRowK>(),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Final7Uses &) { return kBlocks; }
        static schedule::Transfer transfer(const Final7Uses & a, int block) {
            return i8::deep_transfer<kFinalRowK>(a.fc.weights + static_cast<size_t>(a.dy) * kFinalDyStreamB, block);
        }
    };

    static void run(schedule::Unit unit, schedule::In<Final7PackSlot> tiles, schedule::Resident<DeepWeights> weights,
                    schedule::Out<Final7SumsSlot> sums) {
        tile::clear_integer_accumulator();
        if (unit.index != 0) {
            i8::multiply_deep<kFinalRowK>(tiles.data, weights.data, 0, kBlocks, sums.data);
            return;
        }
        for (int b = 0; b < kBlocks; b += 2) {
            const int cnt = (kBlocks - b < 2) ? (kBlocks - b) : 2;
            weights.wait(b + cnt - 1);
            i8::multiply_deep<kFinalRowK>(tiles.data, weights.data, b, cnt,
                                          sums.data + static_cast<size_t>(b) * i8::kSumVectors);
        }
    }
};

struct AccumFinal7Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Final7Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<Final7SumsSlot> sums) {
        auto * acc = reinterpret_cast<int32_t *>(a.write<DstPort>());
        const int total_px = a.batch * rtp::kFeatSpatial;
        const int base_q = unit.index * 16 + part.index * 4;
        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int r0 = (base_q + q) * 4;
            if (r0 >= total_px) return;
            for (int b = 0; b < kFinalNBlocks; b++) {
                Vector<int32_t> isum[4];
                i8::load_int32_row_quad(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, isum);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    const int row = r0 + r;
                    if (row >= total_px) break;
                    int32_t * dst = acc + static_cast<size_t>(row) * rtp::kKeypointsPad + b * 32;
                    if (a.dy == 0) {
                        vector::store_unaligned(dst, isum[r]);
                    } else {
                        vector::store_unaligned(dst, vector::load_unaligned(dst) + isum[r]);
                    }
                }
            }
        }
    }
};

struct Final7Units {
    static int units(const Final7Args & a) { return (a.batch * rtp::kFeatSpatial + 63) / 64; }
};

using Final7Pipe = schedule::Pipeline<
    Final7Uses,
    schedule::Chain<schedule::Stage<PackFinal7Stage, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<2>>,
                    schedule::Stage<HmxFinal7Stage, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<AccumFinal7Stage, schedule::OnWorkers<1>, schedule::Split<4>>>,
    Final7Units>;

// 5c. Dequant VTCM FinalAcc -> transpose + ScaleNorm(108) -> VTCM MlpIn [B*133][128] fp16 (ZERO DDR!)
struct FinalNormArgs {
    FinalConvRef fc{};
    HeadMetaRef meta{};
    int batch = 1;
};

using FinalNormUses = schedule::Placed<FinalNormArgs, Reads<SrcPort>, Writes<DstPort>>;

struct OneFinalNormUnit {
    static int units(const FinalNormArgs &) { return 1; }
};

struct FinalNormScratch : schedule::Staging<Vector<uint32_t>, 128 + 64 + 2> {};  // 24.25 KiB/thread VTCM

struct FinalNormStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const FinalNormUses & a, schedule::Part<kParts> part, schedule::Local<FinalNormScratch> scratch) {
        const auto * acc = reinterpret_cast<const int32_t *>(a.read<SrcPort>());
        auto * mlp_in = reinterpret_cast<_Float16 *>(a.write<DstPort>());
        constexpr int kBlocks = rtp::kKeypointsPad / 32;  // 5
        const int total_blocks = a.batch * kBlocks;
        const int b0 = total_blocks * part.index / kParts;
        const int b1 = total_blocks * (part.index + 1) / kParts;
        if (b0 >= b1) return;

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(rtp::kFeatSpatial));
        auto * tmp_f32 = reinterpret_cast<Vector<float> *>(scratch.data);       // [128]
        Vector<uint32_t> * t_a = scratch.data + 128;                            // [32]
        Vector<uint32_t> * t_b = scratch.data + 160;                            // [32]
        auto * sum_buf = reinterpret_cast<float *>(scratch.data + 192);         // [32]
        auto * mul_buf = reinterpret_cast<float *>(scratch.data + 193);         // [32]
        const Vector<float> vzero = Vector<float>::zero();

        for (int gb = b0; gb < b1; gb++) {
            const int bi = fast_div<kBlocks>(gb);
            const int kb = gb - bi * kBlocks;
            const int k_start = kb * 32;
            const int n_valid = std::min(32, rtp::kKeypoints - k_start);
            const int32_t * acc_b = acc + static_cast<size_t>(bi) * rtp::kFeatSpatial * rtp::kKeypointsPad + k_start;

            const Vector<float> vsc = vector::load_unaligned(a.fc.col_scales + k_start);
            const Vector<float> vbi = vector::load_unaligned(a.fc.bias + k_start);
            Vector<float> vsum_sq = vzero;
            for (int s = 0; s < rtp::kFeatSpatial; s++) {
                const Vector<float> v = vector::to_float(vector::load(acc_b + static_cast<size_t>(s) * rtp::kKeypointsPad)) * vsc + vbi;
                vsum_sq = vsum_sq + v * v;
                tmp_f32[s] = v;
            }
            for (int s = rtp::kFeatSpatial; s < 128; s++) tmp_f32[s] = vzero;

            vector::store(sum_buf, vsum_sq);
            for (int c = 0; c < 32; c++) {
                const float norm = std::max(1e-5f, std::sqrt(sum_buf[c]) * inv_sqrt_d);
                mul_buf[c] = a.meta.mlp_g / norm;
            }
            const Vector<float> vmul = vector::load(mul_buf);
            for (int s = 0; s < rtp::kFeatSpatial; s++) tmp_f32[s] = tmp_f32[s] * vmul;

            // 4x 32x32 in-register word transposes -> contiguous FP16 tokens [B*133][128] (ZERO scalar strided loads!)
            vector::transpose_words_32x32_in_registers(tmp_f32 + 0, 128, t_a, t_a + 16);
            vector::transpose_words_32x32_in_registers(tmp_f32 + 32, 128, t_b, t_b + 16);
            for (int c = 0; c < n_valid; c++) {
                const int tok = bi * rtp::kKeypoints + k_start + c;
                vector::vectors(mlp_in + static_cast<size_t>(tok) * 128)[0] =
                    vector::to_float16(vector::reinterpret<float>(t_a[c]), vector::reinterpret<float>(t_b[c]));
            }
            vector::transpose_words_32x32_in_registers(tmp_f32 + 64, 128, t_a, t_a + 16);
            vector::transpose_words_32x32_in_registers(tmp_f32 + 96, 128, t_b, t_b + 16);
            for (int c = 0; c < n_valid; c++) {
                const int tok = bi * rtp::kKeypoints + k_start + c;
                vector::vectors(mlp_in + static_cast<size_t>(tok) * 128)[1] =
                    vector::to_float16(vector::reinterpret<float>(t_a[c]), vector::reinterpret<float>(t_b[c]));
            }
        }
    }
};

using FinalNormPipe = schedule::Pipeline<
    FinalNormUses,
    schedule::Chain<schedule::Stage<FinalNormStage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneFinalNormUnit>;

// 5d. VTCM-resident W8A8 Linear Pipeline for RTMCCHead (batched exp2_batch<4> SiLU in GauUv!)
enum class HeadLinOut {
    kMlpScaleNorm,
    kGauUvSiluSplit,
    kGauOAddRes,
    kClsXySplit,
};

struct HeadLinArgs {
    W8A8LinearRef lin{};
    HeadMetaRef meta{};
    int rows = 0;
    float * simcc_x = nullptr;
    float * simcc_y = nullptr;
};

using Mlp1Uses = schedule::Placed<HeadLinArgs, Reads<SrcPort>, Writes<DstPort>, Writes<DstBPort>>;
using GauUvUses =
    schedule::Placed<HeadLinArgs, Reads<SrcPort>, Writes<DstPort>, Writes<DstBPort>, Writes<DstCPort>, Writes<DstDPort>>;
using GauOUses = schedule::Placed<HeadLinArgs, Reads<SrcPort>, Reads<SrcBPort>, Writes<DstPort>>;
using ClsXyUses = schedule::Placed<HeadLinArgs, Reads<SrcPort>>;

template <int kK>
struct HeadActBuf : i8::Buffer<kK / 32> {};
struct HeadScaleBuf : schedule::Buffer<float, 512> {};
template <int kN>
struct HeadSumBuf : i8::SumBuffer<kN / 32> {};

[[gnu::always_inline]] inline void silu_f32_4(Vector<float> x[4]) {
    Vector<float> z[4], t[4];
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) {
        z[k] = x[k] * vector::math_constants::kLog2E;
        t[k] = vector::minus_absolute(z[k]);
    }
    vector::exp2_batch<4>(t);
#pragma clang loop unroll(full)
    for (int k = 0; k < 4; k++) {
        Vector<float> r = t[k] * vector::math_constants::kGeluTanh[0] + vector::math_constants::kGeluTanh[1];
        r = r * t[k] + vector::math_constants::kGeluTanh[2];
        r = r * t[k] + vector::math_constants::kGeluTanh[3];
        r = r * t[k] + vector::math_constants::kGeluTanh[4];
        r = r * t[k] + vector::math_constants::kGeluTanh[5];
        x[k] = x[k] * vector::select(vector::sign_bit_set(z[k]), r * t[k], r);
    }
}

template <class Uses, int kK>
struct QuantHeadLinIn {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<HeadActBuf<kK>> tiles, schedule::Out<HeadScaleBuf> scales) {
        static_assert(kK % 64 == 0);
        constexpr int kHalfVecs = kK / 64;
        const auto * src = reinterpret_cast<const _Float16 *>(a.template read<SrcPort>());
        const int base_quad = unit.index * 16 + part.index * 4;
        Vector<_Float16> is_hf[kHalfVecs];
#pragma clang loop unroll(full)
        for (int hv = 0; hv < kHalfVecs; hv++) {
            is_hf[hv] = vector::to_float16(vector::load_unaligned(a.lin.inv_smooth + 64 * hv),
                                           vector::load_unaligned(a.lin.inv_smooth + 64 * hv + 32));
        }
        const Vector<int16_t> magnitude = Vector<int16_t>::splat(0x7fff);
        const Vector<uint8_t> offset_128 = Vector<uint8_t>::splat(0x80);
        const Vector<_Float16> zero_hf = Vector<_Float16>::zero();

        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int r0 = (base_quad + q) * 4;
            Vector<int16_t> maxima[4];
            bool valid[4];
            Vector<_Float16> xs[4][kHalfVecs];
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
                const int row = r0 + r;
                maxima[r] = Vector<int16_t>::zero();
                valid[r] = (row < a.rows);
                if (!valid[r]) continue;
                const Vector<_Float16> * pa = vector::vectors(src + static_cast<size_t>(row) * kK);
#pragma clang loop unroll(full)
                for (int hv = 0; hv < kHalfVecs; hv++) {
                    const Vector<_Float16> x = pa[hv] * is_hf[hv];
                    xs[r][hv] = x;
                    maxima[r] = max(maxima[r], vector::reinterpret<int16_t>(x) & magnitude);
                }
            }
            uint16_t bits[4];
            vector::max_f16_magnitude_bits_of_four(maxima[0], maxima[1], maxima[2], maxima[3], bits);
            Vector<_Float16> inv_hf[4];
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
                const vector::Int8Scale s = valid[r] ? vector::kInt8Scales[bits[r]] : vector::Int8Scale{0.0f, 0, 0};
                scales.data[quad_idx * 4 + r] = s.scale;
                inv_hf[r] = Vector<_Float16>::splat_bits(s.inverse_bits);
            }
            uint8_t * dst_quad = reinterpret_cast<uint8_t *>(tiles.data + quad_idx);
#pragma clang loop unroll(full)
            for (int hv = 0; hv < kHalfVecs; hv++) {
                const Vector<_Float16> z0 = valid[0] ? (xs[0][hv] * inv_hf[0]) : zero_hf;
                const Vector<_Float16> z1 = valid[1] ? (xs[1][hv] * inv_hf[1]) : zero_hf;
                const Vector<_Float16> z2 = valid[2] ? (xs[2][hv] * inv_hf[2]) : zero_hf;
                const Vector<_Float16> z3 = valid[3] ? (xs[3][hv] * inv_hf[3]) : zero_hf;
                vector::store_int8_line_pair(z0, z1, z2, z3, offset_128, dst_quad, hv);
            }
        }
    }
};

template <class Uses, int kK, int kN>
struct MulHeadLin {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr int kBlocks = kN / 32;
    struct DeepWeights
        : schedule::ProgressiveWeights<static_cast<size_t>(kBlocks + 1) / 2 * 2 * i8::column_block_bytes<kK>(),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return kBlocks; }
        static schedule::Transfer transfer(const Uses & a, int block) {
            return i8::deep_transfer<kK>(a.lin.stream, block);
        }
    };

    static void run(schedule::Unit unit, schedule::In<HeadActBuf<kK>> tiles, schedule::Resident<DeepWeights> weights,
                    schedule::Out<HeadSumBuf<kN>> sums) {
        tile::clear_integer_accumulator();
        if (unit.index != 0) {
            i8::multiply_deep<kK>(tiles.data, weights.data, 0, kBlocks, sums.data);
            return;
        }
        for (int b = 0; b < kBlocks; b += 2) {
            const int cnt = (kBlocks - b < 2) ? (kBlocks - b) : 2;
            weights.wait(b + cnt - 1);
            i8::multiply_deep<kK>(tiles.data, weights.data, b, cnt,
                                  sums.data + static_cast<size_t>(b) * i8::kSumVectors);
        }
    }
};

template <class Uses, int kN, HeadLinOut kOut>
struct WriteHeadLinOut {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kBlocks = kN / 32;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<HeadSumBuf<kN>> sums, schedule::In<HeadScaleBuf> scales) {
        const int base_quad = unit.index * 16 + part.index * 4;
        for (int q = 0; q < 4; q++) {
            const int quad_idx = part.index * 4 + q;
            const int r0 = (base_quad + q) * 4;
            if (r0 >= a.rows) return;
            const float * rsc = scales.data + quad_idx * 4;

            if constexpr (kOut == HeadLinOut::kMlpScaleNorm) {
                static_assert(kBlocks == 8);
                constexpr float kInvD = 1.0f / 256.0f;
                Vector<float> x[4][8];
                Vector<float> sq[4] = {Vector<float>::zero(), Vector<float>::zero(), Vector<float>::zero(),
                                       Vector<float>::zero()};
                for (int b = 0; b < 8; b++) {
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b),
                                    vector::load_unaligned(a.lin.bias + 32 * b), rows);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; r++) {
                        x[r][b] = rows[r];
                        sq[r] = sq[r] + rows[r] * rows[r];
                    }
                }
                vector::sum_to_all_lanes_batch<4>(sq);
                auto * x_dst = reinterpret_cast<_Float16 *>(a.template write<DstPort>());
                auto * h_dst = reinterpret_cast<_Float16 *>(a.template write<DstBPort>());
                for (int r = 0; r < 4; r++) {
                    if (r0 + r >= a.rows) break;
                    const float mean_sq = vector::extract_lane(sq[r], 0) * kInvD;
                    const float rms = std::max(1e-5f, std::sqrt(mean_sq));
                    const Vector<float> mul = Vector<float>::splat(a.meta.gau_g / rms);
                    Vector<_Float16> * ox = vector::vectors(x_dst + static_cast<size_t>(r0 + r) * 256);
                    Vector<_Float16> * oh = vector::vectors(h_dst + static_cast<size_t>(r0 + r) * 256);
#pragma clang loop unroll(full)
                    for (int h = 0; h < 4; h++) {
                        ox[h] = vector::to_float16(x[r][2 * h + 0], x[r][2 * h + 1]);
                        oh[h] = vector::to_float16(x[r][2 * h + 0] * mul, x[r][2 * h + 1] * mul);
                    }
                }
            } else if constexpr (kOut == HeadLinOut::kGauUvSiluSplit) {
                static_assert(kBlocks == 36);
                auto * u_dst = reinterpret_cast<_Float16 *>(a.template write<DstPort>());
                auto * v_dst = reinterpret_cast<_Float16 *>(a.template write<DstBPort>());
                auto * q_dst = reinterpret_cast<_Float16 *>(a.template write<DstCPort>());
                auto * k_dst = reinterpret_cast<_Float16 *>(a.template write<DstDPort>());
                for (int h = 0; h < 8; h++) {
                    Vector<float> r0v[4], r1v[4];
                    i8::quad_values(sums.data + static_cast<size_t>(2 * h) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 64 * h),
                                    vector::load_unaligned(a.lin.bias + 64 * h), r0v);
                    i8::quad_values(sums.data + static_cast<size_t>(2 * h + 1) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 64 * h + 32),
                                    vector::load_unaligned(a.lin.bias + 64 * h + 32), r1v);
                    silu_f32_4(r0v);
                    silu_f32_4(r1v);
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::vectors(u_dst + static_cast<size_t>(r0 + r) * rtp::kGauE)[h] =
                            vector::to_float16(r0v[r], r1v[r]);
                    }
                }
                for (int h = 0; h < 8; h++) {
                    const int b0 = 16 + 2 * h;
                    Vector<float> r0v[4], r1v[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b0) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b0),
                                    vector::load_unaligned(a.lin.bias + 32 * b0), r0v);
                    i8::quad_values(sums.data + static_cast<size_t>(b0 + 1) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * (b0 + 1)),
                                    vector::load_unaligned(a.lin.bias + 32 * (b0 + 1)), r1v);
                    silu_f32_4(r0v);
                    silu_f32_4(r1v);
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::vectors(v_dst + static_cast<size_t>(r0 + r) * rtp::kGauE)[h] =
                            vector::to_float16(r0v[r], r1v[r]);
                    }
                }
                for (int h = 0; h < 2; h++) {
                    const int b0 = 32 + 2 * h;
                    Vector<float> r0v[4], r1v[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b0) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b0),
                                    vector::load_unaligned(a.lin.bias + 32 * b0), r0v);
                    i8::quad_values(sums.data + static_cast<size_t>(b0 + 1) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * (b0 + 1)),
                                    vector::load_unaligned(a.lin.bias + 32 * (b0 + 1)), r1v);
                    silu_f32_4(r0v);
                    silu_f32_4(r1v);
                    const Vector<float> g0_0 = vector::load_unaligned(a.meta.gamma0 + 64 * h);
                    const Vector<float> g0_1 = vector::load_unaligned(a.meta.gamma0 + 64 * h + 32);
                    const Vector<float> b0_0 = vector::load_unaligned(a.meta.beta0 + 64 * h);
                    const Vector<float> b0_1 = vector::load_unaligned(a.meta.beta0 + 64 * h + 32);
                    const Vector<float> g1_0 = vector::load_unaligned(a.meta.gamma1 + 64 * h);
                    const Vector<float> g1_1 = vector::load_unaligned(a.meta.gamma1 + 64 * h + 32);
                    const Vector<float> b1_0 = vector::load_unaligned(a.meta.beta1 + 64 * h);
                    const Vector<float> b1_1 = vector::load_unaligned(a.meta.beta1 + 64 * h + 32);
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::vectors(q_dst + static_cast<size_t>(r0 + r) * rtp::kGauS)[h] =
                            vector::to_float16(r0v[r] * g0_0 + b0_0, r1v[r] * g0_1 + b0_1);
                        vector::vectors(k_dst + static_cast<size_t>(r0 + r) * rtp::kGauS)[h] =
                            vector::to_float16(r0v[r] * g1_0 + b1_0, r1v[r] * g1_1 + b1_1);
                    }
                }
            } else if constexpr (kOut == HeadLinOut::kGauOAddRes) {
                static_assert(kBlocks == 8);
                const auto * residual = reinterpret_cast<const _Float16 *>(a.template read<SrcBPort>());
                auto * dst = reinterpret_cast<_Float16 *>(a.template write<DstPort>());
                for (int h = 0; h < 4; h++) {
                    Vector<float> r0v[4], r1v[4];
                    i8::quad_values(sums.data + static_cast<size_t>(2 * h) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 64 * h),
                                    vector::load_unaligned(a.lin.bias + 64 * h), r0v);
                    i8::quad_values(sums.data + static_cast<size_t>(2 * h + 1) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 64 * h + 32),
                                    vector::load_unaligned(a.lin.bias + 64 * h + 32), r1v);
                    const Vector<float> rs0 = vector::load_unaligned(a.meta.res_scale + 64 * h);
                    const Vector<float> rs1 = vector::load_unaligned(a.meta.res_scale + 64 * h + 32);
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        const VectorPair<float> res =
                            vector::to_float32(vector::vectors(residual + static_cast<size_t>(r0 + r) * 256)[h]);
                        vector::vectors(dst + static_cast<size_t>(r0 + r) * 256)[h] =
                            vector::to_float16(r0v[r] + res.low() * rs0, r1v[r] + res.high() * rs1);
                    }
                }
            } else if constexpr (kOut == HeadLinOut::kClsXySplit) {
                static_assert(kBlocks == 42);
                float * x_dst = a.simcc_x;
                float * y_dst = a.simcc_y;
                for (int b = 0; b < 18; b++) {
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b),
                                    vector::load_unaligned(a.lin.bias + 32 * b), rows);
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::store_unaligned(x_dst + static_cast<size_t>(r0 + r) * rtp::kSimccX + 32 * b, rows[r]);
                    }
                }
                for (int b = 18; b < 42; b++) {
                    Vector<float> rows[4];
                    i8::quad_values(sums.data + static_cast<size_t>(b) * i8::kSumVectors, quad_idx, rsc,
                                    vector::load_unaligned(a.lin.col_scales + 32 * b),
                                    vector::load_unaligned(a.lin.bias + 32 * b), rows);
                    const int c = 32 * (b - 18);
                    for (int r = 0; r < 4; r++) {
                        if (r0 + r >= a.rows) break;
                        vector::store_unaligned(y_dst + static_cast<size_t>(r0 + r) * rtp::kSimccY + c, rows[r]);
                    }
                }
            }
        }
    }
};

struct HeadLinUnits {
    static int units(const HeadLinArgs & a) { return (a.rows + 63) / 64; }
};

template <class Uses, int kK, int kN, HeadLinOut kOut>
using HeadLinPipe = schedule::Pipeline<
    Uses,
    schedule::Chain<schedule::Stage<QuantHeadLinIn<Uses, kK>, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<2>>,
                    schedule::Stage<MulHeadLin<Uses, kK, kN>, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<WriteHeadLinOut<Uses, kN, kOut>, schedule::OnWorkers<1>, schedule::Split<4>>>,
    HeadLinUnits>;

// 5e. 100% VTCM-resident HMX FP16 GAU Attention: y = u * (ReLU^2(Q @ K^T / sqrt(128)) @ V)
struct GauAttnArgs {
    int batch = 1;
};

using PackGauKvUses =
    schedule::Placed<GauAttnArgs, Reads<SrcPort>, Reads<SrcBPort>, Writes<GauKTilesPort>, Writes<GauVTilesPort>>;
using GauCoreUses = schedule::Placed<GauAttnArgs, Reads<SrcPort>, Reads<SrcBPort>, Reads<GauKTilesPort>,
                                     Reads<GauVTilesPort>, Writes<DstPort>>;

struct OneGauPackUnit {
    static int units(const GauAttnArgs &) { return 1; }
};

struct PackGauKvStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const PackGauKvUses & a, schedule::Part<kParts> part) {
        const auto * k_src = reinterpret_cast<const _Float16 *>(a.read<SrcPort>());
        const auto * v_src = reinterpret_cast<const _Float16 *>(a.read<SrcBPort>());
        const int total = a.batch * kGauBlocks;
        const int u0 = total * part.index / kParts;
        const int u1 = total * (part.index + 1) / kParts;
        if (u0 >= u1) return;

        auto * k_all = vector::vectors(reinterpret_cast<_Float16 *>(a.write<GauKTilesPort>()));
        auto * v_all = vector::vectors(reinterpret_cast<_Float16 *>(a.write<GauVTilesPort>()));
        const Vector<_Float16> zero = Vector<_Float16>::zero();

        for (int u = u0; u < u1; u++) {
            const int bi = fast_div<kGauBlocks>(u);
            const int block = u - bi * kGauBlocks;
            const int t0 = 32 * block;
            const _Float16 * k_b = k_src + static_cast<size_t>(bi) * rtp::kKeypoints * rtp::kGauS;
            const _Float16 * v_b = v_src + static_cast<size_t>(bi) * rtp::kKeypoints * rtp::kGauE;

            Vector<_Float16> * k_dst =
                k_all + (static_cast<size_t>(bi) * kGauBlocks + block) * kGauDTiles * kVecsPerTile;
            for (int pair = 0; pair < 2; pair++) {
                Vector<_Float16> * k0 = k_dst + static_cast<size_t>(2 * pair + 0) * kVecsPerTile;
                Vector<_Float16> * k1 = k_dst + static_cast<size_t>(2 * pair + 1) * kVecsPerTile;
                for (int line = 0; line < 16; line++) {
                    const int re = t0 + 2 * line;
                    const int ro = t0 + 2 * line + 1;
                    const Vector<_Float16> ev =
                        (re < rtp::kKeypoints) ? vector::vectors(k_b + static_cast<size_t>(re) * rtp::kGauS)[pair]
                                               : zero;
                    const Vector<_Float16> od =
                        (ro < rtp::kKeypoints) ? vector::vectors(k_b + static_cast<size_t>(ro) * rtp::kGauS)[pair]
                                               : zero;
                    const VectorPair<_Float16> p = fp16::lines_of_rows(ev, od);
                    k0[line] = p.low();
                    k1[line] = p.high();
                }
            }

            Vector<_Float16> * v_b_dst = v_all + static_cast<size_t>(bi) * kGauETiles * kGauBlocks * kVecsPerTile;
            fp16::Words vw[32];
            for (int ep = 0; ep < 8; ep++) {
                for (int r = 0; r < 32; r++) {
                    const int row = t0 + r;
                    vw[r] = (row < rtp::kKeypoints)
                                ? vector::reinterpret<uint32_t>(
                                      vector::vectors(v_b + static_cast<size_t>(row) * rtp::kGauE)[ep])
                                : fp16::Words::zero();
                }
                Vector<_Float16> * v0 =
                    v_b_dst + (static_cast<size_t>(2 * ep + 0) * kGauBlocks + block) * kVecsPerTile;
                Vector<_Float16> * v1 =
                    v_b_dst + (static_cast<size_t>(2 * ep + 1) * kGauBlocks + block) * kVecsPerTile;
                fp16::transpose_rows(vw, v0, v1);
            }
        }
    }
};

using PackGauKvPipe = schedule::Pipeline<
    PackGauKvUses,
    schedule::Chain<schedule::Stage<PackGauKvStage, schedule::OnWorkers<0>, schedule::Split<kWorkers>>>,
    OneGauPackUnit>;

struct GauQSlot : fp16::Buffer<kGauDTiles + 1> {};
struct GauScoreSlot : fp16::Buffer<kGauBlocks> {};
struct GauProbSlot : fp16::Buffer<kGauBlocks + 1> {};
struct GauOutSlot : fp16::Buffer<kGauETiles> {};

struct GauPackQStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const GauCoreUses & a, schedule::Unit unit, schedule::Out<GauQSlot> q_slot) {
        const auto * q_src = reinterpret_cast<const _Float16 *>(a.read<SrcBPort>());
        const int bi = fast_div<kGauBlocks>(unit.index);
        const int qb = unit.index - bi * kGauBlocks;
        const int t0 = 32 * qb;
        const _Float16 * q_b = q_src + static_cast<size_t>(bi) * rtp::kKeypoints * rtp::kGauS;
        fp16::Words qw[32];
        for (int pair = 0; pair < 2; pair++) {
            for (int r = 0; r < 32; r++) {
                const int row = t0 + r;
                qw[r] = (row < rtp::kKeypoints)
                            ? vector::reinterpret<uint32_t>(
                                  vector::vectors(q_b + static_cast<size_t>(row) * rtp::kGauS)[pair])
                            : fp16::Words::zero();
            }
            fp16::transpose_rows(qw, q_slot.data + static_cast<size_t>(2 * pair + 0) * kVecsPerTile,
                                 q_slot.data + static_cast<size_t>(2 * pair + 1) * kVecsPerTile);
        }
        fp16::write_output_block(q_slot.data + static_cast<size_t>(kGauDTiles) * kVecsPerTile,
                                 Vector<float>::splat(0.08838834764831845f));  // 1 / sqrt(128)
    }
};

struct GauScoresStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const GauCoreUses & a, schedule::Unit unit, schedule::In<GauQSlot> q_slot,
                    schedule::Out<GauScoreSlot> scores) {
        const int bi = fast_div<kGauBlocks>(unit.index);
        const auto * k_all = vector::vectors(reinterpret_cast<const _Float16 *>(a.read<GauKTilesPort>()));
        const Vector<_Float16> * k_b = k_all + static_cast<size_t>(bi) * kGauBlocks * kGauDTiles * kVecsPerTile;
        tile::clear_fp16_accumulator();
        tile::attention::multiply_keys(k_b, q_slot.data, kGauDTiles, kGauBlocks, scores.data);
    }
};

struct GauReluSqStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<GauScoreSlot> scores, schedule::Out<GauProbSlot> probs) {
        const Vector<_Float16> zero = Vector<_Float16>::zero();
        constexpr int kTailValid = rtp::kKeypoints - 32 * (kGauBlocks - 1);  // 5
        const Vector<uint32_t> lo_mask = Vector<uint32_t>::splat(0x0000FFFFu);

        for (int kb = 0; kb < kGauBlocks - 1; kb++) {
            const Vector<_Float16> * src = scores.data + static_cast<size_t>(kb) * kVecsPerTile;
            Vector<_Float16> * dst = probs.data + static_cast<size_t>(kb) * kVecsPerTile;
#pragma clang loop unroll(full)
            for (int line = 0; line < 16; line++) {
                const Vector<_Float16> r = vector::max(src[line], zero);
                dst[line] = r * r;
            }
        }
        {
            const Vector<_Float16> * src = scores.data + static_cast<size_t>(kGauBlocks - 1) * kVecsPerTile;
            Vector<_Float16> * dst = probs.data + static_cast<size_t>(kGauBlocks - 1) * kVecsPerTile;
            for (int line = 0; line < 16; line++) {
                if (2 * line >= kTailValid) {
                    dst[line] = zero;
                } else {
                    Vector<_Float16> v = vector::max(src[line], zero);
                    if (2 * line + 1 >= kTailValid) {
                        v = vector::reinterpret<_Float16>(vector::reinterpret<uint32_t>(v) & lo_mask);
                    }
                    dst[line] = v * v;
                }
            }
        }
        fp16::write_output_block(probs.data + static_cast<size_t>(kGauBlocks) * kVecsPerTile,
                                 Vector<float>::splat(1.0f));
    }
};

struct GauValuesStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const GauCoreUses & a, schedule::Unit unit, schedule::In<GauProbSlot> probs,
                    schedule::Out<GauOutSlot> out_slot) {
        const int bi = fast_div<kGauBlocks>(unit.index);
        const auto * v_all = vector::vectors(reinterpret_cast<const _Float16 *>(a.read<GauVTilesPort>()));
        const Vector<_Float16> * v_b = v_all + static_cast<size_t>(bi) * kGauETiles * kGauBlocks * kVecsPerTile;
        tile::clear_fp16_accumulator();
        tile::attention::multiply_values(v_b, static_cast<size_t>(kGauBlocks) * kVecsPerTile, probs.data, kGauETiles,
                                         kGauBlocks, out_slot.data);
    }
};

struct GauUnpackMulUStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const GauCoreUses & a, schedule::Unit unit, schedule::In<GauOutSlot> out_slot) {
        const auto * u_src = reinterpret_cast<const _Float16 *>(a.read<SrcPort>());
        auto * y_dst = reinterpret_cast<_Float16 *>(a.write<DstPort>());
        const int bi = fast_div<kGauBlocks>(unit.index);
        const int qb = unit.index - bi * kGauBlocks;
        const int t0 = 32 * qb;
        const int valid = std::min(32, rtp::kKeypoints - t0);
        const _Float16 * u_b = u_src + static_cast<size_t>(bi) * rtp::kKeypoints * rtp::kGauE;
        _Float16 * y_b = y_dst + static_cast<size_t>(bi) * rtp::kKeypoints * rtp::kGauE;

        fp16::Words rows[32];
        for (int ep = 0; ep < 8; ep++) {
            fp16::untranspose_rows(out_slot.data + static_cast<size_t>(2 * ep + 0) * kVecsPerTile,
                                   out_slot.data + static_cast<size_t>(2 * ep + 1) * kVecsPerTile, rows);
            for (int r = 0; r < valid; r++) {
                const Vector<_Float16> av = vector::reinterpret<_Float16>(rows[r]);
                const Vector<_Float16> uv = vector::vectors(u_b + static_cast<size_t>(t0 + r) * rtp::kGauE)[ep];
                vector::vectors(y_b + static_cast<size_t>(t0 + r) * rtp::kGauE)[ep] = av * uv;
            }
        }
    }
};

struct GauCoreUnits {
    static int units(const GauAttnArgs & a) { return a.batch * kGauBlocks; }
};

using GauCorePipe = schedule::Pipeline<
    GauCoreUses,
    schedule::Chain<schedule::Stage<GauPackQStage, schedule::OnWorkers<0>, schedule::Ring<2>>,
                    schedule::Stage<GauScoresStage, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<GauReluSqStage, schedule::OnWorkers<1>, schedule::Ring<2>>,
                    schedule::Stage<GauValuesStage, schedule::OnDriver<1>, schedule::Ring<2>>,
                    schedule::Stage<GauUnpackMulUStage, schedule::OnWorkers<2>>>,
    GauCoreUnits>;

// ===========================================================================
// GRAPH 4: Stage34HeadGraph (kMaxB=8 -> B=1..8 IN ONE PASS! Stage 3 + Stage 4 + 100% VTCM RTMCCHead!)
// ===========================================================================
struct HeadDyCount {
    static constexpr int count(const BatchValues &) { return 7; }
};

struct UnpackS4Of {
    static UnpackS4Args of(const BatchValues & v) { return {v.batch}; }
};

struct Final7Of {
    static Final7Args of(const BatchValues & v, int dy) { return {v.final_conv, v.batch, dy}; }
};

struct FinalNormOf {
    static FinalNormArgs of(const BatchValues & v) { return {v.final_conv, v.meta, v.batch}; }
};

struct Mlp1Of {
    static HeadLinArgs of(const BatchValues & v) {
        return {v.linears[0], v.meta, v.batch * rtp::kKeypoints, nullptr, nullptr};
    }
};

struct GauUvOf {
    static HeadLinArgs of(const BatchValues & v) {
        return {v.linears[1], v.meta, v.batch * rtp::kKeypoints, nullptr, nullptr};
    }
};

struct GauAttnOf {
    static GauAttnArgs of(const BatchValues & v) { return {v.batch}; }
};

struct GauOOf {
    static HeadLinArgs of(const BatchValues & v) {
        return {v.linears[2], v.meta, v.batch * rtp::kKeypoints, nullptr, nullptr};
    }
};

struct ClsXyOf {
    static HeadLinArgs of(const BatchValues & v) {
        return {v.linears[3], v.meta, v.batch * rtp::kKeypoints, v.simcc_x, v.simcc_y};
    }
};

struct Stage34HeadDef {
    static constexpr int kMaxB = 8;
    static constexpr size_t kMaxTokens = static_cast<size_t>(kMaxB) * rtp::kKeypoints;
    using V = BatchValues;

    struct S3In : FixedTensor<16 * kMaxB * kT4 * kTileB> {};
    struct S3Short : FixedTensor<8 * kMaxB * kT4 * kTileB> {};
    struct S3Main : FixedTensor<8 * kMaxB * kT4 * kTileB> {};
    struct S3TmpA : FixedTensor<8 * kMaxB * kT4 * kTileB> {};
    struct S3TmpB : FixedTensor<8 * kMaxB * kT4 * kTileB> {};
    struct S3Cat : FixedTensor<16 * kMaxB * kT4 * kTileB> {};
    struct S3CaTmp : FixedTensor<kMaxB * 512 * sizeof(float)> {};
    struct S3Out : FixedTensor<16 * kMaxB * kT4 * kTileB> {};

    struct S4In : FixedTensor<32 * kMaxB * kT5 * kTileB> {};
    struct SppMid : FixedTensor<16 * kMaxB * kT5 * kTileB> {};
    struct SppCat : FixedTensor<64 * kMaxB * kT5 * kTileB> {};
    struct S4SppOut : FixedTensor<32 * kMaxB * kT5 * kTileB> {};
    struct S4Short : FixedTensor<16 * kMaxB * kT5 * kTileB> {};
    struct S4Main : FixedTensor<16 * kMaxB * kT5 * kTileB> {};
    struct S4TmpA : FixedTensor<16 * kMaxB * kT5 * kTileB> {};
    struct S4TmpB : FixedTensor<16 * kMaxB * kT5 * kTileB> {};
    struct S4Cat : FixedTensor<32 * kMaxB * kT5 * kTileB> {};
    struct S4CaTmp : FixedTensor<kMaxB * 1024 * sizeof(float)> {};
    struct S4Out : FixedTensor<32 * kMaxB * kT5 * kTileB> {};

    // 100% VTCM-resident Head tensors (ZERO DDR spill between Stage 4 and SimCC output!)
    struct S4Flat : FixedTensor<kMaxB * rtp::kFeatSpatial * 1024> {};
    struct FinalAcc : FixedTensor<kMaxB * rtp::kFeatSpatial * rtp::kKeypointsPad * sizeof(int32_t)> {};
    struct MlpIn : FixedTensor<kMaxTokens * 128 * sizeof(_Float16)> {};
    struct XMlp : FixedTensor<kMaxTokens * rtp::kHidden * sizeof(_Float16)> {};
    struct HLn : FixedTensor<kMaxTokens * rtp::kHidden * sizeof(_Float16)> {};
    struct GauU : FixedTensor<kMaxTokens * rtp::kGauE * sizeof(_Float16)> {};
    struct GauV : FixedTensor<kMaxTokens * rtp::kGauE * sizeof(_Float16)> {};
    struct GauQ : FixedTensor<kMaxTokens * rtp::kGauS * sizeof(_Float16)> {};
    struct GauK : FixedTensor<kMaxTokens * rtp::kGauS * sizeof(_Float16)> {};
    struct GauKTiles : FixedTensor<kMaxB * kGauBlocks * kGauDTiles * kTileB> {};
    struct GauVTiles : FixedTensor<kMaxB * kGauETiles * kGauBlocks * kTileB> {};
    struct GauY : FixedTensor<kMaxTokens * rtp::kGauE * sizeof(_Float16)> {};
    struct XOut : FixedTensor<kMaxTokens * rtp::kHidden * sizeof(_Float16)> {};

    using Stage40Seq = schedule::Sequence<
        schedule::Serial<DeclareTensors<V, S4In>>,
        schedule::Bound<Conv3x3SiluUpdPipe<kW4, 2, 16, 16, 0, kConv3x3TU<16>, kFastSilu>,
                        Conv3x3Of<V, 45, kH4, kW4, 2>, S3Out, S4In>,
        schedule::Bound<Conv3x3SiluUpdPipe<kW4, 2, 16, 16, 16, kConv3x3TU<16>, kFastSilu>,
                        Conv3x3Of<V, 45, kH4, kW4, 2>, S3Out, S4In>>;

    using Seq = schedule::Sequence<
        schedule::Bound<DmaLoadPlanesPipe, BatchDmaOf<&V::s3_in_ddr, 16, kT4, true>, S3In>,
        typename CspLayerBuilder<V, kH4, kW4, 16, 8, 16, 6, true, true, kMaxB, 30, 9, 9, 2,
                                 S3In, S3Short, S3Main, S3TmpA, S3TmpB, S3Cat, S3CaTmp, S3Out, kFastSilu>::Seq,
        Stage40Seq,
        typename SppBottleneckBuilder<V, kH5, kW5, 32, 46, S4In, SppMid, SppCat, S4SppOut, kFastSilu>::Seq,
        typename CspLayerBuilder<V, kH5, kW5, 32, 16, 32, 3, false, true, kMaxB, 48, 15, 0, 3,
                                 S4SppOut, S4Short, S4Main, S4TmpA, S4TmpB, S4Cat, S4CaTmp, S4Out, kFastSilu>::Seq,
        // Fused 100% VTCM RTMCCHead (ZERO DDR!)
        schedule::Bound<UnpackS4Pipe, UnpackS4Of, S4Out, S4Flat>,
        schedule::Serial<DeclareTensors<V, FinalAcc>>,
        schedule::Repeat<HeadDyCount, schedule::Bound<Final7Pipe, Final7Of, S4Flat, FinalAcc>>,
        schedule::Bound<FinalNormPipe, FinalNormOf, FinalAcc, MlpIn>,
        schedule::Bound<HeadLinPipe<Mlp1Uses, 128, rtp::kHidden, HeadLinOut::kMlpScaleNorm>, Mlp1Of, MlpIn, XMlp, HLn>,
        schedule::Bound<HeadLinPipe<GauUvUses, rtp::kHidden, 2 * rtp::kGauE + rtp::kGauS, HeadLinOut::kGauUvSiluSplit>,
                        GauUvOf, HLn, GauU, GauV, GauQ, GauK>,
        schedule::Bound<PackGauKvPipe, GauAttnOf, GauK, GauV, GauKTiles, GauVTiles>,
        schedule::Bound<GauCorePipe, GauAttnOf, GauU, GauQ, GauKTiles, GauVTiles, GauY>,
        schedule::Bound<HeadLinPipe<GauOUses, rtp::kGauE, rtp::kHidden, HeadLinOut::kGauOAddRes>, GauOOf, GauY, XMlp,
                        XOut>,
        schedule::Bound<HeadLinPipe<ClsXyUses, rtp::kHidden, rtp::kSimccXY, HeadLinOut::kClsXySplit>, ClsXyOf, XOut>>;

    struct Layout : StaticLayout<V> {};
    using Graph = schedule::Graph<V, Layout, Seq>;
};

BatchValues make_batch_values(const LoadedModel & m, Workspace & ws, int b0, int cur_b, float * simcc_x,
                              float * simcc_y) {
    BatchValues v{};
    v.batch = cur_b;
    v.s1_in_ddr = ws.s1_in.get() + static_cast<size_t>(b0) * kS1InImgB;
    v.s2_in_ddr = ws.s2_in.get() + static_cast<size_t>(b0) * kS2InImgB;
    v.s3_in_ddr = ws.s3_in.get() + static_cast<size_t>(b0) * kS3InImgB;
    v.simcc_x = simcc_x + static_cast<size_t>(b0) * rtp::kKeypoints * rtp::kSimccX;
    v.simcc_y = simcc_y + static_cast<size_t>(b0) * rtp::kKeypoints * rtp::kSimccY;
    std::memcpy(v.convs, m.convs, sizeof(v.convs));
    std::memcpy(v.dws, m.dws, sizeof(v.dws));
    std::memcpy(v.adds, m.adds, sizeof(v.adds));
    std::memcpy(v.cas, m.cas, sizeof(v.cas));
    v.final_conv = m.final_conv;
    std::memcpy(v.linears, m.linears, sizeof(v.linears));
    v.meta = m.meta;
    return v;
}

template <class Def>
runtime::Status run_batched(const schedule::GraphUse & use, const LoadedModel & m, Workspace & ws, int total_b,
                            float * simcc_x, float * simcc_y) {
    for (int b0 = 0; b0 < total_b;) {
        const int rem = total_b - b0;
        const int chunks = (rem + Def::kMaxB - 1) / Def::kMaxB;
        const int cur_b = (rem + chunks - 1) / chunks;
        const BatchValues v = make_batch_values(m, ws, b0, cur_b, simcc_x, simcc_y);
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

    // Phase 1: UDMA RGB + streamed 4-row Stem + Stage 1.0 across ALL crops (weights loaded ONCE!)
    {
        P1Values v{};
        v.batch = a.batch;
        v.images = a.images;
        v.s1_in_ddr = ws->s1_in.get();
        std::memcpy(v.convs, m.convs, sizeof(v.convs));
        if (auto s = Phase1Graph::run(use, v); !s) return s;
    }

    // Batched Backbone + 100% VTCM Fused Stage34+RTMCCHead (1 pass for B=1..6 / B=1..8!)
    if (auto s = run_batched<Stage1Def>(use, m, *ws, a.batch, a.simcc_x, a.simcc_y); !s) return s;
    if (auto s = run_batched<Stage2Def>(use, m, *ws, a.batch, a.simcc_x, a.simcc_y); !s) return s;
    return run_batched<Stage34HeadDef>(use, m, *ws, a.batch, a.simcc_x, a.simcc_y);
}

}  // namespace benzene::models::rtmpose
