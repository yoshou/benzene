#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/cspnext/graphs.h"
#include "dsp/models/rtmdet/graphs.h"
#include "dsp/schedule/graph.h"
#include "dsp/tile/cnn_int8.h"
#include "benzene/protocol.h"

namespace benzene::models::rtmdet {
namespace {

using namespace cspnext;
namespace rtm = protocol::rtmdet;
namespace cnn = tile::cnn_int8;

inline constexpr auto kP1StemLayout = make_stream_layout<4>({{
    {0, 1 * cnn::packed_weight_column_bytes<1>(), 1 * kBiasBytes},
    {1, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasBytes},
    {2, 2 * cnn::packed_weight_column_bytes<9>(), 2 * kBiasBytes},
    {3, 3 * cnn::packed_weight_column_bytes<18>(), 3 * kBiasBytes},
}});

struct P1StemStream : ResidentConvStream<BackboneValues, 4, kP1StemLayout> {};

struct P1StemFeed {
    static schedule::StreamFeed<P1StemStream> of(const BackboneValues & v) { return {&v, 1}; }
};

struct C3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const BackboneValues & v) { return v.c3_ddr; }
};
struct C4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const BackboneValues & v) { return v.c4_ddr; }
};
struct C5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const BackboneValues & v) { return v.c5_ddr; }
};

struct S2InDdr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const BackboneValues & v) { return static_cast<size_t>(v.batch) * kS2InImgBytes; }
};
struct S3InDdr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const BackboneValues & v) { return static_cast<size_t>(v.batch) * kS3InImgBytes; }
};

struct P1RgbStrip : FixedTensor<cnn::round_up_tile(140 * kW0 * 3 + 128)> {};
struct P1Stem0Buf : FixedTensor<360 * kTileBytes> {};
struct P1Stem1Buf : FixedTensor<340 * kTileBytes> {};
struct P1Stem2Buf : FixedTensor<2 * 340 * kTileBytes> {};
struct P1S1Buf : FixedTensor<3 * kT2 * kTileBytes> {};
struct P1S1Main : FixedTensor<2 * kT2 * kTileBytes> {};
struct P1S1Short : FixedTensor<2 * kT2 * kTileBytes> {};
struct P1S1TmpA : FixedTensor<2 * kT2 * kTileBytes> {};
struct P1S1TmpB : FixedTensor<2 * kT2 * kTileBytes> {};
struct P1S1Cat : FixedTensor<4 * kT2 * kTileBytes> {};
struct P1S1CaTmp : FixedTensor<128 * sizeof(float)> {};
struct P1S1Out : FixedTensor<3 * kT2 * kTileBytes> {};
struct P1S2In : FixedTensor<6 * kT3 * kTileBytes> {};

constexpr int kS2MaxB = 3;
struct S2In : FixedTensor<6 * kS2MaxB * kT3 * kTileBytes> {};
struct S2Main : FixedTensor<3 * kS2MaxB * kT3 * kTileBytes> {};
struct S2Short : FixedTensor<3 * kS2MaxB * kT3 * kTileBytes> {};
struct S2TmpA : FixedTensor<3 * kS2MaxB * kT3 * kTileBytes> {};
struct S2TmpB : FixedTensor<3 * kS2MaxB * kT3 * kTileBytes> {};
struct S2Cat : FixedTensor<6 * kS2MaxB * kT3 * kTileBytes> {};
struct S2CaTmp : FixedTensor<kS2MaxB * 192 * sizeof(float)> {};
struct C3Buf : FixedTensor<6 * kS2MaxB * kT3 * kTileBytes> {};
struct S3In : FixedTensor<12 * kS2MaxB * kT4 * kTileBytes> {};

constexpr int kS34MaxB = 5;
struct S3In34 : FixedTensor<12 * kS34MaxB * kT4 * kTileBytes> {};
struct S3Main : FixedTensor<6 * kS34MaxB * kT4 * kTileBytes> {};
struct S3Short : FixedTensor<6 * kS34MaxB * kT4 * kTileBytes> {};
struct S3TmpA : FixedTensor<6 * kS34MaxB * kT4 * kTileBytes> {};
struct S3TmpB : FixedTensor<6 * kS34MaxB * kT4 * kTileBytes> {};
struct S3Cat : FixedTensor<12 * kS34MaxB * kT4 * kTileBytes> {};
struct S3CaTmp : FixedTensor<kS34MaxB * 384 * sizeof(float)> {};
struct C4Buf : FixedTensor<12 * kS34MaxB * kT4 * kTileBytes> {};
struct S4In : FixedTensor<24 * kS34MaxB * kT5 * kTileBytes> {};
struct SppMid : FixedTensor<12 * kS34MaxB * kT5 * kTileBytes> {};
struct SppCat : FixedTensor<48 * kS34MaxB * kT5 * kTileBytes> {};
struct S4SppOut : FixedTensor<24 * kS34MaxB * kT5 * kTileBytes> {};
struct S4Main : FixedTensor<12 * kS34MaxB * kT5 * kTileBytes> {};
struct S4Short : FixedTensor<12 * kS34MaxB * kT5 * kTileBytes> {};
struct S4TmpA : FixedTensor<12 * kS34MaxB * kT5 * kTileBytes> {};
struct S4TmpB : FixedTensor<12 * kS34MaxB * kT5 * kTileBytes> {};
struct S4Cat : FixedTensor<24 * kS34MaxB * kT5 * kTileBytes> {};
struct S4CaTmp : FixedTensor<kS34MaxB * 768 * sizeof(float)> {};
struct C5Buf : FixedTensor<24 * kS34MaxB * kT5 * kTileBytes> {};

struct BackboneLayout {
    static constexpr BackboneValues planned() {
        BackboneValues v{};
        v.batch = rtm::kMaxBatch;
        return v;
    }
    template <class T>
    static constexpr size_t bytes(const BackboneValues &, const T *) {
        return T::bytes();
    }
};

struct P1BatchCount {
    static constexpr int count(const BackboneValues & v) { return v.batch; }
};

struct P1ImgScope {
    int batch = 1;
    int bi = 0;
    const uint8_t * image = nullptr;
    const ConvRef * convs = nullptr;
    const DwRef * dws = nullptr;
    const AddRef * adds = nullptr;
    const CaRef * cas = nullptr;
};

struct P1ImgOf {
    static constexpr P1ImgScope of(const BackboneValues & v, int bi) {
        return {1, bi, v.images + static_cast<size_t>(bi) * rtm::kImageBytes, v.convs, v.dws, v.adds, v.cas};
    }
};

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

struct P1Stem0Of {
    static RowStem0Args of(const P1StripScope & v) {
        return {
            v.y_rgb_lo, v.y0_lo, v.h0, 360 * kTileBytes,   kP1StemLayout.off[0].w_off, kP1StemLayout.off[0].bias_off,
            124,        116,     104,  v.img->convs[0].aux};
    }
};

struct P1Stem1Of {
    static RowStemMidArgs of(const P1StripScope & v) {
        return {v.img->convs[1].pad_codes,
                v.h1,
                v.y1_lo - v.y0_lo,
                v.h0,
                340 * kTileBytes,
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
                340 * kTileBytes,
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
                340 * kTileBytes,
                static_cast<size_t>(kT2) * kTileBytes,
                340 * kTileBytes,
                static_cast<size_t>(kT2) * kTileBytes,
                0,
                0,
                static_cast<size_t>(v.s) * 80,
                kP1StemLayout.off[3].w_off,
                kP1StemLayout.off[3].bias_off};
    }
};

struct P1StoreS2InOf {
    static DmaPlanesArgs of(const P1ImgScope & v) {
        return {static_cast<size_t>(v.bi) * kS2InImgBytes, 1, 6, static_cast<size_t>(kT3) * kTileBytes,
                static_cast<size_t>(kT3) * kTileBytes,     0};
    }
};

struct P1Stem0SiluOf {
    static LutInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[0].aux, v.h0 * quads_per_row(kW1), 360 * kTileBytes, 0, 0};
    }
};

struct P1Stem1SiluOf {
    static LutInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[1].aux, v.h1 * quads_per_row(kW1), 340 * kTileBytes, 0, 0};
    }
};

struct P1Stem2SiluOf {
    static LutInplaceArgs of(const P1StripScope & v) {
        return {v.img->convs[2].aux, v.h2 * quads_per_row(kW1), 340 * kTileBytes, 0, 0};
    }
};

using P1ImgSeq = schedule::Sequence<
    schedule::Serial<DeclareTensors<P1ImgScope, P1S1Buf>>,
    schedule::Repeat<
        P1StripCount,
        schedule::With<
            P1StripOf, schedule::Bound<DmaRgbStripPipe, P1RgbDmaOf, P1RgbStrip>,
            schedule::Bound<RowStem0Pipe<kH0, kW0, 1, 4, 20, P1StemStream>, P1Stem0Of, P1RgbStrip, P1Stem0Buf>,
            schedule::Bound<LutInplacePipe<1, 0, kFastSilu>, P1Stem0SiluOf, P1Stem0Buf>,
            schedule::Bound<RowStemMidPipe<kW1, 1, 4, 20, P1StemStream>, P1Stem1Of, P1Stem0Buf, P1Stem1Buf>,
            schedule::Bound<LutInplacePipe<1, 0, kFastSilu>, P1Stem1SiluOf, P1Stem1Buf>,
            schedule::Bound<RowStemMidPipe<kW1, 2, 4, 20, P1StemStream>, P1Stem2Of, P1Stem1Buf, P1Stem2Buf>,
            schedule::Bound<LutInplacePipe<2, 0, kFastSilu>, P1Stem2SiluOf, P1Stem2Buf>,
            schedule::Bound<StreamedConv3x3Pipe<kW1, 2, 2, 3, P1StemStream, 0, kConv3x3TU<2>, kFastSilu,
                                                PadMode::kQuad128, 1, 1, true>,
                            P1Stage10Of, P1Stem2Buf, P1S1Buf>>>,
    typename CspLayerBuilder<P1ImgScope, kH2, kW2, 3, 2, 3, 2, true, true, 1, 4, 0, 0, 0, P1S1Buf, P1S1Short, P1S1Main,
                             P1S1TmpA, P1S1TmpB, P1S1Cat, P1S1CaTmp, P1S1Out, kFastSilu>::Seq,
    Conv3x3SiluSeq<P1ImgScope, 11, kH2, kW2, 2, 3, 6, P1S1Out, P1S2In, kConv3x3TU<3>, kFastSilu>,
    schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, P1StoreS2InOf, P1S2In, S2InDdr>>;

using S2Scope = BatchChunkScope<BackboneValues>;
using S34Scope = BatchChunkScope<BackboneValues>;

using Stage40Seq = schedule::Sequence<
    schedule::Serial<DeclareTensors<S34Scope, S4In>>,
    schedule::Bound<Conv3x3Pipe<kW4, 2, 12, 12, 0, kConv3x3TU<12>, ActMode::kPc, PadMode::kQuad128, 1, 1, true>,
                    Conv3x3Of<S34Scope, 35, kH4, kW4, 2>, C4Buf, S4In>,
    schedule::Bound<Conv3x3Pipe<kW4, 2, 12, 12, 12, kConv3x3TU<12>, ActMode::kPc, PadMode::kQuad128, 1, 1, true>,
                    Conv3x3Of<S34Scope, 35, kH4, kW4, 2>, C4Buf, S4In>>;

using BackboneSequence = schedule::Sequence<
    schedule::Start<P1StemStream, P1StemFeed>, schedule::Serial<DeclareTensors<BackboneValues, S2InDdr>>,
    schedule::Repeat<P1BatchCount, schedule::With<P1ImgOf, P1ImgSeq>>,
    schedule::Serial<DeclareTensors<BackboneValues, S3InDdr>>,
    schedule::Repeat<
        BatchChunkCount<BackboneValues, kS2MaxB>,
        schedule::With<
            BatchChunkOf<BackboneValues, kS2MaxB>,
            schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<S2Scope, 6, kT3>, S2InDdr, S2In>,
            typename CspLayerBuilder<S2Scope, kH3, kW3, 6, 3, 6, 4, true, true, kS2MaxB, 12, 2, 2, 1, S2In, S2Short,
                                     S2Main, S2TmpA, S2TmpB, S2Cat, S2CaTmp, C3Buf, kFastSilu>::Seq,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, ChunkDmaOf<S2Scope, 6, kT3>, C3Buf, C3Ddr>,
            Conv3x3SiluSeq<S2Scope, 23, kH3, kW3, 2, 6, 12, C3Buf, S3In, 1, kFastSilu>,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kSource, true>, ChunkDmaOf<S2Scope, 12, kT4>, S3In,
                            S3InDdr>>>,
    schedule::Repeat<
        BatchChunkCount<BackboneValues, kS34MaxB>,
        schedule::With<
            BatchChunkOf<BackboneValues, kS34MaxB>,
            schedule::Bound<DmaLoadPlanesPipe<>, ChunkDmaOf<S34Scope, 12, kT4>, S3InDdr, S3In34>,
            typename CspLayerBuilder<S34Scope, kH4, kW4, 12, 6, 12, 4, true, true, kS34MaxB, 24, 6, 6, 2, S3In34,
                                     S3Short, S3Main, S3TmpA, S3TmpB, S3Cat, S3CaTmp, C4Buf, kFastSilu>::Seq,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, ChunkDmaOf<S34Scope, 12, kT4>, C4Buf, C4Ddr>,
            Stage40Seq,
            typename SppBottleneckBuilder<S34Scope, kH5, kW5, 24, 36, S4In, SppMid, SppCat, S4SppOut,
                                          ActMode::kPc>::Seq,
            typename CspLayerBuilder<S34Scope, kH5, kW5, 24, 12, 24, 2, false, true, kS34MaxB, 38, 10, 0, 3, S4SppOut,
                                     S4Short, S4Main, S4TmpA, S4TmpB, S4Cat, S4CaTmp, C5Buf, ActMode::kPc>::Seq,
            schedule::Bound<DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, ChunkDmaOf<S34Scope, 24, kT5>, C5Buf,
                            C5Ddr>>>>;

using BackboneGraph = schedule::Graph<BackboneValues, BackboneLayout, BackboneSequence>;

}

runtime::Status run_backbone(const schedule::GraphUse & use, const BackboneValues & a) {
    return BackboneGraph::run(use, a);
}

}
