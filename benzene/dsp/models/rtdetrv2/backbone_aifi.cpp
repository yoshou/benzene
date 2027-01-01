#include <cstddef>
#include <cstdint>

#include "dsp/kernels/planar_int8.h"
#include "dsp/kernels/w8a8_linear.h"
#include "dsp/models/rtdetrv2/graphs.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {
namespace {

namespace rtd = protocol::rtdetrv2;
namespace p8 = kernels::planar_int8;
namespace w8a8 = kernels::w8a8_linear;
using p8::DstPort;
using p8::kTileBytes;
using p8::kVecsPerTile;
using p8::SrcPort;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

constexpr int kAifiBlocks = 13;

struct AifiConvertArgs {
    const float * params;
    int ib;
    size_t plane_vecs;
};
struct AifiFp16Port : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {};
using AifiUnpackUses = schedule::Placed<AifiConvertArgs, Reads<SrcPort>, Writes<AifiFp16Port>>;
using AifiPackUses = schedule::Placed<AifiConvertArgs, Reads<AifiFp16Port>, Updates<DstPort>>;

struct AifiUnpackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const AifiUnpackUses & a, schedule::Part<kParts> part) {
        const int q0 = part.index * 25;
        const int q1 = q0 + 25;
        const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>());
        _Float16 * dst = a.write<AifiFp16Port>();
        const size_t ib_off = static_cast<size_t>(a.ib) * kT5 * kVecsPerTile;
        Vector<float> sc[8], off[8];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < 8; cb++) {
            sc[cb] = vector::load_unaligned(a.params + 32 * cb);
            off[cb] = vector::load_unaligned(a.params + 256 + 32 * cb);
        }
        for (int q = q0; q < q1; q++) {
            for (int h = 0; h < 4; h++) {
                Vector<float> f0[4], f1[4];
                w8a8::unpack_quad_to_4_f32(src[static_cast<size_t>(2 * h + 0) * a.plane_vecs + ib_off + q], sc[2 * h],
                                           off[2 * h], f0);
                w8a8::unpack_quad_to_4_f32(src[static_cast<size_t>(2 * h + 1) * a.plane_vecs + ib_off + q],
                                           sc[2 * h + 1], off[2 * h + 1], f1);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    vector::vectors(dst + static_cast<size_t>(4 * q + r) * rtd::kHidden)[h] =
                        vector::to_float16(f0[r], f1[r]);
                }
            }
        }
    }
};

struct AifiPackStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const AifiPackUses & a, schedule::Part<kParts> part) {
        const int q0 = part.index * 25;
        const int q1 = q0 + 25;
        const _Float16 * src = a.read<AifiFp16Port>();
        Vector<uint8_t> * dst = vector::vectors(a.write<DstPort>());
        const size_t ib_off = static_cast<size_t>(a.ib) * kT5 * kVecsPerTile;
        Vector<float> inv[8], zm[8];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < 8; cb++) {
            inv[cb] = vector::load_unaligned(a.params + 32 * cb);
            zm[cb] = vector::load_unaligned(a.params + 256 + 32 * cb) + 0.5f;
        }
        for (int q = q0; q < q1; q++) {
            const Vector<_Float16> * s0 = vector::vectors(src + static_cast<size_t>(4 * q + 0) * rtd::kHidden);
            const Vector<_Float16> * s1 = vector::vectors(src + static_cast<size_t>(4 * q + 1) * rtd::kHidden);
            const Vector<_Float16> * s2 = vector::vectors(src + static_cast<size_t>(4 * q + 2) * rtd::kHidden);
            const Vector<_Float16> * s3 = vector::vectors(src + static_cast<size_t>(4 * q + 3) * rtd::kHidden);
            for (int h = 0; h < 4; h++) {
                const VectorPair<float> f0 = vector::to_float32(s0[h]);
                const VectorPair<float> f1 = vector::to_float32(s1[h]);
                const VectorPair<float> f2 = vector::to_float32(s2[h]);
                const VectorPair<float> f3 = vector::to_float32(s3[h]);
                dst[static_cast<size_t>(2 * h + 0) * a.plane_vecs + ib_off + q] =
                    w8a8::quant_4_f32_to_quad(f0.low(), f1.low(), f2.low(), f3.low(), inv[2 * h], zm[2 * h]);
                dst[static_cast<size_t>(2 * h + 1) * a.plane_vecs + ib_off + q] = w8a8::quant_4_f32_to_quad(
                    f0.high(), f1.high(), f2.high(), f3.high(), inv[2 * h + 1], zm[2 * h + 1]);
            }
        }
    }
};

struct OneAifiUnit {
    static int units(const AifiConvertArgs &) { return 1; }
};

using AifiUnpackPipe =
    schedule::Pipeline<AifiUnpackUses,
                       schedule::Chain<schedule::Stage<AifiUnpackStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OneAifiUnit>;

using AifiPackPipe =
    schedule::Pipeline<AifiPackUses,
                       schedule::Chain<schedule::Stage<AifiPackStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OneAifiUnit>;

constexpr int chunk_cap(const AifiValues & a) {
    return (a.batch >= 2) ? 2 : 1;
}

struct C3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const AifiValues & a) { return a.c3_ddr; }
};
struct L4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const AifiValues & a) { return a.l4_ddr; }
};
struct L5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const AifiValues & a) { return a.l5_ddr; }
};

template <size_t kPerImgBytes>
struct ChunkVtcmTensor : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues & a) { return static_cast<size_t>(chunk_cap(a)) * kPerImgBytes; }
};

struct C3Buf : ChunkVtcmTensor<32 * kT4 * kTileBytes> {};
struct Mid8A : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct Mid8B : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct P4Tmp : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct Cat40 : ChunkVtcmTensor<16 * kT4 * kTileBytes> {};
struct Sub3 : ChunkVtcmTensor<32 * kT5 * kTileBytes> {};
struct Mid16_40 : ChunkVtcmTensor<16 * kT4 * kTileBytes> {};
struct Mid16_20A : ChunkVtcmTensor<16 * kT5 * kTileBytes> {};
struct Mid16_20B : ChunkVtcmTensor<16 * kT5 * kTileBytes> {};
struct C4Buf : ChunkVtcmTensor<64 * kT5 * kTileBytes> {};
struct P5In : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};
struct P5Enc : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};
struct L5Buf : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};
struct X2_40 : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct X1_40A : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct X1_40B : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct F4Buf : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct L4Buf : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};

struct AifiX : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
};
struct AifiQ : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
};
struct AifiK : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
};
struct AifiV : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
};
struct AifiAttnOut : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
};
struct AifiY1 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
};
struct AifiH : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kFfnDim * sizeof(_Float16); }
};
struct AifiY2 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return rtd::kAifiTokens * rtd::kHidden * sizeof(_Float16); }
};
struct AifiKTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return w8a8::AttnKTiles<kAifiBlocks>::bytes(); }
};
struct AifiVTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const AifiValues &) { return w8a8::AttnVTiles<kAifiBlocks>::bytes(); }
};

struct AifiLayout {
    static constexpr AifiValues planned() {
        AifiValues v{};
        v.batch = rtd::kMaxBatch;
        return v;
    }
};

struct ChunkCount {
    static constexpr int count(const AifiValues & a) { return (a.batch + 1) / 2; }
};

struct ChunkItem {
    const AifiValues * root;
    int b0;
    int cur_b;
    int t4b;
    int t5b;
};

struct ChunkScope {
    static constexpr ChunkItem of(const AifiValues & a, int idx) {
        const int b0 = 2 * idx;
        const int cur_b = (a.batch - b0 >= 2) ? 2 : 1;
        return {&a, b0, cur_b, cur_b * kT4, cur_b * kT5};
    }
};

struct LoadC3Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kC3ImgBytes,
                c.cur_b,
                32,
                kT4 * kTileBytes,
                0,
                0,
                kT4 * kTileBytes,
                0,
                kC3ImgBytes};
    }
};

struct StoreP4TmpOf {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kL4ImgBytes,
                c.cur_b,
                8,
                kT4 * kTileBytes,
                0,
                0,
                kT4 * kTileBytes,
                0,
                kL4ImgBytes};
    }
};

struct LoadP4ToCat40Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kL4ImgBytes,     c.cur_b,          8, kT4 * kTileBytes, 0,
                static_cast<size_t>(8 * c.t4b) * kTileBytes, kT4 * kTileBytes, 0, kL4ImgBytes};
    }
};

struct StoreL5Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kL5ImgBytes,
                c.cur_b,
                8,
                kT5 * kTileBytes,
                0,
                0,
                kT5 * kTileBytes,
                0,
                kL5ImgBytes};
    }
};

struct StoreL4Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kL4ImgBytes,
                c.cur_b,
                8,
                kT4 * kTileBytes,
                0,
                0,
                kT4 * kTileBytes,
                0,
                kL4ImgBytes};
    }
};

template <int kConvIdx, int kSrcPerImg, int kDstPerImg>
struct Conv1x1Of {
    static p8::Conv1x1Args of(const ChunkItem & c) {
        const int src_t = c.cur_b * kSrcPerImg;
        const int dst_t = c.cur_b * kDstPerImg;
        return {c.root->convs[kConvIdx], dst_t, static_cast<size_t>(src_t) * kTileBytes,
                static_cast<size_t>(dst_t) * kTileBytes};
    }
};

template <int kConvIdx, int kInH, int kOutH, int kSrcPerImg, int kDstPerImg>
struct Conv3x3Of {
    static p8::Conv3x3Args of(const ChunkItem & c) {
        const int src_t = c.cur_b * kSrcPerImg;
        const int dst_t = c.cur_b * kDstPerImg;
        return {c.root->convs[kConvIdx],
                c.cur_b,
                kOutH,
                0,
                kInH,
                static_cast<size_t>(src_t) * kTileBytes,
                static_cast<size_t>(dst_t) * kTileBytes,
                static_cast<size_t>(kSrcPerImg) * kTileBytes,
                static_cast<size_t>(kDstPerImg) * kTileBytes};
    }
};

struct AvgL4Of {
    static p8::AvgPoolArgs of(const ChunkItem & c) {
        return {32,
                c.cur_b,
                0,
                0,
                kH5,
                kRq4,
                kRq5,
                static_cast<size_t>(c.t4b) * kVecsPerTile,
                static_cast<size_t>(kT4) * kVecsPerTile,
                static_cast<size_t>(c.t5b) * kVecsPerTile,
                static_cast<size_t>(kT5) * kVecsPerTile};
    }
};

struct UpL5Of {
    static p8::Upsample2xArgs of(const ChunkItem & c) {
        return {c.cur_b,
                static_cast<size_t>(c.t5b) * kTileBytes,
                static_cast<size_t>(kT5) * kTileBytes,
                static_cast<size_t>(c.t4b) * kTileBytes,
                static_cast<size_t>(kT4) * kTileBytes,
                0,
                0};
    }
};

struct Fpn0AddOf {
    static p8::AddArgs of(const ChunkItem & c) {
        return {{c.root->convs[64].aux + 2048}, c.t4b, static_cast<size_t>(c.t4b) * kTileBytes};
    }
};

template <int kConvIdx>
struct Silu40Of {
    static p8::LutInplaceArgs of(const ChunkItem & c) {
        return {c.root->convs[kConvIdx].aux, c.t4b * kVecsPerTile, static_cast<size_t>(c.t4b) * kTileBytes, 0, 0};
    }
};

struct AifiLoopCount {
    static constexpr int count(const ChunkItem & c) { return c.cur_b; }
};

struct AifiItem {
    const ChunkItem * c;
    int ib;
};

struct AifiScope {
    static constexpr AifiItem of(const ChunkItem & c, int ib) { return {&c, ib}; }
};

struct AifiUnpackOf {
    static AifiConvertArgs of(const AifiItem & it) {
        return {reinterpret_cast<const float *>(it.c->root->convs[57].aux), it.ib,
                static_cast<size_t>(it.c->t5b) * kVecsPerTile};
    }
};

struct AifiPackOf {
    static AifiConvertArgs of(const AifiItem & it) {
        return {it.c->root->p5_out_q, it.ib, static_cast<size_t>(it.c->t5b) * kVecsPerTile};
    }
};

struct AifiQkOf {
    static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiX>, Writes<AifiQ>, Writes<AifiK>> & a) {
        return {.lin = a.c->root->aifi_lin[0],
                .rows = rtd::kAifiTokens,
                .src_a = a.read<AifiX>(),
                .src_b = a.c->root->aifi_pos,
                .dst = a.write<AifiQ>(),
                .dst2 = a.write<AifiK>()};
    }
};

struct AifiVOf {
    static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiX>, Writes<AifiV>> & a) {
        return {
            .lin = a.c->root->aifi_lin[1], .rows = rtd::kAifiTokens, .src_a = a.read<AifiX>(), .dst = a.write<AifiV>()};
    }
};

struct AifiPackKvOf {
    static w8a8::SelfAttnArgs plan(const AifiItem &) {
        return {nullptr, nullptr, nullptr, nullptr, rtd::kAifiTokens, kAifiBlocks};
    }
    static w8a8::SelfAttnArgs of(const schedule::Placed<AifiItem, Reads<AifiK>, Reads<AifiV>> & a) {
        return {nullptr, a.read<AifiK>(), a.read<AifiV>(), nullptr, rtd::kAifiTokens, kAifiBlocks};
    }
};

struct AifiAttnOf {
    static w8a8::SelfAttnArgs plan(const AifiItem &) {
        return {nullptr, nullptr, nullptr, nullptr, rtd::kAifiTokens, kAifiBlocks};
    }
    static w8a8::SelfAttnArgs of(const schedule::Placed<AifiItem, Reads<AifiQ>, Writes<AifiAttnOut>> & a) {
        return {a.read<AifiQ>(), nullptr, nullptr, a.write<AifiAttnOut>(), rtd::kAifiTokens, kAifiBlocks};
    }
};

struct AifiOutOf {
    static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiAttnOut>, Reads<AifiX>, Writes<AifiY1>> & a) {
        return {.lin = a.c->root->aifi_lin[2],
                .rows = rtd::kAifiTokens,
                .src_a = a.read<AifiAttnOut>(),
                .dst = a.write<AifiY1>(),
                .residual = a.read<AifiX>(),
                .ln_gamma = a.c->root->aifi_norm1,
                .ln_beta = a.c->root->aifi_norm1 + rtd::kHidden};
    }
};

struct AifiFc1Of {
    static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiY1>, Writes<AifiH>> & a) {
        return {.lin = a.c->root->aifi_lin[3],
                .rows = rtd::kAifiTokens,
                .src_a = a.read<AifiY1>(),
                .dst = a.write<AifiH>()};
    }
};

struct AifiFc2Of {
    static w8a8::LinearArgs plan(const AifiItem &) { return {.rows = rtd::kAifiTokens}; }
    static w8a8::LinearArgs of(const schedule::Placed<AifiItem, Reads<AifiH>, Reads<AifiY1>, Writes<AifiY2>> & a) {
        return {.lin = a.c->root->aifi_lin[4],
                .rows = rtd::kAifiTokens,
                .src_a = a.read<AifiH>(),
                .dst = a.write<AifiY2>(),
                .residual = a.read<AifiY1>(),
                .ln_gamma = a.c->root->aifi_norm2,
                .ln_beta = a.c->root->aifi_norm2 + rtd::kHidden};
    }
};

template <int kBase>
using L3BlockSeq =
    schedule::Sequence<schedule::Bound<p8::Conv1x1Pipe<32, 8>, Conv1x1Of<kBase + 0, kT4, kT4>, C3Buf, Mid8A>,
                       schedule::Bound<p8::Conv3x3Pipe<kH4, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kNone>,
                                       Conv3x3Of<kBase + 1, kH4, kH4, kT4, kT4>, Mid8A, Mid8B>,
                       schedule::Bound<p8::Conv1x1AddPipe<8, 32, 25>, Conv1x1Of<kBase + 2, kT4, kT4>, Mid8B, C3Buf>>;

template <int kBase>
using L4BlockSeq = schedule::Sequence<
    schedule::Bound<p8::Conv1x1Pipe<64, 16>, Conv1x1Of<kBase + 0, kT5, kT5>, C4Buf, Mid16_20A>,
    schedule::Bound<p8::Conv3x3Pipe<kH5, 1, 16, 16, 0, 1, p8::ActMode::kNone, p8::PadMode::kNone>,
                    Conv3x3Of<kBase + 1, kH5, kH5, kT5, kT5>, Mid16_20A, Mid16_20B>,
    schedule::Bound<p8::Conv1x1AddPipe<16, 64, 14>, Conv1x1Of<kBase + 2, kT5, kT5>, Mid16_20B, C4Buf>>;

using AifiSequence = schedule::Sequence<schedule::Repeat<
    ChunkCount,
    schedule::With<
        ChunkScope, schedule::Bound<p8::DmaLoadPlanesPipe<runtime::DmaBypass::kBoth>, LoadC3Of, C3Ddr, C3Buf>,
        L3BlockSeq<30>, L3BlockSeq<33>, L3BlockSeq<36>, L3BlockSeq<39>, L3BlockSeq<42>,
        schedule::Bound<p8::Conv1x1Pipe<32, 8>, Conv1x1Of<56, kT4, kT4>, C3Buf, P4Tmp>,
        schedule::Bound<p8::DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, StoreP4TmpOf, P4Tmp, L4Ddr>,
        schedule::Bound<p8::AvgPool2x2S2Pipe<>, AvgL4Of, C3Buf, Sub3>,
        schedule::Bound<p8::Conv1x1Pipe<32, 16>, Conv1x1Of<45, kT4, kT4>, C3Buf, Mid16_40>,
        schedule::Bound<p8::Conv3x3Pipe<kH4, 2, 16, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kNone>,
                        Conv3x3Of<46, kH4, kH5, kT4, kT5>, Mid16_40, Mid16_20A>,
        schedule::Bound<p8::Conv3x3Pipe<kH4, 2, 16, 8, 8, 1, p8::ActMode::kNone, p8::PadMode::kNone, 1, 1, true>,
                        Conv3x3Of<46, kH4, kH5, kT4, kT5>, Mid16_40, Mid16_20A>,
        schedule::Bound<p8::Conv1x1Pipe<32, 64>, Conv1x1Of<48, kT5, kT5>, Sub3, C4Buf>,
        schedule::Bound<p8::Conv1x1AddPipe<16, 64, 14>, Conv1x1Of<47, kT5, kT5>, Mid16_20A, C4Buf>, L4BlockSeq<49>,
        L4BlockSeq<52>, schedule::Bound<p8::Conv1x1Pipe<64, 8>, Conv1x1Of<57, kT5, kT5>, C4Buf, P5In>,
        schedule::Serial<p8::DeclareTensors<ChunkItem, P5Enc>>,
        schedule::Repeat<
            AifiLoopCount,
            schedule::With<
                AifiScope,
                schedule::Bound<AifiUnpackPipe, AifiUnpackOf, P5In, AifiX>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 512, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp16Split2>,
                                AifiQkOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, AifiVOf>,
                schedule::Bound<w8a8::PackKvPipe<kAifiBlocks>, AifiPackKvOf, AifiKTiles, AifiVTiles>,
                schedule::Bound<w8a8::SelfAttnCorePipe<kAifiBlocks>, AifiAttnOf, AifiKTiles, AifiVTiles>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>,
                                AifiOutOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 1024, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Gelu>,
                                AifiFc1Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<1024, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>,
                                AifiFc2Of>,
                schedule::Bound<AifiPackPipe, AifiPackOf, AifiY2, P5Enc>>>,
        schedule::Bound<p8::Conv1x1Pipe<8, 8, p8::ActMode::kG32U8>, Conv1x1Of<58, kT5, kT5>, P5Enc, L5Buf>,
        schedule::Bound<p8::DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, StoreL5Of, L5Buf, L5Ddr>,
        schedule::Bound<p8::Upsample2xPipe<kH5, kH5, 8>, UpL5Of, L5Buf, Cat40>,
        schedule::Bound<p8::DmaLoadPlanesPipe<runtime::DmaBypass::kBoth, true>, LoadP4ToCat40Of, L4Ddr, Cat40>,
        schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, Conv1x1Of<64, kT4, kT4>, Cat40, X2_40>,
        schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, Conv1x1Of<60, kT4, kT4>, Cat40, X1_40A>,
        schedule::Bound<p8::Conv3x3Pipe<kH4, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                        Conv3x3Of<61, kH4, kH4, kT4, kT4>, X1_40A, X1_40B>,
        schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, Silu40Of<61>, X1_40B>,
        schedule::Bound<p8::Conv3x3Pipe<kH4, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                        Conv3x3Of<62, kH4, kH4, kT4, kT4>, X1_40B, X1_40A>,
        schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, Silu40Of<62>, X1_40A>,
        schedule::Bound<p8::Conv3x3Pipe<kH4, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                        Conv3x3Of<63, kH4, kH4, kT4, kT4>, X1_40A, X1_40B>,
        schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, Silu40Of<63>, X1_40B>,
        schedule::Bound<p8::AddPipe<8, false, true>, Fpn0AddOf, X1_40B, X2_40, F4Buf>,
        schedule::Bound<p8::Conv1x1Pipe<8, 8, p8::ActMode::kG32U8>, Conv1x1Of<59, kT4, kT4>, F4Buf, L4Buf>,
        schedule::Bound<p8::DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, StoreL4Of, L4Buf, L4Ddr>>>>;

using AifiGraph = schedule::Graph<AifiValues, AifiLayout, AifiSequence>;

}

runtime::Status run_backbone_aifi(const schedule::GraphUse & use, const AifiValues & a) {
    return AifiGraph::run(use, a);
}

}
