#include <cstddef>
#include <cstdint>

#include "dsp/kernels/planar_int8.h"
#include "dsp/models/rtdetrv2/graphs.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {
namespace {

namespace rtd = protocol::rtdetrv2;
namespace p8 = kernels::planar_int8;
using p8::kTileBytes;
using p8::kVecsPerTile;

constexpr int chunk_cap(const PanValues & a) {
    return (a.batch >= 2) ? 2 : 1;
}

struct L4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const PanValues & a) { return a.l4_ddr; }
};
struct P3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const PanValues & a) { return a.p3_ddr; }
};
struct L5Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const PanValues & a) { return a.l5_ddr; }
};
struct MemoryDdr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const PanValues & a) { return a.memory_u8; }
};

struct D4Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const PanValues & a) { return static_cast<size_t>(a.batch) * kD4ImgBytes; }
};

struct P3L4 : p8::FixedTensor<kL4ImgBytes> {};
struct P3Cat80 : p8::FixedTensor<16 * kT3 * kTileBytes> {};
struct P3X2 : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P3X1A : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P3X1B : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P3O3 : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P3Mem0 : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P3D4 : p8::FixedTensor<kD4ImgBytes> {};

template <size_t kPerImgBytes>
struct ChunkVtcmTensor : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const PanValues & a) { return static_cast<size_t>(chunk_cap(a)) * kPerImgBytes; }
};

struct Cat40 : ChunkVtcmTensor<16 * kT4 * kTileBytes> {};
struct X2_40 : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct X1_40A : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct X1_40B : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct O4Buf : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct Mem1Buf : ChunkVtcmTensor<8 * kT4 * kTileBytes> {};
struct Cat20 : ChunkVtcmTensor<16 * kT5 * kTileBytes> {};
struct X2_20 : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};
struct X1_20A : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};
struct X1_20B : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};
struct O5Buf : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};
struct Mem2Buf : ChunkVtcmTensor<8 * kT5 * kTileBytes> {};

struct PanLayout {
    static constexpr PanValues planned() {
        PanValues v{};
        v.batch = rtd::kMaxBatch;
        return v;
    }
    template <class T>
    static constexpr size_t bytes(const PanValues &, const T *) {
        return T::bytes();
    }
};

struct BatchCount {
    static constexpr int count(const PanValues & a) { return a.batch; }
};

struct BatchItem {
    const PanValues * root;
    int b;
};

struct BatchScope {
    static constexpr BatchItem of(const PanValues & a, int b) { return {&a, b}; }
};

struct P3LoadL4Of {
    static p8::ContiguousDmaArgs of(const BatchItem & a) {
        return {static_cast<size_t>(a.b) * kL4ImgBytes, kL4ImgBytes, 0};
    }
};

struct P3UpL4Of {
    static p8::Upsample2xArgs of(const BatchItem &) {
        return {1,
                static_cast<size_t>(kT4) * kTileBytes,
                static_cast<size_t>(kT4) * kTileBytes,
                static_cast<size_t>(kT3) * kTileBytes,
                static_cast<size_t>(kT3) * kTileBytes,
                0,
                0};
    }
};

struct P3LoadP3Of {
    static p8::ContiguousDmaArgs of(const BatchItem & a) {
        return {static_cast<size_t>(a.b) * kP3ImgBytes, kP3ImgBytes, 8 * kT3 * kTileBytes};
    }
};

template <int kConvIdx, int kSrcT, int kDstT>
struct P3Conv1x1Of {
    static p8::Conv1x1Args of(const BatchItem & a) {
        return {a.root->convs[kConvIdx], kDstT, static_cast<size_t>(kSrcT) * kTileBytes,
                static_cast<size_t>(kDstT) * kTileBytes};
    }
};

template <int kConvIdx, int kInH, int kOutH, int kSrcT, int kDstT>
struct P3Conv3x3Of {
    static p8::Conv3x3Args of(const BatchItem & a) {
        return {a.root->convs[kConvIdx],
                1,
                kOutH,
                0,
                kInH,
                static_cast<size_t>(kSrcT) * kTileBytes,
                static_cast<size_t>(kDstT) * kTileBytes,
                static_cast<size_t>(kSrcT) * kTileBytes,
                static_cast<size_t>(kDstT) * kTileBytes};
    }
};

struct P3Fpn1AddOf {
    static p8::AddArgs of(const BatchItem & a) {
        return {{a.root->convs[69].aux + 2048}, kT3, static_cast<size_t>(kT3) * kTileBytes};
    }
};

template <int kConvIdx, int kDstT>
struct P3SiluOf {
    static p8::LutInplaceArgs of(const BatchItem & a) {
        return {a.root->convs[kConvIdx].aux, kDstT * kVecsPerTile, static_cast<size_t>(kDstT) * kTileBytes, 0, 0};
    }
};

struct P3StoreMem0Of {
    static p8::DmaPlanesArgs of(const BatchItem & a) {
        return {static_cast<size_t>(a.b) * kMemImgBytes, 1, 8, kT3 * kTileBytes, 0, 0, kMemCbStride, 0, kMemImgBytes};
    }
};

struct P3StoreD4Of {
    static p8::ContiguousDmaArgs of(const BatchItem & a) {
        return {static_cast<size_t>(a.b) * kD4ImgBytes, kD4ImgBytes, 0};
    }
};

struct ChunkCount {
    static constexpr int count(const PanValues & a) { return (a.batch + 1) / 2; }
};

struct ChunkItem {
    const PanValues * root;
    int b0;
    int cur_b;
    int t4b;
    int t5b;
};

struct ChunkScope {
    static constexpr ChunkItem of(const PanValues & a, int idx) {
        const int b0 = 2 * idx;
        const int cur_b = (a.batch - b0 >= 2) ? 2 : 1;
        return {&a, b0, cur_b, cur_b * kT4, cur_b * kT5};
    }
};

struct LoadD4Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kD4ImgBytes,
                c.cur_b,
                8,
                kT4 * kTileBytes,
                0,
                0,
                kT4 * kTileBytes,
                0,
                kD4ImgBytes};
    }
};

struct LoadL4Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kL4ImgBytes,     c.cur_b,          8, kT4 * kTileBytes, 0,
                static_cast<size_t>(8 * c.t4b) * kTileBytes, kT4 * kTileBytes, 0, kL4ImgBytes};
    }
};

struct LoadL5Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kL5ImgBytes,     c.cur_b,          8, kT5 * kTileBytes, 0,
                static_cast<size_t>(8 * c.t5b) * kTileBytes, kT5 * kTileBytes, 0, kL5ImgBytes};
    }
};

template <int kConvIdx, int kSrcPerImg, int kDstPerImg>
struct P4Conv1x1Of {
    static p8::Conv1x1Args of(const ChunkItem & c) {
        const int src_t = c.cur_b * kSrcPerImg;
        const int dst_t = c.cur_b * kDstPerImg;
        return {c.root->convs[kConvIdx], dst_t, static_cast<size_t>(src_t) * kTileBytes,
                static_cast<size_t>(dst_t) * kTileBytes};
    }
};

template <int kConvIdx, int kInH, int kOutH, int kSrcPerImg, int kDstPerImg>
struct P4Conv3x3Of {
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

struct Pan0AddOf {
    static p8::AddArgs of(const ChunkItem & c) {
        return {{c.root->convs[76].aux + 2048}, c.t4b, static_cast<size_t>(c.t4b) * kTileBytes};
    }
};

struct Pan1AddOf {
    static p8::AddArgs of(const ChunkItem & c) {
        return {{c.root->convs[81].aux + 2048}, c.t5b, static_cast<size_t>(c.t5b) * kTileBytes};
    }
};

template <int kConvIdx, int kPerImg>
struct P4SiluOf {
    static p8::LutInplaceArgs of(const ChunkItem & c) {
        const int dst_t = c.cur_b * kPerImg;
        return {c.root->convs[kConvIdx].aux, dst_t * kVecsPerTile, static_cast<size_t>(dst_t) * kTileBytes, 0, 0};
    }
};

struct StoreMem1Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kMemImgBytes, c.cur_b,     8, kT4 * kTileBytes, 0, 0, kMemCbStride,
                static_cast<size_t>(kT3) * kTileBytes,    kMemImgBytes};
    }
};

struct StoreMem2Of {
    static p8::DmaPlanesArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kMemImgBytes,    c.cur_b,     8, kT5 * kTileBytes, 0, 0, kMemCbStride,
                static_cast<size_t>(kT3 + kT4) * kTileBytes, kMemImgBytes};
    }
};

using PanSequence = schedule::Sequence<
    schedule::Serial<p8::DeclareTensors<PanValues, D4Ddr>>,
    schedule::Repeat<
        BatchCount,
        schedule::With<
            BatchScope, schedule::Bound<p8::ContiguousLoadPipe<runtime::DmaBypass::kBoth>, P3LoadL4Of, L4Ddr, P3L4>,
            schedule::Bound<p8::Upsample2xPipe<kH4, kH4, 8>, P3UpL4Of, P3L4, P3Cat80>,
            schedule::Bound<p8::ContiguousLoadPipe<runtime::DmaBypass::kBoth, true>, P3LoadP3Of, P3Ddr, P3Cat80>,
            schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, P3Conv1x1Of<69, kT3, kT3>, P3Cat80, P3X2>,
            schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, P3Conv1x1Of<65, kT3, kT3>, P3Cat80, P3X1A>,
            schedule::Bound<p8::Conv3x3Pipe<kH3, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P3Conv3x3Of<66, kH3, kH3, kT3, kT3>, P3X1A, P3X1B>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P3SiluOf<66, kT3>, P3X1B>,
            schedule::Bound<p8::Conv3x3Pipe<kH3, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P3Conv3x3Of<67, kH3, kH3, kT3, kT3>, P3X1B, P3X1A>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P3SiluOf<67, kT3>, P3X1A>,
            schedule::Bound<p8::Conv3x3Pipe<kH3, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P3Conv3x3Of<68, kH3, kH3, kT3, kT3>, P3X1A, P3X1B>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P3SiluOf<68, kT3>, P3X1B>,
            schedule::Bound<p8::AddPipe<8, false, true>, P3Fpn1AddOf, P3X1B, P3X2, P3O3>,
            schedule::Bound<p8::Conv1x1Pipe<8, 8>, P3Conv1x1Of<82, kT3, kT3>, P3O3, P3Mem0>,
            schedule::Bound<p8::DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, P3StoreMem0Of, P3Mem0, MemoryDdr>,
            schedule::Bound<p8::Conv3x3Pipe<kH3, 2, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P3Conv3x3Of<70, kH3, kH4, kT3, kT4>, P3O3, P3D4>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P3SiluOf<70, kT4>, P3D4>,
            schedule::Bound<p8::ContiguousStorePipe<runtime::DmaBypass::kSource, true>, P3StoreD4Of, P3D4, D4Ddr>>>,
    schedule::Repeat<
        ChunkCount,
        schedule::With<
            ChunkScope, schedule::Bound<p8::DmaLoadPlanesPipe<>, LoadD4Of, D4Ddr, Cat40>,
            schedule::Bound<p8::DmaLoadPlanesPipe<runtime::DmaBypass::kBoth, true>, LoadL4Of, L4Ddr, Cat40>,
            schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, P4Conv1x1Of<76, kT4, kT4>, Cat40, X2_40>,
            schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, P4Conv1x1Of<72, kT4, kT4>, Cat40, X1_40A>,
            schedule::Bound<p8::Conv3x3Pipe<kH4, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P4Conv3x3Of<73, kH4, kH4, kT4, kT4>, X1_40A, X1_40B>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P4SiluOf<73, kT4>, X1_40B>,
            schedule::Bound<p8::Conv3x3Pipe<kH4, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P4Conv3x3Of<74, kH4, kH4, kT4, kT4>, X1_40B, X1_40A>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P4SiluOf<74, kT4>, X1_40A>,
            schedule::Bound<p8::Conv3x3Pipe<kH4, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P4Conv3x3Of<75, kH4, kH4, kT4, kT4>, X1_40A, X1_40B>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P4SiluOf<75, kT4>, X1_40B>,
            schedule::Bound<p8::AddPipe<8, false, true>, Pan0AddOf, X1_40B, X2_40, O4Buf>,
            schedule::Bound<p8::Conv1x1Pipe<8, 8>, P4Conv1x1Of<83, kT4, kT4>, O4Buf, Mem1Buf>,
            schedule::Bound<p8::DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, StoreMem1Of, Mem1Buf, MemoryDdr>,
            schedule::Bound<p8::Conv3x3Pipe<kH4, 2, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P4Conv3x3Of<71, kH4, kH5, kT4, kT5>, O4Buf, Cat20>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P4SiluOf<71, kT5>, Cat20>,
            schedule::Bound<p8::DmaLoadPlanesPipe<runtime::DmaBypass::kBoth, true>, LoadL5Of, L5Ddr, Cat20>,
            schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, P4Conv1x1Of<81, kT5, kT5>, Cat20, X2_20>,
            schedule::Bound<p8::Conv1x1Pipe<16, 8, p8::ActMode::kG32U8>, P4Conv1x1Of<77, kT5, kT5>, Cat20, X1_20A>,
            schedule::Bound<p8::Conv3x3Pipe<kH5, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P4Conv3x3Of<78, kH5, kH5, kT5, kT5>, X1_20A, X1_20B>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P4SiluOf<78, kT5>, X1_20B>,
            schedule::Bound<p8::Conv3x3Pipe<kH5, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P4Conv3x3Of<79, kH5, kH5, kT5, kT5>, X1_20B, X1_20A>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P4SiluOf<79, kT5>, X1_20A>,
            schedule::Bound<p8::Conv3x3Pipe<kH5, 1, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kRaw32>,
                            P4Conv3x3Of<80, kH5, kH5, kT5, kT5>, X1_20A, X1_20B>,
            schedule::Bound<p8::LutInplacePipe<8, 0, p8::ActMode::kG32U8>, P4SiluOf<80, kT5>, X1_20B>,
            schedule::Bound<p8::AddPipe<8, false, true>, Pan1AddOf, X1_20B, X2_20, O5Buf>,
            schedule::Bound<p8::Conv1x1Pipe<8, 8>, P4Conv1x1Of<84, kT5, kT5>, O5Buf, Mem2Buf>,
            schedule::Bound<p8::DmaStorePlanesPipe<runtime::DmaBypass::kBoth>, StoreMem2Of, Mem2Buf, MemoryDdr>>>>;

using PanGraph = schedule::Graph<PanValues, PanLayout, PanSequence>;

}

runtime::Status run_encoder_pan(const schedule::GraphUse & use, const PanValues & a) {
    return PanGraph::run(use, a);
}

}
