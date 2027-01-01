#include <cstddef>
#include <cstdint>

#include "dsp/kernels/planar_int8.h"
#include "dsp/models/rtdetrv2/graphs.h"
#include "dsp/scalar/round.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/prefetch.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {
namespace {

namespace rtd = protocol::rtdetrv2;
namespace p8 = kernels::planar_int8;
namespace cnn = tile::cnn_int8;
namespace i8 = tile::int8;
using p8::DstPort;
using p8::kAddParamBytes;
using p8::kBiasBytes;
using p8::kTileBytes;
using p8::kVecsPerTile;
using p8::SrcPort;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;

inline constexpr auto kStemLayout = p8::make_stream_layout<3>({{
    {0, 1 * cnn::packed_weight_column_bytes<1>(), 1 * kBiasBytes, 0},
    {1, 1 * cnn::packed_weight_column_bytes<9>(), 1 * kBiasBytes, 0},
    {2, 2 * cnn::packed_weight_column_bytes<9>(), 2 * kBiasBytes, 0},
}});

inline constexpr auto kL1Layout = p8::make_stream_layout<12>({{
    {3, 2 * cnn::packed_weight_column_bytes<2>(), 2 * kBiasBytes, 0},
    {4, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes, 0},
    {5, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasBytes, 8 * kAddParamBytes},
    {6, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasBytes, 0},
    {7, 2 * cnn::packed_weight_column_bytes<8>(), 2 * kBiasBytes, 0},
    {8, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes, 0},
    {9, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasBytes, 8 * kAddParamBytes},
    {10, 2 * cnn::packed_weight_column_bytes<8>(), 2 * kBiasBytes, 0},
    {11, 2 * cnn::packed_weight_column_bytes<18>(), 2 * kBiasBytes, 0},
    {12, 8 * cnn::packed_weight_column_bytes<2>(), 8 * kBiasBytes, 8 * kAddParamBytes},
    {13, 4 * cnn::packed_weight_column_bytes<8>(), 4 * kBiasBytes, 0},
    {14, 4 * cnn::packed_weight_column_bytes<36>(), 4 * kBiasBytes, 0},
}});

struct P1StemWeightsStream : p8::ResidentConvStream<EarlyValues, 3, kStemLayout> {};
struct P1L1WeightsStream : p8::ResidentConvStream<EarlyValues, 12, kL1Layout> {};

struct P3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const EarlyValues & a) { return a.p3_ddr; }
};
struct C3Ddr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static uint8_t * address(const EarlyValues & a) { return a.c3_ddr; }
};

struct P1Pool : p8::FixedTensor<2 * kT2 * kTileBytes> {};
struct P1StemA : p8::FixedTensor<48 * 5 * kTileBytes> {};
struct P1StemB : p8::FixedTensor<48 * 5 * kTileBytes> {};
struct P1StemC : p8::FixedTensor<2 * 48 * 5 * kTileBytes> {};
struct P1Sub1 : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P1Mid2B : p8::FixedTensor<4 * kT3 * kTileBytes> {};
struct P1C1Strip : p8::FixedTensor<8 * 100 * kTileBytes> {};
struct P1MidStrip : p8::FixedTensor<4 * 100 * kTileBytes> {};
struct P1MidStripB : p8::FixedTensor<2 * 100 * kTileBytes> {};
struct P1C2Buf : p8::FixedTensor<16 * kT3 * kTileBytes> {};
struct P1Mid4A : p8::FixedTensor<4 * kT3 * kTileBytes> {};
struct P1Mid4B : p8::FixedTensor<4 * kT3 * kTileBytes> {};
struct P1P3Tmp : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P1Sub2 : p8::FixedTensor<16 * kT4 * kTileBytes> {};
struct P1Mid8_80 : p8::FixedTensor<8 * kT3 * kTileBytes> {};
struct P1Mid8_40 : p8::FixedTensor<8 * kT4 * kTileBytes> {};
struct P1C3Buf : p8::FixedTensor<32 * kT4 * kTileBytes> {};

struct EarlyLayout {
    static constexpr EarlyValues planned() {
        EarlyValues v{};
        v.batch = rtd::kMaxBatch;
        return v;
    }
    template <class T>
    static constexpr size_t bytes(const EarlyValues &, const T *) {
        return T::bytes();
    }
};

struct BatchCount {
    static constexpr int count(const EarlyValues & a) { return a.batch; }
};

struct BatchItem {
    const EarlyValues * root;
    const uint8_t * image;
    int b;
};

struct BatchScope {
    static constexpr BatchItem of(const EarlyValues & a, int b) {
        return {&a, a.images + static_cast<size_t>(b) * rtd::kImageBytes, b};
    }
};

struct P1StemFeed {
    static schedule::StreamFeed<P1StemWeightsStream> of(const BatchItem & a) { return {a.root, 1}; }
};

struct P1L1Feed {
    static schedule::StreamFeed<P1L1WeightsStream> of(const BatchItem & a) { return {a.root, 1}; }
};

struct StemStripArgs {
    const uint8_t * image;
    int s;
    int y1_lo, h1;
    int y2_lo, h2;
    int y3_lo, h3;
};

struct Stem0Slot : i8::Buffer<5> {};
using Stem0Uses = schedule::Placed<StemStripArgs, Writes<DstPort>>;

struct Stem0Pack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Stem0Uses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<Stem0Slot> slot) {
        const int oy = a.y1_lo + unit.index;
        if (part.index == 0 && unit.index + 1 < a.h1) {
            const int ny = 2 * (oy + 1);
            if (ny + 1 < kImgSize) {
                vector::prefetch_to_l2(a.image + static_cast<size_t>(ny) * kImgSize * 3, kImgSize * 3, kImgSize * 3, 2);
            }
        }
        const int qg0 = part.index * 5;
        const int qg1 = qg0 + 5;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        const Mask m36 = Mask::first_bytes(36);
        const Mask m72 = Mask::first_bytes(72);
        const Mask m108 = Mask::first_bytes(108);
        for (int qg = qg0; qg < qg1; qg++) {
            Vector<uint8_t> r0[4], r1[4], r2[4];
            p8::pack_stem0_rgb_qg<kImgSize>(a.image, 2 * oy - 1, qg, r0);
            p8::pack_stem0_rgb_qg<kImgSize>(a.image, 2 * oy, qg, r1);
            p8::pack_stem0_rgb_qg<kImgSize>(a.image, 2 * oy + 1, qg, r2);
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                const Vector<uint8_t> s1 = vector::slide_up(r1[j], zero, 36);
                const Vector<uint8_t> s2 = vector::slide_up(r2[j], zero, 72);
                const Vector<uint8_t> v01 = vector::select(m36, r0[j], s1);
                const Vector<uint8_t> v012 = vector::select(m72, v01, s2);
                slot.data[4 * qg + j] = vector::select(m108, v012, zero);
            }
        }
    }
};

struct Stem0Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const Stem0Uses & a, schedule::Unit unit, schedule::In<Stem0Slot> slot,
                    schedule::Streamed<P1StemWeightsStream> w) {
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * 5 * kTileBytes;
        cnn::multiply_strided_single_column_saturated<1>(reinterpret_cast<const uint8_t *>(slot.data), kTileBytes,
                                                         w.data + kStemLayout.off[0].w_off,
                                                         w.data + kStemLayout.off[0].bias_off, dst, 5);
    }
};

struct Stem0Units {
    static int units(const StemStripArgs & a) { return a.h1; }
};

using Stem0Pipe = schedule::Pipeline<
    Stem0Uses,
    schedule::Chain<schedule::Stage<Stem0Pack, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<4>>,
                    schedule::Stage<Stem0Hmx, schedule::OnDriver<0>>>,
    Stem0Units>;

struct StemRowSlot : i8::Buffer<9 * 5> {};
using StemMidUses = schedule::Placed<StemStripArgs, Reads<SrcPort>, Writes<DstPort>>;

template <int kStageIdx>
struct StemMidPackRow {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const StemMidUses & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<StemRowSlot> slot) {
        if (part.index >= 3) return;
        const int dy = part.index;
        const int ry = unit.index;
        const int y_in_lo = (kStageIdx == 1) ? a.y1_lo : a.y2_lo;
        const int y_out_lo = (kStageIdx == 1) ? a.y2_lo : a.y3_lo;
        const int global_iy = y_out_lo + ry + dy - 1;
        const Vector<uint8_t> * src = vector::vectors(a.read<SrcPort>());
        Vector<uint8_t> * dst = slot.data;
        constexpr size_t kTapVecs = 5 * kVecsPerTile;
        Vector<uint8_t> * ol = dst + static_cast<size_t>(3 * dy + 0) * kTapVecs;
        Vector<uint8_t> * oc = dst + static_cast<size_t>(3 * dy + 1) * kTapVecs;
        Vector<uint8_t> * or_ = dst + static_cast<size_t>(3 * dy + 2) * kTapVecs;
        const Vector<uint8_t> zero = Vector<uint8_t>::zero();
        if (global_iy < 0 || global_iy >= kH1) {
            for (int i = 0; i < kRq1; i++) {
                ol[i] = zero;
                oc[i] = zero;
                or_[i] = zero;
            }
        } else {
            const Vector<uint8_t> pat = vector::reinterpret<uint8_t>(Vector<uint32_t>::splat(0x03020100u));
            const Mask m0 = cnn::byte0_mask();
            const int local_iy = global_iy - y_in_lo;
            cnn::shift_row_run_exact<kRq1>(src + static_cast<size_t>(local_iy) * kRq1, 0, kRq1, zero, pat, zero, m0, ol,
                                           oc, or_);
        }
    }
};

struct Stem1Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const StemMidUses & a, schedule::Unit unit, schedule::In<StemRowSlot> slot,
                    schedule::Streamed<P1StemWeightsStream> w) {
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * 5 * kTileBytes;
        cnn::multiply_strided_single_column_saturated<9>(reinterpret_cast<const uint8_t *>(slot.data), 5 * kTileBytes,
                                                         w.data + kStemLayout.off[1].w_off,
                                                         w.data + kStemLayout.off[1].bias_off, dst, 5);
    }
};

struct Stem2Hmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<9>();

    static void run(const StemMidUses & a, schedule::Unit unit, schedule::In<StemRowSlot> slot,
                    schedule::Streamed<P1StemWeightsStream> w) {
        constexpr size_t kStripPlaneB = 48 * 5 * kTileBytes;
        const uint8_t * wb = w.data + kStemLayout.off[2].w_off;
        const uint8_t * bb = w.data + kStemLayout.off[2].bias_off;
        uint8_t * dst = a.write<DstPort>() + static_cast<size_t>(unit.index) * 5 * kTileBytes;
        cnn::clear_both_integer_accumulators();
        cnn::multiply_strided_column_pair_saturated<9>(reinterpret_cast<const uint8_t *>(slot.data), 5 * kTileBytes, wb,
                                                       wb + kColB, bb, bb + kBiasBytes, dst, dst + kStripPlaneB, 5);
    }
};

struct Stem1Units {
    static int units(const StemStripArgs & a) { return a.h2; }
};
struct Stem2Units {
    static int units(const StemStripArgs & a) { return a.h3; }
};

using Stem1Pipe = schedule::Pipeline<
    StemMidUses,
    schedule::Chain<schedule::Stage<StemMidPackRow<1>, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<2>>,
                    schedule::Stage<Stem1Hmx, schedule::OnDriver<0>>>,
    Stem1Units>;

using Stem2Pipe = schedule::Pipeline<
    StemMidUses,
    schedule::Chain<schedule::Stage<StemMidPackRow<2>, schedule::OnWorkers<0>, schedule::Split<4>, schedule::Ring<2>>,
                    schedule::Stage<Stem2Hmx, schedule::OnDriver<0>>>,
    Stem2Units>;

struct StemPoolOf {
    static p8::MaxPoolArgs of(const StemStripArgs & a) {
        return {1,
                a.y3_lo,
                20 * a.s,
                20,
                kH1,
                size_t{48 * 5} * kTileBytes,
                size_t{48 * 5} * kTileBytes,
                static_cast<size_t>(kT2) * kTileBytes,
                static_cast<size_t>(kT2) * kTileBytes,
                0,
                0,
                nullptr};
    }
};

struct StemStripCount {
    static constexpr int count(const BatchItem &) { return 8; }
};

struct StemStripScope {
    static constexpr StemStripArgs of(const BatchItem & a, int s) {
        const int y3_lo = (40 * s - 1 > 0) ? (40 * s - 1) : 0;
        const int y3_hi = (40 * s + 40 < kH1) ? (40 * s + 40) : kH1;
        const int y2_lo = (y3_lo - 1 > 0) ? (y3_lo - 1) : 0;
        const int y2_hi = (y3_hi + 1 < kH1) ? (y3_hi + 1) : kH1;
        const int y1_lo = (y2_lo - 1 > 0) ? (y2_lo - 1) : 0;
        const int y1_hi = (y2_hi + 1 < kH1) ? (y2_hi + 1) : kH1;
        return {a.image, s, y1_lo, y1_hi - y1_lo, y2_lo, y2_hi - y2_lo, y3_lo, y3_hi - y3_lo};
    }
};

struct L1StripValues {
    const EarlyValues * root;
    int s;
    int y2_0;
    int y1_0;
    int p_lo;
    int h_strip;
    int t_strip;
    size_t pool_tile_off;
};

struct L1StripCount {
    static constexpr int count(const BatchItem &) { return 5; }
};

struct L1StripScope {
    static constexpr L1StripValues of(const BatchItem & a, int s) {
        const int y2_0 = 16 * s;
        const int y1_0 = 32 * s;
        const int y1_1 = y1_0 + 32;
        const int p_lo = (y1_0 >= 4) ? (y1_0 - 4) : 0;
        const int p_hi = (y1_1 + 3 <= kH2) ? (y1_1 + 3) : kH2;
        const int h_strip = p_hi - p_lo;
        const int t_strip = (h_strip * kRq2 + 15) / 16;
        return {a.root, s, y2_0, y1_0, p_lo, h_strip, t_strip, static_cast<size_t>(p_lo * kRq2 / 16)};
    }
};

template <int kConvIdx, bool kFromPool>
struct L1Conv1x1Of {
    static constexpr int kSlot = kConvIdx - 3;
    static p8::Conv1x1Args of(const L1StripValues & v) {
        return {v.root->convs[kConvIdx],
                v.t_strip,
                (kFromPool ? static_cast<size_t>(kT2) : size_t{100}) * kTileBytes,
                size_t{100} * kTileBytes,
                0,
                0,
                kFromPool ? v.pool_tile_off : size_t{0},
                0,
                kL1Layout.off[kSlot].w_off,
                kL1Layout.off[kSlot].bias_off,
                kL1Layout.off[kSlot].aux_off};
    }
};

template <int kConvIdx>
struct L1Conv3x3Of {
    static constexpr int kSlot = kConvIdx - 3;
    static p8::Conv3x3Args of(const L1StripValues & v) {
        return {v.root->convs[kConvIdx],
                1,
                v.h_strip,
                0,
                v.h_strip,
                size_t{100} * kTileBytes,
                size_t{100} * kTileBytes,
                size_t{100} * kTileBytes,
                size_t{100} * kTileBytes,
                0,
                0,
                0,
                kL1Layout.off[kSlot].w_off,
                kL1Layout.off[kSlot].bias_off,
                0};
    }
};

struct L1AvgPoolOf {
    static p8::AvgPoolArgs of(const L1StripValues & v) {
        return {8,
                1,
                v.y1_0 - v.p_lo,
                v.y2_0,
                16,
                kRq2,
                kRq3,
                100 * kVecsPerTile,
                100 * kVecsPerTile,
                static_cast<size_t>(kT3) * kVecsPerTile,
                static_cast<size_t>(kT3) * kVecsPerTile};
    }
};

struct L20StripConvOf {
    static p8::Conv3x3Args of(const L1StripValues & v) {
        return {v.root->convs[14],
                1,
                16,
                2 * v.y2_0 - v.p_lo,
                v.h_strip,
                size_t{100} * kTileBytes,
                static_cast<size_t>(kT3) * kTileBytes,
                size_t{100} * kTileBytes,
                static_cast<size_t>(kT3) * kTileBytes,
                0,
                0,
                static_cast<size_t>(20 * v.s),
                kL1Layout.off[11].w_off,
                kL1Layout.off[11].bias_off,
                0};
    }
};

template <int kConvIdx, int kSrcTiles, int kDstTiles>
struct P1Conv1x1Of {
    static p8::Conv1x1Args of(const BatchItem & a) {
        return {a.root->convs[kConvIdx], kDstTiles, static_cast<size_t>(kSrcTiles) * kTileBytes,
                static_cast<size_t>(kDstTiles) * kTileBytes};
    }
};

template <int kConvIdx, int kInH, int kOutH, int kSrcTiles, int kDstTiles>
struct P1Conv3x3Of {
    static p8::Conv3x3Args of(const BatchItem & a) {
        return {a.root->convs[kConvIdx],
                1,
                kOutH,
                0,
                kInH,
                static_cast<size_t>(kSrcTiles) * kTileBytes,
                static_cast<size_t>(kDstTiles) * kTileBytes,
                static_cast<size_t>(kSrcTiles) * kTileBytes,
                static_cast<size_t>(kDstTiles) * kTileBytes};
    }
};

struct P1P3StoreOf {
    static p8::ContiguousDmaArgs of(const BatchItem & a) {
        return {static_cast<size_t>(a.b) * kP3ImgBytes, kP3ImgBytes, 0};
    }
};

struct P1C3StoreOf {
    static p8::ContiguousDmaArgs of(const BatchItem & a) {
        return {static_cast<size_t>(a.b) * kC3ImgBytes, kC3ImgBytes, 0};
    }
};

struct P1AvgL3Of {
    static p8::AvgPoolArgs of(const BatchItem &) {
        return {16,
                1,
                0,
                0,
                kH4,
                kRq3,
                kRq4,
                static_cast<size_t>(kT3) * kVecsPerTile,
                static_cast<size_t>(kT3) * kVecsPerTile,
                static_cast<size_t>(kT4) * kVecsPerTile,
                static_cast<size_t>(kT4) * kVecsPerTile};
    }
};

template <int kBase>
using L2ResBlockSeq = schedule::Sequence<
    schedule::Bound<p8::Conv1x1Pipe<16, 4>, P1Conv1x1Of<kBase + 0, kT3, kT3>, P1C2Buf, P1Mid4A>,
    schedule::Bound<p8::Conv3x3Pipe<kH3, 1, 4, 4, 0, 1, p8::ActMode::kNone, p8::PadMode::kNone, 1, 1, false, 4>,
                    P1Conv3x3Of<kBase + 1, kH3, kH3, kT3, kT3>, P1Mid4A, P1Mid4B>,
    schedule::Bound<p8::Conv1x1AddPipe<4, 16, 25>, P1Conv1x1Of<kBase + 2, kT3, kT3>, P1Mid4B, P1C2Buf>>;

using EarlySequence = schedule::Sequence<schedule::Repeat<
    BatchCount,
    schedule::With<
        BatchScope, schedule::Start<P1StemWeightsStream, P1StemFeed>, schedule::Start<P1L1WeightsStream, P1L1Feed>,
        schedule::Serial<p8::DeclareTensors<BatchItem, P1Pool>>,
        schedule::Repeat<
            StemStripCount,
            schedule::With<StemStripScope, schedule::Bound<Stem0Pipe, schedule::Value<StemStripArgs>, P1StemA>,
                           schedule::Bound<Stem1Pipe, schedule::Value<StemStripArgs>, P1StemA, P1StemB>,
                           schedule::Bound<Stem2Pipe, schedule::Value<StemStripArgs>, P1StemB, P1StemC>,
                           schedule::Bound<p8::MaxPool3x3S2Pipe<kH1, kH1, 2, p8::PadMode::kNone, true>, StemPoolOf,
                                           P1StemC, P1Pool>>>,
        schedule::Serial<p8::DeclareTensors<BatchItem, P1Sub1, P1Mid2B>>,
        schedule::Repeat<
            L1StripCount,
            schedule::With<
                L1StripScope,
                schedule::Bound<p8::StreamedConv1x1Pipe<2, 8, P1L1WeightsStream>, L1Conv1x1Of<6, true>, P1Pool,
                                P1C1Strip>,
                schedule::Bound<p8::StreamedConv1x1Pipe<2, 2, P1L1WeightsStream>, L1Conv1x1Of<3, true>, P1Pool,
                                P1MidStrip>,
                schedule::Bound<p8::StreamedConv3x3Pipe<kH2, 1, 2, 2, P1L1WeightsStream, 0, 1, p8::ActMode::kNone,
                                                        p8::PadMode::kNone, 1, 1, false, 4>,
                                L1Conv3x3Of<4>, P1MidStrip, P1MidStripB>,
                schedule::Bound<p8::StreamedConv1x1AddPipe<2, 8, 25, P1L1WeightsStream>, L1Conv1x1Of<5, false>,
                                P1MidStripB, P1C1Strip>,
                schedule::Bound<p8::StreamedConv1x1Pipe<8, 2, P1L1WeightsStream>, L1Conv1x1Of<7, false>, P1C1Strip,
                                P1MidStrip>,
                schedule::Bound<p8::StreamedConv3x3Pipe<kH2, 1, 2, 2, P1L1WeightsStream, 0, 1, p8::ActMode::kNone,
                                                        p8::PadMode::kNone, 1, 1, false, 4>,
                                L1Conv3x3Of<8>, P1MidStrip, P1MidStripB>,
                schedule::Bound<p8::StreamedConv1x1AddPipe<2, 8, 25, P1L1WeightsStream>, L1Conv1x1Of<9, false>,
                                P1MidStripB, P1C1Strip>,
                schedule::Bound<p8::StreamedConv1x1Pipe<8, 2, P1L1WeightsStream>, L1Conv1x1Of<10, false>, P1C1Strip,
                                P1MidStrip>,
                schedule::Bound<p8::StreamedConv3x3Pipe<kH2, 1, 2, 2, P1L1WeightsStream, 0, 1, p8::ActMode::kNone,
                                                        p8::PadMode::kNone, 1, 1, false, 4>,
                                L1Conv3x3Of<11>, P1MidStrip, P1MidStripB>,
                schedule::Bound<p8::StreamedConv1x1AddPipe<2, 8, 25, P1L1WeightsStream>, L1Conv1x1Of<12, false>,
                                P1MidStripB, P1C1Strip>,
                schedule::Bound<p8::AvgPool2x2S2Pipe<true>, L1AvgPoolOf, P1C1Strip, P1Sub1>,
                schedule::Bound<p8::StreamedConv1x1Pipe<8, 4, P1L1WeightsStream>, L1Conv1x1Of<13, false>, P1C1Strip,
                                P1MidStrip>,
                schedule::Bound<p8::StreamedConv3x3Pipe<kH2, 2, 4, 4, P1L1WeightsStream, 0, 1, p8::ActMode::kNone,
                                                        p8::PadMode::kNone, 1, 1, true, 4>,
                                L20StripConvOf, P1MidStrip, P1Mid2B>>>,
        schedule::Bound<p8::Conv1x1Pipe<8, 16>, P1Conv1x1Of<16, kT3, kT3>, P1Sub1, P1C2Buf>,
        schedule::Bound<p8::Conv1x1AddPipe<4, 16, 25>, P1Conv1x1Of<15, kT3, kT3>, P1Mid2B, P1C2Buf>, L2ResBlockSeq<17>,
        L2ResBlockSeq<20>, L2ResBlockSeq<23>,
        schedule::Bound<p8::Conv1x1Pipe<16, 8>, P1Conv1x1Of<55, kT3, kT3>, P1C2Buf, P1P3Tmp>,
        schedule::Bound<p8::ContiguousStorePipe<runtime::DmaBypass::kBoth>, P1P3StoreOf, P1P3Tmp, P3Ddr>,
        schedule::Bound<p8::Conv1x1Pipe<16, 8>, P1Conv1x1Of<26, kT3, kT3>, P1C2Buf, P1Mid8_80>,
        schedule::Bound<p8::Conv3x3Pipe<kH3, 2, 8, 8, 0, 1, p8::ActMode::kNone, p8::PadMode::kNone>,
                        P1Conv3x3Of<27, kH3, kH4, kT3, kT4>, P1Mid8_80, P1Mid8_40>,
        schedule::Bound<p8::AvgPool2x2S2Pipe<>, P1AvgL3Of, P1C2Buf, P1Sub2>,
        schedule::Bound<p8::Conv1x1Pipe<16, 32>, P1Conv1x1Of<29, kT4, kT4>, P1Sub2, P1C3Buf>,
        schedule::Bound<p8::Conv1x1AddPipe<8, 32, 25>, P1Conv1x1Of<28, kT4, kT4>, P1Mid8_40, P1C3Buf>,
        schedule::Bound<p8::ContiguousStorePipe<runtime::DmaBypass::kBoth>, P1C3StoreOf, P1C3Buf, C3Ddr>>>>;

using EarlyGraph = schedule::Graph<EarlyValues, EarlyLayout, EarlySequence>;

}

runtime::Status run_backbone_early(const schedule::GraphUse & use, const EarlyValues & a) {
    return EarlyGraph::run(use, a);
}

}
