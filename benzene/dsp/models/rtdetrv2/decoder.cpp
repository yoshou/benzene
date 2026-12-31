#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dsp/kernels/planar_int8.h"
#include "dsp/kernels/w8a8_linear.h"
#include "dsp/models/rtdetrv2/graphs.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/schedule/transfer.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/reductions.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::rtdetrv2 {
namespace {

namespace rtd = protocol::rtdetrv2;
namespace p8 = kernels::planar_int8;
namespace w8a8 = kernels::w8a8_linear;
namespace cnn = tile::cnn_int8;
namespace i8 = tile::int8;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kWorkers = runtime::kHvxThreads;
constexpr int kQ = rtd::kQueries;
constexpr int kM = rtd::kMemoryTokens;
constexpr int kMemTiles = rtd::kMemTiles;
constexpr int kD = rtd::kHidden;
constexpr int kHeads = rtd::kHeads;
constexpr int kPts = rtd::kTotalPoints;
constexpr int kDecBlocks = 10;
constexpr int kValHeadPad = 4;
constexpr size_t kValHeadStride = static_cast<size_t>(kM + 2 * kValHeadPad) * rtd::kHeadDim;
constexpr size_t kTileB = tile::kTileBytes;
constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kBiasB = cnn::kBiasBlockBytes;

constexpr int chunk_cap(const DecoderValues & a) {
    return (a.batch >= 2) ? 2 : 1;
}

struct MemoryDdr : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {
    static const uint8_t * address(const DecoderValues & a) { return a.memory_u8; }
};

struct InitTargetDdr : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(a.batch) * kQ * kD * sizeof(_Float16);
    }
};

struct InitRefDdr : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(a.batch) * kQ * 4 * sizeof(float);
    }
};

struct EsMemU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return kMemImgBytes; }
};
struct EsOutMem : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kM) * kD * sizeof(_Float16); }
};
struct EsScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kM) * sizeof(float); }
};
struct EsTopIdx : schedule::Tensor<int32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kQ) * sizeof(int32_t); }
};
struct EsContent : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kQ) * kD * sizeof(_Float16); }
};
struct EsAnchors : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kQ) * 4 * sizeof(float); }
};
struct EsBboxH0 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kQ) * kD * sizeof(_Float16); }
};
struct EsBboxH1 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kQ) * kD * sizeof(_Float16); }
};

struct MemU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) { return static_cast<size_t>(chunk_cap(a)) * kMemImgBytes; }
};
struct TargetBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct TargetTmp : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct RefUnactBuf : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * 4 * sizeof(float);
    }
};
struct RefBuf : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * 4 * sizeof(float);
    }
};
struct QPosH : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * 512 * sizeof(_Float16);
    }
};
struct QPos : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct QBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct KBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct VBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct AttnOut : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct AttnK : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return w8a8::AttnKTiles<kDecBlocks>::bytes(); }
};
struct AttnV : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return w8a8::AttnVTiles<kDecBlocks>::bytes(); }
};
struct OffsetsBuf : schedule::Tensor<float, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * 192 * sizeof(float) + 128;
    }
};
struct AttnWBuf : schedule::Tensor<float, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * 96 * sizeof(float) + 128;
    }
};
struct ValU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues &) { return static_cast<size_t>(kHeads) * kValHeadStride; }
};
struct CrossOut : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct FfnInU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return 8 * static_cast<size_t>((chunk_cap(a) * kQ + 63) / 64) * kTileB;
    }
};
struct FfnHU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return 32 * static_cast<size_t>((chunk_cap(a) * kQ + 63) / 64) * kTileB;
    }
};
struct BboxH0 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};
struct BboxH1 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes(const DecoderValues & a) {
        return static_cast<size_t>(chunk_cap(a) * kQ) * kD * sizeof(_Float16);
    }
};

struct DecoderLayout {
    static constexpr DecoderValues planned() {
        DecoderValues v{};
        v.batch = rtd::kMaxBatch;
        return v;
    }
};

struct BatchCount {
    static constexpr int count(const DecoderValues & a) { return a.batch; }
};

struct BatchItem {
    const DecoderValues * root;
    int b;
};

struct BatchScope {
    static constexpr BatchItem of(const DecoderValues & a, int b) { return {&a, b}; }
};

struct EsLoadMemOf {
    static p8::ContiguousDmaArgs of(const BatchItem & a) {
        return {static_cast<size_t>(a.b) * kMemImgBytes, kMemImgBytes, 0};
    }
};

struct EsEncOutOf {
    static w8a8::StaticI32Args plan(const BatchItem &) { return {.rows = kM, .tiles = kMemTiles}; }
    static w8a8::StaticI32Args of(const schedule::Placed<BatchItem, Reads<EsMemU8>, Writes<EsOutMem>> & a) {
        return {.lin = a.root->enc_out_lin,
                .src_u8 = a.read<EsMemU8>(),
                .src_plane_bytes = kMemCbStride,
                .rows = kM,
                .tiles = kMemTiles,
                .dst = a.write<EsOutMem>(),
                .ln_gamma = a.root->enc_norm,
                .ln_beta = a.root->enc_norm + kD};
    }
};

struct EsScoreOf {
    static w8a8::LinearArgs plan(const BatchItem &) { return {.rows = kM}; }
    static w8a8::LinearArgs of(const schedule::Placed<BatchItem, Reads<EsOutMem>, Writes<EsScores>> & a) {
        return {.lin = a.root->enc_score_lin,
                .rows = kM,
                .src_a = a.read<EsOutMem>(),
                .valid_mask = a.root->valid_mask,
                .dst = a.write<EsScores>()};
    }
};

struct TopK300Select {
    static void run(const schedule::Placed<BatchItem, Reads<EsScores>, Writes<EsTopIdx>> & a) {
        const float * __restrict scores = a.read<EsScores>();
        int32_t * __restrict top_idx = a.write<EsTopIdx>();

        struct Entry {
            float score;
            int idx;
        };
        auto better = [](const Entry & lhs, const Entry & rhs) {
            if (lhs.score != rhs.score) return lhs.score > rhs.score;
            return lhs.idx < rhs.idx;
        };

        float min_s = 1e30f;
        float max_s = -1e30f;
        for (int i = 0; i < kM; i++) {
            const float s = scores[i];
            if (s <= -1e8f) continue;
            if (s < min_s) min_s = s;
            if (s > max_s) max_s = s;
        }

        constexpr int kBins = 64;
        int cnt[kBins] = {};
        const float span = max_s - min_s;
        int cut_bin = 0;
        if (span > 1e-6f) {
            const float scale = static_cast<float>(kBins - 1) / span;
            for (int i = 0; i < kM; i++) {
                const float s = scores[i];
                if (s <= -1e8f) continue;
                int b = static_cast<int>((s - min_s) * scale);
                if (b < 0)
                    b = 0;
                else if (b >= kBins)
                    b = kBins - 1;
                cnt[b]++;
            }
            int cum = 0;
            for (int b = kBins - 1; b >= 0; b--) {
                cum += cnt[b];
                if (cum >= kQ) {
                    cut_bin = b;
                    break;
                }
            }
        }

        const float thr = (span > 1e-6f && cut_bin > 0)
                              ? (min_s + (static_cast<float>(cut_bin) - 1e-3f) * (span / (kBins - 1)))
                              : -1e20f;
        Entry cand[kM];
        int n = 0;
        for (int i = 0; i < kM; i++) {
            const float s = scores[i];
            if (s >= thr) cand[n++] = {s, i};
        }
        if (n < kQ) {
            n = kM;
            for (int i = 0; i < kM; i++) cand[i] = {scores[i], i};
        }
        std::nth_element(cand, cand + kQ, cand + n, better);
        std::sort(cand, cand + kQ, better);
        for (int q = 0; q < kQ; q++) top_idx[q] = cand[q].idx;
    }
};

struct TopKCopyArgs {
    const _Float16 * out_mem;
    const int32_t * top_idx;
    const float * anchors;
    _Float16 * content;
    _Float16 * init_target_out;
    float * top_anc;
};

struct TopKCopyStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const TopKCopyArgs & a, schedule::Part<kParts> part) {
        const int chunk = (kQ + kWorkers - 1) / kWorkers;
        const int q0 = part.index * chunk;
        const int q1 = (q0 + chunk < kQ) ? (q0 + chunk) : kQ;
        for (int q = q0; q < q1; q++) {
            const int src_i = a.top_idx[q];
            const Vector<_Float16> * src_v = vector::vectors(a.out_mem + static_cast<size_t>(src_i) * kD);
            Vector<_Float16> * dst_v = vector::vectors(a.content + static_cast<size_t>(q) * kD);
            Vector<_Float16> * ddr_v = vector::vectors(a.init_target_out + static_cast<size_t>(q) * kD);
#pragma clang loop unroll(full)
            for (int h = 0; h < 4; h++) {
                const Vector<_Float16> v = src_v[h];
                dst_v[h] = v;
                ddr_v[h] = v;
            }
            const float * sa = a.anchors + static_cast<size_t>(src_i) * 4;
            float * da = a.top_anc + static_cast<size_t>(q) * 4;
            da[0] = sa[0];
            da[1] = sa[1];
            da[2] = sa[2];
            da[3] = sa[3];
        }
    }
};

struct OneTopKUnit {
    static int units(const TopKCopyArgs &) { return 1; }
};

using TopKCopyPipe =
    schedule::Pipeline<TopKCopyArgs,
                       schedule::Chain<schedule::Stage<TopKCopyStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OneTopKUnit>;

struct EsTopKCopyOf {
    static TopKCopyArgs plan(const BatchItem &) { return {}; }
    static TopKCopyArgs of(const schedule::Placed<BatchItem, Reads<EsOutMem>, Reads<EsTopIdx>, Writes<EsContent>,
                                                  Writes<EsAnchors>, Updates<InitTargetDdr>> & a) {
        return {a.read<EsOutMem>(),
                a.read<EsTopIdx>(),
                a.root->anchors,
                a.write<EsContent>(),
                a.write<InitTargetDdr>() + static_cast<size_t>(a.b) * kQ * kD,
                a.write<EsAnchors>()};
    }
};

struct EsBbox0Of {
    static w8a8::LinearArgs plan(const BatchItem &) { return {.rows = kQ}; }
    static w8a8::LinearArgs of(const schedule::Placed<BatchItem, Reads<EsContent>, Writes<EsBboxH0>> & a) {
        return {.lin = a.root->enc_bbox0_lin, .rows = kQ, .src_a = a.read<EsContent>(), .dst = a.write<EsBboxH0>()};
    }
};

struct EsBbox1Of {
    static w8a8::LinearArgs plan(const BatchItem &) { return {.rows = kQ}; }
    static w8a8::LinearArgs of(const schedule::Placed<BatchItem, Reads<EsBboxH0>, Writes<EsBboxH1>> & a) {
        return {.lin = a.root->enc_bbox1_lin, .rows = kQ, .src_a = a.read<EsBboxH0>(), .dst = a.write<EsBboxH1>()};
    }
};

struct BboxHead2Args {
    const _Float16 * feat;
    const float * w_b;
    const float * base_in;
    float * unact_out;
    float * ref_out;
    float * final_out;
    int rows;
};

struct BboxHead2Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const BboxHead2Args & a, schedule::Part<kParts> part) {
        const int chunk = (a.rows + kWorkers - 1) / kWorkers;
        const int q0 = part.index * chunk;
        const int q1 = (q0 + chunk < a.rows) ? (q0 + chunk) : a.rows;
        const float * w = a.w_b;
        const float * b = a.w_b + 4 * kD;
        alignas(128) float u_buf[32];
        alignas(128) float s_buf[32];

        Vector<float> vw[4][8];
        for (int c = 0; c < 4; c++) {
            for (int v = 0; v < 8; v++) {
                vw[c][v] = vector::load_unaligned(w + static_cast<size_t>(c) * kD + 32 * v);
            }
        }
        const bool need_sig = (a.ref_out != nullptr || a.final_out != nullptr);

        for (int qb = q0; qb < q1; qb += 8) {
            const int cnt = (q1 - qb < 8) ? (q1 - qb) : 8;
            for (int k = 0; k < cnt; k++) {
                const int q = qb + k;
                const Vector<_Float16> * sf = vector::vectors(a.feat + static_cast<size_t>(q) * kD);
                Vector<float> fx[8];
#pragma clang loop unroll(full)
                for (int h = 0; h < 4; h++) {
                    const VectorPair<float> fp = vector::to_float32(sf[h]);
                    fx[2 * h + 0] = fp.low();
                    fx[2 * h + 1] = fp.high();
                }
                Vector<float> acc[4];
#pragma clang loop unroll(full)
                for (int c = 0; c < 4; c++) {
                    Vector<float> s = fx[0] * vw[c][0];
#pragma clang loop unroll(full)
                    for (int v = 1; v < 8; v++) s = s + fx[v] * vw[c][v];
                    acc[c] = s;
                }
                vector::sum_to_all_lanes_batch<4>(acc);
                const float * base = a.base_in + static_cast<size_t>(q) * 4;
                float * u_dst = a.unact_out + static_cast<size_t>(q) * 4;
#pragma clang loop unroll(full)
                for (int c = 0; c < 4; c++) {
                    const float u = vector::extract_lane(acc[c], 0) + b[c] + base[c];
                    u_dst[c] = u;
                    u_buf[4 * k + c] = u;
                }
            }
            if (need_sig) {
                for (int i = 4 * cnt; i < 32; i++) u_buf[i] = 0.0f;
                const Vector<float> sv = vector::sigmoid(vector::load(u_buf));
                if (cnt == 8) {
                    if (a.ref_out != nullptr) vector::store_unaligned(a.ref_out + static_cast<size_t>(qb) * 4, sv);
                    if (a.final_out != nullptr) vector::store_unaligned(a.final_out + static_cast<size_t>(qb) * 4, sv);
                } else {
                    vector::store(s_buf, sv);
                    if (a.ref_out != nullptr) {
                        std::memcpy(a.ref_out + static_cast<size_t>(qb) * 4, s_buf,
                                    static_cast<size_t>(4 * cnt) * sizeof(float));
                    }
                    if (a.final_out != nullptr) {
                        std::memcpy(a.final_out + static_cast<size_t>(qb) * 4, s_buf,
                                    static_cast<size_t>(4 * cnt) * sizeof(float));
                    }
                }
            }
        }
    }
};

struct OneBboxUnit {
    static int units(const BboxHead2Args &) { return 1; }
};

using BboxHead2Pipe =
    schedule::Pipeline<BboxHead2Args,
                       schedule::Chain<schedule::Stage<BboxHead2Stage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OneBboxUnit>;

struct EsBbox2Of {
    static BboxHead2Args plan(const BatchItem &) { return {.rows = kQ}; }
    static BboxHead2Args of(
        const schedule::Placed<BatchItem, Reads<EsBboxH1>, Reads<EsAnchors>, Updates<InitRefDdr>> & a) {
        return {a.read<EsBboxH1>(),
                a.root->enc_bbox2,
                a.read<EsAnchors>(),
                a.write<InitRefDdr>() + static_cast<size_t>(a.b) * kQ * 4,
                nullptr,
                nullptr,
                kQ};
    }
};

struct QPos0Args {
    const float * ref;
    const float * wt_b;
    _Float16 * out;
    int rows;
};

struct QPos0Stage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const QPos0Args & a, schedule::Part<kParts> part) {
        const int chunk = (a.rows + kWorkers - 1) / kWorkers;
        const int q0 = part.index * chunk;
        const int q1 = (q0 + chunk < a.rows) ? (q0 + chunk) : a.rows;
        const float * wt = a.wt_b;
        const float * bias = a.wt_b + 4 * 512;
        const Vector<float> zero = Vector<float>::zero();

        for (int q = q0; q < q1; q++) {
            const float * r = a.ref + static_cast<size_t>(q) * 4;
            const Vector<float> r0 = Vector<float>::splat(r[0]);
            const Vector<float> r1 = Vector<float>::splat(r[1]);
            const Vector<float> r2 = Vector<float>::splat(r[2]);
            const Vector<float> r3 = Vector<float>::splat(r[3]);
            Vector<_Float16> * dst = vector::vectors(a.out + static_cast<size_t>(q) * 512);
            for (int h = 0; h < 8; h++) {
                const int v0 = 2 * h;
                const int v1 = 2 * h + 1;
                const Vector<float> y0 = vector::load_unaligned(bias + 32 * v0) +
                                         vector::load_unaligned(wt + 0 * 512 + 32 * v0) * r0 +
                                         vector::load_unaligned(wt + 1 * 512 + 32 * v0) * r1 +
                                         vector::load_unaligned(wt + 2 * 512 + 32 * v0) * r2 +
                                         vector::load_unaligned(wt + 3 * 512 + 32 * v0) * r3;
                const Vector<float> y1 = vector::load_unaligned(bias + 32 * v1) +
                                         vector::load_unaligned(wt + 0 * 512 + 32 * v1) * r0 +
                                         vector::load_unaligned(wt + 1 * 512 + 32 * v1) * r1 +
                                         vector::load_unaligned(wt + 2 * 512 + 32 * v1) * r2 +
                                         vector::load_unaligned(wt + 3 * 512 + 32 * v1) * r3;
                dst[h] = vector::to_float16(max(y0, zero), max(y1, zero));
            }
        }
    }
};

struct OneQPos0Unit {
    static int units(const QPos0Args &) { return 1; }
};

using QPos0Pipe = schedule::Pipeline<
    QPos0Args, schedule::Chain<schedule::Stage<QPos0Stage, schedule::OnWorkers<0>, schedule::Split<4>>>, OneQPos0Unit>;

constexpr int kValChunkTiles = 22;
constexpr int kValChunks = kMemTiles / kValChunkTiles;
static_assert(kMemTiles % kValChunkTiles == 0);

struct CrossValSatArgs {
    w8a8::SatLinearRef lin{};
    const uint8_t * mem_u8 = nullptr;
    uint8_t * val_u8 = nullptr;
};
struct ValChunkSlot : i8::Buffer<2 * kValChunkTiles> {};

struct CrossValHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<8>();
    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(8 * kColBytes + 8 * kBiasB), runtime::DmaBypass::kBoth> {
        static int transfers(const CrossValSatArgs &) { return 5; }
        static schedule::Transfer transfer(const CrossValSatArgs & a, int idx) {
            if (idx == 0) return schedule::contiguous_transfer(8 * kColBytes, a.lin.out_blocks, 8 * kBiasB);
            const int cb = 2 * (idx - 1);
            return schedule::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                                 a.lin.weights + static_cast<size_t>(cb) * kColBytes,
                                                 static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const CrossValSatArgs & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<ValChunkSlot> slot) {
        const int pair = unit.index / kValChunks;
        const int ch = unit.index - pair * kValChunks;
        const int t0 = ch * kValChunkTiles;
        const int cb = 2 * pair;
        if (unit.index == 0) weights.wait(0);
        weights.wait(pair + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + 8 * kColBytes;
        auto * dst = reinterpret_cast<uint8_t *>(slot.data);
        cnn::clear_both_integer_accumulators();
        cnn::multiply_strided_column_pair_saturated<8>(
            a.mem_u8 + static_cast<size_t>(t0) * kTileB, kMemCbStride, w_base + static_cast<size_t>(cb) * kColBytes,
            w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasB,
            b_base + static_cast<size_t>(cb + 1) * kBiasB, dst, dst + static_cast<size_t>(kValChunkTiles) * kTileB,
            kValChunkTiles);
    }
};

struct CrossValUnpack {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const CrossValSatArgs & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::In<ValChunkSlot> slot) {
        constexpr int kChunkQuads = kValChunkTiles * kVecsPerTile;
        constexpr int kValidQuads = kM / 4;
        constexpr int kPartQuads = kChunkQuads / kWorkers;
        static_assert(kChunkQuads % kWorkers == 0);

        const int pair = unit.index / kValChunks;
        const int ch = unit.index - pair * kValChunks;
        const int q_base = ch * kChunkQuads;
        const int v0 = part.index * kPartQuads;
        const int v1 = v0 + kPartQuads;
        const Vector<uint8_t> zvec = Vector<uint8_t>::zero();

        for (int sub = 0; sub < 2; sub++) {
            const int cb = 2 * pair + sub;
            uint8_t * __restrict h_dst = a.val_u8 + static_cast<size_t>(cb) * kValHeadStride;
            const Vector<uint8_t> * __restrict src = slot.data + static_cast<size_t>(sub) * kChunkQuads;
            if (ch == 0 && part.index == 0) vector::store(h_dst, zvec);
            for (int v = v0; v < v1; v++) {
                const int q = q_base + v;
                if (q >= kValidQuads) break;
                vector::store(h_dst + static_cast<size_t>(4 * q + kValHeadPad) * rtd::kHeadDim,
                              i8::unpack_saturated_quad(src[v]));
                if (q == kValidQuads - 1) {
                    vector::store(h_dst + static_cast<size_t>(kM + kValHeadPad) * rtd::kHeadDim, zvec);
                }
            }
        }
    }
};

struct CrossValUnits {
    static int units(const CrossValSatArgs &) { return 4 * kValChunks; }
};

using CrossValSatPipe =
    schedule::Pipeline<CrossValSatArgs,
                       schedule::Chain<schedule::Stage<CrossValHmx, schedule::OnDriver<0>, schedule::Ring<2>>,
                                       schedule::Stage<CrossValUnpack, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       CrossValUnits>;

struct MsDeformArgs {
    const uint8_t * val_u8;
    const float * val_dq;
    const float * ref;
    const float * offsets;
    const float * attn_w;
    _Float16 * out;
};

struct MsDeformHeadTables {
    float wf[32];
    int32_t wi[32];
    int32_t wm1[32];
    int32_t off[32];
};

constexpr MsDeformHeadTables make_msdeform_head_tables() {
    MsDeformHeadTables t{};
    constexpr float kWf[3] = {80.0f, 40.0f, 20.0f};
    constexpr int32_t kWi[3] = {80, 40, 20};
    constexpr int32_t kOff[3] = {0, 6400, 8000};
    for (int l = 0; l < 32; l++) {
        const int lvl = (l < 12) ? (l / 4) : 2;
        t.wf[l] = kWf[lvl];
        t.wi[l] = kWi[lvl];
        t.wm1[l] = kWi[lvl] - 1;
        t.off[l] = kOff[lvl];
    }
    return t;
}
alignas(128) inline constexpr MsDeformHeadTables kMsHeadTables = make_msdeform_head_tables();

struct MsDeformStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const MsDeformArgs & a, schedule::Part<kParts> part) {
        const int chunk = (kQ + kWorkers - 1) / kWorkers;
        const int q0 = part.index * chunk;
        const int q1 = (q0 + chunk < kQ) ? (q0 + chunk) : kQ;

        Vector<float> v_sc_q15[kHeads], v_off[kHeads];
        const Vector<float> inv_q15 = Vector<float>::splat(1.0f / 32768.0f);
#pragma clang loop unroll(full)
        for (int h = 0; h < kHeads; h++) {
            v_sc_q15[h] = vector::load_unaligned(a.val_dq + 32 * h) * inv_q15;
            v_off[h] = vector::load_unaligned(a.val_dq + 256 + 32 * h);
        }

        const Vector<float> v_wf = vector::load(kMsHeadTables.wf);
        const Vector<int32_t> v_wi = vector::load(kMsHeadTables.wi);
        const Vector<uint16_t> v_wi_u16 = vector::reinterpret<uint16_t>(v_wi);
        const Vector<int32_t> v_wm1 = vector::load(kMsHeadTables.wm1);
        const Vector<int32_t> v_boff = vector::load(kMsHeadTables.off);

        const uint8_t * __restrict val = a.val_u8;
        const Vector<uint32_t> vzero = Vector<uint32_t>::zero();
        const Mask m48 = Mask::first_bytes(48);
        const Mask m64 = Mask::first_bytes(64);
        const Vector<float> v0f = Vector<float>::zero();
        const Vector<float> vneg_inf = Vector<float>::splat(-1e30f);
        const Vector<float> v05f = Vector<float>::splat(0.5f);
        const Vector<float> v1f = Vector<float>::splat(1.0f);
        const Vector<float> v32768 = Vector<float>::splat(32768.0f);
        const Vector<float> vlog2e = Vector<float>::splat(vector::math_constants::kLog2E);
        const Vector<int32_t> v0i = Vector<int32_t>::zero();
        const Vector<int32_t> v1i = Vector<int32_t>::splat(1);
        const Vector<int32_t> vm1i = Vector<int32_t>::splat(-1);
        const Vector<int32_t> vpad = Vector<int32_t>::splat(kValHeadPad);

        for (int q = q0; q < q1; q++) {
            const float * rp = a.ref + static_cast<size_t>(q) * 4;
            const Vector<float> vrx = Vector<float>::splat(rp[0]);
            const Vector<float> vry = Vector<float>::splat(rp[1]);
            const Vector<float> vsx = Vector<float>::splat(0.125f * rp[2]);
            const Vector<float> vsy = Vector<float>::splat(0.125f * rp[3]);
            const float * q_off = a.offsets + static_cast<size_t>(q) * 192;
            const float * q_aw = a.attn_w + static_cast<size_t>(q) * 96;

            Vector<float> head_out[kHeads];
            for (int hg = 0; hg < 2; hg++) {
                Vector<float> ev[4], sv[4], inv_s[4];
#pragma clang loop unroll(full)
                for (int s = 0; s < 4; s++) {
                    const int h = 4 * hg + s;
                    const Vector<float> aw = vector::select(m48, vector::load_unaligned(q_aw + h * kPts), vneg_inf);
                    const Vector<float> mh = vector::max_to_all_lanes(aw);
                    ev[s] = vector::select(m48, vector::exp2_softmax((aw - mh) * vlog2e), v0f);
                    sv[s] = ev[s];
                }
                vector::sum_to_all_lanes_batch<4>(sv);
                vector::reciprocal_batch<4>(sv, inv_s);

                for (int s = 0; s < 4; s++) {
                    const int h = 4 * hg + s;
                    const Vector<float> prob = ev[s] * inv_s[s];
                    const Vector<float> raw_off = vector::load_unaligned(q_off + h * 24);
                    const VectorPair<float> dxy = vector::deinterleave(v0f, raw_off);
                    const Vector<float> fx = (vrx + dxy.low() * vsx) * v_wf - v05f;
                    const Vector<float> fy = (vry + dxy.high() * vsy) * v_wf - v05f;

                    Vector<int32_t> x0 = vector::truncate_to_int32(fx);
                    x0 = x0 - vector::select(vector::to_float(x0) > fx, v1i, v0i);
                    Vector<int32_t> y0 = vector::truncate_to_int32(fy);
                    y0 = y0 - vector::select(vector::to_float(y0) > fy, v1i, v0i);

                    const Vector<float> wx1 = fx - vector::to_float(x0);
                    const Vector<float> wx0 = v1f - wx1;
                    const Vector<float> wy1 = fy - vector::to_float(y0);
                    const Vector<float> wy0 = v1f - wy1;

                    const Mask x0_ok = !(v0i > x0) & (v_wi > x0);
                    const Mask x1_ok = !(vm1i > x0) & (v_wm1 > x0);
                    const Mask y0_ok = !(v0i > y0) & (v_wi > y0);
                    const Mask y1_ok = !(vm1i > y0) & (v_wm1 > y0);

                    const Vector<float> aw_wy0 = vector::select(y0_ok, prob * wy0, v0f);
                    const Vector<float> aw_wy1 = vector::select(y1_ok, prob * wy1, v0f);
                    const Vector<float> w00 = vector::select(x0_ok, aw_wy0 * wx0, v0f);
                    const Vector<float> w01 = vector::select(x1_ok, aw_wy0 * wx1, v0f);
                    const Vector<float> w10 = vector::select(x0_ok, aw_wy1 * wx0, v0f);
                    const Vector<float> w11 = vector::select(x1_ok, aw_wy1 * wx1, v0f);
                    const Vector<float> w_in_v =
                        vector::sum_to_all_lanes(vector::select(m48, (w00 + w01) + (w10 + w11), v0f));

                    const Vector<uint32_t> q00 =
                        vector::reinterpret<uint32_t>(vector::truncate_to_int32(w00 * v32768 + v05f));
                    const Vector<uint32_t> q01 =
                        vector::reinterpret<uint32_t>(vector::truncate_to_int32(w01 * v32768 + v05f));
                    const Vector<uint32_t> q10 =
                        vector::reinterpret<uint32_t>(vector::truncate_to_int32(w10 * v32768 + v05f));
                    const Vector<uint32_t> q11 =
                        vector::reinterpret<uint32_t>(vector::truncate_to_int32(w11 * v32768 + v05f));
                    const Vector<uint32_t> vc00_v = q00 | (q00 << 16);
                    const Vector<uint32_t> vc01_v = q01 | (q01 << 16);
                    const Vector<uint32_t> vc10_v = q10 | (q10 << 16);
                    const Vector<uint32_t> vc11_v = q11 | (q11 << 16);

                    const Vector<int32_t> x0_s = vector::select(x0_ok | x1_ok, x0, v0i);
                    const Vector<int32_t> y0_s = vector::select(y0_ok, y0, v0i);
                    const Vector<int32_t> y1_s = vector::select(y1_ok, y0 + v1i, v0i);
                    const Vector<int32_t> r0_tok = vector::multiply_low_halfwords(y0_s, v_wi_u16);
                    const Vector<int32_t> r1_tok = vector::multiply_low_halfwords(y1_s, v_wi_u16);
                    const Vector<int32_t> base_x = v_boff + x0_s + vpad;
                    const Vector<int32_t> voff0 = (base_x + r0_tok) << 5;
                    const Vector<int32_t> voff1 = (base_x + r1_tok) << 5;

                    const uint8_t * __restrict h_base = val + static_cast<size_t>(h) * kValHeadStride;
                    VectorPair<uint32_t> acc = vector::make_pair(vzero, vzero);
                    for (int p = 0; p < kPts; p += 2) {
                        const int32_t o00 = vector::extract_word(voff0, p);
                        const int32_t o01 = vector::extract_word(voff1, p);
                        const int32_t o10 = vector::extract_word(voff0, p + 1);
                        const int32_t o11 = vector::extract_word(voff1, p + 1);
                        const Vector<uint8_t> r00 = vector::load_unaligned(h_base + o00);
                        const Vector<uint8_t> r01 = vector::load_unaligned(h_base + o01);
                        const Vector<uint8_t> r10 = vector::load_unaligned(h_base + o10);
                        const Vector<uint8_t> r11 = vector::load_unaligned(h_base + o11);
                        const Vector<uint16_t> vc00 = vector::reinterpret<uint16_t>(
                            vector::select(m64, Vector<int32_t>::splat(vector::extract_word(vc00_v, p)),
                                           Vector<int32_t>::splat(vector::extract_word(vc01_v, p))));
                        acc = vector::multiply_accumulate_widening(acc, vector::widen(r00).low(), vc00);
                        const Vector<uint16_t> vc01 = vector::reinterpret<uint16_t>(
                            vector::select(m64, Vector<int32_t>::splat(vector::extract_word(vc10_v, p)),
                                           Vector<int32_t>::splat(vector::extract_word(vc11_v, p))));
                        acc = vector::multiply_accumulate_widening(acc, vector::widen(r01).low(), vc01);
                        const Vector<uint16_t> vc10 = vector::reinterpret<uint16_t>(
                            vector::select(m64, Vector<int32_t>::splat(vector::extract_word(vc00_v, p + 1)),
                                           Vector<int32_t>::splat(vector::extract_word(vc01_v, p + 1))));
                        acc = vector::multiply_accumulate_widening(acc, vector::widen(r10).low(), vc10);
                        const Vector<uint16_t> vc11 = vector::reinterpret<uint16_t>(
                            vector::select(m64, Vector<int32_t>::splat(vector::extract_word(vc10_v, p + 1)),
                                           Vector<int32_t>::splat(vector::extract_word(vc11_v, p + 1))));
                        acc = vector::multiply_accumulate_widening(acc, vector::widen(r11).low(), vc11);
                    }
                    const Vector<int32_t> lo = vector::reinterpret<int32_t>(acc.low());
                    const Vector<int32_t> hi = vector::reinterpret<int32_t>(acc.high());
                    const VectorPair<int32_t> ch_pair = vector::interleave(hi, lo);
                    const Vector<int32_t> ch = ch_pair.low() + ch_pair.high();
                    head_out[h] = vector::to_float(ch) * v_sc_q15[h] + v_off[h] * w_in_v;
                }
            }

            Vector<_Float16> * dst = vector::vectors(a.out + static_cast<size_t>(q) * kD);
#pragma clang loop unroll(full)
            for (int p = 0; p < 4; p++) {
                dst[p] = vector::to_float16(head_out[2 * p + 0], head_out[2 * p + 1]);
            }
        }
    }
};

struct OneMsDeformUnit {
    static int units(const MsDeformArgs &) { return 1; }
};

using MsDeformPipe =
    schedule::Pipeline<MsDeformArgs,
                       schedule::Chain<schedule::Stage<MsDeformStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OneMsDeformUnit>;

struct FfnQuantArgs {
    const _Float16 * src;
    const float * q_params;
    uint8_t * dst_u8;
    int rows;
    int tiles;
};

struct FfnQuantStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const FfnQuantArgs & a, schedule::Part<kParts> part) {
        const int total_quads = a.tiles * kVecsPerTile;
        const int chunk = (total_quads + kWorkers - 1) / kWorkers;
        const int q0 = part.index * chunk;
        const int q1 = (q0 + chunk < total_quads) ? (q0 + chunk) : total_quads;
        const size_t plane_vecs = static_cast<size_t>(total_quads);
        Vector<uint8_t> * dst = vector::vectors(a.dst_u8);
        const Vector<float> zero = Vector<float>::zero();

        Vector<float> inv[8], zm[8];
#pragma clang loop unroll(full)
        for (int cb = 0; cb < 8; cb++) {
            inv[cb] = vector::load_unaligned(a.q_params + 32 * cb);
            zm[cb] = vector::load_unaligned(a.q_params + 256 + 32 * cb) + 0.5f;
        }

        for (int q = q0; q < q1; q++) {
            const int r0 = 4 * q;
            for (int h = 0; h < 4; h++) {
                Vector<float> lo[4], hi[4];
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; r++) {
                    if (r0 + r < a.rows) {
                        const VectorPair<float> f =
                            vector::to_float32(vector::vectors(a.src + static_cast<size_t>(r0 + r) * kD)[h]);
                        lo[r] = f.low();
                        hi[r] = f.high();
                    } else {
                        lo[r] = zero;
                        hi[r] = zero;
                    }
                }
                dst[static_cast<size_t>(2 * h + 0) * plane_vecs + q] =
                    w8a8::quant_4_f32_to_quad(lo[0], lo[1], lo[2], lo[3], inv[2 * h], zm[2 * h]);
                dst[static_cast<size_t>(2 * h + 1) * plane_vecs + q] =
                    w8a8::quant_4_f32_to_quad(hi[0], hi[1], hi[2], hi[3], inv[2 * h + 1], zm[2 * h + 1]);
            }
        }
    }
};

struct OneFfnQuantUnit {
    static int units(const FfnQuantArgs &) { return 1; }
};

using FfnQuantPipe =
    schedule::Pipeline<FfnQuantArgs,
                       schedule::Chain<schedule::Stage<FfnQuantStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OneFfnQuantUnit>;

struct DecInitCopyArgs {
    const _Float16 * src_target;
    const float * src_ref_unact;
    int rows;
};
struct TargetPort : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {};
struct RefUnactPort : schedule::Tensor<float, schedule::Memory::kDdr> {};
struct RefPort : schedule::Tensor<float, schedule::Memory::kDdr> {};
using DecInitCopyUses = schedule::Placed<DecInitCopyArgs, Writes<TargetPort>, Writes<RefUnactPort>, Writes<RefPort>>;

struct DecInitCopyStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const DecInitCopyUses & a, schedule::Part<kParts> part) {
        const int chunk = (a.rows + kWorkers - 1) / kWorkers;
        const int q0 = part.index * chunk;
        const int q1 = (q0 + chunk < a.rows) ? (q0 + chunk) : a.rows;
        _Float16 * dt = a.write<TargetPort>();
        float * du = a.write<RefUnactPort>();
        float * dr = a.write<RefPort>();
        alignas(128) float u_buf[32];
        alignas(128) float s_buf[32];
        for (int qb = q0; qb < q1; qb += 8) {
            const int cnt = (q1 - qb < 8) ? (q1 - qb) : 8;
            for (int k = 0; k < cnt; k++) {
                const int q = qb + k;
                const Vector<_Float16> * sv = vector::vectors(a.src_target + static_cast<size_t>(q) * kD);
                Vector<_Float16> * dv = vector::vectors(dt + static_cast<size_t>(q) * kD);
#pragma clang loop unroll(full)
                for (int h = 0; h < 4; h++) dv[h] = sv[h];
#pragma clang loop unroll(full)
                for (int c = 0; c < 4; c++) {
                    const float u = a.src_ref_unact[q * 4 + c];
                    du[q * 4 + c] = u;
                    u_buf[4 * k + c] = u;
                }
            }
            for (int i = 4 * cnt; i < 32; i++) u_buf[i] = 0.0f;
            const Vector<float> sv = vector::sigmoid(vector::load(u_buf));
            if (cnt == 8) {
                vector::store_unaligned(dr + static_cast<size_t>(qb) * 4, sv);
            } else {
                vector::store(s_buf, sv);
                std::memcpy(dr + static_cast<size_t>(qb) * 4, s_buf, static_cast<size_t>(4 * cnt) * sizeof(float));
            }
        }
    }
};

struct OneInitUnit {
    static int units(const DecInitCopyArgs &) { return 1; }
};

using DecInitCopyPipe =
    schedule::Pipeline<DecInitCopyUses,
                       schedule::Chain<schedule::Stage<DecInitCopyStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
                       OneInitUnit>;

struct ChunkCount {
    static constexpr int count(const DecoderValues & a) { return (a.batch + 1) / 2; }
};

struct ChunkItem {
    const DecoderValues * root;
    int b0;
    int cur_b;
    int rows;
    int ffn_tiles;
};

struct ChunkScope {
    static constexpr ChunkItem of(const DecoderValues & a, int idx) {
        const int b0 = 2 * idx;
        const int cur_b = (a.batch - b0 >= 2) ? 2 : 1;
        const int rows = cur_b * kQ;
        return {&a, b0, cur_b, rows, (rows + 63) / 64};
    }
};

struct LoadMemOf {
    static p8::ContiguousDmaArgs of(const ChunkItem & c) {
        return {static_cast<size_t>(c.b0) * kMemImgBytes, static_cast<size_t>(c.cur_b) * kMemImgBytes, 0};
    }
};

struct InitCopyOf {
    static DecInitCopyArgs plan(const ChunkItem & c) { return {nullptr, nullptr, c.rows}; }
    static DecInitCopyArgs of(const schedule::Placed<ChunkItem, Reads<InitTargetDdr>, Reads<InitRefDdr>> & a) {
        return {a.read<InitTargetDdr>() + static_cast<size_t>(a.b0) * kQ * kD,
                a.read<InitRefDdr>() + static_cast<size_t>(a.b0) * kQ * 4, a.rows};
    }
};

struct LayerCount {
    static constexpr int count(const ChunkItem &) { return rtd::kDecoderLayers; }
};

struct LayerItem {
    const ChunkItem * c;
    int l;
};

struct LayerScope {
    static constexpr LayerItem of(const ChunkItem & c, int l) { return {&c, l}; }
};

struct ChunkImgCount {
    static constexpr int count(const LayerItem & li) { return li.c->cur_b; }
};

struct ChunkImgItem {
    const ChunkItem * c;
    int l;
    int ib;
};

struct ChunkImgScope {
    static constexpr ChunkImgItem of(const LayerItem & li, int ib) { return {li.c, li.l, ib}; }
};

struct QPos0Of {
    static QPos0Args plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static QPos0Args of(const schedule::Placed<LayerItem, Reads<RefBuf>, Writes<QPosH>> & a) {
        return {a.read<RefBuf>(), a.c->root->qpos0_wt_b, a.write<QPosH>(), a.c->rows};
    }
};

struct QPos1Of {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<QPosH>, Writes<QPos>> & a) {
        return {.lin = a.c->root->qpos1_lin, .rows = a.c->rows, .src_a = a.read<QPosH>(), .dst = a.write<QPos>()};
    }
};

struct SelfQkOf {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(
        const schedule::Placed<LayerItem, Reads<TargetBuf>, Reads<QPos>, Writes<QBuf>, Writes<KBuf>> & a) {
        return {.lin = a.c->root->layers[a.l].self_qk,
                .rows = a.c->rows,
                .src_a = a.read<TargetBuf>(),
                .src_b = a.read<QPos>(),
                .dst = a.write<QBuf>(),
                .dst2 = a.write<KBuf>()};
    }
};

struct SelfVOf {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Writes<VBuf>> & a) {
        return {.lin = a.c->root->layers[a.l].self_v,
                .rows = a.c->rows,
                .src_a = a.read<TargetBuf>(),
                .dst = a.write<VBuf>()};
    }
};

struct SelfPackKvOf {
    static w8a8::SelfAttnArgs plan(const ChunkImgItem &) {
        return {nullptr, nullptr, nullptr, nullptr, kQ, kDecBlocks};
    }
    static w8a8::SelfAttnArgs of(const schedule::Placed<ChunkImgItem, Reads<KBuf>, Reads<VBuf>> & a) {
        const size_t off = static_cast<size_t>(a.ib) * kQ * kD;
        return {nullptr, a.read<KBuf>() + off, a.read<VBuf>() + off, nullptr, kQ, kDecBlocks};
    }
};

struct SelfAttnOf {
    static w8a8::SelfAttnArgs plan(const ChunkImgItem &) {
        return {nullptr, nullptr, nullptr, nullptr, kQ, kDecBlocks};
    }
    static w8a8::SelfAttnArgs of(const schedule::Placed<ChunkImgItem, Reads<QBuf>, Updates<AttnOut>> & a) {
        const size_t off = static_cast<size_t>(a.ib) * kQ * kD;
        return {a.read<QBuf>() + off, nullptr, nullptr, a.write<AttnOut>() + off, kQ, kDecBlocks};
    }
};

struct SelfOutOf {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(
        const schedule::Placed<LayerItem, Reads<AttnOut>, Reads<TargetBuf>, Writes<TargetTmp>> & a) {
        return {.lin = a.c->root->layers[a.l].self_out,
                .rows = a.c->rows,
                .src_a = a.read<AttnOut>(),
                .dst = a.write<TargetTmp>(),
                .residual = a.read<TargetBuf>(),
                .ln_gamma = a.c->root->layers[a.l].norm1,
                .ln_beta = a.c->root->layers[a.l].norm1 + kD};
    }
};

struct CrossOffAttwOf {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(
        const schedule::Placed<LayerItem, Reads<TargetTmp>, Reads<QPos>, Writes<OffsetsBuf>, Writes<AttnWBuf>> & a) {
        return {.lin = a.c->root->layers[a.l].cross_off_attw,
                .rows = a.c->rows,
                .src_a = a.read<TargetTmp>(),
                .src_b = a.read<QPos>(),
                .dst = a.write<OffsetsBuf>(),
                .dst2 = a.write<AttnWBuf>(),
                .split_cols = 192};
    }
};

struct CrossValOf {
    static CrossValSatArgs plan(const ChunkImgItem &) { return {}; }
    static CrossValSatArgs of(const schedule::Placed<ChunkImgItem, Reads<MemU8>, Writes<ValU8>> & a) {
        return {a.c->root->layers[a.l].cross_val, a.read<MemU8>() + static_cast<size_t>(a.ib) * kMemImgBytes,
                a.write<ValU8>()};
    }
};

struct CrossSampleOf {
    static MsDeformArgs plan(const ChunkImgItem &) { return {}; }
    static MsDeformArgs of(const schedule::Placed<ChunkImgItem, Reads<ValU8>, Reads<RefBuf>, Reads<OffsetsBuf>,
                                                  Reads<AttnWBuf>, Updates<CrossOut>> & a) {
        return {a.read<ValU8>(),
                a.c->root->layers[a.l].val_dq,
                a.read<RefBuf>() + static_cast<size_t>(a.ib) * kQ * 4,
                a.read<OffsetsBuf>() + static_cast<size_t>(a.ib) * kQ * 192,
                a.read<AttnWBuf>() + static_cast<size_t>(a.ib) * kQ * 96,
                a.write<CrossOut>() + static_cast<size_t>(a.ib) * kQ * kD};
    }
};

struct CrossOutOf {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(
        const schedule::Placed<LayerItem, Reads<CrossOut>, Reads<TargetTmp>, Writes<TargetBuf>> & a) {
        return {.lin = a.c->root->layers[a.l].cross_out,
                .rows = a.c->rows,
                .src_a = a.read<CrossOut>(),
                .dst = a.write<TargetBuf>(),
                .residual = a.read<TargetTmp>(),
                .ln_gamma = a.c->root->layers[a.l].norm2,
                .ln_beta = a.c->root->layers[a.l].norm2 + kD};
    }
};

struct FfnQuantOf {
    static FfnQuantArgs plan(const LayerItem & li) { return {nullptr, nullptr, nullptr, li.c->rows, li.c->ffn_tiles}; }
    static FfnQuantArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Writes<FfnInU8>> & a) {
        return {a.read<TargetBuf>(), reinterpret_cast<const float *>(a.c->root->layers[a.l].ffn_fc1.aux),
                a.write<FfnInU8>(), a.c->rows, a.c->ffn_tiles};
    }
};

struct Ffn1SatOf {
    static p8::SatConvArgs of(const LayerItem & a) {
        const auto & lin = a.c->root->layers[a.l].ffn_fc1;
        const size_t plane_b = static_cast<size_t>(a.c->ffn_tiles) * kTileB;
        return {{lin.weights, lin.out_blocks, lin.aux, nullptr}, a.c->ffn_tiles, plane_b, plane_b, 0, 0, 0, 0, 0, 0};
    }
};

struct Ffn2I32Of {
    static w8a8::StaticI32Args plan(const LayerItem & li) { return {.rows = li.c->rows, .tiles = li.c->ffn_tiles}; }
    static w8a8::StaticI32Args of(const schedule::Placed<LayerItem, Reads<FfnHU8>, Updates<TargetBuf>> & a) {
        _Float16 * tgt = a.write<TargetBuf>();
        return {.lin = a.c->root->layers[a.l].ffn_fc2,
                .src_u8 = a.read<FfnHU8>(),
                .src_plane_bytes = static_cast<size_t>(a.c->ffn_tiles) * kTileB,
                .rows = a.c->rows,
                .tiles = a.c->ffn_tiles,
                .dst = tgt,
                .residual = tgt,
                .ln_gamma = a.c->root->layers[a.l].norm3,
                .ln_beta = a.c->root->layers[a.l].norm3 + kD};
    }
};

struct DecBbox0Of {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Writes<BboxH0>> & a) {
        return {.lin = a.c->root->layers[a.l].bbox0,
                .rows = a.c->rows,
                .src_a = a.read<TargetBuf>(),
                .dst = a.write<BboxH0>()};
    }
};

struct DecBbox1Of {
    static w8a8::LinearArgs plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<BboxH0>, Writes<BboxH1>> & a) {
        return {.lin = a.c->root->layers[a.l].bbox1,
                .rows = a.c->rows,
                .src_a = a.read<BboxH0>(),
                .dst = a.write<BboxH1>()};
    }
};

struct DecBbox2Of {
    static BboxHead2Args plan(const LayerItem & li) { return {.rows = li.c->rows}; }
    static BboxHead2Args of(
        const schedule::Placed<LayerItem, Reads<BboxH1>, Updates<RefUnactBuf>, Updates<RefBuf>> & a) {
        float * unact = a.write<RefUnactBuf>();
        return {a.read<BboxH1>(),
                a.c->root->layers[a.l].bbox2,
                unact,
                unact,
                a.write<RefBuf>(),
                (a.l == rtd::kDecoderLayers - 1) ? (a.c->root->pred_boxes + static_cast<size_t>(a.c->b0) * kQ * 4)
                                                 : nullptr,
                a.c->rows};
    }
};

struct DecScore5Of {
    static w8a8::LinearArgs plan(const ChunkItem & c) { return {.rows = c.rows}; }
    static w8a8::LinearArgs of(const schedule::Placed<ChunkItem, Reads<TargetBuf>> & a) {
        return {.lin = a.root->dec_score5_lin,
                .rows = a.rows,
                .src_a = a.read<TargetBuf>(),
                .dst = a.root->pred_logits + static_cast<size_t>(a.b0) * kQ * rtd::kClasses,
                .out_cols = rtd::kClasses};
    }
};

using DecoderSequence = schedule::Sequence<
    schedule::Serial<p8::DeclareTensors<DecoderValues, InitTargetDdr, InitRefDdr>>,
    schedule::Repeat<
        BatchCount,
        schedule::With<
            BatchScope,
            schedule::Bound<p8::ContiguousLoadPipe<runtime::DmaBypass::kBoth>, EsLoadMemOf, MemoryDdr, EsMemU8>,
            schedule::Bound<w8a8::StaticI32LinearPipe<256, 256, w8a8::StaticI32Out::kFp16Ln>, EsEncOutOf>,
            schedule::Bound<w8a8::W8A8LinearPipe<256, 96, w8a8::InMode::kFp16, w8a8::OutMode::kMaxScore80>, EsScoreOf>,
            schedule::Serial<TopK300Select>, schedule::Bound<TopKCopyPipe, EsTopKCopyOf>,
            schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, EsBbox0Of>,
            schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, EsBbox1Of>,
            schedule::Bound<BboxHead2Pipe, EsBbox2Of>>>,
    schedule::Repeat<
        ChunkCount,
        schedule::With<
            ChunkScope, schedule::Bound<p8::ContiguousLoadPipe<runtime::DmaBypass::kBoth>, LoadMemOf, MemoryDdr, MemU8>,
            schedule::Bound<DecInitCopyPipe, InitCopyOf, TargetBuf, RefUnactBuf, RefBuf>,
            schedule::Repeat<
                LayerCount,
                schedule::With<
                    LayerScope, schedule::Bound<QPos0Pipe, QPos0Of>,
                    schedule::Bound<w8a8::W8A8LinearPipe<512, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, QPos1Of>,
                    schedule::Bound<
                        w8a8::W8A8LinearPipe<256, 512, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp16Split2>,
                        SelfQkOf>,
                    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, SelfVOf>,
                    schedule::Serial<p8::DeclareTensors<LayerItem, AttnOut>>,
                    schedule::Repeat<
                        ChunkImgCount,
                        schedule::With<ChunkImgScope,
                                       schedule::Bound<w8a8::PackKvPipe<kDecBlocks>, SelfPackKvOf, AttnK, AttnV>,
                                       schedule::Bound<w8a8::SelfAttnCorePipe<kDecBlocks>, SelfAttnOf, AttnK, AttnV>>>,
                    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>,
                                    SelfOutOf>,
                    schedule::Bound<
                        w8a8::W8A8LinearPipe<256, 288, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp32Split2>,
                        CrossOffAttwOf>,
                    schedule::Serial<p8::DeclareTensors<LayerItem, CrossOut>>,
                    schedule::Repeat<ChunkImgCount,
                                     schedule::With<ChunkImgScope, schedule::Bound<CrossValSatPipe, CrossValOf>,
                                                    schedule::Bound<MsDeformPipe, CrossSampleOf>>>,
                    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>,
                                    CrossOutOf>,
                    schedule::Bound<FfnQuantPipe, FfnQuantOf>,
                    schedule::Bound<p8::SatConv1x1Pipe<8, 32>, Ffn1SatOf, FfnInU8, FfnHU8>,
                    schedule::Bound<w8a8::StaticI32LinearPipe<1024, 256, w8a8::StaticI32Out::kFp16AddLn>, Ffn2I32Of>,
                    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>,
                                    DecBbox0Of>,
                    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>,
                                    DecBbox1Of>,
                    schedule::Bound<BboxHead2Pipe, DecBbox2Of>>>,
            schedule::Bound<w8a8::W8A8LinearPipe<256, 96, w8a8::InMode::kFp16, w8a8::OutMode::kFp32Trunc>,
                            DecScore5Of>>>>;

using DecoderGraph = schedule::Graph<DecoderValues, DecoderLayout, DecoderSequence>;

}

runtime::Status run_decoder(const schedule::GraphUse & use, const DecoderValues & a) {
    return DecoderGraph::run(use, a);
}

}
