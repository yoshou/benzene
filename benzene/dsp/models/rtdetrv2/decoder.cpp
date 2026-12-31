#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/rtdetrv2/rtdetrv2.h"
#include "dsp/models/rtdetrv2/w8a8_ops.h"
#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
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
namespace dc_part = rtd::dec_common_part;
namespace dm_part = rtd::dec_layer_meta_part;
namespace cnn = tile::cnn_int8;
namespace i8 = tile::int8;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

constexpr int kWorkers = runtime::kHvxThreads;
constexpr int kQ = rtd::kQueries;           // 300
constexpr int kM = rtd::kMemoryTokens;      // 8400
constexpr int kMemTiles = rtd::kMemTiles;   // 132
constexpr int kD = rtd::kHidden;            // 256
constexpr int kHeads = rtd::kHeads;         // 8
constexpr int kPts = rtd::kTotalPoints;     // 12
constexpr int kDecBlocks = 10;              // ceil(300 / 32)
constexpr size_t kTileB = tile::kTileBytes;
constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kBiasB = cnn::kBiasBlockBytes;
constexpr size_t kMemU8ImgBytes = static_cast<size_t>(rtd::kMemU8ImgBytes);  // 2,162,688 B
constexpr size_t kMemCbStride = static_cast<size_t>(kMemTiles) * kTileB;      // 270,336 B

struct AlignedDeleter {
    void operator()(uint8_t * p) const { std::free(p); }
};
using AlignedBuf = std::unique_ptr<uint8_t[], AlignedDeleter>;

AlignedBuf alloc_aligned(size_t bytes) {
    void * p = nullptr;
    if (posix_memalign(&p, kTileB, ((bytes + kTileB - 1) / kTileB) * kTileB) != 0) return nullptr;
    return AlignedBuf(static_cast<uint8_t *>(p));
}

struct DecWorkspace {
    int capacity = 0;
    AlignedBuf init_target;  // [cap][300][256] FP16
    AlignedBuf init_ref;     // [cap][300][4]   FP32

    runtime::Status ensure(int batch) {
        if (batch <= capacity) return {};
        const int cap = (batch < 2) ? 2 : batch;
        init_target = alloc_aligned(static_cast<size_t>(cap) * kQ * kD * sizeof(_Float16));
        init_ref = alloc_aligned(static_cast<size_t>(cap) * kQ * 4 * sizeof(float));
        if (!init_target || !init_ref) {
            capacity = 0;
            return std::unexpected(runtime::Error::kNoMemory);
        }
        capacity = cap;
        return {};
    }
};

// Hardware UDMA load of unified memory_u8 from DDR into VTCM (DmaBypass::kBoth).
struct LoadMemArgs {
    const uint8_t * src_ddr;
    size_t num_bytes;
};
struct MemDstPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
using LoadMemUses = schedule::Placed<LoadMemArgs, Writes<MemDstPort>>;

struct LoadMemStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const LoadMemUses & a, schedule::Local<schedule::LaneRing> lane_ring) {
        lane_ring.data->initialize_with_scalar_stores(runtime::DmaBypass::kBoth);
        lane_ring.data->push_contiguous(a.write<MemDstPort>(), a.src_ddr, static_cast<uint32_t>(a.num_bytes));
        lane_ring.data->drain();
    }
};
struct OneLoadMemUnit {
    static int units(const LoadMemArgs &) { return 1; }
};
using LoadMemU8Pipe = schedule::Pipeline<
    LoadMemUses, schedule::Chain<schedule::Stage<LoadMemStage, schedule::OnWorkers<0>>>, OneLoadMemUnit>;

// ===========================================================================
// GRAPH 1: EncSelectGraph (Per-Image UDMA MemU8 + StaticI32 enc_output + enc_score + Hist-Top300 + enc_bbox)
// ===========================================================================
struct EncSelectValues {
    const uint8_t * memory_u8;  // [8 cb][132 tiles][2048 B] in DDR
    _Float16 * init_target_out; // [300][256] in DDR
    float * init_ref_out;       // [300][4]   in DDR
    w8a8::I32LinearRef enc_out_lin;
    w8a8::LinearRef enc_score_lin;
    w8a8::LinearRef enc_bbox0_lin;
    w8a8::LinearRef enc_bbox1_lin;
    const float * enc_norm;     // [256 gamma, 256 beta]
    const float * enc_bbox2;    // [4][256] W + [4] b
    const float * anchors;      // [8400][4]
    const uint8_t * valid_mask; // [8400]
};

struct EsMemU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return kMemU8ImgBytes; }  // 2.0625 MiB
};
struct EsOutMem : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kM) * kD * sizeof(_Float16); }  // 4.10 MiB
};
struct EsScores : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes() { return static_cast<size_t>(kM) * sizeof(float); }
};
struct EsTopIdx : schedule::Tensor<int32_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes() { return static_cast<size_t>(kQ) * sizeof(int32_t); }
};
struct EsContent : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kQ) * kD * sizeof(_Float16); }
};
struct EsAnchors : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes() { return static_cast<size_t>(kQ) * 4 * sizeof(float); }
};
struct EsBboxH0 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kQ) * kD * sizeof(_Float16); }
};
struct EsBboxH1 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kQ) * kD * sizeof(_Float16); }
};

struct EncSelectLayout {
    static constexpr EncSelectValues planned() { return {}; }
    template <class T>
    static constexpr size_t bytes(const EncSelectValues &, const T *) {
        return T::bytes();
    }
};

struct EsLoadMemOf {
    static LoadMemArgs of(const EncSelectValues & a) { return {a.memory_u8, kMemU8ImgBytes}; }
};

struct EsEncOutOf {
    static w8a8::StaticI32Args plan(const EncSelectValues &) { return {.rows = kM, .tiles = kMemTiles}; }
    static w8a8::StaticI32Args of(const schedule::Placed<EncSelectValues, Reads<EsMemU8>, Writes<EsOutMem>> & a) {
        return {.lin = a.enc_out_lin,
                .src_u8 = a.read<EsMemU8>(),
                .src_plane_bytes = kMemCbStride,
                .rows = kM,
                .tiles = kMemTiles,
                .dst = a.write<EsOutMem>(),
                .ln_gamma = a.enc_norm,
                .ln_beta = a.enc_norm + kD};
    }
};

struct EsScoreOf {
    static w8a8::LinearArgs plan(const EncSelectValues &) { return {.rows = kM}; }
    static w8a8::LinearArgs of(const schedule::Placed<EncSelectValues, Reads<EsOutMem>, Writes<EsScores>> & a) {
        return {.lin = a.enc_score_lin,
                .rows = kM,
                .src_a = a.read<EsOutMem>(),
                .valid_mask = a.valid_mask,
                .dst = a.write<EsScores>()};
    }
};

// Exact 64-bucket L1D histogram Top-300 selection (256 B histogram in L1D, collects only ~350 candidates!).
struct TopK300Select {
    static void run(const schedule::Placed<EncSelectValues, Reads<EsScores>, Writes<EsTopIdx>> & a) {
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
                if (b < 0) b = 0;
                else if (b >= kBins) b = kBins - 1;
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

        // Exact lower threshold for cut_bin (slightly below bin floor to avoid FP rounding misses).
        const float thr =
            (span > 1e-6f && cut_bin > 0) ? (min_s + (static_cast<float>(cut_bin) - 1e-3f) * (span / (kBins - 1)))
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
using TopKCopyPipe = schedule::Pipeline<
    TopKCopyArgs, schedule::Chain<schedule::Stage<TopKCopyStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneTopKUnit>;

struct EsTopKCopyOf {
    static TopKCopyArgs plan(const EncSelectValues &) { return {}; }
    static TopKCopyArgs of(const schedule::Placed<EncSelectValues, Reads<EsOutMem>, Reads<EsTopIdx>, Writes<EsContent>,
                                                  Writes<EsAnchors>> & a) {
        return {a.read<EsOutMem>(), a.read<EsTopIdx>(), a.anchors, a.write<EsContent>(), a.init_target_out,
                a.write<EsAnchors>()};
    }
};

struct EsBbox0Of {
    static w8a8::LinearArgs plan(const EncSelectValues &) { return {.rows = kQ}; }
    static w8a8::LinearArgs of(const schedule::Placed<EncSelectValues, Reads<EsContent>, Writes<EsBboxH0>> & a) {
        return {.lin = a.enc_bbox0_lin, .rows = kQ, .src_a = a.read<EsContent>(), .dst = a.write<EsBboxH0>()};
    }
};

struct EsBbox1Of {
    static w8a8::LinearArgs plan(const EncSelectValues &) { return {.rows = kQ}; }
    static w8a8::LinearArgs of(const schedule::Placed<EncSelectValues, Reads<EsBboxH0>, Writes<EsBboxH1>> & a) {
        return {.lin = a.enc_bbox1_lin, .rows = kQ, .src_a = a.read<EsBboxH0>(), .dst = a.write<EsBboxH1>()};
    }
};

// Vectorized FP32 Bbox2 (256->4) in direct logit space + batched HVX vector::sigmoid (8 queries = 32 coords at once!).
struct BboxHead2Args {
    const _Float16 * feat;
    const float * w_b;
    const float * base_in;
    float * unact_out;
    float * ref_out;
    float * final_out;
    int rows;
};

template <class A, class... Ts>
struct DeclareTensors {
    static void run(const schedule::Placed<A, Writes<Ts>...> &) {}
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
using BboxHead2Pipe = schedule::Pipeline<
    BboxHead2Args, schedule::Chain<schedule::Stage<BboxHead2Stage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneBboxUnit>;

struct EsBbox2Of {
    static BboxHead2Args plan(const EncSelectValues &) { return {.rows = kQ}; }
    static BboxHead2Args of(const schedule::Placed<EncSelectValues, Reads<EsBboxH1>, Reads<EsAnchors>> & a) {
        return {a.read<EsBboxH1>(), a.enc_bbox2, a.read<EsAnchors>(), a.init_ref_out, nullptr, nullptr, kQ};
    }
};

using EncSelectSequence = schedule::Sequence<
    schedule::Bound<LoadMemU8Pipe, EsLoadMemOf, EsMemU8>,
    schedule::Bound<w8a8::StaticI32LinearPipe<256, 256, w8a8::StaticI32Out::kFp16Ln>, EsEncOutOf>,
    schedule::Bound<w8a8::W8A8LinearPipe<256, 96, w8a8::InMode::kFp16, w8a8::OutMode::kMaxScore80>, EsScoreOf>,
    schedule::Serial<TopK300Select>,
    schedule::Bound<TopKCopyPipe, EsTopKCopyOf>,
    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, EsBbox0Of>,
    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, EsBbox1Of>,
    schedule::Bound<BboxHead2Pipe, EsBbox2Of>>;

using EncSelectGraph = schedule::Graph<EncSelectValues, EncSelectLayout, EncSelectSequence>;

// ===========================================================================
// GRAPH 2: DecLayersGraph<kB> (All 6 Decoder Layers + dec_score_head.5, VTCM-resident MemU8!)
// ===========================================================================
struct DecLayerParams {
    w8a8::LinearRef self_qk;         // fused 256->512
    w8a8::LinearRef self_v;          // 256->256
    w8a8::LinearRef self_out;        // 256->256
    w8a8::SatLinearRef cross_val;    // static sat.ub 256->256 (reads VTCM MemU8!)
    w8a8::LinearRef cross_off_attw;  // fused 256->288 (192 offsets + 96 attn_w)
    w8a8::LinearRef cross_out;       // 256->256
    w8a8::SatLinearRef ffn_fc1;      // static sat.ub 256->1024 ReLU fused (aux = [inv_s, zp])
    w8a8::I32LinearRef ffn_fc2;      // static INT8->INT32 1024->256 + Add + LN in-place!
    w8a8::LinearRef bbox0;           // 256->256
    w8a8::LinearRef bbox1;           // 256->256
    const float * norm1;
    const float * norm2;
    const float * norm3;
    const float * val_dq;            // [256 s, 256 -zp*s]
    const float * bbox2;             // [4][256] W + [4] b
};

struct DecLayersValues {
    const uint8_t * memory_u8;  // [kB][8 cb][132 tiles][2048 B] DDR
    const _Float16 * init_target;
    const float * init_ref;
    float * pred_logits;
    float * pred_boxes;
    const float * qpos0_wt_b;   // W^T[4][512] + b[512]
    w8a8::LinearRef qpos1_lin;
    w8a8::LinearRef dec_score5_lin;
    DecLayerParams layers[rtd::kDecoderLayers];
};

// Query Position Embedding Layer 0: FP32 [rows, 4] -> ReLU(x @ W^T + b) -> FP16 [rows, 512]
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
                const Vector<float> y0 =
                    vector::load_unaligned(bias + 32 * v0) + vector::load_unaligned(wt + 0 * 512 + 32 * v0) * r0 +
                    vector::load_unaligned(wt + 1 * 512 + 32 * v0) * r1 +
                    vector::load_unaligned(wt + 2 * 512 + 32 * v0) * r2 +
                    vector::load_unaligned(wt + 3 * 512 + 32 * v0) * r3;
                const Vector<float> y1 =
                    vector::load_unaligned(bias + 32 * v1) + vector::load_unaligned(wt + 0 * 512 + 32 * v1) * r0 +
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

// Static sat.ub value_proj (256->256) reading VTCM MemU8 -> unpacking contiguously into Head-Major ValU8!
constexpr int kValChunkTiles = 22;  // 132 / 22 = 6 exact chunks per colpair -> 24 units
constexpr int kValChunks = kMemTiles / kValChunkTiles;
static_assert(kMemTiles % kValChunkTiles == 0);

struct CrossValSatArgs {
    w8a8::SatLinearRef lin{};
    const uint8_t * mem_u8 = nullptr;  // [8 cb][132 tiles][2048 B] in VTCM
    uint8_t * val_u8 = nullptr;        // [8 heads][8408 tokens][32 B] in VTCM
};
struct ValChunkSlot : i8::Buffer<2 * kValChunkTiles> {};  // 88 KiB

struct CrossValHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<8>();
    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(8 * kColBytes + 8 * kBiasB), runtime::DmaBypass::kBoth> {
        static int transfers(const CrossValSatArgs &) { return 5; }
        static schedule::Transfer transfer(const CrossValSatArgs & a, int idx) {
            if (idx == 0) return w8a8::contiguous_transfer(8 * kColBytes, a.lin.out_blocks, 8 * kBiasB);
            const int cb = 2 * (idx - 1);
            return w8a8::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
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
        w8a8::hmx_clear_both_int8();
        w8a8::hmx_colpair_strided_tiles<8>(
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
        constexpr int kChunkQuads = kValChunkTiles * kVecsPerTile;  // 352
        constexpr int kValidQuads = kM / 4;                         // 2100
        constexpr int kPartQuads = kChunkQuads / kWorkers;          // 88
        static_assert(kChunkQuads % kWorkers == 0);

        const int pair = unit.index / kValChunks;
        const int ch = unit.index - pair * kValChunks;
        const int q_base = ch * kChunkQuads;
        const int v0 = part.index * kPartQuads;
        const int v1 = v0 + kPartQuads;
        const Vector<uint8_t> zvec = Vector<uint8_t>::zero();

        for (int sub = 0; sub < 2; sub++) {
            const int cb = 2 * pair + sub;
            uint8_t * __restrict h_dst = a.val_u8 + static_cast<size_t>(cb) * w8a8::kValHeadStride;
            const Vector<uint8_t> * __restrict src = slot.data + static_cast<size_t>(sub) * kChunkQuads;
            if (ch == 0 && part.index == 0) vector::store(h_dst, zvec);
            for (int v = v0; v < v1; v++) {
                const int q = q_base + v;
                if (q >= kValidQuads) break;
                vector::store(h_dst + static_cast<size_t>(4 * q + w8a8::kValHeadPad) * rtd::kHeadDim,
                              i8::unpack_saturated_quad(src[v]));
                if (q == kValidQuads - 1) {
                    vector::store(h_dst + static_cast<size_t>(kM + w8a8::kValHeadPad) * rtd::kHeadDim, zvec);
                }
            }
        }
    }
};

struct CrossValUnits {
    static int units(const CrossValSatArgs &) { return 4 * kValChunks; }
};
using CrossValSatPipe = schedule::Pipeline<
    CrossValSatArgs,
    schedule::Chain<schedule::Stage<CrossValHmx, schedule::OnDriver<0>, schedule::Ring<2>>,
                    schedule::Stage<CrossValUnpack, schedule::OnWorkers<0>, schedule::Split<4>>>,
    CrossValUnits>;

// Multi-Scale Deformable Attention: 100% Register-Resident Head-by-Head HVX + 1-cycle vextract + Branchless 2x!
// Zero scratchpad memory, zero uncached VTCM scalar loads, zero HVX<->Scalar L1D/L2 snoop flushes!
struct MsDeformArgs {
    const uint8_t * val_u8;  // [8 heads][8408 tokens][32B] in VTCM
    const float * val_dq;    // [256 s, 256 -zp*s]
    const float * ref;       // [300][4] in cached DDR (L1D hot!)
    const float * offsets;   // [300][192] (+128B pad) in VTCM
    const float * attn_w;    // [300][96]  (+128B pad) in VTCM
    _Float16 * out;          // [300][256] in VTCM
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
        const Vector<int32_t> v_wm1 = vector::load(kMsHeadTables.wm1);
        const Vector<int32_t> v_boff = vector::load(kMsHeadTables.off);

        const uint8_t * __restrict val = a.val_u8;
        const HVX_Vector vzero = Q6_V_vzero();
        const vector::Mask m48 = vector::Mask::first_bytes(48);
        const vector::Mask m64 = vector::Mask::first_bytes(64);
        const Vector<float> v0f = Vector<float>::zero();
        const Vector<float> vneg_inf = Vector<float>::splat(-1e30f);
        const Vector<float> v05f = Vector<float>::splat(0.5f);
        const Vector<float> v1f = Vector<float>::splat(1.0f);
        const Vector<float> v32768 = Vector<float>::splat(32768.0f);
        const Vector<float> vlog2e = Vector<float>::splat(vector::math_constants::kLog2E);
        const Vector<int32_t> v0i = Vector<int32_t>::zero();
        const Vector<int32_t> v1i = Vector<int32_t>::splat(1);
        const Vector<int32_t> vm1i = Vector<int32_t>::splat(-1);
        const Vector<int32_t> vpad = Vector<int32_t>::splat(w8a8::kValHeadPad);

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
                // 1. Batched 4-head pure-HVX Softmax (zero memory spills!)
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

                // 2. Per-head register-resident Coords + Q15 + 1-cycle vextract Branchless Sampling!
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

                    const vector::Mask x0_ok = !(v0i > x0) & (v_wi > x0);
                    const vector::Mask x1_ok = !(vm1i > x0) & (v_wm1 > x0);
                    const vector::Mask y0_ok = !(v0i > y0) & (v_wi > y0);
                    const vector::Mask y1_ok = !(vm1i > y0) & (v_wm1 > y0);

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
                    const Vector<int32_t> r0_tok{Q6_Vw_vmpyie_VwVuh(y0_s.bits, v_wi.bits)};
                    const Vector<int32_t> r1_tok{Q6_Vw_vmpyie_VwVuh(y1_s.bits, v_wi.bits)};
                    const Vector<int32_t> base_x = v_boff + x0_s + vpad;
                    const Vector<int32_t> voff0 = (base_x + r0_tok) << 5;
                    const Vector<int32_t> voff1 = (base_x + r1_tok) << 5;

                    const uint8_t * __restrict h_base = val + static_cast<size_t>(h) * w8a8::kValHeadStride;
                    HVX_VectorPair acc = Q6_W_vcombine_VV(vzero, vzero);
                    for (int p = 0; p < kPts; p += 2) {
                        const int b0 = 4 * p;
                        const int b1 = 4 * (p + 1);
                        const int32_t o00 = Q6_R_vextract_VR(voff0.bits, b0);
                        const int32_t o01 = Q6_R_vextract_VR(voff1.bits, b0);
                        const int32_t o10 = Q6_R_vextract_VR(voff0.bits, b1);
                        const int32_t o11 = Q6_R_vextract_VR(voff1.bits, b1);
                        const HVX_Vector r00 = vector::load_unaligned(h_base + o00).bits;
                        const HVX_Vector r01 = vector::load_unaligned(h_base + o01).bits;
                        const HVX_Vector r10 = vector::load_unaligned(h_base + o10).bits;
                        const HVX_Vector r11 = vector::load_unaligned(h_base + o11).bits;
                        const HVX_Vector vc00 = Q6_V_vmux_QVV(m64.bits, Q6_V_vsplat_R(Q6_R_vextract_VR(vc00_v.bits, b0)),
                                                              Q6_V_vsplat_R(Q6_R_vextract_VR(vc01_v.bits, b0)));
                        acc = Q6_Wuw_vmpyacc_WuwVuhVuh(acc, Q6_V_lo_W(Q6_Wuh_vunpack_Vub(r00)), vc00);
                        const HVX_Vector vc01 = Q6_V_vmux_QVV(m64.bits, Q6_V_vsplat_R(Q6_R_vextract_VR(vc10_v.bits, b0)),
                                                              Q6_V_vsplat_R(Q6_R_vextract_VR(vc11_v.bits, b0)));
                        acc = Q6_Wuw_vmpyacc_WuwVuhVuh(acc, Q6_V_lo_W(Q6_Wuh_vunpack_Vub(r01)), vc01);
                        const HVX_Vector vc10 = Q6_V_vmux_QVV(m64.bits, Q6_V_vsplat_R(Q6_R_vextract_VR(vc00_v.bits, b1)),
                                                              Q6_V_vsplat_R(Q6_R_vextract_VR(vc01_v.bits, b1)));
                        acc = Q6_Wuw_vmpyacc_WuwVuhVuh(acc, Q6_V_lo_W(Q6_Wuh_vunpack_Vub(r10)), vc10);
                        const HVX_Vector vc11 = Q6_V_vmux_QVV(m64.bits, Q6_V_vsplat_R(Q6_R_vextract_VR(vc10_v.bits, b1)),
                                                              Q6_V_vsplat_R(Q6_R_vextract_VR(vc11_v.bits, b1)));
                        acc = Q6_Wuw_vmpyacc_WuwVuhVuh(acc, Q6_V_lo_W(Q6_Wuh_vunpack_Vub(r11)), vc11);
                    }
                    const Vector<int32_t> lo{Q6_V_lo_W(acc)};
                    const Vector<int32_t> hi{Q6_V_hi_W(acc)};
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
using MsDeformPipe = schedule::Pipeline<
    MsDeformArgs, schedule::Chain<schedule::Stage<MsDeformStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneMsDeformUnit>;

// Chained Static sat.ub FFN1 (Quantize TargetBuf -> HMX sat.ub ReLU 256->1024 -> FfnHU8)
struct FfnQuantArgs {
    const _Float16 * src;
    const float * q_params;  // [256 inv_s, 256 zp]
    uint8_t * dst_u8;        // [8 cb][tiles][2048 B]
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
using FfnQuantPipe = schedule::Pipeline<
    FfnQuantArgs, schedule::Chain<schedule::Stage<FfnQuantStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneFfnQuantUnit>;

struct Ffn1SatArgs {
    w8a8::SatLinearRef lin{};
    const uint8_t * src_u8 = nullptr;
    uint8_t * dst_u8 = nullptr;
    int tiles = 0;
};

struct Ffn1SatHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColBytes = cnn::packed_weight_column_bytes<8>();
    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(32 * kColBytes + 32 * kBiasB), runtime::DmaBypass::kBoth> {
        static int transfers(const Ffn1SatArgs &) { return 17; }
        static schedule::Transfer transfer(const Ffn1SatArgs & a, int idx) {
            if (idx == 0) return w8a8::contiguous_transfer(32 * kColBytes, a.lin.out_blocks, 32 * kBiasB);
            const int cb = 2 * (idx - 1);
            return w8a8::contiguous_transfer(static_cast<size_t>(cb) * kColBytes,
                                             a.lin.weights + static_cast<size_t>(cb) * kColBytes,
                                             static_cast<uint32_t>(2 * kColBytes));
        }
    };

    static void run(const Ffn1SatArgs & a, schedule::Unit unit, schedule::Resident<Weights> weights) {
        const int cb = 2 * unit.index;
        if (unit.index == 0) weights.wait(0);
        weights.wait(unit.index + 1);
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + 32 * kColBytes;
        const size_t plane_b = static_cast<size_t>(a.tiles) * kTileB;
        w8a8::hmx_clear_both_int8();
        w8a8::hmx_colpair_strided_tiles<8>(
            a.src_u8, plane_b, w_base + static_cast<size_t>(cb) * kColBytes,
            w_base + static_cast<size_t>(cb + 1) * kColBytes, b_base + static_cast<size_t>(cb) * kBiasB,
            b_base + static_cast<size_t>(cb + 1) * kBiasB, a.dst_u8 + static_cast<size_t>(cb) * plane_b,
            a.dst_u8 + static_cast<size_t>(cb + 1) * plane_b, a.tiles);
    }
};
struct Ffn1SatUnits {
    static int units(const Ffn1SatArgs &) { return 16; }
};
using Ffn1SatPipe = schedule::Pipeline<
    Ffn1SatArgs, schedule::Chain<schedule::Stage<Ffn1SatHmx, schedule::OnDriver<0>>>, Ffn1SatUnits>;

// Parallel init load of Target & RefUnact (plus vectorized HVX sigmoid -> RefBuf) into VTCM
struct DecInitCopyArgs {
    const _Float16 * src_target;
    const float * src_ref_unact;
    int rows;
};
struct TargetPort : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {};
struct RefUnactPort : schedule::Tensor<float, schedule::Memory::kDdr> {};
struct RefPort : schedule::Tensor<float, schedule::Memory::kDdr> {};
using DecInitCopyUses =
    schedule::Placed<DecInitCopyArgs, Writes<TargetPort>, Writes<RefUnactPort>, Writes<RefPort>>;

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
using DecInitCopyPipe = schedule::Pipeline<
    DecInitCopyUses, schedule::Chain<schedule::Stage<DecInitCopyStage, schedule::OnWorkers<0>, schedule::Split<4>>>,
    OneInitUnit>;

template <int kB>
struct DecLayersTemplate {
    static constexpr int kRows = kB * kQ;
    static constexpr int kFfnTiles = (kRows + 63) / 64;  // 5 for kB=1, 10 for kB=2

    // Permanently resident in VTCM across ALL 6 decoder layers (zero DDR reads of memory!)
    struct MemU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kB) * kMemU8ImgBytes; }
    };
    struct TargetBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct TargetTmp : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct RefUnactBuf : schedule::Tensor<float, schedule::Memory::kDdr> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 4 * sizeof(float); }
    };
    struct RefBuf : schedule::Tensor<float, schedule::Memory::kDdr> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 4 * sizeof(float); }
    };
    struct QPosH : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 512 * sizeof(_Float16); }
    };
    struct QPos : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct QBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct KBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct VBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct AttnOut : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct AttnK : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return w8a8::AttnKTiles<kDecBlocks>::bytes(); }
    };
    struct AttnV : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return w8a8::AttnVTiles<kDecBlocks>::bytes(); }
    };
    struct OffsetsBuf : schedule::Tensor<float, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 192 * sizeof(float) + 128; }
    };
    struct AttnWBuf : schedule::Tensor<float, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 96 * sizeof(float) + 128; }
    };
    struct ValU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kHeads) * w8a8::kValHeadStride; }
    };
    struct CrossOut : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct FfnInU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 8 * static_cast<size_t>(kFfnTiles) * kTileB; }
    };
    struct FfnHU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return 32 * static_cast<size_t>(kFfnTiles) * kTileB; }
    };
    struct BboxH0 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct BboxH1 : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };

    struct Layout {
        static constexpr DecLayersValues planned() { return {}; }
        template <class T>
        static constexpr size_t bytes(const DecLayersValues &, const T *) {
            return T::bytes();
        }
    };

    struct LoadMemOf {
        static LoadMemArgs of(const DecLayersValues & a) { return {a.memory_u8, static_cast<size_t>(kB) * kMemU8ImgBytes}; }
    };
    struct InitCopyOf {
        static DecInitCopyArgs of(const DecLayersValues & a) { return {a.init_target, a.init_ref, kRows}; }
    };

    struct LayerCount {
        static constexpr int count(const DecLayersValues &) { return rtd::kDecoderLayers; }
    };
    struct LayerScope {
        struct Item {
            const DecLayersValues * v;
            int l;
        };
        static constexpr Item of(const DecLayersValues & a, int l) { return {&a, l}; }
    };
    using LayerItem = typename LayerScope::Item;

    struct BatchCount {
        static constexpr int count(const LayerItem &) { return kB; }
    };
    struct BatchScope {
        struct Item {
            const DecLayersValues * v;
            int l;
            int ib;
        };
        static constexpr Item of(const LayerItem & li, int ib) { return {li.v, li.l, ib}; }
    };
    using BatchItem = typename BatchScope::Item;

    struct QPos0Of {
        static QPos0Args plan(const LayerItem &) { return {.rows = kRows}; }
        static QPos0Args of(const schedule::Placed<LayerItem, Reads<RefBuf>, Writes<QPosH>> & a) {
            return {a.template read<RefBuf>(), a.v->qpos0_wt_b, a.template write<QPosH>(), kRows};
        }
    };
    struct QPos1Of {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<QPosH>, Writes<QPos>> & a) {
            return {.lin = a.v->qpos1_lin,
                    .rows = kRows,
                    .src_a = a.template read<QPosH>(),
                    .dst = a.template write<QPos>()};
        }
    };
    struct SelfQkOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<LayerItem, Reads<TargetBuf>, Reads<QPos>, Writes<QBuf>, Writes<KBuf>> & a) {
            return {.lin = a.v->layers[a.l].self_qk,
                    .rows = kRows,
                    .src_a = a.template read<TargetBuf>(),
                    .src_b = a.template read<QPos>(),
                    .dst = a.template write<QBuf>(),
                    .dst2 = a.template write<KBuf>()};
        }
    };
    struct SelfVOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Writes<VBuf>> & a) {
            return {.lin = a.v->layers[a.l].self_v,
                    .rows = kRows,
                    .src_a = a.template read<TargetBuf>(),
                    .dst = a.template write<VBuf>()};
        }
    };
    struct SelfPackKvOf {
        static w8a8::SelfAttnArgs plan(const BatchItem &) { return {nullptr, nullptr, nullptr, nullptr, kQ, kDecBlocks}; }
        static w8a8::SelfAttnArgs of(const schedule::Placed<BatchItem, Reads<KBuf>, Reads<VBuf>> & a) {
            const size_t off = static_cast<size_t>(a.ib) * kQ * kD;
            return {nullptr, a.template read<KBuf>() + off, a.template read<VBuf>() + off, nullptr, kQ, kDecBlocks};
        }
    };
    struct SelfAttnOf {
        static w8a8::SelfAttnArgs plan(const BatchItem &) { return {nullptr, nullptr, nullptr, nullptr, kQ, kDecBlocks}; }
        static w8a8::SelfAttnArgs of(const schedule::Placed<BatchItem, Reads<QBuf>, Updates<AttnOut>> & a) {
            const size_t off = static_cast<size_t>(a.ib) * kQ * kD;
            return {a.template read<QBuf>() + off, nullptr, nullptr, a.template write<AttnOut>() + off, kQ, kDecBlocks};
        }
    };
    struct SelfOutOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<LayerItem, Reads<AttnOut>, Reads<TargetBuf>, Writes<TargetTmp>> & a) {
            return {.lin = a.v->layers[a.l].self_out,
                    .rows = kRows,
                    .src_a = a.template read<AttnOut>(),
                    .dst = a.template write<TargetTmp>(),
                    .residual = a.template read<TargetBuf>(),
                    .ln_gamma = a.v->layers[a.l].norm1,
                    .ln_beta = a.v->layers[a.l].norm1 + kD};
        }
    };
    struct CrossOffAttwOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<LayerItem, Reads<TargetTmp>, Reads<QPos>, Writes<OffsetsBuf>, Writes<AttnWBuf>> & a) {
            return {.lin = a.v->layers[a.l].cross_off_attw,
                    .rows = kRows,
                    .src_a = a.template read<TargetTmp>(),
                    .src_b = a.template read<QPos>(),
                    .dst = a.template write<OffsetsBuf>(),
                    .dst2 = a.template write<AttnWBuf>(),
                    .split_cols = 192};
        }
    };
    struct CrossValOf {
        static CrossValSatArgs plan(const BatchItem &) { return {}; }
        static CrossValSatArgs of(const schedule::Placed<BatchItem, Reads<MemU8>, Writes<ValU8>> & a) {
            return {a.v->layers[a.l].cross_val,
                    a.template read<MemU8>() + static_cast<size_t>(a.ib) * kMemU8ImgBytes,
                    a.template write<ValU8>()};
        }
    };
    struct CrossSampleOf {
        static MsDeformArgs plan(const BatchItem &) { return {}; }
        static MsDeformArgs of(const schedule::Placed<BatchItem, Reads<ValU8>, Reads<RefBuf>, Reads<OffsetsBuf>,
                                                      Reads<AttnWBuf>, Updates<CrossOut>> & a) {
            return {a.template read<ValU8>(),
                    a.v->layers[a.l].val_dq,
                    a.template read<RefBuf>() + static_cast<size_t>(a.ib) * kQ * 4,
                    a.template read<OffsetsBuf>() + static_cast<size_t>(a.ib) * kQ * 192,
                    a.template read<AttnWBuf>() + static_cast<size_t>(a.ib) * kQ * 96,
                    a.template write<CrossOut>() + static_cast<size_t>(a.ib) * kQ * kD};
        }
    };
    struct CrossOutOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<LayerItem, Reads<CrossOut>, Reads<TargetTmp>, Writes<TargetBuf>> & a) {
            return {.lin = a.v->layers[a.l].cross_out,
                    .rows = kRows,
                    .src_a = a.template read<CrossOut>(),
                    .dst = a.template write<TargetBuf>(),
                    .residual = a.template read<TargetTmp>(),
                    .ln_gamma = a.v->layers[a.l].norm2,
                    .ln_beta = a.v->layers[a.l].norm2 + kD};
        }
    };
    struct FfnQuantOf {
        static FfnQuantArgs plan(const LayerItem &) { return {nullptr, nullptr, nullptr, kRows, kFfnTiles}; }
        static FfnQuantArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Writes<FfnInU8>> & a) {
            return {a.template read<TargetBuf>(), reinterpret_cast<const float *>(a.v->layers[a.l].ffn_fc1.aux),
                    a.template write<FfnInU8>(), kRows, kFfnTiles};
        }
    };
    struct Ffn1SatOf {
        static Ffn1SatArgs plan(const LayerItem &) { return {.tiles = kFfnTiles}; }
        static Ffn1SatArgs of(const schedule::Placed<LayerItem, Reads<FfnInU8>, Writes<FfnHU8>> & a) {
            return {a.v->layers[a.l].ffn_fc1, a.template read<FfnInU8>(), a.template write<FfnHU8>(), kFfnTiles};
        }
    };
    struct Ffn2I32Of {
        static w8a8::StaticI32Args plan(const LayerItem &) { return {.rows = kRows, .tiles = kFfnTiles}; }
        static w8a8::StaticI32Args of(const schedule::Placed<LayerItem, Reads<FfnHU8>, Updates<TargetBuf>> & a) {
            _Float16 * tgt = a.template write<TargetBuf>();
            return {.lin = a.v->layers[a.l].ffn_fc2,
                    .src_u8 = a.template read<FfnHU8>(),
                    .src_plane_bytes = static_cast<size_t>(kFfnTiles) * kTileB,
                    .rows = kRows,
                    .tiles = kFfnTiles,
                    .dst = tgt,
                    .residual = tgt,
                    .ln_gamma = a.v->layers[a.l].norm3,
                    .ln_beta = a.v->layers[a.l].norm3 + kD};
        }
    };
    struct DecBbox0Of {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Writes<BboxH0>> & a) {
            return {.lin = a.v->layers[a.l].bbox0,
                    .rows = kRows,
                    .src_a = a.template read<TargetBuf>(),
                    .dst = a.template write<BboxH0>()};
        }
    };
    struct DecBbox1Of {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<BboxH0>, Writes<BboxH1>> & a) {
            return {.lin = a.v->layers[a.l].bbox1,
                    .rows = kRows,
                    .src_a = a.template read<BboxH0>(),
                    .dst = a.template write<BboxH1>()};
        }
    };
    struct DecBbox2Of {
        static BboxHead2Args plan(const LayerItem &) { return {.rows = kRows}; }
        static BboxHead2Args of(
            const schedule::Placed<LayerItem, Reads<BboxH1>, Updates<RefUnactBuf>, Updates<RefBuf>> & a) {
            float * unact = a.template write<RefUnactBuf>();
            return {a.template read<BboxH1>(),
                    a.v->layers[a.l].bbox2,
                    unact,
                    unact,
                    a.template write<RefBuf>(),
                    (a.l == rtd::kDecoderLayers - 1) ? a.v->pred_boxes : nullptr,
                    kRows};
        }
    };
    struct DecScore5Of {
        static w8a8::LinearArgs plan(const DecLayersValues &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<DecLayersValues, Reads<TargetBuf>> & a) {
            return {.lin = a.dec_score5_lin,
                    .rows = kRows,
                    .src_a = a.template read<TargetBuf>(),
                    .dst = a.pred_logits,
                    .out_cols = rtd::kClasses};
        }
    };

    using Sequence = schedule::Sequence<
        schedule::Bound<LoadMemU8Pipe, LoadMemOf, MemU8>,
        schedule::Bound<DecInitCopyPipe, InitCopyOf, TargetBuf, RefUnactBuf, RefBuf>,
        schedule::Repeat<
            LayerCount,
            schedule::With<
                LayerScope,
                // 1. Query Position Embedding
                schedule::Bound<QPos0Pipe, QPos0Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<512, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, QPos1Of>,
                // 2. Self-Attention (fused Q+K, V, FP16 SelfAttn, out_proj + norm1)
                schedule::Bound<w8a8::W8A8LinearPipe<256, 512, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp16Split2>,
                                SelfQkOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, SelfVOf>,
                schedule::Serial<DeclareTensors<LayerItem, AttnOut>>,
                schedule::Repeat<
                    BatchCount,
                    schedule::With<BatchScope,
                                   schedule::Bound<w8a8::PackKvPipe<kDecBlocks>, SelfPackKvOf, AttnK, AttnV>,
                                   schedule::Bound<w8a8::SelfAttnCorePipe<kDecBlocks>, SelfAttnOf, AttnK, AttnV>>>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, SelfOutOf>,
                // 3. Cross-Attention (fused Off+Attw, VTCM sat.ub value_proj, branchless VTCM MsDeform, out_proj+norm2)
                schedule::Bound<w8a8::W8A8LinearPipe<256, 288, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp32Split2>,
                                CrossOffAttwOf>,
                schedule::Serial<DeclareTensors<LayerItem, CrossOut>>,
                schedule::Repeat<BatchCount,
                                 schedule::With<BatchScope, schedule::Bound<CrossValSatPipe, CrossValOf>,
                                                schedule::Bound<MsDeformPipe, CrossSampleOf>>>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, CrossOutOf>,
                // 4. Chained Static sat.ub FFN1 (ReLU fused) -> StaticI32 FFN2 + Add + LN in-place into TargetBuf!
                schedule::Bound<FfnQuantPipe, FfnQuantOf>,
                schedule::Bound<Ffn1SatPipe, Ffn1SatOf>,
                schedule::Bound<w8a8::StaticI32LinearPipe<1024, 256, w8a8::StaticI32Out::kFp16AddLn>, Ffn2I32Of>,
                // 5. Iterative Bbox Refinement (vectorized sigmoid!)
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, DecBbox0Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, DecBbox1Of>,
                schedule::Bound<BboxHead2Pipe, DecBbox2Of>>>,
        // 6. Final Classification Head (dec_score_head.5 -> pred_logits [kB][300][80])
        schedule::Bound<w8a8::W8A8LinearPipe<256, 96, w8a8::InMode::kFp16, w8a8::OutMode::kFp32Trunc>, DecScore5Of>>;

    using Graph = schedule::Graph<DecLayersValues, Layout, Sequence>;
};

}  // namespace

runtime::Status run_decoder(runtime::Session & session, const schedule::GraphUse & use, const LoadedModel & model,
                            const uint8_t * memory_u8, int batch, float * pred_logits, float * pred_boxes) {
    DecWorkspace * dws = session.state<DecWorkspace>();
    if (dws == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (const runtime::Status st = dws->ensure(batch); !st) return st;

    auto * init_target = reinterpret_cast<_Float16 *>(dws->init_target.get());
    auto * init_ref = reinterpret_cast<float *>(dws->init_ref.get());

    // 1. Per-image Query Selection (UDMA MemU8 + StaticI32 enc_output + enc_score + Hist Top-300 + enc_bbox)
    EncSelectValues es{};
    es.enc_out_lin = w8a8::i32_linear_ref(model.i32_linears[0], 256);
    es.enc_score_lin = w8a8::linear_ref(model.linears[5], 96);
    es.enc_bbox0_lin = w8a8::linear_ref(model.linears[6], 256);
    es.enc_bbox1_lin = w8a8::linear_ref(model.linears[7], 256);
    es.enc_norm = model.dec_common.part<float>(dc_part::kEncNorm);
    es.enc_bbox2 = model.dec_common.part<float>(dc_part::kEncBbox2);
    es.anchors = model.dec_common.part<float>(dc_part::kAnchors);
    es.valid_mask = model.dec_common.part<uint8_t>(dc_part::kValidMask);

    for (int b = 0; b < batch; b++) {
        es.memory_u8 = memory_u8 + static_cast<size_t>(b) * kMemU8ImgBytes;
        es.init_target_out = init_target + static_cast<size_t>(b) * kQ * kD;
        es.init_ref_out = init_ref + static_cast<size_t>(b) * kQ * 4;
        if (const runtime::Status st = EncSelectGraph::run(use, es); !st) return st;
    }

    // 2. 6-Layer Decoder in chunks of kB = 2 (or 1): MemU8 permanently VTCM-resident across all 6 layers!
    DecLayersValues dl{};
    dl.qpos0_wt_b = model.dec_common.part<float>(dc_part::kQPos0);
    dl.qpos1_lin = w8a8::linear_ref(model.linears[8], 256);
    dl.dec_score5_lin = w8a8::linear_ref(model.linears[9], 96);
    for (int l = 0; l < rtd::kDecoderLayers; l++) {
        const int base = rtd::kAifiLinears + rtd::kDecCommonLinears + l * rtd::kDecLayerLinears;
        auto & lp = dl.layers[l];
        lp.self_qk = w8a8::linear_ref(model.linears[base + 0], 512);
        lp.self_v = w8a8::linear_ref(model.linears[base + 1], 256);
        lp.self_out = w8a8::linear_ref(model.linears[base + 2], 256);
        lp.cross_val = w8a8::sat_linear_ref(model.sat_linears[l]);
        lp.cross_off_attw = w8a8::linear_ref(model.linears[base + 3], 288);
        lp.cross_out = w8a8::linear_ref(model.linears[base + 4], 256);
        lp.ffn_fc1 = w8a8::sat_linear_ref(model.sat_linears[6 + l]);
        lp.ffn_fc2 = w8a8::i32_linear_ref(model.i32_linears[1 + l], 256);
        lp.bbox0 = w8a8::linear_ref(model.linears[base + 5], 256);
        lp.bbox1 = w8a8::linear_ref(model.linears[base + 6], 256);
        lp.norm1 = model.dec_meta[l].part<float>(dm_part::kNorm1);
        lp.norm2 = model.dec_meta[l].part<float>(dm_part::kNorm2);
        lp.norm3 = model.dec_meta[l].part<float>(dm_part::kNorm3);
        lp.val_dq = model.dec_meta[l].part<float>(dm_part::kValDq);
        lp.bbox2 = model.dec_meta[l].part<float>(dm_part::kBbox2);
    }

    for (int b = 0; b < batch;) {
        const int kb = (batch - b >= 2) ? 2 : 1;
        dl.memory_u8 = memory_u8 + static_cast<size_t>(b) * kMemU8ImgBytes;
        dl.init_target = init_target + static_cast<size_t>(b) * kQ * kD;
        dl.init_ref = init_ref + static_cast<size_t>(b) * kQ * 4;
        dl.pred_logits = pred_logits + static_cast<size_t>(b) * kQ * rtd::kClasses;
        dl.pred_boxes = pred_boxes + static_cast<size_t>(b) * kQ * 4;
        const runtime::Status st = (kb == 2) ? DecLayersTemplate<2>::Graph::run(use, dl)
                                             : DecLayersTemplate<1>::Graph::run(use, dl);
        if (!st) return st;
        b += kb;
    }

    return {};
}

}  // namespace benzene::models::rtdetrv2
