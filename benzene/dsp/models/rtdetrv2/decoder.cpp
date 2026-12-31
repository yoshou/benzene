#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/rtdetrv2/rtdetrv2.h"
#include "dsp/models/rtdetrv2/w8a8_ops.h"
#include "dsp/runtime/session.h"
#include "dsp/runtime/status.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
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
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

constexpr int kWorkers = runtime::kHvxThreads;
constexpr int kQ = rtd::kQueries;           // 300
constexpr int kM = rtd::kMemoryTokens;      // 8400
constexpr int kD = rtd::kHidden;            // 256
constexpr int kFfn = rtd::kFfnDim;          // 1024
constexpr int kHeads = rtd::kHeads;         // 8
constexpr int kHeadDim = rtd::kHeadDim;     // 32
constexpr int kPts = rtd::kTotalPoints;     // 12
constexpr int kDecBlocks = 10;              // ceil(300 / 32)
constexpr size_t kAlign = tile::kTileBytes;

struct AlignedDeleter {
    void operator()(uint8_t * p) const { std::free(p); }
};
using AlignedBuf = std::unique_ptr<uint8_t[], AlignedDeleter>;

AlignedBuf alloc_aligned(size_t bytes) {
    void * p = nullptr;
    if (posix_memalign(&p, kAlign, ((bytes + kAlign - 1) / kAlign) * kAlign) != 0) return nullptr;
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

[[gnu::always_inline]] inline int fast_floor(float x) {
    const int i = static_cast<int>(x);
    return x < static_cast<float>(i) ? i - 1 : i;
}

[[gnu::always_inline]] inline float fast_expf_nonpos(float x) {
    if (x <= -80.0f) return 0.0f;
    const float y = x * 1.4426950408889634f;
    const int n = fast_floor(y);
    const float f = y - static_cast<float>(n);
    const float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f + f * 0.0096181f)));
    const uint32_t exp_bits = static_cast<uint32_t>(n + 127) << 23;
    float scale;
    std::memcpy(&scale, &exp_bits, sizeof(scale));
    return p * scale;
}

[[gnu::always_inline]] inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float z = __builtin_expf(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = __builtin_expf(x);
    return z / (1.0f + z);
}

[[gnu::always_inline]] inline float inverse_sigmoid_f32(float x) {
    const float c = (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
    const float a = (c < 1e-5f) ? 1e-5f : c;
    const float b = (1.0f - c < 1e-5f) ? 1e-5f : (1.0f - c);
    return __builtin_logf(a / b);
}

// ===========================================================================
// GRAPH 1: EncSelectGraph (Per-Image enc_output + enc_score + Top-300 + enc_bbox_head -> init_target, init_ref)
// ===========================================================================
struct EncSelectValues {
    const _Float16 * memory_fp16;  // [8400][256] in DDR
    _Float16 * init_target_out;    // [300][256] in DDR
    float * init_ref_out;          // [300][4]   in DDR
    w8a8::LinearRef enc_out_lin;
    w8a8::LinearRef enc_score_lin;
    w8a8::LinearRef enc_bbox0_lin;
    w8a8::LinearRef enc_bbox1_lin;
    const float * enc_norm;        // [256 gamma, 256 beta]
    const float * enc_bbox2;       // [4][256] W + [4] b
    const float * anchors;         // [8400][4]
    const uint8_t * valid_mask;    // [8400]
};

struct EsOutMem : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kM) * kD * sizeof(_Float16); }  // 4.10 MiB
};
struct EsScores : schedule::Tensor<float, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kM) * sizeof(float); }
};
struct EsContent : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kQ) * kD * sizeof(_Float16); }
};
struct EsAnchors : schedule::Tensor<float, schedule::Memory::kVtcm> {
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

struct EsEncOutOf {
    static w8a8::LinearArgs plan(const EncSelectValues &) { return {.rows = kM}; }
    static w8a8::LinearArgs of(const schedule::Placed<EncSelectValues, Writes<EsOutMem>> & a) {
        return {.lin = a.enc_out_lin,
                .rows = kM,
                .src_a = a.memory_fp16,
                .valid_mask = a.valid_mask,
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

struct TopK300Gather {
    static void run(const schedule::Placed<EncSelectValues, Reads<EsOutMem>, Reads<EsScores>, Writes<EsContent>,
                                           Writes<EsAnchors>> & a) {
        const float * scores = a.read<EsScores>();
        const _Float16 * out_mem = a.read<EsOutMem>();
        _Float16 * content = a.write<EsContent>();
        float * top_anc = a.write<EsAnchors>();

        struct Entry {
            float score;
            int idx;
        };
        auto worse = [](const Entry & lhs, const Entry & rhs) {
            if (lhs.score != rhs.score) return lhs.score > rhs.score;
            return lhs.idx < rhs.idx;
        };
        Entry heap[kQ];
        for (int i = 0; i < kQ; i++) heap[i] = {scores[i], i};
        std::make_heap(heap, heap + kQ, worse);
        for (int i = kQ; i < kM; i++) {
            const float s = scores[i];
            if (s > heap[0].score) {
                std::pop_heap(heap, heap + kQ, worse);
                heap[kQ - 1] = {s, i};
                std::push_heap(heap, heap + kQ, worse);
            }
        }
        std::sort_heap(heap, heap + kQ, worse);

        for (int q = 0; q < kQ; q++) {
            const int src_i = heap[q].idx;
            const Vector<_Float16> * src_v = vector::vectors(out_mem + static_cast<size_t>(src_i) * kD);
            Vector<_Float16> * dst_v = vector::vectors(content + static_cast<size_t>(q) * kD);
            Vector<_Float16> * ddr_v = vector::vectors(a.init_target_out + static_cast<size_t>(q) * kD);
#pragma clang loop unroll(full)
            for (int h = 0; h < 4; h++) {
                const Vector<_Float16> v = src_v[h];
                dst_v[h] = v;
                ddr_v[h] = v;
            }
            const float * sa = a.anchors + static_cast<size_t>(src_i) * 4;
            float * da = top_anc + static_cast<size_t>(q) * 4;
            da[0] = sa[0];
            da[1] = sa[1];
            da[2] = sa[2];
            da[3] = sa[3];
        }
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

// Reusable FP32 Bbox2 (256->4) + (anchors or inverse_sigmoid(ref)) -> sigmoid!
struct BboxHead2Args {
    const _Float16 * feat;  // [rows][256] FP16
    const float * w_b;      // W[4][256] + b[4]
    const float * base_in;  // either unact anchors (use_inv_sig=false) or ref_points (use_inv_sig=true)
    float * ref_out;        // [rows][4] FP32
    float * final_out;      // optional extra copy to pred_boxes
    int rows;
    bool use_inv_sig;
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

        Vector<float> vw[4][8];
        for (int c = 0; c < 4; c++) {
            for (int v = 0; v < 8; v++) {
                vw[c][v] = vector::load_unaligned(w + static_cast<size_t>(c) * kD + 32 * v);
            }
        }
        for (int q = q0; q < q1; q++) {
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
            float * dst = a.ref_out + static_cast<size_t>(q) * 4;
            float * dst2 = (a.final_out != nullptr) ? (a.final_out + static_cast<size_t>(q) * 4) : nullptr;
            for (int c = 0; c < 4; c++) {
                const float dot = vector::extract_lane(acc[c], 0) + b[c];
                const float unact = dot + (a.use_inv_sig ? inverse_sigmoid_f32(base[c]) : base[c]);
                const float val = sigmoid_f32(unact);
                dst[c] = val;
                if (dst2 != nullptr) dst2[c] = val;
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
        return {a.read<EsBboxH1>(), a.enc_bbox2, a.read<EsAnchors>(), a.init_ref_out, nullptr, kQ, false};
    }
};

using EncSelectSequence = schedule::Sequence<
    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16Masked, w8a8::OutMode::kFp16Ln>, EsEncOutOf>,
    schedule::Bound<w8a8::W8A8LinearPipe<256, 96, w8a8::InMode::kFp16, w8a8::OutMode::kMaxScore80>, EsScoreOf>,
    schedule::Serial<TopK300Gather>,
    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, EsBbox0Of>,
    schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, EsBbox1Of>,
    schedule::Bound<BboxHead2Pipe, EsBbox2Of>>;

using EncSelectGraph = schedule::Graph<EncSelectValues, EncSelectLayout, EncSelectSequence>;

// ===========================================================================
// GRAPH 2: DecLayersGraph<kB> (All 6 Decoder Layers + dec_score_head.5 for kB = 1 or 2 images)
// ===========================================================================
struct DecLayerParams {
    w8a8::LinearRef self_q;
    w8a8::LinearRef self_k;
    w8a8::LinearRef self_v;
    w8a8::LinearRef self_out;
    w8a8::LinearRef cross_val;
    w8a8::LinearRef cross_off;
    w8a8::LinearRef cross_attw;
    w8a8::LinearRef cross_out;
    w8a8::LinearRef ffn_fc1;
    w8a8::LinearRef ffn_fc2;
    w8a8::LinearRef bbox0;
    w8a8::LinearRef bbox1;
    const float * norm1;
    const float * norm2;
    const float * norm3;
    const float * val_q;   // [256 inv_s, 256 zp]
    const float * val_dq;  // [256 s, 256 -zp*s]
    const float * bbox2;   // [4][256] W + [4] b
};

struct DecLayersValues {
    const _Float16 * memory_fp16;  // [kB][8400][256] DDR
    const _Float16 * init_target;  // [kB][300][256]  DDR
    const float * init_ref;        // [kB][300][4]    DDR
    float * pred_logits;           // [kB][300][80]   DDR
    float * pred_boxes;            // [kB][300][4]    DDR
    const float * qpos0_wt_b;      // W^T[4][512] + b[512]
    w8a8::LinearRef qpos1_lin;
    w8a8::LinearRef dec_score5_lin;
    DecLayerParams layers[rtd::kDecoderLayers];
};

// Query Position Embedding Layer 0: FP32 [rows, 4] -> ReLU(x @ W^T + b) -> FP32 [rows, 512]
struct QPos0Args {
    const float * ref;
    const float * wt_b;
    float * out;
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

        for (int v = 0; v < 16; v++) {
            const Vector<float> w0 = vector::load_unaligned(wt + 0 * 512 + 32 * v);
            const Vector<float> w1 = vector::load_unaligned(wt + 1 * 512 + 32 * v);
            const Vector<float> w2 = vector::load_unaligned(wt + 2 * 512 + 32 * v);
            const Vector<float> w3 = vector::load_unaligned(wt + 3 * 512 + 32 * v);
            const Vector<float> b = vector::load_unaligned(bias + 32 * v);
            for (int q = q0; q < q1; q++) {
                const float * r = a.ref + static_cast<size_t>(q) * 4;
                const Vector<float> y = b + w0 * Vector<float>::splat(r[0]) + w1 * Vector<float>::splat(r[1]) +
                                        w2 * Vector<float>::splat(r[2]) + w3 * Vector<float>::splat(r[3]);
                vector::store(a.out + static_cast<size_t>(q) * 512 + 32 * v, max(y, zero));
            }
        }
    }
};
struct OneQPos0Unit {
    static int units(const QPos0Args &) { return 1; }
};
using QPos0Pipe = schedule::Pipeline<
    QPos0Args, schedule::Chain<schedule::Stage<QPos0Stage, schedule::OnWorkers<0>, schedule::Split<4>>>, OneQPos0Unit>;

// Multi-Scale Deformable Attention Bilinear Sampling directly from VTCM ValU8 [8400, 256]!
struct MsDeformArgs {
    const uint8_t * val_u8;  // [8400][256] (+256B guard) in VTCM
    const float * val_dq;    // [256 s, 256 -zp*s]
    const float * ref;       // [300][4]
    const float * offsets;   // [300][192]
    const float * attn_w;    // [300][96]
    _Float16 * out;          // [300][256]
};

struct MsDeformStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const MsDeformArgs & a, schedule::Part<kParts> part) {
        constexpr int kLevelH[3] = {80, 40, 20};
        constexpr int kLevelW[3] = {80, 40, 20};
        constexpr int kLevelOff[3] = {0, 6400, 8000};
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

        const uint8_t * __restrict val = a.val_u8;
        const HVX_Vector vzero = Q6_V_vzero();

        for (int q = q0; q < q1; q++) {
            const float rx = a.ref[q * 4 + 0];
            const float ry = a.ref[q * 4 + 1];
            const float sx = 0.125f * a.ref[q * 4 + 2];
            const float sy = 0.125f * a.ref[q * 4 + 3];
            const float * q_off = a.offsets + static_cast<size_t>(q) * 192;
            const float * q_aw = a.attn_w + static_cast<size_t>(q) * 96;
            Vector<float> head_out[kHeads];

            for (int h = 0; h < kHeads; h++) {
                // Softmax over 12 points for this (q, h) using libcall-free fast_expf_nonpos
                const float * aw_raw = q_aw + h * kPts;
                float m = aw_raw[0];
                for (int p = 1; p < kPts; p++) {
                    if (aw_raw[p] > m) m = aw_raw[p];
                }
                float w_prob[kPts];
                float sum_e = 0.0f;
                for (int p = 0; p < kPts; p++) {
                    const float e = fast_expf_nonpos(aw_raw[p] - m);
                    w_prob[p] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                for (int p = 0; p < kPts; p++) w_prob[p] *= inv_sum;

                const size_t vec_off = (h >= 4) ? 128 : 0;
                const int rot = (h & 3) * kHeadDim;
                HVX_VectorPair acc = Q6_W_vcombine_VV(vzero, vzero);
                float w_in = 0.0f;
                const float * ho = q_off + h * kPts * 2;

                auto accum_corner = [val, vec_off, rot, &acc, &w_in](int tok, float c) __attribute__((always_inline)) {
                    const uint32_t c15 = static_cast<uint32_t>(c * 32768.0f + 0.5f);
                    w_in += c;
                    if (c15 == 0) return;
                    const HVX_Vector vc = Q6_V_vsplat_R(static_cast<int32_t>((c15 << 16) | c15));
                    Vector<uint8_t> raw = vector::load(val + static_cast<size_t>(tok) * kD + vec_off);
                    if (rot != 0) raw = vector::rotate_right_bytes(raw, rot);
                    const HVX_Vector u16 = Q6_V_lo_W(Q6_Wuh_vunpack_Vub(raw.bits));
                    acc = Q6_Wuw_vmpyacc_WuwVuhVuh(acc, u16, vc);
                };

                for (int lvl = 0; lvl < 3; lvl++) {
                    const int H = kLevelH[lvl];
                    const int W = kLevelW[lvl];
                    const int base_tok = kLevelOff[lvl];
                    const float fW = static_cast<float>(W);
                    const float fH = static_cast<float>(H);
                    for (int lp = 0; lp < 4; lp++) {
                        const int p = lvl * 4 + lp;
                        const float aw = w_prob[p];
                        const float lx = rx + ho[2 * p + 0] * sx;
                        const float ly = ry + ho[2 * p + 1] * sy;
                        const float fx = lx * fW - 0.5f;
                        const float fy = ly * fH - 0.5f;
                        const int x0 = fast_floor(fx);
                        const int y0 = fast_floor(fy);
                        const int x1 = x0 + 1;
                        const int y1 = y0 + 1;
                        const float wx1 = fx - static_cast<float>(x0);
                        const float wy1 = fy - static_cast<float>(y0);
                        const float wx0 = 1.0f - wx1;
                        const float wy0 = 1.0f - wy1;

                        const bool y0_ok = (y0 >= 0 && y0 < H);
                        const bool y1_ok = (y1 >= 0 && y1 < H);
                        const bool x0_ok = (x0 >= 0 && x0 < W);
                        const bool x1_ok = (x1 >= 0 && x1 < W);

                        if (y0_ok) {
                            const int row0 = base_tok + y0 * W;
                            if (x0_ok) accum_corner(row0 + x0, aw * wy0 * wx0);
                            if (x1_ok) accum_corner(row0 + x1, aw * wy0 * wx1);
                        }
                        if (y1_ok) {
                            const int row1 = base_tok + y1 * W;
                            if (x0_ok) accum_corner(row1 + x0, aw * wy1 * wx0);
                            if (x1_ok) accum_corner(row1 + x1, aw * wy1 * wx1);
                        }
                    }
                }
                const Vector<int32_t> lo{Q6_V_lo_W(acc)};
                const Vector<int32_t> hi{Q6_V_hi_W(acc)};
                const Vector<int32_t> ch = vector::interleave(hi, lo).low();
                head_out[h] = vector::to_float(ch) * v_sc_q15[h] + v_off[h] * Vector<float>::splat(w_in);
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

// Parallel init load of Target & RefPoints into VTCM
struct DecInitCopyArgs {
    const _Float16 * src_target;
    const float * src_ref;
    int rows;
};
struct TargetPort : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {};
struct RefPort : schedule::Tensor<float, schedule::Memory::kVtcm> {};
using DecInitCopyUses = schedule::Placed<DecInitCopyArgs, Writes<TargetPort>, Writes<RefPort>>;

struct DecInitCopyStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    template <int kParts>
    static void run(const DecInitCopyUses & a, schedule::Part<kParts> part) {
        const int chunk = (a.rows + kWorkers - 1) / kWorkers;
        const int q0 = part.index * chunk;
        const int q1 = (q0 + chunk < a.rows) ? (q0 + chunk) : a.rows;
        _Float16 * dt = a.write<TargetPort>();
        float * dr = a.write<RefPort>();
        for (int q = q0; q < q1; q++) {
            const Vector<_Float16> * sv = vector::vectors(a.src_target + static_cast<size_t>(q) * kD);
            Vector<_Float16> * dv = vector::vectors(dt + static_cast<size_t>(q) * kD);
#pragma clang loop unroll(full)
            for (int h = 0; h < 4; h++) dv[h] = sv[h];
            for (int c = 0; c < 4; c++) dr[q * 4 + c] = a.src_ref[q * 4 + c];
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

    struct TargetBuf : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct TargetTmp : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct RefBuf : schedule::Tensor<float, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 4 * sizeof(float); }
    };
    struct QPosH : schedule::Tensor<float, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 512 * sizeof(float); }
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
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 192 * sizeof(float); }
    };
    struct AttnWBuf : schedule::Tensor<float, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * 96 * sizeof(float); }
    };
    struct ValU8 : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kM + 1) * kD; }  // +256B guard for load_unaligned
    };
    struct CrossOut : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kD * sizeof(_Float16); }
    };
    struct FfnH : schedule::Tensor<_Float16, schedule::Memory::kVtcm> {
        static constexpr size_t bytes() { return static_cast<size_t>(kRows) * kFfn * sizeof(_Float16); }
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
    struct SelfQOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Reads<QPos>, Writes<QBuf>> & a) {
            return {.lin = a.v->layers[a.l].self_q,
                    .rows = kRows,
                    .src_a = a.template read<TargetBuf>(),
                    .src_b = a.template read<QPos>(),
                    .dst = a.template write<QBuf>()};
        }
    };
    struct SelfKOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Reads<QPos>, Writes<KBuf>> & a) {
            return {.lin = a.v->layers[a.l].self_k,
                    .rows = kRows,
                    .src_a = a.template read<TargetBuf>(),
                    .src_b = a.template read<QPos>(),
                    .dst = a.template write<KBuf>()};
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
    struct CrossOffOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<LayerItem, Reads<TargetTmp>, Reads<QPos>, Writes<OffsetsBuf>> & a) {
            return {.lin = a.v->layers[a.l].cross_off,
                    .rows = kRows,
                    .src_a = a.template read<TargetTmp>(),
                    .src_b = a.template read<QPos>(),
                    .dst = a.template write<OffsetsBuf>()};
        }
    };
    struct CrossAttwOf {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<LayerItem, Reads<TargetTmp>, Reads<QPos>, Writes<AttnWBuf>> & a) {
            return {.lin = a.v->layers[a.l].cross_attw,
                    .rows = kRows,
                    .src_a = a.template read<TargetTmp>(),
                    .src_b = a.template read<QPos>(),
                    .dst = a.template write<AttnWBuf>()};
        }
    };
    struct CrossValOf {
        static w8a8::LinearArgs plan(const BatchItem &) { return {.rows = kM}; }
        static w8a8::LinearArgs of(const schedule::Placed<BatchItem, Writes<ValU8>> & a) {
            const _Float16 * mem = a.v->memory_fp16 + static_cast<size_t>(a.ib) * kM * kD;
            return {.lin = a.v->layers[a.l].cross_val,
                    .rows = kM,
                    .src_a = mem,
                    .dst = a.template write<ValU8>(),
                    .quant_inv = a.v->layers[a.l].val_q,
                    .quant_zp = a.v->layers[a.l].val_q + kD};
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
    struct Ffn1Of {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(const schedule::Placed<LayerItem, Reads<TargetBuf>, Writes<FfnH>> & a) {
            return {.lin = a.v->layers[a.l].ffn_fc1,
                    .rows = kRows,
                    .src_a = a.template read<TargetBuf>(),
                    .dst = a.template write<FfnH>()};
        }
    };
    struct Ffn2Of {
        static w8a8::LinearArgs plan(const LayerItem &) { return {.rows = kRows}; }
        static w8a8::LinearArgs of(
            const schedule::Placed<LayerItem, Reads<FfnH>, Reads<TargetBuf>, Writes<TargetTmp>> & a) {
            return {.lin = a.v->layers[a.l].ffn_fc2,
                    .rows = kRows,
                    .src_a = a.template read<FfnH>(),
                    .dst = a.template write<TargetTmp>(),
                    .residual = a.template read<TargetBuf>(),
                    .ln_gamma = a.v->layers[a.l].norm3,
                    .ln_beta = a.v->layers[a.l].norm3 + kD};
        }
    };
    struct CopyTargetBack {
        static void run(const schedule::Placed<LayerItem, Reads<TargetTmp>, Writes<TargetBuf>> & a) {
            const Vector<_Float16> * s = vector::vectors(a.template read<TargetTmp>());
            Vector<_Float16> * d = vector::vectors(a.template write<TargetBuf>());
            constexpr int kVecs = kRows * 4;
            for (int i = 0; i < kVecs; i++) d[i] = s[i];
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
        static BboxHead2Args of(const schedule::Placed<LayerItem, Reads<BboxH1>, Updates<RefBuf>> & a) {
            float * ref = a.template write<RefBuf>();
            return {a.template read<BboxH1>(),
                    a.v->layers[a.l].bbox2,
                    ref,
                    ref,
                    (a.l == rtd::kDecoderLayers - 1) ? a.v->pred_boxes : nullptr,
                    kRows,
                    true};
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
        schedule::Bound<DecInitCopyPipe, InitCopyOf, TargetBuf, RefBuf>,
        schedule::Repeat<
            LayerCount,
            schedule::With<
                LayerScope,
                // 1. Query Position Embedding (Ref -> QPos)
                schedule::Bound<QPos0Pipe, QPos0Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<512, 256, w8a8::InMode::kFp32, w8a8::OutMode::kFp16>, QPos1Of>,
                // 2. Self-Attention (q/k/v batched, HMX FP16 SelfAttn per image, out_proj + norm1 batched)
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp16>, SelfQOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp16>, SelfKOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16>, SelfVOf>,
                schedule::Serial<DeclareTensors<LayerItem, AttnOut>>,
                schedule::Repeat<
                    BatchCount,
                    schedule::With<BatchScope,
                                   schedule::Bound<w8a8::PackKvPipe<kDecBlocks>, SelfPackKvOf, AttnK, AttnV>,
                                   schedule::Bound<w8a8::SelfAttnCorePipe<kDecBlocks>, SelfAttnOf, AttnK, AttnV>>>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, SelfOutOf>,
                // 3. Cross-Attention (offsets & attn_w batched; value_proj->ValU8 + MsDeformSample per image; out_proj + norm2 batched)
                schedule::Bound<w8a8::W8A8LinearPipe<256, 192, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp32>, CrossOffOf>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 96, w8a8::InMode::kFp16AddFp16, w8a8::OutMode::kFp32>, CrossAttwOf>,
                schedule::Serial<DeclareTensors<LayerItem, CrossOut>>,
                schedule::Repeat<
                    BatchCount,
                    schedule::With<BatchScope,
                                   schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kQuantU8>,
                                                   CrossValOf>,
                                   schedule::Bound<MsDeformPipe, CrossSampleOf>>>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, CrossOutOf>,
                // 4. FFN (256->1024 ReLU -> 256 + norm3)
                schedule::Bound<w8a8::W8A8LinearPipe<256, 1024, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, Ffn1Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<1024, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16AddLn>, Ffn2Of>,
                schedule::Serial<CopyTargetBack>,
                // 5. Iterative Bbox Refinement
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, DecBbox0Of>,
                schedule::Bound<w8a8::W8A8LinearPipe<256, 256, w8a8::InMode::kFp16, w8a8::OutMode::kFp16Relu>, DecBbox1Of>,
                schedule::Bound<BboxHead2Pipe, DecBbox2Of>>>,
        // 6. Final Classification Head (dec_score_head.5 -> pred_logits [kB][300][80])
        schedule::Bound<w8a8::W8A8LinearPipe<256, 96, w8a8::InMode::kFp16, w8a8::OutMode::kFp32Trunc>, DecScore5Of>>;

    using Graph = schedule::Graph<DecLayersValues, Layout, Sequence>;
};

}  // namespace

runtime::Status run_decoder(runtime::Session & session, const schedule::GraphUse & use, const LoadedModel & model,
                            const _Float16 * memory_fp16, int batch, float * pred_logits, float * pred_boxes) {
    DecWorkspace * dws = session.state<DecWorkspace>();
    if (dws == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    if (const runtime::Status st = dws->ensure(batch); !st) return st;

    auto * init_target = reinterpret_cast<_Float16 *>(dws->init_target.get());
    auto * init_ref = reinterpret_cast<float *>(dws->init_ref.get());

    // 1. Per-image Query Selection (enc_output + enc_score + Top-300 + enc_bbox_head)
    EncSelectValues es{};
    es.enc_out_lin = w8a8::linear_ref(model.linears[6], 256);
    es.enc_score_lin = w8a8::linear_ref(model.linears[7], 96);
    es.enc_bbox0_lin = w8a8::linear_ref(model.linears[8], 256);
    es.enc_bbox1_lin = w8a8::linear_ref(model.linears[9], 256);
    es.enc_norm = model.dec_common.part<float>(dc_part::kEncNorm);
    es.enc_bbox2 = model.dec_common.part<float>(dc_part::kEncBbox2);
    es.anchors = model.dec_common.part<float>(dc_part::kAnchors);
    es.valid_mask = model.dec_common.part<uint8_t>(dc_part::kValidMask);

    for (int b = 0; b < batch; b++) {
        es.memory_fp16 = memory_fp16 + static_cast<size_t>(b) * kM * kD;
        es.init_target_out = init_target + static_cast<size_t>(b) * kQ * kD;
        es.init_ref_out = init_ref + static_cast<size_t>(b) * kQ * 4;
        if (const runtime::Status st = EncSelectGraph::run(use, es); !st) return st;
    }

    // 2. 6-Layer Decoder in chunks of kB = 2 (or 1 for single-view / odd tail)
    DecLayersValues dl{};
    dl.qpos0_wt_b = model.dec_common.part<float>(dc_part::kQPos0);
    dl.qpos1_lin = w8a8::linear_ref(model.linears[10], 256);
    dl.dec_score5_lin = w8a8::linear_ref(model.linears[11], 96);
    for (int l = 0; l < rtd::kDecoderLayers; l++) {
        const int base = 12 + l * rtd::kDecLayerLinears;
        auto & lp = dl.layers[l];
        lp.self_q = w8a8::linear_ref(model.linears[base + 0], 256);
        lp.self_k = w8a8::linear_ref(model.linears[base + 1], 256);
        lp.self_v = w8a8::linear_ref(model.linears[base + 2], 256);
        lp.self_out = w8a8::linear_ref(model.linears[base + 3], 256);
        lp.cross_val = w8a8::linear_ref(model.linears[base + 4], 256);
        lp.cross_off = w8a8::linear_ref(model.linears[base + 5], 192);
        lp.cross_attw = w8a8::linear_ref(model.linears[base + 6], 96);
        lp.cross_out = w8a8::linear_ref(model.linears[base + 7], 256);
        lp.ffn_fc1 = w8a8::linear_ref(model.linears[base + 8], 1024);
        lp.ffn_fc2 = w8a8::linear_ref(model.linears[base + 9], 256);
        lp.bbox0 = w8a8::linear_ref(model.linears[base + 10], 256);
        lp.bbox1 = w8a8::linear_ref(model.linears[base + 11], 256);
        lp.norm1 = model.dec_meta[l].part<float>(dm_part::kNorm1);
        lp.norm2 = model.dec_meta[l].part<float>(dm_part::kNorm2);
        lp.norm3 = model.dec_meta[l].part<float>(dm_part::kNorm3);
        lp.val_q = model.dec_meta[l].part<float>(dm_part::kValQ);
        lp.val_dq = model.dec_meta[l].part<float>(dm_part::kValDq);
        lp.bbox2 = model.dec_meta[l].part<float>(dm_part::kBbox2);
    }

    for (int b = 0; b < batch;) {
        const int kb = (batch - b >= 2) ? 2 : 1;
        dl.memory_fp16 = memory_fp16 + static_cast<size_t>(b) * kM * kD;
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
