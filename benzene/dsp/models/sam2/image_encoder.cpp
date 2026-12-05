#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

#include "dsp/models/layer_weights.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"
#include "dsp/tile/layer_norm.h"
#include "dsp/tile/rows.h"
#include "dsp/vector/gelu_table.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::sam2 {
namespace {

namespace attention = primitives::attention;
namespace fp16 = tile::fp16;
namespace gemm_fp16 = primitives::gemm_fp16;
namespace activations = primitives::activations;
namespace rows = tile::rows;
namespace block_part = protocol::sam2::hiera_block_part;
namespace block_stat = protocol::block_stat;
namespace encoder_part = protocol::sam2::image_encoder_part;
namespace encoder_stat = protocol::sam2::image_encoder_stat;
using fp16::kVectors;
using protocol::sam2::kFeatS0Channels;
using protocol::sam2::kFeatS1Channels;
using protocol::sam2::kGrid;
using protocol::sam2::kHidden;
using protocol::sam2::kHieraBlockReferences;
using protocol::sam2::kHieraBlocks;
using protocol::sam2::kHieraPatchGrid;
using protocol::sam2::kHieraPatchKernel;
using protocol::sam2::kHieraPatchStrip;
using protocol::sam2::kImageSize;
using protocol::sam2::kTokens;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;
using Words = vector::transpose_network::Words;

constexpr int kHeadDimensions = 96;
constexpr int kHeadTiles = kHeadDimensions / 32;
constexpr int kHeadStride = 128;
constexpr float kNormEpsilon = 1e-6f;
constexpr int kPatchTokens = kHieraPatchGrid * kHieraPatchGrid;
constexpr int kStripValues = kHieraPatchKernel * 3;
constexpr int kStrips = kImageSize * kHieraPatchGrid;
constexpr int kFusedUnits = 128;
constexpr int kMlpUnits = 128;

template <int kGridValue, int kChannelsValue, int kOutputChannelsValue, int kWindowValue, bool kPoolsValue>
struct Block {
    static constexpr int kGrid = kGridValue;
    static constexpr int kChannels = kChannelsValue;
    static constexpr int kOutputChannels = kOutputChannelsValue;
    static constexpr int kWindow = kWindowValue;
    static constexpr bool kPools = kPoolsValue;
    static constexpr int kHeads = kOutputChannels / kHeadDimensions;
    static constexpr int kInputTiles = kChannels / 32;
    static constexpr int kOutputTiles = kOutputChannels / 32;
    static constexpr int kOutputGrid = kPools ? kGrid / 2 : kGrid;
    static constexpr int kOutputTokens = kOutputGrid * kOutputGrid;
    static constexpr int kSide = kWindow == 0 ? 1 : (kGrid + kWindow - 1) / kWindow;
    static constexpr int kWindows = kSide * kSide;
    static constexpr int kWindowTokens = kWindow == 0 ? kGrid * kGrid : kWindow * kWindow;
    static constexpr int kKeyBlocks = (kWindowTokens + 31) / 32;
    static constexpr int kQueryWindow = kPools ? kWindow / 2 : kWindow;
    static constexpr int kQueryTokens = kWindow == 0 ? kWindowTokens : kQueryWindow * kQueryWindow;
    static constexpr int kQueryBlocks = (kQueryTokens + 31) / 32;
    static constexpr int kQueryChunk = kQueryBlocks * (kHeadTiles + 1);
    static constexpr int kKeyChunk = kKeyBlocks * kHeadTiles;
    static constexpr int kInputChunk = kQueryChunk + 2 * kKeyChunk;
    static constexpr int kScoreChunk = kQueryBlocks * kKeyBlocks + kKeyChunk;
    static constexpr int kProbabilityChunk = kQueryBlocks * (kKeyBlocks + 1) + kKeyChunk;
    static constexpr int kOutputChunk = kQueryBlocks * kHeadTiles;
    static_assert(kHeads * kHeadDimensions == kOutputChannels);
    static_assert(!kPools || kWindow % 2 == 0);
};

using Block0 = Block<256, 96, 96, 8, false>;
using Block1 = Block<256, 96, 192, 8, true>;
using Block2 = Block<128, 192, 192, 4, false>;
using Block3 = Block<128, 192, 384, 4, true>;
using Block4 = Block<64, 384, 384, 14, false>;
using Block7 = Block<64, 384, 384, 0, false>;
using Block14 = Block<64, 384, 768, 14, true>;
using Block15 = Block<32, 768, 768, 7, false>;

enum class Input : uint8_t { kPatches, kResidual32, kRows };

template <class B>
[[gnu::always_inline]] inline int window_token(int window, int row) {
    if (row >= B::kWindowTokens) return -1;
    const int y = (window / B::kSide) * B::kWindow + row / B::kWindow;
    const int x = (window % B::kSide) * B::kWindow + row % B::kWindow;
    return y < B::kGrid && x < B::kGrid ? y * B::kGrid + x : -1;
}

template <class B>
[[gnu::always_inline]] inline int query_token(int window, int query) {
    const int y = (window / B::kSide) * B::kQueryWindow + query / B::kQueryWindow;
    const int x = (window % B::kSide) * B::kQueryWindow + query % B::kQueryWindow;
    return y < B::kOutputGrid && x < B::kOutputGrid ? y * B::kOutputGrid + x : -1;
}

struct IdentityStream {
    alignas(2048) uint16_t halfwords[2 * 1024];
};
constexpr IdentityStream make_identity_stream() {
    IdentityStream stream{};
    for (int k = 0; k < 32; k++) stream.halfwords[(k / 2) * 64 + k * 2 + k % 2] = 0x3C00;
    for (int c = 0; c < 32; c++) stream.halfwords[1024 + 2 * c] = 0x3C00;
    return stream;
}
alignas(2048) constinit const IdentityStream kIdentity = make_identity_stream();

struct WindowArguments {
    const _Float16 * rows;
    const _Float16 * patches;
    const float * positions;
    float * residual32;
    _Float16 * stage_rows;
    const float * gamma;
    const float * beta;
    const uint8_t * qkv;
    const uint8_t * shortcut;
    _Float16 * shortcut_rows;
    _Float16 * chunks;
    _Float16 * attended;
};

struct WindowLayout {
    static const _Float16 * rows(const WindowArguments & a) { return a.rows; }
    static const _Float16 * patches(const WindowArguments & a) { return a.patches; }
    static const float * positions(const WindowArguments & a) { return a.positions; }
    static float * residual32(const WindowArguments & a) { return a.residual32; }
    static _Float16 * stage_rows(const WindowArguments & a) { return a.stage_rows; }
    static const float * gamma(const WindowArguments & a) { return a.gamma; }
    static const float * beta(const WindowArguments & a) { return a.beta; }
    static _Float16 * shortcut_rows(const WindowArguments & a) { return a.shortcut_rows; }
    static _Float16 * chunks(const WindowArguments & a) { return a.chunks; }
    static _Float16 * attended(const WindowArguments & a) { return a.attended; }
};

template <class B, int kWindowsPerUnit>
struct NormTiles : fp16::Buffer<kWindowsPerUnit * B::kKeyBlocks * B::kInputTiles> {};
template <class B, int kWindowsPerUnit>
struct QkvTiles : fp16::Buffer<kWindowsPerUnit * B::kKeyBlocks * 3 * B::kOutputTiles> {};
template <class B, int kWindowsPerUnit>
struct ShortcutTiles : fp16::Buffer<kWindowsPerUnit * B::kKeyBlocks * B::kOutputTiles> {};
template <class B, int kChunks>
struct InputChunks : fp16::Buffer<kChunks * B::kInputChunk> {};
template <class B, int kChunks>
struct ScoreChunks : fp16::Buffer<kChunks * B::kScoreChunk> {};
template <class B, int kChunks>
struct ProbabilityChunks : fp16::Buffer<kChunks * B::kProbabilityChunk> {};
template <class B, int kChunks>
struct OutputChunks : fp16::Buffer<kChunks * B::kOutputChunk> {};

template <class B, int kWindowsPerUnit>
struct QkvWeights : gemm_fp16::Weights<B::kInputTiles, 3 * B::kOutputTiles> {
    static const uint8_t * source(const WindowArguments & a) { return a.qkv; }
};
template <class B, int kWindowsPerUnit>
struct ShortcutWeights : gemm_fp16::Weights<B::kInputTiles, B::kOutputTiles> {
    static const uint8_t * source(const WindowArguments & a) { return a.shortcut; }
};
struct IdentityWeights : gemm_fp16::Weights<1, 1> {
    static const uint8_t * source(const WindowArguments &) { return reinterpret_cast<const uint8_t *>(&kIdentity); }
};

template <class L, class A>
concept RowsInputLayout = requires(const A & a) {
    { L::rows(a) } -> std::convertible_to<const _Float16 *>;
};

template <class L, class A>
concept Residual32Layout = requires(const A & a) {
    { L::residual32(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
concept PatchesInputLayout = Residual32Layout<L, A> && requires(const A & a) {
    { L::patches(a) } -> std::convertible_to<const _Float16 *>;
    { L::positions(a) } -> std::convertible_to<const float *>;
};

template <class L, class A>
concept Residual32InputLayout = Residual32Layout<L, A> && requires(const A & a) {
    { L::stage_rows(a) } -> std::convertible_to<_Float16 *>;
};

template <class L, class A, Input kInput>
concept TokenInputLayout =
    (kInput != Input::kRows || RowsInputLayout<L, A>) && (kInput != Input::kPatches || PatchesInputLayout<L, A>) &&
    (kInput != Input::kResidual32 || Residual32InputLayout<L, A>);

template <class L, class B, Input kInput, class A>
    requires TokenInputLayout<L, A, kInput>
[[gnu::always_inline]] inline void load_input(const A & a, int token, Vector<float> (&x)[B::kInputTiles]) {
    if (token < 0) {
#pragma clang loop unroll(full)
        for (int i = 0; i < B::kInputTiles; i++) x[i] = Vector<float>::zero();
        return;
    }
    const size_t offset = static_cast<size_t>(token) * B::kChannels;
    if constexpr (kInput == Input::kRows) {
        rows::load<B::kChannels>(L::rows(a) + offset, x);
    } else if constexpr (kInput == Input::kPatches) {
        rows::load<B::kChannels>(L::patches(a) + offset, x);
        const Vector<float> * positions = vector::vectors(L::positions(a) + offset);
        Vector<float> * residual = vector::vectors(L::residual32(a) + offset);
#pragma clang loop unroll(full)
        for (int i = 0; i < B::kInputTiles; i++) {
            x[i] = x[i] + positions[i];
            residual[i] = x[i];
        }
    } else {
        const Vector<float> * residual = vector::vectors(L::residual32(a) + offset);
#pragma clang loop unroll(full)
        for (int i = 0; i < B::kInputTiles; i++) x[i] = residual[i];
        rows::store<B::kChannels>(L::stage_rows(a) + offset, x);
    }
}

template <class L, class A>
concept NormLayout = requires(const A & a) {
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
};

template <class A, NormLayout<A> L, class B, Input kInput, int kWindowsPerUnit>
    requires TokenInputLayout<L, A, kInput>
struct WindowNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<NormTiles<B, kWindowsPerUnit>> tiles) {
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        for (int w = 0; w < kWindowsPerUnit; w++) {
            const int window = unit.index * kWindowsPerUnit + w;
            Vector<_Float16> * window_tiles =
                tiles.data + static_cast<size_t>(w) * B::kKeyBlocks * B::kInputTiles * kVectors;
            for (int pair = 0; pair < 16 * B::kKeyBlocks; pair++) {
                Vector<_Float16> * block = window_tiles + static_cast<size_t>(pair / 16) * B::kInputTiles * kVectors;
                const int even = window_token<B>(window, 2 * pair);
                const int odd = window_token<B>(window, 2 * pair + 1);
                Vector<float> x[2][B::kInputTiles];
                if (even >= 0 || odd >= 0) {
                    load_input<L, B, kInput>(a, even, x[0]);
                    load_input<L, B, kInput>(a, odd, x[1]);
                    tile::layer_norm<2, B::kInputTiles>(x, gamma, beta, kNormEpsilon);
                }
                rows::zero_unless<B::kInputTiles>(even >= 0, x[0]);
                rows::zero_unless<B::kInputTiles>(odd >= 0, x[1]);
                rows::store_pair_to_tiles<B::kChannels>(x[0], x[1], block, pair % 16);
            }
        }
    }
};

template <class B>
inline void arrange_window(const Vector<_Float16> * qkv, Vector<_Float16> * chunks) {
    constexpr int kRowTiles = 3 * B::kOutputTiles;
    for (int head = 0; head < B::kHeads; head++) {
        Vector<_Float16> * chunk = chunks + static_cast<size_t>(head) * B::kInputChunk * kVectors;
        Vector<_Float16> * keys = chunk + static_cast<size_t>(B::kQueryChunk) * kVectors;
        Vector<_Float16> * values = keys + static_cast<size_t>(B::kKeyChunk) * kVectors;
        const int q = head * kHeadTiles;
        const int k = B::kOutputTiles + head * kHeadTiles;
        const int v = 2 * B::kOutputTiles + head * kHeadTiles;

        for (int block = 0; block < B::kQueryBlocks; block++) {
            Vector<_Float16> * queries = chunk + static_cast<size_t>(block) * (kHeadTiles + 1) * kVectors;
            if constexpr (B::kPools) {
                Words rows[32];
                Words tails[32];
                for (int c = 0; c < 32; c++) {
                    const int query = 32 * block + c;
                    rows[c] = Words::zero();
                    tails[c] = Words::zero();
                    if (query >= B::kQueryTokens) continue;
                    const int corner = 2 * (query / B::kQueryWindow) * B::kWindow + 2 * (query % B::kQueryWindow);
                    Vector<_Float16> first = rows::tile_row(qkv, kRowTiles, corner, q);
                    Vector<_Float16> second = rows::tile_row(qkv, kRowTiles, corner, q + 2);
                    for (const int row : {corner + 1, corner + B::kWindow, corner + B::kWindow + 1}) {
                        first = max(first, rows::tile_row(qkv, kRowTiles, row, q));
                        second = max(second, rows::tile_row(qkv, kRowTiles, row, q + 2));
                    }
                    rows[c] = vector::reinterpret<uint32_t>(first);
                    tails[c] = vector::reinterpret<uint32_t>(second);
                }
                fp16::transpose_rows(rows, queries, queries + kVectors);
                fp16::transpose_rows(tails, queries + 2 * kVectors, nullptr);
            } else {
                const Vector<_Float16> * row_block = qkv + static_cast<size_t>(block) * kRowTiles * kVectors;
                fp16::transpose_tile_pair(row_block + q * kVectors, row_block + (q + 1) * kVectors, queries,
                                          queries + kVectors);
                fp16::transpose_tile(row_block + (q + 2) * kVectors, queries + 2 * kVectors);
            }
            tile::attention::write_score_block(queries + kHeadTiles * kVectors, kHeadDimensions);
        }

        for (int block = 0; block < B::kKeyBlocks; block++) {
            const Vector<_Float16> * row_block = qkv + static_cast<size_t>(block) * kRowTiles * kVectors;
            Vector<_Float16> * key = keys + static_cast<size_t>(block) * kHeadTiles * kVectors;
            for (int i = 0; i < kHeadTiles * kVectors; i++) key[i] = row_block[k * kVectors + i];
            fp16::transpose_tile_pair(row_block + v * kVectors, row_block + (v + 1) * kVectors,
                                      values + static_cast<size_t>(block) * kVectors,
                                      values + static_cast<size_t>(B::kKeyBlocks + block) * kVectors);
            fp16::transpose_tile(row_block + (v + 2) * kVectors,
                                 values + static_cast<size_t>(2 * B::kKeyBlocks + block) * kVectors);
        }
    }
}

template <class L, class A>
concept ShortcutLayout = requires(const A & a) {
    { L::shortcut_rows(a) } -> std::convertible_to<_Float16 *>;
};

template <class L, class B, class A>
    requires ShortcutLayout<L, A>
inline void pool_shortcut(const A & a, int window, const Vector<_Float16> * shortcut) {
    for (int query = 0; query < B::kQueryTokens; query++) {
        const int token = query_token<B>(window, query);
        if (token < 0) continue;
        const int corner = 2 * (query / B::kQueryWindow) * B::kWindow + 2 * (query % B::kQueryWindow);
        Vector<_Float16> * out = vector::vectors(L::shortcut_rows(a) + static_cast<size_t>(token) * B::kOutputChannels);
        for (int pair = 0; pair < B::kOutputTiles / 2; pair++) {
            Vector<_Float16> pooled = rows::tile_row(shortcut, B::kOutputTiles, corner, 2 * pair);
            for (const int row : {corner + 1, corner + B::kWindow, corner + B::kWindow + 1}) {
                pooled = max(pooled, rows::tile_row(shortcut, B::kOutputTiles, row, 2 * pair));
            }
            out[pair] = pooled;
        }
    }
}

template <class L, class A>
concept ChunkLayout = requires(const A & a) {
    { L::chunks(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, ChunkLayout<A> L, class B, int kWindowsPerUnit, bool kSplit>
    requires(!B::kPools || ShortcutLayout<L, A>)
struct ArrangeWindows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using Chunks = InputChunks<B, kWindowsPerUnit * B::kHeads>;

    static void arrange(const A & a, schedule::Unit unit, const Vector<_Float16> * qkv,
                        const Vector<_Float16> * shortcut, Vector<_Float16> * chunks) {
        for (int w = 0; w < kWindowsPerUnit; w++) {
            const int window = unit.index * kWindowsPerUnit + w;
            const Vector<_Float16> * window_qkv =
                qkv + static_cast<size_t>(w) * B::kKeyBlocks * 3 * B::kOutputTiles * kVectors;
            Vector<_Float16> * window_chunks =
                kSplit ? vector::vectors(L::chunks(a)) +
                             static_cast<size_t>(window) * B::kHeads * B::kInputChunk * kVectors
                       : chunks + static_cast<size_t>(w) * B::kHeads * B::kInputChunk * kVectors;
            arrange_window<B>(window_qkv, window_chunks);
            if constexpr (B::kPools) {
                pool_shortcut<L, B>(a, window,
                                    shortcut + static_cast<size_t>(w) * B::kKeyBlocks * B::kOutputTiles * kVectors);
            }
        }
    }
};

template <class A, ChunkLayout<A> L, class B, int kWindowsPerUnit>
struct ArrangeInPlace : ArrangeWindows<A, L, B, kWindowsPerUnit, false> {
    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles<B, kWindowsPerUnit>> qkv,
                    schedule::Out<InputChunks<B, kWindowsPerUnit * B::kHeads>> chunks) {
        ArrangeInPlace::arrange(a, unit, qkv.data, nullptr, chunks.data);
    }
};

template <class A, ChunkLayout<A> L, class B, int kWindowsPerUnit>
    requires ShortcutLayout<L, A>
struct ArrangePooledInPlace : ArrangeWindows<A, L, B, kWindowsPerUnit, false> {
    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles<B, kWindowsPerUnit>> qkv,
                    schedule::In<ShortcutTiles<B, kWindowsPerUnit>> shortcut,
                    schedule::Out<InputChunks<B, kWindowsPerUnit * B::kHeads>> chunks) {
        ArrangePooledInPlace::arrange(a, unit, qkv.data, shortcut.data, chunks.data);
    }
};

template <class A, ChunkLayout<A> L, class B>
struct ArrangeToMemory : ArrangeWindows<A, L, B, 1, true> {
    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles<B, 1>> qkv) {
        ArrangeToMemory::arrange(a, unit, qkv.data, nullptr, nullptr);
    }
};

template <class A, ChunkLayout<A> L, class B>
    requires ShortcutLayout<L, A>
struct ArrangePooledToMemory : ArrangeWindows<A, L, B, 1, true> {
    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles<B, 1>> qkv,
                    schedule::In<ShortcutTiles<B, 1>> shortcut) {
        ArrangePooledToMemory::arrange(a, unit, qkv.data, shortcut.data, nullptr);
    }
};

template <class A, ChunkLayout<A> L, class B>
struct LoadChunk {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<InputChunks<B, 1>> chunk) {
        const Vector<_Float16> * source =
            vector::vectors(L::chunks(a)) + static_cast<size_t>(unit.index) * B::kInputChunk * kVectors;
        for (int i = 0; i < B::kInputChunk * kVectors; i++) chunk.data[i] = source[i];
    }
};

template <class B, int kChunks>
struct WindowScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<InputChunks<B, kChunks>> inputs, schedule::Resident<IdentityWeights> identity,
                    schedule::Out<ScoreChunks<B, kChunks>> scores) {
        tile::clear_fp16_accumulator();
        for (int chunk = 0; chunk < kChunks; chunk++) {
            const Vector<_Float16> * in = inputs.data + static_cast<size_t>(chunk) * B::kInputChunk * kVectors;
            const Vector<_Float16> * keys = in + static_cast<size_t>(B::kQueryChunk) * kVectors;
            const Vector<_Float16> * values = keys + static_cast<size_t>(B::kKeyChunk) * kVectors;
            Vector<_Float16> * out = scores.data + static_cast<size_t>(chunk) * B::kScoreChunk * kVectors;
            for (int block = 0; block < B::kQueryBlocks; block++) {
                tile::attention::multiply_keys(keys, in + static_cast<size_t>(block) * (kHeadTiles + 1) * kVectors,
                                               kHeadTiles, B::kKeyBlocks,
                                               out + static_cast<size_t>(block) * B::kKeyBlocks * kVectors);
            }
            Vector<_Float16> * copies = out + static_cast<size_t>(B::kQueryBlocks) * B::kKeyBlocks * kVectors;
            for (int tile = 0; tile < B::kKeyChunk; tile++) {
                fp16::multiply(values + static_cast<size_t>(tile) * kVectors, identity.data, 1,
                               copies + static_cast<size_t>(tile) * kVectors);
            }
        }
    }
};

template <class B, int kChunks>
struct WindowSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(schedule::In<ScoreChunks<B, kChunks>> scores,
                    schedule::Out<ProbabilityChunks<B, kChunks>> probabilities) {
        for (int chunk = 0; chunk < kChunks; chunk++) {
            const Vector<_Float16> * in = scores.data + static_cast<size_t>(chunk) * B::kScoreChunk * kVectors;
            Vector<_Float16> * out = probabilities.data + static_cast<size_t>(chunk) * B::kProbabilityChunk * kVectors;
            for (int block = 0; block < B::kQueryBlocks; block++) {
                tile::attention::softmax(in + static_cast<size_t>(block) * B::kKeyBlocks * kVectors, B::kWindowTokens,
                                         out + static_cast<size_t>(block) * (B::kKeyBlocks + 1) * kVectors);
            }
            const Vector<_Float16> * values = in + static_cast<size_t>(B::kQueryBlocks) * B::kKeyBlocks * kVectors;
            Vector<_Float16> * copies = out + static_cast<size_t>(B::kQueryBlocks) * (B::kKeyBlocks + 1) * kVectors;
            for (int i = 0; i < B::kKeyChunk * kVectors; i++) copies[i] = values[i];
        }
    }
};

template <class B, int kChunks>
struct WindowValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<ProbabilityChunks<B, kChunks>> probabilities,
                    schedule::Out<OutputChunks<B, kChunks>> outputs) {
        tile::clear_fp16_accumulator();
        for (int chunk = 0; chunk < kChunks; chunk++) {
            const Vector<_Float16> * in =
                probabilities.data + static_cast<size_t>(chunk) * B::kProbabilityChunk * kVectors;
            const Vector<_Float16> * values =
                in + static_cast<size_t>(B::kQueryBlocks) * (B::kKeyBlocks + 1) * kVectors;
            Vector<_Float16> * out = outputs.data + static_cast<size_t>(chunk) * B::kOutputChunk * kVectors;
            for (int block = 0; block < B::kQueryBlocks; block++) {
                tile::attention::multiply_values(values, static_cast<size_t>(B::kKeyBlocks) * kVectors,
                                                 in + static_cast<size_t>(block) * (B::kKeyBlocks + 1) * kVectors,
                                                 kHeadTiles, B::kKeyBlocks,
                                                 out + static_cast<size_t>(block) * kHeadTiles * kVectors);
            }
        }
    }
};

inline void write_head_rows(const Vector<_Float16> * tiles, _Float16 * attended, int head, int heads,
                            const int (&tokens)[32]) {
    Words rows[32];
    Words tails[32];
    fp16::untranspose_rows(tiles, tiles + kVectors, rows);
    fp16::untranspose_rows(tiles + 2 * kVectors, nullptr, tails);
    for (int c = 0; c < 32; c++) {
        if (tokens[c] < 0) continue;
        Vector<_Float16> * out =
            vector::vectors(attended + (static_cast<size_t>(tokens[c]) * heads + head) * kHeadStride);
        out[0] = vector::reinterpret<_Float16>(rows[c]);
        out[1] = vector::reinterpret<_Float16>(tails[c]);
    }
}

template <class L, class A>
concept AttendedLayout = requires(const A & a) {
    { L::attended(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, AttendedLayout<A> L, class B, int kChunks, bool kSplit>
struct WriteAttended {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<OutputChunks<B, kChunks>> outputs) {
        for (int chunk = 0; chunk < kChunks; chunk++) {
            const int index = kSplit ? unit.index : unit.index * kChunks + chunk;
            const int window = index / B::kHeads;
            const int head = index % B::kHeads;
            for (int block = 0; block < B::kQueryBlocks; block++) {
                int tokens[32];
                for (int c = 0; c < 32; c++) {
                    const int query = 32 * block + c;
                    tokens[c] = query < B::kQueryTokens ? query_token<B>(window, query) : -1;
                }
                write_head_rows(outputs.data + (static_cast<size_t>(chunk) * B::kOutputChunk +
                                                static_cast<size_t>(block) * kHeadTiles) *
                                                   kVectors,
                                L::attended(a), head, B::kHeads, tokens);
            }
        }
    }
};

struct FusedUnits {
    static int units(const WindowArguments &) { return kFusedUnits; }
};

template <class B>
struct WindowUnits {
    static int units(const WindowArguments &) { return B::kWindows; }
};

template <class B>
struct WindowHeadUnits {
    static int units(const WindowArguments &) { return B::kWindows * B::kHeads; }
};

template <class B, Input kInput, int kWindowsPerUnit>
using FusedWindowSchedule = schedule::Pipeline<
    WindowArguments,
    schedule::Chain<
        schedule::Stage<WindowNorm<WindowArguments, WindowLayout, B, kInput, kWindowsPerUnit>, schedule::OnWorkers<0>,
                        schedule::Ring<2>>,
        std::conditional_t<
            B::kPools,
            schedule::Stage<
                schedule::Fuse<gemm_fp16::Multiply<NormTiles<B, kWindowsPerUnit>, QkvWeights<B, kWindowsPerUnit>,
                                                   QkvTiles<B, kWindowsPerUnit>, kWindowsPerUnit * B::kKeyBlocks>,
                               gemm_fp16::Multiply<NormTiles<B, kWindowsPerUnit>, ShortcutWeights<B, kWindowsPerUnit>,
                                                   ShortcutTiles<B, kWindowsPerUnit>, kWindowsPerUnit * B::kKeyBlocks>>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<gemm_fp16::Multiply<NormTiles<B, kWindowsPerUnit>, QkvWeights<B, kWindowsPerUnit>,
                                                QkvTiles<B, kWindowsPerUnit>, kWindowsPerUnit * B::kKeyBlocks>,
                            schedule::OnDriver<0>, schedule::Ring<2>>>,
        schedule::Stage<
            std::conditional_t<B::kPools, ArrangePooledInPlace<WindowArguments, WindowLayout, B, kWindowsPerUnit>,
                               ArrangeInPlace<WindowArguments, WindowLayout, B, kWindowsPerUnit>>,
            schedule::OnWorkers<1>, schedule::Ring<2>>,
        schedule::Stage<WindowScores<B, kWindowsPerUnit * B::kHeads>, schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<WindowSoftmax<B, kWindowsPerUnit * B::kHeads>, schedule::OnWorkers<2>, schedule::Ring<2>>,
        schedule::Stage<WindowValues<B, kWindowsPerUnit * B::kHeads>, schedule::OnDriver<2>, schedule::Ring<2>>,
        schedule::Stage<WriteAttended<WindowArguments, WindowLayout, B, kWindowsPerUnit * B::kHeads, false>,
                        schedule::OnWorkers<3>>>,
    FusedUnits>;

template <class B, Input kInput>
using WindowQkvSchedule = schedule::Pipeline<
    WindowArguments,
    schedule::Chain<
        schedule::Stage<WindowNorm<WindowArguments, WindowLayout, B, kInput, 1>, schedule::OnWorkers<0>,
                        schedule::Ring<2>>,
        std::conditional_t<
            B::kPools,
            schedule::Stage<
                schedule::Fuse<
                    gemm_fp16::Multiply<NormTiles<B, 1>, QkvWeights<B, 1>, QkvTiles<B, 1>, B::kKeyBlocks>,
                    gemm_fp16::Multiply<NormTiles<B, 1>, ShortcutWeights<B, 1>, ShortcutTiles<B, 1>, B::kKeyBlocks>>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<gemm_fp16::Multiply<NormTiles<B, 1>, QkvWeights<B, 1>, QkvTiles<B, 1>, B::kKeyBlocks>,
                            schedule::OnDriver<0>, schedule::Ring<2>>>,
        schedule::Stage<std::conditional_t<B::kPools, ArrangePooledToMemory<WindowArguments, WindowLayout, B>,
                                           ArrangeToMemory<WindowArguments, WindowLayout, B>>,
                        schedule::OnWorkers<1>>>,
    WindowUnits<B>>;

template <class B>
using WindowAttentionSchedule = schedule::Pipeline<
    WindowArguments,
    schedule::Chain<
        schedule::Stage<LoadChunk<WindowArguments, WindowLayout, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<WindowScores<B, 1>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WindowSoftmax<B, 1>, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<WindowValues<B, 1>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteAttended<WindowArguments, WindowLayout, B, 1, true>, schedule::OnWorkers<2>>>,
    WindowHeadUnits<B>>;

struct GlobalArguments {
    const _Float16 * rows;
    const float * gamma;
    const float * beta;
    const uint8_t * qkv;
    _Float16 * queries;
    _Float16 * keys;
    _Float16 * values;
    _Float16 * attended;
    int head;
};

template <class B>
struct GlobalLayout {
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<B::kKeyBlocks> {};
    struct Probabilities : fp16::Buffer<B::kKeyBlocks + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    struct KeyTiles
        : schedule::Weights<static_cast<size_t>(B::kKeyBlocks) * kHeadTiles * fp16::kBytes, runtime::DmaBypass::kBoth> {
        static const uint8_t * source(const GlobalArguments & a) {
            return reinterpret_cast<const uint8_t *>(a.keys) + a.head * KeyTiles::kBytes;
        }
    };
    struct ValueTiles
        : schedule::Weights<static_cast<size_t>(B::kKeyBlocks) * kHeadTiles * fp16::kBytes, runtime::DmaBypass::kBoth> {
        static const uint8_t * source(const GlobalArguments & a) {
            return reinterpret_cast<const uint8_t *>(a.values) + a.head * ValueTiles::kBytes;
        }
    };
    static attention::KeyRange keys(const GlobalArguments &, int) { return {B::kKeyBlocks, B::kWindowTokens, 0, 0}; }
    static int value_stride(const GlobalArguments &) { return B::kKeyBlocks; }
    static const _Float16 * rows(const GlobalArguments & a) { return a.rows; }
    static const float * gamma(const GlobalArguments & a) { return a.gamma; }
    static const float * beta(const GlobalArguments & a) { return a.beta; }
    static _Float16 * queries(const GlobalArguments & a) { return a.queries; }
    static _Float16 * keys(const GlobalArguments & a) { return a.keys; }
    static _Float16 * values(const GlobalArguments & a) { return a.values; }
    static _Float16 * attended(const GlobalArguments & a) { return a.attended; }
    static int head(const GlobalArguments & a) { return a.head; }
};

template <class B>
struct GlobalNormTiles : fp16::Buffer<B::kInputTiles> {};
template <class B>
struct GlobalQkvTiles : fp16::Buffer<3 * B::kOutputTiles> {};
template <class B>
struct GlobalQkvWeights : gemm_fp16::Weights<B::kInputTiles, 3 * B::kOutputTiles> {
    static const uint8_t * source(const GlobalArguments & a) { return a.qkv; }
};

template <class A, NormLayout<A> L, class B>
    requires RowsInputLayout<L, A>
struct GlobalNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<GlobalNormTiles<B>> tiles) {
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        for (int pair = 0; pair < 16; pair++) {
            const size_t row = 32 * static_cast<size_t>(unit.index) + 2 * pair;
            Vector<float> x[2][B::kInputTiles];
            rows::load<B::kChannels>(L::rows(a) + row * B::kChannels, x[0]);
            rows::load<B::kChannels>(L::rows(a) + (row + 1) * B::kChannels, x[1]);
            tile::layer_norm<2, B::kInputTiles>(x, gamma, beta, kNormEpsilon);
            rows::store_pair_to_tiles<B::kChannels>(x[0], x[1], tiles.data, pair);
        }
    }
};

template <class L, class A>
concept QkvLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<_Float16 *>;
    { L::keys(a) } -> std::convertible_to<_Float16 *>;
    { L::values(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, QkvLayout<A> L, class B>
struct GlobalArrange {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<GlobalQkvTiles<B>> qkv) {
        constexpr int kBlocks = B::kKeyBlocks;
        const int block = unit.index;
        for (int head = 0; head < B::kHeads; head++) {
            const Vector<_Float16> * q = qkv.data + static_cast<size_t>(head) * kHeadTiles * kVectors;
            const Vector<_Float16> * k = q + static_cast<size_t>(B::kOutputTiles) * kVectors;
            const Vector<_Float16> * v = k + static_cast<size_t>(B::kOutputTiles) * kVectors;
            Vector<_Float16> * queries = vector::vectors(L::queries(a)) +
                                         (static_cast<size_t>(head) * kBlocks + block) * (kHeadTiles + 1) * kVectors;
            fp16::transpose_tile_pair(q, q + kVectors, queries, queries + kVectors);
            fp16::transpose_tile(q + 2 * kVectors, queries + 2 * kVectors);
            tile::attention::write_score_block(queries + kHeadTiles * kVectors, kHeadDimensions);

            Vector<_Float16> * keys =
                vector::vectors(L::keys(a)) + (static_cast<size_t>(head) * kBlocks + block) * kHeadTiles * kVectors;
            for (int i = 0; i < kHeadTiles * kVectors; i++) keys[i] = k[i];
            Vector<_Float16> * values =
                vector::vectors(L::values(a)) + static_cast<size_t>(head) * kHeadTiles * kBlocks * kVectors;
            fp16::transpose_tile_pair(v, v + kVectors, values + static_cast<size_t>(block) * kVectors,
                                      values + static_cast<size_t>(kBlocks + block) * kVectors);
            fp16::transpose_tile(v + 2 * kVectors, values + static_cast<size_t>(2 * kBlocks + block) * kVectors);
        }
    }
};

template <class B>
struct KeyBlockUnits {
    static int units(const GlobalArguments &) { return B::kKeyBlocks; }
};

template <class B>
using GlobalQkvSchedule = schedule::Pipeline<
    GlobalArguments,
    schedule::Chain<
        schedule::Stage<GlobalNorm<GlobalArguments, GlobalLayout<B>, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<GlobalNormTiles<B>, GlobalQkvWeights<B>, GlobalQkvTiles<B>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<GlobalArrange<GlobalArguments, GlobalLayout<B>, B>, schedule::OnWorkers<1>>>,
    KeyBlockUnits<B>>;

template <class L, class A>
concept HeadQueryLayout = requires(const A & a) {
    { L::queries(a) } -> std::convertible_to<const _Float16 *>;
    { L::head(a) } -> std::convertible_to<int>;
};

template <class A, HeadQueryLayout<A> L, class B>
    requires attention::Shaped<L>
struct GlobalQueries {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<typename L::Queries> queries) {
        const Vector<_Float16> * source =
            vector::vectors(L::queries(a)) +
            (static_cast<size_t>(L::head(a)) * B::kKeyBlocks + unit.index) * (kHeadTiles + 1) * kVectors;
        for (int i = 0; i < (kHeadTiles + 1) * kVectors; i++) queries.data[i] = source[i];
    }
};

template <class L, class A>
concept HeadAttendedLayout = AttendedLayout<L, A> && requires(const A & a) {
    { L::head(a) } -> std::convertible_to<int>;
};

template <class A, HeadAttendedLayout<A> L, class B>
    requires attention::Shaped<L>
struct GlobalWrite {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<typename L::Outputs> outputs) {
        int tokens[32];
        for (int c = 0; c < 32; c++) tokens[c] = 32 * unit.index + c;
        write_head_rows(outputs.data, L::attended(a), L::head(a), B::kHeads, tokens);
    }
};

template <class B>
using GlobalAttentionSchedule = schedule::Pipeline<
    GlobalArguments,
    schedule::Chain<
        schedule::Stage<GlobalQueries<GlobalArguments, GlobalLayout<B>, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::ResidentScores<GlobalArguments, GlobalLayout<B>>, schedule::OnDriver<0>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::Softmax<GlobalArguments, GlobalLayout<B>>, schedule::OnWorkers<1>,
                        schedule::Ring<3>>,
        schedule::Stage<attention::ResidentValues<GlobalArguments, GlobalLayout<B>>, schedule::OnDriver<1>,
                        schedule::Ring<3>>,
        schedule::Stage<GlobalWrite<GlobalArguments, GlobalLayout<B>, B>, schedule::OnWorkers<2>>>,
    KeyBlockUnits<B>>;

struct MlpArguments {
    const _Float16 * attended;
    _Float16 * x;
    float * residual32;
    const float * gamma;
    const float * beta;
    const uint8_t * projection;
    const uint8_t * fc1;
    const uint8_t * fc2;
    _Float16 * hidden;
};

struct MlpLayout {
    static const _Float16 * attended(const MlpArguments & a) { return a.attended; }
    static _Float16 * x(const MlpArguments & a) { return a.x; }
    static float * residual32(const MlpArguments & a) { return a.residual32; }
    static const float * gamma(const MlpArguments & a) { return a.gamma; }
    static const float * beta(const MlpArguments & a) { return a.beta; }
    static _Float16 * hidden(const MlpArguments & a) { return a.hidden; }
};

template <class B, int kRowBlocks>
struct ProjectionInput : fp16::Buffer<kRowBlocks * B::kOutputTiles> {};
template <class B, int kRowBlocks>
struct ProjectionOutput : fp16::Buffer<kRowBlocks * B::kOutputTiles> {};
template <class B, int kRowBlocks>
struct Norm2Tiles : fp16::Buffer<kRowBlocks * B::kOutputTiles> {};
template <class B, int kRowBlocks>
struct HiddenTiles : fp16::Buffer<kRowBlocks * 4 * B::kOutputTiles> {};
template <class B, int kRowBlocks>
struct ActivatedTiles : fp16::Buffer<kRowBlocks * 4 * B::kOutputTiles> {};
template <class B, int kRowBlocks>
struct Fc2Output : fp16::Buffer<kRowBlocks * B::kOutputTiles> {};

template <class B, int kRowBlocks>
struct ProjectionWeights : gemm_fp16::Weights<B::kOutputTiles, B::kOutputTiles> {
    static const uint8_t * source(const MlpArguments & a) { return a.projection; }
};
template <class B, int kRowBlocks>
struct Fc1Weights : gemm_fp16::Weights<B::kOutputTiles, 4 * B::kOutputTiles> {
    static const uint8_t * source(const MlpArguments & a) { return a.fc1; }
};
template <class B, int kRowBlocks>
struct Fc2Weights : gemm_fp16::Weights<4 * B::kOutputTiles, B::kOutputTiles> {
    static const uint8_t * source(const MlpArguments & a) { return a.fc2; }
};

template <class L, class A>
concept AttendedInputLayout = requires(const A & a) {
    { L::attended(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, AttendedInputLayout<A> L, class B, int kRowBlocks>
struct GatherAttended {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<ProjectionInput<B, kRowBlocks>> tiles) {
        constexpr int kRowVectors = B::kHeads * kHeadStride / 64;
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            const Vector<_Float16> * rows = vector::vectors(L::attended(a) + first * B::kHeads * kHeadStride);
            Vector<_Float16> * block_tiles = tiles.data + static_cast<size_t>(block) * B::kOutputTiles * kVectors;
            for (int line = 0; line < 16; line++) {
                const Vector<_Float16> * even = rows + static_cast<size_t>(2 * line) * kRowVectors;
                const Vector<_Float16> * odd = even + kRowVectors;
                for (int head = 0; head < B::kHeads; head++) {
                    Vector<_Float16> * head_tiles = block_tiles + static_cast<size_t>(head) * kHeadTiles * kVectors;
                    const VectorPair<_Float16> first_pair = fp16::lines_of_rows(even[2 * head], odd[2 * head]);
                    head_tiles[line] = first_pair.low();
                    head_tiles[kVectors + line] = first_pair.high();
                    head_tiles[2 * kVectors + line] = fp16::lines_of_rows(even[2 * head + 1], odd[2 * head + 1]).low();
                }
            }
        }
    }
};

template <class L, class A>
concept ResidualRowsLayout = requires(const A & a) {
    { L::x(a) } -> std::convertible_to<_Float16 *>;
};

template <class L, class A, bool kResidual32>
concept ResidualLayout = (!kResidual32 || Residual32Layout<L, A>) && (kResidual32 || ResidualRowsLayout<L, A>);

template <class A, NormLayout<A> L, class B, int kRowBlocks, bool kResidual32>
    requires ResidualLayout<L, A, kResidual32>
struct ResidualNorm {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<ProjectionOutput<B, kRowBlocks>> outputs,
                    schedule::Out<Norm2Tiles<B, kRowBlocks>> tiles) {
        const auto * gamma = vector::vectors(L::gamma(a));
        const auto * beta = vector::vectors(L::beta(a));
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            const Vector<_Float16> * out = outputs.data + static_cast<size_t>(block) * B::kOutputTiles * kVectors;
            Vector<_Float16> * block_tiles = tiles.data + static_cast<size_t>(block) * B::kOutputTiles * kVectors;
            for (int line = 0; line < 16; line++) {
                Vector<float> x[2][B::kOutputTiles];
                rows::tile_rows_f32<B::kOutputChannels>(out, line, x[0], x[1]);
                for (int p = 0; p < 2; p++) {
                    const size_t row = first + 2 * line + p;
                    if constexpr (kResidual32) {
                        Vector<float> * residual = vector::vectors(L::residual32(a) + row * B::kOutputChannels);
                        for (int i = 0; i < B::kOutputTiles; i++) {
                            x[p][i] = x[p][i] + residual[i];
                            residual[i] = x[p][i];
                        }
                    } else {
                        rows::add_f16_and_store<B::kOutputChannels>(L::x(a) + row * B::kOutputChannels, x[p]);
                    }
                }
                tile::layer_norm<2, B::kOutputTiles>(x, gamma, beta, kNormEpsilon);
                rows::store_pair_to_tiles<B::kOutputChannels>(x[0], x[1], block_tiles, line);
            }
        }
    }
};

template <class A, class L, class B, int kRowBlocks, bool kResidual32>
    requires ResidualLayout<L, A, kResidual32>
struct Residual {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<Fc2Output<B, kRowBlocks>> outputs) {
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            const Vector<_Float16> * out = outputs.data + static_cast<size_t>(block) * B::kOutputTiles * kVectors;
            for (int line = 0; line < 16; line++) {
                Vector<float> x[2][B::kOutputTiles];
                rows::tile_rows_f32<B::kOutputChannels>(out, line, x[0], x[1]);
                for (int p = 0; p < 2; p++) {
                    const size_t row = first + 2 * line + p;
                    if constexpr (kResidual32) {
                        Vector<float> * residual = vector::vectors(L::residual32(a) + row * B::kOutputChannels);
                        for (int i = 0; i < B::kOutputTiles; i++) residual[i] = residual[i] + x[p][i];
                    } else {
                        rows::add_f16_and_store<B::kOutputChannels>(L::x(a) + row * B::kOutputChannels, x[p]);
                    }
                }
            }
        }
    }
};

template <class B, int kRowBlocks>
struct MlpUnits {
    static int units(const MlpArguments &) { return B::kOutputTokens / 32 / kRowBlocks; }
};

template <class B>
constexpr int kMlpRowBlocks = B::kOutputTokens / 32 / kMlpUnits > 0 ? B::kOutputTokens / 32 / kMlpUnits : 1;

template <class B, int kRowBlocks, bool kResidual32>
using MlpSchedule = schedule::Pipeline<
    MlpArguments,
    schedule::Chain<
        schedule::Stage<GatherAttended<MlpArguments, MlpLayout, B, kRowBlocks>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<ProjectionInput<B, kRowBlocks>, ProjectionWeights<B, kRowBlocks>,
                                            ProjectionOutput<B, kRowBlocks>, kRowBlocks>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<ResidualNorm<MlpArguments, MlpLayout, B, kRowBlocks, kResidual32>, schedule::OnWorkers<1>,
                        schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<Norm2Tiles<B, kRowBlocks>, Fc1Weights<B, kRowBlocks>,
                                            HiddenTiles<B, kRowBlocks>, kRowBlocks>,
                        schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<activations::Gelu<HiddenTiles<B, kRowBlocks>, ActivatedTiles<B, kRowBlocks>>,
                        schedule::OnWorkers<2>, schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<ActivatedTiles<B, kRowBlocks>, Fc2Weights<B, kRowBlocks>,
                                            Fc2Output<B, kRowBlocks>, kRowBlocks>,
                        schedule::OnDriver<2>, schedule::Ring<3>>,
        schedule::Stage<Residual<MlpArguments, MlpLayout, B, kRowBlocks, kResidual32>, schedule::OnWorkers<3>>>,
    MlpUnits<B, kRowBlocks>>;

template <class L, class A>
concept HiddenLayout = requires(const A & a) {
    { L::hidden(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, HiddenLayout<A> L, class B>
struct WriteActivated {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<ActivatedTiles<B, 1>> activated) {
        constexpr int kHidden4 = 4 * B::kOutputChannels;
        _Float16 * rows = L::hidden(a) + static_cast<size_t>(unit.index) * 32 * kHidden4;
        for (int line = 0; line < 16; line++) {
            Vector<_Float16> * even = vector::vectors(rows + static_cast<size_t>(2 * line) * kHidden4);
            Vector<_Float16> * odd = even + kHidden4 / 64;
            for (int pair = 0; pair < 2 * B::kOutputTiles; pair++) {
                const VectorPair<_Float16> values = fp16::rows_of_lines(
                    activated.data[(2 * pair) * kVectors + line], activated.data[(2 * pair + 1) * kVectors + line]);
                even[pair] = values.low();
                odd[pair] = values.high();
            }
        }
    }
};

template <class A, HiddenLayout<A> L, class B>
struct GatherHidden {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<ActivatedTiles<B, 1>> tiles) {
        constexpr int kHidden4 = 4 * B::kOutputChannels;
        const _Float16 * rows = L::hidden(a) + static_cast<size_t>(unit.index) * 32 * kHidden4;
        for (int line = 0; line < 16; line++) {
            const Vector<_Float16> * even = vector::vectors(rows + static_cast<size_t>(2 * line) * kHidden4);
            const Vector<_Float16> * odd = even + kHidden4 / 64;
            for (int pair = 0; pair < 2 * B::kOutputTiles; pair++) {
                const VectorPair<_Float16> lines = fp16::lines_of_rows(even[pair], odd[pair]);
                tiles.data[(2 * pair) * kVectors + line] = lines.low();
                tiles.data[(2 * pair + 1) * kVectors + line] = lines.high();
            }
        }
    }
};

template <class B>
using MlpUpSchedule = schedule::Pipeline<
    MlpArguments,
    schedule::Chain<
        schedule::Stage<GatherAttended<MlpArguments, MlpLayout, B, 1>, schedule::OnWorkers<0>, schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<ProjectionInput<B, 1>, ProjectionWeights<B, 1>, ProjectionOutput<B, 1>, 1>,
                        schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<ResidualNorm<MlpArguments, MlpLayout, B, 1, false>, schedule::OnWorkers<1>, schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<Norm2Tiles<B, 1>, Fc1Weights<B, 1>, HiddenTiles<B, 1>, 1>,
                        schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<activations::Gelu<HiddenTiles<B, 1>, ActivatedTiles<B, 1>>, schedule::OnWorkers<2>,
                        schedule::Ring<2>>,
        schedule::Stage<WriteActivated<MlpArguments, MlpLayout, B>, schedule::OnWorkers<3>>>,
    MlpUnits<B, 1>>;

template <class B>
using MlpDownSchedule = schedule::Pipeline<
    MlpArguments,
    schedule::Chain<
        schedule::Stage<GatherHidden<MlpArguments, MlpLayout, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<ActivatedTiles<B, 1>, Fc2Weights<B, 1>, Fc2Output<B, 1>, 1>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<Residual<MlpArguments, MlpLayout, B, 1, false>, schedule::OnWorkers<1>>>,
    MlpUnits<B, 1>>;

struct RowsArguments {
    const _Float16 * input;
    const uint8_t * weights;
    _Float16 * output;
    float * output32;
    const _Float16 * lateral;
};

struct RowsLayout {
    static const _Float16 * input(const RowsArguments & a) { return a.input; }
    static _Float16 * output(const RowsArguments & a) { return a.output; }
    static float * output32(const RowsArguments & a) { return a.output32; }
    static const _Float16 * lateral(const RowsArguments & a) { return a.lateral; }
};

template <int kChannels, int kRowBlocks>
struct InputTiles : fp16::Buffer<kRowBlocks * kChannels / 32> {};
template <int kChannels, int kRowBlocks>
struct OutputTiles : fp16::Buffer<kRowBlocks * kChannels / 32> {};
template <int kInputChannels, int kOutputChannels, int kRowBlocks>
struct RowWeights : gemm_fp16::Weights<kInputChannels / 32, kOutputChannels / 32> {
    static const uint8_t * source(const RowsArguments & a) { return a.weights; }
};

template <class L, class A>
concept InputLayout = requires(const A & a) {
    { L::input(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, InputLayout<A> L, int kChannels, int kRowBlocks>
struct GatherRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<InputTiles<kChannels, kRowBlocks>> tiles) {
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            Vector<_Float16> * block_tiles = tiles.data + static_cast<size_t>(block) * (kChannels / 32) * kVectors;
            for (int line = 0; line < 16; line++) {
                rows::pair_to_tiles<kChannels>(L::input(a) + (first + 2 * line) * kChannels,
                                               L::input(a) + (first + 2 * line + 1) * kChannels, block_tiles, line);
            }
        }
    }
};

template <class A, InputLayout<A> L, int kRowBlocks>
struct GatherStrips {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit,
                    schedule::Out<InputTiles<kHieraPatchKernel * kHieraPatchStrip, kRowBlocks>> tiles) {
        for (int block = 0; block < kRowBlocks; block++) {
            const int first = (unit.index * kRowBlocks + block) * 32;
            Vector<_Float16> * block_tiles = tiles.data + static_cast<size_t>(block) * kHieraPatchKernel * kVectors;
            for (int line = 0; line < 16; line++) {
                const int even = first + 2 * line;
                for (int tap = 0; tap < kHieraPatchKernel; tap++) {
                    Vector<_Float16> strips[2];
                    for (int p = 0; p < 2; p++) {
                        const int token = even + p;
                        const int row = 4 * (token / kHieraPatchGrid) + tap - kHieraPatchKernel / 2;
                        strips[p] =
                            row >= 0 && row < kImageSize
                                ? vector::load_unaligned(L::input(a) + (static_cast<size_t>(row) * kHieraPatchGrid +
                                                                        token % kHieraPatchGrid) *
                                                                           kHieraPatchStrip)
                                : Vector<_Float16>::zero();
                    }
                    block_tiles[tap * kVectors + line] = fp16::lines_of_rows(strips[0], strips[1]).low();
                }
            }
        }
    }
};

template <class L, class A>
concept OutputLayout = requires(const A & a) {
    { L::output(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, OutputLayout<A> L, int kChannels, int kRowBlocks>
struct WriteRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<OutputTiles<kChannels, kRowBlocks>> tiles) {
        for (int block = 0; block < kRowBlocks; block++) {
            const size_t first = (static_cast<size_t>(unit.index) * kRowBlocks + block) * 32;
            const Vector<_Float16> * block_tiles =
                tiles.data + static_cast<size_t>(block) * (kChannels / 32) * kVectors;
            for (int line = 0; line < 16; line++) {
                rows::tiles_to_pair<kChannels>(block_tiles, line, L::output(a) + (first + 2 * line) * kChannels,
                                               L::output(a) + (first + 2 * line + 1) * kChannels);
            }
        }
    }
};

template <class L, class A>
concept TopDownLayout = OutputLayout<L, A> && requires(const A & a) {
    { L::output32(a) } -> std::convertible_to<float *>;
    { L::lateral(a) } -> std::convertible_to<const _Float16 *>;
};

template <class A, TopDownLayout<A> L>
struct WriteTopDown {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::In<OutputTiles<kHidden, 1>> tiles) {
        for (int line = 0; line < 16; line++) {
            Vector<float> x[2][kHidden / 32];
            rows::tile_rows_f32<kHidden>(tiles.data, line, x[0], x[1]);
            for (int p = 0; p < 2; p++) {
                const int row = 32 * unit.index + 2 * line + p;
                const int source = (row / kGrid / 2) * (kGrid / 2) + (row % kGrid) / 2;
                Vector<float> top[kHidden / 32];
                rows::load<kHidden>(L::lateral(a) + static_cast<size_t>(source) * kHidden, top);
                Vector<float> * out = vector::vectors(L::output32(a) + static_cast<size_t>(row) * kHidden);
                for (int i = 0; i < kHidden / 32; i++) {
                    x[p][i] = x[p][i] + top[i];
                    out[i] = x[p][i];
                }
                rows::store<kHidden>(L::output(a) + static_cast<size_t>(row) * kHidden, x[p]);
            }
        }
    }
};

template <int kRows, int kRowBlocks>
struct RowUnits {
    static int units(const RowsArguments &) { return kRows / 32 / kRowBlocks; }
};

template <int kInputChannels, int kOutputChannels, int kRowBlocks, int kRows,
          class Gather = GatherRows<RowsArguments, RowsLayout, kInputChannels, kRowBlocks>,
          class Write = WriteRows<RowsArguments, RowsLayout, kOutputChannels, kRowBlocks>>
using RowsSchedule = schedule::Pipeline<
    RowsArguments,
    schedule::Chain<schedule::Stage<Gather, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<gemm_fp16::Multiply<InputTiles<kInputChannels, kRowBlocks>,
                                                        RowWeights<kInputChannels, kOutputChannels, kRowBlocks>,
                                                        OutputTiles<kOutputChannels, kRowBlocks>, kRowBlocks>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Write, schedule::OnWorkers<1>>>,
    RowUnits<kRows, kRowBlocks>>;

constexpr int kStageEnds[4] = {0, 2, 13, 15};
constexpr int kStageGrids[4] = {256, 128, 64, 32};
constexpr int kStageChannels[4] = {96, 192, 384, 768};
constexpr size_t kAttendedValues = static_cast<size_t>(kPatchTokens) * kHeadStride;
constexpr size_t kChunkValues = static_cast<size_t>(Block14::kWindows) * Block14::kHeads * Block14::kInputChunk * 1024;
constexpr size_t kGlobalQueryValues =
    static_cast<size_t>(Block7::kHeads) * Block7::kKeyBlocks * (kHeadTiles + 1) * 1024;
constexpr size_t kGlobalKeyValues = static_cast<size_t>(Block7::kHeads) * Block7::kKeyBlocks * kHeadTiles * 1024;
constexpr size_t kSlack = 64;
constexpr int kRowLead = 16;

constexpr int stage_of(int index) {
    int stage = 0;
    while (kStageEnds[stage] < index) stage++;
    return stage;
}

using HieraBlocks = std::tuple<Block0, Block1, Block2, Block3, Block4, Block4, Block4, Block7, Block4, Block4, Block7,
                               Block4, Block4, Block7, Block14, Block15>;
static_assert(std::tuple_size_v<HieraBlocks> == kHieraBlocks);

template <int kIndex>
using HieraBlock = std::tuple_element_t<kIndex, HieraBlocks>;

template <int kIndex>
constexpr int kInputStage = HieraBlock<kIndex>::kPools ? stage_of(kIndex) - 1 : stage_of(kIndex);

struct EncoderArguments {
    const LayerWeights * blocks;
    LayerWeights encoder;
    const uint8_t * image;
    FrameFeatures * features;
    float * embedding;
    _Float16 * feat_s0;
    _Float16 * feat_s1;
    runtime::StageTimer * timer;
};

struct EncoderLayout {
    static constexpr EncoderArguments planned() { return {}; }
};

template <class... Edges>
using Encoder = schedule::Placed<EncoderArguments, Edges...>;

struct Image {
    using Element = uint8_t;
    static const uint8_t * address(const EncoderArguments & a) { return a.image; }
};

struct Embedding {
    using Element = float;
    static float * address(const EncoderArguments & a) { return a.features->embedding.get(); }
};

struct EmbeddingHalves {
    using Element = _Float16;
    static _Float16 * address(const EncoderArguments & a) { return a.features->embedding_f16.get(); }
};

struct FeatS0 {
    using Element = _Float16;
    static _Float16 * address(const EncoderArguments & a) { return a.features->feat_s0.get(); }
};

struct FeatS1 {
    using Element = _Float16;
    static _Float16 * address(const EncoderArguments & a) { return a.features->feat_s1.get(); }
};

struct ImageStrips : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kStrips) * kHieraPatchStrip + kSlack;
};

struct PatchRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(kPatchTokens) * kStageChannels[0] + kSlack;
};

struct ResidualRows : schedule::Tensor<float> {
    static constexpr size_t kCount = static_cast<size_t>(kPatchTokens) * kStageChannels[0];
};

template <int kStage>
struct StageRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount =
        static_cast<size_t>(kStageGrids[kStage]) * kStageGrids[kStage] * kStageChannels[kStage] + kSlack;
};

struct AttendedRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = kAttendedValues;
};

struct WindowChunks : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = kChunkValues;
};

struct HeadQueries : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = kGlobalQueryValues;
};

struct HeadKeys : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = kGlobalKeyValues;
};

struct HeadValues : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = kGlobalKeyValues;
};

struct ActivatedRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(Block14::kOutputTokens) * 4 * Block14::kOutputChannels;
};

struct LateralRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(Block15::kOutputTokens) * kHidden + kSlack;
};

struct GeluPlacement {
    static runtime::Status run(const Encoder<Writes<activations::GeluTable>> & a) {
        vector::place_gelu_table(a.write<activations::GeluTable>());
        return {};
    }
};

template <int kStatistic>
struct Lap {
    static runtime::Status run(const EncoderArguments & a) {
        a.timer->lap(kStatistic);
        return {};
    }
};

struct ImageArrival {
    static runtime::Status run(const EncoderArguments & a) {
        runtime::invalidate_host_input(a.image, static_cast<size_t>(kImageSize) * kImageSize * 3);
        return {};
    }
};

using StripUses = Encoder<Reads<Image>, Writes<ImageStrips>>;

struct StripLayout {
    static const uint8_t * image(const StripUses & a) { return a.read<Image>(); }
    static const _Float16 * pixel_values(const StripUses & a) {
        return a.encoder.part<_Float16>(encoder_part::kPixelValues);
    }
    static _Float16 * image_strips(const StripUses & a) { return a.write<ImageStrips>(); }
};

template <class L, class A>
concept ImageStripsLayout = requires(const A & a) {
    { L::image(a) } -> std::convertible_to<const uint8_t *>;
    { L::pixel_values(a) } -> std::convertible_to<const _Float16 *>;
    { L::image_strips(a) } -> std::convertible_to<_Float16 *>;
};

template <class A, ImageStripsLayout<A> L>
struct StripRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit) {
        const int y = unit.index;
        const uint8_t * row = L::image(a) + static_cast<size_t>(y) * kImageSize * 3;
        const _Float16 * pixel_values = L::pixel_values(a);
        alignas(128) _Float16 values[kRowLead + kImageSize * 3 + 64];
        const _Float16 zero = static_cast<_Float16>(0.0f);
        for (int j = 0; j < kRowLead; j++) values[j] = zero;
        for (int j = 0; j < kImageSize * 3; j += 3) {
            values[kRowLead + j] = pixel_values[row[j]];
            values[kRowLead + j + 1] = pixel_values[256 + row[j + 1]];
            values[kRowLead + j + 2] = pixel_values[512 + row[j + 2]];
        }
        const Vector<_Float16> nothing = Vector<_Float16>::zero();
        const vector::Mask first = vector::Mask::first_bytes(kStripValues * 2);
        const vector::Mask second = vector::Mask::first_bytes(64 + kStripValues * 2) & !vector::Mask::first_bytes(64);
        Vector<_Float16> * strips =
            vector::vectors(L::image_strips(a) + static_cast<size_t>(y) * kHieraPatchGrid * kHieraPatchStrip);
        const _Float16 * start = values + kRowLead - 3 * (kHieraPatchKernel / 2);
        for (int pair = 0; pair < kHieraPatchGrid / 2; pair++) {
            const Vector<_Float16> even = vector::load_unaligned(start + 24 * pair);
            const Vector<_Float16> odd = vector::load_unaligned(start + 24 * pair + 12);
            strips[pair] = select(first, even, select(second, rotate_right_bytes(odd, 64), nothing));
        }
    }
};

struct ImageRows {
    static int units(const EncoderArguments &) { return kImageSize; }
};

using StripSchedule = schedule::Pipeline<
    StripUses, schedule::Chain<schedule::Stage<StripRows<StripUses, StripLayout>, schedule::OnWorkers<0>>>, ImageRows>;

using StemSchedule = RowsSchedule<kHieraPatchKernel * kHieraPatchStrip, kStageChannels[0], 16, kPatchTokens,
                                  GatherStrips<RowsArguments, RowsLayout, 16>>;

struct StemOf {
    static RowsArguments of(const Encoder<Reads<ImageStrips>, Writes<PatchRows>> & a) {
        RowsArguments r{};
        r.input = a.read<ImageStrips>();
        r.weights = a.encoder.part<uint8_t>(encoder_part::kPatchEmbedding);
        r.output = a.write<PatchRows>();
        return r;
    }
};

WindowArguments window_arguments(const LayerWeights & weights) {
    WindowArguments w{};
    w.gamma = weights.part<float>(block_part::kNorm1Gamma);
    w.beta = weights.part<float>(block_part::kNorm1Beta);
    w.qkv = weights.part<uint8_t>(block_part::kQkv);
    w.shortcut = weights.part<uint8_t>(block_part::kShortcut);
    return w;
}

struct PatchWindowOf {
    static WindowArguments of(const Encoder<Reads<PatchRows>, Writes<ResidualRows>, Writes<AttendedRows>> & a) {
        WindowArguments w = window_arguments(a.blocks[0]);
        w.patches = a.read<PatchRows>();
        w.positions = a.encoder.part<float>(encoder_part::kPositions);
        w.residual32 = a.write<ResidualRows>();
        w.attended = a.write<AttendedRows>();
        return w;
    }
};

struct ResidualWindowOf {
    static WindowArguments of(
        const Encoder<Reads<ResidualRows>, Writes<StageRows<0>>, Writes<StageRows<1>>, Writes<AttendedRows>> & a) {
        WindowArguments w = window_arguments(a.blocks[1]);
        w.residual32 = const_cast<float *>(a.read<ResidualRows>());
        w.stage_rows = a.write<StageRows<0>>();
        w.shortcut_rows = a.write<StageRows<1>>();
        w.attended = a.write<AttendedRows>();
        return w;
    }
};

template <int kIndex, class... Edges>
using StageWindow =
    std::conditional_t<HieraBlock<kIndex>::kPools,
                       Encoder<Reads<StageRows<kInputStage<kIndex>>>, Writes<StageRows<stage_of(kIndex)>>, Edges...>,
                       Encoder<Reads<StageRows<kInputStage<kIndex>>>, Edges...>>;

template <int kIndex, class A>
WindowArguments stage_window(const A & a) {
    WindowArguments w = window_arguments(a.blocks[kIndex]);
    w.rows = a.template read<StageRows<kInputStage<kIndex>>>();
    if constexpr (HieraBlock<kIndex>::kPools) w.shortcut_rows = a.template write<StageRows<stage_of(kIndex)>>();
    return w;
}

template <int kIndex>
struct FusedWindowOf {
    static WindowArguments of(const StageWindow<kIndex, Writes<AttendedRows>> & a) {
        WindowArguments w = stage_window<kIndex>(a);
        w.attended = a.template write<AttendedRows>();
        return w;
    }
};

template <int kIndex>
struct ChunkWindowOf {
    static WindowArguments of(const StageWindow<kIndex, Writes<WindowChunks>> & a) {
        WindowArguments w = stage_window<kIndex>(a);
        w.chunks = a.template write<WindowChunks>();
        return w;
    }
};

struct ChunkAttentionOf {
    static WindowArguments of(const Encoder<Reads<WindowChunks>, Writes<AttendedRows>> & a) {
        WindowArguments w{};
        w.chunks = const_cast<_Float16 *>(a.read<WindowChunks>());
        w.attended = a.write<AttendedRows>();
        return w;
    }
};

template <int kIndex>
struct GlobalQkvOf {
    static GlobalArguments of(const Encoder<Reads<StageRows<stage_of(kIndex)>>, Writes<HeadQueries>, Writes<HeadKeys>,
                                            Writes<HeadValues>> & a) {
        const LayerWeights & weights = a.blocks[kIndex];
        GlobalArguments g{};
        g.rows = a.template read<StageRows<stage_of(kIndex)>>();
        g.gamma = weights.part<float>(block_part::kNorm1Gamma);
        g.beta = weights.part<float>(block_part::kNorm1Beta);
        g.qkv = weights.part<uint8_t>(block_part::kQkv);
        g.queries = a.template write<HeadQueries>();
        g.keys = a.template write<HeadKeys>();
        g.values = a.template write<HeadValues>();
        return g;
    }
};

struct CacheFlush {
    static runtime::Status run(const EncoderArguments &) {
        runtime::flush_data_cache();
        return {};
    }
};

struct GlobalHeadsOf {
    static GlobalArguments of(
        const Encoder<Reads<HeadQueries>, Reads<HeadKeys>, Reads<HeadValues>, Writes<AttendedRows>> & a) {
        GlobalArguments g{};
        g.queries = const_cast<_Float16 *>(a.read<HeadQueries>());
        g.keys = const_cast<_Float16 *>(a.read<HeadKeys>());
        g.values = const_cast<_Float16 *>(a.read<HeadValues>());
        g.attended = a.write<AttendedRows>();
        return g;
    }
};

struct GlobalHeads {
    static constexpr int count(const GlobalArguments &) { return Block7::kHeads; }
};

struct GlobalHead {
    static GlobalArguments of(const GlobalArguments & a, int head) {
        GlobalArguments g = a;
        g.head = head;
        return g;
    }
};

template <int kIndex, class B = HieraBlock<kIndex>, bool kFused = (B::kWindows >= 1024)>
struct AttentionEntry {
    using Type = schedule::Sequence<schedule::Bound<WindowQkvSchedule<B, Input::kRows>, ChunkWindowOf<kIndex>>,
                                    schedule::Bound<WindowAttentionSchedule<B>, ChunkAttentionOf>>;
};

template <int kIndex, class B>
struct AttentionEntry<kIndex, B, true> {
    using Type =
        schedule::Bound<FusedWindowSchedule<B, Input::kRows, B::kWindows / kFusedUnits>, FusedWindowOf<kIndex>>;
};

template <int kIndex>
struct AttentionEntry<kIndex, Block7, false> {
    using Type = schedule::Sequence<
        schedule::Bound<GlobalQkvSchedule<Block7>, GlobalQkvOf<kIndex>>, schedule::Serial<CacheFlush>,
        schedule::With<GlobalHeadsOf,
                       schedule::Repeat<GlobalHeads, schedule::Bound<GlobalAttentionSchedule<Block7>, GlobalHead>>>>;
};

template <>
struct AttentionEntry<0, Block0, true> {
    using Type =
        schedule::Bound<FusedWindowSchedule<Block0, Input::kPatches, Block0::kWindows / kFusedUnits>, PatchWindowOf>;
};

template <>
struct AttentionEntry<1, Block1, true> {
    using Type = schedule::Bound<FusedWindowSchedule<Block1, Input::kResidual32, Block1::kWindows / kFusedUnits>,
                                 ResidualWindowOf>;
};

MlpArguments mlp_arguments(const LayerWeights & weights) {
    MlpArguments m{};
    m.gamma = weights.part<float>(block_part::kNorm2Gamma);
    m.beta = weights.part<float>(block_part::kNorm2Beta);
    m.projection = weights.part<uint8_t>(block_part::kOutput);
    m.fc1 = weights.part<uint8_t>(block_part::kFc1);
    m.fc2 = weights.part<uint8_t>(block_part::kFc2);
    return m;
}

struct ResidualMlpOf {
    static MlpArguments of(const Encoder<Reads<AttendedRows>, Updates<ResidualRows>> & a) {
        MlpArguments m = mlp_arguments(a.blocks[0]);
        m.attended = a.read<AttendedRows>();
        m.residual32 = a.write<ResidualRows>();
        return m;
    }
};

template <int kIndex>
struct RowsMlpOf {
    static MlpArguments of(const Encoder<Reads<AttendedRows>, Updates<StageRows<stage_of(kIndex)>>> & a) {
        MlpArguments m = mlp_arguments(a.blocks[kIndex]);
        m.attended = a.template read<AttendedRows>();
        m.x = a.template write<StageRows<stage_of(kIndex)>>();
        return m;
    }
};

template <int kIndex>
struct MlpUpOf {
    static MlpArguments of(
        const Encoder<Reads<AttendedRows>, Updates<StageRows<stage_of(kIndex)>>, Writes<ActivatedRows>> & a) {
        MlpArguments m = mlp_arguments(a.blocks[kIndex]);
        m.attended = a.template read<AttendedRows>();
        m.x = a.template write<StageRows<stage_of(kIndex)>>();
        m.hidden = a.template write<ActivatedRows>();
        return m;
    }
};

template <int kIndex>
struct MlpDownOf {
    static MlpArguments of(const Encoder<Reads<ActivatedRows>, Updates<StageRows<stage_of(kIndex)>>> & a) {
        MlpArguments m = mlp_arguments(a.blocks[kIndex]);
        m.x = a.template write<StageRows<stage_of(kIndex)>>();
        m.hidden = const_cast<_Float16 *>(a.template read<ActivatedRows>());
        return m;
    }
};

template <int kIndex, class B = HieraBlock<kIndex>, bool kSplit = (B::kOutputChannels == 768)>
struct MlpEntry {
    using Type = schedule::Bound<MlpSchedule<B, kMlpRowBlocks<B>, false>, RowsMlpOf<kIndex>>;
};

template <int kIndex, class B>
struct MlpEntry<kIndex, B, true> {
    using Type = schedule::Sequence<schedule::Bound<MlpUpSchedule<B>, MlpUpOf<kIndex>>,
                                    schedule::Bound<MlpDownSchedule<B>, MlpDownOf<kIndex>>>;
};

template <>
struct MlpEntry<0, Block0, false> {
    using Type = schedule::Bound<MlpSchedule<Block0, kMlpRowBlocks<Block0>, true>, ResidualMlpOf>;
};

template <int kIndex>
using HieraBlockEntries =
    schedule::Sequence<typename AttentionEntry<kIndex>::Type, schedule::Serial<Lap<block_stat::kAttentionMicroseconds>>,
                       typename MlpEntry<kIndex>::Type, schedule::Serial<Lap<block_stat::kFc1Microseconds>>>;

template <int... kIndex>
schedule::Sequence<HieraBlockEntries<kIndex>...> hiera_entries(std::integer_sequence<int, kIndex...>);

using HieraEntries = decltype(hiera_entries(std::make_integer_sequence<int, kHieraBlocks>{}));

using FeatS0Schedule = RowsSchedule<kStageChannels[0], kFeatS0Channels, 16, kPatchTokens>;
using FeatS1Schedule = RowsSchedule<kStageChannels[1], kFeatS1Channels, 4, kStageGrids[1] * kStageGrids[1]>;
using LateralSchedule = RowsSchedule<kStageChannels[3], kHidden, 1, kStageGrids[3] * kStageGrids[3]>;
using TopDownSchedule =
    RowsSchedule<kStageChannels[2], kHidden, 1, kTokens, GatherRows<RowsArguments, RowsLayout, kStageChannels[2], 1>,
                 WriteTopDown<RowsArguments, RowsLayout>>;

struct FeatS0Of {
    static RowsArguments of(const Encoder<Reads<StageRows<0>>, Writes<FeatS0>> & a) {
        RowsArguments r{};
        r.input = a.read<StageRows<0>>();
        r.weights = a.encoder.part<uint8_t>(encoder_part::kFeatS0);
        r.output = a.write<FeatS0>();
        return r;
    }
};

struct FeatS1Of {
    static RowsArguments of(const Encoder<Reads<StageRows<1>>, Writes<FeatS1>> & a) {
        RowsArguments r{};
        r.input = a.read<StageRows<1>>();
        r.weights = a.encoder.part<uint8_t>(encoder_part::kFeatS1);
        r.output = a.write<FeatS1>();
        return r;
    }
};

struct LateralOf {
    static RowsArguments of(const Encoder<Reads<StageRows<3>>, Writes<LateralRows>> & a) {
        RowsArguments r{};
        r.input = a.read<StageRows<3>>();
        r.weights = a.encoder.part<uint8_t>(encoder_part::kLateral3);
        r.output = a.write<LateralRows>();
        return r;
    }
};

struct TopDownOf {
    static RowsArguments of(
        const Encoder<Reads<StageRows<2>>, Reads<LateralRows>, Writes<EmbeddingHalves>, Writes<Embedding>> & a) {
        RowsArguments r{};
        r.input = a.read<StageRows<2>>();
        r.weights = a.encoder.part<uint8_t>(encoder_part::kLateral2);
        r.output = a.write<EmbeddingHalves>();
        r.output32 = a.write<Embedding>();
        r.lateral = a.read<LateralRows>();
        return r;
    }
};

struct HostCopies {
    static runtime::Status run(runtime::Session & session,
                               const Encoder<Reads<Embedding>, Reads<FeatS0>, Reads<FeatS1>> & a) {
        if (a.embedding == nullptr) return {};
        runtime::Status status = runtime::copy_memory(session, a.embedding, a.read<Embedding>(),
                                                      static_cast<size_t>(kTokens) * kHidden * sizeof(float));
        if (status) {
            status = runtime::copy_memory(session, a.feat_s0, a.read<FeatS0>(),
                                          static_cast<size_t>(kPatchTokens) * kFeatS0Channels * 2);
        }
        if (status) {
            status = runtime::copy_memory(session, a.feat_s1, a.read<FeatS1>(),
                                          static_cast<size_t>(kStageGrids[1]) * kStageGrids[1] * kFeatS1Channels * 2);
        }
        return status;
    }
};

using EncoderGraph = schedule::Graph<
    EncoderArguments, EncoderLayout,
    schedule::Sequence<schedule::Serial<GeluPlacement>, schedule::Serial<Lap<encoder_stat::kWorkspaceMicroseconds>>,
                       schedule::Serial<ImageArrival>, StripSchedule, schedule::Bound<StemSchedule, StemOf>,
                       schedule::Serial<Lap<encoder_stat::kPatchEmbeddingMicroseconds>>, HieraEntries,
                       schedule::Bound<FeatS0Schedule, FeatS0Of>, schedule::Bound<FeatS1Schedule, FeatS1Of>,
                       schedule::Bound<LateralSchedule, LateralOf>, schedule::Bound<TopDownSchedule, TopDownOf>,
                       schedule::Serial<Lap<encoder_stat::kNeckMicroseconds>>, schedule::Serial<HostCopies>>>;

runtime::Status allocate_features(FrameFeatures * f) {
    if (f->embedding) return {};
    bool allocated = runtime::allocate(f->embedding, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(f->embedding_f16, static_cast<size_t>(kTokens) * kHidden);
    allocated &= runtime::allocate(f->feat_s0, static_cast<size_t>(kPatchTokens) * kFeatS0Channels);
    allocated &= runtime::allocate(f->feat_s1, static_cast<size_t>(128 * 128) * kFeatS1Channels);
    if (!allocated) {
        *f = FrameFeatures{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    return {};
}

}

runtime::Status run_image_encoder(runtime::Session & session, const ImageEncoderArguments & arguments) {
    runtime::StageTimer call_timer(arguments.statistics);
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    LayerWeights blocks[kHieraBlocks];
    for (int b = 0; b < kHieraBlocks; b++) {
        const runtime::Result<LayerWeights> block =
            layer_in_model(session, arguments.references + b * kHieraBlockReferences);
        if (!block) return std::unexpected(block.error());
        blocks[b] = *block;
    }
    const runtime::Result<LayerWeights> encoder =
        layer_in_model(session, arguments.references + kHieraBlocks * kHieraBlockReferences);
    if (!encoder) return std::unexpected(encoder.error());

    runtime::StageTimer timer(arguments.statistics);
    FrameFeatures * features = frame_features(session);
    if (features == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    features->valid = false;
    runtime::Status status = allocate_features(features);
    if (!status) return status;
    status = EncoderGraph::run(use, {blocks, *encoder, arguments.image, features, arguments.embedding,
                                     arguments.feat_s0, arguments.feat_s1, &timer});
    if (!status) return status;
    features->valid = true;
    call_timer.lap(encoder_stat::kTotalMicroseconds);
    return {};
}

}
