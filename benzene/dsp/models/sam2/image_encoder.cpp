#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "dsp/models/layer_weights.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
#include "dsp/runtime/stage_timer.h"
#include "dsp/runtime/synchronization.h"
#include "dsp/runtime/thread_pool.h"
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
                        schedule::OnWorkers<3>>>>;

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
                        schedule::OnWorkers<1>>>>;

template <class B>
using WindowAttentionSchedule = schedule::Pipeline<
    WindowArguments,
    schedule::Chain<
        schedule::Stage<LoadChunk<WindowArguments, WindowLayout, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<WindowScores<B, 1>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<WindowSoftmax<B, 1>, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<WindowValues<B, 1>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<WriteAttended<WindowArguments, WindowLayout, B, 1, true>, schedule::OnWorkers<2>>>>;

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
using GlobalQkvSchedule = schedule::Pipeline<
    GlobalArguments,
    schedule::Chain<
        schedule::Stage<GlobalNorm<GlobalArguments, GlobalLayout<B>, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<GlobalNormTiles<B>, GlobalQkvWeights<B>, GlobalQkvTiles<B>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<GlobalArrange<GlobalArguments, GlobalLayout<B>, B>, schedule::OnWorkers<1>>>>;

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
        schedule::Stage<GlobalWrite<GlobalArguments, GlobalLayout<B>, B>, schedule::OnWorkers<2>>>>;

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
        schedule::Stage<Residual<MlpArguments, MlpLayout, B, kRowBlocks, kResidual32>, schedule::OnWorkers<3>>>>;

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
        schedule::Stage<WriteActivated<MlpArguments, MlpLayout, B>, schedule::OnWorkers<3>>>>;

template <class B>
using MlpDownSchedule = schedule::Pipeline<
    MlpArguments,
    schedule::Chain<
        schedule::Stage<GatherHidden<MlpArguments, MlpLayout, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<ActivatedTiles<B, 1>, Fc2Weights<B, 1>, Fc2Output<B, 1>, 1>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<Residual<MlpArguments, MlpLayout, B, 1, false>, schedule::OnWorkers<1>>>>;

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

template <int kInputChannels, int kOutputChannels, int kRowBlocks,
          class Gather = GatherRows<RowsArguments, RowsLayout, kInputChannels, kRowBlocks>,
          class Write = WriteRows<RowsArguments, RowsLayout, kOutputChannels, kRowBlocks>>
using RowsSchedule = schedule::Pipeline<
    RowsArguments,
    schedule::Chain<schedule::Stage<Gather, schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<gemm_fp16::Multiply<InputTiles<kInputChannels, kRowBlocks>,
                                                        RowWeights<kInputChannels, kOutputChannels, kRowBlocks>,
                                                        OutputTiles<kOutputChannels, kRowBlocks>, kRowBlocks>,
                                    schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<Write, schedule::OnWorkers<1>>>>;

constexpr int kStageEnds[4] = {0, 2, 13, 15};
constexpr int kStageGrids[4] = {256, 128, 64, 32};
constexpr int kStageChannels[4] = {96, 192, 384, 768};
constexpr size_t kAttendedValues = static_cast<size_t>(kPatchTokens) * kHeadStride;
constexpr size_t kChunkValues = static_cast<size_t>(Block14::kWindows) * Block14::kHeads * Block14::kInputChunk * 1024;
constexpr size_t kGlobalQueryValues =
    static_cast<size_t>(Block7::kHeads) * Block7::kKeyBlocks * (kHeadTiles + 1) * 1024;
constexpr size_t kGlobalKeyValues = static_cast<size_t>(Block7::kHeads) * Block7::kKeyBlocks * kHeadTiles * 1024;
constexpr size_t kSlack = 64;

struct Workspace {
    bool ready;
    runtime::HeapArray<float> residual32;
    runtime::HeapArray<_Float16> stages[4];
    runtime::HeapArray<_Float16> strips;
    runtime::HeapArray<_Float16> patches;
    runtime::HeapArray<_Float16> attended;
    runtime::HeapArray<_Float16> chunks;
    runtime::HeapArray<_Float16> queries;
    runtime::HeapArray<_Float16> keys;
    runtime::HeapArray<_Float16> values;
    runtime::HeapArray<_Float16> hidden;
    runtime::HeapArray<_Float16> lateral3;
};

runtime::Status prepare_workspace(Workspace * w) {
    if (w->ready) return {};
    bool allocated = runtime::allocate(w->residual32, static_cast<size_t>(kPatchTokens) * 96);
    for (int stage = 0; stage < 4; stage++) {
        allocated &= runtime::allocate(
            w->stages[stage],
            static_cast<size_t>(kStageGrids[stage]) * kStageGrids[stage] * kStageChannels[stage] + kSlack);
    }
    allocated &= runtime::allocate(w->strips, static_cast<size_t>(kStrips) * kHieraPatchStrip + kSlack);
    allocated &= runtime::allocate(w->patches, static_cast<size_t>(kPatchTokens) * 96 + kSlack);
    allocated &= runtime::allocate(w->attended, kAttendedValues);
    allocated &= runtime::allocate(w->chunks, kChunkValues);
    allocated &= runtime::allocate(w->queries, kGlobalQueryValues);
    allocated &= runtime::allocate(w->keys, kGlobalKeyValues);
    allocated &= runtime::allocate(w->values, kGlobalKeyValues);
    allocated &= runtime::allocate(w->hidden, static_cast<size_t>(32 * 32) * 4 * 768);
    allocated &= runtime::allocate(w->lateral3, static_cast<size_t>(32 * 32) * kHidden + kSlack);
    if (!allocated) {
        *w = Workspace{};
        return std::unexpected(runtime::Error::kNoMemory);
    }
    w->ready = true;
    return {};
}

struct StripJob {
    const uint8_t * image;
    const _Float16 * pixel_values;
    _Float16 * strips;
};

constexpr int kRowLead = 16;

void make_strips(void * context, int y, int) {
    const auto * job = static_cast<const StripJob *>(context);
    const uint8_t * row = job->image + static_cast<size_t>(y) * kImageSize * 3;
    alignas(128) _Float16 values[kRowLead + kImageSize * 3 + 64];
    const _Float16 zero = static_cast<_Float16>(0.0f);
    for (int j = 0; j < kRowLead; j++) values[j] = zero;
    for (int j = 0; j < kImageSize * 3; j += 3) {
        values[kRowLead + j] = job->pixel_values[row[j]];
        values[kRowLead + j + 1] = job->pixel_values[256 + row[j + 1]];
        values[kRowLead + j + 2] = job->pixel_values[512 + row[j + 2]];
    }
    const Vector<_Float16> nothing = Vector<_Float16>::zero();
    const vector::Mask first = vector::Mask::first_bytes(kStripValues * 2);
    const vector::Mask second = vector::Mask::first_bytes(64 + kStripValues * 2) & !vector::Mask::first_bytes(64);
    Vector<_Float16> * strips =
        vector::vectors(job->strips + static_cast<size_t>(y) * kHieraPatchGrid * kHieraPatchStrip);
    const _Float16 * start = values + kRowLead - 3 * (kHieraPatchKernel / 2);
    for (int pair = 0; pair < kHieraPatchGrid / 2; pair++) {
        const Vector<_Float16> a = vector::load_unaligned(start + 24 * pair);
        const Vector<_Float16> b = vector::load_unaligned(start + 24 * pair + 12);
        strips[pair] = select(first, a, select(second, rotate_right_bytes(b, 64), nothing));
    }
}

struct EncoderRun {
    schedule::Frame<activations::GeluTable> & frame;
    Workspace & w;
    const float * positions;
    int32_t * statistics;
};

int stage_of(int index) {
    int stage = 0;
    while (kStageEnds[stage] < index) stage++;
    return stage;
}

template <class B, Input kInput>
WindowArguments window_arguments(EncoderRun & run, const LayerWeights & weights, int index) {
    Workspace & w = run.w;
    const int stage = stage_of(index);
    WindowArguments a{};
    a.rows = B::kPools ? w.stages[stage - 1].get() : w.stages[stage].get();
    a.patches = w.patches.get();
    a.positions = run.positions;
    a.residual32 = w.residual32.get();
    a.stage_rows = w.stages[0].get();
    a.gamma = weights.part<float>(block_part::kNorm1Gamma);
    a.beta = weights.part<float>(block_part::kNorm1Beta);
    a.qkv = weights.part<uint8_t>(block_part::kQkv);
    a.shortcut = weights.part<uint8_t>(block_part::kShortcut);
    a.shortcut_rows = w.stages[stage].get();
    a.chunks = w.chunks.get();
    a.attended = w.attended.get();
    return a;
}

constexpr int kFusedUnits = 128;
constexpr int kMlpUnits = 128;

template <class B, Input kInput>
runtime::Status run_attention(EncoderRun & run, const LayerWeights & weights, int index) {
    const WindowArguments a = window_arguments<B, kInput>(run, weights, index);
    if constexpr (B::kWindows >= 1024) {
        constexpr int kWindowsPerUnit = B::kWindows / kFusedUnits;
        return FusedWindowSchedule<B, kInput, kWindowsPerUnit>::run(run.frame, a, kFusedUnits);
    } else {
        const runtime::Status status = WindowQkvSchedule<B, kInput>::run(run.frame, a, B::kWindows);
        if (!status) return status;
        return WindowAttentionSchedule<B>::run(run.frame, a, B::kWindows * B::kHeads);
    }
}

template <class B>
runtime::Status run_global_attention(EncoderRun & run, const LayerWeights & weights, int index) {
    Workspace & w = run.w;
    GlobalArguments a{};
    a.rows = w.stages[stage_of(index)].get();
    a.gamma = weights.part<float>(block_part::kNorm1Gamma);
    a.beta = weights.part<float>(block_part::kNorm1Beta);
    a.qkv = weights.part<uint8_t>(block_part::kQkv);
    a.queries = w.queries.get();
    a.keys = w.keys.get();
    a.values = w.values.get();
    a.attended = w.attended.get();
    runtime::Status status = GlobalQkvSchedule<B>::run(run.frame, a, B::kKeyBlocks);
    runtime::flush_data_cache();
    for (int head = 0; status && head < B::kHeads; head++) {
        a.head = head;
        status = GlobalAttentionSchedule<B>::run(run.frame, a, B::kKeyBlocks);
    }
    return status;
}

template <class B, bool kResidual32>
runtime::Status run_mlp(EncoderRun & run, const LayerWeights & weights, int index) {
    MlpArguments a{};
    a.attended = run.w.attended.get();
    a.x = run.w.stages[stage_of(index)].get();
    a.residual32 = run.w.residual32.get();
    a.gamma = weights.part<float>(block_part::kNorm2Gamma);
    a.beta = weights.part<float>(block_part::kNorm2Beta);
    a.projection = weights.part<uint8_t>(block_part::kOutput);
    a.fc1 = weights.part<uint8_t>(block_part::kFc1);
    a.fc2 = weights.part<uint8_t>(block_part::kFc2);
    a.hidden = run.w.hidden.get();
    if constexpr (B::kOutputChannels == 768) {
        const runtime::Status status = MlpUpSchedule<B>::run(run.frame, a, B::kOutputTokens / 32);
        if (!status) return status;
        return MlpDownSchedule<B>::run(run.frame, a, B::kOutputTokens / 32);
    } else {
        constexpr int kRowBlocks = B::kOutputTokens / 32 / kMlpUnits > 0 ? B::kOutputTokens / 32 / kMlpUnits : 1;
        return MlpSchedule<B, kRowBlocks, kResidual32>::run(run.frame, a, B::kOutputTokens / 32 / kRowBlocks);
    }
}

template <class B, Input kInput>
runtime::Status run_block(EncoderRun & run, const LayerWeights & weights, int index) {
    runtime::StageTimer timer(run.statistics);
    runtime::Status status;
    if constexpr (B::kWindow == 0) {
        status = run_global_attention<B>(run, weights, index);
    } else {
        status = run_attention<B, kInput>(run, weights, index);
    }
    if (!status) return status;
    timer.lap(block_stat::kAttentionMicroseconds);
    status = run_mlp<B, kInput == Input::kPatches>(run, weights, index);
    if (!status) return status;
    timer.lap(block_stat::kFc1Microseconds);
    return {};
}

runtime::Status run_blocks(EncoderRun & run, const LayerWeights * blocks) {
    runtime::Status status = run_block<Block0, Input::kPatches>(run, blocks[0], 0);
    if (status) status = run_block<Block1, Input::kResidual32>(run, blocks[1], 1);
    if (status) status = run_block<Block2, Input::kRows>(run, blocks[2], 2);
    if (status) status = run_block<Block3, Input::kRows>(run, blocks[3], 3);
    for (int b = 4; status && b < 14; b++) {
        status = b == 7 || b == 10 || b == 13 ? run_block<Block7, Input::kRows>(run, blocks[b], b)
                                              : run_block<Block4, Input::kRows>(run, blocks[b], b);
    }
    if (status) status = run_block<Block14, Input::kRows>(run, blocks[14], 14);
    if (status) status = run_block<Block15, Input::kRows>(run, blocks[15], 15);
    return status;
}

runtime::Status run_neck(EncoderRun & run, const LayerWeights & encoder, FrameFeatures & features) {
    Workspace & w = run.w;
    const auto stream = [&](int part) { return encoder.part<uint8_t>(part); };
    RowsArguments a{};
    a.input = w.stages[0].get();
    a.weights = stream(encoder_part::kFeatS0);
    a.output = features.feat_s0.get();
    runtime::Status status = RowsSchedule<96, kFeatS0Channels, 16>::run(run.frame, a, kPatchTokens / 512);
    if (status) {
        a.input = w.stages[1].get();
        a.weights = stream(encoder_part::kFeatS1);
        a.output = features.feat_s1.get();
        status = RowsSchedule<192, kFeatS1Channels, 4>::run(run.frame, a, 128 * 128 / 128);
    }
    if (status) {
        a.input = w.stages[3].get();
        a.weights = stream(encoder_part::kLateral3);
        a.output = w.lateral3.get();
        status = RowsSchedule<768, kHidden, 1>::run(run.frame, a, 32 * 32 / 32);
    }
    if (status) {
        a.input = w.stages[2].get();
        a.weights = stream(encoder_part::kLateral2);
        a.output = features.embedding_f16.get();
        a.output32 = features.embedding.get();
        a.lateral = w.lateral3.get();
        status = RowsSchedule<384, kHidden, 1, GatherRows<RowsArguments, RowsLayout, 384, 1>,
                              WriteTopDown<RowsArguments, RowsLayout>>::run(run.frame, a, kTokens / 32);
    }
    return status;
}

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
    CallGuard * guard = session.state<CallGuard>();
    if (guard == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    const runtime::ExclusiveUse use(guard->in_use);
    if (!use.taken()) return std::unexpected(runtime::Error::kBadParameter);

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
    Workspace * w = session.state<Workspace>();
    FrameFeatures * features = frame_features(session);
    if (w == nullptr || features == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    features->valid = false;
    runtime::Status status = prepare_workspace(w);
    if (status) status = allocate_features(features);
    schedule::Frame<activations::GeluTable> frame(session);
    if (status) status = frame.status();
    if (status) vector::place_gelu_table(frame.get<activations::GeluTable>());
    timer.lap(encoder_stat::kWorkspaceMicroseconds);
    if (!status) return status;

    EncoderRun run{frame, *w, encoder->part<float>(encoder_part::kPositions), arguments.statistics};

    runtime::invalidate_host_input(arguments.image, static_cast<size_t>(kImageSize) * kImageSize * 3);
    StripJob strip_job{arguments.image, encoder->part<_Float16>(encoder_part::kPixelValues), w->strips.get()};
    status = runtime::parallel_for(session, runtime::kHvxThreads, kImageSize, make_strips, &strip_job);
    if (status) {
        RowsArguments stem{};
        stem.input = w->strips.get();
        stem.weights = encoder->part<uint8_t>(encoder_part::kPatchEmbedding);
        stem.output = w->patches.get();
        status = RowsSchedule<kHieraPatchKernel * kHieraPatchStrip, 96, 16,
                              GatherStrips<RowsArguments, RowsLayout, 16>>::run(run.frame, stem, kPatchTokens / 512);
    }
    if (!status) return status;
    timer.lap(encoder_stat::kPatchEmbeddingMicroseconds);

    status = run_blocks(run, blocks);
    if (!status) return status;

    runtime::StageTimer neck_timer(arguments.statistics);
    status = run_neck(run, *encoder, *features);
    if (!status) return status;
    neck_timer.lap(encoder_stat::kNeckMicroseconds);

    if (arguments.embedding != nullptr) {
        status = runtime::copy_memory(session, arguments.embedding, features->embedding.get(),
                                      static_cast<size_t>(kTokens) * kHidden * sizeof(float));
        if (status) {
            status = runtime::copy_memory(session, arguments.feat_s0, features->feat_s0.get(),
                                          static_cast<size_t>(kPatchTokens) * kFeatS0Channels * 2);
        }
        if (status) {
            status = runtime::copy_memory(session, arguments.feat_s1, features->feat_s1.get(),
                                          static_cast<size_t>(128 * 128) * kFeatS1Channels * 2);
        }
        if (!status) return status;
    }
    features->valid = true;
    call_timer.lap(encoder_stat::kTotalMicroseconds);
    return {};
}

}
