#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/sam2/rows.h"
#include "dsp/models/sam2/sam2.h"
#include "dsp/models/sam2/state.h"
#include "dsp/operators/gelu_table.h"
#include "dsp/primitives/activations.h"
#include "dsp/primitives/attention/scores.h"
#include "dsp/primitives/attention/softmax.h"
#include "dsp/primitives/attention/values.h"
#include "dsp/primitives/gemm_fp16.h"
#include "dsp/runtime/cache.h"
#include "dsp/runtime/heap.h"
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
namespace encoder_part = protocol::sam2::image_encoder_part;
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
    static constexpr int kStoredQueryChunk = kQueryBlocks * kHeadTiles;
    static constexpr int kKeyChunk = kKeyBlocks * kHeadTiles;
    static constexpr int kStoredChunk = kStoredQueryChunk + 2 * kKeyChunk;
    static constexpr int kInputChunk = kQueryChunk + kKeyChunk;
    static constexpr int kScoreChunk = kQueryBlocks * kKeyBlocks;
    static constexpr int kProbabilityChunk = kQueryBlocks * (kKeyBlocks + 1);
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

struct WindowBlockValues {
    const float * positions;
    const float * gamma;
    const float * beta;
    const uint8_t * qkv;
    const uint8_t * shortcut;
};

template <class... Edges>
using Window = schedule::Placed<WindowBlockValues, Edges...>;

struct WindowRows {
    using Element = _Float16;
};

struct WindowPatches {
    using Element = _Float16;
};

struct WindowResidual {
    using Element = float;
};

struct WindowStageRows {
    using Element = _Float16;
};

struct WindowShortcut {
    using Element = _Float16;
};

struct StoredChunks {
    using Element = _Float16;
};

struct WindowAttended {
    using Element = _Float16;
};

template <Input kInput, bool kPools, class... Edges>
struct WindowUsesOf;
template <class... Edges>
struct WindowUsesOf<Input::kRows, false, Edges...> {
    using Type = Window<Reads<WindowRows>, Edges...>;
};
template <class... Edges>
struct WindowUsesOf<Input::kRows, true, Edges...> {
    using Type = Window<Reads<WindowRows>, Writes<WindowShortcut>, Edges...>;
};
template <class... Edges>
struct WindowUsesOf<Input::kPatches, false, Edges...> {
    using Type = Window<Reads<WindowPatches>, Writes<WindowResidual>, Edges...>;
};
template <class... Edges>
struct WindowUsesOf<Input::kResidual32, true, Edges...> {
    using Type = Window<Reads<WindowResidual>, Writes<WindowStageRows>, Writes<WindowShortcut>, Edges...>;
};

template <class B, Input kInput, class... Edges>
using WindowUses = typename WindowUsesOf<kInput, B::kPools, Edges...>::Type;

template <class A>
struct WindowLayout {
    static const _Float16 * rows(const A & a) { return a.template read<WindowRows>(); }
    static const _Float16 * patches(const A & a) { return a.template read<WindowPatches>(); }
    static const float * positions(const A & a) { return a.positions; }
    static float * residual32(const A & a) { return values_of<WindowResidual>(a); }
    static _Float16 * stage_rows(const A & a) { return a.template write<WindowStageRows>(); }
    static const float * gamma(const A & a) { return a.gamma; }
    static const float * beta(const A & a) { return a.beta; }
    static _Float16 * shortcut_rows(const A & a) { return a.template write<WindowShortcut>(); }
    static _Float16 * chunks(const A & a) {
        if constexpr (Using<A, StoredChunks>) {
            return values_of<StoredChunks>(a);
        } else {
            return nullptr;
        }
    }
    static _Float16 * attended(const A & a) { return a.template write<WindowAttended>(); }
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
struct ValueChunks : fp16::Buffer<kChunks * B::kKeyChunk> {};
template <class B, int kChunks>
struct ScoreChunks : fp16::Buffer<kChunks * B::kScoreChunk> {};
template <class B, int kChunks>
struct ProbabilityChunks : fp16::Buffer<kChunks * B::kProbabilityChunk> {};
template <class B, int kChunks>
struct OutputChunks : fp16::Buffer<kChunks * B::kOutputChunk> {};

template <class B, int kWindowsPerUnit>
struct QkvWeights : gemm_fp16::Weights<B::kInputTiles, 3 * B::kOutputTiles> {
    static const uint8_t * source(const WindowBlockValues & a) { return a.qkv; }
};
template <class B, int kWindowsPerUnit>
struct ShortcutWeights : gemm_fp16::Weights<B::kInputTiles, B::kOutputTiles> {
    static const uint8_t * source(const WindowBlockValues & a) { return a.shortcut; }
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

template <class B, bool kSplit>
inline void arrange_window(const Vector<_Float16> * qkv, Vector<_Float16> * chunks, Vector<_Float16> * value_chunks) {
    constexpr int kRowTiles = 3 * B::kOutputTiles;
    constexpr int kQueryStride = kSplit ? kHeadTiles : kHeadTiles + 1;
    constexpr int kHeadChunk = kSplit ? B::kStoredChunk : B::kInputChunk;
    constexpr int kQueryOffset = kSplit ? B::kStoredQueryChunk : B::kQueryChunk;
    for (int head = 0; head < B::kHeads; head++) {
        Vector<_Float16> * chunk = chunks + static_cast<size_t>(head) * kHeadChunk * kVectors;
        Vector<_Float16> * keys = chunk + static_cast<size_t>(kQueryOffset) * kVectors;
        Vector<_Float16> * values = kSplit ? keys + static_cast<size_t>(B::kKeyChunk) * kVectors
                                           : value_chunks + static_cast<size_t>(head) * B::kKeyChunk * kVectors;
        const int q = head * kHeadTiles;
        const int k = B::kOutputTiles + head * kHeadTiles;
        const int v = 2 * B::kOutputTiles + head * kHeadTiles;

        for (int block = 0; block < B::kQueryBlocks; block++) {
            Vector<_Float16> * queries = chunk + static_cast<size_t>(block) * kQueryStride * kVectors;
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
            if constexpr (!kSplit) {
                tile::attention::write_score_block(queries + kHeadTiles * kVectors, kHeadDimensions);
            }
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

    static void arrange(const A & a, schedule::Unit unit, const Vector<_Float16> * qkv,
                        const Vector<_Float16> * shortcut, Vector<_Float16> * chunks, Vector<_Float16> * value_chunks) {
        for (int w = 0; w < kWindowsPerUnit; w++) {
            const int window = unit.index * kWindowsPerUnit + w;
            const Vector<_Float16> * window_qkv =
                qkv + static_cast<size_t>(w) * B::kKeyBlocks * 3 * B::kOutputTiles * kVectors;
            Vector<_Float16> * window_chunks =
                kSplit ? vector::vectors(L::chunks(a)) +
                             static_cast<size_t>(window) * B::kHeads * B::kStoredChunk * kVectors
                       : chunks + static_cast<size_t>(w) * B::kHeads * B::kInputChunk * kVectors;
            Vector<_Float16> * window_values =
                kSplit ? nullptr : value_chunks + static_cast<size_t>(w) * B::kHeads * B::kKeyChunk * kVectors;
            arrange_window<B, kSplit>(window_qkv, window_chunks, window_values);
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
                    schedule::Out<InputChunks<B, kWindowsPerUnit * B::kHeads>> chunks,
                    schedule::Out<ValueChunks<B, kWindowsPerUnit * B::kHeads>> values) {
        ArrangeInPlace::arrange(a, unit, qkv.data, nullptr, chunks.data, values.data);
    }
};

template <class A, ChunkLayout<A> L, class B, int kWindowsPerUnit>
    requires ShortcutLayout<L, A>
struct ArrangePooledInPlace : ArrangeWindows<A, L, B, kWindowsPerUnit, false> {
    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles<B, kWindowsPerUnit>> qkv,
                    schedule::In<ShortcutTiles<B, kWindowsPerUnit>> shortcut,
                    schedule::Out<InputChunks<B, kWindowsPerUnit * B::kHeads>> chunks,
                    schedule::Out<ValueChunks<B, kWindowsPerUnit * B::kHeads>> values) {
        ArrangePooledInPlace::arrange(a, unit, qkv.data, shortcut.data, chunks.data, values.data);
    }
};

template <class A, ChunkLayout<A> L, class B>
struct ArrangeToMemory : ArrangeWindows<A, L, B, 1, true> {
    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles<B, 1>> qkv) {
        ArrangeToMemory::arrange(a, unit, qkv.data, nullptr, nullptr, nullptr);
    }
};

template <class A, ChunkLayout<A> L, class B>
    requires ShortcutLayout<L, A>
struct ArrangePooledToMemory : ArrangeWindows<A, L, B, 1, true> {
    static void run(const A & a, schedule::Unit unit, schedule::In<QkvTiles<B, 1>> qkv,
                    schedule::In<ShortcutTiles<B, 1>> shortcut) {
        ArrangePooledToMemory::arrange(a, unit, qkv.data, shortcut.data, nullptr, nullptr);
    }
};

template <class A, ChunkLayout<A> L, class B>
struct LoadChunk {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const A & a, schedule::Unit unit, schedule::Out<InputChunks<B, 1>> chunk,
                    schedule::Out<ValueChunks<B, 1>> values) {
        const Vector<_Float16> * source =
            vector::vectors(L::chunks(a)) + static_cast<size_t>(unit.index) * B::kStoredChunk * kVectors;
        for (int block = 0; block < B::kQueryBlocks; block++) {
            const Vector<_Float16> * q_in = source + static_cast<size_t>(block) * kHeadTiles * kVectors;
            Vector<_Float16> * q_out = chunk.data + static_cast<size_t>(block) * (kHeadTiles + 1) * kVectors;
            for (int i = 0; i < kHeadTiles * kVectors; i++) q_out[i] = q_in[i];
            tile::attention::write_score_block(q_out + kHeadTiles * kVectors, kHeadDimensions);
        }
        const Vector<_Float16> * k_in = source + static_cast<size_t>(B::kStoredQueryChunk) * kVectors;
        Vector<_Float16> * k_out = chunk.data + static_cast<size_t>(B::kQueryChunk) * kVectors;
        for (int i = 0; i < B::kKeyChunk * kVectors; i++) k_out[i] = k_in[i];
        const Vector<_Float16> * v_in = k_in + static_cast<size_t>(B::kKeyChunk) * kVectors;
        for (int i = 0; i < B::kKeyChunk * kVectors; i++) values.data[i] = v_in[i];
    }
};

template <class B, int kChunks>
struct WindowScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<InputChunks<B, kChunks>> inputs, schedule::Out<ScoreChunks<B, kChunks>> scores) {
        tile::clear_fp16_accumulator();
        for (int chunk = 0; chunk < kChunks; chunk++) {
            const Vector<_Float16> * in = inputs.data + static_cast<size_t>(chunk) * B::kInputChunk * kVectors;
            const Vector<_Float16> * keys = in + static_cast<size_t>(B::kQueryChunk) * kVectors;
            Vector<_Float16> * out = scores.data + static_cast<size_t>(chunk) * B::kScoreChunk * kVectors;
            for (int block = 0; block < B::kQueryBlocks; block++) {
                tile::attention::multiply_keys(keys, in + static_cast<size_t>(block) * (kHeadTiles + 1) * kVectors,
                                               kHeadTiles, B::kKeyBlocks,
                                               out + static_cast<size_t>(block) * B::kKeyBlocks * kVectors);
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
        }
    }
};

template <class B, int kChunks>
struct WindowValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(schedule::In<ProbabilityChunks<B, kChunks>> probabilities,
                    schedule::In<ValueChunks<B, kChunks>> values_in, schedule::Out<OutputChunks<B, kChunks>> outputs) {
        tile::clear_fp16_accumulator();
        for (int chunk = 0; chunk < kChunks; chunk++) {
            const Vector<_Float16> * in =
                probabilities.data + static_cast<size_t>(chunk) * B::kProbabilityChunk * kVectors;
            const Vector<_Float16> * values = values_in.data + static_cast<size_t>(chunk) * B::kKeyChunk * kVectors;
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
    static int units(const WindowBlockValues &) { return kFusedUnits; }
};

template <class B>
struct WindowUnits {
    static int units(const WindowBlockValues &) { return B::kWindows; }
};

template <class B>
struct WindowHeadUnits {
    static int units(const WindowBlockValues &) { return B::kWindows * B::kHeads; }
};

template <class B, Input kInput, int kWindowsPerUnit, class A = WindowUses<B, kInput, Writes<WindowAttended>>>
using FusedWindowSchedule = schedule::Pipeline<
    A,
    schedule::Chain<
        schedule::Stage<WindowNorm<A, WindowLayout<A>, B, kInput, kWindowsPerUnit>, schedule::OnWorkers<0>,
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
        schedule::Stage<std::conditional_t<B::kPools, ArrangePooledInPlace<A, WindowLayout<A>, B, kWindowsPerUnit>,
                                           ArrangeInPlace<A, WindowLayout<A>, B, kWindowsPerUnit>>,
                        schedule::OnWorkers<1>, schedule::Ring<2>>,
        schedule::Stage<WindowScores<B, kWindowsPerUnit * B::kHeads>, schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<WindowSoftmax<B, kWindowsPerUnit * B::kHeads>, schedule::OnWorkers<2>, schedule::Ring<2>>,
        schedule::Stage<WindowValues<B, kWindowsPerUnit * B::kHeads>, schedule::OnDriver<2>, schedule::Ring<2>>,
        schedule::Stage<WriteAttended<A, WindowLayout<A>, B, kWindowsPerUnit * B::kHeads, false>,
                        schedule::OnWorkers<3>>>,
    FusedUnits>;

template <class B, Input kInput, class A = WindowUses<B, kInput, Writes<StoredChunks>>>
using WindowQkvSchedule = schedule::Pipeline<
    A,
    schedule::Chain<
        schedule::Stage<WindowNorm<A, WindowLayout<A>, B, kInput, 1>, schedule::OnWorkers<0>, schedule::Ring<2>>,
        std::conditional_t<
            B::kPools,
            schedule::Stage<
                schedule::Fuse<
                    gemm_fp16::Multiply<NormTiles<B, 1>, QkvWeights<B, 1>, QkvTiles<B, 1>, B::kKeyBlocks>,
                    gemm_fp16::Multiply<NormTiles<B, 1>, ShortcutWeights<B, 1>, ShortcutTiles<B, 1>, B::kKeyBlocks>>,
                schedule::OnDriver<0>, schedule::Ring<2>>,
            schedule::Stage<gemm_fp16::Multiply<NormTiles<B, 1>, QkvWeights<B, 1>, QkvTiles<B, 1>, B::kKeyBlocks>,
                            schedule::OnDriver<0>, schedule::Ring<2>>>,
        schedule::Stage<std::conditional_t<B::kPools, ArrangePooledToMemory<A, WindowLayout<A>, B>,
                                           ArrangeToMemory<A, WindowLayout<A>, B>>,
                        schedule::OnWorkers<1>>>,
    WindowUnits<B>>;

using ChunkAttentionUses = Window<Reads<StoredChunks>, Writes<WindowAttended>>;

template <class B>
using WindowAttentionSchedule = schedule::Pipeline<
    ChunkAttentionUses,
    schedule::Chain<schedule::Stage<LoadChunk<ChunkAttentionUses, WindowLayout<ChunkAttentionUses>, B>,
                                    schedule::OnWorkers<0>, schedule::Ring<3>>,
                    schedule::Stage<WindowScores<B, 1>, schedule::OnDriver<0>, schedule::Ring<3>>,
                    schedule::Stage<WindowSoftmax<B, 1>, schedule::OnWorkers<1>, schedule::Ring<3>>,
                    schedule::Stage<WindowValues<B, 1>, schedule::OnDriver<1>, schedule::Ring<3>>,
                    schedule::Stage<WriteAttended<ChunkAttentionUses, WindowLayout<ChunkAttentionUses>, B, 1, true>,
                                    schedule::OnWorkers<2>>>,
    WindowHeadUnits<B>>;

struct GlobalValues {
    const float * gamma;
    const float * beta;
    const uint8_t * qkv;
    int head;
};

template <class... Edges>
using Global = schedule::Placed<GlobalValues, Edges...>;

struct GlobalRows {
    using Element = _Float16;
};

struct GlobalHeadQueries {
    using Element = _Float16;
};

struct GlobalHeadKeys {
    using Element = _Float16;
};

struct GlobalHeadValues {
    using Element = _Float16;
};

struct GlobalAttended {
    using Element = _Float16;
};

using GlobalQkvUses =
    Global<Reads<GlobalRows>, Writes<GlobalHeadQueries>, Writes<GlobalHeadKeys>, Writes<GlobalHeadValues>>;
using GlobalAttentionUses = Global<Reads<GlobalHeadQueries>, Updates<GlobalAttended>>;

struct GlobalTiles {};

struct GlobalKeySource {
    using Element = _Float16;
};

struct GlobalValueSource {
    using Element = _Float16;
};

template <class B>
struct GlobalKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = schedule::Placed<GlobalTiles, Reads<GlobalKeySource>, Reads<GlobalValueSource>>;
    static constexpr int kSlots = 2;
    static constexpr size_t kHeadBytes = static_cast<size_t>(B::kKeyBlocks) * kHeadTiles * fp16::kBytes;
    static constexpr size_t kSlotBytes = 2 * kHeadBytes;
    static int transfers(const Source &, int) { return 2; }
    static schedule::Transfer transfer(const Source & s, int head, int part) {
        const uint32_t bytes = static_cast<uint32_t>(kHeadBytes);
        return {static_cast<size_t>(part) * bytes,
                (part == 0 ? s.read<GlobalKeySource>() : s.read<GlobalValueSource>()) +
                    static_cast<size_t>(head) * B::kKeyBlocks * kHeadTiles * 1024,
                bytes,
                1,
                bytes,
                bytes};
    }
    static int segment(const GlobalValues & a, int) { return a.head; }
};

template <class B>
struct GlobalShape {
    static constexpr int kDTiles = kHeadTiles;
    struct Queries : fp16::Buffer<kHeadTiles + 1> {};
    struct Scores : fp16::Buffer<B::kKeyBlocks> {};
    struct Probabilities : fp16::Buffer<B::kKeyBlocks + 1> {};
    struct Outputs : fp16::Buffer<kHeadTiles> {};
    using KeyValues = GlobalKeyValues<B>;
};

template <class B, class A>
struct GlobalLayout : GlobalShape<B> {
    static attention::KeyRange keys(const A &, int) { return {B::kKeyBlocks, B::kWindowTokens, 0, 0}; }
    static size_t value_offset(const A &) { return static_cast<size_t>(B::kKeyBlocks) * kHeadTiles * kVectors; }
    static int value_stride(const A &) { return B::kKeyBlocks; }
    static const _Float16 * rows(const A & a) { return a.template read<GlobalRows>(); }
    static const float * gamma(const A & a) { return a.gamma; }
    static const float * beta(const A & a) { return a.beta; }
    static _Float16 * queries(const A & a) { return values_of<GlobalHeadQueries>(a); }
    static _Float16 * keys(const A & a) { return a.template write<GlobalHeadKeys>(); }
    static _Float16 * values(const A & a) { return a.template write<GlobalHeadValues>(); }
    static _Float16 * attended(const A & a) { return a.template write<GlobalAttended>(); }
    static int head(const A & a) { return a.head; }
};

template <class B>
struct GlobalNormTiles : fp16::Buffer<B::kInputTiles> {};
template <class B>
struct GlobalQkvTiles : fp16::Buffer<3 * B::kOutputTiles> {};
template <class B>
struct GlobalQkvWeights : gemm_fp16::Weights<B::kInputTiles, 3 * B::kOutputTiles> {
    static const uint8_t * source(const GlobalValues & a) { return a.qkv; }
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
            Vector<_Float16> * queries =
                vector::vectors(L::queries(a)) + (static_cast<size_t>(head) * kBlocks + block) * kHeadTiles * kVectors;
            fp16::transpose_tile_pair(q, q + kVectors, queries, queries + kVectors);
            fp16::transpose_tile(q + 2 * kVectors, queries + 2 * kVectors);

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
    static int units(const GlobalValues &) { return B::kKeyBlocks; }
};

template <class B>
using GlobalQkvSchedule = schedule::Pipeline<
    GlobalQkvUses,
    schedule::Chain<
        schedule::Stage<GlobalNorm<GlobalQkvUses, GlobalLayout<B, GlobalQkvUses>, B>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<GlobalNormTiles<B>, GlobalQkvWeights<B>, GlobalQkvTiles<B>>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<GlobalArrange<GlobalQkvUses, GlobalLayout<B, GlobalQkvUses>, B>, schedule::OnWorkers<1>>>,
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
            (static_cast<size_t>(L::head(a)) * B::kKeyBlocks + unit.index) * kHeadTiles * kVectors;
        for (int i = 0; i < kHeadTiles * kVectors; i++) queries.data[i] = source[i];
        tile::attention::write_score_block(queries.data + kHeadTiles * kVectors, kHeadDimensions);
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

template <class B, class A = GlobalAttentionUses>
using GlobalAttentionSchedule = schedule::Pipeline<
    A,
    schedule::Chain<
        schedule::Stage<GlobalQueries<A, GlobalLayout<B, A>, B>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<attention::StreamedScores<A, GlobalLayout<B, A>>, schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<attention::Softmax<A, GlobalLayout<B, A>>, schedule::OnWorkers<1>, schedule::Ring<3>>,
        schedule::Stage<attention::StreamedValues<A, GlobalLayout<B, A>>, schedule::OnDriver<1>, schedule::Ring<3>>,
        schedule::Stage<GlobalWrite<A, GlobalLayout<B, A>, B>, schedule::OnWorkers<2>>>,
    KeyBlockUnits<B>>;

struct MlpValues {
    const float * gamma;
    const float * beta;
    const uint8_t * projection;
    const uint8_t * fc1;
    const uint8_t * fc2;
};

template <class... Edges>
using Mlp = schedule::Placed<MlpValues, Edges...>;

struct MlpAttended {
    using Element = _Float16;
};

struct MlpRows {
    using Element = _Float16;
};

struct MlpResidual {
    using Element = float;
};

struct MlpHidden {
    using Element = _Float16;
};

template <bool kResidual32>
using MlpUses = std::conditional_t<kResidual32, Mlp<Reads<MlpAttended>, Updates<MlpResidual>>,
                                   Mlp<Reads<MlpAttended>, Updates<MlpRows>>>;
using MlpUpUses = Mlp<Reads<MlpAttended>, Updates<MlpRows>, Writes<MlpHidden>>;
using MlpDownUses = Mlp<Reads<MlpHidden>, Updates<MlpRows>>;

template <class A>
struct MlpLayout {
    static const _Float16 * attended(const A & a) { return a.template read<MlpAttended>(); }
    static _Float16 * x(const A & a) { return a.template write<MlpRows>(); }
    static float * residual32(const A & a) { return a.template write<MlpResidual>(); }
    static const float * gamma(const A & a) { return a.gamma; }
    static const float * beta(const A & a) { return a.beta; }
    static _Float16 * hidden(const A & a) { return values_of<MlpHidden>(a); }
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
    static const uint8_t * source(const MlpValues & a) { return a.projection; }
};
template <class B, int kRowBlocks>
struct Fc1Weights : gemm_fp16::Weights<B::kOutputTiles, 4 * B::kOutputTiles> {
    static const uint8_t * source(const MlpValues & a) { return a.fc1; }
};
template <class B, int kRowBlocks>
struct Fc2Weights : gemm_fp16::Weights<4 * B::kOutputTiles, B::kOutputTiles> {
    static const uint8_t * source(const MlpValues & a) { return a.fc2; }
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
    static int units(const MlpValues &) { return B::kOutputTokens / 32 / kRowBlocks; }
};

template <class B>
constexpr int kMlpRowBlocks = B::kOutputTokens / 32 / kMlpUnits > 0 ? B::kOutputTokens / 32 / kMlpUnits : 1;

template <class B, int kRowBlocks, bool kResidual32, class A = MlpUses<kResidual32>>
using MlpSchedule = schedule::Pipeline<
    A,
    schedule::Chain<
        schedule::Stage<GatherAttended<A, MlpLayout<A>, B, kRowBlocks>, schedule::OnWorkers<0>, schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<ProjectionInput<B, kRowBlocks>, ProjectionWeights<B, kRowBlocks>,
                                            ProjectionOutput<B, kRowBlocks>, kRowBlocks>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<ResidualNorm<A, MlpLayout<A>, B, kRowBlocks, kResidual32>, schedule::OnWorkers<1>,
                        schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<Norm2Tiles<B, kRowBlocks>, Fc1Weights<B, kRowBlocks>,
                                            HiddenTiles<B, kRowBlocks>, kRowBlocks>,
                        schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<activations::Gelu<HiddenTiles<B, kRowBlocks>, ActivatedTiles<B, kRowBlocks>>,
                        schedule::OnWorkers<2>, schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<ActivatedTiles<B, kRowBlocks>, Fc2Weights<B, kRowBlocks>,
                                            Fc2Output<B, kRowBlocks>, kRowBlocks>,
                        schedule::OnDriver<2>, schedule::Ring<3>>,
        schedule::Stage<Residual<A, MlpLayout<A>, B, kRowBlocks, kResidual32>, schedule::OnWorkers<3>>>,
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
    MlpUpUses,
    schedule::Chain<
        schedule::Stage<GatherAttended<MlpUpUses, MlpLayout<MlpUpUses>, B, 1>, schedule::OnWorkers<0>,
                        schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<ProjectionInput<B, 1>, ProjectionWeights<B, 1>, ProjectionOutput<B, 1>, 1>,
                        schedule::OnDriver<0>, schedule::Ring<2>>,
        schedule::Stage<ResidualNorm<MlpUpUses, MlpLayout<MlpUpUses>, B, 1, false>, schedule::OnWorkers<1>,
                        schedule::Ring<2>>,
        schedule::Stage<gemm_fp16::Multiply<Norm2Tiles<B, 1>, Fc1Weights<B, 1>, HiddenTiles<B, 1>, 1>,
                        schedule::OnDriver<1>, schedule::Ring<2>>,
        schedule::Stage<activations::Gelu<HiddenTiles<B, 1>, ActivatedTiles<B, 1>>, schedule::OnWorkers<2>,
                        schedule::Ring<2>>,
        schedule::Stage<WriteActivated<MlpUpUses, MlpLayout<MlpUpUses>, B>, schedule::OnWorkers<3>>>,
    MlpUnits<B, 1>>;

template <class B>
using MlpDownSchedule = schedule::Pipeline<
    MlpDownUses,
    schedule::Chain<
        schedule::Stage<GatherHidden<MlpDownUses, MlpLayout<MlpDownUses>, B>, schedule::OnWorkers<0>,
                        schedule::Ring<3>>,
        schedule::Stage<gemm_fp16::Multiply<ActivatedTiles<B, 1>, Fc2Weights<B, 1>, Fc2Output<B, 1>, 1>,
                        schedule::OnDriver<0>, schedule::Ring<3>>,
        schedule::Stage<Residual<MlpDownUses, MlpLayout<MlpDownUses>, B, 1, false>, schedule::OnWorkers<1>>>,
    MlpUnits<B, 1>>;

struct RowsValues {
    const uint8_t * weights;
};

struct RowsLateral {
    using Element = _Float16;
};

struct RowsOutput32 {
    using Element = float;
};

using RowsUses = schedule::Placed<RowsValues, Reads<RowInput>, Writes<RowOutput>>;
using TopDownUses =
    schedule::Placed<RowsValues, Reads<RowInput>, Reads<RowsLateral>, Writes<RowOutput>, Writes<RowsOutput32>>;

template <class A>
struct RowsLayout : RowLayout<A> {
    static float * output32(const A & a) { return a.template write<RowsOutput32>(); }
    static const _Float16 * lateral(const A & a) { return a.template read<RowsLateral>(); }
};

template <int kChannels, int kRowBlocks>
struct InputTiles : fp16::Buffer<kRowBlocks * kChannels / 32> {};
template <int kChannels, int kRowBlocks>
struct OutputTiles : fp16::Buffer<kRowBlocks * kChannels / 32> {};
template <int kInputChannels, int kOutputChannels, int kRowBlocks>
struct RowWeights : gemm_fp16::Weights<kInputChannels / 32, kOutputChannels / 32> {
    static const uint8_t * source(const RowsValues & a) { return a.weights; }
};

template <class A, RowInputLayout<A> L, int kRowBlocks>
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
concept TopDownLayout = RowOutputLayout<L, A> && requires(const A & a) {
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
    static int units(const RowsValues &) { return kRows / 32 / kRowBlocks; }
};

template <
    int kInputChannels, int kOutputChannels, int kRowBlocks, int kRows, class A = RowsUses,
    class Gather = GatherRows<A, RowsLayout<A>, InputTiles<kInputChannels, kRowBlocks>, kInputChannels, kRowBlocks>,
    class Write = WriteRows<A, RowsLayout<A>, OutputTiles<kOutputChannels, kRowBlocks>, kOutputChannels, kRowBlocks>>
using RowsSchedule =
    RowProjectionSchedule<A, Gather, InputTiles<kInputChannels, kRowBlocks>,
                          RowWeights<kInputChannels, kOutputChannels, kRowBlocks>,
                          OutputTiles<kOutputChannels, kRowBlocks>, Write, RowUnits<kRows, kRowBlocks>, kRowBlocks>;

constexpr int kStageEnds[4] = {0, 2, 13, 15};
constexpr int kStageGrids[4] = {256, 128, 64, 32};
constexpr int kStageChannels[4] = {96, 192, 384, 768};
constexpr size_t kAttendedValues = static_cast<size_t>(kPatchTokens) * kHeadStride;
constexpr size_t kChunkValues = static_cast<size_t>(Block14::kWindows) * Block14::kHeads * Block14::kStoredChunk * 1024;
static_assert(kChunkValues >= static_cast<size_t>(Block4::kWindows) * Block4::kHeads * Block4::kStoredChunk * 1024 &&
              kChunkValues >= static_cast<size_t>(Block15::kWindows) * Block15::kHeads * Block15::kStoredChunk * 1024);
constexpr size_t kGlobalKeyValues = static_cast<size_t>(Block7::kHeads) * Block7::kKeyBlocks * kHeadTiles * 1024;
constexpr size_t kGlobalQueryValues = kGlobalKeyValues;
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

struct EncoderValues {
    const LayerWeights * blocks;
    LayerWeights encoder;
    const uint8_t * image;
    FrameFeatures * features;
    float * embedding;
    _Float16 * feat_s0;
    _Float16 * feat_s1;
};

struct EncoderLayout {
    static constexpr EncoderValues planned() { return {}; }
};

template <class... Edges>
using Encoder = schedule::Placed<EncoderValues, Edges...>;

struct Image {
    using Element = uint8_t;
    static const uint8_t * address(const EncoderValues & a) { return a.image; }
};

struct Embedding {
    using Element = float;
    static float * address(const EncoderValues & a) { return a.features->embedding.get(); }
};

struct EmbeddingHalves {
    using Element = _Float16;
    static _Float16 * address(const EncoderValues & a) { return a.features->embedding_f16.get(); }
};

struct FeatS0 {
    using Element = _Float16;
    static _Float16 * address(const EncoderValues & a) { return a.features->feat_s0.get(); }
};

struct FeatS1 {
    using Element = _Float16;
    static _Float16 * address(const EncoderValues & a) { return a.features->feat_s1.get(); }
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

struct HeadKeys : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kGlobalKeyValues;
};

struct HeadValues : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t kCount = kGlobalKeyValues;
};

struct ActivatedRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(Block14::kOutputTokens) * 4 * Block14::kOutputChannels;
};

struct LateralRows : schedule::Tensor<_Float16> {
    static constexpr size_t kCount = static_cast<size_t>(Block15::kOutputTokens) * kHidden + kSlack;
};

struct ImageArrival {
    static void run(const EncoderValues & a) {
        runtime::invalidate_host_input(a.image, static_cast<size_t>(kImageSize) * kImageSize * 3);
    }
};

using StripUses = Encoder<Reads<Image>, Writes<ImageStrips>>;

struct StripRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const StripUses & a, schedule::Unit unit) {
        const int y = unit.index;
        const uint8_t * row = a.read<Image>() + static_cast<size_t>(y) * kImageSize * 3;
        const _Float16 * pixel_values = a.encoder.part<_Float16>(encoder_part::kPixelValues);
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
            vector::vectors(a.write<ImageStrips>() + static_cast<size_t>(y) * kHieraPatchGrid * kHieraPatchStrip);
        const _Float16 * start = values + kRowLead - 3 * (kHieraPatchKernel / 2);
        for (int pair = 0; pair < kHieraPatchGrid / 2; pair++) {
            const Vector<_Float16> even = vector::load_unaligned(start + 24 * pair);
            const Vector<_Float16> odd = vector::load_unaligned(start + 24 * pair + 12);
            strips[pair] = select(first, even, select(second, rotate_right_bytes(odd, 64), nothing));
        }
    }
};

using StripSchedule = schedule::WorkerPipeline<StripUses, StripRows, schedule::FixedUnits<kImageSize>>;

using StemSchedule = RowsSchedule<kHieraPatchKernel * kHieraPatchStrip, kStageChannels[0], 16, kPatchTokens, RowsUses,
                                  GatherStrips<RowsUses, RowsLayout<RowsUses>, 16>>;

template <int kPart>
struct RowsOf {
    static RowsValues of(const EncoderValues & a) { return {a.encoder.part<uint8_t>(kPart)}; }
};

WindowBlockValues window_values(const LayerWeights & weights) {
    WindowBlockValues w{};
    w.gamma = weights.part<float>(block_part::kNorm1Gamma);
    w.beta = weights.part<float>(block_part::kNorm1Beta);
    w.qkv = weights.part<uint8_t>(block_part::kQkv);
    w.shortcut = weights.part<uint8_t>(block_part::kShortcut);
    return w;
}

struct PatchWindowOf {
    static WindowBlockValues of(const EncoderValues & a) {
        WindowBlockValues w = window_values(a.blocks[0]);
        w.positions = a.encoder.part<float>(encoder_part::kPositions);
        return w;
    }
};

template <int kIndex>
struct WindowOf {
    static WindowBlockValues of(const EncoderValues & a) { return window_values(a.blocks[kIndex]); }
};

struct ChunkAttentionOf {
    static WindowBlockValues of(const EncoderValues &) { return {}; }
};

template <int kIndex, class P, class Output, bool kPools = HieraBlock<kIndex>::kPools>
struct StageWindowEntry {
    using Type = schedule::Bound<P, WindowOf<kIndex>, StageRows<kInputStage<kIndex>>, Output>;
};

template <int kIndex, class P, class Output>
struct StageWindowEntry<kIndex, P, Output, true> {
    using Type =
        schedule::Bound<P, WindowOf<kIndex>, StageRows<kInputStage<kIndex>>, StageRows<stage_of(kIndex)>, Output>;
};

template <int kIndex>
struct GlobalQkvOf {
    static GlobalValues of(const EncoderValues & a) {
        const LayerWeights & weights = a.blocks[kIndex];
        GlobalValues g{};
        g.gamma = weights.part<float>(block_part::kNorm1Gamma);
        g.beta = weights.part<float>(block_part::kNorm1Beta);
        g.qkv = weights.part<uint8_t>(block_part::kQkv);
        return g;
    }
};

struct GlobalHeadsOf {
    static GlobalValues of(const Encoder<Writes<AttendedRows>> &) { return {}; }
};

struct GlobalKeyValuesFeed {
    static schedule::StreamFeed<GlobalKeyValues<Block7>> of(const GlobalValues &) { return {{}, Block7::kHeads}; }
};

struct GlobalHeads {
    static constexpr int count(const GlobalValues &) { return Block7::kHeads; }
};

struct GlobalHead {
    static GlobalValues of(const GlobalValues & a, int head) {
        GlobalValues g = a;
        g.head = head;
        return g;
    }
};

template <int kIndex, class B = HieraBlock<kIndex>, bool kFused = (B::kWindows >= 1024)>
struct AttentionEntry {
    using Type =
        schedule::Sequence<typename StageWindowEntry<kIndex, WindowQkvSchedule<B, Input::kRows>, WindowChunks>::Type,
                           schedule::Bound<WindowAttentionSchedule<B>, ChunkAttentionOf, WindowChunks, AttendedRows>>;
};

template <int kIndex, class B>
struct AttentionEntry<kIndex, B, true> {
    using Type = typename StageWindowEntry<kIndex, FusedWindowSchedule<B, Input::kRows, B::kWindows / kFusedUnits>,
                                           AttendedRows>::Type;
};

template <int kIndex>
struct AttentionEntry<kIndex, Block7, false> {
    using Type = schedule::Sequence<
        schedule::Bound<GlobalQkvSchedule<Block7>, GlobalQkvOf<kIndex>, StageRows<stage_of(kIndex)>, HeadQueries,
                        HeadKeys, HeadValues>,
        schedule::With<
            GlobalHeadsOf, schedule::Start<GlobalKeyValues<Block7>, GlobalKeyValuesFeed, HeadKeys, HeadValues>,
            schedule::Repeat<GlobalHeads,
                             schedule::Bound<GlobalAttentionSchedule<Block7>, GlobalHead, HeadQueries, AttendedRows>>>,
        schedule::Serial<FillGeluTable<EncoderValues>>>;
};

template <>
struct AttentionEntry<0, Block0, true> {
    using Type = schedule::Bound<FusedWindowSchedule<Block0, Input::kPatches, Block0::kWindows / kFusedUnits>,
                                 PatchWindowOf, PatchRows, ResidualRows, AttendedRows>;
};

template <>
struct AttentionEntry<1, Block1, true> {
    using Type = schedule::Bound<FusedWindowSchedule<Block1, Input::kResidual32, Block1::kWindows / kFusedUnits>,
                                 WindowOf<1>, ResidualRows, StageRows<0>, StageRows<1>, AttendedRows>;
};

template <int kIndex>
struct MlpOf {
    static MlpValues of(const EncoderValues & a) {
        const LayerWeights & weights = a.blocks[kIndex];
        MlpValues m{};
        m.gamma = weights.part<float>(block_part::kNorm2Gamma);
        m.beta = weights.part<float>(block_part::kNorm2Beta);
        m.projection = weights.part<uint8_t>(block_part::kOutput);
        m.fc1 = weights.part<uint8_t>(block_part::kFc1);
        m.fc2 = weights.part<uint8_t>(block_part::kFc2);
        return m;
    }
};

template <int kIndex, class B = HieraBlock<kIndex>, bool kSplit = (B::kOutputChannels == 768)>
struct MlpEntry {
    using Type = schedule::Bound<MlpSchedule<B, kMlpRowBlocks<B>, false>, MlpOf<kIndex>, AttendedRows,
                                 StageRows<stage_of(kIndex)>>;
};

template <int kIndex, class B>
struct MlpEntry<kIndex, B, true> {
    using Type = schedule::Sequence<
        schedule::Bound<MlpUpSchedule<B>, MlpOf<kIndex>, AttendedRows, StageRows<stage_of(kIndex)>, ActivatedRows>,
        schedule::Bound<MlpDownSchedule<B>, MlpOf<kIndex>, ActivatedRows, StageRows<stage_of(kIndex)>>>;
};

template <>
struct MlpEntry<0, Block0, false> {
    using Type =
        schedule::Bound<MlpSchedule<Block0, kMlpRowBlocks<Block0>, true>, MlpOf<0>, AttendedRows, ResidualRows>;
};

template <int kIndex>
using HieraBlockEntries = schedule::Sequence<typename AttentionEntry<kIndex>::Type, typename MlpEntry<kIndex>::Type>;

template <int... kIndex>
schedule::Sequence<HieraBlockEntries<kIndex>...> hiera_entries(std::integer_sequence<int, kIndex...>);

using HieraEntries = decltype(hiera_entries(std::make_integer_sequence<int, kHieraBlocks>{}));

using FeatS0Schedule = RowsSchedule<kStageChannels[0], kFeatS0Channels, 16, kPatchTokens>;
using FeatS1Schedule = RowsSchedule<kStageChannels[1], kFeatS1Channels, 4, kStageGrids[1] * kStageGrids[1]>;
using LateralSchedule = RowsSchedule<kStageChannels[3], kHidden, 1, kStageGrids[3] * kStageGrids[3]>;
using TopDownSchedule = RowsSchedule<
    kStageChannels[2], kHidden, 1, kTokens, TopDownUses,
    GatherRows<TopDownUses, RowsLayout<TopDownUses>, InputTiles<kStageChannels[2], 1>, kStageChannels[2], 1>,
    WriteTopDown<TopDownUses, RowsLayout<TopDownUses>>>;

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
    EncoderValues, EncoderLayout,
    schedule::Sequence<schedule::Serial<FillGeluTable<EncoderValues>>, schedule::Serial<ImageArrival>,
                       schedule::Bound<StripSchedule, schedule::Value<EncoderValues>, Image, ImageStrips>,
                       schedule::Bound<StemSchedule, RowsOf<encoder_part::kPatchEmbedding>, ImageStrips, PatchRows>,
                       HieraEntries,
                       schedule::Bound<FeatS0Schedule, RowsOf<encoder_part::kFeatS0>, StageRows<0>, FeatS0>,
                       schedule::Bound<FeatS1Schedule, RowsOf<encoder_part::kFeatS1>, StageRows<1>, FeatS1>,
                       schedule::Bound<LateralSchedule, RowsOf<encoder_part::kLateral3>, StageRows<3>, LateralRows>,
                       schedule::Bound<TopDownSchedule, RowsOf<encoder_part::kLateral2>, StageRows<2>, LateralRows,
                                       EmbeddingHalves, Embedding>,
                       schedule::Serial<HostCopies>>>;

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
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    if (arguments.image == nullptr ||
        (arguments.embedding != nullptr && (arguments.feat_s0 == nullptr || arguments.feat_s1 == nullptr))) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    LayerWeights blocks[kHieraBlocks];
    if (const runtime::Status resolved =
            layers_in_model<kHieraBlockReferences>(session, arguments.references, kHieraBlocks, blocks);
        !resolved) {
        return resolved;
    }
    const runtime::Result<LayerWeights> encoder =
        layer_in_model(session, arguments.references + kHieraBlocks * kHieraBlockReferences);
    if (!encoder) return std::unexpected(encoder.error());

    State * state = session.state<State>();
    if (state == nullptr) return std::unexpected(runtime::Error::kNoMemory);
    state->reset_frame();
    FrameFeatures * features = &state->features;
    runtime::Status status = allocate_features(features);
    if (!status) return status;
    status = EncoderGraph::run(
        use, {blocks, *encoder, arguments.image, features, arguments.embedding, arguments.feat_s0, arguments.feat_s1});
    if (!status) return status;
    features->valid = true;
    return {};
}

}
