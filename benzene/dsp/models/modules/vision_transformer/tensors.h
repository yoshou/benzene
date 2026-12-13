#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/models/modules/vision_transformer/head_stripes.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::vision_transformer {

namespace block_part = protocol::vision_transformer::block_part;

struct BlockValues : Geometry {
    LayerWeights layer;
};

template <class... Edges>
using Block = schedule::Placed<BlockValues, Edges...>;

template <int kWidth>
constexpr size_t head_tile_bytes(const Geometry & g) {
    return static_cast<size_t>(kWidth / kHeadDimensions) * (layout_rows(g) / 32) * kHeadTiles * fp16::kBytes;
}

template <int kWidth>
struct Tokens : schedule::Tensor<float> {
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(g.tokens) * kWidth * sizeof(float); }
};

template <int kWidth>
struct QueryTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) { return head_tile_bytes<kWidth>(g); }
};

template <int kWidth>
struct KeyTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) { return head_tile_bytes<kWidth>(g); }
};

template <int kWidth>
struct ValueTiles : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) { return head_tile_bytes<kWidth>(g); }
};

struct AttentionState : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(layout_rows(g)) * (kHeadDimensions + 4) * sizeof(float);
    }
};

template <int kWidth>
struct AttentionRows : schedule::Tensor<_Float16> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(layout_rows(g)) * kWidth * sizeof(_Float16);
    }
};

struct RowScales : schedule::Tensor<float, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const size_t rows64 = static_cast<size_t>(layout_rows(g) + 63) / 64 * 64;
        const size_t tokens = static_cast<size_t>(g.tokens) + 64;
        return (rows64 > tokens ? rows64 : tokens) * sizeof(float);
    }
};

struct FrameRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr int layout_rows(const Geometry & g) { return g.frame_layout_rows; }
    static constexpr int segment_blocks(const Geometry & g) { return g.padded_frame_tokens / 32; }
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(layout_rows(g)) * sizeof(int); }
};

struct GlobalRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr int layout_rows(const Geometry & g) { return g.global_layout_rows; }
    static constexpr int segment_blocks(const Geometry & g) { return g.global_layout_rows / 32; }
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(layout_rows(g)) * sizeof(int); }
};

struct TokenFrameRows : schedule::Tensor<int, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) { return static_cast<size_t>(g.tokens) * sizeof(int); }
};

struct FramePositions : schedule::Tensor<int16_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(g.frame_layout_rows) * 2 * sizeof(int16_t);
    }
};

struct GlobalPositions : schedule::Tensor<int16_t, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(g.global_layout_rows) * 2 * sizeof(int16_t);
    }
};

struct FrameRowTables {
    static runtime::Status run(
        const schedule::Placed<Geometry, schedule::Writes<FrameRows>, schedule::Writes<TokenFrameRows>> & a) {
        int * frame_rows = a.write<FrameRows>();
        int * token_frame_rows = a.write<TokenFrameRows>();
        for (int frame = 0; frame < a.frames; frame++) {
            for (int row = 0; row < a.padded_frame_tokens; row++) {
                frame_rows[frame * a.padded_frame_tokens + row] =
                    row < a.tokens_per_frame ? frame * a.tokens_per_frame + row : -1;
            }
            for (int token = 0; token < a.tokens_per_frame; token++) {
                token_frame_rows[frame * a.tokens_per_frame + token] = frame * a.padded_frame_tokens + token;
            }
        }
        return {};
    }
};

inline void write_rope_position(int16_t * positions, int row, int token, const Geometry & g) {
    const int patch = token - g.special_tokens;
    positions[2 * row] = static_cast<int16_t>(patch < 0 ? 0 : patch / g.patch_columns + 1);
    positions[2 * row + 1] = static_cast<int16_t>(patch < 0 ? 0 : patch % g.patch_columns + 1);
}

struct GlobalRowTable {
    static runtime::Status run(const schedule::Placed<Geometry, schedule::Writes<GlobalRows>> & a) {
        int * global_rows = a.write<GlobalRows>();
        for (int row = 0; row < a.global_layout_rows; row++) global_rows[row] = row < a.tokens ? row : -1;
        return {};
    }
};

inline void fill_frame_positions(int16_t * frame_positions, const Geometry & a) {
    for (int row = 0; row < a.frame_layout_rows; row++) {
        const int token = row % a.padded_frame_tokens;
        write_rope_position(frame_positions, row, token < a.tokens_per_frame ? token : 0, a);
    }
}

struct FramePositionTable {
    static runtime::Status run(const schedule::Placed<Geometry, schedule::Writes<FramePositions>> & a) {
        fill_frame_positions(a.write<FramePositions>(), a);
        return {};
    }
};

struct RopePositionTables {
    static runtime::Status run(
        const schedule::Placed<Geometry, schedule::Writes<FramePositions>, schedule::Writes<GlobalPositions>> & a) {
        int16_t * global_positions = a.write<GlobalPositions>();
        for (int row = 0; row < a.global_layout_rows; row++) {
            write_rope_position(global_positions, row, row < a.tokens ? row % a.tokens_per_frame : 0, a);
        }
        fill_frame_positions(a.write<FramePositions>(), a);
        return {};
    }
};

}
