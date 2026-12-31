#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/primitives/w8a8_linear/layout.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/accumulator.h"
#include "dsp/tile/attention.h"
#include "dsp/tile/fp16.h"

namespace benzene::primitives::w8a8_linear {

struct SelfAttnArgs {
    const _Float16 * q;
    const _Float16 * k;
    const _Float16 * v;
    _Float16 * out;
    int tokens;
    int blocks;
};

template <int kMaxBlocks, int kHeads = 8>
struct AttnKTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kHeads) * kMaxBlocks * kTileBytes; }
};

template <int kMaxBlocks, int kHeads = 8>
struct AttnVTiles : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {
    static constexpr size_t bytes() { return static_cast<size_t>(kHeads) * kMaxBlocks * kTileBytes; }
};

template <int kMaxBlocks, int kHeads = 8>
using PackKvUses = schedule::Placed<SelfAttnArgs, schedule::Writes<AttnKTiles<kMaxBlocks, kHeads>>,
                                    schedule::Writes<AttnVTiles<kMaxBlocks, kHeads>>>;

template <int kMaxBlocks, int kHeads = 8>
using SelfAttnUses = schedule::Placed<SelfAttnArgs, schedule::Reads<AttnKTiles<kMaxBlocks, kHeads>>,
                                      schedule::Reads<AttnVTiles<kMaxBlocks, kHeads>>>;

template <int kMaxBlocks, int kHeads = 8, int kHeadDim = 32>
struct PackKvStage {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kHidden = kHeads * kHeadDim;
    static_assert(kHeadDim == 32 && kHeads % 2 == 0);

    static void run(const PackKvUses<kMaxBlocks, kHeads> & a, schedule::Unit unit) {
        const int pair = unit.index / a.blocks;
        const int block = unit.index - pair * a.blocks;
        const int h0 = 2 * pair;
        const int h1 = 2 * pair + 1;
        const int t0 = 32 * block;
        const Vector<_Float16> zero = Vector<_Float16>::zero();

        auto * k_all =
            vector::vectors(reinterpret_cast<_Float16 *>(a.template write<AttnKTiles<kMaxBlocks, kHeads>>()));
        auto * v_all =
            vector::vectors(reinterpret_cast<_Float16 *>(a.template write<AttnVTiles<kMaxBlocks, kHeads>>()));

        Vector<_Float16> * k0 = k_all + (static_cast<size_t>(h0) * kMaxBlocks + block) * kVecsPerTile;
        Vector<_Float16> * k1 = k_all + (static_cast<size_t>(h1) * kMaxBlocks + block) * kVecsPerTile;
        for (int line = 0; line < 16; line++) {
            const int r_even = t0 + 2 * line;
            const int r_odd = t0 + 2 * line + 1;
            const Vector<_Float16> ev =
                (r_even < a.tokens) ? vector::vectors(a.k + static_cast<size_t>(r_even) * kHidden)[pair] : zero;
            const Vector<_Float16> od =
                (r_odd < a.tokens) ? vector::vectors(a.k + static_cast<size_t>(r_odd) * kHidden)[pair] : zero;
            const VectorPair<_Float16> p = fp16::lines_of_rows(ev, od);
            k0[line] = p.low();
            k1[line] = p.high();
        }

        fp16::Words v_words[32];
        for (int r = 0; r < 32; r++) {
            const int row = t0 + r;
            v_words[r] =
                (row < a.tokens)
                    ? vector::reinterpret<uint32_t>(vector::vectors(a.v + static_cast<size_t>(row) * kHidden)[pair])
                    : fp16::Words::zero();
        }
        Vector<_Float16> * v0 = v_all + (static_cast<size_t>(h0) * kMaxBlocks + block) * kVecsPerTile;
        Vector<_Float16> * v1 = v_all + (static_cast<size_t>(h1) * kMaxBlocks + block) * kVecsPerTile;
        fp16::transpose_rows(v_words, v0, v1);
    }
};

template <int kHeads = 8>
struct PairBlockUnits {
    static constexpr int units(const SelfAttnArgs & a) { return (kHeads / 2) * a.blocks; }
};

struct AttnQSlot : fp16::Buffer<4> {};
template <int kMaxBlocks>
struct AttnScoreSlot : fp16::Buffer<2 * kMaxBlocks> {};
template <int kMaxBlocks>
struct AttnProbSlot : fp16::Buffer<2 * (kMaxBlocks + 1)> {};
struct AttnOutSlot : fp16::Buffer<2> {};

template <int kMaxBlocks, int kHeads = 8, int kHeadDim = 32>
struct AttnPackQ {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kHidden = kHeads * kHeadDim;

    static void run(const SelfAttnUses<kMaxBlocks, kHeads> & a, schedule::Unit unit, schedule::Out<AttnQSlot> q_slot) {
        const int pair = unit.index / a.blocks;
        const int block = unit.index - pair * a.blocks;
        const int t0 = 32 * block;
        fp16::Words q_words[32];
        for (int r = 0; r < 32; r++) {
            const int row = t0 + r;
            q_words[r] =
                (row < a.tokens)
                    ? vector::reinterpret<uint32_t>(vector::vectors(a.q + static_cast<size_t>(row) * kHidden)[pair])
                    : fp16::Words::zero();
        }
        fp16::transpose_rows(q_words, q_slot.data + 0 * kVecsPerTile, q_slot.data + 2 * kVecsPerTile);
        tile::attention::write_score_block(q_slot.data + 1 * kVecsPerTile, kHeadDim);
        tile::attention::write_score_block(q_slot.data + 3 * kVecsPerTile, kHeadDim);
    }
};

template <int kMaxBlocks, int kHeads = 8>
struct AttnScores {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const SelfAttnUses<kMaxBlocks, kHeads> & a, schedule::Unit unit, schedule::In<AttnQSlot> q_slot,
                    schedule::Out<AttnScoreSlot<kMaxBlocks>> scores) {
        const int pair = unit.index / a.blocks;
        const auto * k_all =
            vector::vectors(reinterpret_cast<const _Float16 *>(a.template read<AttnKTiles<kMaxBlocks, kHeads>>()));
        tile::clear_fp16_accumulator();
        for (int sub = 0; sub < 2; sub++) {
            const int head = 2 * pair + sub;
            tile::attention::multiply_keys(k_all + static_cast<size_t>(head) * kMaxBlocks * kVecsPerTile,
                                           q_slot.data + static_cast<size_t>(sub) * 2 * kVecsPerTile, 1, a.blocks,
                                           scores.data + static_cast<size_t>(sub) * kMaxBlocks * kVecsPerTile);
        }
    }
};

template <int kMaxBlocks, int kHeads = 8>
struct AttnSoftmax {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    static void run(const SelfAttnUses<kMaxBlocks, kHeads> & a, schedule::In<AttnScoreSlot<kMaxBlocks>> scores,
                    schedule::Out<AttnProbSlot<kMaxBlocks>> probs) {
        for (int sub = 0; sub < 2; sub++) {
            tile::attention::softmax(scores.data + static_cast<size_t>(sub) * kMaxBlocks * kVecsPerTile, a.tokens,
                                     probs.data + static_cast<size_t>(sub) * (kMaxBlocks + 1) * kVecsPerTile);
        }
    }
};

template <int kMaxBlocks, int kHeads = 8>
struct AttnValues {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;

    static void run(const SelfAttnUses<kMaxBlocks, kHeads> & a, schedule::Unit unit,
                    schedule::In<AttnProbSlot<kMaxBlocks>> probs, schedule::Out<AttnOutSlot> out_slot) {
        const int pair = unit.index / a.blocks;
        const auto * v_all =
            vector::vectors(reinterpret_cast<const _Float16 *>(a.template read<AttnVTiles<kMaxBlocks, kHeads>>()));
        tile::clear_fp16_accumulator();
        for (int sub = 0; sub < 2; sub++) {
            const int head = 2 * pair + sub;
            tile::attention::multiply_values(v_all + static_cast<size_t>(head) * kMaxBlocks * kVecsPerTile,
                                             static_cast<size_t>(a.blocks) * kVecsPerTile,
                                             probs.data + static_cast<size_t>(sub) * (kMaxBlocks + 1) * kVecsPerTile, 1,
                                             a.blocks, out_slot.data + static_cast<size_t>(sub) * kVecsPerTile);
        }
    }
};

template <int kMaxBlocks, int kHeads = 8, int kHeadDim = 32>
struct AttnUnpackOut {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static constexpr int kHidden = kHeads * kHeadDim;

    static void run(const SelfAttnUses<kMaxBlocks, kHeads> & a, schedule::Unit unit,
                    schedule::In<AttnOutSlot> out_slot) {
        const int pair = unit.index / a.blocks;
        const int block = unit.index - pair * a.blocks;
        const int t0 = 32 * block;
        fp16::Words rows[32];
        fp16::untranspose_rows(out_slot.data + 0 * kVecsPerTile, out_slot.data + 1 * kVecsPerTile, rows);
        const int valid = (a.tokens - t0 < 32) ? (a.tokens - t0) : 32;
        for (int r = 0; r < valid; r++) {
            vector::vectors(a.out + static_cast<size_t>(t0 + r) * kHidden)[pair] =
                vector::reinterpret<_Float16>(rows[r]);
        }
    }
};

}
