#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/primitives/planar_int8/layout.h"
#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/tile/cnn_int8.h"

namespace benzene::primitives::planar_int8 {

struct Conv1x1Args {
    ConvRef conv{};
    int tiles = 0;
    size_t src_cb_bytes = 0;
    size_t dst_cb_bytes = 0;
    size_t src_cb_off = 0;
    size_t dst_cb_off = 0;
};

using Conv1x1Uses = schedule::Placed<Conv1x1Args, Reads<SrcPort>, Writes<DstPort>>;
using Conv1x1UpdUses = schedule::Placed<Conv1x1Args, Reads<SrcPort>, Updates<DstPort>>;

struct ColPairSignal : schedule::Buffer<uint8_t, 128> {};

template <class Uses, int kInCb, int kOutCb>
struct Conv1x1SiluHmx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHmx;
    static constexpr size_t kColB = cnn::packed_weight_column_bytes<kInCb>();
    static constexpr size_t kTotalW = static_cast<size_t>(kOutCb) * kColB;
    static constexpr int kPairs = (kOutCb + 1) / 2;

    struct Weights
        : schedule::ProgressiveWeights<cnn::round_up_tile(kTotalW + static_cast<size_t>(kOutCb) * kBiasBytes),
                                       runtime::DmaBypass::kBoth> {
        static int transfers(const Uses &) { return kPairs + 1; }
        static schedule::Transfer transfer(const Uses & a, int idx) {
            if (idx == 0) {
                return schedule::contiguous_transfer(kTotalW, a.conv.out_blocks,
                                                     static_cast<uint32_t>(kOutCb * kBiasBytes));
            }
            const int cb0 = 2 * (idx - 1);
            const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
            return schedule::contiguous_transfer(static_cast<size_t>(cb0) * kColB,
                                                 a.conv.weights + static_cast<size_t>(cb0) * kColB,
                                                 static_cast<uint32_t>(cols * kColB));
        }
    };

    static void run(const Uses & a, schedule::Unit unit, schedule::Resident<Weights> weights,
                    schedule::Out<ColPairSignal>) {
        if (unit.index == 0) {
            weights.wait(0);
            cnn::clear_both_integer_accumulators();
        }
        weights.wait(unit.index + 1);
        const int cb0 = 2 * unit.index;
        const uint8_t * w_base = weights.data;
        const uint8_t * b_base = weights.data + kTotalW;
        const uint8_t * src = a.template read<SrcPort>() + a.src_cb_off;
        uint8_t * dst = a.template write<DstPort>() + a.dst_cb_off;
        if (cb0 + 1 < kOutCb) {
            cnn::multiply_strided_column_pair_saturated<kInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * kColB,
                w_base + static_cast<size_t>(cb0 + 1) * kColB, b_base + static_cast<size_t>(cb0) * kBiasBytes,
                b_base + static_cast<size_t>(cb0 + 1) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                dst + static_cast<size_t>(cb0 + 1) * a.dst_cb_bytes, a.tiles);
        } else {
            cnn::multiply_strided_single_column_saturated<kInCb>(
                src, a.src_cb_bytes, w_base + static_cast<size_t>(cb0) * kColB,
                b_base + static_cast<size_t>(cb0) * kBiasBytes, dst + static_cast<size_t>(cb0) * a.dst_cb_bytes,
                a.tiles);
        }
    }
};

template <class Uses, int kOutCb, SiluMode kMode = SiluMode::kPc>
struct Conv1x1SiluHvx {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const Uses & a, schedule::Unit unit, schedule::Part<kParts> part, schedule::In<ColPairSignal>) {
        const int cb0 = 2 * unit.index;
        const int cols = (cb0 + 1 < kOutCb) ? 2 : 1;
        const int total_vecs = a.tiles * kVecsPerTile;
        const int v0 = total_vecs * part.index / kParts;
        const int v1 = total_vecs * (part.index + 1) / kParts;
        if (v0 >= v1) return;
        const size_t plane_vecs = a.dst_cb_bytes / vector::kVectorBytes;
        Vector<uint8_t> * dst = vector::vectors(a.template write<DstPort>() + a.dst_cb_off);
        for (int c = 0; c < cols; c++) {
            apply_silu_cb<kMode>(a.conv.aux, dst + static_cast<size_t>(cb0 + c) * plane_vecs, cb0 + c, v0, v1);
        }
    }
};

template <int kOutCb>
struct ColPairUnits {
    static int units(const Conv1x1Args &) { return (kOutCb + 1) / 2; }
};

}
