#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/runtime/dma_ring.h"
#include "dsp/runtime/thread_pool.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/transfer.h"
#include "dsp/tile/cnn_int8.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/lut.h"
#include "dsp/vector/vector.h"

namespace benzene::primitives::planar_int8 {

namespace cnn = tile::cnn_int8;
namespace i8 = tile::int8;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Mask;
using vector::Vector;
using vector::VectorPair;

constexpr int kWorkers = runtime::kHvxThreads;
constexpr size_t kTileBytes = tile::kTileBytes;
constexpr int kVecsPerTile = i8::kVectors;
constexpr size_t kWeightBytes = i8::kWeightBytes;
constexpr size_t kBiasBytes = cnn::kBiasBlockBytes;
constexpr size_t kDw3x3WeightsCbBytes = 3 * vector::kVectorBytes;
constexpr size_t kDw5x5WeightsCbBytes = 10 * vector::kVectorBytes;
constexpr size_t kDw7x7WeightsCbBytes = 14 * vector::kVectorBytes;
constexpr size_t kDwParamsLinearCbBytes = 2 * vector::kVectorBytes;
constexpr size_t kDwParamsG32U7CbBytes = 3 * vector::kVectorBytes;
constexpr size_t kDwParamsLutCbBytes = 4 * vector::kVectorBytes;
constexpr size_t kDwParamsPcCbBytes = 5 * vector::kVectorBytes;
constexpr size_t kAddParamBytes = 512;
constexpr size_t kSignedAddParamBytes = 640;
constexpr size_t kFastAddParamBytes = 128;
constexpr size_t kFastAddTwoZpParamBytes = 256;
constexpr size_t kMulParamBytes = vector::kMulParamBytes;

enum class ActMode : uint8_t {
    kPc = 0,
    kG32U8 = 1,
    kG16U7 = 2,
    kNone = 3,
    kG32U7 = 4,
};

enum class PadMode : uint8_t {
    kNone = 0,
    kQuad128 = 1,
    kRaw32 = 2,
};

constexpr int quads_per_row(int w) {
    return (w + 3) / 4;
}

constexpr int tiles_for_hw(int h, int w) {
    return (h * quads_per_row(w) + 15) / 16;
}

consteval size_t round_up_128(size_t b) {
    return (b + 127) & ~size_t{127};
}

struct ConvRef {
    const uint8_t * weights;
    const uint8_t * out_blocks;
    const uint8_t * aux;
    const uint8_t * pad_codes;
};

struct DwRef {
    const uint8_t * weights;
    const uint8_t * params;
    const uint8_t * pad_codes;
};

struct AddRef {
    const uint8_t * params;
};

struct MulRef {
    const uint8_t * params;
};

struct CaRef {
    const _Float16 * fc_weights;
    const float * fc_bias;
    const float * in_q;
    const float * out_q;
};

struct SrcPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct SrcBPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct DstPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct TmpPort : schedule::Tensor<uint8_t, schedule::Memory::kVtcm> {};
struct DdrPort : schedule::Tensor<uint8_t, schedule::Memory::kDdr> {};
struct OutFp32Port : schedule::Tensor<float, schedule::Memory::kVtcm> {};

template <class Args, bool kUpdate = false>
using UnaryUses = std::conditional_t<kUpdate, schedule::Placed<Args, Reads<SrcPort>, Updates<DstPort>>,
                                     schedule::Placed<Args, Reads<SrcPort>, Writes<DstPort>>>;

template <class Args, bool kUpdate = false>
using BinaryUses =
    std::conditional_t<kUpdate, schedule::Placed<Args, Reads<SrcPort>, Reads<SrcBPort>, Updates<DstPort>>,
                       schedule::Placed<Args, Reads<SrcPort>, Reads<SrcBPort>, Writes<DstPort>>>;

template <class Args, bool kUpdate = false>
using DmaLoadPlaced = std::conditional_t<kUpdate, schedule::Placed<Args, Reads<DdrPort>, Updates<DstPort>>,
                                         schedule::Placed<Args, Reads<DdrPort>, Writes<DstPort>>>;

template <class Args, bool kUpdate = false>
using DmaStorePlaced = std::conditional_t<kUpdate, schedule::Placed<Args, Reads<SrcPort>, Updates<DdrPort>>,
                                          schedule::Placed<Args, Reads<SrcPort>, Writes<DdrPort>>>;

template <class A, class... Ts>
struct DeclareTensors {
    static void run(const schedule::Placed<A, Writes<Ts>...> &) {}
};

template <size_t kBytes, schedule::Memory kMem = schedule::Memory::kVtcm>
struct FixedTensor : schedule::Tensor<uint8_t, kMem> {
    static constexpr size_t bytes() { return kBytes; }
};

template <class Values>
struct StaticLayout {
    static constexpr Values planned() { return {}; }
    template <class T>
    static constexpr size_t bytes(const Values &, const T *) {
        return T::bytes();
    }
};

struct ConvStreamEntry {
    int conv_idx = 0;
    size_t w_bytes = 0;
    size_t bias_bytes = 0;
    size_t aux_bytes = 0;
};

struct ConvStreamOff {
    size_t w_off = 0;
    size_t bias_off = 0;
    size_t aux_off = 0;
};

template <int kN>
struct StreamLayoutInfo {
    ConvStreamEntry entries[kN];
    ConvStreamOff off[kN];
    size_t total_bytes;
    int transfers;
};

template <int kN>
consteval StreamLayoutInfo<kN> make_stream_layout(const std::array<ConvStreamEntry, kN> & entries) {
    StreamLayoutInfo<kN> info{};
    size_t pos = 0;
    int xfers = 0;
    for (int i = 0; i < kN; i++) {
        info.entries[i] = entries[i];
        pos = cnn::round_up_tile(pos);
        info.off[i].w_off = pos;
        pos += entries[i].w_bytes;
        xfers++;
        pos = round_up_128(pos);
        info.off[i].bias_off = pos;
        pos += entries[i].bias_bytes;
        xfers++;
        if (entries[i].aux_bytes > 0) {
            pos = round_up_128(pos);
            info.off[i].aux_off = pos;
            pos += entries[i].aux_bytes;
            xfers++;
        }
    }
    info.total_bytes = cnn::round_up_tile(pos);
    info.transfers = xfers;
    return info;
}

template <class Values, int kN, const StreamLayoutInfo<kN> & kInfo,
          runtime::DmaBypass kBypass = runtime::DmaBypass::kBoth>
struct ResidentConvStream : schedule::Stream<kBypass> {
    using Source = const Values *;
    static constexpr bool kAnchor = false;
    static constexpr int kSlots = 1;
    static constexpr size_t kSlotBytes = kInfo.total_bytes;

    static int transfers(const Source &, int) { return kInfo.transfers; }
    static schedule::Transfer transfer(const Source & v, int, int t) {
        if (t < kN) {
            const auto & e = kInfo.entries[t];
            return schedule::contiguous_transfer(kInfo.off[t].w_off, v->convs[e.conv_idx].weights,
                                                 static_cast<uint32_t>(e.w_bytes));
        }
        if (t < 2 * kN) {
            const int i = t - kN;
            const auto & e = kInfo.entries[i];
            return schedule::contiguous_transfer(kInfo.off[i].bias_off, v->convs[e.conv_idx].out_blocks,
                                                 static_cast<uint32_t>(e.bias_bytes));
        }
        int rem = t - 2 * kN;
        for (int i = 0; i < kN; i++) {
            const auto & e = kInfo.entries[i];
            if (e.aux_bytes > 0) {
                if (rem == 0) {
                    return schedule::contiguous_transfer(kInfo.off[i].aux_off, v->convs[e.conv_idx].aux,
                                                         static_cast<uint32_t>(e.aux_bytes));
                }
                rem--;
            }
        }
        return {};
    }
    static int segment(const auto &, int) { return 0; }
};

[[gnu::always_inline]] inline Vector<uint8_t> shift_merge_bytes(Vector<uint8_t> low_src, int rshift,
                                                                Vector<uint8_t> high_src, int lshift) {
    return vector::reinterpret<uint8_t>(
        vector::add_shifted_left(vector::reinterpret<int32_t>(vector::reinterpret<uint32_t>(low_src) >> rshift),
                                 vector::reinterpret<int32_t>(high_src), lshift));
}

template <PadMode kPad>
[[gnu::always_inline]] inline Vector<uint8_t> load_pad_vector(const uint8_t * pad_codes, int cb) {
    if constexpr (kPad == PadMode::kNone) {
        return Vector<uint8_t>::zero();
    } else if constexpr (kPad == PadMode::kQuad128) {
        return vector::load_unaligned(pad_codes + static_cast<size_t>(cb) * 128);
    } else {
        return cnn::native_padding_vector(pad_codes + static_cast<size_t>(cb) * 32);
    }
}

template <ActMode kAct>
[[gnu::always_inline]] inline void apply_act_cb(const uint8_t * param_base, Vector<uint8_t> * __restrict dst, int cb,
                                                int v0, int v1) {
    if constexpr (kAct == ActMode::kG32U8) {
        vector::apply_lut_g32_u8_cb(param_base, dst, cb, v0, v1);
    } else if constexpr (kAct == ActMode::kG16U7) {
        vector::apply_lut_g16_u7_cb(param_base, dst, cb, v0, v1);
    } else if constexpr (kAct == ActMode::kG32U7) {
        vector::apply_lut_g32_u7_cb(param_base, dst, cb, v0, v1);
    } else if constexpr (kAct == ActMode::kPc) {
        vector::apply_silu_pc_lut_cb(param_base, dst, cb, v0, v1);
    }
}

template <int kInCb>
constexpr int kConv3x3TU = (kInCb <= 2) ? 4 : ((kInCb <= 6) ? 2 : 1);

template <int kInCb>
constexpr int kPack3x3Parts = (3 * kInCb >= kWorkers) ? kWorkers : (3 * kInCb);

}
