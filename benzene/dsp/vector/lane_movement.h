#pragma once

#include "dsp/vector/vector.h"

namespace benzene::vector {

struct WordLaneBits {
    uint32_t bits[32];
};
constexpr WordLaneBits make_word_lane_bits() {
    WordLaneBits lane_bits{};
    for (int lane = 0; lane < 32; lane++) lane_bits.bits[lane] = 1u << lane;
    return lane_bits;
}
alignas(128) inline constexpr WordLaneBits kWordLaneBits = make_word_lane_bits();

template <class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> rotate_right_bytes(Vector<Lane> v, int bytes) {
    return {Q6_V_vror_VR(v.bits, bytes)};
}

template <class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> slide_down(Vector<Lane> high, Vector<Lane> low, int bytes) {
    return {Q6_V_valign_VVR(high.bits, low.bits, bytes)};
}

template <int kBytes, class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> slide_down_immediate(Vector<Lane> high, Vector<Lane> low) {
    static_assert(kBytes >= 0 && kBytes <= 7);
    return {Q6_V_valign_VVI(high.bits, low.bits, kBytes)};
}

template <class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> slide_up(Vector<Lane> high, Vector<Lane> low, int bytes) {
    return {Q6_V_vlalign_VVR(high.bits, low.bits, bytes)};
}

template <int kBytes, class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> slide_up_immediate(Vector<Lane> high, Vector<Lane> low) {
    static_assert(kBytes >= 0 && kBytes <= 7);
    return {Q6_V_vlalign_VVI(high.bits, low.bits, kBytes)};
}

template <int ChunkBytes, class Lane>
BENZENE_VECTOR_FUNCTION VectorPair<Lane> interleave_chunks(Vector<Lane> high, Vector<Lane> low) {
    static_assert(ChunkBytes >= 1 && ChunkBytes <= 64 && (ChunkBytes & (ChunkBytes - 1)) == 0);
    return {Q6_W_vshuff_VVR(high.bits, low.bits, -ChunkBytes)};
}
template <class Lane>
BENZENE_VECTOR_FUNCTION VectorPair<Lane> interleave(Vector<Lane> high, Vector<Lane> low) {
    return interleave_chunks<static_cast<int>(sizeof(Lane))>(high, low);
}

template <int ChunkBytes, class Lane>
BENZENE_VECTOR_FUNCTION VectorPair<Lane> deinterleave_chunks(Vector<Lane> high, Vector<Lane> low) {
    static_assert(ChunkBytes >= 1 && ChunkBytes <= 64 && (ChunkBytes & (ChunkBytes - 1)) == 0);
    return {Q6_W_vdeal_VVR(high.bits, low.bits, -ChunkBytes)};
}
template <class Lane>
BENZENE_VECTOR_FUNCTION VectorPair<Lane> deinterleave(Vector<Lane> high, Vector<Lane> low) {
    return deinterleave_chunks<static_cast<int>(sizeof(Lane))>(high, low);
}

template <class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> interleave_even_lanes(Vector<Lane> high, Vector<Lane> low) {
    if constexpr (sizeof(Lane) == 2) {
        return {Q6_Vh_vshuffe_VhVh(high.bits, low.bits)};
    } else {
        static_assert(sizeof(Lane) == 1, "1- or 2-byte lanes");
        return {Q6_Vb_vshuffe_VbVb(high.bits, low.bits)};
    }
}
template <class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> interleave_odd_lanes(Vector<Lane> high, Vector<Lane> low) {
    if constexpr (sizeof(Lane) == 2) {
        return {Q6_Vh_vshuffo_VhVh(high.bits, low.bits)};
    } else {
        static_assert(sizeof(Lane) == 1, "1- or 2-byte lanes");
        return {Q6_Vb_vshuffo_VbVb(high.bits, low.bits)};
    }
}

template <class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> interleave_halves(Vector<Lane> v) {
    if constexpr (sizeof(Lane) == 2) {
        return {Q6_Vh_vshuff_Vh(v.bits)};
    } else {
        static_assert(sizeof(Lane) == 1, "1- or 2-byte lanes");
        return {Q6_Vb_vshuff_Vb(v.bits)};
    }
}

template <class Lane>
BENZENE_VECTOR_FUNCTION Vector<Lane> deinterleave_halves(Vector<Lane> v) {
    if constexpr (sizeof(Lane) == 2) {
        return {Q6_Vh_vdeal_Vh(v.bits)};
    } else {
        static_assert(sizeof(Lane) == 1, "1- or 2-byte lanes");
        return {Q6_Vb_vdeal_Vb(v.bits)};
    }
}

template <class Lane>
inline void interleave_four(Vector<Lane> v0, Vector<Lane> v1, Vector<Lane> v2, Vector<Lane> v3, Vector<Lane> * out) {
    const VectorPair<Lane> p01 = interleave(v1, v0);
    const VectorPair<Lane> p23 = interleave(v3, v2);
    constexpr int kPairBytes = 2 * static_cast<int>(sizeof(Lane));
    const VectorPair<Lane> low = interleave_chunks<kPairBytes>(p23.low(), p01.low());
    const VectorPair<Lane> high = interleave_chunks<kPairBytes>(p23.high(), p01.high());
    out[0] = low.low();
    out[1] = low.high();
    out[2] = high.low();
    out[3] = high.high();
}

template <class Lane>
inline void deinterleave_four(Vector<Lane> a0, Vector<Lane> a1, Vector<Lane> a2, Vector<Lane> a3, Vector<Lane> * out) {
    constexpr int kPairBytes = 2 * static_cast<int>(sizeof(Lane));
    const VectorPair<Lane> q01 = deinterleave_chunks<kPairBytes>(a1, a0);
    const VectorPair<Lane> q23 = deinterleave_chunks<kPairBytes>(a3, a2);
    const VectorPair<Lane> r01 = deinterleave(q23.low(), q01.low());
    const VectorPair<Lane> r23 = deinterleave(q23.high(), q01.high());
    out[0] = r01.low();
    out[1] = r01.high();
    out[2] = r23.low();
    out[3] = r23.high();
}

BENZENE_VECTOR_FUNCTION Vector<int16_t> pack_to_int16_saturating(Vector<int32_t> high, Vector<int32_t> low) {
    return {Q6_Vh_vpack_VwVw_sat(high.bits, low.bits)};
}
BENZENE_VECTOR_FUNCTION Vector<uint8_t> pack_to_uint8_saturating(Vector<int16_t> high, Vector<int16_t> low) {
    return {Q6_Vub_vpack_VhVh_sat(high.bits, low.bits)};
}
template <class Lane>
BENZENE_VECTOR_FUNCTION auto pack_low_halves(Vector<Lane> high, Vector<Lane> low) {
    if constexpr (sizeof(Lane) == 4) {
        return Vector<std::conditional_t<std::is_signed_v<Lane>, int16_t, uint16_t>>{
            Q6_Vh_vpacke_VwVw(high.bits, low.bits)};
    } else {
        static_assert(sizeof(Lane) == 2, "2- or 4-byte lanes");
        return Vector<std::conditional_t<std::is_signed_v<Lane>, int8_t, uint8_t>>{
            Q6_Vb_vpacke_VhVh(high.bits, low.bits)};
    }
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> pack_to_uint8_interleaved(Vector<int32_t> v0, Vector<int32_t> v1,
                                                                  Vector<int32_t> v2, Vector<int32_t> v3) {
    const Vector<int16_t> even = pack_to_int16_saturating(v2, v0);
    const Vector<int16_t> odd = pack_to_int16_saturating(v3, v1);
    return reinterpret<uint8_t>(
        interleave_halves(reinterpret<uint16_t>(interleave_halves(pack_to_uint8_saturating(odd, even)))));
}

template <class Lane>
BENZENE_VECTOR_FUNCTION auto pack_high_halves(Vector<Lane> high, Vector<Lane> low) {
    static_assert(sizeof(Lane) == 2, "2-byte lanes");
    return Vector<std::conditional_t<std::is_signed_v<Lane>, int8_t, uint8_t>>{Q6_Vb_vpacko_VhVh(high.bits, low.bits)};
}

BENZENE_VECTOR_FUNCTION Vector<uint8_t> pack_shift_right_round_saturate(VectorPair<uint16_t> pair,
                                                                        Vector<uint8_t> shift) {
    return {Q6_Vub_vasr_WuhVub_rnd_sat(pair.bits, shift.bits)};
}

template <int kBank>
BENZENE_VECTOR_FUNCTION Vector<uint8_t> lookup_table32(Vector<uint8_t> indices, Vector<uint8_t> table) {
    static_assert(kBank >= 0 && kBank <= 7);
    return {Q6_Vb_vlut32_VbVbI(indices.bits, table.bits, kBank)};
}

template <int kBank>
BENZENE_VECTOR_FUNCTION Vector<uint8_t> lookup_table32_or(Vector<uint8_t> accumulator, Vector<uint8_t> indices,
                                                          Vector<uint8_t> table) {
    static_assert(kBank >= 0 && kBank <= 7);
    return {Q6_Vb_vlut32or_VbVbVbI(accumulator.bits, indices.bits, table.bits, kBank)};
}

BENZENE_VECTOR_FUNCTION VectorPair<uint16_t> widen(Vector<uint8_t> v) {
    return {Q6_Wuh_vunpack_Vub(v.bits)};
}
BENZENE_VECTOR_FUNCTION VectorPair<uint32_t> widen(Vector<uint16_t> v) {
    return {Q6_Wuw_vunpack_Vuh(v.bits)};
}

}
