#pragma once

#include <concepts>
#include <cstddef>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/primitives/gemm_w8a8/layout.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/int8.h"
#include "dsp/vector/quantization.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

namespace gemm_w8a8 = primitives::gemm_w8a8;
namespace int8 = tile::int8;
using vector::Vector;

using QuadScratch = schedule::Scratch<Vector<_Float16>, 4 * kMlpHidden / 64>;

inline int row_units(int rows) {
    return (rows + 63) / 64;
}

template <class L>
inline constexpr size_t kQuadBytes = static_cast<size_t>(4) * L::kHidden * 4;
template <class L>
struct QuadSlots : schedule::LaneSlots<kQuadBytes<L>, schedule::kLaneSlots> {};

template <class L, class A>
concept RowNormLayout = requires(const A & a, int row) {
    { L::kHidden } -> std::convertible_to<int>;
    { L::x(a) } -> std::convertible_to<const float *>;
    { L::token(a, row) } -> std::convertible_to<int>;
    { L::gamma(a) } -> std::convertible_to<const float *>;
    { L::beta(a) } -> std::convertible_to<const float *>;
    { L::epsilon(a) } -> std::convertible_to<float>;
    { L::row_scales(a) } -> std::convertible_to<float *>;
};

template <class L, class A>
    requires RowNormLayout<L, A>
[[gnu::always_inline]] inline void staged_norm_tiles(const A & a, int unit, int first_quad, int end_quad,
                                                     Vector<uint8_t> * tiles, Vector<_Float16> * scratch,
                                                     runtime::DmaRing & lane_ring,
                                                     schedule::Local<QuadSlots<L>> slots) {
    const Vector<float> * gamma = vector::vectors(L::gamma(a));
    const Vector<float> * beta = vector::vectors(L::beta(a));
    const float * x = L::x(a);
    float * row_scales = L::row_scales(a);
    schedule::Lane lane(lane_ring, slots, runtime::DmaBypass::kDestination);
    runtime::DmaRing & ring = lane.ring();
    int rows_of[QuadSlots<L>::kSlots];
    const auto push = [&](int quad) {
        auto * slot = reinterpret_cast<float *>(lane.slot(quad - first_quad));
        int rows = 0;
        for (int r = 0; r < 4; r++) {
            const int token = L::token(a, 64 * unit + 4 * quad + r);
            if (token < 0 || rows != r) continue;
            ring.push_contiguous(slot + r * L::kHidden, x + static_cast<size_t>(token) * L::kHidden, L::kHidden * 4);
            rows = r + 1;
        }
        rows_of[(quad - first_quad) % QuadSlots<L>::kSlots] = rows;
    };
    for (int quad = first_quad; quad < end_quad && quad < first_quad + QuadSlots<L>::kSlots - 1; quad++) push(quad);
    for (int quad = first_quad; quad < end_quad; quad++) {
        const int rows = rows_of[(quad - first_quad) % QuadSlots<L>::kSlots];
        for (int r = 0; r < rows; r++) ring.pop();
        if (quad + QuadSlots<L>::kSlots - 1 < end_quad) push(quad + QuadSlots<L>::kSlots - 1);
        auto * slot = reinterpret_cast<Vector<float> *>(lane.slot(quad - first_quad));
        const Vector<_Float16> * quad_rows[4];
        Vector<_Float16> * outputs[4];
        Vector<float> * inputs[4];
        for (int r = 0; r < 4; r++) {
            outputs[r] = scratch + r * (L::kHidden / 64);
            quad_rows[r] = outputs[r];
            inputs[r] = slot + static_cast<size_t>(r) * (L::kHidden / 32);
        }
        float quad_scales[4];
        if (rows > 0) {
            int8::normalize_and_quantize_quad<L::kHidden>(inputs, rows, gamma, beta, L::epsilon(a), outputs,
                                                          tiles + quad, quad_scales);
        } else {
            int8::quantize_quad<L::kHidden>(quad_rows, 0, tiles + quad, quad_scales);
        }
        for (int r = 0; r < 4; r++) row_scales[64 * unit + 4 * quad + r] = quad_scales[r];
    }
}

template <class A, RowNormLayout<A> L>
    requires gemm_w8a8::DeepLayout<L, A>
struct NormTiles {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;

    template <int kParts>
    static void run(const A & a, schedule::Unit unit, schedule::Part<kParts> part,
                    schedule::Out<typename L::Tiles> tiles, schedule::Local<QuadScratch> scratch,
                    schedule::Local<schedule::LaneRing> ring, schedule::Local<QuadSlots<L>> slots) {
        staged_norm_tiles<L>(a, unit.index, 16 * part.index / kParts, 16 * (part.index + 1) / kParts, tiles.data,
                             scratch.data, *ring.data, slots);
    }
};

}
