#pragma once

#include <cstddef>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

using vector::Vector;

template <int kWidth = kHidden>
[[gnu::always_inline]] inline void to_float16_row(const Vector<float> * in, Vector<_Float16> * out) {
    for (int v = 0; v < kWidth / 64; v++) out[v] = to_float16(in[2 * v], in[2 * v + 1]);
}

struct HalfRowsArguments {
    const float * x;
    _Float16 * out;
    int rows;
    int out_stride;
    int frame_rows = 0;
    int frame_stride = 0;
};

template <int kWidth = kHidden, int kItemRows = 16, bool kFrameStrided = false>
struct HalfRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const HalfRowsArguments & a) { return (a.rows + kItemRows - 1) / kItemRows; }

    static void run(const HalfRowsArguments & a, schedule::Unit unit) {
        const int first = unit.index * kItemRows;
        const int end = first + kItemRows < a.rows ? first + kItemRows : a.rows;
        if constexpr (kFrameStrided) {
            int frame = first / a.frame_rows;
            int token = first % a.frame_rows;
            for (int row = first; row < end; row++) {
                const size_t in_row = static_cast<size_t>(frame) * a.frame_stride + token;
                to_float16_row<kWidth>(vector::vectors(a.x + in_row * kWidth),
                                       vector::vectors(a.out + static_cast<size_t>(row) * a.out_stride));
                if (++token == a.frame_rows) {
                    token = 0;
                    frame++;
                }
            }
        } else {
            for (int row = first; row < end; row++) {
                to_float16_row<kWidth>(vector::vectors(a.x + static_cast<size_t>(row) * kWidth),
                                       vector::vectors(a.out + static_cast<size_t>(row) * a.out_stride));
            }
        }
    }
};

template <int kWidth = kHidden, int kItemRows = 16, bool kFrameStrided = false>
using HalfRowsSchedule = schedule::WorkerPipeline<HalfRowsArguments, HalfRows<kWidth, kItemRows, kFrameStrided>>;

}
