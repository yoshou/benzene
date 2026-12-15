#pragma once

#include <cstddef>
#include <type_traits>

#include "dsp/models/modules/vision_transformer.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/vector.h"

namespace benzene::models::vision_transformer {

using vector::Vector;

template <int kWidth = kHidden>
[[gnu::always_inline]] inline void to_float16_row(const Vector<float> * in, Vector<_Float16> * out) {
    for (int v = 0; v < kWidth / 64; v++) out[v] = to_float16(in[2 * v], in[2 * v + 1]);
}

struct HalfRowsValues {
    int rows;
    int out_stride;
    _Float16 * out = nullptr;
    size_t output_offset = 0;
    int frame_rows = 0;
    int frame_stride = 0;
};

struct HalfRowsInput {
    using Element = float;
};

struct HalfRowsOutput {
    using Element = _Float16;
};

template <bool kPlaced, bool kKeeps>
using HalfRowsUses = std::conditional_t<
    kPlaced,
    schedule::Placed<HalfRowsValues, schedule::Reads<HalfRowsInput>,
                     std::conditional_t<kKeeps, schedule::Updates<HalfRowsOutput>, schedule::Writes<HalfRowsOutput>>>,
    schedule::Placed<HalfRowsValues, schedule::Reads<HalfRowsInput>>>;

template <int kWidth = kHidden, int kItemRows = 16, bool kFrameStrided = false, bool kPlaced = false,
          bool kKeeps = false>
struct HalfRows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    using Uses = HalfRowsUses<kPlaced, kKeeps>;
    static int units(const HalfRowsValues & a) { return (a.rows + kItemRows - 1) / kItemRows; }

    static _Float16 * output(const Uses & a) {
        if constexpr (kPlaced) {
            return a.template write<HalfRowsOutput>() + a.output_offset;
        } else {
            return a.out;
        }
    }

    static void run(const Uses & a, schedule::Unit unit) {
        const float * x = a.template read<HalfRowsInput>();
        _Float16 * out = output(a);
        const int first = unit.index * kItemRows;
        const int end = first + kItemRows < a.rows ? first + kItemRows : a.rows;
        if constexpr (kFrameStrided) {
            int frame = first / a.frame_rows;
            int token = first % a.frame_rows;
            for (int row = first; row < end; row++) {
                const size_t in_row = static_cast<size_t>(frame) * a.frame_stride + token;
                to_float16_row<kWidth>(vector::vectors(x + in_row * kWidth),
                                       vector::vectors(out + static_cast<size_t>(row) * a.out_stride));
                if (++token == a.frame_rows) {
                    token = 0;
                    frame++;
                }
            }
        } else {
            for (int row = first; row < end; row++) {
                to_float16_row<kWidth>(vector::vectors(x + static_cast<size_t>(row) * kWidth),
                                       vector::vectors(out + static_cast<size_t>(row) * a.out_stride));
            }
        }
    }
};

template <int kWidth = kHidden, int kItemRows = 16, bool kFrameStrided = false, bool kPlaced = false,
          bool kKeeps = false>
using HalfRowsSchedule = schedule::WorkerPipeline<HalfRowsUses<kPlaced, kKeeps>,
                                                  HalfRows<kWidth, kItemRows, kFrameStrided, kPlaced, kKeeps>>;

}
