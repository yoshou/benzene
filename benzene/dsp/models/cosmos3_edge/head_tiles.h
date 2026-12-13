#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/modules/vision_transformer/head_stripes.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/tile/fp16.h"
#include "dsp/vector/vector.h"

namespace benzene::models::cosmos3_edge {

namespace fp16 = tile::fp16;
namespace vt = vision_transformer;
using vector::Vector;
using vector::VectorPair;
using Words = fp16::Words;

inline void row_pair_lines(const Words (&rows)[32], Vector<_Float16> * first, Vector<_Float16> * second) {
    for (int line = 0; line < 16; line++) {
        const VectorPair<_Float16> lines = fp16::lines_of_rows(vector::reinterpret<_Float16>(rows[2 * line]),
                                                               vector::reinterpret<_Float16>(rows[2 * line + 1]));
        first[line] = lines.low();
        second[line] = lines.high();
    }
}

template <int kDTiles>
struct HeadTiles {
    const _Float16 * keys;
    const _Float16 * values;
    vt::HeadStripes<kDTiles> stripes;
};

inline const Vector<_Float16> * tiles_at(const uint8_t * slot, size_t tiles) {
    return reinterpret_cast<const Vector<_Float16> *>(reinterpret_cast<uintptr_t>(slot) + tiles * fp16::kBytes);
}

template <class A, int A::* kHead, int kDTiles>
struct HeadKeyValues : schedule::Stream<runtime::DmaBypass::kDestination> {
    using Source = HeadTiles<kDTiles>;
    static int transfers(const Source & s, int) { return vt::head_transfers<kDTiles>(s.stripes); }
    static schedule::Transfer transfer(const Source & s, int head, int part) {
        return vt::head_transfer<kDTiles>(s.keys, s.values, s.stripes, head, part, 0,
                                          static_cast<size_t>(s.stripes.blocks) * kDTiles * fp16::kBytes);
    }
    static int segment(const A & a, int) { return a.*kHead; }
};

}
