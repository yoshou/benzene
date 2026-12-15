#pragma once

#include <cstdint>
#include <utility>

#include "dsp/schedule/graph.h"

namespace benzene::models::int8_maps {

struct Input {
    using Element = uint8_t;
};

struct Output {
    using Element = uint8_t;
};

struct RowsOutput {
    using Element = float;
};

template <template <int> class Block, class Sequence>
struct BlockEntriesOf;
template <template <int> class Block, int... kBlocks>
struct BlockEntriesOf<Block, std::integer_sequence<int, kBlocks...>> {
    using Type = schedule::Sequence<typename Block<kBlocks>::Entries...>;
};

template <template <int> class Block, int kBlocks>
using BlockSequence = typename BlockEntriesOf<Block, std::make_integer_sequence<int, kBlocks>>::Type;

}
