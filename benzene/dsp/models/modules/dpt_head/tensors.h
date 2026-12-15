#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/models/modules/dpt_head.h"
#include "dsp/schedule/graph.h"
#include "dsp/vector/vector.h"
#include "benzene/protocol.h"

namespace benzene::models::dpt_head {

constexpr int kFeatures = 256;
constexpr int kHeadFeatures = 128;
constexpr int kHiddenFeatures = 32;
inline constexpr int kProjectChannels[kKeptOutputs] = {256, 512, 1024, 1024};

namespace convolution = protocol::dpt_head::convolution;
namespace prediction_part = protocol::dpt_head::prediction_part;
using schedule::Reads;
using schedule::Updates;
using schedule::Writes;
using vector::Vector;
using vector::VectorPair;

struct Geometry {
    int patch_rows;
    int patch_columns;
    int height;
    int width;
};

constexpr Geometry image_geometry(int patch_rows, int patch_columns, int patch_size) {
    return {patch_rows, patch_columns, patch_rows * patch_size, patch_columns * patch_size};
}

constexpr int halved(int count) {
    return (count - 1) / 2 + 1;
}

struct PatchGrid {
    static constexpr int rows(const Geometry & g) { return g.patch_rows; }
    static constexpr int columns(const Geometry & g) { return g.patch_columns; }
};

template <int kLayer>
struct LayerGrid {
    static_assert(kLayer >= 1 && kLayer <= 4);
    static constexpr int rows(const Geometry & g) {
        if constexpr (kLayer == 4) {
            return halved(g.patch_rows);
        } else {
            return g.patch_rows << (3 - kLayer);
        }
    }
    static constexpr int columns(const Geometry & g) {
        if constexpr (kLayer == 4) {
            return halved(g.patch_columns);
        } else {
            return g.patch_columns << (3 - kLayer);
        }
    }
};

template <int kLayer>
struct PathGrid {
    static_assert(kLayer >= 1 && kLayer <= 4);
    static constexpr int rows(const Geometry & g) { return g.patch_rows << (4 - kLayer); }
    static constexpr int columns(const Geometry & g) { return g.patch_columns << (4 - kLayer); }
};

struct ImageGrid {
    static constexpr int rows(const Geometry & g) { return g.height; }
    static constexpr int columns(const Geometry & g) { return g.width; }
};

template <class Grid, int kChannels, class T = _Float16, schedule::Memory kMemory = schedule::Memory::kChosen>
struct Map : schedule::Tensor<T, kMemory> {
    static constexpr size_t bytes(const Geometry & g) {
        return static_cast<size_t>(Grid::rows(g)) * Grid::columns(g) * kChannels * sizeof(T);
    }
};

template <int kWidth>
struct NormalizedTokens : Map<PatchGrid, kWidth> {};

template <int kOutput>
struct ProjectedMap : Map<PatchGrid, kProjectChannels[kOutput]> {};

template <int kLayer>
struct ResizedMap : Map<LayerGrid<kLayer>, kProjectChannels[kLayer - 1]> {};

template <int kLayer>
struct LayerFeatures : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct ResidualHidden : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Fused : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Refined : Map<LayerGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Upsampled : Map<PathGrid<kLayer>, kFeatures> {};

template <int kLayer>
struct Path : Map<PathGrid<kLayer>, kFeatures> {};

struct HeadFeatures : Map<PathGrid<1>, kHeadFeatures> {};

struct ImageFeatures : Map<ImageGrid, kHeadFeatures> {};

struct HiddenRows : Map<ImageGrid, kHiddenFeatures, float> {};

struct ColumnSource {
    int16_t first;
    int16_t second;
    _Float16 weight0;
    _Float16 weight1;
};

struct ColumnSources : schedule::Tensor<ColumnSource, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const int columns = PathGrid<1>::columns(g) > g.width ? PathGrid<1>::columns(g) : g.width;
        return static_cast<size_t>(columns) * sizeof(ColumnSource);
    }
};

struct ColumnPositionHalves : schedule::Tensor<_Float16, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const Geometry & g) {
        const int columns = PathGrid<1>::columns(g) > g.width ? PathGrid<1>::columns(g) : g.width;
        return static_cast<size_t>(columns) * 64 * sizeof(_Float16);
    }
};

template <int kOutput>
struct KeptTokens {
    using Element = _Float16;
    template <class G>
    static const _Float16 * address(const G & a) {
        return a.kept[kOutput];
    }
};

struct TrunkValues : Geometry {
    const HeadWeights * head;
    int first_token[kKeptOutputs];
    const float * norm_gamma;
    const float * norm_beta;
    const float * positions;
};

template <class... Edges>
using Trunk = schedule::Placed<TrunkValues, Edges...>;

template <class T, bool kKeeps>
using OutputEdge = std::conditional_t<kKeeps, Updates<T>, Writes<T>>;

constexpr size_t position_offset(const Geometry & g, int output) {
    size_t offset = 0;
    for (int k = 0; k < output; k++) {
        offset += static_cast<size_t>(g.patch_columns + g.patch_rows) * kProjectChannels[k] / 2;
    }
    return offset;
}

}
