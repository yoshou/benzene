#pragma once

#include "dsp/schedule/graph.h"
#include "dsp/schedule/pipeline.h"

namespace benzene::models::cell_heatmap {

constexpr int stride(int width) {
    return (width + 31) / 32 * 32;
}

struct CellHeatmapJob {
    const float * logits;
    float * heatmap;
    int cell_columns;
    int stride;
};

void softmax_cell_row(const CellHeatmapJob & job, int cell_y);

struct Logits {
    using Element = float;
};

struct Heatmap {
    using Element = float;
};

struct Values {
    int height;
    int width;
};

using Uses = schedule::Placed<Values, schedule::Reads<Logits>, schedule::Writes<Heatmap>>;

struct Rows {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static int units(const Values & a) { return a.height / 8; }
    static void run(const Uses & a, schedule::Unit unit) {
        const CellHeatmapJob job{a.read<Logits>(), a.write<Heatmap>(), a.width / 8, stride(a.width)};
        softmax_cell_row(job, unit.index);
    }
};

using Schedule = schedule::WorkerPipeline<Uses, Rows>;

}
