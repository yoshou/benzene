#pragma once

namespace benzene::models::cell_heatmap {

struct CellHeatmapJob {
    const float * logits;
    float * heatmap;
    int cell_columns;
    int stride;
};

void softmax_cell_row(const CellHeatmapJob & job, int cell_y);

}
