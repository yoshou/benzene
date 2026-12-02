#pragma once

namespace benzene::models {

struct CellHeatmapJob {
    const float * logits;
    float * heatmap;
    int cell_columns;
    int stride;
};

void softmax_cell_row(void * context, int cell_y, int thread);

}
