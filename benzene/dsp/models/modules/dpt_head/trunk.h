#pragma once

#include "dsp/models/modules/dpt_head/path.h"
#include "dsp/models/modules/fp16_maps.h"
#include "dsp/schedule/graph.h"
#include "dsp/vector/vector.h"

namespace benzene::models::dpt_head {

template <int kChannels>
struct ToPositionedRows {
    using Output = _Float16;
    struct Arguments {
        const float * columns;
        const float * rows;
    };
    static_assert(kChannels % 128 == 0);

    [[gnu::always_inline]] static void write(_Float16 * out, const Arguments & a, const conv::Position & position,
                                             int column, Vector<_Float16> row, int) {
        if (a.columns != nullptr) {
            const float * table =
                column < kChannels / 2
                    ? a.columns + static_cast<size_t>(position.x) * (kChannels / 2) + column
                    : a.rows + static_cast<size_t>(position.y) * (kChannels / 2) + (column - kChannels / 2);
            row = row + to_float16(vector::load_unaligned(table), vector::load_unaligned(table + 32));
        }
        vector::store(out + static_cast<size_t>(position.pixel) * kChannels + column, row);
    }
};

template <int kOutput>
struct ProjectionOf {
    using W = ToPositionedRows<kProjectChannels[kOutput]>;
    static fp16_maps::Values<W> of(const TrunkValues & a) {
        const float * columns = a.positions != nullptr ? a.positions + position_offset(a, kOutput) : nullptr;
        const float * rows =
            columns != nullptr ? columns + static_cast<size_t>(a.patch_columns) * kProjectChannels[kOutput] / 2
                               : nullptr;
        return convolution_values<W, PatchGrid, PatchGrid>(a, convolution::kProject0 + kOutput, {columns, rows});
    }
};

template <int kWidth, int kOutput>
using ProjectionEntries = schedule::Sequence<
    schedule::Bound<TokenNormSchedule<kWidth>, TokenNormOf<kOutput, kWidth>>,
    fp16_maps::ConvolutionEntries<conv::Shape<kWidth, 1, 1, 1, kProjectChannels[kOutput], 1, false, true>,
                                  ToPositionedRows<kProjectChannels[kOutput]>, ProjectionOf<kOutput>,
                                  NormalizedTokens<kWidth>, ProjectedMap<kOutput>>>;

template <int kConvolution, int kKernel, int kOutput>
struct TransposedOf {
    using W = conv::ToTransposed<kKernel, kProjectChannels[kOutput]>;
    static fp16_maps::Values<W> of(const TrunkValues & a) {
        return convolution_values<W, PatchGrid, PatchGrid>(a, kConvolution, {a.patch_columns});
    }
};

template <int kConvolution, int kLayer, class X>
struct ResidualOf {
    using W = conv::ToRows<kFeatures, true>;
    static fp16_maps::Values<W> of(const Trunk<Reads<X>> & a) {
        return convolution_values<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(a, kConvolution,
                                                                           {a.template read<X>(), nullptr});
    }
};

template <int kConvolution, int kLayer, class X, class Skip>
struct FusedResidualOf {
    using W = conv::ToRows<kFeatures, true>;
    static fp16_maps::Values<W> of(const Trunk<Reads<X>, Reads<Skip>> & a) {
        return convolution_values<W, LayerGrid<kLayer>, LayerGrid<kLayer>>(
            a, kConvolution, {a.template read<X>(), a.template read<Skip>()});
    }
};

template <int kConvolution, int kLayer, class X>
using ResidualHiddenEntries = fp16_maps::ConvolutionEntries<
    Features<3, 4, true>, conv::ToRows<kFeatures, false, true>,
    RowsOf<kConvolution, LayerGrid<kLayer>, LayerGrid<kLayer>, conv::ToRows<kFeatures, false, true>>, X,
    ResidualHidden<kLayer>>;

template <int kConvolution, int kLayer, class X, class Out>
using ResidualUnitEntries = schedule::Sequence<
    ResidualHiddenEntries<kConvolution, kLayer, X>,
    fp16_maps::ConvolutionEntries<Features<3, 4>, conv::ToRows<kFeatures, true>,
                                  ResidualOf<kConvolution + 1, kLayer, X>, ResidualHidden<kLayer>, Out>>;

template <int kConvolution, int kLayer, class X, class Skip, class Out>
using FusedResidualUnitEntries = schedule::Sequence<
    ResidualHiddenEntries<kConvolution, kLayer, X>,
    fp16_maps::ConvolutionEntries<Features<3, 4>, conv::ToRows<kFeatures, true>,
                                  FusedResidualOf<kConvolution + 1, kLayer, X, Skip>, ResidualHidden<kLayer>, Out>>;

using Refine4Entries =
    schedule::Sequence<ResidualUnitEntries<convolution::kRefine4Unit2Conv1, 4, LayerFeatures<4>, Refined<4>>,
                       ResampleEntries<kFeatures, UpsampleOf<4>>, PathEntries<4, convolution::kRefine4Output>>;

template <int kLayer, int kFirst>
using RefineEntries =
    schedule::Sequence<FusedResidualUnitEntries<kFirst, kLayer, LayerFeatures<kLayer>, Path<kLayer + 1>, Fused<kLayer>>,
                       ResidualUnitEntries<kFirst + 2, kLayer, Fused<kLayer>, Refined<kLayer>>,
                       ResampleEntries<kFeatures, UpsampleOf<kLayer>>, PathEntries<kLayer, kFirst + 4>>;

template <int kChannels, int kRows, int kConvolution, class In, int kLayer>
using LayerRnEntries = fp16_maps::ConvolutionEntries<
    conv::Shape<kChannels, 3, 3, 1, kFeatures, kRows, false, true>, conv::ToRows<kFeatures>,
    RowsOf<kConvolution, LayerGrid<kLayer>, LayerGrid<kLayer>, conv::ToRows<kFeatures>>, In, LayerFeatures<kLayer>>;

template <int kWidth>
using TrunkEntries = schedule::Sequence<
    ProjectionEntries<kWidth, 0>, ProjectionEntries<kWidth, 1>, ProjectionEntries<kWidth, 2>,
    ProjectionEntries<kWidth, 3>,
    fp16_maps::ConvolutionEntries<conv::Shape<256, 1, 1, 1, 16 * 256, 1, false, true>, conv::ToTransposed<4, 256>,
                                  TransposedOf<convolution::kResize0, 4, 0>, ProjectedMap<0>, ResizedMap<1>>,
    fp16_maps::ConvolutionEntries<conv::Shape<512, 1, 1, 1, 4 * 512, 1, false, true>, conv::ToTransposed<2, 512>,
                                  TransposedOf<convolution::kResize1, 2, 1>, ProjectedMap<1>, ResizedMap<2>>,
    fp16_maps::ConvolutionEntries<conv::Shape<1024, 3, 3, 2, 1024, 1, false, true>, conv::ToRows<1024>,
                                  RowsOf<convolution::kResize3, PatchGrid, LayerGrid<4>, conv::ToRows<1024>>,
                                  ProjectedMap<3>, ResizedMap<4>>,
    LayerRnEntries<256, 4, convolution::kLayer1Rn, ResizedMap<1>, 1>,
    LayerRnEntries<512, 2, convolution::kLayer2Rn, ResizedMap<2>, 2>,
    LayerRnEntries<1024, 1, convolution::kLayer3Rn, ProjectedMap<2>, 3>,
    LayerRnEntries<1024, 1, convolution::kLayer4Rn, ResizedMap<4>, 4>, Refine4Entries,
    RefineEntries<3, convolution::kRefine3Unit1Conv1>, RefineEntries<2, convolution::kRefine2Unit1Conv1>,
    RefineEntries<1, convolution::kRefine1Unit1Conv1>,
    fp16_maps::ConvolutionEntries<conv::Shape<kFeatures, 3, 3, 1, kHeadFeatures, 8>, conv::ToRows<kHeadFeatures>,
                                  RowsOf<convolution::kOutputConv1, PathGrid<1>, PathGrid<1>,
                                         conv::ToRows<kHeadFeatures>>,
                                  Path<1>, HeadFeatures>>;

}
