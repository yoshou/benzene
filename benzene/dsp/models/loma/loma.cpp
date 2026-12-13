#include <cstddef>
#include <cstring>

#include "dsp/models/loma/graphs.h"
#include "dsp/models/loma/loma.h"
#include "dsp/models/modules/feature_slots.h"
#include "dsp/models/modules/layer_weights.h"
#include "dsp/models/modules/vision_transformer.h"
#include "dsp/runtime/cache.h"
#include "dsp/schedule/graph.h"
#include "benzene/protocol.h"

namespace benzene::models::loma {
namespace {

namespace loma = protocol::loma;

constexpr int kMaximumKeypoints = 8192;

bool detector_fits(const Arguments & a) {
    const int height = a.detector_height;
    const int width = a.detector_width;
    return height % 8 == 0 && width % 8 == 0 && height >= 16 && width >= 16 && height <= kMaximumSide &&
           width <= kMaximumSide && static_cast<size_t>(a.count) <= pixels(height, width, 1);
}

bool descriptor_fits(const Arguments & a) {
    const int height = a.descriptor_height;
    const int width = a.descriptor_width;
    return height % 14 == 0 && width % 14 == 0 && height >= 28 && width >= 28 && height <= kMaximumSide &&
           width <= kMaximumSide;
}

}

runtime::Status run(runtime::Session & session, const Arguments & arguments) {
    const schedule::GraphUse use(session);
    if (const runtime::Status taken = use.status(); !taken) return taken;
    if (arguments.count < 1 || arguments.count > kMaximumKeypoints || arguments.detector_zero_point < 0 ||
        arguments.detector_zero_point > 255 || !detector_fits(arguments) || !descriptor_fits(arguments)) {
        return std::unexpected(runtime::Error::kBadParameter);
    }
    Features * features = feature_slot(session, arguments.slot);
    if (features == nullptr) return std::unexpected(runtime::Error::kBadParameter);
    const int rows = arguments.descriptor_height / loma::kPatchSize;
    const int columns = arguments.descriptor_width / loma::kPatchSize;
    const vision_transformer::Geometry geometry =
        vision_transformer::frame_geometry(1, 1 + rows * columns, rows, columns, 1);
    if (!vision_transformer::geometry_fits(geometry)) return std::unexpected(runtime::Error::kBadParameter);
    LayerWeights weights[loma::kTensors];
    if (const runtime::Status resolved =
            layers_in_model<loma::kReferenceStride>(session, arguments.references, loma::kTensors, weights);
        !resolved) {
        return resolved;
    }

    const size_t detector_pixels = static_cast<size_t>(arguments.detector_height) * arguments.detector_width;
    runtime::invalidate_host_input(arguments.detector_image, detector_pixels);
    const DetectorArguments detector{weights,
                                     arguments.detector_image,
                                     arguments.detector_height,
                                     arguments.detector_width,
                                     arguments.detector_zero_point,
                                     arguments.count,
                                     arguments.keypoints,
                                     arguments.scores};
    runtime::Status status = run_detector(use, detector);
    if (!status) return status;

    status = reserve_features(features, arguments.count, kDimensions);
    if (!status) return status;
    features->count = 0;

    const size_t descriptor_pixels = static_cast<size_t>(arguments.descriptor_height) * arguments.descriptor_width;
    runtime::invalidate_host_input(arguments.descriptor_image, descriptor_pixels);
    const DescriptorArguments descriptor{geometry,
                                         weights,
                                         arguments.descriptor_image,
                                         arguments.descriptor_height,
                                         arguments.descriptor_width,
                                         arguments.patches,
                                         arguments.positions,
                                         arguments.keypoints,
                                         arguments.count,
                                         arguments.descriptors,
                                         features->descriptors.get()};
    status = run_descriptor(use, descriptor);
    if (!status) return status;

    features->count = arguments.count;
    features->height = arguments.detector_height;
    features->width = arguments.detector_width;
    memcpy(features->keypoints.get(), arguments.keypoints, static_cast<size_t>(arguments.count) * 2 * 4);
    return {};
}

}
