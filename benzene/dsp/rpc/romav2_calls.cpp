#include <cstdint>

#include <AEEStdErr.h>

#include "dsp/models/romav2/romav2.h"
#include "dsp/rpc/rpc_helpers.h"
#include "benzene/protocol.h"

using benzene::rpc::clear_statistics;
using benzene::rpc::session_from_handle;
using benzene::runtime::aee_code;
using benzene::runtime::Session;
namespace protocol = benzene::protocol::romav2;
namespace romav2 = benzene::models::romav2;

AEEResult benzene_romav2_features(remote_handle64 handle, const int32_t * references, int references_length,
                                  const uint16_t * patches, int patches_length, const float * rope_table,
                                  int rope_table_length, uint32_t patch_rows, uint32_t patch_columns, uint32_t slot,
                                  uint16_t * features, int features_length, int32_t * statistics,
                                  int statistics_length) {
    Session * session = session_from_handle(handle);
    const auto rows = static_cast<int>(patch_rows);
    const auto columns = static_cast<int>(patch_columns);
    if (session == nullptr || references_length != protocol::kFeatureReferences || rows < 1 || columns < 1 ||
        rows > protocol::kMaximumPatchSide || columns > protocol::kMaximumPatchSide ||
        patches_length != rows * columns * protocol::kPatchInputs ||
        rope_table_length != protocol::rope_table_values(rows, columns) ||
        (features_length != 0 && features_length != rows * columns * protocol::kFeatureWidth) ||
        statistics_length < protocol::feature_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const romav2::FeatureArguments arguments{
        .references = references,
        .patches = reinterpret_cast<const _Float16 *>(patches),
        .rope_table = rope_table,
        .patch_rows = rows,
        .patch_columns = columns,
        .slot = static_cast<int>(slot),
        .features = features_length != 0 ? reinterpret_cast<_Float16 *>(features) : nullptr,
        .statistics = statistics,
    };
    return aee_code(romav2::run_features(*session, arguments));
}

AEEResult benzene_romav2_match(remote_handle64 handle, const int32_t * references, int references_length,
                               const float * rope_table, int rope_table_length, const float * fourier,
                               int fourier_length, float * coarse, int coarse_length, uint16_t * matched,
                               int matched_length, int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != protocol::kMatchReferences ||
        statistics_length < protocol::match_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const romav2::MatchArguments arguments{
        .references = references,
        .rope_table = rope_table,
        .rope_values = rope_table_length,
        .fourier = fourier,
        .fourier_values = fourier_length,
        .coarse = coarse_length != 0 ? coarse : nullptr,
        .coarse_values = coarse_length,
        .matched = matched_length != 0 ? reinterpret_cast<_Float16 *>(matched) : nullptr,
        .matched_values = matched_length,
        .statistics = statistics,
    };
    return aee_code(romav2::run_match(*session, arguments));
}

AEEResult benzene_romav2_fine(remote_handle64 handle, const int32_t * references, int references_length,
                              const uint8_t * image, int image_length, uint32_t height, uint32_t width, uint32_t slot,
                              uint8_t * maps, int maps_length, int32_t * statistics, int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != protocol::kFineReferences ||
        image_length != static_cast<int>(height * width) * protocol::kImageChannels ||
        statistics_length < protocol::fine_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const romav2::FineArguments arguments{
        .references = references,
        .image = image,
        .height = static_cast<int>(height),
        .width = static_cast<int>(width),
        .slot = static_cast<int>(slot),
        .maps = maps_length != 0 ? maps : nullptr,
        .map_bytes = maps_length,
        .statistics = statistics,
    };
    return aee_code(romav2::run_fine(*session, arguments));
}

AEEResult benzene_romav2_refine(remote_handle64 handle, const int32_t * references, int references_length, float * warp,
                                int warp_length, float * confidence, int confidence_length, int32_t * statistics,
                                int statistics_length) {
    Session * session = session_from_handle(handle);
    if (session == nullptr || references_length != protocol::kRefineReferences || warp_length % 2 != 0 ||
        confidence_length != 2 * warp_length || statistics_length < protocol::refine_stat::kCount) {
        return AEE_EBADPARM;
    }

    clear_statistics(statistics, statistics_length);
    const romav2::RefineArguments arguments{
        .references = references,
        .warp = warp,
        .confidence = confidence,
        .values = warp_length / 2,
        .statistics = statistics,
    };
    return aee_code(romav2::run_refine(*session, arguments));
}
