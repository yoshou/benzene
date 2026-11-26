#include "host/dinov2_inputs.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>

#include "host/fastrpc.h"

namespace benzene::host {
namespace {

constexpr int kHidden = kDinov2Hidden;
constexpr int kPatchSize = kDinov2PatchSize;
constexpr int kPatchInputs = kDinov2PatchInputs;
constexpr int kPatchValues = 3 * kPatchSize * kPatchSize;
constexpr int kPositionGrid = 37;

// W[out][in]: PyTorch's antialiased bicubic weights (aten _compute_weights_aa, a = -0.5, align_corners false).
void antialiased_bicubic_weights(int in, int out, float * W) {
    const float scale = static_cast<float>(in) / static_cast<float>(out);
    const float support = scale >= 1.0f ? 2.0f * scale : 2.0f;
    const float inverse_scale = scale >= 1.0f ? 1.0f / scale : 1.0f;
    memset(W, 0, sizeof(float) * static_cast<size_t>(in) * out);

    for (int o = 0; o < out; o++) {
        const float center = scale * (static_cast<float>(o) + 0.5f);
        int low = static_cast<int>(center - support + 0.5f);
        int high = static_cast<int>(center + support + 0.5f);
        low = low < 0 ? 0 : low;
        high = high > in ? in : high;

        float total = 0.0f;
        for (int i = low; i < high; i++) {
            const float x = fabsf((static_cast<float>(i) - center + 0.5f) * inverse_scale);
            float w = 0.0f;
            if (x < 1.0f) {
                w = (1.5f * x - 2.5f) * x * x + 1.0f;  // ((a + 2) x - (a + 3)) x^2 + 1
            } else if (x < 2.0f) {
                w = ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;  // ((a x - 5 a) x + 8 a) x - 4 a
            }
            W[static_cast<size_t>(o) * in + i] = w;
            total += w;
        }
        if (total != 0.0f) {
            for (int i = low; i < high; i++) W[static_cast<size_t>(o) * in + i] /= total;
        }
    }
}

// positions [1 + M * M][1024] (cls, then the M x M grid) -> out [rows * columns][1024]
void resample_position_grid(const float * positions, int M, int rows, int columns, float * out) {
    const float * grid = positions + kHidden;
    if (rows == M && columns == M) {
        memcpy(out, grid, sizeof(float) * static_cast<size_t>(M) * M * kHidden);
        return;
    }

    std::vector<float> row_weights(static_cast<size_t>(M) * rows);
    std::vector<float> column_weights(static_cast<size_t>(M) * columns);
    std::vector<float> resampled_columns(static_cast<size_t>(M) * columns * kHidden);
    antialiased_bicubic_weights(M, rows, row_weights.data());
    antialiased_bicubic_weights(M, columns, column_weights.data());

    for (int i = 0; i < M; i++) {
        for (int x = 0; x < columns; x++) {
            for (int j = 0; j < M; j++) {
                const float w = column_weights[static_cast<size_t>(x) * M + j];
                if (w == 0.0f) continue;
                const float * source = grid + (static_cast<size_t>(i) * M + j) * kHidden;
                float * destination = resampled_columns.data() + (static_cast<size_t>(i) * columns + x) * kHidden;
                for (int c = 0; c < kHidden; c++) destination[c] += w * source[c];
            }
        }
    }

    memset(out, 0, sizeof(float) * static_cast<size_t>(rows) * columns * kHidden);
    for (int y = 0; y < rows; y++) {
        for (int i = 0; i < M; i++) {
            const float w = row_weights[static_cast<size_t>(y) * M + i];
            if (w == 0.0f) continue;
            for (int x = 0; x < columns; x++) {
                const float * source = resampled_columns.data() + (static_cast<size_t>(i) * columns + x) * kHidden;
                float * destination = out + (static_cast<size_t>(y) * columns + x) * kHidden;
                for (int c = 0; c < kHidden; c++) destination[c] += w * source[c];
            }
        }
    }
}

const float kMean[3] = {0.485f, 0.456f, 0.406f};
const float kStd[3] = {0.229f, 0.224f, 0.225f};

float unit_value(uint8_t pixel) {
    return static_cast<float>(pixel) / 255.0f;
}
float unit_value(float pixel) {
    return pixel;
}

template <class Pixel>
void write_patches(const Pixel * images, int height, int width, int patch_rows, int patch_columns, int begin, int end,
                   _Float16 * patches) {
    const int patches_per_frame = patch_rows * patch_columns;
    for (int patch = begin; patch < end; patch++) {
        const int frame = patch / patches_per_frame;
        const int index = patch % patches_per_frame;
        const int py = index / patch_columns;
        const int px = index % patch_columns;
        _Float16 * destination = patches + static_cast<size_t>(patch) * kPatchInputs;
        for (int c = 0; c < 3; c++) {
            for (int ky = 0; ky < kPatchSize; ky++) {
                const Pixel * source = images +
                                       ((static_cast<size_t>(frame) * 3 + c) * height + py * kPatchSize + ky) * width +
                                       px * kPatchSize;
                for (int kx = 0; kx < kPatchSize; kx++) {
                    destination[(c * kPatchSize + ky) * kPatchSize + kx] =
                        static_cast<_Float16>((unit_value(source[kx]) - kMean[c]) / kStd[c]);
                }
            }
        }
        for (int k = kPatchValues; k < kPatchInputs; k++) destination[k] = static_cast<_Float16>(0.0f);
    }
}

template <class Pixel>
bool make_dinov2_inputs(const char * model, const ModelTable & table, const char * prefix, const Pixel * images,
                        int frames, int height, int width, _Float16 ** patches, std::vector<float> * grid_positions,
                        float * special) {
    const std::string names[3] = {std::string(prefix) + ".pos_embed", std::string(prefix) + ".cls_token",
                                  std::string(prefix) + ".register_tokens"};
    const TensorRecord * position_record = table.find(names[0].c_str());
    const TensorRecord * cls_record = table.find(names[1].c_str());
    const TensorRecord * register_record = table.find(names[2].c_str());
    if (position_record == nullptr || cls_record == nullptr || register_record == nullptr) {
        fprintf(stderr, "missing tensor %s, %s or %s\n", names[0].c_str(), names[1].c_str(), names[2].c_str());
        return false;
    }

    const int patch_rows = height / kPatchSize;
    const int patch_columns = width / kPatchSize;
    const MallocBuffer<float> positions = read_f32_tensor(model, *position_record);
    const MallocBuffer<float> cls = read_f32_tensor(model, *cls_record);
    const MallocBuffer<float> registers = read_f32_tensor(model, *register_record);
    if (!positions || !cls || !registers) return false;
    const int patch_count = frames * patch_rows * patch_columns;
    *patches = static_cast<_Float16 *>(allocate_rpc_memory(static_cast<uint64_t>(patch_count) * kPatchInputs * 2));
    grid_positions->resize(static_cast<size_t>(patch_rows) * patch_columns * kHidden);
    if (*patches == nullptr) return false;

    constexpr int kPatchThreads = 4;
    std::thread threads[kPatchThreads];
    for (int t = 0; t < kPatchThreads; t++) {
        threads[t] = std::thread(write_patches<Pixel>, images, height, width, patch_rows, patch_columns,
                                 patch_count * t / kPatchThreads, patch_count * (t + 1) / kPatchThreads, *patches);
    }
    resample_position_grid(positions.get(), kPositionGrid, patch_rows, patch_columns, grid_positions->data());
    for (std::thread & thread : threads) thread.join();

    for (int c = 0; c < kHidden; c++) special[c] = cls[c] + positions[c];
    memcpy(special + kHidden, registers.get(), sizeof(float) * 4 * kHidden);
    return true;
}

}  // namespace

bool dinov2_inputs(const char * model, const ModelTable & table, const char * prefix, const uint8_t * images,
                   int frames, int height, int width, _Float16 ** patches, std::vector<float> * grid_positions,
                   float * special) {
    return make_dinov2_inputs(model, table, prefix, images, frames, height, width, patches, grid_positions, special);
}

bool dinov2_inputs(const char * model, const ModelTable & table, const char * prefix, const float * images, int frames,
                   int height, int width, _Float16 ** patches, std::vector<float> * grid_positions, float * special) {
    return make_dinov2_inputs(model, table, prefix, images, frames, height, width, patches, grid_positions, special);
}

}  // namespace benzene::host
