#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "host/command_line.h"
#include "host/commands.h"
#include "host/fastrpc.h"
#include "host/files.h"
#include "host/model_file.h"
#include "host/timing.h"
#include "benzene/protocol.h"

namespace benzene::host {
namespace {

namespace attention_stat = protocol::sam2::memory_attention_stat;
namespace decoder_stat = protocol::sam2::mask_decoder_stat;
namespace encoder_stat = protocol::sam2::image_encoder_stat;
namespace memory_stat = protocol::sam2::memory_encoder_stat;
using protocol::sam2::DecoderPrompt;
using protocol::sam2::kFeatS0Channels;
using protocol::sam2::kFeatS1Channels;
using protocol::sam2::kHidden;
using protocol::sam2::kHieraBlockReferences;
using protocol::sam2::kHieraBlocks;
using protocol::sam2::kHieraPatchGrid;
using protocol::sam2::kImageSize;
using protocol::sam2::kLowRes;
using protocol::sam2::kMaskTokens;
using protocol::sam2::kMaximumConditioningFrames;
using protocol::sam2::kMaximumPoints;
using protocol::sam2::kMemoryFrames;
using protocol::sam2::kMemoryValues;
using protocol::sam2::kPointerFrames;
using protocol::sam2::kTokens;

constexpr size_t kFrameBytes = static_cast<size_t>(kImageSize) * kImageSize * 3;
constexpr size_t kMaskBytes = static_cast<size_t>(kImageSize) * kImageSize;
constexpr size_t kLowResValues = static_cast<size_t>(kLowRes) * kLowRes;
constexpr size_t kEmbeddingValues = static_cast<size_t>(kTokens) * kHidden;
constexpr size_t kFeatS0Values = static_cast<size_t>(kHieraPatchGrid) * kHieraPatchGrid * kFeatS0Channels;
constexpr size_t kFeatS1Values = static_cast<size_t>(128 * 128) * kFeatS1Channels;
constexpr int kTrackedSlots = kMemoryFrames - 1;  // per object, the previous frames' memories (a ring)
// SAM 2.1's multimask rule (_use_multimask: multimask_output_in_sam, multimask_min_pt_num 0, multimask_max_pt_num 1,
// multimask_output_for_tracking): multimask outputs for 0 or 1 points
constexpr int kMultimaskMaximumPoints = 1;

// A prompt of a bundle (python/benzene/models/sam2/prepare_bundle.py): a mask, or points in model coordinates.
struct Prompt {
    int frame = 0;
    int object = 0;
    const uint8_t * mask = nullptr;  // rpcmem [kImageSize][kImageSize] (0 / 1)
    std::vector<float> points;       // [n][2]
    std::vector<int32_t> labels;
};

// A bundle: meta.txt "frames objects", frames.u8 the frames resized as the predictor resizes them
// [frames][kImageSize][kImageSize][3] RGB, prompts.txt and masks.u8 the prompts.
struct Bundle {
    int frames = 0;
    int objects = 0;
    uint8_t * images = nullptr;  // rpcmem
    uint8_t * masks = nullptr;   // rpcmem
    std::vector<Prompt> prompts;
};

bool read_prompts(const char * directory, Bundle * bundle) {
    const std::string masks_path = join_path(directory, "masks.u8");
    size_t mask_bytes = 0;
    const File probe = open_file(masks_path.c_str(), "rb");
    if (probe && file_size(probe.get(), &mask_bytes) && mask_bytes != 0) {
        bundle->masks = static_cast<uint8_t *>(load_file_into_rpc_memory(masks_path.c_str(), &mask_bytes));
        if (bundle->masks == nullptr) return false;
    }
    const std::string path = join_path(directory, "prompts.txt");
    const File file = open_file(path.c_str(), "r");
    if (!file) {
        fprintf(stderr, "missing %s\n", path.c_str());
        return false;
    }
    size_t masks_used = 0;
    char kind[16];
    Prompt prompt;
    while (fscanf(file.get(), "%d %d %15s", &prompt.frame, &prompt.object, kind) == 3) {
        bool valid =
            prompt.frame >= 0 && prompt.frame < bundle->frames && prompt.object >= 0 && prompt.object < bundle->objects;
        prompt.mask = nullptr;
        prompt.points.clear();
        prompt.labels.clear();
        if (strcmp(kind, "mask") == 0) {
            valid = valid && (masks_used + 1) * kMaskBytes <= mask_bytes;
            if (valid) prompt.mask = bundle->masks + masks_used++ * kMaskBytes;
        } else if (strcmp(kind, "points") == 0) {
            int count = 0;
            valid = valid && fscanf(file.get(), "%d", &count) == 1 && count >= 1 && count <= kMaximumPoints;
            for (int p = 0; valid && p < count; p++) {
                float x;
                float y;
                int label;
                valid = fscanf(file.get(), "%f %f %d", &x, &y, &label) == 3 && label >= -1 && label <= 3;
                prompt.points.insert(prompt.points.end(), {x, y});
                prompt.labels.push_back(label);
            }
        } else {
            valid = false;
        }
        // one prompt per frame and object (a second one would refine the first with its mask logits: not supported)
        for (const Prompt & earlier : bundle->prompts) {
            valid = valid && (earlier.frame != prompt.frame || earlier.object != prompt.object);
        }
        if (!valid) {
            fprintf(stderr, "bad prompt %zu in %s\n", bundle->prompts.size() + 1, path.c_str());
            return false;
        }
        bundle->prompts.push_back(prompt);
    }
    return true;
}

bool read_bundle(const char * directory, Bundle * bundle) {
    const std::string meta_path = join_path(directory, "meta.txt");
    const File meta = open_file(meta_path.c_str(), "r");
    if (!meta || fscanf(meta.get(), "%d %d", &bundle->frames, &bundle->objects) != 2 || bundle->frames < 1 ||
        bundle->objects < 1) {
        fprintf(stderr, "bad %s\n", meta_path.c_str());
        return false;
    }
    const std::string images_path = join_path(directory, "frames.u8");
    size_t bytes = 0;
    bundle->images = static_cast<uint8_t *>(load_file_into_rpc_memory(images_path.c_str(), &bytes));
    if (bundle->images == nullptr) return false;
    if (bytes != static_cast<size_t>(bundle->frames) * kFrameBytes) {
        fprintf(stderr, "bad %s\n", images_path.c_str());
        return false;
    }
    return read_prompts(directory, bundle);
}

// The model's tensors in one weight range (slot 0) and the calls' references.
struct Weights {
    WeightRange range;
    int32_t image_encoder[protocol::sam2::kImageEncoderReferences];
    int32_t memory_attention[protocol::sam2::kMemoryAttentionReferences];
    int32_t mask_decoder[protocol::sam2::kMaskDecoderReferences];
    int32_t memory_encoder[protocol::sam2::kMemoryEncoderReferences];
};

const TensorRecord * find_tensor(const ModelTable & table, const char * name, int parts) {
    const TensorRecord * record = table.find(name);
    if (record == nullptr || static_cast<int>(record->part_count) != parts) {
        fprintf(stderr, "missing tensor %s (%d parts)\n", name, parts);
        return nullptr;
    }
    return record;
}

// Appends {slot 0, the blob's offset in the range, its parts} at *reference; false when the tensor is missing.
bool reference_tensor(const ModelTable & table, const char * name, int parts, uint64_t base, int32_t ** reference) {
    const TensorRecord * record = find_tensor(table, name, parts);
    if (record == nullptr) return false;
    int32_t * out = *reference;
    out[0] = 0;
    out[1] = static_cast<int32_t>(record->offset - base);
    for (int i = 0; i < parts; i++) out[2 + i] = static_cast<int32_t>(record->parts[i]);
    *reference += protocol::blob_references(parts);
    return true;
}

bool reference_layers(const ModelTable & table, const char * prefix, int count, int parts, uint64_t base,
                      int32_t ** reference) {
    for (int l = 0; l < count; l++) {
        char name[48];
        snprintf(name, sizeof name, "%s.%d", prefix, l);
        if (!reference_tensor(table, name, parts, base, reference)) return false;
    }
    return true;
}

bool plan_weights(const ModelTable & table, const char * model, Weights * weights) {
    namespace sam2 = protocol::sam2;
    uint64_t begin = 0;
    uint64_t end = 0;
    table.tensor_range(&begin, &end);
    weights->range = {model, begin, end - begin, nullptr};
    int32_t * encoder = weights->image_encoder;
    int32_t * attention = weights->memory_attention;
    int32_t * decoder = weights->mask_decoder;
    int32_t * memory = weights->memory_encoder;
    return reference_layers(table, "sam2.hiera", kHieraBlocks, sam2::hiera_block_part::kCount, begin, &encoder) &&
           reference_tensor(table, "sam2.image_encoder", sam2::image_encoder_part::kCount, begin, &encoder) &&
           reference_layers(table, "sam2.memory", sam2::kMemoryLayers, sam2::memory_layer_part::kCount, begin,
                            &attention) &&
           reference_tensor(table, "sam2.memory_attention", sam2::memory_attention_part::kCount, begin, &attention) &&
           reference_layers(table, "sam2.decoder", sam2::kDecoderLayers, sam2::decoder_layer_part::kCount, begin,
                            &decoder) &&
           reference_tensor(table, "sam2.mask_decoder", sam2::mask_decoder_part::kCount, begin, &decoder) &&
           reference_tensor(table, "sam2.mask_heads", sam2::mask_head_part::kCount, begin, &decoder) &&
           reference_tensor(table, "sam2.memory_encoder", sam2::memory_encoder_part::kCount, begin, &memory);
}

// A frame's result for an object (as track_step leaves it).
struct Decoded {
    std::vector<float> low_res;  // [kLowRes][kLowRes]
    float ious[kMaskTokens];
    int32_t chosen;
    float object_score;
    float obj_ptr[kHidden];
};

// An object's frames: the conditioning (prompted) frames in prompt order with their bank slots, the tracked frames'
// object pointers, the ring of slots of the previous frames' memories.
struct ObjectState {
    std::vector<int> conditioning;  // frames
    std::map<int, int> conditioning_slots;
    std::map<int, std::vector<float>> pointers;  // frame -> obj_ptr (conditioning and tracked frames)
    std::map<int, bool> tracked;
    int first_tracked_slot = 0;
};

// The intermediate tensors of the first frames (--steps): rpcmem buffers of one call.
struct Steps {
    int frames = 0;
    float * embedding = nullptr;
    _Float16 * feat_s0 = nullptr;
    _Float16 * feat_s1 = nullptr;
    float * conditioned = nullptr;
    _Float16 * memory = nullptr;
    std::vector<float> embeddings;
    std::vector<_Float16> feat_s0s;
    std::vector<_Float16> feat_s1s;
    std::vector<float> conditioneds;        // per (frame, object) of the first frames that ran the memory attention
    std::vector<int32_t> conditioned_keys;  // frame * objects + object of each
    std::vector<_Float16> memories;         // per (frame, object)
    std::vector<int32_t> memory_keys;
};

struct Times {
    double encoder = 0;
    double attention = 0;
    double decoder = 0;
    double memory = 0;
    int32_t encoder_statistics[encoder_stat::kCount] = {};
    int32_t attention_statistics[attention_stat::kCount] = {};
    int32_t decoder_statistics[decoder_stat::kCount] = {};
    int32_t memory_statistics[memory_stat::kCount] = {};
};

template <size_t N>
void add_statistics(int32_t (&sum)[N], const int32_t (&statistics)[N]) {
    for (size_t i = 0; i < N; i++) sum[i] += statistics[i];
}

class Tracker {
  public:
    Tracker(const Weights & weights, const Bundle & bundle, Steps * steps)
        : weights_(weights), bundle_(bundle), steps_(steps), objects_(static_cast<size_t>(bundle.objects)) {}

    // The bank: per object its conditioning frames' slots, then its ring of the previous frames' slots.
    bool allocate_bank() {
        for (const Prompt & prompt : bundle_.prompts) {
            ObjectState & object = objects_[static_cast<size_t>(prompt.object)];
            if (std::find(object.conditioning.begin(), object.conditioning.end(), prompt.frame) ==
                object.conditioning.end()) {
                object.conditioning.push_back(prompt.frame);
            }
        }
        int slots = 0;
        for (size_t o = 0; o < objects_.size(); o++) {
            ObjectState & object = objects_[o];
            if (object.conditioning.empty()) {
                fprintf(stderr, "object %zu has no prompt\n", o);
                return false;
            }
            if (static_cast<int>(object.conditioning.size()) > kMaximumConditioningFrames) {
                fprintf(stderr, "object %zu: more than %d prompted frames\n", o, kMaximumConditioningFrames);
                return false;
            }
            for (int frame : object.conditioning) object.conditioning_slots[frame] = slots++;
            object.first_tracked_slot = slots;
            slots += kTrackedSlots;
        }
        return rpc_succeeded(benzene_sam2_memory_bank(session(), static_cast<uint32_t>(slots)), "sam2_memory_bank");
    }

    // The prompts in order (add_new_points_or_box / add_new_mask), each frame's memory encoded as
    // propagate_in_video_preflight does; their results in `outputs` by frame and object.
    bool add_prompts(std::map<std::pair<int, int>, Decoded> * outputs) {
        for (const Prompt & prompt : bundle_.prompts) {
            if (!encode_frame(prompt.frame)) return false;
            Decoded decoded;
            if (prompt.mask != nullptr) {
                if (!decode(DecoderPrompt::kMask, prompt, false, &decoded)) return false;
            } else {
                const bool multimask = static_cast<int>(prompt.labels.size()) <= kMultimaskMaximumPoints;
                if (!attend(prompt.frame, prompt.object, true) ||
                    !decode(DecoderPrompt::kPoints, prompt, multimask, &decoded)) {
                    return false;
                }
            }
            ObjectState & object = objects_[static_cast<size_t>(prompt.object)];
            if (!encode_memory(object.conditioning_slots[prompt.frame], prompt.frame, prompt.object)) return false;
            object.pointers[prompt.frame].assign(decoded.obj_ptr, decoded.obj_ptr + kHidden);
            (*outputs)[{prompt.frame, prompt.object}] = std::move(decoded);
        }
        return true;
    }

    // Tracks frame `frame` for the objects not prompted on it.
    bool track(int frame, std::map<std::pair<int, int>, Decoded> * outputs) {
        for (int o = 0; o < bundle_.objects; o++) {
            ObjectState & object = objects_[static_cast<size_t>(o)];
            if (object.conditioning_slots.count(frame) != 0) continue;
            if (!encode_frame(frame) || !attend(frame, o, false)) return false;
            Decoded decoded;
            if (!decode(DecoderPrompt::kPoints, Prompt{}, true, &decoded)) return false;
            if (!encode_memory(object.first_tracked_slot + frame % kTrackedSlots, frame, o)) return false;
            object.tracked[frame] = true;
            object.pointers[frame].assign(decoded.obj_ptr, decoded.obj_ptr + kHidden);
            (*outputs)[{frame, o}] = std::move(decoded);
        }
        return true;
    }

    const Times & times() const { return times_; }

  private:
    bool encode_frame(int frame) {
        if (frame == current_frame_) return true;
        const bool steps = frame < steps_->frames;
        int32_t statistics[encoder_stat::kCount] = {};
        const double start = now_microseconds();
        const int error = benzene_sam2_image_encoder(
            session(), weights_.image_encoder, protocol::sam2::kImageEncoderReferences,
            bundle_.images + frame * kFrameBytes, static_cast<int>(kFrameBytes), steps ? steps_->embedding : nullptr,
            steps ? static_cast<int>(kEmbeddingValues) : 0,
            reinterpret_cast<uint16_t *>(steps ? steps_->feat_s0 : nullptr),
            steps ? static_cast<int>(kFeatS0Values) : 0,
            reinterpret_cast<uint16_t *>(steps ? steps_->feat_s1 : nullptr),
            steps ? static_cast<int>(kFeatS1Values) : 0, statistics, encoder_stat::kCount);
        times_.encoder += now_microseconds() - start;
        if (!rpc_succeeded(error, "sam2_image_encoder (frame %d)", frame)) return false;
        add_statistics(times_.encoder_statistics, statistics);
        if (steps) {
            steps_->embeddings.insert(steps_->embeddings.end(), steps_->embedding,
                                      steps_->embedding + kEmbeddingValues);
            steps_->feat_s0s.insert(steps_->feat_s0s.end(), steps_->feat_s0, steps_->feat_s0 + kFeatS0Values);
            steps_->feat_s1s.insert(steps_->feat_s1s.end(), steps_->feat_s1, steps_->feat_s1 + kFeatS1Values);
        }
        current_frame_ = frame;
        return true;
    }

    // _prepare_memory_conditioned_features: an initial conditioning frame (no memories), or the conditioning frames'
    // memories (t_pos 0, prompt order) and the tracked frames t - 6 .. t - 1 (t_pos 1 .. 6), the object pointers of
    // the conditioning frames up to t (distance t - frame) and of the tracked frames t - 1 .. t - 15.
    bool attend(int frame, int o, bool initial) {
        ObjectState & object = objects_[static_cast<size_t>(o)];
        std::vector<int32_t> slots;
        std::vector<int32_t> times;
        std::vector<float> pointers;
        std::vector<int32_t> distances;
        const int pointer_frames = std::min(bundle_.frames, kPointerFrames);
        if (!initial) {
            for (int t : object.conditioning) {
                slots.push_back(object.conditioning_slots[t]);
                times.push_back(0);
            }
            for (int t_pos = 1; t_pos < kMemoryFrames; t_pos++) {
                const int previous = frame - (kMemoryFrames - t_pos);
                if (object.tracked.count(previous) == 0) continue;
                slots.push_back(object.first_tracked_slot + previous % kTrackedSlots);
                times.push_back(t_pos);
            }
            for (int t : object.conditioning) {
                if (t > frame) continue;
                pointers.insert(pointers.end(), object.pointers[t].begin(), object.pointers[t].end());
                distances.push_back(frame - t);
            }
            for (int distance = 1; distance < pointer_frames; distance++) {
                const int t = frame - distance;
                if (t < 0) break;
                if (object.tracked.count(t) == 0) continue;
                pointers.insert(pointers.end(), object.pointers[t].begin(), object.pointers[t].end());
                distances.push_back(distance);
            }
        }
        const bool steps = frame < steps_->frames && !initial;
        int32_t statistics[attention_stat::kCount] = {};
        const double start = now_microseconds();
        const int error = benzene_sam2_memory_attention(
            session(), weights_.memory_attention, protocol::sam2::kMemoryAttentionReferences, slots.data(),
            static_cast<int>(slots.size()), times.data(), static_cast<int>(times.size()), pointers.data(),
            static_cast<int>(pointers.size()), distances.data(), static_cast<int>(distances.size()),
            static_cast<uint32_t>(std::max(pointer_frames - 1, 1)), steps ? steps_->conditioned : nullptr,
            steps ? static_cast<int>(kEmbeddingValues) : 0, statistics, attention_stat::kCount);
        times_.attention += now_microseconds() - start;
        if (!rpc_succeeded(error, "sam2_memory_attention (frame %d, object %d)", frame, o)) return false;
        add_statistics(times_.attention_statistics, statistics);
        if (steps) {
            steps_->conditioneds.insert(steps_->conditioneds.end(), steps_->conditioned,
                                        steps_->conditioned + kEmbeddingValues);
            steps_->conditioned_keys.push_back(frame * bundle_.objects + o);
        }
        return true;
    }

    bool decode(DecoderPrompt kind, const Prompt & prompt, bool multimask, Decoded * decoded) {
        decoded->low_res.resize(kLowResValues);
        int32_t statistics[decoder_stat::kCount] = {};
        const bool mask = kind == DecoderPrompt::kMask;
        const double start = now_microseconds();
        const int error = benzene_sam2_mask_decoder(
            session(), weights_.mask_decoder, protocol::sam2::kMaskDecoderReferences, static_cast<int32_t>(kind),
            prompt.points.data(), static_cast<int>(prompt.points.size()), prompt.labels.data(),
            static_cast<int>(prompt.labels.size()), mask ? prompt.mask : nullptr,
            mask ? static_cast<int>(kMaskBytes) : 0, multimask ? 1 : 0, decoded->low_res.data(),
            static_cast<int>(kLowResValues), decoded->ious, kMaskTokens, &decoded->chosen, &decoded->object_score,
            decoded->obj_ptr, kHidden, statistics, decoder_stat::kCount);
        times_.decoder += now_microseconds() - start;
        if (!rpc_succeeded(error, "sam2_mask_decoder")) return false;
        add_statistics(times_.decoder_statistics, statistics);
        return true;
    }

    bool encode_memory(int slot, int frame, int o) {
        const bool steps = frame < steps_->frames;
        int32_t statistics[memory_stat::kCount] = {};
        const double start = now_microseconds();
        const int error = benzene_sam2_memory_encoder(
            session(), weights_.memory_encoder, protocol::sam2::kMemoryEncoderReferences, static_cast<uint32_t>(slot),
            reinterpret_cast<uint16_t *>(steps ? steps_->memory : nullptr), steps ? kMemoryValues : 0, statistics,
            memory_stat::kCount);
        times_.memory += now_microseconds() - start;
        if (!rpc_succeeded(error, "sam2_memory_encoder (frame %d, object %d)", frame, o)) return false;
        add_statistics(times_.memory_statistics, statistics);
        if (steps) {
            steps_->memories.insert(steps_->memories.end(), steps_->memory, steps_->memory + kMemoryValues);
            steps_->memory_keys.push_back(frame * bundle_.objects + o);
        }
        return true;
    }

    const Weights & weights_;
    const Bundle & bundle_;
    Steps * steps_;
    std::vector<ObjectState> objects_;
    int current_frame_ = -1;
    Times times_;
};

bool allocate_steps(Steps * steps) {
    steps->embedding = static_cast<float *>(allocate_rpc_memory(kEmbeddingValues * 4));
    steps->feat_s0 = static_cast<_Float16 *>(allocate_rpc_memory(kFeatS0Values * 2));
    steps->feat_s1 = static_cast<_Float16 *>(allocate_rpc_memory(kFeatS1Values * 2));
    steps->conditioned = static_cast<float *>(allocate_rpc_memory(kEmbeddingValues * 4));
    steps->memory = static_cast<_Float16 *>(allocate_rpc_memory(static_cast<uint64_t>(kMemoryValues) * 2));
    return steps->embedding != nullptr && steps->feat_s0 != nullptr && steps->feat_s1 != nullptr &&
           steps->conditioned != nullptr && steps->memory != nullptr;
}

bool write_steps(const char * output, const Steps & steps) {
    return write_file(output, "embedding.f32", steps.embeddings.data(), steps.embeddings.size() * 4) &&
           write_file(output, "feat_s0.f16", steps.feat_s0s.data(), steps.feat_s0s.size() * 2) &&
           write_file(output, "feat_s1.f16", steps.feat_s1s.data(), steps.feat_s1s.size() * 2) &&
           write_file(output, "conditioned.f32", steps.conditioneds.data(), steps.conditioneds.size() * 4) &&
           write_file(output, "conditioned_keys.i32", steps.conditioned_keys.data(),
                      steps.conditioned_keys.size() * 4) &&
           write_file(output, "memories.f16", steps.memories.data(), steps.memories.size() * 2) &&
           write_file(output, "memory_keys.i32", steps.memory_keys.data(), steps.memory_keys.size() * 4);
}

void print_times(const Times & times, int frames, int calls) {
    const auto ms = [](int32_t microseconds) { return microseconds / 1e3; };
    printf("%d frames: image encoder %.0f ms (call %.0f) | ", frames,
           ms(times.encoder_statistics[encoder_stat::kTotalMicroseconds]), times.encoder / 1e3);
    print_block_stages(times.encoder_statistics);
    printf(" | patch embedding %.1f pooling %.1f neck %.1f\n",
           ms(times.encoder_statistics[encoder_stat::kPatchEmbeddingMicroseconds]),
           ms(times.encoder_statistics[encoder_stat::kPoolingMicroseconds]),
           ms(times.encoder_statistics[encoder_stat::kNeckMicroseconds]));
    const int32_t * a = times.attention_statistics;
    printf(
        "%d objects x frames: memory attention %.0f ms (call %.0f) | norms %.1f self %.1f + %.1f memory inputs %.1f "
        "cross %.1f + %.1f outputs %.1f mlp %.1f\n",
        calls, ms(a[attention_stat::kTotalMicroseconds]), times.attention / 1e3,
        ms(a[attention_stat::kNormsMicroseconds]), ms(a[attention_stat::kSelfProjectionsMicroseconds]),
        ms(a[attention_stat::kSelfAttentionMicroseconds]), ms(a[attention_stat::kMemoryInputsMicroseconds]),
        ms(a[attention_stat::kCrossProjectionsMicroseconds]), ms(a[attention_stat::kCrossAttentionMicroseconds]),
        ms(a[attention_stat::kOutputsMicroseconds]), ms(a[attention_stat::kMlpMicroseconds]));
    const int32_t * d = times.decoder_statistics;
    printf(
        "mask decoder %.0f ms (call %.0f) | prompt %.1f tokens %.1f image %.1f attention %.1f upscaling %.1f heads "
        "%.1f\n",
        ms(d[decoder_stat::kTotalMicroseconds]), times.decoder / 1e3, ms(d[decoder_stat::kPromptMicroseconds]),
        ms(d[decoder_stat::kTokenMicroseconds]), ms(d[decoder_stat::kImageMicroseconds]),
        ms(d[decoder_stat::kAttentionMicroseconds]), ms(d[decoder_stat::kUpscalingMicroseconds]),
        ms(d[decoder_stat::kHeadsMicroseconds]));
    const int32_t * m = times.memory_statistics;
    printf("memory encoder %.0f ms (call %.0f) | mask %.1f downsampler %.1f fuser %.1f output %.1f\n",
           ms(m[memory_stat::kTotalMicroseconds]), times.memory / 1e3, ms(m[memory_stat::kMaskMicroseconds]),
           ms(m[memory_stat::kDownsamplerMicroseconds]), ms(m[memory_stat::kFuserMicroseconds]),
           ms(m[memory_stat::kOutputMicroseconds]));
}

}  // namespace

int run_sam2(int argc, char ** argv) {
    const char * steps_text = nullptr;
    const Option options[] = {{"--steps", &steps_text}};
    if (!parse_command_line(argc, argv, 3, options, 1, "model.hexmodel bundle_dir out_dir [--steps frames]")) return 1;
    const char * model = argv[2];
    const char * output = argv[4];

    ModelTable table;
    if (!load_table_of_model(model, &table) || !make_directory(output)) return 1;
    Bundle bundle;
    Weights weights;
    Steps steps;
    if (!read_bundle(argv[3], &bundle) || !plan_weights(table, model, &weights)) return 1;
    if (steps_text != nullptr &&
        (!parse_integer(steps_text, "--steps", 1, bundle.frames, &steps.frames) || !allocate_steps(&steps))) {
        return 1;
    }
    const double load_start = now_microseconds();
    if (!load_ranges(&weights.range, 1, 0)) return 1;
    print_model_load(weights.range.bytes, 1, now_microseconds() - load_start);

    // propagate_in_video after the prompts: from the earliest prompted frame to the last frame
    Tracker tracker(weights, bundle, &steps);
    std::map<std::pair<int, int>, Decoded> outputs;
    if (!tracker.allocate_bank() || !tracker.add_prompts(&outputs)) return 1;
    int start = bundle.frames;
    for (const Prompt & prompt : bundle.prompts) start = std::min(start, prompt.frame);
    const double track_start = now_microseconds();
    int calls = 0;
    for (int frame = start; frame < bundle.frames; frame++) {
        if (stopped_by_signal()) return 1;
        const size_t before = outputs.size();
        if (!tracker.track(frame, &outputs)) return 1;
        calls += static_cast<int>(outputs.size() - before);
    }
    const double track_end = now_microseconds();

    // the low-res logits [frames from start][objects][kLowRes][kLowRes], per frame and object the IoU estimates, the
    // chosen mask token, the object score and the object pointer
    const int frames = bundle.frames - start;
    const int objects = bundle.objects;
    std::vector<float> low_res(static_cast<size_t>(frames) * objects * kLowResValues);
    std::vector<float> ious(static_cast<size_t>(frames) * objects * kMaskTokens);
    std::vector<int32_t> chosen(static_cast<size_t>(frames) * objects);
    std::vector<float> scores(static_cast<size_t>(frames) * objects);
    std::vector<float> pointers(static_cast<size_t>(frames) * objects * kHidden);
    for (const auto & [key, decoded] : outputs) {
        const size_t index = static_cast<size_t>(key.first - start) * objects + key.second;
        memcpy(&low_res[index * kLowResValues], decoded.low_res.data(), kLowResValues * 4);
        memcpy(&ious[index * kMaskTokens], decoded.ious, sizeof decoded.ious);
        chosen[index] = decoded.chosen;
        scores[index] = decoded.object_score;
        memcpy(&pointers[index * kHidden], decoded.obj_ptr, sizeof decoded.obj_ptr);
    }
    const std::string meta =
        std::to_string(start) + " " + std::to_string(frames) + " " + std::to_string(objects) + "\n";
    if (!write_file(output, "meta.txt", meta.data(), meta.size()) ||
        !write_file(output, "low_res.f32", low_res.data(), low_res.size() * 4) ||
        !write_file(output, "ious.f32", ious.data(), ious.size() * 4) ||
        !write_file(output, "chosen.i32", chosen.data(), chosen.size() * 4) ||
        !write_file(output, "scores.f32", scores.data(), scores.size() * 4) ||
        !write_file(output, "pointers.f32", pointers.data(), pointers.size() * 4) ||
        (steps.frames != 0 && !write_steps(output, steps))) {
        return 1;
    }
    printf("sam2 %d frames x %d objects: tracking %.0f ms (%.1f ms per frame)\n", frames, objects,
           (track_end - track_start) / 1e3, (track_end - track_start) / 1e3 / frames);
    print_times(tracker.times(), frames, calls);
    return 0;
}

}  // namespace benzene::host
