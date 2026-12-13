#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/models/loma/refiner.h"
#include "dsp/scalar/bilinear.h"
#include "dsp/schedule/graph.h"
#include "dsp/schedule/lane.h"
#include "dsp/schedule/pipeline.h"
#include "dsp/vector/lane_movement.h"
#include "dsp/vector/math.h"
#include "dsp/vector/vector.h"

namespace benzene::models::loma {

using scalar::bilinear_taps;
using scalar::BilinearTap;

constexpr int kMaximumContextChannels = 1024;

struct ContextArguments {
    const float * rows;
    int height;
    int width;
    int row_stride;
    int channels;
    const float * R;
    const float * Zq;
    const uint8_t * feature;
    int feature_channels;
    int output_height;
    int output_width;
    uint8_t * output;
    int output_channels;
    const BilinearTap * taps;
};

inline size_t horizontal_floats(int output_width, int channels) {
    return static_cast<size_t>(output_width) * channels;
}

struct ContextJob {
    const BilinearTap * columns;
    const BilinearTap * rows;
    const Vector<float> * R;
    const Vector<float> * Zq;
};

inline void horizontal_context_row(const ContextArguments & a, const ContextJob & job, int r, float * out) {
    const int groups = a.channels / 32;
    const float * row = a.rows + static_cast<size_t>(r) * a.width * a.row_stride;

    for (int j = 0; j < a.output_width; j++) {
        const BilinearTap column = job.columns[j];
        const Vector<float> a0 = Vector<float>::splat(column.l0);
        const Vector<float> a1 = Vector<float>::splat(column.l1);
        const float * x0 = row + static_cast<size_t>(column.i0) * a.row_stride;
        const float * x1 = row + static_cast<size_t>(column.i1) * a.row_stride;
        auto * h = vector::vectors(out + static_cast<size_t>(j) * a.channels);
        for (int g = 0; g < groups; g++) {
            const Vector<float> v0 = vector::load_unaligned(x0 + 32 * g);
            const Vector<float> v1 = vector::load_unaligned(x1 + 32 * g);
            h[g] = a0 * v0 + a1 * v1;
        }
    }
}

inline Vector<int32_t> context_words(Vector<float> t0, Vector<float> t1, Vector<float> b0, Vector<float> b1,
                                     Vector<float> R, Vector<float> Zq) {
    const Vector<float> v = b0 * t0 + b1 * t1;
    Vector<float> q = v * R + Zq;
    q = min(max(q, Vector<float>::zero()), 255.5f);
    return truncate_to_int32(q);
}

inline void vertical_context_row(const ContextArguments & a, const ContextJob & job, int i, const float * h0,
                                 const float * h1) {
    const BilinearTap row = job.rows[i];
    const Vector<float> b0 = Vector<float>::splat(row.l0);
    const Vector<float> b1 = Vector<float>::splat(row.l1);
    const Vector<int32_t> zero = Vector<int32_t>::zero();
    const int groups = a.channels / 32;
    const int tail = a.output_channels - a.feature_channels - a.channels;
    const auto * t0 = reinterpret_cast<const Vector<float> *>(h0);
    const auto * t1 = reinterpret_cast<const Vector<float> *>(h1);
    const size_t first_pixel = static_cast<size_t>(i) * a.output_width;

    const bool aligned = reinterpret_cast<uintptr_t>(a.output) % 128 == 0;
    if (aligned && a.feature != nullptr && a.feature_channels == 64 && a.channels == 32 && a.output_channels == 128) {
        const Mask first_half = Mask::first_bytes(64);
        for (int j = 0; j < a.output_width; j++) {
            const Vector<int32_t> words = context_words(t0[j], t1[j], b0, b1, job.R[0], job.Zq[0]);
            const Vector<uint8_t> codes =
                pack_to_uint8_saturating(reinterpret<int16_t>(zero), pack_to_int16_saturating(zero, words));
            const size_t pixel = first_pixel + j;
            const Vector<uint8_t> feature = vector::load_unaligned(a.feature + pixel * 64);
            vector::store(a.output + pixel * 128, select(first_half, feature, rotate_right_bytes(codes, 64)));
        }
        return;
    }

    if (aligned && a.feature == nullptr && a.channels % 128 == 0 && a.feature_channels % 128 == 0 && tail == 0) {
        for (int j = 0; j < a.output_width; j++) {
            const size_t pixel = first_pixel + j;
            uint8_t * out = a.output + pixel * a.output_channels + a.feature_channels;
            const Vector<float> * u0 = t0 + static_cast<size_t>(j) * groups;
            const Vector<float> * u1 = t1 + static_cast<size_t>(j) * groups;
            for (int v = 0; v < groups / 4; v++) {
                Vector<int32_t> words[4];
#pragma clang loop unroll(full)
                for (int k = 0; k < 4; k++) {
                    const int g = 4 * v + k;
                    words[k] = context_words(u0[g], u1[g], b0, b1, job.R[g], job.Zq[g]);
                }
                vector::store(out + 128 * v, pack_to_uint8_saturating(pack_to_int16_saturating(words[3], words[2]),
                                                                      pack_to_int16_saturating(words[1], words[0])));
            }
        }
        return;
    }

    for (int j = 0; j < a.output_width; j++) {
        const size_t pixel = first_pixel + j;
        uint8_t * out = a.output + pixel * a.output_channels;
        if (a.feature != nullptr) {
            memcpy(out, a.feature + pixel * a.feature_channels, a.feature_channels);
        }
        alignas(128) uint8_t codes[kMaximumContextChannels];
        for (int g = 0; g < groups; g++) {
            const Vector<int32_t> words =
                context_words(t0[static_cast<size_t>(j) * groups + g], t1[static_cast<size_t>(j) * groups + g], b0, b1,
                              job.R[g], job.Zq[g]);
            const Vector<uint8_t> bytes =
                pack_to_uint8_saturating(reinterpret<int16_t>(zero), pack_to_int16_saturating(zero, words));
            store_unaligned(codes + 32 * g, bytes);
        }
        memcpy(out + a.feature_channels, codes, a.channels);
        if (tail > 0) memset(out + a.feature_channels + a.channels, 0, tail);
    }
}

inline void context_band(const ContextArguments & a, const ContextJob & job, int band, float * horizontal) {
    const int first = a.output_height * band / kLanes;
    const int end = a.output_height * (band + 1) / kLanes;
    float * slots[2] = {horizontal, horizontal + horizontal_floats(a.output_width, a.channels)};
    int held[2] = {-1, -1};
    const size_t input_row_bytes = static_cast<size_t>(a.width) * a.row_stride * 4;
    const size_t feature_row_bytes = static_cast<size_t>(a.output_width) * a.feature_channels;

    for (int i = first; i < end; i++) {
        const BilinearTap row = job.rows[i];
        if (i + 1 < end) {
            const BilinearTap next = job.rows[i + 1];
            vector::prefetch_to_l2(a.rows + static_cast<size_t>(next.i1) * a.width * a.row_stride, 4096, 4096,
                                   static_cast<uint32_t>((input_row_bytes + 4095) / 4096));
            if (a.feature != nullptr) {
                vector::prefetch_to_l2(a.feature + static_cast<size_t>(i + 1) * feature_row_bytes, 4096, 4096,
                                       static_cast<uint32_t>((feature_row_bytes + 4095) / 4096));
            }
        }

        const float * h[2] = {nullptr, nullptr};
        const int needed[2] = {row.i0, row.i1};
        for (int n = 0; n < 2; n++) {
            const int s = held[0] == needed[n] ? 0 : held[1] == needed[n] ? 1 : -1;
            if (s >= 0) {
                h[n] = slots[s];
                continue;
            }

            const int victim = held[0] != needed[1 - n] ? 0 : 1;
            horizontal_context_row(a, job, needed[n], slots[victim]);
            held[victim] = needed[n];
            h[n] = slots[victim];
        }

        vertical_context_row(a, job, i, h[0], h[1]);
    }
}

struct ContextSlots : schedule::Staging<float> {
    static size_t count(const ContextArguments & a) {
        return 2 * horizontal_floats(a.output_width, a.channels) + 2 * static_cast<size_t>(a.channels);
    }
};

struct ContextBands {
    static constexpr schedule::Engine kEngine = schedule::Engine::kHvx;
    static void run(const ContextArguments & a, schedule::Unit unit, schedule::Local<ContextSlots> slots) {
        float * horizontal = slots.data;
        auto * quantizer = reinterpret_cast<Vector<float> *>(horizontal + 2 * horizontal_floats(a.output_width, a.channels));
        const int groups = a.channels / 32;
        for (int g = 0; g < groups; g++) {
            quantizer[g] = vector::load_unaligned(a.R + 32 * g);
            quantizer[groups + g] = vector::load_unaligned(a.Zq + 32 * g);
        }
        const ContextJob job{a.taps, a.taps + a.output_width, quantizer, quantizer + groups};
        context_band(a, job, unit.index, horizontal);
    }
};

using ContextSchedule = schedule::WorkerPipeline<ContextArguments, ContextBands, schedule::FixedUnits<kLanes>>;

struct ScaleTaps : schedule::Tensor<BilinearTap, schedule::Memory::kDdr> {
    static constexpr size_t bytes(const DetectorArguments & a) {
        return static_cast<size_t>(a.height + a.width) * sizeof(BilinearTap);
    }
    static constexpr size_t bytes(const DescriptorArguments & a) {
        return static_cast<size_t>(a.height + a.width) * sizeof(BilinearTap);
    }
};

template <class S, class Next>
ContextArguments context_arguments(const typename S::Arguments & a, const float * rows, const BilinearTap * taps,
                                   const uint8_t * feature, uint8_t * output) {
    const Size size = S::size(a);
    const Size next = Next::size(a);
    const Quantizer q = quantizer_of(a.weights[S::kContextQuantizer]);
    return {rows,         size.height, size.width,
            S::kContext,  S::kContext, q.R,
            q.Zq,         feature,     feature != nullptr ? 64 : Next::kInput / 2,
            next.height,  next.width,  output,
            Next::kInput, taps};
}

template <class S, class Next>
struct ContextTaps {
    static runtime::Status run(const schedule::Placed<typename S::Arguments, Writes<ScaleTaps>> & a) {
        const Size size = S::size(a);
        const Size next = Next::size(a);
        BilinearTap * taps = a.template write<ScaleTaps>();
        bilinear_taps(size.width, next.width, taps);
        bilinear_taps(size.height, next.height, taps + next.width);
        return {};
    }
};

template <class S, class Next>
struct ContextPlan {
    static ContextArguments plan(const typename S::Arguments & a) {
        return {.channels = S::kContext, .output_width = Next::size(a).width};
    }
};

template <class S, class Next>
struct ContextInPlace : ContextPlan<S, Next> {
    static ContextArguments of(const schedule::Placed<typename S::Arguments, Reads<ContextRows>, Reads<ScaleTaps>,
                                                      Updates<typename Next::Source>> & a) {
        return context_arguments<S, Next>(a, a.template read<ContextRows>(), a.template read<ScaleTaps>(), nullptr,
                                          a.template write<typename Next::Source>());
    }
};

template <class S, class Next, class Feature>
struct ContextWithFeature : ContextPlan<S, Next> {
    static ContextArguments of(const schedule::Placed<typename S::Arguments, Reads<ContextRows>, Reads<ScaleTaps>,
                                                      Reads<Feature>, Writes<typename Next::Source>> & a) {
        return context_arguments<S, Next>(a, a.template read<ContextRows>(), a.template read<ScaleTaps>(),
                                          a.template read<Feature>(), a.template write<typename Next::Source>());
    }
};

template <class S, class Next>
using InPlaceContext = schedule::Sequence<schedule::Serial<ContextTaps<S, Next>>,
                                          schedule::Bound<ContextSchedule, ContextInPlace<S, Next>>>;

template <class S, class Next, class Feature>
using FeatureContext = schedule::Sequence<schedule::Serial<ContextTaps<S, Next>>,
                                          schedule::Bound<ContextSchedule, ContextWithFeature<S, Next, Feature>>>;

}
