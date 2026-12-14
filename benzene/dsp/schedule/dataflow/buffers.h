#pragma once

#include <climits>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "dsp/schedule/primitive.h"
#include "dsp/schedule/storage.h"
#include "dsp/schedule/vtcm_layout.h"

namespace benzene::schedule {

template <class T, size_t kCount, int kSlots>
struct RingBuffer : Buffer<T, kCount> {
    static_assert(kSlots > 0 && kCount > 0, "empty ring");
    static_assert(kSlots <= 0 || kCount <= kVtcmBytes / sizeof(T) / kSlots, "ring exceeds VTCM");
    static constexpr int kDepth = kSlots;
};

struct BeforeUpdate {};

template <class B>
struct In<B, BeforeUpdate> : In<B> {};

template <class B>
struct Update {
    using Resource = B;
    typename B::Element * data;
};

template <class B>
struct Shared {
    using Resource = B;
    const typename B::Element * data;
};

struct Interval {
    int first;
    int end;
};

template <int kFactor, int kLeft = 0, int kRight = 0>
struct Downsample {
    static_assert(kFactor > 0 && kLeft >= 0 && kRight >= 0, "invalid sampling interval");
    static_assert(int64_t{kFactor} + kLeft + kRight <= INT_MAX);
    static constexpr int kWidth = kLeft + kFactor + kRight;
    static constexpr int kOffset = -kLeft;
    static constexpr int kStep = kFactor;

    static bool valid(const auto &, int source, int count, int depth) {
        return source <= INT_MAX - kWidth && count == source / kFactor + (source % kFactor != 0) && depth >= kWidth;
    }

    static Interval input(const auto &, int i, int n) {
        const int begin = i * kFactor - kLeft;
        const int end = i * kFactor + kFactor + kRight;
        return {begin < 0 ? 0 : begin, end < n ? end : n};
    }

    static Interval readers(const auto &, int i, int n) {
        const int end = (i + kLeft) / kFactor + 1;
        return {i > kRight ? (i - kRight) / kFactor : 0, end < n ? end : n};
    }
};

template <int kLeft = 1, int kRight = 1>
using Stencil = Downsample<1, kLeft, kRight>;

template <int kFactor>
struct Upsample {
    static_assert(kFactor > 0);
    static bool valid(const auto &, int source, int count, int) {
        return source <= INT_MAX / kFactor && source == count / kFactor + (count % kFactor != 0);
    }
    static Interval input(const auto &, int i, int) { return {i / kFactor, i / kFactor + 1}; }
    static Interval readers(const auto &, int i, int n) {
        const int end = (i + 1) * kFactor;
        return {i * kFactor, end < n ? end : n};
    }
};

template <class M>
struct Window {
    static Interval input(const auto & a, int i, int) { return {M::first(a, i), M::needed(a, i)}; }

    static bool valid(const auto & a, int source, int count, int depth) {
        Interval last{};
        for (int i = 0; i != count; ++i) {
            const auto current = input(a, i, source);
            if (current.first < last.first || current.first > last.end || current.end < last.end ||
                current.end > source || current.end <= current.first || current.end - current.first > depth)
                return false;
            last = current;
        }
        return last.end == source;
    }

    static Interval readers(const auto & a, int i, int n) {
        auto boundary = [=](auto includes) {
            int lo = 0;
            int hi = n;
            while (lo != hi) {
                const int mid = lo + (hi - lo) / 2;
                if (includes(mid))
                    lo = mid + 1;
                else
                    hi = mid;
            }
            return lo;
        };
        return {boundary([&](int j) { return M::needed(a, j) <= i; }),
                boundary([&](int j) { return M::first(a, j) <= i; })};
    }
};

template <class C, class P>
struct When {
    using Condition = C;
    using Parameter = P;
    P value;
    bool active;
};

namespace detail {

template <class B>
struct BufferOf<Update<B>> : BufferOf<Out<B>> {};
template <class B>
struct BufferOf<Shared<B>> : BufferOf<Out<B>> {};
template <class C, class P>
struct BufferOf<When<C, P>> : BufferOf<P> {
    static_assert(kInput<P>, "only inputs can be guarded");
};

template <class P>
constexpr bool kGuarded = false;
template <class C, class P>
constexpr bool kGuarded<When<C, P>> = true;

template <class C>
bool active(const auto & a) {
    if constexpr (std::is_void_v<C>)
        return true;
    else
        return C::active(a);
}

template <class B>
constexpr int kSlots = [] {
    if constexpr (requires { B::kDepth; }) return B::kDepth;
    return 1;
}();

template <class R>
constexpr bool enabled(const auto & a) {
    if constexpr (requires { R::active(a); }) return R::active(a);
    return true;
}

template <class B>
int slots(const auto & a) {
    if constexpr (requires { B::depth(a); }) return B::depth(a);
    return kSlots<B>;
}

template <class B>
size_t pitch(const auto & a) {
    if constexpr (requires { B::kCount; })
        return B::kCount;
    else {
        const auto count = B::stride(a);
        return count > 0 ? count : 0;
    }
}

}
}
