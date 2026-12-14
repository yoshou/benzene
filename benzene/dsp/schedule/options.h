#pragma once

#include <type_traits>

#include "dsp/schedule/list.h"

namespace benzene::schedule {

template <int kPriority>
struct OnDriver {};

template <int kPriority>
struct OnWorkers {};

struct Optional {};

template <int kParts>
struct Split {};

template <int kDepth>
struct Ring {};

template <class... Primitives>
struct Fuse {};

template <class... Stages>
struct Chain {};

namespace detail {

template <class Option>
constexpr int kSplit = 0;
template <int kParts>
constexpr int kSplit<Split<kParts>> = kParts;

template <class Option>
constexpr int kRing = 0;
template <int kDepth>
constexpr int kRing<Ring<kDepth>> = kDepth;

template <class Option>
constexpr bool kOnDriver = false;
template <int kPriority>
constexpr bool kOnDriver<OnDriver<kPriority>> = true;

template <class Option>
constexpr bool kOnWorkers = false;
template <int kPriority>
constexpr bool kOnWorkers<OnWorkers<kPriority>> = true;

template <class Option>
constexpr int kPriority = 0;
template <int kValue>
constexpr int kPriority<OnDriver<kValue>> = kValue;
template <int kValue>
constexpr int kPriority<OnWorkers<kValue>> = kValue;

template <class Option>
constexpr bool kOption = kOnDriver<Option> || kOnWorkers<Option> || std::is_same_v<Option, Optional> ||
                         kSplit<Option> > 0 || kRing<Option> > 0;

template <class Primitive>
struct PrimitivesOf {
    using Type = List<Primitive>;
};
template <class... Primitives>
struct PrimitivesOf<Fuse<Primitives...>> {
    using Type = List<Primitives...>;
};

}
}
