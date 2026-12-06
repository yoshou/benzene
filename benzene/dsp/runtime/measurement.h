#pragma once

#include <cstdint>
#include <type_traits>

#include "dsp/runtime/status.h"

namespace benzene::runtime {

class Session;

inline constexpr bool kMeasurement = BENZENE_MEASUREMENT;

struct NodeName {
    int parent;
    int label;
    int label_bytes;
    int occurrence;
    bool repeat;
};

struct GraphNames {
    const char * text;
    const NodeName * nodes;
    int count;
};

enum class Mark : uint8_t {
    kBegin,
    kEnd,
    kIterationBegin,
    kIterationEnd,
};

struct MeasuredGraph;

[[gnu::noinline]] void measure_mark(MeasuredGraph * graph, int node, Mark mark, int iteration);
[[gnu::noinline]] void measure_finish(MeasuredGraph * graph, bool completed);

class GraphMarks {
  public:
    GraphMarks() = default;
    explicit GraphMarks(MeasuredGraph * graph) : graph_(graph) {}

    [[gnu::always_inline]] void begin(int node) const { measure_mark(graph_, node, Mark::kBegin, 0); }
    [[gnu::always_inline]] void end(int node) const { measure_mark(graph_, node, Mark::kEnd, 0); }
    [[gnu::always_inline]] void iteration_begin(int node, int iteration) const {
        measure_mark(graph_, node, Mark::kIterationBegin, iteration);
    }
    [[gnu::always_inline]] void iteration_end(int node) const { measure_mark(graph_, node, Mark::kIterationEnd, 0); }
    [[gnu::always_inline]] void finish(bool completed) const { measure_finish(graph_, completed); }

  private:
    MeasuredGraph * graph_ = nullptr;
};

struct UnmeasuredMarks {
    [[gnu::always_inline]] void begin(int) const {}
    [[gnu::always_inline]] void end(int) const {}
    [[gnu::always_inline]] void iteration_begin(int, int) const {}
    [[gnu::always_inline]] void iteration_end(int) const {}
    [[gnu::always_inline]] void finish(bool) const {}
};

using Marks = std::conditional_t<kMeasurement, GraphMarks, UnmeasuredMarks>;

class Measurement;

class MeasuredCall {
  public:
    MeasuredCall(const Session & session, bool taken);
    ~MeasuredCall();
    MeasuredCall(const MeasuredCall &) = delete;
    MeasuredCall & operator=(const MeasuredCall &) = delete;

    GraphMarks marks(GraphNames names) const;

  private:
    Measurement * measurement_;
};

struct UnmeasuredCall {
    UnmeasuredCall(const Session &, bool) {}

    UnmeasuredMarks marks(GraphNames) const { return {}; }
};

using CallMeasurement = std::conditional_t<kMeasurement, MeasuredCall, UnmeasuredCall>;

Status select_measurement(const Session & session, const char * selections);
Status choose_measured_events(const Session & session, const uint32_t * events, int count);
Result<int> measured_totals(const Session & session, uint64_t * totals, int capacity);
Result<int> measured_names(const Session & session, uint8_t * text, int capacity);
void close_measurement(const Session & session);

}
