#include "dsp/runtime/measurement.h"

#include <atomic>
#include <cstring>
#include <utility>

#include <HAP_perf.h>
#include <qurt.h>

#include "dsp/runtime/session.h"

namespace benzene::runtime {

struct Clock {
    uint64_t ticks;
    uint64_t pcycles;
};

namespace {

[[gnu::always_inline]] inline Clock read_clock() {
    return {HAP_perf_get_qtimer_count(), HAP_perf_get_pcycles()};
}

using protocol::measurement::kCounters;
using protocol::measurement::kHighestEvent;
using protocol::measurement::kMaximumSelections;
using protocol::measurement::kMaximumSets;
using protocol::measurement::Resolution;
namespace record_part = protocol::measurement::record_part;
namespace selection_part = protocol::measurement::selection_part;
namespace totals_part = protocol::measurement::totals_part;

constexpr int kMaximumGraphs = 64;
constexpr int kMaximumNodes = 4096;
constexpr int kMaximumDepth = 16;
constexpr int kMaximumRecords = 4096;
constexpr int kMaximumNotes = 4096;
constexpr int kMaximumSelectionBytes = 16384;
constexpr int kMarks = 4;
constexpr int kKeyBits = 16;
constexpr int kHighestIndex = (1 << kKeyBits) - 1;

struct Counters {
    uint32_t values[kCounters];
};

struct Amounts {
    uint64_t intervals;
    uint64_t ticks;
    uint64_t pcycles;
    uint64_t counters[kCounters];
};

struct Record {
    uint64_t key;
    int set;
    bool first;
    int next;
    Amounts committed;
    Amounts pending;
};

enum class Narrowing : uint8_t {
    kAll,
    kOne,
    kEach,
};

struct Element {
    int label;
    int label_bytes;
    int occurrence;
    Narrowing narrowing;
    int index;
};

struct Narrowed {
    int node;
    Narrowing narrowing;
    int index;
};

struct Selection {
    bool call;
    int graph;
    int graph_bytes;
    Element elements[kMaximumDepth];
    int depth;
    bool range;
    Element from;
    Element to;
    Resolution resolution;
    Narrowed narrowed[kMaximumDepth];
    int narrowed_count;
    bool open;
    int open_record;
    Clock started;
    Counters started_counters;
    uint64_t unclosed;
    uint64_t invalid;
    uint64_t dropped;
    uint64_t first_runs;
    uint64_t runs[kMaximumSets];
    int first_record;
    int last_record;
    int hint;
    int record_count;
};

struct Note {
    Clock clock;
    MeasuredGraph * graph;
    int iteration;
    int node;
    Mark mark;
};

struct EventSet {
    uint32_t configuration;
    uint32_t events;
    uint32_t events_high;
};

struct At {
    int node;
    Mark mark;
};

[[gnu::always_inline]] inline Counters read_counters() {
    return {{qurt_pmu_get(QURT_PMUCNT0), qurt_pmu_get(QURT_PMUCNT1), qurt_pmu_get(QURT_PMUCNT2),
             qurt_pmu_get(QURT_PMUCNT3), qurt_pmu_get(QURT_PMUCNT4), qurt_pmu_get(QURT_PMUCNT5),
             qurt_pmu_get(QURT_PMUCNT6), qurt_pmu_get(QURT_PMUCNT7)}};
}

EventSet event_set(const uint32_t * events) {
    EventSet set{};
    for (int k = 0; k < kCounters; k++) {
        set.configuration |= ((events[k] >> 8) & 3u) << (2 * k);
        const uint32_t low = events[k] & 0xffu;
        if (k < kCounters / 2) {
            set.events |= low << (8 * k);
        } else {
            set.events_high |= low << (8 * (k - kCounters / 2));
        }
    }
    return set;
}

void program(const EventSet & set) {
    qurt_pmu_enable(0);
    qurt_pmu_set(QURT_PMUCFG, set.configuration);
    qurt_pmu_set(QURT_PMUEVTCFG, set.events);
    qurt_pmu_set(QURT_PMUEVTCFG1, set.events_high);
    qurt_pmu_enable(1);
}

bool programmed(const EventSet & set) {
    return qurt_pmu_get(QURT_PMUCFG) == set.configuration && qurt_pmu_get(QURT_PMUEVTCFG) == set.events &&
           qurt_pmu_get(QURT_PMUEVTCFG1) == set.events_high;
}

void add(Amounts & sum, const Amounts & amounts) {
    sum.intervals += amounts.intervals;
    sum.ticks += amounts.ticks;
    sum.pcycles += amounts.pcycles;
    for (int k = 0; k < kCounters; k++) sum.counters[k] += amounts.counters[k];
}

bool digit(char c) {
    return c >= '0' && c <= '9';
}

bool same(const char * text, int bytes, const char * other, int other_bytes) {
    return bytes == other_bytes && memcmp(text, other, static_cast<size_t>(bytes)) == 0;
}

class Writer {
  public:
    Writer(uint8_t * text, int capacity) : text_(text), capacity_(capacity) {}

    void put(char c) {
        if (bytes_ < capacity_) text_[bytes_] = static_cast<uint8_t>(c);
        bytes_++;
    }
    void put(const char * text, int bytes) {
        for (int k = 0; k < bytes; k++) put(text[k]);
    }
    void put_number(int value) {
        char digits[12];
        int count = 0;
        do {
            digits[count++] = static_cast<char>('0' + value % 10);
            value /= 10;
        } while (value > 0);
        while (count > 0) put(digits[--count]);
    }
    int bytes() const { return bytes_; }

  private:
    uint8_t * text_;
    int capacity_;
    int bytes_ = 0;
};

void put_path(Writer & writer, const GraphNames & names, int node) {
    const NodeName & name = names.nodes[node];
    if (name.parent >= 0) {
        put_path(writer, names, name.parent);
        writer.put('/');
    }
    writer.put(names.text + name.label, name.label_bytes);
    if (name.occurrence > 1) {
        writer.put('#');
        writer.put_number(name.occurrence);
    }
}

}

struct MeasuredGraph {
    struct NodeMarks {
        uint32_t opens[kMarks];
        uint32_t closes[kMarks];
        bool tracked;
    };

    GraphNames names{};
    uint8_t * marked = nullptr;
    NodeMarks * marks = nullptr;
    int * iterations = nullptr;
    uint32_t selected = 0;
    uint64_t runs = 0;
    int set = 0;
    bool first = false;
    bool running = false;
};

class Measurement {
  public:
    Status select(const Session & session, const char * selections) {
        if (!take_for(session)) return std::unexpected(Error::kBadParameter);
        const Status selected = select_taken(selections);
        if (!selected) clear();
        release();
        return selected;
    }

    Status choose_events(const Session & session, const uint32_t * events, int count) {
        if (count < 0 || count % kCounters != 0 || count / kCounters > kMaximumSets) {
            return std::unexpected(Error::kBadParameter);
        }
        for (int k = 0; k < count; k++) {
            if (events[k] > kHighestEvent) return std::unexpected(Error::kBadParameter);
        }
        if (!take_for(session)) return std::unexpected(Error::kBadParameter);
        set_count_ = count / kCounters;
        for (int s = 0; s < set_count_; s++) sets_[s] = event_set(events + s * kCounters);
        clear_totals();
        release();
        return {};
    }

    Result<int> totals(const Session & session, uint64_t * totals, int capacity) {
        if (!take_for(session)) return std::unexpected(Error::kBadParameter);
        const int sets = set_count_ > 0 ? set_count_ : 1;
        const int counters = set_count_ > 0 ? kCounters : 0;
        int length = totals_part::kCount;
        for (int s = 0; s < selection_count_; s++) {
            length += selection_part::kCount + sets + selections_[s].record_count * (record_part::kCount + counters);
        }
        if (length <= capacity) {
            uint64_t * at = totals;
            at[totals_part::kSets] = static_cast<uint64_t>(sets);
            at[totals_part::kCounters] = static_cast<uint64_t>(counters);
            at[totals_part::kSelections] = static_cast<uint64_t>(selection_count_);
            at[totals_part::kUnmeasuredRuns] = unmeasured_runs_;
            at += totals_part::kCount;
            for (int s = 0; s < selection_count_; s++) {
                const Selection & selection = selections_[s];
                at[selection_part::kResolution] = static_cast<uint64_t>(selection.resolution);
                at[selection_part::kUnclosed] = selection.unclosed;
                at[selection_part::kInvalid] = selection.invalid;
                at[selection_part::kDropped] = selection.dropped;
                at[selection_part::kFirstRuns] = selection.first_runs;
                at[selection_part::kRecords] = static_cast<uint64_t>(selection.record_count);
                at += selection_part::kCount;
                for (int set = 0; set < sets; set++) *at++ = selection.runs[set];
                for (int r = selection.first_record; r >= 0; r = records_[r].next) {
                    const Record & record = records_[r];
                    at[record_part::kKey] = record.key;
                    at[record_part::kSet] = static_cast<uint64_t>(record.set);
                    at[record_part::kFirst] = record.first ? 1 : 0;
                    at[record_part::kIntervals] = record.committed.intervals;
                    at[record_part::kNanoseconds] = record.committed.ticks * 10000 / 192;
                    at[record_part::kPcycles] = record.committed.pcycles;
                    at += record_part::kCount;
                    for (int k = 0; k < counters; k++) *at++ = record.committed.counters[k];
                }
            }
            clear_totals();
        }
        release();
        return length;
    }

    Result<int> names(const Session & session, uint8_t * text, int capacity) {
        if (!take_for(session)) return std::unexpected(Error::kBadParameter);
        Writer writer(text, capacity);
        for (int g = 0; g < graph_count_; g++) {
            const GraphNames & names = graphs_[g].names;
            for (int node = 0; node < names.count; node++) {
                put_path(writer, names, node);
                if (names.nodes[node].repeat) writer.put("\trepeat", 7);
                writer.put('\n');
            }
        }
        release();
        return writer.bytes();
    }

    void close_session(const Session & session) {
        while (!take()) {}
        if (owner_ == session.identity()) {
            clear();
            set_count_ = 0;
            owner_ = nullptr;
        }
        release();
    }

    bool begin_call(const Session & session) {
        if (!armed_ || !take()) return false;
        if (owner_ != session.identity()) {
            release();
            return false;
        }
        const bool first = calls_ == 0;
        calls_++;
        uint32_t opening = 0;
        for (uint32_t bits = calls_selected_; bits != 0; bits &= bits - 1) {
            Selection & selection = selections_[__builtin_ctz(bits)];
            if (first) {
                selection.first_runs++;
            } else {
                selection.runs[0]++;
            }
            const int record = record_of(selection, 0, 0, first);
            if (record < 0) {
                selection.dropped++;
                continue;
            }
            selection.open_record = record;
            opening |= bits & (~bits + 1);
        }
        if (opening != 0) {
            const Clock now = read_clock();
            for (uint32_t bits = opening; bits != 0; bits &= bits - 1) {
                Selection & selection = selections_[__builtin_ctz(bits)];
                selection.open = true;
                selection.started = now;
                selection.started_counters = {};
            }
        }
        return true;
    }

    void end_call() {
        if (calls_selected_ != 0) {
            const Clock now = read_clock();
            for (uint32_t bits = calls_selected_; bits != 0; bits &= bits - 1) {
                Selection & selection = selections_[__builtin_ctz(bits)];
                close(selection, now, {});
                settle(selection, true);
            }
        }
        apply_notes();
        for (int g = 0; g < graph_count_; g++) {
            if (graphs_[g].running) abandon(graphs_[g]);
        }
        release();
    }

    GraphMarks marks(const GraphNames & names) {
        MeasuredGraph * graph = graph_of(names);
        if (graph == nullptr || graph->selected == 0) return {};
        return GraphMarks(graph);
    }

    void note(MeasuredGraph & graph, int node, Mark mark, int iteration, Clock now) {
        if (node == 0 && mark == Mark::kBegin) {
            if (graph.running) {
                apply_notes();
                abandon(graph);
            }
            begin_run(graph);
            now = read_clock();
        }
        if (note_count_ == kMaximumNotes) {
            apply_notes();
            now = read_clock();
        }
        notes_[note_count_] = Note{now, &graph, iteration, node, mark};
        if (set_count_ > 0) note_counters_[note_count_] = read_counters();
        note_count_++;
        if (node == 0 && mark == Mark::kEnd) {
            graph.running = false;
            apply_notes();
        }
    }

    void fail(MeasuredGraph & graph) {
        if (!graph.running) return;
        apply_notes();
        abandon(graph);
    }

  private:
    bool take() {
        int idle = 0;
        return busy_.compare_exchange_strong(idle, 1);
    }

    bool take_for(const Session & session) {
        if (!take()) return false;
        if (owner_ == nullptr) owner_ = session.identity();
        if (owner_ == session.identity()) return true;
        release();
        return false;
    }

    void release() { busy_.store(0); }

    void clear() {
        armed_ = false;
        selection_count_ = 0;
        calls_selected_ = 0;
        for (int g = 0; g < graph_count_; g++) graphs_[g] = MeasuredGraph{};
        graph_count_ = 0;
        node_count_ = 0;
        unmeasured_runs_ = 0;
        record_count_ = 0;
        note_count_ = 0;
        calls_ = 0;
    }

    void clear_totals() {
        for (int s = 0; s < selection_count_; s++) {
            Selection & selection = selections_[s];
            selection.unclosed = 0;
            selection.invalid = 0;
            selection.dropped = 0;
            selection.first_runs = 0;
            for (uint64_t & runs : selection.runs) runs = 0;
            selection.first_record = -1;
            selection.last_record = -1;
            selection.hint = -1;
            selection.record_count = 0;
        }
        record_count_ = 0;
        note_count_ = 0;
        unmeasured_runs_ = 0;
    }

    Status select_taken(const char * selections) {
        clear();
        const size_t bytes = strlen(selections);
        if (bytes > kMaximumSelectionBytes) return std::unexpected(Error::kBadParameter);
        memcpy(text_, selections, bytes + 1);
        const int end = static_cast<int>(bytes);
        int begin = 0;
        for (int at = 0; at <= end; at++) {
            if (at < end && text_[at] != '\n') continue;
            const int line_end = at > begin && text_[at - 1] == '\r' ? at - 1 : at;
            if (line_end > begin) {
                if (selection_count_ == kMaximumSelections) return std::unexpected(Error::kBadParameter);
                Selection & selection = selections_[selection_count_];
                parse(selection, begin, line_end);
                if (selection.call) calls_selected_ |= uint32_t{1} << selection_count_;
                selection_count_++;
            }
            begin = at + 1;
        }
        armed_ = true;
        return {};
    }

    bool parse_element(int begin, int end, bool narrows, Element & element) const {
        const char * text = text_;
        element = {begin, 0, 1, Narrowing::kAll, 0};
        if (narrows && end > begin && text[end - 1] == ']') {
            int open = end - 1;
            while (open > begin && text[open] != '[') open--;
            if (text[open] != '[' || open + 1 == end - 1) return false;
            if (open + 3 == end && text[open + 1] == '*') {
                element.narrowing = Narrowing::kEach;
            } else {
                int index = 0;
                for (int at = open + 1; at < end - 1; at++) {
                    if (!digit(text[at]) || index > kHighestIndex) return false;
                    index = index * 10 + (text[at] - '0');
                }
                if (index > kHighestIndex) return false;
                element.narrowing = Narrowing::kOne;
                element.index = index;
            }
            end = open;
        }
        int hash = end - 1;
        while (hash > begin && digit(text[hash])) hash--;
        if (hash > begin && hash < end - 1 && text[hash] == '#') {
            int occurrence = 0;
            for (int at = hash + 1; at < end; at++) {
                if (occurrence > kHighestIndex) return false;
                occurrence = occurrence * 10 + (text[at] - '0');
            }
            if (occurrence < 1) return false;
            element.occurrence = occurrence;
            end = hash;
        }
        element.label_bytes = end - begin;
        return element.label_bytes > 0;
    }

    void parse(Selection & selection, int begin, int end) {
        selection = Selection{};
        selection.first_record = -1;
        selection.last_record = -1;
        selection.hint = -1;
        const char * text = text_;
        if (same(text + begin, end - begin, "call", 4)) {
            selection.call = true;
            selection.resolution = Resolution::kResolved;
            return;
        }
        selection.resolution = Resolution::kMalformed;
        int parts[kMaximumDepth + 1][2];
        int count = 0;
        int depth = 0;
        int part = begin;
        for (int at = begin; at <= end; at++) {
            const char c = at < end ? text[at] : '/';
            if (c == '<' || c == '(' || c == '[') depth++;
            if (c == '>' || c == ')' || c == ']') depth--;
            if (depth < 0) return;
            if (c != '/' || depth != 0) continue;
            if (count == kMaximumDepth + 1 || at == part) return;
            parts[count][0] = part;
            parts[count][1] = at;
            count++;
            part = at + 1;
        }
        if (depth != 0) return;
        selection.graph = parts[0][0];
        selection.graph_bytes = parts[0][1] - parts[0][0];
        for (int k = 1; k < count; k++) {
            const int part_begin = parts[k][0];
            const int part_end = parts[k][1];
            int dots = -1;
            int inner = 0;
            for (int at = part_begin; at + 1 < part_end && dots < 0; at++) {
                if (text[at] == '<' || text[at] == '(' || text[at] == '[') inner++;
                if (text[at] == '>' || text[at] == ')' || text[at] == ']') inner--;
                if (inner == 0 && text[at] == '.' && text[at + 1] == '.') dots = at;
            }
            if (dots >= 0) {
                if (k != count - 1 || (dots == part_begin && dots + 2 == part_end)) return;
                if (dots > part_begin && !parse_element(part_begin, dots, false, selection.from)) return;
                if (dots + 2 < part_end && !parse_element(dots + 2, part_end, false, selection.to)) return;
                selection.range = true;
            } else if (!parse_element(part_begin, part_end, true, selection.elements[selection.depth++])) {
                return;
            }
        }
        selection.resolution = Resolution::kUnresolved;
    }

    int child_of(const GraphNames & names, int parent, const Element & element) const {
        const char * text = text_;
        for (int node = parent + 1; node < names.count; node++) {
            const NodeName & name = names.nodes[node];
            if (name.parent == parent && name.occurrence == element.occurrence &&
                same(names.text + name.label, name.label_bytes, text + element.label, element.label_bytes)) {
                return node;
            }
        }
        return -1;
    }

    static void set_mark(MeasuredGraph & graph, At at, uint32_t bit, bool opens) {
        MeasuredGraph::NodeMarks & marks = graph.marks[at.node];
        (opens ? marks.opens : marks.closes)[std::to_underlying(at.mark)] |= bit;
        graph.marked[at.node] |= static_cast<uint8_t>(1u << std::to_underlying(at.mark));
    }

    void resolve(Selection & selection, MeasuredGraph & graph, uint32_t bit) {
        if (selection.call) return;
        if (selection.resolution != Resolution::kUnresolved && selection.resolution != Resolution::kResolved) return;
        const GraphNames & names = graph.names;
        const NodeName & root = names.nodes[0];
        if (!same(names.text + root.label, root.label_bytes, text_ + selection.graph, selection.graph_bytes)) {
            return;
        }
        if (selection.resolution == Resolution::kResolved) {
            selection.resolution = Resolution::kAmbiguous;
            return;
        }
        int node = 0;
        selection.narrowed_count = 0;
        for (int k = 0; k < selection.depth; k++) {
            const Element & element = selection.elements[k];
            const int child = child_of(names, node, element);
            if (child < 0 || (element.narrowing != Narrowing::kAll && !names.nodes[child].repeat)) {
                selection.resolution = Resolution::kNoPath;
                return;
            }
            if (element.narrowing != Narrowing::kAll) {
                selection.narrowed[selection.narrowed_count++] = {child, element.narrowing, element.index};
            }
            node = child;
        }
        At opened{};
        At closed{};
        if (!selection.range) {
            const bool iterated =
                selection.depth > 0 && selection.elements[selection.depth - 1].narrowing != Narrowing::kAll;
            opened = {node, iterated ? Mark::kIterationBegin : Mark::kBegin};
            closed = {node, iterated ? Mark::kIterationEnd : Mark::kEnd};
        } else {
            const bool repeat = names.nodes[node].repeat;
            const bool from_named = selection.from.label_bytes > 0;
            const bool to_named = selection.to.label_bytes > 0;
            const int from = from_named ? child_of(names, node, selection.from) : -1;
            const int to = to_named ? child_of(names, node, selection.to) : -1;
            if ((from_named && from < 0) || (to_named && to < 0) || (from_named && to_named && from >= to)) {
                selection.resolution = Resolution::kNoPath;
                return;
            }
            opened = from_named ? At{from, Mark::kEnd} : At{node, repeat ? Mark::kIterationBegin : Mark::kBegin};
            closed = to_named ? At{to, Mark::kEnd} : At{node, repeat ? Mark::kIterationEnd : Mark::kEnd};
        }
        set_mark(graph, opened, bit, true);
        set_mark(graph, closed, bit, false);
        for (int k = 0; k < selection.narrowed_count; k++) {
            const int narrowed = selection.narrowed[k].node;
            graph.marks[narrowed].tracked = true;
            graph.marked[narrowed] |= static_cast<uint8_t>(1u << std::to_underlying(Mark::kIterationBegin));
        }
        graph.selected |= bit;
        selection.resolution = Resolution::kResolved;
    }

    MeasuredGraph * graph_of(const GraphNames & names) {
        for (int g = 0; g < graph_count_; g++) {
            if (graphs_[g].names.nodes == names.nodes) return &graphs_[g];
        }
        if (graph_count_ == kMaximumGraphs || names.count > kMaximumNodes - node_count_) {
            unmeasured_runs_++;
            return nullptr;
        }
        MeasuredGraph & graph = graphs_[graph_count_];
        const size_t count = static_cast<size_t>(names.count);
        graph.marked = marked_ + node_count_;
        graph.marks = node_marks_ + node_count_;
        graph.iterations = iterations_ + node_count_;
        node_count_ += names.count;
        memset(graph.marked, 0, count * sizeof(uint8_t));
        memset(graph.marks, 0, count * sizeof(MeasuredGraph::NodeMarks));
        memset(graph.iterations, 0, count * sizeof(int));
        graph.names = names;
        graph_count_++;
        for (int s = 0; s < selection_count_; s++) resolve(selections_[s], graph, uint32_t{1} << s);
        if (graph.selected != 0) {
            graph.marked[0] |=
                static_cast<uint8_t>((1u << std::to_underlying(Mark::kBegin)) | (1u << std::to_underlying(Mark::kEnd)));
        }
        return &graph;
    }

    static bool matches(const Record & record, uint64_t key, int set, bool first) {
        return record.key == key && record.set == set && record.first == first;
    }

    int record_of(Selection & selection, uint64_t key, int set, bool first) {
        if (selection.hint >= 0) {
            const Record & hint = records_[selection.hint];
            if (matches(hint, key, set, first)) return selection.hint;
            if (hint.next >= 0 && matches(records_[hint.next], key, set, first)) return selection.hint = hint.next;
        }
        for (int r = selection.first_record; r >= 0; r = records_[r].next) {
            if (matches(records_[r], key, set, first)) return selection.hint = r;
        }
        if (record_count_ == kMaximumRecords) return -1;
        const int r = record_count_++;
        records_[r] = Record{key, set, first, -1, {}, {}};
        if (selection.last_record >= 0) {
            records_[selection.last_record].next = r;
        } else {
            selection.first_record = r;
        }
        selection.last_record = r;
        selection.record_count++;
        return selection.hint = r;
    }

    bool prepare(const MeasuredGraph & graph, Selection & selection) {
        if (selection.open) {
            selection.unclosed++;
            selection.open = false;
        }
        uint64_t key = 0;
        for (int k = 0; k < selection.narrowed_count; k++) {
            const Narrowed & narrowed = selection.narrowed[k];
            const int index = graph.iterations[narrowed.node];
            if (narrowed.narrowing == Narrowing::kOne && index != narrowed.index) return false;
            if (narrowed.narrowing == Narrowing::kEach) {
                key = (key << kKeyBits) | static_cast<uint64_t>(index & kHighestIndex);
            }
        }
        const int record = record_of(selection, key, graph.set, graph.first);
        if (record < 0) {
            selection.dropped++;
            return false;
        }
        selection.open_record = record;
        return true;
    }

    void close(Selection & selection, const Clock & clock, const Counters & counters) {
        if (!selection.open) return;
        Amounts & amounts = records_[selection.open_record].pending;
        amounts.intervals++;
        amounts.ticks += clock.ticks - selection.started.ticks;
        amounts.pcycles += clock.pcycles - selection.started.pcycles;
        for (int k = 0; k < kCounters; k++) {
            amounts.counters[k] += static_cast<uint32_t>(counters.values[k] - selection.started_counters.values[k]);
        }
        selection.open = false;
    }

    void apply(const MeasuredGraph & graph, uint32_t closes, uint32_t opens, const Clock & clock,
               const Counters & counters) {
        for (uint32_t bits = closes; bits != 0; bits &= bits - 1) {
            close(selections_[__builtin_ctz(bits)], clock, counters);
        }
        for (uint32_t bits = opens; bits != 0; bits &= bits - 1) {
            Selection & selection = selections_[__builtin_ctz(bits)];
            if (!prepare(graph, selection)) continue;
            selection.open = true;
            selection.started = clock;
            selection.started_counters = counters;
        }
    }

    void apply_note(const Note & note, const Counters & counters) {
        MeasuredGraph & graph = *note.graph;
        const int m = std::to_underlying(note.mark);
        const MeasuredGraph::NodeMarks & marks = graph.marks[note.node];
        if (note.mark == Mark::kIterationBegin && marks.tracked) graph.iterations[note.node] = note.iteration;
        if (note.node == 0 && note.mark == Mark::kBegin) start_run(graph);
        apply(graph, marks.closes[m], marks.opens[m], note.clock, counters);
        if (note.node == 0 && note.mark == Mark::kEnd) finish_run(graph);
    }

    void apply_notes() {
        if (note_count_ == 0) return;
        const bool counting = set_count_ > 0;
        const Clock applying = read_clock();
        const Counters applying_counters = counting ? read_counters() : Counters{};
        for (int k = 0; k < note_count_; k++) apply_note(notes_[k], counting ? note_counters_[k] : Counters{});
        note_count_ = 0;
        const Counters applied_counters = counting ? read_counters() : Counters{};
        const Clock applied = read_clock();
        for (int s = 0; s < selection_count_; s++) {
            Selection & selection = selections_[s];
            if (!selection.open) continue;
            selection.started.ticks += applied.ticks - applying.ticks;
            selection.started.pcycles += applied.pcycles - applying.pcycles;
            if (selection.call) continue;
            for (int k = 0; k < kCounters; k++) {
                selection.started_counters.values[k] += applied_counters.values[k] - applying_counters.values[k];
            }
        }
    }

    void settle(Selection & selection, bool valid) {
        for (int r = selection.first_record; r >= 0; r = records_[r].next) {
            Record & record = records_[r];
            if (valid) {
                add(record.committed, record.pending);
            } else {
                selection.invalid += record.pending.intervals;
            }
            record.pending = {};
        }
    }

    void begin_run(MeasuredGraph & graph) {
        graph.running = true;
        graph.first = graph.runs == 0;
        graph.set = graph.first || set_count_ == 0 ? 0 : static_cast<int>((graph.runs - 1) % set_count_);
        graph.runs++;
        if (set_count_ > 0) program(sets_[graph.set]);
    }

    void start_run(MeasuredGraph & graph) {
        for (uint32_t bits = graph.selected; bits != 0; bits &= bits - 1) {
            Selection & selection = selections_[__builtin_ctz(bits)];
            if (graph.first) {
                selection.first_runs++;
            } else {
                selection.runs[graph.set]++;
            }
        }
    }

    void finish_run(MeasuredGraph & graph) {
        const bool valid = set_count_ == 0 || programmed(sets_[graph.set]);
        for (uint32_t bits = graph.selected; bits != 0; bits &= bits - 1) {
            Selection & selection = selections_[__builtin_ctz(bits)];
            if (selection.open) {
                selection.unclosed++;
                selection.open = false;
            }
            settle(selection, valid);
        }
    }

    void abandon(MeasuredGraph & graph) {
        for (uint32_t bits = graph.selected; bits != 0; bits &= bits - 1) {
            Selection & selection = selections_[__builtin_ctz(bits)];
            if (selection.open) {
                selection.unclosed++;
                selection.open = false;
            }
            settle(selection, false);
        }
        graph.running = false;
    }

    std::atomic<int> busy_{0};
    const void * owner_ = nullptr;
    bool armed_ = false;
    char text_[kMaximumSelectionBytes + 1] = {};
    Selection selections_[kMaximumSelections] = {};
    int selection_count_ = 0;
    uint32_t calls_selected_ = 0;
    MeasuredGraph graphs_[kMaximumGraphs];
    int graph_count_ = 0;
    uint8_t marked_[kMaximumNodes] = {};
    MeasuredGraph::NodeMarks node_marks_[kMaximumNodes] = {};
    int iterations_[kMaximumNodes] = {};
    int node_count_ = 0;
    uint64_t unmeasured_runs_ = 0;
    EventSet sets_[kMaximumSets] = {};
    int set_count_ = 0;
    Record records_[kMaximumRecords] = {};
    int record_count_ = 0;
    Note notes_[kMaximumNotes] = {};
    Counters note_counters_[kMaximumNotes] = {};
    int note_count_ = 0;
    uint64_t calls_ = 0;
};

namespace {

constinit Measurement process_measurement;

}

void measure_mark(MeasuredGraph * graph, int node, Mark mark, int iteration) {
    if (graph == nullptr || ((graph->marked[node] >> std::to_underlying(mark)) & 1) == 0) return;
    process_measurement.note(*graph, node, mark, iteration, read_clock());
}

void measure_finish(MeasuredGraph * graph, bool completed) {
    if (graph == nullptr || ((graph->marked[0] >> std::to_underlying(Mark::kEnd)) & 1) == 0) return;
    if (completed) {
        process_measurement.note(*graph, 0, Mark::kEnd, 0, read_clock());
    } else {
        process_measurement.fail(*graph);
    }
}

MeasuredCall::MeasuredCall(const Session & session, bool taken)
    : measurement_(taken && process_measurement.begin_call(session) ? &process_measurement : nullptr) {}

MeasuredCall::~MeasuredCall() {
    if (measurement_ != nullptr) measurement_->end_call();
}

GraphMarks MeasuredCall::marks(GraphNames names) const {
    return measurement_ != nullptr ? measurement_->marks(names) : GraphMarks{};
}

Status select_measurement(const Session & session, const char * selections) {
    return process_measurement.select(session, selections);
}

Status choose_measured_events(const Session & session, const uint32_t * events, int count) {
    return process_measurement.choose_events(session, events, count);
}

Result<int> measured_totals(const Session & session, uint64_t * totals, int capacity) {
    return process_measurement.totals(session, totals, capacity);
}

Result<int> measured_names(const Session & session, uint8_t * text, int capacity) {
    return process_measurement.names(session, text, capacity);
}

void close_measurement(const Session & session) {
    process_measurement.close_session(session);
}

}
