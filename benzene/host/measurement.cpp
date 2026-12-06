#include "host/measurement.h"

#include <AEEStdErr.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "benzene/protocol.h"
#include "host/fastrpc.h"
#include "host/files.h"

namespace benzene::host {
namespace {

namespace measurement = protocol::measurement;
namespace record_part = measurement::record_part;
namespace selection_part = measurement::selection_part;
namespace totals_part = measurement::totals_part;

constexpr size_t kFirstCapacity = 4096;

bool measurement_succeeded(int error, const char * call) {
    if (error == AEE_EUNSUPPORTED) {
        fprintf(stderr, "%s: the skel was built without BENZENE_MEASUREMENT\n", call);
        return false;
    }
    return rpc_succeeded(error, "%s", call);
}

std::vector<std::string> text_lines(const char * text, size_t bytes) {
    std::vector<std::string> lines;
    size_t begin = 0;
    for (size_t at = 0; at <= bytes; at++) {
        if (at < bytes && text[at] != '\n') continue;
        size_t end = at;
        if (end > begin && text[end - 1] == '\r') end--;
        if (end > begin) lines.emplace_back(text + begin, end - begin);
        begin = at + 1;
    }
    return lines;
}

bool read_lines(const char * path, const char * what, std::vector<std::string> * lines) {
    size_t bytes = 0;
    const MallocBuffer<char> text = load_file<char>(path, &bytes);
    if (!text) {
        fprintf(stderr, "cannot read the %s file %s\n", what, path);
        return false;
    }
    if (memchr(text.get(), '\0', bytes) != nullptr) {
        fprintf(stderr, "the %s file %s holds a NUL byte\n", what, path);
        return false;
    }
    *lines = text_lines(text.get(), bytes);
    return true;
}

bool blank(char c) {
    return c == ' ' || c == '\t';
}

bool parse_events(const std::vector<std::string> & lines, const char * path, std::vector<uint32_t> * events) {
    for (size_t line = 0; line < lines.size(); line++) {
        const char * at = lines[line].c_str();
        int count = 0;
        while (true) {
            while (blank(*at)) at++;
            if (*at == '\0') break;
            char * end = nullptr;
            errno = 0;
            const unsigned long event = strtoul(at, &end, 0);
            if (errno != 0 || end == at || (*end != '\0' && !blank(*end)) || event > measurement::kHighestEvent) {
                fprintf(stderr, "%s line %zu: bad event %s (0 .. 0x%x)\n", path, line + 1, at,
                        measurement::kHighestEvent);
                return false;
            }
            events->push_back(static_cast<uint32_t>(event));
            count++;
            at = end;
        }
        if (count != 0 && count != measurement::kCounters) {
            fprintf(stderr, "%s line %zu: %d events, a set takes %d\n", path, line + 1, count, measurement::kCounters);
            return false;
        }
    }
    if (events->size() > static_cast<size_t>(measurement::kMaximumSets) * measurement::kCounters) {
        fprintf(stderr, "%s: %zu sets, at most %d\n", path, events->size() / measurement::kCounters,
                measurement::kMaximumSets);
        return false;
    }
    return true;
}

template <typename T, typename Call>
bool fetch_all(const char * call_name, Call call, std::vector<T> * values) {
    values->assign(kFirstCapacity, T{});
    for (int attempt = 0; attempt < 2; attempt++) {
        uint32 length = 0;
        if (!measurement_succeeded(call(values->data(), static_cast<int>(values->size()), &length), call_name)) {
            return false;
        }
        if (length <= values->size()) {
            values->resize(length);
            return true;
        }
        values->assign(length, T{});
    }
    fprintf(stderr, "%s: the length kept growing\n", call_name);
    return false;
}

const char * problem_of(uint64 resolution) {
    switch (static_cast<measurement::Resolution>(resolution)) {
        case measurement::Resolution::kResolved:
            return nullptr;
        case measurement::Resolution::kUnresolved:
            return "unresolved: no graph of this name ran";
        case measurement::Resolution::kMalformed:
            return "malformed";
        case measurement::Resolution::kNoPath:
            return "no such path";
        case measurement::Resolution::kAmbiguous:
            return "ambiguous: more graphs of this name";
    }
    return "unknown resolution";
}

int each_indices(const std::string & selection) {
    int count = 0;
    for (size_t at = selection.find("[*]"); at != std::string::npos; at = selection.find("[*]", at + 3)) count++;
    return count;
}

void print_key(uint64 key, int indices) {
    if (indices == 0) return;
    printf(" [");
    for (int k = 0; k < indices; k++) {
        printf("%s%llu", k != 0 ? "," : "",
               static_cast<unsigned long long>((key >> (16 * (indices - 1 - k))) & 0xffff));
    }
    printf("]");
}

class TotalsReader {
  public:
    explicit TotalsReader(const std::vector<uint64> & totals) : totals_(totals) {}

    const uint64 * take(size_t count) {
        if (count > totals_.size() - at_) return nullptr;
        const uint64 * values = totals_.data() + at_;
        at_ += count;
        return values;
    }
    bool finished() const { return at_ == totals_.size(); }

  private:
    const std::vector<uint64> & totals_;
    size_t at_ = 0;
};

bool print_selection(TotalsReader & reader, const std::string & selection, int sets, int counters,
                     const std::vector<uint32_t> & events, bool * resolved) {
    const uint64 * part = reader.take(selection_part::kCount);
    const uint64 * runs = part != nullptr ? reader.take(static_cast<size_t>(sets)) : nullptr;
    if (runs == nullptr) return false;
    const char * problem = problem_of(part[selection_part::kResolution]);
    printf("measure %s", selection.c_str());
    if (problem != nullptr) {
        printf(": %s", problem);
        *resolved = false;
    }
    if (part[selection_part::kUnclosed] != 0)
        printf(" | unclosed %llu", static_cast<unsigned long long>(part[selection_part::kUnclosed]));
    if (part[selection_part::kInvalid] != 0)
        printf(" | invalid %llu", static_cast<unsigned long long>(part[selection_part::kInvalid]));
    if (part[selection_part::kDropped] != 0)
        printf(" | dropped %llu", static_cast<unsigned long long>(part[selection_part::kDropped]));
    printf("\n");
    const int indices = each_indices(selection);
    const bool call = selection == "call";
    for (uint64 r = 0; r < part[selection_part::kRecords]; r++) {
        const uint64 * record = reader.take(record_part::kCount);
        const uint64 * counts = record != nullptr ? reader.take(static_cast<size_t>(counters)) : nullptr;
        if (counts == nullptr || record[record_part::kSet] >= static_cast<uint64>(sets)) return false;
        const int set = static_cast<int>(record[record_part::kSet]);
        const bool first = record[record_part::kFirst] != 0;
        const uint64 run_count = first ? part[selection_part::kFirstRuns] : runs[set];
        const double per_run = run_count != 0 ? 1.0 / static_cast<double>(run_count) : 0.0;
        const uint64 intervals = record[record_part::kIntervals];
        printf(" ");
        print_key(record[record_part::kKey], indices);
        if (first) {
            printf(" first:");
        } else {
            printf(" set %d:", set);
        }
        printf(" %llu runs, %llu intervals, %.3f ms per run (%.2f us per interval), %.0f pcycles per run",
               static_cast<unsigned long long>(run_count), static_cast<unsigned long long>(intervals),
               static_cast<double>(record[record_part::kNanoseconds]) * per_run / 1e6,
               intervals != 0 ? static_cast<double>(record[record_part::kNanoseconds]) / intervals / 1e3 : 0.0,
               static_cast<double>(record[record_part::kPcycles]) * per_run);
        if (counters != 0 && !call) {
            printf(" |");
            for (int k = 0; k < counters; k++) {
                printf(" 0x%x %.0f", events[static_cast<size_t>(set) * counters + k],
                       static_cast<double>(counts[k]) * per_run);
            }
        }
        printf("\n");
    }
    return true;
}

bool print_totals(const MeasurementRequest & request, const std::vector<uint64> & totals) {
    TotalsReader reader(totals);
    const uint64 * header = reader.take(totals_part::kCount);
    if (header == nullptr || header[totals_part::kSelections] != request.selections.size() ||
        header[totals_part::kSets] < 1 || header[totals_part::kSets] > measurement::kMaximumSets ||
        (header[totals_part::kCounters] != 0 && header[totals_part::kCounters] != measurement::kCounters) ||
        (header[totals_part::kCounters] != 0 &&
         request.events.size() != header[totals_part::kSets] * header[totals_part::kCounters])) {
        fprintf(stderr, "measurement_totals: the totals do not match the request\n");
        return false;
    }
    const int sets = static_cast<int>(header[totals_part::kSets]);
    const int counters = static_cast<int>(header[totals_part::kCounters]);
    if (header[totals_part::kUnmeasuredRuns] != 0) {
        printf("measurement: %llu graph runs not measured (graphs beyond the table, or no memory)\n",
               static_cast<unsigned long long>(header[totals_part::kUnmeasuredRuns]));
    }
    bool resolved = true;
    for (const std::string & selection : request.selections) {
        if (!print_selection(reader, selection, sets, counters, request.events, &resolved)) {
            fprintf(stderr, "measurement_totals: the totals end early\n");
            return false;
        }
    }
    if (!reader.finished()) {
        fprintf(stderr, "measurement_totals: values left over\n");
        return false;
    }
    return resolved;
}

}

bool start_measurement(const MeasurementOptions & options, MeasurementRequest * request) {
    *request = MeasurementRequest{};
    if (options.events != nullptr && options.selections == nullptr) {
        fprintf(stderr, "--events takes --measure\n");
        return false;
    }
    if (options.selections == nullptr && !options.names) return true;
    if (options.selections != nullptr && !read_lines(options.selections, "selections", &request->selections)) {
        return false;
    }
    if (request->selections.size() > static_cast<size_t>(measurement::kMaximumSelections)) {
        fprintf(stderr, "%s: %zu selections, at most %d\n", options.selections, request->selections.size(),
                measurement::kMaximumSelections);
        return false;
    }
    if (options.events != nullptr) {
        std::vector<std::string> lines;
        if (!read_lines(options.events, "events", &lines) || !parse_events(lines, options.events, &request->events)) {
            return false;
        }
    }
    std::string text;
    for (const std::string & selection : request->selections) text += selection + "\n";
    if (!measurement_succeeded(benzene_measurement_select(session(), text.c_str()), "measurement_select")) {
        return false;
    }
    if (!request->events.empty() &&
        !measurement_succeeded(
            benzene_measurement_events(session(), request->events.data(), static_cast<int>(request->events.size())),
            "measurement_events")) {
        return false;
    }
    request->armed = true;
    request->names = options.names;
    return true;
}

bool finish_measurement(const MeasurementRequest & request) {
    if (!request.armed) return true;
    if (request.names) {
        std::vector<uint8> text;
        const auto names = [](uint8 * values, int capacity, uint32 * length) {
            return benzene_measurement_names(session(), values, capacity, length);
        };
        if (!fetch_all("measurement_names", names, &text)) return false;
        printf("measurement names:\n%.*s", static_cast<int>(text.size()), reinterpret_cast<const char *>(text.data()));
    }
    if (request.selections.empty()) return true;
    std::vector<uint64> totals;
    const auto fetch = [](uint64 * values, int capacity, uint32 * length) {
        return benzene_measurement_totals(session(), values, capacity, length);
    };
    return fetch_all("measurement_totals", fetch, &totals) && print_totals(request, totals);
}

}
