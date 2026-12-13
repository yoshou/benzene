#pragma once

#include <array>
#include <string_view>

#include "dsp/runtime/measurement.h"
#include "dsp/schedule/graph/tensors.h"

namespace benzene::schedule {

template <class Arguments, class Nodes, class Policy>
class Dataflow;

}

namespace benzene::schedule::detail {

void type_name_not_found();

template <class T>
consteval std::string_view raw_name() {
    constexpr std::string_view kMarker = "[T = ";
    const std::string_view whole = __PRETTY_FUNCTION__;
    const size_t marker = whole.find(kMarker);
    if (marker == std::string_view::npos || whole.back() != ']') type_name_not_found();
    const size_t begin = marker + kMarker.size();
    return whole.substr(begin, whole.size() - 1 - begin);
}

constexpr bool name_character(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

template <class N>
constexpr void put_text(N & names, std::string_view text) {
    for (const char c : text) names.put(c);
}

template <class N>
constexpr void put_name(N & names, std::string_view raw, bool arguments) {
    constexpr std::string_view kAnonymous = "(anonymous namespace)::";
    size_t at = 0;
    char last = 0;
    while (at < raw.size()) {
        if (raw.substr(at).starts_with(kAnonymous)) {
            at += kAnonymous.size();
            continue;
        }
        const char c = raw[at];
        if (c == '<' && !arguments) return;
        if (name_character(c) && !(c >= '0' && c <= '9')) {
            size_t end = at;
            while (end < raw.size() && name_character(raw[end])) end++;
            if (c >= 'a' && c <= 'z' && raw.substr(end).starts_with("::")) {
                at = end + 2;
                continue;
            }
            for (; at < end; at++) names.put(raw[at]);
            last = raw[end - 1];
            continue;
        }
        if (c != ' ' || last != ',') {
            names.put(c);
            last = c;
        }
        at++;
    }
}

template <class T, class N>
constexpr void put_type(N & names) {
    put_name(names, raw_name<T>(), true);
}

template <class N, class... Ts>
constexpr void put_tensors(N & names, List<Ts...>) {
    if constexpr (sizeof...(Ts) > 0) {
        names.put('(');
        bool first = true;
        ((first ? void() : names.put(','), first = false, put_type<Ts>(names)), ...);
        names.put(')');
    }
}

template <class P>
struct FirstStage;
template <class Arguments, class Primitive, class... Options, class... Stages, class DriverOrder, class WorkerOrder>
struct FirstStage<Pipeline<Arguments, Chain<Stage<Primitive, Options...>, Stages...>, DriverOrder, WorkerOrder>> {
    using Type = Primitive;
};
template <class P, class U>
struct FirstStage<Counted<P, U>> : FirstStage<P> {};
template <class Arguments, class Nodes, class Policy>
struct FirstStage<Dataflow<Arguments, Nodes, Policy>> {
    using Type = typename Dataflow<Arguments, Nodes, Policy>::First;
};

template <class P, class N>
constexpr void put_pipeline(N & names) {
    put_name(names, raw_name<typename FirstStage<P>::Type>(), false);
}

struct NameCount {
    int nodes = 0;
    int bytes = 0;

    constexpr void open(int, int, bool) { nodes++; }
    constexpr void put(char) { bytes++; }
    constexpr void close(int) {}
};

template <int kNodes, int kBytes>
struct NameTable {
    std::array<runtime::NodeName, kNodes> nodes{};
    std::array<char, kBytes> text{};
    int bytes = 0;

    constexpr void open(int node, int parent, bool repeat) { nodes[node] = {parent, bytes, 0, 1, repeat}; }
    constexpr void put(char c) { text[bytes++] = c; }
    constexpr void close(int node) { nodes[node].label_bytes = bytes - nodes[node].label; }
    constexpr bool same_label(int a, int b) const {
        if (nodes[a].label_bytes != nodes[b].label_bytes) return false;
        for (int k = 0; k < nodes[a].label_bytes; k++) {
            if (text[nodes[a].label + k] != text[nodes[b].label + k]) return false;
        }
        return true;
    }
};

template <class L, class Root, class N>
constexpr void name_graph(N & names) {
    constexpr std::string_view kModels = "benzene::models::";
    const std::string_view graph = raw_name<L>();
    names.open(0, -1, false);
    if (graph.starts_with(kModels)) {
        const std::string_view model = graph.substr(kModels.size());
        put_text(names, model.substr(0, model.find("::")));
        put_text(names, "::");
    }
    put_name(names, graph, true);
    names.close(0);
    names.open(1, 0, false);
    put_text(names, "placement");
    names.close(1);
    Root::name(names, 2, 0);
}

template <class L, class Root>
struct GraphNamesOf {
    static constexpr NameCount kCount = [] {
        NameCount count;
        name_graph<L, Root>(count);
        return count;
    }();
    static_assert(kCount.nodes == 2 + Root::kNodes);
    static constexpr NameTable<kCount.nodes, kCount.bytes> kTable = [] {
        NameTable<kCount.nodes, kCount.bytes> table;
        name_graph<L, Root>(table);
        for (int node = 1; node < kCount.nodes; node++) {
            for (int other = 1; other < node; other++) {
                if (table.nodes[other].parent == table.nodes[node].parent && table.same_label(other, node)) {
                    table.nodes[node].occurrence++;
                }
            }
        }
        return table;
    }();
};

}
