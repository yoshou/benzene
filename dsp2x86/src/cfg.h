#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "disasm.h"
#include "elf_image.h"

namespace dsp2x86 {

struct Function {
    uint32_t start_address = 0;
    uint32_t end_address = 0;
    std::string name;
    bool is_global = false;
    bool has_predicate_loop = false;
    size_t decode_errors = 0;

    std::vector<Packet> packets;
    std::set<uint32_t> block_starts;
    std::set<uint32_t> direct_calls;
    std::set<uint32_t> loop0_starts;
    std::set<uint32_t> loop1_starts;
    std::set<uint32_t> jump_table_targets;
};

struct DecodeSummary {
    size_t total_functions = 0;
    size_t total_packets = 0;
    size_t total_mc_instructions = 0;
    size_t total_hmx_instructions = 0;
    size_t total_decode_errors = 0;
    size_t endloop0_packets = 0;
    size_t endloop1_packets = 0;
    std::map<std::string, size_t> opcode_counts;
    std::vector<std::pair<uint32_t, uint32_t>> error_words;
};

std::vector<Function> decode_functions(const ElfImage & image,
                                       const HexagonDisassembler & disassembler,
                                       DecodeSummary * summary);

}
