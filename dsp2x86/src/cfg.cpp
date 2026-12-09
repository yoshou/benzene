#include "cfg.h"

#include <algorithm>
#include <elf.h>
#include <llvm/MC/MCExpr.h>
#include <llvm/Support/Casting.h>

namespace dsp2x86 {

namespace {

constexpr uint32_t kRelocationHexagonRelative = 35;

bool evaluate_immediate_expression(const llvm::MCOperand & operand, int64_t * value) {
    if (operand.isImm()) {
        *value = operand.getImm();
        return true;
    }
    if (operand.isExpr()) {
        if (const auto * constant_expression = llvm::dyn_cast<llvm::MCConstantExpr>(operand.getExpr())) {
            *value = constant_expression->getValue();
            return true;
        }
    }
    return false;
}

bool extract_branch(const llvm::MCInst & instruction,
                    const llvm::MCInstrInfo * instruction_info,
                    uint32_t * target,
                    bool * is_call,
                    bool * is_loop0,
                    bool * is_loop1) {
    const llvm::StringRef opcode = instruction_info->getName(instruction.getOpcode());
    *is_call = false;
    *is_loop0 = false;
    *is_loop1 = false;

    if (opcode == "J2_call" || opcode == "J2_callt" || opcode == "J2_callf") {
        *is_call = true;
        int64_t immediate = 0;
        const unsigned operand_index = (opcode == "J2_call") ? 0 : 1;
        if (operand_index < instruction.getNumOperands() &&
            evaluate_immediate_expression(instruction.getOperand(operand_index), &immediate)) {
            *target = static_cast<uint32_t>(immediate);
            return true;
        }
        return false;
    }
    if (opcode == "J2_loop0i" || opcode == "J2_loop0r" || opcode == "J2_loop0iext" ||
        opcode == "J2_loop0rext" || opcode.starts_with("J2_ploop")) {
        *is_loop0 = true;
        int64_t immediate = 0;
        if (instruction.getNumOperands() >= 1 &&
            evaluate_immediate_expression(instruction.getOperand(0), &immediate)) {
            *target = static_cast<uint32_t>(immediate);
            return true;
        }
        return false;
    }
    if (opcode == "J2_loop1i" || opcode == "J2_loop1r" || opcode == "J2_loop1iext" ||
        opcode == "J2_loop1rext") {
        *is_loop1 = true;
        int64_t immediate = 0;
        if (instruction.getNumOperands() >= 1 &&
            evaluate_immediate_expression(instruction.getOperand(0), &immediate)) {
            *target = static_cast<uint32_t>(immediate);
            return true;
        }
        return false;
    }
    if (opcode == "J2_jump" || (opcode.starts_with("J2_jump") && !opcode.contains("jumpr")) ||
        opcode == "J4_jumpseti" || opcode == "J4_jumpsetr" || opcode.starts_with("J4_")) {
        int64_t immediate = 0;
        if (instruction.getNumOperands() >= 1 &&
            evaluate_immediate_expression(instruction.getOperand(instruction.getNumOperands() - 1), &immediate)) {
            *target = static_cast<uint32_t>(immediate);
            return true;
        }
    }
    return false;
}

}

std::vector<Function> decode_functions(const ElfImage & image,
                                       const HexagonDisassembler & disassembler,
                                       DecodeSummary * summary) {
    struct Range {
        uint32_t start = 0;
        uint32_t size = 0;
        std::string name;
        bool is_global = false;
    };

    std::vector<Range> ranges;
    ranges.reserve(image.function_by_address.size() + 4);
    for (const auto & [address, symbol] : image.function_by_address) {
        if (!image.is_executable_address(address)) continue;
        ranges.push_back({address, symbol.size, symbol.name,
                          symbol.binding == STB_GLOBAL || symbol.binding == STB_WEAK});
    }
    if (image.init_address != 0 && !image.function_by_address.count(image.init_address)) {
        if (const auto * section = image.find_section(".init")) {
            ranges.push_back({section->address, section->size, "_init", true});
        }
    }
    if (image.fini_address != 0 && !image.function_by_address.count(image.fini_address)) {
        if (const auto * section = image.find_section(".fini")) {
            ranges.push_back({section->address, section->size, "_fini", true});
        }
    }

    std::sort(ranges.begin(), ranges.end(), [](const Range & a, const Range & b) { return a.start < b.start; });

    for (size_t i = 0; i < ranges.size(); ++i) {
        if (ranges[i].size != 0) continue;
        uint32_t section_end = ranges[i].start;
        for (const auto & section : image.sections) {
            if (ranges[i].start >= section.address && ranges[i].start < section.address + section.size) {
                section_end = section.address + section.size;
                break;
            }
        }
        const uint32_t next_start = (i + 1 < ranges.size()) ? ranges[i + 1].start : section_end;
        ranges[i].size = std::min(next_start, section_end) - ranges[i].start;
    }

    std::vector<Function> functions;
    functions.reserve(ranges.size());
    const llvm::MCInstrInfo * instruction_info = disassembler.instruction_info();

    for (const auto & range : ranges) {
        if (range.size == 0) continue;
        Function function;
        function.start_address = range.start;
        function.end_address = range.start + range.size;
        function.name = range.name;
        function.is_global = range.is_global;
        function.block_starts.insert(function.start_address);

        bool has_indirect_jump = false;
        uint32_t pc = function.start_address;
        while (pc < function.end_address) {
            const size_t available = function.end_address - pc;
            const uint8_t * bytes = image.pointer_at(pc, std::min<size_t>(available, 16));
            if (bytes == nullptr) break;

            Packet packet = disassembler.decode_packet(pc, bytes, available);
            if (packet.size == 0) break;
            if (packet.is_zero_pad) {
                pc += packet.size;
                continue;
            }

            summary->total_packets++;
            if (packet.endloop0) summary->endloop0_packets++;
            if (packet.endloop1) summary->endloop1_packets++;
            if (packet.decode_error) {
                function.decode_errors++;
                summary->total_decode_errors++;
                if (summary->error_words.size() < 64) {
                    summary->error_words.push_back({pc, packet.raw_words[0]});
                }
            }
            summary->total_hmx_instructions += packet.hmx_operations.size();

            bool ends_block = packet.endloop0 || packet.endloop1;
            for (const auto & instruction : packet.instructions) {
                summary->total_mc_instructions++;
                const llvm::StringRef instruction_name = instruction_info->getName(instruction.getOpcode());
                summary->opcode_counts[std::string(instruction_name)]++;
                if (instruction_name.starts_with("J2_ploop")) function.has_predicate_loop = true;

                uint32_t target = 0;
                bool is_call = false;
                bool is_loop0 = false;
                bool is_loop1 = false;
                if (extract_branch(instruction, instruction_info, &target, &is_call, &is_loop0, &is_loop1)) {
                    if (is_call) {
                        function.direct_calls.insert(target);
                    } else if (is_loop0) {
                        function.loop0_starts.insert(target);
                        if (target >= function.start_address && target < function.end_address) {
                            function.block_starts.insert(target);
                        }
                    } else if (is_loop1) {
                        function.loop1_starts.insert(target);
                        if (target >= function.start_address && target < function.end_address) {
                            function.block_starts.insert(target);
                        }
                    } else {
                        if (target >= function.start_address && target < function.end_address) {
                            function.block_starts.insert(target);
                        } else {
                            function.direct_calls.insert(target);
                        }
                        ends_block = true;
                    }
                } else {
                    const llvm::StringRef opcode_name = instruction_info->getName(instruction.getOpcode());
                    if (opcode_name.contains("jumpr") || opcode_name.contains("return")) {
                        if (opcode_name.contains("jumpr") && !opcode_name.contains("jumpr31")) {
                            const unsigned register_operand = (opcode_name == "J2_jumpr") ? 0 : 1;
                            if (register_operand < instruction.getNumOperands() &&
                                instruction.getOperand(register_operand).isReg()) {
                                if (disassembler.register_name(instruction.getOperand(register_operand).getReg()) !=
                                    "R31") {
                                    has_indirect_jump = true;
                                }
                            }
                        }
                        ends_block = true;
                    }
                }
            }

            const uint32_t next_pc = pc + packet.size;
            if (ends_block && next_pc < function.end_address) {
                function.block_starts.insert(next_pc);
            }
            function.packets.push_back(std::move(packet));
            pc = next_pc;
        }

        if (has_indirect_jump) {
            std::set<uint32_t> packet_addresses;
            for (const auto & packet : function.packets) packet_addresses.insert(packet.address);

            for (const auto & relocation : image.relocations) {
                if (relocation.type == kRelocationHexagonRelative) {
                    const uint32_t target = static_cast<uint32_t>(relocation.addend);
                    if (target >= function.start_address && target < function.end_address &&
                        packet_addresses.count(target)) {
                        function.jump_table_targets.insert(target);
                        function.block_starts.insert(target);
                    }
                }
            }
            if (const Section * rodata_section = image.find_section(".rodata")) {
                for (const auto & packet : function.packets) {
                    for (const auto & instruction : packet.instructions) {
                        if (instruction_info->getName(instruction.getOpcode()) == "C4_addipc") {
                            int64_t immediate = 0;
                            if (instruction.getNumOperands() >= 2 &&
                                evaluate_immediate_expression(instruction.getOperand(1), &immediate)) {
                                const uint32_t table_address = packet.address + static_cast<uint32_t>(immediate);
                                if (table_address >= rodata_section->address &&
                                    table_address + 8 <= rodata_section->address + rodata_section->size) {
                                    for (uint32_t k = 0; k < 256; ++k) {
                                        uint32_t entry = 0;
                                        if (!image.read_u32(table_address + k * 4, &entry)) break;
                                        const uint32_t relative_target = table_address + entry;
                                        const uint32_t absolute_target = entry;
                                        if (relative_target >= function.start_address &&
                                            relative_target < function.end_address &&
                                            packet_addresses.count(relative_target)) {
                                            function.jump_table_targets.insert(relative_target);
                                            function.block_starts.insert(relative_target);
                                        } else if (absolute_target >= function.start_address &&
                                                   absolute_target < function.end_address &&
                                                   packet_addresses.count(absolute_target)) {
                                            function.jump_table_targets.insert(absolute_target);
                                            function.block_starts.insert(absolute_target);
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        summary->total_functions++;
        functions.push_back(std::move(function));
    }
    return functions;
}

}
