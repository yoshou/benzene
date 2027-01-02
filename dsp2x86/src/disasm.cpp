#include "disasm.h"

#include <cstring>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/TargetParser/Triple.h>

namespace dsp2x86 {

namespace {

uint32_t read_little_endian_u32(const uint8_t * pointer) {
    uint32_t value = 0;
    std::memcpy(&value, pointer, sizeof(value));
    return value;
}

bool try_decode_hmx(uint32_t word, HmxOperation * operation) {
    const uint32_t pattern = word & 0xffe020ffu;
    const uint8_t rs = static_cast<uint8_t>((word >> 16) & 0x1fu);
    const uint8_t rt = static_cast<uint8_t>((word >> 8) & 0x1fu);

    switch (pattern) {
        case 0xa6e00013u: *operation = {HmxOperationKind::kClearFp16, word, 0, 0}; return true;
        case 0xa6e00011u: *operation = {HmxOperationKind::kClearInt32, word, 0, 0}; return true;
        case 0xa6e00014u: *operation = {HmxOperationKind::kSwapAcc, word, 0, 0}; return true;
        case 0x920000feu: *operation = {HmxOperationKind::kLoadBias, word, rs, 0}; return true;
        case 0x920000e2u: *operation = {HmxOperationKind::kActivationFp16, word, rs, rt}; return true;
        case 0x920020efu: *operation = {HmxOperationKind::kWeightFp16, word, rs, rt}; return true;
        case 0xa6e02004u: *operation = {HmxOperationKind::kStoreFp16, word, rs, rt}; return true;
        case 0x920000e0u: *operation = {HmxOperationKind::kActivationU8, word, rs, rt}; return true;
        case 0x920000f0u: *operation = {HmxOperationKind::kActivationU8Single, word, rs, rt}; return true;
        case 0x920020e8u: *operation = {HmxOperationKind::kWeightS8Deep, word, rs, rt}; return true;
        case 0x920020e0u: *operation = {HmxOperationKind::kWeightS8, word, rs, rt}; return true;
        case 0xa6e0000eu: *operation = {HmxOperationKind::kStoreU8Retain, word, rs, rt}; return true;
        case 0xa6e00006u: *operation = {HmxOperationKind::kStoreU8, word, rs, rt}; return true;
        case 0xa6e00004u: *operation = {HmxOperationKind::kStoreU8Sat, word, rs, rt}; return true;
        default: return false;
    }
}

}

bool HexagonDisassembler::init(std::string * error) {
    LLVMInitializeHexagonTargetInfo();
    LLVMInitializeHexagonTargetMC();
    LLVMInitializeHexagonDisassembler();

    const std::string triple_string = "hexagon-unknown-unknown";
    const llvm::Triple triple(triple_string);
    const llvm::Target * target = llvm::TargetRegistry::lookupTarget(triple_string, *error);
    if (!target) return false;

    register_info_.reset(target->createMCRegInfo(triple_string));
    llvm::MCTargetOptions mc_options;
    asm_info_.reset(target->createMCAsmInfo(*register_info_, triple_string, mc_options));
    subtarget_info_.reset(target->createMCSubtargetInfo(
        triple_string, "hexagonv75", "+hvxv75,+hvx-length128b,+hvx-qfloat,+hvx-ieee-fp"));
    instruction_info_.reset(target->createMCInstrInfo());
    if (!register_info_ || !asm_info_ || !subtarget_info_ || !instruction_info_) {
        *error = "failed creating LLVM Hexagon MC objects";
        return false;
    }
    context_ = std::make_unique<llvm::MCContext>(
        triple, asm_info_.get(), register_info_.get(), subtarget_info_.get());
    disassembler_.reset(target->createMCDisassembler(*subtarget_info_, *context_));
    printer_.reset(target->createMCInstPrinter(
        triple, 0, *asm_info_, *instruction_info_, *register_info_));
    if (!disassembler_ || !printer_) {
        *error = "failed creating LLVM Hexagon MCDisassembler";
        return false;
    }
    return true;
}

Packet HexagonDisassembler::decode_packet(uint32_t address, const uint8_t * bytes, size_t max_bytes) const {
    Packet packet;
    packet.address = address;
    if (max_bytes < 4) return packet;

    const uint32_t first_word = read_little_endian_u32(bytes);
    if (first_word == 0) {
        packet.size = 4;
        packet.is_zero_pad = true;
        packet.raw_words.push_back(0);
        return packet;
    }

    size_t word_count = 0;
    while ((word_count + 1) * 4 <= max_bytes && word_count < 4) {
        const uint32_t word = read_little_endian_u32(bytes + word_count * 4);
        packet.raw_words.push_back(word);
        const uint32_t parse_bits = (word >> 14) & 3u;
        word_count++;
        if (parse_bits == 0 || parse_bits == 3) break;
    }
    packet.size = static_cast<uint32_t>(word_count * 4);

    if (word_count >= 2) {
        const uint32_t parse_bits0 = (packet.raw_words[0] >> 14) & 3u;
        const uint32_t parse_bits1 = (packet.raw_words[1] >> 14) & 3u;
        if (parse_bits0 == 2) packet.endloop0 = true;
        if (parse_bits1 == 2) packet.endloop1 = true;
    }

    std::vector<uint8_t> mc_bytes;
    mc_bytes.reserve(packet.size);
    for (size_t i = 0; i < word_count; ++i) {
        HmxOperation hmx_operation;
        if (try_decode_hmx(packet.raw_words[i], &hmx_operation)) {
            packet.hmx_operations.push_back(hmx_operation);
        } else {
            const uint32_t word = packet.raw_words[i];
            mc_bytes.push_back(static_cast<uint8_t>(word & 0xffu));
            mc_bytes.push_back(static_cast<uint8_t>((word >> 8) & 0xffu));
            mc_bytes.push_back(static_cast<uint8_t>((word >> 16) & 0xffu));
            mc_bytes.push_back(static_cast<uint8_t>((word >> 24) & 0xffu));
        }
    }

    if (mc_bytes.empty()) return packet;

    if (!packet.hmx_operations.empty() && mc_bytes.size() >= 4) {
        uint32_t last_word = read_little_endian_u32(mc_bytes.data() + mc_bytes.size() - 4);
        if (((last_word >> 14) & 3u) != 0) {
            last_word |= (3u << 14);
            std::memcpy(mc_bytes.data() + mc_bytes.size() - 4, &last_word, 4);
        }
    }

    llvm::MCInst bundle;
    uint64_t consumed = 0;
    const auto status = disassembler_->getInstruction(bundle, consumed, mc_bytes, address, llvm::nulls());
    if (status != llvm::MCDisassembler::Success) {
        packet.decode_error = true;
        return packet;
    }

    auto collect = [&](auto & self, const llvm::MCInst & instruction) -> void {
        const llvm::StringRef name = instruction_info_->getName(instruction.getOpcode());
        if (name == "BUNDLE") {
            for (unsigned k = 0; k < instruction.getNumOperands(); ++k) {
                if (instruction.getOperand(k).isInst()) {
                    self(self, *instruction.getOperand(k).getInst());
                }
            }
        } else if (name.starts_with("DuplexIClass")) {
            for (unsigned k = instruction.getNumOperands(); k > 0; --k) {
                if (instruction.getOperand(k - 1).isInst()) {
                    self(self, *instruction.getOperand(k - 1).getInst());
                }
            }
        } else if (name != "A4_ext") {
            packet.instructions.push_back(instruction);
        }
    };
    collect(collect, bundle);
    return packet;
}

std::string HexagonDisassembler::opcode_name(unsigned opcode) const {
    return std::string(instruction_info_->getName(opcode));
}

std::string HexagonDisassembler::register_name(unsigned register_id) const {
    return std::string(register_info_->getName(register_id));
}

std::string HexagonDisassembler::format_instruction(const llvm::MCInst & instruction, uint32_t address) const {
    std::string output;
    llvm::raw_string_ostream stream(output);
    printer_->printInst(&instruction, address, "", *subtarget_info_, stream);
    return output;
}

}
