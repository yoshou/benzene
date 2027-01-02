#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <llvm/MC/MCAsmInfo.h>
#include <llvm/MC/MCContext.h>
#include <llvm/MC/MCDisassembler/MCDisassembler.h>
#include <llvm/MC/MCInst.h>
#include <llvm/MC/MCInstPrinter.h>
#include <llvm/MC/MCInstrInfo.h>
#include <llvm/MC/MCRegisterInfo.h>
#include <llvm/MC/MCSubtargetInfo.h>

namespace dsp2x86 {

enum class HmxOperationKind : uint8_t {
    kNone = 0,
    kClearFp16,
    kClearInt32,
    kSwapAcc,
    kLoadBias,
    kActivationFp16,
    kWeightFp16,
    kActivationU8,
    kActivationU8Single,
    kWeightS8,
    kWeightS8Deep,
    kStoreFp16,
    kStoreU8Retain,
    kStoreU8,
    kStoreU8Sat,
};

struct HmxOperation {
    HmxOperationKind kind = HmxOperationKind::kNone;
    uint32_t raw_word = 0;
    uint8_t rs = 0;
    uint8_t rt = 0;
};

struct Packet {
    uint32_t address = 0;
    uint32_t size = 0;
    bool endloop0 = false;
    bool endloop1 = false;
    bool is_zero_pad = false;
    bool decode_error = false;
    std::vector<uint32_t> raw_words;
    std::vector<llvm::MCInst> instructions;
    std::vector<HmxOperation> hmx_operations;
};

class HexagonDisassembler {
  public:
    bool init(std::string * error);
    Packet decode_packet(uint32_t address, const uint8_t * bytes, size_t max_bytes) const;

    std::string opcode_name(unsigned opcode) const;
    std::string register_name(unsigned register_id) const;
    std::string format_instruction(const llvm::MCInst & instruction, uint32_t address) const;

    const llvm::MCInstrInfo * instruction_info() const { return instruction_info_.get(); }
    const llvm::MCRegisterInfo * register_info() const { return register_info_.get(); }

  private:
    std::unique_ptr<const llvm::MCRegisterInfo> register_info_;
    std::unique_ptr<const llvm::MCAsmInfo> asm_info_;
    std::unique_ptr<const llvm::MCSubtargetInfo> subtarget_info_;
    std::unique_ptr<const llvm::MCInstrInfo> instruction_info_;
    std::unique_ptr<llvm::MCContext> context_;
    std::unique_ptr<llvm::MCDisassembler> disassembler_;
    std::unique_ptr<llvm::MCInstPrinter> printer_;
};

}
