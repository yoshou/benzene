#include "ir_lifter.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include <llvm/IR/Attributes.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/MCExpr.h>

#include "rt/vm.h"

namespace dsp2x86 {

namespace {

constexpr size_t kControlOffsets[] = {
    offsetof(CpuState, sa0),
    offsetof(CpuState, lc0),
    offsetof(CpuState, sa1),
    offsetof(CpuState, lc1),
    offsetof(CpuState, m0),
    offsetof(CpuState, m1),
    offsetof(CpuState, usr),
    offsetof(CpuState, gp),
    offsetof(CpuState, ugp),
    offsetof(CpuState, cs0),
    offsetof(CpuState, cs1),
    offsetof(CpuState, locked_value),
};

int parse_prefixed_int(const std::string & text, char prefix) {
    if (text.size() < 2 || text[0] != prefix) return -1;
    int value = 0;
    for (size_t i = 1; i < text.size(); ++i) {
        if (text[i] < '0' || text[i] > '9') return -1;
        value = value * 10 + (text[i] - '0');
    }
    return value;
}

llvm::AllocaInst * make_entry_alloca(llvm::Function * function, llvm::Type * type, unsigned alignment) {
    llvm::IRBuilder<> entry_builder(&function->getEntryBlock(), function->getEntryBlock().begin());
    auto * alloca_instruction = entry_builder.CreateAlloca(type);
    alloca_instruction->setAlignment(llvm::Align(alignment));
    return alloca_instruction;
}

}

std::string IrLifter::function_llvm_name(uint32_t biased_address) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "dsp_fn_%08x", biased_address);
    return buffer;
}

IrLifter::IrLifter(llvm::LLVMContext & context,
                   const ElfImage & image,
                   const HexagonDisassembler & disassembler,
                   const LiftOptions & options)
    : context_(context), image_(image), disassembler_(disassembler), options_(options) {
    init_types();
}

void IrLifter::init_types() {
    void_type_ = llvm::Type::getVoidTy(context_);
    int1_type_ = llvm::Type::getInt1Ty(context_);
    int8_type_ = llvm::Type::getInt8Ty(context_);
    int16_type_ = llvm::Type::getInt16Ty(context_);
    int32_type_ = llvm::Type::getInt32Ty(context_);
    int64_type_ = llvm::Type::getInt64Ty(context_);
    float16_type_ = llvm::Type::getHalfTy(context_);
    float32_type_ = llvm::Type::getFloatTy(context_);
    float64_type_ = llvm::Type::getDoubleTy(context_);
    pointer_type_ = llvm::PointerType::getUnqual(context_);
    vec128_i8_type_ = llvm::FixedVectorType::get(int8_type_, 128);
    vec64_i16_type_ = llvm::FixedVectorType::get(int16_type_, 64);
    vec32_i32_type_ = llvm::FixedVectorType::get(int32_type_, 32);
    vec16_i64_type_ = llvm::FixedVectorType::get(int64_type_, 16);
    vec32_f32_type_ = llvm::FixedVectorType::get(float32_type_, 32);
    vec64_f32_type_ = llvm::FixedVectorType::get(float32_type_, 64);
    vec32_f16_type_ = llvm::FixedVectorType::get(float16_type_, 32);
    vec64_f16_type_ = llvm::FixedVectorType::get(float16_type_, 64);
    lifted_function_type_ = llvm::FunctionType::get(void_type_, {pointer_type_}, false);

    auto * alias_domain = llvm::MDNode::getDistinct(
        context_, {llvm::MDString::get(context_, "dsp2x86.mem")});
    auto * cpu_scope = llvm::MDNode::getDistinct(
        context_, {llvm::MDString::get(context_, "dsp2x86.cpu"), alias_domain});
    auto * guest_scope = llvm::MDNode::getDistinct(
        context_, {llvm::MDString::get(context_, "dsp2x86.guest"), alias_domain});
    cpu_scope_list_ = llvm::MDNode::get(context_, {cpu_scope});
    guest_scope_list_ = llvm::MDNode::get(context_, {guest_scope});
}

void IrLifter::init_runtime_declarations(llvm::Module * module) {
    auto declare = [&](const char * name, llvm::Type * return_type, llvm::ArrayRef<llvm::Type *> arg_types) {
        auto callee = module->getOrInsertFunction(name, llvm::FunctionType::get(return_type, arg_types, false));
        if (auto * function = llvm::dyn_cast<llvm::Function>(callee.getCallee())) {
            function->addFnAttr(llvm::Attribute::NoUnwind);
        }
        return callee;
    };
    auto mark_pure = [](llvm::FunctionCallee callee) {
        if (auto * function = llvm::dyn_cast<llvm::Function>(callee.getCallee())) {
            function->addFnAttr(llvm::Attribute::WillReturn);
            function->setDoesNotAccessMemory();
        }
    };
    auto mark_argmem = [](llvm::FunctionCallee callee) {
        if (auto * function = llvm::dyn_cast<llvm::Function>(callee.getCallee())) {
            function->addFnAttr(llvm::Attribute::WillReturn);
            function->setOnlyAccessesArgMemory();
        }
    };

    runtime_call_indirect_ = declare("dsp_call_indirect", void_type_, {pointer_type_, int32_type_});
    runtime_call_external_ = declare("dsp_call_external", void_type_, {pointer_type_, pointer_type_});
    runtime_trap_ = declare("dsp_trap", void_type_, {pointer_type_, int32_type_, pointer_type_});
    if (auto * trap_function = llvm::dyn_cast<llvm::Function>(runtime_trap_.getCallee())) {
        trap_function->addFnAttr(llvm::Attribute::NoReturn);
    }
    runtime_read_utimer_ = declare("dsp_read_utimer", int64_type_, {});
    runtime_read_upcycle_ = declare("dsp_read_upcycle", int64_type_, {});
    runtime_udma_dmlink_ = declare("dsp_udma_dmlink", void_type_, {pointer_type_, int32_type_, int32_type_});

    runtime_hmx_clear_fp16_ = declare("dsp_hmx_clear_fp16", void_type_, {pointer_type_});
    runtime_hmx_clear_int32_ = declare("dsp_hmx_clear_int32", void_type_, {pointer_type_});
    runtime_hmx_swap_acc_ = declare("dsp_hmx_swap_acc", void_type_, {pointer_type_});
    runtime_hmx_load_bias_ = declare("dsp_hmx_load_bias", void_type_, {pointer_type_, int32_type_});
    runtime_hmx_mul_fp16_ = declare("dsp_hmx_mul_fp16", void_type_,
                                    {pointer_type_, int32_type_, int32_type_, int32_type_});
    runtime_hmx_mul_u8s8_ = declare("dsp_hmx_mul_u8s8", void_type_,
                                    {pointer_type_, int32_type_, int32_type_, int32_type_, int32_type_});
    runtime_hmx_mul_u8s8_single_ = declare("dsp_hmx_mul_u8s8_single", void_type_,
                                           {pointer_type_, int32_type_, int32_type_, int32_type_, int32_type_});
    runtime_hmx_stage_activation_fp16_ = declare("dsp_hmx_stage_activation_fp16", void_type_,
                                                 {pointer_type_, int32_type_, int32_type_});
    runtime_hmx_stage_weight_fp16_ = declare("dsp_hmx_stage_weight_fp16", void_type_,
                                             {pointer_type_, int32_type_, int32_type_});
    runtime_hmx_stage_activation_u8_ = declare("dsp_hmx_stage_activation_u8", void_type_,
                                               {pointer_type_, int32_type_, int32_type_});
    runtime_hmx_stage_activation_u8_single_ = declare("dsp_hmx_stage_activation_u8_single", void_type_,
                                                      {pointer_type_, int32_type_, int32_type_});
    runtime_hmx_stage_weight_s8_ = declare("dsp_hmx_stage_weight_s8", void_type_,
                                           {pointer_type_, int32_type_, int32_type_, int32_type_});
    runtime_hmx_store_fp16_ = declare("dsp_hmx_store_fp16", void_type_, {pointer_type_, int32_type_});
    runtime_hmx_store_u8_ = declare("dsp_hmx_store_u8", void_type_, {pointer_type_, int32_type_, int32_type_});
    runtime_hmx_store_u8_sat_ = declare("dsp_hmx_store_u8_sat", void_type_, {pointer_type_, int32_type_});

    runtime_sfrecipa_ = declare("dsp_sfrecipa", int32_type_, {int32_type_, int32_type_, pointer_type_});
    runtime_sffixupn_ = declare("dsp_sffixupn", int32_type_, {int32_type_, int32_type_});
    runtime_sffixupd_ = declare("dsp_sffixupd", int32_type_, {int32_type_, int32_type_});
    runtime_sffixupr_ = declare("dsp_sffixupr", int32_type_, {int32_type_});
    runtime_sfinvsqrta_ = declare("dsp_sfinvsqrta", int32_type_, {int32_type_, pointer_type_});
    runtime_sffma_lib_ = declare("dsp_sffma_lib", int32_type_, {int32_type_, int32_type_, int32_type_, int32_type_});
    runtime_sffma_sc_ = declare("dsp_sffma_sc", int32_type_, {int32_type_, int32_type_, int32_type_, int32_type_});
    runtime_dfmpyfix_ = declare("dsp_dfmpyfix", int64_type_, {int64_type_, int64_type_});
    runtime_dfmpyll_ = declare("dsp_dfmpyll", int64_type_, {int64_type_, int64_type_});
    runtime_dfmpylh_ = declare("dsp_dfmpylh", int64_type_, {int64_type_, int64_type_, int64_type_});
    runtime_dfmpyhh_ = declare("dsp_dfmpyhh", int64_type_, {int64_type_, int64_type_, int64_type_});
    mark_argmem(runtime_sfrecipa_);
    mark_pure(runtime_sffixupn_);
    mark_pure(runtime_sffixupd_);
    mark_pure(runtime_sffixupr_);
    mark_argmem(runtime_sfinvsqrta_);
    mark_pure(runtime_sffma_lib_);
    mark_pure(runtime_sffma_sc_);
    mark_pure(runtime_dfmpyfix_);
    mark_pure(runtime_dfmpyll_);
    mark_pure(runtime_dfmpylh_);
    mark_pure(runtime_dfmpyhh_);

    runtime_hvx_vadd_qf32_ = declare("dsp_hvx_vadd_qf32", void_type_, {pointer_type_, pointer_type_, pointer_type_});
    runtime_hvx_vadd_qf32_sf_ = declare("dsp_hvx_vadd_qf32_sf", void_type_,
                                        {pointer_type_, pointer_type_, pointer_type_});
    runtime_hvx_vmpy_qf32_hf_ = declare("dsp_hvx_vmpy_qf32_hf", void_type_,
                                        {pointer_type_, pointer_type_, pointer_type_, pointer_type_});
    runtime_hvx_vconv_sf_qf32_ = declare("dsp_hvx_vconv_sf_qf32", void_type_, {pointer_type_, pointer_type_});
    runtime_hvx_vdmpy_sf_hf_acc_ = declare("dsp_hvx_vdmpy_sf_hf_acc", void_type_,
                                           {pointer_type_, pointer_type_, pointer_type_});
    runtime_hvx_vdelta_ = declare("dsp_hvx_vdelta", void_type_, {pointer_type_, pointer_type_, pointer_type_});
    runtime_hvx_vrdelta_ = declare("dsp_hvx_vrdelta", void_type_, {pointer_type_, pointer_type_, pointer_type_});
    runtime_hvx_vlutvvb_ = declare("dsp_hvx_vlutvvb", void_type_,
                                   {pointer_type_, pointer_type_, pointer_type_, int32_type_});
    runtime_hvx_vgathermh_ = declare("dsp_hvx_vgathermh", void_type_,
                                     {pointer_type_, pointer_type_, pointer_type_, int32_type_, int32_type_,
                                      pointer_type_});
    mark_argmem(runtime_hvx_vadd_qf32_);
    mark_argmem(runtime_hvx_vadd_qf32_sf_);
    mark_argmem(runtime_hvx_vmpy_qf32_hf_);
    mark_argmem(runtime_hvx_vconv_sf_qf32_);
    mark_argmem(runtime_hvx_vdmpy_sf_hf_acc_);
    mark_argmem(runtime_hvx_vdelta_);
    mark_argmem(runtime_hvx_vrdelta_);
    mark_argmem(runtime_hvx_vlutvvb_);
}

llvm::GlobalVariable * IrLifter::intern_string(const std::string & text) {
    auto it = string_pool_.find(text);
    if (it != string_pool_.end()) return it->second;
    auto * constant = llvm::ConstantDataArray::getString(context_, text, true);
    auto * global = new llvm::GlobalVariable(
        *module_, constant->getType(), true, llvm::GlobalValue::PrivateLinkage, constant, ".str");
    global->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
    string_pool_[text] = global;
    return global;
}

llvm::FunctionCallee IrLifter::get_or_declare_lifted(uint32_t biased_address) {
    auto callee = module_->getOrInsertFunction(function_llvm_name(biased_address), lifted_function_type_);
    if (auto * function = llvm::dyn_cast<llvm::Function>(callee.getCallee())) {
        function->setVisibility(llvm::GlobalValue::HiddenVisibility);
        function->setDSOLocal(true);
        function->addFnAttr(llvm::Attribute::NoUnwind);
    }
    return callee;
}

void IrLifter::check_register_index(const char * kind, int index, int limit, uint32_t packet_address) const {
    if (index >= 0 && index < limit) return;
    std::fprintf(stderr, "[dsp2x86] bad %s idx=%d opc=%s pkt=0x%08x\n",
                 kind, index, current_opcode_.c_str(), packet_address);
    if (current_instruction_ != nullptr) {
        for (unsigned k = 0; k < current_instruction_->getNumOperands(); ++k) {
            const auto & operand = current_instruction_->getOperand(k);
            if (operand.isReg()) {
                std::fprintf(stderr, "  op[%u]=reg(%s)\n", k, disassembler_.register_name(operand.getReg()).c_str());
            } else if (operand.isImm()) {
                std::fprintf(stderr, "  op[%u]=imm(%lld)\n", k, static_cast<long long>(operand.getImm()));
            } else if (operand.isExpr()) {
                std::fprintf(stderr, "  op[%u]=expr(%lld)\n", k,
                             static_cast<long long>(operand_immediate(*current_instruction_, k)));
            } else {
                std::fprintf(stderr, "  op[%u]=other\n", k);
            }
        }
    }
    if (current_source_function_ != nullptr) {
        for (const auto & packet : current_source_function_->packets) {
            if (packet.address == packet_address) {
                std::fprintf(stderr, "  packet insns (%zu):\n", packet.instructions.size());
                for (const auto & instruction : packet.instructions) {
                    std::fprintf(stderr, "    %s", disassembler_.opcode_name(instruction.getOpcode()).c_str());
                    for (unsigned k = 0; k < instruction.getNumOperands(); ++k) {
                        const auto & operand = instruction.getOperand(k);
                        if (operand.isReg()) {
                            std::fprintf(stderr, " %s", disassembler_.register_name(operand.getReg()).c_str());
                        } else if (operand.isImm()) {
                            std::fprintf(stderr, " #%lld", static_cast<long long>(operand.getImm()));
                        } else if (operand.isExpr()) {
                            std::fprintf(stderr, " expr(%lld)",
                                         static_cast<long long>(operand_immediate(instruction, k)));
                        }
                    }
                    std::fprintf(stderr, "\n");
                }
                break;
            }
        }
    }
    std::abort();
}

int IrLifter::decode_reg_r(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    if (name == "SP") return 29;
    if (name == "FP") return 30;
    if (name == "LR") return 31;
    const int index = parse_prefixed_int(name, 'R');
    return (index >= 0 && index < 32) ? index : -1;
}

int IrLifter::decode_reg_d(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    const int index = parse_prefixed_int(name, 'D');
    return (index >= 0 && index < 16) ? (index * 2) : -1;
}

int IrLifter::decode_reg_p(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    const int index = parse_prefixed_int(name, 'P');
    return (index >= 0 && index < 4) ? index : -1;
}

int IrLifter::decode_reg_v(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    if (name == "VTMP") return 32;
    const int index = parse_prefixed_int(name, 'V');
    return (index >= 0 && index < 32) ? index : -1;
}

int IrLifter::decode_reg_w(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    const int index = parse_prefixed_int(name, 'W');
    return (index >= 0 && index < 16) ? (index * 2) : -1;
}

int IrLifter::decode_reg_q(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    const int index = parse_prefixed_int(name, 'Q');
    return (index >= 0 && index < 4) ? index : -1;
}

int IrLifter::decode_reg_control(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    if (name == "SA0" || name == "C0") return 0;
    if (name == "LC0" || name == "C1") return 1;
    if (name == "SA1" || name == "C2") return 2;
    if (name == "LC1" || name == "C3") return 3;
    if (name == "P3_0" || name == "C4") return 4;
    if (name == "M0" || name == "C6") return 6;
    if (name == "M1" || name == "C7") return 7;
    if (name == "USR" || name == "C8") return 8;
    if (name == "PC" || name == "C9") return 9;
    if (name == "UGP" || name == "C10") return 10;
    if (name == "GP" || name == "C11") return 11;
    if (name == "CS0" || name == "C12") return 12;
    if (name == "CS1" || name == "C13") return 13;
    if (name == "UPCYCLELO" || name == "C14") return 14;
    if (name == "UPCYCLEHI" || name == "C15") return 15;
    if (name == "FRAMELIMIT" || name == "C16") return 16;
    if (name == "FRAMEKEY" || name == "C17") return 17;
    if (name == "UTIMERLO" || name == "C30") return 30;
    if (name == "UTIMERHI" || name == "C31") return 31;
    return -1;
}

int IrLifter::decode_reg_control_pair(unsigned mc_register) const {
    const std::string name = disassembler_.register_name(mc_register);
    if (name == "C1_0") return 0;
    if (name == "C3_2") return 2;
    if (name == "C7_6") return 6;
    if (name == "C9_8") return 8;
    if (name == "C11_10") return 10;
    if (name == "C13_12") return 12;
    if (name == "C15_14" || name == "UPCYCLE") return 14;
    if (name == "C17_16") return 16;
    if (name == "C31_30" || name == "UTIMER") return 30;
    return -1;
}

llvm::Value * IrLifter::gep_cpu(llvm::IRBuilder<> * builder, size_t byte_offset) {
    return builder->CreateConstGEP1_64(int8_type_, cpu_argument_, byte_offset);
}

llvm::Value * IrLifter::gep_r(llvm::IRBuilder<> * builder, int index) {
    return gep_cpu(builder, offsetof(CpuState, r) + static_cast<size_t>(index) * 4);
}

llvm::Value * IrLifter::gep_p(llvm::IRBuilder<> * builder, int index) {
    return gep_cpu(builder, offsetof(CpuState, p) + static_cast<size_t>(index));
}

llvm::Value * IrLifter::gep_v(llvm::IRBuilder<> * builder, int index) {
    return gep_cpu(builder, offsetof(CpuState, v) + static_cast<size_t>(index) * 128);
}

llvm::Value * IrLifter::gep_q(llvm::IRBuilder<> * builder, int index) {
    return gep_cpu(builder, offsetof(CpuState, q) + static_cast<size_t>(index) * 128);
}

llvm::AllocaInst * IrLifter::get_local_r(int index, bool is_write) {
    if (local_r_[index] == nullptr) local_r_[index] = make_entry_alloca(current_function_, int32_type_, 4);
    if (is_write) written_r_[index] = true;
    return local_r_[index];
}

llvm::AllocaInst * IrLifter::get_local_p(int index, bool is_write) {
    if (local_p_[index] == nullptr) local_p_[index] = make_entry_alloca(current_function_, int8_type_, 1);
    if (is_write) written_p_[index] = true;
    return local_p_[index];
}

llvm::AllocaInst * IrLifter::get_local_control(LocalControl control, bool is_write) {
    if (local_control_[control] == nullptr) {
        local_control_[control] = make_entry_alloca(current_function_, int32_type_, 4);
    }
    if (is_write) written_control_[control] = true;
    return local_control_[control];
}

void IrLifter::tag_cpu_memory(llvm::Instruction * instruction) const {
    instruction->setMetadata(llvm::LLVMContext::MD_alias_scope, cpu_scope_list_);
    instruction->setMetadata(llvm::LLVMContext::MD_noalias, guest_scope_list_);
}

void IrLifter::tag_guest_memory(llvm::Instruction * instruction) const {
    instruction->setMetadata(llvm::LLVMContext::MD_alias_scope, guest_scope_list_);
    instruction->setMetadata(llvm::LLVMContext::MD_noalias, cpu_scope_list_);
}

llvm::Value * IrLifter::load_local_r(llvm::IRBuilder<> * builder, int index) {
    if (has_const_r_[index]) return builder->getInt32(const_r_[index]);
    return builder->CreateAlignedLoad(int32_type_, get_local_r(index, false), llvm::Align(4));
}

void IrLifter::store_local_r(llvm::IRBuilder<> * builder, int index, llvm::Value * value) {
    builder->CreateAlignedStore(value, get_local_r(index, true), llvm::Align(4));
    if (const auto * constant = llvm::dyn_cast<llvm::ConstantInt>(value)) {
        has_const_r_[index] = true;
        const_r_[index] = static_cast<uint32_t>(constant->getZExtValue());
    } else {
        has_const_r_[index] = false;
    }
}

llvm::Value * IrLifter::load_local_p(llvm::IRBuilder<> * builder, int index) {
    return builder->CreateAlignedLoad(int8_type_, get_local_p(index, false), llvm::Align(1));
}

void IrLifter::store_local_p(llvm::IRBuilder<> * builder, int index, llvm::Value * value) {
    builder->CreateAlignedStore(value, get_local_p(index, true), llvm::Align(1));
}

llvm::Value * IrLifter::load_local_control(llvm::IRBuilder<> * builder, LocalControl control) {
    return builder->CreateAlignedLoad(int32_type_, get_local_control(control, false), llvm::Align(4));
}

void IrLifter::store_local_control(llvm::IRBuilder<> * builder, LocalControl control, llvm::Value * value) {
    builder->CreateAlignedStore(value, get_local_control(control, true), llvm::Align(4));
}

void IrLifter::clear_const_r() {
    std::memset(has_const_r_, 0, sizeof(has_const_r_));
}

void IrLifter::emit_load_from_cpu(llvm::IRBuilder<> * builder) {
    for (int i = 0; i < 32; ++i) {
        if (local_r_[i] != nullptr) {
            auto * value = builder->CreateAlignedLoad(int32_type_, gep_r(builder, i), llvm::Align(4));
            tag_cpu_memory(value);
            builder->CreateAlignedStore(value, local_r_[i], llvm::Align(4));
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (local_p_[i] != nullptr) {
            auto * value = builder->CreateAlignedLoad(int8_type_, gep_p(builder, i), llvm::Align(1));
            tag_cpu_memory(value);
            builder->CreateAlignedStore(value, local_p_[i], llvm::Align(1));
        }
    }
    for (int i = 0; i < kControlCount; ++i) {
        if (local_control_[i] != nullptr) {
            auto * value = builder->CreateAlignedLoad(
                int32_type_, gep_cpu(builder, kControlOffsets[i]), llvm::Align(4));
            tag_cpu_memory(value);
            builder->CreateAlignedStore(value, local_control_[i], llvm::Align(4));
        }
    }
}

void IrLifter::emit_flush_to_cpu(llvm::IRBuilder<> * builder) {
    for (int i = 0; i < 32; ++i) {
        if (written_r_[i]) {
            llvm::Value * value = builder->CreateAlignedLoad(int32_type_, local_r_[i], llvm::Align(4));
            tag_cpu_memory(builder->CreateAlignedStore(value, gep_r(builder, i), llvm::Align(4)));
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (written_p_[i]) {
            llvm::Value * value = builder->CreateAlignedLoad(int8_type_, local_p_[i], llvm::Align(1));
            tag_cpu_memory(builder->CreateAlignedStore(value, gep_p(builder, i), llvm::Align(1)));
        }
    }
    for (int i = 0; i < kControlCount; ++i) {
        if (written_control_[i]) {
            llvm::Value * value = builder->CreateAlignedLoad(int32_type_, local_control_[i], llvm::Align(4));
            tag_cpu_memory(builder->CreateAlignedStore(value, gep_cpu(builder, kControlOffsets[i]), llvm::Align(4)));
        }
    }
}

llvm::CallInst * IrLifter::emit_cpu_call(llvm::IRBuilder<> * builder,
                                         llvm::FunctionCallee callee,
                                         llvm::ArrayRef<llvm::Value *> args) {
    clear_const_r();
    llvm::CallInst * call = builder->CreateCall(callee, args);
    cpu_call_sites_.push_back(call);
    return call;
}

llvm::Value * IrLifter::read_r(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    check_register_index("R", index, 32, state->packet_address);
    if (state->old_r[index] == nullptr) {
        state->old_r[index] = load_local_r(builder, index);
    }
    return state->old_r[index];
}

llvm::Value * IrLifter::read_r_new(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    check_register_index("R_new", index, 32, state->packet_address);
    if (state->new_r[index] != nullptr) return state->new_r[index];
    return read_r(builder, state, index);
}

void IrLifter::write_r(PacketState * state, int index, llvm::Value * value) {
    check_register_index("R_w", index, 32, state->packet_address);
    state->new_r[index] = value;
}

llvm::Value * IrLifter::read_d(llvm::IRBuilder<> * builder, PacketState * state, int base_index) {
    check_register_index("D", base_index, 31, state->packet_address);
    llvm::Value * low = builder->CreateZExt(read_r(builder, state, base_index), int64_type_);
    llvm::Value * high = builder->CreateZExt(read_r(builder, state, base_index + 1), int64_type_);
    return builder->CreateOr(low, builder->CreateShl(high, 32));
}

void IrLifter::write_d(llvm::IRBuilder<> * builder, PacketState * state, int base_index, llvm::Value * value64) {
    check_register_index("D_w", base_index, 31, state->packet_address);
    write_r(state, base_index, builder->CreateTrunc(value64, int32_type_));
    write_r(state, base_index + 1, builder->CreateTrunc(builder->CreateLShr(value64, 32), int32_type_));
}

llvm::Value * IrLifter::read_p_i8(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    check_register_index("P", index, 4, state->packet_address);
    if (state->old_p[index] == nullptr) {
        state->old_p[index] = load_local_p(builder, index);
    }
    return state->old_p[index];
}

llvm::Value * IrLifter::read_p_i1(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    return builder->CreateTrunc(read_p_i8(builder, state, index), int1_type_);
}

llvm::Value * IrLifter::read_p_new_i1(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    check_register_index("P_new", index, 4, state->packet_address);
    if (state->new_p[index] != nullptr) return builder->CreateTrunc(state->new_p[index], int1_type_);
    return read_p_i1(builder, state, index);
}

void IrLifter::write_p_i8(llvm::IRBuilder<> * builder, PacketState * state, int index, llvm::Value * value8) {
    check_register_index("P_w8", index, 4, state->packet_address);
    state->new_p[index] = state->new_p[index] != nullptr
                              ? builder->CreateAnd(state->new_p[index], value8)
                              : value8;
}

void IrLifter::write_p_i1(llvm::IRBuilder<> * builder, PacketState * state, int index, llvm::Value * value1) {
    check_register_index("P_w1", index, 4, state->packet_address);
    llvm::Value * value8 = builder->CreateSExt(value1, int8_type_);
    state->new_p[index] = state->new_p[index] != nullptr
                              ? builder->CreateAnd(state->new_p[index], value8)
                              : value8;
}

llvm::Value * IrLifter::read_control(llvm::IRBuilder<> * builder, PacketState * state, int control_index) {
    switch (control_index) {
        case 0:
            if (state->old_sa0 == nullptr) state->old_sa0 = load_local_control(builder, kControlSa0);
            return state->old_sa0;
        case 1:
            if (state->old_lc0 == nullptr) state->old_lc0 = load_local_control(builder, kControlLc0);
            return state->old_lc0;
        case 2:
            if (state->old_sa1 == nullptr) state->old_sa1 = load_local_control(builder, kControlSa1);
            return state->old_sa1;
        case 3:
            if (state->old_lc1 == nullptr) state->old_lc1 = load_local_control(builder, kControlLc1);
            return state->old_lc1;
        case 4: {
            llvm::Value * p0 = builder->CreateZExt(read_p_i8(builder, state, 0), int32_type_);
            llvm::Value * p1 = builder->CreateZExt(read_p_i8(builder, state, 1), int32_type_);
            llvm::Value * p2 = builder->CreateZExt(read_p_i8(builder, state, 2), int32_type_);
            llvm::Value * p3 = builder->CreateZExt(read_p_i8(builder, state, 3), int32_type_);
            llvm::Value * result = builder->CreateOr(p0, builder->CreateShl(p1, 8));
            result = builder->CreateOr(result, builder->CreateShl(p2, 16));
            return builder->CreateOr(result, builder->CreateShl(p3, 24));
        }
        case 6:
            if (state->old_m[0] == nullptr) state->old_m[0] = load_local_control(builder, kControlM0);
            return state->old_m[0];
        case 7:
            if (state->old_m[1] == nullptr) state->old_m[1] = load_local_control(builder, kControlM1);
            return state->old_m[1];
        case 8:
            if (state->old_usr == nullptr) state->old_usr = load_local_control(builder, kControlUsr);
            return state->old_usr;
        case 9:
            return builder->getInt32(state->packet_address + options_.load_bias);
        case 10:
            if (state->old_ugp == nullptr) state->old_ugp = load_local_control(builder, kControlUgp);
            return state->old_ugp;
        case 11:
            if (state->old_gp == nullptr) state->old_gp = load_local_control(builder, kControlGp);
            return state->old_gp;
        case 12:
            if (state->old_cs[0] == nullptr) state->old_cs[0] = load_local_control(builder, kControlCs0);
            return state->old_cs[0];
        case 13:
            if (state->old_cs[1] == nullptr) state->old_cs[1] = load_local_control(builder, kControlCs1);
            return state->old_cs[1];
        case 14: {
            llvm::Value * cycles = builder->CreateCall(runtime_read_upcycle_);
            return builder->CreateTrunc(cycles, int32_type_);
        }
        case 15: {
            llvm::Value * cycles = builder->CreateCall(runtime_read_upcycle_);
            return builder->CreateTrunc(builder->CreateLShr(cycles, 32), int32_type_);
        }
        case 30: {
            llvm::Value * timer = builder->CreateCall(runtime_read_utimer_);
            return builder->CreateTrunc(timer, int32_type_);
        }
        case 31: {
            llvm::Value * timer = builder->CreateCall(runtime_read_utimer_);
            return builder->CreateTrunc(builder->CreateLShr(timer, 32), int32_type_);
        }
        default:
            return builder->getInt32(0);
    }
}

void IrLifter::write_control(llvm::IRBuilder<> * builder,
                             PacketState * state,
                             int control_index,
                             llvm::Value * value) {
    switch (control_index) {
        case 0: state->new_sa0 = value; break;
        case 1: state->new_lc0 = value; break;
        case 2: state->new_sa1 = value; break;
        case 3: state->new_lc1 = value; break;
        case 4:
            state->new_p[0] = builder->CreateTrunc(value, int8_type_);
            state->new_p[1] = builder->CreateTrunc(builder->CreateLShr(value, 8), int8_type_);
            state->new_p[2] = builder->CreateTrunc(builder->CreateLShr(value, 16), int8_type_);
            state->new_p[3] = builder->CreateTrunc(builder->CreateLShr(value, 24), int8_type_);
            break;
        case 6: state->new_m[0] = value; break;
        case 7: state->new_m[1] = value; break;
        case 8: state->new_usr = value; break;
        case 10: state->new_ugp = value; break;
        case 11: state->new_gp = value; break;
        case 12: state->new_cs[0] = value; break;
        case 13: state->new_cs[1] = value; break;
        default: break;
    }
}

llvm::Value * IrLifter::read_v(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    if (index == 32) {
        return state->vtmp_gather != nullptr ? state->vtmp_gather : llvm::Constant::getNullValue(vec128_i8_type_);
    }
    check_register_index("V", index, 32, state->packet_address);
    if (state->vtmp[index] != nullptr) return state->vtmp[index];
    if (state->vcur[index] != nullptr) return state->vcur[index];
    if (state->old_v[index] == nullptr) {
        auto * load = builder->CreateAlignedLoad(vec128_i8_type_, gep_v(builder, index), llvm::Align(64));
        tag_cpu_memory(load);
        state->old_v[index] = load;
    }
    return state->old_v[index];
}

llvm::Value * IrLifter::read_v_new(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    if (index == 32) {
        return state->vtmp_gather != nullptr ? state->vtmp_gather : llvm::Constant::getNullValue(vec128_i8_type_);
    }
    check_register_index("V_new", index, 32, state->packet_address);
    if (state->new_v[index] != nullptr) return state->new_v[index];
    return read_v(builder, state, index);
}

void IrLifter::write_v(PacketState * state, int index, llvm::Value * value) {
    check_register_index("V_w", index, 32, state->packet_address);
    state->new_v[index] = value;
}

void IrLifter::write_v_tmp(PacketState * state, int index, llvm::Value * value) {
    check_register_index("V_tmp", index, 32, state->packet_address);
    state->vtmp[index] = value;
}

void IrLifter::write_v_cur(PacketState * state, int index, llvm::Value * value) {
    check_register_index("V_cur", index, 32, state->packet_address);
    state->vcur[index] = value;
    state->new_v[index] = value;
}

llvm::Value * IrLifter::read_q(llvm::IRBuilder<> * builder, PacketState * state, int index) {
    check_register_index("Q", index, 4, state->packet_address);
    if (state->old_q[index] == nullptr) {
        auto * load = builder->CreateAlignedLoad(vec128_i8_type_, gep_q(builder, index), llvm::Align(64));
        tag_cpu_memory(load);
        state->old_q[index] = load;
    }
    return state->old_q[index];
}

void IrLifter::write_q(PacketState * state, int index, llvm::Value * value) {
    check_register_index("Q_w", index, 4, state->packet_address);
    state->new_q[index] = value;
}

llvm::Value * IrLifter::guest_pointer(llvm::IRBuilder<> * builder, llvm::Value * guest_address32) {
    return builder->CreateGEP(int8_type_, memory_base_, builder->CreateZExt(guest_address32, int64_type_));
}

llvm::Value * IrLifter::load_guest(llvm::IRBuilder<> * builder,
                                   llvm::Value * guest_address32,
                                   llvm::Type * type,
                                   unsigned alignment,
                                   bool is_stack) {
    auto * load_instruction = builder->CreateAlignedLoad(
        type, guest_pointer(builder, guest_address32), llvm::Align(alignment));
    tag_guest_memory(load_instruction);
    if (!is_stack && type == int32_type_ && alignment >= 4) {
        load_instruction->setOrdering(llvm::AtomicOrdering::Acquire);
    }
    return load_instruction;
}

void IrLifter::store_guest(llvm::IRBuilder<> * builder,
                           llvm::Value * guest_address32,
                           llvm::Value * value,
                           unsigned alignment,
                           bool is_stack) {
    auto * store_instruction = builder->CreateAlignedStore(
        value, guest_pointer(builder, guest_address32), llvm::Align(alignment));
    tag_guest_memory(store_instruction);
    if (!is_stack && value->getType() == int32_type_ && alignment >= 4) {
        store_instruction->setOrdering(llvm::AtomicOrdering::Release);
    }
}

llvm::Value * IrLifter::load_guest_v128(llvm::IRBuilder<> * builder,
                                        llvm::Value * guest_address32,
                                        bool align_down) {
    llvm::Value * address = align_down
                                ? builder->CreateAnd(guest_address32, builder->getInt32(~127u))
                                : guest_address32;
    auto * load_instruction = builder->CreateAlignedLoad(
        vec128_i8_type_, guest_pointer(builder, address), llvm::Align(align_down ? 128 : 1));
    tag_guest_memory(load_instruction);
    return load_instruction;
}

void IrLifter::store_guest_v128(llvm::IRBuilder<> * builder,
                                llvm::Value * guest_address32,
                                llvm::Value * value,
                                bool align_down) {
    llvm::Value * address = align_down
                                ? builder->CreateAnd(guest_address32, builder->getInt32(~127u))
                                : guest_address32;
    auto * store_instruction = builder->CreateAlignedStore(
        value, guest_pointer(builder, address), llvm::Align(align_down ? 128 : 1));
    tag_guest_memory(store_instruction);
}

int64_t IrLifter::operand_immediate(const llvm::MCInst & instruction, unsigned index) const {
    if (index < instruction.getNumOperands()) {
        const llvm::MCOperand & operand = instruction.getOperand(index);
        if (operand.isImm()) return operand.getImm();
        if (operand.isExpr()) {
            if (const auto * constant_expression = llvm::dyn_cast<llvm::MCConstantExpr>(operand.getExpr())) {
                return constant_expression->getValue();
            }
        }
    }
    std::fprintf(stderr, "[dsp2x86] op_imm mismatch: opc=%s idx=%u numOps=%u\n",
                 disassembler_.opcode_name(instruction.getOpcode()).c_str(), index, instruction.getNumOperands());
    for (unsigned k = 0; k < instruction.getNumOperands(); ++k) {
        const auto & operand = instruction.getOperand(k);
        if (operand.isReg()) {
            std::fprintf(stderr, "  op[%u]=reg(%s)\n", k, disassembler_.register_name(operand.getReg()).c_str());
        } else if (operand.isImm()) {
            std::fprintf(stderr, "  op[%u]=imm(%lld)\n", k, static_cast<long long>(operand.getImm()));
        } else if (operand.isExpr()) {
            std::fprintf(stderr, "  op[%u]=expr\n", k);
        } else {
            std::fprintf(stderr, "  op[%u]=other\n", k);
        }
    }
    std::abort();
}

unsigned IrLifter::operand_register(const llvm::MCInst & instruction, unsigned index) const {
    if (index >= instruction.getNumOperands() || !instruction.getOperand(index).isReg()) {
        std::fprintf(stderr, "[dsp2x86] op_reg mismatch: opc=%s idx=%u numOps=%u\n",
                     disassembler_.opcode_name(instruction.getOpcode()).c_str(), index, instruction.getNumOperands());
        for (unsigned k = 0; k < instruction.getNumOperands(); ++k) {
            const auto & operand = instruction.getOperand(k);
            if (operand.isReg()) {
                std::fprintf(stderr, "  op[%u]=reg(%s)\n", k, disassembler_.register_name(operand.getReg()).c_str());
            } else if (operand.isImm()) {
                std::fprintf(stderr, "  op[%u]=imm(%lld)\n", k, static_cast<long long>(operand.getImm()));
            } else if (operand.isExpr()) {
                std::fprintf(stderr, "  op[%u]=expr(%lld)\n", k,
                             static_cast<long long>(operand_immediate(instruction, k)));
            } else {
                std::fprintf(stderr, "  op[%u]=other\n", k);
            }
        }
        std::abort();
    }
    return instruction.getOperand(index).getReg();
}

uint32_t IrLifter::branch_target(const llvm::MCInst & instruction, unsigned index, uint32_t packet_address) const {
    (void)packet_address;
    return static_cast<uint32_t>(operand_immediate(instruction, index));
}

void IrLifter::record_usr_overflow(llvm::IRBuilder<> * builder, PacketState * state, llvm::Value * overflowed) {
    if (state == nullptr) return;
    state->usr_overflow =
        (state->usr_overflow != nullptr) ? builder->CreateOr(state->usr_overflow, overflowed) : overflowed;
}

llvm::Value * IrLifter::saturate_signed(llvm::IRBuilder<> * builder,
                                        llvm::Value * value,
                                        unsigned destination_bits,
                                        PacketState * state) {
    llvm::Type * type = value->getType();
    const int64_t upper = (1ll << (destination_bits - 1)) - 1;
    const int64_t lower = -(1ll << (destination_bits - 1));
    llvm::Value * max_value = llvm::ConstantInt::getSigned(type, upper);
    llvm::Value * min_value = llvm::ConstantInt::getSigned(type, lower);
    llvm::Value * too_high = builder->CreateICmpSGT(value, max_value);
    llvm::Value * too_low = builder->CreateICmpSLT(value, min_value);
    record_usr_overflow(builder, state, builder->CreateOr(too_high, too_low));
    llvm::Value * clamped = builder->CreateSelect(too_high, max_value, value);
    clamped = builder->CreateSelect(too_low, min_value, clamped);
    return clamped;
}

llvm::Value * IrLifter::saturate_unsigned(llvm::IRBuilder<> * builder,
                                          llvm::Value * value,
                                          unsigned destination_bits,
                                          PacketState * state) {
    llvm::Type * type = value->getType();
    const uint64_t upper = (destination_bits == 64) ? ~0ull : ((1ull << destination_bits) - 1ull);
    llvm::Value * max_value = llvm::ConstantInt::get(type, upper);
    llvm::Value * zero = llvm::ConstantInt::get(type, 0);
    llvm::Value * too_low = builder->CreateICmpSLT(value, zero);
    llvm::Value * too_high = builder->CreateICmpSGT(value, max_value);
    record_usr_overflow(builder, state, builder->CreateOr(too_low, too_high));
    llvm::Value * clamped = builder->CreateSelect(too_low, zero, value);
    clamped = builder->CreateSelect(too_high, max_value, clamped);
    return clamped;
}

llvm::Value * IrLifter::arithmetic_shift_right_i32(llvm::IRBuilder<> * builder,
                                                   llvm::Value * value,
                                                   llvm::Value * shift,
                                                   bool round,
                                                   bool saturate,
                                                   PacketState * state) {
    llvm::Value * shift7 = builder->CreateSExt(builder->CreateTrunc(shift, builder->getIntNTy(7)), int32_type_);
    llvm::Value * value64 = builder->CreateSExt(value, int64_type_);
    llvm::Value * is_negative = builder->CreateICmpSLT(shift7, builder->getInt32(0));

    llvm::Value * right_shift = builder->CreateSelect(
        builder->CreateICmpSGE(shift7, builder->getInt32(63)),
        builder->getInt32(63),
        builder->CreateSelect(is_negative, builder->getInt32(0), shift7));
    llvm::Value * right_shift64 = builder->CreateZExt(right_shift, int64_type_);
    llvm::Value * right_value64 = value64;
    if (round) {
        llvm::Value * has_right_shift = builder->CreateICmpSGT(right_shift, builder->getInt32(0));
        llvm::Value * half = builder->CreateShl(builder->getInt64(1),
                                                builder->CreateSub(right_shift64, builder->getInt64(1)));
        right_value64 = builder->CreateSelect(has_right_shift, builder->CreateAdd(value64, half), value64);
    }
    llvm::Value * right_result = builder->CreateAShr(right_value64, right_shift64);

    llvm::Value * left_shift = builder->CreateSelect(is_negative, builder->CreateNeg(shift7), builder->getInt32(0));
    llvm::Value * left_shift_ge32 = builder->CreateICmpSGE(left_shift, builder->getInt32(32));
    llvm::Value * left_shift_clamped = builder->CreateSelect(left_shift_ge32, builder->getInt32(32), left_shift);
    llvm::Value * left_raw = builder->CreateShl(value64, builder->CreateZExt(left_shift_clamped, int64_type_));
    llvm::Value * left_result = left_raw;
    if (saturate) {
        llvm::Value * value_negative = builder->CreateICmpSLT(value, builder->getInt32(0));
        llvm::Value * value_zero = builder->CreateICmpEQ(value, builder->getInt32(0));
        llvm::Value * saturated_limit = builder->CreateSelect(
            value_zero, builder->getInt64(0),
            builder->CreateSelect(value_negative, builder->getInt64(-0x80000000ll), builder->getInt64(0x7fffffffll)));
        llvm::Value * left_saturated = saturate_signed(builder, left_raw, 32);
        left_result = builder->CreateSelect(left_shift_ge32, saturated_limit, left_saturated);
        llvm::Value * left_overflow = builder->CreateAnd(
            is_negative,
            builder->CreateSelect(
                left_shift_ge32,
                builder->CreateNot(value_zero),
                builder->CreateICmpNE(left_saturated, left_raw)));
        record_usr_overflow(builder, state, left_overflow);
    } else {
        left_result = builder->CreateSelect(left_shift_ge32, builder->getInt64(0), left_raw);
    }

    llvm::Value * result64 = builder->CreateSelect(is_negative, left_result, right_result);
    return builder->CreateTrunc(result64, int32_type_);
}

llvm::Value * IrLifter::arithmetic_shift_left_i32(llvm::IRBuilder<> * builder,
                                                  llvm::Value * value,
                                                  llvm::Value * shift,
                                                  bool saturate,
                                                  PacketState * state) {
    llvm::Value * shift7 = builder->CreateSExt(builder->CreateTrunc(shift, builder->getIntNTy(7)), int32_type_);
    llvm::Value * value64 = builder->CreateSExt(value, int64_type_);
    llvm::Value * is_negative = builder->CreateICmpSLT(shift7, builder->getInt32(0));

    llvm::Value * right_shift_raw =
        builder->CreateSelect(is_negative, builder->CreateNeg(shift7), builder->getInt32(0));
    llvm::Value * right_shift = builder->CreateSelect(
        builder->CreateICmpSGE(right_shift_raw, builder->getInt32(63)),
        builder->getInt32(63),
        right_shift_raw);
    llvm::Value * right_result = builder->CreateAShr(value64, builder->CreateZExt(right_shift, int64_type_));

    llvm::Value * left_shift = builder->CreateSelect(is_negative, builder->getInt32(0), shift7);
    llvm::Value * left_shift_ge32 = builder->CreateICmpSGE(left_shift, builder->getInt32(32));
    llvm::Value * left_shift_clamped = builder->CreateSelect(left_shift_ge32, builder->getInt32(32), left_shift);
    llvm::Value * left_raw = builder->CreateShl(value64, builder->CreateZExt(left_shift_clamped, int64_type_));
    llvm::Value * left_result = left_raw;
    if (saturate) {
        llvm::Value * value_negative = builder->CreateICmpSLT(value, builder->getInt32(0));
        llvm::Value * value_zero = builder->CreateICmpEQ(value, builder->getInt32(0));
        llvm::Value * saturated_limit = builder->CreateSelect(
            value_zero, builder->getInt64(0),
            builder->CreateSelect(value_negative, builder->getInt64(-0x80000000ll), builder->getInt64(0x7fffffffll)));
        llvm::Value * left_saturated = saturate_signed(builder, left_raw, 32);
        left_result = builder->CreateSelect(left_shift_ge32, saturated_limit, left_saturated);
        llvm::Value * left_overflow = builder->CreateAnd(
            builder->CreateNot(is_negative),
            builder->CreateSelect(
                left_shift_ge32,
                builder->CreateNot(value_zero),
                builder->CreateICmpNE(left_saturated, left_raw)));
        record_usr_overflow(builder, state, left_overflow);
    } else {
        left_result = builder->CreateSelect(left_shift_ge32, builder->getInt64(0), left_raw);
    }

    llvm::Value * result64 = builder->CreateSelect(is_negative, right_result, left_result);
    return builder->CreateTrunc(result64, int32_type_);
}

llvm::Value * IrLifter::q_to_mask_i8(llvm::IRBuilder<> * builder, llvm::Value * q_value) {
    llvm::Value * ones = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(128), builder->getInt8(1));
    return builder->CreateICmpNE(builder->CreateAnd(q_value, ones), llvm::Constant::getNullValue(vec128_i8_type_));
}

llvm::Value * IrLifter::q_to_mask_i16(llvm::IRBuilder<> * builder, llvm::Value * q_value) {
    llvm::Value * q64 = builder->CreateBitCast(q_value, vec64_i16_type_);
    llvm::Value * ones = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(1));
    return builder->CreateICmpNE(builder->CreateAnd(q64, ones), llvm::Constant::getNullValue(vec64_i16_type_));
}

llvm::Value * IrLifter::q_to_mask_i32(llvm::IRBuilder<> * builder, llvm::Value * q_value) {
    llvm::Value * q32 = builder->CreateBitCast(q_value, vec32_i32_type_);
    llvm::Value * ones = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt32(1));
    return builder->CreateICmpNE(builder->CreateAnd(q32, ones), llvm::Constant::getNullValue(vec32_i32_type_));
}

llvm::Value * IrLifter::mask_i8_to_q(llvm::IRBuilder<> * builder, llvm::Value * mask128) {
    return builder->CreateSExt(mask128, vec128_i8_type_);
}

llvm::Value * IrLifter::mask_i16_to_q(llvm::IRBuilder<> * builder, llvm::Value * mask64) {
    return builder->CreateBitCast(builder->CreateSExt(mask64, vec64_i16_type_), vec128_i8_type_);
}

llvm::Value * IrLifter::mask_i32_to_q(llvm::IRBuilder<> * builder, llvm::Value * mask32) {
    return builder->CreateBitCast(builder->CreateSExt(mask32, vec32_i32_type_), vec128_i8_type_);
}

llvm::AllocaInst * IrLifter::get_scratch_vector(unsigned index) {
    if (scratch_vectors_[index] == nullptr) {
        scratch_vectors_[index] = make_entry_alloca(current_function_, vec128_i8_type_, 64);
    }
    return scratch_vectors_[index];
}

llvm::AllocaInst * IrLifter::get_scratch_align_buffer() {
    if (scratch_align_buffer_ == nullptr) {
        scratch_align_buffer_ = make_entry_alloca(current_function_, llvm::ArrayType::get(int8_type_, 256), 64);
    }
    return scratch_align_buffer_;
}

llvm::AllocaInst * IrLifter::get_scratch_predicate() {
    if (scratch_predicate_ == nullptr) {
        scratch_predicate_ = make_entry_alloca(current_function_, int8_type_, 1);
    }
    return scratch_predicate_;
}

llvm::Value * IrLifter::hvx_call_unary(llvm::IRBuilder<> * builder, llvm::FunctionCallee function, llvm::Value * a) {
    auto * destination = get_scratch_vector(0);
    auto * source_a = get_scratch_vector(1);
    builder->CreateAlignedStore(a, source_a, llvm::Align(64));
    builder->CreateCall(function, {destination, source_a});
    return builder->CreateAlignedLoad(vec128_i8_type_, destination, llvm::Align(64));
}

llvm::Value * IrLifter::hvx_call_binary(llvm::IRBuilder<> * builder,
                                        llvm::FunctionCallee function,
                                        llvm::Value * a,
                                        llvm::Value * b) {
    auto * destination = get_scratch_vector(0);
    auto * source_a = get_scratch_vector(1);
    auto * source_b = get_scratch_vector(2);
    builder->CreateAlignedStore(a, source_a, llvm::Align(64));
    builder->CreateAlignedStore(b, source_b, llvm::Align(64));
    builder->CreateCall(function, {destination, source_a, source_b});
    return builder->CreateAlignedLoad(vec128_i8_type_, destination, llvm::Align(64));
}

std::pair<llvm::Value *, llvm::Value *> IrLifter::hvx_call_unary_pair(llvm::IRBuilder<> * builder,
                                                                      llvm::FunctionCallee function,
                                                                      llvm::Value * a) {
    auto * destination_low = get_scratch_vector(0);
    auto * destination_high = get_scratch_vector(1);
    auto * source_a = get_scratch_vector(2);
    builder->CreateAlignedStore(a, source_a, llvm::Align(64));
    builder->CreateCall(function, {destination_low, destination_high, source_a});
    return {
        builder->CreateAlignedLoad(vec128_i8_type_, destination_low, llvm::Align(64)),
        builder->CreateAlignedLoad(vec128_i8_type_, destination_high, llvm::Align(64))
    };
}

std::pair<llvm::Value *, llvm::Value *> IrLifter::hvx_call_binary_pair(llvm::IRBuilder<> * builder,
                                                                       llvm::FunctionCallee function,
                                                                       llvm::Value * a,
                                                                       llvm::Value * b) {
    auto * destination_low = get_scratch_vector(0);
    auto * destination_high = get_scratch_vector(1);
    auto * source_a = get_scratch_vector(2);
    auto * source_b = get_scratch_vector(3);
    builder->CreateAlignedStore(a, source_a, llvm::Align(64));
    builder->CreateAlignedStore(b, source_b, llvm::Align(64));
    builder->CreateCall(function, {destination_low, destination_high, source_a, source_b});
    return {
        builder->CreateAlignedLoad(vec128_i8_type_, destination_low, llvm::Align(64)),
        builder->CreateAlignedLoad(vec128_i8_type_, destination_high, llvm::Align(64))
    };
}

llvm::Value * IrLifter::hvx_call_accumulate_binary(llvm::IRBuilder<> * builder,
                                                   llvm::FunctionCallee function,
                                                   llvm::Value * accumulator,
                                                   llvm::Value * a,
                                                   llvm::Value * b) {
    auto * destination_accumulator = get_scratch_vector(0);
    auto * source_a = get_scratch_vector(1);
    auto * source_b = get_scratch_vector(2);
    builder->CreateAlignedStore(accumulator, destination_accumulator, llvm::Align(64));
    builder->CreateAlignedStore(a, source_a, llvm::Align(64));
    builder->CreateAlignedStore(b, source_b, llvm::Align(64));
    builder->CreateCall(function, {destination_accumulator, source_a, source_b});
    return builder->CreateAlignedLoad(vec128_i8_type_, destination_accumulator, llvm::Align(64));
}

bool IrLifter::try_inline_external_call(llvm::IRBuilder<> * builder, const std::string & symbol) {
    auto read_pair = [&](int low_register) {
        llvm::Value * low = builder->CreateZExt(load_local_r(builder, low_register), int64_type_);
        llvm::Value * high = builder->CreateZExt(load_local_r(builder, low_register + 1), int64_type_);
        return builder->CreateOr(low, builder->CreateShl(high, 32));
    };
    auto write_pair = [&](int low_register, llvm::Value * value64) {
        store_local_r(builder, low_register, builder->CreateTrunc(value64, int32_type_));
        store_local_r(builder, low_register + 1, builder->CreateTrunc(builder->CreateLShr(value64, 32), int32_type_));
    };

    if (symbol.rfind("__save_r16_through_r", 0) == 0 && symbol.size() == 22) {
        const int last_register = (symbol[20] - '0') * 10 + (symbol[21] - '0');
        if (last_register == 17 || last_register == 19 || last_register == 21 || last_register == 23 ||
            last_register == 25 || last_register == 27) {
            llvm::Value * frame_pointer = load_local_r(builder, 30);
            uint32_t offset = 0;
            for (int register_index = 16; register_index <= last_register; register_index += 2) {
                offset += 8;
                store_guest(builder, builder->CreateSub(frame_pointer, builder->getInt32(offset)),
                            read_pair(register_index), 8, true);
            }
            return true;
        }
    }
    if (symbol.rfind("__restore_r16_through_r", 0) == 0 && symbol.size() == 42 &&
        symbol.compare(25, 17, "_and_deallocframe") == 0) {
        const int last_register = (symbol[23] - '0') * 10 + (symbol[24] - '0');
        if (last_register == 17 || last_register == 19 || last_register == 21 || last_register == 23 ||
            last_register == 25 || last_register == 27) {
            llvm::Value * frame_pointer = load_local_r(builder, 30);
            uint32_t offset = 0;
            for (int register_index = 16; register_index <= last_register; register_index += 2) {
                offset += 8;
                write_pair(register_index, load_guest(builder,
                                                      builder->CreateSub(frame_pointer, builder->getInt32(offset)),
                                                      int64_type_, 8, true));
            }
            llvm::Value * saved = load_guest(builder, frame_pointer, int64_type_, 8, true);
            store_local_r(builder, 29, builder->CreateAdd(frame_pointer, builder->getInt32(8)));
            store_local_r(builder, 30, builder->CreateTrunc(saved, int32_type_));
            store_local_r(builder, 31, builder->CreateTrunc(builder->CreateLShr(saved, 32), int32_type_));
            return true;
        }
    }

    if (symbol == "memcpy" || symbol == "__hexagon_memcpy_likely_aligned_min32bytes_mult8bytes" ||
        symbol == "memmove" || symbol == "memset") {
        llvm::Value * destination_address = load_local_r(builder, 0);
        llvm::Value * argument1 = load_local_r(builder, 1);
        llvm::Value * length = load_local_r(builder, 2);
        auto * copy_block = llvm::BasicBlock::Create(context_, "memop_do", current_function_);
        auto * done_block = llvm::BasicBlock::Create(context_, "memop_done", current_function_);
        builder->CreateCondBr(builder->CreateICmpNE(length, builder->getInt32(0)), copy_block, done_block);
        builder->SetInsertPoint(copy_block);
        llvm::Value * destination = guest_pointer(builder, destination_address);
        llvm::Value * length64 = builder->CreateZExt(length, int64_type_);
        if (symbol == "memset") {
            auto * call = builder->CreateMemSet(
                destination, builder->CreateTrunc(argument1, int8_type_), length64, llvm::MaybeAlign(1));
            tag_guest_memory(call);
        } else if (symbol == "memmove") {
            auto * call = builder->CreateMemMove(
                destination, llvm::MaybeAlign(1), guest_pointer(builder, argument1), llvm::MaybeAlign(1), length64);
            tag_guest_memory(call);
        } else {
            auto * call = builder->CreateMemCpy(
                destination, llvm::MaybeAlign(1), guest_pointer(builder, argument1), llvm::MaybeAlign(1), length64);
            tag_guest_memory(call);
        }
        builder->CreateBr(done_block);
        builder->SetInsertPoint(done_block);
        clear_const_r();
        return true;
    }

    if (symbol == "__hexagon_divsi3" || symbol == "__hexagon_udivsi3" ||
        symbol == "__hexagon_modsi3" || symbol == "__hexagon_umodsi3") {
        const bool is_signed = (symbol == "__hexagon_divsi3" || symbol == "__hexagon_modsi3");
        const bool is_mod = (symbol == "__hexagon_modsi3" || symbol == "__hexagon_umodsi3");
        llvm::Value * lhs = load_local_r(builder, 0);
        llvm::Value * rhs = load_local_r(builder, 1);
        llvm::Value * is_zero = builder->CreateICmpEQ(rhs, builder->getInt32(0));
        llvm::Value * unsafe = is_zero;
        llvm::Value * fallback = builder->getInt32(0);
        if (is_signed) {
            llvm::Value * is_min_div_neg1 = builder->CreateAnd(
                builder->CreateICmpEQ(lhs, builder->getInt32(0x80000000u)),
                builder->CreateICmpEQ(rhs, builder->getInt32(0xffffffffu)));
            unsafe = builder->CreateOr(is_zero, is_min_div_neg1);
            if (!is_mod) {
                fallback = builder->CreateSelect(is_min_div_neg1, builder->getInt32(0x80000000u), builder->getInt32(0));
            }
        }
        llvm::BasicBlock * previous_block = builder->GetInsertBlock();
        auto * divide_block = llvm::BasicBlock::Create(context_, "div_ok", current_function_);
        auto * done_block = llvm::BasicBlock::Create(context_, "div_done", current_function_);
        builder->CreateCondBr(unsafe, done_block, divide_block);
        builder->SetInsertPoint(divide_block);
        llvm::Value * computed = is_signed ? (is_mod ? builder->CreateSRem(lhs, rhs) : builder->CreateSDiv(lhs, rhs))
                                           : (is_mod ? builder->CreateURem(lhs, rhs) : builder->CreateUDiv(lhs, rhs));
        builder->CreateBr(done_block);
        builder->SetInsertPoint(done_block);
        auto * phi = builder->CreatePHI(int32_type_, 2);
        phi->addIncoming(fallback, previous_block);
        phi->addIncoming(computed, divide_block);
        clear_const_r();
        store_local_r(builder, 0, phi);
        return true;
    }

    if (symbol == "__hexagon_divsf3") {
        llvm::Value * left = builder->CreateBitCast(load_local_r(builder, 0), float32_type_);
        llvm::Value * right = builder->CreateBitCast(load_local_r(builder, 1), float32_type_);
        store_local_r(builder, 0, builder->CreateBitCast(builder->CreateFDiv(left, right), int32_type_));
        return true;
    }
    if (symbol == "__hexagon_adddf3" || symbol == "__hexagon_muldf3" || symbol == "__hexagon_divdf3") {
        llvm::Value * left = builder->CreateBitCast(read_pair(0), float64_type_);
        llvm::Value * right = builder->CreateBitCast(read_pair(2), float64_type_);
        llvm::Value * result = (symbol == "__hexagon_adddf3")   ? builder->CreateFAdd(left, right)
                               : (symbol == "__hexagon_muldf3") ? builder->CreateFMul(left, right)
                                                                : builder->CreateFDiv(left, right);
        write_pair(0, builder->CreateBitCast(result, int64_type_));
        return true;
    }
    if (symbol == "__extendhfsf2") {
        llvm::Value * half = builder->CreateBitCast(builder->CreateTrunc(load_local_r(builder, 0), int16_type_),
                                                    float16_type_);
        llvm::Value * float_value = builder->CreateFPExt(half, float32_type_);
        store_local_r(builder, 0, builder->CreateBitCast(float_value, int32_type_));
        return true;
    }
    if (symbol == "__truncsfhf2") {
        llvm::Value * float_value = builder->CreateBitCast(load_local_r(builder, 0), float32_type_);
        llvm::Value * half = builder->CreateFPTrunc(float_value, float16_type_);
        store_local_r(builder, 0, builder->CreateZExt(builder->CreateBitCast(half, int16_type_), int32_type_));
        return true;
    }
    if (symbol == "__truncdfhf2") {
        llvm::Value * double_value = builder->CreateBitCast(read_pair(0), float64_type_);
        llvm::Value * half = builder->CreateFPTrunc(double_value, float16_type_);
        store_local_r(builder, 0, builder->CreateZExt(builder->CreateBitCast(half, int16_type_), int32_type_));
        return true;
    }
    if (symbol == "HAP_debug" || symbol == "HAP_debug_v2" || symbol == "HAP_power_set" ||
        symbol == "qurt_mem_cache_clean" || symbol == "HAP_munmap2" ||
        symbol == "compute_resource_attr_init" || symbol == "compute_resource_attr_init_v2" ||
        symbol == "compute_resource_attr_set_vtcm_param_v2" || symbol == "compute_resource_attr_set_hmx_param" ||
        symbol == "compute_resource_attr_set_serialize" || symbol == "compute_resource_release") {
        store_local_r(builder, 0, builder->getInt32(0));
        return true;
    }
    if (symbol == "_Feraise" || symbol == "__cxa_finalize" || symbol == "__register_frame_info_bases") {
        return true;
    }
    if (symbol == "qurt_hvx_get_units") {
        store_local_r(builder, 0, builder->getInt32(0x0404u));
        return true;
    }
    if (symbol == "qurt_thread_get_priority") {
        store_local_r(builder, 0, builder->getInt32(100));
        return true;
    }

    return false;
}

void IrLifter::emit_direct_call(llvm::IRBuilder<> * builder, uint32_t unbiased_target) {
    auto is_lifted_self = [&](uint32_t address) {
        if (!image_.function_by_address.count(address)) return false;
        return options_.selected_function_addresses.empty() ||
               options_.selected_function_addresses.count(address) != 0;
    };

    auto plt_it = image_.plt_stubs.find(unbiased_target);
    if (plt_it != image_.plt_stubs.end()) {
        const std::string & symbol = plt_it->second;
        auto auxiliary_it = options_.auxiliary_symbol_addresses.find(symbol);
        if (auxiliary_it != options_.auxiliary_symbol_addresses.end()) {
            emit_cpu_call(builder, get_or_declare_lifted(auxiliary_it->second), {cpu_argument_});
            return;
        }
        auto self_it = image_.symbol_by_name.find(symbol);
        if (self_it != image_.symbol_by_name.end() && is_lifted_self(self_it->second)) {
            emit_cpu_call(builder, get_or_declare_lifted(self_it->second + options_.load_bias), {cpu_argument_});
            return;
        }
        if (try_inline_external_call(builder, symbol)) return;
        emit_cpu_call(builder, runtime_call_external_, {cpu_argument_, intern_string(symbol)});
        return;
    }

    if (is_lifted_self(unbiased_target)) {
        emit_cpu_call(builder, get_or_declare_lifted(unbiased_target + options_.load_bias), {cpu_argument_});
        return;
    }
    auto function_it = image_.function_by_address.find(unbiased_target);
    if (function_it != image_.function_by_address.end() && !function_it->second.name.empty()) {
        if (try_inline_external_call(builder, function_it->second.name)) return;
        emit_cpu_call(builder, runtime_call_external_, {cpu_argument_, intern_string(function_it->second.name)});
        return;
    }

    emit_cpu_call(builder, runtime_call_indirect_,
                  {cpu_argument_, builder->getInt32(unbiased_target + options_.load_bias)});
}

void IrLifter::emit_direct_jump(llvm::IRBuilder<> * builder, uint32_t unbiased_target) {
    auto block_it = blocks_.find(unbiased_target);
    if (block_it != blocks_.end()) {
        builder->CreateBr(block_it->second);
        return;
    }
    emit_direct_call(builder, unbiased_target);
    builder->CreateRetVoid();
}

void IrLifter::emit_indirect_jump(llvm::IRBuilder<> * builder, llvm::Value * target_address) {
    if (!current_source_function_->jump_table_targets.empty()) {
        auto * default_block = llvm::BasicBlock::Create(context_, "ijmp_ext", current_function_);
        auto * switch_instruction = builder->CreateSwitch(
            target_address, default_block, static_cast<unsigned>(current_source_function_->jump_table_targets.size()));
        for (uint32_t target : current_source_function_->jump_table_targets) {
            auto block_it = blocks_.find(target);
            if (block_it != blocks_.end()) {
                switch_instruction->addCase(builder->getInt32(target + options_.load_bias), block_it->second);
            }
        }
        builder->SetInsertPoint(default_block);
        emit_cpu_call(builder, runtime_call_indirect_, {cpu_argument_, target_address});
        builder->CreateRetVoid();
        return;
    }
    emit_cpu_call(builder, runtime_call_indirect_, {cpu_argument_, target_address});
    builder->CreateRetVoid();
}

void IrLifter::emit_deallocframe(llvm::IRBuilder<> * builder, PacketState * state, bool direct_to_cpu) {
    llvm::Value * fp = read_r(builder, state, 30);
    llvm::Value * saved_fp = load_guest(builder, fp, int32_type_, 4, true);
    llvm::Value * saved_lr = load_guest(builder, builder->CreateAdd(fp, builder->getInt32(4)), int32_type_, 4, true);
    llvm::Value * new_sp = builder->CreateAdd(fp, builder->getInt32(8));
    if (direct_to_cpu) {
        store_local_r(builder, 29, new_sp);
        store_local_r(builder, 30, saved_fp);
        store_local_r(builder, 31, saved_lr);
    } else {
        write_r(state, 29, new_sp);
        write_r(state, 30, saved_fp);
        write_r(state, 31, saved_lr);
    }
}

void IrLifter::commit_packet(llvm::IRBuilder<> * builder, PacketState * state) {
    for (int i = 0; i < 32; ++i) {
        if (state->new_r[i] != nullptr) store_local_r(builder, i, state->new_r[i]);
    }
    for (int i = 0; i < 4; ++i) {
        if (state->new_p[i] != nullptr) store_local_p(builder, i, state->new_p[i]);
    }
    for (int i = 0; i < 32; ++i) {
        if (state->new_v[i] != nullptr) {
            tag_cpu_memory(builder->CreateAlignedStore(state->new_v[i], gep_v(builder, i), llvm::Align(64)));
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (state->new_q[i] != nullptr) {
            tag_cpu_memory(builder->CreateAlignedStore(state->new_q[i], gep_q(builder, i), llvm::Align(64)));
        }
    }
    if (state->new_sa0 != nullptr) store_local_control(builder, kControlSa0, state->new_sa0);
    if (state->new_lc0 != nullptr) store_local_control(builder, kControlLc0, state->new_lc0);
    if (state->new_sa1 != nullptr) store_local_control(builder, kControlSa1, state->new_sa1);
    if (state->new_lc1 != nullptr) store_local_control(builder, kControlLc1, state->new_lc1);
    if (state->new_m[0] != nullptr) store_local_control(builder, kControlM0, state->new_m[0]);
    if (state->new_m[1] != nullptr) store_local_control(builder, kControlM1, state->new_m[1]);
    if (state->new_usr != nullptr) {
        llvm::Value * usr_value = state->new_usr;
        if (state->usr_overflow != nullptr) {
            usr_value = builder->CreateOr(usr_value, builder->CreateZExt(state->usr_overflow, int32_type_));
        }
        store_local_control(builder, kControlUsr, usr_value);
    } else if (state->usr_overflow != nullptr) {
        llvm::Value * old_usr = state->old_usr != nullptr ? state->old_usr : load_local_control(builder, kControlUsr);
        llvm::Value * usr_value = builder->CreateOr(old_usr, builder->CreateZExt(state->usr_overflow, int32_type_));
        store_local_control(builder, kControlUsr, usr_value);
    }
    if (state->new_gp != nullptr) store_local_control(builder, kControlGp, state->new_gp);
    if (state->new_ugp != nullptr) store_local_control(builder, kControlUgp, state->new_ugp);
    if (state->new_cs[0] != nullptr) store_local_control(builder, kControlCs0, state->new_cs[0]);
    if (state->new_cs[1] != nullptr) store_local_control(builder, kControlCs1, state->new_cs[1]);
    if (state->new_locked_value != nullptr) store_local_control(builder, kControlLocked, state->new_locked_value);
}

void IrLifter::lift_hmx_operations(llvm::IRBuilder<> * builder,
                                   PacketState * state,
                                   const std::vector<HmxOperation> & operations) {
    const HmxOperation * activation_fp16 = nullptr;
    const HmxOperation * weight_fp16 = nullptr;
    const HmxOperation * activation_u8 = nullptr;
    bool activation_u8_single = false;
    const HmxOperation * weight_s8 = nullptr;
    bool weight_s8_deep = false;

    for (const auto & operation : operations) {
        switch (operation.kind) {
            case HmxOperationKind::kClearFp16:
                builder->CreateCall(runtime_hmx_clear_fp16_, {cpu_argument_});
                break;
            case HmxOperationKind::kClearInt32:
                builder->CreateCall(runtime_hmx_clear_int32_, {cpu_argument_});
                break;
            case HmxOperationKind::kSwapAcc:
                builder->CreateCall(runtime_hmx_swap_acc_, {cpu_argument_});
                break;
            case HmxOperationKind::kLoadBias:
                builder->CreateCall(runtime_hmx_load_bias_, {cpu_argument_, read_r(builder, state, operation.rs)});
                break;
            case HmxOperationKind::kActivationFp16:
                activation_fp16 = &operation;
                break;
            case HmxOperationKind::kWeightFp16:
                weight_fp16 = &operation;
                break;
            case HmxOperationKind::kActivationU8:
                activation_u8 = &operation;
                activation_u8_single = false;
                break;
            case HmxOperationKind::kActivationU8Single:
                activation_u8 = &operation;
                activation_u8_single = true;
                break;
            case HmxOperationKind::kWeightS8:
                weight_s8 = &operation;
                weight_s8_deep = false;
                break;
            case HmxOperationKind::kWeightS8Deep:
                weight_s8 = &operation;
                weight_s8_deep = true;
                break;
            case HmxOperationKind::kStoreFp16:
                builder->CreateCall(runtime_hmx_store_fp16_, {cpu_argument_, read_r(builder, state, operation.rs)});
                break;
            case HmxOperationKind::kStoreU8Retain:
                builder->CreateCall(runtime_hmx_store_u8_,
                                    {cpu_argument_, read_r(builder, state, operation.rs), builder->getInt32(1)});
                break;
            case HmxOperationKind::kStoreU8:
                builder->CreateCall(runtime_hmx_store_u8_,
                                    {cpu_argument_, read_r(builder, state, operation.rs), builder->getInt32(0)});
                break;
            case HmxOperationKind::kStoreU8Sat:
                builder->CreateCall(runtime_hmx_store_u8_sat_, {cpu_argument_, read_r(builder, state, operation.rs)});
                break;
            case HmxOperationKind::kNone:
                break;
        }
    }

    if (activation_fp16 != nullptr && weight_fp16 != nullptr) {
        builder->CreateCall(runtime_hmx_mul_fp16_, {
            cpu_argument_,
            read_r(builder, state, activation_fp16->rs),
            read_r(builder, state, weight_fp16->rs),
            read_r(builder, state, activation_fp16->rt)
        });
    } else if (activation_fp16 != nullptr) {
        builder->CreateCall(runtime_hmx_stage_activation_fp16_, {
            cpu_argument_,
            read_r(builder, state, activation_fp16->rs),
            read_r(builder, state, activation_fp16->rt)
        });
    } else if (weight_fp16 != nullptr) {
        builder->CreateCall(runtime_hmx_stage_weight_fp16_, {
            cpu_argument_,
            read_r(builder, state, weight_fp16->rs),
            read_r(builder, state, weight_fp16->rt)
        });
    }
    if (activation_u8 != nullptr && weight_s8 != nullptr) {
        if (activation_u8_single) {
            builder->CreateCall(runtime_hmx_mul_u8s8_single_, {
                cpu_argument_,
                read_r(builder, state, activation_u8->rs),
                read_r(builder, state, activation_u8->rt),
                read_r(builder, state, weight_s8->rs),
                builder->getInt32(weight_s8_deep ? 1 : 0)
            });
        } else {
            builder->CreateCall(runtime_hmx_mul_u8s8_, {
                cpu_argument_,
                read_r(builder, state, activation_u8->rs),
                read_r(builder, state, weight_s8->rs),
                read_r(builder, state, activation_u8->rt),
                builder->getInt32(weight_s8_deep ? 1 : 0)
            });
        }
    } else if (activation_u8 != nullptr) {
        if (activation_u8_single) {
            builder->CreateCall(runtime_hmx_stage_activation_u8_single_, {
                cpu_argument_,
                read_r(builder, state, activation_u8->rs),
                read_r(builder, state, activation_u8->rt)
            });
        } else {
            builder->CreateCall(runtime_hmx_stage_activation_u8_, {
                cpu_argument_,
                read_r(builder, state, activation_u8->rs),
                read_r(builder, state, activation_u8->rt)
            });
        }
    } else if (weight_s8 != nullptr) {
        builder->CreateCall(runtime_hmx_stage_weight_s8_, {
            cpu_argument_,
            read_r(builder, state, weight_s8->rs),
            read_r(builder, state, weight_s8->rt),
            builder->getInt32(weight_s8_deep ? 1 : 0)
        });
    }
    report_->hmx_lifted += operations.size();
}

int IrLifter::instruction_bucket(const llvm::MCInst & instruction, const PacketState & state) const {
    const std::string opcode = disassembler_.opcode_name(instruction.getOpcode());

    if (opcode.rfind("J2_jump", 0) == 0 || opcode.rfind("J2_call", 0) == 0 ||
        opcode.rfind("J4_", 0) == 0 ||
        opcode.rfind("L4_return", 0) == 0 || opcode == "L6_return_map_to_raw" ||
        opcode.rfind("SL2_return", 0) == 0 || opcode.rfind("SL2_jumpr31", 0) == 0) {
        return 3;
    }

    const bool is_hvx_store = opcode.rfind("V6_vS32", 0) == 0;
    const bool is_scalar_store =
        opcode.rfind("S2_store", 0) == 0 || opcode.rfind("S4_store", 0) == 0 ||
        opcode.rfind("S2_pstore", 0) == 0 || opcode.rfind("S4_pstore", 0) == 0 ||
        opcode.rfind("L4_store", 0) == 0 || opcode.rfind("S2_storer", 0) == 0 ||
        opcode.rfind("S4_storer", 0) == 0 || opcode.rfind("SS1_store", 0) == 0 ||
        opcode.rfind("SS2_store", 0) == 0;
    const bool uses_new = opcode.find("new") != std::string::npos;

    if ((is_scalar_store || is_hvx_store) && uses_new) {
        return 2;
    }
    if (is_hvx_store && state.has_vtmp_or_vcur) {
        return 2;
    }

    if (uses_new) {
        return 1;
    }
    if (state.has_vtmp_or_vcur && opcode.rfind("V6_", 0) == 0 &&
        opcode.rfind("V6_vL32", 0) != 0 && opcode != "V6_vgathermh") {
        return 1;
    }

    return 0;
}

void IrLifter::lift_packet(llvm::IRBuilder<> * builder, const Packet & packet, llvm::BasicBlock * next_block) {
    report_->packets_lifted++;
    PacketState state;
    state.packet_address = packet.address;
    state.next_address = packet.address + packet.size;

    for (const auto & instruction : packet.instructions) {
        const std::string opcode = disassembler_.opcode_name(instruction.getOpcode());
        if (opcode.find("_tmp_") != std::string::npos || opcode.find("_cur_") != std::string::npos ||
            (opcode.size() >= 4 && (opcode.compare(opcode.size() - 4, 4, "_tmp") == 0 ||
                                    opcode.compare(opcode.size() - 4, 4, "_cur") == 0))) {
            state.has_vtmp_or_vcur = true;
            break;
        }
    }

    std::vector<const llvm::MCInst *> buckets[4];
    for (const auto & instruction : packet.instructions) {
        buckets[instruction_bucket(instruction, state)].push_back(&instruction);
    }

    for (const auto * instruction : buckets[3]) {
        const std::string opcode = disassembler_.opcode_name(instruction->getOpcode());
        current_opcode_ = opcode;
        current_instruction_ = instruction;
        if (opcode.rfind("L4_return", 0) == 0 || opcode == "L6_return_map_to_raw" ||
            opcode.rfind("SL2_return", 0) == 0) {
            read_r(builder, &state, 30);
        }
        if (opcode.rfind("SL2_jumpr31_", 0) == 0 || opcode.rfind("SL2_return_", 0) == 0) {
            read_p_i8(builder, &state, 0);
        }
        const unsigned first_source = (opcode == "J4_jumpseti" || opcode == "J4_jumpsetr") ? 1u : 0u;
        for (unsigned i = first_source; i < instruction->getNumOperands(); ++i) {
            if (!instruction->getOperand(i).isReg()) continue;
            const unsigned reg = instruction->getOperand(i).getReg();
            const int r_index = decode_reg_r(reg);
            if (r_index >= 0) read_r(builder, &state, r_index);
            const int p_index = decode_reg_p(reg);
            if (p_index >= 0) read_p_i8(builder, &state, p_index);
        }
        lift_branch_effects(builder, &state, *instruction, opcode);
    }

    for (int bucket_index = 0; bucket_index <= 2; ++bucket_index) {
        for (const auto * instruction : buckets[bucket_index]) {
            const std::string opcode = disassembler_.opcode_name(instruction->getOpcode());
            current_opcode_ = opcode;
            current_instruction_ = instruction;
            bool ok = false;
            if (opcode.rfind("V6_", 0) == 0) {
                ok = lift_hvx(builder, &state, *instruction, opcode);
            } else {
                ok = lift_scalar(builder, &state, *instruction, opcode);
            }
            if (ok) {
                report_->instructions_lifted++;
            } else {
                report_->unsupported_count++;
                report_->unsupported_opcodes[opcode]++;
                if (options_.strict) {
                    emit_cpu_call(builder, runtime_trap_, {
                        cpu_argument_,
                        builder->getInt32(packet.address + options_.load_bias),
                        intern_string(opcode)
                    });
                }
            }
        }
    }

    if (!packet.hmx_operations.empty()) {
        lift_hmx_operations(builder, &state, packet.hmx_operations);
    }

    commit_packet(builder, &state);

    llvm::BasicBlock * current_block = builder->GetInsertBlock();
    bool terminated = false;
    for (const auto * instruction : buckets[3]) {
        if (terminated) break;
        const std::string opcode = disassembler_.opcode_name(instruction->getOpcode());
        current_opcode_ = opcode;
        current_instruction_ = instruction;
        const bool ok = lift_branch(builder, &state, *instruction, opcode, &current_block, &terminated);
        if (ok) {
            report_->instructions_lifted++;
        } else {
            report_->unsupported_count++;
            report_->unsupported_opcodes[opcode]++;
        }
        builder->SetInsertPoint(current_block);
        clear_const_r();
    }

    if (terminated) return;

    auto emit_endloop = [&](bool is_loop1) {
        const LocalControl lc_control = is_loop1 ? kControlLc1 : kControlLc0;
        const LocalControl sa_control = is_loop1 ? kControlSa1 : kControlSa0;
        const auto & starts = is_loop1 ? current_source_function_->loop1_starts
                                       : current_source_function_->loop0_starts;

        if (!is_loop1 && current_source_function_->has_predicate_loop) {
            llvm::Value * usr = load_local_control(builder, kControlUsr);
            llvm::Value * lpcfg = builder->CreateAnd(builder->CreateLShr(usr, 8), builder->getInt32(3));
            llvm::Value * active = builder->CreateICmpNE(lpcfg, builder->getInt32(0));
            llvm::Value * is_one = builder->CreateICmpEQ(lpcfg, builder->getInt32(1));
            llvm::Value * decremented = builder->CreateSub(usr, builder->getInt32(1u << 8));
            llvm::Value * new_usr = builder->CreateSelect(active, decremented, usr);
            store_local_control(builder, kControlUsr, new_usr);
            llvm::Value * old_p3 = load_local_p(builder, 3);
            store_local_p(builder, 3, builder->CreateSelect(is_one, builder->getInt8(0xff), old_p3));
        }

        llvm::Value * lc = load_local_control(builder, lc_control);
        llvm::Value * should_continue = builder->CreateICmpUGT(lc, builder->getInt32(1));

        auto * loop_back_block = llvm::BasicBlock::Create(
            context_, is_loop1 ? "endloop1_back" : "endloop0_back", current_function_);
        auto * loop_done_block = llvm::BasicBlock::Create(
            context_, is_loop1 ? "endloop1_done" : "endloop0_done", current_function_);
        builder->CreateCondBr(should_continue, loop_back_block, loop_done_block);

        builder->SetInsertPoint(loop_back_block);
        store_local_control(builder, lc_control, builder->CreateSub(lc, builder->getInt32(1)));
        if (starts.size() == 1) {
            const uint32_t target = *starts.begin();
            auto block_it = blocks_.find(target);
            if (block_it != blocks_.end()) {
                builder->CreateBr(block_it->second);
            } else {
                emit_cpu_call(builder, runtime_trap_, {
                    cpu_argument_,
                    builder->getInt32(packet.address + options_.load_bias),
                    intern_string("bad_loop_sa")
                });
                builder->CreateRetVoid();
            }
        } else {
            llvm::Value * sa = load_local_control(builder, sa_control);
            auto * trap_block = llvm::BasicBlock::Create(context_, "bad_sa", current_function_);
            auto * switch_instruction = builder->CreateSwitch(sa, trap_block, static_cast<unsigned>(starts.size()));
            for (uint32_t target : starts) {
                auto block_it = blocks_.find(target);
                if (block_it != blocks_.end()) {
                    switch_instruction->addCase(builder->getInt32(target + options_.load_bias), block_it->second);
                }
            }
            builder->SetInsertPoint(trap_block);
            emit_cpu_call(builder, runtime_trap_, {
                cpu_argument_,
                builder->getInt32(packet.address + options_.load_bias),
                intern_string("bad_loop_sa")
            });
            builder->CreateRetVoid();
        }

        current_block = loop_done_block;
        builder->SetInsertPoint(current_block);
        clear_const_r();
    };

    if (packet.endloop0) emit_endloop(false);
    if (packet.endloop1) emit_endloop(true);

    if (next_block != nullptr) {
        builder->CreateBr(next_block);
    }
}

void IrLifter::lift_function(const Function & function) {
    current_source_function_ = &function;
    blocks_.clear();
    for (auto & slot : scratch_vectors_) slot = nullptr;
    scratch_align_buffer_ = nullptr;
    scratch_predicate_ = nullptr;
    std::memset(local_r_, 0, sizeof(local_r_));
    std::memset(written_r_, 0, sizeof(written_r_));
    std::memset(local_p_, 0, sizeof(local_p_));
    std::memset(written_p_, 0, sizeof(written_p_));
    std::memset(local_control_, 0, sizeof(local_control_));
    std::memset(written_control_, 0, sizeof(written_control_));
    cpu_call_sites_.clear();
    clear_const_r();

    const uint32_t biased_start = function.start_address + options_.load_bias;
    auto * llvm_function = llvm::cast<llvm::Function>(get_or_declare_lifted(biased_start).getCallee());
    llvm_function->setLinkage(llvm::Function::ExternalLinkage);
    llvm_function->setVisibility(llvm::GlobalValue::HiddenVisibility);
    llvm_function->setDSOLocal(true);
    llvm_function->addFnAttr(llvm::Attribute::NoUnwind);
    llvm_function->addParamAttr(0, llvm::Attribute::NoAlias);
    llvm_function->addParamAttr(0, llvm::Attribute::NonNull);
    llvm_function->addDereferenceableParamAttr(0, sizeof(CpuState));
    current_function_ = llvm_function;
    cpu_argument_ = llvm_function->getArg(0);
    cpu_argument_->setName("cpu");

    auto * entry_block = llvm::BasicBlock::Create(context_, "entry", llvm_function);
    llvm::IRBuilder<> builder(entry_block);
    auto * memory_base_load = builder.CreateAlignedLoad(
        pointer_type_, gep_cpu(&builder, offsetof(CpuState, memory_base)), llvm::Align(8), "memory_base");
    memory_base_load->setMetadata(llvm::LLVMContext::MD_invariant_load, llvm::MDNode::get(context_, {}));
    memory_base_ = memory_base_load;

    if (function.packets.empty()) {
        builder.CreateRetVoid();
        report_->functions_lifted++;
        return;
    }

    for (uint32_t address : function.block_starts) {
        char block_name[32];
        std::snprintf(block_name, sizeof(block_name), "bb_%08x", address);
        blocks_[address] = llvm::BasicBlock::Create(context_, block_name, llvm_function);
    }

    auto first_it = blocks_.find(function.packets.front().address);
    if (first_it == blocks_.end()) {
        auto * start_block = llvm::BasicBlock::Create(context_, "bb_start", llvm_function);
        blocks_[function.packets.front().address] = start_block;
        builder.CreateBr(start_block);
    } else {
        builder.CreateBr(first_it->second);
    }

    for (size_t i = 0; i < function.packets.size(); ++i) {
        const Packet & packet = function.packets[i];
        auto block_it = blocks_.find(packet.address);
        if (block_it != blocks_.end()) {
            if (builder.GetInsertBlock() != nullptr && builder.GetInsertBlock()->getTerminator() == nullptr) {
                builder.CreateBr(block_it->second);
            }
            builder.SetInsertPoint(block_it->second);
            clear_const_r();
        } else if (builder.GetInsertBlock() != nullptr && builder.GetInsertBlock()->getTerminator() != nullptr) {
            auto * dead_block = llvm::BasicBlock::Create(context_, "dead", llvm_function);
            builder.SetInsertPoint(dead_block);
            clear_const_r();
        }

        llvm::BasicBlock * next_block = nullptr;
        if (i + 1 < function.packets.size()) {
            auto next_it = blocks_.find(function.packets[i + 1].address);
            if (next_it != blocks_.end()) next_block = next_it->second;
        }

        lift_packet(&builder, packet, next_block);
    }

    if (builder.GetInsertBlock() != nullptr && builder.GetInsertBlock()->getTerminator() == nullptr) {
        const uint32_t end_address = function.packets.back().address + function.packets.back().size;
        if (image_.function_by_address.count(end_address)) {
            emit_direct_call(&builder, end_address);
        }
        builder.CreateRetVoid();
    }

    for (auto & block : *llvm_function) {
        if (block.getTerminator() == nullptr) {
            llvm::IRBuilder<> fix_builder(&block);
            fix_builder.CreateRetVoid();
        }
    }

    {
        llvm::IRBuilder<> sync_builder(entry_block->getTerminator());
        emit_load_from_cpu(&sync_builder);
    }
    std::unordered_set<llvm::Instruction *> tail_call_returns;
    for (llvm::CallInst * call : cpu_call_sites_) {
        llvm::IRBuilder<> before_builder(call);
        emit_flush_to_cpu(&before_builder);
        llvm::Instruction * next = call->getNextNode();
        if (next != nullptr && llvm::isa<llvm::ReturnInst>(next)) {
            tail_call_returns.insert(next);
        } else if (next != nullptr && !call->doesNotReturn()) {
            llvm::IRBuilder<> after_builder(next);
            emit_load_from_cpu(&after_builder);
        }
    }
    for (auto & block : *llvm_function) {
        if (auto * return_instruction = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator())) {
            if (!tail_call_returns.count(return_instruction)) {
                llvm::IRBuilder<> return_builder(return_instruction);
                emit_flush_to_cpu(&return_builder);
            }
        }
    }

    report_->functions_lifted++;
}

std::unique_ptr<llvm::Module> IrLifter::lift_chunk(const std::vector<const Function *> & functions,
                                                   const std::string & module_name,
                                                   LiftReport * report) {
    auto module = std::make_unique<llvm::Module>(module_name, context_);
    module_ = module.get();
    string_pool_.clear();
    report_ = report;
    init_runtime_declarations(module.get());

    for (const Function * function : functions) {
        lift_function(*function);
    }

    module_ = nullptr;
    current_function_ = nullptr;
    current_source_function_ = nullptr;
    return module;
}

std::unique_ptr<llvm::Module> IrLifter::emit_metadata_module(const std::vector<Function> & all_functions,
                                                             const std::string & module_name) {
    auto module = std::make_unique<llvm::Module>(module_name, context_);
    module_ = module.get();
    string_pool_.clear();

    auto * image_initializer = llvm::ConstantDataArray::get(context_, llvm::ArrayRef<uint8_t>(image_.flat_image));
    auto * image_global = new llvm::GlobalVariable(
        *module, image_initializer->getType(), true, llvm::GlobalValue::InternalLinkage,
        image_initializer, "__dsp_module_image");
    image_global->setAlignment(llvm::Align(16));

    auto * dispatch_type = llvm::StructType::get(context_, {int32_type_, pointer_type_});
    std::vector<llvm::Constant *> dispatch_elements;
    dispatch_elements.reserve(all_functions.size());
    for (const auto & function : all_functions) {
        const uint32_t biased = function.start_address + options_.load_bias;
        auto callee = get_or_declare_lifted(biased);
        auto * function_constant = llvm::cast<llvm::Constant>(callee.getCallee());
        dispatch_elements.push_back(llvm::ConstantStruct::get(dispatch_type, {
            llvm::ConstantInt::get(int32_type_, biased),
            function_constant
        }));
    }
    auto * dispatch_array_type = llvm::ArrayType::get(dispatch_type, dispatch_elements.size());
    auto * dispatch_global = new llvm::GlobalVariable(
        *module, dispatch_array_type, true, llvm::GlobalValue::InternalLinkage,
        llvm::ConstantArray::get(dispatch_array_type, dispatch_elements), "__dsp_dispatch_table");

    auto * relocation_type = llvm::StructType::get(
        context_, {int32_type_, int32_type_, int32_type_, int32_type_, pointer_type_});
    std::vector<llvm::Constant *> relocation_elements;
    relocation_elements.reserve(image_.relocations.size());
    for (const auto & relocation : image_.relocations) {
        llvm::Constant * name_pointer = relocation.symbol_name.empty()
                                            ? llvm::ConstantPointerNull::get(pointer_type_)
                                            : static_cast<llvm::Constant *>(intern_string(relocation.symbol_name));
        relocation_elements.push_back(llvm::ConstantStruct::get(relocation_type, {
            llvm::ConstantInt::get(int32_type_, relocation.offset),
            llvm::ConstantInt::get(int32_type_, relocation.type),
            llvm::ConstantInt::getSigned(int32_type_, relocation.addend),
            llvm::ConstantInt::get(int32_type_, relocation.symbol_address),
            name_pointer
        }));
    }
    auto * relocation_array_type = llvm::ArrayType::get(relocation_type, relocation_elements.size());
    auto * relocation_global = new llvm::GlobalVariable(
        *module, relocation_array_type, true, llvm::GlobalValue::InternalLinkage,
        llvm::ConstantArray::get(relocation_array_type, relocation_elements), "__dsp_relocs");

    auto * export_type = llvm::StructType::get(context_, {pointer_type_, int32_type_});
    std::vector<llvm::Constant *> export_elements;
    export_elements.reserve(image_.symbol_by_name.size());
    for (const auto & [name, address] : image_.symbol_by_name) {
        if (name.empty()) continue;
        export_elements.push_back(llvm::ConstantStruct::get(export_type, {
            intern_string(name),
            llvm::ConstantInt::get(int32_type_, address + options_.load_bias)
        }));
    }
    auto * export_array_type = llvm::ArrayType::get(export_type, export_elements.size());
    auto * export_global = new llvm::GlobalVariable(
        *module, export_array_type, true, llvm::GlobalValue::InternalLinkage,
        llvm::ConstantArray::get(export_array_type, export_elements), "__dsp_exports");

    auto * descriptor_type = llvm::StructType::get(context_, {
        int32_type_, int32_type_, pointer_type_,
        int32_type_, int32_type_,
        int32_type_, pointer_type_,
        int32_type_, pointer_type_,
        int32_type_, pointer_type_,
        int32_type_
    });
    auto * descriptor_initializer = llvm::ConstantStruct::get(descriptor_type, {
        llvm::ConstantInt::get(int32_type_, options_.load_bias),
        llvm::ConstantInt::get(int32_type_, static_cast<uint32_t>(image_.flat_image.size())),
        image_global,
        llvm::ConstantInt::get(int32_type_, image_.init_address ? (image_.init_address + options_.load_bias) : 0u),
        llvm::ConstantInt::get(int32_type_, image_.fini_address ? (image_.fini_address + options_.load_bias) : 0u),
        llvm::ConstantInt::get(int32_type_, static_cast<uint32_t>(dispatch_elements.size())),
        dispatch_global,
        llvm::ConstantInt::get(int32_type_, static_cast<uint32_t>(relocation_elements.size())),
        relocation_global,
        llvm::ConstantInt::get(int32_type_, static_cast<uint32_t>(export_elements.size())),
        export_global,
        llvm::ConstantInt::get(int32_type_, options_.is_auxiliary ? 1u : 0u)
    });
    auto * descriptor_global = new llvm::GlobalVariable(
        *module, descriptor_type, true, llvm::GlobalValue::InternalLinkage,
        descriptor_initializer, "__dsp_module_desc");

    auto register_function = module->getOrInsertFunction(
        "dsp_rt_register_module", llvm::FunctionType::get(void_type_, {pointer_type_}, false));
    auto * constructor_function = llvm::Function::Create(
        llvm::FunctionType::get(void_type_, false),
        llvm::Function::InternalLinkage, "__dsp_register_ctor", module.get());
    auto * entry_block = llvm::BasicBlock::Create(context_, "entry", constructor_function);
    llvm::IRBuilder<> builder(entry_block);
    builder.CreateCall(register_function, {descriptor_global});
    builder.CreateRetVoid();

    auto * ctor_entry_type = llvm::StructType::get(context_, {int32_type_, pointer_type_, pointer_type_});
    auto * ctor_entry = llvm::ConstantStruct::get(ctor_entry_type, {
        llvm::ConstantInt::get(int32_type_, options_.is_auxiliary ? 150 : 200),
        constructor_function,
        llvm::ConstantPointerNull::get(pointer_type_)
    });
    auto * ctors_array_type = llvm::ArrayType::get(ctor_entry_type, 1);
    new llvm::GlobalVariable(
        *module, ctors_array_type, false, llvm::GlobalValue::AppendingLinkage,
        llvm::ConstantArray::get(ctors_array_type, {ctor_entry}), "llvm.global_ctors");

    module_ = nullptr;
    return module;
}

}
