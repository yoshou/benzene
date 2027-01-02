#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include "cfg.h"
#include "disasm.h"
#include "elf_image.h"

namespace dsp2x86 {

struct LiftOptions {
    uint32_t load_bias = 0x00100000u;
    bool is_auxiliary = false;
    bool strict = false;
    std::unordered_map<std::string, uint32_t> auxiliary_symbol_addresses;
    std::unordered_set<uint32_t> selected_function_addresses;
};

struct LiftReport {
    size_t functions_lifted = 0;
    size_t packets_lifted = 0;
    size_t instructions_lifted = 0;
    size_t hmx_lifted = 0;
    size_t unsupported_count = 0;
    std::map<std::string, size_t> unsupported_opcodes;
};

struct PacketState {
    llvm::Value * old_r[32] = {};
    llvm::Value * new_r[32] = {};
    llvm::Value * old_p[4] = {};
    llvm::Value * new_p[4] = {};
    llvm::Value * old_v[32] = {};
    llvm::Value * new_v[32] = {};
    llvm::Value * vtmp[32] = {};
    llvm::Value * vcur[32] = {};
    llvm::Value * vtmp_gather = nullptr;
    llvm::Value * vtmp_gather_mask = nullptr;
    llvm::Value * old_q[4] = {};
    llvm::Value * new_q[4] = {};
    llvm::Value * old_sa0 = nullptr;
    llvm::Value * new_sa0 = nullptr;
    llvm::Value * old_lc0 = nullptr;
    llvm::Value * new_lc0 = nullptr;
    llvm::Value * old_sa1 = nullptr;
    llvm::Value * new_sa1 = nullptr;
    llvm::Value * old_lc1 = nullptr;
    llvm::Value * new_lc1 = nullptr;
    llvm::Value * old_m[2] = {};
    llvm::Value * new_m[2] = {};
    llvm::Value * old_usr = nullptr;
    llvm::Value * new_usr = nullptr;
    llvm::Value * usr_overflow = nullptr;
    llvm::Value * old_gp = nullptr;
    llvm::Value * new_gp = nullptr;
    llvm::Value * old_ugp = nullptr;
    llvm::Value * new_ugp = nullptr;
    llvm::Value * old_cs[2] = {};
    llvm::Value * new_cs[2] = {};
    llvm::Value * new_locked_value = nullptr;
    uint32_t packet_address = 0;
    uint32_t next_address = 0;
    bool has_vtmp_or_vcur = false;
};

class IrLifter {
  public:
    IrLifter(llvm::LLVMContext & context,
             const ElfImage & image,
             const HexagonDisassembler & disassembler,
             const LiftOptions & options);

    std::unique_ptr<llvm::Module> lift_chunk(const std::vector<const Function *> & functions,
                                             const std::string & module_name,
                                             LiftReport * report);

    std::unique_ptr<llvm::Module> emit_metadata_module(const std::vector<Function> & all_functions,
                                                       const std::string & module_name);

    static std::string function_llvm_name(uint32_t biased_address);

  private:
    llvm::LLVMContext & context_;
    const ElfImage & image_;
    const HexagonDisassembler & disassembler_;
    LiftOptions options_;

    llvm::Module * module_ = nullptr;
    llvm::Function * current_function_ = nullptr;
    const Function * current_source_function_ = nullptr;
    llvm::Value * cpu_argument_ = nullptr;
    llvm::Value * memory_base_ = nullptr;
    std::unordered_map<uint32_t, llvm::BasicBlock *> blocks_;
    std::unordered_map<std::string, llvm::GlobalVariable *> string_pool_;
    LiftReport * report_ = nullptr;
    std::string current_opcode_;
    const llvm::MCInst * current_instruction_ = nullptr;
    enum LocalControl {
        kControlSa0 = 0,
        kControlLc0,
        kControlSa1,
        kControlLc1,
        kControlM0,
        kControlM1,
        kControlUsr,
        kControlGp,
        kControlUgp,
        kControlCs0,
        kControlCs1,
        kControlLocked,
        kControlCount
    };

    llvm::AllocaInst * scratch_vectors_[4] = {};
    llvm::AllocaInst * scratch_align_buffer_ = nullptr;
    llvm::AllocaInst * scratch_predicate_ = nullptr;

    llvm::AllocaInst * local_r_[32] = {};
    bool written_r_[32] = {};
    llvm::AllocaInst * local_p_[4] = {};
    bool written_p_[4] = {};
    llvm::AllocaInst * local_control_[kControlCount] = {};
    bool written_control_[kControlCount] = {};
    std::vector<llvm::CallInst *> cpu_call_sites_;
    bool has_const_r_[32] = {};
    uint32_t const_r_[32] = {};
    llvm::MDNode * cpu_scope_list_ = nullptr;
    llvm::MDNode * guest_scope_list_ = nullptr;

    llvm::Type * void_type_ = nullptr;
    llvm::IntegerType * int1_type_ = nullptr;
    llvm::IntegerType * int8_type_ = nullptr;
    llvm::IntegerType * int16_type_ = nullptr;
    llvm::IntegerType * int32_type_ = nullptr;
    llvm::IntegerType * int64_type_ = nullptr;
    llvm::Type * float16_type_ = nullptr;
    llvm::Type * float32_type_ = nullptr;
    llvm::Type * float64_type_ = nullptr;
    llvm::PointerType * pointer_type_ = nullptr;
    llvm::VectorType * vec128_i8_type_ = nullptr;
    llvm::VectorType * vec64_i16_type_ = nullptr;
    llvm::VectorType * vec32_i32_type_ = nullptr;
    llvm::VectorType * vec16_i64_type_ = nullptr;
    llvm::VectorType * vec32_f32_type_ = nullptr;
    llvm::VectorType * vec64_f32_type_ = nullptr;
    llvm::VectorType * vec32_f16_type_ = nullptr;
    llvm::VectorType * vec64_f16_type_ = nullptr;
    llvm::FunctionType * lifted_function_type_ = nullptr;

    llvm::FunctionCallee runtime_call_indirect_;
    llvm::FunctionCallee runtime_call_external_;
    llvm::FunctionCallee runtime_trap_;
    llvm::FunctionCallee runtime_read_utimer_;
    llvm::FunctionCallee runtime_read_upcycle_;
    llvm::FunctionCallee runtime_udma_dmlink_;

    llvm::FunctionCallee runtime_hmx_clear_fp16_;
    llvm::FunctionCallee runtime_hmx_clear_int32_;
    llvm::FunctionCallee runtime_hmx_swap_acc_;
    llvm::FunctionCallee runtime_hmx_load_bias_;
    llvm::FunctionCallee runtime_hmx_mul_fp16_;
    llvm::FunctionCallee runtime_hmx_mul_u8s8_;
    llvm::FunctionCallee runtime_hmx_mul_u8s8_single_;
    llvm::FunctionCallee runtime_hmx_stage_activation_fp16_;
    llvm::FunctionCallee runtime_hmx_stage_weight_fp16_;
    llvm::FunctionCallee runtime_hmx_stage_activation_u8_;
    llvm::FunctionCallee runtime_hmx_stage_activation_u8_single_;
    llvm::FunctionCallee runtime_hmx_stage_weight_s8_;
    llvm::FunctionCallee runtime_hmx_store_fp16_;
    llvm::FunctionCallee runtime_hmx_store_u8_;
    llvm::FunctionCallee runtime_hmx_store_u8_sat_;

    llvm::FunctionCallee runtime_sfrecipa_;
    llvm::FunctionCallee runtime_sffixupn_;
    llvm::FunctionCallee runtime_sffixupd_;
    llvm::FunctionCallee runtime_sffixupr_;
    llvm::FunctionCallee runtime_sfinvsqrta_;
    llvm::FunctionCallee runtime_sffma_lib_;
    llvm::FunctionCallee runtime_sffma_sc_;
    llvm::FunctionCallee runtime_dfmpyfix_;
    llvm::FunctionCallee runtime_dfmpyll_;
    llvm::FunctionCallee runtime_dfmpylh_;
    llvm::FunctionCallee runtime_dfmpyhh_;

    llvm::FunctionCallee runtime_hvx_vadd_qf32_;
    llvm::FunctionCallee runtime_hvx_vadd_qf32_sf_;
    llvm::FunctionCallee runtime_hvx_vmpy_qf32_hf_;
    llvm::FunctionCallee runtime_hvx_vconv_sf_qf32_;
    llvm::FunctionCallee runtime_hvx_vdmpy_sf_hf_acc_;
    llvm::FunctionCallee runtime_hvx_vdelta_;
    llvm::FunctionCallee runtime_hvx_vrdelta_;
    llvm::FunctionCallee runtime_hvx_vlutvvb_;
    llvm::FunctionCallee runtime_hvx_vgathermh_;

    void init_types();
    void init_runtime_declarations(llvm::Module * module);
    llvm::GlobalVariable * intern_string(const std::string & text);
    llvm::FunctionCallee get_or_declare_lifted(uint32_t biased_address);
    void check_register_index(const char * kind, int index, int limit, uint32_t packet_address) const;

    void lift_function(const Function & function);
    void lift_packet(llvm::IRBuilder<> * builder, const Packet & packet, llvm::BasicBlock * next_block);
    void commit_packet(llvm::IRBuilder<> * builder, PacketState * state);
    void lift_hmx_operations(llvm::IRBuilder<> * builder,
                             PacketState * state,
                             const std::vector<HmxOperation> & operations);

    llvm::Value * gep_cpu(llvm::IRBuilder<> * builder, size_t byte_offset);
    llvm::Value * gep_r(llvm::IRBuilder<> * builder, int index);
    llvm::Value * gep_p(llvm::IRBuilder<> * builder, int index);
    llvm::Value * gep_v(llvm::IRBuilder<> * builder, int index);
    llvm::Value * gep_q(llvm::IRBuilder<> * builder, int index);

    llvm::AllocaInst * get_local_r(int index, bool is_write);
    llvm::AllocaInst * get_local_p(int index, bool is_write);
    llvm::AllocaInst * get_local_control(LocalControl control, bool is_write);
    llvm::Value * load_local_r(llvm::IRBuilder<> * builder, int index);
    void store_local_r(llvm::IRBuilder<> * builder, int index, llvm::Value * value);
    llvm::Value * load_local_p(llvm::IRBuilder<> * builder, int index);
    void store_local_p(llvm::IRBuilder<> * builder, int index, llvm::Value * value);
    llvm::Value * load_local_control(llvm::IRBuilder<> * builder, LocalControl control);
    void store_local_control(llvm::IRBuilder<> * builder, LocalControl control, llvm::Value * value);
    void tag_cpu_memory(llvm::Instruction * instruction) const;
    void tag_guest_memory(llvm::Instruction * instruction) const;
    void emit_load_from_cpu(llvm::IRBuilder<> * builder);
    void emit_flush_to_cpu(llvm::IRBuilder<> * builder);
    llvm::CallInst * emit_cpu_call(llvm::IRBuilder<> * builder,
                                   llvm::FunctionCallee callee,
                                   llvm::ArrayRef<llvm::Value *> args);
    bool try_inline_external_call(llvm::IRBuilder<> * builder, const std::string & symbol);
    void clear_const_r();

    int decode_reg_r(unsigned mc_register) const;
    int decode_reg_d(unsigned mc_register) const;
    int decode_reg_p(unsigned mc_register) const;
    int decode_reg_v(unsigned mc_register) const;
    int decode_reg_w(unsigned mc_register) const;
    int decode_reg_q(unsigned mc_register) const;
    int decode_reg_control(unsigned mc_register) const;
    int decode_reg_control_pair(unsigned mc_register) const;

    llvm::Value * read_r(llvm::IRBuilder<> * builder, PacketState * state, int index);
    llvm::Value * read_r_new(llvm::IRBuilder<> * builder, PacketState * state, int index);
    void write_r(PacketState * state, int index, llvm::Value * value);
    llvm::Value * read_d(llvm::IRBuilder<> * builder, PacketState * state, int base_index);
    void write_d(llvm::IRBuilder<> * builder, PacketState * state, int base_index, llvm::Value * value64);

    llvm::Value * read_p_i8(llvm::IRBuilder<> * builder, PacketState * state, int index);
    llvm::Value * read_p_i1(llvm::IRBuilder<> * builder, PacketState * state, int index);
    llvm::Value * read_p_new_i1(llvm::IRBuilder<> * builder, PacketState * state, int index);
    void write_p_i8(llvm::IRBuilder<> * builder, PacketState * state, int index, llvm::Value * value8);
    void write_p_i1(llvm::IRBuilder<> * builder, PacketState * state, int index, llvm::Value * value1);

    llvm::Value * read_control(llvm::IRBuilder<> * builder, PacketState * state, int control_index);
    void write_control(llvm::IRBuilder<> * builder, PacketState * state, int control_index, llvm::Value * value);

    llvm::Value * read_v(llvm::IRBuilder<> * builder, PacketState * state, int index);
    llvm::Value * read_v_new(llvm::IRBuilder<> * builder, PacketState * state, int index);
    void write_v(PacketState * state, int index, llvm::Value * value);
    void write_v_tmp(PacketState * state, int index, llvm::Value * value);
    void write_v_cur(PacketState * state, int index, llvm::Value * value);
    llvm::Value * read_q(llvm::IRBuilder<> * builder, PacketState * state, int index);
    void write_q(PacketState * state, int index, llvm::Value * value);

    llvm::Value * guest_pointer(llvm::IRBuilder<> * builder, llvm::Value * guest_address32);
    llvm::Value * load_guest(llvm::IRBuilder<> * builder,
                             llvm::Value * guest_address32,
                             llvm::Type * type,
                             unsigned alignment = 1,
                             bool is_stack = false);
    void store_guest(llvm::IRBuilder<> * builder,
                     llvm::Value * guest_address32,
                     llvm::Value * value,
                     unsigned alignment = 1,
                     bool is_stack = false);
    llvm::Value * load_guest_v128(llvm::IRBuilder<> * builder, llvm::Value * guest_address32, bool align_down);
    void store_guest_v128(llvm::IRBuilder<> * builder,
                          llvm::Value * guest_address32,
                          llvm::Value * value,
                          bool align_down);

    int64_t operand_immediate(const llvm::MCInst & instruction, unsigned index) const;
    unsigned operand_register(const llvm::MCInst & instruction, unsigned index) const;
    uint32_t branch_target(const llvm::MCInst & instruction, unsigned index, uint32_t packet_address) const;

    void emit_direct_call(llvm::IRBuilder<> * builder, uint32_t unbiased_target);
    void emit_direct_jump(llvm::IRBuilder<> * builder, uint32_t unbiased_target);
    void emit_indirect_jump(llvm::IRBuilder<> * builder, llvm::Value * target_address);
    void emit_deallocframe(llvm::IRBuilder<> * builder, PacketState * state, bool direct_to_cpu);

    void record_usr_overflow(llvm::IRBuilder<> * builder, PacketState * state, llvm::Value * overflowed);
    llvm::Value * saturate_signed(llvm::IRBuilder<> * builder,
                                  llvm::Value * value,
                                  unsigned destination_bits,
                                  PacketState * state = nullptr);
    llvm::Value * saturate_unsigned(llvm::IRBuilder<> * builder,
                                    llvm::Value * value,
                                    unsigned destination_bits,
                                    PacketState * state = nullptr);
    llvm::Value * arithmetic_shift_right_i32(llvm::IRBuilder<> * builder,
                                             llvm::Value * value,
                                             llvm::Value * shift,
                                             bool round,
                                             bool saturate,
                                             PacketState * state = nullptr);
    llvm::Value * arithmetic_shift_left_i32(llvm::IRBuilder<> * builder,
                                            llvm::Value * value,
                                            llvm::Value * shift,
                                            bool saturate,
                                            PacketState * state = nullptr);

    llvm::Value * q_to_mask_i8(llvm::IRBuilder<> * builder, llvm::Value * q_value);
    llvm::Value * q_to_mask_i16(llvm::IRBuilder<> * builder, llvm::Value * q_value);
    llvm::Value * q_to_mask_i32(llvm::IRBuilder<> * builder, llvm::Value * q_value);
    llvm::Value * mask_i8_to_q(llvm::IRBuilder<> * builder, llvm::Value * mask128);
    llvm::Value * mask_i16_to_q(llvm::IRBuilder<> * builder, llvm::Value * mask64);
    llvm::Value * mask_i32_to_q(llvm::IRBuilder<> * builder, llvm::Value * mask32);

    llvm::AllocaInst * get_scratch_vector(unsigned index);
    llvm::AllocaInst * get_scratch_align_buffer();
    llvm::AllocaInst * get_scratch_predicate();

    llvm::Value * hvx_call_unary(llvm::IRBuilder<> * builder, llvm::FunctionCallee function, llvm::Value * a);
    llvm::Value * hvx_call_binary(llvm::IRBuilder<> * builder,
                                  llvm::FunctionCallee function,
                                  llvm::Value * a,
                                  llvm::Value * b);
    std::pair<llvm::Value *, llvm::Value *> hvx_call_unary_pair(llvm::IRBuilder<> * builder,
                                                                llvm::FunctionCallee function,
                                                                llvm::Value * a);
    std::pair<llvm::Value *, llvm::Value *> hvx_call_binary_pair(llvm::IRBuilder<> * builder,
                                                                 llvm::FunctionCallee function,
                                                                 llvm::Value * a,
                                                                 llvm::Value * b);
    llvm::Value * hvx_call_accumulate_binary(llvm::IRBuilder<> * builder,
                                             llvm::FunctionCallee function,
                                             llvm::Value * accumulator,
                                             llvm::Value * a,
                                             llvm::Value * b);

    int instruction_bucket(const llvm::MCInst & instruction, const PacketState & state) const;
    bool lift_scalar(llvm::IRBuilder<> * builder,
                     PacketState * state,
                     const llvm::MCInst & instruction,
                     const std::string & opcode);
    void lift_branch_effects(llvm::IRBuilder<> * builder,
                             PacketState * state,
                             const llvm::MCInst & instruction,
                             const std::string & opcode);
    bool lift_branch(llvm::IRBuilder<> * builder,
                     PacketState * state,
                     const llvm::MCInst & instruction,
                     const std::string & opcode,
                     llvm::BasicBlock ** current_block,
                     bool * terminated);
    bool lift_hvx(llvm::IRBuilder<> * builder,
                  PacketState * state,
                  const llvm::MCInst & instruction,
                  const std::string & opcode);
};

}
