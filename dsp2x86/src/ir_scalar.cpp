#include "ir_lifter.h"

#include <cmath>
#include <cstring>

#include <llvm/IR/Constants.h>
#include <llvm/IR/Intrinsics.h>

#include "rt/vm.h"

namespace dsp2x86 {

namespace {

bool starts_with(const std::string & text, const char * prefix) {
    return text.rfind(prefix, 0) == 0;
}

bool ends_with(const std::string & text, const char * suffix) {
    const size_t suffix_length = std::strlen(suffix);
    return text.size() >= suffix_length &&
           text.compare(text.size() - suffix_length, suffix_length, suffix) == 0;
}

bool contains(const std::string & text, const char * substring) {
    return text.find(substring) != std::string::npos;
}

}

void IrLifter::lift_branch_effects(llvm::IRBuilder<> * builder,
                                   PacketState * state,
                                   const llvm::MCInst & instruction,
                                   const std::string & opcode) {
    if (opcode == "J4_jumpseti") {
        const int rd = decode_reg_r(operand_register(instruction, 0));
        write_r(state, rd, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
        return;
    }
    if (opcode == "J4_jumpsetr") {
        const int rd = decode_reg_r(operand_register(instruction, 0));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        write_r(state, rd, rs);
        return;
    }
    if (starts_with(opcode, "J4_") &&
        (contains(opcode, "tp0") || contains(opcode, "fp0") || contains(opcode, "tp1") || contains(opcode, "fp1"))) {
        const int predicate_destination = (contains(opcode, "tp1") || contains(opcode, "fp1")) ? 1 : 0;
        llvm::Value * lhs = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
        llvm::Value * compare = nullptr;
        if (starts_with(opcode, "J4_tstbit0_")) {
            compare = builder->CreateTrunc(lhs, int1_type_);
        } else {
            llvm::Value * rhs = nullptr;
            if (contains(opcode, "n1_")) {
                rhs = builder->getInt32(0xffffffffu);
            } else if (contains(opcode, "i_")) {
                rhs = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
            } else {
                rhs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            }
            if (starts_with(opcode, "J4_cmpeq")) compare = builder->CreateICmpEQ(lhs, rhs);
            else if (starts_with(opcode, "J4_cmpgtu")) compare = builder->CreateICmpUGT(lhs, rhs);
            else if (starts_with(opcode, "J4_cmpgt")) compare = builder->CreateICmpSGT(lhs, rhs);
        }
        if (compare != nullptr) write_p_i1(builder, state, predicate_destination, compare);
    }
}

bool IrLifter::lift_branch(llvm::IRBuilder<> * builder,
                           PacketState * state,
                           const llvm::MCInst & instruction,
                           const std::string & opcode,
                           llvm::BasicBlock ** current_block,
                           bool * terminated) {
    auto emit_conditional_branch = [&](llvm::Value * condition, uint32_t target) {
        auto * taken_block = llvm::BasicBlock::Create(context_, "br_taken", current_function_);
        auto * fall_block = llvm::BasicBlock::Create(context_, "br_fall", current_function_);
        builder->CreateCondBr(condition, taken_block, fall_block);
        builder->SetInsertPoint(taken_block);
        emit_direct_jump(builder, target);
        *current_block = fall_block;
        builder->SetInsertPoint(*current_block);
        clear_const_r();
    };

    auto emit_conditional_jumpr = [&](llvm::Value * condition, int register_index) {
        llvm::Value * target = read_r(builder, state, register_index);
        auto * taken_block = llvm::BasicBlock::Create(context_, "jr_taken", current_function_);
        auto * fall_block = llvm::BasicBlock::Create(context_, "jr_fall", current_function_);
        builder->CreateCondBr(condition, taken_block, fall_block);
        builder->SetInsertPoint(taken_block);
        if (register_index == 31) {
            builder->CreateRetVoid();
        } else {
            emit_indirect_jump(builder, target);
        }
        *current_block = fall_block;
        builder->SetInsertPoint(*current_block);
    };

    auto emit_conditional_return = [&](llvm::Value * condition) {
        auto * return_block = llvm::BasicBlock::Create(context_, "ret_taken", current_function_);
        auto * fall_block = llvm::BasicBlock::Create(context_, "ret_fall", current_function_);
        builder->CreateCondBr(condition, return_block, fall_block);
        builder->SetInsertPoint(return_block);
        emit_deallocframe(builder, state, true);
        builder->CreateRetVoid();
        *current_block = fall_block;
        builder->SetInsertPoint(*current_block);
        clear_const_r();
    };

    if (opcode == "J2_jump") {
        emit_direct_jump(builder, branch_target(instruction, 0, state->packet_address));
        *terminated = true;
        return true;
    }

    if (opcode == "J2_jumpt" || opcode == "J2_jumptpt" || opcode == "J2_jumpf" || opcode == "J2_jumpfpt" ||
        opcode == "J2_jumptnew" || opcode == "J2_jumptnewpt" || opcode == "J2_jumpfnew" || opcode == "J2_jumpfnewpt") {
        const bool is_new = contains(opcode, "new");
        const bool is_false = contains(opcode, "jumpf");
        const int p_index = decode_reg_p(operand_register(instruction, 0));
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        emit_conditional_branch(condition, branch_target(instruction, 1, state->packet_address));
        return true;
    }

    if (starts_with(opcode, "J2_jumprz") || starts_with(opcode, "J2_jumprnz") ||
        starts_with(opcode, "J2_jumprgtez") || starts_with(opcode, "J2_jumprltez")) {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
        llvm::Value * condition = nullptr;
        if (starts_with(opcode, "J2_jumprnz")) condition = builder->CreateICmpNE(rs, builder->getInt32(0));
        else if (starts_with(opcode, "J2_jumprz")) condition = builder->CreateICmpEQ(rs, builder->getInt32(0));
        else if (starts_with(opcode, "J2_jumprgtez")) condition = builder->CreateICmpSGE(rs, builder->getInt32(0));
        else condition = builder->CreateICmpSLE(rs, builder->getInt32(0));
        emit_conditional_branch(condition, branch_target(instruction, 1, state->packet_address));
        return true;
    }

    if (opcode == "J2_jumpr" || opcode == "J4_hintjumpr") {
        const int register_index = decode_reg_r(operand_register(instruction, 0));
        if (register_index == 31) {
            builder->CreateRetVoid();
        } else {
            emit_indirect_jump(builder, read_r(builder, state, register_index));
        }
        *terminated = true;
        return true;
    }

    if (opcode == "J2_jumprt" || opcode == "J2_jumprtpt" || opcode == "J2_jumprf" || opcode == "J2_jumprfpt" ||
        opcode == "J2_jumprtnew" || opcode == "J2_jumprtnewpt" ||
        opcode == "J2_jumprfnew" || opcode == "J2_jumprfnewpt") {
        const bool is_new = contains(opcode, "new");
        const bool is_false = contains(opcode, "jumprf");
        const int p_index = decode_reg_p(operand_register(instruction, 0));
        const int register_index = decode_reg_r(operand_register(instruction, 1));
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        emit_conditional_jumpr(condition, register_index);
        return true;
    }

    if (opcode == "J2_call") {
        store_local_r(builder, 31, builder->getInt32(state->next_address + options_.load_bias));
        emit_direct_call(builder, branch_target(instruction, 0, state->packet_address));
        *current_block = builder->GetInsertBlock();
        return true;
    }

    if (opcode == "J2_callt" || opcode == "J2_callf") {
        const int p_index = decode_reg_p(operand_register(instruction, 0));
        llvm::Value * condition = read_p_i1(builder, state, p_index);
        if (opcode == "J2_callf") condition = builder->CreateNot(condition);
        auto * call_block = llvm::BasicBlock::Create(context_, "call_t", current_function_);
        auto * continue_block = llvm::BasicBlock::Create(context_, "call_cont", current_function_);
        builder->CreateCondBr(condition, call_block, continue_block);
        builder->SetInsertPoint(call_block);
        store_local_r(builder, 31, builder->getInt32(state->next_address + options_.load_bias));
        emit_direct_call(builder, branch_target(instruction, 1, state->packet_address));
        builder->CreateBr(continue_block);
        *current_block = continue_block;
        builder->SetInsertPoint(*current_block);
        clear_const_r();
        return true;
    }

    if (opcode == "J2_callr") {
        llvm::Value * target = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
        store_local_r(builder, 31, builder->getInt32(state->next_address + options_.load_bias));
        emit_cpu_call(builder, runtime_call_indirect_, {cpu_argument_, target});
        return true;
    }

    if (opcode == "J2_callrt" || opcode == "J2_callrf") {
        const int p_index = decode_reg_p(operand_register(instruction, 0));
        llvm::Value * condition = read_p_i1(builder, state, p_index);
        if (opcode == "J2_callrf") condition = builder->CreateNot(condition);
        llvm::Value * target = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        auto * call_block = llvm::BasicBlock::Create(context_, "callr_t", current_function_);
        auto * continue_block = llvm::BasicBlock::Create(context_, "callr_cont", current_function_);
        builder->CreateCondBr(condition, call_block, continue_block);
        builder->SetInsertPoint(call_block);
        store_local_r(builder, 31, builder->getInt32(state->next_address + options_.load_bias));
        emit_cpu_call(builder, runtime_call_indirect_, {cpu_argument_, target});
        builder->CreateBr(continue_block);
        *current_block = continue_block;
        builder->SetInsertPoint(*current_block);
        clear_const_r();
        return true;
    }

    if (opcode == "L4_return" || opcode == "L6_return_map_to_raw" || opcode == "SL2_return") {
        emit_deallocframe(builder, state, true);
        builder->CreateRetVoid();
        *terminated = true;
        return true;
    }

    if (opcode == "SL2_jumpr31") {
        builder->CreateRetVoid();
        *terminated = true;
        return true;
    }

    if (starts_with(opcode, "SL2_jumpr31_")) {
        const bool is_new = contains(opcode, "new");
        const bool is_false = contains(opcode, "_f");
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, 0) : read_p_i1(builder, state, 0);
        if (is_false) condition = builder->CreateNot(condition);
        auto * return_block = llvm::BasicBlock::Create(context_, "jr31_t", current_function_);
        auto * fall_block = llvm::BasicBlock::Create(context_, "jr31_f", current_function_);
        builder->CreateCondBr(condition, return_block, fall_block);
        builder->SetInsertPoint(return_block);
        builder->CreateRetVoid();
        *current_block = fall_block;
        builder->SetInsertPoint(*current_block);
        return true;
    }

    if (starts_with(opcode, "L4_return_") || starts_with(opcode, "SL2_return_")) {
        const bool is_new = contains(opcode, "new");
        const bool is_false = contains(opcode, "_f");
        int p_index = (instruction.getNumOperands() > 0 && instruction.getOperand(0).isReg())
                          ? decode_reg_p(operand_register(instruction, 0))
                          : 0;
        if (p_index < 0) {
            p_index = 0;
            for (unsigned i = 0; i < instruction.getNumOperands(); ++i) {
                if (instruction.getOperand(i).isReg()) {
                    const int candidate = decode_reg_p(operand_register(instruction, i));
                    if (candidate >= 0) {
                        p_index = candidate;
                        break;
                    }
                }
            }
        }
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        emit_conditional_return(condition);
        return true;
    }

    if (opcode == "J4_jumpseti" || opcode == "J4_jumpsetr") {
        emit_direct_jump(builder, branch_target(instruction, 2, state->packet_address));
        *terminated = true;
        return true;
    }

    if (starts_with(opcode, "J4_")) {
        const bool is_new_value = contains(opcode, "jumpnv");
        const bool is_tp0 = contains(opcode, "tp0");
        const bool is_fp0 = contains(opcode, "fp0");
        const bool is_tp1 = contains(opcode, "tp1");
        const bool is_fp1 = contains(opcode, "fp1");

        if (is_tp0 || is_fp0 || is_tp1 || is_fp1) {
            const int predicate_destination = (is_tp1 || is_fp1) ? 1 : 0;
            const bool jump_on_false = is_fp0 || is_fp1;
            const uint32_t target = branch_target(instruction, instruction.getNumOperands() - 1, state->packet_address);
            llvm::Value * compare = read_p_new_i1(builder, state, predicate_destination);
            llvm::Value * condition = jump_on_false ? builder->CreateNot(compare) : compare;
            emit_conditional_branch(condition, target);
            return true;
        }

        if (is_new_value) {
            const bool is_false = contains(opcode, "_f_");
            if (starts_with(opcode, "J4_tstbit0_")) {
                llvm::Value * ns = read_r_new(builder, state, decode_reg_r(operand_register(instruction, 0)));
                llvm::Value * bit0 = builder->CreateTrunc(ns, int1_type_);
                llvm::Value * condition = is_false ? builder->CreateNot(bit0) : bit0;
                emit_conditional_branch(condition, branch_target(instruction, 1, state->packet_address));
                return true;
            }
            llvm::Value * lhs = nullptr;
            llvm::Value * rhs = nullptr;
            const uint32_t target = branch_target(instruction, instruction.getNumOperands() - 1, state->packet_address);

            if (starts_with(opcode, "J4_cmplt_") || starts_with(opcode, "J4_cmpltu_")) {
                lhs = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
                rhs = read_r_new(builder, state, decode_reg_r(operand_register(instruction, 1)));
            } else if (contains(opcode, "n1_")) {
                lhs = read_r_new(builder, state, decode_reg_r(operand_register(instruction, 0)));
                rhs = builder->getInt32(static_cast<uint32_t>(-1));
            } else if (contains(opcode, "i_")) {
                lhs = read_r_new(builder, state, decode_reg_r(operand_register(instruction, 0)));
                rhs = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
            } else {
                lhs = read_r_new(builder, state, decode_reg_r(operand_register(instruction, 0)));
                rhs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            }

            llvm::Value * compare = nullptr;
            if (starts_with(opcode, "J4_cmpeq")) {
                compare = builder->CreateICmpEQ(lhs, rhs);
            } else if (starts_with(opcode, "J4_cmpgtu") || starts_with(opcode, "J4_cmpltu")) {
                compare = builder->CreateICmpUGT(lhs, rhs);
            } else if (starts_with(opcode, "J4_cmpgt") || starts_with(opcode, "J4_cmplt")) {
                compare = builder->CreateICmpSGT(lhs, rhs);
            } else {
                return false;
            }

            llvm::Value * condition = is_false ? builder->CreateNot(compare) : compare;
            emit_conditional_branch(condition, target);
            return true;
        }
    }

    return false;
}

bool IrLifter::lift_scalar(llvm::IRBuilder<> * builder,
                           PacketState * state,
                           const llvm::MCInst & instruction,
                           const std::string & opcode) {
    if (opcode == "A2_nop" || opcode == "Y2_isync" ||
        opcode == "Y2_dcfetchbo" || opcode == "Y2_dccleana" || opcode == "Y2_dccleaninva" || opcode == "Y2_dcinva" ||
        opcode == "Y2_l2fetch" || opcode == "Y4_l2fetch" || opcode == "Y5_l2fetch" ||
        opcode == "Y4_trace" || opcode == "Y6_dmstart" || opcode == "Y6_dmresume" ||
        opcode == "Y6_dmpause" || opcode == "Y6_dmcfgwr" || opcode == "A4_ext" || opcode == "R6_release_at_vi") {
        return true;
    }
    if (opcode == "Y2_barrier" || opcode == "Y2_syncht" || opcode == "Y2_pause" || opcode == "J2_pause") {
        builder->CreateFence(llvm::AtomicOrdering::SequentiallyConsistent);
        return true;
    }

    if (opcode == "Y2_dczeroa") {
        llvm::Value * address = builder->CreateAnd(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 0))), builder->getInt32(~31u));
        auto * vec32 = llvm::FixedVectorType::get(int8_type_, 32);
        store_guest(builder, address, llvm::Constant::getNullValue(vec32), 1);
        return true;
    }

    if (opcode == "Y6_dmlink") {
        builder->CreateCall(runtime_udma_dmlink_, {
            cpu_argument_,
            read_r(builder, state, decode_reg_r(operand_register(instruction, 0))),
            read_r(builder, state, decode_reg_r(operand_register(instruction, 1)))
        });
        return true;
    }
    if (opcode == "Y6_dmpoll" || opcode == "Y6_dmwait") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->getInt32(0));
        return true;
    }
    if (opcode == "Y6_dmcfgrd") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->getInt32(0));
        return true;
    }

    if (opcode == "J2_loop0i" || opcode == "J2_loop0iext") {
        const uint32_t start_address = branch_target(instruction, 0, state->packet_address) + options_.load_bias;
        state->new_sa0 = builder->getInt32(start_address);
        state->new_lc0 = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
        return true;
    }
    if (opcode == "J2_loop0r" || opcode == "J2_loop0rext") {
        const uint32_t start_address = branch_target(instruction, 0, state->packet_address) + options_.load_bias;
        state->new_sa0 = builder->getInt32(start_address);
        state->new_lc0 = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        return true;
    }
    if (opcode == "J2_loop1i" || opcode == "J2_loop1iext") {
        const uint32_t start_address = branch_target(instruction, 0, state->packet_address) + options_.load_bias;
        state->new_sa1 = builder->getInt32(start_address);
        state->new_lc1 = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
        return true;
    }
    if (opcode == "J2_loop1r" || opcode == "J2_loop1rext") {
        const uint32_t start_address = branch_target(instruction, 0, state->packet_address) + options_.load_bias;
        state->new_sa1 = builder->getInt32(start_address);
        state->new_lc1 = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        return true;
    }
    if (starts_with(opcode, "J2_ploop")) {
        const uint32_t start_address = branch_target(instruction, 0, state->packet_address) + options_.load_bias;
        state->new_sa0 = builder->getInt32(start_address);
        state->new_lc0 = instruction.getOperand(1).isReg()
                             ? read_r(builder, state, decode_reg_r(operand_register(instruction, 1)))
                             : builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
        state->new_p[3] = builder->getInt8(0);
        const uint32_t stage = (opcode.size() > 8 && opcode[8] >= '1' && opcode[8] <= '3')
                                   ? static_cast<uint32_t>(opcode[8] - '0')
                                   : 1u;
        llvm::Value * usr = read_control(builder, state, 8);
        state->new_usr = builder->CreateOr(builder->CreateAnd(usr, builder->getInt32(~(3u << 8))),
                                           builder->getInt32(stage << 8));
        return true;
    }

    if (opcode == "S2_allocframe" || opcode == "S6_allocframe_to_raw" || opcode == "SS2_allocframe") {
        int64_t frame_size = 0;
        for (unsigned i = 0; i < instruction.getNumOperands(); ++i) {
            if (instruction.getOperand(i).isImm() || instruction.getOperand(i).isExpr()) {
                frame_size = operand_immediate(instruction, i);
                break;
            }
        }
        llvm::Value * sp = read_r(builder, state, 29);
        llvm::Value * fp = read_r(builder, state, 30);
        llvm::Value * lr = read_r(builder, state, 31);
        llvm::Value * new_fp = builder->CreateSub(sp, builder->getInt32(8));
        store_guest(builder, new_fp, fp, 4, true);
        store_guest(builder, builder->CreateAdd(new_fp, builder->getInt32(4)), lr, 4, true);
        write_r(state, 30, new_fp);
        write_r(state, 29, builder->CreateSub(new_fp, builder->getInt32(static_cast<uint32_t>(frame_size))));
        return true;
    }
    if (opcode == "L2_deallocframe" || opcode == "L6_deallocframe_map_to_raw" || opcode == "SL2_deallocframe") {
        emit_deallocframe(builder, state, false);
        return true;
    }

    if (starts_with(opcode, "SA1_")) {
        if (opcode == "SA1_tfr") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            return true;
        }
        if (opcode == "SA1_seti") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
            return true;
        }
        if (opcode == "SA1_setin1") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->getInt32(0xffffffffu));
            return true;
        }
        if (opcode == "SA1_addi") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateAdd(
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                        builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)))));
            return true;
        }
        if (opcode == "SA1_inc" || opcode == "SA1_dec") {
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    (opcode == "SA1_inc") ? builder->CreateAdd(rs, builder->getInt32(1))
                                          : builder->CreateSub(rs, builder->getInt32(1)));
            return true;
        }
        if (opcode == "SA1_addrx") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateAdd(
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))));
            return true;
        }
        if (opcode == "SA1_addsp") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateAdd(
                        read_r(builder, state, 29),
                        builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)))));
            return true;
        }
        if (opcode == "SA1_cmpeqi") {
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
            write_p_i1(builder, state, 0,
                       builder->CreateICmpEQ(
                           rs, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)))));
            return true;
        }
        if (opcode == "SA1_combine0i" || opcode == "SA1_combine1i" ||
            opcode == "SA1_combine2i" || opcode == "SA1_combine3i") {
            const int dd = decode_reg_d(operand_register(instruction, 0));
            const uint32_t high = static_cast<uint32_t>(opcode[11] - '0');
            write_r(state, dd, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
            write_r(state, dd + 1, builder->getInt32(high));
            return true;
        }
        if (opcode == "SA1_combinezr") {
            const int dd = decode_reg_d(operand_register(instruction, 0));
            write_r(state, dd, read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            write_r(state, dd + 1, builder->getInt32(0));
            return true;
        }
        if (opcode == "SA1_combinerz") {
            const int dd = decode_reg_d(operand_register(instruction, 0));
            write_r(state, dd, builder->getInt32(0));
            write_r(state, dd + 1, read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            return true;
        }
        if (opcode == "SA1_clrt" || opcode == "SA1_clrf" || opcode == "SA1_clrtnew" || opcode == "SA1_clrfnew") {
            const int rd = decode_reg_r(operand_register(instruction, 0));
            const bool is_new = contains(opcode, "new");
            const bool is_false = contains(opcode, "clrf");
            llvm::Value * condition = is_new ? read_p_new_i1(builder, state, 0) : read_p_i1(builder, state, 0);
            if (is_false) condition = builder->CreateNot(condition);
            llvm::Value * old_value = state->new_r[rd] != nullptr ? state->new_r[rd] : read_r(builder, state, rd);
            write_r(state, rd, builder->CreateSelect(condition, builder->getInt32(0), old_value));
            return true;
        }
        if (opcode == "SA1_sxtb" || opcode == "SA1_sxth" || opcode == "SA1_zxtb" || opcode == "SA1_zxth") {
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * result = nullptr;
            if (opcode == "SA1_sxtb") {
                result = builder->CreateSExt(builder->CreateTrunc(rs, int8_type_), int32_type_);
            } else if (opcode == "SA1_sxth") {
                result = builder->CreateSExt(builder->CreateTrunc(rs, int16_type_), int32_type_);
            } else if (opcode == "SA1_zxtb") {
                result = builder->CreateZExt(builder->CreateTrunc(rs, int8_type_), int32_type_);
            } else {
                result = builder->CreateZExt(builder->CreateTrunc(rs, int16_type_), int32_type_);
            }
            write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
            return true;
        }
        if (opcode == "SA1_and1") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateAnd(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                                       builder->getInt32(1)));
            return true;
        }
    }

    if (starts_with(opcode, "SL1_load") || starts_with(opcode, "SL2_load")) {
        if (opcode == "SL2_loadri_sp") {
            llvm::Value * address = builder->CreateAdd(
                read_r(builder, state, 29),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    load_guest(builder, address, int32_type_, 4, true));
            return true;
        }
        if (opcode == "SL2_loadrd_sp") {
            llvm::Value * address = builder->CreateAdd(
                read_r(builder, state, 29),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    load_guest(builder, address, int64_type_, 8, true));
            return true;
        }
        const int base_register = decode_reg_r(operand_register(instruction, 1));
        const bool is_stack = (base_register == 29 || base_register == 30);
        llvm::Value * address = builder->CreateAdd(
            read_r(builder, state, base_register),
            builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2))));
        llvm::Value * value = nullptr;
        if (opcode == "SL1_loadri_io") {
            value = load_guest(builder, address, int32_type_, 4, is_stack);
        } else if (opcode == "SL1_loadrub_io") {
            value = builder->CreateZExt(load_guest(builder, address, int8_type_, 1, is_stack), int32_type_);
        } else if (opcode == "SL2_loadrb_io") {
            value = builder->CreateSExt(load_guest(builder, address, int8_type_, 1, is_stack), int32_type_);
        } else if (opcode == "SL2_loadruh_io") {
            value = builder->CreateZExt(load_guest(builder, address, int16_type_, 2, is_stack), int32_type_);
        } else if (opcode == "SL2_loadrh_io") {
            value = builder->CreateSExt(load_guest(builder, address, int16_type_, 2, is_stack), int32_type_);
        } else {
            return false;
        }
        write_r(state, decode_reg_r(operand_register(instruction, 0)), value);
        return true;
    }

    if (starts_with(opcode, "SS1_store") || starts_with(opcode, "SS2_store")) {
        if (opcode == "SS2_storew_sp" || opcode == "SS2_stored_sp") {
            const unsigned immediate_index = instruction.getOperand(0).isReg() ? 1 : 0;
            const unsigned register_index = 1 - immediate_index;
            llvm::Value * address = builder->CreateAdd(
                read_r(builder, state, 29),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, immediate_index))));
            if (opcode == "SS2_storew_sp") {
                store_guest(builder, address,
                            read_r(builder, state, decode_reg_r(operand_register(instruction, register_index))), 4,
                            true);
            } else {
                store_guest(builder, address,
                            read_d(builder, state, decode_reg_d(operand_register(instruction, register_index))), 8,
                            true);
            }
            return true;
        }
        const int base_register = decode_reg_r(operand_register(instruction, 0));
        const bool is_stack = (base_register == 29 || base_register == 30);
        llvm::Value * address = builder->CreateAdd(
            read_r(builder, state, base_register),
            builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
        if (opcode == "SS1_storew_io") {
            store_guest(builder, address, read_r(builder, state, decode_reg_r(operand_register(instruction, 2))), 4,
                        is_stack);
            return true;
        }
        if (opcode == "SS1_storeb_io") {
            store_guest(builder, address,
                        builder->CreateTrunc(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))),
                                             int8_type_),
                        1, is_stack);
            return true;
        }
        if (opcode == "SS2_storeh_io") {
            store_guest(builder, address,
                        builder->CreateTrunc(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))),
                                             int16_type_),
                        2, is_stack);
            return true;
        }
        if (opcode == "SS2_storewi0") { store_guest(builder, address, builder->getInt32(0), 4, is_stack); return true; }
        if (opcode == "SS2_storewi1") { store_guest(builder, address, builder->getInt32(1), 4, is_stack); return true; }
        if (opcode == "SS2_storebi0") { store_guest(builder, address, builder->getInt8(0), 1, is_stack); return true; }
        if (opcode == "SS2_storebi1") { store_guest(builder, address, builder->getInt8(1), 1, is_stack); return true; }
        return false;
    }

    if (opcode == "A2_tfr") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
        return true;
    }
    if (opcode == "A2_tfrsi") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
        return true;
    }
    if (opcode == "A2_tfrp") {
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                read_d(builder, state, decode_reg_d(operand_register(instruction, 1))));
        return true;
    }
    if (opcode == "A2_tfrpi") {
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                builder->getInt64(static_cast<uint64_t>(operand_immediate(instruction, 1))));
        return true;
    }
    if (opcode == "A2_tfril") {
        const int rd = decode_reg_r(operand_register(instruction, 0));
        llvm::Value * current = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        const uint32_t immediate = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 0xffffu;
        write_r(state, rd, builder->CreateOr(builder->CreateAnd(current, builder->getInt32(0xffff0000u)),
                                             builder->getInt32(immediate)));
        return true;
    }
    if (opcode == "A2_tfrih") {
        const int rd = decode_reg_r(operand_register(instruction, 0));
        llvm::Value * current = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        const uint32_t immediate = (static_cast<uint32_t>(operand_immediate(instruction, 2)) & 0xffffu) << 16;
        write_r(state, rd, builder->CreateOr(builder->CreateAnd(current, builder->getInt32(0x0000ffffu)),
                                             builder->getInt32(immediate)));
        return true;
    }
    if (opcode == "A2_tfrrcr") {
        write_control(builder, state, decode_reg_control(operand_register(instruction, 0)),
                      read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
        return true;
    }
    if (opcode == "A2_tfrcrr") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                read_control(builder, state, decode_reg_control(operand_register(instruction, 1))));
        return true;
    }
    if (opcode == "A4_tfrpcp") {
        const int control_pair = decode_reg_control_pair(operand_register(instruction, 0));
        llvm::Value * value = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        write_control(builder, state, control_pair, builder->CreateTrunc(value, int32_type_));
        write_control(builder, state, control_pair + 1,
                      builder->CreateTrunc(builder->CreateLShr(value, 32), int32_type_));
        return true;
    }
    if (opcode == "A4_tfrcpp") {
        const int control_pair = decode_reg_control_pair(operand_register(instruction, 1));
        llvm::Value * low = builder->CreateZExt(read_control(builder, state, control_pair), int64_type_);
        llvm::Value * high = builder->CreateZExt(read_control(builder, state, control_pair + 1), int64_type_);
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                builder->CreateOr(low, builder->CreateShl(high, 32)));
        return true;
    }
    if (opcode == "C2_tfrpr") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateZExt(read_p_i8(builder, state, decode_reg_p(operand_register(instruction, 1))),
                                    int32_type_));
        return true;
    }
    if (opcode == "C2_tfrrp") {
        llvm::Value * value8 = builder->CreateTrunc(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), int8_type_);
        state->new_p[decode_reg_p(operand_register(instruction, 0))] = value8;
        return true;
    }

    if (opcode == "C4_addipc") {
        const uint32_t value = static_cast<uint32_t>(
            static_cast<int64_t>(state->packet_address + options_.load_bias) + operand_immediate(instruction, 1));
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->getInt32(value));
        return true;
    }

    if (opcode == "A2_combinew" || opcode == "A4_combineir" || opcode == "A4_combineri" ||
        opcode == "A2_combineii" || opcode == "A4_combineii") {
        const int dd = decode_reg_d(operand_register(instruction, 0));
        llvm::Value * high = nullptr;
        llvm::Value * low = nullptr;
        if (opcode == "A2_combinew") {
            high = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            low = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        } else if (opcode == "A4_combineir") {
            high = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
            low = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        } else if (opcode == "A4_combineri") {
            high = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            low = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        } else {
            high = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
            low = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        }
        write_r(state, dd, low);
        write_r(state, dd + 1, high);
        return true;
    }
    if (opcode == "A2_combine_hh" || opcode == "A2_combine_hl" ||
        opcode == "A2_combine_lh" || opcode == "A2_combine_ll") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * high = (opcode[11] == 'h') ? builder->CreateLShr(rs, 16)
                                                 : builder->CreateAnd(rs, builder->getInt32(0xffff));
        llvm::Value * low = (opcode[12] == 'h') ? builder->CreateLShr(rt, 16)
                                                : builder->CreateAnd(rt, builder->getInt32(0xffff));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateOr(builder->CreateShl(high, 16), low));
        return true;
    }

    if (opcode == "C2_mux" || opcode == "C2_muxir" || opcode == "C2_muxri" || opcode == "C2_muxii") {
        llvm::Value * condition = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 1)));
        llvm::Value * true_value = instruction.getOperand(2).isReg()
                                       ? read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))
                                       : builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        llvm::Value * false_value = instruction.getOperand(3).isReg()
                                        ? read_r(builder, state, decode_reg_r(operand_register(instruction, 3)))
                                        : builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateSelect(condition, true_value, false_value));
        return true;
    }
    if (opcode == "C2_vmux") {
        llvm::Value * p8 = read_p_i8(builder, state, decode_reg_p(operand_register(instruction, 1)));
        llvm::Value * a = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        llvm::Value * b = read_d(builder, state, decode_reg_d(operand_register(instruction, 3)));
        llvm::Value * result = builder->getInt64(0);
        for (int i = 0; i < 8; ++i) {
            llvm::Value * bit = builder->CreateICmpNE(builder->CreateAnd(p8, builder->getInt8(1u << i)),
                                                      builder->getInt8(0));
            llvm::Value * byte_a = builder->CreateAnd(builder->CreateLShr(a, i * 8), builder->getInt64(0xff));
            llvm::Value * byte_b = builder->CreateAnd(builder->CreateLShr(b, i * 8), builder->getInt64(0xff));
            result = builder->CreateOr(result, builder->CreateShl(builder->CreateSelect(bit, byte_a, byte_b), i * 8));
        }
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }

    if (opcode == "C2_cmoveit" || opcode == "C2_cmoveif" || opcode == "C2_cmovenewit" || opcode == "C2_cmovenewif") {
        const bool is_new = contains(opcode, "new");
        const bool is_false = ends_with(opcode, "f");
        const int rd = decode_reg_r(operand_register(instruction, 0));
        const int p_index = decode_reg_p(operand_register(instruction, 1));
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        llvm::Value * old_value = state->new_r[rd] != nullptr ? state->new_r[rd] : read_r(builder, state, rd);
        write_r(state, rd, builder->CreateSelect(condition, immediate, old_value));
        return true;
    }
    if (opcode == "A2_tfrt" || opcode == "A2_tfrf" || opcode == "A2_tfrtnew" || opcode == "A2_tfrfnew") {
        const bool is_new = contains(opcode, "new");
        const bool is_false = contains(opcode, "tfrf");
        const int rd = decode_reg_r(operand_register(instruction, 0));
        const int p_index = decode_reg_p(operand_register(instruction, 1));
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * old_value = state->new_r[rd] != nullptr ? state->new_r[rd] : read_r(builder, state, rd);
        write_r(state, rd, builder->CreateSelect(condition, rs, old_value));
        return true;
    }
    if (opcode == "A4_tfrpt" || opcode == "A4_tfrpf" || opcode == "A4_tfrptnew" || opcode == "A4_tfrpfnew" ||
        opcode == "C2_ccombinewt" || opcode == "C2_ccombinewf" ||
        opcode == "C2_ccombinewnewt" || opcode == "C2_ccombinewnewf") {
        const bool is_new = contains(opcode, "new");
        const bool is_false = ends_with(opcode, "f") || contains(opcode, "tfrpf");
        const int dd = decode_reg_d(operand_register(instruction, 0));
        const int p_index = decode_reg_p(operand_register(instruction, 1));
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        llvm::Value * new_d = nullptr;
        if (starts_with(opcode, "C2_ccombine")) {
            llvm::Value * high = builder->CreateZExt(
                read_r(builder, state, decode_reg_r(operand_register(instruction, 2))), int64_type_);
            llvm::Value * low = builder->CreateZExt(
                read_r(builder, state, decode_reg_r(operand_register(instruction, 3))), int64_type_);
            new_d = builder->CreateOr(low, builder->CreateShl(high, 32));
        } else {
            new_d = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        }
        llvm::Value * old_low = state->new_r[dd] != nullptr ? state->new_r[dd] : read_r(builder, state, dd);
        llvm::Value * old_high =
            state->new_r[dd + 1] != nullptr ? state->new_r[dd + 1] : read_r(builder, state, dd + 1);
        llvm::Value * old_d = builder->CreateOr(
            builder->CreateZExt(old_low, int64_type_),
            builder->CreateShl(builder->CreateZExt(old_high, int64_type_), 32));
        write_d(builder, state, dd, builder->CreateSelect(condition, new_d, old_d));
        return true;
    }

    if (opcode == "A2_add") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateAdd(
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))));
        return true;
    }
    if (opcode == "A2_addi") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateAdd(
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                    builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)))));
        return true;
    }
    if (opcode == "A2_sub") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateSub(
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))));
        return true;
    }
    if (opcode == "A2_subri") {
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateSub(
                    builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))),
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))));
        return true;
    }
    if (opcode == "A2_addsat") {
        llvm::Value * a = builder->CreateSExt(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                                              int64_type_);
        llvm::Value * b = builder->CreateSExt(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))),
                                              int64_type_);
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateTrunc(saturate_signed(builder, builder->CreateAdd(a, b), 32, state), int32_type_));
        return true;
    }
    if (opcode == "A2_subsat") {
        llvm::Value * a = builder->CreateSExt(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                                              int64_type_);
        llvm::Value * b = builder->CreateSExt(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))),
                                              int64_type_);
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateTrunc(saturate_signed(builder, builder->CreateSub(a, b), 32, state), int32_type_));
        return true;
    }
    if (opcode == "A2_abs" || opcode == "A2_abssat") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * negated = builder->CreateNeg(a);
        llvm::Value * result = builder->CreateSelect(builder->CreateICmpSLT(a, builder->getInt32(0)), negated, a);
        if (opcode == "A2_abssat") {
            result = builder->CreateSelect(
                builder->CreateICmpEQ(a, builder->getInt32(0x80000000u)), builder->getInt32(0x7fffffffu), result);
        }
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "A2_negsat") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * result = builder->CreateSelect(
            builder->CreateICmpEQ(a, builder->getInt32(0x80000000u)),
            builder->getInt32(0x7fffffffu),
            builder->CreateNeg(a));
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "A2_max" || opcode == "A2_maxu" || opcode == "A2_min" || opcode == "A2_minu") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * compare = (opcode == "A2_max")    ? builder->CreateICmpSGT(a, b)
                                : (opcode == "A2_maxu") ? builder->CreateICmpUGT(a, b)
                                : (opcode == "A2_min")  ? builder->CreateICmpSLT(a, b)
                                                        : builder->CreateICmpULT(a, b);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->CreateSelect(compare, a, b));
        return true;
    }
    if (opcode == "A2_maxp" || opcode == "A2_maxup" || opcode == "A2_minp" || opcode == "A2_minup") {
        llvm::Value * a = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * b = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        llvm::Value * compare = (opcode == "A2_maxp")    ? builder->CreateICmpSGT(a, b)
                                : (opcode == "A2_maxup") ? builder->CreateICmpUGT(a, b)
                                : (opcode == "A2_minp")  ? builder->CreateICmpSLT(a, b)
                                                         : builder->CreateICmpULT(a, b);
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), builder->CreateSelect(compare, a, b));
        return true;
    }

    if (opcode == "A2_addp") {
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                builder->CreateAdd(
                    read_d(builder, state, decode_reg_d(operand_register(instruction, 1))),
                    read_d(builder, state, decode_reg_d(operand_register(instruction, 2)))));
        return true;
    }
    if (opcode == "A2_subp") {
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                builder->CreateSub(
                    read_d(builder, state, decode_reg_d(operand_register(instruction, 1))),
                    read_d(builder, state, decode_reg_d(operand_register(instruction, 2)))));
        return true;
    }
    if (opcode == "A2_negp") {
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                builder->CreateNeg(read_d(builder, state, decode_reg_d(operand_register(instruction, 1)))));
        return true;
    }
    if (opcode == "A2_absp") {
        llvm::Value * a = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                builder->CreateSelect(builder->CreateICmpSLT(a, builder->getInt64(0)), builder->CreateNeg(a), a));
        return true;
    }
    if (opcode == "A2_andp" || opcode == "A2_orp" || opcode == "A2_xorp" ||
        opcode == "A2_notp" || opcode == "A4_andnp") {
        llvm::Value * a = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * result = nullptr;
        if (opcode == "A2_notp") {
            result = builder->CreateNot(a);
        } else {
            llvm::Value * b = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
            if (opcode == "A2_andp") result = builder->CreateAnd(a, b);
            else if (opcode == "A4_andnp") result = builder->CreateAnd(a, builder->CreateNot(b));
            else if (opcode == "A2_orp") result = builder->CreateOr(a, b);
            else result = builder->CreateXor(a, b);
        }
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "A2_vaddw" || opcode == "A2_vsubw") {
        const int dd = decode_reg_d(operand_register(instruction, 0));
        const int ds = decode_reg_d(operand_register(instruction, 1));
        const int dt = decode_reg_d(operand_register(instruction, 2));
        for (int k = 0; k < 2; ++k) {
            llvm::Value * a = read_r(builder, state, ds + k);
            llvm::Value * b = read_r(builder, state, dt + k);
            write_r(state, dd + k, (opcode == "A2_vaddw") ? builder->CreateAdd(a, b) : builder->CreateSub(a, b));
        }
        return true;
    }
    if (opcode == "A2_vcmpwgtu") {
        const int ds = decode_reg_d(operand_register(instruction, 1));
        const int dt = decode_reg_d(operand_register(instruction, 2));
        llvm::Value * c0 = builder->CreateICmpUGT(read_r(builder, state, ds), read_r(builder, state, dt));
        llvm::Value * c1 = builder->CreateICmpUGT(read_r(builder, state, ds + 1), read_r(builder, state, dt + 1));
        llvm::Value * p8 = builder->CreateOr(
            builder->CreateSelect(c0, builder->getInt8(0x0f), builder->getInt8(0x00)),
            builder->CreateSelect(c1, builder->getInt8(0xf0), builder->getInt8(0x00)));
        write_p_i8(builder, state, decode_reg_p(operand_register(instruction, 0)), p8);
        return true;
    }
    if (opcode == "A2_vcmpbeq" || opcode == "A4_vcmpbeq_any") {
        llvm::Value * a = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * b = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        llvm::Value * p8 = builder->getInt8(0);
        for (int i = 0; i < 8; ++i) {
            llvm::Value * byte_a = builder->CreateTrunc(builder->CreateLShr(a, i * 8), int8_type_);
            llvm::Value * byte_b = builder->CreateTrunc(builder->CreateLShr(b, i * 8), int8_type_);
            llvm::Value * equal = builder->CreateICmpEQ(byte_a, byte_b);
            p8 = builder->CreateOr(p8, builder->CreateSelect(equal, builder->getInt8(1u << i), builder->getInt8(0)));
        }
        if (opcode == "A4_vcmpbeq_any") {
            write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)),
                       builder->CreateICmpNE(p8, builder->getInt8(0)));
        } else {
            write_p_i8(builder, state, decode_reg_p(operand_register(instruction, 0)), p8);
        }
        return true;
    }
    if (opcode == "A2_aslh" || opcode == "A2_asrh") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                (opcode == "A2_aslh") ? builder->CreateShl(a, 16) : builder->CreateAShr(a, 16));
        return true;
    }
    if (opcode == "A4_paslht" || opcode == "A4_paslhf" || opcode == "A4_paslhtnew" || opcode == "A4_paslhfnew") {
        const int rd = decode_reg_r(operand_register(instruction, 0));
        const bool is_new = contains(opcode, "new");
        const bool is_false = contains(opcode, "aslhf");
        const int p_index = decode_reg_p(operand_register(instruction, 1));
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        llvm::Value * result = builder->CreateShl(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 2))), 16);
        llvm::Value * old_value = state->new_r[rd] != nullptr ? state->new_r[rd] : read_r(builder, state, rd);
        write_r(state, rd, builder->CreateSelect(condition, result, old_value));
        return true;
    }
    if (starts_with(opcode, "A2_addh_") || starts_with(opcode, "A2_subh_")) {
        const bool is_sub = starts_with(opcode, "A2_subh_");
        const bool is_h16 = contains(opcode, "_h16_");
        const bool is_sat = contains(opcode, "_sat_");
        const bool a_high = is_h16 && (ends_with(opcode, "_hl") || ends_with(opcode, "_hh"));
        const bool b_high = ends_with(opcode, "_lh") || ends_with(opcode, "_hh") ||
                            (!is_h16 && ends_with(opcode, "_hl"));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * a = a_high ? builder->CreateAShr(rt, 16)
                                 : builder->CreateSExt(builder->CreateTrunc(rt, int16_type_), int32_type_);
        llvm::Value * b = b_high ? builder->CreateAShr(rs, 16)
                                 : builder->CreateSExt(builder->CreateTrunc(rs, int16_type_), int32_type_);
        llvm::Value * result = is_sub ? builder->CreateSub(a, b) : builder->CreateAdd(a, b);
        if (is_sat) {
            result = saturate_signed(builder, result, 16, state);
        }
        if (is_h16) {
            result = builder->CreateShl(result, 16);
        } else if (!is_sat) {
            result = builder->CreateSExt(builder->CreateTrunc(result, int16_type_), int32_type_);
        }
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "A4_bitspliti") {
        const int dd = decode_reg_d(operand_register(instruction, 0));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        const uint32_t split_bit = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 31u;
        const uint32_t mask = (split_bit == 0) ? 0u : ((1u << split_bit) - 1u);
        write_r(state, dd, builder->CreateAnd(rs, builder->getInt32(mask)));
        write_r(state, dd + 1, builder->CreateLShr(rs, split_bit));
        return true;
    }
    if (opcode == "S2_mask") {
        const uint32_t width = static_cast<uint32_t>(operand_immediate(instruction, 1));
        const uint32_t offset = static_cast<uint32_t>(operand_immediate(instruction, 2));
        const uint32_t mask = (width >= 32) ? 0xffffffffu : ((width == 0) ? 0u : ((1u << width) - 1u));
        const uint32_t result = (offset >= 32) ? 0u : (mask << offset);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->getInt32(result));
        return true;
    }
    if (opcode == "S6_rol_i_r") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 31u;
        llvm::Value * result = (shift == 0)
                                   ? rs
                                   : builder->CreateOr(builder->CreateShl(rs, shift),
                                                       builder->CreateLShr(rs, 32u - shift));
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S6_rol_i_p") {
        llvm::Value * rss = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 63u;
        llvm::Value * result = (shift == 0)
                                   ? rss
                                   : builder->CreateOr(builder->CreateShl(rss, shift),
                                                       builder->CreateLShr(rss, 64u - shift));
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S4_lsli") {
        llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * shift7 = builder->CreateSExt(builder->CreateTrunc(rt, builder->getIntNTy(7)), int32_type_);
        llvm::Value * is_negative = builder->CreateICmpSLT(shift7, builder->getInt32(0));
        llvm::Value * left_shift = builder->CreateSelect(is_negative, builder->getInt32(0), shift7);
        llvm::Value * right_shift = builder->CreateSelect(
            is_negative, builder->CreateNeg(shift7), builder->getInt32(0));
        llvm::Value * left_value = builder->CreateSelect(
            builder->CreateICmpSGE(left_shift, builder->getInt32(32)),
            builder->getInt32(0), builder->CreateShl(immediate, left_shift));
        llvm::Value * right_value = builder->CreateSelect(
            builder->CreateICmpSGE(right_shift, builder->getInt32(32)),
            builder->getInt32(0), builder->CreateLShr(immediate, right_shift));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateSelect(is_negative, right_value, left_value));
        return true;
    }
    if (opcode == "S2_asl_i_vw" || opcode == "S2_asr_i_vw" || opcode == "S2_lsr_i_vw") {
        const int dd = decode_reg_d(operand_register(instruction, 0));
        const int ds = decode_reg_d(operand_register(instruction, 1));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 31u;
        for (int k = 0; k < 2; ++k) {
            llvm::Value * a = read_r(builder, state, ds + k);
            llvm::Value * result = (opcode == "S2_asl_i_vw")   ? builder->CreateShl(a, shift)
                                   : (opcode == "S2_asr_i_vw") ? builder->CreateAShr(a, shift)
                                                               : builder->CreateLShr(a, shift);
            write_r(state, dd + k, result);
        }
        return true;
    }
    if (opcode == "S2_asl_r_p_or" || opcode == "S2_asl_r_p_and" ||
        opcode == "S2_asl_r_p_acc" || opcode == "S2_asl_r_p_nac") {
        llvm::Value * rx = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * rs = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
        llvm::Value * shift7 = builder->CreateSExt(builder->CreateTrunc(rt, builder->getIntNTy(7)), int64_type_);
        llvm::Value * is_negative = builder->CreateICmpSLT(shift7, builder->getInt64(0));
        llvm::Value * positive = builder->CreateSelect(is_negative, builder->getInt64(0), shift7);
        llvm::Value * negative = builder->CreateSelect(is_negative, builder->CreateNeg(shift7), builder->getInt64(0));
        llvm::Value * left_value = builder->CreateSelect(
            builder->CreateICmpSGE(positive, builder->getInt64(64)),
            builder->getInt64(0), builder->CreateShl(rs, positive));
        llvm::Value * right_value = builder->CreateAShr(
            rs, builder->CreateSelect(builder->CreateICmpSGE(negative, builder->getInt64(63)),
                                      builder->getInt64(63), negative));
        llvm::Value * shifted = builder->CreateSelect(is_negative, right_value, left_value);
        llvm::Value * result = ends_with(opcode, "_or")    ? builder->CreateOr(rx, shifted)
                               : ends_with(opcode, "_and") ? builder->CreateAnd(rx, shifted)
                               : ends_with(opcode, "_acc") ? builder->CreateAdd(rx, shifted)
                                                           : builder->CreateSub(rx, shifted);
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }

    if (opcode == "A2_and" || opcode == "A2_or" || opcode == "A2_xor" || opcode == "A4_andn" || opcode == "A4_orn") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * result = nullptr;
        if (opcode == "A2_and") result = builder->CreateAnd(a, b);
        else if (opcode == "A2_or") result = builder->CreateOr(a, b);
        else if (opcode == "A2_xor") result = builder->CreateXor(a, b);
        else if (opcode == "A4_andn") result = builder->CreateAnd(a, builder->CreateNot(b));
        else result = builder->CreateOr(a, builder->CreateNot(b));
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "A2_andir" || opcode == "A2_orir") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                (opcode == "A2_andir") ? builder->CreateAnd(a, immediate) : builder->CreateOr(a, immediate));
        return true;
    }
    if (opcode == "A2_sxtb" || opcode == "A2_sxth" || opcode == "A2_zxtb" ||
        opcode == "A2_zxth" || opcode == "A2_sxtw") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        if (opcode == "A2_sxtw") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateSExt(a, int64_type_));
            return true;
        }
        llvm::Value * result = nullptr;
        if (opcode == "A2_sxtb") result = builder->CreateSExt(builder->CreateTrunc(a, int8_type_), int32_type_);
        else if (opcode == "A2_sxth") result = builder->CreateSExt(builder->CreateTrunc(a, int16_type_), int32_type_);
        else if (opcode == "A2_zxtb") result = builder->CreateZExt(builder->CreateTrunc(a, int8_type_), int32_type_);
        else result = builder->CreateZExt(builder->CreateTrunc(a, int16_type_), int32_type_);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "A2_swiz") {
        auto * bswap = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::bswap, {int32_type_});
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateCall(bswap, {read_r(builder, state, decode_reg_r(operand_register(instruction, 1)))}));
        return true;
    }
    if (opcode == "A2_sat" || opcode == "A2_satb" || opcode == "A2_sath" ||
        opcode == "A2_satub" || opcode == "A2_satuh") {
        if (opcode == "A2_sat") {
            llvm::Value * a = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateTrunc(saturate_signed(builder, a, 32, state), int32_type_));
        } else {
            llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            if (opcode == "A2_satb") {
                write_r(state, decode_reg_r(operand_register(instruction, 0)), saturate_signed(builder, a, 8, state));
            } else if (opcode == "A2_sath") {
                write_r(state, decode_reg_r(operand_register(instruction, 0)), saturate_signed(builder, a, 16, state));
            } else if (opcode == "A2_satub") {
                write_r(state, decode_reg_r(operand_register(instruction, 0)), saturate_unsigned(builder, a, 8, state));
            } else {
                write_r(state, decode_reg_r(operand_register(instruction, 0)),
                        saturate_unsigned(builder, a, 16, state));
            }
        }
        return true;
    }

    if (starts_with(opcode, "A2_padd") || starts_with(opcode, "A2_psub") ||
        starts_with(opcode, "A2_pand") || starts_with(opcode, "A2_por") || starts_with(opcode, "A2_pxor") ||
        starts_with(opcode, "A4_psxt") || starts_with(opcode, "A4_pzxt")) {
        const bool is_new = contains(opcode, "new");
        const bool is_false = ends_with(opcode, "f") || ends_with(opcode, "fnew");
        const int rd = decode_reg_r(operand_register(instruction, 0));
        const int p_index = decode_reg_p(operand_register(instruction, 1));
        llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index) : read_p_i1(builder, state, p_index);
        if (is_false) condition = builder->CreateNot(condition);
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * result = nullptr;
        if (starts_with(opcode, "A4_psxtb")) {
            result = builder->CreateSExt(builder->CreateTrunc(rs, int8_type_), int32_type_);
        } else if (starts_with(opcode, "A4_psxth")) {
            result = builder->CreateSExt(builder->CreateTrunc(rs, int16_type_), int32_type_);
        } else if (starts_with(opcode, "A4_pzxtb")) {
            result = builder->CreateZExt(builder->CreateTrunc(rs, int8_type_), int32_type_);
        } else if (starts_with(opcode, "A4_pzxth")) {
            result = builder->CreateZExt(builder->CreateTrunc(rs, int16_type_), int32_type_);
        } else if (starts_with(opcode, "A2_paddi")) {
            result = builder->CreateAdd(
                rs, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3))));
        } else {
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
            if (starts_with(opcode, "A2_padd")) result = builder->CreateAdd(rs, rt);
            else if (starts_with(opcode, "A2_psub")) result = builder->CreateSub(rs, rt);
            else if (starts_with(opcode, "A2_pand")) result = builder->CreateAnd(rs, rt);
            else if (starts_with(opcode, "A2_por")) result = builder->CreateOr(rs, rt);
            else result = builder->CreateXor(rs, rt);
        }
        llvm::Value * old_value = state->new_r[rd] != nullptr ? state->new_r[rd] : read_r(builder, state, rd);
        write_r(state, rd, builder->CreateSelect(condition, result, old_value));
        return true;
    }

    if (opcode == "S4_addaddi") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * ru = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateAdd(
                    rs, builder->CreateAdd(
                            ru, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3))))));
        return true;
    }
    if (opcode == "S4_subaddi") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        llvm::Value * ru = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateAdd(rs, builder->CreateSub(immediate, ru)));
        return true;
    }
    if (opcode == "S4_addi_asl_ri" || opcode == "S4_addi_lsr_ri" ||
        opcode == "S4_subi_asl_ri" || opcode == "S4_subi_lsr_ri" ||
        opcode == "S4_andi_asl_ri" || opcode == "S4_andi_lsr_ri" ||
        opcode == "S4_ori_asl_ri" || opcode == "S4_ori_lsr_ri") {
        llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
        llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 3)) & 31u;
        llvm::Value * shifted = contains(opcode, "asl") ? builder->CreateShl(rx, shift)
                                                        : builder->CreateLShr(rx, shift);
        llvm::Value * result = nullptr;
        if (starts_with(opcode, "S4_addi")) result = builder->CreateAdd(immediate, shifted);
        else if (starts_with(opcode, "S4_subi")) result = builder->CreateSub(immediate, shifted);
        else if (starts_with(opcode, "S4_andi")) result = builder->CreateAnd(immediate, shifted);
        else result = builder->CreateOr(immediate, shifted);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S2_addasl_rrri") {
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 3)) & 7u;
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateAdd(rt, builder->CreateShl(rs, shift)));
        return true;
    }
    if (opcode == "S4_or_andix" || opcode == "S4_or_andi" || opcode == "S4_or_ori" ||
        opcode == "S4_and_andix" || opcode == "S4_and_andi" || opcode == "S4_and_ori") {
        if (opcode == "S4_or_andix") {
            llvm::Value * ru = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)));
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateOr(ru, builder->CreateAnd(rx, immediate)));
        } else {
            llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)));
            llvm::Value * inner = contains(opcode, "_ori") ? builder->CreateOr(rs, immediate)
                                                           : builder->CreateAnd(rs, immediate);
            llvm::Value * result = starts_with(opcode, "S4_or") ? builder->CreateOr(rx, inner)
                                                                : builder->CreateAnd(rx, inner);
            write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        }
        return true;
    }
    if (starts_with(opcode, "M4_and_") || starts_with(opcode, "M4_or_") || starts_with(opcode, "M4_xor_")) {
        llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
        llvm::Value * inner = nullptr;
        if (ends_with(opcode, "_andn")) inner = builder->CreateAnd(rs, builder->CreateNot(rt));
        else if (ends_with(opcode, "_and")) inner = builder->CreateAnd(rs, rt);
        else if (ends_with(opcode, "_orn")) inner = builder->CreateOr(rs, builder->CreateNot(rt));
        else if (ends_with(opcode, "_or")) inner = builder->CreateOr(rs, rt);
        else if (ends_with(opcode, "_xacc")) inner = builder->CreateXor(rs, rt);
        else if (ends_with(opcode, "_xor")) inner = builder->CreateXor(rs, rt);
        else return false;
        llvm::Value * result = nullptr;
        if (starts_with(opcode, "M4_and_")) result = builder->CreateAnd(rx, inner);
        else if (starts_with(opcode, "M4_or_")) result = builder->CreateOr(rx, inner);
        else result = builder->CreateXor(rx, inner);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }

    if (opcode == "C2_cmpeq" || opcode == "C2_cmpgt" || opcode == "C2_cmpgtu" ||
        opcode == "C4_cmpneq" || opcode == "C4_cmplte" || opcode == "C4_cmplteu") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * compare = nullptr;
        if (opcode == "C2_cmpeq") compare = builder->CreateICmpEQ(a, b);
        else if (opcode == "C2_cmpgt") compare = builder->CreateICmpSGT(a, b);
        else if (opcode == "C2_cmpgtu") compare = builder->CreateICmpUGT(a, b);
        else if (opcode == "C4_cmpneq") compare = builder->CreateICmpNE(a, b);
        else if (opcode == "C4_cmplte") compare = builder->CreateICmpSLE(a, b);
        else compare = builder->CreateICmpULE(a, b);
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
        return true;
    }
    if (opcode == "C2_cmpeqi" || opcode == "C2_cmpgti" || opcode == "C2_cmpgtui" ||
        opcode == "C4_cmpneqi" || opcode == "C4_cmpltei" || opcode == "C4_cmplteui") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        llvm::Value * compare = nullptr;
        if (opcode == "C2_cmpeqi") compare = builder->CreateICmpEQ(a, b);
        else if (opcode == "C2_cmpgti") compare = builder->CreateICmpSGT(a, b);
        else if (opcode == "C2_cmpgtui") compare = builder->CreateICmpUGT(a, b);
        else if (opcode == "C4_cmpneqi") compare = builder->CreateICmpNE(a, b);
        else if (opcode == "C4_cmpltei") compare = builder->CreateICmpSLE(a, b);
        else compare = builder->CreateICmpULE(a, b);
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
        return true;
    }
    if (opcode == "C2_cmpeqp" || opcode == "C2_cmpgtp" || opcode == "C2_cmpgtup") {
        llvm::Value * a = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * b = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        llvm::Value * compare = (opcode == "C2_cmpeqp")   ? builder->CreateICmpEQ(a, b)
                                : (opcode == "C2_cmpgtp") ? builder->CreateICmpSGT(a, b)
                                                          : builder->CreateICmpUGT(a, b);
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
        return true;
    }
    if (opcode == "C2_bitsset" || opcode == "C2_bitsclr" || opcode == "C2_bitsclri" ||
        opcode == "C4_nbitsclri" || opcode == "C4_nbitsset" || opcode == "C4_nbitsclr") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * mask = ends_with(opcode, "i")
                                 ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)))
                                 : read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * compare = contains(opcode, "bitsset")
                                    ? builder->CreateICmpEQ(builder->CreateAnd(a, mask), mask)
                                    : builder->CreateICmpEQ(builder->CreateAnd(a, mask), builder->getInt32(0));
        if (starts_with(opcode, "C4_n")) compare = builder->CreateNot(compare);
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
        return true;
    }
    if (opcode == "S2_tstbit_i" || opcode == "S2_tstbit_r" || opcode == "S4_ntstbit_i" || opcode == "S4_ntstbit_r") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * bit = ends_with(opcode, "_i")
                                ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)) & 31u)
                                : builder->CreateAnd(
                                      read_r(builder, state, decode_reg_r(operand_register(instruction, 2))),
                                      builder->getInt32(31));
        llvm::Value * compare = builder->CreateICmpNE(
            builder->CreateAnd(builder->CreateLShr(a, bit), builder->getInt32(1)), builder->getInt32(0));
        if (starts_with(opcode, "S4_n")) compare = builder->CreateNot(compare);
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
        return true;
    }
    if (opcode == "C2_and" || opcode == "C2_or" || opcode == "C2_xor" ||
        opcode == "C2_andn" || opcode == "C2_orn" || opcode == "C2_not") {
        llvm::Value * a = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 1)));
        llvm::Value * result = nullptr;
        if (opcode == "C2_not") {
            result = builder->CreateNot(a);
        } else {
            llvm::Value * b = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 2)));
            if (opcode == "C2_and") result = builder->CreateAnd(a, b);
            else if (opcode == "C2_or") result = builder->CreateOr(a, b);
            else if (opcode == "C2_xor") result = builder->CreateXor(a, b);
            else if (opcode == "C2_andn") result = builder->CreateAnd(a, builder->CreateNot(b));
            else result = builder->CreateOr(a, builder->CreateNot(b));
        }
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "C4_and_and" || opcode == "C4_and_andn" || opcode == "C4_and_or" || opcode == "C4_and_orn" ||
        opcode == "C4_or_and" || opcode == "C4_or_andn" || opcode == "C4_or_or" || opcode == "C4_or_orn") {
        llvm::Value * ps = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 1)));
        llvm::Value * pt = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 2)));
        llvm::Value * pu = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 3)));
        if (ends_with(opcode, "n")) pu = builder->CreateNot(pu);
        const bool inner_or = ends_with(opcode, "_or") || ends_with(opcode, "_orn");
        llvm::Value * inner = inner_or ? builder->CreateOr(pt, pu) : builder->CreateAnd(pt, pu);
        llvm::Value * result = starts_with(opcode, "C4_and") ? builder->CreateAnd(ps, inner)
                                                             : builder->CreateOr(ps, inner);
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "C2_any8" || opcode == "C2_all8") {
        llvm::Value * p8 = read_p_i8(builder, state, decode_reg_p(operand_register(instruction, 1)));
        llvm::Value * compare = (opcode == "C2_any8") ? builder->CreateICmpNE(p8, builder->getInt8(0))
                                                      : builder->CreateICmpEQ(p8, builder->getInt8(0xff));
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
        return true;
    }
    if (opcode == "C2_mask") {
        llvm::Value * p8 = read_p_i8(builder, state, decode_reg_p(operand_register(instruction, 1)));
        llvm::Value * result = builder->getInt64(0);
        for (int i = 0; i < 8; ++i) {
            llvm::Value * bit = builder->CreateICmpNE(builder->CreateAnd(p8, builder->getInt8(1u << i)),
                                                      builder->getInt8(0));
            llvm::Value * byte_value = builder->CreateSelect(bit, builder->getInt64(0xff), builder->getInt64(0));
            result = builder->CreateOr(result, builder->CreateShl(byte_value, i * 8));
        }
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }

    if (opcode == "A4_rcmpeq" || opcode == "A4_rcmpneq" || opcode == "A4_rcmpeqi" || opcode == "A4_rcmpneqi") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = ends_with(opcode, "i")
                              ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)))
                              : read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * compare = contains(opcode, "neq") ? builder->CreateICmpNE(a, b) : builder->CreateICmpEQ(a, b);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->CreateZExt(compare, int32_type_));
        return true;
    }
    if (opcode == "A4_cmpbeqi" || opcode == "A4_cmpbgti" || opcode == "A4_cmpbgtui" ||
        opcode == "A4_cmpbeq" || opcode == "A4_cmpbgt" || opcode == "A4_cmpbgtu" ||
        opcode == "A4_cmpheqi" || opcode == "A4_cmphgti" || opcode == "A4_cmphgtui" ||
        opcode == "A4_cmpheq" || opcode == "A4_cmphgt" || opcode == "A4_cmphgtu") {
        const bool is_halfword = starts_with(opcode, "A4_cmph");
        const bool is_immediate = ends_with(opcode, "i");
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = is_immediate
                              ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)))
                              : read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::IntegerType * element_type = is_halfword ? int16_type_ : int8_type_;
        llvm::Value * element_a = builder->CreateTrunc(a, element_type);
        llvm::Value * element_b = builder->CreateTrunc(b, element_type);
        llvm::Value * compare = nullptr;
        if (contains(opcode, "eq")) compare = builder->CreateICmpEQ(element_a, element_b);
        else if (contains(opcode, "gtu")) compare = builder->CreateICmpUGT(element_a, element_b);
        else compare = builder->CreateICmpSGT(element_a, element_b);
        write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
        return true;
    }

    if (opcode == "S2_asl_i_r" || opcode == "S2_lsr_i_r" || opcode == "S2_asr_i_r" ||
        opcode == "S2_asr_i_r_rnd" || opcode == "S2_asl_i_r_sat") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 31u;
        llvm::Value * result = nullptr;
        if (opcode == "S2_asl_i_r") result = builder->CreateShl(rs, shift);
        else if (opcode == "S2_lsr_i_r") result = builder->CreateLShr(rs, shift);
        else if (opcode == "S2_asr_i_r") result = builder->CreateAShr(rs, shift);
        else if (opcode == "S2_asr_i_r_rnd") {
            llvm::Value * value64 = builder->CreateAShr(builder->CreateSExt(rs, int64_type_), shift);
            result = builder->CreateTrunc(
                builder->CreateAShr(builder->CreateAdd(value64, builder->getInt64(1)), 1),
                int32_type_);
        } else {
            llvm::Value * value64 = builder->CreateShl(builder->CreateSExt(rs, int64_type_), shift);
            result = builder->CreateTrunc(saturate_signed(builder, value64, 32, state), int32_type_);
        }
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S2_asl_i_r_acc" || opcode == "S2_asl_i_r_nac" || opcode == "S2_asl_i_r_and" ||
        opcode == "S2_asl_i_r_or" || opcode == "S2_asl_i_r_xacc" ||
        opcode == "S2_lsr_i_r_acc" || opcode == "S2_lsr_i_r_nac" || opcode == "S2_lsr_i_r_and" ||
        opcode == "S2_lsr_i_r_or" || opcode == "S2_lsr_i_r_xacc" ||
        opcode == "S2_asr_i_r_acc" || opcode == "S2_asr_i_r_nac" || opcode == "S2_asr_i_r_and" ||
        opcode == "S2_asr_i_r_or") {
        llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 3)) & 31u;
        llvm::Value * shifted = starts_with(opcode, "S2_asl")   ? builder->CreateShl(rs, shift)
                                : starts_with(opcode, "S2_lsr") ? builder->CreateLShr(rs, shift)
                                                                : builder->CreateAShr(rs, shift);
        llvm::Value * result = nullptr;
        if (ends_with(opcode, "_acc")) result = builder->CreateAdd(rx, shifted);
        else if (ends_with(opcode, "_nac")) result = builder->CreateSub(rx, shifted);
        else if (ends_with(opcode, "_and")) result = builder->CreateAnd(rx, shifted);
        else if (ends_with(opcode, "_or")) result = builder->CreateOr(rx, shifted);
        else result = builder->CreateXor(rx, shifted);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S2_asr_r_r" || opcode == "S2_asr_r_r_sat" || opcode == "S2_asl_r_r" ||
        opcode == "S2_asl_r_r_sat" || opcode == "S2_lsr_r_r") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * result = nullptr;
        if (opcode == "S2_asr_r_r") result = arithmetic_shift_right_i32(builder, rs, rt, false, false, state);
        else if (opcode == "S2_asr_r_r_sat") result = arithmetic_shift_right_i32(builder, rs, rt, false, true, state);
        else if (opcode == "S2_asl_r_r") result = arithmetic_shift_left_i32(builder, rs, rt, false, state);
        else if (opcode == "S2_asl_r_r_sat") result = arithmetic_shift_left_i32(builder, rs, rt, true, state);
        else {
            llvm::Value * shift7 = builder->CreateSExt(builder->CreateTrunc(rt, builder->getIntNTy(7)), int32_type_);
            llvm::Value * is_negative = builder->CreateICmpSLT(shift7, builder->getInt32(0));
            llvm::Value * right_shift = builder->CreateSelect(is_negative, builder->getInt32(0), shift7);
            llvm::Value * left_shift = builder->CreateSelect(
                is_negative, builder->CreateNeg(shift7), builder->getInt32(0));
            llvm::Value * right_value = builder->CreateSelect(
                builder->CreateICmpSGE(right_shift, builder->getInt32(32)),
                builder->getInt32(0), builder->CreateLShr(rs, right_shift));
            llvm::Value * left_value = builder->CreateSelect(
                builder->CreateICmpSGE(left_shift, builder->getInt32(32)),
                builder->getInt32(0), builder->CreateShl(rs, left_shift));
            result = builder->CreateSelect(is_negative, left_value, right_value);
        }
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S2_asl_r_r_acc" || opcode == "S2_asl_r_r_nac" ||
        opcode == "S2_asl_r_r_and" || opcode == "S2_asl_r_r_or" ||
        opcode == "S2_lsr_r_r_acc" || opcode == "S2_lsr_r_r_nac" ||
        opcode == "S2_lsr_r_r_and" || opcode == "S2_lsr_r_r_or" ||
        opcode == "S2_asr_r_r_acc" || opcode == "S2_asr_r_r_nac" ||
        opcode == "S2_asr_r_r_and" || opcode == "S2_asr_r_r_or") {
        llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
        llvm::Value * shifted = nullptr;
        if (starts_with(opcode, "S2_asl")) shifted = arithmetic_shift_left_i32(builder, rs, rt, false);
        else if (starts_with(opcode, "S2_asr")) shifted = arithmetic_shift_right_i32(builder, rs, rt, false, false);
        else {
            llvm::Value * shift7 = builder->CreateSExt(builder->CreateTrunc(rt, builder->getIntNTy(7)), int32_type_);
            llvm::Value * is_negative = builder->CreateICmpSLT(shift7, builder->getInt32(0));
            llvm::Value * right_shift = builder->CreateSelect(is_negative, builder->getInt32(0), shift7);
            llvm::Value * left_shift = builder->CreateSelect(
                is_negative, builder->CreateNeg(shift7), builder->getInt32(0));
            llvm::Value * right_value = builder->CreateSelect(
                builder->CreateICmpSGE(right_shift, builder->getInt32(32)),
                builder->getInt32(0), builder->CreateLShr(rs, right_shift));
            llvm::Value * left_value = builder->CreateSelect(
                builder->CreateICmpSGE(left_shift, builder->getInt32(32)),
                builder->getInt32(0), builder->CreateShl(rs, left_shift));
            shifted = builder->CreateSelect(is_negative, left_value, right_value);
        }
        llvm::Value * result = ends_with(opcode, "_acc")   ? builder->CreateAdd(rx, shifted)
                               : ends_with(opcode, "_nac") ? builder->CreateSub(rx, shifted)
                               : ends_with(opcode, "_and") ? builder->CreateAnd(rx, shifted)
                                                           : builder->CreateOr(rx, shifted);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }

    if (opcode == "S2_asl_i_p" || opcode == "S2_lsr_i_p" || opcode == "S2_asr_i_p" || opcode == "S2_asr_i_p_rnd") {
        llvm::Value * rs = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 63u;
        llvm::Value * result = nullptr;
        if (opcode == "S2_asl_i_p") result = builder->CreateShl(rs, shift);
        else if (opcode == "S2_lsr_i_p") result = builder->CreateLShr(rs, shift);
        else if (opcode == "S2_asr_i_p") result = builder->CreateAShr(rs, shift);
        else {
            llvm::Value * shifted = builder->CreateAShr(rs, shift);
            llvm::Value * round_bit = builder->CreateAnd(shifted, builder->getInt64(1));
            result = builder->CreateAdd(builder->CreateAShr(shifted, 1), round_bit);
        }
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S2_asl_i_p_acc" || opcode == "S2_asl_i_p_nac" || opcode == "S2_asl_i_p_and" ||
        opcode == "S2_asl_i_p_or" || opcode == "S2_asl_i_p_xacc" ||
        opcode == "S2_lsr_i_p_acc" || opcode == "S2_lsr_i_p_nac" || opcode == "S2_lsr_i_p_and" ||
        opcode == "S2_lsr_i_p_or" || opcode == "S2_lsr_i_p_xacc" ||
        opcode == "S2_asr_i_p_acc" || opcode == "S2_asr_i_p_nac" || opcode == "S2_asr_i_p_and" ||
        opcode == "S2_asr_i_p_or") {
        llvm::Value * rx = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * rs = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 3)) & 63u;
        llvm::Value * shifted = starts_with(opcode, "S2_asl")   ? builder->CreateShl(rs, shift)
                                : starts_with(opcode, "S2_lsr") ? builder->CreateLShr(rs, shift)
                                                                : builder->CreateAShr(rs, shift);
        llvm::Value * result = ends_with(opcode, "_acc")   ? builder->CreateAdd(rx, shifted)
                               : ends_with(opcode, "_nac") ? builder->CreateSub(rx, shifted)
                               : ends_with(opcode, "_and") ? builder->CreateAnd(rx, shifted)
                               : ends_with(opcode, "_or")  ? builder->CreateOr(rx, shifted)
                                                           : builder->CreateXor(rx, shifted);
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S2_asl_r_p" || opcode == "S2_lsr_r_p" || opcode == "S2_asr_r_p") {
        llvm::Value * rs = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * shift7 = builder->CreateSExt(builder->CreateTrunc(rt, builder->getIntNTy(7)), int64_type_);
        llvm::Value * is_negative = builder->CreateICmpSLT(shift7, builder->getInt64(0));
        llvm::Value * positive = builder->CreateSelect(is_negative, builder->getInt64(0), shift7);
        llvm::Value * negative = builder->CreateSelect(is_negative, builder->CreateNeg(shift7), builder->getInt64(0));
        llvm::Value * result = nullptr;
        if (opcode == "S2_asl_r_p") {
            llvm::Value * left_value = builder->CreateSelect(
                builder->CreateICmpSGE(positive, builder->getInt64(64)),
                builder->getInt64(0), builder->CreateShl(rs, positive));
            llvm::Value * right_value = builder->CreateAShr(
                rs, builder->CreateSelect(builder->CreateICmpSGE(negative, builder->getInt64(63)),
                                          builder->getInt64(63), negative));
            result = builder->CreateSelect(is_negative, right_value, left_value);
        } else if (opcode == "S2_asr_r_p") {
            llvm::Value * right_value = builder->CreateAShr(
                rs, builder->CreateSelect(builder->CreateICmpSGE(positive, builder->getInt64(63)),
                                          builder->getInt64(63), positive));
            llvm::Value * left_value = builder->CreateSelect(
                builder->CreateICmpSGE(negative, builder->getInt64(64)),
                builder->getInt64(0), builder->CreateShl(rs, negative));
            result = builder->CreateSelect(is_negative, left_value, right_value);
        } else {
            llvm::Value * right_value = builder->CreateSelect(
                builder->CreateICmpSGE(positive, builder->getInt64(64)),
                builder->getInt64(0), builder->CreateLShr(rs, positive));
            llvm::Value * left_value = builder->CreateSelect(
                builder->CreateICmpSGE(negative, builder->getInt64(64)),
                builder->getInt64(0), builder->CreateShl(rs, negative));
            result = builder->CreateSelect(is_negative, left_value, right_value);
        }
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        return true;
    }

    if (opcode == "S2_extractu" || opcode == "S4_extract" || opcode == "S2_extractup" || opcode == "S4_extractp") {
        const bool is_64 = ends_with(opcode, "p");
        const bool is_signed = starts_with(opcode, "S4_");
        const uint32_t width = static_cast<uint32_t>(operand_immediate(instruction, 2));
        const uint32_t offset = static_cast<uint32_t>(operand_immediate(instruction, 3));
        if (!is_64) {
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * result = nullptr;
            if (width == 0 || offset >= 32) {
                result = builder->getInt32(0);
            } else {
                llvm::Value * shifted = builder->CreateLShr(rs, offset);
                if (width >= 32) {
                    result = shifted;
                } else {
                    llvm::Value * aligned = builder->CreateShl(shifted, 32u - width);
                    result = is_signed ? builder->CreateAShr(aligned, 32u - width)
                                       : builder->CreateLShr(aligned, 32u - width);
                }
            }
            write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        } else {
            llvm::Value * rs = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
            llvm::Value * result = nullptr;
            if (width == 0 || offset >= 64) {
                result = builder->getInt64(0);
            } else {
                llvm::Value * shifted = builder->CreateLShr(rs, offset);
                if (width >= 64) {
                    result = shifted;
                } else {
                    llvm::Value * aligned = builder->CreateShl(shifted, 64u - width);
                    result = is_signed ? builder->CreateAShr(aligned, 64u - width)
                                       : builder->CreateLShr(aligned, 64u - width);
                }
            }
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), result);
        }
        return true;
    }
    if (opcode == "S2_insert" || opcode == "S2_insertp") {
        const bool is_64 = (opcode == "S2_insertp");
        const uint32_t width = static_cast<uint32_t>(operand_immediate(instruction, 3));
        const uint32_t offset = static_cast<uint32_t>(operand_immediate(instruction, 4));
        if (!is_64) {
            llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            const uint32_t mask = (width >= 32) ? 0xffffffffu : ((width == 0) ? 0u : ((1u << width) - 1u));
            const uint32_t shifted_mask = (offset >= 32) ? 0u : (mask << offset);
            llvm::Value * inserted = (offset >= 32)
                                         ? builder->getInt32(0)
                                         : builder->CreateShl(builder->CreateAnd(rs, builder->getInt32(mask)), offset);
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateOr(builder->CreateAnd(rx, builder->getInt32(~shifted_mask)), inserted));
        } else {
            llvm::Value * rx = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
            llvm::Value * rs = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
            const uint64_t mask = (width >= 64) ? ~0ull : ((width == 0) ? 0ull : ((1ull << width) - 1ull));
            const uint64_t shifted_mask = (offset >= 64) ? 0ull : (mask << offset);
            llvm::Value * inserted = (offset >= 64)
                                         ? builder->getInt64(0)
                                         : builder->CreateShl(builder->CreateAnd(rs, builder->getInt64(mask)), offset);
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateOr(builder->CreateAnd(rx, builder->getInt64(~shifted_mask)), inserted));
        }
        return true;
    }
    if (opcode == "S2_setbit_i" || opcode == "S2_clrbit_i" || opcode == "S2_togglebit_i" ||
        opcode == "S2_setbit_r" || opcode == "S2_clrbit_r" || opcode == "S2_togglebit_r") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * mask =
            ends_with(opcode, "_i")
                ? builder->getInt32(1u << (static_cast<uint32_t>(operand_immediate(instruction, 2)) & 31u))
                : builder->CreateShl(
                      builder->getInt32(1),
                      builder->CreateAnd(
                          read_r(builder, state, decode_reg_r(operand_register(instruction, 2))),
                          builder->getInt32(31)));
        llvm::Value * result = contains(opcode, "setbit")   ? builder->CreateOr(rs, mask)
                               : contains(opcode, "clrbit") ? builder->CreateAnd(rs, builder->CreateNot(mask))
                                                            : builder->CreateXor(rs, mask);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S2_cl0" || opcode == "S2_cl1" || opcode == "S2_ct0" || opcode == "S2_ct1" || opcode == "S2_clb" ||
        opcode == "S2_cl0p" || opcode == "S2_cl1p" || opcode == "S2_ct0p" ||
        opcode == "S2_ct1p" || opcode == "S2_clbp") {
        const bool is_64 = ends_with(opcode, "p");
        llvm::Type * type = is_64 ? static_cast<llvm::Type *>(int64_type_) : static_cast<llvm::Type *>(int32_type_);
        llvm::Value * value = is_64 ? read_d(builder, state, decode_reg_d(operand_register(instruction, 1)))
                                    : read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        if (starts_with(opcode, "S2_cl1") || starts_with(opcode, "S2_ct1")) value = builder->CreateNot(value);
        llvm::Value * result = nullptr;
        if (starts_with(opcode, "S2_clb")) {
            llvm::Value * is_negative = builder->CreateICmpSLT(value, llvm::ConstantInt::get(type, 0));
            llvm::Value * normalized = builder->CreateSelect(is_negative, builder->CreateNot(value), value);
            auto * ctlz = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::ctlz, {type});
            result = builder->CreateCall(ctlz, {normalized, builder->getInt1(false)});
        } else if (starts_with(opcode, "S2_cl")) {
            auto * ctlz = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::ctlz, {type});
            result = builder->CreateCall(ctlz, {value, builder->getInt1(false)});
        } else {
            auto * cttz = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::cttz, {type});
            result = builder->CreateCall(cttz, {value, builder->getInt1(false)});
        }
        if (is_64) result = builder->CreateTrunc(result, int32_type_);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "S5_popcountp") {
        auto * ctpop = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::ctpop, {int64_type_});
        llvm::Value * count = builder->CreateCall(
            ctpop, {read_d(builder, state, decode_reg_d(operand_register(instruction, 1)))});
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->CreateTrunc(count, int32_type_));
        return true;
    }
    if (opcode == "S2_brev") {
        auto * bitreverse = llvm::Intrinsic::getOrInsertDeclaration(
            module_, llvm::Intrinsic::bitreverse, {int32_type_});
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateCall(bitreverse,
                                    {read_r(builder, state, decode_reg_r(operand_register(instruction, 1)))}));
        return true;
    }
    if (opcode == "S2_tableidxb" || opcode == "S2_tableidxh" || opcode == "S2_tableidxw" || opcode == "S2_tableidxd" ||
        opcode == "S2_tableidxb_goodsyntax" || opcode == "S2_tableidxh_goodsyntax" ||
        opcode == "S2_tableidxw_goodsyntax" || opcode == "S2_tableidxd_goodsyntax") {
        const int shift = (opcode[11] == 'b') ? 0 : (opcode[11] == 'h') ? 1 : (opcode[11] == 'w') ? 2 : 3;
        llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        const uint32_t width = static_cast<uint32_t>(operand_immediate(instruction, 3));
        const int32_t s_immediate = static_cast<int32_t>(operand_immediate(instruction, 4));
        const int32_t offset = ends_with(opcode, "_goodsyntax") ? s_immediate : (s_immediate + shift);
        const uint32_t mask = (width >= 32) ? 0xffffffffu : ((width == 0) ? 0u : ((1u << width) - 1u));
        llvm::Value * shifted = nullptr;
        if (offset >= 0) {
            shifted = (offset >= 32) ? builder->getInt32(0) : builder->CreateLShr(rs, static_cast<uint32_t>(offset));
        } else {
            const int32_t left_shift = -offset;
            shifted = (left_shift >= 32) ? builder->getInt32(0)
                                         : builder->CreateShl(rs, static_cast<uint32_t>(left_shift));
        }
        llvm::Value * field = builder->CreateAnd(shifted, builder->getInt32(mask));
        const uint32_t destination_mask = mask << shift;
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateOr(builder->CreateAnd(rx, builder->getInt32(~destination_mask)),
                                  builder->CreateShl(field, shift)));
        return true;
    }

    if (opcode == "S2_packhl") {
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * high = builder->CreateOr(builder->CreateAnd(rs, builder->getInt32(0xffff0000u)),
                                               builder->CreateLShr(rt, 16));
        llvm::Value * low = builder->CreateOr(builder->CreateShl(rs, 16),
                                              builder->CreateAnd(rt, builder->getInt32(0xffffu)));
        const int dd = decode_reg_d(operand_register(instruction, 0));
        write_r(state, dd, low);
        write_r(state, dd + 1, high);
        return true;
    }
    if (opcode == "S2_vsplatrb") {
        llvm::Value * byte = builder->CreateAnd(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), builder->getInt32(0xff));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateMul(byte, builder->getInt32(0x01010101u)));
        return true;
    }
    if (opcode == "S2_vsplatrh") {
        llvm::Value * halfword = builder->CreateAnd(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), builder->getInt32(0xffff));
        llvm::Value * word = builder->CreateOr(halfword, builder->CreateShl(halfword, 16));
        const int dd = decode_reg_d(operand_register(instruction, 0));
        write_r(state, dd, word);
        write_r(state, dd + 1, word);
        return true;
    }
    if (opcode == "S2_valignib" || opcode == "S2_valignrb") {
        llvm::Value * rtt = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
        llvm::Value * rss = read_d(builder, state, decode_reg_d(operand_register(instruction, 2)));
        llvm::Value * shift =
            (opcode == "S2_valignib")
                ? builder->getInt64((static_cast<uint64_t>(operand_immediate(instruction, 3)) & 7ull) * 8ull)
                : builder->CreateShl(
                      builder->CreateZExt(
                          builder->CreateAnd(read_p_i8(builder, state, decode_reg_p(operand_register(instruction, 3))),
                                             builder->getInt8(7)),
                          int64_type_),
                      3);
        llvm::Value * zero_shift = builder->CreateICmpEQ(shift, builder->getInt64(0));
        llvm::Value * high_shift = builder->CreateSub(builder->getInt64(64), shift);
        llvm::Value * shifted = builder->CreateOr(builder->CreateLShr(rss, shift), builder->CreateShl(rtt, high_shift));
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                builder->CreateSelect(zero_shift, rss, shifted));
        return true;
    }

    if (opcode == "M2_mpyi" || opcode == "M2_mpysmi" || opcode == "M2_mpysi" || opcode == "M2_mpyui" ||
        opcode == "M2_mpysip" || opcode == "M2_mpysin") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = (opcode == "M2_mpyi")
                              ? read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))
                              : builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
        llvm::Value * product = builder->CreateMul(a, b);
        if (opcode == "M2_mpysin") product = builder->CreateNeg(product);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), product);
        return true;
    }
    if (opcode == "M2_acci" || opcode == "M2_accii" || opcode == "M2_nacci" ||
        opcode == "M2_naccii" || opcode == "M2_subacc") {
        llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * rt = instruction.getOperand(3).isReg()
                               ? read_r(builder, state, decode_reg_r(operand_register(instruction, 3)))
                               : builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)));
        llvm::Value * result = nullptr;
        if (opcode == "M2_subacc") result = builder->CreateAdd(rx, builder->CreateSub(rs, rt));
        else if (starts_with(opcode, "M2_acci")) result = builder->CreateAdd(rx, builder->CreateAdd(rs, rt));
        else result = builder->CreateSub(rx, builder->CreateAdd(rs, rt));
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "M2_maci" || opcode == "M2_mnaci" || opcode == "M2_macsip" || opcode == "M2_macsin") {
        llvm::Value * rx = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * b = (opcode == "M2_maci" || opcode == "M2_mnaci")
                              ? read_r(builder, state, decode_reg_r(operand_register(instruction, 3)))
                              : builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)));
        llvm::Value * product = builder->CreateMul(a, b);
        llvm::Value * result = (opcode == "M2_maci" || opcode == "M2_macsip") ? builder->CreateAdd(rx, product)
                                                                              : builder->CreateSub(rx, product);
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "M4_mpyri_addi" || opcode == "M4_mpyrr_addi" || opcode == "M4_mpyri_addr" ||
        opcode == "M4_mpyrr_addr" || opcode == "M4_mpyri_addr_u2") {
        llvm::Value * addend = (opcode == "M4_mpyri_addi" || opcode == "M4_mpyrr_addi")
                                   ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)))
                                   : read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * factor1 = (opcode == "M4_mpyri_addr_u2")
                                    ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)))
                                    : read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * factor2 = (opcode == "M4_mpyri_addi" || opcode == "M4_mpyri_addr")
                                    ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)))
                                    : read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
        write_r(state, decode_reg_r(operand_register(instruction, 0)),
                builder->CreateAdd(addend, builder->CreateMul(factor1, factor2)));
        return true;
    }
    if (opcode == "M2_dpmpyss_s0" || opcode == "M2_dpmpyuu_s0" ||
        opcode == "M2_dpmpyss_acc_s0" || opcode == "M2_dpmpyss_nac_s0" ||
        opcode == "M2_dpmpyuu_acc_s0" || opcode == "M2_dpmpyuu_nac_s0") {
        const bool is_accumulate = contains(opcode, "_acc_") || contains(opcode, "_nac_");
        const bool is_subtract = contains(opcode, "_nac_");
        const bool is_unsigned = contains(opcode, "uu");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1 + offset)));
        llvm::Value * b = read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset)));
        llvm::Value * a64 = is_unsigned ? builder->CreateZExt(a, int64_type_) : builder->CreateSExt(a, int64_type_);
        llvm::Value * b64 = is_unsigned ? builder->CreateZExt(b, int64_type_) : builder->CreateSExt(b, int64_type_);
        llvm::Value * product = builder->CreateMul(a64, b64);
        if (is_accumulate) {
            llvm::Value * accumulator = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
            product = is_subtract ? builder->CreateSub(accumulator, product) : builder->CreateAdd(accumulator, product);
        }
        write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), product);
        return true;
    }
    if (opcode == "M2_mpysu_up" || opcode == "M2_mpy_up" || opcode == "M2_mpyu_up" ||
        opcode == "M2_dpmpyss_rnd_s0" || opcode == "M2_hmmpyh_rs1" || opcode == "M2_hmmpyl_rs1" ||
        opcode == "M2_mpy_up_s1" || opcode == "M2_mpy_up_s1_sat") {
        llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        llvm::Value * b = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        llvm::Value * result = nullptr;
        if (opcode == "M2_mpy_up") {
            result = builder->CreateTrunc(
                builder->CreateAShr(
                    builder->CreateMul(builder->CreateSExt(a, int64_type_), builder->CreateSExt(b, int64_type_)), 32),
                int32_type_);
        } else if (opcode == "M2_mpyu_up") {
            result = builder->CreateTrunc(
                builder->CreateLShr(
                    builder->CreateMul(builder->CreateZExt(a, int64_type_), builder->CreateZExt(b, int64_type_)), 32),
                int32_type_);
        } else if (opcode == "M2_mpysu_up") {
            result = builder->CreateTrunc(
                builder->CreateAShr(
                    builder->CreateMul(builder->CreateSExt(a, int64_type_), builder->CreateZExt(b, int64_type_)), 32),
                int32_type_);
        } else if (opcode == "M2_dpmpyss_rnd_s0") {
            llvm::Value * product = builder->CreateMul(builder->CreateSExt(a, int64_type_),
                                                       builder->CreateSExt(b, int64_type_));
            result = builder->CreateTrunc(
                builder->CreateAShr(builder->CreateAdd(product, builder->getInt64(0x80000000ll)), 32), int32_type_);
        } else if (opcode == "M2_mpy_up_s1" || opcode == "M2_mpy_up_s1_sat") {
            llvm::Value * product = builder->CreateMul(builder->CreateSExt(a, int64_type_),
                                                       builder->CreateSExt(b, int64_type_));
            llvm::Value * shifted = builder->CreateAShr(product, 31);
            if (opcode == "M2_mpy_up_s1_sat") shifted = saturate_signed(builder, shifted, 32, state);
            result = builder->CreateTrunc(shifted, int32_type_);
        } else if (opcode == "M2_hmmpyh_rs1" || opcode == "M2_hmmpyl_rs1") {
            llvm::Value * half_b = (opcode == "M2_hmmpyh_rs1")
                                       ? builder->CreateAShr(b, 16)
                                       : builder->CreateSExt(builder->CreateTrunc(b, int16_type_), int32_type_);
            llvm::Value * product = builder->CreateMul(builder->CreateSExt(a, int64_type_),
                                                       builder->CreateSExt(half_b, int64_type_));
            llvm::Value * shifted = builder->CreateAShr(
                builder->CreateAdd(builder->CreateShl(product, 1), builder->getInt64(0x8000ll)), 16);
            result = builder->CreateTrunc(saturate_signed(builder, shifted, 32, state), int32_type_);
        } else {
            return false;
        }
        write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
        return true;
    }

    if (starts_with(opcode, "L2_load") || starts_with(opcode, "L4_load")) {
        if (opcode == "L2_loadw_locked") {
            llvm::Value * address = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            auto * load_instruction = builder->CreateAlignedLoad(
                int32_type_, guest_pointer(builder, address), llvm::Align(4));
            tag_guest_memory(load_instruction);
            load_instruction->setOrdering(llvm::AtomicOrdering::Acquire);
            write_r(state, decode_reg_r(operand_register(instruction, 0)), load_instruction);
            state->new_locked_value = load_instruction;
            return true;
        }

        const bool is_double = contains(opcode, "loadrd_") || contains(opcode, "loadalign");
        const bool is_word = contains(opcode, "loadri_") || contains(opcode, "loadrw_");
        const bool is_unsigned_half = contains(opcode, "loadruh_");
        const bool is_half = !is_unsigned_half && contains(opcode, "loadrh_");
        const bool is_unsigned_byte = contains(opcode, "loadrub_");
        const bool is_byte = !is_unsigned_byte && contains(opcode, "loadrb_");
        if (!is_double && !is_word && !is_unsigned_half && !is_half && !is_unsigned_byte && !is_byte) return false;

        llvm::Type * memory_type = is_double                      ? static_cast<llvm::Type *>(int64_type_)
                                   : is_word                      ? static_cast<llvm::Type *>(int32_type_)
                                   : (is_half || is_unsigned_half) ? static_cast<llvm::Type *>(int16_type_)
                                                                  : static_cast<llvm::Type *>(int8_type_);
        const bool is_signed = is_half || is_byte;
        const unsigned alignment = is_double ? 8 : is_word ? 4 : (is_half || is_unsigned_half) ? 2 : 1;

        auto emit_load_write = [&](int destination_index, llvm::Value * address, llvm::Value * predicate,
                                   bool is_stack = false) {
            auto load_value = [&]() -> llvm::Value * {
                llvm::Value * value = load_guest(builder, address, memory_type, alignment, is_stack);
                if (is_double || is_word) return value;
                return is_signed ? builder->CreateSExt(value, int32_type_) : builder->CreateZExt(value, int32_type_);
            };
            if (predicate == nullptr) {
                if (is_double) write_d(builder, state, destination_index, load_value());
                else write_r(state, destination_index, load_value());
            } else {
                auto * load_block = llvm::BasicBlock::Create(context_, "pld_t", current_function_);
                auto * continue_block = llvm::BasicBlock::Create(context_, "pld_c", current_function_);
                llvm::BasicBlock * previous_block = builder->GetInsertBlock();
                llvm::Value * old_value =
                    is_double ? read_d(builder, state, destination_index)
                              : (state->new_r[destination_index] != nullptr
                                     ? state->new_r[destination_index]
                                     : read_r(builder, state, destination_index));
                builder->CreateCondBr(predicate, load_block, continue_block);
                builder->SetInsertPoint(load_block);
                llvm::Value * loaded = load_value();
                builder->CreateBr(continue_block);
                builder->SetInsertPoint(continue_block);
                auto * phi = builder->CreatePHI(is_double ? int64_type_ : int32_type_, 2);
                phi->addIncoming(old_value, previous_block);
                phi->addIncoming(loaded, load_block);
                if (is_double) write_d(builder, state, destination_index, phi);
                else write_r(state, destination_index, phi);
            }
        };

        const int destination = is_double ? decode_reg_d(operand_register(instruction, 0))
                                          : decode_reg_r(operand_register(instruction, 0));

        if (ends_with(opcode, "_io")) {
            const int base_register = decode_reg_r(operand_register(instruction, 1));
            const bool is_stack = (base_register == 29 || base_register == 30);
            llvm::Value * base = read_r(builder, state, base_register);
            llvm::Value * address = builder->CreateAdd(
                base, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2))));
            emit_load_write(destination, address, nullptr, is_stack);
            return true;
        }
        if (ends_with(opcode, "_pi")) {
            const int rx = decode_reg_r(operand_register(instruction, 1));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            emit_load_write(destination, base, nullptr);
            write_r(state, rx,
                    builder->CreateAdd(base,
                                       builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)))));
            return true;
        }
        if (ends_with(opcode, "_pr")) {
            const int rx = decode_reg_r(operand_register(instruction, 1));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * modifier = read_control(builder, state, decode_reg_control(operand_register(instruction, 3)));
            emit_load_write(destination, base, nullptr);
            write_r(state, rx, builder->CreateAdd(base, modifier));
            return true;
        }
        if (ends_with(opcode, "gp")) {
            llvm::Value * gp = read_control(builder, state, 11);
            llvm::Value * address = builder->CreateAdd(
                gp, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
            emit_load_write(destination, address, nullptr);
            return true;
        }
        if (ends_with(opcode, "_abs")) {
            llvm::Value * address = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1)));
            emit_load_write(destination, address, nullptr);
            return true;
        }
        if (ends_with(opcode, "_rr")) {
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 3)) & 3u;
            llvm::Value * address = builder->CreateAdd(rs, builder->CreateShl(rt, shift));
            emit_load_write(destination, address, nullptr);
            return true;
        }
        if (ends_with(opcode, "_ur")) {
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 3u;
            llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3)));
            llvm::Value * address = builder->CreateAdd(immediate, builder->CreateShl(rt, shift));
            emit_load_write(destination, address, nullptr);
            return true;
        }
        return false;
    }

    if (starts_with(opcode, "L2_pload") || starts_with(opcode, "L4_pload")) {
        const bool is_double = contains(opcode, "loadrd");
        const bool is_word = contains(opcode, "loadri");
        const bool is_unsigned_half = contains(opcode, "loadruh");
        const bool is_half = !is_unsigned_half && contains(opcode, "loadrh");
        const bool is_unsigned_byte = contains(opcode, "loadrub");
        const bool is_byte = !is_unsigned_byte && contains(opcode, "loadrb");
        if (!is_double && !is_word && !is_unsigned_half && !is_half && !is_unsigned_byte && !is_byte) return false;

        const bool is_new = contains(opcode, "new_");
        const bool is_false = contains(opcode, "f_") || contains(opcode, "fnew_");
        llvm::Type * memory_type = is_double                       ? static_cast<llvm::Type *>(int64_type_)
                                   : is_word                       ? static_cast<llvm::Type *>(int32_type_)
                                   : (is_half || is_unsigned_half) ? static_cast<llvm::Type *>(int16_type_)
                                                                   : static_cast<llvm::Type *>(int8_type_);
        const bool is_signed = is_half || is_byte;
        const unsigned alignment = is_double ? 8 : is_word ? 4 : (is_half || is_unsigned_half) ? 2 : 1;
        const int destination = is_double ? decode_reg_d(operand_register(instruction, 0))
                                          : decode_reg_r(operand_register(instruction, 0));

        auto emit_predicated_load = [&](llvm::Value * condition,
                                        llvm::Value * address,
                                        int post_rx,
                                        llvm::Value * post_value) {
            auto * load_block = llvm::BasicBlock::Create(context_, "pld_t", current_function_);
            auto * continue_block = llvm::BasicBlock::Create(context_, "pld_c", current_function_);
            llvm::BasicBlock * previous_block = builder->GetInsertBlock();
            llvm::Value * old_value =
                is_double ? read_d(builder, state, destination)
                          : (state->new_r[destination] != nullptr
                                 ? state->new_r[destination]
                                 : read_r(builder, state, destination));
            llvm::Value * old_rx = nullptr;
            if (post_rx >= 0) {
                old_rx = state->new_r[post_rx] != nullptr
                             ? state->new_r[post_rx]
                             : read_r(builder, state, post_rx);
            }
            builder->CreateCondBr(condition, load_block, continue_block);
            builder->SetInsertPoint(load_block);
            llvm::Value * loaded = load_guest(builder, address, memory_type, alignment);
            if (!is_double && !is_word) {
                loaded = is_signed ? builder->CreateSExt(loaded, int32_type_)
                                   : builder->CreateZExt(loaded, int32_type_);
            }
            builder->CreateBr(continue_block);
            builder->SetInsertPoint(continue_block);
            auto * phi = builder->CreatePHI(is_double ? int64_type_ : int32_type_, 2);
            phi->addIncoming(old_value, previous_block);
            phi->addIncoming(loaded, load_block);
            if (is_double) write_d(builder, state, destination, phi);
            else write_r(state, destination, phi);
            if (post_rx >= 0) {
                write_r(state, post_rx, builder->CreateSelect(condition, post_value, old_rx));
            }
        };

        if (ends_with(opcode, "_io")) {
            const int p_index = decode_reg_p(operand_register(instruction, 1));
            llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index)
                                             : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            llvm::Value * address = builder->CreateAdd(
                read_r(builder, state, decode_reg_r(operand_register(instruction, 2))),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3))));
            emit_predicated_load(condition, address, -1, nullptr);
            return true;
        }
        if (ends_with(opcode, "_pi")) {
            const int rx = decode_reg_r(operand_register(instruction, 1));
            const int p_index = decode_reg_p(operand_register(instruction, 2));
            llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index)
                                             : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
            llvm::Value * next = builder->CreateAdd(
                base, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 4))));
            emit_predicated_load(condition, base, rx, next);
            return true;
        }
        if (ends_with(opcode, "_rr")) {
            const int p_index = decode_reg_p(operand_register(instruction, 1));
            llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index)
                                             : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
            const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 4)) & 3u;
            emit_predicated_load(condition, builder->CreateAdd(rs, builder->CreateShl(rt, shift)), -1, nullptr);
            return true;
        }
        if (ends_with(opcode, "_abs")) {
            const int p_index = decode_reg_p(operand_register(instruction, 1));
            llvm::Value * condition = is_new ? read_p_new_i1(builder, state, p_index)
                                             : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            emit_predicated_load(
                condition, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2))), -1, nullptr);
            return true;
        }
        return false;
    }

    const bool is_predicated_store_immediate = starts_with(opcode, "S4_storeir") &&
        (contains(opcode, "t_") || contains(opcode, "f_") ||
         contains(opcode, "tnew_") || contains(opcode, "fnew_"));
    if (!is_predicated_store_immediate && (starts_with(opcode, "S2_store") || starts_with(opcode, "S4_store"))) {
        if (opcode == "S2_storew_locked") {
            const int pd = decode_reg_p(operand_register(instruction, 0));
            llvm::Value * address = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * value = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * expected = load_local_control(builder, kControlLocked);
            llvm::Value * pointer = guest_pointer(builder, address);
            auto * cmpxchg = builder->CreateAtomicCmpXchg(
                pointer, expected, value, llvm::MaybeAlign(4),
                llvm::AtomicOrdering::SequentiallyConsistent,
                llvm::AtomicOrdering::SequentiallyConsistent);
            tag_guest_memory(cmpxchg);
            llvm::Value * succeeded = builder->CreateExtractValue(cmpxchg, 1);
            write_p_i1(builder, state, pd, succeeded);
            return true;
        }

        const bool is_double = contains(opcode, "storerd");
        const bool is_word = contains(opcode, "storeri") || contains(opcode, "storeiri");
        const bool is_half = contains(opcode, "storerh") || contains(opcode, "storeirh") || contains(opcode, "storerf");
        const bool is_byte = contains(opcode, "storerb") || contains(opcode, "storeirb");
        const bool is_high_half = contains(opcode, "storerf");
        const bool is_new_value = contains(opcode, "new_");
        const bool is_immediate_value = starts_with(opcode, "S4_storeir");
        if (!is_double && !is_word && !is_half && !is_byte) return false;

        const unsigned alignment = is_double ? 8 : is_word ? 4 : is_half ? 2 : 1;

        auto prepare_value = [&](unsigned operand_index) -> llvm::Value * {
            if (is_immediate_value) {
                const int64_t immediate = operand_immediate(instruction, operand_index);
                if (is_word) return builder->getInt32(static_cast<uint32_t>(immediate));
                if (is_half) return builder->getInt16(static_cast<uint16_t>(immediate));
                return builder->getInt8(static_cast<uint8_t>(immediate));
            }
            if (is_double) return read_d(builder, state, decode_reg_d(operand_register(instruction, operand_index)));
            llvm::Value * reg_value =
                is_new_value ? read_r_new(builder, state, decode_reg_r(operand_register(instruction, operand_index)))
                             : read_r(builder, state, decode_reg_r(operand_register(instruction, operand_index)));
            if (is_word) return reg_value;
            if (is_high_half) return builder->CreateTrunc(builder->CreateLShr(reg_value, 16), int16_type_);
            if (is_half) return builder->CreateTrunc(reg_value, int16_type_);
            return builder->CreateTrunc(reg_value, int8_type_);
        };

        if (ends_with(opcode, "_io")) {
            const int base_register = decode_reg_r(operand_register(instruction, 0));
            const bool is_stack = (base_register == 29 || base_register == 30);
            llvm::Value * address = builder->CreateAdd(
                read_r(builder, state, base_register),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
            store_guest(builder, address, prepare_value(2), alignment, is_stack);
            return true;
        }
        if (ends_with(opcode, "_pi")) {
            const int rx = decode_reg_r(operand_register(instruction, 0));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            store_guest(builder, base, prepare_value(3), alignment);
            write_r(state, rx,
                    builder->CreateAdd(base,
                                       builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)))));
            return true;
        }
        if (ends_with(opcode, "_pr")) {
            const int rx = decode_reg_r(operand_register(instruction, 0));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * modifier = read_control(builder, state, decode_reg_control(operand_register(instruction, 2)));
            store_guest(builder, base, prepare_value(3), alignment);
            write_r(state, rx, builder->CreateAdd(base, modifier));
            return true;
        }
        if (ends_with(opcode, "gp")) {
            llvm::Value * address = builder->CreateAdd(
                read_control(builder, state, 11),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 0))));
            store_guest(builder, address, prepare_value(1), alignment);
            return true;
        }
        if (ends_with(opcode, "_abs")) {
            llvm::Value * address = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 0)));
            store_guest(builder, address, prepare_value(1), alignment);
            return true;
        }
        if (ends_with(opcode, "_rr")) {
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 3u;
            store_guest(builder, builder->CreateAdd(rs, builder->CreateShl(rt, shift)), prepare_value(3), alignment);
            return true;
        }
        if (ends_with(opcode, "_ur")) {
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
            const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 1)) & 3u;
            llvm::Value * immediate = builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2)));
            store_guest(builder, builder->CreateAdd(immediate, builder->CreateShl(rt, shift)),
                        prepare_value(3), alignment);
            return true;
        }
        return false;
    }

    if (is_predicated_store_immediate || starts_with(opcode, "S2_pstore") || starts_with(opcode, "S4_pstore")) {
        const bool is_double = contains(opcode, "storerd");
        const bool is_word = contains(opcode, "storeri") || contains(opcode, "storeiri");
        const bool is_half = contains(opcode, "storerh") || contains(opcode, "storeirh") || contains(opcode, "storerf");
        const bool is_byte = contains(opcode, "storerb") || contains(opcode, "storeirb");
        const bool is_high_half = contains(opcode, "storerf");
        const bool is_value_new = !is_predicated_store_immediate &&
                                  (contains(opcode, "newt") || contains(opcode, "newf"));
        const bool is_predicate_new = contains(opcode, "tnew_") || contains(opcode, "fnew_");
        const bool is_false = contains(opcode, "f_") || contains(opcode, "fnew_");
        const bool is_immediate_value = is_predicated_store_immediate || contains(opcode, "pstoreir");
        if (!is_double && !is_word && !is_half && !is_byte) return false;
        const unsigned alignment = is_double ? 8 : is_word ? 4 : is_half ? 2 : 1;

        auto prepare_value = [&](unsigned operand_index) -> llvm::Value * {
            if (is_immediate_value) {
                const int64_t immediate = operand_immediate(instruction, operand_index);
                if (is_word) return builder->getInt32(static_cast<uint32_t>(immediate));
                if (is_half) return builder->getInt16(static_cast<uint16_t>(immediate));
                return builder->getInt8(static_cast<uint8_t>(immediate));
            }
            if (is_double) return read_d(builder, state, decode_reg_d(operand_register(instruction, operand_index)));
            llvm::Value * reg_value =
                is_value_new ? read_r_new(builder, state, decode_reg_r(operand_register(instruction, operand_index)))
                             : read_r(builder, state, decode_reg_r(operand_register(instruction, operand_index)));
            if (is_word) return reg_value;
            if (is_high_half) return builder->CreateTrunc(builder->CreateLShr(reg_value, 16), int16_type_);
            if (is_half) return builder->CreateTrunc(reg_value, int16_type_);
            return builder->CreateTrunc(reg_value, int8_type_);
        };

        auto emit_predicated_store = [&](llvm::Value * condition,
                                         llvm::Value * address,
                                         llvm::Value * value,
                                         int post_rx,
                                         llvm::Value * post_value) {
            auto * store_block = llvm::BasicBlock::Create(context_, "pst_t", current_function_);
            auto * continue_block = llvm::BasicBlock::Create(context_, "pst_c", current_function_);
            builder->CreateCondBr(condition, store_block, continue_block);
            builder->SetInsertPoint(store_block);
            store_guest(builder, address, value, alignment);
            builder->CreateBr(continue_block);
            builder->SetInsertPoint(continue_block);
            if (post_rx >= 0) {
                llvm::Value * old_rx = state->new_r[post_rx] != nullptr
                                           ? state->new_r[post_rx]
                                           : read_r(builder, state, post_rx);
                write_r(state, post_rx, builder->CreateSelect(condition, post_value, old_rx));
            }
        };

        if (ends_with(opcode, "_io")) {
            const int p_index = decode_reg_p(operand_register(instruction, 0));
            llvm::Value * condition = is_predicate_new ? read_p_new_i1(builder, state, p_index)
                                                       : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            llvm::Value * address = builder->CreateAdd(
                read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2))));
            emit_predicated_store(condition, address, prepare_value(3), -1, nullptr);
            return true;
        }
        if (ends_with(opcode, "_pi")) {
            const int rx = decode_reg_r(operand_register(instruction, 0));
            const int p_index = decode_reg_p(operand_register(instruction, 1));
            llvm::Value * condition = is_predicate_new ? read_p_new_i1(builder, state, p_index)
                                                       : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * next = builder->CreateAdd(
                base, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3))));
            emit_predicated_store(condition, base, prepare_value(4), rx, next);
            return true;
        }
        if (ends_with(opcode, "_rr")) {
            const int p_index = decode_reg_p(operand_register(instruction, 0));
            llvm::Value * condition = is_predicate_new ? read_p_new_i1(builder, state, p_index)
                                                       : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            const uint32_t shift = static_cast<uint32_t>(operand_immediate(instruction, 3)) & 3u;
            emit_predicated_store(
                condition, builder->CreateAdd(rs, builder->CreateShl(rt, shift)), prepare_value(4), -1, nullptr);
            return true;
        }
        if (ends_with(opcode, "_abs")) {
            const int p_index = decode_reg_p(operand_register(instruction, 0));
            llvm::Value * condition = is_predicate_new ? read_p_new_i1(builder, state, p_index)
                                                       : read_p_i1(builder, state, p_index);
            if (is_false) condition = builder->CreateNot(condition);
            emit_predicated_store(
                condition, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))),
                prepare_value(2), -1, nullptr);
            return true;
        }
        return false;
    }

    if (starts_with(opcode, "L4_") && contains(opcode, "_memop")) {
        const bool is_byte = contains(opcode, "memopb");
        const bool is_half = contains(opcode, "memoph");
        llvm::Type * type = is_byte   ? static_cast<llvm::Type *>(int8_type_)
                            : is_half ? static_cast<llvm::Type *>(int16_type_)
                                      : static_cast<llvm::Type *>(int32_type_);
        const unsigned alignment = is_byte ? 1 : is_half ? 2 : 4;
        llvm::Value * address = builder->CreateAdd(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 0))),
            builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1))));
        llvm::Value * current = load_guest(builder, address, type, alignment);
        const bool is_immediate = starts_with(opcode, "L4_i");
        llvm::Value * rhs = is_immediate
                                ? llvm::ConstantInt::get(type, static_cast<uint64_t>(operand_immediate(instruction, 2)))
                                : builder->CreateTruncOrBitCast(
                                      read_r(builder, state, decode_reg_r(operand_register(instruction, 2))), type);
        llvm::Value * updated = nullptr;
        if (contains(opcode, "add_")) {
            updated = builder->CreateAdd(current, rhs);
        } else if (contains(opcode, "sub_")) {
            updated = builder->CreateSub(current, rhs);
        } else if (contains(opcode, "and_")) {
            if (is_immediate) {
                llvm::Value * mask = builder->CreateNot(builder->CreateShl(llvm::ConstantInt::get(type, 1), rhs));
                updated = builder->CreateAnd(current, mask);
            } else {
                updated = builder->CreateAnd(current, rhs);
            }
        } else if (contains(opcode, "or_")) {
            if (is_immediate) {
                llvm::Value * mask = builder->CreateShl(llvm::ConstantInt::get(type, 1), rhs);
                updated = builder->CreateOr(current, mask);
            } else {
                updated = builder->CreateOr(current, rhs);
            }
        } else {
            return false;
        }
        store_guest(builder, address, updated, alignment);
        return true;
    }

    if (starts_with(opcode, "F2_")) {
        auto to_f32 = [&](llvm::Value * bits) { return builder->CreateBitCast(bits, float32_type_); };
        auto to_u32 = [&](llvm::Value * value) { return builder->CreateBitCast(value, int32_type_); };
        auto to_f64 = [&](llvm::Value * bits) { return builder->CreateBitCast(bits, float64_type_); };
        auto to_u64 = [&](llvm::Value * value) { return builder->CreateBitCast(value, int64_type_); };
        auto canonicalize_f32 = [&](llvm::Value * value) {
            llvm::Value * is_nan = builder->CreateFCmpUNO(value, value);
            return builder->CreateSelect(is_nan, builder->getInt32(0xffffffffu), to_u32(value));
        };
        auto canonicalize_f64 = [&](llvm::Value * value) {
            llvm::Value * is_nan = builder->CreateFCmpUNO(value, value);
            return builder->CreateSelect(is_nan, builder->getInt64(0xffffffffffffffffull), to_u64(value));
        };

        if (opcode == "F2_sfadd" || opcode == "F2_sfsub" || opcode == "F2_sfmpy") {
            llvm::Value * a = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            llvm::Value * b = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))));
            llvm::Value * result = (opcode == "F2_sfadd")   ? builder->CreateFAdd(a, b)
                                   : (opcode == "F2_sfsub") ? builder->CreateFSub(a, b)
                                                            : builder->CreateFMul(a, b);
            write_r(state, decode_reg_r(operand_register(instruction, 0)), canonicalize_f32(result));
            return true;
        }
        if (opcode == "F2_sffma" || opcode == "F2_sffms") {
            llvm::Value * accumulator = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            llvm::Value * a = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))));
            llvm::Value * b = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 3))));
            if (opcode == "F2_sffms") a = builder->CreateFNeg(a);
            auto * fma = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::fma, {float32_type_});
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    canonicalize_f32(builder->CreateCall(fma, {a, b, accumulator})));
            return true;
        }
        if (opcode == "F2_sffma_lib" || opcode == "F2_sffms_lib") {
            llvm::Value * accumulator = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * b = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
            llvm::Value * is_subtract = builder->getInt32(opcode == "F2_sffms_lib" ? 1 : 0);
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_sffma_lib_, {accumulator, a, b, is_subtract}));
            return true;
        }
        if (opcode == "F2_sffma_sc") {
            llvm::Value * accumulator = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * a = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * b = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
            llvm::Value * pu = builder->CreateZExt(
                read_p_i8(builder, state, decode_reg_p(operand_register(instruction, 4))), int32_type_);
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_sffma_sc_, {accumulator, a, b, pu}));
            return true;
        }
        if (opcode == "F2_sfrecipa") {
            auto * predicate_output = get_scratch_predicate();
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
            llvm::Value * result = builder->CreateCall(runtime_sfrecipa_, {rs, rt, predicate_output});
            write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
            state->new_p[decode_reg_p(operand_register(instruction, 1))] =
                builder->CreateAlignedLoad(int8_type_, predicate_output, llvm::Align(1));
            return true;
        }
        if (opcode == "F2_sffixupn") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_sffixupn_, {
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))
                    }));
            return true;
        }
        if (opcode == "F2_sffixupd") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_sffixupd_, {
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 2)))
                    }));
            return true;
        }
        if (opcode == "F2_sffixupr") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_sffixupr_, {
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1)))
                    }));
            return true;
        }
        if (opcode == "F2_sfinvsqrta") {
            auto * predicate_output = get_scratch_predicate();
            llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * result = builder->CreateCall(runtime_sfinvsqrta_, {rs, predicate_output});
            write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
            state->new_p[decode_reg_p(operand_register(instruction, 1))] =
                builder->CreateAlignedLoad(int8_type_, predicate_output, llvm::Align(1));
            return true;
        }
        if (opcode == "F2_sfimm_p" || opcode == "F2_sfimm_n") {
            const uint32_t u10 = static_cast<uint32_t>(operand_immediate(instruction, 1)) & 0x3ffu;
            const uint32_t exponent = ((u10 >> 6) & 0xfu) + 121u;
            const uint32_t bits =
                (opcode == "F2_sfimm_n" ? 0x80000000u : 0u) | (exponent << 23) | ((u10 & 0x3fu) << 17);
            write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->getInt32(bits));
            return true;
        }
        if (opcode == "F2_sfmax" || opcode == "F2_sfmin") {
            llvm::Value * a_bits = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * b_bits = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * a = to_f32(a_bits);
            llvm::Value * b = to_f32(b_bits);
            llvm::Value * a_is_nan = builder->CreateFCmpUNO(a, a);
            llvm::Value * b_is_nan = builder->CreateFCmpUNO(b, b);
            llvm::Value * both_nan = builder->CreateAnd(a_is_nan, b_is_nan);
            llvm::Value * equal = builder->CreateFCmpOEQ(a, b);
            llvm::Value * equal_bits = (opcode == "F2_sfmax") ? builder->CreateAnd(a_bits, b_bits)
                                                              : builder->CreateOr(a_bits, b_bits);
            llvm::Value * compare = (opcode == "F2_sfmax") ? builder->CreateFCmpOGT(a, b)
                                                           : builder->CreateFCmpOLT(a, b);
            llvm::Value * ordered = builder->CreateSelect(equal, equal_bits,
                                                          builder->CreateSelect(compare, a_bits, b_bits));
            llvm::Value * non_both = builder->CreateSelect(
                a_is_nan, b_bits, builder->CreateSelect(b_is_nan, a_bits, ordered));
            llvm::Value * result = builder->CreateSelect(both_nan, builder->getInt32(0xffffffffu), non_both);
            write_r(state, decode_reg_r(operand_register(instruction, 0)), result);
            return true;
        }
        if (opcode == "F2_sfcmpeq" || opcode == "F2_sfcmpgt" || opcode == "F2_sfcmpge" || opcode == "F2_sfcmpuo") {
            llvm::Value * a = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            llvm::Value * b = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))));
            llvm::Value * compare = (opcode == "F2_sfcmpeq")   ? builder->CreateFCmpOEQ(a, b)
                                    : (opcode == "F2_sfcmpgt") ? builder->CreateFCmpOGT(a, b)
                                    : (opcode == "F2_sfcmpge") ? builder->CreateFCmpOGE(a, b)
                                                               : builder->CreateFCmpUNO(a, b);
            write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
            return true;
        }
        if (opcode == "F2_sfclass") {
            llvm::Value * bits = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            const uint32_t mask = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 0x1fu;
            llvm::Value * exponent = builder->CreateAnd(builder->CreateLShr(bits, 23), builder->getInt32(0xff));
            llvm::Value * fraction = builder->CreateAnd(bits, builder->getInt32(0x7fffff));
            llvm::Value * is_zero = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt32(0)),
                builder->CreateICmpEQ(fraction, builder->getInt32(0)));
            llvm::Value * is_subnormal = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt32(0)),
                builder->CreateICmpNE(fraction, builder->getInt32(0)));
            llvm::Value * is_infinity = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt32(0xff)),
                builder->CreateICmpEQ(fraction, builder->getInt32(0)));
            llvm::Value * is_nan = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt32(0xff)),
                builder->CreateICmpNE(fraction, builder->getInt32(0)));
            llvm::Value * is_normal = builder->CreateAnd(
                builder->CreateICmpNE(exponent, builder->getInt32(0)),
                builder->CreateICmpNE(exponent, builder->getInt32(0xff)));
            llvm::Value * matched = builder->getInt1(false);
            if ((mask & 1u) != 0) matched = builder->CreateOr(matched, is_zero);
            if ((mask & 2u) != 0) matched = builder->CreateOr(matched, is_normal);
            if ((mask & 4u) != 0) matched = builder->CreateOr(matched, is_subnormal);
            if ((mask & 8u) != 0) matched = builder->CreateOr(matched, is_infinity);
            if ((mask & 16u) != 0) matched = builder->CreateOr(matched, is_nan);
            write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), matched);
            return true;
        }
        if (opcode == "F2_dfadd" || opcode == "F2_dfsub") {
            llvm::Value * a = to_f64(read_d(builder, state, decode_reg_d(operand_register(instruction, 1))));
            llvm::Value * b = to_f64(read_d(builder, state, decode_reg_d(operand_register(instruction, 2))));
            llvm::Value * result = (opcode == "F2_dfadd") ? builder->CreateFAdd(a, b) : builder->CreateFSub(a, b);
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)), canonicalize_f64(result));
            return true;
        }
        if (opcode == "F2_dfmpyfix") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_dfmpyfix_, {
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))),
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 2)))
                    }));
            return true;
        }
        if (opcode == "F2_dfmpyll") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_dfmpyll_, {
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))),
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 2)))
                    }));
            return true;
        }
        if (opcode == "F2_dfmpylh") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_dfmpylh_, {
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))),
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 2))),
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 3)))
                    }));
            return true;
        }
        if (opcode == "F2_dfmpyhh") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateCall(runtime_dfmpyhh_, {
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))),
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 2))),
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 3)))
                    }));
            return true;
        }
        if (opcode == "F2_dfcmpeq" || opcode == "F2_dfcmpgt" || opcode == "F2_dfcmpge" || opcode == "F2_dfcmpuo") {
            llvm::Value * a = to_f64(read_d(builder, state, decode_reg_d(operand_register(instruction, 1))));
            llvm::Value * b = to_f64(read_d(builder, state, decode_reg_d(operand_register(instruction, 2))));
            llvm::Value * compare = (opcode == "F2_dfcmpeq")   ? builder->CreateFCmpOEQ(a, b)
                                    : (opcode == "F2_dfcmpgt") ? builder->CreateFCmpOGT(a, b)
                                    : (opcode == "F2_dfcmpge") ? builder->CreateFCmpOGE(a, b)
                                                               : builder->CreateFCmpUNO(a, b);
            write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), compare);
            return true;
        }
        if (opcode == "F2_dfclass") {
            llvm::Value * bits = read_d(builder, state, decode_reg_d(operand_register(instruction, 1)));
            const uint32_t mask = static_cast<uint32_t>(operand_immediate(instruction, 2)) & 0x1fu;
            llvm::Value * exponent = builder->CreateAnd(builder->CreateLShr(bits, 52), builder->getInt64(0x7ff));
            llvm::Value * fraction = builder->CreateAnd(bits, builder->getInt64(0xfffffffffffffull));
            llvm::Value * is_zero = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt64(0)),
                builder->CreateICmpEQ(fraction, builder->getInt64(0)));
            llvm::Value * is_subnormal = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt64(0)),
                builder->CreateICmpNE(fraction, builder->getInt64(0)));
            llvm::Value * is_infinity = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt64(0x7ff)),
                builder->CreateICmpEQ(fraction, builder->getInt64(0)));
            llvm::Value * is_nan = builder->CreateAnd(
                builder->CreateICmpEQ(exponent, builder->getInt64(0x7ff)),
                builder->CreateICmpNE(fraction, builder->getInt64(0)));
            llvm::Value * is_normal = builder->CreateAnd(
                builder->CreateICmpNE(exponent, builder->getInt64(0)),
                builder->CreateICmpNE(exponent, builder->getInt64(0x7ff)));
            llvm::Value * matched = builder->getInt1(false);
            if ((mask & 1u) != 0) matched = builder->CreateOr(matched, is_zero);
            if ((mask & 2u) != 0) matched = builder->CreateOr(matched, is_normal);
            if ((mask & 4u) != 0) matched = builder->CreateOr(matched, is_subnormal);
            if ((mask & 8u) != 0) matched = builder->CreateOr(matched, is_infinity);
            if ((mask & 16u) != 0) matched = builder->CreateOr(matched, is_nan);
            write_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)), matched);
            return true;
        }
        if (opcode == "F2_conv_w2sf") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    to_u32(builder->CreateSIToFP(
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), float32_type_)));
            return true;
        }
        if (opcode == "F2_conv_uw2sf") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    to_u32(builder->CreateUIToFP(
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), float32_type_)));
            return true;
        }
        if (opcode == "F2_conv_d2sf") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    to_u32(builder->CreateSIToFP(
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))), float32_type_)));
            return true;
        }
        if (opcode == "F2_conv_ud2sf") {
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    to_u32(builder->CreateUIToFP(
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))), float32_type_)));
            return true;
        }
        if (opcode == "F2_conv_w2df") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    to_u64(builder->CreateSIToFP(
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), float64_type_)));
            return true;
        }
        if (opcode == "F2_conv_uw2df") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    to_u64(builder->CreateUIToFP(
                        read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), float64_type_)));
            return true;
        }
        if (opcode == "F2_conv_d2df") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    to_u64(builder->CreateSIToFP(
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))), float64_type_)));
            return true;
        }
        if (opcode == "F2_conv_ud2df") {
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    to_u64(builder->CreateUIToFP(
                        read_d(builder, state, decode_reg_d(operand_register(instruction, 1))), float64_type_)));
            return true;
        }
        if (opcode == "F2_conv_sf2df") {
            llvm::Value * source = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    canonicalize_f64(builder->CreateFPExt(source, float64_type_)));
            return true;
        }
        if (opcode == "F2_conv_df2sf") {
            llvm::Value * source = to_f64(read_d(builder, state, decode_reg_d(operand_register(instruction, 1))));
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    canonicalize_f32(builder->CreateFPTrunc(source, float32_type_)));
            return true;
        }
        if (opcode == "F2_conv_sf2w_chop" || opcode == "F2_conv_sf2w" ||
            opcode == "F2_conv_sf2uw_chop" || opcode == "F2_conv_sf2uw") {
            llvm::Value * value = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            if (!ends_with(opcode, "_chop")) {
                auto * rint = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::rint, {float32_type_});
                value = builder->CreateCall(rint, {value});
            }
            const bool is_unsigned = contains(opcode, "uw");
            auto * fptoi_sat = llvm::Intrinsic::getOrInsertDeclaration(
                module_, is_unsigned ? llvm::Intrinsic::fptoui_sat : llvm::Intrinsic::fptosi_sat,
                {int32_type_, float32_type_});
            llvm::Value * converted = builder->CreateCall(fptoi_sat, {value});
            llvm::Value * is_nan = builder->CreateFCmpUNO(value, value);
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateSelect(is_nan, builder->getInt32(0xffffffffu), converted));
            return true;
        }
        if (opcode == "F2_conv_df2w_chop" || opcode == "F2_conv_df2w" ||
            opcode == "F2_conv_df2uw_chop" || opcode == "F2_conv_df2uw") {
            llvm::Value * value = to_f64(read_d(builder, state, decode_reg_d(operand_register(instruction, 1))));
            if (!ends_with(opcode, "_chop")) {
                auto * rint = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::rint, {float64_type_});
                value = builder->CreateCall(rint, {value});
            }
            const bool is_unsigned = contains(opcode, "uw");
            auto * fptoi_sat = llvm::Intrinsic::getOrInsertDeclaration(
                module_, is_unsigned ? llvm::Intrinsic::fptoui_sat : llvm::Intrinsic::fptosi_sat,
                {int32_type_, float64_type_});
            llvm::Value * converted = builder->CreateCall(fptoi_sat, {value});
            llvm::Value * is_nan = builder->CreateFCmpUNO(value, value);
            write_r(state, decode_reg_r(operand_register(instruction, 0)),
                    builder->CreateSelect(is_nan, builder->getInt32(0xffffffffu), converted));
            return true;
        }
        if (opcode == "F2_conv_sf2d_chop" || opcode == "F2_conv_sf2d" ||
            opcode == "F2_conv_sf2ud_chop" || opcode == "F2_conv_sf2ud") {
            llvm::Value * value = to_f32(read_r(builder, state, decode_reg_r(operand_register(instruction, 1))));
            if (!ends_with(opcode, "_chop")) {
                auto * rint = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::rint, {float32_type_});
                value = builder->CreateCall(rint, {value});
            }
            const bool is_unsigned = contains(opcode, "ud");
            auto * fptoi_sat = llvm::Intrinsic::getOrInsertDeclaration(
                module_, is_unsigned ? llvm::Intrinsic::fptoui_sat : llvm::Intrinsic::fptosi_sat,
                {int64_type_, float32_type_});
            llvm::Value * converted = builder->CreateCall(fptoi_sat, {value});
            llvm::Value * is_nan = builder->CreateFCmpUNO(value, value);
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateSelect(is_nan, builder->getInt64(0xffffffffffffffffull), converted));
            return true;
        }
        if (opcode == "F2_conv_df2d_chop" || opcode == "F2_conv_df2d" ||
            opcode == "F2_conv_df2ud_chop" || opcode == "F2_conv_df2ud") {
            llvm::Value * value = to_f64(read_d(builder, state, decode_reg_d(operand_register(instruction, 1))));
            if (!ends_with(opcode, "_chop")) {
                auto * rint = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::rint, {float64_type_});
                value = builder->CreateCall(rint, {value});
            }
            const bool is_unsigned = contains(opcode, "ud");
            auto * fptoi_sat = llvm::Intrinsic::getOrInsertDeclaration(
                module_, is_unsigned ? llvm::Intrinsic::fptoui_sat : llvm::Intrinsic::fptosi_sat,
                {int64_type_, float64_type_});
            llvm::Value * converted = builder->CreateCall(fptoi_sat, {value});
            llvm::Value * is_nan = builder->CreateFCmpUNO(value, value);
            write_d(builder, state, decode_reg_d(operand_register(instruction, 0)),
                    builder->CreateSelect(is_nan, builder->getInt64(0xffffffffffffffffull), converted));
            return true;
        }
    }

    return false;
}

}
