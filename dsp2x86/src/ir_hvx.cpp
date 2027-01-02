#include "ir_lifter.h"

#include <cstring>
#include <vector>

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

llvm::Value * splat_vector(llvm::IRBuilder<> * builder, llvm::Value * scalar, unsigned count) {
    auto * vector_type = llvm::FixedVectorType::get(scalar->getType(), count);
    llvm::Value * poison = llvm::PoisonValue::get(vector_type);
    llvm::Value * inserted = builder->CreateInsertElement(poison, scalar, builder->getInt32(0));
    std::vector<int> zeros(count, 0);
    return builder->CreateShuffleVector(inserted, poison, zeros);
}

llvm::Value * saturate_vector_signed(llvm::IRBuilder<> * builder, llvm::Value * value, unsigned destination_bits) {
    auto * vector_type = llvm::cast<llvm::FixedVectorType>(value->getType());
    const unsigned count = vector_type->getNumElements();
    llvm::Type * element_type = vector_type->getElementType();
    const int64_t upper = (1ll << (destination_bits - 1)) - 1;
    const int64_t lower = -(1ll << (destination_bits - 1));
    llvm::Value * max_vector = llvm::ConstantVector::getSplat(
        llvm::ElementCount::getFixed(count), llvm::ConstantInt::getSigned(element_type, upper));
    llvm::Value * min_vector = llvm::ConstantVector::getSplat(
        llvm::ElementCount::getFixed(count), llvm::ConstantInt::getSigned(element_type, lower));
    llvm::Value * clamped = builder->CreateSelect(builder->CreateICmpSGT(value, max_vector), max_vector, value);
    return builder->CreateSelect(builder->CreateICmpSLT(clamped, min_vector), min_vector, clamped);
}

llvm::Value * saturate_vector_unsigned(llvm::IRBuilder<> * builder, llvm::Value * value, unsigned destination_bits) {
    auto * vector_type = llvm::cast<llvm::FixedVectorType>(value->getType());
    const unsigned count = vector_type->getNumElements();
    llvm::Type * element_type = vector_type->getElementType();
    const uint64_t upper = (1ull << destination_bits) - 1ull;
    llvm::Value * max_vector = llvm::ConstantVector::getSplat(
        llvm::ElementCount::getFixed(count), llvm::ConstantInt::get(element_type, upper));
    llvm::Value * zero_vector = llvm::Constant::getNullValue(vector_type);
    llvm::Value * clamped = builder->CreateSelect(builder->CreateICmpSLT(value, zero_vector), zero_vector, value);
    return builder->CreateSelect(builder->CreateICmpSGT(clamped, max_vector), max_vector, clamped);
}

std::pair<llvm::Value *, llvm::Value *> emit_shuffle_or_deal_pair(llvm::IRBuilder<> * builder,
                                                                  llvm::Value * high_vector,
                                                                  llvm::Value * low_vector,
                                                                  llvm::Value * rt,
                                                                  bool is_deal) {
    if (const auto * constant_rt = llvm::dyn_cast<llvm::ConstantInt>(rt)) {
        const uint32_t mask_bits = static_cast<uint32_t>(constant_rt->getZExtValue()) & 0x7fu;
        std::vector<int> low_permutation(128);
        std::vector<int> high_permutation(128);
        for (int i = 0; i < 128; ++i) {
            low_permutation[i] = i;
            high_permutation[i] = 128 + i;
        }
        auto apply_stage = [&](int offset) {
            for (int k = 0; k < 128; ++k) {
                if ((k & offset) == 0) {
                    std::swap(high_permutation[k], low_permutation[k + offset]);
                }
            }
        };
        if (!is_deal) {
            for (int offset = 1; offset <= 64; offset <<= 1) {
                if (mask_bits & static_cast<uint32_t>(offset)) apply_stage(offset);
            }
        } else {
            for (int offset = 64; offset >= 1; offset >>= 1) {
                if (mask_bits & static_cast<uint32_t>(offset)) apply_stage(offset);
            }
        }
        return {
            builder->CreateShuffleVector(low_vector, high_vector, low_permutation),
            builder->CreateShuffleVector(low_vector, high_vector, high_permutation)
        };
    }

    llvm::Value * current_low = low_vector;
    llvm::Value * current_high = high_vector;
    const int shuffle_stages[7] = {1, 2, 4, 8, 16, 32, 64};
    const int deal_stages[7] = {64, 32, 16, 8, 4, 2, 1};
    const int * stages = is_deal ? deal_stages : shuffle_stages;
    for (int stage = 0; stage < 7; ++stage) {
        const int offset = stages[stage];
        std::vector<int> low_mask(128);
        std::vector<int> high_mask(128);
        for (int i = 0; i < 128; ++i) {
            low_mask[i] = i;
            high_mask[i] = 128 + i;
        }
        for (int k = 0; k < 128; ++k) {
            if ((k & offset) == 0) {
                std::swap(high_mask[k], low_mask[k + offset]);
            }
        }
        llvm::Value * next_low = builder->CreateShuffleVector(current_low, current_high, low_mask);
        llvm::Value * next_high = builder->CreateShuffleVector(current_low, current_high, high_mask);
        llvm::Value * enabled = builder->CreateICmpNE(
            builder->CreateAnd(rt, builder->getInt32(static_cast<uint32_t>(offset))), builder->getInt32(0));
        current_low = builder->CreateSelect(enabled, next_low, current_low);
        current_high = builder->CreateSelect(enabled, next_high, current_high);
    }
    return {current_low, current_high};
}

}

bool IrLifter::lift_hvx(llvm::IRBuilder<> * builder,
                        PacketState * state,
                        const llvm::MCInst & instruction,
                        const std::string & opcode) {
    auto as_i16 = [&](llvm::Value * value) { return builder->CreateBitCast(value, vec64_i16_type_); };
    auto as_i32 = [&](llvm::Value * value) { return builder->CreateBitCast(value, vec32_i32_type_); };
    auto as_i8 = [&](llvm::Value * value) { return builder->CreateBitCast(value, vec128_i8_type_); };

    if (starts_with(opcode, "V6_vL32b_") || starts_with(opcode, "V6_vL32Ub_")) {
        const bool align_down = !starts_with(opcode, "V6_vL32Ub_");
        const bool is_tmp = contains(opcode, "_tmp_");
        const bool is_cur = contains(opcode, "_cur_");
        const bool is_pred = contains(opcode, "_pred_") || contains(opcode, "_npred_");
        const bool is_npred = contains(opcode, "_npred_");
        const int vd = decode_reg_v(operand_register(instruction, 0));

        auto store_vd = [&](llvm::Value * value) {
            if (is_tmp) write_v_tmp(state, vd, value);
            else if (is_cur) write_v_cur(state, vd, value);
            else write_v(state, vd, value);
        };

        auto emit_load = [&](llvm::Value * address, llvm::Value * condition, int post_rx, llvm::Value * post_value) {
            if (condition == nullptr) {
                store_vd(load_guest_v128(builder, address, align_down));
                if (post_rx >= 0) write_r(state, post_rx, post_value);
            } else {
                auto * load_block = llvm::BasicBlock::Create(context_, "vld_t", current_function_);
                auto * continue_block = llvm::BasicBlock::Create(context_, "vld_c", current_function_);
                llvm::BasicBlock * previous_block = builder->GetInsertBlock();
                llvm::Value * old_value = read_v(builder, state, vd);
                llvm::Value * old_rx = nullptr;
                if (post_rx >= 0) {
                    old_rx = state->new_r[post_rx] != nullptr
                                 ? state->new_r[post_rx]
                                 : read_r(builder, state, post_rx);
                }
                builder->CreateCondBr(condition, load_block, continue_block);
                builder->SetInsertPoint(load_block);
                llvm::Value * loaded_value = load_guest_v128(builder, address, align_down);
                builder->CreateBr(continue_block);
                builder->SetInsertPoint(continue_block);
                auto * phi = builder->CreatePHI(vec128_i8_type_, 2);
                phi->addIncoming(old_value, previous_block);
                phi->addIncoming(loaded_value, load_block);
                store_vd(phi);
                if (post_rx >= 0) write_r(state, post_rx, builder->CreateSelect(condition, post_value, old_rx));
            }
        };

        if (is_pred) {
            if (ends_with(opcode, "_ai")) {
                llvm::Value * condition = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 1)));
                if (is_npred) condition = builder->CreateNot(condition);
                llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
                llvm::Value * address = builder->CreateAdd(
                    base, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3) * 128)));
                emit_load(address, condition, -1, nullptr);
                return true;
            }
            if (ends_with(opcode, "_pi") || ends_with(opcode, "_ppu")) {
                const int rx = decode_reg_r(operand_register(instruction, 1));
                llvm::Value * condition = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 2)));
                if (is_npred) condition = builder->CreateNot(condition);
                llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
                llvm::Value * increment = ends_with(opcode, "_pi")
                                              ? builder->getInt32(
                                                    static_cast<uint32_t>(operand_immediate(instruction, 4) * 128))
                                              : read_control(builder, state,
                                                             decode_reg_control(operand_register(instruction, 4)));
                emit_load(base, condition, rx, builder->CreateAdd(base, increment));
                return true;
            }
            return false;
        }

        if (ends_with(opcode, "_ai") || opcode == "V6_vL32b_ai" || opcode == "V6_vL32Ub_ai") {
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * address = builder->CreateAdd(
                base, builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2) * 128)));
            emit_load(address, nullptr, -1, nullptr);
            return true;
        }
        if (ends_with(opcode, "_pi")) {
            const int rx = decode_reg_r(operand_register(instruction, 1));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            emit_load(base, nullptr, rx,
                      builder->CreateAdd(base,
                                         builder->getInt32(
                                             static_cast<uint32_t>(operand_immediate(instruction, 3) * 128))));
            return true;
        }
        if (ends_with(opcode, "_ppu")) {
            const int rx = decode_reg_r(operand_register(instruction, 1));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
            llvm::Value * modifier = read_control(builder, state, decode_reg_control(operand_register(instruction, 3)));
            emit_load(base, nullptr, rx, builder->CreateAdd(base, modifier));
            return true;
        }
        return false;
    }

    if (starts_with(opcode, "V6_vS32b_") || starts_with(opcode, "V6_vS32Ub_")) {
        const bool align_down = !starts_with(opcode, "V6_vS32Ub_");
        const bool is_new = contains(opcode, "_new_");
        const bool is_qpred = contains(opcode, "_qpred_") || contains(opcode, "_nqpred_");
        const bool is_nqpred = contains(opcode, "_nqpred_");
        const bool is_pred = !is_qpred && (contains(opcode, "_pred_") || contains(opcode, "_npred_"));
        const bool is_npred = contains(opcode, "_npred_");

        auto read_vs = [&](unsigned operand_index) -> std::pair<llvm::Value *, bool> {
            const int v_index = decode_reg_v(operand_register(instruction, operand_index));
            llvm::Value * value = is_new ? read_v_new(builder, state, v_index) : read_v(builder, state, v_index);
            return {value, v_index == 32 && state->vtmp_gather_mask != nullptr};
        };

        auto emit_plain_or_gather_store = [&](llvm::Value * address, llvm::Value * value, bool is_gather) {
            if (is_gather) {
                llvm::Value * effective_address = align_down
                                                      ? builder->CreateAnd(address, builder->getInt32(~127u))
                                                      : address;
                llvm::Value * mask = q_to_mask_i8(builder, state->vtmp_gather_mask);
                auto * masked_store = llvm::Intrinsic::getOrInsertDeclaration(
                    module_, llvm::Intrinsic::masked_store, {vec128_i8_type_, pointer_type_});
                auto * store_call = builder->CreateCall(
                    masked_store,
                    {value, guest_pointer(builder, effective_address),
                     builder->getInt32(align_down ? 128 : 1), mask});
                tag_guest_memory(store_call);
            } else {
                store_guest_v128(builder, address, value, align_down);
            }
        };

        auto emit_qpred_store = [&](llvm::Value * q_value, llvm::Value * address, llvm::Value * value, bool is_gather) {
            llvm::Value * effective_address = align_down
                                                  ? builder->CreateAnd(address, builder->getInt32(~127u))
                                                  : address;
            llvm::Value * mask = q_to_mask_i8(builder, q_value);
            if (is_nqpred) mask = builder->CreateNot(mask);
            if (is_gather) mask = builder->CreateAnd(mask, q_to_mask_i8(builder, state->vtmp_gather_mask));
            auto * masked_store = llvm::Intrinsic::getOrInsertDeclaration(
                module_, llvm::Intrinsic::masked_store, {vec128_i8_type_, pointer_type_});
            auto * store_call = builder->CreateCall(
                masked_store,
                {value, guest_pointer(builder, effective_address),
                 builder->getInt32(align_down ? 128 : 1), mask});
            tag_guest_memory(store_call);
        };

        auto emit_pred_store = [&](llvm::Value * condition,
                                   llvm::Value * address,
                                   llvm::Value * value,
                                   bool is_gather,
                                   int post_rx,
                                   llvm::Value * post_value) {
            auto * store_block = llvm::BasicBlock::Create(context_, "vst_t", current_function_);
            auto * continue_block = llvm::BasicBlock::Create(context_, "vst_c", current_function_);
            builder->CreateCondBr(condition, store_block, continue_block);
            builder->SetInsertPoint(store_block);
            emit_plain_or_gather_store(address, value, is_gather);
            builder->CreateBr(continue_block);
            builder->SetInsertPoint(continue_block);
            if (post_rx >= 0) {
                llvm::Value * old_rx = state->new_r[post_rx] != nullptr
                                           ? state->new_r[post_rx]
                                           : read_r(builder, state, post_rx);
                write_r(state, post_rx, builder->CreateSelect(condition, post_value, old_rx));
            }
        };

        if (is_qpred) {
            if (ends_with(opcode, "_ai")) {
                llvm::Value * q_value = read_q(builder, state, decode_reg_q(operand_register(instruction, 0)));
                llvm::Value * address = builder->CreateAdd(
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                    builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2) * 128)));
                auto [value, is_gather] = read_vs(3);
                emit_qpred_store(q_value, address, value, is_gather);
                return true;
            }
            if (ends_with(opcode, "_pi") || ends_with(opcode, "_ppu")) {
                const int rx = decode_reg_r(operand_register(instruction, 0));
                llvm::Value * q_value = read_q(builder, state, decode_reg_q(operand_register(instruction, 1)));
                llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
                llvm::Value * increment = ends_with(opcode, "_pi")
                                              ? builder->getInt32(
                                                    static_cast<uint32_t>(operand_immediate(instruction, 3) * 128))
                                              : read_control(builder, state,
                                                             decode_reg_control(operand_register(instruction, 3)));
                auto [value, is_gather] = read_vs(4);
                emit_qpred_store(q_value, base, value, is_gather);
                write_r(state, rx, builder->CreateAdd(base, increment));
                return true;
            }
            return false;
        }

        if (is_pred) {
            if (ends_with(opcode, "_ai")) {
                llvm::Value * condition = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 0)));
                if (is_npred) condition = builder->CreateNot(condition);
                llvm::Value * address = builder->CreateAdd(
                    read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                    builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 2) * 128)));
                auto [value, is_gather] = read_vs(3);
                emit_pred_store(condition, address, value, is_gather, -1, nullptr);
                return true;
            }
            if (ends_with(opcode, "_pi") || ends_with(opcode, "_ppu")) {
                const int rx = decode_reg_r(operand_register(instruction, 0));
                llvm::Value * condition = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 1)));
                if (is_npred) condition = builder->CreateNot(condition);
                llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
                llvm::Value * increment = ends_with(opcode, "_pi")
                                              ? builder->getInt32(
                                                    static_cast<uint32_t>(operand_immediate(instruction, 3) * 128))
                                              : read_control(builder, state,
                                                             decode_reg_control(operand_register(instruction, 3)));
                auto [value, is_gather] = read_vs(4);
                emit_pred_store(condition, base, value, is_gather, rx, builder->CreateAdd(base, increment));
                return true;
            }
            return false;
        }

        if (ends_with(opcode, "_ai")) {
            llvm::Value * address = builder->CreateAdd(
                read_r(builder, state, decode_reg_r(operand_register(instruction, 0))),
                builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 1) * 128)));
            auto [value, is_gather] = read_vs(2);
            emit_plain_or_gather_store(address, value, is_gather);
            return true;
        }
        if (ends_with(opcode, "_pi")) {
            const int rx = decode_reg_r(operand_register(instruction, 0));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            auto [value, is_gather] = read_vs(3);
            emit_plain_or_gather_store(base, value, is_gather);
            write_r(state, rx,
                    builder->CreateAdd(base,
                                       builder->getInt32(
                                           static_cast<uint32_t>(operand_immediate(instruction, 2) * 128))));
            return true;
        }
        if (ends_with(opcode, "_ppu")) {
            const int rx = decode_reg_r(operand_register(instruction, 0));
            llvm::Value * base = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
            llvm::Value * modifier = read_control(builder, state, decode_reg_control(operand_register(instruction, 2)));
            auto [value, is_gather] = read_vs(3);
            emit_plain_or_gather_store(base, value, is_gather);
            write_r(state, rx, builder->CreateAdd(base, modifier));
            return true;
        }
        return false;
    }

    if (opcode == "V6_vd0") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)), llvm::Constant::getNullValue(vec128_i8_type_));
        return true;
    }
    if (opcode == "V6_vdd0") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        write_v(state, wd, llvm::Constant::getNullValue(vec128_i8_type_));
        write_v(state, wd + 1, llvm::Constant::getNullValue(vec128_i8_type_));
        return true;
    }
    if (opcode == "V6_vassign") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        return true;
    }
    if (opcode == "V6_vcmov" || opcode == "V6_vncmov") {
        const int vd = decode_reg_v(operand_register(instruction, 0));
        llvm::Value * condition = read_p_i1(builder, state, decode_reg_p(operand_register(instruction, 1)));
        if (opcode == "V6_vncmov") condition = builder->CreateNot(condition);
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * old_value = state->new_v[vd] != nullptr ? state->new_v[vd] : read_v(builder, state, vd);
        write_v(state, vd, builder->CreateSelect(condition, vu, old_value));
        return true;
    }
    if (opcode == "V6_vassignp") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        const int ws = decode_reg_w(operand_register(instruction, 1));
        write_v(state, wd, read_v(builder, state, ws));
        write_v(state, wd + 1, read_v(builder, state, ws + 1));
        return true;
    }
    if (opcode == "V6_vcombine") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * high = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * low = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        write_v(state, wd, low);
        write_v(state, wd + 1, high);
        return true;
    }
    if (opcode == "V6_lvsplatw") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(splat_vector(builder, read_r(builder, state, decode_reg_r(operand_register(instruction, 1))),
                                   32)));
        return true;
    }
    if (opcode == "V6_lvsplath") {
        llvm::Value * halfword = builder->CreateTrunc(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), int16_type_);
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(splat_vector(builder, halfword, 64)));
        return true;
    }
    if (opcode == "V6_lvsplatb") {
        llvm::Value * byte = builder->CreateTrunc(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 1))), int8_type_);
        write_v(state, decode_reg_v(operand_register(instruction, 0)), splat_vector(builder, byte, 128));
        return true;
    }
    if (opcode == "V6_extractw") {
        llvm::Value * vu = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * index = builder->CreateAnd(
            builder->CreateLShr(read_r(builder, state, decode_reg_r(operand_register(instruction, 2))), 2),
            builder->getInt32(31));
        write_r(state, decode_reg_r(operand_register(instruction, 0)), builder->CreateExtractElement(vu, index));
        return true;
    }
    if (opcode == "V6_vinsertwr") {
        llvm::Value * vx = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * rs = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateInsertElement(vx, rs, builder->getInt32(0))));
        return true;
    }

    if (opcode == "V6_vand" || opcode == "V6_vor" || opcode == "V6_vxor") {
        llvm::Value * a = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * b = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * result = (opcode == "V6_vand")  ? builder->CreateAnd(a, b)
                               : (opcode == "V6_vor") ? builder->CreateOr(a, b)
                                                      : builder->CreateXor(a, b);
        write_v(state, decode_reg_v(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "V6_vnot") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                builder->CreateNot(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))));
        return true;
    }
    if (opcode == "V6_vmux") {
        llvm::Value * mask =
            q_to_mask_i8(builder, read_q(builder, state, decode_reg_q(operand_register(instruction, 1))));
        llvm::Value * a = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * b = read_v(builder, state, decode_reg_v(operand_register(instruction, 3)));
        write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateSelect(mask, a, b));
        return true;
    }
    if (opcode == "V6_vswap") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * mask =
            q_to_mask_i8(builder, read_q(builder, state, decode_reg_q(operand_register(instruction, 1))));
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 3)));
        write_v(state, wd, builder->CreateSelect(mask, vu, vv));
        write_v(state, wd + 1, builder->CreateSelect(mask, vv, vu));
        return true;
    }
    if (opcode == "V6_vandqrt" || opcode == "V6_vandqrt_acc") {
        const bool is_accumulate = (opcode == "V6_vandqrt_acc");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * mask = q_to_mask_i8(
            builder, read_q(builder, state, decode_reg_q(operand_register(instruction, 1 + offset))));
        llvm::Value * splat = as_i8(splat_vector(
            builder, read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset))), 32));
        llvm::Value * result = builder->CreateSelect(mask, splat, llvm::Constant::getNullValue(vec128_i8_type_));
        if (is_accumulate) {
            result = builder->CreateOr(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))), result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "V6_vandnqrt" || opcode == "V6_vandnqrt_acc") {
        const bool is_accumulate = (opcode == "V6_vandnqrt_acc");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * mask = builder->CreateNot(
            q_to_mask_i8(builder, read_q(builder, state, decode_reg_q(operand_register(instruction, 1 + offset)))));
        llvm::Value * splat = as_i8(splat_vector(
            builder, read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset))), 32));
        llvm::Value * result = builder->CreateSelect(mask, splat, llvm::Constant::getNullValue(vec128_i8_type_));
        if (is_accumulate) {
            result = builder->CreateOr(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))), result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "V6_vandvrt" || opcode == "V6_vandvrt_acc") {
        const bool is_accumulate = (opcode == "V6_vandvrt_acc");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset)));
        llvm::Value * splat = as_i8(splat_vector(
            builder, read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset))), 32));
        llvm::Value * mask = builder->CreateICmpNE(
            builder->CreateAnd(vu, splat), llvm::Constant::getNullValue(vec128_i8_type_));
        llvm::Value * q_value = mask_i8_to_q(builder, mask);
        if (is_accumulate) {
            q_value = builder->CreateOr(
                read_q(builder, state, decode_reg_q(operand_register(instruction, 1))), q_value);
        }
        write_q(state, decode_reg_q(operand_register(instruction, 0)), q_value);
        return true;
    }
    if (opcode == "V6_pred_and" || opcode == "V6_pred_or" || opcode == "V6_pred_xor" ||
        opcode == "V6_pred_and_n" || opcode == "V6_pred_or_n" || opcode == "V6_pred_not") {
        llvm::Value * a = read_q(builder, state, decode_reg_q(operand_register(instruction, 1)));
        llvm::Value * result = nullptr;
        if (opcode == "V6_pred_not") {
            result = builder->CreateNot(a);
        } else {
            llvm::Value * b = read_q(builder, state, decode_reg_q(operand_register(instruction, 2)));
            if (opcode == "V6_pred_and") result = builder->CreateAnd(a, b);
            else if (opcode == "V6_pred_or") result = builder->CreateOr(a, b);
            else if (opcode == "V6_pred_xor") result = builder->CreateXor(a, b);
            else if (opcode == "V6_pred_and_n") result = builder->CreateAnd(a, builder->CreateNot(b));
            else result = builder->CreateOr(a, builder->CreateNot(b));
        }
        write_q(state, decode_reg_q(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "V6_pred_scalar2" || opcode == "V6_pred_scalar2v2") {
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 1)));
        std::vector<llvm::Constant *> index_constants(128);
        for (int i = 0; i < 128; ++i) index_constants[i] = builder->getInt16(static_cast<uint16_t>(i));
        llvm::Value * index_vector = llvm::ConstantVector::get(index_constants);
        llvm::Value * compare = nullptr;
        if (opcode == "V6_pred_scalar2v2") {
            llvm::Value * last_true = builder->CreateAnd(builder->CreateSub(rt, builder->getInt32(1)),
                                                         builder->getInt32(127));
            llvm::Value * limit_vector = splat_vector(builder, builder->CreateTrunc(last_true, int16_type_), 128);
            compare = builder->CreateICmpULE(index_vector, limit_vector);
        } else {
            llvm::Value * limit = builder->CreateAnd(rt, builder->getInt32(127));
            llvm::Value * limit_vector = splat_vector(builder, builder->CreateTrunc(limit, int16_type_), 128);
            compare = builder->CreateICmpULT(index_vector, limit_vector);
        }
        write_q(state, decode_reg_q(operand_register(instruction, 0)), mask_i8_to_q(builder, compare));
        return true;
    }

    if (starts_with(opcode, "V6_veqb") || starts_with(opcode, "V6_veqh") || starts_with(opcode, "V6_veqw") ||
        starts_with(opcode, "V6_vgtb") || starts_with(opcode, "V6_vgtub") || starts_with(opcode, "V6_vgth") ||
        starts_with(opcode, "V6_vgtuh") || starts_with(opcode, "V6_vgtw") || starts_with(opcode, "V6_vgtuw")) {
        if (opcode != "V6_vgthf" && opcode != "V6_vgtsf") {
            const bool is_and = ends_with(opcode, "_and");
            const bool is_or = ends_with(opcode, "_or");
            const bool is_xor = ends_with(opcode, "_xor");
            const bool is_accumulate = is_and || is_or || is_xor;
            const unsigned offset = is_accumulate ? 1 : 0;
            llvm::Value * va = read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset)));
            llvm::Value * vb = read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset)));
            llvm::Value * q_value = nullptr;
            if (starts_with(opcode, "V6_veqb")) q_value = mask_i8_to_q(builder, builder->CreateICmpEQ(va, vb));
            else if (starts_with(opcode, "V6_vgtb")) q_value = mask_i8_to_q(builder, builder->CreateICmpSGT(va, vb));
            else if (starts_with(opcode, "V6_vgtub")) q_value = mask_i8_to_q(builder, builder->CreateICmpUGT(va, vb));
            else if (starts_with(opcode, "V6_veqh")) {
                q_value = mask_i16_to_q(builder, builder->CreateICmpEQ(as_i16(va), as_i16(vb)));
            } else if (starts_with(opcode, "V6_vgth")) {
                q_value = mask_i16_to_q(builder, builder->CreateICmpSGT(as_i16(va), as_i16(vb)));
            } else if (starts_with(opcode, "V6_vgtuh")) {
                q_value = mask_i16_to_q(builder, builder->CreateICmpUGT(as_i16(va), as_i16(vb)));
            } else if (starts_with(opcode, "V6_veqw")) {
                q_value = mask_i32_to_q(builder, builder->CreateICmpEQ(as_i32(va), as_i32(vb)));
            } else if (starts_with(opcode, "V6_vgtw")) {
                q_value = mask_i32_to_q(builder, builder->CreateICmpSGT(as_i32(va), as_i32(vb)));
            } else {
                q_value = mask_i32_to_q(builder, builder->CreateICmpUGT(as_i32(va), as_i32(vb)));
            }

            if (is_accumulate) {
                llvm::Value * qx = read_q(builder, state, decode_reg_q(operand_register(instruction, 1)));
                if (is_and) q_value = builder->CreateAnd(qx, q_value);
                else if (is_or) q_value = builder->CreateOr(qx, q_value);
                else q_value = builder->CreateXor(qx, q_value);
            }
            write_q(state, decode_reg_q(operand_register(instruction, 0)), q_value);
            return true;
        }
    }

    if (opcode == "V6_vaddb" || opcode == "V6_vsubb" || opcode == "V6_vaddh" || opcode == "V6_vsubh" ||
        opcode == "V6_vaddw" || opcode == "V6_vsubw") {
        llvm::Value * a = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * b = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * result = nullptr;
        if (opcode == "V6_vaddb") result = builder->CreateAdd(a, b);
        else if (opcode == "V6_vsubb") result = builder->CreateSub(a, b);
        else if (opcode == "V6_vaddh") result = as_i8(builder->CreateAdd(as_i16(a), as_i16(b)));
        else if (opcode == "V6_vsubh") result = as_i8(builder->CreateSub(as_i16(a), as_i16(b)));
        else if (opcode == "V6_vaddw") result = as_i8(builder->CreateAdd(as_i32(a), as_i32(b)));
        else result = as_i8(builder->CreateSub(as_i32(a), as_i32(b)));
        write_v(state, decode_reg_v(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "V6_vaddb_dv" || opcode == "V6_vsubb_dv" || opcode == "V6_vaddh_dv" || opcode == "V6_vsubh_dv" ||
        opcode == "V6_vaddw_dv" || opcode == "V6_vsubw_dv") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        const int wu = decode_reg_w(operand_register(instruction, 1));
        const int wv = decode_reg_w(operand_register(instruction, 2));
        for (int half = 0; half < 2; ++half) {
            llvm::Value * a = read_v(builder, state, wu + half);
            llvm::Value * b = read_v(builder, state, wv + half);
            llvm::Value * result = nullptr;
            if (opcode == "V6_vaddb_dv") result = builder->CreateAdd(a, b);
            else if (opcode == "V6_vsubb_dv") result = builder->CreateSub(a, b);
            else if (opcode == "V6_vaddh_dv") result = as_i8(builder->CreateAdd(as_i16(a), as_i16(b)));
            else if (opcode == "V6_vsubh_dv") result = as_i8(builder->CreateSub(as_i16(a), as_i16(b)));
            else if (opcode == "V6_vaddw_dv") result = as_i8(builder->CreateAdd(as_i32(a), as_i32(b)));
            else result = as_i8(builder->CreateSub(as_i32(a), as_i32(b)));
            write_v(state, wd + half, result);
        }
        return true;
    }
    if (opcode == "V6_vaddubh" || opcode == "V6_vaddubh_acc" || opcode == "V6_vsububh" ||
        opcode == "V6_vaddhw" || opcode == "V6_vaddhw_acc" || opcode == "V6_vsubhw" ||
        opcode == "V6_vadduhw" || opcode == "V6_vadduhw_acc" || opcode == "V6_vsubuhw") {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const bool is_sub = starts_with(opcode, "V6_vsub");
        const bool is_byte_to_half = contains(opcode, "ubh");
        const bool is_unsigned = is_byte_to_half || contains(opcode, "uhw");
        const unsigned offset = is_accumulate ? 1 : 0;
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset)));
        if (is_byte_to_half) {
            std::vector<int> even_mask(64);
            std::vector<int> odd_mask(64);
            for (int i = 0; i < 64; ++i) {
                even_mask[i] = 2 * i;
                odd_mask[i] = 2 * i + 1;
            }
            auto widen_half = [&](const std::vector<int> & mask, int half) {
                llvm::Value * a = builder->CreateZExt(builder->CreateShuffleVector(vu, vu, mask), vec64_i16_type_);
                llvm::Value * b = builder->CreateZExt(builder->CreateShuffleVector(vv, vv, mask), vec64_i16_type_);
                llvm::Value * result = is_sub ? builder->CreateSub(a, b) : builder->CreateAdd(a, b);
                if (is_accumulate) {
                    result = builder->CreateAdd(
                        as_i16(read_v(builder, state, decode_reg_w(operand_register(instruction, 1)) + half)), result);
                }
                return as_i8(result);
            };
            write_v(state, wd, widen_half(even_mask, 0));
            write_v(state, wd + 1, widen_half(odd_mask, 1));
        } else {
            llvm::Value * vu16 = as_i16(vu);
            llvm::Value * vv16 = as_i16(vv);
            std::vector<int> even_mask(32);
            std::vector<int> odd_mask(32);
            for (int i = 0; i < 32; ++i) {
                even_mask[i] = 2 * i;
                odd_mask[i] = 2 * i + 1;
            }
            auto widen_half = [&](const std::vector<int> & mask, int half) {
                llvm::Value * ea = builder->CreateShuffleVector(vu16, vu16, mask);
                llvm::Value * eb = builder->CreateShuffleVector(vv16, vv16, mask);
                llvm::Value * a = is_unsigned ? builder->CreateZExt(ea, vec32_i32_type_)
                                              : builder->CreateSExt(ea, vec32_i32_type_);
                llvm::Value * b = is_unsigned ? builder->CreateZExt(eb, vec32_i32_type_)
                                              : builder->CreateSExt(eb, vec32_i32_type_);
                llvm::Value * result = is_sub ? builder->CreateSub(a, b) : builder->CreateAdd(a, b);
                if (is_accumulate) {
                    result = builder->CreateAdd(
                        as_i32(read_v(builder, state, decode_reg_w(operand_register(instruction, 1)) + half)), result);
                }
                return as_i8(result);
            };
            write_v(state, wd, widen_half(even_mask, 0));
            write_v(state, wd + 1, widen_half(odd_mask, 1));
        }
        return true;
    }
    if (opcode == "V6_vaddubsat" || opcode == "V6_vsububsat" || opcode == "V6_vaddbsat" || opcode == "V6_vsubbsat" ||
        opcode == "V6_vaddhsat" || opcode == "V6_vsubhsat" || opcode == "V6_vadduhsat" || opcode == "V6_vsubuhsat" ||
        opcode == "V6_vaddwsat" || opcode == "V6_vsubwsat") {
        llvm::Value * a = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * b = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        const bool is_sub = starts_with(opcode, "V6_vsub");
        const bool is_unsigned = contains(opcode, "ub") || contains(opcode, "uh");
        const llvm::Intrinsic::ID intrinsic_id =
            is_sub ? (is_unsigned ? llvm::Intrinsic::usub_sat : llvm::Intrinsic::ssub_sat)
                   : (is_unsigned ? llvm::Intrinsic::uadd_sat : llvm::Intrinsic::sadd_sat);
        llvm::Type * vector_type = contains(opcode, "wsat")   ? static_cast<llvm::Type *>(vec32_i32_type_)
                                   : contains(opcode, "hsat") ? static_cast<llvm::Type *>(vec64_i16_type_)
                                                              : static_cast<llvm::Type *>(vec128_i8_type_);
        auto * intrinsic = llvm::Intrinsic::getOrInsertDeclaration(module_, intrinsic_id, {vector_type});
        llvm::Value * result = builder->CreateCall(
            intrinsic, {builder->CreateBitCast(a, vector_type), builder->CreateBitCast(b, vector_type)});
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        return true;
    }
    if (opcode == "V6_vmaxb" || opcode == "V6_vminb" || opcode == "V6_vmaxub" || opcode == "V6_vminub" ||
        opcode == "V6_vmaxh" || opcode == "V6_vminh" || opcode == "V6_vmaxuh" || opcode == "V6_vminuh" ||
        opcode == "V6_vmaxw" || opcode == "V6_vminw" || opcode == "V6_vmaxuw" || opcode == "V6_vminuw") {
        llvm::Value * a = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * b = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        const bool is_max = starts_with(opcode, "V6_vmax");
        const bool is_unsigned = contains(opcode, "ub") || contains(opcode, "uh") || contains(opcode, "uw");
        llvm::Type * vector_type = ends_with(opcode, "w")   ? static_cast<llvm::Type *>(vec32_i32_type_)
                                   : ends_with(opcode, "h") ? static_cast<llvm::Type *>(vec64_i16_type_)
                                                            : static_cast<llvm::Type *>(vec128_i8_type_);
        llvm::Value * va = builder->CreateBitCast(a, vector_type);
        llvm::Value * vb = builder->CreateBitCast(b, vector_type);
        llvm::Value * compare = is_max
                                    ? (is_unsigned ? builder->CreateICmpUGT(va, vb) : builder->CreateICmpSGT(va, vb))
                                    : (is_unsigned ? builder->CreateICmpULT(va, vb) : builder->CreateICmpSLT(va, vb));
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(builder->CreateSelect(compare, va, vb)));
        return true;
    }
    if (opcode == "V6_vabsb" || opcode == "V6_vabsh" || opcode == "V6_vabsw" ||
        opcode == "V6_vabsb_sat" || opcode == "V6_vabsh_sat" || opcode == "V6_vabsw_sat") {
        llvm::Value * a = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Type * vector_type = contains(opcode, "absw")   ? static_cast<llvm::Type *>(vec32_i32_type_)
                                   : contains(opcode, "absh") ? static_cast<llvm::Type *>(vec64_i16_type_)
                                                              : static_cast<llvm::Type *>(vec128_i8_type_);
        llvm::Value * va = builder->CreateBitCast(a, vector_type);
        auto * abs_intrinsic = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::abs, {vector_type});
        llvm::Value * result = builder->CreateCall(abs_intrinsic, {va, builder->getInt1(false)});
        if (ends_with(opcode, "_sat")) {
            llvm::Value * is_min = builder->CreateICmpSLT(result, llvm::Constant::getNullValue(vector_type));
            llvm::Value * signed_max =
                contains(opcode, "absw")
                    ? llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt32(0x7fffffff))
                    : contains(opcode, "absh")
                          ? llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(0x7fff))
                          : llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(128), builder->getInt8(0x7f));
            result = builder->CreateSelect(is_min, signed_max, result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        return true;
    }

    if (opcode == "V6_vavgb" || opcode == "V6_vavgub" || opcode == "V6_vavgh" ||
        opcode == "V6_vavguh" || opcode == "V6_vavgw" || opcode == "V6_vavguw") {
        llvm::Value * a = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * b = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        const bool is_unsigned = contains(opcode, "ub") || contains(opcode, "uh") || contains(opcode, "uw");
        llvm::Value * result = nullptr;
        if (contains(opcode, "b")) {
            auto * wide_type = llvm::FixedVectorType::get(int16_type_, 128);
            llvm::Value * wa = is_unsigned ? builder->CreateZExt(a, wide_type) : builder->CreateSExt(a, wide_type);
            llvm::Value * wb = is_unsigned ? builder->CreateZExt(b, wide_type) : builder->CreateSExt(b, wide_type);
            llvm::Value * sum = builder->CreateAdd(wa, wb);
            llvm::Value * one = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(128), builder->getInt16(1));
            result = builder->CreateTrunc(
                is_unsigned ? builder->CreateLShr(sum, one) : builder->CreateAShr(sum, one), vec128_i8_type_);
        } else if (contains(opcode, "h")) {
            auto * wide_type = llvm::FixedVectorType::get(int32_type_, 64);
            llvm::Value * wa = is_unsigned ? builder->CreateZExt(as_i16(a), wide_type)
                                           : builder->CreateSExt(as_i16(a), wide_type);
            llvm::Value * wb = is_unsigned ? builder->CreateZExt(as_i16(b), wide_type)
                                           : builder->CreateSExt(as_i16(b), wide_type);
            llvm::Value * sum = builder->CreateAdd(wa, wb);
            llvm::Value * one = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt32(1));
            result = as_i8(builder->CreateTrunc(
                is_unsigned ? builder->CreateLShr(sum, one) : builder->CreateAShr(sum, one), vec64_i16_type_));
        } else {
            auto * wide_type = llvm::FixedVectorType::get(int64_type_, 32);
            llvm::Value * wa = is_unsigned ? builder->CreateZExt(as_i32(a), wide_type)
                                           : builder->CreateSExt(as_i32(a), wide_type);
            llvm::Value * wb = is_unsigned ? builder->CreateZExt(as_i32(b), wide_type)
                                           : builder->CreateSExt(as_i32(b), wide_type);
            llvm::Value * sum = builder->CreateAdd(wa, wb);
            llvm::Value * one = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt64(1));
            result = as_i8(builder->CreateTrunc(
                is_unsigned ? builder->CreateLShr(sum, one) : builder->CreateAShr(sum, one), vec32_i32_type_));
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), result);
        return true;
    }
    if (opcode == "V6_vcl0w" || opcode == "V6_vcl0h") {
        if (opcode == "V6_vcl0w") {
            auto * ctlz = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::ctlz, {vec32_i32_type_});
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    as_i8(builder->CreateCall(
                        ctlz, {as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))),
                               builder->getInt1(false)})));
        } else {
            auto * ctlz = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::ctlz, {vec64_i16_type_});
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    as_i8(builder->CreateCall(
                        ctlz, {as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))),
                               builder->getInt1(false)})));
        }
        return true;
    }

    if (opcode == "V6_vaddbq" || opcode == "V6_vaddbnq" || opcode == "V6_vaddhq" || opcode == "V6_vaddhnq" ||
        opcode == "V6_vaddwq" || opcode == "V6_vaddwnq") {
        llvm::Value * q_value = read_q(builder, state, decode_reg_q(operand_register(instruction, 1)));
        llvm::Value * va = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * vb = read_v(builder, state, decode_reg_v(operand_register(instruction, 3)));
        llvm::Value * mask = q_to_mask_i8(builder, q_value);
        if (contains(opcode, "nq")) mask = builder->CreateNot(mask);
        llvm::Value * sum = contains(opcode, "addw")   ? as_i8(builder->CreateAdd(as_i32(va), as_i32(vb)))
                            : contains(opcode, "addh") ? as_i8(builder->CreateAdd(as_i16(va), as_i16(vb)))
                                                       : builder->CreateAdd(va, vb);
        write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateSelect(mask, sum, va));
        return true;
    }

    if (opcode == "V6_vaslw" || opcode == "V6_vlsrw" || opcode == "V6_vasrw" ||
        opcode == "V6_vaslh" || opcode == "V6_vlsrh" || opcode == "V6_vasrh" ||
        opcode == "V6_vaslw_acc" || opcode == "V6_vasrw_acc" || opcode == "V6_vaslh_acc" || opcode == "V6_vlsrb") {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const unsigned offset = is_accumulate ? 1 : 0;
        const bool is_halfword = contains(opcode, "lh") || contains(opcode, "rh");
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset)));
        if (opcode == "V6_vlsrb") {
            llvm::Value * shift = splat_vector(
                builder, builder->CreateAnd(builder->CreateTrunc(rt, int8_type_), builder->getInt8(7)), 128);
            write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateLShr(vu, shift));
            return true;
        }
        if (is_halfword) {
            llvm::Value * shift = splat_vector(
                builder, builder->CreateAnd(builder->CreateTrunc(rt, int16_type_), builder->getInt16(15)), 64);
            llvm::Value * v16 = as_i16(vu);
            llvm::Value * result = contains(opcode, "asl")   ? builder->CreateShl(v16, shift)
                                   : contains(opcode, "lsr") ? builder->CreateLShr(v16, shift)
                                                             : builder->CreateAShr(v16, shift);
            if (is_accumulate) {
                result = builder->CreateAdd(
                    as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))), result);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        } else {
            llvm::Value * shift = splat_vector(builder, builder->CreateAnd(rt, builder->getInt32(31)), 32);
            llvm::Value * v32 = as_i32(vu);
            llvm::Value * result = contains(opcode, "asl")   ? builder->CreateShl(v32, shift)
                                   : contains(opcode, "lsr") ? builder->CreateLShr(v32, shift)
                                                             : builder->CreateAShr(v32, shift);
            if (is_accumulate) {
                result = builder->CreateAdd(
                    as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))), result);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        }
        return true;
    }

    if (opcode == "V6_vaslwv" || opcode == "V6_vlsrwv" || opcode == "V6_vasrwv" ||
        opcode == "V6_vaslhv" || opcode == "V6_vlsrhv" || opcode == "V6_vasrhv") {
        const bool is_halfword = contains(opcode, "hv");
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        if (is_halfword) {
            llvm::Value * a = as_i16(vu);
            auto * zero_vector = llvm::Constant::getNullValue(vec64_i16_type_);
            auto * eleven_vector =
                llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(11));
            auto * fifteen_vector =
                llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(15));
            auto * sixteen_vector =
                llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(16));
            llvm::Value * shift5 =
                builder->CreateAShr(builder->CreateShl(as_i16(vv), eleven_vector), eleven_vector);
            llvm::Value * is_negative = builder->CreateICmpSLT(shift5, zero_vector);
            llvm::Value * positive_shift = builder->CreateSelect(is_negative, zero_vector, shift5);
            llvm::Value * negative_shift = builder->CreateSelect(is_negative, builder->CreateNeg(shift5), zero_vector);
            llvm::Value * negative_ge16 = builder->CreateICmpUGE(negative_shift, sixteen_vector);
            llvm::Value * safe_negative_shift = builder->CreateSelect(negative_ge16, fifteen_vector, negative_shift);
            llvm::Value * result = nullptr;
            if (opcode == "V6_vaslhv") {
                llvm::Value * left = builder->CreateShl(a, positive_shift);
                llvm::Value * right = builder->CreateAShr(a, safe_negative_shift);
                result = builder->CreateSelect(is_negative, right, left);
            } else if (opcode == "V6_vlsrhv") {
                llvm::Value * right = builder->CreateLShr(a, positive_shift);
                llvm::Value * left =
                    builder->CreateSelect(negative_ge16, zero_vector, builder->CreateShl(a, safe_negative_shift));
                result = builder->CreateSelect(is_negative, left, right);
            } else {
                llvm::Value * right = builder->CreateAShr(a, positive_shift);
                llvm::Value * left =
                    builder->CreateSelect(negative_ge16, zero_vector, builder->CreateShl(a, safe_negative_shift));
                result = builder->CreateSelect(is_negative, left, right);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        } else {
            llvm::Value * a = as_i32(vu);
            auto * zero_vector = llvm::Constant::getNullValue(vec32_i32_type_);
            auto * twenty_six_vector =
                llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt32(26));
            auto * thirty_one_vector =
                llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt32(31));
            auto * thirty_two_vector =
                llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt32(32));
            llvm::Value * shift6 =
                builder->CreateAShr(builder->CreateShl(as_i32(vv), twenty_six_vector), twenty_six_vector);
            llvm::Value * is_negative = builder->CreateICmpSLT(shift6, zero_vector);
            llvm::Value * positive_shift = builder->CreateSelect(is_negative, zero_vector, shift6);
            llvm::Value * negative_shift = builder->CreateSelect(is_negative, builder->CreateNeg(shift6), zero_vector);
            llvm::Value * negative_ge32 = builder->CreateICmpUGE(negative_shift, thirty_two_vector);
            llvm::Value * safe_negative_shift = builder->CreateSelect(negative_ge32, thirty_one_vector, negative_shift);
            llvm::Value * result = nullptr;
            if (opcode == "V6_vaslwv") {
                llvm::Value * left = builder->CreateShl(a, positive_shift);
                llvm::Value * right = builder->CreateAShr(a, safe_negative_shift);
                result = builder->CreateSelect(is_negative, right, left);
            } else if (opcode == "V6_vlsrwv") {
                llvm::Value * right = builder->CreateLShr(a, positive_shift);
                llvm::Value * left =
                    builder->CreateSelect(negative_ge32, zero_vector, builder->CreateShl(a, safe_negative_shift));
                result = builder->CreateSelect(is_negative, left, right);
            } else {
                llvm::Value * right = builder->CreateAShr(a, positive_shift);
                llvm::Value * left =
                    builder->CreateSelect(negative_ge32, zero_vector, builder->CreateShl(a, safe_negative_shift));
                result = builder->CreateSelect(is_negative, left, right);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        }
        return true;
    }

    if (opcode == "V6_vasrwh" || opcode == "V6_vasrwhsat" ||
        opcode == "V6_vasrwhrndsat" || opcode == "V6_vasrwuhsat") {
        llvm::Value * vu = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * vv = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 2))));
        llvm::Value * shift = builder->CreateAnd(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 3))), builder->getInt32(15));
        llvm::Value * shift_vector = splat_vector(builder, shift, 32);
        auto shift_one = [&](llvm::Value * value) -> llvm::Value * {
            llvm::Value * shifted = nullptr;
            if (opcode == "V6_vasrwhrndsat") {
                llvm::Value * has_shift = builder->CreateICmpNE(shift, builder->getInt32(0));
                llvm::Value * half = builder->CreateSelect(
                    has_shift,
                    builder->CreateShl(builder->getInt32(1), builder->CreateSub(shift, builder->getInt32(1))),
                    builder->getInt32(0));
                auto * v32i64 = llvm::FixedVectorType::get(int64_type_, 32);
                llvm::Value * v64 = builder->CreateSExt(value, v32i64);
                llvm::Value * half64 = splat_vector(builder, builder->CreateZExt(half, int64_type_), 32);
                llvm::Value * shift64 = splat_vector(builder, builder->CreateZExt(shift, int64_type_), 32);
                shifted = saturate_vector_signed(builder, builder->CreateAShr(builder->CreateAdd(v64, half64), shift64),
                                                 16);
                return builder->CreateTrunc(shifted, llvm::FixedVectorType::get(int16_type_, 32));
            }
            shifted = builder->CreateAShr(value, shift_vector);
            if (opcode == "V6_vasrwhsat") shifted = saturate_vector_signed(builder, shifted, 16);
            else if (opcode == "V6_vasrwuhsat") shifted = saturate_vector_unsigned(builder, shifted, 16);
            return builder->CreateTrunc(shifted, llvm::FixedVectorType::get(int16_type_, 32));
        };
        llvm::Value * low = shift_one(vv);
        llvm::Value * high = shift_one(vu);
        std::vector<int> interleave(64);
        for (int i = 0; i < 32; ++i) {
            interleave[2 * i] = i;
            interleave[2 * i + 1] = 32 + i;
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateShuffleVector(low, high, interleave)));
        return true;
    }
    if (opcode == "V6_vasrhubsat" || opcode == "V6_vasrhubrndsat" || opcode == "V6_vasrhbrndsat") {
        llvm::Value * vu = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * vv = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 2))));
        llvm::Value * shift = builder->CreateAnd(
            read_r(builder, state, decode_reg_r(operand_register(instruction, 3))), builder->getInt32(7));
        const bool round = contains(opcode, "rnd");
        const bool is_unsigned = contains(opcode, "ub");
        auto * v64i32 = llvm::FixedVectorType::get(int32_type_, 64);
        auto shift_one = [&](llvm::Value * value) -> llvm::Value * {
            llvm::Value * v32 = builder->CreateSExt(value, v64i32);
            if (round) {
                llvm::Value * has_shift = builder->CreateICmpNE(shift, builder->getInt32(0));
                llvm::Value * half = builder->CreateSelect(
                    has_shift,
                    builder->CreateShl(builder->getInt32(1), builder->CreateSub(shift, builder->getInt32(1))),
                    builder->getInt32(0));
                v32 = builder->CreateAdd(v32, splat_vector(builder, half, 64));
            }
            llvm::Value * shifted = builder->CreateAShr(v32, splat_vector(builder, shift, 64));
            shifted = is_unsigned ? saturate_vector_unsigned(builder, shifted, 8)
                                  : saturate_vector_signed(builder, shifted, 8);
            return builder->CreateTrunc(shifted, llvm::FixedVectorType::get(int8_type_, 64));
        };
        llvm::Value * low = shift_one(vv);
        llvm::Value * high = shift_one(vu);
        std::vector<int> interleave(128);
        for (int i = 0; i < 64; ++i) {
            interleave[2 * i] = i;
            interleave[2 * i + 1] = 64 + i;
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                builder->CreateShuffleVector(low, high, interleave));
        return true;
    }
    if (opcode == "V6_vasrvuhubsat" || opcode == "V6_vasrvuhubrndsat") {
        const int wu = decode_reg_w(operand_register(instruction, 1));
        llvm::Value * v_low = as_i16(read_v(builder, state, wu));
        llvm::Value * v_high = as_i16(read_v(builder, state, wu + 1));
        llvm::Value * shifts = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        const bool round = (opcode == "V6_vasrvuhubrndsat");
        std::vector<int> even_mask(64);
        std::vector<int> odd_mask(64);
        for (int i = 0; i < 64; ++i) {
            even_mask[i] = 2 * i;
            odd_mask[i] = 2 * i + 1;
        }
        auto * v64i32 = llvm::FixedVectorType::get(int32_type_, 64);
        auto * seven_vec = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt32(7));
        auto * zero_vec = llvm::Constant::getNullValue(v64i32);
        auto * one_vec = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt32(1));
        auto shift_half = [&](llvm::Value * half_u16, const std::vector<int> & shift_mask) -> llvm::Value * {
            llvm::Value * sh_bytes = builder->CreateShuffleVector(shifts, shifts, shift_mask);
            llvm::Value * sh32 = builder->CreateAnd(builder->CreateZExt(sh_bytes, v64i32), seven_vec);
            llvm::Value * v32 = builder->CreateZExt(half_u16, v64i32);
            if (round) {
                llvm::Value * has_shift = builder->CreateICmpNE(sh32, zero_vec);
                llvm::Value * safe_sub = builder->CreateSelect(has_shift, builder->CreateSub(sh32, one_vec), zero_vec);
                llvm::Value * half = builder->CreateSelect(has_shift, builder->CreateShl(one_vec, safe_sub), zero_vec);
                v32 = builder->CreateAdd(v32, half);
            }
            llvm::Value * shifted = builder->CreateLShr(v32, sh32);
            shifted = saturate_vector_unsigned(builder, shifted, 8);
            return builder->CreateTrunc(shifted, llvm::FixedVectorType::get(int8_type_, 64));
        };
        llvm::Value * low = shift_half(v_low, even_mask);
        llvm::Value * high = shift_half(v_high, odd_mask);
        std::vector<int> interleave(128);
        for (int i = 0; i < 64; ++i) {
            interleave[2 * i] = i;
            interleave[2 * i + 1] = 64 + i;
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                builder->CreateShuffleVector(low, high, interleave));
        return true;
    }

    if (opcode == "V6_vsathub" || opcode == "V6_vsatwh" || opcode == "V6_vsatuwuh" ||
        opcode == "V6_vroundwh" || opcode == "V6_vroundwuh" ||
        opcode == "V6_vroundhb" || opcode == "V6_vroundhub") {
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        if (opcode == "V6_vsathub" || opcode == "V6_vroundhb" || opcode == "V6_vroundhub") {
            auto * v64i32 = llvm::FixedVectorType::get(int32_type_, 64);
            auto convert = [&](llvm::Value * value) {
                llvm::Value * extended = builder->CreateSExt(as_i16(value), v64i32);
                if (starts_with(opcode, "V6_vround")) {
                    extended = builder->CreateAShr(
                        builder->CreateAdd(extended, splat_vector(builder, builder->getInt32(128), 64)),
                        splat_vector(builder, builder->getInt32(8), 64));
                }
                extended = contains(opcode, "ub") ? saturate_vector_unsigned(builder, extended, 8)
                                                  : saturate_vector_signed(builder, extended, 8);
                return builder->CreateTrunc(extended, llvm::FixedVectorType::get(int8_type_, 64));
            };
            llvm::Value * low = convert(vv);
            llvm::Value * high = convert(vu);
            std::vector<int> interleave(128);
            for (int i = 0; i < 64; ++i) {
                interleave[2 * i] = i;
                interleave[2 * i + 1] = 64 + i;
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    builder->CreateShuffleVector(low, high, interleave));
        } else {
            auto * v32i64 = llvm::FixedVectorType::get(int64_type_, 32);
            auto convert = [&](llvm::Value * value) {
                llvm::Value * extended = (opcode == "V6_vsatuwuh")
                                             ? builder->CreateZExt(as_i32(value), v32i64)
                                             : builder->CreateSExt(as_i32(value), v32i64);
                if (starts_with(opcode, "V6_vround")) {
                    extended = builder->CreateAShr(
                        builder->CreateAdd(extended, splat_vector(builder, builder->getInt64(0x8000), 32)),
                        splat_vector(builder, builder->getInt64(16), 32));
                }
                extended = contains(opcode, "uh") ? saturate_vector_unsigned(builder, extended, 16)
                                                  : saturate_vector_signed(builder, extended, 16);
                return builder->CreateTrunc(extended, llvm::FixedVectorType::get(int16_type_, 32));
            };
            llvm::Value * low = convert(vv);
            llvm::Value * high = convert(vu);
            std::vector<int> interleave(64);
            for (int i = 0; i < 32; ++i) {
                interleave[2 * i] = i;
                interleave[2 * i + 1] = 32 + i;
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    as_i8(builder->CreateShuffleVector(low, high, interleave)));
        }
        return true;
    }

    if (opcode == "V6_vpackwh_sat" || opcode == "V6_vpackhub_sat" || opcode == "V6_vpackhb_sat") {
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        if (opcode == "V6_vpackwh_sat") {
            llvm::Value * low = builder->CreateTrunc(
                saturate_vector_signed(builder, as_i32(vv), 16), llvm::FixedVectorType::get(int16_type_, 32));
            llvm::Value * high = builder->CreateTrunc(
                saturate_vector_signed(builder, as_i32(vu), 16), llvm::FixedVectorType::get(int16_type_, 32));
            std::vector<int> concat(64);
            for (int i = 0; i < 64; ++i) concat[i] = i;
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    as_i8(builder->CreateShuffleVector(low, high, concat)));
        } else {
            const bool is_unsigned = (opcode == "V6_vpackhub_sat");
            auto convert = [&](llvm::Value * value) {
                llvm::Value * saturated = is_unsigned ? saturate_vector_unsigned(builder, as_i16(value), 8)
                                                      : saturate_vector_signed(builder, as_i16(value), 8);
                return builder->CreateTrunc(saturated, llvm::FixedVectorType::get(int8_type_, 64));
            };
            llvm::Value * low = convert(vv);
            llvm::Value * high = convert(vu);
            std::vector<int> concat(128);
            for (int i = 0; i < 128; ++i) concat[i] = i;
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    builder->CreateShuffleVector(low, high, concat));
        }
        return true;
    }

    if (opcode == "V6_vpackeb" || opcode == "V6_vpackob" || opcode == "V6_vpackeh" || opcode == "V6_vpackoh") {
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        const bool odd = (opcode == "V6_vpackob" || opcode == "V6_vpackoh");
        if (ends_with(opcode, "b")) {
            std::vector<int> mask(128);
            for (int i = 0; i < 64; ++i) {
                mask[i] = 2 * i + (odd ? 1 : 0);
                mask[64 + i] = 128 + 2 * i + (odd ? 1 : 0);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateShuffleVector(vv, vu, mask));
        } else {
            std::vector<int> mask(64);
            for (int i = 0; i < 32; ++i) {
                mask[i] = 2 * i + (odd ? 1 : 0);
                mask[32 + i] = 64 + 2 * i + (odd ? 1 : 0);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    as_i8(builder->CreateShuffleVector(as_i16(vv), as_i16(vu), mask)));
        }
        return true;
    }

    if (opcode == "V6_vunpackb" || opcode == "V6_vunpackub" || opcode == "V6_vunpackh" || opcode == "V6_vunpackuh" ||
        opcode == "V6_vsb" || opcode == "V6_vzb" || opcode == "V6_vsh" || opcode == "V6_vzh") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        const bool is_unsigned = contains(opcode, "u") || contains(opcode, "z");
        const bool is_halfword = ends_with(opcode, "h");
        const bool is_interleaved = starts_with(opcode, "V6_vs") || starts_with(opcode, "V6_vz");
        if (!is_halfword) {
            std::vector<int> low_mask(64);
            std::vector<int> high_mask(64);
            for (int i = 0; i < 64; ++i) {
                low_mask[i] = is_interleaved ? (2 * i) : i;
                high_mask[i] = is_interleaved ? (2 * i + 1) : (64 + i);
            }
            llvm::Value * low_bytes = builder->CreateShuffleVector(vu, vu, low_mask);
            llvm::Value * high_bytes = builder->CreateShuffleVector(vu, vu, high_mask);
            write_v(state, wd, as_i8(is_unsigned ? builder->CreateZExt(low_bytes, vec64_i16_type_)
                                                 : builder->CreateSExt(low_bytes, vec64_i16_type_)));
            write_v(state, wd + 1, as_i8(is_unsigned ? builder->CreateZExt(high_bytes, vec64_i16_type_)
                                                     : builder->CreateSExt(high_bytes, vec64_i16_type_)));
        } else {
            llvm::Value * vh = as_i16(vu);
            std::vector<int> low_mask(32);
            std::vector<int> high_mask(32);
            for (int i = 0; i < 32; ++i) {
                low_mask[i] = is_interleaved ? (2 * i) : i;
                high_mask[i] = is_interleaved ? (2 * i + 1) : (32 + i);
            }
            llvm::Value * low_halves = builder->CreateShuffleVector(vh, vh, low_mask);
            llvm::Value * high_halves = builder->CreateShuffleVector(vh, vh, high_mask);
            write_v(state, wd, as_i8(is_unsigned ? builder->CreateZExt(low_halves, vec32_i32_type_)
                                                 : builder->CreateSExt(low_halves, vec32_i32_type_)));
            write_v(state, wd + 1, as_i8(is_unsigned ? builder->CreateZExt(high_halves, vec32_i32_type_)
                                                     : builder->CreateSExt(high_halves, vec32_i32_type_)));
        }
        return true;
    }

    if (opcode == "V6_valignbi" || opcode == "V6_vlalignbi") {
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        const int u3 = static_cast<int>(operand_immediate(instruction, 3)) & 7;
        const int shift = (opcode == "V6_valignbi") ? u3 : (128 - u3);
        std::vector<int> mask(128);
        for (int i = 0; i < 128; ++i) mask[i] = shift + i;
        write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateShuffleVector(vv, vu, mask));
        return true;
    }
    if (opcode == "V6_valignb" || opcode == "V6_vlalignb" || opcode == "V6_vror") {
        llvm::Value * vu = nullptr;
        llvm::Value * vv = nullptr;
        llvm::Value * rt = nullptr;
        const bool is_lalign = (opcode == "V6_vlalignb");
        if (opcode == "V6_vror") {
            vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
            vu = vv;
            rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2)));
        } else {
            vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
            vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
            rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
        }
        if (const auto * constant_rt = llvm::dyn_cast<llvm::ConstantInt>(rt)) {
            const int shift_value = static_cast<int>(constant_rt->getZExtValue() & 127u);
            const int effective_shift = is_lalign ? (128 - shift_value) : shift_value;
            std::vector<int> mask(128);
            for (int i = 0; i < 128; ++i) mask[i] = effective_shift + i;
            write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateShuffleVector(vv, vu, mask));
            return true;
        }
        llvm::Value * shift = builder->CreateAnd(rt, builder->getInt32(127));
        if (is_lalign) {
            shift = builder->CreateSub(builder->getInt32(128), shift);
        }
        auto * buffer = get_scratch_align_buffer();
        builder->CreateAlignedStore(vv, buffer, llvm::Align(64));
        builder->CreateAlignedStore(vu, builder->CreateConstGEP1_64(int8_type_, buffer, 128), llvm::Align(64));
        llvm::Value * pointer = builder->CreateGEP(int8_type_, buffer, builder->CreateZExt(shift, int64_type_));
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                builder->CreateAlignedLoad(vec128_i8_type_, pointer, llvm::Align(1)));
        return true;
    }

    if (opcode == "V6_vshuffb" || opcode == "V6_vdealb") {
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        std::vector<int> mask(128);
        if (opcode == "V6_vshuffb") {
            for (int i = 0; i < 64; ++i) {
                mask[2 * i] = i;
                mask[2 * i + 1] = 64 + i;
            }
        } else {
            for (int i = 0; i < 64; ++i) {
                mask[i] = 2 * i;
                mask[64 + i] = 2 * i + 1;
            }
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateShuffleVector(vu, vu, mask));
        return true;
    }
    if (opcode == "V6_vshuffh" || opcode == "V6_vdealh") {
        llvm::Value * vu = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        std::vector<int> mask(64);
        if (opcode == "V6_vshuffh") {
            for (int i = 0; i < 32; ++i) {
                mask[2 * i] = i;
                mask[2 * i + 1] = 32 + i;
            }
        } else {
            for (int i = 0; i < 32; ++i) {
                mask[i] = 2 * i;
                mask[32 + i] = 2 * i + 1;
            }
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateShuffleVector(vu, vu, mask)));
        return true;
    }
    if (opcode == "V6_vdealb4w") {
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        std::vector<int> mask(128);
        for (int w = 0; w < 32; ++w) {
            mask[w] = w * 4 + 0;
            mask[32 + w] = w * 4 + 2;
            mask[64 + w] = 128 + w * 4 + 0;
            mask[96 + w] = 128 + w * 4 + 2;
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateShuffleVector(vv, vu, mask));
        return true;
    }
    if (opcode == "V6_vshuffeb" || opcode == "V6_vshuffob" || opcode == "V6_vshufeh" || opcode == "V6_vshufoh") {
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        const bool odd = (opcode == "V6_vshuffob" || opcode == "V6_vshufoh");
        if (ends_with(opcode, "b")) {
            std::vector<int> mask(128);
            for (int i = 0; i < 64; ++i) {
                mask[2 * i] = 2 * i + (odd ? 1 : 0);
                mask[2 * i + 1] = 128 + 2 * i + (odd ? 1 : 0);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)), builder->CreateShuffleVector(vv, vu, mask));
        } else {
            std::vector<int> mask(64);
            for (int i = 0; i < 32; ++i) {
                mask[2 * i] = 2 * i + (odd ? 1 : 0);
                mask[2 * i + 1] = 64 + 2 * i + (odd ? 1 : 0);
            }
            write_v(state, decode_reg_v(operand_register(instruction, 0)),
                    as_i8(builder->CreateShuffleVector(as_i16(vv), as_i16(vu), mask)));
        }
        return true;
    }
    if (opcode == "V6_vshufoeb" || opcode == "V6_vshufoeh") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        if (opcode == "V6_vshufoeb") {
            std::vector<int> even_mask(128);
            std::vector<int> odd_mask(128);
            for (int i = 0; i < 64; ++i) {
                even_mask[2 * i] = 2 * i;
                even_mask[2 * i + 1] = 128 + 2 * i;
                odd_mask[2 * i] = 2 * i + 1;
                odd_mask[2 * i + 1] = 128 + 2 * i + 1;
            }
            write_v(state, wd, builder->CreateShuffleVector(vv, vu, even_mask));
            write_v(state, wd + 1, builder->CreateShuffleVector(vv, vu, odd_mask));
        } else {
            std::vector<int> even_mask(64);
            std::vector<int> odd_mask(64);
            for (int i = 0; i < 32; ++i) {
                even_mask[2 * i] = 2 * i;
                even_mask[2 * i + 1] = 64 + 2 * i;
                odd_mask[2 * i] = 2 * i + 1;
                odd_mask[2 * i + 1] = 64 + 2 * i + 1;
            }
            write_v(state, wd, as_i8(builder->CreateShuffleVector(as_i16(vv), as_i16(vu), even_mask)));
            write_v(state, wd + 1, as_i8(builder->CreateShuffleVector(as_i16(vv), as_i16(vu), odd_mask)));
        }
        return true;
    }

    if (opcode == "V6_vshuff" || opcode == "V6_vdeal") {
        const int vy = decode_reg_v(operand_register(instruction, 0));
        const int vx = decode_reg_v(operand_register(instruction, 1));
        llvm::Value * high_vector = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * low_vector = read_v(builder, state, decode_reg_v(operand_register(instruction, 3)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 4)));
        auto [out_low, out_high] = emit_shuffle_or_deal_pair(builder, high_vector, low_vector, rt,
                                                             opcode == "V6_vdeal");
        write_v(state, vx, out_low);
        write_v(state, vy, out_high);
        return true;
    }
    if (opcode == "V6_vshuffvdd" || opcode == "V6_vdealvdd") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * high_vector = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * low_vector = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 3)));
        auto [out_low, out_high] = emit_shuffle_or_deal_pair(builder, high_vector, low_vector, rt,
                                                             opcode == "V6_vdealvdd");
        write_v(state, wd, out_low);
        write_v(state, wd + 1, out_high);
        return true;
    }

    if (opcode == "V6_vdelta" || opcode == "V6_vrdelta") {
        llvm::Value * source = read_v(builder, state, decode_reg_v(operand_register(instruction, 1)));
        llvm::Value * control = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        auto helper = (opcode == "V6_vdelta") ? runtime_hvx_vdelta_ : runtime_hvx_vrdelta_;
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                hvx_call_binary(builder, helper, source, control));
        return true;
    }
    if (opcode == "V6_vlutvvbi" || opcode == "V6_vlutvvb_oracci" ||
        opcode == "V6_vlutvvb" || opcode == "V6_vlutvvb_oracc") {
        const bool is_oracc = contains(opcode, "_oracc");
        const bool is_imm = ends_with(opcode, "i");
        const unsigned offset = is_oracc ? 1 : 0;
        llvm::Value * indices = read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset)));
        llvm::Value * table = read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset)));
        llvm::Value * selector =
            is_imm ? builder->getInt32(static_cast<uint32_t>(operand_immediate(instruction, 3 + offset)))
                   : read_r(builder, state, decode_reg_r(operand_register(instruction, 3 + offset)));
        auto * destination = get_scratch_vector(0);
        auto * source_indices = get_scratch_vector(1);
        auto * source_table = get_scratch_vector(2);
        builder->CreateAlignedStore(indices, source_indices, llvm::Align(64));
        builder->CreateAlignedStore(table, source_table, llvm::Align(64));
        builder->CreateCall(runtime_hvx_vlutvvb_, {destination, source_indices, source_table, selector});
        llvm::Value * result = builder->CreateAlignedLoad(vec128_i8_type_, destination, llvm::Align(64));
        if (is_oracc) {
            result = builder->CreateOr(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))), result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), result);
        return true;
    }

    if (opcode == "V6_vmpyih" || opcode == "V6_vmpyih_acc") {
        const bool is_accumulate = (opcode == "V6_vmpyih_acc");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * vu = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * vv = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset))));
        llvm::Value * result = builder->CreateMul(vu, vv);
        if (is_accumulate) {
            result = builder->CreateAdd(
                as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))), result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        return true;
    }

    if (opcode == "V6_vmpyiwh" || opcode == "V6_vmpyiwh_acc") {
        const bool is_accumulate = (opcode == "V6_vmpyiwh_acc");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * vu = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset)));
        llvm::Value * low_half = builder->CreateSExt(builder->CreateTrunc(rt, int16_type_), int32_type_);
        llvm::Value * high_half = builder->CreateAShr(rt, 16);
        llvm::Value * pair = llvm::PoisonValue::get(llvm::FixedVectorType::get(int32_type_, 2));
        pair = builder->CreateInsertElement(pair, low_half, static_cast<uint64_t>(0));
        pair = builder->CreateInsertElement(pair, high_half, static_cast<uint64_t>(1));
        std::vector<int> repeat_mask(32);
        for (int i = 0; i < 32; ++i) repeat_mask[i] = i & 1;
        llvm::Value * multipliers = builder->CreateShuffleVector(pair, pair, repeat_mask);
        llvm::Value * result = builder->CreateMul(vu, multipliers);
        if (is_accumulate) {
            result = builder->CreateAdd(
                as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))), result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        return true;
    }
    if (opcode == "V6_vmpyiwb" || opcode == "V6_vmpyiwb_acc" ||
        opcode == "V6_vmpyiwub" || opcode == "V6_vmpyiwub_acc") {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const bool is_unsigned = contains(opcode, "ub");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * vu = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset)));
        llvm::Value * quad = llvm::PoisonValue::get(llvm::FixedVectorType::get(int32_type_, 4));
        for (unsigned k = 0; k < 4; ++k) {
            llvm::Value * byte8 = builder->CreateTrunc(k == 0 ? rt : builder->CreateLShr(rt, k * 8u), int8_type_);
            llvm::Value * byte32 = is_unsigned ? builder->CreateZExt(byte8, int32_type_)
                                               : builder->CreateSExt(byte8, int32_type_);
            quad = builder->CreateInsertElement(quad, byte32, static_cast<uint64_t>(k));
        }
        std::vector<int> repeat_mask(32);
        for (int i = 0; i < 32; ++i) repeat_mask[i] = i & 3;
        llvm::Value * multipliers = builder->CreateShuffleVector(quad, quad, repeat_mask);
        llvm::Value * result = builder->CreateMul(vu, multipliers);
        if (is_accumulate) {
            result = builder->CreateAdd(
                as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))), result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        return true;
    }
    if (opcode == "V6_vmpyiewuh" || opcode == "V6_vmpyiewuh_acc" || opcode == "V6_vmpyiewh_acc" ||
        opcode == "V6_vmpyieoh" || opcode == "V6_vmpyiowh") {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * vu = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * vv = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset))));
        llvm::Value * b = nullptr;
        if (opcode == "V6_vmpyiewuh" || opcode == "V6_vmpyiewuh_acc") {
            b = builder->CreateAnd(vv, splat_vector(builder, builder->getInt32(0xffff), 32));
        } else if (opcode == "V6_vmpyiewh_acc") {
            b = builder->CreateAShr(
                builder->CreateShl(vv, splat_vector(builder, builder->getInt32(16), 32)),
                splat_vector(builder, builder->getInt32(16), 32));
        } else if (opcode == "V6_vmpyiowh") {
            b = builder->CreateAShr(vv, splat_vector(builder, builder->getInt32(16), 32));
        } else {
            llvm::Value * a = builder->CreateAShr(
                builder->CreateShl(vu, splat_vector(builder, builder->getInt32(16), 32)),
                splat_vector(builder, builder->getInt32(16), 32));
            b = builder->CreateAShr(vv, splat_vector(builder, builder->getInt32(16), 32));
            llvm::Value * shifted = builder->CreateShl(builder->CreateMul(a, b),
                                                       splat_vector(builder, builder->getInt32(16), 32));
            write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(shifted));
            return true;
        }
        llvm::Value * result = builder->CreateMul(vu, b);
        if (is_accumulate) {
            result = builder->CreateAdd(
                as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))), result);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result));
        return true;
    }
    if (opcode == "V6_vmpyh" || opcode == "V6_vmpyh_acc" || opcode == "V6_vmpyuh" || opcode == "V6_vmpyuh_acc") {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const bool is_unsigned = contains(opcode, "uh");
        const unsigned offset = is_accumulate ? 1 : 0;
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * vu = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * rt = read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset)));
        llvm::Value * scalar_low = is_unsigned
                                       ? builder->CreateZExt(builder->CreateTrunc(rt, int16_type_), int32_type_)
                                       : builder->CreateSExt(builder->CreateTrunc(rt, int16_type_), int32_type_);
        llvm::Value * scalar_high = is_unsigned ? builder->CreateLShr(rt, 16) : builder->CreateAShr(rt, 16);
        llvm::Value * scalar_vectors[2] = {
            splat_vector(builder, scalar_low, 32),
            splat_vector(builder, scalar_high, 32)
        };
        std::vector<int> even_mask(32);
        std::vector<int> odd_mask(32);
        for (int i = 0; i < 32; ++i) {
            even_mask[i] = 2 * i;
            odd_mask[i] = 2 * i + 1;
        }
        auto multiply_half = [&](const std::vector<int> & indices, int half) {
            llvm::Value * a = builder->CreateShuffleVector(vu, vu, indices);
            llvm::Value * a32 = is_unsigned ? builder->CreateZExt(a, vec32_i32_type_)
                                            : builder->CreateSExt(a, vec32_i32_type_);
            llvm::Value * product = builder->CreateMul(a32, scalar_vectors[half]);
            if (is_accumulate) {
                product = builder->CreateAdd(
                    as_i32(read_v(builder, state, decode_reg_w(operand_register(instruction, 1)) + half)), product);
            }
            return as_i8(product);
        };
        write_v(state, wd, multiply_half(even_mask, 0));
        write_v(state, wd + 1, multiply_half(odd_mask, 1));
        return true;
    }

    if (opcode == "V6_vmpyhv" || opcode == "V6_vmpyuhv" ||
        opcode == "V6_vmpyhv_acc" || opcode == "V6_vmpyuhv_acc") {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const bool is_unsigned = contains(opcode, "uhv");
        const unsigned offset = is_accumulate ? 1 : 0;
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * vu = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * vv = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset))));
        std::vector<int> even_mask(32);
        std::vector<int> odd_mask(32);
        for (int i = 0; i < 32; ++i) {
            even_mask[i] = 2 * i;
            odd_mask[i] = 2 * i + 1;
        }
        auto multiply_half = [&](const std::vector<int> & indices, int half) {
            llvm::Value * a = builder->CreateShuffleVector(vu, vu, indices);
            llvm::Value * b = builder->CreateShuffleVector(vv, vv, indices);
            llvm::Value * a32 = is_unsigned ? builder->CreateZExt(a, vec32_i32_type_)
                                            : builder->CreateSExt(a, vec32_i32_type_);
            llvm::Value * b32 = is_unsigned ? builder->CreateZExt(b, vec32_i32_type_)
                                            : builder->CreateSExt(b, vec32_i32_type_);
            llvm::Value * product = builder->CreateMul(a32, b32);
            if (is_accumulate) {
                product = builder->CreateAdd(
                    as_i32(read_v(builder, state, decode_reg_w(operand_register(instruction, 1)) + half)), product);
            }
            return as_i8(product);
        };
        write_v(state, wd, multiply_half(even_mask, 0));
        write_v(state, wd + 1, multiply_half(odd_mask, 1));
        return true;
    }
    if (opcode == "V6_vmpybv" || opcode == "V6_vmpyubv" || opcode == "V6_vmpybusv" ||
        opcode == "V6_vmpybv_acc" || opcode == "V6_vmpyubv_acc" || opcode == "V6_vmpybusv_acc") {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const bool a_unsigned = contains(opcode, "ubv") || contains(opcode, "busv");
        const bool b_unsigned = contains(opcode, "ubv");
        const unsigned offset = is_accumulate ? 1 : 0;
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * vu = read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset)));
        llvm::Value * vv = read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset)));
        std::vector<int> even_mask(64);
        std::vector<int> odd_mask(64);
        for (int i = 0; i < 64; ++i) {
            even_mask[i] = 2 * i;
            odd_mask[i] = 2 * i + 1;
        }
        auto multiply_half = [&](const std::vector<int> & indices, int half) {
            llvm::Value * a = builder->CreateShuffleVector(vu, vu, indices);
            llvm::Value * b = builder->CreateShuffleVector(vv, vv, indices);
            llvm::Value * a16 = a_unsigned ? builder->CreateZExt(a, vec64_i16_type_)
                                           : builder->CreateSExt(a, vec64_i16_type_);
            llvm::Value * b16 = b_unsigned ? builder->CreateZExt(b, vec64_i16_type_)
                                           : builder->CreateSExt(b, vec64_i16_type_);
            llvm::Value * product = builder->CreateMul(a16, b16);
            if (is_accumulate) {
                product = builder->CreateAdd(
                    as_i16(read_v(builder, state, decode_reg_w(operand_register(instruction, 1)) + half)), product);
            }
            return as_i8(product);
        };
        write_v(state, wd, multiply_half(even_mask, 0));
        write_v(state, wd + 1, multiply_half(odd_mask, 1));
        return true;
    }

    if (starts_with(opcode, "V6_vrmpyub") || starts_with(opcode, "V6_vrmpybv") || starts_with(opcode, "V6_vrmpybus")) {
        const bool is_accumulate = ends_with(opcode, "_acc");
        const bool is_vector_b = contains(opcode, "ubv") || contains(opcode, "bv") || contains(opcode, "busv");
        const bool a_unsigned = contains(opcode, "ub") || contains(opcode, "bus");
        const bool b_unsigned = contains(opcode, "ub");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * va = read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset)));
        llvm::Value * vb =
            is_vector_b
                ? read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset)))
                : as_i8(splat_vector(
                      builder,
                      read_r(builder, state, decode_reg_r(operand_register(instruction, 2 + offset))), 32));
        llvm::Value * sum = llvm::Constant::getNullValue(vec32_i32_type_);
        for (int lane = 0; lane < 4; ++lane) {
            std::vector<int> indices(32);
            for (int w = 0; w < 32; ++w) indices[w] = w * 4 + lane;
            llvm::Value * byte_a = builder->CreateShuffleVector(va, va, indices);
            llvm::Value * byte_b = builder->CreateShuffleVector(vb, vb, indices);
            llvm::Value * a32 = a_unsigned ? builder->CreateZExt(byte_a, vec32_i32_type_)
                                           : builder->CreateSExt(byte_a, vec32_i32_type_);
            llvm::Value * b32 = b_unsigned ? builder->CreateZExt(byte_b, vec32_i32_type_)
                                           : builder->CreateSExt(byte_b, vec32_i32_type_);
            sum = builder->CreateAdd(sum, builder->CreateMul(a32, b32));
        }
        if (is_accumulate) {
            sum = builder->CreateAdd(as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))),
                                     sum);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(sum));
        return true;
    }

    if (opcode == "V6_vadd_sf_sf" || opcode == "V6_vsub_sf_sf" || opcode == "V6_vmpy_sf_sf" ||
        opcode == "V6_vmax_sf" || opcode == "V6_vmin_sf") {
        llvm::Value * a_bits = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * b_bits = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 2))));
        auto f32_order_key = [&](llvm::Value * bits_vector) {
            auto * sign_bit = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32),
                                                             builder->getInt32(0x80000000u));
            llvm::Value * is_negative =
                builder->CreateICmpSLT(bits_vector, llvm::Constant::getNullValue(vec32_i32_type_));
            return builder->CreateSelect(is_negative, builder->CreateNot(bits_vector),
                                         builder->CreateXor(bits_vector, sign_bit));
        };
        llvm::Value * result_bits = nullptr;
        if (opcode == "V6_vmax_sf" || opcode == "V6_vmin_sf") {
            llvm::Value * key_a = f32_order_key(a_bits);
            llvm::Value * key_b = f32_order_key(b_bits);
            llvm::Value * pick_a = (opcode == "V6_vmax_sf") ? builder->CreateICmpUGE(key_a, key_b)
                                                            : builder->CreateICmpULE(key_a, key_b);
            result_bits = builder->CreateSelect(pick_a, a_bits, b_bits);
        } else {
            llvm::Value * a = builder->CreateBitCast(a_bits, vec32_f32_type_);
            llvm::Value * b = builder->CreateBitCast(b_bits, vec32_f32_type_);
            llvm::Value * float_result = (opcode == "V6_vadd_sf_sf")   ? builder->CreateFAdd(a, b)
                                         : (opcode == "V6_vsub_sf_sf") ? builder->CreateFSub(a, b)
                                                                       : builder->CreateFMul(a, b);
            llvm::Value * is_nan = builder->CreateFCmpUNO(float_result, float_result);
            auto * canonical_nan = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32),
                                                                  builder->getInt32(0x7fffffffu));
            result_bits = builder->CreateSelect(is_nan, canonical_nan, as_i32(float_result));
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(result_bits));
        return true;
    }
    if (opcode == "V6_vgtsf" || opcode == "V6_vgtsf_and" || opcode == "V6_vgtsf_or" || opcode == "V6_vgtsf_xor") {
        const bool is_accumulate = (opcode != "V6_vgtsf");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * a_bits = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * b_bits = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset))));
        auto f32_order_key = [&](llvm::Value * bits_vector) {
            auto * sign_bit = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32),
                                                             builder->getInt32(0x80000000u));
            llvm::Value * is_negative =
                builder->CreateICmpSLT(bits_vector, llvm::Constant::getNullValue(vec32_i32_type_));
            return builder->CreateSelect(is_negative, builder->CreateNot(bits_vector),
                                         builder->CreateXor(bits_vector, sign_bit));
        };
        auto * abs_mask = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32),
                                                         builder->getInt32(0x7fffffffu));
        llvm::Value * both_zero = builder->CreateICmpEQ(
            builder->CreateAnd(builder->CreateOr(a_bits, b_bits), abs_mask),
            llvm::Constant::getNullValue(vec32_i32_type_));
        llvm::Value * greater = builder->CreateAnd(
            builder->CreateNot(both_zero),
            builder->CreateICmpUGT(f32_order_key(a_bits), f32_order_key(b_bits)));
        llvm::Value * q_value = mask_i32_to_q(builder, greater);
        if (is_accumulate) {
            llvm::Value * qx = read_q(builder, state, decode_reg_q(operand_register(instruction, 1)));
            if (ends_with(opcode, "_and")) q_value = builder->CreateAnd(qx, q_value);
            else if (ends_with(opcode, "_or")) q_value = builder->CreateOr(qx, q_value);
            else q_value = builder->CreateXor(qx, q_value);
        }
        write_q(state, decode_reg_q(operand_register(instruction, 0)), q_value);
        return true;
    }
    if (opcode == "V6_vconv_sf_w" || opcode == "V6_vcvt_sf_w") {
        llvm::Value * a = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateSIToFP(a, vec32_f32_type_)));
        return true;
    }
    if (opcode == "V6_vconv_w_sf" || opcode == "V6_vcvt_w_sf") {
        llvm::Value * value_bits = as_i32(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * value = builder->CreateBitCast(value_bits, vec32_f32_type_);
        auto * fptosi_sat = llvm::Intrinsic::getOrInsertDeclaration(
            module_, llvm::Intrinsic::fptosi_sat, {vec32_i32_type_, vec32_f32_type_});
        if (opcode == "V6_vcvt_w_sf") {
            auto * rint = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::rint, {vec32_f32_type_});
            value = builder->CreateCall(rint, {value});
        }
        llvm::Value * converted = builder->CreateCall(fptosi_sat, {value});
        llvm::Value * is_nan = builder->CreateFCmpUNO(value, value);
        llvm::Value * is_negative = builder->CreateICmpSLT(value_bits, llvm::Constant::getNullValue(vec32_i32_type_));
        llvm::Value * nan_value = builder->CreateSelect(
            is_negative,
            llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt32(0x80000000u)),
            llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(32), builder->getInt32(0x7fffffffu)));
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateSelect(is_nan, nan_value, converted)));
        return true;
    }

    if (opcode == "V6_vadd_qf32") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                hvx_call_binary(builder, runtime_hvx_vadd_qf32_,
                                read_v(builder, state, decode_reg_v(operand_register(instruction, 1))),
                                read_v(builder, state, decode_reg_v(operand_register(instruction, 2)))));
        return true;
    }
    if (opcode == "V6_vadd_sf" || opcode == "V6_vadd_qf32_sf") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                hvx_call_binary(builder, runtime_hvx_vadd_qf32_sf_,
                                read_v(builder, state, decode_reg_v(operand_register(instruction, 1))),
                                read_v(builder, state, decode_reg_v(operand_register(instruction, 2)))));
        return true;
    }
    if (opcode == "V6_vmpy_qf32_hf") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        auto [low, high] = hvx_call_binary_pair(
            builder, runtime_hvx_vmpy_qf32_hf_,
            read_v(builder, state, decode_reg_v(operand_register(instruction, 1))),
            read_v(builder, state, decode_reg_v(operand_register(instruction, 2))));
        write_v(state, wd, low);
        write_v(state, wd + 1, high);
        return true;
    }
    if (opcode == "V6_vconv_sf_qf32") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                hvx_call_unary(builder, runtime_hvx_vconv_sf_qf32_,
                               read_v(builder, state, decode_reg_v(operand_register(instruction, 1)))));
        return true;
    }
    if (opcode == "V6_vdmpy_sf_hf_acc") {
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                hvx_call_accumulate_binary(
                    builder, runtime_hvx_vdmpy_sf_hf_acc_,
                    read_v(builder, state, decode_reg_v(operand_register(instruction, 1))),
                    read_v(builder, state, decode_reg_v(operand_register(instruction, 2))),
                    read_v(builder, state, decode_reg_v(operand_register(instruction, 3)))));
        return true;
    }
    auto canonicalize_f16_nan_vector = [&](llvm::Value * bits_vector, unsigned count) {
        llvm::Value * abs_mask = llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(count), builder->getInt16(0x7fffu));
        llvm::Value * infinity_bits = llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(count), builder->getInt16(0x7c00u));
        llvm::Value * nan_bits = llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(count), builder->getInt16(0x7fffu));
        llvm::Value * is_nan = builder->CreateICmpUGT(builder->CreateAnd(bits_vector, abs_mask), infinity_bits);
        return builder->CreateSelect(is_nan, nan_bits, bits_vector);
    };
    auto f16_order_key_vector = [&](llvm::Value * bits_vector) {
        auto * sign_bit = llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(64), builder->getInt16(0x8000u));
        llvm::Value * is_negative =
            builder->CreateICmpSLT(bits_vector, llvm::Constant::getNullValue(vec64_i16_type_));
        return builder->CreateSelect(is_negative, builder->CreateNot(bits_vector),
                                     builder->CreateXor(bits_vector, sign_bit));
    };

    if (opcode == "V6_vcvt_hf_sf") {
        llvm::Value * even_float = builder->CreateBitCast(
            read_v(builder, state, decode_reg_v(operand_register(instruction, 1))), vec32_f32_type_);
        llvm::Value * odd_float = builder->CreateBitCast(
            read_v(builder, state, decode_reg_v(operand_register(instruction, 2))), vec32_f32_type_);
        auto * vec32_i16_type = llvm::FixedVectorType::get(int16_type_, 32);
        llvm::Value * even_half = canonicalize_f16_nan_vector(
            builder->CreateBitCast(builder->CreateFPTrunc(even_float, vec32_f16_type_), vec32_i16_type), 32);
        llvm::Value * odd_half = canonicalize_f16_nan_vector(
            builder->CreateBitCast(builder->CreateFPTrunc(odd_float, vec32_f16_type_), vec32_i16_type), 32);
        std::vector<int> interleave(64);
        for (int i = 0; i < 32; ++i) {
            interleave[2 * i] = i;
            interleave[2 * i + 1] = 32 + i;
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateShuffleVector(even_half, odd_half, interleave)));
        return true;
    }
    if (opcode == "V6_vcvt_sf_hf") {
        const int wd = decode_reg_w(operand_register(instruction, 0));
        llvm::Value * source_i16 = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        std::vector<int> even_mask(32);
        std::vector<int> odd_mask(32);
        for (int i = 0; i < 32; ++i) {
            even_mask[i] = 2 * i;
            odd_mask[i] = 2 * i + 1;
        }
        auto * canonical_nan = llvm::ConstantVector::getSplat(
            llvm::ElementCount::getFixed(32), builder->getInt32(0x7fffffffu));
        auto convert_half = [&](const std::vector<int> & mask) {
            llvm::Value * half_i16 = builder->CreateShuffleVector(source_i16, source_i16, mask);
            llvm::Value * float_value =
                builder->CreateFPExt(builder->CreateBitCast(half_i16, vec32_f16_type_), vec32_f32_type_);
            llvm::Value * is_nan = builder->CreateFCmpUNO(float_value, float_value);
            return as_i8(builder->CreateSelect(is_nan, canonical_nan, as_i32(float_value)));
        };
        write_v(state, wd, convert_half(even_mask));
        write_v(state, wd + 1, convert_half(odd_mask));
        return true;
    }
    if (opcode == "V6_vcvt_b_hf") {
        auto * vec64_i8_type = llvm::FixedVectorType::get(int8_type_, 64);
        auto * rint = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::rint, {vec64_f32_type_});
        auto * abs_mask = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(0x7fffu));
        auto * infinity_bits =
            llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(0x7c00u));
        auto * float_max = llvm::ConstantFP::get(vec64_f32_type_, 127.0);
        auto * float_min = llvm::ConstantFP::get(vec64_f32_type_, -128.0);
        auto * float_zero = llvm::ConstantFP::get(vec64_f32_type_, 0.0);
        auto * int8_max = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt8(127));
        auto convert_to_int8 = [&](llvm::Value * value) {
            llvm::Value * bits = as_i16(value);
            llvm::Value * is_nan = builder->CreateICmpUGT(builder->CreateAnd(bits, abs_mask), infinity_bits);
            llvm::Value * float_value =
                builder->CreateFPExt(builder->CreateBitCast(bits, vec64_f16_type_), vec64_f32_type_);
            llvm::Value * clamped = builder->CreateSelect(
                builder->CreateFCmpOGE(float_value, float_max), float_max,
                builder->CreateSelect(builder->CreateFCmpOLE(float_value, float_min), float_min, float_value));
            llvm::Value * safe = builder->CreateSelect(is_nan, float_zero, clamped);
            llvm::Value * rounded = builder->CreateCall(rint, {safe});
            llvm::Value * converted = builder->CreateFPToSI(rounded, vec64_i8_type);
            return builder->CreateSelect(is_nan, int8_max, converted);
        };
        llvm::Value * bytes0 = convert_to_int8(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * bytes1 = convert_to_int8(read_v(builder, state, decode_reg_v(operand_register(instruction, 2))));
        std::vector<int> interleave(128);
        for (int lane = 0; lane < 32; ++lane) {
            interleave[4 * lane + 0] = 2 * lane + 0;
            interleave[4 * lane + 1] = 2 * lane + 1;
            interleave[4 * lane + 2] = 64 + 2 * lane + 0;
            interleave[4 * lane + 3] = 64 + 2 * lane + 1;
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                builder->CreateShuffleVector(bytes0, bytes1, interleave));
        return true;
    }
    if (opcode == "V6_vcvt_h_hf" || opcode == "V6_vconv_h_hf") {
        const bool is_round = (opcode == "V6_vcvt_h_hf");
        llvm::Value * bits = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        auto * abs_mask = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(0x7fffu));
        auto * infinity_bits =
            llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(0x7c00u));
        llvm::Value * is_nan = builder->CreateICmpUGT(builder->CreateAnd(bits, abs_mask), infinity_bits);
        llvm::Value * float_value =
            builder->CreateFPExt(builder->CreateBitCast(bits, vec64_f16_type_), vec64_f32_type_);
        auto * float_max = llvm::ConstantFP::get(vec64_f32_type_, 32767.0);
        auto * float_min = llvm::ConstantFP::get(vec64_f32_type_, -32768.0);
        auto * float_zero = llvm::ConstantFP::get(vec64_f32_type_, 0.0);
        llvm::Value * clamped = builder->CreateSelect(
            builder->CreateFCmpOGE(float_value, float_max), float_max,
            builder->CreateSelect(builder->CreateFCmpOLE(float_value, float_min), float_min, float_value));
        llvm::Value * safe = builder->CreateSelect(is_nan, float_zero, clamped);
        if (is_round) {
            auto * rint = llvm::Intrinsic::getOrInsertDeclaration(module_, llvm::Intrinsic::rint, {vec64_f32_type_});
            safe = builder->CreateCall(rint, {safe});
        }
        llvm::Value * converted = builder->CreateFPToSI(safe, vec64_i16_type_);
        auto * int16_max = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(32767));
        llvm::Value * nan_value = int16_max;
        if (!is_round) {
            auto * int16_min = llvm::ConstantVector::getSplat(
                llvm::ElementCount::getFixed(64), builder->getInt16(static_cast<uint16_t>(-32768)));
            llvm::Value * is_negative = builder->CreateICmpSLT(bits, llvm::Constant::getNullValue(vec64_i16_type_));
            nan_value = builder->CreateSelect(is_negative, int16_min, int16_max);
        }
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateSelect(is_nan, nan_value, converted)));
        return true;
    }
    if (opcode == "V6_vcvt_hf_h" || opcode == "V6_vconv_hf_h") {
        llvm::Value * source = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * float_value = builder->CreateSIToFP(source, vec64_f32_type_);
        llvm::Value * half = builder->CreateFPTrunc(float_value, vec64_f16_type_);
        write_v(state, decode_reg_v(operand_register(instruction, 0)), as_i8(half));
        return true;
    }
    if (opcode == "V6_vadd_hf_hf" || opcode == "V6_vsub_hf_hf" || opcode == "V6_vmpy_hf_hf") {
        llvm::Value * left_half = builder->CreateBitCast(
            read_v(builder, state, decode_reg_v(operand_register(instruction, 1))), vec64_f16_type_);
        llvm::Value * right_half = builder->CreateBitCast(
            read_v(builder, state, decode_reg_v(operand_register(instruction, 2))), vec64_f16_type_);
        llvm::Value * left_float = builder->CreateFPExt(left_half, vec64_f32_type_);
        llvm::Value * right_float = builder->CreateFPExt(right_half, vec64_f32_type_);
        llvm::Value * result_float = (opcode == "V6_vadd_hf_hf")   ? builder->CreateFAdd(left_float, right_float)
                                     : (opcode == "V6_vsub_hf_hf") ? builder->CreateFSub(left_float, right_float)
                                                                   : builder->CreateFMul(left_float, right_float);
        llvm::Value * result_i16 =
            builder->CreateBitCast(builder->CreateFPTrunc(result_float, vec64_f16_type_), vec64_i16_type_);
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(canonicalize_f16_nan_vector(result_i16, 64)));
        return true;
    }
    if (opcode == "V6_vmax_hf" || opcode == "V6_vmin_hf") {
        llvm::Value * left_bits = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1))));
        llvm::Value * right_bits = as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 2))));
        llvm::Value * left_key = f16_order_key_vector(left_bits);
        llvm::Value * right_key = f16_order_key_vector(right_bits);
        llvm::Value * pick_left = (opcode == "V6_vmax_hf") ? builder->CreateICmpUGE(left_key, right_key)
                                                           : builder->CreateICmpULE(left_key, right_key);
        write_v(state, decode_reg_v(operand_register(instruction, 0)),
                as_i8(builder->CreateSelect(pick_left, left_bits, right_bits)));
        return true;
    }
    if (opcode == "V6_vgthf" || opcode == "V6_vgthf_and" || opcode == "V6_vgthf_or" || opcode == "V6_vgthf_xor") {
        const bool is_accumulate = (opcode != "V6_vgthf");
        const unsigned offset = is_accumulate ? 1 : 0;
        llvm::Value * left_bits =
            as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 1 + offset))));
        llvm::Value * right_bits =
            as_i16(read_v(builder, state, decode_reg_v(operand_register(instruction, 2 + offset))));
        auto * abs_mask = llvm::ConstantVector::getSplat(llvm::ElementCount::getFixed(64), builder->getInt16(0x7fffu));
        llvm::Value * both_zero = builder->CreateICmpEQ(
            builder->CreateAnd(builder->CreateOr(left_bits, right_bits), abs_mask),
            llvm::Constant::getNullValue(vec64_i16_type_));
        llvm::Value * greater = builder->CreateAnd(
            builder->CreateNot(both_zero),
            builder->CreateICmpUGT(f16_order_key_vector(left_bits), f16_order_key_vector(right_bits)));
        llvm::Value * q_value = mask_i16_to_q(builder, greater);
        if (is_accumulate) {
            llvm::Value * qx = read_q(builder, state, decode_reg_q(operand_register(instruction, 1)));
            if (ends_with(opcode, "_and")) q_value = builder->CreateAnd(qx, q_value);
            else if (ends_with(opcode, "_or")) q_value = builder->CreateOr(qx, q_value);
            else q_value = builder->CreateXor(qx, q_value);
        }
        write_q(state, decode_reg_q(operand_register(instruction, 0)), q_value);
        return true;
    }

    if (opcode == "V6_vgathermh") {
        llvm::Value * base_address = read_r(builder, state, decode_reg_r(operand_register(instruction, 0)));
        llvm::Value * modifier_size = read_control(builder, state,
                                                   decode_reg_control(operand_register(instruction, 1)));
        llvm::Value * offsets = read_v(builder, state, decode_reg_v(operand_register(instruction, 2)));
        auto * destination = get_scratch_vector(0);
        auto * mask_output = get_scratch_vector(1);
        auto * source = get_scratch_vector(2);
        builder->CreateAlignedStore(offsets, source, llvm::Align(64));
        builder->CreateCall(runtime_hvx_vgathermh_,
                            {cpu_argument_, destination, mask_output, base_address, modifier_size, source});
        state->vtmp_gather = builder->CreateAlignedLoad(vec128_i8_type_, destination, llvm::Align(64));
        state->vtmp_gather_mask = builder->CreateAlignedLoad(vec128_i8_type_, mask_output, llvm::Align(64));
        return true;
    }

    return false;
}

}
