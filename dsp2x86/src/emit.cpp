#include "emit.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>

#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/TargetRegistry.h>
#include <llvm/Passes/OptimizationLevel.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/CodeGen.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Target/TargetMachine.h>
#include <llvm/Target/TargetOptions.h>
#include <llvm/TargetParser/Host.h>

namespace dsp2x86 {

bool init_x86_target(std::string * error) {
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
    LLVMInitializeX86AsmPrinter();
    LLVMInitializeX86AsmParser();

    std::string lookup_error;
    const std::string triple = llvm::sys::getDefaultTargetTriple();
    const llvm::Target * target = llvm::TargetRegistry::lookupTarget(triple, lookup_error);
    if (!target) {
        *error = "Failed to lookup host X86 target (" + triple + "): " + lookup_error;
        return false;
    }
    return true;
}

bool emit_module_to_object(llvm::Module * module,
                           const std::string & object_path,
                           const EmitOptions & options,
                           std::string * error) {
    const std::string triple = llvm::sys::getDefaultTargetTriple();
    std::string lookup_error;
    const llvm::Target * target = llvm::TargetRegistry::lookupTarget(triple, lookup_error);
    if (!target) {
        *error = "Target lookup failed: " + lookup_error;
        return false;
    }

    std::string cpu = options.cpu;
    std::string features;
    if (cpu == "native") {
        cpu = llvm::sys::getHostCPUName().str();
        llvm::StringMap<bool> feature_map = llvm::sys::getHostCPUFeatures();
        std::string feature_string;
        for (const auto & entry : feature_map) {
            if (!feature_string.empty()) feature_string += ",";
            feature_string += (entry.second ? "+" : "-");
            feature_string += entry.first().str();
        }
        features = feature_string;
    }

    llvm::TargetOptions target_options;
    target_options.UseInitArray = true;
    llvm::CodeGenOptLevel codegen_level = llvm::CodeGenOptLevel::Default;
    if (options.optimization_level <= 0) codegen_level = llvm::CodeGenOptLevel::None;
    else if (options.optimization_level == 1) codegen_level = llvm::CodeGenOptLevel::Less;
    else if (options.optimization_level == 2) codegen_level = llvm::CodeGenOptLevel::Default;
    else codegen_level = llvm::CodeGenOptLevel::Aggressive;

    std::unique_ptr<llvm::TargetMachine> target_machine(target->createTargetMachine(
        triple, cpu, features, target_options, llvm::Reloc::PIC_, llvm::CodeModel::Small, codegen_level));
    if (!target_machine) {
        *error = "Failed to create X86 TargetMachine";
        return false;
    }

    module->setTargetTriple(triple);
    module->setDataLayout(target_machine->createDataLayout());

    std::string verify_output;
    llvm::raw_string_ostream verify_stream(verify_output);
    if (llvm::verifyModule(*module, &verify_stream)) {
        *error = "LLVM IR verification failed in " + module->getName().str() + ":\n" + verify_output;
        return false;
    }

    if (options.optimization_level > 0) {
        llvm::LoopAnalysisManager loop_analyses;
        llvm::FunctionAnalysisManager function_analyses;
        llvm::CGSCCAnalysisManager cgscc_analyses;
        llvm::ModuleAnalysisManager module_analyses;

        llvm::PassBuilder pass_builder(target_machine.get());
        pass_builder.registerModuleAnalyses(module_analyses);
        pass_builder.registerCGSCCAnalyses(cgscc_analyses);
        pass_builder.registerFunctionAnalyses(function_analyses);
        pass_builder.registerLoopAnalyses(loop_analyses);
        pass_builder.crossRegisterProxies(loop_analyses, function_analyses, cgscc_analyses, module_analyses);

        llvm::OptimizationLevel optimization_level = llvm::OptimizationLevel::O2;
        if (options.optimization_level == 1) optimization_level = llvm::OptimizationLevel::O1;
        else if (options.optimization_level >= 3) optimization_level = llvm::OptimizationLevel::O3;

        llvm::ModulePassManager module_passes = pass_builder.buildPerModuleDefaultPipeline(optimization_level);
        module_passes.run(*module, module_analyses);
    }

    std::error_code error_code;
    llvm::raw_fd_ostream destination(object_path, error_code, llvm::sys::fs::OF_None);
    if (error_code) {
        *error = "Cannot open object output " + object_path + ": " + error_code.message();
        return false;
    }

    llvm::legacy::PassManager codegen_passes;
    if (target_machine->addPassesToEmitFile(codegen_passes, destination, nullptr, llvm::CodeGenFileType::ObjectFile)) {
        *error = "TargetMachine cannot emit object file";
        return false;
    }
    codegen_passes.run(*module);
    destination.flush();
    return true;
}

bool link_shared_library(const std::vector<std::string> & object_paths,
                         const std::string & runtime_library_path,
                         const std::string & output_library_path,
                         std::string * error) {
    std::ostringstream command;
    command << "clang++-20 -shared -fPIC -fuse-ld=lld-20 -O2 -o \"" << output_library_path << "\"";
    for (const auto & path : object_paths) {
        command << " \"" << path << "\"";
    }
    command << " -Wl,-rpath,'$ORIGIN' \"" << runtime_library_path << "\""
            << " -lpthread -ldl -lm";

    const int status = std::system(command.str().c_str());
    if (status != 0) {
        *error = "Linker command failed with status=" + std::to_string(status) + ":\n" + command.str();
        return false;
    }
    return true;
}

}
