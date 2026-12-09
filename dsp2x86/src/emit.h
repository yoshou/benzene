#pragma once

#include <string>
#include <vector>

#include <llvm/IR/Module.h>

namespace dsp2x86 {

struct EmitOptions {
    int optimization_level = 2;
    std::string cpu = "native";
};

bool init_x86_target(std::string * error);
bool emit_module_to_object(llvm::Module * module,
                           const std::string & object_path,
                           const EmitOptions & options,
                           std::string * error);
bool link_shared_library(const std::vector<std::string> & object_paths,
                         const std::string & runtime_library_path,
                         const std::string & output_library_path,
                         std::string * error);

}
