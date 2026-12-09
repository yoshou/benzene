#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Verifier.h>
#include <llvm/MC/MCExpr.h>
#include <llvm/Support/Casting.h>
#include <llvm/Support/Signals.h>
#include <llvm/Support/raw_ostream.h>

#include "cfg.h"
#include "disasm.h"
#include "elf_image.h"
#include "emit.h"
#include "ir_lifter.h"

namespace {

struct CliArguments {
    std::string input_library;
    std::string output_library;
    std::string auxiliary_library;
    std::vector<std::string> auxiliary_symbols;
    std::string only_symbol;
    bool inspect = false;
    bool check_lift = false;
    int optimization_level = 2;
    int jobs = 0;
};

void print_usage(const char * program_name) {
    std::fprintf(stderr,
                 "Usage: %s <input_hexagon.so> [options]\n"
                 "  --inspect           Decode ELF and print opcode / HMX statistics\n"
                 "  --check-lift        Lift all functions, verify LLVM IR, report unsupported ops\n"
                 "  -o <out.so>         Translate to x86_64 shared library\n"
                 "  --lib <aux.so>      Auxiliary Hexagon .so (e.g. Hexagon v75 libc.so for libm)\n"
                 "  --lib-sym <sym>     Root symbol to pull from --lib (repeatable; default: PLT matches)\n"
                 "  --only <sym>        Restrict lifting to one function\n"
                 "  -O0|-O1|-O2|-O3     LLVM optimization level (default: -O2)\n"
                 "  -j <N>              Parallel worker threads\n",
                 program_name);
}

bool parse_arguments(int argc, char ** argv, CliArguments * arguments) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--inspect") {
            arguments->inspect = true;
        } else if (arg == "--check-lift") {
            arguments->check_lift = true;
        } else if (arg == "-o" && i + 1 < argc) {
            arguments->output_library = argv[++i];
        } else if (arg == "--lib" && i + 1 < argc) {
            arguments->auxiliary_library = argv[++i];
        } else if (arg == "--lib-sym" && i + 1 < argc) {
            arguments->auxiliary_symbols.push_back(argv[++i]);
        } else if (arg == "--only" && i + 1 < argc) {
            arguments->only_symbol = argv[++i];
        } else if (arg == "-O0") {
            arguments->optimization_level = 0;
        } else if (arg == "-O1") {
            arguments->optimization_level = 1;
        } else if (arg == "-O2") {
            arguments->optimization_level = 2;
        } else if (arg == "-O3") {
            arguments->optimization_level = 3;
        } else if (arg == "-j" && i + 1 < argc) {
            arguments->jobs = std::atoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (!arg.empty() && arg[0] != '-' && arguments->input_library.empty()) {
            arguments->input_library = arg;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    if (arguments->input_library.empty()) return false;
    if (arguments->jobs <= 0) {
        const unsigned hardware_threads = std::thread::hardware_concurrency();
        arguments->jobs = hardware_threads > 0 ? static_cast<int>(hardware_threads) : 4;
    }
    return true;
}

std::vector<dsp2x86::Function> select_auxiliary_closure(const dsp2x86::ElfImage & auxiliary_image,
                                                        const std::vector<dsp2x86::Function> & all_auxiliary_functions,
                                                        const std::vector<std::string> & roots,
                                                        const dsp2x86::HexagonDisassembler & disassembler) {
    std::unordered_map<uint32_t, size_t> index_by_address;
    for (size_t i = 0; i < all_auxiliary_functions.size(); ++i) {
        index_by_address[all_auxiliary_functions[i].start_address] = i;
    }

    std::unordered_set<uint32_t> visited;
    std::queue<uint32_t> worklist;

    for (const auto & symbol : roots) {
        auto it = auxiliary_image.symbol_by_name.find(symbol);
        if (it != auxiliary_image.symbol_by_name.end() && index_by_address.count(it->second)) {
            if (visited.insert(it->second).second) worklist.push(it->second);
        }
    }

    while (!worklist.empty()) {
        const uint32_t address = worklist.front();
        worklist.pop();
        const auto & function = all_auxiliary_functions[index_by_address[address]];

        auto enqueue = [&](uint32_t target) {
            auto plt_it = auxiliary_image.plt_stubs.find(target);
            if (plt_it != auxiliary_image.plt_stubs.end()) {
                const std::string & name = plt_it->second;
                if (name == "_Feraise" || name == "_Tls_get__Errno" || name == "sscanf" ||
                    name == "memcpy" || name == "memset" || name == "memmove" ||
                    name == "malloc" || name == "free" || name == "memalign" ||
                    name.rfind("sys_Tls", 0) == 0 || name.rfind("__sys_Tls", 0) == 0 ||
                    name.rfind("___sys_Tls", 0) == 0) {
                    return;
                }
                auto symbol_it = auxiliary_image.symbol_by_name.find(name);
                if (symbol_it != auxiliary_image.symbol_by_name.end()) target = symbol_it->second;
            }
            if (index_by_address.count(target)) {
                const std::string & target_name = all_auxiliary_functions[index_by_address[target]].name;
                if (target_name == "_Feraise" || target_name == "_Tls_get__Errno" ||
                    target_name.rfind("sys_Tls", 0) == 0 || target_name.rfind("__sys_Tls", 0) == 0 ||
                    target_name.rfind("___sys_Tls", 0) == 0) {
                    return;
                }
                if (visited.insert(target).second) worklist.push(target);
            }
        };

        for (uint32_t callee : function.direct_calls) enqueue(callee);
        for (const auto & packet : function.packets) {
            for (const auto & instruction : packet.instructions) {
                const std::string opcode = disassembler.opcode_name(instruction.getOpcode());
                if (opcode.rfind("J2_jump", 0) == 0 || opcode.rfind("J4_", 0) == 0 ||
                    opcode.rfind("J2_call", 0) == 0) {
                    for (unsigned k = 0; k < instruction.getNumOperands(); ++k) {
                        const auto & operand = instruction.getOperand(k);
                        int64_t immediate = 0;
                        bool has_immediate = false;
                        if (operand.isImm()) {
                            immediate = operand.getImm();
                            has_immediate = true;
                        } else if (operand.isExpr()) {
                            if (const auto * constant_expr =
                                    llvm::dyn_cast<llvm::MCConstantExpr>(operand.getExpr())) {
                                immediate = constant_expr->getValue();
                                has_immediate = true;
                            }
                        }
                        if (has_immediate) {
                            const uint32_t target = static_cast<uint32_t>(immediate);
                            if (target < function.start_address || target >= function.end_address) {
                                enqueue(target);
                            }
                        }
                    }
                }
            }
        }
        if (!function.packets.empty()) {
            const auto & last_packet = function.packets.back();
            bool unconditional_terminator = false;
            for (const auto & instruction : last_packet.instructions) {
                const std::string opcode = disassembler.opcode_name(instruction.getOpcode());
                if (opcode == "J2_jump" || opcode == "J2_jumpr" || opcode == "L4_return" ||
                    opcode == "L6_return_map_to_raw" || opcode == "SL2_return" || opcode == "SL2_jumpr31") {
                    unconditional_terminator = true;
                    break;
                }
            }
            if (!unconditional_terminator) {
                const uint32_t fallthrough = last_packet.address + last_packet.size;
                if (index_by_address.count(fallthrough)) enqueue(fallthrough);
            }
        }
    }

    std::vector<dsp2x86::Function> result;
    for (const auto & function : all_auxiliary_functions) {
        if (visited.count(function.start_address)) result.push_back(function);
    }
    return result;
}

bool emit_elf_objects(const dsp2x86::ElfImage & image,
                      const std::vector<dsp2x86::Function> & functions,
                      const dsp2x86::HexagonDisassembler & disassembler,
                      const dsp2x86::LiftOptions & lift_options,
                      const dsp2x86::EmitOptions & emit_options,
                      const std::string & tag,
                      const std::filesystem::path & temp_directory,
                      int jobs,
                      std::vector<std::string> * output_objects,
                      dsp2x86::LiftReport * total_report) {
    {
        llvm::LLVMContext context;
        dsp2x86::IrLifter lifter(context, image, disassembler, lift_options);
        auto metadata_module = lifter.emit_metadata_module(functions, tag + "_meta");
        const std::string metadata_object = (temp_directory / (tag + "_meta.o")).string();
        std::string error;
        dsp2x86::EmitOptions metadata_emit_options = emit_options;
        metadata_emit_options.optimization_level = 1;
        if (!dsp2x86::emit_module_to_object(metadata_module.get(), metadata_object, metadata_emit_options, &error)) {
            std::fprintf(stderr, "ERROR emitting %s metadata: %s\n", tag.c_str(), error.c_str());
            return false;
        }
        output_objects->push_back(metadata_object);
    }

    if (functions.empty()) return true;

    const int chunk_count = std::min<int>(std::max<int>(1, jobs * 2), static_cast<int>(functions.size()));
    std::vector<std::vector<const dsp2x86::Function *>> chunks(chunk_count);
    std::vector<size_t> chunk_loads(chunk_count, 0);

    std::vector<size_t> order(functions.size());
    for (size_t i = 0; i < functions.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return functions[a].packets.size() > functions[b].packets.size();
    });
    for (size_t index : order) {
        int best_chunk = 0;
        for (int c = 1; c < chunk_count; ++c) {
            if (chunk_loads[c] < chunk_loads[best_chunk]) best_chunk = c;
        }
        chunks[best_chunk].push_back(&functions[index]);
        chunk_loads[best_chunk] += functions[index].packets.size() + 1;
    }

    std::atomic<int> next_chunk{0};
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::vector<std::string> chunk_objects(chunk_count);

    auto worker = [&]() {
        while (!failed.load()) {
            const int chunk_id = next_chunk.fetch_add(1);
            if (chunk_id >= chunk_count) break;
            if (chunks[chunk_id].empty()) continue;

            llvm::LLVMContext context;
            dsp2x86::IrLifter lifter(context, image, disassembler, lift_options);
            dsp2x86::LiftReport report;
            auto module = lifter.lift_chunk(chunks[chunk_id], tag + "_c" + std::to_string(chunk_id), &report);
            const std::string object_path = (temp_directory / (tag + "_c" + std::to_string(chunk_id) + ".o")).string();
            std::string error;
            if (!dsp2x86::emit_module_to_object(module.get(), object_path, emit_options, &error)) {
                std::lock_guard<std::mutex> lock(mutex);
                std::fprintf(stderr, "ERROR in chunk %s_%d: %s\n", tag.c_str(), chunk_id, error.c_str());
                failed.store(true);
                return;
            }
            std::lock_guard<std::mutex> lock(mutex);
            chunk_objects[chunk_id] = object_path;
            total_report->functions_lifted += report.functions_lifted;
            total_report->packets_lifted += report.packets_lifted;
            total_report->instructions_lifted += report.instructions_lifted;
            total_report->hmx_lifted += report.hmx_lifted;
            total_report->unsupported_count += report.unsupported_count;
            for (const auto & [opcode, count] : report.unsupported_opcodes) {
                total_report->unsupported_opcodes[opcode] += count;
            }
        }
    };

    const int thread_count = std::min<int>(jobs, chunk_count);
    std::vector<std::thread> threads;
    for (int t = 0; t < thread_count; ++t) threads.emplace_back(worker);
    for (auto & thread : threads) thread.join();

    if (failed.load()) return false;
    for (const auto & path : chunk_objects) {
        if (!path.empty()) output_objects->push_back(path);
    }
    return true;
}

}

int main(int argc, char ** argv) {
    llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);
    CliArguments arguments;
    if (!parse_arguments(argc, argv, &arguments)) {
        print_usage(argv[0]);
        return 1;
    }

    dsp2x86::HexagonDisassembler disassembler;
    std::string error;
    if (!disassembler.init(&error)) {
        std::fprintf(stderr, "ERROR initializing Hexagon disassembler: %s\n", error.c_str());
        return 1;
    }

    dsp2x86::ElfImage image;
    if (!dsp2x86::load_elf_image(arguments.input_library, &image, &error)) {
        std::fprintf(stderr, "ERROR loading ELF %s: %s\n", arguments.input_library.c_str(), error.c_str());
        return 1;
    }

    dsp2x86::DecodeSummary summary;
    std::vector<dsp2x86::Function> functions = dsp2x86::decode_functions(image, disassembler, &summary);

    if (arguments.inspect) {
        std::printf("ELF: %s (flat=%zu bytes, funcs=%zu, pkts=%zu, mc_insns=%zu, hmx=%zu, decode_errs=%zu)\n",
                    arguments.input_library.c_str(), image.flat_image.size(),
                    summary.total_functions, summary.total_packets,
                    summary.total_mc_instructions, summary.total_hmx_instructions, summary.total_decode_errors);
        std::printf("  PLT stubs: %zu, Relocs: %zu, Endloop0: %zu, Endloop1: %zu\n",
                    image.plt_stubs.size(), image.relocations.size(),
                    summary.endloop0_packets, summary.endloop1_packets);
        std::printf("  Unique opcodes: %zu\n", summary.opcode_counts.size());
        std::vector<std::pair<size_t, std::string>> sorted;
        for (const auto & [opcode, count] : summary.opcode_counts) sorted.push_back({count, opcode});
        std::sort(sorted.rbegin(), sorted.rend());
        for (size_t i = 0; i < std::min<size_t>(sorted.size(), 40); ++i) {
            std::printf("    %-32s %zu\n", sorted[i].second.c_str(), sorted[i].first);
        }
        return 0;
    }

    if (!arguments.only_symbol.empty()) {
        std::vector<dsp2x86::Function> filtered;
        for (auto & function : functions) {
            if (function.name == arguments.only_symbol) filtered.push_back(std::move(function));
        }
        if (filtered.empty()) {
            std::fprintf(stderr, "ERROR: --only symbol '%s' not found\n", arguments.only_symbol.c_str());
            return 1;
        }
        functions = std::move(filtered);
    }

    dsp2x86::ElfImage auxiliary_image;
    std::vector<dsp2x86::Function> auxiliary_functions;
    dsp2x86::LiftOptions primary_options;
    primary_options.load_bias = 0x00100000u;
    primary_options.is_auxiliary = false;

    dsp2x86::LiftOptions auxiliary_options;
    auxiliary_options.load_bias = 0x03800000u;
    auxiliary_options.is_auxiliary = true;

    if (!arguments.auxiliary_library.empty()) {
        if (!dsp2x86::load_elf_image(arguments.auxiliary_library, &auxiliary_image, &error)) {
            std::fprintf(stderr, "ERROR loading --lib %s: %s\n", arguments.auxiliary_library.c_str(), error.c_str());
            return 1;
        }
        dsp2x86::DecodeSummary auxiliary_summary;
        auto all_auxiliary = dsp2x86::decode_functions(auxiliary_image, disassembler, &auxiliary_summary);

        std::vector<std::string> roots = arguments.auxiliary_symbols;
        if (roots.empty()) {
            static const std::set<std::string> kMathSymbols = {
                "expf", "logf", "log1pf", "log2f", "sinf", "cosf", "tanf", "tanhf",
                "powf", "floorf", "ceilf", "roundf", "sqrtf", "fabsf", "fmodf",
                "atan2f", "asinf", "acosf", "atanf", "erff", "expm1f", "hypotf",
                "exp", "log", "sin", "cos", "tan", "tanh", "pow", "floor", "ceil",
                "sqrt", "fabs", "_Sin", "_Cos", "_Exp", "_FExp", "_FSin", "_FCos"
            };
            for (const auto & [plt_address, symbol] : image.plt_stubs) {
                (void)plt_address;
                if (kMathSymbols.count(symbol) && auxiliary_image.symbol_by_name.count(symbol)) {
                    roots.push_back(symbol);
                }
            }
        }
        auxiliary_functions = select_auxiliary_closure(auxiliary_image, all_auxiliary, roots, disassembler);
        std::unordered_set<uint32_t> auxiliary_function_set;
        for (const auto & function : auxiliary_functions) {
            auxiliary_function_set.insert(function.start_address);
            auxiliary_options.selected_function_addresses.insert(function.start_address);
        }
        for (const auto & symbol : roots) {
            auto it = auxiliary_image.symbol_by_name.find(symbol);
            if (it != auxiliary_image.symbol_by_name.end() && auxiliary_function_set.count(it->second)) {
                primary_options.auxiliary_symbol_addresses[symbol] = it->second + auxiliary_options.load_bias;
            }
        }
        std::printf("[dsp2x86] --lib %s: selected %zu functions (%zu direct math roots)\n",
                    arguments.auxiliary_library.c_str(), auxiliary_functions.size(),
                    primary_options.auxiliary_symbol_addresses.size());
    }

    if (arguments.check_lift) {
        llvm::LLVMContext context;
        dsp2x86::LiftReport report;
        dsp2x86::IrLifter lifter(context, image, disassembler, primary_options);
        std::vector<const dsp2x86::Function *> function_pointers;
        for (const auto & function : functions) function_pointers.push_back(&function);
        auto module = lifter.lift_chunk(function_pointers, "check_primary", &report);

        std::string verify_error;
        llvm::raw_string_ostream verify_stream(verify_error);
        bool ir_valid = !llvm::verifyModule(*module, &verify_stream);

        if (!auxiliary_functions.empty()) {
            dsp2x86::IrLifter auxiliary_lifter(context, auxiliary_image, disassembler, auxiliary_options);
            std::vector<const dsp2x86::Function *> auxiliary_pointers;
            for (const auto & function : auxiliary_functions) auxiliary_pointers.push_back(&function);
            auto auxiliary_module = auxiliary_lifter.lift_chunk(auxiliary_pointers, "check_aux", &report);
            std::string auxiliary_verify_error;
            llvm::raw_string_ostream auxiliary_verify_stream(auxiliary_verify_error);
            if (llvm::verifyModule(*auxiliary_module, &auxiliary_verify_stream)) {
                ir_valid = false;
                verify_error += "\n--- AUX ---\n" + auxiliary_verify_error;
            }
        }

        std::printf("Check-lift: funcs=%zu pkts=%zu insns=%zu hmx=%zu unsupported=%zu IR_valid=%s\n",
                    report.functions_lifted, report.packets_lifted, report.instructions_lifted, report.hmx_lifted,
                    report.unsupported_count, ir_valid ? "YES" : "NO");
        if (!report.unsupported_opcodes.empty()) {
            std::vector<std::pair<size_t, std::string>> sorted;
            for (const auto & [opcode, count] : report.unsupported_opcodes) sorted.push_back({count, opcode});
            std::sort(sorted.rbegin(), sorted.rend());
            std::printf("Unsupported opcodes (%zu unique):\n", sorted.size());
            for (const auto & [count, name] : sorted) {
                std::printf("  %-36s %zu\n", name.c_str(), count);
            }
        }
        if (!ir_valid) {
            std::fprintf(stderr, "LLVM IR verify errors:\n%s\n", verify_error.substr(0, 4000).c_str());
        }
        return (ir_valid && report.unsupported_count == 0) ? 0 : 1;
    }

    if (arguments.output_library.empty()) {
        std::fprintf(stderr, "ERROR: specify --inspect, --check-lift, or -o <out.so>\n");
        return 1;
    }

    if (!dsp2x86::init_x86_target(&error)) {
        std::fprintf(stderr, "ERROR: %s\n", error.c_str());
        return 1;
    }

    const std::filesystem::path output_path(arguments.output_library);
    const std::filesystem::path temp_directory =
        output_path.parent_path() / (".dsp2x86_objs_" + std::to_string(getpid()));
    std::error_code error_code;
    std::filesystem::create_directories(temp_directory, error_code);

    dsp2x86::EmitOptions emit_options;
    emit_options.optimization_level = arguments.optimization_level;

    std::vector<std::string> all_objects;
    dsp2x86::LiftReport total_report;

    bool ok = true;
    if (!auxiliary_functions.empty()) {
        ok = emit_elf_objects(auxiliary_image, auxiliary_functions, disassembler, auxiliary_options, emit_options,
                              "aux", temp_directory, arguments.jobs, &all_objects, &total_report);
    }
    if (ok) {
        ok = emit_elf_objects(image, functions, disassembler, primary_options, emit_options,
                              "main", temp_directory, arguments.jobs, &all_objects, &total_report);
    }

    if (ok) {
        std::printf("[dsp2x86] Lifted funcs=%zu pkts=%zu insns=%zu hmx=%zu unsupported=%zu\n",
                    total_report.functions_lifted, total_report.packets_lifted,
                    total_report.instructions_lifted, total_report.hmx_lifted,
                    total_report.unsupported_count);
        if (!total_report.unsupported_opcodes.empty()) {
            std::fprintf(stderr, "[dsp2x86] WARNING: %zu unsupported opcodes!\n", total_report.unsupported_count);
            for (const auto & [opcode, count] : total_report.unsupported_opcodes) {
                std::fprintf(stderr, "  %-36s %zu\n", opcode.c_str(), count);
            }
        }
        ok = dsp2x86::link_shared_library(all_objects, DSP2X86_RUNTIME_LIB, arguments.output_library, &error);
        if (!ok) {
            std::fprintf(stderr, "ERROR linking %s: %s\n", arguments.output_library.c_str(), error.c_str());
        } else {
            std::printf("[dsp2x86] Wrote %s\n", arguments.output_library.c_str());
        }
    }

    std::filesystem::remove_all(temp_directory, error_code);
    return ok ? 0 : 1;
}
