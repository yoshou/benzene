#include "rt/vm.h"
#include "rt/hmx.h"

#include <execinfo.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace dsp2x86 {
namespace {

constexpr uint64_t kArenaBytes = 1ULL << 32;
constexpr uint32_t kVtcmBase = 0x01000000u;
constexpr uint32_t kVtcmBytes = 8u << 20;
constexpr uint32_t kStackPoolBase = 0x01800000u;
constexpr uint32_t kStackBytes = 512u << 10;
constexpr uint32_t kMaximumStacks = 64;
constexpr uint32_t kHeapBase = 0x04000000u;
constexpr uint32_t kHeapLimit = 0xffff0000u;
constexpr uint32_t kSyntheticBase = 0x0000f000u;
constexpr uint32_t kErrnoBase = 0x0000f800u;

struct MemoryBlock {
    uint32_t base;
    uint32_t size;
};

class ArenaAllocator {
  public:
    ArenaAllocator() { free_blocks_.push_back({kHeapBase, kHeapLimit - kHeapBase}); }

    uint32_t allocate(size_t size, size_t alignment) {
        if (size == 0) size = 16;
        if (alignment < 16) alignment = 16;
        size_t power_of_two = 16;
        while (power_of_two < alignment && power_of_two < (1u << 28)) power_of_two <<= 1;
        alignment = power_of_two;

        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t index = 0; index < free_blocks_.size(); ++index) {
            const uint32_t block_begin = free_blocks_[index].base;
            const uint64_t block_end = static_cast<uint64_t>(block_begin) + free_blocks_[index].size;
            const uint64_t aligned =
                (static_cast<uint64_t>(block_begin) + alignment - 1) & ~(static_cast<uint64_t>(alignment) - 1);
            const uint64_t rounded_size = (size + 15) & ~size_t{15};
            if (aligned + rounded_size <= block_end) {
                const uint32_t result = static_cast<uint32_t>(aligned);
                const uint32_t prefix = static_cast<uint32_t>(aligned - block_begin);
                const uint32_t suffix_begin = static_cast<uint32_t>(aligned + rounded_size);
                const uint32_t suffix = static_cast<uint32_t>(block_end - (aligned + rounded_size));
                free_blocks_.erase(free_blocks_.begin() + static_cast<ptrdiff_t>(index));
                if (prefix > 0) free_blocks_.push_back({block_begin, prefix});
                if (suffix > 0) free_blocks_.push_back({suffix_begin, suffix});
                allocations_[result] = static_cast<uint32_t>(rounded_size);
                return result;
            }
        }
        std::fprintf(stderr, "dsp2x86: guest arena OOM (%zu bytes, alignment %zu)\n", size, alignment);
        return 0;
    }

    void deallocate(uint32_t address) {
        if (!address) return;
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = allocations_.find(address);
        if (found == allocations_.end()) return;
        const uint32_t size = found->second;
        allocations_.erase(found);
        free_blocks_.push_back({address, size});
        if (free_blocks_.size() < 2) return;
        std::sort(free_blocks_.begin(), free_blocks_.end(),
                  [](const MemoryBlock & left, const MemoryBlock & right) { return left.base < right.base; });
        size_t write_index = 0;
        for (size_t read_index = 1; read_index < free_blocks_.size(); ++read_index) {
            if (static_cast<uint64_t>(free_blocks_[write_index].base) + free_blocks_[write_index].size ==
                free_blocks_[read_index].base) {
                free_blocks_[write_index].size += free_blocks_[read_index].size;
            } else {
                free_blocks_[++write_index] = free_blocks_[read_index];
            }
        }
        free_blocks_.resize(write_index + 1);
    }

  private:
    std::mutex mutex_;
    std::vector<MemoryBlock> free_blocks_;
    std::unordered_map<uint32_t, uint32_t> allocations_;
};

inline float bits_to_float(uint32_t bits) {
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

inline uint32_t float_to_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, 4);
    return bits;
}

inline double bits_to_double(uint64_t bits) {
    double value;
    std::memcpy(&value, &bits, 8);
    return value;
}

inline uint64_t double_to_bits(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, 8);
    return bits;
}

inline uint64_t read_register_pair(const CpuState * cpu, int low_register) {
    return static_cast<uint64_t>(cpu->r[low_register]) | (static_cast<uint64_t>(cpu->r[low_register + 1]) << 32);
}

inline void write_register_pair(CpuState * cpu, int low_register, uint64_t value) {
    cpu->r[low_register] = static_cast<uint32_t>(value & 0xffffffffu);
    cpu->r[low_register + 1] = static_cast<uint32_t>(value >> 32);
}

inline uint32_t read_u32(const CpuState * cpu, uint32_t address) {
    uint32_t value;
    std::memcpy(&value, cpu->memory_base + address, 4);
    return value;
}

inline void write_u32(CpuState * cpu, uint32_t address, uint32_t value) {
    std::memcpy(cpu->memory_base + address, &value, 4);
}

inline uint64_t read_u64(const CpuState * cpu, uint32_t address) {
    uint64_t value;
    std::memcpy(&value, cpu->memory_base + address, 8);
    return value;
}

inline void write_u64(CpuState * cpu, uint32_t address, uint64_t value) {
    std::memcpy(cpu->memory_base + address, &value, 8);
}

struct StringViewHash {
    using is_transparent = void;
    size_t operator()(std::string_view value) const noexcept { return std::hash<std::string_view>{}(value); }
    size_t operator()(const std::string & value) const noexcept { return std::hash<std::string_view>{}(value); }
};

}

struct VirtualMachine {
    uint8_t * memory_base = nullptr;
    const ModuleDescriptor * primary = nullptr;
    HmxUnit hmx;
    std::mutex hmx_mutex;
    ArenaAllocator allocator;

    struct FlatDispatchTable {
        uint32_t base = 0;
        uint32_t size = 0;
        std::vector<LiftedFunction> entries;
    };
    std::vector<FlatDispatchTable> flat_dispatch;
    std::unordered_map<uint32_t, LiftedFunction> dispatch;
    std::unordered_map<std::string, uint32_t> exports;
    std::unordered_map<std::string, uint32_t> auxiliary_exports;
    std::unordered_map<std::string, LiftedFunction, StringViewHash, std::equal_to<>> auxiliary_functions;
    struct PendingGlobalDataRelocation {
        uint32_t slot;
        int32_t addend;
        std::string symbol_name;
    };
    std::vector<PendingGlobalDataRelocation> pending_global_data;
    uint32_t next_synthetic = 1;

    uint32_t fastrpc_open_function = 0;
    uint32_t fastrpc_close_function = 0;
    uint32_t fastrpc_invoke_function = 0;

    std::mutex thread_mutex;
    uint32_t next_thread_id = 100;
    std::unordered_map<uint32_t, pthread_t> threads;

    std::mutex descriptor_mutex;
    int32_t next_descriptor = 1000;
    std::unordered_map<int32_t, uint32_t> descriptor_to_guest;
    std::unordered_map<uint32_t, int32_t> guest_to_descriptor;

    std::mutex stack_mutex;
    bool stack_in_use[kMaximumStacks] = {};

    VirtualMachine() {
        void * mapping =
            mmap(nullptr, kArenaBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (mapping == MAP_FAILED) {
            std::fprintf(stderr, "dsp2x86: mmap 4GB guest arena failed\n");
            std::abort();
        }
        memory_base = static_cast<uint8_t *>(mapping);
        mprotect(memory_base, 0x10000, PROT_NONE);
        mprotect(memory_base + kSyntheticBase, 0x1000, PROT_READ | PROT_WRITE);
    }

    ~VirtualMachine() {
        if (memory_base != nullptr) munmap(memory_base, kArenaBytes);
    }

    uint32_t lookup_any_export(const char * name) const {
        if (name == nullptr) return 0;
        auto found = exports.find(name);
        if (found != exports.end()) return found->second;
        auto auxiliary_found = auxiliary_exports.find(name);
        if (auxiliary_found != auxiliary_exports.end()) return auxiliary_found->second;
        return 0;
    }

    void register_module(const ModuleDescriptor * module) {
        if (!module->is_auxiliary || primary == nullptr) primary = module;
        if (module->image_data != nullptr && module->image_size > 0) {
            std::memcpy(memory_base + module->load_bias, module->image_data, module->image_size);
        }

        dispatch.reserve(dispatch.size() + module->dispatch_count * 2 + 16);
        uint32_t minimum_address = 0xffffffffu;
        uint32_t maximum_address = 0;
        for (uint32_t index = 0; index < module->dispatch_count; ++index) {
            const uint32_t guest_address = module->dispatch_table[index].guest_address;
            dispatch[guest_address] = module->dispatch_table[index].function;
            if (guest_address < minimum_address) minimum_address = guest_address;
            if (guest_address > maximum_address) maximum_address = guest_address;
        }
        if (module->dispatch_count > 0 && minimum_address <= maximum_address &&
            ((maximum_address - minimum_address) >> 2) < (1u << 22)) {
            FlatDispatchTable table;
            table.base = minimum_address;
            table.size = maximum_address - minimum_address + 4;
            table.entries.assign(table.size >> 2, nullptr);
            for (uint32_t index = 0; index < module->dispatch_count; ++index) {
                const uint32_t offset = module->dispatch_table[index].guest_address - minimum_address;
                if ((offset & 3u) == 0u) table.entries[offset >> 2] = module->dispatch_table[index].function;
            }
            flat_dispatch.push_back(std::move(table));
        }
        for (uint32_t index = 0; index < module->export_count; ++index) {
            const uint32_t guest_address = module->exports[index].guest_address;
            if (!module->is_auxiliary) {
                exports[module->exports[index].name] = guest_address;
            } else {
                auxiliary_exports[module->exports[index].name] = guest_address;
                auto found = dispatch.find(guest_address);
                if (found != dispatch.end()) auxiliary_functions[module->exports[index].name] = found->second;
            }
        }

        for (uint32_t index = 0; index < module->relocation_count; ++index) {
            const RelocationEntry & relocation = module->relocations[index];
            const uint32_t slot = module->load_bias + relocation.offset;
            if (relocation.type == 35) {
                const uint32_t value =
                    static_cast<uint32_t>(static_cast<int64_t>(module->load_bias) + relocation.addend);
                std::memcpy(memory_base + slot, &value, 4);
            } else if (relocation.type == 6) {
                if (relocation.symbol_address != 0) {
                    const uint32_t value = static_cast<uint32_t>(
                        static_cast<int64_t>(module->load_bias) + relocation.symbol_address + relocation.addend);
                    std::memcpy(memory_base + slot, &value, 4);
                }
            } else if (relocation.type == 33) {
                uint32_t value = 0;
                if (relocation.symbol_address != 0) {
                    value = static_cast<uint32_t>(
                        static_cast<int64_t>(module->load_bias) + relocation.symbol_address + relocation.addend);
                } else if (relocation.symbol_name != nullptr &&
                           std::strcmp(relocation.symbol_name, "__register_frame_info_bases") != 0 &&
                           std::strcmp(relocation.symbol_name, "__cxa_finalize") != 0) {
                    const uint32_t resolved = lookup_any_export(relocation.symbol_name);
                    if (resolved != 0) {
                        value = static_cast<uint32_t>(static_cast<int64_t>(resolved) + relocation.addend);
                    } else {
                        value = kSyntheticBase + (next_synthetic++) * 4;
                        pending_global_data.push_back({slot, relocation.addend, relocation.symbol_name});
                    }
                }
                std::memcpy(memory_base + slot, &value, 4);
            }
        }

        for (size_t index = 0; index < pending_global_data.size();) {
            const uint32_t resolved = lookup_any_export(pending_global_data[index].symbol_name.c_str());
            if (resolved != 0) {
                const uint32_t value =
                    static_cast<uint32_t>(static_cast<int64_t>(resolved) + pending_global_data[index].addend);
                std::memcpy(memory_base + pending_global_data[index].slot, &value, 4);
                pending_global_data[index] = std::move(pending_global_data.back());
                pending_global_data.pop_back();
            } else {
                ++index;
            }
        }
    }

    int32_t allocate_stack_slot(uint32_t * stack_top_out) {
        std::lock_guard<std::mutex> lock(stack_mutex);
        for (uint32_t slot = 0; slot < kMaximumStacks; ++slot) {
            if (!stack_in_use[slot]) {
                stack_in_use[slot] = true;
                *stack_top_out = kStackPoolBase + (slot + 1) * kStackBytes - 64;
                return static_cast<int32_t>(slot);
            }
        }
        std::fprintf(stderr, "dsp2x86: guest stack pool exhausted (%u active stacks)\n", kMaximumStacks);
        return -1;
    }

    void free_stack_slot(int32_t slot) {
        if (slot < 0 || static_cast<uint32_t>(slot) >= kMaximumStacks) return;
        std::lock_guard<std::mutex> lock(stack_mutex);
        stack_in_use[slot] = false;
    }

    void resolve_fastrpc_exports(const char * uri) {
        std::string invoke_name;
        if (uri != nullptr) {
            const char * query = std::strchr(uri, '?');
            if (query != nullptr) {
                const char * start = query + 1;
                const char * end = std::strchr(start, '&');
                invoke_name.assign(start, end != nullptr ? static_cast<size_t>(end - start) : std::strlen(start));
            }
        }
        constexpr const char * kSuffix = "_skel_handle_invoke";
        const size_t suffix_length = std::strlen(kSuffix);
        if (!invoke_name.empty()) {
            const uint32_t invoke_address = lookup_any_export(invoke_name.c_str());
            if (invoke_address != 0) fastrpc_invoke_function = invoke_address;
            if (invoke_name.size() > suffix_length &&
                invoke_name.compare(invoke_name.size() - suffix_length, suffix_length, kSuffix) == 0) {
                const std::string prefix = invoke_name.substr(0, invoke_name.size() - suffix_length);
                if (const uint32_t open_address = lookup_any_export((prefix + "_open").c_str())) {
                    fastrpc_open_function = open_address;
                }
                if (const uint32_t close_address = lookup_any_export((prefix + "_close").c_str())) {
                    fastrpc_close_function = close_address;
                }
            }
        }
        if (fastrpc_invoke_function == 0 || fastrpc_open_function == 0 || fastrpc_close_function == 0) {
            std::string discovered_prefix;
            for (const auto & [name, address] : exports) {
                if (name.size() > suffix_length &&
                    name.compare(name.size() - suffix_length, suffix_length, kSuffix) == 0) {
                    if (fastrpc_invoke_function == 0) fastrpc_invoke_function = address;
                    discovered_prefix = name.substr(0, name.size() - suffix_length);
                    break;
                }
            }
            if (!discovered_prefix.empty()) {
                if (fastrpc_open_function == 0) {
                    fastrpc_open_function = lookup_any_export((discovered_prefix + "_open").c_str());
                }
                if (fastrpc_close_function == 0) {
                    fastrpc_close_function = lookup_any_export((discovered_prefix + "_close").c_str());
                }
            }
        }
    }
};

namespace {

VirtualMachine * virtual_machine_instance = nullptr;
std::once_flag virtual_machine_once;

struct ScopedGuestStack {
    VirtualMachine * virtual_machine = nullptr;
    int32_t slot = -1;
    uint32_t top = 0;

    explicit ScopedGuestStack(VirtualMachine * machine) : virtual_machine(machine) {
        slot = virtual_machine->allocate_stack_slot(&top);
    }

    ~ScopedGuestStack() {
        if (virtual_machine != nullptr && slot >= 0) virtual_machine->free_stack_slot(slot);
    }
};

struct ActiveThreadStack {
    VirtualMachine * virtual_machine = nullptr;
    int32_t slot = -1;

    void release() {
        if (virtual_machine != nullptr && slot >= 0) {
            virtual_machine->free_stack_slot(slot);
            slot = -1;
            virtual_machine = nullptr;
        }
    }
};

thread_local ActiveThreadStack current_thread_stack{};

void init_cpu_with_stack(VirtualMachine * virtual_machine, CpuState * cpu, uint32_t stack_top) {
    std::memset(cpu, 0, sizeof(*cpu));
    cpu->memory_base = virtual_machine->memory_base;
    cpu->hmx = &virtual_machine->hmx;
    cpu->virtual_machine = virtual_machine;
    cpu->r[29] = stack_top;
    cpu->r[31] = 0xdeadbeefu;
}

struct ThreadStart {
    VirtualMachine * virtual_machine;
    uint32_t entry_pc;
    uint32_t argument;
    uint32_t stack_top;
    int32_t stack_slot;
};

void * thread_trampoline(void * raw) {
    auto * start = static_cast<ThreadStart *>(raw);
    VirtualMachine * virtual_machine = start->virtual_machine;
    const uint32_t entry_pc = start->entry_pc;
    const uint32_t argument = start->argument;
    const uint32_t stack_top = start->stack_top;
    const int32_t stack_slot = start->stack_slot;
    delete start;

    current_thread_stack.virtual_machine = virtual_machine;
    current_thread_stack.slot = stack_slot;
    struct ReleaseGuard {
        ~ReleaseGuard() {
            current_thread_stack.release();
        }
    } guard;

    CpuState cpu{};
    init_cpu_with_stack(virtual_machine, &cpu, stack_top);
    cpu.r[0] = argument;
    dsp_call_indirect(&cpu, entry_pc);
    return nullptr;
}

void save_callee_registers(CpuState * cpu, int last_register) {
    uint32_t pointer = cpu->r[30];
    for (int register_index = 16; register_index <= last_register; register_index += 2) {
        pointer -= 8;
        write_u64(cpu, pointer, read_register_pair(cpu, register_index));
    }
}

void restore_callee_registers_and_deallocate(CpuState * cpu, int last_register) {
    const uint32_t frame_pointer = cpu->r[30];
    uint32_t pointer = frame_pointer;
    for (int register_index = 16; register_index <= last_register; register_index += 2) {
        pointer -= 8;
        write_register_pair(cpu, register_index, read_u64(cpu, pointer));
    }
    const uint64_t saved = read_u64(cpu, frame_pointer);
    cpu->r[29] = frame_pointer + 8;
    cpu->r[30] = static_cast<uint32_t>(saved & 0xffffffffu);
    cpu->r[31] = static_cast<uint32_t>(saved >> 32);
}

}

}

extern "C" {

dsp2x86::VirtualMachine * dsp_rt_get_vm() {
    std::call_once(dsp2x86::virtual_machine_once,
                   [] { dsp2x86::virtual_machine_instance = new dsp2x86::VirtualMachine(); });
    return dsp2x86::virtual_machine_instance;
}

void dsp_rt_register_module(const dsp2x86::ModuleDescriptor * module) {
    dsp_rt_get_vm()->register_module(module);
}

void dsp_rt_init_cpu(dsp2x86::VirtualMachine * virtual_machine, dsp2x86::CpuState * cpu) {
    uint32_t stack_top = 0;
    if (virtual_machine->allocate_stack_slot(&stack_top) < 0) std::abort();
    dsp2x86::init_cpu_with_stack(virtual_machine, cpu, stack_top);
}

uint32_t dsp_rt_find_export(dsp2x86::VirtualMachine * virtual_machine, const char * name) {
    auto found = virtual_machine->exports.find(name);
    return found != virtual_machine->exports.end() ? found->second : 0;
}

uint32_t dsp_rt_guest_alloc(dsp2x86::VirtualMachine * virtual_machine, size_t size, size_t alignment) {
    return virtual_machine->allocator.allocate(size, alignment);
}

void dsp_rt_guest_free(dsp2x86::VirtualMachine * virtual_machine, uint32_t guest_address) {
    virtual_machine->allocator.deallocate(guest_address);
}

uint8_t * dsp_rt_guest_to_host(dsp2x86::VirtualMachine * virtual_machine, uint32_t guest_address) {
    return guest_address ? (virtual_machine->memory_base + guest_address) : nullptr;
}

uint32_t dsp_rt_host_to_guest(dsp2x86::VirtualMachine * virtual_machine, const void * host_pointer) {
    if (host_pointer == nullptr) return 0;
    const uintptr_t host = reinterpret_cast<uintptr_t>(host_pointer);
    const uintptr_t base = reinterpret_cast<uintptr_t>(virtual_machine->memory_base);
    if (host >= base && (host - base) < dsp2x86::kArenaBytes) return static_cast<uint32_t>(host - base);
    return 0;
}

void dsp_rt_call_guest(dsp2x86::CpuState * cpu, uint32_t guest_address) {
    dsp_call_indirect(cpu, guest_address);
}

void dsp_call_indirect(dsp2x86::CpuState * cpu, uint32_t guest_address) {
    const auto * virtual_machine = cpu->virtual_machine;
    if ((guest_address & 3u) == 0u) {
        for (const auto & table : virtual_machine->flat_dispatch) {
            const uint32_t offset = guest_address - table.base;
            if (offset < table.size) {
                if (dsp2x86::LiftedFunction function = table.entries[offset >> 2]) {
                    function(cpu);
                    return;
                }
            }
        }
    }
    auto found = virtual_machine->dispatch.find(guest_address);
    if (found == virtual_machine->dispatch.end()) {
        std::fprintf(stderr, "dsp2x86: FATAL unresolved indirect call 0x%08x (pc=0x%08x)\n", guest_address, cpu->pc);
        void * frames[32];
        const int count = backtrace(frames, 32);
        backtrace_symbols_fd(frames, count, 2);
        std::abort();
    }
    found->second(cpu);
}

void dsp_trap(dsp2x86::CpuState * cpu, uint32_t pc, const char * reason) {
    std::fprintf(stderr, "dsp2x86: TRAP at pc=0x%08x: %s (r0=0x%x r1=0x%x sp=0x%x)\n", pc,
                 reason != nullptr ? reason : "unknown", cpu->r[0], cpu->r[1], cpu->r[29]);
    std::abort();
}

uint64_t dsp_read_utimer() {
    struct timespec timestamp {};
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    return static_cast<uint64_t>(timestamp.tv_sec) * 19200000ULL +
           static_cast<uint64_t>(timestamp.tv_nsec) * 192ULL / 10000ULL;
}

uint64_t dsp_read_upcycle() {
    struct timespec timestamp {};
    clock_gettime(CLOCK_MONOTONIC, &timestamp);
    return static_cast<uint64_t>(timestamp.tv_sec) * 1500000000ULL +
           static_cast<uint64_t>(timestamp.tv_nsec) * 3ULL / 2ULL;
}

void dsp_udma_dmlink(dsp2x86::CpuState * cpu, uint32_t tail_pointer, uint32_t new_descriptor) {
    (void)tail_pointer;
    uint32_t current = new_descriptor;
    while (current != 0) {
        const uint32_t next = dsp2x86::read_u32(cpu, current + 0);
        const uint32_t word1 = dsp2x86::read_u32(cpu, current + 4);
        const uint32_t source = dsp2x86::read_u32(cpu, current + 8);
        const uint32_t destination = dsp2x86::read_u32(cpu, current + 12);
        const uint32_t descriptor_size = (word1 >> 24) & 3u;
        if (descriptor_size == 0) {
            const uint32_t length = word1 & 0x00ffffffu;
            if (length > 0) std::memcpy(cpu->memory_base + destination, cpu->memory_base + source, length);
        } else {
            const uint32_t destination_stride = word1 & 0x00ffffffu;
            const uint32_t word5 = dsp2x86::read_u32(cpu, current + 20);
            const uint32_t word6 = dsp2x86::read_u32(cpu, current + 24);
            const uint32_t row_bytes = word5 & 0x00ffffffu;
            const uint32_t rows = ((word5 >> 24) & 0xffu) | ((word6 & 0xffu) << 8);
            const uint32_t source_stride = (word6 >> 8) & 0x00ffffffu;
            if (row_bytes > 0 && rows > 0) {
                for (uint32_t row = 0; row < rows; ++row) {
                    std::memcpy(cpu->memory_base + destination + row * destination_stride,
                                cpu->memory_base + source + row * source_stride, row_bytes);
                }
            }
        }
        dsp2x86::write_u32(cpu, current + 4, word1 | 0x80000000u);
        current = next;
    }
}

uint32_t dsp_udma_dmpoll(dsp2x86::CpuState * cpu) {
    (void)cpu;
    return 0;
}

void dsp_call_external(dsp2x86::CpuState * cpu, const char * symbol_name) {
    using namespace dsp2x86;

    if (std::strcmp(symbol_name, "__save_r16_through_r17") == 0) {
        save_callee_registers(cpu, 17);
        return;
    }
    if (std::strcmp(symbol_name, "__save_r16_through_r19") == 0) {
        save_callee_registers(cpu, 19);
        return;
    }
    if (std::strcmp(symbol_name, "__save_r16_through_r21") == 0) {
        save_callee_registers(cpu, 21);
        return;
    }
    if (std::strcmp(symbol_name, "__save_r16_through_r23") == 0) {
        save_callee_registers(cpu, 23);
        return;
    }
    if (std::strcmp(symbol_name, "__save_r16_through_r25") == 0) {
        save_callee_registers(cpu, 25);
        return;
    }
    if (std::strcmp(symbol_name, "__save_r16_through_r27") == 0) {
        save_callee_registers(cpu, 27);
        return;
    }
    if (std::strcmp(symbol_name, "__restore_r16_through_r17_and_deallocframe") == 0) {
        restore_callee_registers_and_deallocate(cpu, 17);
        return;
    }
    if (std::strcmp(symbol_name, "__restore_r16_through_r19_and_deallocframe") == 0) {
        restore_callee_registers_and_deallocate(cpu, 19);
        return;
    }
    if (std::strcmp(symbol_name, "__restore_r16_through_r21_and_deallocframe") == 0) {
        restore_callee_registers_and_deallocate(cpu, 21);
        return;
    }
    if (std::strcmp(symbol_name, "__restore_r16_through_r23_and_deallocframe") == 0) {
        restore_callee_registers_and_deallocate(cpu, 23);
        return;
    }
    if (std::strcmp(symbol_name, "__restore_r16_through_r25_and_deallocframe") == 0) {
        restore_callee_registers_and_deallocate(cpu, 25);
        return;
    }
    if (std::strcmp(symbol_name, "__restore_r16_through_r27_and_deallocframe") == 0) {
        restore_callee_registers_and_deallocate(cpu, 27);
        return;
    }

    if (!cpu->virtual_machine->auxiliary_functions.empty()) {
        auto found = cpu->virtual_machine->auxiliary_functions.find(std::string_view(symbol_name));
        if (found != cpu->virtual_machine->auxiliary_functions.end()) {
            found->second(cpu);
            return;
        }
    }
    if (std::strcmp(symbol_name, "_Feraise") == 0) return;
    if (std::strcmp(symbol_name, "_Tls_get__Errno") == 0) {
        const uint32_t slot =
            (cpu->r[29] >= kStackPoolBase) ? (((cpu->r[29] - kStackPoolBase) / kStackBytes) & 63u) : 0u;
        cpu->r[0] = kErrnoBase + slot * 4;
        return;
    }

    if (std::strcmp(symbol_name, "memcpy") == 0 ||
        std::strcmp(symbol_name, "__hexagon_memcpy_likely_aligned_min32bytes_mult8bytes") == 0) {
        if (cpu->r[2] > 0) std::memcpy(cpu->memory_base + cpu->r[0], cpu->memory_base + cpu->r[1], cpu->r[2]);
        return;
    }
    if (std::strcmp(symbol_name, "memmove") == 0) {
        if (cpu->r[2] > 0) std::memmove(cpu->memory_base + cpu->r[0], cpu->memory_base + cpu->r[1], cpu->r[2]);
        return;
    }
    if (std::strcmp(symbol_name, "memset") == 0) {
        if (cpu->r[2] > 0) {
            std::memset(cpu->memory_base + cpu->r[0], static_cast<int>(cpu->r[1] & 0xffu), cpu->r[2]);
        }
        return;
    }
    if (std::strcmp(symbol_name, "memcmp") == 0) {
        cpu->r[0] = (cpu->r[2] == 0)
                        ? 0u
                        : static_cast<uint32_t>(
                              std::memcmp(cpu->memory_base + cpu->r[0], cpu->memory_base + cpu->r[1], cpu->r[2]));
        return;
    }
    if (std::strcmp(symbol_name, "memalign") == 0 || std::strcmp(symbol_name, "__wrap_memalign") == 0) {
        cpu->r[0] = cpu->virtual_machine->allocator.allocate(cpu->r[1], cpu->r[0]);
        return;
    }
    if (std::strcmp(symbol_name, "free") == 0 || std::strcmp(symbol_name, "__wrap_free") == 0) {
        cpu->virtual_machine->allocator.deallocate(cpu->r[0]);
        return;
    }
    if (std::strcmp(symbol_name, "vsnprintf") == 0) {
        if (cpu->r[0] && cpu->r[1] > 0) cpu->memory_base[cpu->r[0]] = 0;
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "__cxa_finalize") == 0 ||
        std::strcmp(symbol_name, "__register_frame_info_bases") == 0) {
        return;
    }

    if (std::strcmp(symbol_name, "__hexagon_divsi3") == 0) {
        const int32_t left = static_cast<int32_t>(cpu->r[0]);
        const int32_t right = static_cast<int32_t>(cpu->r[1]);
        cpu->r[0] = (right == 0) ? 0 : static_cast<uint32_t>(left / right);
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_udivsi3") == 0) {
        cpu->r[0] = (cpu->r[1] == 0) ? 0 : (cpu->r[0] / cpu->r[1]);
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_modsi3") == 0) {
        const int32_t left = static_cast<int32_t>(cpu->r[0]);
        const int32_t right = static_cast<int32_t>(cpu->r[1]);
        cpu->r[0] = (right == 0) ? 0 : static_cast<uint32_t>(left % right);
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_umodsi3") == 0) {
        cpu->r[0] = (cpu->r[1] == 0) ? 0 : (cpu->r[0] % cpu->r[1]);
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_divdi3") == 0) {
        const int64_t left = static_cast<int64_t>(read_register_pair(cpu, 0));
        const int64_t right = static_cast<int64_t>(read_register_pair(cpu, 2));
        write_register_pair(cpu, 0, (right == 0) ? 0 : static_cast<uint64_t>(left / right));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_udivdi3") == 0) {
        const uint64_t left = read_register_pair(cpu, 0);
        const uint64_t right = read_register_pair(cpu, 2);
        write_register_pair(cpu, 0, (right == 0) ? 0 : (left / right));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_umoddi3") == 0) {
        const uint64_t left = read_register_pair(cpu, 0);
        const uint64_t right = read_register_pair(cpu, 2);
        write_register_pair(cpu, 0, (right == 0) ? 0 : (left % right));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_divsf3") == 0) {
        cpu->r[0] = float_to_bits(bits_to_float(cpu->r[0]) / bits_to_float(cpu->r[1]));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_adddf3") == 0) {
        write_register_pair(cpu, 0,
                            double_to_bits(bits_to_double(read_register_pair(cpu, 0)) +
                                           bits_to_double(read_register_pair(cpu, 2))));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_muldf3") == 0) {
        write_register_pair(cpu, 0,
                            double_to_bits(bits_to_double(read_register_pair(cpu, 0)) *
                                           bits_to_double(read_register_pair(cpu, 2))));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_divdf3") == 0) {
        write_register_pair(cpu, 0,
                            double_to_bits(bits_to_double(read_register_pair(cpu, 0)) /
                                           bits_to_double(read_register_pair(cpu, 2))));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_sqrtf") == 0 || std::strcmp(symbol_name, "sqrtf") == 0) {
        cpu->r[0] = float_to_bits(std::sqrt(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "__hexagon_sqrt") == 0 || std::strcmp(symbol_name, "sqrt") == 0) {
        write_register_pair(cpu, 0, double_to_bits(std::sqrt(bits_to_double(read_register_pair(cpu, 0)))));
        return;
    }
    if (std::strcmp(symbol_name, "__extendhfsf2") == 0) {
        const uint16_t bits = static_cast<uint16_t>(cpu->r[0] & 0xffffu);
        _Float16 half;
        std::memcpy(&half, &bits, 2);
        cpu->r[0] = float_to_bits(static_cast<float>(half));
        return;
    }
    if (std::strcmp(symbol_name, "__truncsfhf2") == 0) {
        const _Float16 half = static_cast<_Float16>(bits_to_float(cpu->r[0]));
        uint16_t bits;
        std::memcpy(&bits, &half, 2);
        cpu->r[0] = bits;
        return;
    }
    if (std::strcmp(symbol_name, "__truncdfhf2") == 0) {
        const _Float16 half = static_cast<_Float16>(bits_to_double(read_register_pair(cpu, 0)));
        uint16_t bits;
        std::memcpy(&bits, &half, 2);
        cpu->r[0] = bits;
        return;
    }

    if (std::strcmp(symbol_name, "expf") == 0) {
        cpu->r[0] = float_to_bits(std::exp(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "logf") == 0) {
        cpu->r[0] = float_to_bits(std::log(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "log1pf") == 0) {
        cpu->r[0] = float_to_bits(std::log1p(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "sinf") == 0) {
        cpu->r[0] = float_to_bits(std::sin(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "cosf") == 0) {
        cpu->r[0] = float_to_bits(std::cos(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "tanhf") == 0) {
        cpu->r[0] = float_to_bits(std::tanh(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "floorf") == 0) {
        cpu->r[0] = float_to_bits(std::floor(bits_to_float(cpu->r[0])));
        return;
    }
    if (std::strcmp(symbol_name, "powf") == 0) {
        cpu->r[0] = float_to_bits(std::pow(bits_to_float(cpu->r[0]), bits_to_float(cpu->r[1])));
        return;
    }
    if (std::strcmp(symbol_name, "exp") == 0) {
        write_register_pair(cpu, 0, double_to_bits(std::exp(bits_to_double(read_register_pair(cpu, 0)))));
        return;
    }
    if (std::strcmp(symbol_name, "fabs") == 0) {
        write_register_pair(cpu, 0, double_to_bits(std::fabs(bits_to_double(read_register_pair(cpu, 0)))));
        return;
    }
    if (std::strcmp(symbol_name, "pow") == 0) {
        write_register_pair(cpu, 0,
                            double_to_bits(std::pow(bits_to_double(read_register_pair(cpu, 0)),
                                                    bits_to_double(read_register_pair(cpu, 2)))));
        return;
    }
    if (std::strcmp(symbol_name, "_Sin") == 0) {
        const double value = bits_to_double(read_register_pair(cpu, 0));
        write_register_pair(cpu, 0, double_to_bits(cpu->r[2] == 0 ? std::sin(value) : std::cos(value)));
        return;
    }
    if (std::strcmp(symbol_name, "_Log") == 0) {
        const double value = bits_to_double(read_register_pair(cpu, 0));
        write_register_pair(
            cpu, 0, double_to_bits(static_cast<int32_t>(cpu->r[2]) == 0 ? std::log(value) : std::log10(value)));
        return;
    }

    if (std::strcmp(symbol_name, "HAP_debug") == 0 || std::strcmp(symbol_name, "HAP_debug_v2") == 0 ||
        std::strcmp(symbol_name, "HAP_power_set") == 0 || std::strcmp(symbol_name, "qurt_mem_cache_clean") == 0) {
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "HAP_mmap2") == 0) {
        const int32_t descriptor = static_cast<int32_t>(cpu->r[4]);
        std::lock_guard<std::mutex> lock(cpu->virtual_machine->descriptor_mutex);
        auto found = cpu->virtual_machine->descriptor_to_guest.find(descriptor);
        cpu->r[0] = (found != cpu->virtual_machine->descriptor_to_guest.end()) ? (found->second + cpu->r[5])
                                                                               : 0xffffffffu;
        return;
    }
    if (std::strcmp(symbol_name, "HAP_munmap2") == 0) {
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "qurt_hvx_get_units") == 0) {
        cpu->r[0] = 0x0404u;
        return;
    }
    if (std::strcmp(symbol_name, "compute_resource_query_VTCM") == 0) {
        if (cpu->r[1]) write_u32(cpu, cpu->r[1], kVtcmBytes);
        if (cpu->r[2]) write_u32(cpu, cpu->r[2], 1);
        if (cpu->r[3]) write_u32(cpu, cpu->r[3], kVtcmBytes);
        if (cpu->r[4]) write_u32(cpu, cpu->r[4], kVtcmBytes);
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "compute_resource_attr_init") == 0 ||
        std::strcmp(symbol_name, "compute_resource_attr_init_v2") == 0 ||
        std::strcmp(symbol_name, "compute_resource_attr_set_vtcm_param_v2") == 0 ||
        std::strcmp(symbol_name, "compute_resource_attr_set_hmx_param") == 0 ||
        std::strcmp(symbol_name, "compute_resource_attr_set_serialize") == 0 ||
        std::strcmp(symbol_name, "compute_resource_release") == 0) {
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "compute_resource_acquire") == 0) {
        cpu->r[0] = 1;
        return;
    }
    if (std::strcmp(symbol_name, "compute_resource_attr_get_vtcm_ptr_v2") == 0) {
        if (cpu->r[1]) write_u32(cpu, cpu->r[1], kVtcmBase);
        if (cpu->r[2]) write_u32(cpu, cpu->r[2], kVtcmBytes);
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "compute_resource_hmx_lock") == 0) {
        cpu->virtual_machine->hmx_mutex.lock();
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "compute_resource_hmx_unlock") == 0) {
        cpu->virtual_machine->hmx_mutex.unlock();
        cpu->r[0] = 0;
        return;
    }

    if (std::strcmp(symbol_name, "qurt_thread_get_id") == 0) {
        cpu->r[0] = static_cast<uint32_t>(syscall(SYS_gettid));
        return;
    }
    if (std::strcmp(symbol_name, "qurt_thread_get_priority") == 0) {
        cpu->r[0] = 100;
        return;
    }
    if (std::strcmp(symbol_name, "qurt_thread_create") == 0) {
        const uint32_t thread_id_pointer = cpu->r[0];
        const uint32_t attributes_pointer = cpu->r[1];
        const uint32_t entry_pc = cpu->r[2];
        const uint32_t argument = cpu->r[3];
        uint32_t stack_top = 0;
        const int32_t stack_slot = cpu->virtual_machine->allocate_stack_slot(&stack_top);
        if (stack_slot < 0) {
            cpu->r[0] = 0xffffffffu;
            return;
        }
        (void)attributes_pointer;
        auto * start = new ThreadStart{cpu->virtual_machine, entry_pc, argument, stack_top, stack_slot};
        pthread_t thread{};
        if (pthread_create(&thread, nullptr, thread_trampoline, start) != 0) {
            cpu->virtual_machine->free_stack_slot(stack_slot);
            delete start;
            cpu->r[0] = 0xffffffffu;
            return;
        }
        uint32_t thread_id = 0;
        {
            std::lock_guard<std::mutex> lock(cpu->virtual_machine->thread_mutex);
            thread_id = cpu->virtual_machine->next_thread_id++;
            cpu->virtual_machine->threads[thread_id] = thread;
        }
        if (thread_id_pointer) write_u32(cpu, thread_id_pointer, thread_id);
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "qurt_thread_join") == 0) {
        const uint32_t thread_id = cpu->r[0];
        const uint32_t status_pointer = cpu->r[1];
        pthread_t thread{};
        bool found_thread = false;
        {
            std::lock_guard<std::mutex> lock(cpu->virtual_machine->thread_mutex);
            auto found = cpu->virtual_machine->threads.find(thread_id);
            if (found != cpu->virtual_machine->threads.end()) {
                thread = found->second;
                cpu->virtual_machine->threads.erase(found);
                found_thread = true;
            }
        }
        if (found_thread) pthread_join(thread, nullptr);
        if (status_pointer) write_u32(cpu, status_pointer, 0);
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "qurt_thread_exit") == 0) {
        dsp2x86::current_thread_stack.release();
        pthread_exit(nullptr);
    }
    if (std::strcmp(symbol_name, "qurt_futex_wait") == 0) {
        auto * address = reinterpret_cast<uint32_t *>(cpu->memory_base + cpu->r[0]);
        syscall(SYS_futex, address, FUTEX_WAIT_PRIVATE, cpu->r[1], nullptr, nullptr, 0);
        cpu->r[0] = 0;
        return;
    }
    if (std::strcmp(symbol_name, "qurt_futex_wake") == 0) {
        auto * address = reinterpret_cast<uint32_t *>(cpu->memory_base + cpu->r[0]);
        syscall(SYS_futex, address, FUTEX_WAKE_PRIVATE, static_cast<int32_t>(cpu->r[1]), nullptr, nullptr, 0);
        cpu->r[0] = 0;
        return;
    }

    std::fprintf(stderr, "dsp2x86: FATAL unhandled external symbol '%s'\n", symbol_name);
    std::abort();
}

struct HostRemoteBuffer {
    void * pointer;
    size_t length;
};

union HostRemoteArgument {
    HostRemoteBuffer buffer;
    uint64_t handle64;
};

struct GuestRemoteArgument32 {
    uint32_t pointer;
    uint32_t length;
};

int remote_session_control(uint32_t request, void * data, uint32_t length) {
    (void)request;
    (void)data;
    (void)length;
    return 0;
}

void * rpcmem_alloc(int heap_id, uint32_t flags, int bytes) {
    (void)heap_id;
    (void)flags;
    dsp2x86::VirtualMachine * virtual_machine = dsp_rt_get_vm();
    const uint32_t guest_address = virtual_machine->allocator.allocate(static_cast<size_t>(bytes), 4096);
    if (!guest_address) return nullptr;
    {
        std::lock_guard<std::mutex> lock(virtual_machine->descriptor_mutex);
        const int32_t descriptor = virtual_machine->next_descriptor++;
        virtual_machine->descriptor_to_guest[descriptor] = guest_address;
        virtual_machine->guest_to_descriptor[guest_address] = descriptor;
    }
    return virtual_machine->memory_base + guest_address;
}

void rpcmem_free(void * buffer) {
    dsp2x86::VirtualMachine * virtual_machine = dsp_rt_get_vm();
    const uint32_t guest_address = dsp_rt_host_to_guest(virtual_machine, buffer);
    if (!guest_address) return;
    {
        std::lock_guard<std::mutex> lock(virtual_machine->descriptor_mutex);
        auto found = virtual_machine->guest_to_descriptor.find(guest_address);
        if (found != virtual_machine->guest_to_descriptor.end()) {
            virtual_machine->descriptor_to_guest.erase(found->second);
            virtual_machine->guest_to_descriptor.erase(found);
        }
    }
    virtual_machine->allocator.deallocate(guest_address);
}

int rpcmem_to_fd(void * buffer) {
    dsp2x86::VirtualMachine * virtual_machine = dsp_rt_get_vm();
    const uint32_t guest_address = dsp_rt_host_to_guest(virtual_machine, buffer);
    if (!guest_address) return -1;
    std::lock_guard<std::mutex> lock(virtual_machine->descriptor_mutex);
    auto found = virtual_machine->guest_to_descriptor.find(guest_address);
    return found != virtual_machine->guest_to_descriptor.end() ? found->second : -1;
}

int fastrpc_mmap(int domain, int descriptor, void * address, int offset, size_t bytes, int flags) {
    (void)domain;
    (void)descriptor;
    (void)address;
    (void)offset;
    (void)bytes;
    (void)flags;
    return 0;
}

int fastrpc_munmap(int domain, int descriptor, void * address, size_t bytes) {
    (void)domain;
    (void)descriptor;
    (void)address;
    (void)bytes;
    return 0;
}

int remote_handle64_open(const char * name, uint64_t * handle) {
    dsp2x86::VirtualMachine * virtual_machine = dsp_rt_get_vm();
    virtual_machine->resolve_fastrpc_exports(name);
    const uint32_t open_function = virtual_machine->fastrpc_open_function;
    if (!open_function) return -1;
    dsp2x86::ScopedGuestStack stack(virtual_machine);
    if (stack.slot < 0) return -1;
    dsp2x86::CpuState cpu{};
    dsp2x86::init_cpu_with_stack(virtual_machine, &cpu, stack.top);
    const size_t name_length = name != nullptr ? std::strlen(name) + 1 : 1;
    const uint32_t guest_name = virtual_machine->allocator.allocate(name_length, 16);
    const uint32_t guest_handle = virtual_machine->allocator.allocate(8, 8);
    std::memcpy(virtual_machine->memory_base + guest_name, name != nullptr ? name : "", name_length);
    cpu.r[0] = guest_name;
    cpu.r[1] = guest_handle;
    dsp_call_indirect(&cpu, open_function);
    const int status = static_cast<int>(cpu.r[0]);
    if (status == 0 && handle != nullptr) std::memcpy(handle, virtual_machine->memory_base + guest_handle, 8);
    virtual_machine->allocator.deallocate(guest_name);
    virtual_machine->allocator.deallocate(guest_handle);
    return status;
}

int remote_handle64_close(uint64_t handle) {
    dsp2x86::VirtualMachine * virtual_machine = dsp_rt_get_vm();
    if (!virtual_machine->fastrpc_close_function) virtual_machine->resolve_fastrpc_exports(nullptr);
    const uint32_t close_function = virtual_machine->fastrpc_close_function;
    if (!close_function) return -1;
    dsp2x86::ScopedGuestStack stack(virtual_machine);
    if (stack.slot < 0) return -1;
    dsp2x86::CpuState cpu{};
    dsp2x86::init_cpu_with_stack(virtual_machine, &cpu, stack.top);
    cpu.r[0] = static_cast<uint32_t>(handle & 0xffffffffu);
    cpu.r[1] = static_cast<uint32_t>(handle >> 32);
    dsp_call_indirect(&cpu, close_function);
    return static_cast<int>(cpu.r[0]);
}

int remote_handle64_invoke(uint64_t handle, uint32_t scalars, HostRemoteArgument * arguments) {
    dsp2x86::VirtualMachine * virtual_machine = dsp_rt_get_vm();
    if (!virtual_machine->fastrpc_invoke_function) virtual_machine->resolve_fastrpc_exports(nullptr);
    const uint32_t invoke_function = virtual_machine->fastrpc_invoke_function;
    if (!invoke_function) return -1;

    const uint32_t input_buffers = (scalars >> 16) & 0xffu;
    const uint32_t output_buffers = (scalars >> 8) & 0xffu;
    const uint32_t input_handles = (scalars >> 4) & 0xfu;
    const uint32_t output_handles = scalars & 0xfu;
    const uint32_t total = input_buffers + output_buffers + input_handles + output_handles;

    std::vector<uint32_t> temporary_allocations;
    std::vector<std::pair<void *, uint32_t>> copy_backs;
    std::vector<size_t> copy_back_lengths;

    const uint32_t guest_arguments_address =
        virtual_machine->allocator.allocate(std::max<size_t>(total, 1) * sizeof(GuestRemoteArgument32), 16);
    auto * guest_arguments =
        reinterpret_cast<GuestRemoteArgument32 *>(virtual_machine->memory_base + guest_arguments_address);

    for (uint32_t index = 0; index < input_buffers + output_buffers; ++index) {
        const size_t length = arguments[index].buffer.length;
        void * host_pointer = arguments[index].buffer.pointer;
        uint32_t guest_pointer = 0;
        if (host_pointer != nullptr && length > 0) {
            guest_pointer = dsp_rt_host_to_guest(virtual_machine, host_pointer);
            if (guest_pointer == 0) {
                guest_pointer = virtual_machine->allocator.allocate(length, 128);
                temporary_allocations.push_back(guest_pointer);
                if (index < input_buffers) {
                    std::memcpy(virtual_machine->memory_base + guest_pointer, host_pointer, length);
                } else {
                    copy_backs.push_back({host_pointer, guest_pointer});
                    copy_back_lengths.push_back(length);
                }
            }
        }
        guest_arguments[index].pointer = guest_pointer;
        guest_arguments[index].length = static_cast<uint32_t>(length);
    }
    for (uint32_t index = input_buffers + output_buffers; index < total; ++index) {
        std::memcpy(&guest_arguments[index], &arguments[index].handle64, 8);
    }

    dsp2x86::ScopedGuestStack stack(virtual_machine);
    if (stack.slot < 0) return -1;
    dsp2x86::CpuState cpu{};
    dsp2x86::init_cpu_with_stack(virtual_machine, &cpu, stack.top);
    cpu.r[0] = static_cast<uint32_t>(handle & 0xffffffffu);
    cpu.r[1] = static_cast<uint32_t>(handle >> 32);
    cpu.r[2] = scalars;
    cpu.r[3] = guest_arguments_address;
    dsp_call_indirect(&cpu, invoke_function);
    const int status = static_cast<int>(cpu.r[0]);

    for (size_t index = 0; index < copy_backs.size(); ++index) {
        std::memcpy(copy_backs[index].first, virtual_machine->memory_base + copy_backs[index].second,
                    copy_back_lengths[index]);
    }
    for (uint32_t index = input_buffers + output_buffers + input_handles; index < total; ++index) {
        std::memcpy(&arguments[index].handle64, &guest_arguments[index], 8);
    }
    for (uint32_t guest_pointer : temporary_allocations) virtual_machine->allocator.deallocate(guest_pointer);
    virtual_machine->allocator.deallocate(guest_arguments_address);
    return status;
}

}
