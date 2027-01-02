#pragma once

#include <cstddef>
#include <cstdint>

namespace dsp2x86 {

struct VirtualMachine;
struct HmxUnit;

struct alignas(64) CpuState {
    uint8_t * memory_base;
    uint32_t r[32];
    uint8_t p[4];
    uint32_t sa0;
    uint32_t lc0;
    uint32_t sa1;
    uint32_t lc1;
    uint32_t m0;
    uint32_t m1;
    uint32_t usr;
    uint32_t gp;
    uint32_t ugp;
    uint32_t cs0;
    uint32_t cs1;
    uint32_t pc;
    uint32_t locked_value;
    alignas(64) uint8_t v[32][128];
    alignas(64) uint8_t q[4][128];
    HmxUnit * hmx;
    VirtualMachine * virtual_machine;
};

static_assert(offsetof(CpuState, memory_base) == 0);
static_assert(offsetof(CpuState, r) == 8);
static_assert(offsetof(CpuState, p) == 136);
static_assert(offsetof(CpuState, sa0) == 140);
static_assert(offsetof(CpuState, lc0) == 144);
static_assert(offsetof(CpuState, sa1) == 148);
static_assert(offsetof(CpuState, lc1) == 152);
static_assert(offsetof(CpuState, m0) == 156);
static_assert(offsetof(CpuState, m1) == 160);
static_assert(offsetof(CpuState, usr) == 164);
static_assert(offsetof(CpuState, gp) == 168);
static_assert(offsetof(CpuState, ugp) == 172);
static_assert(offsetof(CpuState, cs0) == 176);
static_assert(offsetof(CpuState, cs1) == 180);
static_assert(offsetof(CpuState, pc) == 184);
static_assert(offsetof(CpuState, locked_value) == 188);
static_assert(offsetof(CpuState, v) == 192);
static_assert(offsetof(CpuState, q) == 4288);
static_assert(offsetof(CpuState, hmx) == 4800);
static_assert(offsetof(CpuState, virtual_machine) == 4808);

using LiftedFunction = void (*)(CpuState *);

struct DispatchEntry {
    uint32_t guest_address;
    LiftedFunction function;
};

struct RelocationEntry {
    uint32_t offset;
    uint32_t type;
    int32_t addend;
    uint32_t symbol_address;
    const char * symbol_name;
};

struct ExportEntry {
    const char * name;
    uint32_t guest_address;
};

struct ModuleDescriptor {
    uint32_t load_bias;
    uint32_t image_size;
    const uint8_t * image_data;
    uint32_t init_address;
    uint32_t fini_address;
    uint32_t dispatch_count;
    const DispatchEntry * dispatch_table;
    uint32_t relocation_count;
    const RelocationEntry * relocations;
    uint32_t export_count;
    const ExportEntry * exports;
    uint32_t is_auxiliary;
};

}

extern "C" {

dsp2x86::VirtualMachine * dsp_rt_get_vm();
void dsp_rt_register_module(const dsp2x86::ModuleDescriptor * module);
void dsp_rt_init_cpu(dsp2x86::VirtualMachine * virtual_machine, dsp2x86::CpuState * cpu);
uint32_t dsp_rt_find_export(dsp2x86::VirtualMachine * virtual_machine, const char * name);
uint32_t dsp_rt_guest_alloc(dsp2x86::VirtualMachine * virtual_machine, size_t size, size_t alignment);
void dsp_rt_guest_free(dsp2x86::VirtualMachine * virtual_machine, uint32_t guest_address);
uint8_t * dsp_rt_guest_to_host(dsp2x86::VirtualMachine * virtual_machine, uint32_t guest_address);
uint32_t dsp_rt_host_to_guest(dsp2x86::VirtualMachine * virtual_machine, const void * host_pointer);
void dsp_rt_call_guest(dsp2x86::CpuState * cpu, uint32_t guest_address);

void dsp_call_indirect(dsp2x86::CpuState * cpu, uint32_t guest_address);
void dsp_call_external(dsp2x86::CpuState * cpu, const char * symbol_name);
void dsp_trap(dsp2x86::CpuState * cpu, uint32_t pc, const char * reason);
uint64_t dsp_read_utimer();
uint64_t dsp_read_upcycle();
void dsp_udma_dmlink(dsp2x86::CpuState * cpu, uint32_t tail_pointer, uint32_t new_descriptor);
uint32_t dsp_udma_dmpoll(dsp2x86::CpuState * cpu);

void dsp_hmx_clear_fp16(dsp2x86::CpuState * cpu);
void dsp_hmx_clear_int32(dsp2x86::CpuState * cpu);
void dsp_hmx_swap_acc(dsp2x86::CpuState * cpu);
void dsp_hmx_load_bias(dsp2x86::CpuState * cpu, uint32_t block_address);
void dsp_hmx_mul_fp16(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t weight_address, uint32_t range);
void dsp_hmx_mul_u8s8(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t weight_address, uint32_t range,
                      uint32_t deep_weights);
void dsp_hmx_mul_u8s8_single(dsp2x86::CpuState * cpu, uint32_t activation_rs, uint32_t activation_rt,
                             uint32_t weight_address, uint32_t deep_weights);
void dsp_hmx_stage_activation_fp16(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t range);
void dsp_hmx_stage_weight_fp16(dsp2x86::CpuState * cpu, uint32_t weight_address, uint32_t range);
void dsp_hmx_stage_activation_u8(dsp2x86::CpuState * cpu, uint32_t activation_address, uint32_t range);
void dsp_hmx_stage_activation_u8_single(dsp2x86::CpuState * cpu, uint32_t activation_rs, uint32_t activation_rt);
void dsp_hmx_stage_weight_s8(dsp2x86::CpuState * cpu, uint32_t weight_address, uint32_t range, uint32_t deep_weights);
void dsp_hmx_store_fp16(dsp2x86::CpuState * cpu, uint32_t output_address);
void dsp_hmx_store_u8(dsp2x86::CpuState * cpu, uint32_t output_address, uint32_t retain);
void dsp_hmx_store_u8_sat(dsp2x86::CpuState * cpu, uint32_t output_address);

uint32_t dsp_sfrecipa(uint32_t numerator, uint32_t denominator, uint8_t * predicate_out);
uint32_t dsp_sffixupn(uint32_t numerator, uint32_t denominator);
uint32_t dsp_sffixupd(uint32_t numerator, uint32_t denominator);
uint32_t dsp_sffixupr(uint32_t radicand);
uint32_t dsp_sfinvsqrta(uint32_t radicand, uint8_t * predicate_out);
uint32_t dsp_sffma_lib(uint32_t accumulator, uint32_t left, uint32_t right, uint32_t is_subtract);
uint32_t dsp_sffma_sc(uint32_t accumulator, uint32_t left, uint32_t right, uint32_t predicate_scale);
uint64_t dsp_dfmpyfix(uint64_t left, uint64_t right);
uint64_t dsp_dfmpyll(uint64_t left, uint64_t right);
uint64_t dsp_dfmpylh(uint64_t accumulator, uint64_t left, uint64_t right);
uint64_t dsp_dfmpyhh(uint64_t accumulator, uint64_t left, uint64_t right);

void dsp_hvx_vadd_qf32(uint8_t * destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vadd_qf32_sf(uint8_t * destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vmpy_qf32_hf(uint8_t * destination_low, uint8_t * destination_high, const uint8_t * left,
                          const uint8_t * right);
void dsp_hvx_vconv_sf_qf32(uint8_t * destination, const uint8_t * source);
void dsp_hvx_vdmpy_sf_hf_acc(uint8_t * accumulator, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vcvt_hf_sf(uint8_t * destination, const uint8_t * even_sf, const uint8_t * odd_sf);
void dsp_hvx_vcvt_sf_hf(uint8_t * destination_low, uint8_t * destination_high, const uint8_t * source);
void dsp_hvx_vcvt_b_hf(uint8_t * destination, const uint8_t * first_half, const uint8_t * second_half);
void dsp_hvx_vcvt_h_hf(uint8_t * destination, const uint8_t * source);
void dsp_hvx_vcvt_hf_h(uint8_t * destination, const uint8_t * source);
void dsp_hvx_vconv_h_hf(uint8_t * destination, const uint8_t * source);
void dsp_hvx_vconv_hf_h(uint8_t * destination, const uint8_t * source);
void dsp_hvx_vadd_hf_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vsub_hf_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vmpy_hf_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vmax_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vmin_hf(uint8_t * destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vgthf(uint8_t * predicate_destination, const uint8_t * left, const uint8_t * right);
void dsp_hvx_vdelta(uint8_t * destination, const uint8_t * source, const uint8_t * control);
void dsp_hvx_vrdelta(uint8_t * destination, const uint8_t * source, const uint8_t * control);
void dsp_hvx_vlutvvb(uint8_t * destination, const uint8_t * indices, const uint8_t * table, uint32_t selector);
void dsp_hvx_vgathermh(dsp2x86::CpuState * cpu, uint8_t * destination, uint8_t * mask_destination,
                       uint32_t base_address, uint32_t region_size, const uint8_t * offsets);

}
