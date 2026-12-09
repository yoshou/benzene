#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dsp2x86 {

struct Segment {
    uint32_t virtual_address = 0;
    uint32_t memory_size = 0;
    uint32_t file_size = 0;
    uint32_t offset = 0;
    uint32_t flags = 0;
    uint32_t alignment = 0;
    std::vector<uint8_t> data;
};

struct Section {
    std::string name;
    uint32_t type = 0;
    uint32_t flags = 0;
    uint32_t address = 0;
    uint32_t offset = 0;
    uint32_t size = 0;
    uint32_t entry_size = 0;
    uint32_t alignment = 0;
};

struct Symbol {
    std::string name;
    uint32_t address = 0;
    uint32_t size = 0;
    uint8_t type = 0;
    uint8_t binding = 0;
    uint16_t section_index = 0;
};

struct Relocation {
    uint32_t offset = 0;
    uint32_t type = 0;
    int32_t addend = 0;
    uint32_t symbol_index = 0;
    uint32_t symbol_address = 0;
    std::string symbol_name;
    bool is_plt = false;
};

struct ElfImage {
    std::string path;
    bool is_shared = false;
    uint32_t entry_address = 0;
    uint32_t flags = 0;
    uint32_t init_address = 0;
    uint32_t fini_address = 0;
    uint32_t min_virtual_address = 0;
    uint32_t max_virtual_address = 0;

    std::vector<uint8_t> file_bytes;
    std::vector<Segment> segments;
    std::vector<Section> sections;
    std::vector<Symbol> symbols;
    std::vector<Symbol> dynamic_symbols;
    std::vector<Relocation> relocations;

    std::unordered_map<uint32_t, std::string> plt_stubs;
    std::unordered_map<uint32_t, std::string> got_symbols;
    std::unordered_map<uint32_t, Symbol> function_by_address;
    std::unordered_map<std::string, uint32_t> symbol_by_name;
    std::vector<uint8_t> flat_image;

    const Section * find_section(const std::string & name) const;
    bool read_u32(uint32_t virtual_address, uint32_t * value) const;
    const uint8_t * pointer_at(uint32_t virtual_address, size_t length) const;
    bool is_executable_address(uint32_t virtual_address) const;
};

bool load_elf_image(const std::string & path, ElfImage * image, std::string * error);

}
