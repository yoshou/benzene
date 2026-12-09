#include "elf_image.h"

#include <algorithm>
#include <cstring>
#include <elf.h>
#include <fstream>

namespace dsp2x86 {

namespace {

constexpr uint16_t kElfMachineHexagon = 164;
constexpr uint32_t kRelocationHexagonGlobDat = 33;
constexpr uint32_t kRelocationHexagonJmpSlot = 34;

uint32_t read_little_endian_u32(const uint8_t * pointer) {
    uint32_t value = 0;
    std::memcpy(&value, pointer, sizeof(value));
    return value;
}

}

const Section * ElfImage::find_section(const std::string & name) const {
    for (const auto & section : sections) {
        if (section.name == name) return &section;
    }
    return nullptr;
}

bool ElfImage::read_u32(uint32_t virtual_address, uint32_t * value) const {
    if (virtual_address < min_virtual_address ||
        static_cast<uint64_t>(virtual_address) + 4 > flat_image.size()) {
        return false;
    }
    *value = read_little_endian_u32(flat_image.data() + virtual_address);
    return true;
}

const uint8_t * ElfImage::pointer_at(uint32_t virtual_address, size_t length) const {
    if (virtual_address < min_virtual_address ||
        static_cast<uint64_t>(virtual_address) + length > flat_image.size()) {
        return nullptr;
    }
    return flat_image.data() + virtual_address;
}

bool ElfImage::is_executable_address(uint32_t virtual_address) const {
    for (const auto & section : sections) {
        if ((section.flags & SHF_EXECINSTR) != 0 &&
            virtual_address >= section.address &&
            virtual_address < section.address + section.size) {
            return true;
        }
    }
    return false;
}

bool load_elf_image(const std::string & path, ElfImage * image, std::string * error) {
    *image = ElfImage{};
    image->path = path;

    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        *error = "cannot open ELF: " + path;
        return false;
    }
    const std::streamsize file_size = input.tellg();
    if (file_size < static_cast<std::streamsize>(sizeof(Elf32_Ehdr))) {
        *error = "file too small for ELF32 header";
        return false;
    }
    image->file_bytes.resize(static_cast<size_t>(file_size));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(image->file_bytes.data()), file_size)) {
        *error = "failed reading ELF bytes";
        return false;
    }

    const auto * elf_header = reinterpret_cast<const Elf32_Ehdr *>(image->file_bytes.data());
    if (std::memcmp(elf_header->e_ident, ELFMAG, SELFMAG) != 0 ||
        elf_header->e_ident[EI_CLASS] != ELFCLASS32 ||
        elf_header->e_ident[EI_DATA] != ELFDATA2LSB) {
        *error = "not a 32-bit little-endian ELF";
        return false;
    }
    if (elf_header->e_machine != kElfMachineHexagon) {
        *error = "ELF machine is not EM_HEXAGON (164), got " + std::to_string(elf_header->e_machine);
        return false;
    }

    image->is_shared = (elf_header->e_type == ET_DYN);
    image->entry_address = elf_header->e_entry;
    image->flags = elf_header->e_flags;
    image->min_virtual_address = 0xffffffffu;
    image->max_virtual_address = 0;

    for (uint16_t i = 0; i < elf_header->e_phnum; ++i) {
        const size_t offset = elf_header->e_phoff + static_cast<size_t>(i) * elf_header->e_phentsize;
        if (offset + sizeof(Elf32_Phdr) > image->file_bytes.size()) break;
        const auto * program_header = reinterpret_cast<const Elf32_Phdr *>(image->file_bytes.data() + offset);
        if (program_header->p_type != PT_LOAD) continue;
        Segment segment;
        segment.virtual_address = program_header->p_vaddr;
        segment.memory_size = program_header->p_memsz;
        segment.file_size = program_header->p_filesz;
        segment.offset = program_header->p_offset;
        segment.flags = program_header->p_flags;
        segment.alignment = program_header->p_align;
        segment.data.assign(segment.memory_size, 0);
        if (segment.file_size > 0 &&
            static_cast<size_t>(segment.offset) + segment.file_size <= image->file_bytes.size()) {
            std::memcpy(segment.data.data(), image->file_bytes.data() + segment.offset, segment.file_size);
        }
        image->min_virtual_address = std::min(image->min_virtual_address, segment.virtual_address);
        image->max_virtual_address = std::max(image->max_virtual_address,
                                              segment.virtual_address + segment.memory_size);
        image->segments.push_back(std::move(segment));
    }

    if (image->max_virtual_address > 0 && image->max_virtual_address < (512u << 20)) {
        image->flat_image.assign(image->max_virtual_address, 0);
        for (const auto & segment : image->segments) {
            std::memcpy(image->flat_image.data() + segment.virtual_address,
                        segment.data.data(), segment.memory_size);
        }
    }

    std::vector<Elf32_Shdr> raw_section_headers;
    raw_section_headers.reserve(elf_header->e_shnum);
    for (uint16_t i = 0; i < elf_header->e_shnum; ++i) {
        const size_t offset = elf_header->e_shoff + static_cast<size_t>(i) * elf_header->e_shentsize;
        if (offset + sizeof(Elf32_Shdr) > image->file_bytes.size()) break;
        Elf32_Shdr section_header;
        std::memcpy(&section_header, image->file_bytes.data() + offset, sizeof(section_header));
        raw_section_headers.push_back(section_header);
    }

    const char * section_string_table = nullptr;
    size_t section_string_table_size = 0;
    if (elf_header->e_shstrndx < raw_section_headers.size()) {
        const auto & header = raw_section_headers[elf_header->e_shstrndx];
        if (static_cast<size_t>(header.sh_offset) + header.sh_size <= image->file_bytes.size()) {
            section_string_table = reinterpret_cast<const char *>(image->file_bytes.data() + header.sh_offset);
            section_string_table_size = header.sh_size;
        }
    }

    for (const auto & section_header : raw_section_headers) {
        Section section;
        if (section_string_table != nullptr && section_header.sh_name < section_string_table_size) {
            section.name = std::string(section_string_table + section_header.sh_name);
        }
        section.type = section_header.sh_type;
        section.flags = section_header.sh_flags;
        section.address = section_header.sh_addr;
        section.offset = section_header.sh_offset;
        section.size = section_header.sh_size;
        section.entry_size = section_header.sh_entsize;
        section.alignment = section_header.sh_addralign;
        image->sections.push_back(std::move(section));
    }

    auto parse_symbol_table = [&](const Elf32_Shdr & section_header, std::vector<Symbol> * destination) {
        if (section_header.sh_link >= raw_section_headers.size() ||
            section_header.sh_entsize < sizeof(Elf32_Sym)) {
            return;
        }
        const auto & string_section = raw_section_headers[section_header.sh_link];
        if (static_cast<size_t>(string_section.sh_offset) + string_section.sh_size > image->file_bytes.size()) {
            return;
        }
        const char * string_table =
            reinterpret_cast<const char *>(image->file_bytes.data() + string_section.sh_offset);
        const size_t count = section_header.sh_size / section_header.sh_entsize;
        destination->reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const size_t offset = section_header.sh_offset + i * section_header.sh_entsize;
            if (offset + sizeof(Elf32_Sym) > image->file_bytes.size()) break;
            Elf32_Sym raw_symbol;
            std::memcpy(&raw_symbol, image->file_bytes.data() + offset, sizeof(raw_symbol));
            Symbol symbol;
            if (raw_symbol.st_name < string_section.sh_size) {
                symbol.name = std::string(string_table + raw_symbol.st_name);
            }
            symbol.address = raw_symbol.st_value;
            symbol.size = raw_symbol.st_size;
            symbol.type = ELF32_ST_TYPE(raw_symbol.st_info);
            symbol.binding = ELF32_ST_BIND(raw_symbol.st_info);
            symbol.section_index = raw_symbol.st_shndx;
            destination->push_back(std::move(symbol));
        }
    };

    for (size_t i = 0; i < raw_section_headers.size(); ++i) {
        if (raw_section_headers[i].sh_type == SHT_SYMTAB) {
            parse_symbol_table(raw_section_headers[i], &image->symbols);
        } else if (raw_section_headers[i].sh_type == SHT_DYNSYM) {
            parse_symbol_table(raw_section_headers[i], &image->dynamic_symbols);
        } else if (raw_section_headers[i].sh_type == SHT_DYNAMIC) {
            const size_t count = raw_section_headers[i].sh_size / sizeof(Elf32_Dyn);
            for (size_t k = 0; k < count; ++k) {
                const size_t offset = raw_section_headers[i].sh_offset + k * sizeof(Elf32_Dyn);
                if (offset + sizeof(Elf32_Dyn) > image->file_bytes.size()) break;
                Elf32_Dyn dynamic_entry;
                std::memcpy(&dynamic_entry, image->file_bytes.data() + offset, sizeof(dynamic_entry));
                if (dynamic_entry.d_tag == DT_INIT) image->init_address = dynamic_entry.d_un.d_ptr;
                if (dynamic_entry.d_tag == DT_FINI) image->fini_address = dynamic_entry.d_un.d_ptr;
            }
        }
    }

    for (size_t i = 0; i < raw_section_headers.size(); ++i) {
        const auto & section_header = raw_section_headers[i];
        if (section_header.sh_type != SHT_RELA || section_header.sh_entsize < sizeof(Elf32_Rela)) continue;
        const bool is_plt = (image->sections[i].name == ".rela.plt");
        const size_t count = section_header.sh_size / section_header.sh_entsize;
        for (size_t k = 0; k < count; ++k) {
            const size_t offset = section_header.sh_offset + k * section_header.sh_entsize;
            if (offset + sizeof(Elf32_Rela) > image->file_bytes.size()) break;
            Elf32_Rela raw_relocation;
            std::memcpy(&raw_relocation, image->file_bytes.data() + offset, sizeof(raw_relocation));
            Relocation relocation;
            relocation.offset = raw_relocation.r_offset;
            relocation.type = ELF32_R_TYPE(raw_relocation.r_info);
            relocation.symbol_index = ELF32_R_SYM(raw_relocation.r_info);
            relocation.addend = raw_relocation.r_addend;
            relocation.is_plt = is_plt;
            if (relocation.symbol_index < image->dynamic_symbols.size()) {
                relocation.symbol_name = image->dynamic_symbols[relocation.symbol_index].name;
                if (image->dynamic_symbols[relocation.symbol_index].section_index != SHN_UNDEF) {
                    relocation.symbol_address = image->dynamic_symbols[relocation.symbol_index].address;
                }
            }
            if ((relocation.type == kRelocationHexagonGlobDat || relocation.type == kRelocationHexagonJmpSlot) &&
                !relocation.symbol_name.empty()) {
                image->got_symbols[relocation.offset] = relocation.symbol_name;
            }
            image->relocations.push_back(std::move(relocation));
        }
    }

    if (const Section * plt_section = image->find_section(".plt")) {
        uint32_t plt_index = 0;
        for (const auto & relocation : image->relocations) {
            if (!relocation.is_plt || relocation.type != kRelocationHexagonJmpSlot) continue;
            const uint32_t stub_address = plt_section->address + 0x30u + plt_index * 16u;
            if (stub_address + 16u <= plt_section->address + plt_section->size) {
                image->plt_stubs[stub_address] = relocation.symbol_name;
            }
            plt_index++;
        }
    }

    auto register_functions = [&](const std::vector<Symbol> & symbol_list) {
        for (const auto & symbol : symbol_list) {
            if (symbol.type != STT_FUNC || symbol.section_index == SHN_UNDEF || symbol.address == 0) continue;
            if (!symbol.name.empty()) {
                auto name_it = image->symbol_by_name.find(symbol.name);
                if (name_it == image->symbol_by_name.end() || symbol.binding == STB_GLOBAL) {
                    image->symbol_by_name[symbol.name] = symbol.address;
                }
            }
            auto addr_it = image->function_by_address.find(symbol.address);
            if (addr_it == image->function_by_address.end() ||
                (addr_it->second.binding != STB_GLOBAL && symbol.binding == STB_GLOBAL) ||
                (addr_it->second.size == 0 && symbol.size > 0)) {
                image->function_by_address[symbol.address] = symbol;
            }
        }
    };
    register_functions(image->symbols);
    register_functions(image->dynamic_symbols);

    return true;
}

}
