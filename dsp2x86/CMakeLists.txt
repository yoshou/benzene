cmake_minimum_required(VERSION 3.20)
project(dsp2x86 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(LLVM REQUIRED CONFIG HINTS /usr/lib/llvm-20/cmake)
message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} at ${LLVM_DIR}")

include_directories(${LLVM_INCLUDE_DIRS})
separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
add_definitions(${LLVM_DEFINITIONS_LIST})

# Runtime shared library linked into every translated x86_64 .so
add_library(dsp2x86_rt SHARED
    src/rt/vm.cpp
    src/rt/hmx.cpp
    src/rt/hvx_fp.cpp
)
target_include_directories(dsp2x86_rt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(dsp2x86_rt PRIVATE -fPIC -O3 -march=native -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(dsp2x86_rt PRIVATE pthread dl m)

# Standalone Hexagon v75 .so -> x86_64 .so AOT translator
add_executable(dsp2x86
    src/cli.cpp
    src/elf_image.cpp
    src/disasm.cpp
    src/cfg.cpp
    src/ir_lifter.cpp
    src/ir_scalar.cpp
    src/ir_hvx.cpp
    src/emit.cpp
)
target_include_directories(dsp2x86 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_options(dsp2x86 PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_compile_definitions(dsp2x86 PRIVATE
    DSP2X86_RUNTIME_LIB="$<TARGET_FILE:dsp2x86_rt>"
)

llvm_map_components_to_libnames(LLVM_LIBS
    Core
    Support
    MC
    MCDisassembler
    MCParser
    Target
    TargetParser
    Passes
    Analysis
    TransformUtils
    HexagonCodeGen
    HexagonDesc
    HexagonDisassembler
    HexagonInfo
    X86CodeGen
    X86Desc
    X86Info
    X86AsmParser
)
target_link_libraries(dsp2x86 PRIVATE ${LLVM_LIBS} pthread dl)

# Optional benzene x86_64 host runner and AOT-translated DSP skel (configured by dsp2x86/build.sh)
set(BENZENE_ROOT "" CACHE PATH "Path to benzene source directory")
set(BENZENE_BUILD_DIR "" CACHE PATH "Path to benzene CMake build directory containing benzene.h and benzene_stub.c")
set(BENZENE_SKEL "" CACHE FILEPATH "Path to Hexagon libbenzene_skel.so")
set(HEXAGON_LIBC "" CACHE FILEPATH "Path to Hexagon libc.so for AOT libm translation")

if(BENZENE_ROOT AND BENZENE_BUILD_DIR)
    add_executable(benzene_x86
        ${BENZENE_ROOT}/host/abot_recon_commands.cpp
        ${BENZENE_ROOT}/host/anysplat_commands.cpp
        ${BENZENE_ROOT}/host/camera_head.cpp
        ${BENZENE_ROOT}/host/command_line.cpp
        ${BENZENE_ROOT}/host/cosmos3_edge_commands.cpp
        ${BENZENE_ROOT}/host/dinov2_inputs.cpp
        ${BENZENE_ROOT}/host/dpt_head.cpp
        ${BENZENE_ROOT}/host/fastrpc.cpp
        ${BENZENE_ROOT}/host/feature_matching.cpp
        ${BENZENE_ROOT}/host/feature_matching_commands.cpp
        ${BENZENE_ROOT}/host/files.cpp
        ${BENZENE_ROOT}/host/horizonstream_commands.cpp
        ${BENZENE_ROOT}/host/loma_commands.cpp
        ${BENZENE_ROOT}/host/main.cpp
        ${BENZENE_ROOT}/host/measurement.cpp
        ${BENZENE_ROOT}/host/model_file.cpp
        ${BENZENE_ROOT}/host/romav2_commands.cpp
        ${BENZENE_ROOT}/host/rtdetrv2_commands.cpp
        ${BENZENE_ROOT}/host/rtmdet_commands.cpp
        ${BENZENE_ROOT}/host/rtmpose_commands.cpp
        ${BENZENE_ROOT}/host/sam2_commands.cpp
        ${BENZENE_ROOT}/host/timing.cpp
        ${BENZENE_ROOT}/host/vggt_commands.cpp
        ${BENZENE_ROOT}/host/vggt_network.cpp
        ${BENZENE_ROOT}/host/yolo11m_seg_commands.cpp
        ${BENZENE_BUILD_DIR}/benzene_stub.c
        ${CMAKE_CURRENT_SOURCE_DIR}/host_compat/dma_buf_compat.c
    )
    set_target_properties(benzene_x86 PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        INSTALL_RPATH "$ORIGIN"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
    target_include_directories(benzene_x86 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/host_compat
        ${BENZENE_ROOT}
        ${BENZENE_ROOT}/include
        ${BENZENE_BUILD_DIR}
    )
    target_compile_options(benzene_x86 PRIVATE
        -O2 -fno-fast-math -ffp-contract=off
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Werror>
    )
    target_link_libraries(benzene_x86 PRIVATE dl pthread)
endif()

if(BENZENE_SKEL AND HEXAGON_LIBC)
    set(BENZENE_SKEL_X86 "${CMAKE_CURRENT_BINARY_DIR}/libbenzene_skel_x86.so")
    set(BENZENE_CDSPRPC_LINK "${CMAKE_CURRENT_BINARY_DIR}/libcdsprpc.so")
    add_custom_command(
        OUTPUT "${BENZENE_SKEL_X86}" "${BENZENE_CDSPRPC_LINK}"
        COMMAND $<TARGET_FILE:dsp2x86> "${BENZENE_SKEL}" --lib "${HEXAGON_LIBC}" -o "${BENZENE_SKEL_X86}"
        COMMAND ${CMAKE_COMMAND} -E create_symlink libbenzene_skel_x86.so "${BENZENE_CDSPRPC_LINK}"
        DEPENDS dsp2x86 dsp2x86_rt "${BENZENE_SKEL}" "${HEXAGON_LIBC}"
        COMMENT "Translating ${BENZENE_SKEL} -> libbenzene_skel_x86.so"
        VERBATIM
    )
    add_custom_target(benzene_skel_x86 ALL DEPENDS "${BENZENE_SKEL_X86}" "${BENZENE_CDSPRPC_LINK}")
endif()
