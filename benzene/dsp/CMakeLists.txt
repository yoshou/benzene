cmake_minimum_required(VERSION 3.22.2)
project(benzene-dsp C CXX ASM)

include(${HEXAGON_SDK_ROOT}/build/cmake/hexagon_fun.cmake)

include_directories(
    ${HEXAGON_SDK_ROOT}/incs
    ${HEXAGON_SDK_ROOT}/incs/stddef
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../include
    ${CMAKE_CURRENT_BINARY_DIR})

# (no source file directly in this directory: the SDK's cmake helpers treat top-level C++ files as a request to
# package libc++ with the skel)
set(RUNTIME_SOURCES
    runtime/int8_scale_table.cpp
    runtime/session.cpp
    runtime/thread_pool.cpp)
set(KERNEL_SOURCES
    kernels/gemm_w8a8/gemm_w8a8.cpp
    kernels/flash_attention/flash_attention.cpp
    kernels/gemm_fp16/gemm_fp16.cpp
    kernels/convolution_int8/convolution_int8.cpp
    kernels/depthwise_fp16/depthwise_fp16.cpp
    kernels/depthwise_int8/depthwise_int8.cpp
    kernels/gated_delta_rule/gated_delta_rule.cpp
    kernels/gemv/gemv.cpp
    kernels/layer_norm/layer_norm.cpp)
set(MODEL_SOURCES
    models/abot_recon/decoder.cpp
    models/abot_recon/heads.cpp
    models/aliked/aliked.cpp
    models/anysplat/anysplat.cpp
    models/cosmos3_edge/cosmos3_edge.cpp
    models/horizonstream/aggregator.cpp
    models/horizonstream/heads.cpp
    models/horizonstream/kda.cpp
    models/lightglue/layer_norm_gelu.cpp
    models/lightglue/lightglue.cpp
    models/loma/loma.cpp
    models/sam2/image_encoder.cpp
    models/sam2/mask_decoder.cpp
    models/sam2/memory_attention.cpp
    models/sam2/memory_encoder.cpp
    models/sam2/state.cpp
    models/shared/camera_head.cpp
    models/shared/cell_heatmap.cpp
    models/shared/dpt_head.cpp
    models/shared/feature_slots.cpp
    models/shared/vision_transformer.cpp
    models/superpoint/superpoint.cpp
    models/vggt/vggt.cpp
    models/xfeat/xfeat.cpp)
set(RPC_SOURCES
    rpc/abot_recon_calls.cpp
    rpc/anysplat_calls.cpp
    rpc/cosmos3_edge_calls.cpp
    rpc/extractor_calls.cpp
    rpc/horizonstream_calls.cpp
    rpc/lightglue_calls.cpp
    rpc/loma_calls.cpp
    rpc/sam2_calls.cpp
    rpc/session_calls.cpp
    rpc/vggt_calls.cpp)

set(SKEL benzene_skel)
add_library(${SKEL} SHARED ${RUNTIME_SOURCES} ${KERNEL_SOURCES} ${MODEL_SOURCES} ${RPC_SOURCES}
            ${CMAKE_CURRENT_BINARY_DIR}/benzene_skel.c)
target_compile_definitions(${SKEL} PRIVATE NDEBUG=1)
# the kernels use the IEEE sf / hf HVX instructions (v75 executes them; without the flag the backend cannot select them)
target_compile_options(${SKEL} PRIVATE -mhvx-ieee-fp)
# C++ without the parts that need the C++ runtime library, which the DSP process does not load: no exceptions, RTTI,
# guarded statics or exit-time destructors (static objects that own memory release it explicitly at session close);
# no operator new either - heap memory comes from malloc / memalign (dsp/runtime/heap.h)
target_compile_options(${SKEL} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++23 -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-c++-static-destructors>)
# without LTO: LightGlue's LayerNorm + GELU loops keep the schedule their own file determines (inlined by LTO, their
# HVX interlocks and packets moved with the code around them)
set_source_files_properties(models/lightglue/layer_norm_gelu.cpp PROPERTIES COMPILE_OPTIONS -fno-lto)
build_idl(${CMAKE_CURRENT_SOURCE_DIR}/../benzene.idl ${SKEL})
install(TARGETS ${SKEL})
